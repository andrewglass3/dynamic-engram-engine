#pragma once
// SAM-Context Injection for Dynamic User-Engram (.engram_delta)
//   - Builds a lightweight inverted index directly over the already-loaded `user_sam_tokens`
//     (zero extra .engram_delta format changes, minimal RAM overhead)
//   - Skips Polish & English stopwords, supports Polish stem prefixes + technical code boosting
//     (e.g. "3256", "SAE", "5W-30", "F7RTC")
//   - Deduplicates overlapping windows and enforces a strict <= 512 token budget
//   - Injects nothing (0 prefill overhead) for unrelated general questions!

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace n100 {

struct UserEngramChunkSlice {
    std::string doc_name;
    std::string text;
    int start_tok = 0;
    int end_tok = 0;
};

struct UserEngramInjectResult {
    std::string formatted_block;
    std::vector<UserEngramChunkSlice> chunks;
    int num_chunks = 0;
    int total_tokens = 0;
    int window_tokens = 0;
    double top_score = 0.0;
};

class UserEngramContextIndex {
public:
    bool ready() const noexcept { return !sam_tokens_.empty() && !postings_.empty(); }
    int num_windows() const noexcept { return n_windows_; }
    const std::unordered_map<std::string, std::vector<int>> &postings() const noexcept { return postings_; }

    static int count_doc_windows(const std::vector<int> &positions) noexcept {
        int df = 0, last_w = -1;
        for (int pos : positions) {
            const int w = pos / 128;
            if (w != last_w) { ++df; last_w = w; }
        }
        return df;
    }

    void clear() {
        sam_tokens_.clear();
        postings_.clear();
        stem_postings_.clear();
        bracket_postings_.clear();
        newline_tok_flags_.clear();
        structured_tok_flags_.clear();
        n_windows_ = 1;
    }

    // Build inverted index over `tokens` using the engine's own `decode_fn(tok_id) -> std::string`.
    void build(const std::vector<int32_t> &tokens,
               const std::function<std::string(int32_t)> &decode_fn) {
        clear();
        if (tokens.empty()) return;
        sam_tokens_ = tokens;
        newline_tok_flags_.assign(tokens.size(), 0);
        structured_tok_flags_.assign(tokens.size(), 0);
        // Floor n_windows_ at 16 so small live-note files (/remember) still get healthy IDF (~2.2 for df=1)
        // while large documents (n_windows_ > 16) are completely unaffected.
        n_windows_ = std::max(16, static_cast<int>(tokens.size() / 128) + 1);

        // Reconstruct words AND numbered table markers like [1]..[60] across BPE subword pieces.
        std::string cur_word;
        int cur_tok_start = 0;
        bool in_bracket = false;
        int bracket_val = 0;
        int bracket_digits = 0;
        int bracket_tok_start = 0;

        auto flush_word = [&]() {
            if (cur_word.empty()) return;
            const std::string norm = normalize_word(cur_word);
            if (is_indexable(norm)) {
                auto &vec = postings_[norm];
                if (vec.empty() || vec.back() != cur_tok_start) vec.push_back(cur_tok_start);
                const std::string stem = utf8_stem_prefix(norm, 5);
                if (!stem.empty() && stem != norm) {
                    auto &svec = stem_postings_[stem];
                    if (svec.empty() || svec.back() != cur_tok_start) svec.push_back(cur_tok_start);
                }
            }
            cur_word.clear();
        };

        for (std::size_t i = 0; i < tokens.size(); ++i) {
            const std::string piece = decode_fn(tokens[i]);
            if (piece.find('\n') != std::string::npos) newline_tok_flags_[i] = 1;
            if (piece.find('|') != std::string::npos || piece.find("Str.") != std::string::npos ||
                piece.find("Tabela") != std::string::npos || piece.find("NOTATKA") != std::string::npos) {
                structured_tok_flags_[i] = 1;
            }
            for (unsigned char ch : piece) {
                // Track numbered table item tags [1]..[60] (e.g. "[8] Olej silnikowy" <-> "[8] Olio motore SAE 5W-30")
                if (ch == '[') {
                    in_bracket = true;
                    bracket_val = 0;
                    bracket_digits = 0;
                    bracket_tok_start = static_cast<int>(i);
                } else if (in_bracket) {
                    if (std::isdigit(ch) && bracket_digits < 2) {
                        bracket_val = bracket_val * 10 + static_cast<int>(ch - '0');
                        ++bracket_digits;
                    } else if (ch == ']' && bracket_digits > 0 && bracket_val >= 1 && bracket_val <= 60) {
                        auto &bvec = bracket_postings_[bracket_val];
                        if (bvec.empty() || bvec.back() != bracket_tok_start) bvec.push_back(bracket_tok_start);
                        in_bracket = false;
                    } else {
                        in_bracket = false;
                    }
                }

                if (is_word_byte(ch)) {
                    if (cur_word.empty()) cur_tok_start = static_cast<int>(i);
                    cur_word.push_back(static_cast<char>(ch));
                } else {
                    flush_word();
                }
            }
        }
        flush_word();
    }

    // Retrieve up to `max_chunks` non-overlapping, diversified asymmetric (20% pre / 80% post) windows.
    // Enforces:
    //   - IDF-weighted relevance >= `min_score` (default 4.5) AND >= 1 specific hit
    //   - Technical PL/EN/IT/DE synonym expansion (shared term_id so it never inflates coverage)
    //   - Minimum token gap `min_gap_tokens` (default = eff_win) between selected chunks for diversity!
    UserEngramInjectResult retrieve(
        const std::string &current_query,
        const std::vector<std::string> &recent_user_queries,
        const std::function<std::string(int32_t)> &decode_fn,
        int max_chunks = 3,
        int window_toks = 160,
        int max_total_tokens = 1024,
        double min_score = 4.5,
        int min_gap_tokens = -1,
        const std::string &doc_label = "",
        const std::unordered_map<std::string, int> *global_df = nullptr,
        int global_n_windows = 0) const {
        UserEngramInjectResult res;
        if (!ready() || max_chunks <= 0 || window_toks <= 0 || max_total_tokens <= 0) return res;

        // Enforce total token budget <= max_total_tokens (default 512)
        const int eff_chunks = std::min(max_chunks, std::max(1, max_total_tokens / std::max(32, window_toks)));
        const int eff_win = std::min(window_toks, max_total_tokens / eff_chunks);

        struct QTerm {
            std::string word;
            std::string stem;
            double weight;
            bool is_code;
            bool from_current;
        };

        std::unordered_map<std::string, QTerm> term_map;
        auto add_query_text = [&](const std::string &txt, double base_mult, bool is_cur) {
            std::vector<std::string> words = extract_words(txt);
            for (const std::string &w : words) {
                if (!is_indexable(w)) continue;
                const bool code = is_tech_code(w);
                const double w_mult = base_mult * (code ? 2.6 : 1.0);
                auto it = term_map.find(w);
                if (it == term_map.end()) {
                    term_map.emplace(w, QTerm{w, utf8_stem_prefix(w, 5), w_mult, code, is_cur});
                } else {
                    it->second.weight = std::max(it->second.weight, w_mult);
                    if (is_cur) it->second.from_current = true;
                }
            }
        };

        int cur_query_terms = 0;
        add_query_text(current_query, 1.0, true);
        cur_query_terms = static_cast<int>(term_map.size());
        // Include up to 2 most recent user turns with decayed weight for follow-up continuity ("a do modelu X?")
        const std::size_t hist_take = std::min<std::size_t>(recent_user_queries.size(), 2);
        for (std::size_t i = 0; i < hist_take; ++i) {
            const std::string &prev_q = recent_user_queries[recent_user_queries.size() - 1 - i];
            add_query_text(prev_q, (i == 0) ? 0.50 : 0.30, false);
        }

        if (term_map.empty()) return res;

        // Score coarse buckets of width `stride` across `sam_tokens_`
        const int stride = std::max(24, eff_win / 4);
        const int n_toks = static_cast<int>(sam_tokens_.size());
        const int n_bins = (n_toks + stride - 1) / stride;
        std::vector<double> bin_score(static_cast<std::size_t>(n_bins), 0.0);
        std::vector<int>    bin_unique_hits(static_cast<std::size_t>(n_bins), 0);
        std::vector<int>    bin_cur_hits(static_cast<std::size_t>(n_bins), 0);
        std::vector<int>    bin_cur_len3_hits(static_cast<std::size_t>(n_bins), 0);
        std::vector<int>    bin_code_hits(static_cast<std::size_t>(n_bins), 0);
        std::vector<int>    bin_cur_code_hits(static_cast<std::size_t>(n_bins), 0);
        std::vector<uint8_t> bin_has_specific(static_cast<std::size_t>(n_bins), 0);
        std::vector<int>    seen_bin(static_cast<std::size_t>(n_bins), -1);

        int term_id = 0;
        for (const auto &kv : term_map) {
            ++term_id;
            const QTerm &qt = kv.second;

            auto score_positions = [&](const std::vector<int> &positions, double match_scale, bool is_exact, const std::string &term_key) {
                if (positions.empty()) return;
                // Use library-wide IDF when available so rare terms in small `session_notes` keep full IDF weight!
                const int local_df = count_doc_windows(positions);
                int eff_df = local_df;
                int eff_nw = n_windows_;
                if (global_df && global_n_windows > n_windows_) {
                    eff_nw = global_n_windows;
                    auto it_g = global_df->find(term_key);
                    if (it_g != global_df->end()) eff_df = std::max(local_df, it_g->second);
                }
                if (!qt.is_code && eff_df > std::max(8, eff_nw * 3 / 5)) return;
                const double idf = std::log(1.0 + static_cast<double>(eff_nw) / (1.0 + static_cast<double>(eff_df)));
                const bool is_specific = qt.is_code || (is_exact && idf >= 2.2);
                const double contrib = qt.weight * match_scale * idf;
                if (contrib <= 0.0) return;

                for (int pos : positions) {
                    const int b = std::clamp(pos / stride, 0, n_bins - 1);
                    // Spread hit across immediate neighbor bins so words within the same window combine cleanly
                    for (int db = -1; db <= 1; ++db) {
                        const int nb = b + db;
                        if (nb < 0 || nb >= n_bins) continue;
                        if (seen_bin[static_cast<std::size_t>(nb)] == term_id) continue;
                        seen_bin[static_cast<std::size_t>(nb)] = term_id;
                        const double decay = (db == 0) ? 1.0 : 0.70;
                        bin_score[static_cast<std::size_t>(nb)] += contrib * decay;
                        bin_unique_hits[static_cast<std::size_t>(nb)] += 1;
                        if (qt.from_current) {
                            bin_cur_hits[static_cast<std::size_t>(nb)] += 1;
                            if (qt.word.size() >= 3) bin_cur_len3_hits[static_cast<std::size_t>(nb)] += 1;
                            if (qt.is_code) bin_cur_code_hits[static_cast<std::size_t>(nb)] += 1;
                        }
                        if (qt.is_code) bin_code_hits[static_cast<std::size_t>(nb)] += 1;
                        if (is_specific) bin_has_specific[static_cast<std::size_t>(nb)] = 1;
                    }
                }
            };

            auto it_exact = postings_.find(qt.word);
            if (it_exact != postings_.end()) {
                score_positions(it_exact->second, 1.0, true, qt.word);
            } else if (!qt.stem.empty()) {
                auto it_stem = stem_postings_.find(qt.stem);
                if (it_stem != stem_postings_.end()) {
                    score_positions(it_stem->second, 0.72, false, qt.word);
                }
            }

            // Technical PL/EN/IT/DE synonym expansion (shares the SAME `term_id` so it never double-counts
            // the same bin, while allowing Polish queries to directly hit English/Italian spec tables!)
            const auto &syns = lookup_tech_synonyms(qt.word, qt.stem);
            for (const char *syn_c : syns) {
                const std::string syn(syn_c);
                if (syn == qt.word) continue;
                auto it_syn = postings_.find(syn);
                if (it_syn != postings_.end()) {
                    score_positions(it_syn->second, 0.85, true, syn);
                } else {
                    const std::string sstem = utf8_stem_prefix(syn, 5);
                    if (!sstem.empty()) {
                        auto it_sstem = stem_postings_.find(sstem);
                        if (it_sstem != stem_postings_.end()) {
                            score_positions(it_sstem->second, 0.65, false, syn);
                        }
                    }
                }
            }
        }

        // Pass 2: Cross-table linking for multilingual numbered manuals ([1]..[60])!
        // Only triggered from bins that ALREADY pass `min_score` (prevents boosting unrelated queries!).
        if (!bracket_postings_.empty()) {
            std::vector<int> seed_bins;
            for (int b = 0; b < n_bins; ++b) {
                if (bin_has_specific[static_cast<std::size_t>(b)] &&
                    bin_score[static_cast<std::size_t>(b)] >= min_score) {
                    seed_bins.push_back(b);
                }
            }
            std::sort(seed_bins.begin(), seed_bins.end(), [&](int a, int b) {
                return bin_score[static_cast<std::size_t>(a)] > bin_score[static_cast<std::size_t>(b)];
            });
            if (seed_bins.size() > 3) seed_bins.resize(3);

            std::unordered_set<int> linked_nums;
            for (int sb : seed_bins) {
                const int lo = std::max(0, sb * stride - stride);
                const int hi = std::min(n_toks, (sb + 2) * stride);
                for (const auto &kv : bracket_postings_) {
                    const int num = kv.first;
                    if (linked_nums.count(num)) continue;
                    const auto &pos_vec = kv.second;
                    if (pos_vec.size() < 2) continue;
                    auto it_p = std::lower_bound(pos_vec.begin(), pos_vec.end(), lo);
                    if (it_p != pos_vec.end() && *it_p < hi) {
                        linked_nums.insert(num);
                    }
                }
            }

            if (!linked_nums.empty()) {
                for (int num : linked_nums) {
                    const auto it_bp = bracket_postings_.find(num);
                    if (it_bp == bracket_postings_.end()) continue;
                    std::unordered_set<int> boosted_bins;
                    for (int pos : it_bp->second) {
                        const int b = std::clamp(pos / stride, 0, n_bins - 1);
                        if (!boosted_bins.insert(b).second) continue;
                        const bool has_model_nearby =
                            (bin_code_hits[static_cast<std::size_t>(b)] > 0) ||
                            (b > 0 && bin_code_hits[static_cast<std::size_t>(b - 1)] > 0) ||
                            (b > 1 && bin_code_hits[static_cast<std::size_t>(b - 2)] > 0) ||
                            (b + 1 < n_bins && bin_code_hits[static_cast<std::size_t>(b + 1)] > 0);
                        if (has_model_nearby) {
                            bin_score[static_cast<std::size_t>(b)] += 1.80;
                            bin_unique_hits[static_cast<std::size_t>(b)] += 1;
                            bin_has_specific[static_cast<std::size_t>(b)] = 1;
                        }
                    }
                }
            }
        }

        // Subtle structural boost (1.12x) for bins containing table rows ('|'), page headers, or live notes
        for (int b = 0; b < n_bins; ++b) {
            if (bin_score[static_cast<std::size_t>(b)] <= 0.0) continue;
            const int lo = b * stride;
            const int hi = std::min(n_toks, lo + stride);
            bool has_struct = false;
            for (int p = lo; p < hi; ++p) {
                if (structured_tok_flags_[static_cast<std::size_t>(p)]) { has_struct = true; break; }
            }
            if (has_struct) bin_score[static_cast<std::size_t>(b)] *= 1.12;
        }

        // Collect candidate bins passing strict IDF threshold (`score >= min_score` AND >= 1 specific term;
        // non-code windows also require >= 2 distinct matched terms AND >= 40% coverage of current query terms
        // so long unrelated C++/coding prompts with 2 accidental common words never trigger injection!)
        struct Cand {
            int bin;
            double score;
        };
        std::vector<Cand> cands;
        const int min_non_code_hits = std::max(2, (cur_query_terms + 1) / 2); // >= 50% coverage of current query terms
        for (int b = 0; b < n_bins; ++b) {
            const double sc = bin_score[static_cast<std::size_t>(b)];
            const bool specific = (bin_has_specific[static_cast<std::size_t>(b)] != 0);
            const bool has_cur = (bin_cur_hits[static_cast<std::size_t>(b)] > 0);
            // Require >= 2 unique >=3-char terms from the current query UNLESS a strict technical code
            // (e.g. F7RTC, 5W-30, 3256, KOD-7741) matched in the current query or as a short follow-up.
            const bool strict_code_ok =
                (bin_cur_code_hits[static_cast<std::size_t>(b)] > 0) ||
                (bin_code_hits[static_cast<std::size_t>(b)] > 0 && cur_query_terms <= 2);
            const bool enough_terms = strict_code_ok ||
                                      (bin_cur_len3_hits[static_cast<std::size_t>(b)] >= 2 &&
                                       bin_unique_hits[static_cast<std::size_t>(b)] >= min_non_code_hits);
            if (specific && has_cur && enough_terms && sc >= min_score) {
                cands.push_back({b, sc});
            }
        }
        if (cands.empty()) return res;

        std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) { return a.score > b.score; });

        // Select up to `eff_chunks` diversified, strictly non-overlapping ASYMMETRIC windows (20% pre / 80% post),
        // snapped to line boundaries so table rows are never sliced mid-value!
        const int pre_toks = eff_win / 5;
        const int eff_gap = (min_gap_tokens >= 0) ? min_gap_tokens : eff_win;
        struct ChosenWin {
            int start;
            int end;
            int anchor;
        };
        std::vector<ChosenWin> chosen_ranges;
        for (const auto &c : cands) {
            if (static_cast<int>(chosen_ranges.size()) >= eff_chunks) break;
            const int anchor = std::min(n_toks - 1, c.bin * stride);
            int start = std::max(0, anchor - pre_toks);
            int end   = std::min(n_toks, start + eff_win);
            // Snap start backward (up to 24 tokens) to previous line break so table rows stay intact
            for (int back = 0; back < 24 && start > 0; ++back) {
                if (newline_tok_flags_[static_cast<std::size_t>(start - 1)]) break;
                --start;
            }
            // Snap end forward (up to 24 tokens, staying within eff_win + 24) to finish the current table row
            for (int fwd = 0; fwd < 24 && end < n_toks; ++fwd) {
                if (newline_tok_flags_[static_cast<std::size_t>(end - 1)]) break;
                ++end;
            }
            if (end - start > eff_win) end = start + eff_win;
            bool too_close = false;
            for (const auto &r : chosen_ranges) {
                if (start < r.end + eff_gap && end + eff_gap > r.start) {
                    too_close = true;
                    break;
                }
            }
            if (too_close) continue;
            chosen_ranges.push_back({start, end, anchor});
            if (res.top_score < c.score) res.top_score = c.score;
        }
        if (chosen_ranges.empty()) return res;

        // Helper: find nearest `[Page N]` (or legacy `[Str. N]`) page marker at or before `anchor_pos`
        auto find_page_tag = [&](int anchor_pos) -> std::string {
            const int scan_lo = std::max(0, anchor_pos - 1500);
            std::string tail;
            tail.reserve(2048);
            for (int p = scan_lo; p < std::min(n_toks, anchor_pos + 32); ++p) {
                tail += decode_fn(sam_tokens_[static_cast<std::size_t>(p)]);
            }
            std::size_t k = tail.rfind("[Page ");
            if (k == std::string::npos) k = tail.rfind("[Str. ");
            if (k == std::string::npos) return "";
            const std::size_t cl = tail.find(']', k);
            if (cl == std::string::npos || cl - k > 16) return "";
            return tail.substr(k + 1, cl - k - 1); // e.g. "Page 14"
        };

        // Decode selected ranges in document order into a clean context block with optional source/page tag
        std::sort(chosen_ranges.begin(), chosen_ranges.end(),
                  [](const ChosenWin &a, const ChosenWin &b) { return a.start < b.start; });
        std::string out = "[USER-ENGRAM MEMORY]\n";
        int tot_toks = 0;
        for (std::size_t ci = 0; ci < chosen_ranges.size(); ++ci) {
            if (ci > 0) out += "\n---\n";
            const int s = chosen_ranges[ci].start;
            const int e = chosen_ranges[ci].end;
            const std::string pg = find_page_tag(chosen_ranges[ci].anchor);
            std::string chunk_body;
            if (!doc_label.empty() || !pg.empty()) {
                chunk_body += "[Source: ";
                if (!doc_label.empty()) chunk_body += doc_label;
                if (!doc_label.empty() && !pg.empty()) chunk_body += " | ";
                if (!pg.empty()) chunk_body += pg;
                chunk_body += "]\n";
            }
            tot_toks += (e - s);
            for (int p = s; p < e; ++p) {
                chunk_body += decode_fn(sam_tokens_[static_cast<std::size_t>(p)]);
            }
            out += chunk_body;
            res.chunks.push_back(UserEngramChunkSlice{doc_label, std::move(chunk_body), s, e});
        }
        out += "\n[/USER-ENGRAM MEMORY]";

        res.formatted_block = std::move(out);
        res.num_chunks = static_cast<int>(chosen_ranges.size());
        res.total_tokens = tot_toks;
        res.window_tokens = eff_win;
        return res;
    }

    // Decodes an explicit token range [start_tok, end_tok) (e.g. chosen by MoE Router Fingerprinting)
    // into the exact same `UserEngramInjectResult` format used by IDF and QSA-splice!
    UserEngramInjectResult extract_range(
        int start_tok, int end_tok,
        const std::function<std::string(int32_t)> &decode_fn,
        const std::string &doc_label,
        double score = 0.0) const {
        UserEngramInjectResult res;
        const int n_toks = static_cast<int>(sam_tokens_.size());
        if (n_toks <= 0) return res;
        const int s = std::clamp(start_tok, 0, n_toks);
        const int e = std::clamp(end_tok, s, n_toks);
        if (e <= s) return res;

        std::string chunk_body;
        if (!doc_label.empty()) chunk_body += "[Source: " + doc_label + "]\n";
        for (int p = s; p < e; ++p) chunk_body += decode_fn(sam_tokens_[static_cast<std::size_t>(p)]);

        res.formatted_block = "[USER-ENGRAM MEMORY]\n" + chunk_body + "\n[/USER-ENGRAM MEMORY]";
        res.chunks.push_back(UserEngramChunkSlice{doc_label, std::move(chunk_body), s, e});
        res.num_chunks = 1;
        res.total_tokens = e - s;
        res.window_tokens = e - s;
        res.top_score = score;
        return res;
    }

private:
    static bool is_word_byte(unsigned char c) noexcept {
        return std::isalnum(c) != 0 || c == '-' || c == '_' || c == '.' || c == '+' || c == '#' || c >= 0x80;
    }

    static bool has_digit(const std::string &s) noexcept {
        for (unsigned char c : s) if (std::isdigit(c)) return true;
        return false;
    }

    // Distinguish genuine technical codes (e.g. "5w-30", "f7rtc", "0.15", "3256", "st-3256")
    // from plain 1-3 digit everyday numbers ("10", "25", "30", "29") used in riddles or prose.
    static bool is_tech_code(const std::string &s) noexcept {
        bool has_dig = false, has_alpha = false, has_sep = false;
        for (unsigned char c : s) {
            if (std::isdigit(c)) has_dig = true;
            else if (std::isalpha(c) || c >= 0x80) has_alpha = true;
            else if (c == '-' || c == '.' || c == '_') has_sep = true;
        }
        if (has_dig && has_alpha) return true;                    // e.g. 5w-30, f7rtc, lc170fs, c++20, 3256p
        if (has_dig && has_sep && s.size() >= 3) return true;     // e.g. 0.15, 5-30
        if (has_dig && !has_alpha && s.size() >= 4) return true;  // e.g. 3256, 2026 (model numbers / years)
        if (has_alpha && s.size() >= 3 && s.find('-') != std::string::npos) return true;
        return false;
    }

    static std::string normalize_word(const std::string &raw) {
        std::string s = raw;
        // Trim leading/trailing punctuation (-, ., _)
        while (!s.empty() && (s.front() == '-' || s.front() == '.' || s.front() == '_')) s.erase(s.begin());
        while (!s.empty() && (s.back() == '-' || s.back() == '.' || s.back() == '_')) s.pop_back();
        for (char &c : s) {
            if (static_cast<unsigned char>(c) < 0x80) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        return s;
    }

    static std::string utf8_stem_prefix(const std::string &w, int max_chars) {
        int chars = 0;
        std::size_t byte_pos = 0;
        while (byte_pos < w.size() && chars < max_chars) {
            const unsigned char b = static_cast<unsigned char>(w[byte_pos]);
            std::size_t step = 1;
            if ((b & 0xE0u) == 0xC0u) step = 2;
            else if ((b & 0xF0u) == 0xE0u) step = 3;
            else if ((b & 0xF8u) == 0xF0u) step = 4;
            byte_pos = std::min(w.size(), byte_pos + step);
            ++chars;
        }
        return (chars >= max_chars && byte_pos < w.size()) ? w.substr(0, byte_pos) : "";
    }

    static bool is_stopword(const std::string &w) {
        static const std::unordered_set<std::string> STOP = {
            // Polish stopwords & generic prompt words
            "a", "aby", "albo", "ale", "bardzo", "bez", "bo", "by", "co", "czy", "dla", "do", "gdy", "go",
            "i", "ich", "ile", "instrukcja", "instrukcji", "ja", "jak", "jaka", "jaki", "jakie",
            "jest", "jesli", "jeśli", "już", "każdy", "kazdy", "kiedy", "kto", "lub", "ma", "mają", "mi", "mnie",
            "model", "modelu", "może", "można", "mozna", "na", "nad", "należy", "nalezy", "nam", "nie", "nim",
            "o", "od", "on", "ona", "one", "oni", "oraz", "po", "pod", "podaj", "poza", "przed", "przez", "przy",
            "się", "sie", "są", "sa", "ta", "tak", "tam", "te", "tego", "tej", "ten", "też", "to", "tu", "ty",
            "tylko", "u", "w", "we", "więc", "wiecej", "wszystkie", "z", "za", "ze", "że", "żeby", "napisz", "krótki",
            "krotki", "opisz", "powiedz", "wyjaśnij", "wyjasnij", "proszę", "prosze", "kod",
            // English stopwords & generic command words
            "the", "and", "for", "with", "that", "this", "from", "what", "which", "where",
            "when", "how", "are", "was", "were", "have", "has", "can", "should", "about",
            "into", "your", "manual", "model", "write", "code", "program", "script", "function",
            "example", "please", "give", "show", "make", "help", "test", "start"
        };
        return STOP.count(w) > 0;
    }

    static const std::vector<const char *> &lookup_tech_synonyms(const std::string &word, const std::string &stem) {
        static const std::vector<const char *> EMPTY;
        static const std::vector<std::vector<const char *>> GROUPS = {
            {"olej", "oleju", "olejowy", "oil", "olio", "lubricant", "sae", "smar"},
            {"świeca", "świecy", "swieca", "swiecy", "zapłonowa", "zaplonowa", "spark", "plug", "candela", "zundkerze"},
            {"paliwo", "paliwa", "benzyna", "fuel", "gasoline", "petrol", "carburante", "benzin"},
            {"moment", "dokręcania", "dokrecania", "torque", "coppia", "drehmoment"},
            {"ciśnienie", "cisnienie", "pressure", "pressione", "druck"},
            {"filtr", "filtra", "filter", "filtro"},
            {"akumulator", "bateria", "battery", "batteria", "akku"},
            {"bezpiecznik", "fuse", "fusibile", "sicherung"},
            {"napięcie", "napiecie", "voltage", "tensione", "spannung"},
            {"moc", "mocy", "power", "potenza", "leistung"},
            {"pojemność", "pojemnosc", "capacity", "capacita", "displacement", "cilindrata"},
            {"silnik", "silnika", "silnikowy", "engine", "motor", "motore"},
            {"temperatura", "temperature", "temp"},
            {"szczelina", "przerwa", "elektrod", "gap", "distanza", "abstand"},
            {"pasek", "paska", "belt", "cinghia", "riemen"},
            {"nóż", "noz", "ostrze", "wirnik", "blade", "auger", "lama", "coclea"},
            {"odśnieżarka", "odśnieżarki", "odśnieżarce", "odsniezarka", "odsniezarce", "snowblower", "spazzaneve", "fresa"},
            {"konserwacja", "serwis", "wymiana", "maintenance", "service", "manutenzione", "wartung"},
            {"awaria", "usterka", "fault", "troubleshooting", "guasto"}
        };
        for (const auto &g : GROUPS) {
            for (const char *term : g) {
                if (word == term) return g;
                if (!stem.empty()) {
                    const std::string ts = utf8_stem_prefix(std::string(term), 5);
                    if (!ts.empty() && ts == stem) return g;
                }
            }
        }
        return EMPTY;
    }

    static bool is_indexable(const std::string &w) {
        if (w.size() < 2) return false;
        if (has_digit(w)) return true; // Keep short codes like "5w", "48v", "x9"
        if (w.size() < 3) return false;
        return !is_stopword(w);
    }

    static std::vector<std::string> extract_words(const std::string &txt) {
        std::vector<std::string> out;
        auto push_norm = [&](const std::string &raw) {
            const std::string norm = normalize_word(raw);
            if (norm.empty()) return;
            out.push_back(norm);
            // Also emit >=3-digit numeric runs from mixed alphanumeric codes (e.g. "3256p" -> "3256", "st3256" -> "3256")
            // so compact model codes without spaces match spaced manual entries like "ST 3256 P".
            bool has_alpha = false;
            for (unsigned char c : norm) {
                if (std::isalpha(c)) { has_alpha = true; break; }
            }
            if (has_alpha) {
                std::size_t i = 0;
                while (i < norm.size()) {
                    if (std::isdigit(static_cast<unsigned char>(norm[i]))) {
                        const std::size_t j = i;
                        while (i < norm.size() && std::isdigit(static_cast<unsigned char>(norm[i]))) ++i;
                        if (i - j >= 3 && (i - j) < norm.size()) {
                            out.push_back(norm.substr(j, i - j));
                        }
                    } else {
                        ++i;
                    }
                }
            }
        };
        std::string cur;
        for (unsigned char ch : txt) {
            if (is_word_byte(ch)) {
                cur.push_back(static_cast<char>(ch));
            } else if (!cur.empty()) {
                push_norm(cur);
                cur.clear();
            }
        }
        if (!cur.empty()) push_norm(cur);
        return out;
    }

    std::vector<int32_t> sam_tokens_;
    std::vector<uint8_t> newline_tok_flags_;
    std::vector<uint8_t> structured_tok_flags_;
    std::unordered_map<std::string, std::vector<int>> postings_;
    std::unordered_map<std::string, std::vector<int>> stem_postings_;
    std::unordered_map<int, std::vector<int>> bracket_postings_;
    int n_windows_ = 1;
};

} // namespace n100
