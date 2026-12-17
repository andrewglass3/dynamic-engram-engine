#pragma once
// Dynamic User-Engram Multi-Document Library (--user-engram-dir + live /engram switching)
//   - Scans a directory of *.engram_delta files and keeps ONLY lightweight IDF indexes in RAM (< 1 MiB/doc)
//   - Only ONE active O_DIRECT + io_uring reader is open at a time inside Qwen4MoeRuntime (zero extra threads)
//   - Supports three live modes without restarting the 57B model:
//       AUTO   : automatically selects the best matching .engram_delta per turn via IDF score and switches io_uring in < 1 ms
//       PINNED : locks a specific document (/engram <name>)
//       OFF    : disables User-Engram cleanly (/engram off)

#include "user_engram_context.hpp"
#include "user_engram_delta.hpp"
#include "user_engram_moe_fp.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

namespace n100 {

enum class UserEngramLibMode { OFF, AUTO, PINNED };

struct UserEngramDocEntry {
    std::string name; // stem without .engram_delta
    std::string path;
    UserEngramHeader hdr{};
    std::size_t file_bytes = 0;
    UserEngramContextIndex ctx_index;
    MoeFpIndex moe_fp;
};

struct UserEngramRouteResult {
    UserEngramInjectResult inj;
    int doc_idx = -1; // index in library_.entries(), or -1 if no match / OFF
};

class UserEngramLibrary {
public:
    UserEngramLibMode mode = UserEngramLibMode::OFF;
    int pinned_idx = -1;
    int active_io_idx = -1;
    std::string source_dir;

    const std::vector<UserEngramDocEntry> &entries() const noexcept { return entries_; }
    bool empty() const noexcept { return entries_.empty(); }

    void clear() {
        entries_.clear();
        global_df_.clear();
        global_n_windows_ = 0;
        pinned_idx = -1;
        active_io_idx = -1;
        mode = UserEngramLibMode::OFF;
    }

    void rebuild_global_idf() {
        global_df_.clear();
        global_n_windows_ = 0;
        for (const auto &e : entries_) {
            if (!e.ctx_index.ready()) continue;
            global_n_windows_ += e.ctx_index.num_windows();
            for (const auto &kv : e.ctx_index.postings()) {
                global_df_[kv.first] += UserEngramContextIndex::count_doc_windows(kv.second);
            }
        }
    }

    int add_file(const std::string &path, const std::function<std::string(int32_t)> &decode_fn,
                 std::string *err_out = nullptr) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            if (err_out) *err_out = "Cannot open .engram_delta: " + path;
            return -1;
        }
        UserEngramHeader hdr{};
        f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!f || hdr.magic != USER_ENGRAM_MAGIC || hdr.version != USER_ENGRAM_VERSION ||
            hdr.d_model != USER_ENGRAM_D_MODEL || hdr.n_buckets == 0) {
            if (err_out) *err_out = "Invalid .engram_delta header: " + path;
            return -1;
        }

        std::vector<int32_t> sam_toks;
        if (hdr.n_sam_tokens > 0) {
            sam_toks.resize(hdr.n_sam_tokens);
            f.seekg(static_cast<std::streamoff>(hdr.sam_file_off));
            f.read(reinterpret_cast<char *>(sam_toks.data()),
                   static_cast<std::streamsize>(sam_toks.size() * sizeof(int32_t)));
        }
        std::error_code ec;
        const std::size_t fbytes = static_cast<std::size_t>(std::filesystem::file_size(path, ec));
        const std::filesystem::path fp(path);
        const std::string stem = fp.stem().string();

        // Avoid duplicates by canonical/exact path
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].path == path) {
                entries_[i].hdr = hdr;
                entries_[i].file_bytes = fbytes;
                entries_[i].ctx_index.build(sam_toks, decode_fn);
                entries_[i].moe_fp.load(moe_fp_companion_path(path));
                rebuild_global_idf();
                return static_cast<int>(i);
            }
        }

        UserEngramDocEntry entry;
        entry.name = stem;
        entry.path = path;
        entry.hdr = hdr;
        entry.file_bytes = fbytes;
        entry.ctx_index.build(sam_toks, decode_fn);
        entry.moe_fp.load(moe_fp_companion_path(path));
        entries_.push_back(std::move(entry));
        rebuild_global_idf();
        return static_cast<int>(entries_.size()) - 1;
    }

    bool remove_by_path(const std::string &path) {
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].path == path) {
                const int idx = static_cast<int>(i);
                entries_.erase(entries_.begin() + idx);
                if (pinned_idx == idx) { pinned_idx = -1; if (mode == UserEngramLibMode::PINNED) mode = entries_.empty() ? UserEngramLibMode::OFF : UserEngramLibMode::AUTO; }
                else if (pinned_idx > idx) --pinned_idx;
                if (active_io_idx == idx) active_io_idx = -1;
                else if (active_io_idx > idx) --active_io_idx;
                rebuild_global_idf();
                return true;
            }
        }
        return false;
    }

    int scan_directory(const std::string &dir_path, const std::function<std::string(int32_t)> &decode_fn) {
        source_dir = dir_path;
        std::error_code ec;
        if (!std::filesystem::exists(dir_path, ec) || !std::filesystem::is_directory(dir_path, ec)) {
            return 0;
        }
        std::vector<std::string> found;
        for (const auto &de : std::filesystem::directory_iterator(dir_path, ec)) {
            if (!de.is_regular_file()) continue;
            if (de.path().extension() == ".engram_delta") {
                found.push_back(de.path().string());
            }
        }
        std::sort(found.begin(), found.end());
        int loaded_cnt = 0;
        for (const std::string &p : found) {
            if (add_file(p, decode_fn) >= 0) ++loaded_cnt;
        }
        if (loaded_cnt > 0 && mode == UserEngramLibMode::OFF) {
            mode = UserEngramLibMode::AUTO;
        }
        return loaded_cnt;
    }

    int find_by_name(const std::string &query) const {
        if (query.empty()) return -1;
        auto to_low = [](std::string s) {
            for (char &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            return s;
        };
        const std::string q = to_low(query);
        // 1) Exact stem match
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (to_low(entries_[i].name) == q) return static_cast<int>(i);
        }
        // 2) Substring prefix/contains match
        for (std::size_t i = 0; i < entries_.size(); ++i) {
            if (to_low(entries_[i].name).find(q) != std::string::npos) return static_cast<int>(i);
        }
        return -1;
    }

    bool pin_by_name(const std::string &name) {
        const int idx = find_by_name(name);
        if (idx < 0) return false;
        pinned_idx = idx;
        mode = UserEngramLibMode::PINNED;
        return true;
    }

    void set_auto() {
        pinned_idx = -1;
        mode = entries_.empty() ? UserEngramLibMode::OFF : UserEngramLibMode::AUTO;
    }

    void set_off() {
        pinned_idx = -1;
        mode = UserEngramLibMode::OFF;
    }

    // Routes a query across the library (single pinned doc in PINNED mode, or best IDF match in AUTO mode).
    UserEngramRouteResult route_query(
        const std::string &current_query,
        const std::vector<std::string> &recent_user_queries,
        const std::function<std::string(int32_t)> &decode_fn,
        int max_chunks = 3,
        int window_toks = 160,
        int max_total_tokens = 1024,
        double min_score = 4.5,
        int min_gap_tokens = -1) const {
        UserEngramRouteResult out;
        if (mode == UserEngramLibMode::OFF || entries_.empty()) return out;

        if (mode == UserEngramLibMode::PINNED) {
            if (pinned_idx < 0 || static_cast<std::size_t>(pinned_idx) >= entries_.size()) return out;
            out.doc_idx = pinned_idx;
            if (max_chunks > 0 && entries_[static_cast<std::size_t>(pinned_idx)].ctx_index.ready()) {
                out.inj = entries_[static_cast<std::size_t>(pinned_idx)].ctx_index.retrieve(
                    current_query, recent_user_queries, decode_fn,
                    max_chunks, window_toks, max_total_tokens, min_score, min_gap_tokens,
                    entries_[static_cast<std::size_t>(pinned_idx)].name,
                    &global_df_, global_n_windows_);
            }
            return out;
        }

        // AUTO mode: evaluate every document with shared library-wide IDF!
        // Give user `session_notes` a 1.4x priority boost AND fuse 1 chunk from `session_notes`
        // with up to (max_chunks - 1) chunks from the best main manual whenever BOTH match!
        auto strip_outer_tags = [](const std::string &blk) -> std::string {
            const std::string open_t = "[USER-ENGRAM MEMORY]\n";
            const std::string close_t = "\n[/USER-ENGRAM MEMORY]";
            std::size_t a = (blk.rfind(open_t, 0) == 0) ? open_t.size() : 0;
            std::size_t b = blk.size();
            if (b >= close_t.size() && blk.compare(b - close_t.size(), close_t.size(), close_t) == 0) {
                b -= close_t.size();
            }
            return (b > a) ? blk.substr(a, b - a) : blk;
        };

        int notes_idx = -1;
        UserEngramInjectResult notes_res{};
        int best_main_idx = -1;
        double best_main_score = 0.0;
        UserEngramInjectResult best_main_res{};

        for (std::size_t i = 0; i < entries_.size(); ++i) {
            const auto &e = entries_[i];
            if (!e.ctx_index.ready()) continue;
            const bool is_manual = (e.name == "session_notes");
            const bool is_auto   = (e.name == "auto_learned");
            const bool is_notes  = (is_manual || is_auto);
            const int req_chunks = is_notes ? 1 : std::max(1, max_chunks);
            const auto r = e.ctx_index.retrieve(
                current_query, recent_user_queries, decode_fn,
                req_chunks, window_toks, max_total_tokens, min_score, min_gap_tokens,
                e.name, &global_df_, global_n_windows_);
            if (r.num_chunks <= 0) continue;

            if (is_notes) {
                if (notes_idx < 0) {
                    notes_idx = static_cast<int>(i);
                    notes_res = r;
                } else {
                    // Both session_notes and auto_learned matched: keep manual (or higher-scoring) in notes_idx
                    // and promote the other into best_main if no main document matched yet (enables full fusion!).
                    const bool cur_is_manual = (entries_[static_cast<std::size_t>(notes_idx)].name == "session_notes");
                    const bool take_new = (is_manual && !cur_is_manual) || (is_manual == cur_is_manual && r.top_score > notes_res.top_score);
                    if (take_new) {
                        if (best_main_idx < 0) { best_main_idx = notes_idx; best_main_res = notes_res; best_main_score = notes_res.top_score; }
                        notes_idx = static_cast<int>(i);
                        notes_res = r;
                    } else if (best_main_idx < 0) {
                        best_main_idx = static_cast<int>(i);
                        best_main_res = r;
                        best_main_score = r.top_score;
                    }
                }
            } else if (r.top_score > best_main_score) {
                best_main_score = r.top_score;
                best_main_idx = static_cast<int>(i);
                best_main_res = r;
            }
        }

        if (notes_idx >= 0 && best_main_idx >= 0) {
            // Hybrid fusion: 1 top user note chunk + up to (max_chunks - 1) chunks from the main manual!
            const int main_budget = std::max(window_toks, max_total_tokens - notes_res.total_tokens);
            const int main_chunks = std::max(1, max_chunks - 1);
            UserEngramInjectResult trimmed_main = best_main_res;
            if (max_chunks > 1 && best_main_res.num_chunks > main_chunks) {
                trimmed_main = entries_[static_cast<std::size_t>(best_main_idx)].ctx_index.retrieve(
                    current_query, recent_user_queries, decode_fn,
                    main_chunks, window_toks, main_budget, min_score, min_gap_tokens,
                    entries_[static_cast<std::size_t>(best_main_idx)].name,
                    &global_df_, global_n_windows_);
            }
            const bool notes_wins_io = (notes_res.top_score * 1.40 >= best_main_score);
            out.doc_idx = notes_wins_io ? notes_idx : best_main_idx;
            if (max_chunks > 0) {
                out.inj.formatted_block = "[USER-ENGRAM MEMORY]\n" +
                                          strip_outer_tags(notes_res.formatted_block) +
                                          "\n---\n" +
                                          strip_outer_tags(trimmed_main.formatted_block) +
                                          "\n[/USER-ENGRAM MEMORY]";
                out.inj.chunks = notes_res.chunks;
                out.inj.chunks.insert(out.inj.chunks.end(), trimmed_main.chunks.begin(), trimmed_main.chunks.end());
                out.inj.num_chunks = notes_res.num_chunks + trimmed_main.num_chunks;
                out.inj.total_tokens = notes_res.total_tokens + trimmed_main.total_tokens;
                out.inj.window_tokens = window_toks;
                out.inj.top_score = std::max(notes_res.top_score * 1.40, best_main_score);
            }
            return out;
        }
        if (notes_idx >= 0) {
            out.doc_idx = notes_idx;
            out.inj = (max_chunks > 0) ? notes_res : UserEngramInjectResult{};
            out.inj.top_score = notes_res.top_score * 1.40;
            return out;
        }
        if (best_main_idx >= 0) {
            out.doc_idx = best_main_idx;
            out.inj = (max_chunks > 0) ? best_main_res : UserEngramInjectResult{};
            return out;
        }
        return out;
    }

    bool has_any_moe_fp() const noexcept {
        for (const auto &e : entries_) {
            if (!e.moe_fp.empty()) return true;
        }
        return false;
    }

    void reload_moe_fp_for_path(const std::string &delta_path) {
        for (auto &e : entries_) {
            if (e.path == delta_path) {
                e.moe_fp.load(moe_fp_companion_path(delta_path));
                return;
            }
        }
    }

    // 2-Phase Semantic Fallback (Exp #8 + Exp #11D): routes a query using its 160-byte L12..L31 MoE router fingerprint
    // when fast keyword/IDF found 0 matches (e.g., cross-lingual EN->PL or zero-keyword paraphrases).
    // Returns up to `max_chunks` (default Top-2) non-overlapping chunks in descending score order ([#1, #2]).
    UserEngramRouteResult route_semantic_moe(
        const MoeFpSig &query_sig,
        const std::function<std::string(int32_t)> &decode_fn,
        float min_score = 0.28f,
        float *matched_score_out = nullptr,
        int max_chunks = 2) const {
        UserEngramRouteResult out;
        if (matched_score_out) *matched_score_out = 0.0f;
        if (mode == UserEngramLibMode::OFF || entries_.empty() || max_chunks <= 0) return out;

        struct MoeCand {
            float score = 0.0f;
            int doc_idx = -1;
            int rec_idx = -1;
        };
        std::vector<MoeCand> cands;

        auto eval_doc = [&](std::size_t idx) {
            const auto &e = entries_[idx];
            if (e.moe_fp.empty() || !e.ctx_index.ready()) return;
            for (std::size_t r = 0; r < e.moe_fp.records.size(); ++r) {
                const float s = moe_fp_overlap_score(query_sig.data(), e.moe_fp.records[r].top_ids);
                if (s > 0.0f) cands.push_back(MoeCand{s, static_cast<int>(idx), static_cast<int>(r)});
            }
        };

        if (mode == UserEngramLibMode::PINNED) {
            if (pinned_idx >= 0 && static_cast<std::size_t>(pinned_idx) < entries_.size()) {
                eval_doc(static_cast<std::size_t>(pinned_idx));
            }
        } else {
            for (std::size_t i = 0; i < entries_.size(); ++i) eval_doc(i);
        }

        if (cands.empty()) return out;
        std::sort(cands.begin(), cands.end(), [](const MoeCand &a, const MoeCand &b) {
            return a.score > b.score;
        });

        if (cands[0].score < min_score) return out;
        if (matched_score_out) *matched_score_out = cands[0].score;
        out.doc_idx = cands[0].doc_idx;

        const float sec_thresh = std::max(0.15f, min_score * 0.72f);
        std::vector<MoeCand> picked;
        for (const auto &c : cands) {
            if (static_cast<int>(picked.size()) >= max_chunks) break;
            if (!picked.empty() && c.score < sec_thresh) break;
            const auto &rec = entries_[static_cast<std::size_t>(c.doc_idx)].moe_fp.records[static_cast<std::size_t>(c.rec_idx)];
            bool overlaps = false;
            for (const auto &p : picked) {
                if (p.doc_idx != c.doc_idx) continue;
                const auto &prec = entries_[static_cast<std::size_t>(p.doc_idx)].moe_fp.records[static_cast<std::size_t>(p.rec_idx)];
                if (rec.start_tok < prec.end_tok && prec.start_tok < rec.end_tok) {
                    overlaps = true;
                    break;
                }
            }
            if (!overlaps) picked.push_back(c);
        }

        out.inj.top_score = static_cast<double>(cands[0].score);
        out.inj.formatted_block = "[USER-ENGRAM MEMORY]\n";
        for (const auto &p : picked) {
            const auto &doc = entries_[static_cast<std::size_t>(p.doc_idx)];
            const auto &rec = doc.moe_fp.records[static_cast<std::size_t>(p.rec_idx)];
            const auto one = doc.ctx_index.extract_range(rec.start_tok, rec.end_tok, decode_fn, doc.name, static_cast<double>(p.score));
            out.inj.total_tokens += one.total_tokens;
            if (out.inj.window_tokens == 0) out.inj.window_tokens = one.window_tokens;
            for (const auto &ch : one.chunks) {
                out.inj.chunks.push_back(ch);
                out.inj.formatted_block += "\n---\n[DOCUMENT: " + ch.doc_name + "]\n" + ch.text + "\n";
            }
        }
        out.inj.formatted_block += "\n[/USER-ENGRAM MEMORY]\n";
        out.inj.num_chunks = static_cast<int>(out.inj.chunks.size());
        return out;
    }

    const std::string &active_name() const {
        static const std::string NONE = "off";
        if (active_io_idx >= 0 && static_cast<std::size_t>(active_io_idx) < entries_.size()) {
            return entries_[static_cast<std::size_t>(active_io_idx)].name;
        }
        return NONE;
    }

private:
    std::vector<UserEngramDocEntry> entries_;
    std::unordered_map<std::string, int> global_df_;
    int global_n_windows_ = 0;
};

} // namespace n100
