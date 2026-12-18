#pragma once
// Experiment #4: Surprise-Delta Engram (Passive Auto-Learning Gate)
//   - Two-stage zero-overhead gate:
//       Stage 1 (Prefilter, <0.05 ms): filters out questions, commands, short chatter, secrets/PII,
//               and requires concrete declarative signals (numbers+units, tech codes, key=value / rules).
//       Stage 2 (Exact NLL Surprise Gate): evaluates mean & peak NLL (-log P(tok)) on user input tokens
//               during prefill (ONLY when Stage 1 passed -> 0.00 ms overhead on normal questions!).
//   - Deduplicates against existing [manual] and [auto] notes & enforces hard per-session save cap.

#include "user_engram_context.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <string>
#include <unordered_set>
#include <vector>

namespace n100 {

struct PrefillSurpriseSlice {
    int rel_start = 0; // start index inside `toks[0..n_toks)` (inclusive)
    int rel_end   = 0; // end index inside `toks[0..n_toks)` (exclusive)
    int max_eval_tokens = 48;
    double sum_nll  = 0.0;
    double peak_nll = 0.0;
    int    count    = 0;

    double mean_nll() const noexcept {
        return (count > 0) ? (sum_nll / static_cast<double>(count)) : 0.0;
    }
};

struct SurpriseGateConfig {
    double min_mean_nll          = 2.20;
    double min_peak_nll          = 4.50;
    int    max_saves_per_session = 5;
    double max_dup_overlap       = 0.72;
    std::size_t min_chars        = 20;
    std::size_t max_chars        = 480;
};

struct SurpriseDecision {
    bool should_save = false;
    std::string cleaned_fact;
    std::string reject_reason;
    double mean_nll = 0.0;
    double peak_nll = 0.0;
};

inline std::string sanitize_auto_fact(const std::string &raw) {
    std::string out;
    out.reserve(std::min<std::size_t>(raw.size(), 256));
    bool prev_sp = true;
    for (unsigned char c : raw) {
        if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
            if (!prev_sp) { out.push_back(' '); prev_sp = true; }
        } else {
            out.push_back(static_cast<char>(c));
            prev_sp = false;
        }
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.size() > 240) {
        std::size_t cut = 240;
        while (cut > 180 && (static_cast<unsigned char>(out[cut]) & 0xC0u) == 0x80u) --cut;
        out.resize(cut);
        while (!out.empty() && out.back() == ' ') out.pop_back();
    }
    return out;
}

inline std::vector<std::string> surprise_tokenize_words(const std::string &txt) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&]() {
        while (!cur.empty() && (cur.front() == '-' || cur.front() == '.' || cur.front() == '_')) cur.erase(cur.begin());
        while (!cur.empty() && (cur.back() == '-' || cur.back() == '.' || cur.back() == '_')) cur.pop_back();
        if (!cur.empty()) {
            for (char &c : cur) {
                if (static_cast<unsigned char>(c) < 0x80) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            out.push_back(cur);
            cur.clear();
        }
    };
    for (unsigned char ch : txt) {
        if (std::isalnum(ch) != 0 || ch == '-' || ch == '_' || ch == '.' || ch == '/' || ch == ':' || ch == '=' || ch >= 0x80) {
            cur.push_back(static_cast<char>(ch));
        } else {
            flush();
        }
    }
    flush();
    return out;
}

inline bool surprise_contains_secret_or_pii(const std::string &lower_txt) {
    static const char *PATTERNS[] = {
        "haslo", "has\xC5\x82o", "password", "passwd", "api_key", "apikey", "secret_key",
        "bearer ", "sk-", "ghp_", "github_pat_", "private key", "pesel", "cvv", "pin:"
    };
    for (const char *pat : PATTERNS) {
        if (lower_txt.find(pat) != std::string::npos) return true;
    }
    return false;
}

inline bool surprise_is_tech_or_numeric_signal(const std::vector<std::string> &words, const std::string &cleaned) {
    static const std::unordered_set<std::string> UNITS = {
        "nm", "mm", "cm", "m", "km", "bar", "psi", "kpa", "mpa", "kw", "w", "v", "mv", "a", "ma",
        "hz", "khz", "mhz", "ghz", "kb", "mb", "gb", "tb", "kib", "mib", "gib", "ms", "s", "min",
        "kg", "g", "mg", "l", "ml", "rpm", "obr", "pln", "eur", "usd", "zl", "z\xC5\x82"
    };
    static const std::unordered_set<std::string> DECLARATIVE_CUES = {
        "wynosi", "ustawiamy", "uzywamy", "u\xC5\xBCywamy", "domyslnie", "domy\xC5\x9Blnie",
        "zawsze", "nigdy", "pamietaj", "pami\xC4\x99taj", "zapamietaj", "zapami\xC4\x99taj",
        "stosujemy", "wymaga", "pracuje", "posiada", "equals", "default", "always", "never", "remember"
    };

    bool has_number = false;
    bool has_unit = false;
    bool has_tech_code = false;
    bool has_decl_cue = false;

    for (const std::string &w : words) {
        bool dig = false, alpha = false, sep = false;
        for (unsigned char c : w) {
            if (std::isdigit(c)) dig = true;
            else if (std::isalpha(c) || c >= 0x80) alpha = true;
            else if (c == '-' || c == '.' || c == '_' || c == ':') sep = true;
        }
        if (dig) has_number = true;
        if (UNITS.count(w) > 0) has_unit = true;
        if (DECLARATIVE_CUES.count(w) > 0) has_decl_cue = true;
        if ((dig && alpha) || (dig && sep && w.size() >= 3) || (dig && !alpha && w.size() >= 4)) {
            has_tech_code = true;
        }
    }
    const bool has_kv = (cleaned.find('=') != std::string::npos) || (cleaned.find(": ") != std::string::npos);
    const bool has_deg_or_pct = (cleaned.find('%') != std::string::npos) ||
                                (cleaned.find("\xC2\xB0" "C") != std::string::npos);

    if (has_tech_code) return true;
    if (has_number && (has_unit || has_deg_or_pct || has_kv || has_decl_cue)) return true;
    if (has_kv && words.size() >= 4) return true;
    return false;
}

// Stage 1: Fast zero-LLM declarative prefilter (<0.05 ms)
inline bool passes_declarative_prefilter(const std::string &raw_user_text,
                                         const SurpriseGateConfig &cfg,
                                         std::string *cleaned_out = nullptr,
                                         std::string *reject_reason_out = nullptr) {
    const std::string cleaned = sanitize_auto_fact(raw_user_text);
    if (cleaned_out) *cleaned_out = cleaned;
    if (cleaned.empty() || cleaned[0] == '/') {
        if (reject_reason_out) *reject_reason_out = "command_or_empty";
        return false;
    }
    if (cleaned.size() < cfg.min_chars || cleaned.size() > cfg.max_chars) {
        if (reject_reason_out) *reject_reason_out = "length_out_of_range";
        return false;
    }

    std::string lower = cleaned;
    for (char &c : lower) {
        if (static_cast<unsigned char>(c) < 0x80) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (surprise_contains_secret_or_pii(lower)) {
        if (reject_reason_out) *reject_reason_out = "secret_or_pii_blocked";
        return false;
    }

    const auto words = surprise_tokenize_words(cleaned);
    if (words.size() < 4) {
        if (reject_reason_out) *reject_reason_out = "too_few_words";
        return false;
    }

    // Reject pure questions (trailing '?' without a preceding declarative sentence, or interrogative openers)
    const bool ends_q = (!cleaned.empty() && cleaned.back() == '?');
    const bool has_period_before_q = (cleaned.find(". ") != std::string::npos);
    if (ends_q && !has_period_before_q) {
        if (reject_reason_out) *reject_reason_out = "question_mark";
        return false;
    }
    static const std::unordered_set<std::string> Q_OPENERS = {
        "czy", "jaki", "jaka", "jakie", "ile", "gdzie", "kiedy", "dlaczego", "czemu", "co", "kto",
        "jak", "podaj", "opisz", "powiedz", "what", "how", "why", "where", "when", "who", "which",
        "can", "could", "tell", "give", "show", "help", "ok"
    };
    static const std::unordered_set<std::string> TASK_VERBS = {
        "write", "find", "fix", "debug", "explain", "describe", "outline", "define", "discuss",
        "create", "generate", "implement", "refactor",
        "translate", "summarize", "list", "compare", "calculate", "solve", "convert", "rewrite",
        "check", "review", "test", "run", "build", "make", "napisz", "wyjasnij", "wyja\xC5\x9Bnij",
        "przetlumacz", "przet\xC5\x82umacz", "znajdz", "znajd\xC5\xBA", "popraw", "zrob", "zr\xC3\xB3" "b", "policz"
    };
    if (!words.empty()) {
        const std::size_t vi = (words[0] == "please" || words[0] == "prosze" || words[0] == "prosz\xC4\x99") ? 1 : 0;
        if (vi < words.size() && TASK_VERBS.count(words[vi]) > 0) {
            if (reject_reason_out) *reject_reason_out = "imperative_task_prompt";
            return false;
        }
    }
    if (!words.empty() && Q_OPENERS.count(words[0]) > 0 && !has_period_before_q) {
        if (reject_reason_out) *reject_reason_out = "interrogative_opener";
        return false;
    }

    if (!surprise_is_tech_or_numeric_signal(words, cleaned)) {
        if (reject_reason_out) *reject_reason_out = "no_concrete_fact_signal";
        return false;
    }
    return true;
}

inline bool is_duplicate_auto_fact(const std::string &candidate,
                                   const std::vector<std::string> &existing_notes,
                                   double max_overlap = 0.72) {
    if (existing_notes.empty()) return false;
    auto make_set = [](const std::string &s) {
        std::unordered_set<std::string> st;
        for (const std::string &w : surprise_tokenize_words(s)) {
            if (w.size() >= 2) st.insert(w);
        }
        return st;
    };
    const auto cand_set = make_set(candidate);
    if (cand_set.empty()) return true;

    for (const std::string &ex : existing_notes) {
        const auto ex_set = make_set(ex);
        if (ex_set.empty()) continue;
        int common = 0;
        for (const std::string &w : cand_set) {
            if (ex_set.count(w) > 0) ++common;
        }
        const double ratio = static_cast<double>(common) / static_cast<double>(cand_set.size());
        if (ratio >= max_overlap) return true;
    }
    return false;
}

class SurpriseGateSession {
public:
    SurpriseGateConfig cfg;
    int saves_this_session = 0;

    void reset_session_cap() noexcept { saves_this_session = 0; }
    bool cap_reached() const noexcept { return saves_this_session >= cfg.max_saves_per_session; }

    SurpriseDecision evaluate_and_commit_slot(const std::string &raw_user_text,
                                              double mean_nll, double peak_nll, int eval_count,
                                              const std::vector<std::string> &existing_notes) {
        SurpriseDecision dec;
        dec.mean_nll = mean_nll;
        dec.peak_nll = peak_nll;

        if (cap_reached()) {
            dec.reject_reason = "session_cap_reached";
            return dec;
        }
        if (!passes_declarative_prefilter(raw_user_text, cfg, &dec.cleaned_fact, &dec.reject_reason)) {
            return dec;
        }
        if (eval_count <= 0) {
            dec.reject_reason = "no_nll_samples";
            return dec;
        }
        if (mean_nll < cfg.min_mean_nll && peak_nll < cfg.min_peak_nll) {
            dec.reject_reason = "below_surprise_threshold";
            return dec;
        }
        if (is_duplicate_auto_fact(dec.cleaned_fact, existing_notes, cfg.max_dup_overlap)) {
            dec.reject_reason = "duplicate_fact";
            return dec;
        }
        dec.should_save = true;
        ++saves_this_session;
        return dec;
    }
};

} // namespace n100
