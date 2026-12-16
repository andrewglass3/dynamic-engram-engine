#pragma once
// Wave 9A: Zero-RAM Suffix / N-gram Prompt+Generation Lookup Speculator.
// Searches token_history from most recent to oldest for the longest suffix match
// (>= min_match tokens) and proposes up to max_out continuation tokens in microseconds.
// Strictly lossless when verified by the trunk model.

#include <algorithm>
#include <cstdint>

namespace n100 {

inline int qwen4_suffix_lookup(
    const int32_t *history, int hist_len,
    const int32_t *query_tail, int query_len,
    int max_out, int32_t *out_toks,
    int min_match = 3, int max_ngram = 12,
    int *out_match_len = nullptr) noexcept {
    if (out_match_len) *out_match_len = 0;
    if (!history || !query_tail || !out_toks || max_out <= 0) return 0;
    const int max_n = std::min(max_ngram, query_len);
    if (hist_len < min_match + 1 || max_n < min_match) return 0;

    // Limit scan window to last 16K tokens to keep lookup strictly < 50 us even at 64K ctx.
    const int scan_start = std::max(0, hist_len - 16384);
    const int32_t last_q = query_tail[query_len - 1];

    int best_len = 0;
    int best_end = -1; // index in history matching query_tail[query_len - 1]

    // Search backwards so most recent match (e.g. inside <think> or active section) wins ties.
    for (int i = hist_len - 2; i >= scan_start + min_match - 1; --i) {
        if (history[i] != last_q) continue;
        int m = 1;
        const int lim = std::min(max_n, i - scan_start + 1);
        while (m < lim && history[i - m] == query_tail[query_len - 1 - m]) {
            ++m;
        }
        if (m >= min_match && m > best_len) {
            best_len = m;
            best_end = i;
            if (best_len == max_n) break; // longest possible match found
        }
    }

    if (best_end < 0) return 0;
    if (out_match_len) *out_match_len = best_len;
    const int avail = std::min(max_out, hist_len - 1 - best_end);
    for (int k = 0; k < avail; ++k) {
        out_toks[k] = history[best_end + 1 + k];
    }
    return avail;
}

} // namespace n100
