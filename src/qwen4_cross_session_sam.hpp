#pragma once
// Experiment #6: Cross-Session & Engram-Seeded SAM Corpus (v0.7-cross-sam)
//   - Persistent ring-buffer of accepted assistant token sequences (<= 65,536 int32 = 256 KiB on disk & RAM)
//   - Saved ONLY once on clean exit (0 B SSD TBW during generation!)
//   - Sanitizes out any turn containing secrets/PII before recording
//   - Also provides fast multi-source suffix lookup:
//       1) Active conversation `token_history` (min_match = 4)
//       2) Active turn `UE-ctx` tokens (min_match = 3 — works even with Zero-Prefill QSA-splice!)
//       3) Active `.engram_delta` `sam_tokens` (min_match = 4)
//       4) Persistent Cross-Session SAM corpus (min_match = 4)
//       5) Static warm-start seed corpus (min_match = 4)

#include "qwen4_suffix_spec.hpp"
#include "user_engram_surprise.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace n100 {

static constexpr uint32_t CROSS_SAM_MAGIC   = 0x314D4153U; // "SAM1"
static constexpr uint32_t CROSS_SAM_VERSION = 1U;
static constexpr std::size_t CROSS_SAM_MAX_TOKENS = 65536; // 256 KiB hard cap

struct __attribute__((packed)) CrossSamHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t n_tokens;
};

inline std::string default_cross_sam_path() {
    const char *home = std::getenv("HOME");
    std::filesystem::path dir = home ? (std::filesystem::path(home) / ".cache" / "n100-engrams")
                                     : std::filesystem::path("/tmp/n100-engrams");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return (dir / "cross_session_sam.bin").string();
}

class CrossSessionSamCorpus {
public:
    std::vector<int32_t> tokens;
    bool dirty = false;

    bool load(const std::string &path, uint32_t vocab_size) {
        tokens.clear();
        dirty = false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        CrossSamHeader hdr{};
        f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!f || hdr.magic != CROSS_SAM_MAGIC || hdr.version != CROSS_SAM_VERSION ||
            hdr.vocab_size != vocab_size || hdr.n_tokens == 0 || hdr.n_tokens > CROSS_SAM_MAX_TOKENS) {
            return false;
        }
        tokens.resize(static_cast<std::size_t>(hdr.n_tokens));
        f.read(reinterpret_cast<char *>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
        if (!f) {
            tokens.clear();
            return false;
        }
        return true;
    }

    // Appends accepted assistant tokens in RAM (0 B disk I/O during chat; blocks secrets/PII)
    void append_turn(const std::vector<int32_t> &turn_toks, const std::string &plain_text, int32_t sep_tok = -1) {
        if (turn_toks.size() < 8) return;
        std::string lower = plain_text;
        for (char &c : lower) {
            if (static_cast<unsigned char>(c) < 0x80) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
        if (surprise_contains_secret_or_pii(lower)) return;

        if (!tokens.empty() && sep_tok >= 0) tokens.push_back(sep_tok);
        tokens.insert(tokens.end(), turn_toks.begin(), turn_toks.end());
        if (tokens.size() > CROSS_SAM_MAX_TOKENS) {
            const std::size_t drop = tokens.size() - CROSS_SAM_MAX_TOKENS;
            tokens.erase(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(drop));
        }
        dirty = true;
    }

    // Atomic save once on clean exit (0 B SSD TBW during generation!)
    bool save_if_dirty(const std::string &path, uint32_t vocab_size) {
        if (!dirty || tokens.empty()) return true;
        const std::string tmp_path = path + ".tmp";
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        CrossSamHeader hdr{};
        hdr.magic      = CROSS_SAM_MAGIC;
        hdr.version    = CROSS_SAM_VERSION;
        hdr.vocab_size = vocab_size;
        hdr.n_tokens   = static_cast<uint32_t>(tokens.size());
        f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char *>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int32_t)));
        f.close();
        if (!f) return false;
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        dirty = false;
        return true;
    }
};

// Unified multi-source SAM lookup prioritizing active history -> active UE-ctx -> .engram_delta -> cross-session -> static seed
inline int qwen4_multi_source_sam_lookup(
    const int32_t *hist_toks, int hist_len,
    const std::vector<int32_t> &active_ue_toks,
    const std::vector<int32_t> &engram_sam_toks,
    const std::vector<int32_t> &cross_session_toks,
    const std::vector<int32_t> &static_seed_toks,
    const int32_t *q_tail, int qlen, int max_ext,
    int32_t *suf_out, int *out_match_len, int *out_src_id = nullptr) noexcept {
    if (out_src_id) *out_src_id = 0;
    int match_len = 0;
    int n_suf = 0;

    // 1) Active conversation history (min_match = 4)
    if (hist_toks && hist_len >= 5) {
        n_suf = qwen4_suffix_lookup(hist_toks, hist_len, q_tail, qlen, max_ext, suf_out, 4, 12, &match_len);
        if (n_suf > 0) { if (out_match_len) *out_match_len = match_len; if (out_src_id) *out_src_id = 1; return n_suf; }
    }
    // 2) Active turn UE-ctx chunks (min_match = 3! Essential when QSA-splice bypassed token_history)
    if (active_ue_toks.size() >= 4) {
        n_suf = qwen4_suffix_lookup(active_ue_toks.data(), static_cast<int>(active_ue_toks.size()),
                                    q_tail, qlen, max_ext, suf_out, 3, 12, &match_len);
        if (n_suf > 0) { if (out_match_len) *out_match_len = match_len; if (out_src_id) *out_src_id = 2; return n_suf; }
    }
    // 3) Active .engram_delta SAM pool (min_match = 4)
    if (engram_sam_toks.size() >= 5) {
        n_suf = qwen4_suffix_lookup(engram_sam_toks.data(), static_cast<int>(engram_sam_toks.size()),
                                    q_tail, qlen, max_ext, suf_out, 4, 12, &match_len);
        if (n_suf > 0) { if (out_match_len) *out_match_len = match_len; if (out_src_id) *out_src_id = 3; return n_suf; }
    }
    // 4) Persistent Cross-Session SAM corpus (min_match = 4)
    if (cross_session_toks.size() >= 5) {
        n_suf = qwen4_suffix_lookup(cross_session_toks.data(), static_cast<int>(cross_session_toks.size()),
                                    q_tail, qlen, max_ext, suf_out, 4, 12, &match_len);
        if (n_suf > 0) { if (out_match_len) *out_match_len = match_len; if (out_src_id) *out_src_id = 4; return n_suf; }
    }
    // 5) Static warm-start seed corpus (min_match = 4)
    if (static_seed_toks.size() >= 5) {
        n_suf = qwen4_suffix_lookup(static_seed_toks.data(), static_cast<int>(static_seed_toks.size()),
                                    q_tail, qlen, max_ext, suf_out, 4, 12, &match_len);
        if (n_suf > 0) { if (out_match_len) *out_match_len = match_len; if (out_src_id) *out_src_id = 5; return n_suf; }
    }
    if (out_match_len) *out_match_len = 0;
    return 0;
}

// Compute effective suffix draft token count after Exp #6 EVICT confidence capping
// (match_len: 3->2, 4->3, 5->4, >=6->5 -> B=2..6). In SAM-only mode (no MTP blk.40),
// require at least 2 draft tokens (B>=3) so 1-token guesses do not pay batch snapshot overhead.
inline int qwen4_sam_only_batch_count(int n_suf, int match_len, bool sam_only_mode) noexcept {
    if (n_suf <= 0) return 0;
    const int evict_cap = (match_len <= 3) ? 2 : (match_len <= 4 ? 3 : (match_len <= 5 ? 4 : 5));
    const int capped = std::min(n_suf, evict_cap);
    if (sam_only_mode && capped < 2) return 0;
    return capped;
}

} // namespace n100
