#pragma once
// Experiment #8 Productionized: MoE Router Fingerprinting (Zero-Model Semantic & Cross-Lingual RAG)
//   - Stores ultra-compact 160-byte semantic signatures per document chunk in `<name>.moe_fp`
//     (20 mid-layers L12..L31 x Top-8 most activated experts uint8 = 160 B + 8 B token range = 168 B/chunk)
//   - 0 B extra model RAM, 0 extra forward passes during --ingest, < 0.05 ms lookup across 100+ chunks!
//   - Used as a 2-phase semantic fallback ONLY when fast keyword/IDF returns 0 hits.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace n100 {

static constexpr uint32_t MOE_FP_MAGIC   = 0x3150464DU; // "MFP1"
static constexpr uint32_t MOE_FP_VERSION = 1U;
static constexpr int MOE_FP_L_LO         = 12;
static constexpr int MOE_FP_L_HI         = 31;
static constexpr int MOE_FP_NL           = (MOE_FP_L_HI - MOE_FP_L_LO + 1); // 20 mid-layers
static constexpr int MOE_FP_TOP_M        = 8;                               // Top-8 experts/layer
static constexpr int MOE_FP_SIG_BYTES    = MOE_FP_NL * MOE_FP_TOP_M;        // 160 bytes/chunk

struct __attribute__((packed)) MoeFpFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t n_layers;
    uint32_t n_experts;
    uint32_t n_records;
    uint32_t reserved;
};

struct __attribute__((packed)) MoeFpRecord {
    int32_t start_tok;
    int32_t end_tok;
    uint8_t top_ids[MOE_FP_SIG_BYTES];
};

using MoeFpSig = std::array<uint8_t, MOE_FP_SIG_BYTES>;

inline std::string moe_fp_companion_path(const std::string &engram_delta_path) {
    std::filesystem::path p(engram_delta_path);
    p.replace_extension(".moe_fp");
    return p.string();
}

// Builds a 160-byte Top-8 signature from per-layer 256-expert activation counts across L12..L31.
// `bg_mean` (optional, 20*256 floats) suppresses universal grammar/punctuation experts when provided.
inline MoeFpSig moe_fp_build_signature(const std::array<std::array<uint32_t, 256>, 40> &layer_hits,
                                       int n_toks,
                                       const std::array<float, MOE_FP_NL * 256> *bg_mean = nullptr) {
    MoeFpSig sig{};
    const float inv_t = 1.0f / static_cast<float>(std::max(1, n_toks));
    int out_pos = 0;
    for (int l = MOE_FP_L_LO; l <= MOE_FP_L_HI; ++l) {
        const int li = l - MOE_FP_L_LO;
        std::array<std::pair<float, uint8_t>, 256> ranked;
        for (int e = 0; e < 256; ++e) {
            float val = std::log1p(static_cast<float>(layer_hits[static_cast<std::size_t>(l)][static_cast<std::size_t>(e)]) * inv_t * 8.0f);
            if (bg_mean) val -= (*bg_mean)[static_cast<std::size_t>(li * 256 + e)];
            ranked[static_cast<std::size_t>(e)] = {val, static_cast<uint8_t>(e)};
        }
        std::partial_sort(ranked.begin(), ranked.begin() + MOE_FP_TOP_M, ranked.end(),
                          [](const auto &a, const auto &b) { return a.first > b.first; });
        for (int k = 0; k < MOE_FP_TOP_M; ++k) {
            sig[static_cast<std::size_t>(out_pos++)] = ranked[static_cast<std::size_t>(k)].second;
        }
    }
    return sig;
}

// Fast overlap similarity in [0.0, 1.0] between two 160-byte signatures (< 0.5 us per pair)
inline float moe_fp_overlap_score(const uint8_t *a, const uint8_t *b) noexcept {
    int hits = 0;
    for (int l = 0; l < MOE_FP_NL; ++l) {
        const int base = l * MOE_FP_TOP_M;
        for (int i = 0; i < MOE_FP_TOP_M; ++i) {
            const uint8_t id = a[base + i];
            for (int j = 0; j < MOE_FP_TOP_M; ++j) {
                if (b[base + j] == id) { ++hits; break; }
            }
        }
    }
    return static_cast<float>(hits) / static_cast<float>(MOE_FP_SIG_BYTES);
}

class MoeFpIndex {
public:
    std::vector<MoeFpRecord> records;

    bool empty() const noexcept { return records.empty(); }
    void clear() { records.clear(); }

    bool load(const std::string &path) {
        records.clear();
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        MoeFpFileHeader hdr{};
        f.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
        if (!f || hdr.magic != MOE_FP_MAGIC || hdr.version != MOE_FP_VERSION ||
            hdr.n_layers != 40U || hdr.n_experts != 256U || hdr.n_records == 0 || hdr.n_records > 200000U) {
            return false;
        }
        records.resize(static_cast<std::size_t>(hdr.n_records));
        f.read(reinterpret_cast<char *>(records.data()),
               static_cast<std::streamsize>(records.size() * sizeof(MoeFpRecord)));
        if (!f) {
            records.clear();
            return false;
        }
        return true;
    }

    bool save_atomic(const std::string &path) const {
        if (records.empty()) return false;
        const std::string tmp_path = path + ".tmp";
        std::ofstream f(tmp_path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        MoeFpFileHeader hdr{};
        hdr.magic     = MOE_FP_MAGIC;
        hdr.version   = MOE_FP_VERSION;
        hdr.n_layers  = 40U;
        hdr.n_experts = 256U;
        hdr.n_records = static_cast<uint32_t>(records.size());
        f.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char *>(records.data()),
                static_cast<std::streamsize>(records.size() * sizeof(MoeFpRecord)));
        f.close();
        if (!f) return false;
        std::error_code ec;
        std::filesystem::rename(tmp_path, path, ec);
        if (ec) {
            std::filesystem::remove(tmp_path, ec);
            return false;
        }
        return true;
    }

    // Finds best matching chunk record for a query signature
    bool best_match(const MoeFpSig &query_sig, int &best_rec_idx, float &best_score) const noexcept {
        best_rec_idx = -1;
        best_score = 0.0f;
        for (std::size_t i = 0; i < records.size(); ++i) {
            const float s = moe_fp_overlap_score(query_sig.data(), records[i].top_ids);
            if (s > best_score) {
                best_score = s;
                best_rec_idx = static_cast<int>(i);
            }
        }
        return (best_rec_idx >= 0);
    }
};

inline bool moe_fp_append_record(const std::string &path, int32_t start_tok, int32_t end_tok, const MoeFpSig &sig) {
    MoeFpIndex idx;
    idx.load(path); // ok if missing
    // Replace if same token range already exists, else append
    for (auto &r : idx.records) {
        if (r.start_tok == start_tok && r.end_tok == end_tok) {
            std::memcpy(r.top_ids, sig.data(), MOE_FP_SIG_BYTES);
            return idx.save_atomic(path);
        }
    }
    MoeFpRecord rec{};
    rec.start_tok = start_tok;
    rec.end_tok   = end_tok;
    std::memcpy(rec.top_ids, sig.data(), MOE_FP_SIG_BYTES);
    idx.records.push_back(rec);
    return idx.save_atomic(path);
}

} // namespace n100
