#pragma once
// Zero-Prefill QSA KV-Splice (v0.6-qsa-kv-splice):
//   - Companion NVMe cache `<name>.qsa_kv` storing 10L QSA INT8 KV blocks (~10.08 KiB/tok)
//     in position-agnostic pre-RoPE form (K unrotated back to pos=0; V position-invariant).
//   - Append-only record format -> O(1) lazy cache writes and 0 B persistent RAM!
//   - Always applies exact partial NeoX RoPE phase shift (S1) at target position `dst_start`
//     for full safety across positions 0..16384.

#include "qwen4_moe_runtime.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace n100 {

static constexpr uint32_t QSA_KV_MAGIC   = 0x31564B51U; // "QKV1"
static constexpr uint32_t QSA_KV_VERSION = 1U;

struct __attribute__((packed)) QsaKvFileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t vocab_size;
    uint32_t n_gqa;
    uint32_t kv_heads;
    uint32_t hdim;
    uint32_t rope_dim;
    uint32_t reserved;
};

struct __attribute__((packed)) QsaKvRecHeader {
    uint64_t chunk_key;
    uint32_t n_toks;
    uint32_t payload_bytes;
};

struct QsaKvBlock {
    uint64_t chunk_key = 0;
    int n_gqa = 0;
    int n_toks = 0;
    std::vector<std::vector<int8_t>>   k_pre_rope;
    std::vector<std::vector<uint16_t>> k_scale;
    std::vector<std::vector<int8_t>>   v_data;
    std::vector<std::vector<uint16_t>> v_scale;

    std::size_t payload_bytes() const noexcept {
        std::size_t b = 0;
        for (int g = 0; g < n_gqa; ++g) {
            b += k_pre_rope[static_cast<std::size_t>(g)].size() * sizeof(int8_t);
            b += k_scale[static_cast<std::size_t>(g)].size()    * sizeof(uint16_t);
            b += v_data[static_cast<std::size_t>(g)].size()     * sizeof(int8_t);
            b += v_scale[static_cast<std::size_t>(g)].size()    * sizeof(uint16_t);
        }
        return b;
    }
};

inline std::string qsa_kv_companion_path(const std::string &engram_delta_path) {
    std::filesystem::path p(engram_delta_path);
    p.replace_extension(".qsa_kv");
    return p.string();
}

inline uint64_t qsa_kv_hash_key(const std::string &s) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

inline void qsa_kv_unapply_rope_neox(const Qwen4MoeRuntime &rt, float *x, int n_heads, int hdim, int pos) noexcept {
    constexpr int HALF = Qwen4MoeRuntime::ROPE_DIM / 2;
    const float *cs = rt.rope_cos.data() + static_cast<std::size_t>(pos) * HALF;
    const float *sn = rt.rope_sin.data() + static_cast<std::size_t>(pos) * HALF;
    for (int h = 0; h < n_heads; ++h) {
        float *xh = x + static_cast<std::size_t>(h) * static_cast<std::size_t>(hdim);
        for (int i = 0; i < HALF; ++i) {
            const float x0 = xh[i], x1 = xh[i + HALF];
            xh[i]        =  x0 * cs[i] + x1 * sn[i];
            xh[i + HALF] = -x0 * sn[i] + x1 * cs[i];
        }
    }
}

inline QsaKvBlock qsa_kv_extract_pre_rope(const Qwen4MoeRuntime &rt, int src_start, int n_toks, uint64_t chunk_key) {
    QsaKvBlock blk;
    blk.chunk_key = chunk_key;
    blk.n_gqa = static_cast<int>(rt.k_cache.size());
    blk.n_toks = n_toks;
    blk.k_pre_rope.resize(static_cast<std::size_t>(blk.n_gqa));
    blk.k_scale.resize(static_cast<std::size_t>(blk.n_gqa));
    blk.v_data.resize(static_cast<std::size_t>(blk.n_gqa));
    blk.v_scale.resize(static_cast<std::size_t>(blk.n_gqa));

    constexpr int KVH  = Qwen4MoeRuntime::GQA_KV_HEADS;
    constexpr int HDIM = Qwen4MoeRuntime::GQA_HDIM;

    for (int g = 0; g < blk.n_gqa; ++g) {
        auto &kp = blk.k_pre_rope[static_cast<std::size_t>(g)];
        auto &ks = blk.k_scale[static_cast<std::size_t>(g)];
        auto &vd = blk.v_data[static_cast<std::size_t>(g)];
        auto &vs = blk.v_scale[static_cast<std::size_t>(g)];
        kp.resize(static_cast<std::size_t>(n_toks) * KVH * HDIM);
        ks.resize(static_cast<std::size_t>(n_toks) * KVH);
        vd.resize(static_cast<std::size_t>(n_toks) * KVH * HDIM);
        vs.resize(static_cast<std::size_t>(n_toks) * KVH);

        const int8_t   *src_kc = rt.k_cache[static_cast<std::size_t>(g)].data();
        const uint16_t *src_ks = rt.k_scale[static_cast<std::size_t>(g)].data();
        const int8_t   *src_vc = rt.v_cache[static_cast<std::size_t>(g)].data();
        const uint16_t *src_vs = rt.v_scale[static_cast<std::size_t>(g)].data();

        const std::size_t v_off = static_cast<std::size_t>(src_start) * KVH;
        std::memcpy(vd.data(), src_vc + v_off * HDIM, vd.size() * sizeof(int8_t));
        std::memcpy(vs.data(), src_vs + v_off,        vs.size() * sizeof(uint16_t));

        alignas(32) float k_f32[KVH * HDIM];
        for (int j = 0; j < n_toks; ++j) {
            const int orig_pos = src_start + j;
            for (int h = 0; h < KVH; ++h) {
                const std::size_t sslot = static_cast<std::size_t>(orig_pos) * KVH + static_cast<std::size_t>(h);
                const float sc = gguf_f16_to_f32(src_ks[sslot]);
                const int8_t *sr = src_kc + sslot * HDIM;
                float *dr = k_f32 + static_cast<std::size_t>(h) * HDIM;
                for (int d = 0; d < HDIM; ++d) dr[d] = static_cast<float>(sr[d]) * sc;
            }
            qsa_kv_unapply_rope_neox(rt, k_f32, KVH, HDIM, orig_pos);
            for (int h = 0; h < KVH; ++h) {
                const std::size_t dslot = static_cast<std::size_t>(j) * KVH + static_cast<std::size_t>(h);
                q4_quantize_kv_head_i8(k_f32 + static_cast<std::size_t>(h) * HDIM,
                                       kp.data() + dslot * HDIM, &ks[dslot], HDIM);
            }
        }
    }
    return blk;
}

// Always applies exact partial NeoX RoPE phase shift (S1) at target position `dst_start`
inline bool qsa_kv_splice_with_rope(Qwen4MoeRuntime &rt, const QsaKvBlock &blk, int dst_start) {
    if (dst_start < 0 || blk.n_toks < 0 ||
        dst_start > rt.max_seq_len - blk.n_toks ||
        blk.n_gqa != static_cast<int>(rt.k_cache.size())) {
        return false;
    }
    constexpr int KVH  = Qwen4MoeRuntime::GQA_KV_HEADS;
    constexpr int HDIM = Qwen4MoeRuntime::GQA_HDIM;

    for (int g = 0; g < blk.n_gqa; ++g) {
        const auto &kp = blk.k_pre_rope[static_cast<std::size_t>(g)];
        const auto &ks = blk.k_scale[static_cast<std::size_t>(g)];
        const auto &vd = blk.v_data[static_cast<std::size_t>(g)];
        const auto &vs = blk.v_scale[static_cast<std::size_t>(g)];

        int8_t   *dst_kc = rt.k_cache[static_cast<std::size_t>(g)].data();
        uint16_t *dst_ks = rt.k_scale[static_cast<std::size_t>(g)].data();
        int8_t   *dst_vc = rt.v_cache[static_cast<std::size_t>(g)].data();
        uint16_t *dst_vs = rt.v_scale[static_cast<std::size_t>(g)].data();

        const std::size_t dst_slot0 = static_cast<std::size_t>(dst_start) * KVH;
        std::memcpy(dst_vc + dst_slot0 * HDIM, vd.data(), vd.size() * sizeof(int8_t));
        std::memcpy(dst_vs + dst_slot0,        vs.data(), vs.size() * sizeof(uint16_t));

        alignas(32) float k_f32[KVH * HDIM];
        for (int j = 0; j < blk.n_toks; ++j) {
            const int target_pos = dst_start + j;
            for (int h = 0; h < KVH; ++h) {
                const std::size_t sslot = static_cast<std::size_t>(j) * KVH + static_cast<std::size_t>(h);
                const float sc = gguf_f16_to_f32(ks[sslot]);
                const int8_t *sr = kp.data() + sslot * HDIM;
                float *dr = k_f32 + static_cast<std::size_t>(h) * HDIM;
                for (int d = 0; d < HDIM; ++d) dr[d] = static_cast<float>(sr[d]) * sc;
            }
            rt.apply_partial_rope_neox(k_f32, KVH, HDIM, target_pos);
            for (int h = 0; h < KVH; ++h) {
                const std::size_t dslot = static_cast<std::size_t>(target_pos) * KVH + static_cast<std::size_t>(h);
                q4_quantize_kv_head_i8(k_f32 + static_cast<std::size_t>(h) * HDIM,
                                       dst_kc + dslot * HDIM, &dst_ks[dslot], HDIM);
            }
        }
    }
    return true;
}

inline bool qsa_kv_header_matches(const QsaKvFileHeader &hdr, uint32_t vocab_size, uint32_t n_gqa) noexcept {
    return hdr.magic == QSA_KV_MAGIC &&
           hdr.version == QSA_KV_VERSION &&
           hdr.vocab_size == vocab_size &&
           hdr.n_gqa == n_gqa &&
           hdr.kv_heads == static_cast<uint32_t>(Qwen4MoeRuntime::GQA_KV_HEADS) &&
           hdr.hdim == static_cast<uint32_t>(Qwen4MoeRuntime::GQA_HDIM) &&
           hdr.rope_dim == static_cast<uint32_t>(Qwen4MoeRuntime::ROPE_DIM);
}

// Loads a single chunk on demand from `<name>.qsa_kv` (0 B persistent RAM; skips non-matching payloads via seekg)
inline bool qsa_kv_load_chunk(const std::string &path, uint64_t chunk_key, int expected_toks,
                              uint32_t vocab_size, uint32_t n_gqa, QsaKvBlock &out_blk) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    QsaKvFileHeader fhdr{};
    f.read(reinterpret_cast<char *>(&fhdr), sizeof(fhdr));
    if (!f || !qsa_kv_header_matches(fhdr, vocab_size, n_gqa)) return false;

    constexpr int KVH  = Qwen4MoeRuntime::GQA_KV_HEADS;
    constexpr int HDIM = Qwen4MoeRuntime::GQA_HDIM;

    while (f) {
        QsaKvRecHeader rh{};
        f.read(reinterpret_cast<char *>(&rh), sizeof(rh));
        if (!f) break;
        if (rh.chunk_key == chunk_key && static_cast<int>(rh.n_toks) == expected_toks) {
            const std::size_t k_cnt = static_cast<std::size_t>(rh.n_toks) * KVH * HDIM;
            const std::size_t s_cnt = static_cast<std::size_t>(rh.n_toks) * KVH;
            const std::size_t exp_bytes = static_cast<std::size_t>(n_gqa) *
                (k_cnt * sizeof(int8_t) * 2 + s_cnt * sizeof(uint16_t) * 2);
            if (rh.payload_bytes != exp_bytes) return false;

            out_blk.chunk_key = rh.chunk_key;
            out_blk.n_gqa = static_cast<int>(n_gqa);
            out_blk.n_toks = static_cast<int>(rh.n_toks);
            out_blk.k_pre_rope.resize(n_gqa);
            out_blk.k_scale.resize(n_gqa);
            out_blk.v_data.resize(n_gqa);
            out_blk.v_scale.resize(n_gqa);
            for (uint32_t g = 0; g < n_gqa; ++g) {
                out_blk.k_pre_rope[g].resize(k_cnt);
                out_blk.k_scale[g].resize(s_cnt);
                out_blk.v_data[g].resize(k_cnt);
                out_blk.v_scale[g].resize(s_cnt);
                f.read(reinterpret_cast<char *>(out_blk.k_pre_rope[g].data()), static_cast<std::streamsize>(k_cnt * sizeof(int8_t)));
                f.read(reinterpret_cast<char *>(out_blk.k_scale[g].data()),    static_cast<std::streamsize>(s_cnt * sizeof(uint16_t)));
                f.read(reinterpret_cast<char *>(out_blk.v_data[g].data()),     static_cast<std::streamsize>(k_cnt * sizeof(int8_t)));
                f.read(reinterpret_cast<char *>(out_blk.v_scale[g].data()),    static_cast<std::streamsize>(s_cnt * sizeof(uint16_t)));
            }
            return static_cast<bool>(f);
        }
        f.seekg(static_cast<std::streamoff>(rh.payload_bytes), std::ios::cur);
    }
    return false;
}

// Appends a single chunk to `<name>.qsa_kv` (creates/recreates file if missing or model-version mismatch)
inline bool qsa_kv_append_chunk(const std::string &path, const QsaKvBlock &blk, uint32_t vocab_size) {
    if (blk.n_gqa <= 0 || blk.n_toks <= 0) return false;
    bool need_header = true;
    std::error_code ec;
    if (std::filesystem::exists(path, ec)) {
        std::ifstream fin(path, std::ios::binary);
        QsaKvFileHeader fhdr{};
        fin.read(reinterpret_cast<char *>(&fhdr), sizeof(fhdr));
        if (fin && qsa_kv_header_matches(fhdr, vocab_size, static_cast<uint32_t>(blk.n_gqa))) {
            need_header = false;
            // Skip append if an identical (chunk_key, n_toks) record already exists (prevents unbounded duplicate bloat)
            while (fin) {
                QsaKvRecHeader er{};
                fin.read(reinterpret_cast<char *>(&er), sizeof(er));
                if (!fin) break;
                if (er.chunk_key == blk.chunk_key && static_cast<int>(er.n_toks) == blk.n_toks) {
                    return true;
                }
                fin.seekg(static_cast<std::streamoff>(er.payload_bytes), std::ios::cur);
            }
        }
    }

    std::ofstream f(path, std::ios::binary | (need_header ? std::ios::trunc : std::ios::app));
    if (!f) return false;
    if (need_header) {
        QsaKvFileHeader fhdr{};
        fhdr.magic      = QSA_KV_MAGIC;
        fhdr.version    = QSA_KV_VERSION;
        fhdr.vocab_size = vocab_size;
        fhdr.n_gqa      = static_cast<uint32_t>(blk.n_gqa);
        fhdr.kv_heads   = static_cast<uint32_t>(Qwen4MoeRuntime::GQA_KV_HEADS);
        fhdr.hdim       = static_cast<uint32_t>(Qwen4MoeRuntime::GQA_HDIM);
        fhdr.rope_dim   = static_cast<uint32_t>(Qwen4MoeRuntime::ROPE_DIM);
        f.write(reinterpret_cast<const char *>(&fhdr), sizeof(fhdr));
    }

    QsaKvRecHeader rh{};
    rh.chunk_key     = blk.chunk_key;
    rh.n_toks        = static_cast<uint32_t>(blk.n_toks);
    rh.payload_bytes = static_cast<uint32_t>(blk.payload_bytes());
    f.write(reinterpret_cast<const char *>(&rh), sizeof(rh));
    for (int g = 0; g < blk.n_gqa; ++g) {
        const auto ug = static_cast<std::size_t>(g);
        f.write(reinterpret_cast<const char *>(blk.k_pre_rope[ug].data()), static_cast<std::streamsize>(blk.k_pre_rope[ug].size() * sizeof(int8_t)));
        f.write(reinterpret_cast<const char *>(blk.k_scale[ug].data()),    static_cast<std::streamsize>(blk.k_scale[ug].size()    * sizeof(uint16_t)));
        f.write(reinterpret_cast<const char *>(blk.v_data[ug].data()),     static_cast<std::streamsize>(blk.v_data[ug].size()     * sizeof(int8_t)));
        f.write(reinterpret_cast<const char *>(blk.v_scale[ug].data()),    static_cast<std::streamsize>(blk.v_scale[ug].size()    * sizeof(uint16_t)));
    }
    return static_cast<bool>(f);
}

} // namespace n100
