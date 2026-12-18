#pragma once
// Built-in Qwen4-35B-A3B Multi-Token Prediction (MTP blk.40 / nextn) Draft Head for Intel N100!
//   - Follows exact upstream qwen4exp::graph_mtp specification:
//       h_norm = RMSNorm(h[8192], nextn.hnorm[8192])  [single RMS over all 8192!]
//       e_norm = RMSNorm(emb(next_tok)[2048], nextn.enorm[2048])
//       res_hc[c] = eh_proj * concat(e_norm, h_norm[c])  for c = 0..3
//       QSA Attention + MoE (8 routed + 1 shared) with 4-Branch Hyper-Connections
//       out_emb = nextn.hc_head_mix(res_hc) -> shared lm_head 1-bit FWHT sieve!
//   - All dense/HC/shared weights converted to exact Q8_0 at load (~55 MiB) for fast AVX-VNNI.
//   - Routed MoE experts (256 x 2.16 MiB Q5_K in GGUF) lazy-loaded via pread -> Q8_0 on first miss
//     into a bounded LRU RAM pool (default max 128 hot experts = 408 MiB, 0 startup penalty!).

#include "qwen4_kernels.hpp"
#include "qwen25_gguf_tokenizer.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <omp.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace n100 {

struct Qwen4MtpHead {
    static constexpr int D_MODEL      = 2048;
    static constexpr int HC_MULT      = 4;
    static constexpr int HC_DIM       = D_MODEL * HC_MULT; // 8192
    static constexpr int HC_LR        = 256;
    static constexpr int N_EXPERTS    = 256;
    static constexpr int TOP_K        = 8;
    static constexpr int MOE_INTER    = 512;
    static constexpr int GQA_Q_HEADS  = 16;
    static constexpr int GQA_KV_HEADS = 2;
    static constexpr int GQA_HDIM     = 256;
    static constexpr int ROPE_DIM     = 64;
    static constexpr int QSA_KPOOL    = 4;
    static constexpr int QSA_TOP_K    = 2048;
    static constexpr int QSA_IDX_H    = 4;
    static constexpr int QSA_IDX_DIM  = 128;

    bool loaded = false;
    int gguf_fd = -1;
    uint64_t gguf_data_base = 0;
    int max_seq_len = 2048;
    int kv_valid_start = 0; // Wave 8C: skip priming early prefix tokens while keeping blk.40 attention valid!
    float rms_eps = 1e-6f;
    const float *rope_cos = nullptr;
    const float *rope_sin = nullptr;

    // Pinned Q8_0 dense + HC + shared + router weights (~55 MiB total)
    std::vector<float>   hnorm, enorm;
    std::vector<uint8_t> eh_proj_q8; // [2048 x 4096] Q8_0

    std::vector<float>   hc_attn_norm, hc_ffn_norm, hc_head_norm;
    std::vector<uint8_t> hc_attn_di_q8, hc_attn_up_q8;
    std::vector<uint8_t> hc_ffn_di_q8,  hc_ffn_up_q8;
    std::vector<uint8_t> hc_head_dn_q8, hc_head_up_q8;

    std::vector<uint8_t> attn_q_q8, attn_k_q8, attn_v_q8, attn_o_q8;
    std::vector<float>   attn_q_norm, attn_k_norm;
    std::vector<float>   idx_q_norm, idx_k_norm;
    std::vector<uint8_t> idx_q_q8, idx_k_q8;

    std::vector<uint8_t> router_q8;
    std::vector<float>   shexp_gate_w;
    std::vector<uint8_t> sh_g_q8, sh_u_q8, sh_d_q8;

    // Wave 6B: Q4_0 AVX-VNNI for blk.40 lazy routed experts (1.69 MiB/expert vs 2.06 MiB Q5_K -> -95 MiB RAM & VNNI vpdpbusd!)
    uint64_t exp_g_off = 0, exp_u_off = 0, exp_d_off = 0;
    uint32_t t_exp_g = 13, t_exp_u = 13, t_exp_d = 13;
    std::size_t exp_g_stride = 0, exp_u_stride = 0, exp_d_stride = 0;
    static constexpr std::size_t Q4_G_BYTES = static_cast<std::size_t>(MOE_INTER) * (D_MODEL / 32) * Q4_0_BLOCK_BYTES;
    static constexpr std::size_t Q4_U_BYTES = Q4_G_BYTES;
    static constexpr std::size_t Q4_D_BYTES = static_cast<std::size_t>(D_MODEL) * (MOE_INTER / 32) * Q4_0_BLOCK_BYTES;
    static constexpr std::size_t Q4_EXP_BYTES = Q4_G_BYTES + Q4_U_BYTES + Q4_D_BYTES;

    int max_cached_exps = 256; // <= 528 MiB max in native Q5_K (zero LRU evictions!)
    std::array<int16_t, N_EXPERTS> exp_to_slot{};
    std::vector<int16_t> slot_to_exp;
    std::vector<uint32_t> slot_lru;
    std::vector<AlignedBuffer<uint8_t>> exp_pool;
    uint32_t lru_clock = 0;
    int lazy_loads = 0;
    std::vector<uint8_t> raw_exp_tmp;

    // blk.40 own INT8 QSA KV cache + 8-slot rolling indexer + FP16 pool!
    AlignedBuffer<int8_t>   k_cache, v_cache; // [max_seq * 512] INT8
    AlignedBuffer<uint16_t> k_scale, v_scale; // [max_seq * 2] FP16 per-head scales
    AlignedBuffer<float>    idx_k_raw;        // [8 * 128] rolling ring buffer (4 KiB!)
    AlignedBuffer<uint16_t> idx_k_pool;       // [max_seq/4 * 128] FP16

    // Output trunk-compatible residual for chained multi-step MTP (K >= 2)
    AlignedBuffer<float> last_h_out; // [HC_DIM]

    static void pread_exact(int fd, void *dst, std::size_t len, uint64_t off) {
        auto *p = static_cast<uint8_t *>(dst);
        std::size_t done = 0;
        while (done < len) {
            const ssize_t n = ::pread(fd, p + done, len - done, static_cast<off_t>(off + done));
            if (n <= 0) throw std::runtime_error("pread() failed in Qwen4MtpHead");
            done += static_cast<std::size_t>(n);
        }
    }

    void load_f32_tensor(const GgufModelFile &gguf, const std::string &name, std::vector<float> &dst, std::size_t n) {
        const auto &td = gguf.get_tensor(name);
        dst.resize(n);
        pread_exact(gguf.fd, dst.data(), n * sizeof(float), gguf.data_base + td.offset);
    }

    void load_as_q8_0(const GgufModelFile &gguf, const std::string &name, int M, int K, std::vector<uint8_t> &dst, int threads) {
        const auto &td = gguf.get_tensor(name);
        const std::size_t src_bytes = static_cast<std::size_t>(M) * ggml_row_bytes(td.type, K);
        std::vector<uint8_t> raw(src_bytes);
        pread_exact(gguf.fd, raw.data(), src_bytes, gguf.data_base + td.offset);
        dst.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 32) * Q8_0_BLOCK_BYTES);
        convert_ggml_mat_to_q8_0(raw.data(), td.type, M, K, dst.data(), threads);
    }

    void load_as_q4_0(const GgufModelFile &gguf, const std::string &name, int M, int K, std::vector<uint8_t> &dst, int threads) {
        const auto &td = gguf.get_tensor(name);
        const std::size_t src_bytes = static_cast<std::size_t>(M) * ggml_row_bytes(td.type, K);
        std::vector<uint8_t> raw(src_bytes);
        pread_exact(gguf.fd, raw.data(), src_bytes, gguf.data_base + td.offset);
        dst.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K / 32) * Q4_0_BLOCK_BYTES);
        convert_ggml_mat_to_q4_0(raw.data(), td.type, M, K, dst.data(), threads);
    }

    bool load_from_gguf(const GgufModelFile &gguf, int max_seq, float eps,
                        const float *rcos, const float *rsin, int threads, int cap_exps = 128) {
        if (!gguf.tensors.count("blk.40.nextn.eh_proj.weight")) {
            loaded = false;
            return false;
        }
        gguf_fd = gguf.fd;
        gguf_data_base = gguf.data_base;
        max_seq_len = max_seq;
        rms_eps = eps;
        rope_cos = rcos;
        rope_sin = rsin;
        max_cached_exps = std::clamp(cap_exps, 16, N_EXPERTS);

        const std::string p = "blk.40.";
        load_f32_tensor(gguf, p + "nextn.hnorm.weight", hnorm, HC_DIM);
        load_f32_tensor(gguf, p + "nextn.enorm.weight", enorm, D_MODEL);
        load_as_q4_0(gguf, p + "nextn.eh_proj.weight", D_MODEL, D_MODEL * 2, eh_proj_q8, threads);

        load_f32_tensor(gguf, p + "hc_attn_norm.weight",       hc_attn_norm, HC_DIM);
        load_f32_tensor(gguf, p + "hc_ffn_norm.weight",        hc_ffn_norm,  HC_DIM);
        load_f32_tensor(gguf, p + "nextn.hc_head_norm.weight", hc_head_norm, HC_DIM);

        load_as_q4_0(gguf, p + "hc_attn_down_inject.weight", HC_LR + HC_MULT, HC_DIM, hc_attn_di_q8, threads);
        load_as_q4_0(gguf, p + "hc_attn_up.weight",          HC_DIM, HC_LR,           hc_attn_up_q8, threads);
        load_as_q4_0(gguf, p + "hc_ffn_down_inject.weight",  HC_LR + HC_MULT, HC_DIM, hc_ffn_di_q8,  threads);
        load_as_q4_0(gguf, p + "hc_ffn_up.weight",           HC_DIM, HC_LR,           hc_ffn_up_q8,  threads);
        load_as_q4_0(gguf, p + "nextn.hc_head_down.weight",  HC_LR, HC_DIM,           hc_head_dn_q8, threads);
        load_as_q4_0(gguf, p + "nextn.hc_head_up.weight",    HC_DIM, HC_LR,           hc_head_up_q8, threads);

        load_as_q4_0(gguf, p + "attn_q.weight",      8192,    D_MODEL, attn_q_q8, threads);
        load_as_q4_0(gguf, p + "attn_k.weight",      512,     D_MODEL, attn_k_q8, threads);
        load_as_q4_0(gguf, p + "attn_v.weight",      512,     D_MODEL, attn_v_q8, threads);
        load_as_q4_0(gguf, p + "attn_output.weight", D_MODEL, 4096,    attn_o_q8, threads);
        load_f32_tensor(gguf, p + "attn_q_norm.weight", attn_q_norm, GQA_HDIM);
        load_f32_tensor(gguf, p + "attn_k_norm.weight", attn_k_norm, GQA_HDIM);

        load_f32_tensor(gguf, p + "indexer.q_norm.weight", idx_q_norm, QSA_IDX_DIM);
        load_f32_tensor(gguf, p + "indexer.k_norm.weight", idx_k_norm, QSA_IDX_DIM);
        load_as_q8_0(gguf, p + "indexer.q_proj.weight", QSA_IDX_H * QSA_IDX_DIM, D_MODEL, idx_q_q8, threads);
        load_as_q8_0(gguf, p + "indexer.k_proj.weight", QSA_IDX_DIM,             D_MODEL, idx_k_q8, threads);

        load_as_q8_0(gguf, p + "ffn_gate_inp.weight", N_EXPERTS, D_MODEL, router_q8, threads);
        load_f32_tensor(gguf, p + "ffn_gate_inp_shexp.weight", shexp_gate_w, D_MODEL);
        load_as_q4_0(gguf, p + "ffn_gate_shexp.weight", MOE_INTER, D_MODEL,   sh_g_q8, threads);
        load_as_q4_0(gguf, p + "ffn_up_shexp.weight",   MOE_INTER, D_MODEL,   sh_u_q8, threads);
        load_as_q4_0(gguf, p + "ffn_down_shexp.weight", D_MODEL,   MOE_INTER, sh_d_q8, threads);

        const auto &td_eg = gguf.get_tensor(p + "ffn_gate_exps.weight");
        const auto &td_eu = gguf.get_tensor(p + "ffn_up_exps.weight");
        const auto &td_ed = gguf.get_tensor(p + "ffn_down_exps.weight");
        exp_g_off = gguf.data_base + td_eg.offset; t_exp_g = td_eg.type; exp_g_stride = static_cast<std::size_t>(MOE_INTER) * ggml_row_bytes(t_exp_g, D_MODEL);
        exp_u_off = gguf.data_base + td_eu.offset; t_exp_u = td_eu.type; exp_u_stride = static_cast<std::size_t>(MOE_INTER) * ggml_row_bytes(t_exp_u, D_MODEL);
        exp_d_off = gguf.data_base + td_ed.offset; t_exp_d = td_ed.type; exp_d_stride = static_cast<std::size_t>(D_MODEL)   * ggml_row_bytes(t_exp_d, MOE_INTER);
        raw_exp_tmp.resize(std::max({exp_g_stride, exp_u_stride, exp_d_stride}));

        exp_to_slot.fill(-1);
        slot_to_exp.assign(static_cast<std::size_t>(max_cached_exps), -1);
        slot_lru.assign(static_cast<std::size_t>(max_cached_exps), 0);
        exp_pool.clear();
        exp_pool.resize(static_cast<std::size_t>(max_cached_exps));
        lru_clock = 0;
        lazy_loads = 0;

        k_cache = AlignedBuffer<int8_t>(static_cast<std::size_t>(max_seq_len) * 512ULL, false);
        v_cache = AlignedBuffer<int8_t>(static_cast<std::size_t>(max_seq_len) * 512ULL, false);
        k_scale = AlignedBuffer<uint16_t>(static_cast<std::size_t>(max_seq_len) * GQA_KV_HEADS, false);
        v_scale = AlignedBuffer<uint16_t>(static_cast<std::size_t>(max_seq_len) * GQA_KV_HEADS, false);
        if (max_seq_len > QSA_TOP_K) {
            idx_k_raw  = AlignedBuffer<float>(8ULL * QSA_IDX_DIM, false);
            idx_k_pool = AlignedBuffer<uint16_t>(static_cast<std::size_t>(max_seq_len / QSA_KPOOL + 2) * QSA_IDX_DIM, false);
        }
        last_h_out = AlignedBuffer<float>(HC_DIM, false);
        loaded = true;
        return true;
    }

    const uint8_t *get_expert_q8(int eid, int threads) {
        int slot = exp_to_slot[static_cast<std::size_t>(eid)];
        if (slot >= 0) {
            slot_lru[static_cast<std::size_t>(slot)] = ++lru_clock;
            return exp_pool[static_cast<std::size_t>(slot)].data();
        }
        int victim = 0;
        uint32_t oldest = UINT32_MAX;
        for (int s = 0; s < max_cached_exps; ++s) {
            if (slot_to_exp[static_cast<std::size_t>(s)] < 0) { victim = s; break; }
            if (slot_lru[static_cast<std::size_t>(s)] < oldest) { oldest = slot_lru[static_cast<std::size_t>(s)]; victim = s; }
        }
        if (slot_to_exp[static_cast<std::size_t>(victim)] >= 0) {
            exp_to_slot[static_cast<std::size_t>(slot_to_exp[static_cast<std::size_t>(victim)])] = -1;
        }
        auto &buf = exp_pool[static_cast<std::size_t>(victim)];
        if (buf.size() != Q4_EXP_BYTES) buf = AlignedBuffer<uint8_t>(Q4_EXP_BYTES, false);

        pread_exact(gguf_fd, raw_exp_tmp.data(), exp_g_stride, exp_g_off + static_cast<uint64_t>(eid) * exp_g_stride);
        convert_ggml_mat_to_q4_0(raw_exp_tmp.data(), t_exp_g, MOE_INTER, D_MODEL, buf.data(), threads);

        pread_exact(gguf_fd, raw_exp_tmp.data(), exp_u_stride, exp_u_off + static_cast<uint64_t>(eid) * exp_u_stride);
        convert_ggml_mat_to_q4_0(raw_exp_tmp.data(), t_exp_u, MOE_INTER, D_MODEL, buf.data() + Q4_G_BYTES, threads);

        pread_exact(gguf_fd, raw_exp_tmp.data(), exp_d_stride, exp_d_off + static_cast<uint64_t>(eid) * exp_d_stride);
        convert_ggml_mat_to_q4_0(raw_exp_tmp.data(), t_exp_d, D_MODEL, MOE_INTER, buf.data() + Q4_G_BYTES + Q4_U_BYTES, threads);

        exp_to_slot[static_cast<std::size_t>(eid)] = static_cast<int16_t>(victim);
        slot_to_exp[static_cast<std::size_t>(victim)] = static_cast<int16_t>(eid);
        slot_lru[static_cast<std::size_t>(victim)] = ++lru_clock;
        lazy_loads++;
        return buf.data();
    }

    void apply_rope(float *x, int n_heads, int hdim, int pos) const noexcept {
        constexpr int HALF = ROPE_DIM / 2;
        const float *cs = rope_cos + static_cast<std::size_t>(pos) * HALF;
        const float *sn = rope_sin + static_cast<std::size_t>(pos) * HALF;
        for (int h = 0; h < n_heads; ++h) {
            float *xh = x + static_cast<std::size_t>(h) * static_cast<std::size_t>(hdim);
            for (int i = 0; i < HALF; ++i) {
                const float x0 = xh[i], x1 = xh[i + HALF];
                xh[i]        = x0 * cs[i] - x1 * sn[i];
                xh[i + HALF] = x0 * sn[i] + x1 * cs[i];
            }
        }
    }

    // Forward B tokens (B in 1..4) through blk.40!
    //   h_in[b]     : [8192] trunk residual (or previous MTP last_h_out for chained K>=2)
    //   emb_in[b]   : [2048] token embedding of the next token
    //   start_pos   : position of b=0 (b uses start_pos + b)
    //   out_emb_last: if non-null, writes final head_mix output [2048] for token b = B-1 (ready for lm_head!)
    void forward_batch(
        const float * const *h_in, const float * const *emb_in, int B, int start_pos,
        float *out_emb_last, int num_threads) {
        assert(loaded && B >= 1 && B <= 4);
        const float GQA_SCALE = 1.0f / std::sqrt(static_cast<float>(GQA_HDIM));

        alignas(32) float res_hc[4][HC_DIM];
        alignas(32) float mixed_x[4][D_MODEL];
        alignas(32) float blk_out[4][D_MODEL];
        alignas(32) float attn_inj[4][HC_MULT];
        alignas(32) float ffn_inj[4][HC_MULT];

        // 1) hnorm (single RMS over 8192) + enorm (2048) + eh_proj [2048 x 4096] batched across 4 HC streams!
        alignas(32) float hn[HC_DIM], en[D_MODEL];
        alignas(32) float eh_in[4][D_MODEL * 2];
        for (int b = 0; b < B; ++b) {
            q4_rms_norm_vec(h_in[b],   hnorm.data(), hn, HC_DIM,  rms_eps);
            q4_rms_norm_vec(emb_in[b], enorm.data(), en, D_MODEL, rms_eps);
            const float *pin[4];
            float *pout[4];
            for (int c = 0; c < HC_MULT; ++c) {
                std::memcpy(eh_in[c],           en,                 D_MODEL * sizeof(float));
                std::memcpy(eh_in[c] + D_MODEL, hn + c * D_MODEL,   D_MODEL * sizeof(float));
                pin[c]  = eh_in[c];
                pout[c] = res_hc[b] + c * D_MODEL;
            }
            gemm_q4_0_vnni_batch(eh_proj_q8.data(), pin, HC_MULT, pout, D_MODEL, D_MODEL * 2, num_threads);
        }

        const float *pres[4] = {res_hc[0], res_hc[1], res_hc[2], res_hc[3]};
        float *pmix[4]       = {mixed_x[0], mixed_x[1], mixed_x[2], mixed_x[3]};
        float *painj[4]      = {attn_inj[0], attn_inj[1], attn_inj[2], attn_inj[3]};
        float *pfinj[4]      = {ffn_inj[0], ffn_inj[1], ffn_inj[2], ffn_inj[3]};

        // 2) Pre-Attention HC Mix (Q4_0 VNNI!)
        qwen4_hc_mix_q4_0_batch(pres, B, hc_attn_norm.data(), hc_attn_di_q8.data(), nullptr, hc_attn_up_q8.data(),
                                D_MODEL, HC_MULT, HC_LR, rms_eps, pmix, painj, num_threads);

        // 3) Batched QSA Projections (Q4_0 VNNI, 1 DDR4 read for all B tokens!)
        alignas(32) float q_full[4][8192], k_buf[4][512], v_buf[4][512], attn_o_in[4][4096];
        const float *cmix[4] = {mixed_x[0], mixed_x[1], mixed_x[2], mixed_x[3]};
        float *pq[4] = {q_full[0], q_full[1], q_full[2], q_full[3]};
        float *pk[4] = {k_buf[0],  k_buf[1],  k_buf[2],  k_buf[3]};
        float *pv[4] = {v_buf[0],  v_buf[1],  v_buf[2],  v_buf[3]};
        gemm_q4_0_vnni_batch(attn_q_q8.data(), cmix, B, pq, 8192, D_MODEL, num_threads);
        gemm_q4_0_vnni_batch(attn_k_q8.data(), cmix, B, pk, 512,  D_MODEL, num_threads);
        gemm_q4_0_vnni_batch(attn_v_q8.data(), cmix, B, pv, 512,  D_MODEL, num_threads);

        for (int b = 0; b < B; ++b) {
            const int pos = start_pos + b;
            alignas(32) float q_cur[4096], g_cur[4096];
            for (int h = 0; h < GQA_Q_HEADS; ++h) {
                const float *src = q_full[b] + static_cast<std::size_t>(h) * 512ULL;
                q4_rms_norm_vec(src, attn_q_norm.data(), q_cur + h * GQA_HDIM, GQA_HDIM, rms_eps);
                std::memcpy(g_cur + h * GQA_HDIM, src + GQA_HDIM, GQA_HDIM * sizeof(float));
            }
            for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                float *kh = k_buf[b] + kvh * GQA_HDIM;
                q4_rms_norm_vec(kh, attn_k_norm.data(), kh, GQA_HDIM, rms_eps);
            }
            apply_rope(q_cur,    GQA_Q_HEADS,  GQA_HDIM, pos);
            apply_rope(k_buf[b], GQA_KV_HEADS, GQA_HDIM, pos);

            for (int kvh = 0; kvh < GQA_KV_HEADS; ++kvh) {
                const std::size_t hs = static_cast<std::size_t>(pos) * GQA_KV_HEADS + static_cast<std::size_t>(kvh);
                q4_quantize_kv_head_i8(k_buf[b] + kvh * GQA_HDIM, k_cache.data() + hs * GQA_HDIM, &k_scale[hs], GQA_HDIM);
                q4_quantize_kv_head_i8(v_buf[b] + kvh * GQA_HDIM, v_cache.data() + hs * GQA_HDIM, &v_scale[hs], GQA_HDIM);
            }

            std::vector<int> sel_pos;
            if (max_seq_len > QSA_TOP_K) {
                float    *kr = idx_k_raw.data();
                uint16_t *kp = idx_k_pool.data();
                gemv_q8_0_vnni(idx_k_q8.data(), mixed_x[b], kr + static_cast<std::size_t>(pos & 7) * QSA_IDX_DIM, QSA_IDX_DIM, D_MODEL, 1);
                if ((pos + 1) % QSA_KPOOL == 0) {
                    const int blk = pos / QSA_KPOOL;
                    alignas(32) float pool_f[QSA_IDX_DIM]{};
                    for (int j = 0; j < QSA_KPOOL; ++j) {
                        const float *s = kr + static_cast<std::size_t>((blk * QSA_KPOOL + j) & 7) * QSA_IDX_DIM;
                        for (int d = 0; d < QSA_IDX_DIM; ++d) pool_f[d] += s[d] * (1.0f / QSA_KPOOL);
                    }
                    q4_rms_norm_vec(pool_f, idx_k_norm.data(), pool_f, QSA_IDX_DIM, rms_eps);
                    apply_rope(pool_f, 1, QSA_IDX_DIM, blk * QSA_KPOOL);
                    q4_f32_to_f16_vec(pool_f, kp + static_cast<std::size_t>(blk) * QSA_IDX_DIM, QSA_IDX_DIM);
                }
                if (pos - kv_valid_start + 1 > QSA_TOP_K) {
                    alignas(32) float qi[QSA_IDX_H * QSA_IDX_DIM];
                    gemv_q8_0_vnni(idx_q_q8.data(), mixed_x[b], qi, QSA_IDX_H * QSA_IDX_DIM, D_MODEL, 1);
                    for (int h = 0; h < QSA_IDX_H; ++h) q4_rms_norm_vec(qi + h * QSA_IDX_DIM, idx_q_norm.data(), qi + h * QSA_IDX_DIM, QSA_IDX_DIM, rms_eps);
                    apply_rope(qi, QSA_IDX_H, QSA_IDX_DIM, pos);
                    qwen4_qsa_select_tokens_f16(qi, kp, pos, QSA_KPOOL, QSA_TOP_K, QSA_IDX_H, QSA_IDX_DIM, sel_pos);
                    if (kv_valid_start > 0) {
                        sel_pos.erase(std::remove_if(sel_pos.begin(), sel_pos.end(),
                                                     [this](int t) { return t < kv_valid_start; }),
                                      sel_pos.end());
                    }
                }
            }

            const bool use_sparse = !sel_pos.empty();
            const int dense_start = std::min(kv_valid_start, pos);
            const int n_att = use_sparse ? static_cast<int>(sel_pos.size()) : (pos - dense_start + 1);
            const int8_t   *kc = k_cache.data();
            const int8_t   *vc = v_cache.data();
            const uint16_t *ks = k_scale.data();
            const uint16_t *vs = v_scale.data();
            #pragma omp parallel for schedule(static) num_threads(num_threads)
            for (int h = 0; h < GQA_Q_HEADS; ++h) {
                const int kvh = h / 8;
                const float *qh = q_cur + h * GQA_HDIM;
                const float *gh = g_cur + h * GQA_HDIM;
                float *oh = attn_o_in[b] + h * GQA_HDIM;
                std::vector<float> sc(static_cast<std::size_t>(n_att));
                float ms_v = -1e30f;
                for (int idx = 0; idx < n_att; ++idx) {
                    const int t = use_sparse ? sel_pos[static_cast<std::size_t>(idx)] : (dense_start + idx);
                    const std::size_t hs = static_cast<std::size_t>(t) * GQA_KV_HEADS + static_cast<std::size_t>(kvh);
                    sc[static_cast<std::size_t>(idx)] = q4_dot_f32_i8(qh, kc + hs * GQA_HDIM, ks[hs], GQA_HDIM) * GQA_SCALE;
                    if (sc[static_cast<std::size_t>(idx)] > ms_v) ms_v = sc[static_cast<std::size_t>(idx)];
                }
                float se = 0.0f;
                for (int idx = 0; idx < n_att; ++idx) { sc[static_cast<std::size_t>(idx)] = std::exp(sc[static_cast<std::size_t>(idx)] - ms_v); se += sc[static_cast<std::size_t>(idx)]; }
                const float inv_e = 1.0f / se;
                std::memset(oh, 0, GQA_HDIM * sizeof(float));
                for (int idx = 0; idx < n_att; ++idx) {
                    const int t = use_sparse ? sel_pos[static_cast<std::size_t>(idx)] : (dense_start + idx);
                    const std::size_t hs = static_cast<std::size_t>(t) * GQA_KV_HEADS + static_cast<std::size_t>(kvh);
                    q4_fmadd_i8_to_f32(sc[static_cast<std::size_t>(idx)] * inv_e, vc + hs * GQA_HDIM, vs[hs], oh, GQA_HDIM);
                }
#if N100_ARCH_X86_64
                for (int d = 0; d < GQA_HDIM; d += 8) {
                    _mm256_storeu_ps(oh + d, _mm256_mul_ps(_mm256_loadu_ps(oh + d), q4_sigmoid_avx2(_mm256_loadu_ps(gh + d))));
                }
#else
                for (int d = 0; d < GQA_HDIM; ++d) oh[d] *= q4_sigmoid(gh[d]);
#endif
            }
        }
        const float *paoin[4] = {attn_o_in[0], attn_o_in[1], attn_o_in[2], attn_o_in[3]};
        float *pblk[4]        = {blk_out[0],   blk_out[1],   blk_out[2],   blk_out[3]};
        gemm_q4_0_vnni_batch(attn_o_q8.data(), paoin, B, pblk, D_MODEL, 4096, num_threads);

        for (int b = 0; b < B; ++b) qwen4_hc_combine(res_hc[b], blk_out[b], attn_inj[b], D_MODEL, HC_MULT);

        // 4) Pre-FFN HC Mix (Q4_0 VNNI!)
        qwen4_hc_mix_q4_0_batch(pres, B, hc_ffn_norm.data(), hc_ffn_di_q8.data(), nullptr, hc_ffn_up_q8.data(),
                                D_MODEL, HC_MULT, HC_LR, rms_eps, pmix, pfinj, num_threads);

        // 5) Batched MoE (1 shared + grouped routed experts across all B tokens!)
        alignas(32) float rlog[4][N_EXPERTS];
        float *prlog[4] = {rlog[0], rlog[1], rlog[2], rlog[3]};
        gemm_q8_0_vnni_batch(router_q8.data(), cmix, B, prlog, N_EXPERTS, D_MODEL, num_threads);

        // Group unique routed experts across B tokens
        struct ExpUse { int b; float w; };
        std::array<int, 32> uniq_e{};
        std::array<int, 32> uniq_cnt{};
        std::array<std::array<ExpUse, 4>, 32> uniq_uses{};
        int n_uniq = 0;

        alignas(32) float moe_acc[4][D_MODEL];
        float sh_gate[4];
        for (int b = 0; b < B; ++b) {
            std::memset(moe_acc[b], 0, D_MODEL * sizeof(float));
            float rmax = rlog[b][0];
            for (int e = 1; e < N_EXPERTS; ++e) if (rlog[b][e] > rmax) rmax = rlog[b][e];
            float rsum = 0.0f;
            for (int e = 0; e < N_EXPERTS; ++e) { rlog[b][e] = std::exp(rlog[b][e] - rmax); rsum += rlog[b][e]; }
            std::pair<float, int> top8[N_EXPERTS];
            for (int e = 0; e < N_EXPERTS; ++e) top8[e] = {rlog[b][e] / rsum, e};
            std::partial_sort(top8, top8 + TOP_K, top8 + N_EXPERTS, [](const auto &a, const auto &c) { return a.first > c.first; });
            float tsum = 0.0f;
            for (int k = 0; k < TOP_K; ++k) tsum += top8[k].first;
            for (int k = 0; k < TOP_K; ++k) {
                const int eid = top8[k].second;
                const float w = top8[k].first / tsum;
                int u = -1;
                for (int i = 0; i < n_uniq; ++i) if (uniq_e[static_cast<std::size_t>(i)] == eid) { u = i; break; }
                if (u < 0) { u = n_uniq++; uniq_e[static_cast<std::size_t>(u)] = eid; uniq_cnt[static_cast<std::size_t>(u)] = 0; }
                uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(uniq_cnt[static_cast<std::size_t>(u)]++)] = {b, w};
            }
            float sd = 0.0f;
            for (int k = 0; k < D_MODEL; ++k) sd += shexp_gate_w[static_cast<std::size_t>(k)] * mixed_x[b][k];
            sh_gate[b] = q4_sigmoid(sd);
        }

        // Pre-fetch any missing blk.40 experts serially (safe pread + LRU update)
        const uint8_t *exp_ptrs[32];
        for (int u = 0; u < n_uniq; ++u) exp_ptrs[u] = get_expert_q8(uniq_e[static_cast<std::size_t>(u)], num_threads);

        // Pre-quantize mixed_x[0..B-1] to Q8_0 once for all experts!
        alignas(32) BlockQ8_0 xq_moe[4][D_MODEL / 32];
        for (int b = 0; b < B; ++b) quantize_row_q8_0_fast(mixed_x[b], xq_moe[b], D_MODEL);

        // Execute shared + all unique routed experts in 1-barrier parallel pool!
        const int nt = std::min(std::max(num_threads, 1), 4);
        alignas(32) float thr_acc[4][4][D_MODEL];
        for (int t = 0; t < nt; ++t)
            for (int b = 0; b < B; ++b) std::memset(thr_acc[t][b], 0, D_MODEL * sizeof(float));

        const int n_jobs = 1 + n_uniq;
        #pragma omp parallel num_threads(nt) if (nt > 1 && n_jobs >= 2)
        {
            const int tid = omp_get_thread_num();
            alignas(32) float em[4][MOE_INTER];
            alignas(32) BlockQ8_0 xq_mid[4][MOE_INTER / 32];
            #pragma omp for schedule(dynamic, 1)
            for (int ji = 0; ji < n_jobs; ++ji) {
                const uint8_t *wg = nullptr, *wu = nullptr, *wd = nullptr;
                int nb_g = 0;
                int b_map[4];
                float w_map[4];
                if (ji == 0) {
                    wg = sh_g_q8.data(); wu = sh_u_q8.data(); wd = sh_d_q8.data();
                    nb_g = B;
                    for (int b = 0; b < B; ++b) { b_map[b] = b; w_map[b] = sh_gate[b]; }
                } else {
                    const int u = ji - 1;
                    wg = exp_ptrs[u]; wu = wg + Q4_G_BYTES; wd = wu + Q4_U_BYTES;
                    nb_g = uniq_cnt[static_cast<std::size_t>(u)];
                    for (int j = 0; j < nb_g; ++j) {
                        b_map[j] = uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)].b;
                        w_map[j] = uniq_uses[static_cast<std::size_t>(u)][static_cast<std::size_t>(j)].w;
                    }
                }
                const BlockQ8_0 *pxin[4];
                const BlockQ8_0 *pxmid[4];
                for (int j = 0; j < nb_g; ++j) { pxin[j] = xq_moe[b_map[j]]; pxmid[j] = xq_mid[j]; }
                constexpr std::size_t RB_2048 = (D_MODEL / 32) * Q4_0_BLOCK_BYTES;
                constexpr std::size_t RB_512  = (MOE_INTER / 32) * Q4_0_BLOCK_BYTES;
                for (int m = 0; m < MOE_INTER; ++m) {
                    float tg[4], tu[4];
                    vec_dot_q4_0_q8_0_vnni_batch(wg + static_cast<std::size_t>(m) * RB_2048, pxin, nb_g, D_MODEL, tg);
                    vec_dot_q4_0_q8_0_vnni_batch(wu + static_cast<std::size_t>(m) * RB_2048, pxin, nb_g, D_MODEL, tu);
                    for (int j = 0; j < nb_g; ++j) em[j][m] = q4_silu(tg[j]) * tu[j];
                }
                for (int j = 0; j < nb_g; ++j) quantize_row_q8_0_fast(em[j], xq_mid[j], MOE_INTER);
                for (int m = 0; m < D_MODEL; ++m) {
                    float to[4];
                    vec_dot_q4_0_q8_0_vnni_batch(wd + static_cast<std::size_t>(m) * RB_512, pxmid, nb_g, MOE_INTER, to);
                    for (int j = 0; j < nb_g; ++j) thr_acc[tid][b_map[j]][m] += w_map[j] * to[j];
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            for (int b = 0; b < B; ++b)
                for (int m = 0; m < D_MODEL; ++m) moe_acc[b][m] += thr_acc[t][b][m];

        for (int b = 0; b < B; ++b) qwen4_hc_combine(res_hc[b], moe_acc[b], ffn_inj[b], D_MODEL, HC_MULT);
        std::memcpy(last_h_out.data(), res_hc[B - 1], HC_DIM * sizeof(float));

        // 6) Final MTP HC Head Mix (Q4_0 VNNI, only for last token b = B-1 when logits requested!)
        if (out_emb_last) {
            const float *pr = res_hc[B - 1];
            float *pm = out_emb_last;
            qwen4_hc_mix_q4_0_batch(&pr, 1, hc_head_norm.data(), nullptr,
                                    hc_head_dn_q8.data(), hc_head_up_q8.data(),
                                    D_MODEL, HC_MULT, HC_LR, rms_eps, &pm, nullptr, num_threads);
        }
    }
};

} // namespace n100
