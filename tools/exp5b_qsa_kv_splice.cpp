// Experiment #5b: Zero-Prefill QSA KV-Splice with RoPE Phase Correction on Shifted Positions
// Verifies on physical Intel N100 (Qwen4-35B-A3B 57B):
//   1. Pre-compile 10L QSA INT8 KV for DOC (~10.08 KiB/tok) storing K in pre-RoPE form (position-agnostic).
//   2. Run 2 unrelated chat turns to advance conversation to a distant position `pos_target >> pos_orig`.
//   3. Splice ONLY the 10L QSA INT8 KV block at `pos_target` with exact RoPE phase rotation (+(pos_target+j)),
//      leaving 30L DeltaNet completely untouched (0 prefill tokens for DOC!).
//   4. Compare accuracy (3/3 facts: SYNTH-9W40, 47 Nm, ZETA-8831), splice time (ms), total prefill time,
//      and storage size (MiB) vs Full Prefill (DOC + QUERY) and vs Splice without RoPE correction.

#include "qwen4_moe_runtime.hpp"
#include "qwen4_session_state.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace n100;

struct PrecompiledQsaKvBlock {
    int n_gqa = 0;
    int n_toks = 0;
    // Per GQA layer: K stored in INT8 *pre-RoPE* (unrotated back to pos=0), V stored in INT8 (position-invariant)
    std::vector<std::vector<int8_t>>   k_pre_rope;
    std::vector<std::vector<uint16_t>> k_scale;
    std::vector<std::vector<int8_t>>   v_data;
    std::vector<std::vector<uint16_t>> v_scale;

    std::size_t total_bytes() const noexcept {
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

// Inverse partial NeoX RoPE rotation by -pos (unrotates K back to position-agnostic pre-RoPE space)
static void unapply_partial_rope_neox(const Qwen4MoeRuntime &rt, float *x, int n_heads, int hdim, int pos) noexcept {
    constexpr int HALF = Qwen4MoeRuntime::ROPE_DIM / 2;
    const float *cs = rt.rope_cos.data() + static_cast<std::size_t>(pos) * HALF;
    const float *sn = rt.rope_sin.data() + static_cast<std::size_t>(pos) * HALF;
    for (int h = 0; h < n_heads; ++h) {
        float *xh = x + static_cast<std::size_t>(h) * static_cast<std::size_t>(hdim);
        for (int i = 0; i < HALF; ++i) {
            const float x0 = xh[i], x1 = xh[i + HALF];
            // Inverse of [c, -s; s, c] is [c, s; -s, c]
            xh[i]        =  x0 * cs[i] + x1 * sn[i];
            xh[i + HALF] = -x0 * sn[i] + x1 * cs[i];
        }
    }
}

static PrecompiledQsaKvBlock extract_qsa_kv_pre_rope(const Qwen4MoeRuntime &rt, int src_start, int n_toks) {
    PrecompiledQsaKvBlock blk;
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

        // V is position-invariant -> raw memcpy!
        const std::size_t v_off = static_cast<std::size_t>(src_start) * KVH;
        std::memcpy(vd.data(), src_vc + v_off * HDIM, vd.size() * sizeof(int8_t));
        std::memcpy(vs.data(), src_vs + v_off,        vs.size() * sizeof(uint16_t));

        // K -> dequantize, unrotate RoPE by -(src_start + j), re-quantize to INT8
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
            unapply_partial_rope_neox(rt, k_f32, KVH, HDIM, orig_pos);
            for (int h = 0; h < KVH; ++h) {
                const std::size_t dslot = static_cast<std::size_t>(j) * KVH + static_cast<std::size_t>(h);
                q4_quantize_kv_head_i8(k_f32 + static_cast<std::size_t>(h) * HDIM,
                                       kp.data() + dslot * HDIM, &ks[dslot], HDIM);
            }
        }
    }
    return blk;
}

static void splice_qsa_kv_at_pos(Qwen4MoeRuntime &rt, const PrecompiledQsaKvBlock &blk,
                                 int dst_start, bool apply_rope_shift) {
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

        if (!apply_rope_shift) {
            std::memcpy(dst_kc + dst_slot0 * HDIM, kp.data(), kp.size() * sizeof(int8_t));
            std::memcpy(dst_ks + dst_slot0,        ks.data(), ks.size() * sizeof(uint16_t));
            continue;
        }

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
}

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <engram.gguf_file> <cache.n100cache>\n", argv[0]);
        return 1;
    }
    GgufModelFile gguf;
    gguf.open_and_parse(argv[1]);

    Qwen4MoeRuntime rt;
    rt.use_q4_hc        = true;
    rt.use_igpu_prefill = true;
    rt.load_cache(gguf, argv[2], argv[3], 144, 3, 2048);

    const int32_t im_end_id = gguf.token_to_id.count("<|im_end|>") ? gguf.token_to_id.at("<|im_end|>") : gguf.eos_id;

    const std::string sys_str =
        "<|im_start|>system\nYou are a helpful, concise assistant. Reply in Polish. Give exact values directly.<|im_end|>\n";
    // Pre-compiled document block (compiled ONCE independently at pos_orig = 0..doc_len!)
    const std::string doc_str =
        "[PAMIĘĆ DOKUMENTU USER-ENGRAM]\n"
        "Dokumentacja techniczna urządzenia KRONOS-742X:\n"
        "- Zalecany olej silnikowy: SYNTH-9W40\n"
        "- Moment dokręcania śruby głowicy: 47 Nm\n"
        "- Kod serwisowy sterownika: ZETA-8831\n"
        "[/PAMIĘĆ DOKUMENTU USER-ENGRAM]\n";
    // 2 unrelated chat turns to push conversation to a distant position `pos_target`!
    const std::string filler_turns =
        "<|im_start|>user\nJaka jest stolica Polski i ile mniej więcej ma mieszkańców?<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>Stolicą Polski jest Warszawa, licząca około 1,86 miliona mieszkańców.<|im_end|>\n"
        "<|im_start|>user\nWymień 3 popularne języki programowania używane do systemów wbudowanych.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>Najpopularniejsze to C, C++ oraz Rust, cenione za kontrolę pamięci i niskie opóźnienia.<|im_end|>\n";
    const std::string query_str =
        "<|im_start|>user\nJaki olej silnikowy, jaki moment dokręcania śruby głowicy "
        "i jaki kod serwisowy ma urządzenie KRONOS-742X? Odpowiedz w jednym zdaniu.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";

    const auto sys_toks    = gguf.encode(sys_str);
    const auto doc_toks    = gguf.encode(doc_str);
    const auto filler_toks = gguf.encode(filler_turns);
    const auto query_toks  = gguf.encode(query_str);

    // 1) Pre-compile DOC block ONCE at pos_orig = 0 (simulating offline `--ingest`!)
    rt.reset_state();
    rt.prefill_tokens(doc_toks.data(), static_cast<int>(doc_toks.size()), 0, false, nullptr);
    const PrecompiledQsaKvBlock qsa_blk = extract_qsa_kv_pre_rope(rt, 0, static_cast<int>(doc_toks.size()));
    const double blk_mib = static_cast<double>(qsa_blk.total_bytes()) / (1024.0 * 1024.0);
    const double blk_kib_per_tok = static_cast<double>(qsa_blk.total_bytes()) / (1024.0 * static_cast<double>(doc_toks.size()));

    // 2) Build a fresh conversation with SYS + 2 unrelated turns -> distant `pos_target`!
    rt.reset_state();
    std::vector<int32_t> conv_prefix = sys_toks;
    conv_prefix.insert(conv_prefix.end(), filler_toks.begin(), filler_toks.end());
    rt.prefill_tokens(conv_prefix.data(), static_cast<int>(conv_prefix.size()), 0, false, nullptr);
    const int pos_target = static_cast<int>(conv_prefix.size());

    const std::string state_conv_path = "/tmp/exp5b_conv.n100state";
    std::string err;
    save_qwen4_session_state(rt, pos_target, state_conv_path, nullptr, &err);

    std::printf("\n=== Experiment #5b: Zero-Prefill QSA KV-Splice (Shifted Position) ===\n");
    std::printf("DOC=%zu tok (compiled at pos_orig=0) | Conversation pos_target=%d | QUERY=%zu tok\n",
                doc_toks.size(), pos_target, query_toks.size());
    std::printf("Precompiled 10L QSA INT8 KV block: %.3f MiB (%.2f KiB/tok)\n\n", blk_mib, blk_kib_per_tok);

    auto run_query_and_time = [&](int start_pos, double *pref_ms_out) -> std::string {
        int pos = start_pos;
        const double t0 = Qwen4MoeRuntime::now_ms();
        rt.prefill_tokens(query_toks.data(), static_cast<int>(query_toks.size()), pos, true, nullptr);
        if (pref_ms_out) *pref_ms_out = Qwen4MoeRuntime::now_ms() - t0;
        pos += static_cast<int>(query_toks.size());

        std::string ans;
        int32_t tok = rt.argmax_logits_ptr(rt.logits.data());
        for (int g = 0; g < 64 && pos < rt.max_seq_len - 1; ++g) {
            if (tok == im_end_id || tok == gguf.eos_id) break;
            ans += gguf.decode_token(tok);
            rt.forward_token(tok, pos++, true);
            tok = rt.argmax_logits_ptr(rt.logits.data());
        }
        return ans;
    };

    auto score_facts = [](const std::string &ans) -> int {
        int hits = 0;
        if (ans.find("SYNTH-9W40") != std::string::npos || ans.find("9W40") != std::string::npos) ++hits;
        if (ans.find("47") != std::string::npos) ++hits;
        if (ans.find("ZETA-8831") != std::string::npos || ans.find("8831") != std::string::npos) ++hits;
        return hits;
    };

    int pos_loaded = 0;

    // A) Baseline on pos_target (no DOC)
    double pref_base_ms = 0.0;
    const std::string ans_base = run_query_and_time(pos_target, &pref_base_ms);
    std::printf("[BASE  no DOC]                 facts=%d/3 | prefill=%.0f ms | %s\n",
                score_facts(ans_base), pref_base_ms, ans_base.c_str());

    // B) Zero-Prefill QSA KV-Splice WITH RoPE phase shift at pos_target (30L DeltaNet untouched!)
    load_qwen4_session_state(rt, state_conv_path, pos_loaded, nullptr, &err);
    const double ts0 = Qwen4MoeRuntime::now_ms();
    splice_qsa_kv_at_pos(rt, qsa_blk, pos_target, true);
    const double splice_ms = Qwen4MoeRuntime::now_ms() - ts0;
    double pref_s1_ms = 0.0;
    const std::string ans_s1 = run_query_and_time(pos_target + qsa_blk.n_toks, &pref_s1_ms);
    std::printf("[S1    SPLICE + RoPE @pos=%d] facts=%d/3 | splice=%.2f ms + query=%.0f ms = %.0f ms | %s\n",
                pos_target, score_facts(ans_s1), splice_ms, pref_s1_ms, splice_ms + pref_s1_ms, ans_s1.c_str());

    // C) Control: Splice WITHOUT RoPE correction (raw pos=0 K keys pasted at pos_target)
    load_qwen4_session_state(rt, state_conv_path, pos_loaded, nullptr, &err);
    splice_qsa_kv_at_pos(rt, qsa_blk, pos_target, false);
    double pref_s0_ms = 0.0;
    const std::string ans_s0 = run_query_and_time(pos_target + qsa_blk.n_toks, &pref_s0_ms);
    std::printf("[S0    SPLICE NO-RoPE @pos=%d] facts=%d/3 | query=%.0f ms | %s\n",
                pos_target, score_facts(ans_s0), pref_s0_ms, ans_s0.c_str());

    // D) Full Prefill (DOC + QUERY) on pos_target — ground truth & wall-clock reference
    load_qwen4_session_state(rt, state_conv_path, pos_loaded, nullptr, &err);
    std::vector<int32_t> doc_and_q = doc_toks;
    doc_and_q.insert(doc_and_q.end(), query_toks.begin(), query_toks.end());
    const double tf0 = Qwen4MoeRuntime::now_ms();
    rt.prefill_tokens(doc_and_q.data(), static_cast<int>(doc_and_q.size()), pos_target, true, nullptr);
    const double pref_full_ms = Qwen4MoeRuntime::now_ms() - tf0;
    int pos_f = pos_target + static_cast<int>(doc_and_q.size());
    std::string ans_full;
    int32_t tok = rt.argmax_logits_ptr(rt.logits.data());
    for (int g = 0; g < 64 && pos_f < rt.max_seq_len - 1; ++g) {
        if (tok == im_end_id || tok == gguf.eos_id) break;
        ans_full += gguf.decode_token(tok);
        rt.forward_token(tok, pos_f++, true);
        tok = rt.argmax_logits_ptr(rt.logits.data());
    }
    std::printf("[FULL  Prefill DOC+Q @pos=%d]  facts=%d/3 | prefill=%.0f ms | %s\n",
                pos_target, score_facts(ans_full), pref_full_ms, ans_full.c_str());

    std::printf("\n[SPEEDUP] Total prefill: FULL %.0f ms -> SPLICE+Q %.0f ms (%.2fx faster, saved %.0f ms)\n",
                pref_full_ms, splice_ms + pref_s1_ms,
                pref_full_ms / std::max(1.0, splice_ms + pref_s1_ms),
                pref_full_ms - (splice_ms + pref_s1_ms));

    std::error_code ec;
    std::filesystem::remove(state_conv_path, ec);
    return 0;
}
