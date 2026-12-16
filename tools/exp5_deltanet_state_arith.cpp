// Experiment #5: DeltaNet State Arithmetic (Zero-Prefill Neural Memory) on Qwen4-35B-A3B (57B)
// Performs a controlled 2x2 ablation (30L DeltaNet state vs 10L QSA KV cache) on a synthetic,
// unseen technical fact (KRONOS-742X / SYNTH-9W40 / 47 Nm / ZETA-8831) at temp=0.0:
//   - C  (-DN, -QSA): Baseline (SYS only, no doc)
//   - B  (+DN, +QSA): Full prefill (SYS + DOC) — upper bound (3/3 facts expected)
//   - A1 (+DN, -QSA): Zero-Prefill DeltaNet State Arithmetic S <- S_sys + 1.0 * dS_doc (0 QSA doc tokens!)
//   - A2 (+DN, -QSA): Zero-Prefill DeltaNet State Arithmetic S <- S_sys + 1.5 * dS_doc
//   - D  (-DN, +QSA): Reverse ablation (10L QSA KV has DOC, 30L DeltaNet reset to S_sys!)

#include "qwen4_moe_runtime.hpp"
#include "qwen4_session_state.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

using namespace n100;

int main(int argc, char **argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <model.gguf> <engram.gguf_file> <cache.n100cache>\n", argv[0]);
        return 1;
    }
    const std::string model_path  = argv[1];
    const std::string engram_path = argv[2];
    const std::string cache_path  = argv[3];

    GgufModelFile gguf;
    gguf.open_and_parse(model_path);

    Qwen4MoeRuntime rt;
    rt.use_q4_hc        = true;
    rt.use_igpu_prefill = true;
    rt.load_cache(gguf, engram_path, cache_path, 144, 3, 4096);

    const int32_t im_end_id = gguf.token_to_id.count("<|im_end|>") ? gguf.token_to_id.at("<|im_end|>") : gguf.eos_id;

    const std::string sys_str =
        "<|im_start|>system\nYou are a helpful, concise assistant. Reply in Polish. Give exact values directly.<|im_end|>\n";
    const std::string doc_str =
        "<|im_start|>user\nZapamietaj ta dokumentacje urzadzenia KRONOS-742X: "
        "zalecany olej silnikowy to SYNTH-9W40, moment dokrecania sruby glowicy wynosi 47 Nm, "
        "a kod serwisowy sterownika to ZETA-8831.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>Zapamietalem dane techniczne KRONOS-742X.<|im_end|>\n";
    const std::string query_str =
        "<|im_start|>user\nJaki olej silnikowy, jaki moment dokrecania sruby glowicy "
        "i jaki kod serwisowy ma urzadzenie KRONOS-742X? Odpowiedz w jednym zdaniu.<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";

    const auto sys_toks   = gguf.encode(sys_str);
    const auto doc_toks   = gguf.encode(doc_str);
    const auto query_toks = gguf.encode(query_str);
    std::printf("\n=== Experiment #5: DeltaNet State Arithmetic (2x2 Ablation on 57B) ===\n");
    std::printf("Tokens: SYS=%zu | DOC=%zu | QUERY=%zu | DN_STATE=%.2f MiB (FP16) | DN_CONV=%.2f MiB (FP32)\n\n",
                sys_toks.size(), doc_toks.size(), query_toks.size(),
                static_cast<double>(rt.dn_state.byte_size()) / (1024.0 * 1024.0),
                static_cast<double>(rt.dn_conv_state.byte_size()) / (1024.0 * 1024.0));

    auto run_greedy_answer = [&](int start_pos, int max_gen) -> std::string {
        int pos = start_pos;
        rt.prefill_tokens(query_toks.data(), static_cast<int>(query_toks.size()), pos, true, nullptr);
        pos += static_cast<int>(query_toks.size());

        std::string ans;
        int32_t tok = rt.argmax_logits_ptr(rt.logits.data());
        for (int g = 0; g < max_gen && pos < rt.max_seq_len - 1; ++g) {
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

    const std::string state_sys_path = "/tmp/exp5_sys.n100state";
    const std::string state_doc_path = "/tmp/exp5_sys_doc.n100state";

    // 1) Prefill SYS and save baseline state
    rt.reset_state();
    rt.prefill_tokens(sys_toks.data(), static_cast<int>(sys_toks.size()), 0, false, nullptr);
    const int pos_sys = static_cast<int>(sys_toks.size());
    std::string err;
    save_qwen4_session_state(rt, pos_sys, state_sys_path, nullptr, &err);

    std::vector<uint16_t> dn_sys(rt.dn_state.size());
    std::memcpy(dn_sys.data(), rt.dn_state.data(), rt.dn_state.byte_size());
    std::vector<float> conv_sys(rt.dn_conv_state.size());
    std::memcpy(conv_sys.data(), rt.dn_conv_state.data(), rt.dn_conv_state.byte_size());

    // Variant C: (-DN, -QSA) Baseline
    const std::string ans_C = run_greedy_answer(pos_sys, 64);
    std::printf("[C  (-DN, -QSA) Baseline]             facts=%d/3 | %s\n", score_facts(ans_C), ans_C.c_str());

    // 2) Restore SYS, prefill DOC, save full SYS+DOC state, compute delta_S = S_doc - S_sys
    int pos_loaded = 0;
    load_qwen4_session_state(rt, state_sys_path, pos_loaded, nullptr, &err);
    rt.prefill_tokens(doc_toks.data(), static_cast<int>(doc_toks.size()), pos_sys, false, nullptr);
    const int pos_doc = pos_sys + static_cast<int>(doc_toks.size());
    save_qwen4_session_state(rt, pos_doc, state_doc_path, nullptr, &err);

    std::vector<float> delta_S(rt.dn_state.size());
    double norm_sys2 = 0.0, norm_delta2 = 0.0;
    for (std::size_t i = 0; i < rt.dn_state.size(); ++i) {
        const float s0 = gguf_f16_to_f32(dn_sys[i]);
        const float s1 = gguf_f16_to_f32(rt.dn_state[i]);
        const float d  = s1 - s0;
        delta_S[i] = d;
        norm_sys2   += static_cast<double>(s0) * static_cast<double>(s0);
        norm_delta2 += static_cast<double>(d) * static_cast<double>(d);
    }
    std::printf("\n[DeltaNet State Stats] ||S_sys||_F=%.2f | ||dS_doc||_F=%.2f | ratio=%.3f\n\n",
                std::sqrt(norm_sys2), std::sqrt(norm_delta2),
                norm_sys2 > 0.0 ? std::sqrt(norm_delta2 / norm_sys2) : 0.0);

    // Variant B: (+DN, +QSA) Full prefill upper bound
    const std::string ans_B = run_greedy_answer(pos_doc, 64);
    std::printf("[B  (+DN, +QSA) Full Prefill]         facts=%d/3 | %s\n", score_facts(ans_B), ans_B.c_str());

    // Variant A1: (+DN, -QSA) Zero-Prefill DeltaNet State Arithmetic (gamma = 1.0, QSA KV = SYS only!)
    load_qwen4_session_state(rt, state_sys_path, pos_loaded, nullptr, &err);
    const double ta0 = Qwen4MoeRuntime::now_ms();
    for (std::size_t i = 0; i < rt.dn_state.size(); ++i) {
        rt.dn_state[i] = gguf_f32_to_f16(gguf_f16_to_f32(dn_sys[i]) + 1.0f * delta_S[i]);
    }
    const double add_ms = Qwen4MoeRuntime::now_ms() - ta0;
    const std::string ans_A1 = run_greedy_answer(pos_sys, 64);
    std::printf("[A1 (+DN, -QSA) Zero-Prefill g=1.0]   facts=%d/3 | add=%.1f ms | %s\n",
                score_facts(ans_A1), add_ms, ans_A1.c_str());

    // Variant A2: (+DN, -QSA) Zero-Prefill DeltaNet State Arithmetic (gamma = 1.5, QSA KV = SYS only!)
    load_qwen4_session_state(rt, state_sys_path, pos_loaded, nullptr, &err);
    for (std::size_t i = 0; i < rt.dn_state.size(); ++i) {
        rt.dn_state[i] = gguf_f32_to_f16(gguf_f16_to_f32(dn_sys[i]) + 1.5f * delta_S[i]);
    }
    const std::string ans_A2 = run_greedy_answer(pos_sys, 64);
    std::printf("[A2 (+DN, -QSA) Zero-Prefill g=1.5]   facts=%d/3 | %s\n", score_facts(ans_A2), ans_A2.c_str());

    // Variant D: (-DN, +QSA) Reverse ablation (10L QSA KV has SYS+DOC, 30L DeltaNet reverted to S_sys!)
    load_qwen4_session_state(rt, state_doc_path, pos_loaded, nullptr, &err);
    std::memcpy(rt.dn_state.data(), dn_sys.data(), rt.dn_state.byte_size());
    std::memcpy(rt.dn_conv_state.data(), conv_sys.data(), rt.dn_conv_state.byte_size());
    const std::string ans_D = run_greedy_answer(pos_doc, 64);
    std::printf("[D  (-DN, +QSA) QSA-Only Ablation]    facts=%d/3 | %s\n", score_facts(ans_D), ans_D.c_str());

    std::error_code ec;
    std::filesystem::remove(state_sys_path, ec);
    std::filesystem::remove(state_doc_path, ec);
    return 0;
}
