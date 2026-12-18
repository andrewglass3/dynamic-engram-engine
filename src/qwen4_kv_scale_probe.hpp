#pragma once
// Diagnostic only (env N100_KSTATS=1): measures INT8 quantization error of real K vectors
// with one scale per head (256 dims) vs one scale per 32-dim block. Prints a summary at exit.
#include "qwen4_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace n100 {

struct Qwen4KvScaleProbe {
    double sig = 0.0, err_head = 0.0, err_blk = 0.0;
    double ratio_sum = 0.0, ratio_max = 0.0;
    long   n_vec = 0, n_vec_bad_head = 0;
    bool   enabled = false;

    Qwen4KvScaleProbe() { const char *e = std::getenv("N100_KSTATS"); enabled = (e && e[0] == '1'); }
    ~Qwen4KvScaleProbe() {
        if (!enabled || n_vec == 0) return;
        std::fprintf(stderr,
            "[KSTATS] %ld real K head-vectors (d=256): SNR per-head %.2f dB | per-block-32 %.2f dB | "
            "amax/rms mean %.1f max %.1f | vectors with per-head SNR<35 dB: %.1f%%\n",
            n_vec, 10.0 * std::log10(sig / std::max(err_head, 1e-30)),
            10.0 * std::log10(sig / std::max(err_blk, 1e-30)),
            ratio_sum / static_cast<double>(n_vec), ratio_max,
            100.0 * static_cast<double>(n_vec_bad_head) / static_cast<double>(n_vec));
    }

    void observe(const float *k, int n) {
        if (!enabled) return;
        double s = 0.0, amax = 0.0;
        for (int i = 0; i < n; ++i) { s += static_cast<double>(k[i]) * k[i]; amax = std::max(amax, static_cast<double>(std::fabs(k[i]))); }
        if (s <= 0.0) return;
        int8_t q[256]; uint16_t sc;
        q4_quantize_kv_head_i8(k, q, &sc, n);
        double eh = 0.0;
        const float sh = gguf_f16_to_f32(sc);
        for (int i = 0; i < n; ++i) { const double d = k[i] - q[i] * sh; eh += d * d; }
        double eb = 0.0;
        for (int b = 0; b < n / 32; ++b) {
            int8_t qb[32]; uint16_t scb;
            q4_quantize_kv_head_i8(k + b * 32, qb, &scb, 32);
            const float sb = gguf_f16_to_f32(scb);
            for (int i = 0; i < 32; ++i) { const double d = k[b * 32 + i] - qb[i] * sb; eb += d * d; }
        }
        sig += s; err_head += eh; err_blk += eb;
        const double ratio = amax / std::sqrt(s / n);
        ratio_sum += ratio; ratio_max = std::max(ratio_max, ratio);
        ++n_vec;
        if (10.0 * std::log10(s / std::max(eh, 1e-30)) < 35.0) ++n_vec_bad_head;
    }
};

} // namespace n100
