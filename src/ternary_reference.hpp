#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace n100 {

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() noexcept {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
};

// Generates realistic BitNet b1.58-like ternary weights in {-1, 0, +1} (~33% each).
inline void fill_ternary_weights(int8_t *w, std::size_t count, uint64_t seed) {
    SplitMix64 rng(seed);
    for (std::size_t i = 0; i < count; ++i) {
        const uint64_t r = rng.next() % 3;
        w[i] = static_cast<int8_t>(static_cast<int>(r) - 1);
    }
}

// Generates signed int8 activations in [-max_abs, +max_abs].
inline void fill_int8_activations(int8_t *x, std::size_t count, int max_abs, uint64_t seed) {
    SplitMix64 rng(seed);
    const int span = 2 * max_abs + 1;
    for (std::size_t i = 0; i < count; ++i) {
        const int v = static_cast<int>(rng.next() % static_cast<uint64_t>(span)) - max_abs;
        x[i] = static_cast<int8_t>(v);
    }
}

// Exact integer reference GEMV: y[m] = sum_{k=0}^{K-1} W[m, k] * x[k].
inline void gemv_reference_i32(
    const int8_t *w, const int8_t *x, int32_t *y, int M, int K) {
    for (int m = 0; m < M; ++m) {
        int32_t acc = 0;
        const int8_t *row = w + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
        for (int k = 0; k < K; ++k) {
            acc += static_cast<int32_t>(row[k]) * static_cast<int32_t>(x[k]);
        }
        y[m] = acc;
    }
}

} // namespace n100
