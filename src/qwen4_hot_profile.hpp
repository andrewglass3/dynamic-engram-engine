#pragma once

#include "qwen4_moe_runtime.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace n100 {

struct HotProfileHeader {
    uint32_t magic   = 0x50483451U; // "Q4HP"
    uint32_t version = 1U;
    uint32_t n_layers  = Qwen4MoeRuntime::N_LAYERS;
    uint32_t n_experts = Qwen4MoeRuntime::N_EXPERTS;
};

inline std::string default_hot_profile_path() {
    const char *home = std::getenv("HOME");
    std::filesystem::path dir = home ? (std::filesystem::path(home) / ".cache" / "n100-sessions")
                                     : std::filesystem::path("/tmp/n100-sessions");
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    return (dir / "qwen4_hot_experts.profile").string();
}

// Applies a persisted hot-expert frequency profile onto an already-loaded SSD_CACHE runtime:
//   1) Loads only the delta experts (top-H in profile not yet resident in RAM) via pread.
//   2) Pins the top `pin_core` (default 32) hottest experts per layer so sudden topic shifts
//      cannot evict the core Polish/code expert set from Hugepage RAM.
// Returns the number of delta experts swapped into RAM (0 if no profile or already optimal).
inline int apply_hot_expert_profile(Qwen4MoeRuntime &rt, const std::string &path, int pin_core = 32) {
    if (!rt.pinned_hot_ram || rt.hot_experts_per_layer <= 0 || rt.mode != Qwen4RunMode::SSD_CACHE) return 0;
    std::ifstream in(path, std::ios::binary);
    if (!in) return 0;

    HotProfileHeader hdr{};
    in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!in || hdr.magic != 0x50483451U || hdr.version != 1U ||
        hdr.n_layers != Qwen4MoeRuntime::N_LAYERS || hdr.n_experts != Qwen4MoeRuntime::N_EXPERTS) {
        return 0;
    }

    const int H = rt.hot_experts_per_layer;
    const int n_pin = std::min(pin_core, H / 2);
    int total_swaps = 0;

    for (int l = 0; l < Qwen4MoeRuntime::N_LAYERS; ++l) {
        auto &L = rt.layers[static_cast<std::size_t>(l)];
        in.read(reinterpret_cast<char *>(L.exp_profile_hits.data()),
                static_cast<std::streamsize>(L.exp_profile_hits.size() * sizeof(uint32_t)));
        if (!in) break;

        uint64_t sum_hits = 0;
        for (uint32_t h : L.exp_profile_hits) sum_hits += h;
        if (sum_hits < 64) continue;

        std::array<int, Qwen4MoeRuntime::N_EXPERTS> idx{};
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) {
            return L.exp_profile_hits[static_cast<std::size_t>(a)] > L.exp_profile_hits[static_cast<std::size_t>(b)];
        });

        std::array<uint8_t, Qwen4MoeRuntime::N_EXPERTS> want_hot{};
        std::vector<int> missing;
        for (int r = 0; r < H; ++r) {
            const int eid = idx[static_cast<std::size_t>(r)];
            want_hot[static_cast<std::size_t>(eid)] = 1;
            if (L.exp_to_slot[static_cast<std::size_t>(eid)] < 0) missing.push_back(eid);
        }

        // Replace cold-in-profile slots with the missing hot-in-profile experts
        const std::size_t eb = static_cast<std::size_t>(rt.cache.layer_expert_bytes(l));
        std::size_t mi = 0;
        for (int s = H - 1; s >= 0 && mi < missing.size(); --s) {
            const uint16_t cur_eid = L.slot_to_exp[static_cast<std::size_t>(s)];
            if (want_hot[cur_eid]) continue;
            const int new_eid = missing[mi++];
            const int rank = L.exp_to_rank[static_cast<std::size_t>(new_eid)];
            const std::size_t foff = rt.cache.expert_file_offset(l, rank);
            uint8_t *dst = rt.hot_exp_ram[static_cast<std::size_t>(l)].data() + static_cast<std::size_t>(s) * eb;
            Qwen4MoeRuntime::pread_all_fd(rt.cache.mmap_fd, dst, eb, foff);

            L.exp_to_slot[cur_eid] = -1;
            L.exp_to_slot[static_cast<std::size_t>(new_eid)] = static_cast<int16_t>(s);
            L.slot_to_exp[static_cast<std::size_t>(s)] = static_cast<uint16_t>(new_eid);
            L.slot_hits[static_cast<std::size_t>(s)] = 4;
            ++total_swaps;
        }

        // Pin the core top `n_pin` experts so transient topic shifts cannot evict them
        L.slot_pinned.fill(0);
        if (sum_hits >= 500) {
            for (int r = 0; r < n_pin; ++r) {
                const int eid = idx[static_cast<std::size_t>(r)];
                const int slot = L.exp_to_slot[static_cast<std::size_t>(eid)];
                if (slot >= 0) L.slot_pinned[static_cast<std::size_t>(slot)] = 1;
            }
        }
    }
    return total_swaps;
}

inline bool save_hot_expert_profile(const Qwen4MoeRuntime &rt, const std::string &path) {
    if (!rt.pinned_hot_ram || rt.mode != Qwen4RunMode::SSD_CACHE) return false;
    uint64_t total_hits = 0;
    for (int l = 0; l < Qwen4MoeRuntime::N_LAYERS; ++l) {
        for (uint32_t h : rt.layers[static_cast<std::size_t>(l)].exp_profile_hits) total_hits += h;
    }
    if (total_hits < 64) return false;

    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        HotProfileHeader hdr{};
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        for (int l = 0; l < Qwen4MoeRuntime::N_LAYERS; ++l) {
            auto hits = rt.layers[static_cast<std::size_t>(l)].exp_profile_hits;
            uint32_t mx = 0;
            for (uint32_t h : hits) mx = std::max(mx, h);
            if (mx > 100000000U) {
                for (uint32_t &h : hits) h >>= 1;
            }
            out.write(reinterpret_cast<const char *>(hits.data()),
                      static_cast<std::streamsize>(hits.size() * sizeof(uint32_t)));
        }
        out.flush();
        if (!out) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

} // namespace n100
