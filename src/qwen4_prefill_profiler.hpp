#pragma once
// Lightweight prefill profiler (enabled only when env N100_PREFILL_PROFILE=1).
// Measures the 4 requested prefill buckets + MTP priming + CPU/iGPU frequency/temp telemetry
// without affecting normal runtime performance.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace n100 {

struct Qwen4PrefillProfiler {
    bool enabled = false;

    int    n_tokens       = 0;
    int    n_igpu_chunks  = 0;
    int    n_cpu_chunks   = 0;
    double wall_ms        = 0.0;

    // 1. MoE cold NVMe & MoE CPU compute
    std::uint64_t moe_cold_unique_reads = 0; // actual SSD expert reads (unique cold experts per layer-chunk)
    std::uint64_t moe_cold_bytes        = 0; // actual SSD bytes read
    std::uint64_t moe_hot_unique_sum    = 0; // sum of unique hot experts per layer-chunk
    std::uint64_t moe_layer_chunks      = 0;
    double        moe_io_wait_ms        = 0.0;
    double        moe_cpu_ms            = 0.0;

    // 2. Engram NVMe (4K reads, intra-chunk & global deduplication, IO vs CPU)
    std::uint64_t engram_lookups_total     = 0;
    std::uint64_t engram_unique_in_chunk   = 0;
    std::unordered_set<int32_t> engram_global_seen;
    std::uint64_t engram_row_bytes         = 136;
    double        engram_io_ms             = 0.0;
    double        engram_cpu_ms            = 0.0;

    // 3. iGPU B=64 compute + PL1 frequency/thermal telemetry
    std::uint64_t igpu_submits      = 0;
    double        igpu_compute_ms   = 0.0;
    double        cpu_mhz_sum       = 0.0;
    double        cpu_mhz_min       = 1e9;
    double        cpu_mhz_max       = 0.0;
    double        igpu_mhz_sum      = 0.0;
    double        igpu_mhz_min      = 1e9;
    double        igpu_mhz_max      = 0.0;
    double        temp_c_max        = 0.0;
    int           hw_samples        = 0;

    // 4. CPU DeltaNet / HC / QSA + MTP priming
    double cpu_deltanet_ms = 0.0;
    double cpu_qsa_ms      = 0.0;
    double cpu_hc_ms       = 0.0;
    double mtp_prime_ms    = 0.0;
    double lm_head_ms      = 0.0;

    Qwen4PrefillProfiler() {
        const char *e = std::getenv("N100_PREFILL_PROFILE");
        enabled = (e && e[0] == '1');
    }

    static double read_sysfs_num(const char *path) {
        std::ifstream f(path);
        double v = -1.0;
        if (f >> v) return v;
        return -1.0;
    }

    void sample_hw() {
        if (!enabled) return;
        const double cpu_khz = read_sysfs_num("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq");
        const double gpu_mhz = read_sysfs_num("/sys/class/drm/card1/gt_act_freq_mhz");
        double tc = -1.0;
        for (int z = 0; z < 6; ++z) {
            char p[64];
            std::snprintf(p, sizeof(p), "/sys/class/thermal/thermal_zone%d/temp", z);
            const double t = read_sysfs_num(p);
            if (t > tc) tc = t;
        }
        if (cpu_khz > 0.0) {
            const double mhz = cpu_khz / 1000.0;
            cpu_mhz_sum += mhz;
            cpu_mhz_min = std::min(cpu_mhz_min, mhz);
            cpu_mhz_max = std::max(cpu_mhz_max, mhz);
        }
        if (gpu_mhz >= 0.0) {
            igpu_mhz_sum += gpu_mhz;
            igpu_mhz_min = std::min(igpu_mhz_min, gpu_mhz);
            igpu_mhz_max = std::max(igpu_mhz_max, gpu_mhz);
        }
        if (tc > 0.0) temp_c_max = std::max(temp_c_max, tc / 1000.0);
        ++hw_samples;
    }

    void record_engram_chunk(const std::vector<int32_t> &chunk_rows) {
        if (!enabled || chunk_rows.empty()) return;
        engram_lookups_total += chunk_rows.size();
        std::unordered_set<int32_t> local_seen;
        local_seen.reserve(chunk_rows.size());
        for (int32_t r : chunk_rows) {
            local_seen.insert(r);
            engram_global_seen.insert(r);
        }
        engram_unique_in_chunk += local_seen.size();
    }

    void print_report(bool cold_uring, bool engram_uring) const {
        if (!enabled || n_tokens <= 0) return;
        const double wall_s = wall_ms / 1000.0;
        const double cold_gb = static_cast<double>(moe_cold_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double avg_cold_exp = moe_layer_chunks > 0
            ? static_cast<double>(moe_cold_unique_reads) / static_cast<double>(moe_layer_chunks) : 0.0;
        const double avg_hot_exp = moe_layer_chunks > 0
            ? static_cast<double>(moe_hot_unique_sum) / static_cast<double>(moe_layer_chunks) : 0.0;
        const double chunk_dup_pct = engram_lookups_total > 0
            ? 100.0 * (1.0 - static_cast<double>(engram_unique_in_chunk) / static_cast<double>(engram_lookups_total)) : 0.0;
        const double global_dup_pct = engram_lookups_total > 0
            ? 100.0 * (1.0 - static_cast<double>(engram_global_seen.size()) / static_cast<double>(engram_lookups_total)) : 0.0;
        const double engram_4k_gb = static_cast<double>(engram_lookups_total) * 4096.0 / (1024.0 * 1024.0 * 1024.0);
        const double engram_uniq_mib = static_cast<double>(engram_global_seen.size() * engram_row_bytes) / (1024.0 * 1024.0);
        const double pct = 100.0 / std::max(wall_ms, 1e-6);

        std::fprintf(stderr,
            "\n==================== [PREFILL-PROFILE] %d tokens | wall %.2f s (%.2f tok/s) ====================\n"
            "  Chunks : iGPU B=64=%d | CPU B=4=%d | Cold I/O=%s | Engram I/O=%s\n"
            "  1. MoE Cold NVMe : %.3f GiB read (%llu unique cold exp reads, avg %.1f cold + %.1f hot / layer-chunk)\n"
            "                     io_wait = %.2f s (%.1f%%) | eff NVMe = %.1f MiB/s | MoE CPU compute = %.2f s (%.1f%%)\n"
            "  2. Engram NVMe   : %llu lookups (~%.3f GiB 4K reads) | chunk-dup = %.1f%% | global-dup = %.1f%% (%zu uniq rows = %.2f MiB raw)\n"
            "                     engram_io = %.2f s (%.1f%%) | engram_cpu = %.2f s (%.1f%%)\n"
            "  3. iGPU B=64     : %.2f s (%.1f%%) across %llu submits | CPU MHz avg=%.0f (min %.0f / max %.0f) | iGPU MHz avg=%.0f (min %.0f / max %.0f) | maxTemp=%.1f C\n"
            "  4. CPU Layers    : DeltaNet = %.2f s (%.1f%%) | QSA = %.2f s (%.1f%%) | HC = %.2f s (%.1f%%) | MTP prime = %.2f s (%.1f%%) | lm_head = %.2f s\n"
            "=================================================================================================\n",
            n_tokens, wall_s, static_cast<double>(n_tokens) / std::max(wall_s, 1e-6),
            n_igpu_chunks, n_cpu_chunks,
            cold_uring ? "io_uring" : "pread",
            engram_uring ? "io_uring" : "pread",
            cold_gb, static_cast<unsigned long long>(moe_cold_unique_reads), avg_cold_exp, avg_hot_exp,
            moe_io_wait_ms / 1000.0, moe_io_wait_ms * pct,
            moe_io_wait_ms > 0.0 ? (static_cast<double>(moe_cold_bytes) / (1024.0 * 1024.0)) / (moe_io_wait_ms / 1000.0) : 0.0,
            moe_cpu_ms / 1000.0, moe_cpu_ms * pct,
            static_cast<unsigned long long>(engram_lookups_total), engram_4k_gb,
            chunk_dup_pct, global_dup_pct, engram_global_seen.size(), engram_uniq_mib,
            engram_io_ms / 1000.0, engram_io_ms * pct,
            engram_cpu_ms / 1000.0, engram_cpu_ms * pct,
            igpu_compute_ms / 1000.0, igpu_compute_ms * pct, static_cast<unsigned long long>(igpu_submits),
            hw_samples > 0 ? cpu_mhz_sum / hw_samples : 0.0,
            hw_samples > 0 ? cpu_mhz_min : 0.0, hw_samples > 0 ? cpu_mhz_max : 0.0,
            hw_samples > 0 ? igpu_mhz_sum / hw_samples : 0.0,
            hw_samples > 0 ? igpu_mhz_min : 0.0, hw_samples > 0 ? igpu_mhz_max : 0.0,
            temp_c_max,
            cpu_deltanet_ms / 1000.0, cpu_deltanet_ms * pct,
            cpu_qsa_ms / 1000.0, cpu_qsa_ms * pct,
            cpu_hc_ms / 1000.0, cpu_hc_ms * pct,
            mtp_prime_ms / 1000.0, mtp_prime_ms * pct,
            lm_head_ms / 1000.0);
    }

    void release_scratch() {
        std::unordered_set<int32_t>().swap(engram_global_seen);
    }
};

} // namespace n100
