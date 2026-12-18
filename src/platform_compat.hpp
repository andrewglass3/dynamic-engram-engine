#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#ifdef NGROUPS
#undef NGROUPS
#endif
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define N100_ARCH_X86_64 1
#else
#define N100_ARCH_X86_64 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define N100_ARCH_ARM64 1
#include <arm_neon.h>
#else
#define N100_ARCH_ARM64 0
#endif

namespace n100 {

inline int open_direct_readonly(const char *path) noexcept {
#if defined(O_DIRECT)
    int fd = ::open(path, O_RDONLY | O_DIRECT);
    if (fd >= 0) return fd;
    return ::open(path, O_RDONLY);
#elif defined(F_NOCACHE)
    int fd = ::open(path, O_RDONLY);
    if (fd >= 0) {
        ::fcntl(fd, F_NOCACHE, 1);
    }
    return fd;
#else
    return ::open(path, O_RDONLY);
#endif
}

inline void advise_dontneed(int fd, off_t offset, off_t len) noexcept {
#if defined(POSIX_FADV_DONTNEED)
    ::posix_fadvise(fd, offset, len, POSIX_FADV_DONTNEED);
#else
    (void)fd;
    (void)offset;
    (void)len;
#endif
}

inline void prefetch_t0(const void *ptr) noexcept {
    __builtin_prefetch(ptr, 0, 3);
}

inline void prefetch_t1(const void *ptr) noexcept {
    __builtin_prefetch(ptr, 0, 2);
}

inline float fp16_bits_to_f32(uint16_t h) noexcept {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__clang__))
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp  = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400U) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFU;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000U | (mant << 13);
    } else {
        bits = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_FP16_SCALAR_ARITHMETIC) || defined(__clang__))
    __fp16 v = static_cast<__fp16>(f);
    uint16_t h = 0;
    std::memcpy(&h, &v, sizeof(h));
    return h;
#else
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000U;
    const int32_t exp   = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
    const uint32_t mant = bits & 0x007FFFFFU;
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00U | (exp == 128 && mant ? 0x0200U : 0U));
    }
    if (exp < -14) {
        if (exp < -24) return static_cast<uint16_t>(sign);
        const uint32_t m = (mant | 0x00800000U) >> static_cast<unsigned>(-14 - exp + 13);
        return static_cast<uint16_t>(sign | m);
    }
    const uint32_t r = mant + 0x00001000U;
    if (r & 0x00800000U) {
        const int32_t e2 = exp + 1;
        if (e2 > 15) return static_cast<uint16_t>(sign | 0x7C00U);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e2 + 15) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 15) << 10) | (r >> 13));
#endif
}

inline uint32_t portable_pdep_u32(uint32_t src, uint32_t mask) noexcept {
    uint32_t res = 0;
    uint32_t bb = 1;
    while (mask != 0) {
        const uint32_t lsb = mask & static_cast<uint32_t>(-static_cast<int32_t>(mask));
        if (src & bb) res |= lsb;
        mask ^= lsb;
        bb <<= 1;
    }
    return res;
}

inline uint64_t portable_pdep_u64(uint64_t src, uint64_t mask) noexcept {
    uint64_t res = 0;
    uint64_t bb = 1;
    while (mask != 0) {
        const uint64_t lsb = mask & static_cast<uint64_t>(-static_cast<int64_t>(mask));
        if (src & bb) res |= lsb;
        mask ^= lsb;
        bb <<= 1;
    }
    return res;
}

inline uint64_t portable_bzhi_u64(uint64_t src, unsigned idx) noexcept {
    if (idx >= 64U) return src;
    return src & ((1ULL << idx) - 1ULL);
}

inline double platform_vmrss_mib() noexcept {
#if defined(__APPLE__)
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    return 0.0;
#endif
}

inline double platform_mem_available_mib() noexcept {
#if defined(__APPLE__)
    vm_size_t page_size = 0;
    host_page_size(mach_host_self(), &page_size);
    vm_statistics64_data_t vm_stat{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          reinterpret_cast<host_info64_t>(&vm_stat), &count) == KERN_SUCCESS) {
        const uint64_t avail_pages =
            static_cast<uint64_t>(vm_stat.free_count) +
            static_cast<uint64_t>(vm_stat.inactive_count) +
            static_cast<uint64_t>(vm_stat.speculative_count);
        return static_cast<double>(avail_pages * static_cast<uint64_t>(page_size)) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    return 0.0;
#endif
}

} // namespace n100
