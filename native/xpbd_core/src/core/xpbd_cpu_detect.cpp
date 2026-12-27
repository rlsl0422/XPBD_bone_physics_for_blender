#include "xpbd_cpu_detect.h"

#if defined(_MSC_VER)
#include <intrin.h>
#include <immintrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <cpuid.h>
#endif
#endif

namespace xpbd {

namespace {

inline void query_cpuid(int leaf, int subleaf, int regs[4]) {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    __cpuidex(regs, leaf, subleaf);
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid_count(static_cast<unsigned int>(leaf), static_cast<unsigned int>(subleaf), eax, ebx, ecx, edx);
    regs[0] = static_cast<int>(eax);
    regs[1] = static_cast<int>(ebx);
    regs[2] = static_cast<int>(ecx);
    regs[3] = static_cast<int>(edx);
#else
    regs[0] = regs[1] = regs[2] = regs[3] = 0;
#endif
}

inline uint64_t read_xcr0() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    return _xgetbv(0);
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    uint32_t eax = 0, edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}

} // namespace

CpuFeatures detect_cpu_features() {
    CpuFeatures f;
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    int regs[4] = {0, 0, 0, 0};
    query_cpuid(0, 0, regs);
    const int max_leaf = regs[0];
    if (max_leaf >= 1) {
        query_cpuid(1, 0, regs);
        const uint32_t ecx = static_cast<uint32_t>(regs[2]);
        f.has_sse42 = (ecx & (1u << 20)) != 0;
        f.has_osxsave = (ecx & (1u << 27)) != 0;
        f.has_fma = (ecx & (1u << 12)) != 0;
    }
    if (f.has_osxsave && max_leaf >= 7) {
        const uint64_t xcr0 = read_xcr0();
        const bool avx_os_enabled = (xcr0 & 0x6ull) == 0x6ull;
        // XCR0 bits: [1]=SSE, [2]=AVX, [5]=opmask k0-k7, [6]=ZMM_Hi256, [7]=Hi16_ZMM -> 0xE6
        const bool avx512_os_enabled = (xcr0 & 0xE6ull) == 0xE6ull;
        query_cpuid(7, 0, regs);
        const uint32_t ebx = static_cast<uint32_t>(regs[1]);
        if (avx_os_enabled) {
            f.has_avx2 = (ebx & (1u << 5)) != 0;
        }
        if (avx512_os_enabled) {
            f.has_avx512f = (ebx & (1u << 16)) != 0;
            f.has_avx512dq = (ebx & (1u << 17)) != 0;
            f.has_avx512bw = (ebx & (1u << 30)) != 0;
            f.has_avx512vl = (ebx & (1u << 31)) != 0;
            f.has_avx512_usable = f.has_avx512f && f.has_avx512dq && f.has_avx512bw && f.has_avx512vl && f.has_fma;
        }
    }
#endif
    return f;
}

SimdBackend resolve_backend(SimdBackend requested) {
    static const CpuFeatures feats = detect_cpu_features();
    switch (requested) {
        case SimdBackend::AVX512:
            if (feats.has_avx512_usable) {
                return SimdBackend::AVX512;
            }
            if (feats.has_avx2 && feats.has_fma) {
                return SimdBackend::AVX2;
            }
            if (feats.has_sse42) {
                return SimdBackend::SSE42;
            }
            return SimdBackend::SCALAR;
        case SimdBackend::AVX2:
            if (feats.has_avx2 && feats.has_fma) {
                return SimdBackend::AVX2;
            }
            if (feats.has_sse42) {
                return SimdBackend::SSE42;
            }
            return SimdBackend::SCALAR;
        case SimdBackend::SSE42:
            if (feats.has_sse42) {
                return SimdBackend::SSE42;
            }
            return SimdBackend::SCALAR;
        case SimdBackend::SCALAR:
            return SimdBackend::SCALAR;
        case SimdBackend::AUTO:
        default:
            if (feats.has_avx512_usable) {
                return SimdBackend::AVX512;
            }
            if (feats.has_avx2 && feats.has_fma) {
                return SimdBackend::AVX2;
            }
            if (feats.has_sse42) {
                return SimdBackend::SSE42;
            }
            return SimdBackend::SCALAR;
    }
}

const char *backend_name(SimdBackend backend) {
    switch (backend) {
        case SimdBackend::AVX512:
            return "AVX-512";
        case SimdBackend::AVX2:
            return "AVX2";
        case SimdBackend::SSE42:
            return "SSE4.2";
        case SimdBackend::SCALAR:
            return "Scalar";
        case SimdBackend::AUTO:
        default:
            return "Auto";
    }
}

} // namespace xpbd
