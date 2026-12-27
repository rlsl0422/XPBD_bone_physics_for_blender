#pragma once

#include <cstdint>

namespace xpbd {

enum class SimdBackend : int32_t {
    AUTO = 0,
    SCALAR = 1,
    SSE42 = 2,
    AVX2 = 3,
    AVX512 = 4,
};

struct CpuFeatures {
    bool has_sse42 = false;
    bool has_osxsave = false;
    bool has_avx2 = false;
    bool has_fma = false;
    bool has_avx512f = false;
    bool has_avx512vl = false;
    bool has_avx512dq = false;
    bool has_avx512bw = false;
    bool has_avx512_usable = false;
};

CpuFeatures detect_cpu_features();
SimdBackend resolve_backend(SimdBackend requested);
const char *backend_name(SimdBackend backend);

} // namespace xpbd
