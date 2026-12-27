#include "xpbd_kernels_impl.inl"

namespace xpbd {

const KernelDispatch &get_scalar_kernels() {
    static const KernelDispatch k = detail::make_kernel_dispatch<simd::ScalarTraits>(SimdBackend::SCALAR);
    return k;
}

const KernelDispatch &get_kernel_dispatch(SimdBackend backend) {
    SimdBackend resolved = resolve_backend(backend);
    switch (resolved) {
        case SimdBackend::AVX512:
            return get_avx512_kernels();
        case SimdBackend::AVX2:
            return get_avx2_kernels();
        case SimdBackend::SSE42:
            return get_sse42_kernels();
        case SimdBackend::SCALAR:
        default:
            return get_scalar_kernels();
    }
}

} // namespace xpbd
