#include "xpbd_kernels_impl.inl"

namespace xpbd {

const KernelDispatch &get_avx2_kernels() {
#if defined(XPBD_COMPILE_AVX2)
    static const KernelDispatch k = detail::make_kernel_dispatch<simd::Avx2Traits>(SimdBackend::AVX2);
    return k;
#else
    return get_sse42_kernels();
#endif
}

} // namespace xpbd
