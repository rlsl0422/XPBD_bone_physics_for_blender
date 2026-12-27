#include "xpbd_kernels_impl.inl"

namespace xpbd {

const KernelDispatch &get_avx512_kernels() {
#if defined(XPBD_COMPILE_AVX512)
    static const KernelDispatch k = detail::make_kernel_dispatch<simd::Avx512Traits>(SimdBackend::AVX512);
    return k;
#else
    return get_avx2_kernels();
#endif
}

} // namespace xpbd
