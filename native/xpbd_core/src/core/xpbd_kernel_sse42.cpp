#include "xpbd_kernels_impl.inl"

namespace xpbd {

const KernelDispatch &get_sse42_kernels() {
#if defined(XPBD_COMPILE_SSE42)
    static const KernelDispatch k = detail::make_kernel_dispatch<simd::Sse42Traits>(SimdBackend::SSE42);
    return k;
#else
    return get_scalar_kernels();
#endif
}

} // namespace xpbd
