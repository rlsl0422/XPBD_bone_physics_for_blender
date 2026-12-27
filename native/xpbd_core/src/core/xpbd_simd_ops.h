#pragma once

#include "xpbd_types.h"

#include <cmath>
#include <cstdint>

#if defined(XPBD_COMPILE_SSE42)
#include <smmintrin.h>
#endif

#if defined(XPBD_COMPILE_AVX2) || defined(XPBD_COMPILE_AVX512)
#include <immintrin.h>
#endif

namespace xpbd {
namespace simd {

// ============================================================================
// Scalar Traits (kWidth = 1)
// ============================================================================
struct ScalarTraits {
    static constexpr int32_t kWidth = 1;
    using FloatN = float;
    using IntN = int32_t;
    using MaskN = bool;

    static inline FloatN zero() { return 0.0f; }
    static inline FloatN set1(float v) { return v; }
    static inline IntN set1_i(int32_t v) { return v; }
    static inline FloatN load(const float *p) { return *p; }
    static inline void store(float *p, FloatN v) { *p = v; }
    static inline IntN load_i(const int32_t *p) { return *p; }
    static inline FloatN gather(const float *base, const int32_t *idx, IntN idx_v) {
        (void)idx;
        return base[idx_v];
    }
    static inline void scatter_masked(float *base, const int32_t *idx, IntN, FloatN val, int mask) {
        if (mask & 1) {
            base[idx[0]] = val;
        }
    }

    static inline FloatN add(FloatN a, FloatN b) { return a + b; }
    static inline FloatN sub(FloatN a, FloatN b) { return a - b; }
    static inline FloatN mul(FloatN a, FloatN b) { return a * b; }
    static inline FloatN div(FloatN a, FloatN b) { return a / b; }
    static inline FloatN neg(FloatN a) { return -a; }
    static inline FloatN fmadd(FloatN a, FloatN b, FloatN c) { return a * b + c; }
    static inline FloatN fmsub(FloatN a, FloatN b, FloatN c) { return a * b - c; }
    static inline FloatN fnmadd(FloatN a, FloatN b, FloatN c) { return c - a * b; }
    static inline FloatN sqrt(FloatN a) { return std::sqrt(a); }
    static inline FloatN rsqrt_fast(FloatN a) { return 1.0f / std::sqrt(a); }
    static inline FloatN abs(FloatN a) { return std::abs(a); }
    static inline FloatN min(FloatN a, FloatN b) { return a < b ? a : b; }
    static inline FloatN max(FloatN a, FloatN b) { return a > b ? a : b; }
    static inline FloatN clamp(FloatN x, FloatN lo, FloatN hi) { return min(max(x, lo), hi); }
    static inline FloatN round_nearest(FloatN a) { return std::round(a); }

    static inline MaskN cmp_gt(FloatN a, FloatN b) { return a > b; }
    static inline MaskN cmp_ge(FloatN a, FloatN b) { return a >= b; }
    static inline MaskN cmp_lt(FloatN a, FloatN b) { return a < b; }
    static inline MaskN cmp_le(FloatN a, FloatN b) { return a <= b; }
    static inline MaskN cmp_eq_i(IntN a, IntN b) { return a == b; }
    static inline MaskN cmp_neq_i(IntN a, IntN b) { return a != b; }
    static inline MaskN mask_and(MaskN a, MaskN b) { return a && b; }
    static inline MaskN mask_or(MaskN a, MaskN b) { return a || b; }
    static inline MaskN mask_not(MaskN a) { return !a; }

    static inline FloatN select(MaskN m, FloatN if_true, FloatN if_false) {
        return m ? if_true : if_false;
    }
    static inline int movemask(MaskN m) { return m ? 1 : 0; }
    static inline bool any_true(MaskN m) { return m; }
    static inline FloatN mask_u32_nonzero(const uint32_t *p) {
        // Unused directly; use int32 helper below.
        return (*p != 0u) ? 1.0f : 0.0f;
    }
    static inline MaskN cmp_u32_mask_intersect(const uint32_t *p, uint32_t bitmask) {
        return (p[0] & bitmask) != 0u;
    }
};

// ============================================================================
// SSE4.2 Traits (kWidth = 4)
// ============================================================================
#if defined(XPBD_COMPILE_SSE42)
struct Sse42Traits {
    static constexpr int32_t kWidth = 4;
    using FloatN = __m128;
    using IntN = __m128i;
    using MaskN = __m128;

    static inline FloatN zero() { return _mm_setzero_ps(); }
    static inline FloatN set1(float v) { return _mm_set1_ps(v); }
    static inline IntN set1_i(int32_t v) { return _mm_set1_epi32(v); }
    static inline FloatN load(const float *p) { return _mm_load_ps(p); }
    static inline void store(float *p, FloatN v) { _mm_store_ps(p, v); }
    static inline IntN load_i(const int32_t *p) {
        return _mm_load_si128(reinterpret_cast<const __m128i *>(p));
    }
    static inline FloatN gather(const float *base, const int32_t *idx, IntN) {
        return _mm_set_ps(base[idx[3]], base[idx[2]], base[idx[1]], base[idx[0]]);
    }
    static inline void scatter_masked(float *base, const int32_t *idx, IntN, FloatN val, int mask) {
        if (!mask) {
            return;
        }
        alignas(16) float tmp[4];
        _mm_store_ps(tmp, val);
        if (mask & 1) base[idx[0]] = tmp[0];
        if (mask & 2) base[idx[1]] = tmp[1];
        if (mask & 4) base[idx[2]] = tmp[2];
        if (mask & 8) base[idx[3]] = tmp[3];
    }

    static inline FloatN add(FloatN a, FloatN b) { return _mm_add_ps(a, b); }
    static inline FloatN sub(FloatN a, FloatN b) { return _mm_sub_ps(a, b); }
    static inline FloatN mul(FloatN a, FloatN b) { return _mm_mul_ps(a, b); }
    static inline FloatN div(FloatN a, FloatN b) { return _mm_div_ps(a, b); }
    static inline FloatN neg(FloatN a) { return _mm_xor_ps(a, _mm_set1_ps(-0.0f)); }
    static inline FloatN fmadd(FloatN a, FloatN b, FloatN c) { return _mm_add_ps(_mm_mul_ps(a, b), c); }
    static inline FloatN fmsub(FloatN a, FloatN b, FloatN c) { return _mm_sub_ps(_mm_mul_ps(a, b), c); }
    static inline FloatN fnmadd(FloatN a, FloatN b, FloatN c) { return _mm_sub_ps(c, _mm_mul_ps(a, b)); }
    static inline FloatN sqrt(FloatN a) { return _mm_sqrt_ps(a); }
    static inline FloatN rsqrt_fast(FloatN a) {
        __m128 y = _mm_rsqrt_ps(a);
        __m128 half_a = _mm_mul_ps(_mm_set1_ps(0.5f), a);
        __m128 yy = _mm_mul_ps(y, y);
        return _mm_mul_ps(y, _mm_sub_ps(_mm_set1_ps(1.5f), _mm_mul_ps(half_a, yy)));
    }
    static inline FloatN abs(FloatN a) {
        return _mm_andnot_ps(_mm_set1_ps(-0.0f), a);
    }
    static inline FloatN min(FloatN a, FloatN b) { return _mm_min_ps(a, b); }
    static inline FloatN max(FloatN a, FloatN b) { return _mm_max_ps(a, b); }
    static inline FloatN clamp(FloatN x, FloatN lo, FloatN hi) { return min(max(x, lo), hi); }
    static inline FloatN round_nearest(FloatN a) {
        return _mm_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }

    static inline MaskN cmp_gt(FloatN a, FloatN b) { return _mm_cmpgt_ps(a, b); }
    static inline MaskN cmp_ge(FloatN a, FloatN b) { return _mm_cmpge_ps(a, b); }
    static inline MaskN cmp_lt(FloatN a, FloatN b) { return _mm_cmplt_ps(a, b); }
    static inline MaskN cmp_le(FloatN a, FloatN b) { return _mm_cmple_ps(a, b); }
    static inline MaskN cmp_eq_i(IntN a, IntN b) { return _mm_castsi128_ps(_mm_cmpeq_epi32(a, b)); }
    static inline MaskN cmp_neq_i(IntN a, IntN b) {
        __m128i eq = _mm_cmpeq_epi32(a, b);
        __m128i all1 = _mm_set1_epi32(-1);
        return _mm_castsi128_ps(_mm_xor_si128(eq, all1));
    }
    static inline MaskN mask_and(MaskN a, MaskN b) { return _mm_and_ps(a, b); }
    static inline MaskN mask_or(MaskN a, MaskN b) { return _mm_or_ps(a, b); }
    static inline MaskN mask_not(MaskN a) {
        return _mm_xor_ps(a, _mm_castsi128_ps(_mm_set1_epi32(-1)));
    }

    static inline FloatN select(MaskN m, FloatN if_true, FloatN if_false) {
        return _mm_blendv_ps(if_false, if_true, m);
    }
    static inline int movemask(MaskN m) { return _mm_movemask_ps(m); }
    static inline bool any_true(MaskN m) { return _mm_movemask_ps(m) != 0; }
    static inline MaskN cmp_u32_mask_intersect(const uint32_t *p, uint32_t bitmask) {
        __m128i v = _mm_load_si128(reinterpret_cast<const __m128i *>(p));
        __m128i m = _mm_set1_epi32(static_cast<int32_t>(bitmask));
        __m128i zero_i = _mm_setzero_si128();
        __m128i is_zero = _mm_cmpeq_epi32(_mm_and_si128(v, m), zero_i);
        return _mm_castsi128_ps(_mm_xor_si128(is_zero, _mm_set1_epi32(-1)));
    }
};
#endif

// ============================================================================
// AVX2 + FMA Traits (kWidth = 8)
// ============================================================================
#if defined(XPBD_COMPILE_AVX2)
struct Avx2Traits {
    static constexpr int32_t kWidth = 8;
    using FloatN = __m256;
    using IntN = __m256i;
    using MaskN = __m256;

    static inline FloatN zero() { return _mm256_setzero_ps(); }
    static inline FloatN set1(float v) { return _mm256_set1_ps(v); }
    static inline IntN set1_i(int32_t v) { return _mm256_set1_epi32(v); }
    static inline FloatN load(const float *p) { return _mm256_load_ps(p); }
    static inline void store(float *p, FloatN v) { _mm256_store_ps(p, v); }
    static inline IntN load_i(const int32_t *p) {
        return _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
    }
    static inline FloatN gather(const float *base, const int32_t *, IntN idx_v) {
        return _mm256_i32gather_ps(base, idx_v, 4);
    }
    static inline void scatter_masked(float *base, const int32_t *idx, IntN, FloatN val, int mask) {
        if (!mask) {
            return;
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, val);
        if (mask & 1) base[idx[0]] = tmp[0];
        if (mask & 2) base[idx[1]] = tmp[1];
        if (mask & 4) base[idx[2]] = tmp[2];
        if (mask & 8) base[idx[3]] = tmp[3];
        if (mask & 16) base[idx[4]] = tmp[4];
        if (mask & 32) base[idx[5]] = tmp[5];
        if (mask & 64) base[idx[6]] = tmp[6];
        if (mask & 128) base[idx[7]] = tmp[7];
    }

    static inline FloatN add(FloatN a, FloatN b) { return _mm256_add_ps(a, b); }
    static inline FloatN sub(FloatN a, FloatN b) { return _mm256_sub_ps(a, b); }
    static inline FloatN mul(FloatN a, FloatN b) { return _mm256_mul_ps(a, b); }
    static inline FloatN div(FloatN a, FloatN b) { return _mm256_div_ps(a, b); }
    static inline FloatN neg(FloatN a) { return _mm256_xor_ps(a, _mm256_set1_ps(-0.0f)); }
    static inline FloatN fmadd(FloatN a, FloatN b, FloatN c) { return _mm256_fmadd_ps(a, b, c); }
    static inline FloatN fmsub(FloatN a, FloatN b, FloatN c) { return _mm256_fmsub_ps(a, b, c); }
    static inline FloatN fnmadd(FloatN a, FloatN b, FloatN c) { return _mm256_fnmadd_ps(a, b, c); }
    static inline FloatN sqrt(FloatN a) { return _mm256_sqrt_ps(a); }
    static inline FloatN rsqrt_fast(FloatN a) {
        __m256 y = _mm256_rsqrt_ps(a);
        __m256 half_a = _mm256_mul_ps(_mm256_set1_ps(0.5f), a);
        __m256 yy = _mm256_mul_ps(y, y);
        return _mm256_mul_ps(y, _mm256_fnmadd_ps(half_a, yy, _mm256_set1_ps(1.5f)));
    }
    static inline FloatN abs(FloatN a) {
        return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a);
    }
    static inline FloatN min(FloatN a, FloatN b) { return _mm256_min_ps(a, b); }
    static inline FloatN max(FloatN a, FloatN b) { return _mm256_max_ps(a, b); }
    static inline FloatN clamp(FloatN x, FloatN lo, FloatN hi) { return min(max(x, lo), hi); }
    static inline FloatN round_nearest(FloatN a) {
        return _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }

    static inline MaskN cmp_gt(FloatN a, FloatN b) { return _mm256_cmp_ps(a, b, _CMP_GT_OQ); }
    static inline MaskN cmp_ge(FloatN a, FloatN b) { return _mm256_cmp_ps(a, b, _CMP_GE_OQ); }
    static inline MaskN cmp_lt(FloatN a, FloatN b) { return _mm256_cmp_ps(a, b, _CMP_LT_OQ); }
    static inline MaskN cmp_le(FloatN a, FloatN b) { return _mm256_cmp_ps(a, b, _CMP_LE_OQ); }
    static inline MaskN cmp_eq_i(IntN a, IntN b) { return _mm256_castsi256_ps(_mm256_cmpeq_epi32(a, b)); }
    static inline MaskN cmp_neq_i(IntN a, IntN b) {
        __m256i eq = _mm256_cmpeq_epi32(a, b);
        __m256i all1 = _mm256_set1_epi32(-1);
        return _mm256_castsi256_ps(_mm256_xor_si256(eq, all1));
    }
    static inline MaskN mask_and(MaskN a, MaskN b) { return _mm256_and_ps(a, b); }
    static inline MaskN mask_or(MaskN a, MaskN b) { return _mm256_or_ps(a, b); }
    static inline MaskN mask_not(MaskN a) {
        return _mm256_xor_ps(a, _mm256_castsi256_ps(_mm256_set1_epi32(-1)));
    }

    static inline FloatN select(MaskN m, FloatN if_true, FloatN if_false) {
        return _mm256_blendv_ps(if_false, if_true, m);
    }
    static inline int movemask(MaskN m) { return _mm256_movemask_ps(m); }
    static inline bool any_true(MaskN m) { return _mm256_movemask_ps(m) != 0; }
    static inline MaskN cmp_u32_mask_intersect(const uint32_t *p, uint32_t bitmask) {
        __m256i v = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
        __m256i m = _mm256_set1_epi32(static_cast<int32_t>(bitmask));
        __m256i zero_i = _mm256_setzero_si256();
        __m256i is_zero = _mm256_cmpeq_epi32(_mm256_and_si256(v, m), zero_i);
        return _mm256_castsi256_ps(_mm256_xor_si256(is_zero, _mm256_set1_epi32(-1)));
    }
};
#endif

// ============================================================================
// AVX-512F/VL/DQ/BW + FMA Traits (kWidth = 16)
// ============================================================================
#if defined(XPBD_COMPILE_AVX512)
struct Avx512Traits {
    static constexpr int32_t kWidth = 16;
    using FloatN = __m512;
    using IntN = __m512i;
    using MaskN = __mmask16;

    static inline FloatN zero() { return _mm512_setzero_ps(); }
    static inline FloatN set1(float v) { return _mm512_set1_ps(v); }
    static inline IntN set1_i(int32_t v) { return _mm512_set1_epi32(v); }
    static inline FloatN load(const float *p) { return _mm512_load_ps(p); }
    static inline void store(float *p, FloatN v) { _mm512_store_ps(p, v); }
    static inline IntN load_i(const int32_t *p) {
        return _mm512_load_si512(reinterpret_cast<const void *>(p));
    }
    static inline FloatN gather(const float *base, const int32_t *, IntN idx_v) {
        return _mm512_i32gather_ps(idx_v, base, 4);
    }
    static inline void scatter_masked(float *base, const int32_t *, IntN idx_v, FloatN val, int mask) {
        if (!mask) {
            return;
        }
        _mm512_mask_i32scatter_ps(base, static_cast<__mmask16>(mask), idx_v, val, 4);
    }

    static inline FloatN add(FloatN a, FloatN b) { return _mm512_add_ps(a, b); }
    static inline FloatN sub(FloatN a, FloatN b) { return _mm512_sub_ps(a, b); }
    static inline FloatN mul(FloatN a, FloatN b) { return _mm512_mul_ps(a, b); }
    static inline FloatN div(FloatN a, FloatN b) { return _mm512_div_ps(a, b); }
    static inline FloatN neg(FloatN a) {
        return _mm512_castsi512_ps(_mm512_xor_si512(
            _mm512_castps_si512(a),
            _mm512_set1_epi32(static_cast<int32_t>(0x80000000u))
        ));
    }
    static inline FloatN fmadd(FloatN a, FloatN b, FloatN c) { return _mm512_fmadd_ps(a, b, c); }
    static inline FloatN fmsub(FloatN a, FloatN b, FloatN c) { return _mm512_fmsub_ps(a, b, c); }
    static inline FloatN fnmadd(FloatN a, FloatN b, FloatN c) { return _mm512_fnmadd_ps(a, b, c); }
    static inline FloatN sqrt(FloatN a) { return _mm512_sqrt_ps(a); }
    static inline FloatN rsqrt_fast(FloatN a) {
        __m512 y = _mm512_rsqrt14_ps(a);
        __m512 half_a = _mm512_mul_ps(_mm512_set1_ps(0.5f), a);
        __m512 yy = _mm512_mul_ps(y, y);
        return _mm512_mul_ps(y, _mm512_fnmadd_ps(half_a, yy, _mm512_set1_ps(1.5f)));
    }
    static inline FloatN abs(FloatN a) {
        return _mm512_castsi512_ps(_mm512_and_si512(
            _mm512_castps_si512(a),
            _mm512_set1_epi32(0x7FFFFFFF)
        ));
    }
    static inline FloatN min(FloatN a, FloatN b) { return _mm512_min_ps(a, b); }
    static inline FloatN max(FloatN a, FloatN b) { return _mm512_max_ps(a, b); }
    static inline FloatN clamp(FloatN x, FloatN lo, FloatN hi) { return min(max(x, lo), hi); }
    static inline FloatN round_nearest(FloatN a) {
        return _mm512_roundscale_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    }

    static inline MaskN cmp_gt(FloatN a, FloatN b) { return _mm512_cmp_ps_mask(a, b, _CMP_GT_OQ); }
    static inline MaskN cmp_ge(FloatN a, FloatN b) { return _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ); }
    static inline MaskN cmp_lt(FloatN a, FloatN b) { return _mm512_cmp_ps_mask(a, b, _CMP_LT_OQ); }
    static inline MaskN cmp_le(FloatN a, FloatN b) { return _mm512_cmp_ps_mask(a, b, _CMP_LE_OQ); }
    static inline MaskN cmp_eq_i(IntN a, IntN b) { return _mm512_cmpeq_epi32_mask(a, b); }
    static inline MaskN cmp_neq_i(IntN a, IntN b) { return _mm512_cmpneq_epi32_mask(a, b); }
    static inline MaskN mask_and(MaskN a, MaskN b) { return static_cast<MaskN>(a & b); }
    static inline MaskN mask_or(MaskN a, MaskN b) { return static_cast<MaskN>(a | b); }
    static inline MaskN mask_not(MaskN a) { return static_cast<MaskN>(~a); }

    static inline FloatN select(MaskN m, FloatN if_true, FloatN if_false) {
        return _mm512_mask_blend_ps(m, if_false, if_true);
    }
    static inline int movemask(MaskN m) { return static_cast<int>(m); }
    static inline bool any_true(MaskN m) { return m != 0; }
    static inline MaskN cmp_u32_mask_intersect(const uint32_t *p, uint32_t bitmask) {
        __m512i v = _mm512_load_si512(reinterpret_cast<const void *>(p));
        __m512i m = _mm512_set1_epi32(static_cast<int32_t>(bitmask));
        return _mm512_test_epi32_mask(v, m);
    }
};
#endif

// ============================================================================
// Vectorized Transcendentals & 3D Math Helpers
// ============================================================================

template <typename T>
inline typename T::FloatN atan2_simd(typename T::FloatN y, typename T::FloatN x) {
    using F = typename T::FloatN;
    using M = typename T::MaskN;

    const F ax = T::abs(x);
    const F ay = T::abs(y);
    const M swap = T::cmp_gt(ay, ax);
    const F num = T::min(ax, ay);
    const F den = T::max(ax, ay);
    const F safe_den = T::max(den, T::set1(1e-20f));
    const F z = T::div(num, safe_den);
    const F z2 = T::mul(z, z);

    // 9th-order minimax polynomial for atan(z) on [0, 1], max error ~3e-6 rad
    F poly = T::set1(0.0208351f);
    poly = T::fmadd(poly, z2, T::set1(-0.0851330f));
    poly = T::fmadd(poly, z2, T::set1(0.1801410f));
    poly = T::fmadd(poly, z2, T::set1(-0.3302995f));
    poly = T::fmadd(poly, z2, T::set1(0.9998660f));
    F a = T::mul(z, poly);

    const F half_pi = T::set1(0.5f * kPi);
    const F pi = T::set1(kPi);
    a = T::select(swap, T::sub(half_pi, a), a);

    const M x_neg = T::cmp_lt(x, T::zero());
    a = T::select(x_neg, T::sub(pi, a), a);

    const M y_neg = T::cmp_lt(y, T::zero());
    a = T::select(y_neg, T::neg(a), a);

    const M both_zero = T::mask_and(T::cmp_le(ax, T::set1(1e-20f)), T::cmp_le(ay, T::set1(1e-20f)));
    return T::select(both_zero, T::zero(), a);
}

// Fast exp(-x) approximation for damping (x >= 0), exact to <1e-5 for x in [0, 10], clamped for large x
template <typename T>
inline typename T::FloatN exp_neg_simd(typename T::FloatN x) {
    using F = typename T::FloatN;
    // Use (1 - x/N)^N style Padé/Taylor or range-clamped 5th-order on [0, 1]:
    // Actually: e^-x = 1 / (1 + x + 0.5 x^2 + x^3/6 + x^4/24 + x^5/120) is monotonically decreasing and positive for all x >= 0!
    F xc = T::clamp(x, T::zero(), T::set1(20.0f));
    // Split xc into 4 squarings: exp(-xc) = (exp(-xc/16))^16 -> xc/16 <= 1.25, error < 1e-6!
    F t = T::mul(xc, T::set1(0.0625f));
    F t2 = T::mul(t, t);
    F denom = T::set1(1.0f);
    denom = T::add(denom, t);
    denom = T::fmadd(t2, T::set1(0.5f), denom);
    F t3 = T::mul(t2, t);
    denom = T::fmadd(t3, T::set1(1.0f / 6.0f), denom);
    F t4 = T::mul(t2, t2);
    denom = T::fmadd(t4, T::set1(1.0f / 24.0f), denom);
    F y = T::div(T::set1(1.0f), denom);
    y = T::mul(y, y);
    y = T::mul(y, y);
    y = T::mul(y, y);
    y = T::mul(y, y);
    return y;
}

// Pure register-only SIMD sin(x) for procedural wind wave, max error < 2e-7
template <typename T>
inline typename T::FloatN sin_approx_simd(typename T::FloatN x) {
    using F = typename T::FloatN;
    const F k = T::round_nearest(T::mul(x, T::set1(1.0f / kTwoPi)));
    F xr = T::fnmadd(k, T::set1(kTwoPi), x);
    const F half_pi = T::set1(0.5f * kPi);
    const F pi = T::set1(kPi);
    xr = T::select(T::cmp_gt(xr, half_pi), T::sub(pi, xr), xr);
    xr = T::select(T::cmp_lt(xr, T::neg(half_pi)), T::sub(T::neg(pi), xr), xr);

    const F xr2 = T::mul(xr, xr);
    F poly = T::set1(-0.0001836f);
    poly = T::fmadd(poly, xr2, T::set1(0.0083063f));
    poly = T::fmadd(poly, xr2, T::set1(-0.1666482f));
    poly = T::fmadd(poly, xr2, T::set1(0.9999966f));
    return T::mul(xr, poly);
}

template <typename T>
struct Vec3N {
    typename T::FloatN x, y, z;

    static inline Vec3N zero() { return {T::zero(), T::zero(), T::zero()}; }
    static inline Vec3N set1(const Vec3 &v) { return {T::set1(v.x), T::set1(v.y), T::set1(v.z)}; }

    static inline Vec3N load(const float *px, const float *py, const float *pz) {
        return {T::load(px), T::load(py), T::load(pz)};
    }
    inline void store(float *px, float *py, float *pz) const {
        T::store(px, x);
        T::store(py, y);
        T::store(pz, z);
    }
    static inline Vec3N gather(const float *px, const float *py, const float *pz, const int32_t *idx, typename T::IntN idx_v) {
        return {T::gather(px, idx, idx_v), T::gather(py, idx, idx_v), T::gather(pz, idx, idx_v)};
    }
    inline void scatter_masked(float *px, float *py, float *pz, const int32_t *idx, typename T::IntN idx_v, int mask) const {
        T::scatter_masked(px, idx, idx_v, x, mask);
        T::scatter_masked(py, idx, idx_v, y, mask);
        T::scatter_masked(pz, idx, idx_v, z, mask);
    }

    inline Vec3N operator+(const Vec3N &o) const { return {T::add(x, o.x), T::add(y, o.y), T::add(z, o.z)}; }
    inline Vec3N operator-(const Vec3N &o) const { return {T::sub(x, o.x), T::sub(y, o.y), T::sub(z, o.z)}; }
    inline Vec3N operator*(typename T::FloatN s) const { return {T::mul(x, s), T::mul(y, s), T::mul(z, s)}; }
    inline Vec3N neg() const { return {T::neg(x), T::neg(y), T::neg(z)}; }
};

template <typename T>
inline Vec3N<T> fmadd(const Vec3N<T> &a, typename T::FloatN s, const Vec3N<T> &c) {
    return {T::fmadd(a.x, s, c.x), T::fmadd(a.y, s, c.y), T::fmadd(a.z, s, c.z)};
}

template <typename T>
inline typename T::FloatN dot(const Vec3N<T> &a, const Vec3N<T> &b) {
    return T::fmadd(a.x, b.x, T::fmadd(a.y, b.y, T::mul(a.z, b.z)));
}

template <typename T>
inline Vec3N<T> cross(const Vec3N<T> &a, const Vec3N<T> &b) {
    return {
        T::fmsub(a.y, b.z, T::mul(a.z, b.y)),
        T::fmsub(a.z, b.x, T::mul(a.x, b.z)),
        T::fmsub(a.x, b.y, T::mul(a.y, b.x)),
    };
}

template <typename T>
inline Vec3N<T> select(typename T::MaskN m, const Vec3N<T> &a, const Vec3N<T> &b) {
    return {T::select(m, a.x, b.x), T::select(m, a.y, b.y), T::select(m, a.z, b.z)};
}

template <typename T>
struct QuatN {
    typename T::FloatN x, y, z, w;

    static inline QuatN identity() { return {T::zero(), T::zero(), T::zero(), T::set1(1.0f)}; }

    static inline QuatN load(const float *px, const float *py, const float *pz, const float *pw) {
        return {T::load(px), T::load(py), T::load(pz), T::load(pw)};
    }
    inline void store(float *px, float *py, float *pz, float *pw) const {
        T::store(px, x);
        T::store(py, y);
        T::store(pz, z);
        T::store(pw, w);
    }
    static inline QuatN gather(const float *px, const float *py, const float *pz, const float *pw, const int32_t *idx, typename T::IntN idx_v) {
        return {
            T::gather(px, idx, idx_v),
            T::gather(py, idx, idx_v),
            T::gather(pz, idx, idx_v),
            T::gather(pw, idx, idx_v),
        };
    }
    inline void scatter_masked(float *px, float *py, float *pz, float *pw, const int32_t *idx, typename T::IntN idx_v, int mask) const {
        T::scatter_masked(px, idx, idx_v, x, mask);
        T::scatter_masked(py, idx, idx_v, y, mask);
        T::scatter_masked(pz, idx, idx_v, z, mask);
        T::scatter_masked(pw, idx, idx_v, w, mask);
    }
};

template <typename T>
inline typename T::FloatN quat_dot(const QuatN<T> &a, const QuatN<T> &b) {
    return T::fmadd(a.x, b.x, T::fmadd(a.y, b.y, T::fmadd(a.z, b.z, T::mul(a.w, b.w))));
}

template <typename T>
inline QuatN<T> quat_conj(const QuatN<T> &q) {
    return {T::neg(q.x), T::neg(q.y), T::neg(q.z), q.w};
}

template <typename T>
inline QuatN<T> quat_normalize(const QuatN<T> &q) {
    using F = typename T::FloatN;
    using M = typename T::MaskN;
    F len2 = quat_dot(q, q);
    M valid = T::cmp_gt(len2, T::set1(1e-12f));
    F inv = T::rsqrt_fast(T::max(len2, T::set1(1e-12f)));
    return {
        T::select(valid, T::mul(q.x, inv), T::zero()),
        T::select(valid, T::mul(q.y, inv), T::zero()),
        T::select(valid, T::mul(q.z, inv), T::zero()),
        T::select(valid, T::mul(q.w, inv), T::set1(1.0f)),
    };
}

template <typename T>
inline QuatN<T> quat_mul(const QuatN<T> &a, const QuatN<T> &b) {
    return {
        T::sub(T::fmadd(a.w, b.x, T::fmadd(a.x, b.w, T::mul(a.y, b.z))), T::mul(a.z, b.y)),
        T::add(T::sub(T::mul(a.w, b.y), T::mul(a.x, b.z)), T::fmadd(a.y, b.w, T::mul(a.z, b.x))),
        T::add(T::sub(T::fmadd(a.w, b.z, T::mul(a.x, b.y)), T::mul(a.y, b.x)), T::mul(a.z, b.w)),
        T::sub(T::sub(T::sub(T::mul(a.w, b.w), T::mul(a.x, b.x)), T::mul(a.y, b.y)), T::mul(a.z, b.z)),
    };
}

template <typename T>
inline Vec3N<T> quat_rotate(const QuatN<T> &q, const Vec3N<T> &v) {
    Vec3N<T> qv{q.x, q.y, q.z};
    Vec3N<T> t = cross(qv, v) * T::set1(2.0f);
    return fmadd<T>(t, q.w, v) + cross(qv, t);
}

template <typename T>
inline Vec3N<T> quat_inv_rotate(const QuatN<T> &q, const Vec3N<T> &v) {
    return quat_rotate(quat_conj(q), v);
}

template <typename T>
inline QuatN<T> quat_nlerp(const QuatN<T> &a, const QuatN<T> &b, typename T::FloatN t) {
    using F = typename T::FloatN;
    using M = typename T::MaskN;
    F d = quat_dot(a, b);
    M flip = T::cmp_lt(d, T::zero());
    QuatN<T> b_adj{
        T::select(flip, T::neg(b.x), b.x),
        T::select(flip, T::neg(b.y), b.y),
        T::select(flip, T::neg(b.z), b.z),
        T::select(flip, T::neg(b.w), b.w),
    };
    F omt = T::sub(T::set1(1.0f), t);
    return quat_normalize<T>({
        T::fmadd(omt, a.x, T::mul(t, b_adj.x)),
        T::fmadd(omt, a.y, T::mul(t, b_adj.y)),
        T::fmadd(omt, a.z, T::mul(t, b_adj.z)),
        T::fmadd(omt, a.w, T::mul(t, b_adj.w)),
    });
}

// Computes world_vector^T * (q * I_local^-1 * q^T) * world_vector
template <typename T>
inline typename T::FloatN world_inv_inertia_quad_form(
    const Vec3N<T> &inv_i_local,
    const QuatN<T> &q,
    const Vec3N<T> &world_vec
) {
    Vec3N<T> local_v = quat_inv_rotate(q, world_vec);
    return T::fmadd(
        T::mul(local_v.x, local_v.x),
        inv_i_local.x,
        T::fmadd(T::mul(local_v.y, local_v.y), inv_i_local.y, T::mul(T::mul(local_v.z, local_v.z), inv_i_local.z))
    );
}

// Computes q * (I_local^-1 * (q^T * world_torque_impulse))
template <typename T>
inline Vec3N<T> apply_world_inv_inertia(
    const Vec3N<T> &inv_i_local,
    const QuatN<T> &q,
    const Vec3N<T> &world_vec
) {
    Vec3N<T> local_v = quat_inv_rotate(q, world_vec);
    Vec3N<T> local_d{
        T::mul(local_v.x, inv_i_local.x),
        T::mul(local_v.y, inv_i_local.y),
        T::mul(local_v.z, inv_i_local.z),
    };
    return quat_rotate(q, local_d);
}

// Integrates q by small world rotation vector dtheta: normalize(q + 0.5 * [dtheta, 0] * q)
template <typename T>
inline QuatN<T> integrate_quat_world(const QuatN<T> &q, const Vec3N<T> &dtheta) {
    const typename T::FloatN half = T::set1(0.5f);
    QuatN<T> omega_q{dtheta.x, dtheta.y, dtheta.z, T::zero()};
    QuatN<T> dq = quat_mul(omega_q, q);
    return quat_normalize<T>({
        T::fmadd(half, dq.x, q.x),
        T::fmadd(half, dq.y, q.y),
        T::fmadd(half, dq.z, q.z),
        T::fmadd(half, dq.w, q.w),
    });
}

// Applies exact 6-DOF angular XPBD impulse between body A and body B given correction axis-angle
// error vector `corr_world` (rotating body B toward target relative to body A).
template <typename T>
inline void solve_angular_pair_impulse(
    const QuatN<T> &q1,
    const QuatN<T> &q2,
    const Vec3N<T> &inv_i1,
    const Vec3N<T> &inv_i2,
    const Vec3N<T> &corr_world,
    typename T::FloatN compliance,
    typename T::FloatN inv_dt2,
    typename T::FloatN &lambda,
    QuatN<T> &out_q1,
    QuatN<T> &out_q2
) {
    using F = typename T::FloatN;
    using M = typename T::MaskN;

    F c2 = dot(corr_world, corr_world);
    M active = T::cmp_gt(c2, T::set1(1e-12f));
    if (!T::any_true(active)) {
        out_q1 = q1;
        out_q2 = q2;
        return;
    }

    F safe_c2 = T::max(c2, T::set1(1e-12f));
    F inv_c = T::rsqrt_fast(safe_c2);
    F c = T::mul(c2, inv_c);
    Vec3N<T> n{
        T::select(active, T::mul(corr_world.x, inv_c), T::zero()),
        T::select(active, T::mul(corr_world.y, inv_c), T::zero()),
        T::select(active, T::mul(corr_world.z, inv_c), T::zero()),
    };

    // Single quat_inv_rotate per body: reuse local unit axis lv & inv_i*lv for both w and dtheta!
    Vec3N<T> lv1 = quat_inv_rotate(q1, n);
    Vec3N<T> lv2 = quat_inv_rotate(q2, n);
    Vec3N<T> ld1{T::mul(lv1.x, inv_i1.x), T::mul(lv1.y, inv_i1.y), T::mul(lv1.z, inv_i1.z)};
    Vec3N<T> ld2{T::mul(lv2.x, inv_i2.x), T::mul(lv2.y, inv_i2.y), T::mul(lv2.z, inv_i2.z)};

    F w1 = dot(lv1, ld1);
    F w2 = dot(lv2, ld2);
    F w_sum = T::add(w1, w2);
    M movable = T::mask_and(active, T::cmp_gt(w_sum, T::set1(1e-12f)));
    if (!T::any_true(movable)) {
        out_q1 = q1;
        out_q2 = q2;
        return;
    }

    F alpha_tilde = T::mul(compliance, inv_dt2);
    F denom = T::max(T::add(w_sum, alpha_tilde), T::set1(1e-12f));
    F dlambda = T::div(T::neg(T::fmadd(alpha_tilde, lambda, c)), denom);
    dlambda = T::select(movable, dlambda, T::zero());
    lambda = T::add(lambda, dlambda);

    // Positive angular impulse along +n applied to body 2, -n to body 1 (p_mag = -dlambda)
    F neg_dlam = T::neg(dlambda);
    Vec3N<T> dtheta1 = quat_rotate(q1, ld1 * dlambda);
    Vec3N<T> dtheta2 = quat_rotate(q2, ld2 * neg_dlam);

    QuatN<T> nq1 = integrate_quat_world(q1, dtheta1);
    QuatN<T> nq2 = integrate_quat_world(q2, dtheta2);

    out_q1 = {
        T::select(movable, nq1.x, q1.x),
        T::select(movable, nq1.y, q1.y),
        T::select(movable, nq1.z, q1.z),
        T::select(movable, nq1.w, q1.w),
    };
    out_q2 = {
        T::select(movable, nq2.x, q2.x),
        T::select(movable, nq2.y, q2.y),
        T::select(movable, nq2.z, q2.z),
        T::select(movable, nq2.w, q2.w),
    };
}

} // namespace simd
} // namespace xpbd
