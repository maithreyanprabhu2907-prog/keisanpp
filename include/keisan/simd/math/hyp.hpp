#pragma once

// keisan/simd/math/hyp.hpp - Strict IEEE-754 SIMD hyperbolic functions (sinh, cosh)
//
// Original BSL-1.0-clean C++20 implementation.
// Built on keisan::simd::math::{common,exp_log}.hpp.
// All polynomial coefficients generated and verified at 512-bit MPFR precision.

#include "common.hpp"
#include "exp_log.hpp"

namespace keisan::simd {

namespace detail {

template<typename T>
struct HypConstants;

template<>
struct HypConstants<float> {
    // sinh(x) = x + x^3 * P(x^2) on x in [0, 1.0], deg=4 in t=x^2
    // 512-bit MPFR Remez: exact_err=1.909e-12, rounded_err=3.096e-08
    static constexpr float sinh_p[5] = {
        0x1.555556p-3f,
        0x1.111112p-7f,
        0x1.a01a14p-13f,
        0x1.71d206p-19f,
        0x1.b55836p-26f,
    };
    static constexpr float small_cutoff = 1.0f;
    // For |x| > 9.0f, exp(-|x|) < 0.26 * ulp(exp(|x|))
    static constexpr float hi_cutoff = 9.0f;
    // Max |x| where exp(|x|) is finite normal and 0.5*(e + 1/e) cannot overflow.
    static constexpr float fast_cutoff = 87.3f;
    // Exact ln(2 * FLT_MAX) rounded down: 89.4159851f
    static constexpr float overflow_cutoff = 0x1.65a9f8p+6f;
    // ln(4) split (hi, lo) from 512-bit MPFR
    static constexpr float ln4_hi = 0x1.62e43p+0f;
    static constexpr float ln4_lo = -0x1.05c61p-28f;
};

template<>
struct HypConstants<double> {
    // sinh(x) = x + x^3 * P(x^2) on x in [0, 1.0], deg=8 in t=x^2
    // 512-bit MPFR Remez: exact_err=9.049e-25, rounded_err=5.551e-17
    static constexpr double sinh_p[9] = {
        0x1.5555555555555p-3,
        0x1.1111111111111p-7,
        0x1.a01a01a01a01ap-13,
        0x1.71de3a556c724p-19,
        0x1.ae64567f56d76p-26,
        0x1.61246136dd89fp-33,
        0x1.ae7f44a8de17bp-41,
        0x1.9526544403b6cp-49,
        0x1.328df4d05a92fp-57,
    };
    static constexpr double small_cutoff = 1.0;
    // For |x| > 20.0, exp(-|x|) < 0.04 * ulp(exp(|x|))
    static constexpr double hi_cutoff = 20.0;
    static constexpr double fast_cutoff = 708.0;
    // Exact ln(2 * DBL_MAX) rounded down: 710.47586007394386
    static constexpr double overflow_cutoff = 0x1.633ce8fb9f87dp+9;
    // ln(4) split (hi, lo) from 512-bit MPFR
    static constexpr double ln4_hi = 0x1.62e42fefa39efp+0;
    static constexpr double ln4_lo = 0x1.abc9e3b39803fp-55;
};

// Overflow-safe computation of 0.5 * exp(ax) covering (ln MAX, ln(2*MAX)].
// Uses 0.5 * exp(ax) = 2 * exp(ax - ln(4)) with exact Sterbenz subtraction
// (ax - ln4_hi) and residual error term e = ((ax - s) - ln4_hi) - ln4_lo.
template<typename T>
KEISAN_NOINLINE inline SimdVec<T> hyp_half_exp_overflow_safe(const SimdVec<T>& ax) noexcept {
    using V = SimdVec<T>;
    using C = HypConstants<T>;
    const V ln4_hi(C::ln4_hi);
    const V ln4_lo(C::ln4_lo);
    const V ovf(C::overflow_cutoff);
    const auto safe_mask = ax <= ovf;
    const V ax_safe = select(safe_mask, ax, V(C::hi_cutoff));
    const V s = ax_safe - ln4_hi;
    const V e = ((ax_safe - s) - ln4_hi) - ln4_lo;
    const V v = exp(s);
    const V vc = fma_op(v, e, v);
    const V res = vc + vc;
    return select(safe_mask, res, V(std::numeric_limits<T>::infinity()));
}

template<typename T>
KEISAN_NOINLINE inline SimdVec<T> sinh_cold(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = HypConstants<T>;
    const V zero(T{0});
    const V one(T{1});
    const V half(T{0.5});
    const V ax = abs(x);
    const auto is_small = ax < V(C::small_cutoff);
    const auto is_hi = ax > V(C::hi_cutoff);

    const V ax_small = select(is_small, ax, zero);
    const V t = ax_small * ax_small;
    const V small_res = fma_op(ax_small * t, estrin(t, C::sinh_p), ax_small);

    const V ax_mid = select(!is_small && !is_hi, ax, one);
    const V u = expm1(ax_mid);
    const V mid_res = (u + u / (u + one)) * half;

    V res = select(is_small, small_res, mid_res);
    if (any_of(is_hi)) {
        const V hi_res = hyp_half_exp_overflow_safe(ax);
        res = select(is_hi, hi_res, res);
    }
    const auto passthrough = is_nan(x) || is_inf(x) || is_zero(x);
    return select(passthrough, x, copysign(res, x));
}

template<typename T>
KEISAN_NOINLINE inline SimdVec<T> cosh_cold(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = HypConstants<T>;
    const V one(T{1});
    const V half(T{0.5});
    const V ax = abs(x);
    const auto is_hi = ax > V(C::hi_cutoff);
    const V ax_mid = select(!is_hi, ax, one);
    const V em = exp(ax_mid);
    V res = (em + one / em) * half;
    if (any_of(is_hi)) {
        const V hi_res = hyp_half_exp_overflow_safe(ax);
        res = select(is_hi, hi_res, res);
    }
    const V inf(std::numeric_limits<T>::infinity());
    res = select(is_inf(x), inf, res);
    res = select(is_nan(x), x, res);
    return res;
}

} // namespace detail

template<typename T>
    requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sinh(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = detail::HypConstants<T>;
    const V ax = abs(x);
    if (!all_of(ax <= V(C::fast_cutoff))) [[unlikely]] {
        return detail::sinh_cold(x);
    }

    const V half(T{0.5});
    const auto is_small = ax < V(C::small_cutoff);
    const V e = math_detail::exp_fast_normal(ax);
    // For |x| >= 1.0, e >= 2.718 so 0.5*(e - 1/e) has zero cancellation.
    const V mid_res = fma_op(half, e, -half / e);
    if (!any_of(is_small)) [[likely]] {
        return copysign(mid_res, x);
    }

    const V t = ax * ax;
    const V small_res = fma_op(ax * t, estrin(t, C::sinh_p), ax);
    const V res = select(is_small, small_res, mid_res);
    return select(is_zero(x), x, copysign(res, x));
}

template<typename T>
    requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> cosh(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = detail::HypConstants<T>;
    const V ax = abs(x);
    if (!all_of(ax <= V(C::fast_cutoff))) [[unlikely]] {
        return detail::cosh_cold(x);
    }
    const V half(T{0.5});
    const V e = math_detail::exp_fast_normal(ax);
    return fma_op(half, e, half / e);
}

} // namespace keisan::simd
