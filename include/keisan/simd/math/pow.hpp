#pragma once

// keisan/simd/math/pow.hpp - Strict IEEE-754 SIMD power function pow(x, y)
//
// Original BSL-1.0-clean C++20 implementation.
// Fast positive-finite hot path uses split log2(x) -> (y * log2(x)) -> branchless
// exp2 scaling with KEISAN_NOINLINE cold path for the full IEEE-754 / C99
// Annex F.9.4.4 special-value matrix, negative bases, subnormals, and extreme |y|.

#include "common.hpp"
#include "exp_log.hpp"

namespace keisan::simd {

namespace detail {

template<typename T>
struct PowConstants;

template<>
struct PowConstants<float> {
    static constexpr float log2_ovf = 129.0f;
    static constexpr float log2_unf = -152.0f;
    static constexpr float log2_fast_lim = 125.0f;
    // For |y| >= 2^33 and finite ax > 0 with ax != 1:
    //   |y * log2(ax)| >= 2^33 * 2^-23.5 > 724 >> 129 (guaranteed ovf/unf).
    static constexpr float y_huge = 0x1p+33f;
    static constexpr float y_fast_lim = 0x1p+16f;
    // Exact 1/(2k+1) * log2(e) isn't needed; use hi+lo ln(m) -> log2(m) in float.
};

template<>
struct PowConstants<double> {
    static constexpr double log2_ovf = 1025.0;
    static constexpr double log2_unf = -1077.0;
    static constexpr double log2_fast_lim = 1021.0;
    static constexpr double y_huge = 0x1p+65;
    static constexpr double y_fast_lim = 0x1p+20;
};

// Direct compensated log2(x) = (hi, lo) for finite normal x > 0:
// zero qrt2 branch, zero df_div, zero df_mul(ln_m, log2e), table-free!
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> pow_log2_normal(const SimdVec<T>& x) noexcept {
    const FrexpResult<T> fr = math_detail::frexp_normal_pos(x);
    if constexpr (std::is_same_v<T, float>) {
        static constexpr float kTwoLog2eHi = 0x1.715476p+1f;
        static constexpr float kTwoLog2eLo = 0x1.4ae0cp-25f;
        static constexpr float kLog2C1Lo = -0x1.e2fe02p-28f;
        static constexpr float kLog2Poly[5] = {
            0x1.ec709ep-1f, // 2*log2e/3
            0x1.2776c6p-1f, // 2*log2e/5
            0x1.a61762p-2f, // 2*log2e/7
            0x1.484b14p-2f, // 2*log2e/9
            0x1.0c9a84p-2f  // 2*log2e/11
        };
        const SimdMask<float> big = fr.m > SimdVec<float>(math_detail::kSqrt2F32);
        const SimdVec<float> m = select(big, fr.m * SimdVec<float>(0.5f), fr.m);
        const SimdVec<float> k = fr.k + select(big, SimdVec<float>(1.0f), SimdVec<float>(0.0f));
        const SimdVec<float> f = m - SimdVec<float>(1.0f);
        // |2.0| > |f| holds strictly for m in [1/sqrt(2), sqrt(2)], so quick_two_sum is exact (3 ops vs 6).
        const DoubleFloat<float> den = quick_two_sum(SimdVec<float>(2.0f), f);
        const SimdVec<float> inv_d = SimdVec<float>(1.0f) / den.hi;
        const SimdVec<float> u_hi = f * inv_d;
        const SimdVec<float> u_lo = fnma_op(u_hi, den.lo, fnma_op(u_hi, den.hi, f)) * inv_d;
        const SimdVec<float> s = u_hi * u_hi;
        const SimdVec<float> pt = estrin(s, kLog2Poly);
        const SimdVec<float> two_log2e_hi(kTwoLog2eHi);
        const DoubleFloat<float> lead = two_prod(u_hi, two_log2e_hi);
        const SimdVec<float> u3 = u_hi * s;
        const SimdVec<float> tail = fma_op(u3, pt, fma_op(u3, SimdVec<float>(kLog2C1Lo),
                                                          fma_op(u_hi, SimdVec<float>(kTwoLog2eLo),
                                                                 fma_op(u_lo, two_log2e_hi, lead.lo))));
        // |lead.hi| <= 0.5 and k is an integer, so quick_two_sum(k, lead.hi) is exact (even at k == 0).
        const DoubleFloat<float> sum = quick_two_sum(k, lead.hi);
        return quick_two_sum(sum.hi, sum.lo + tail);
    } else {
        // Fold m into [1/sqrt(2), sqrt(2)] (exact double, zero qrt2 branch, zero df_mul!).
        // u^2 <= 0.02944 -> k=1..11 direct log2(e) series reaches < 2^-66 (9.0e-21).
        static constexpr double kTwoLog2eHi = 0x1.71547652b82fep+1;
        static constexpr double kTwoLog2eLo = 0x1.777d0ffda0d24p-55;
        static constexpr double kC1Hi = 0x1.ec709dc3a03fdp-1; // 2*log2e/3
        static constexpr double kC1Lo = 0x1.d27f05548af0cp-55;
        static constexpr double kC2Hi = 0x1.2776c50ef9bfep-1; // 2*log2e/5
        static constexpr double kC2Lo = 0x1.e4b29ccc535d4p-55;
        static constexpr double kTailF64[9] = {
            0x1.a61762a7aded9p-2, // 2*log2e/7
            0x1.484b13d7c02a9p-2, // 2*log2e/9
            0x1.0c9a84994022dp-2, // 2*log2e/11
            0x1.c68f568d31760p-3, // 2*log2e/13
            0x1.89f3b1694cffep-3, // 2*log2e/15
            0x1.5b9ac9b743f0dp-3, // 2*log2e/17
            0x1.3703c1f4d0ffep-3, // 2*log2e/19
            0x1.1964ec6fc9491p-3, // 2*log2e/21
            0x1.00ecd7e080215p-3  // 2*log2e/23
        };
        const SimdMask<double> big = fr.m > SimdVec<double>(math_detail::kSqrt2F64);
        const SimdVec<double> m = select(big, fr.m * SimdVec<double>(0.5), fr.m);
        const SimdVec<double> k = fr.k + select(big, SimdVec<double>(1.0), SimdVec<double>(0.0));
        const SimdVec<double> f = m - SimdVec<double>(1.0); // exact by Sterbenz!
        // |2.0| > |f| holds strictly for m in [1/sqrt(2), sqrt(2)], so quick_two_sum is exact (3 ops vs 6).
        const DoubleFloat<double> den = quick_two_sum(SimdVec<double>(2.0), f);
        const SimdVec<double> inv_d = SimdVec<double>(1.0) / den.hi;
        const SimdVec<double> u_hi = f * inv_d;
        const SimdVec<double> u_lo = fnma_op(u_hi, den.lo, fnma_op(u_hi, den.hi, f)) * inv_d;
        const DoubleFloat<double> s_df = two_sqr(u_hi);
        const SimdVec<double> s_hi = s_df.hi;
        const SimdVec<double> s_lo = fma_op(u_hi + u_hi, u_lo, s_df.lo);
        const SimdVec<double> pt = estrin(s_hi, kTailF64);
        const SimdVec<double> p_hi = fma_op(s_hi, fma_op(s_hi, pt, SimdVec<double>(kC2Hi)), SimdVec<double>(kC1Hi));
        const SimdVec<double> p_lo = fma_op(s_hi, SimdVec<double>(kC2Lo), SimdVec<double>(kC1Lo));
        const SimdVec<double> two_log2e_hi(kTwoLog2eHi);
        const DoubleFloat<double> lead = two_prod(u_hi, two_log2e_hi);
        const SimdVec<double> u3 = u_hi * s_hi;
        const SimdVec<double> lead_corr = fma_op(u_hi, SimdVec<double>(kTwoLog2eLo),
                                                 fma_op(u_lo, two_log2e_hi, lead.lo));
        const SimdVec<double> corr = fma_op(u3, p_hi,
                                            fma_op(u3, p_lo,
                                                   fma_op(u_hi * s_lo, p_hi, lead_corr)));
        // |lead.hi| <= 0.5 and k is an integer, so quick_two_sum(k, lead.hi) is exact (even at k == 0).
        const DoubleFloat<double> sum = quick_two_sum(k, lead.hi);
        return quick_two_sum(sum.hi, sum.lo + corr);
    }
}

// Fast normal-range 2^(p_hi + p_lo) (caller guarantees |p_hi| <= log2_fast_lim).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> pow_exp2_normal(const DoubleFloat<T>& p) noexcept {
    constexpr T kLn2 = std::is_same_v<T, float> ? math_detail::kLn2DfF32Hi : math_detail::kLn2DfF64Hi;
    const SimdVec<T> m = math_detail::exp2_fast_normal(p.hi);
    // 2^(p.hi + p.lo) = 2^p.hi * (1 + p.lo * ln(2)) to full IEEE-754 precision.
    return fma_op(m, p.lo * SimdVec<T>(kLn2), m);
}

template<typename T>
KEISAN_NOINLINE inline SimdVec<T> pow_cold(const SimdVec<T>& x, const SimdVec<T>& y) noexcept {
    using V = SimdVec<T>;
    using C = PowConstants<T>;

    const V zero(T{0});
    const V one(T{1});
    const V inf(std::numeric_limits<T>::infinity());
    const V qnan(std::numeric_limits<T>::quiet_NaN());

    const V ax = abs(x);
    const V ay = abs(y);
    const auto x_is_nan = is_nan(x);
    const auto y_is_nan = is_nan(y);
    const auto x_is_inf = is_inf(x);
    const auto y_is_inf = is_inf(y);
    const auto x_is_zero = is_zero(x);
    const auto y_is_zero = is_zero(y);
    const auto x_is_neg = is_neg_sign(x);
    const auto y_is_neg = is_neg_sign(y);
    const auto y_int = is_int(y);
    const auto y_odd = is_odd_int(y);
    const auto ax_is_one = (ax == one);
    const auto y_is_huge = !y_is_nan && !y_is_inf && (ay >= V(C::y_huge));

    const auto core_ok = !x_is_nan && !y_is_nan && !x_is_inf && !y_is_inf &&
                         !x_is_zero && !y_is_zero && !ax_is_one && !y_is_huge;
    const V ax_safe = select(core_ok, ax, one);
    const V y_safe = select(core_ok, y, zero);

    const DoubleFloat<T> l2 = log2_df(ax_safe);
    const DoubleFloat<T> p = df_mul(l2, y_safe);

    const auto p_ovf = core_ok && (p.hi > V(C::log2_ovf));
    const auto p_unf = core_ok && (p.hi < V(C::log2_unf));
    const DoubleFloat<T> p_safe = df_select(p_ovf || p_unf, DoubleFloat<T>{zero, zero}, p);

    V res = exp2_df(p_safe);
    res = select(p_ovf, inf, res);
    res = select(p_unf, zero, res);

    const V huge_ovf_unf = select(ax < one, select(y_is_neg, inf, zero),
                                  select(y_is_neg, zero, inf));
    res = select(y_is_huge, huge_ovf_unf, res);
    res = select(ax_is_one, one, res);

    const auto neg_base = x_is_neg && !x_is_zero && !x_is_inf && !x_is_nan;
    res = select(neg_base && !y_int, qnan, res);
    res = select(neg_base && y_odd, -res, res);

    const auto y_pos_inf_res = select(ax < one, zero, select(ax > one, inf, one));
    const auto y_neg_inf_res = select(ax < one, inf, select(ax > one, zero, one));
    res = select(y_is_inf, select(y_is_neg, y_neg_inf_res, y_pos_inf_res), res);

    const V pinf_res = select(y_is_neg, zero, inf);
    const V ninf_neg_res = select(y_odd, -zero, zero);
    const V ninf_pos_res = select(y_odd, -inf, inf);
    const V ninf_res = select(y_is_neg, ninf_neg_res, ninf_pos_res);
    res = select(x_is_inf, select(x_is_neg, ninf_res, pinf_res), res);

    const V z_neg_res = select(y_odd, copysign(inf, x), inf);
    const V z_pos_res = select(y_odd, x, zero);
    res = select(x_is_zero, select(y_is_neg, z_neg_res, z_pos_res), res);

    const V nan_val = select(x_is_nan, x, y);
    res = select(x_is_nan || y_is_nan, nan_val, res);
    res = select(y == one, x, res);
    const auto x_is_pos_one = (x == one);
    res = select(x_is_pos_one || y_is_zero, one, res);
    return res;
}

} // namespace detail

template<typename T>
    requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> pow(const SimdVec<T>& x, const SimdVec<T>& y) noexcept {
    using V = SimdVec<T>;
    using Tr = IeeeTraits<T>;
    using C = detail::PowConstants<T>;

    const auto x_ok = (x >= V(Tr::min_normal)) && (x < V(Tr::inf));
    const auto y_ok = abs(y) <= V(C::y_fast_lim);
    if (!all_of(x_ok && y_ok)) [[unlikely]] {
        return detail::pow_cold(x, y);
    }
    const DoubleFloat<T> l2 = detail::pow_log2_normal(x);
    const DoubleFloat<T> prod = two_prod(l2.hi, y);
    const DoubleFloat<T> p = quick_two_sum(prod.hi, fma_op(l2.lo, y, prod.lo));
    if (!all_of(abs(p.hi) <= V(C::log2_fast_lim))) [[unlikely]] {
        return detail::pow_cold(x, y);
    }
    return detail::pow_exp2_normal(p);
}

} // namespace keisan::simd
