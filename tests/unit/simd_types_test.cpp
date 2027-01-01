#include <gtest/gtest.h>

#include <keisan/simd/complex.hpp>
#include <keisan/simd/half.hpp>
#include <keisan/simd/integers.hpp>

#include "../support/zero_malloc.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

    template<typename T>
    void test_complex_simd_suite() {
        using C = std::complex<T>;
        using V = keisan::simd::SimdVec<C>;
        using R = keisan::simd::SimdVec<T>;
        constexpr std::size_t W = V::width;

        static_assert(keisan::simd::SimdTraits<C>::width == W);
        static_assert(keisan::simd::SimdTraits<C>::is_supported == keisan::simd::SimdTraits<T>::is_supported);
        static_assert(V::size() == W);

        // Unaligned loadu / storeu at many offsets (exercises SSE2/AVX/AVX-512 shuffles & NEON vld2q/vst2q)
        std::vector<C> buf(W + 32);
        for (std::size_t i = 0; i < buf.size(); ++i) {
            buf[i] = C(static_cast<T>(i) * T{1.25} - T{3.5}, static_cast<T>(i) * T{-0.75} + T{2.25});
        }
        std::vector<C> out(W + 32, C(T{0}, T{0}));
        using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        {
            ZeroMallocGuard guard("complex_loadu_storeu");
            for (std::size_t off = 0; off < 17; ++off) {
                const V v = V::loadu(buf.data() + off);
                for (std::size_t k = 0; k < W; ++k) {
                    EXPECT_EQ(std::bit_cast<Bits>(v[k].real()), std::bit_cast<Bits>(buf[off + k].real()));
                    EXPECT_EQ(std::bit_cast<Bits>(v[k].imag()), std::bit_cast<Bits>(buf[off + k].imag()));
                }
                v.storeu(out.data() + off);
                for (std::size_t k = 0; k < W; ++k) {
                    EXPECT_EQ(out[off + k], buf[off + k]);
                }
            }
        }

        // Aligned loada / storea
        const V default_v{};
        const V broadcast_v(C(T{1.5}, T{-2.5}));
        EXPECT_EQ(default_v[0], C(T{0}, T{0}));
        EXPECT_EQ(broadcast_v[0], C(T{1.5}, T{-2.5}));

        alignas(64) std::array<C, W> a_arr{};
        alignas(64) std::array<C, W> b_arr{};
        alignas(64) std::array<C, W> c_arr{};
        alignas(64) std::array<C, W> r_arr{};
        for (std::size_t k = 0; k < W; ++k) {
            a_arr[k] = C(static_cast<T>(k + 1) * T{0.5}, static_cast<T>(k) * T{-0.25} + T{1.0});
            b_arr[k] = C(static_cast<T>(k + 2) * T{-0.4}, static_cast<T>(k + 1) * T{0.3});
            c_arr[k] = C(static_cast<T>(k) * T{0.2} - T{1.0}, static_cast<T>(k) * T{0.6} + T{0.5});
        }

        const V va = V::loada(a_arr.data());
        const V vb = V::loada(b_arr.data());
        const V vc = V::loada(c_arr.data());

        const T tol = std::is_same_v<T, float> ? T{1e-5} : T{1e-12};

        // Helpers: real, imag, norm, mag2, conj, conj_mul, abs, arg, fma, reduce_add
        const R re_v = keisan::simd::real(va);
        const R im_v = keisan::simd::imag(va);
        const R norm_v = keisan::simd::norm(va);
        const R mag2_v = keisan::simd::mag2(va);
        const R abs_v = keisan::simd::abs(va);
        const R arg_v = keisan::simd::arg(va);
        const V conj_v = keisan::simd::conj(va);
        const V cmul_v = keisan::simd::conj_mul(va, vb);
        const V fma_v = keisan::simd::fma(va, vb, vc);
        const V add_v = va + vb;
        const V sub_v = va - vb;
        const V mul_v = va * vb;
        const V div_v = va / vb;
        const V neg_v = -va;
        const V pos_v = +va;

        for (std::size_t k = 0; k < W; ++k) {
            EXPECT_EQ(re_v[k], a_arr[k].real());
            EXPECT_EQ(im_v[k], a_arr[k].imag());
            EXPECT_NEAR(norm_v[k], std::norm(a_arr[k]), tol);
            EXPECT_EQ(norm_v[k], mag2_v[k]);
            EXPECT_NEAR(abs_v[k], std::abs(a_arr[k]), tol);
            EXPECT_NEAR(arg_v[k], std::arg(a_arr[k]), tol);
            EXPECT_EQ(conj_v[k], std::conj(a_arr[k]));

            const C exp_cmul = std::conj(a_arr[k]) * b_arr[k];
            EXPECT_NEAR(cmul_v[k].real(), exp_cmul.real(), tol);
            EXPECT_NEAR(cmul_v[k].imag(), exp_cmul.imag(), tol);

            const C exp_fma = a_arr[k] * b_arr[k] + c_arr[k];
            EXPECT_NEAR(fma_v[k].real(), exp_fma.real(), tol);
            EXPECT_NEAR(fma_v[k].imag(), exp_fma.imag(), tol);

            EXPECT_NEAR(add_v[k].real(), (a_arr[k] + b_arr[k]).real(), tol);
            EXPECT_NEAR(add_v[k].imag(), (a_arr[k] + b_arr[k]).imag(), tol);
            EXPECT_NEAR(sub_v[k].real(), (a_arr[k] - b_arr[k]).real(), tol);
            EXPECT_NEAR(sub_v[k].imag(), (a_arr[k] - b_arr[k]).imag(), tol);
            EXPECT_NEAR(mul_v[k].real(), (a_arr[k] * b_arr[k]).real(), tol);
            EXPECT_NEAR(mul_v[k].imag(), (a_arr[k] * b_arr[k]).imag(), tol);
            EXPECT_NEAR(div_v[k].real(), (a_arr[k] / b_arr[k]).real(), tol);
            EXPECT_NEAR(div_v[k].imag(), (a_arr[k] / b_arr[k]).imag(), tol);
            EXPECT_EQ(neg_v[k], -a_arr[k]);
            EXPECT_EQ(pos_v[k], a_arr[k]);
        }

        va.storea(r_arr.data());
        for (std::size_t k = 0; k < W; ++k) {
            EXPECT_EQ(r_arr[k], a_arr[k]);
        }

        // Compound ops
        V acc = va;
        acc += vb;
        acc -= vc;
        acc *= vb;
        acc /= vb;
        for (std::size_t k = 0; k < W; ++k) {
            const C expected = (((a_arr[k] + b_arr[k]) - c_arr[k]) * b_arr[k]) / b_arr[k];
            EXPECT_NEAR(acc[k].real(), expected.real(), tol * T{10});
            EXPECT_NEAR(acc[k].imag(), expected.imag(), tol * T{10});
        }

        // reduce_add
        C exp_sum(T{0}, T{0});
        for (std::size_t k = 0; k < W; ++k) exp_sum += a_arr[k];
        const C got_sum = keisan::simd::reduce_add(va);
        EXPECT_NEAR(got_sum.real(), exp_sum.real(), tol);
        EXPECT_NEAR(got_sum.imag(), exp_sum.imag(), tol);

        // Extreme magnitudes for Smith's division and hypot abs
        const T huge = []() -> T {
            if constexpr (std::is_same_v<T, float>) return 1e30f;
            else return 1e250;
        }();
        const T tiny = []() -> T {
            if constexpr (std::is_same_v<T, float>) return 1e-30f;
            else return 1e-250;
        }();
        const V vh(C(huge, huge));
        const V vt(C(tiny, tiny));
        const V qh = vh / vh;
        const V qt = vt / vt;
        const R ah = keisan::simd::abs(vh);
        const R at = keisan::simd::abs(vt);
        for (std::size_t k = 0; k < W; ++k) {
            EXPECT_NEAR(qh[k].real(), T{1}, tol);
            EXPECT_NEAR(qh[k].imag(), T{0}, tol);
            EXPECT_NEAR(qt[k].real(), T{1}, tol);
            EXPECT_NEAR(qt[k].imag(), T{0}, tol);
            EXPECT_TRUE(std::isfinite(ah[k]) && ah[k] > T{0});
            EXPECT_TRUE(std::isfinite(at[k]) && at[k] > T{0});
        }

        // Exercise fast-path Smith division with |c| < |d|
        {
            const V num(C(T{3}, T{-4}));
            const V den(C(T{-0.5}, T{3.0}));
            const V quot = num / den;
            const C exp = C(T{3}, T{-4}) / C(T{-0.5}, T{3.0});
            for (std::size_t k = 0; k < W; ++k) {
                EXPECT_NEAR(quot[k].real(), exp.real(), tol);
                EXPECT_NEAR(quot[k].imag(), exp.imag(), tol);
            }
        }

        // Special arg() cases: all 4 quadrants, axes, signed zeros, Inf, NaN
        const T inf = std::numeric_limits<T>::infinity();
        const T qnan = std::numeric_limits<T>::quiet_NaN();
        const std::array<C, 16> arg_cases = {
            C(T{0}, T{0}),     C(T{0}, -T{0}),    C(-T{0}, T{0}),   C(-T{0}, -T{0}),
            C(T{1}, T{1}),     C(-T{1}, T{1}),    C(-T{1}, -T{1}),  C(T{1}, -T{1}),
            C(T{0}, T{2}),     C(T{0}, -T{2}),    C(T{2}, T{0}),    C(-T{2}, T{0}),
            C(inf, inf),       C(-inf, -inf),     C(qnan, T{1}),    C(T{1}, qnan),
        };
        for (std::size_t base = 0; base < arg_cases.size(); base += W) {
            std::array<C, W> chunk{};
            for (std::size_t k = 0; k < W; ++k) {
                chunk[k] = arg_cases[(base + k) % arg_cases.size()];
            }
            const R got = keisan::simd::arg(V::loadu(chunk.data()));
            for (std::size_t k = 0; k < W; ++k) {
                const T ref = std::atan2(chunk[k].imag(), chunk[k].real());
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(got[k]));
                } else {
                    EXPECT_NEAR(got[k], ref, tol);
                    if (ref == T{0}) {
                        EXPECT_EQ(std::signbit(got[k]), std::signbit(ref));
                    }
                }
            }
        }
    }

    template<typename T>
    void check_fp_matches(T got, T expected, const char* label, std::size_t idx, std::size_t lane, bool check_zero_sign = false) {
        if (std::isnan(expected)) {
            EXPECT_TRUE(std::isnan(got)) << label << " case=" << idx << " lane=" << lane << " got=" << got;
        } else if (std::isinf(expected)) {
            EXPECT_TRUE(std::isinf(got)) << label << " case=" << idx << " lane=" << lane << " got=" << got;
            EXPECT_EQ(std::signbit(got), std::signbit(expected)) << label << " case=" << idx << " lane=" << lane;
        } else if (expected == T{0}) {
            EXPECT_EQ(got, T{0}) << label << " case=" << idx << " lane=" << lane << " got=" << got;
            if (check_zero_sign) {
                EXPECT_EQ(std::signbit(got), std::signbit(expected)) << label << " case=" << idx << " lane=" << lane;
            }
        } else {
            const T tol = std::is_same_v<T, float> ? T{1e-5} : T{1e-12};
            EXPECT_NEAR(got, expected, tol * std::max(T{1}, std::fabs(expected)))
                << label << " case=" << idx << " lane=" << lane;
        }
    }

    template<typename T>
    std::complex<T> ref_c99_mul(std::complex<T> lhs, std::complex<T> rhs) noexcept {
        constexpr T inf = std::numeric_limits<T>::infinity();
        T a = lhs.real();
        T b = lhs.imag();
        T c = rhs.real();
        T d = rhs.imag();
        const T ac = a * c;
        const T bd = b * d;
        const T ad = a * d;
        const T bc = b * c;
        T x = ac - bd;
        T y = ad + bc;
        if (std::isnan(x) && std::isnan(y)) {
            bool recalc = false;
            if (std::isinf(a) || std::isinf(b)) {
                a = std::copysign(std::isinf(a) ? T{1} : T{0}, a);
                b = std::copysign(std::isinf(b) ? T{1} : T{0}, b);
                if (std::isnan(c)) c = std::copysign(T{0}, c);
                if (std::isnan(d)) d = std::copysign(T{0}, d);
                recalc = true;
            }
            if (std::isinf(c) || std::isinf(d)) {
                c = std::copysign(std::isinf(c) ? T{1} : T{0}, c);
                d = std::copysign(std::isinf(d) ? T{1} : T{0}, d);
                if (std::isnan(a)) a = std::copysign(T{0}, a);
                if (std::isnan(b)) b = std::copysign(T{0}, b);
                recalc = true;
            }
            if (!recalc && (std::isinf(ac) || std::isinf(bd) ||
                            std::isinf(ad) || std::isinf(bc))) {
                if (std::isnan(a)) a = std::copysign(T{0}, a);
                if (std::isnan(b)) b = std::copysign(T{0}, b);
                if (std::isnan(c)) c = std::copysign(T{0}, c);
                if (std::isnan(d)) d = std::copysign(T{0}, d);
                recalc = true;
            }
            if (recalc) {
                x = inf * (a * c - b * d);
                y = inf * (a * d + b * c);
            }
        }
        return std::complex<T>(x, y);
    }

    template<typename T>
    std::complex<T> ref_c99_div(std::complex<T> lhs, std::complex<T> rhs) noexcept {
        constexpr T inf = std::numeric_limits<T>::infinity();
        const T a = lhs.real();
        const T b = lhs.imag();
        const T c = rhs.real();
        const T d = rhs.imag();

        int ilogba = 0;
        T as = a;
        T bs = b;
        if (std::isfinite(a) && std::isfinite(b)) {
            const T ma = std::max(std::fabs(a), std::fabs(b));
            if (ma != T{0}) {
                ilogba = std::ilogb(ma);
                as = std::scalbn(a, -ilogba);
                bs = std::scalbn(b, -ilogba);
            }
        }
        int ilogbw = 0;
        T cs = c;
        T ds = d;
        if (std::isfinite(c) && std::isfinite(d)) {
            const T mw = std::max(std::fabs(c), std::fabs(d));
            if (mw != T{0}) {
                ilogbw = std::ilogb(mw);
                cs = std::scalbn(c, -ilogbw);
                ds = std::scalbn(d, -ilogbw);
            }
        }

        const T denom = cs * cs + ds * ds;
        const int exp_diff = ilogba - ilogbw;
        T x = std::scalbn((as * cs + bs * ds) / denom, exp_diff);
        T y = std::scalbn((bs * cs - as * ds) / denom, exp_diff);

        if (std::isnan(x) && std::isnan(y)) {
            if (denom == T{0} && (!std::isnan(a) || !std::isnan(b))) {
                x = std::copysign(inf, c) * a;
                y = std::copysign(inf, c) * b;
            } else if ((std::isinf(a) || std::isinf(b)) &&
                       std::isfinite(c) && std::isfinite(d)) {
                const T asgn = std::copysign(std::isinf(a) ? T{1} : T{0}, a);
                const T bsgn = std::copysign(std::isinf(b) ? T{1} : T{0}, b);
                x = inf * (asgn * cs + bsgn * ds);
                y = inf * (bsgn * cs - asgn * ds);
            } else if ((std::isinf(c) || std::isinf(d)) &&
                       std::isfinite(a) && std::isfinite(b)) {
                const T csgn = std::copysign(std::isinf(c) ? T{1} : T{0}, c);
                const T dsgn = std::copysign(std::isinf(d) ? T{1} : T{0}, d);
                x = T{0} * (a * csgn + b * dsgn);
                y = T{0} * (b * csgn - a * dsgn);
            }
        }
        return std::complex<T>(x, y);
    }

    template<typename T>
    void test_complex_c99_edge_cases() {
        using C = std::complex<T>;
        using V = keisan::simd::SimdVec<C>;
        using R = keisan::simd::SimdVec<T>;
        constexpr std::size_t W = V::width;

        const T inf = std::numeric_limits<T>::infinity();
        const T qnan = std::numeric_limits<T>::quiet_NaN();
        const T nqnan = std::copysign(qnan, T{-1});
        const T fmax = std::numeric_limits<T>::max();
        const T fmin = std::numeric_limits<T>::min();
        const T fden = std::numeric_limits<T>::denorm_min();
        const T neg0 = -T{0};
        const T big = std::is_same_v<T, float> ? static_cast<T>(1e30) : static_cast<T>(1e300);
        const T small = std::is_same_v<T, float> ? static_cast<T>(1e-30) : static_cast<T>(1e-300);

        struct Pair { C lhs; C rhs; };
        const std::vector<Pair> mul_cases = {
            // Fast path & mixed-lane cases (partial NaN, normal)
            {C(T{1}, T{2}),       C(T{3}, T{4})},
            {C(inf, inf),         C(inf, inf)},       // x=NaN, y=Inf
            {C(inf, -inf),        C(inf, inf)},       // x=Inf, y=NaN
            {C(fmax, fmax),       C(fmax, fmax)},     // x=NaN, y=Inf
            {C(fmax, -fmax),      C(fmax, fmax)},     // x=Inf, y=NaN
            {C(inf, T{1}),        C(T{2}, T{3})},
            {C(T{1}, T{2}),       C(inf, T{3})},
            // Block 1 only: lhs has Inf, rhs finite or NaN
            {C(inf, T{0}),        C(T{0}, T{0})},
            {C(inf, T{1}),        C(T{0}, T{0})},
            {C(T{0}, inf),        C(T{0}, T{0})},
            {C(-inf, T{0}),       C(T{0}, neg0)},
            {C(T{0}, -inf),       C(neg0, T{0})},
            {C(inf, inf),         C(T{0}, T{0})},
            {C(inf, -inf),        C(T{0}, T{0})},
            {C(inf, T{0}),        C(qnan, T{0})},
            {C(inf, T{0}),        C(T{0}, qnan)},
            {C(inf, T{0}),        C(qnan, nqnan)},
            {C(inf, T{1}),        C(T{1}, qnan)},
            {C(inf, T{1}),        C(qnan, T{1})},
            {C(T{1}, inf),        C(T{1}, qnan)},
            {C(T{1}, -inf),       C(T{1}, qnan)},
            {C(-inf, T{1}),       C(T{1}, qnan)},
            {C(inf, inf),         C(qnan, T{1})},
            {C(inf, -inf),        C(T{1}, nqnan)},
            // Block 2 only: rhs has Inf, lhs finite or NaN
            {C(T{0}, T{0}),       C(inf, T{0})},
            {C(T{0}, T{0}),       C(T{0}, inf)},
            {C(T{0}, T{0}),       C(inf, inf)},
            {C(T{0}, T{0}),       C(-inf, T{0})},
            {C(T{0}, T{0}),       C(T{0}, -inf)},
            {C(qnan, T{0}),       C(inf, T{1})},
            {C(T{0}, qnan),       C(inf, T{1})},
            {C(qnan, nqnan),      C(inf, T{0})},
            {C(qnan, T{1}),       C(inf, T{1})},
            {C(T{1}, qnan),       C(inf, T{1})},
            {C(T{1}, qnan),       C(T{1}, inf)},
            {C(qnan, T{1}),       C(T{1}, -inf)},
            {C(T{1}, qnan),       C(inf, inf)},
            // Both Block 1 and Block 2: Inf on both lhs and rhs
            {C(inf, qnan),        C(inf, qnan)},
            {C(inf, qnan),        C(qnan, inf)},
            {C(qnan, inf),        C(inf, qnan)},
            {C(qnan, inf),        C(qnan, -inf)},
            {C(-inf, qnan),       C(inf, nqnan)},
            {C(inf, -inf),        C(qnan, inf)},
            // Block 3 (!recalc && isinf(ac||bd||ad||bc))
            {C(fmax, T{0}),       C(T{2}, qnan)},     // ac Inf only, d NaN
            {C(T{0}, fmax),       C(qnan, T{2})},     // bd Inf only, c NaN
            {C(fmax, qnan),       C(T{0}, T{2})},     // ad Inf only, b NaN
            {C(qnan, fmax),       C(T{2}, T{0})},     // bc Inf only, a NaN
            {C(fmax, T{0}),       C(T{2}, nqnan)},    // negative qNaN
            {C(nqnan, fmax),      C(T{-2}, T{0})},    // negative qNaN + negative product
            {C(fmax, fmax),       C(T{2}, qnan)},     // recovers both re and im to +Inf
            {C(big, T{0}),        C(big, qnan)},      // 1e30/1e300 finite overflow product
            {C(T{0}, big),        C(qnan, big)},
            // !recalc and no Inf products (recalc stays false)
            {C(qnan, qnan),       C(T{1}, T{1})},
            {C(T{1}, T{1}),       C(qnan, qnan)},
            {C(qnan, T{1}),       C(qnan, T{1})},
            {C(T{1}, qnan),       C(T{1}, qnan)},
        };

        // Run packed batches so mixed hot + cold lanes share vectors
        for (std::size_t base = 0; base < mul_cases.size(); base += W) {
            std::array<C, W> lhs_a{};
            std::array<C, W> rhs_a{};
            for (std::size_t k = 0; k < W; ++k) {
                const auto& tc = mul_cases[(base + k) % mul_cases.size()];
                lhs_a[k] = tc.lhs;
                rhs_a[k] = tc.rhs;
            }
            const V got = V::loadu(lhs_a.data()) * V::loadu(rhs_a.data());
            for (std::size_t k = 0; k < W; ++k) {
                const std::size_t idx = (base + k) % mul_cases.size();
                const C exp = ref_c99_mul(lhs_a[k], rhs_a[k]);
                check_fp_matches(got[k].real(), exp.real(), "mul.re", idx, k, false);
                check_fp_matches(got[k].imag(), exp.imag(), "mul.im", idx, k, false);
            }
        }

        // Run each mul case solo in a vector with a normal lane to hit mixed-lane false branch
        for (std::size_t i = 0; i < mul_cases.size(); ++i) {
            std::array<C, W> lhs_a{};
            std::array<C, W> rhs_a{};
            for (std::size_t k = 0; k < W; ++k) {
                lhs_a[k] = C(T{1.5}, T{-2.0});
                rhs_a[k] = C(T{3.0}, T{0.5});
            }
            lhs_a[0] = mul_cases[i].lhs;
            rhs_a[0] = mul_cases[i].rhs;
            const V got = V::loadu(lhs_a.data()) * V::loadu(rhs_a.data());
            const C exp0 = ref_c99_mul(lhs_a[0], rhs_a[0]);
            check_fp_matches(got[0].real(), exp0.real(), "mul_solo.re", i, 0, false);
            check_fp_matches(got[0].imag(), exp0.imag(), "mul_solo.im", i, 0, false);
            if constexpr (W > 1) {
                EXPECT_EQ(got[1], C(T{1.5}, T{-2.0}) * C(T{3.0}, T{0.5}));
            }
        }

        // Explicit spot checks verifying finite-overflow & Inf recovery produce non-NaN Inf
        {
            const C r_ac = (V(C(fmax, T{0})) * V(C(T{2}, qnan)))[0];
            EXPECT_TRUE(std::isinf(r_ac.real()) && !std::signbit(r_ac.real()));
            EXPECT_TRUE(std::isnan(r_ac.imag()));

            const C r_bd = (V(C(T{0}, fmax)) * V(C(qnan, T{2})))[0];
            EXPECT_TRUE(std::isinf(r_bd.real()) && std::signbit(r_bd.real()));
            EXPECT_TRUE(std::isnan(r_bd.imag()));

            const C r_ad = (V(C(fmax, qnan)) * V(C(T{0}, T{2})))[0];
            EXPECT_TRUE(std::isnan(r_ad.real()));
            EXPECT_TRUE(std::isinf(r_ad.imag()) && !std::signbit(r_ad.imag()));

            const C r_bc = (V(C(qnan, fmax)) * V(C(T{2}, T{0})))[0];
            EXPECT_TRUE(std::isnan(r_bc.real()));
            EXPECT_TRUE(std::isinf(r_bc.imag()) && !std::signbit(r_bc.imag()));

            const C r_both = (V(C(fmax, fmax)) * V(C(T{2}, qnan)))[0];
            EXPECT_TRUE(std::isinf(r_both.real()) && !std::signbit(r_both.real()));
            EXPECT_TRUE(std::isinf(r_both.imag()) && !std::signbit(r_both.imag()));
        }

        const std::vector<Pair> div_cases = {
            // Normal mixed lane + extreme finite scaling (ilogb/scalbn)
            {C(T{3}, T{4}),       C(T{1}, T{2})},
            {C(fmax, fmax),       C(fmax, fmax)},
            {C(fmax, -fmax),      C(fmax, fmax)},
            {C(big, big),         C(big, big)},
            {C(big, T{0}),        C(small, T{0})},
            {C(small, T{0}),      C(big, T{0})},
            {C(fmax, T{0}),       C(fmin, T{0})},
            {C(fmin, T{0}),       C(fmax, T{0})},
            {C(fden, fden),       C(fden, fden)},
            {C(fden, T{0}),       C(T{0}, fden)},
            {C(T{0}, T{0}),       C(fmax, fmax)},
            {C(T{0}, T{0}),       C(fden, fden)},
            {C(neg0, T{0}),       C(fden, T{0})},
            {C(fmax, T{0}),       C(T{1}, T{1})},
            {C(T{1}, T{0}),       C(T{0}, fden)},
            {C(T{1}, T{0}),       C(fden, T{0})},
            // Division by 0+0i (Recovery 1)
            {C(T{1}, T{2}),       C(T{0}, T{0})},
            {C(T{1}, T{2}),       C(neg0, T{0})},
            {C(T{-1}, T{2}),      C(neg0, neg0)},
            {C(T{1}, T{0}),       C(T{0}, T{0})},
            {C(T{0}, T{1}),       C(T{0}, T{0})},
            {C(T{0}, T{0}),       C(T{0}, T{0})},
            {C(qnan, T{1}),       C(T{0}, T{0})},
            {C(T{1}, qnan),       C(T{0}, T{0})},
            {C(qnan, T{-2}),      C(neg0, T{0})},
            {C(inf, T{0}),        C(T{0}, T{0})},
            {C(T{0}, inf),        C(neg0, T{0})},
            {C(inf, inf),         C(T{0}, T{0})},
            {C(qnan, qnan),       C(T{0}, T{0})},
            // Inf / finite (Recovery 2)
            {C(inf, T{0}),        C(T{1}, T{0})},
            {C(inf, T{1}),        C(T{1}, T{1})},
            {C(T{1}, inf),        C(T{1}, T{1})},
            {C(inf, inf),         C(T{1}, T{0})},
            {C(-inf, T{0}),       C(T{-1}, T{1})},
            {C(inf, -inf),        C(fmax, fmax)},
            {C(inf, T{1}),        C(fden, T{0})},
            {C(inf, qnan),        C(T{1}, T{1})},
            {C(qnan, inf),        C(T{1}, T{1})},
            {C(inf, T{1}),        C(qnan, T{1})},
            {C(inf, T{1}),        C(T{1}, qnan)},
            {C(inf, T{1}),        C(T{1}, T{0})},     // isnan(x) false, isnan(y) true
            {C(T{1}, inf),        C(T{1}, T{0})},     // isnan(x) true, isnan(y) false
            // Finite / Inf (Recovery 3)
            {C(T{1}, T{2}),       C(inf, T{0})},
            {C(T{1}, T{2}),       C(T{0}, inf)},
            {C(T{1}, T{2}),       C(inf, inf)},
            {C(T{1}, T{-2}),      C(-inf, inf)},
            {C(T{0}, T{0}),       C(inf, T{0})},
            {C(T{1}, T{2}),       C(inf, qnan)},
            {C(T{1}, T{2}),       C(qnan, inf)},
            {C(T{1}, qnan),       C(inf, T{1})},
            {C(qnan, T{1}),       C(inf, T{1})},
            {C(fmax, fmax),       C(inf, -inf)},
            {C(fden, T{0}),       C(T{0}, inf)},
            // Inf / Inf & NaN fallthrough
            {C(inf, T{1}),        C(inf, T{1})},
            {C(inf, inf),         C(inf, inf)},
            {C(qnan, qnan),       C(T{1}, T{1})},
            {C(T{1}, T{2}),       C(qnan, qnan)},
            {C(qnan, T{1}),       C(T{1}, T{0})},
            {C(T{1}, qnan),       C(T{1}, T{0})},
        };

        for (std::size_t base = 0; base < div_cases.size(); base += W) {
            std::array<C, W> lhs_a{};
            std::array<C, W> rhs_a{};
            for (std::size_t k = 0; k < W; ++k) {
                const auto& tc = div_cases[(base + k) % div_cases.size()];
                lhs_a[k] = tc.lhs;
                rhs_a[k] = tc.rhs;
            }
            const V got = V::loadu(lhs_a.data()) / V::loadu(rhs_a.data());
            for (std::size_t k = 0; k < W; ++k) {
                const std::size_t idx = (base + k) % div_cases.size();
                const C exp = ref_c99_div(lhs_a[k], rhs_a[k]);
                check_fp_matches(got[k].real(), exp.real(), "div.re", idx, k, true);
                check_fp_matches(got[k].imag(), exp.imag(), "div.im", idx, k, true);
            }
        }

        // Run each div case solo with a normal lane to preserve hot-lane accuracy
        for (std::size_t i = 0; i < div_cases.size(); ++i) {
            std::array<C, W> lhs_a{};
            std::array<C, W> rhs_a{};
            for (std::size_t k = 0; k < W; ++k) {
                lhs_a[k] = C(T{6}, T{8});
                rhs_a[k] = C(T{2}, T{0});
            }
            lhs_a[0] = div_cases[i].lhs;
            rhs_a[0] = div_cases[i].rhs;
            const V got = V::loadu(lhs_a.data()) / V::loadu(rhs_a.data());
            const C exp0 = ref_c99_div(lhs_a[0], rhs_a[0]);
            check_fp_matches(got[0].real(), exp0.real(), "div_solo.re", i, 0, true);
            check_fp_matches(got[0].imag(), exp0.imag(), "div_solo.im", i, 0, true);
            if constexpr (W > 1) {
                EXPECT_EQ(got[1], C(T{3}, T{4}));
            }
        }

        // abs(SimdVec<complex<T>>) special cases including Inf+i*NaN == +Inf
        const std::array<C, 15> abs_cases = {
            C(T{0}, T{0}),      C(neg0, neg0),      C(T{3}, T{4}),
            C(fmax, fmax),      C(fmin, fmin),      C(fden, fden),
            C(inf, T{0}),       C(T{0}, inf),       C(inf, qnan),
            C(qnan, inf),       C(-inf, qnan),      C(qnan, -inf),
            C(qnan, T{1}),      C(T{1}, qnan),      C(qnan, qnan),
        };
        for (std::size_t base = 0; base < abs_cases.size(); base += W) {
            std::array<C, W> chunk{};
            for (std::size_t k = 0; k < W; ++k) {
                chunk[k] = abs_cases[(base + k) % abs_cases.size()];
            }
            const R got = keisan::simd::abs(V::loadu(chunk.data()));
            for (std::size_t k = 0; k < W; ++k) {
                const T exp = std::hypot(chunk[k].real(), chunk[k].imag());
                check_fp_matches(got[k], exp, "abs", (base + k) % abs_cases.size(), k, true);
            }
        }
    }

    template<typename T>
    void test_int_simd_suite() {
        using V = keisan::simd::SimdVec<T>;
        using M = keisan::simd::SimdMask<T>;
        using U = std::make_unsigned_t<T>;
        constexpr std::size_t W = V::width;
        constexpr int bits = static_cast<int>(sizeof(T) * 8);

        static_assert(keisan::simd::SimdTraits<T>::width == W);
        static_assert(V::size() == W);
        static_assert(M::width == W);

        const T t_min = std::numeric_limits<T>::min();
        const T t_max = std::numeric_limits<T>::max();
        const T u_hi = static_cast<T>(U{1} << (bits - 1));
        const T u_hi_m1 = static_cast<T>((U{1} << (bits - 1)) - U{1});

        // Build diverse boundary values covering sign bit, 0, ±1, extremes, and 32-bit half ties
        std::vector<T> vals = {
            T{0}, T{1}, t_max, t_min, u_hi, u_hi_m1,
            static_cast<T>(static_cast<U>(0x12345678ULL)),
            static_cast<T>(static_cast<U>(0xFEDCBA98ULL)),
            static_cast<T>(static_cast<U>(0x0000000100000000ULL)),
            static_cast<T>(static_cast<U>(0x00000001FFFFFFFFULL)),
            static_cast<T>(static_cast<U>(0xFFFFFFFF00000000ULL)),
            static_cast<T>(static_cast<U>(0xFFFFFFFF7FFFFFFFULL)),
            static_cast<T>(static_cast<U>(0xFFFFFFFF80000000ULL)),
            static_cast<T>(static_cast<U>(0x7FFFFFFF00000000ULL)),
            static_cast<T>(static_cast<U>(0x80000000FFFFFFFFULL)),
            static_cast<T>(static_cast<U>(0x0000000000000002ULL)),
        };
        if constexpr (std::is_signed_v<T>) {
            vals.push_back(T{-1});
            vals.push_back(T{-2});
            vals.push_back(T{-42});
            vals.push_back(T{42});
        }
        while (vals.size() < 2 * W + 16) {
            vals.push_back(static_cast<T>(static_cast<U>(vals.size() * 2654435761ULL)));
        }

        // Unaligned loadu / storeu
        alignas(64) std::vector<T> out(vals.size(), T{0});
        for (std::size_t off = 0; off + W <= vals.size(); ++off) {
            const V v = V::loadu(vals.data() + off);
            v.storeu(out.data() + off);
            for (std::size_t k = 0; k < W; ++k) {
                EXPECT_EQ(v[k], vals[off + k]);
                EXPECT_EQ(out[off + k], vals[off + k]);
            }
        }

        // Aligned loada / storea
        alignas(64) std::array<T, W> a_arr{};
        alignas(64) std::array<T, W> b_arr{};
        alignas(64) std::array<T, W> c_arr{};
        alignas(64) std::array<T, W> r_arr{};

        for (std::size_t base = 0; base + W <= vals.size(); base += W) {
            for (std::size_t k = 0; k < W; ++k) {
                a_arr[k] = vals[base + k];
                b_arr[k] = vals[(base + W - 1 - k) % vals.size()];
                c_arr[k] = vals[(base + k + 3) % vals.size()];
            }
            const V va = V::loada(a_arr.data());
            const V vb = V::loada(b_arr.data());
            const V vc = V::loada(c_arr.data());

            // Arithmetic (wrapping two's complement, zero UB)
            const V vadd = va + vb;
            const V vsub = va - vb;
            const V vmul = va * vb;
            const V vfma = keisan::simd::fma(va, vb, vc);
            const V vneg = -va;
            const V vpos = +va;
            const V vabs = keisan::simd::abs(va);
            const V vnot = ~va;
            const V vand = va & vb;
            const V vor  = va | vb;
            const V vxor = va ^ vb;

            const M eq = (va == vb);
            const M ne = (va != vb);
            const M lt = (va < vb);
            const M le = (va <= vb);
            const M gt = (va > vb);
            const M ge = (va >= vb);
            const V vsel = keisan::simd::select(lt, va, vc);
            const V vmin = keisan::simd::min(va, vb);
            const V vmax = keisan::simd::max(va, vb);

            U exp_sum = U{0};
            std::size_t exp_first_lt = W;
            for (std::size_t k = 0; k < W; ++k) {
                const T a = a_arr[k];
                const T b = b_arr[k];
                const T c = c_arr[k];
                const U ua = static_cast<U>(a);
                const U ub = static_cast<U>(b);
                const U uc = static_cast<U>(c);

                EXPECT_EQ(vadd[k], static_cast<T>(ua + ub));
                EXPECT_EQ(vsub[k], static_cast<T>(ua - ub));
                EXPECT_EQ(vmul[k], static_cast<T>(ua * ub));
                EXPECT_EQ(vfma[k], static_cast<T>(ua * ub + uc));
                EXPECT_EQ(vneg[k], static_cast<T>(U{0} - ua));
                EXPECT_EQ(vpos[k], a);
                if constexpr (std::is_signed_v<T>) {
                    EXPECT_EQ(vabs[k], a < T{0} ? static_cast<T>(U{0} - ua) : a);
                } else {
                    EXPECT_EQ(vabs[k], a);
                }
                EXPECT_EQ(vnot[k], static_cast<T>(~ua));
                EXPECT_EQ(vand[k], static_cast<T>(ua & ub));
                EXPECT_EQ(vor[k],  static_cast<T>(ua | ub));
                EXPECT_EQ(vxor[k], static_cast<T>(ua ^ ub));

                EXPECT_EQ(eq[k], a == b);
                EXPECT_EQ(ne[k], a != b);
                EXPECT_EQ(lt[k], a < b);
                EXPECT_EQ(le[k], a <= b);
                EXPECT_EQ(gt[k], a > b);
                EXPECT_EQ(ge[k], a >= b);
                EXPECT_EQ(vsel[k], (a < b) ? a : c);
                EXPECT_EQ(vmin[k], (b < a) ? b : a);
                EXPECT_EQ(vmax[k], (a < b) ? b : a);

                EXPECT_EQ((!lt)[k], !(a < b));
                EXPECT_EQ((lt && eq)[k], (a < b) && (a == b));
                EXPECT_EQ((lt || eq)[k], (a < b) || (a == b));

                if (exp_first_lt == W && (a < b)) exp_first_lt = k;
                exp_sum += ua;
            }
            EXPECT_EQ(keisan::simd::reduce_add(va), static_cast<T>(exp_sum));
            EXPECT_EQ(keisan::simd::any_of(lt), exp_first_lt != W);
            EXPECT_EQ(keisan::simd::first_true_lane(lt), exp_first_lt);

            // Shifts across edge counts
            for (int sh : {-1, 0, 1, 7, 15, 31, 32, 33, 63, 64, 65}) {
                const V sl = va << sh;
                const V sr = va >> sh;
                for (std::size_t k = 0; k < W; ++k) {
                    const U ua = static_cast<U>(a_arr[k]);
                    T exp_sl = T{0};
                    T exp_sr = T{0};
                    if (sh <= 0) {
                        exp_sl = a_arr[k];
                        exp_sr = a_arr[k];
                    } else {
                        exp_sl = (sh >= bits) ? T{0} : static_cast<T>(ua << sh);
                        if (sh >= bits) {
                            if constexpr (std::is_signed_v<T>) {
                                exp_sr = (a_arr[k] < T{0}) ? T{-1} : T{0};
                            } else {
                                exp_sr = T{0};
                            }
                        } else if constexpr (std::is_signed_v<T>) {
                            const U m = U{1} << (bits - 1 - sh);
                            exp_sr = static_cast<T>(((ua >> sh) ^ m) - m);
                        } else {
                            exp_sr = static_cast<T>(ua >> sh);
                        }
                    }
                    EXPECT_EQ(sl[k], exp_sl) << "sh=" << sh << " k=" << k;
                    EXPECT_EQ(sr[k], exp_sr) << "sh=" << sh << " k=" << k;
                }
            }

            // Compound operators
            V tmp = va;
            tmp += vb;
            tmp -= vc;
            tmp *= vb;
            tmp &= vc;
            tmp |= va;
            tmp ^= vb;
            tmp <<= 3;
            tmp >>= 2;
            tmp.storea(r_arr.data());
            for (std::size_t k = 0; k < W; ++k) {
                U x = static_cast<U>(a_arr[k]);
                x += static_cast<U>(b_arr[k]);
                x -= static_cast<U>(c_arr[k]);
                x *= static_cast<U>(b_arr[k]);
                x &= static_cast<U>(c_arr[k]);
                x |= static_cast<U>(a_arr[k]);
                x ^= static_cast<U>(b_arr[k]);
                x <<= 3;
                T xt = static_cast<T>(x);
                if constexpr (std::is_signed_v<T>) {
                    const U m = U{1} << (bits - 1 - 2);
                    xt = static_cast<T>(((x >> 2) ^ m) - m);
                } else {
                    xt = static_cast<T>(x >> 2);
                }
                EXPECT_EQ(r_arr[k], xt);
            }
        }

        // Explicit signed-overflow stress: INT_MIN negation, INT_MIN * -1, INT_MAX + 1, abs(INT_MIN)
        if constexpr (std::is_signed_v<T>) {
            const V vmin_v(t_min);
            const V vmax_v(t_max);
            const V one_v(T{1});
            const V neg1_v(T{-1});
            EXPECT_EQ((-vmin_v)[0], t_min);
            EXPECT_EQ((vmin_v * neg1_v)[0], t_min);
            EXPECT_EQ(keisan::simd::abs(vmin_v)[0], t_min);
            EXPECT_EQ((vmax_v + one_v)[0], t_min);
            EXPECT_EQ((vmin_v - one_v)[0], t_max);
            EXPECT_EQ(keisan::simd::reduce_add(vmax_v), static_cast<T>(static_cast<U>(t_max) * static_cast<U>(W)));
        }
    }

    template<typename T>
    void test_fp_simd_mask_and_math_suite() {
        using V = keisan::simd::SimdVec<T>;
        using M = keisan::simd::SimdMask<T>;
        using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        constexpr std::size_t W = V::width;

        const T inf = std::numeric_limits<T>::infinity();
        const T qnan = std::numeric_limits<T>::quiet_NaN();
        const T nqnan = std::copysign(qnan, T{-1});
        const T fmax = std::numeric_limits<T>::max();
        const T flowest = std::numeric_limits<T>::lowest();
        const T fmin = std::numeric_limits<T>::min();
        const T fden = std::numeric_limits<T>::denorm_min();
        const T eps = std::numeric_limits<T>::epsilon();
        const T neg0 = -T{0};

        // 1. Exhaustive first_true_lane checks (all-false, single-lane, multi-lane lowest wins)
        {
            ZeroMallocGuard guard("fp_first_true_lane");

            const M all_false(false);
            const M all_true(true);
            EXPECT_FALSE(keisan::simd::any_of(all_false));
            EXPECT_EQ(keisan::simd::first_true_lane(all_false), W);
            EXPECT_TRUE(keisan::simd::any_of(all_true));
            EXPECT_EQ(keisan::simd::first_true_lane(all_true), std::size_t{0});

            const M cmp_false = V(T{0}) > V(T{1});
            EXPECT_FALSE(keisan::simd::any_of(cmp_false));
            EXPECT_EQ(keisan::simd::first_true_lane(cmp_false), W);

            // Every single-lane position
            for (std::size_t pos = 0; pos < W; ++pos) {
                std::array<T, W> lanes{};
                lanes[pos] = T{1};
                const M mask = V::loadu(lanes.data()) > V(T{0});
                EXPECT_TRUE(keisan::simd::any_of(mask)) << "pos=" << pos;
                EXPECT_EQ(keisan::simd::first_true_lane(mask), pos) << "pos=" << pos;
            }

            // Every two-lane combination (lowest lane must win)
            for (std::size_t i = 0; i < W; ++i) {
                for (std::size_t j = i + 1; j < W; ++j) {
                    std::array<T, W> lanes{};
                    lanes[i] = T{1};
                    lanes[j] = T{1};
                    const M mask = V::loadu(lanes.data()) > V(T{0});
                    EXPECT_TRUE(keisan::simd::any_of(mask)) << "i=" << i << " j=" << j;
                    EXPECT_EQ(keisan::simd::first_true_lane(mask), i) << "i=" << i << " j=" << j;
                }
            }

            // Every suffix [start, W) set true
            for (std::size_t start = 0; start < W; ++start) {
                std::array<T, W> lanes{};
                for (std::size_t k = start; k < W; ++k) lanes[k] = T{1};
                const M mask = V::loadu(lanes.data()) > V(T{0});
                EXPECT_TRUE(keisan::simd::any_of(mask)) << "start=" << start;
                EXPECT_EQ(keisan::simd::first_true_lane(mask), start) << "start=" << start;
            }

            // Exhaustive sweep of all 2^W patterns for W <= 8; broad sweep for wider ISA (e.g. AVX-512)
            if constexpr (W <= 8) {
                const std::size_t total_masks = std::size_t{1} << W;
                for (std::size_t bits = 0; bits < total_masks; ++bits) {
                    std::array<T, W> lanes{};
                    std::size_t expected = W;
                    for (std::size_t k = 0; k < W; ++k) {
                        if ((bits >> k) & std::size_t{1}) {
                            lanes[k] = T{1};
                            if (expected == W) expected = k;
                        }
                    }
                    const M mask = V::loadu(lanes.data()) > V(T{0});
                    EXPECT_EQ(keisan::simd::any_of(mask), expected != W) << "bits=" << bits;
                    EXPECT_EQ(keisan::simd::first_true_lane(mask), expected) << "bits=" << bits;
                }
            } else {
                for (std::uint64_t pat : {0ULL, 0xAAAAULL, 0x5555ULL, 0xF0F0ULL, 0x8000ULL, 0xFFFFULL}) {
                    std::array<T, W> lanes{};
                    std::size_t expected = W;
                    for (std::size_t k = 0; k < W; ++k) {
                        if ((pat >> (k % 16)) & 1ULL) {
                            lanes[k] = T{1};
                            if (expected == W) expected = k;
                        }
                    }
                    const M mask = V::loadu(lanes.data()) > V(T{0});
                    EXPECT_EQ(keisan::simd::any_of(mask), expected != W) << "pat=" << pat;
                    EXPECT_EQ(keisan::simd::first_true_lane(mask), expected) << "pat=" << pat;
                }
            }

            // NaN lanes compare false for > 0.0 and true for !(x > 0.0)
            std::array<T, W> nan_lanes{};
            for (std::size_t k = 0; k < W; ++k) nan_lanes[k] = T{1};
            nan_lanes[W - 1] = qnan;
            const M gt_zero = V::loadu(nan_lanes.data()) > V(T{0});
            const M not_gt_zero = !gt_zero;
            EXPECT_EQ(keisan::simd::first_true_lane(not_gt_zero), W - 1);

#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
            // Verify raw non-all-ones non-zero lanes match operator[] on NEON
            if constexpr (std::is_same_v<T, float>) {
                const std::array<std::uint32_t, 4> probes = {
                    1U, 0x00010000U, 0x80000000U, 0xFFFFFFFFU
                };
                for (std::uint32_t val : probes) {
                    for (std::size_t pos = 0; pos < 4; ++pos) {
                        alignas(16) std::uint32_t raw[4] = {0U, 0U, 0U, 0U};
                        raw[pos] = val;
                        const M raw_mask(vld1q_u32(raw));
                        EXPECT_EQ(keisan::simd::first_true_lane(raw_mask), pos) << "val=" << val << " pos=" << pos;
                    }
                }
            } else {
                const std::array<std::uint64_t, 4> probes = {
                    1ULL, 0x0000000100000000ULL, 0x8000000000000000ULL, ~0ULL
                };
                for (std::uint64_t val : probes) {
                    for (std::size_t pos = 0; pos < 2; ++pos) {
                        alignas(16) std::uint64_t raw[2] = {0ULL, 0ULL};
                        raw[pos] = val;
                        const M raw_mask(vld1q_u64(raw));
                        EXPECT_EQ(keisan::simd::first_true_lane(raw_mask), pos) << "val=" << val << " pos=" << pos;
                    }
                }
            }
#endif
        }

        // 2. abs(): clears sign bit (including -0.0 and -qNaN) with zero allocation
        const std::array<T, 14> abs_cases = {
            T{0}, neg0, T{1.25}, T{-1.25}, T{3.5}, T{-3.5},
            fmin, -fmin, fmax, flowest, fden, -fden, inf, -inf
        };
        {
            ZeroMallocGuard guard("fp_abs");
            for (std::size_t base = 0; base < abs_cases.size(); base += W) {
                std::array<T, W> in{};
                for (std::size_t k = 0; k < W; ++k) in[k] = abs_cases[(base + k) % abs_cases.size()];
                const V got = keisan::simd::abs(V::loadu(in.data()));
                for (std::size_t k = 0; k < W; ++k) {
                    const T exp = std::fabs(in[k]);
                    EXPECT_EQ(std::bit_cast<Bits>(got[k]), std::bit_cast<Bits>(exp))
                        << "abs base=" << base << " k=" << k;
                }
            }
            const V got_pqnan = keisan::simd::abs(V(qnan));
            const V got_nqnan = keisan::simd::abs(V(nqnan));
            for (std::size_t k = 0; k < W; ++k) {
                EXPECT_TRUE(std::isnan(got_pqnan[k]));
                EXPECT_FALSE(std::signbit(got_pqnan[k]));
                EXPECT_TRUE(std::isnan(got_nqnan[k]));
                EXPECT_FALSE(std::signbit(got_nqnan[k]));
            }
        }

        // 3. fma(): single-rounding exactness where hardware/std::fma is guaranteed
        constexpr bool has_single_round_fma =
#if defined(KEISAN_HAS_STD_SIMD) || defined(__FMA__) || defined(__AVX512F__) || \
    defined(KEISAN_HAS_NEON) || (!defined(KEISAN_HAS_X86_INTRIN) && !defined(KEISAN_HAS_NEON))
            true;
#else
            false;
#endif
        struct FmaCase { T a; T b; T c; };
        const std::array<FmaCase, 10> fma_cases = {{
            {T{1} + eps, T{1} - eps / T{2}, T{-1}},  // unfused rounds to 0; fused is exact nonzero
            {fmax, T{2}, -fmax},                      // unfused overflows to +Inf; fused is exact fmax
            {T{2}, T{3}, T{4}},
            {T{-1.5}, T{2.5}, T{0.25}},
            {T{0}, T{0}, neg0},
            {neg0, T{1}, T{0}},
            {fmin, T{0.5}, fden},
            {inf, T{1}, T{0}},
            {T{1}, T{2}, -inf},
            {qnan, T{1}, T{2}},
        }};
        {
            ZeroMallocGuard guard("fp_fma");
            for (std::size_t base = 0; base < fma_cases.size(); base += W) {
                std::array<T, W> a{}, b{}, c{};
                for (std::size_t k = 0; k < W; ++k) {
                    const auto& tc = fma_cases[(base + k) % fma_cases.size()];
                    a[k] = tc.a;
                    b[k] = tc.b;
                    c[k] = tc.c;
                }
                const V got = keisan::simd::fma(V::loadu(a.data()), V::loadu(b.data()), V::loadu(c.data()));
                for (std::size_t k = 0; k < W; ++k) {
                    const T exp = has_single_round_fma
                        ? std::fma(a[k], b[k], c[k])
                        : (a[k] * b[k] + c[k]);
                    if (std::isnan(exp)) {
                        EXPECT_TRUE(std::isnan(got[k])) << "fma base=" << base << " k=" << k;
                    } else {
                        EXPECT_EQ(std::bit_cast<Bits>(got[k]), std::bit_cast<Bits>(exp))
                            << "fma base=" << base << " k=" << k;
                    }
                }
            }
            if constexpr (has_single_round_fma) {
                const T cancel = keisan::simd::fma(V(T{1} + eps), V(T{1} - eps / T{2}), V(T{-1}))[0];
                EXPECT_NE(cancel, T{0});
                const T no_ovf = keisan::simd::fma(V(fmax), V(T{2}), V(-fmax))[0];
                EXPECT_EQ(no_ovf, fmax);
            }
        }

        // 4. sqrt(): IEEE-754 bit-exact including sqrt(-0.0) == -0.0, +Inf, and NaN domains
        const std::array<T, 14> sqrt_cases = {
            T{0}, neg0, T{0.25}, T{1}, T{2}, T{4}, T{9},
            fden, fmin, fmax, inf, T{-1}, -inf, qnan
        };
        {
            ZeroMallocGuard guard("fp_sqrt");
            for (std::size_t base = 0; base < sqrt_cases.size(); base += W) {
                std::array<T, W> in{};
                for (std::size_t k = 0; k < W; ++k) in[k] = sqrt_cases[(base + k) % sqrt_cases.size()];
                const V got = keisan::simd::sqrt(V::loadu(in.data()));
                for (std::size_t k = 0; k < W; ++k) {
                    const T exp = std::sqrt(in[k]);
                    if (std::isnan(exp)) {
                        EXPECT_TRUE(std::isnan(got[k])) << "sqrt base=" << base << " k=" << k;
                    } else {
                        EXPECT_EQ(std::bit_cast<Bits>(got[k]), std::bit_cast<Bits>(exp))
                            << "sqrt base=" << base << " k=" << k;
                    }
                }
            }
        }
    }

} // namespace

// ============================================================================
// Floating-Point Mask & Core Math SIMD Tests
// ============================================================================

TEST(SimdTypesTest, FloatMaskAndMath) {
    test_fp_simd_mask_and_math_suite<float>();
}

TEST(SimdTypesTest, DoubleMaskAndMath) {
    test_fp_simd_mask_and_math_suite<double>();
}

// ============================================================================
// Complex SIMD Tests
// ============================================================================

TEST(SimdTypesTest, ComplexFloat) {
    test_complex_simd_suite<float>();
}

TEST(SimdTypesTest, ComplexDouble) {
    test_complex_simd_suite<double>();
}

TEST(SimdTypesTest, ComplexFloatC99EdgeCases) {
    test_complex_c99_edge_cases<float>();
}

TEST(SimdTypesTest, ComplexDoubleC99EdgeCases) {
    test_complex_c99_edge_cases<double>();
}

// ============================================================================
// Integer SIMD Tests
// ============================================================================

TEST(SimdTypesTest, Int32) {
    test_int_simd_suite<std::int32_t>();
}

TEST(SimdTypesTest, Uint32) {
    test_int_simd_suite<std::uint32_t>();
}

TEST(SimdTypesTest, Int64) {
    test_int_simd_suite<std::int64_t>();
}

TEST(SimdTypesTest, Uint64) {
    test_int_simd_suite<std::uint64_t>();
}

// ============================================================================
// float16_t & bfloat16_t Storage & Exact Bulk Conversion Tests
// ============================================================================

TEST(SimdTypesTest, Float16ExhaustiveRoundTrip) {
    std::vector<keisan::simd::float16_t> all_h(65536);
    std::vector<float> all_f(65536);
    std::vector<keisan::simd::float16_t> rt_h(65536);

    for (std::uint32_t b = 0; b < 65536; ++b) {
        all_h[b] = keisan::simd::float16_t::from_bits(static_cast<std::uint16_t>(b));
    }

    keisan::simd::f16_to_f32(all_h.data(), all_f.data(), all_h.size());
    keisan::simd::f32_to_f16(all_f.data(), rt_h.data(), all_f.size());

    for (std::uint32_t b = 0; b < 65536; ++b) {
        const auto h = static_cast<std::uint16_t>(b);
        const float f = all_f[b];
        const auto scalar_f = keisan::simd::float16_t::from_bits(h).to_float();
        EXPECT_EQ(std::bit_cast<std::uint32_t>(f), std::bit_cast<std::uint32_t>(scalar_f)) << "h=" << h;

        const std::uint16_t exp = static_cast<std::uint16_t>((h >> 10) & 0x1FU);
        const std::uint16_t mant = static_cast<std::uint16_t>(h & 0x03FFU);
        if (exp == 0x1FU && mant != 0U) {
            EXPECT_TRUE(std::isnan(f)) << "h=" << h;
            EXPECT_EQ((rt_h[b].to_bits() & 0x8000U), (h & 0x8000U)) << "NaN sign h=" << h;
            EXPECT_TRUE((rt_h[b].to_bits() & 0x7E00U) == 0x7E00U) << "NaN not quiet h=" << h;
        } else {
            EXPECT_EQ(rt_h[b].to_bits(), h) << "round-trip mismatch h=" << h;
        }
    }

    // Spot-check exact known IEEE binary16 values
    EXPECT_EQ(std::bit_cast<std::uint32_t>(keisan::simd::float16_t::from_bits(0x0000).to_float()), 0x00000000U); // +0
    EXPECT_EQ(std::bit_cast<std::uint32_t>(keisan::simd::float16_t::from_bits(0x8000).to_float()), 0x80000000U); // -0
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x0001).to_float(), std::ldexp(1.0f, -24));  // min subnormal
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x03FF).to_float(), 1023.0f * std::ldexp(1.0f, -24)); // max subnormal
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x0400).to_float(), std::ldexp(1.0f, -14));  // min normal
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x3C00).to_float(), 1.0f);
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x7BFF).to_float(), 65504.0f);               // max finite
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0x7C00).to_float(), std::numeric_limits<float>::infinity());
    EXPECT_EQ(keisan::simd::float16_t::from_bits(0xFC00).to_float(), -std::numeric_limits<float>::infinity());
}

TEST(SimdTypesTest, Float16RoundToNearestEvenAndEdgeCases) {
    struct Case { float in; std::uint16_t expect; };
    const std::vector<Case> cases = {
        {0.0f, 0x0000},
        {-0.0f, 0x8000},
        {std::numeric_limits<float>::denorm_min(), 0x0000},
        {-std::numeric_limits<float>::denorm_min(), 0x8000},
        {std::ldexp(1.0f, -25), 0x0000},                                  // exact tie between 0 and 2^-24 -> 0 (even)
        {-std::ldexp(1.0f, -25), 0x8000},
        {std::nextafter(std::ldexp(1.0f, -25), 1.0f), 0x0001},            // just above tie -> min subnormal
        {std::nextafter(-std::ldexp(1.0f, -25), -1.0f), 0x8001},
        {std::nextafter(std::ldexp(1.0f, -14) - std::ldexp(1.0f, -25), 0.0f), 0x03FF}, // just below tie -> max subnormal
        {std::ldexp(1.0f, -14) - std::ldexp(1.0f, -25), 0x0400},                       // exact tie (odd 0x03FF vs even 0x0400) -> min normal
        {std::ldexp(1.0f, -14) - std::ldexp(1.0f, -26), 0x0400},                       // above tie -> min normal
        {1.0f + std::ldexp(1.0f, -11), 0x3C00},                           // exact tie, even LSB -> 1.0
        {1.0f + std::ldexp(1.0f, -10) + std::ldexp(1.0f, -11), 0x3C02},   // exact tie, odd LSB -> round up
        {65504.0f, 0x7BFF},
        {std::nextafter(65520.0f, 0.0f), 0x7BFF},                         // just below overflow tie -> max finite
        {65520.0f, 0x7C00},                                               // exact overflow tie -> +Inf
        {-65520.0f, 0xFC00},                                              // exact overflow tie -> -Inf
        {std::numeric_limits<float>::infinity(), 0x7C00},
        {-std::numeric_limits<float>::infinity(), 0xFC00},
    };

    std::vector<float> in_v;
    for (const auto& c : cases) in_v.push_back(c.in);
    // Add signaling NaNs (+sNaN, -sNaN) and quiet NaNs (+qNaN, -qNaN)
    const std::uint32_t nan_bits[] = {0x7F800001U, 0xFF800001U, 0x7FC00000U, 0xFFC01234U};
    for (std::uint32_t nb : nan_bits) in_v.push_back(std::bit_cast<float>(nb));

    // Check bulk conversion against scalar across multiple sizes to exercise SIMD + tail
    for (std::size_t extra = 0; extra <= 20; ++extra) {
        std::vector<float> src = in_v;
        for (std::size_t e = 0; e < extra; ++e) src.push_back(static_cast<float>(e) * 0.125f);
        std::vector<keisan::simd::float16_t> dst(src.size());
        {
            ZeroMallocGuard guard("f32_to_f16");
            keisan::simd::f32_to_f16(src.data(), dst.data(), src.size());
        }
        for (std::size_t i = 0; i < cases.size(); ++i) {
            EXPECT_EQ(dst[i].to_bits(), cases[i].expect) << "i=" << i << " extra=" << extra;
            EXPECT_EQ(keisan::simd::float16_t(cases[i].in).to_bits(), cases[i].expect);
        }
        for (std::size_t i = cases.size(); i < in_v.size(); ++i) {
            const std::uint16_t h = dst[i].to_bits();
            const std::uint16_t hs = keisan::simd::float16_t(in_v[i]).to_bits();
            EXPECT_TRUE((h & 0x7C00U) == 0x7C00U && (h & 0x03FFU) != 0U) << "NaN became non-NaN";
            EXPECT_TRUE((h & 0x0200U) != 0U) << "NaN not quieted";
            EXPECT_EQ(h & 0x8000U, std::bit_cast<std::uint32_t>(in_v[i]) >> 16 & 0x8000U);
            EXPECT_EQ(h, hs);
        }
    }
}

TEST(SimdTypesTest, BFloat16ExhaustiveRoundTripAndRNE) {
    std::vector<keisan::simd::bfloat16_t> all_b(65536);
    std::vector<float> all_f(65536);
    std::vector<keisan::simd::bfloat16_t> rt_b(65536);

    for (std::uint32_t b = 0; b < 65536; ++b) {
        all_b[b] = keisan::simd::bfloat16_t::from_bits(static_cast<std::uint16_t>(b));
    }

    keisan::simd::bf16_to_f32(all_b.data(), all_f.data(), all_b.size());
    keisan::simd::f32_to_bf16(all_f.data(), rt_b.data(), all_f.size());

    for (std::uint32_t b = 0; b < 65536; ++b) {
        const auto raw = static_cast<std::uint16_t>(b);
        const std::uint32_t expected_u32 = static_cast<std::uint32_t>(raw) << 16;
        EXPECT_EQ(std::bit_cast<std::uint32_t>(all_f[b]), expected_u32) << "b=" << b;
        if ((expected_u32 & 0x7FFFFFFFU) > 0x7F800000U) {
            EXPECT_TRUE(std::isnan(all_f[b]));
            EXPECT_EQ(rt_b[b].to_bits() & 0x8000U, raw & 0x8000U);
            EXPECT_TRUE((rt_b[b].to_bits() & 0x0040U) != 0U);
        } else {
            EXPECT_EQ(rt_b[b].to_bits(), raw) << "b=" << b;
        }
    }

    struct RawCase { std::uint32_t in_u32; std::uint16_t expect; };
    const std::vector<RawCase> rne_cases = {
        {0x00000000U, 0x0000}, // +0
        {0x80000000U, 0x8000}, // -0
        {0x00007FFFU, 0x0000}, // subnormal below tie
        {0x00008000U, 0x0000}, // subnormal exact tie -> even 0
        {0x00008001U, 0x0001}, // subnormal just above tie -> min bf16 subnormal
        {0x00018000U, 0x0002}, // subnormal exact tie -> even 2
        {0x3F808000U, 0x3F80}, // exact tie, even LSB -> 1.0
        {0x3F818000U, 0x3F82}, // exact tie, odd LSB -> round up
        {0x3F808001U, 0x3F81}, // just above tie -> round up
        {0x7F7FFFFFU, 0x7F80}, // max finite f32 overflows to +Inf
        {0xFF7FFFFFU, 0xFF80}, // min finite f32 overflows to -Inf
        {0x7F800000U, 0x7F80}, // +Inf
        {0xFF800000U, 0xFF80}, // -Inf
        {0x7F800001U, 0x7FC0}, // +sNaN -> +qNaN
        {0xFF800001U, 0xFFC0}, // -sNaN -> -qNaN
    };

    for (std::size_t extra = 0; extra <= 20; ++extra) {
        std::vector<float> src;
        for (const auto& c : rne_cases) src.push_back(std::bit_cast<float>(c.in_u32));
        for (std::size_t e = 0; e < extra; ++e) src.push_back(static_cast<float>(e) + 0.5f);
        std::vector<keisan::simd::bfloat16_t> dst(src.size());
        {
            ZeroMallocGuard guard("f32_to_bf16");
            keisan::simd::f32_to_bf16(src.data(), dst.data(), src.size());
        }
        for (std::size_t i = 0; i < rne_cases.size(); ++i) {
            EXPECT_EQ(dst[i].to_bits(), rne_cases[i].expect) << "i=" << i << " extra=" << extra;
            EXPECT_EQ(keisan::simd::bfloat16_t(src[i]).to_bits(), rne_cases[i].expect);
        }
    }
}

TEST(SimdTypesTest, HalfOperatorsAndBulkTails) {
    using keisan::simd::bfloat16_t;
    using keisan::simd::float16_t;

    // Default constructors, explicit operator float(), operator==, operator!=
    const float16_t h_def{};
    const float16_t h_pz = float16_t::from_bits(0x0000);
    const float16_t h_nz = float16_t::from_bits(0x8000);
    const float16_t h_one(1.0f);
    const float16_t h_two(2.0f);
    const float16_t h_nan = float16_t::from_bits(0x7E00);
    EXPECT_EQ(h_def.to_bits(), 0x0000);
    EXPECT_EQ(static_cast<float>(h_one), 1.0f);
    EXPECT_TRUE(h_pz == h_nz);
    EXPECT_FALSE(h_pz != h_nz);
    EXPECT_TRUE(h_one == float16_t(1.0f));
    EXPECT_FALSE(h_one == h_two);
    EXPECT_TRUE(h_one != h_two);
    EXPECT_FALSE(h_nan == h_nan);
    EXPECT_TRUE(h_nan != h_nan);

    const bfloat16_t b_def{};
    const bfloat16_t b_pz = bfloat16_t::from_bits(0x0000);
    const bfloat16_t b_nz = bfloat16_t::from_bits(0x8000);
    const bfloat16_t b_one(1.0f);
    const bfloat16_t b_two(2.0f);
    const bfloat16_t b_nan = bfloat16_t::from_bits(0x7FC0);
    EXPECT_EQ(b_def.to_bits(), 0x0000);
    EXPECT_EQ(static_cast<float>(b_one), 1.0f);
    EXPECT_TRUE(b_pz == b_nz);
    EXPECT_FALSE(b_pz != b_nz);
    EXPECT_TRUE(b_one == bfloat16_t(1.0f));
    EXPECT_FALSE(b_one == b_two);
    EXPECT_TRUE(b_one != b_two);
    EXPECT_FALSE(b_nan == b_nan);
    EXPECT_TRUE(b_nan != b_nan);

    // Explicitly cover exp > 142 overflow and exp < 102 underflow in f32_to_f16_bits
    EXPECT_EQ(float16_t(65536.0f).to_bits(), 0x7C00);
    EXPECT_EQ(float16_t(-65536.0f).to_bits(), 0xFC00);
    EXPECT_EQ(float16_t(1e5f).to_bits(), 0x7C00);
    EXPECT_EQ(float16_t(-1e5f).to_bits(), 0xFC00);
    EXPECT_EQ(float16_t(std::numeric_limits<float>::max()).to_bits(), 0x7C00);
    EXPECT_EQ(float16_t(-std::numeric_limits<float>::max()).to_bits(), 0xFC00);
    EXPECT_EQ(float16_t(std::ldexp(1.0f, -26)).to_bits(), 0x0000);
    EXPECT_EQ(float16_t(-std::ldexp(1.0f, -26)).to_bits(), 0x8000);

    // Sweep every subnormal f16 exponent [102, 112] at exact rounding boundaries
    for (std::uint32_t exp = 102; exp <= 112; ++exp) {
        const std::uint32_t shift = 126U - exp;
        const std::uint32_t halfway = std::uint32_t{1} << (shift - 1U);
        const std::uint32_t mant_samples[] = {
            0U,
            halfway - 1U,
            halfway,
            halfway + 1U,
            (std::uint32_t{1} << shift) | halfway,
        };
        for (std::uint32_t m : mant_samples) {
            const std::uint32_t f_u32 = (exp << 23) | (m & 0x007FFFFFU);
            const float f = std::bit_cast<float>(f_u32);
            const float16_t h(f);
            const float16_t hn(-f);
            EXPECT_EQ((h.to_bits() & 0x8000U), 0x0000U);
            EXPECT_EQ((hn.to_bits() & 0x8000U), 0x8000U);
            EXPECT_EQ((h.to_bits() & 0x7FFFU), (hn.to_bits() & 0x7FFFU));

            const std::uint32_t sig = (m & 0x007FFFFFU) | 0x00800000U;
            const std::uint32_t mask = (std::uint32_t{1} << shift) - 1U;
            const std::uint32_t rem = sig & mask;
            std::uint32_t q = sig >> shift;
            if (rem > halfway || (rem == halfway && (q & 1U) != 0U)) ++q;
            EXPECT_EQ(h.to_bits(), static_cast<std::uint16_t>(q)) << "exp=" << exp << " m=" << m;
        }
    }

    // Cover normal f16 rounding rem < 0x1000, == 0x1000 (even & odd), > 0x1000
    EXPECT_EQ(float16_t(std::bit_cast<float>(0x3F800FFFU)).to_bits(), 0x3C00);
    EXPECT_EQ(float16_t(std::bit_cast<float>(0x3F801000U)).to_bits(), 0x3C00);
    EXPECT_EQ(float16_t(std::bit_cast<float>(0x3F801001U)).to_bits(), 0x3C01);
    EXPECT_EQ(float16_t(std::bit_cast<float>(0x3F803000U)).to_bits(), 0x3C02);

    // Direct bulk conversion across small/tail/SIMD sizes for ALL 4 converters
    const std::array<std::size_t, 16> sizes = {0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33};
    const std::array<std::uint32_t, 10> pattern = {
        0x00000000U, 0x80000000U, 0x3F800000U, 0xBF800000U, 0x00000001U,
        0x7F7FFFFFU, 0x7F800000U, 0xFF800000U, 0x7F800001U, 0xFFC01234U,
    };
    for (std::size_t n : sizes) {
        std::vector<float> src(n);
        std::vector<float16_t> f16(n);
        std::vector<float> f16_out(n);
        std::vector<bfloat16_t> bf16(n);
        std::vector<float> bf16_out(n);
        for (std::size_t i = 0; i < n; ++i) {
            src[i] = std::bit_cast<float>(pattern[i % pattern.size()]);
        }
        keisan::simd::f32_to_f16(src.data(), f16.data(), n);
        keisan::simd::f16_to_f32(f16.data(), f16_out.data(), n);
        keisan::simd::f32_to_bf16(src.data(), bf16.data(), n);
        keisan::simd::bf16_to_f32(bf16.data(), bf16_out.data(), n);
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_EQ(f16[i].to_bits(), float16_t(src[i]).to_bits()) << "f16 n=" << n << " i=" << i;
            EXPECT_EQ(std::bit_cast<std::uint32_t>(f16_out[i]),
                      std::bit_cast<std::uint32_t>(f16[i].to_float())) << "f16_out n=" << n << " i=" << i;
            EXPECT_EQ(bf16[i].to_bits(), bfloat16_t(src[i]).to_bits()) << "bf16 n=" << n << " i=" << i;
            EXPECT_EQ(std::bit_cast<std::uint32_t>(bf16_out[i]),
                      std::bit_cast<std::uint32_t>(bf16[i].to_float())) << "bf16_out n=" << n << " i=" << i;
        }
    }
}

TEST(SimdTypesTest, HalfSpanOverloads) {
    std::array<float, 19> src{};
    for (std::size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i) * 0.5f - 4.0f;

    std::array<keisan::simd::float16_t, 19> f16{};
    std::array<float, 19> f16_rt{};
    keisan::simd::f32_to_f16(std::span<const float>(src), std::span<keisan::simd::float16_t>(f16));
    keisan::simd::f16_to_f32(std::span<const keisan::simd::float16_t>(f16), std::span<float>(f16_rt));
    for (std::size_t i = 0; i < src.size(); ++i) EXPECT_EQ(f16_rt[i], src[i]);

    std::array<keisan::simd::bfloat16_t, 19> bf16{};
    std::array<float, 19> bf16_rt{};
    keisan::simd::f32_to_bf16(std::span<const float>(src), std::span<keisan::simd::bfloat16_t>(bf16));
    keisan::simd::bf16_to_f32(std::span<const keisan::simd::bfloat16_t>(bf16), std::span<float>(bf16_rt));
    for (std::size_t i = 0; i < src.size(); ++i) EXPECT_EQ(bf16_rt[i], src[i]);

    // Empty spans
    keisan::simd::f32_to_f16(std::span<const float>{}, std::span<keisan::simd::float16_t>{});
    keisan::simd::f16_to_f32(std::span<const keisan::simd::float16_t>{}, std::span<float>{});
    keisan::simd::f32_to_bf16(std::span<const float>{}, std::span<keisan::simd::bfloat16_t>{});
    keisan::simd::bf16_to_f32(std::span<const keisan::simd::bfloat16_t>{}, std::span<float>{});

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    std::array<keisan::simd::float16_t, 5> bad_f16{};
    std::array<keisan::simd::bfloat16_t, 5> bad_bf16{};
    std::array<float, 5> bad_f32{};
    EXPECT_THROW(keisan::simd::f32_to_f16(std::span<const float>(src), std::span<keisan::simd::float16_t>(bad_f16)), std::invalid_argument);
    EXPECT_THROW(keisan::simd::f16_to_f32(std::span<const keisan::simd::float16_t>(f16), std::span<float>(bad_f32)), std::invalid_argument);
    EXPECT_THROW(keisan::simd::f32_to_bf16(std::span<const float>(src), std::span<keisan::simd::bfloat16_t>(bad_bf16)), std::invalid_argument);
    EXPECT_THROW(keisan::simd::bf16_to_f32(std::span<const keisan::simd::bfloat16_t>(bf16), std::span<float>(bad_f32)), std::invalid_argument);
#endif
}
