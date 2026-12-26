#include <gtest/gtest.h>

#include <keisan/keisan.hpp>

#include "../support/zero_malloc.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

    std::uint64_t ulp_distance(float a, float b) {
        if (std::isnan(a) && std::isnan(b)) return 0;
        if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<std::uint64_t>::max();
        if (a == b) return 0;
        if (std::isinf(a) || std::isinf(b)) return std::numeric_limits<std::uint64_t>::max();
        auto to_ordered = [](float x) -> std::uint32_t {
            const auto u = std::bit_cast<std::uint32_t>(x);
            return (u & 0x80000000u) ? (0x80000000u - (u & 0x7FFFFFFFu)) : (u + 0x80000000u);
        };
        const std::uint32_t oa = to_ordered(a);
        const std::uint32_t ob = to_ordered(b);
        return oa >= ob ? (oa - ob) : (ob - oa);
    }

    std::uint64_t ulp_distance(double a, double b) {
        if (std::isnan(a) && std::isnan(b)) return 0;
        if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<std::uint64_t>::max();
        if (a == b) return 0;
        if (std::isinf(a) || std::isinf(b)) return std::numeric_limits<std::uint64_t>::max();
        auto to_ordered = [](double x) -> std::uint64_t {
            const auto u = std::bit_cast<std::uint64_t>(x);
            return (u & 0x8000000000000000ULL)
                ? (0x8000000000000000ULL - (u & 0x7FFFFFFFFFFFFFFFULL))
                : (u + 0x8000000000000000ULL);
        };
        const std::uint64_t oa = to_ordered(a);
        const std::uint64_t ob = to_ordered(b);
        return oa >= ob ? (oa - ob) : (ob - oa);
    }

    template<typename T, typename KeisanFn, typename StdFn>
    void check_unary(
        const char* name,
        const std::vector<T>& inputs,
        KeisanFn kfn,
        StdFn sfn,
        std::uint64_t max_ulp,
        bool check_signed_zero = true
    ) {
        std::vector<T> out(inputs.size());
        {
            ZeroMallocGuard guard(name);
            keisan::assign(out, kfn(inputs));
        }
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const T got = out[i];
            const T ref = sfn(inputs[i]);
            if (std::isnan(ref)) {
                EXPECT_TRUE(std::isnan(got)) << name << " idx=" << i << " x=" << inputs[i] << " got=" << got;
            } else if (std::isinf(ref)) {
                EXPECT_TRUE(std::isinf(got) && std::signbit(got) == std::signbit(ref))
                    << name << " idx=" << i << " x=" << inputs[i] << " got=" << got << " ref=" << ref;
            } else {
                const std::uint64_t d = ulp_distance(got, ref);
                EXPECT_LE(d, max_ulp)
                    << name << " idx=" << i << " x=" << inputs[i] << " got=" << got << " ref=" << ref << " ulp=" << d;
                if (check_signed_zero && ref == T{0}) {
                    EXPECT_EQ(std::signbit(got), std::signbit(ref))
                        << name << " signed-zero mismatch idx=" << i << " x=" << inputs[i];
                }
            }
        }
    }

    template<typename T>
    std::vector<T> make_edge_inputs() {
        using L = std::numeric_limits<T>;
        return {
            T{0}, -T{0},
            T{1}, T{-1}, T{0.5}, T{-0.5}, T{0.25}, T{-0.25},
            T{1e-1}, T{-1e-1}, T{1e-4}, T{-1e-4}, T{1e-7}, T{-1e-7},
            L::denorm_min(), -L::denorm_min(),
            L::min() / T{2}, -L::min() / T{2},
            L::min(), -L::min(),
            L::max(), -L::max(),
            L::infinity(), -L::infinity(),
            L::quiet_NaN(), -L::quiet_NaN(),
        };
    }

} // namespace

// ============================================================================
// Wave 2: tan, asin, acos, atan, atan2, sinh, cosh, pow
// ============================================================================

TEST(SimdMathSpecialTest, TanAsinAcosAtanEdgeCases) {
    constexpr double pi = 3.14159265358979323846;

    auto f_tan = make_edge_inputs<float>();
    for (float x : {static_cast<float>(pi / 4), static_cast<float>(-pi / 4), 1.57f, -1.57f, 39000.0f, 1e12f, 1e20f, 1e38f}) {
        f_tan.push_back(x);
    }
    check_unary("tan_f32", f_tan,
        [](const auto& v) { return keisan::tan(v); },
        [](float x) { return std::tan(x); }, 2);

    auto d_tan = make_edge_inputs<double>();
    for (double x : {pi / 4, -pi / 4, 1.57, -1.57, 39000.0, 1e12, 1e20, 1e300}) {
        d_tan.push_back(x);
    }
    check_unary("tan_f64", d_tan,
        [](const auto& v) { return keisan::tan(v); },
        [](double x) { return std::tan(x); }, 2);

    auto f_inv = make_edge_inputs<float>();
    for (float x : {-1.5f, -1.0001f, -0.9999f, -0.75f, 0.75f, 0.9999f, 1.0001f, 1.5f, 1e10f, -1e10f}) {
        f_inv.push_back(x);
    }
    check_unary("asin_f32", f_inv, [](const auto& v) { return keisan::asin(v); }, [](float x) { return std::asin(x); }, 2);
    check_unary("acos_f32", f_inv, [](const auto& v) { return keisan::acos(v); }, [](float x) { return std::acos(x); }, 2);
    check_unary("atan_f32", f_inv, [](const auto& v) { return keisan::atan(v); }, [](float x) { return std::atan(x); }, 2);

    auto d_inv = make_edge_inputs<double>();
    for (double x : {-1.5, -1.0000001, -0.9999999, -0.75, 0.75, 0.9999999, 1.0000001, 1.5, 1e20, -1e20}) {
        d_inv.push_back(x);
    }
    check_unary("asin_f64", d_inv, [](const auto& v) { return keisan::asin(v); }, [](double x) { return std::asin(x); }, 2);
    check_unary("acos_f64", d_inv, [](const auto& v) { return keisan::acos(v); }, [](double x) { return std::acos(x); }, 2);
    check_unary("atan_f64", d_inv, [](const auto& v) { return keisan::atan(v); }, [](double x) { return std::atan(x); }, 2);
}

TEST(SimdMathSpecialTest, Atan2FullMatrix) {
    auto test_matrix = []<typename T>() {
        using L = std::numeric_limits<T>;
        const std::vector<T> vals = {
            T{0}, -T{0}, T{1}, T{-1}, T{2.5}, T{-2.5},
            L::denorm_min(), -L::denorm_min(),
            L::max(), -L::max(),
            L::infinity(), -L::infinity(),
            L::quiet_NaN(),
        };
        std::vector<T> ys, xs;
        for (T y : vals) {
            for (T x : vals) {
                ys.push_back(y);
                xs.push_back(x);
            }
        }
        std::vector<T> out(ys.size());
        {
            ZeroMallocGuard guard("atan2_matrix");
            keisan::assign(out, keisan::atan2(ys, xs));
        }
        for (std::size_t i = 0; i < ys.size(); ++i) {
            const T got = out[i];
            const T ref = std::atan2(ys[i], xs[i]);
            if (std::isnan(ref)) {
                EXPECT_TRUE(std::isnan(got)) << "y=" << ys[i] << " x=" << xs[i];
            } else {
                EXPECT_LE(ulp_distance(got, ref), 2u) << "y=" << ys[i] << " x=" << xs[i] << " got=" << got << " ref=" << ref;
                if (ref == T{0}) {
                    EXPECT_EQ(std::signbit(got), std::signbit(ref)) << "s0 y=" << ys[i] << " x=" << xs[i];
                }
            }
        }
    };
    test_matrix.template operator()<float>();
    test_matrix.template operator()<double>();
}

TEST(SimdMathSpecialTest, SinhCoshOverflowSafeWindow) {
    auto f_in = make_edge_inputs<float>();
    for (float x : {-90.0f, -89.4159f, -88.7228f, -20.0f, -1.0f, 1.0f, 20.0f, 88.7228f, 89.4159f, 89.416f, 90.0f}) {
        f_in.push_back(x);
    }
    check_unary("sinh_f32", f_in, [](const auto& v) { return keisan::sinh(v); }, [](float x) { return std::sinh(x); }, 2);
    check_unary("cosh_f32", f_in, [](const auto& v) { return keisan::cosh(v); }, [](float x) { return std::cosh(x); }, 2);

    auto d_in = make_edge_inputs<double>();
    for (double x : {-711.0, -710.4758, -709.7827, -20.0, -1.0, 1.0, 20.0, 709.7827, 710.4758, 710.476, 711.0}) {
        d_in.push_back(x);
    }
    check_unary("sinh_f64", d_in, [](const auto& v) { return keisan::sinh(v); }, [](double x) { return std::sinh(x); }, 2);
    check_unary("cosh_f64", d_in, [](const auto& v) { return keisan::cosh(v); }, [](double x) { return std::cosh(x); }, 2);
}

TEST(SimdMathSpecialTest, PowAnnexFSpecialMatrixAndValues) {
    auto test_pow = []<typename T>() {
        using L = std::numeric_limits<T>;
        const std::vector<T> vals = {
            T{0}, -T{0}, T{1}, T{-1},
            std::nextafter(T{1}, T{0}), std::nextafter(T{1}, T{2}),
            T{0.5}, T{-0.5}, T{2}, T{-2}, T{3}, T{-3},
            T{2.5}, T{-2.5}, T{10}, T{-10},
            L::denorm_min(), -L::denorm_min(),
            L::min(), -L::min(),
            L::max(), -L::max(),
            L::infinity(), -L::infinity(),
            L::quiet_NaN(),
        };
        std::vector<T> bs, es;
        for (T b : vals) {
            for (T e : vals) {
                bs.push_back(b);
                es.push_back(e);
            }
        }
        std::vector<T> out(bs.size());
        {
            ZeroMallocGuard guard("pow_matrix");
            keisan::assign(out, keisan::pow(bs, es));
        }
        for (std::size_t i = 0; i < bs.size(); ++i) {
            const T got = out[i];
            const T ref = std::pow(bs[i], es[i]);
            if (std::isnan(ref)) {
                EXPECT_TRUE(std::isnan(got)) << "b=" << bs[i] << " e=" << es[i] << " got=" << got;
            } else if (std::isinf(ref)) {
                EXPECT_TRUE(std::isinf(got) && std::signbit(got) == std::signbit(ref))
                    << "b=" << bs[i] << " e=" << es[i] << " got=" << got << " ref=" << ref;
            } else {
                EXPECT_LE(ulp_distance(got, ref), 2u)
                    << "b=" << bs[i] << " e=" << es[i] << " got=" << got << " ref=" << ref;
                if (ref == T{0}) {
                    EXPECT_EQ(std::signbit(got), std::signbit(ref))
                        << "s0 b=" << bs[i] << " e=" << es[i];
                }
            }
        }
    };
    test_pow.template operator()<float>();
    test_pow.template operator()<double>();
}

// ============================================================================
// Wave 3: erf, erfc, lgamma, tgamma
// ============================================================================

TEST(SimdMathSpecialTest, ErfErfcIncludingSubnormalTail) {
    auto f_in = make_edge_inputs<float>();
    for (float x : {-10.5f, -9.5f, -8.0f, -4.0f, -1.0f, 1.0f, 4.0f, 8.0f, 9.0f, 9.5f, 10.0f, 10.05f, 10.5f, 12.0f}) {
        f_in.push_back(x);
    }
    check_unary("erf_f32", f_in, [](const auto& v) { return keisan::erf(v); }, [](float x) { return std::erf(x); }, 2);
    check_unary("erfc_f32", f_in, [](const auto& v) { return keisan::erfc(v); }, [](float x) { return std::erfc(x); }, 2);

    auto d_in = make_edge_inputs<double>();
    for (double x : {-30.0, -26.6, -10.0, -4.0, -1.0, 1.0, 4.0, 10.0, 26.0, 26.6, 27.0, 27.2, 27.5, 30.0}) {
        d_in.push_back(x);
    }
    check_unary("erf_f64", d_in, [](const auto& v) { return keisan::erf(v); }, [](double x) { return std::erf(x); }, 2);
    check_unary("erfc_f64", d_in, [](const auto& v) { return keisan::erfc(v); }, [](double x) { return std::erfc(x); }, 2);
}

TEST(SimdMathSpecialTest, LgammaTgammaPolesRootsAndCutoffs) {
    auto f_in = make_edge_inputs<float>();
    for (float x : {-10.0f, -5.5f, -3.0f, -2.5f, -2.0f, -1.5f, -0.5f, 0.5f, 1.5f, 2.0f, 3.0f, 5.0f, 34.0f, 35.0f, 35.5f, 40.0f}) {
        f_in.push_back(x);
    }
    // Note: lgamma_f32 uses DoubleFloat reflection; dense sweeps near irrational roots (~ -2.457) can exceed 4 ULP.
    check_unary("lgamma_f32", f_in, [](const auto& v) { return keisan::lgamma(v); }, [](float x) { return std::lgamma(x); }, 4);
    check_unary("tgamma_f32", f_in, [](const auto& v) { return keisan::tgamma(v); }, [](float x) { return std::tgamma(x); }, 3);

    auto d_in = make_edge_inputs<double>();
    for (double x : {-10.0, -5.5, -3.0, -2.5, -2.0, -1.5, -0.5, 0.5, 1.5, 2.0, 3.0, 5.0, 170.0, 171.6, 171.7, 175.0}) {
        d_in.push_back(x);
    }
    check_unary("lgamma_f64", d_in, [](const auto& v) { return keisan::lgamma(v); }, [](double x) { return std::lgamma(x); }, 3);
    check_unary("tgamma_f64", d_in, [](const auto& v) { return keisan::tgamma(v); }, [](double x) { return std::tgamma(x); }, 3);

    // Explicit root sign checks for lgamma(1) = +0, lgamma(2) = +0
    std::vector<double> roots = {1.0, 2.0};
    std::vector<double> root_out(2);
    keisan::assign(root_out, keisan::lgamma(roots));
    EXPECT_EQ(root_out[0], 0.0);
    EXPECT_FALSE(std::signbit(root_out[0]));
    EXPECT_EQ(root_out[1], 0.0);
    EXPECT_FALSE(std::signbit(root_out[1]));
}

// ============================================================================
// Public Complex Expression Helpers (real, imag, arg, mag2)
// ============================================================================

TEST(SimdMathSpecialTest, ComplexPublicHelpers) {
    using C = std::complex<double>;
    std::vector<C> z = {
        {3.0, 4.0}, {-1.0, 2.0}, {0.0, -5.0}, {-3.0, -4.0}, {1.0, 0.0}, {0.0, 0.0}, {-1.0, -0.0}
    };
    std::vector<double> r(z.size()), im(z.size()), a(z.size()), m2(z.size());
    {
        ZeroMallocGuard guard("complex_helpers");
        keisan::assign(r, keisan::real(z));
        keisan::assign(im, keisan::imag(z));
        keisan::assign(a, keisan::arg(z));
        keisan::assign(m2, keisan::mag2(z));
    }
    for (std::size_t i = 0; i < z.size(); ++i) {
        EXPECT_DOUBLE_EQ(r[i], std::real(z[i]));
        EXPECT_DOUBLE_EQ(im[i], std::imag(z[i]));
        EXPECT_DOUBLE_EQ(m2[i], std::norm(z[i]));
        EXPECT_LE(ulp_distance(a[i], std::arg(z[i])), 1u) << "arg idx=" << i;
    }

    // Confirm keisan::norm(vec) remains the L2 vector norm reduction (no collision with mag2).
    const double l2 = keisan::norm(z);
    double ref_sq = 0.0;
    for (const C& v : z) ref_sq += std::norm(v);
    EXPECT_NEAR(l2, std::sqrt(ref_sq), 1e-12);

    // Confirm rvalue std::array overloads are properly deleted.
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::exp2(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::log2(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::asin(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::acos(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::atan(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::sinh(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::cosh(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::erf(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::erfc(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::lgamma(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::tgamma(std::forward<decltype(x)>(x))) {}), std::array<double, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::real(std::forward<decltype(x)>(x))) {}), std::array<C, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::imag(std::forward<decltype(x)>(x))) {}), std::array<C, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::arg(std::forward<decltype(x)>(x))) {}), std::array<C, 4>&&>);
    static_assert(!std::invocable<decltype([](auto&& x) -> decltype(keisan::mag2(std::forward<decltype(x)>(x))) {}), std::array<C, 4>&&>);
}

TEST(SimdMathSpecialTest, FusedExpressionsAndSimdDispatch) {
    using namespace keisan::ops;
    using VecD = std::vector<double>;
    using ExprT = decltype(
        keisan::tan(std::declval<const VecD&>()) +
        keisan::asin(std::declval<const VecD&>()) +
        keisan::acos(std::declval<const VecD&>()) +
        keisan::atan(std::declval<const VecD&>()) +
        keisan::atan2(std::declval<const VecD&>(), std::declval<const VecD&>()) +
        keisan::sinh(std::declval<const VecD&>()) +
        keisan::cosh(std::declval<const VecD&>()) +
        keisan::pow(std::declval<const VecD&>(), 2.5) +
        keisan::erf(std::declval<const VecD&>()) +
        keisan::erfc(std::declval<const VecD&>()) +
        keisan::lgamma(std::declval<const VecD&>()) +
        keisan::tgamma(std::declval<const VecD&>()));
    using V = keisan::simd::SimdVec<double>;
    EXPECT_EQ((keisan::detail::can_eval_simd_v<ExprT, V>), keisan::simd::is_supported_v<double>);

    for (std::size_t n : {1u, 3u, 7u, 8u, 15u, 17u, 33u}) {
        std::vector<double> x(n), y(n), out(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = 0.2 + 0.6 * static_cast<double>(i) / static_cast<double>(n);
            y[i] = 0.5 + 0.4 * static_cast<double>(i) / static_cast<double>(n);
        }
        {
            ZeroMallocGuard guard("fused_special");
            keisan::assign(out, keisan::sinh(x) + keisan::erfc(y) + keisan::pow(y, 1.5) - keisan::atan2(x, y));
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double ref = std::sinh(x[i]) + std::erfc(y[i]) + std::pow(y[i], 1.5) - std::atan2(x[i], y[i]);
            EXPECT_NEAR(out[i], ref, 1e-13 * (1.0 + std::abs(ref))) << "n=" << n << " i=" << i;
        }
    }
}
