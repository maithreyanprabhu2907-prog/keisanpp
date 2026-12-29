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

// ============================================================================
// Comprehensive Cold-Path Coverage for special.hpp / pow.hpp / hyp.hpp / trig.hpp
// ============================================================================

namespace {

    template<typename T, typename Fn>
    void for_each_special_chunk(const std::vector<T>& vals, Fn&& fn) {
        using V = keisan::simd::SimdVec<T>;
        constexpr std::size_t W = V::width;
        if (vals.empty()) return;
        for (std::size_t base = 0; base < vals.size(); base += W) {
            alignas(64) T chunk[W];
            for (std::size_t lane = 0; lane < W; ++lane) {
                chunk[lane] = vals[(base + lane) < vals.size() ? (base + lane) : 0];
            }
            const std::size_t valid = (base + W <= vals.size()) ? W : (vals.size() - base);
            fn(V::loadu(chunk), chunk, valid);
        }
    }

    template<typename T, typename Fn>
    void for_each_special_pair_chunk(const std::vector<T>& xs, const std::vector<T>& ys, Fn&& fn) {
        using V = keisan::simd::SimdVec<T>;
        constexpr std::size_t W = V::width;
        ASSERT_EQ(xs.size(), ys.size());
        if (xs.empty()) return;
        for (std::size_t base = 0; base < xs.size(); base += W) {
            alignas(64) T cx[W], cy[W];
            for (std::size_t lane = 0; lane < W; ++lane) {
                const std::size_t idx = (base + lane) < xs.size() ? (base + lane) : 0;
                cx[lane] = xs[idx];
                cy[lane] = ys[idx];
            }
            const std::size_t valid = (base + W <= xs.size()) ? W : (xs.size() - base);
            fn(V::loadu(cx), V::loadu(cy), cx, cy, valid);
        }
    }

} // namespace

TEST(SimdMathSpecialTest, LgammaTgammaColdPathsFullDomain) {
    auto test_gamma = []<typename T>() {
        using V = keisan::simd::SimdVec<T>;
        using L = std::numeric_limits<T>;
        constexpr std::size_t W = V::width;
        const T inf = L::infinity();
        const T qnan = L::quiet_NaN();
        const T den = L::denorm_min();
        const T tiny = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 1e-10f;
            else return 1e-20;
        }();
        const T lg_big = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 1e20f;
            else return 1e100;
        }();
        const T lg_ov = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 5e36f;
            else return 1e306;
        }();
        const T tg_ov = std::is_same_v<T, float> ? T{35.5f} : T{172.0};
        const T tg_df1 = std::is_same_v<T, float> ? T{-10.5f} : T{-15.5};
        const T tg_df2 = std::is_same_v<T, float> ? T{-20.5f} : T{-50.5};
        const T tg_df3 = std::is_same_v<T, float> ? T{-35.5f} : T{-171.5};
        const T tg_df4 = std::is_same_v<T, float> ? T{-40.5f} : T{-178.5};
        const T tg_unf_even = std::is_same_v<T, float> ? T{-44.5f} : T{-186.5};
        const T tg_unf_odd = std::is_same_v<T, float> ? T{-43.5f} : T{-185.5};
        const T tg_unf_far = std::is_same_v<T, float> ? T{-100.5f} : T{-300.5};

        // lgamma: fast all-Stirling, fast mixed with roots, fast no-root, and comprehensive cold vectors
        const std::vector<T> lg_inputs = {
            // Fast all-Stirling (no shifts needed)
            T{10.0}, T{12.0}, T{15.0}, T{20.0}, T{25.0}, T{30.0}, T{40.0}, T{50.0},
            // Fast mixed with roots near 1 and 2
            T{0.5}, T{0.95}, T{1.0}, T{1.05}, T{1.95}, T{2.0}, T{2.05}, T{10.0},
            // Fast no-root (< cutoff)
            T{0.5}, T{1.5}, T{2.5}, T{3.5}, T{0.25}, T{0.75}, T{1.25}, T{3.25},
            // Cold positive branches (tiny <= 0.25, tiny in (0.25, 0.75), near1, recurrence, stirling, big, ov)
            T{0.1}, T{0.5}, T{0.9}, T{1.0}, T{3.5}, T{7.5}, T{11.5}, T{-0.5},
            T{15.0}, lg_big, lg_ov, -lg_ov, T{0.0}, -T{0.0}, inf, -inf,
            // Cold negative branches (subnormal, irrational roots, large negative non-int, int poles, nan)
            -den, -L::min() / T{2}, T{-2.457}, T{-3.48}, T{-4.49}, T{-10.5}, T{-50.5}, T{-100.25},
            T{-1000.25}, T{-1.0}, T{-2.0}, T{-10.0}, qnan, -qnan, T{2.0}, T{1.0},
        };
        for_each_special_chunk(lg_inputs, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::lgamma<T>(xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::lgamma(xa[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i])) << "lgamma x=" << xa[i];
                } else if (std::isinf(ref)) {
                    EXPECT_TRUE(std::isinf(out[i]) && !std::signbit(out[i])) << "lgamma x=" << xa[i];
                } else if (std::abs(xa[i]) > T{1e15}) {
                    EXPECT_TRUE(std::isfinite(out[i])) << "lgamma big x=" << xa[i];
                } else {
                    EXPECT_TRUE(std::isfinite(out[i])) << "lgamma x=" << xa[i];
                    const T tol = std::is_same_v<T, float> ? T{2e-4f} : T{1e-11};
                    EXPECT_NEAR(out[i], ref, tol * (T{1} + std::abs(ref))) << "lgamma x=" << xa[i];
                }
            }
        });

        // tgamma: fast all-Stirling, fast mixed, and comprehensive cold vectors
        const std::vector<T> tg_inputs = {
            // Fast all-Stirling
            T{10.0}, T{12.0}, T{15.0}, T{20.0}, T{22.0}, T{25.0}, T{28.0}, T{30.0},
            // Fast mixed
            T{0.5}, T{1.5}, T{2.5}, T{3.5}, T{8.0}, T{12.0}, T{15.0}, T{20.0},
            // Cold positive branches (tiny, <2, [2,3), [3,cutoff), >=cutoff, >max_x)
            tiny, den, T{0.1}, T{1.5}, T{2.5}, T{3.5}, T{10.0}, tg_ov,
            // Cold negative branches (tiny, moderate, DF Stirling, underflow even/odd, poles, zero, inf, nan)
            -tiny, -den, T{-0.5}, T{-1.5}, T{-2.5}, T{-5.5}, tg_df1, tg_df2,
            tg_df3, tg_df4, tg_unf_even, tg_unf_odd, tg_unf_far, T{-1.0}, T{-2.0}, T{-50.0},
            T{0.0}, -T{0.0}, inf, -inf, qnan, -qnan, T{1.0}, T{2.0},
        };
        for_each_special_chunk(tg_inputs, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::tgamma<T>(xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::tgamma(xa[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i])) << "tgamma x=" << xa[i];
                } else if (std::isinf(ref)) {
                    EXPECT_TRUE(std::isinf(out[i]) && std::signbit(out[i]) == std::signbit(ref))
                        << "tgamma inf x=" << xa[i];
                } else if (ref == T{0}) {
                    EXPECT_EQ(out[i], T{0}) << "tgamma zero x=" << xa[i];
                    EXPECT_EQ(std::signbit(out[i]), std::signbit(ref)) << "tgamma s0 x=" << xa[i];
                } else if (std::abs(ref) < L::min()) {
                    EXPECT_TRUE(std::isfinite(out[i])) << "tgamma subnormal x=" << xa[i];
                    EXPECT_EQ(std::signbit(out[i]), std::signbit(ref)) << "tgamma subnormal sign x=" << xa[i];
                } else {
                    EXPECT_TRUE(std::isfinite(out[i])) << "tgamma x=" << xa[i];
                    const T tol = std::is_same_v<T, float> ? T{2e-4f} : T{1e-10};
                    EXPECT_NEAR(out[i], ref, tol * std::abs(ref)) << "tgamma x=" << xa[i];
                }
            }
        });
    };
    test_gamma.template operator()<float>();
    test_gamma.template operator()<double>();
}

TEST(SimdMathSpecialTest, ErfErfcPowAtan2HypTanColdPaths) {
    auto test_all = []<typename T>() {
        using V = keisan::simd::SimdVec<T>;
        using L = std::numeric_limits<T>;
        constexpr std::size_t W = V::width;
        const T inf = L::infinity();
        const T qnan = L::quiet_NaN();

        // erf: fast all-finite and mixed non-finite
        const std::vector<T> erf_vals = {
            T{0.0}, -T{0.0}, T{0.25}, T{-0.25}, T{1.5}, T{-1.5}, T{8.0}, T{-8.0},
            T{0.5}, T{1.0}, T{2.0}, T{10.0}, inf, -inf, qnan, -qnan,
        };
        for_each_special_chunk(erf_vals, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::erf<T>(xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::erf(xa[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else {
                    EXPECT_LE(ulp_distance(out[i], ref), 3u) << "erf x=" << xa[i];
                }
            }
        });

        // erfc: fast path and cold path incl. subnormal tail & saturation
        const T tail1 = std::is_same_v<T, float> ? T{9.5f} : T{26.5};
        const T tail2 = std::is_same_v<T, float> ? T{10.0f} : T{27.0};
        const T sat = std::is_same_v<T, float> ? T{10.5f} : T{27.5};
        const std::vector<T> erfc_vals = {
            T{0.1}, -T{0.1}, T{0.5}, -T{0.5}, T{1.5}, -T{1.5}, T{3.0}, -T{3.0},
            T{0.0}, -T{0.0}, T{0.25}, -T{0.25}, tail1, -tail1, tail2, sat,
            -sat, inf, -inf, qnan, -qnan, T{1.0}, -T{1.0}, T{4.0},
        };
        for_each_special_chunk(erfc_vals, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::erfc<T>(xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::erfc(xa[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else {
                    EXPECT_LE(ulp_distance(out[i], ref), 3u) << "erfc x=" << xa[i];
                }
            }
        });

        // pow: y_is_huge, p_ovf/p_unf in pow_cold, and second hot-path bailout (|p.hi| > log2_fast_lim)
        const T y_huge = std::is_same_v<T, float> ? T{0x1p+34f} : T{0x1p+66};
        const T x_big = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 1e20f;
            else return 1e100;
        }();
        const T x_small = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 1e-20f;
            else return 1e-100;
        }();
        const T y_ov = std::is_same_v<T, float> ? T{150.0f} : T{1050.0};
        const T y_un = std::is_same_v<T, float> ? T{-160.0f} : T{-1100.0};
        const std::vector<T> pb = {
            T{0.5}, T{0.5}, T{2.0}, T{2.0}, T{1.0}, T{-1.0}, T{-2.0}, T{2.0},
            T{2.0}, T{2.0}, x_big, x_small, T{2.0}, T{2.0}, T{0.0}, -T{0.0},
        };
        const std::vector<T> pe = {
            y_huge, -y_huge, y_huge, -y_huge, y_huge, y_huge, y_huge, y_ov,
            y_un, T{0.0}, T{10.0}, T{10.0}, T{1.0}, T{0.5}, T{-1.0}, T{-1.0},
        };
        for_each_special_pair_chunk(pb, pe, [&](const V& bv, const V& ev, const T* ba, const T* ea, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::pow<T>(bv, ev).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::pow(ba[i], ea[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else if (std::isinf(ref)) {
                    EXPECT_TRUE(std::isinf(out[i]) && std::signbit(out[i]) == std::signbit(ref));
                } else {
                    EXPECT_LE(ulp_distance(out[i], ref), 3u) << "pow b=" << ba[i] << " e=" << ea[i];
                }
            }
        });

        // atan2: up/dn scaling and r_lo_ok branches
        const T tiny1 = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 1e-25f;
            else return 1e-280;
        }();
        const T tiny2 = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 1e-24f;
            else return 1e-279;
        }();
        const T tiny3 = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 1e-30f;
            else return 1e-300;
        }();
        const T huge1 = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 1e38f;
            else return 1e308;
        }();
        const T huge2 = []() constexpr -> T {
            if constexpr (std::is_same_v<T, float>) return 2e38f;
            else return 1.5e308;
        }();
        const std::vector<T> ay = {tiny1, tiny2, tiny3, huge1, huge2, T{0}, inf, qnan};
        const std::vector<T> ax = {tiny2, tiny1, T{1.0}, huge2, huge1, -T{0}, -inf, T{1.0}};
        for_each_special_pair_chunk(ay, ax, [&](const V& yv, const V& xv, const T* ya, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::atan2<T>(yv, xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::atan2(ya[i], xa[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else {
                    EXPECT_LE(ulp_distance(out[i], ref), 2u) << "atan2 y=" << ya[i] << " x=" << xa[i];
                }
            }
        });

        // sinh / cosh: cold paths spanning small, mid, overflow-safe window, overflow, inf, nan
        const T hi1 = std::is_same_v<T, float> ? T{15.0f} : T{25.0};
        const T hi2 = std::is_same_v<T, float> ? T{88.9f} : T{710.0};
        const T hi3 = std::is_same_v<T, float> ? T{89.5f} : T{711.0};
        const std::vector<T> h_vals = {
            T{0.0}, -T{0.0}, T{0.5}, -T{0.5}, T{2.0}, -T{2.0}, hi1, -hi1,
            hi2, -hi2, hi3, -hi3, inf, -inf, qnan, -qnan,
        };
        for_each_special_chunk(h_vals, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T so[W], co[W];
            keisan::simd::sinh<T>(xv).storeu(so);
            keisan::simd::cosh<T>(xv).storeu(co);
            for (std::size_t i = 0; i < valid; ++i) {
                const T rs = std::sinh(xa[i]);
                const T rc = std::cosh(xa[i]);
                if (std::isnan(rs)) {
                    EXPECT_TRUE(std::isnan(so[i]));
                } else if (std::isinf(rs)) {
                    EXPECT_TRUE(std::isinf(so[i]) && std::signbit(so[i]) == std::signbit(rs));
                } else {
                    EXPECT_LE(ulp_distance(so[i], rs), 3u) << "sinh x=" << xa[i];
                }
                if (std::isnan(rc)) {
                    EXPECT_TRUE(std::isnan(co[i]));
                } else if (std::isinf(rc)) {
                    EXPECT_TRUE(std::isinf(co[i]) && !std::signbit(co[i]));
                } else {
                    EXPECT_LE(ulp_distance(co[i], rc), 3u) << "cosh x=" << xa[i];
                }
            }
        });

        // tan: cold path with non-finite + odd/even quadrants + huge angles
        const std::vector<T> t_vals = {
            T{0.0}, -T{0.0}, T{0.25}, T{1.57}, T{3.14}, T{4.71}, T{39000.0}, T{1e12},
            L::max(), -L::max(), inf, -inf, qnan, -qnan, T{1.0}, T{-1.0},
        };
        for_each_special_chunk(t_vals, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::tan<T>(xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                if (!std::isfinite(xa[i])) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else if (xa[i] == T{0}) {
                    EXPECT_EQ(out[i], T{0});
                    EXPECT_EQ(std::signbit(out[i]), std::signbit(xa[i]));
                } else {
                    EXPECT_FALSE(std::isnan(out[i]));
                }
            }
        });
    };
    test_all.template operator()<float>();
    test_all.template operator()<double>();
}
