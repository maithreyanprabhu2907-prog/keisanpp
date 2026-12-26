#include <gtest/gtest.h>

#include <keisan/keisan.hpp>

#include "../support/zero_malloc.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

    // Ordered integer distance between two finite same-sign/general IEEE-754 floats.
    // Treats -0.0 and +0.0 as distance 0; handles gradual underflow (subnormals) naturally.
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
    void check_unary_special_cases(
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
                EXPECT_TRUE(std::isnan(got)) << name << " idx=" << i << " x=" << inputs[i];
            } else if (std::isinf(ref)) {
                EXPECT_TRUE(std::isinf(got) && std::signbit(got) == std::signbit(ref))
                    << name << " idx=" << i << " x=" << inputs[i] << " got=" << got << " ref=" << ref;
            } else {
                EXPECT_LE(ulp_distance(got, ref), max_ulp)
                    << name << " idx=" << i << " x=" << inputs[i] << " got=" << got << " ref=" << ref;
                if (check_signed_zero && ref == T{0}) {
                    EXPECT_EQ(std::signbit(got), std::signbit(ref))
                        << name << " signed-zero mismatch idx=" << i << " x=" << inputs[i];
                }
            }
        }
    }

    template<typename T>
    std::vector<T> make_common_edge_inputs() {
        using L = std::numeric_limits<T>;
        const T pos_zero = T{0};
        const T neg_zero = -T{0};
        const T inf = L::infinity();
        const T qnan = L::quiet_NaN();
        return {
            pos_zero, neg_zero,
            T{1}, T{-1}, T{0.5}, T{-0.5},
            T{1e-1}, T{-1e-1}, T{1e-4}, T{-1e-4}, T{1e-7}, T{-1e-7},
            L::denorm_min(), -L::denorm_min(),
            L::min() / T{2}, -L::min() / T{2},
            L::min(), -L::min(),
            L::max(), -L::max(),
            inf, -inf,
            qnan, -qnan,
        };
    }

} // namespace

// ============================================================================
// Wave 1 IEEE-754 Edge Cases (float & double)
// ============================================================================

TEST(SimdMathElementaryTest, ExpEdgeCases) {
    auto f_in = make_common_edge_inputs<float>();
    for (float x : {88.0f, 88.7228f, 88.8f, 100.0f, -87.3f, -103.0f, -103.972f, -104.5f, -150.0f}) {
        f_in.push_back(x);
    }
    check_unary_special_cases("exp_f32", f_in,
        [](const auto& v) { return keisan::exp(v); },
        [](float x) { return std::exp(x); }, 1);

    auto d_in = make_common_edge_inputs<double>();
    for (double x : {709.0, 709.7827, 710.0, -708.3, -744.0, -745.1332, -746.0, -1000.0}) {
        d_in.push_back(x);
    }
    check_unary_special_cases("exp_f64", d_in,
        [](const auto& v) { return keisan::exp(v); },
        [](double x) { return std::exp(x); }, 1);
}

TEST(SimdMathElementaryTest, LogEdgeCases) {
    auto f_in = make_common_edge_inputs<float>();
    for (float x : {std::nextafter(1.0f, 0.0f), std::nextafter(1.0f, 2.0f), 2.0f, 8.0f, 1024.0f, 1e-30f, 1e30f}) {
        f_in.push_back(x);
    }
    check_unary_special_cases("log_f32", f_in,
        [](const auto& v) { return keisan::log(v); },
        [](float x) { return std::log(x); }, 1);

    auto d_in = make_common_edge_inputs<double>();
    for (double x : {std::nextafter(1.0, 0.0), std::nextafter(1.0, 2.0), 2.0, 1024.0, 1e-300, 1e300}) {
        d_in.push_back(x);
    }
    check_unary_special_cases("log_f64", d_in,
        [](const auto& v) { return keisan::log(v); },
        [](double x) { return std::log(x); }, 1);
}

TEST(SimdMathElementaryTest, SinCosEdgeCasesIncludingHugeArgs) {
    constexpr double pi = 3.14159265358979323846;

    auto f_in = make_common_edge_inputs<float>();
    for (float x : {
            static_cast<float>(pi / 2), static_cast<float>(-pi / 2),
            static_cast<float>(pi), static_cast<float>(2 * pi),
            39000.0f, 39001.0f, -39001.0f, 1e6f, -1e6f, 1e12f, 1e20f, 1e38f}) {
        f_in.push_back(x);
    }
    check_unary_special_cases("sin_f32", f_in,
        [](const auto& v) { return keisan::sin(v); },
        [](float x) { return std::sin(x); }, 1);
    check_unary_special_cases("cos_f32", f_in,
        [](const auto& v) { return keisan::cos(v); },
        [](float x) { return std::cos(x); }, 1);

    auto d_in = make_common_edge_inputs<double>();
    for (double x : {pi / 2, -pi / 2, pi, 2 * pi, 39000.0, 39001.0, -39001.0, 1e6, -1e6, 1e12, 1e20, 1e300}) {
        d_in.push_back(x);
    }
    check_unary_special_cases("sin_f64", d_in,
        [](const auto& v) { return keisan::sin(v); },
        [](double x) { return std::sin(x); }, 1);
    check_unary_special_cases("cos_f64", d_in,
        [](const auto& v) { return keisan::cos(v); },
        [](double x) { return std::cos(x); }, 1);
}

TEST(SimdMathElementaryTest, TanhExpm1Log1pEdgeCases) {
    auto f_in = make_common_edge_inputs<float>();
    for (float x : {1e-8f, -1e-8f, 1e-12f, -1e-12f, 10.0f, -10.0f, 20.0f, -20.0f, 90.0f, -90.0f}) {
        f_in.push_back(x);
    }
    check_unary_special_cases("tanh_f32", f_in,
        [](const auto& v) { return keisan::tanh(v); },
        [](float x) { return std::tanh(x); }, 1);
    check_unary_special_cases("expm1_f32", f_in,
        [](const auto& v) { return keisan::expm1(v); },
        [](float x) { return std::expm1(x); }, 1);
    check_unary_special_cases("log1p_f32", f_in,
        [](const auto& v) { return keisan::log1p(v); },
        [](float x) { return std::log1p(x); }, 1);

    auto d_in = make_common_edge_inputs<double>();
    for (double x : {1e-15, -1e-15, 1e-16, -1e-16, -1.0 + 1e-15, 20.0, -20.0, 40.0, -40.0, 710.0, -710.0}) {
        d_in.push_back(x);
    }
    check_unary_special_cases("tanh_f64", d_in,
        [](const auto& v) { return keisan::tanh(v); },
        [](double x) { return std::tanh(x); }, 1);
    check_unary_special_cases("expm1_f64", d_in,
        [](const auto& v) { return keisan::expm1(v); },
        [](double x) { return std::expm1(x); }, 1);
    check_unary_special_cases("log1p_f64", d_in,
        [](const auto& v) { return keisan::log1p(v); },
        [](double x) { return std::log1p(x); }, 1);
}

TEST(SimdMathElementaryTest, CopysignBitExact) {
    const auto f_mag = make_common_edge_inputs<float>();
    std::vector<float> f_sgn(f_mag.size());
    for (std::size_t i = 0; i < f_mag.size(); ++i) {
        f_sgn[i] = (i % 2 == 0) ? -0.0f : 1.0f;
    }
    std::vector<float> f_out(f_mag.size());
    {
        ZeroMallocGuard guard("copysign_f32");
        keisan::assign(f_out, keisan::copysign(f_mag, f_sgn));
    }
    for (std::size_t i = 0; i < f_mag.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint32_t>(f_out[i]),
                  std::bit_cast<std::uint32_t>(std::copysign(f_mag[i], f_sgn[i])))
            << "f32 idx=" << i;
    }

    const auto d_mag = make_common_edge_inputs<double>();
    std::vector<double> d_sgn(d_mag.size());
    for (std::size_t i = 0; i < d_mag.size(); ++i) {
        d_sgn[i] = (i % 2 == 0) ? -0.0 : 1.0;
    }
    std::vector<double> d_out(d_mag.size());
    {
        ZeroMallocGuard guard("copysign_f64");
        keisan::assign(d_out, keisan::copysign(d_mag, d_sgn));
    }
    for (std::size_t i = 0; i < d_mag.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(d_out[i]),
                  std::bit_cast<std::uint64_t>(std::copysign(d_mag[i], d_sgn[i])))
            << "f64 idx=" << i;
    }
}

TEST(SimdMathElementaryTest, FusedExpressionsAndTailLengthsZeroMalloc) {
    using namespace keisan::ops;
    for (std::size_t n : {1u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 33u, 129u}) {
        std::vector<double> x(n), y(n), z(n), out(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = -2.0 + 4.0 * static_cast<double>(i) / static_cast<double>(n);
            y[i] = 0.1 * static_cast<double>(i);
            z[i] = 0.5 + 0.05 * static_cast<double>(i);
        }
        {
            ZeroMallocGuard guard("fused_elementary");
            keisan::assign(out, 2.0 * keisan::exp(x) + 0.5 * keisan::sin(y) - keisan::tanh(z));
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double ref = 2.0 * std::exp(x[i]) + 0.5 * std::sin(y[i]) - std::tanh(z[i]);
            EXPECT_NEAR(out[i], ref, 1e-13 * (1.0 + std::abs(ref))) << "n=" << n << " i=" << i;
        }
    }
}

// ============================================================================
// Wave 1 Public APIs: exp2, log2, sincos + SIMD Dispatch Verification
// ============================================================================

TEST(SimdMathElementaryTest, Exp2Log2EdgeCasesAndExactPowers) {
    auto f_in = make_common_edge_inputs<float>();
    for (float x : {-149.0f, -126.0f, -1.0f, 0.0f, 1.0f, 2.0f, 10.0f, 127.0f, 127.99f, 128.0f, 150.0f}) {
        f_in.push_back(x);
    }
    check_unary_special_cases("exp2_f32", f_in,
        [](const auto& v) { return keisan::exp2(v); },
        [](float x) { return std::exp2(x); }, 1);

    auto f_log = make_common_edge_inputs<float>();
    for (float x : {std::ldexp(1.0f, -149), std::ldexp(1.0f, -126), 0.25f, 0.5f, 2.0f, 8.0f, 1024.0f, std::ldexp(1.0f, 127)}) {
        f_log.push_back(x);
    }
    check_unary_special_cases("log2_f32", f_log,
        [](const auto& v) { return keisan::log2(v); },
        [](float x) { return std::log2(x); }, 1);

    auto d_in = make_common_edge_inputs<double>();
    for (double x : {-1074.0, -1022.0, -1.0, 0.0, 1.0, 2.0, 53.0, 1023.0, 1024.0, 2000.0}) {
        d_in.push_back(x);
    }
    check_unary_special_cases("exp2_f64", d_in,
        [](const auto& v) { return keisan::exp2(v); },
        [](double x) { return std::exp2(x); }, 1);

    auto d_log = make_common_edge_inputs<double>();
    for (double x : {std::ldexp(1.0, -1074), std::ldexp(1.0, -1022), 0.25, 0.5, 2.0, 1024.0, std::ldexp(1.0, 1023)}) {
        d_log.push_back(x);
    }
    check_unary_special_cases("log2_f64", d_log,
        [](const auto& v) { return keisan::log2(v); },
        [](double x) { return std::log2(x); }, 1);

    // Exact integer powers of 2
    std::vector<double> d_pows, d_exp2_out, d_log2_in, d_log2_out;
    for (int e = -1022; e <= 1023; ++e) {
        d_pows.push_back(static_cast<double>(e));
        d_log2_in.push_back(std::ldexp(1.0, e));
    }
    d_exp2_out.resize(d_pows.size());
    d_log2_out.resize(d_log2_in.size());
    {
        ZeroMallocGuard guard("exact_exp2_log2_f64");
        keisan::assign(d_exp2_out, keisan::exp2(d_pows));
        keisan::assign(d_log2_out, keisan::log2(d_log2_in));
    }
    for (std::size_t i = 0; i < d_pows.size(); ++i) {
        EXPECT_EQ(std::bit_cast<std::uint64_t>(d_exp2_out[i]),
                  std::bit_cast<std::uint64_t>(d_log2_in[i])) << "exp2 exact e=" << d_pows[i];
        EXPECT_EQ(std::bit_cast<std::uint64_t>(d_log2_out[i]),
                  std::bit_cast<std::uint64_t>(d_pows[i])) << "log2 exact e=" << d_pows[i];
    }
}

TEST(SimdMathElementaryTest, SincosEdgeCasesAliasingAndTailLengths) {
    using namespace keisan::ops;
    constexpr double pi = 3.14159265358979323846;

    auto run_sincos_check = [](const char* name, const auto& xs) {
        using T = typename std::decay_t<decltype(xs)>::value_type;
        std::vector<T> s_out(xs.size()), c_out(xs.size());
        {
            ZeroMallocGuard guard(name);
            keisan::sincos(xs, s_out, c_out);
        }
        for (std::size_t i = 0; i < xs.size(); ++i) {
            const T rs = std::sin(xs[i]);
            const T rc = std::cos(xs[i]);
            if (std::isnan(rs)) {
                EXPECT_TRUE(std::isnan(s_out[i])) << name << " sin NaN i=" << i;
                EXPECT_TRUE(std::isnan(c_out[i])) << name << " cos NaN i=" << i;
            } else {
                EXPECT_LE(ulp_distance(s_out[i], rs), 1u) << name << " sin x=" << xs[i];
                EXPECT_LE(ulp_distance(c_out[i], rc), 1u) << name << " cos x=" << xs[i];
                if (rs == T{0}) {
                    EXPECT_EQ(std::signbit(s_out[i]), std::signbit(rs)) << name << " sin s0 x=" << xs[i];
                }
            }
        }
    };

    auto f_in = make_common_edge_inputs<float>();
    for (float x : {static_cast<float>(pi / 2), static_cast<float>(-pi), 39000.0f, 1e12f, 1e38f}) {
        f_in.push_back(x);
    }
    run_sincos_check("sincos_f32", f_in);

    auto d_in = make_common_edge_inputs<double>();
    for (double x : {pi / 2, -pi, 39000.0, 1e12, 1e20, 1e300}) {
        d_in.push_back(x);
    }
    run_sincos_check("sincos_f64", d_in);

    // Tail lengths, fused expression input, exact in-place, and partial overlap.
    for (std::size_t n : {1u, 3u, 7u, 8u, 15u, 17u, 33u}) {
        std::vector<double> x(n), s(n), c(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = -3.0 + 6.0 * static_cast<double>(i) / static_cast<double>(n);
        }
        {
            ZeroMallocGuard guard("sincos_fused_expr");
            keisan::sincos(2.0 * x + 0.25, std::span{s}, std::span{c});
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double arg = 2.0 * x[i] + 0.25;
            EXPECT_LE(ulp_distance(s[i], std::sin(arg)), 1u) << "n=" << n << " i=" << i;
            EXPECT_LE(ulp_distance(c[i], std::cos(arg)), 1u) << "n=" << n << " i=" << i;
        }
        // In-place: sin_out aliases x
        std::vector<double> x_orig = x;
        {
            ZeroMallocGuard guard("sincos_inplace");
            keisan::sincos(x, x, c);
        }
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_LE(ulp_distance(x[i], std::sin(x_orig[i])), 1u);
            EXPECT_LE(ulp_distance(c[i], std::cos(x_orig[i])), 1u);
        }
    }

    // Partial overlap between arg and sin_out (uses stack scratch <= 1024, zero malloc)
    std::vector<double> buf(35);
    for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = 0.1 * static_cast<double>(i);
    std::vector<double> ref_s(33), ref_c(33), cos_buf(33);
    for (std::size_t i = 0; i < 33; ++i) {
        ref_s[i] = std::sin(buf[i]);
        ref_c[i] = std::cos(buf[i]);
    }
    {
        ZeroMallocGuard guard("sincos_partial_overlap");
        keisan::sincos(std::span{buf.data(), 33}, std::span{buf.data() + 1, 33}, std::span{cos_buf});
    }
    for (std::size_t i = 0; i < 33; ++i) {
        EXPECT_LE(ulp_distance(buf[i + 1], ref_s[i]), 1u) << "partial overlap i=" << i;
        EXPECT_LE(ulp_distance(cos_buf[i], ref_c[i]), 1u) << "partial overlap i=" << i;
    }

    // StridedSpan targets
    std::vector<double> x_s = {0.0, 0.5, 1.0, 1.5, 2.0};
    std::vector<double> s_backing(10, 0.0), c_backing(10, 0.0);
    keisan::StridedSpan<double> s_strided(s_backing.data(), 5, 2);
    keisan::StridedSpan<double> c_strided(c_backing.data(), 5, 2);
    {
        ZeroMallocGuard guard("sincos_strided");
        keisan::sincos(x_s, s_strided, c_strided);
    }
    for (std::size_t i = 0; i < 5; ++i) {
        EXPECT_LE(ulp_distance(s_strided[i], std::sin(x_s[i])), 1u);
        EXPECT_LE(ulp_distance(c_strided[i], std::cos(x_s[i])), 1u);
    }
}

TEST(SimdMathElementaryTest, ElementaryOpsDispatchViaSimd) {
    using namespace keisan::ops;
    // Verify at compile time that Wave 1 math ops stay vectorized when SIMD is enabled.
    using VecD = std::vector<double>;
    using ExprT = decltype(2.0 * keisan::exp(std::declval<const VecD&>()) +
                           keisan::exp2(std::declval<const VecD&>()) +
                           keisan::log(std::declval<const VecD&>()) +
                           keisan::log2(std::declval<const VecD&>()) +
                           keisan::sin(std::declval<const VecD&>()) +
                           keisan::cos(std::declval<const VecD&>()) +
                           keisan::tanh(std::declval<const VecD&>()) +
                           keisan::expm1(std::declval<const VecD&>()) +
                           keisan::log1p(std::declval<const VecD&>()) +
                           keisan::copysign(std::declval<const VecD&>(), -1.0));
    using V = keisan::simd::SimdVec<double>;
    EXPECT_EQ((keisan::detail::can_eval_simd_v<ExprT, V>), keisan::simd::is_supported_v<double>);
    // Confirm plain containers wrapped by as_operand_ref (as in keisan::sincos) also dispatch via SIMD.
    using VecRefD = std::remove_cvref_t<decltype(keisan::detail::as_operand_ref(std::declval<const VecD&>()))>;
    using SpanRefD = std::remove_cvref_t<decltype(keisan::detail::as_operand_ref(std::declval<const std::span<double>&>()))>;
    EXPECT_EQ((keisan::detail::can_eval_simd_v<VecRefD, V>), keisan::simd::is_supported_v<double>);
    EXPECT_EQ((keisan::detail::can_eval_simd_v<SpanRefD, V>), keisan::simd::is_supported_v<double>);
}
