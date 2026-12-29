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

// ============================================================================
// Direct SIMD Coverage: trig_reduce_pi_2 (Payne-Hanek), exp_scaled_pow2, cold paths
// ============================================================================

namespace {

    template<typename T, typename Fn>
    void for_each_simd_chunk(const std::vector<T>& vals, Fn&& fn) {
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
    void for_each_simd_pair_chunk(const std::vector<T>& xs, const std::vector<T>& ys, Fn&& fn) {
        using V = keisan::simd::SimdVec<T>;
        constexpr std::size_t W = V::width;
        ASSERT_EQ(xs.size(), ys.size());
        if (xs.empty()) return;
        for (std::size_t base = 0; base < xs.size(); base += W) {
            alignas(64) T cx[W];
            alignas(64) T cy[W];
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

TEST(SimdMathElementaryTest, TrigReducePi2PayneHanekFullDomain) {
    constexpr double kPi4 = 0.785398163397448309616;

    auto verify_reduce = [&]<typename T>(const std::vector<T>& inputs, double eps) {
        using V = keisan::simd::SimdVec<T>;
        constexpr std::size_t W = V::width;
        for_each_simd_chunk(inputs, [&](const V& xv, const T* x_arr, std::size_t valid) {
            const auto res = keisan::simd::trig_reduce_pi_2<T>(xv);
            alignas(64) T rh[W], rl[W], qv[W];
            res.r_hi.storeu(rh);
            res.r_lo.storeu(rl);
            res.q.storeu(qv);
            for (std::size_t i = 0; i < valid; ++i) {
                const T x = x_arr[i];
                if (std::isfinite(x)) {
                    EXPECT_TRUE(std::isfinite(rh[i])) << "x=" << x;
                    EXPECT_TRUE(std::isfinite(rl[i])) << "x=" << x;
                    const double r = static_cast<double>(rh[i]) + static_cast<double>(rl[i]);
                    EXPECT_LE(std::abs(r), kPi4 + eps) << "x=" << x << " r=" << r;
                    EXPECT_TRUE(qv[i] == T{0} || qv[i] == T{1} || qv[i] == T{2} || qv[i] == T{3})
                        << "x=" << x << " q=" << qv[i];
                    if (x == T{0}) {
                        EXPECT_EQ(rh[i], T{0});
                        // Note: callers (sincos/tan) restore -0.0 signbit via select(is_zero(x), x, s);
                        // trig_reduce_pi_2's Cody-Waite fast path only guarantees zero magnitude.
                    }
                }
            }
        });
    };

    const float fmax = std::numeric_limits<float>::max();
    const float finf = std::numeric_limits<float>::infinity();
    const float fqnan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> f_vals = {
        // Non-finite only vector (covers !any_of(slow) in trig_reduce_pi_2_cold)
        finf, -finf, fqnan, -fqnan, 0.0f, -0.0f, 0.5f, -0.5f,
        // Pure hot Cody-Waite vector
        0.0f, 0.25f, 1.0f, 1.57f, -1.57f, 10.0f, -100.0f, 379.0f,
        // Mixed hot + cold + Payne-Hanek angles covering all quadrants, frac >= 0.5, sh == 0,
        // base_idx < 0, prod_lsb > 1, prod_lsb + 56 < -192, and worst-case near-multiples of pi/2
        381.0f, -381.0f, 400.0f, -400.0f, 1000.0f, -1000.0f, 1001.6f, -1001.6f,
        1003.2f, -1003.2f, 1004.8f, -1004.8f, 39000.0f, 39001.0f, -39001.0f, 0x1.0p+32f,
        1e6f, -1e6f, 1e12f, -1e12f, 1e20f, -1e20f, 1e38f, -1e38f,
        fmax, -fmax, 0x1.5c0e66p+73f, -0x1.5c0e66p+73f, 0x1.f37c8ap+95f, -0x1.f37c8ap+95f, 0.0f, -0.0f,
    };
    verify_reduce.template operator()<float>(f_vals, 1e-6);

    const double dmax = std::numeric_limits<double>::max();
    const double dinf = std::numeric_limits<double>::infinity();
    const double dqnan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<double> d_vals = {
        // Non-finite only + zero/small vector (covers !any_of(slow) in trig_reduce_pi_2_cold)
        dinf, -dinf, dqnan, -dqnan,
        0.0, -0.0, 0.5, -0.5,
        // Pure hot Cody-Waite vector
        0.25, 1.57, -1.57, 6399.0,
        // Huge angles covering all quadrants, frac_neg, j_start == 0 / > 0, sh == 0,
        // m_lo == 0, base_idx < 0, and worst-case near-multiples of pi/2 (top >= 1)
        6401.0, -6401.0, 6500.0, -6500.0,
        10000.0, -10000.0, 10001.6, -10001.6,
        10003.2, -10003.2, 10004.8, -10004.8,
        39000.0, 39001.0, -39001.0, 0x1.0p+84,
        1e6, -1e6, 1e12, -1e12,
        1e20, -1e20, 1e100, -1e100,
        1e300, -1e300, dmax, -dmax,
        0x1.ae04fdb542be8p+113, -0x1.ae04fdb542be8p+113,
        0x1.e7e44a78ac18cp+197, -0x1.e7e44a78ac18cp+197,
    };
    verify_reduce.template operator()<double>(d_vals, 1e-14);

    // Verify sin/cos/sincos/tan through direct SIMD calls on huge angles.
    auto verify_trig_huge = [&]<typename T>(const std::vector<T>& inputs) {
        using V = keisan::simd::SimdVec<T>;
        constexpr std::size_t W = V::width;
        const T tol = std::is_same_v<T, float> ? T{1e-5f} : T{1e-12};
        for_each_simd_chunk(inputs, [&](const V& xv, const T* x_arr, std::size_t valid) {
            const auto sc = keisan::simd::sincos<T>(xv);
            const auto tv = keisan::simd::tan<T>(xv);
            alignas(64) T sv[W], cv[W], tanv[W];
            sc.sin.storeu(sv);
            sc.cos.storeu(cv);
            tv.storeu(tanv);
            for (std::size_t i = 0; i < valid; ++i) {
                const T x = x_arr[i];
                if (std::isfinite(x)) {
                    EXPECT_TRUE(std::isfinite(sv[i]) && std::abs(sv[i]) <= T{1} + tol) << "sin x=" << x;
                    EXPECT_TRUE(std::isfinite(cv[i]) && std::abs(cv[i]) <= T{1} + tol) << "cos x=" << x;
                    const T pyth = sv[i] * sv[i] + cv[i] * cv[i];
                    EXPECT_NEAR(pyth, T{1}, tol) << "pyth x=" << x;
                    if (std::abs(x) <= T{1e6}) {
                        EXPECT_NEAR(sv[i], std::sin(x), tol) << "sin vs std x=" << x;
                        EXPECT_NEAR(cv[i], std::cos(x), tol) << "cos vs std x=" << x;
                        if (std::abs(cv[i]) > T{0.05}) {
                            EXPECT_NEAR(tanv[i], std::tan(x), tol * (T{1} + std::abs(tanv[i]))) << "tan vs std x=" << x;
                        }
                    }
                } else {
                    EXPECT_TRUE(std::isnan(sv[i])) << "sin nonfin x=" << x;
                    EXPECT_TRUE(std::isnan(cv[i])) << "cos nonfin x=" << x;
                    EXPECT_TRUE(std::isnan(tanv[i])) << "tan nonfin x=" << x;
                }
            }
        });
    };
    verify_trig_huge.template operator()<float>(f_vals);
    verify_trig_huge.template operator()<double>(d_vals);
}

TEST(SimdMathElementaryTest, ExpScaledPow2AndColdPaths) {
    // 1. exp_scaled_pow2<float> & <double> including exp_scaled_pow2_huge_scalar branches.
    {
        const float inf = std::numeric_limits<float>::infinity();
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const std::vector<float> fx = {
            1.0f, 89.0f, -89.0f, 200.0f, -200.0f, inf, -inf, qnan,
            inf, -inf, 1.0f, 1.0f, 1.0f, 0x1.0p+22f, -0x1.0p+22f, 0.0f,
        };
        const std::vector<float> fs = {
            0.0f, -1.0f, 1.0f, 0.0f, 0.0f, -inf, inf, 0.0f,
            0.0f, 0.0f, inf, -inf, qnan, -0x1.715476p+22f, 0x1.715476p+22f, 0.0f,
        };
        for_each_simd_pair_chunk(fx, fs, [&](const auto& xv, const auto& sv, const float* xa, const float* sa, std::size_t valid) {
            alignas(64) float out[keisan::simd::SimdVec<float>::width];
            keisan::simd::exp_scaled_pow2<float>(xv, sv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                if (std::isnan(xa[i]) || std::isnan(sa[i]) ||
                    (std::isinf(xa[i]) && std::isinf(sa[i]) && std::signbit(xa[i]) != std::signbit(sa[i]))) {
                    EXPECT_TRUE(std::isnan(out[i])) << "f32 x=" << xa[i] << " s=" << sa[i];
                } else {
                    EXPECT_FALSE(std::isnan(out[i])) << "f32 x=" << xa[i] << " s=" << sa[i];
                    EXPECT_GE(out[i], 0.0f) << "f32 x=" << xa[i] << " s=" << sa[i];
                }
            }
        });

        const double dinf = std::numeric_limits<double>::infinity();
        const double dqnan = std::numeric_limits<double>::quiet_NaN();
        const std::vector<double> dx = {
            1.0, 710.0, -710.0, 1000.0,
            -1000.0, dinf, -dinf, dqnan,
            dinf, -dinf, 1.0, 1.0,
            1.0, 0.0, 0.0, 1.0,
            // huge_cancel pairs hitting all branches of exp_scaled_pow2_huge_scalar:
            0x1.0p+33, 0x1.0p+33, -0x1.0p+33, -0x1.0p+33,
            0x1.db44000000000p+64, 0x1.e0c6000000000p+64, 0x1.d8f2000000000p+64, 0x1.d910000000000p+64,
            0x1.0p+90, -0x1.0p+90, 0x1.0p+33, 1.0,
        };
        const std::vector<double> ds = {
            0.0, -1.0, 1.0, 0.0,
            0.0, -dinf, dinf, 0.0,
            0.0, 0.0, dinf, -dinf,
            dqnan, 0.0, std::numeric_limits<double>::denorm_min(), 0.0,
            -0x1.71547652782fep+33, -0x1.71547652f82fep+33, 0x1.71547652f82fep+33, 0x1.71547652782fep+33,
            -0x1.56d4e8fd74dcep+65, -0x1.5ace02974eaa2p+65, -0x1.55286e002ee53p+65, -0x1.553e11f31dbe0p+65,
            -0x1.71547652b82fep+90, 0x1.71547652b82fep+90, -0x1.71547652782fep+33, 0.0,
        };
        for_each_simd_pair_chunk(dx, ds, [&](const auto& xv, const auto& sv, const double* xa, const double* sa, std::size_t valid) {
            alignas(64) double out[keisan::simd::SimdVec<double>::width];
            keisan::simd::exp_scaled_pow2<double>(xv, sv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                if (std::isnan(xa[i]) || std::isnan(sa[i]) ||
                    (std::isinf(xa[i]) && std::isinf(sa[i]) && std::signbit(xa[i]) != std::signbit(sa[i]))) {
                    EXPECT_TRUE(std::isnan(out[i])) << "f64 x=" << xa[i] << " s=" << sa[i];
                } else {
                    EXPECT_FALSE(std::isnan(out[i])) << "f64 x=" << xa[i] << " s=" << sa[i];
                    EXPECT_GE(out[i], 0.0) << "f64 x=" << xa[i] << " s=" << sa[i];
                }
            }
        });
    }

    // 2. Extended-precision helpers: log_df, log2_df, exp_df, exp2_df.
    auto check_df_helpers = [&]<typename T>() {
        using V = keisan::simd::SimdVec<T>;
        using L = std::numeric_limits<T>;
        constexpr std::size_t W = V::width;
        const std::vector<T> pos = {
            T{0.75}, T{0.8}, T{0.9}, T{1.0}, T{1.15}, T{1.3}, T{1.5}, T{1.9},
            L::denorm_min(), L::min() / T{2}, L::min(), T{2.0}, T{3.0}, T{10.0}, T{100.0}, T{1e10},
        };
        for_each_simd_chunk(pos, [&](const V& xv, const T* xa, std::size_t valid) {
            const auto l1 = keisan::simd::log_df<T>(xv);
            const auto l2 = keisan::simd::log2_df<T>(xv);
            alignas(64) T l1h[W], l1l[W], l2h[W], l2l[W];
            l1.hi.storeu(l1h);
            l1.lo.storeu(l1l);
            l2.hi.storeu(l2h);
            l2.lo.storeu(l2l);
            const T tol = std::is_same_v<T, float> ? T{1e-5f} : T{1e-12};
            for (std::size_t i = 0; i < valid; ++i) {
                EXPECT_NEAR(l1h[i] + l1l[i], std::log(xa[i]), tol * (T{1} + std::abs(std::log(xa[i]))));
                EXPECT_NEAR(l2h[i] + l2l[i], std::log2(xa[i]), tol * (T{1} + std::abs(std::log2(xa[i]))));
            }
        });

        const T ov = std::is_same_v<T, float> ? T{95.0f} : T{720.0};
        const T un = std::is_same_v<T, float> ? T{-110.0f} : T{-760.0};
        const T ov2 = std::is_same_v<T, float> ? T{130.0f} : T{1030.0};
        const T un2 = std::is_same_v<T, float> ? T{-155.0f} : T{-1080.0};
        const T qnan = L::quiet_NaN();
        const std::vector<T> eh = {T{0}, T{1.5}, T{-1.5}, ov, un, qnan, T{1}, T{-90}};
        const std::vector<T> el = {T{0}, T{1e-4}, T{-1e-4}, T{0}, T{0}, T{0}, qnan, T{0}};
        for_each_simd_pair_chunk(eh, el, [&](const V& hv, const V& lv, const T* ha, const T* la, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::exp_df<T>(keisan::simd::DoubleFloat<T>{hv, lv}).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                if (std::isnan(ha[i]) || std::isnan(la[i])) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else {
                    EXPECT_FALSE(std::isnan(out[i]));
                }
            }
        });
        const std::vector<T> e2h = {T{0}, T{1.5}, T{-1.5}, ov2, un2, qnan, T{1}, T{-130}};
        for_each_simd_pair_chunk(e2h, el, [&](const V& hv, const V& lv, const T* ha, const T* la, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::exp2_df<T>(keisan::simd::DoubleFloat<T>{hv, lv}).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                if (std::isnan(ha[i]) || std::isnan(la[i])) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else {
                    EXPECT_FALSE(std::isnan(out[i]));
                }
            }
        });
    };
    check_df_helpers.template operator()<float>();
    check_df_helpers.template operator()<double>();

    // 3. Mixed cold+hot and all-small/all-large SIMD lanes for exp, exp2, log, log2, expm1, log1p, tanh.
    auto check_cold_mix = [&]<typename T>() {
        using V = keisan::simd::SimdVec<T>;
        using L = std::numeric_limits<T>;
        constexpr std::size_t W = V::width;
        const T qnan = L::quiet_NaN();
        const T inf = L::infinity();
        const T ov = std::is_same_v<T, float> ? T{100.0f} : T{720.0};
        const T un = std::is_same_v<T, float> ? T{-25.0f} : T{-45.0};
        const T big_pos = std::is_same_v<T, float> ? T{20.0f} : T{40.0};
        const T big_neg = std::is_same_v<T, float> ? T{-17.5f} : T{-37.5};
        const T tiny = std::is_same_v<T, float> ? T{1e-9f} : T{1e-17};

        // expm1: all-small, all-large, and mixed cold+hot
        const std::vector<T> em1_vals = {
            // all-small block
            T{0}, -T{0}, T{0.01}, T{-0.01}, T{0.1}, T{-0.1}, T{0.2}, T{-0.2},
            // all-large block
            T{1.0}, T{-1.0}, T{2.0}, T{-2.0}, T{10.0}, T{-10.0}, big_pos, big_neg,
            // mixed cold + hot + small + zero + nan + inf
            T{0.1}, T{1.0}, big_pos, ov, un, qnan, inf, -inf,
            -T{0}, T{0}, big_neg, T{-0.2}, T{5.0}, T{-5.0}, ov, un,
        };
        for_each_simd_chunk(em1_vals, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::expm1<T>(xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::expm1(xa[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else if (std::isinf(ref)) {
                    EXPECT_TRUE(std::isinf(out[i]) && std::signbit(out[i]) == std::signbit(ref));
                } else {
                    EXPECT_LE(ulp_distance(out[i], ref), 2u) << "expm1 x=" << xa[i];
                }
            }
        });

        // log1p: mixed cold + small + tiny + !small + -1 + <-1 + inf + nan
        const std::vector<T> l1p_vals = {
            T{0}, -T{0}, tiny, -tiny, T{0.1}, T{-0.1}, T{0.5}, T{2.0},
            T{100.0}, T{-0.9}, T{-1.0}, T{-1.5}, inf, -inf, qnan, T{0.25},
        };
        for_each_simd_chunk(l1p_vals, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::log1p<T>(xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::log1p(xa[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else if (std::isinf(ref)) {
                    EXPECT_TRUE(std::isinf(out[i]) && std::signbit(out[i]) == std::signbit(ref));
                } else {
                    EXPECT_LE(ulp_distance(out[i], ref), 2u) << "log1p x=" << xa[i];
                }
            }
        });

        // tanh: all-small, all-large, mixed
        const std::vector<T> th_vals = {
            T{0}, -T{0}, T{0.01}, T{-0.01}, T{0.25}, T{-0.25}, T{0.5}, T{-0.5},
            T{1.0}, T{-1.0}, T{2.5}, T{-2.5}, T{10.0}, T{-10.0}, T{30.0}, T{-30.0},
            T{0.1}, T{2.0}, T{-2.0}, T{50.0}, T{-50.0}, inf, -inf, qnan,
        };
        for_each_simd_chunk(th_vals, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T out[W];
            keisan::simd::tanh<T>(xv).storeu(out);
            for (std::size_t i = 0; i < valid; ++i) {
                const T ref = std::tanh(xa[i]);
                if (std::isnan(ref)) {
                    EXPECT_TRUE(std::isnan(out[i]));
                } else {
                    EXPECT_LE(ulp_distance(out[i], ref), 2u) << "tanh x=" << xa[i];
                }
            }
        });

        // exp/exp2/log/log2 mixed hot+cold vectors
        const T ov2 = std::is_same_v<T, float> ? T{130.0f} : T{1030.0};
        const T un2 = std::is_same_v<T, float> ? T{-155.0f} : T{-1080.0};
        const std::vector<T> el_vals = {
            T{0}, -T{0}, T{1.0}, T{-1.0}, ov, un, inf, qnan,
            L::denorm_min(), -L::denorm_min(), T{0.5}, T{2.0}, ov2, un2, -inf, -qnan,
        };
        for_each_simd_chunk(el_vals, [&](const V& xv, const T* xa, std::size_t valid) {
            alignas(64) T eo[W], e2o[W], lo[W], l2o[W];
            keisan::simd::exp<T>(xv).storeu(eo);
            keisan::simd::exp2<T>(xv).storeu(e2o);
            keisan::simd::log<T>(xv).storeu(lo);
            keisan::simd::log2<T>(xv).storeu(l2o);
            for (std::size_t i = 0; i < valid; ++i) {
                EXPECT_EQ(std::isnan(eo[i]), std::isnan(std::exp(xa[i])));
                EXPECT_EQ(std::isnan(e2o[i]), std::isnan(std::exp2(xa[i])));
                EXPECT_EQ(std::isnan(lo[i]), std::isnan(std::log(xa[i])));
                EXPECT_EQ(std::isnan(l2o[i]), std::isnan(std::log2(xa[i])));
            }
        });
    };
    check_cold_mix.template operator()<float>();
    check_cold_mix.template operator()<double>();
}
