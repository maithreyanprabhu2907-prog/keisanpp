#include "common.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using namespace keisan_diff;

template<typename T>
Eigen::Array<T, Eigen::Dynamic, 1> to_eigen_arr(const std::vector<T>& v) {
    return to_eigen_vec(std::span<const T>(v)).array();
}

template<typename T>
void expect_complex_vectors_near(
    std::span<const std::complex<T>> actual,
    const Eigen::Matrix<std::complex<T>, Eigen::Dynamic, 1>& expected,
    Tolerance tol, std::string_view label
) {
    ASSERT_EQ(actual.size(), static_cast<std::size_t>(expected.size())) << label << " size mismatch";
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const auto e = expected(static_cast<Eigen::Index>(i));
        const double abs_err = static_cast<double>(std::abs(actual[i] - e));
        const double scale = static_cast<double>(std::max(std::abs(actual[i]), std::abs(e)));
        EXPECT_TRUE(std::isfinite(actual[i].real()) && std::isfinite(actual[i].imag()))
            << label << " non-finite at idx=" << i;
        EXPECT_LE(abs_err, tol.abs + tol.rel * scale)
            << label << " mismatch at idx=" << i
            << " actual=" << actual[i] << " expected=" << e
            << " abs_err=" << abs_err;
    }
}

template<typename T>
std::vector<std::complex<T>> make_complex_vector(Rng& rng, std::size_t n, T lo = T{-1}, T hi = T{1}) {
    std::vector<std::complex<T>> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = std::complex<T>(rng.uniform<T>(lo, hi), rng.uniform<T>(lo, hi));
    }
    return out;
}

template<typename T>
Eigen::Matrix<std::complex<T>, Eigen::Dynamic, 1> to_eigen_complex(
    const std::vector<std::complex<T>>& v
) {
    Eigen::Matrix<std::complex<T>, Eigen::Dynamic, 1> out(static_cast<Eigen::Index>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        out(static_cast<Eigen::Index>(i)) = v[i];
    }
    return out;
}

template<typename T>
void run_arithmetic_and_expr_tests(std::size_t n) {
    using namespace keisan::ops;
    Rng rng(0x1000ULL + n + sizeof(T));
    const auto tol = Tolerance::for_type<T>();

    const auto x = rng.make_vector<T>(n, T{-5}, T{5});
    const auto y = rng.make_vector<T>(n, T{-5}, T{5});
    std::vector<T> z(n);
    for (std::size_t i = 0; i < n; ++i) {
        z[i] = rng.bernoulli(0.5) ? rng.uniform<T>(T{0.5}, T{3}) : rng.uniform<T>(T{-3}, T{-0.5});
    }

    const auto ex = to_eigen_arr(x);
    const auto ey = to_eigen_arr(y);
    const auto ez = to_eigen_arr(z);
    const T s1 = T{2.25};
    const T s2 = T{-1.5};

    // Binary vector-vector: +, -, *, /
    expect_vectors_near(std::vector<T>(x + y), (ex + ey).matrix(), tol, "x + y");
    expect_vectors_near((x - y).eval(), (ex - ey).matrix(), tol, "x - y");
    expect_vectors_near((x * y).eval(), (ex * ey).matrix(), tol, "x * y");
    expect_vectors_near((x / z).eval(), (ex / ez).matrix(), tol, "x / z");

    // Binary vector-scalar & scalar-vector
    expect_vectors_near((x + s1).eval(), (ex + s1).matrix(), tol, "x + s");
    expect_vectors_near((s1 + x).eval(), (s1 + ex).matrix(), tol, "s + x");
    expect_vectors_near((x - s1).eval(), (ex - s1).matrix(), tol, "x - s");
    expect_vectors_near((s1 - x).eval(), (s1 - ex).matrix(), tol, "s - x");
    expect_vectors_near((x * s2).eval(), (ex * s2).matrix(), tol, "x * s");
    expect_vectors_near((s2 * x).eval(), (s2 * ex).matrix(), tol, "s * x");
    expect_vectors_near((x / s2).eval(), (ex / s2).matrix(), tol, "x / s");
    expect_vectors_near((s1 / z).eval(), (s1 / ez).matrix(), tol, "s / z");

    // Unary +, -
    expect_vectors_near((-x).eval(), (-ex).matrix(), tol, "-x");
    expect_vectors_near((+x).eval(), ex.matrix(), tol, "+x");

    // Deep chained expression template
    auto expr = s1 * x + y * s2 - (x * y) / (keisan::abs(z) + T{1.0});
    Eigen::Array<T, Eigen::Dynamic, 1> expected_chain =
        s1 * ex + ey * s2 - (ex * ey) / (ez.abs() + T{1.0});
    std::vector<T> dst(n);
    dst <<= expr;
    expect_vectors_near(dst, expected_chain.matrix(), tol, "chained_expr <<=");

    // assign, assign_into, assign_stream, assign_parallel
    keisan::aligned_vector<T> aligned_dst(n);
    keisan::assign(aligned_dst, expr);
    expect_vectors_near(aligned_dst, expected_chain.matrix(), tol, "assign(aligned_vector)");

    keisan::WorkspaceArena arena(std::max<std::size_t>(4096, n * sizeof(T) * 4));
    std::vector<T> arena_dst(n);
    keisan::assign(arena_dst, expr, arena);
    expect_vectors_near(arena_dst, expected_chain.matrix(), tol, "assign(arena)");

    std::vector<T> span_dst(n);
    keisan::assign(std::span<T>(span_dst), expr);
    expect_vectors_near(span_dst, expected_chain.matrix(), tol, "assign(span)");

    std::vector<T> span_arena_dst(n);
    keisan::assign(std::span<T>(span_arena_dst), expr, arena);
    expect_vectors_near(span_arena_dst, expected_chain.matrix(), tol, "assign(span, arena)");

    std::vector<T> into_dst(n);
    keisan::assign_into(into_dst.data(), n, expr);
    expect_vectors_near(into_dst, expected_chain.matrix(), tol, "assign_into(ptr)");

    std::vector<T> scratch_buf(n);
    std::vector<T> into_scratch_dst(n);
    keisan::assign_into(into_scratch_dst.data(), n, expr, std::span<T>(scratch_buf));
    expect_vectors_near(into_scratch_dst, expected_chain.matrix(), tol, "assign_into(ptr, scratch)");

    std::vector<T> into_arena_dst(n);
    keisan::assign_into(into_arena_dst.data(), n, expr, arena);
    expect_vectors_near(into_arena_dst, expected_chain.matrix(), tol, "assign_into(ptr, arena)");

    std::vector<T> stream_dst(n);
    keisan::assign_stream(stream_dst, expr);
    expect_vectors_near(stream_dst, expected_chain.matrix(), tol, "assign_stream(vector)");

    std::vector<T> stream_span_dst(n);
    keisan::assign_stream(std::span<T>(stream_span_dst), expr);
    expect_vectors_near(stream_span_dst, expected_chain.matrix(), tol, "assign_stream(span)");

    std::vector<T> par_dst(n);
    keisan::assign_parallel(par_dst, expr);
    expect_vectors_near(par_dst, expected_chain.matrix(), tol, "assign_parallel(vector)");

    std::vector<T> par_span_dst(n);
    keisan::assign_parallel(std::span<T>(par_span_dst), expr);
    expect_vectors_near(par_span_dst, expected_chain.matrix(), tol, "assign_parallel(span)");

    // Rvalue std::vector in-place recycling (same-type)
    std::vector<T> rx = x;
    std::vector<T> r_res = std::move(rx) * s1 + y;
    expect_vectors_near(r_res, (ex * s1 + ey).matrix(), tol, "rvalue std::vector recycling");

    std::vector<T> rx2 = x;
    std::vector<T> r_neg = -std::move(rx2);
    expect_vectors_near(r_neg, (-ex).matrix(), tol, "rvalue unary -");
}

template<typename T>
void run_compound_and_views_tests(std::size_t n) {
    using namespace keisan::ops;
    Rng rng(0x2000ULL + n + sizeof(T));
    const auto tol = Tolerance::for_type<T>();

    const auto a0 = rng.make_vector<T>(n, T{-3}, T{3});
    const auto b = rng.make_vector<T>(n, T{-3}, T{3});
    std::vector<T> d(n);
    for (std::size_t i = 0; i < n; ++i) {
        d[i] = rng.bernoulli(0.5) ? rng.uniform<T>(T{0.5}, T{2.5}) : rng.uniform<T>(T{-2.5}, T{-0.5});
    }

    auto ea = to_eigen_arr(a0);
    const auto eb = to_eigen_arr(b);
    const auto ed = to_eigen_arr(d);
    const T s = T{1.75};

    // std::vector compound ops
    std::vector<T> v = a0;
    v += b;
    ea += eb;
    expect_vectors_near(v, ea.matrix(), tol, "v += b");
    v -= s;
    ea -= s;
    expect_vectors_near(v, ea.matrix(), tol, "v -= s");
    v *= (b + T{2});
    ea *= (eb + T{2});
    expect_vectors_near(v, ea.matrix(), tol, "v *= expr");
    v /= d;
    ea /= ed;
    expect_vectors_near(v, ea.matrix(), tol, "v /= d");
    v += s;
    ea += s;
    v *= s;
    ea *= s;
    v /= s;
    ea /= s;
    expect_vectors_near(v, ea.matrix(), tol, "v scalar compound ops");

    // std::span compound ops & <<=
    std::vector<T> sv = a0;
    std::span<T> sp(sv);
    sp <<= (b * s);
    Eigen::Array<T, Eigen::Dynamic, 1> esp = eb * s;
    expect_vectors_near(sv, esp.matrix(), tol, "span <<=");
    sp += b;
    esp += eb;
    sp -= d;
    esp -= ed;
    sp *= s;
    esp *= s;
    sp /= d;
    esp /= ed;
    expect_vectors_near(sv, esp.matrix(), tol, "span compound ops");

    // StridedSpan (stride = 3): <<= , assign, assign(arena), compound ops, and expression RHS
    if (n > 0) {
        constexpr std::size_t stride = 3;
        std::vector<T> strided_buf(n * stride, T{99});
        std::vector<T> strided_buf2(n * stride, T{0});
        keisan::StridedSpan<T> ss(strided_buf.data(), n, stride);
        keisan::StridedSpan<T> ss2(strided_buf2.data(), n, stride);

        ss <<= (b + T{1});
        ss *= T{2};
        ss += d;
        ss -= T{0.5};
        ss /= d;
        Eigen::Array<T, Eigen::Dynamic, 1> ess = ((eb + T{1}) * T{2} + ed - T{0.5}) / ed;
        for (std::size_t i = 0; i < n; ++i) {
            expect_scalars_near(ss[i], ess(static_cast<Eigen::Index>(i)), tol, "StridedSpan compound");
        }

        keisan::WorkspaceArena arena(std::max<std::size_t>(4096, n * sizeof(T) * 4));
        keisan::assign(ss2, ss * T{1.5} - b, arena);
        Eigen::Array<T, Eigen::Dynamic, 1> ess2 = ess * T{1.5} - eb;
        for (std::size_t i = 0; i < n; ++i) {
            expect_scalars_near(ss2[i], ess2(static_cast<Eigen::Index>(i)), tol, "StridedSpan expr + arena");
        }

        // StridedSpan subspan
        if (n >= 3) {
            auto sub = ss.subspan(1, n - 2);
            std::vector<T> sub_out = (sub + T{3}).eval();
            expect_vectors_near(
                sub_out,
                (ess.segment(1, static_cast<Eigen::Index>(n - 2)) + T{3}).matrix(),
                tol, "StridedSpan subspan expr"
            );
        }
    }
}

template<typename T>
void run_overlap_aliasing_tests(std::size_t n) {
    using namespace keisan::ops;
    if (n < 2) {
        return;
    }
    Rng rng(0x3000ULL + n + sizeof(T));
    const auto tol = Tolerance::for_type<T>();

    // Self-assignment with expression
    {
        auto v = rng.make_vector<T>(n, T{-2}, T{2});
        auto ev = to_eigen_arr(v);
        v <<= v * T{2} + T{1};
        ev = ev * T{2} + T{1};
        expect_vectors_near(v, ev.matrix(), tol, "self overlap <<=");
    }

    // Partial forward overlap via std::span & assign_into with explicit scratch/arena
    {
        auto v = rng.make_vector<T>(n, T{-2}, T{2});
        auto ev = to_eigen_arr(v);
        std::span<T> full(v);
        std::span<T> dst = full.subspan(1, n - 1);
        std::span<const T> src = full.subspan(0, n - 1);
        dst <<= src * T{1.5} - T{0.25};
        Eigen::Array<T, Eigen::Dynamic, 1> expected =
            ev.head(static_cast<Eigen::Index>(n - 1)) * T{1.5} - T{0.25};
        expect_vectors_near(std::span<const T>(dst), expected.matrix(), tol, "partial overlap dst[1..] <<= src[0..]");
    }

    {
        auto v = rng.make_vector<T>(n, T{-2}, T{2});
        auto ev = to_eigen_arr(v);
        std::vector<T> scratch(n);
        std::span<T> full(v);
        std::span<T> dst = full.subspan(1, n - 1);
        std::span<const T> src = full.subspan(0, n - 1);
        keisan::assign_into(dst.data(), dst.size(), src * T{1.25} + T{0.5}, std::span<T>(scratch));
        Eigen::Array<T, Eigen::Dynamic, 1> expected =
            ev.head(static_cast<Eigen::Index>(n - 1)) * T{1.25} + T{0.5};
        expect_vectors_near(std::span<const T>(dst), expected.matrix(), tol, "assign_into overlap with scratch");
    }

    {
        auto v = rng.make_vector<T>(n, T{-2}, T{2});
        auto ev = to_eigen_arr(v);
        keisan::WorkspaceArena arena(std::max<std::size_t>(4096, n * sizeof(T) * 2));
        std::span<T> full(v);
        std::span<T> dst = full.subspan(1, n - 1);
        std::span<const T> src = full.subspan(0, n - 1);
        keisan::assign_into(dst.data(), dst.size(), src * T{0.75} - T{1.0}, arena);
        Eigen::Array<T, Eigen::Dynamic, 1> expected =
            ev.head(static_cast<Eigen::Index>(n - 1)) * T{0.75} - T{1.0};
        expect_vectors_near(std::span<const T>(dst), expected.matrix(), tol, "assign_into overlap with arena");
    }

    // Partial backward overlap in compound assignment
    {
        auto v = rng.make_vector<T>(n, T{-2}, T{2});
        auto ev = to_eigen_arr(v);
        std::span<T> full(v);
        std::span<T> dst = full.subspan(0, n - 1);
        std::span<const T> src = full.subspan(1, n - 1);
        dst += src;
        Eigen::Array<T, Eigen::Dynamic, 1> expected =
            ev.head(static_cast<Eigen::Index>(n - 1)) + ev.tail(static_cast<Eigen::Index>(n - 1));
        expect_vectors_near(std::span<const T>(dst), expected.matrix(), tol, "partial overlap dst[0..] += src[1..]");
    }
}

template<typename T>
void run_math_and_limiters_tests(std::size_t n) {
    Rng rng(0x4000ULL + n + sizeof(T));
    const Tolerance math_tol = std::is_same_v<T, float> ? Tolerance{1e-5, 1e-5} : Tolerance{1e-12, 1e-12};
    const Tolerance exact_tol = Tolerance::for_type<T>();

    const auto x = rng.make_vector<T>(n, T{-2.0}, T{2.0});
    const auto pos = rng.make_vector<T>(n, T{0.1}, T{5.0});
    const auto small_x = rng.make_vector<T>(n, T{-0.5}, T{0.5});
    const auto y = rng.make_vector<T>(n, T{-2.0}, T{2.0});
    const auto z = rng.make_vector<T>(n, T{-2.0}, T{2.0});

    const auto ex = to_eigen_arr(x);
    const auto epos = to_eigen_arr(pos);
    const auto esmall = to_eigen_arr(small_x);
    const auto ey = to_eigen_arr(y);
    const auto ez = to_eigen_arr(z);

    expect_vectors_near(keisan::abs(x).eval(), ex.abs().matrix(), exact_tol, "abs");
    expect_vectors_near(keisan::sqrt(pos).eval(), epos.sqrt().matrix(), math_tol, "sqrt");
    expect_vectors_near(keisan::exp(x).eval(), ex.exp().matrix(), math_tol, "exp");
    expect_vectors_near(keisan::log(pos).eval(), epos.log().matrix(), math_tol, "log");
    expect_vectors_near(keisan::sin(x).eval(), ex.sin().matrix(), math_tol, "sin");
    expect_vectors_near(keisan::cos(x).eval(), ex.cos().matrix(), math_tol, "cos");
    expect_vectors_near(keisan::tan(small_x).eval(), esmall.tan().matrix(), math_tol, "tan");
    expect_vectors_near(keisan::tanh(x).eval(), ex.tanh().matrix(), math_tol, "tanh");

    expect_vectors_near(
        keisan::expm1(small_x).eval(),
        esmall.unaryExpr([](T v) { return std::expm1(v); }).matrix(),
        math_tol, "expm1"
    );
    expect_vectors_near(
        keisan::log1p(small_x).eval(),
        esmall.unaryExpr([](T v) { return std::log1p(v); }).matrix(),
        math_tol, "log1p"
    );

    expect_vectors_near(keisan::pow(pos, y).eval(), epos.pow(ey).matrix(), math_tol, "pow(vec, vec)");
    expect_vectors_near(keisan::pow(pos, T{2.5}).eval(), epos.pow(T{2.5}).matrix(), math_tol, "pow(vec, scalar)");
    expect_vectors_near(keisan::pow(T{2.0}, x).eval(), Eigen::pow(T{2.0}, ex).matrix(), math_tol, "pow(scalar, vec)");

    expect_vectors_near(
        keisan::atan2(y, pos).eval(),
        ey.binaryExpr(epos, [](T a, T b) { return std::atan2(a, b); }).matrix(),
        math_tol, "atan2"
    );
    expect_vectors_near(
        keisan::copysign(pos, y).eval(),
        epos.binaryExpr(ey, [](T a, T b) { return std::copysign(a, b); }).matrix(),
        exact_tol, "copysign"
    );

    expect_vectors_near(keisan::fma(x, y, z).eval(), (ex * ey + ez).matrix(), math_tol, "fma(v, v, v)");
    expect_vectors_near(keisan::fma(x, T{1.5}, z).eval(), (ex * T{1.5} + ez).matrix(), math_tol, "fma(v, s, v)");
    expect_vectors_near(keisan::fma(T{1.5}, y, T{-0.5}).eval(), (T{1.5} * ey + T{-0.5}).matrix(), math_tol, "fma(s, v, s)");

    expect_vectors_near(keisan::min(x, y).eval(), ex.min(ey).matrix(), exact_tol, "min(v, v)");
    expect_vectors_near(keisan::min(x, T{0.0}).eval(), ex.min(T{0.0}).matrix(), exact_tol, "min(v, s)");
    expect_vectors_near(keisan::max(x, y).eval(), ex.max(ey).matrix(), exact_tol, "max(v, v)");
    expect_vectors_near(keisan::max(T{0.0}, x).eval(), ex.max(T{0.0}).matrix(), exact_tol, "max(s, v)");

    expect_vectors_near(
        keisan::clamp(x, T{-0.75}, T{0.75}).eval(),
        ex.max(T{-0.75}).min(T{0.75}).matrix(),
        exact_tol, "clamp(v, s, s)"
    );

    std::vector<T> lo(n);
    std::vector<T> hi(n);
    for (std::size_t i = 0; i < n; ++i) {
        lo[i] = std::min(y[i], z[i]);
        hi[i] = std::max(y[i], z[i]);
    }
    const auto elo = to_eigen_arr(lo);
    const auto ehi = to_eigen_arr(hi);
    expect_vectors_near(
        keisan::clamp(x, lo, hi).eval(),
        ex.max(elo).min(ehi).matrix(),
        exact_tol, "clamp(v, v, v)"
    );
}

} // namespace

TEST(EigenKcoreTest, ArithmeticAndExprFloatDouble) {
    KEISAN_CONTRACT("core.expression.arithmetic.reference", "core.ops.compound_assignment");
    const std::array<std::size_t, 8> sizes = {0, 1, 3, 7, 16, 33, 127, 1025};
    for (std::size_t n : sizes) {
        run_arithmetic_and_expr_tests<float>(n);
        run_arithmetic_and_expr_tests<double>(n);
    }
    // Large size exceeding OpenMP parallel threshold (131072)
    run_arithmetic_and_expr_tests<double>(131073);
}

TEST(EigenKcoreTest, CompoundAndViewsFloatDouble) {
    KEISAN_CONTRACT("core.ops.compound_assignment", "kmem.strided_span.contract");
    const std::array<std::size_t, 7> sizes = {0, 1, 5, 8, 17, 65, 300};
    for (std::size_t n : sizes) {
        run_compound_and_views_tests<float>(n);
        run_compound_and_views_tests<double>(n);
    }

    // Static-extent std::array<double, 7> & assign_fixed_extent<7>
    using namespace keisan::ops;
    std::array<double, 7> arr = {1.0, -2.0, 3.5, -4.5, 5.0, -6.0, 7.25};
    Eigen::Array<double, 7, 1> earr;
    for (std::size_t i = 0; i < 7; ++i) {
        earr(static_cast<Eigen::Index>(i)) = arr[i];
    }
    arr += 2.5;
    earr += 2.5;
    arr *= 0.5;
    earr *= 0.5;
    expect_vectors_near(
        std::span<const double>(arr), earr.matrix(), Tolerance::for_type<double>(), "std::array<double, 7>"
    );

    keisan::WorkspaceArena arena(4096);
    std::array<double, 7> arr_dst{};
    keisan::assign(arr_dst, arr * 2.0 - 1.0, arena);
    expect_vectors_near(
        std::span<const double>(arr_dst), (earr * 2.0 - 1.0).matrix(),
        Tolerance::for_type<double>(), "assign(array, arena)"
    );

    std::array<double, 7> fixed_dst{};
    keisan::assign_fixed_extent<7>(fixed_dst.data(), 7, arr + 3.0);
    expect_vectors_near(
        std::span<const double>(fixed_dst), (earr + 3.0).matrix(),
        Tolerance::for_type<double>(), "assign_fixed_extent<7>"
    );
}

TEST(EigenKcoreTest, MixedContainersAndMixedTypes) {
    KEISAN_CONTRACT("core.expression.mixed_types");
    using namespace keisan::ops;
    constexpr std::size_t n = 23;
    Rng rng(0x7777ULL);
    const auto tol_f = Tolerance::for_type<float>();
    const auto tol_d = Tolerance::for_type<double>();

    const auto vf = rng.make_vector<float>(n, -2.0f, 2.0f);
    const auto vd = rng.make_vector<double>(n, -2.0, 2.0);
    const auto avd = rng.make_aligned_vector<double>(n, -2.0, 2.0);
    std::array<double, n> arrd{};
    for (std::size_t i = 0; i < n; ++i) {
        arrd[i] = static_cast<double>(i) * 0.25 - 2.0;
    }

    std::vector<double> strided_raw(n * 2, 0.0);
    keisan::StridedSpan<double> ssd(strided_raw.data(), n, 2);
    ssd <<= vd * 0.5;

    Eigen::ArrayXd evd = to_eigen_arr(vd);
    Eigen::ArrayXd eavd = to_eigen_vec(std::span<const double>(avd)).array();
    Eigen::ArrayXd earrd(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        earrd(static_cast<Eigen::Index>(i)) = arrd[i];
    }
    Eigen::ArrayXd essd = evd * 0.5;

    // Combine std::vector, aligned_vector, std::array, std::span, StridedSpan in one expression
    std::span<const double> sp_vd(vd);
    std::vector<double> mixed_res = (sp_vd + avd - arrd + ssd * 2.0).eval();
    Eigen::ArrayXd expected_mixed = evd + eavd - earrd + essd * 2.0;
    expect_vectors_near(mixed_res, expected_mixed.matrix(), tol_d, "mixed containers expression");

    // Mixed-type rvalue std::vector (float rvalue + double lvalue -> OwnedVecLeaf -> double)
    Eigen::ArrayXd evf_as_d = to_eigen_arr(vf).template cast<double>();
    {
        std::vector<float> rvf = vf;
        std::vector<double> res = (std::move(rvf) + vd).eval();
        expect_vectors_near(res, (evf_as_d + evd).matrix(), tol_f, "rvalue float + double");
    }
    {
        std::vector<float> rvf = vf;
        std::vector<double> res = (vd - std::move(rvf)).eval();
        expect_vectors_near(res, (evd - evf_as_d).matrix(), tol_f, "double - rvalue float");
    }
    {
        std::vector<float> rvf = vf;
        std::vector<double> res = (std::move(rvf) * vd).eval();
        expect_vectors_near(res, (evf_as_d * evd).matrix(), tol_f, "rvalue float * double");
    }
}

TEST(EigenKcoreTest, OverlapAliasing) {
    KEISAN_CONTRACT("core.expression.aliasing", "core.ops.compound_assignment");
    const std::array<std::size_t, 5> sizes = {2, 7, 33, 1024, 1500};
    for (std::size_t n : sizes) {
        run_overlap_aliasing_tests<float>(n);
        run_overlap_aliasing_tests<double>(n);
    }
}

template<typename T>
void run_noalias_fused_expr_tests(std::size_t n) {
    using namespace keisan::ops;
    Rng rng(0x7400ULL + n + sizeof(T));
    const auto tol = Tolerance::for_type<T>();

    const auto x = rng.make_vector<T>(n, T{-4}, T{4});
    const auto y = rng.make_vector<T>(n, T{-4}, T{4});
    std::vector<T> z(n);
    for (std::size_t i = 0; i < n; ++i) {
        z[i] = rng.bernoulli(0.5) ? rng.uniform<T>(T{0.75}, T{3}) : rng.uniform<T>(T{-3}, T{-0.75});
    }

    const auto ex = to_eigen_arr(x);
    const auto ey = to_eigen_arr(y);
    const auto ez = to_eigen_arr(z);
    const T s1 = T{1.75};
    const T s2 = T{-0.5};

    // Checked vs noalias fused 1D expression against Eigen 5.0
    auto expr = s1 * x + y * s2 - (x * y) / (keisan::abs(z) + T{1.0});
    Eigen::Array<T, Eigen::Dynamic, 1> expected =
        s1 * ex + ey * s2 - (ex * ey) / (ez.abs() + T{1.0});

    std::vector<T> checked_dst(n), noalias_dst;
    noalias_dst.reserve(n);
    checked_dst <<= expr;
    keisan::noalias(noalias_dst) <<= expr;
    expect_vectors_near(checked_dst, expected.matrix(), tol, "checked fused expr");
    expect_vectors_near(noalias_dst, expected.matrix(), tol, "noalias(vector) fused expr");

    // Compound ops on disjoint std::vector and std::span
    keisan::noalias(noalias_dst) += x * s1;
    keisan::noalias(noalias_dst) -= y * s2;
    keisan::noalias(noalias_dst) *= (keisan::abs(z) + T{0.5});
    keisan::noalias(noalias_dst) /= (keisan::abs(z) + T{0.5});
    Eigen::Array<T, Eigen::Dynamic, 1> expected_comp =
        ((expected + ex * s1 - ey * s2) * (ez.abs() + T{0.5})) / (ez.abs() + T{0.5});
    expect_vectors_near(noalias_dst, expected_comp.matrix(), tol, "noalias(vector) compound ops");

    std::vector<T> sp_buf(n, T{0});
    std::span<T> sp(sp_buf);
    keisan::noalias(sp) <<= expr;
    keisan::noalias(sp) += y;
    expect_vectors_near(std::span<const T>(sp), (expected + ey).matrix(), tol, "noalias(span) fused + compound");

    // StridedSpan with stride 2
    std::vector<T> ss_raw(n * 2, T{0});
    keisan::StridedSpan<T> ss(ss_raw.data(), n, 2);
    keisan::noalias(ss) <<= expr;
    keisan::noalias(ss) += x;
    Eigen::Array<T, Eigen::Dynamic, 1> expected_ss = expected + ex;
    for (std::size_t i = 0; i < n; ++i) {
        expect_scalars_near(ss[i], expected_ss(static_cast<Eigen::Index>(i)), tol, "noalias(StridedSpan)");
    }
}

TEST(EigenKcoreTest, NoAliasFusedExpressions) {
    KEISAN_CONTRACT("core.expression.aliasing", "core.ops.compound_assignment");
    const std::array<std::size_t, 6> sizes = {0, 1, 7, 33, 1024, 1500};
    for (std::size_t n : sizes) {
        run_noalias_fused_expr_tests<float>(n);
        run_noalias_fused_expr_tests<double>(n);
    }
}

TEST(EigenKcoreTest, MathAndLimiters) {
    KEISAN_CONTRACT("math.elementwise.reference", "math.limiters.clamp_min_max");
    const std::array<std::size_t, 6> sizes = {0, 1, 7, 16, 33, 257};
    for (std::size_t n : sizes) {
        run_math_and_limiters_tests<float>(n);
        run_math_and_limiters_tests<double>(n);
    }
}

TEST(EigenKcoreTest, ComplexArithmeticConjAbs) {
    KEISAN_CONTRACT("core.complex.arithmetic", "math.elementwise.abs_signbit");
    using namespace keisan::ops;
    const std::array<std::size_t, 5> sizes = {0, 1, 7, 16, 129};
    for (std::size_t n : sizes) {
        Rng rng(0x6100ULL + n);
        {
            const auto u = make_complex_vector<float>(rng, n, -2.0f, 2.0f);
            const auto v = make_complex_vector<float>(rng, n, -2.0f, 2.0f);
            const auto eu = to_eigen_complex(u);
            const auto ev = to_eigen_complex(v);
            const auto tol = Tolerance::for_type<float>();
            expect_complex_vectors_near<float>((u + v).eval(), eu + ev, tol, "complex<float> u + v");
            expect_complex_vectors_near<float>(
                (u * v).eval(), (eu.array() * ev.array()).matrix(), tol, "complex<float> u * v"
            );
            expect_complex_vectors_near<float>(
                keisan::conj(u).eval(), eu.conjugate(), tol, "complex<float> conj"
            );
            expect_vectors_near(keisan::abs(u).eval(), eu.cwiseAbs(), tol, "complex<float> abs");
        }
        {
            const auto u = make_complex_vector<double>(rng, n, -2.0, 2.0);
            const auto v = make_complex_vector<double>(rng, n, -2.0, 2.0);
            const auto eu = to_eigen_complex(u);
            const auto ev = to_eigen_complex(v);
            const auto tol = Tolerance::for_type<double>();
            expect_complex_vectors_near<double>((u + v).eval(), eu + ev, tol, "complex<double> u + v");
            expect_complex_vectors_near<double>(
                (u * v).eval(), (eu.array() * ev.array()).matrix(), tol, "complex<double> u * v"
            );
            expect_complex_vectors_near<double>(
                keisan::conj(u).eval(), eu.conjugate(), tol, "complex<double> conj"
            );
            expect_vectors_near(keisan::abs(u).eval(), eu.cwiseAbs(), tol, "complex<double> abs");
        }
    }
}

TEST(EigenKcoreTest, WorkspaceArenaAndAlignedAlloc) {
    KEISAN_CONTRACT("kmem.arena.checkpoint_scope", "kmem.aligned_allocator.alignment");
    keisan::WorkspaceArena arena(8192);
    EXPECT_EQ(arena.capacity(), 8192U);
    EXPECT_EQ(arena.allocated_bytes(), 0U);

    {
        auto s1 = arena.scope();
        auto sp1 = arena.allocate<double>(17);
        EXPECT_EQ(sp1.size(), 17U);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(sp1.data()) % 64, 0U);
        EXPECT_GE(arena.allocated_bytes(), 17 * sizeof(double));
        {
            auto s2 = arena.scope();
            auto sp2 = arena.allocate<float>(33);
            EXPECT_EQ(sp2.size(), 33U);
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(sp2.data()) % 64, 0U);
        }
        // Scope s2 restored offset
        EXPECT_EQ(arena.allocated_bytes(), 17 * sizeof(double));
    }
    EXPECT_EQ(arena.allocated_bytes(), 0U);

    keisan::aligned_vector<double> av(65, 1.5);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(av.data()) % 64, 0U);
}
