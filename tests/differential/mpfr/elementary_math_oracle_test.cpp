#include <keisan/keisan.hpp>

#include <gtest/gtest.h>
#include <mpfr.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr mpfr_prec_t kOraclePrec = 256;

struct MpfrVal {
    mpfr_t v{};
    MpfrVal() { mpfr_init2(v, kOraclePrec); }
    ~MpfrVal() { mpfr_clear(v); }
    MpfrVal(const MpfrVal&) = delete;
    MpfrVal& operator=(const MpfrVal&) = delete;
};

std::uint64_t ulp_distance(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<std::uint64_t>::max();
    if (a == b) return 0;
    if (std::isinf(a) || std::isinf(b)) return std::numeric_limits<std::uint64_t>::max();
    auto to_ord = [](float x) -> std::uint32_t {
        const auto u = std::bit_cast<std::uint32_t>(x);
        return (u & 0x80000000u) ? (0x80000000u - (u & 0x7FFFFFFFu)) : (u + 0x80000000u);
    };
    const std::uint32_t oa = to_ord(a);
    const std::uint32_t ob = to_ord(b);
    return oa >= ob ? (oa - ob) : (ob - oa);
}

std::uint64_t ulp_distance(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return 0;
    if (std::isnan(a) || std::isnan(b)) return std::numeric_limits<std::uint64_t>::max();
    if (a == b) return 0;
    if (std::isinf(a) || std::isinf(b)) return std::numeric_limits<std::uint64_t>::max();
    auto to_ord = [](double x) -> std::uint64_t {
        const auto u = std::bit_cast<std::uint64_t>(x);
        return (u & 0x8000000000000000ULL)
            ? (0x8000000000000000ULL - (u & 0x7FFFFFFFFFFFFFFFULL))
            : (u + 0x8000000000000000ULL);
    };
    const std::uint64_t oa = to_ord(a);
    const std::uint64_t ob = to_ord(b);
    return oa >= ob ? (oa - ob) : (ob - oa);
}

template<typename T, typename KeisanFn, typename MpfrFn>
void check_against_mpfr(
    const char* name,
    const std::vector<T>& xs,
    KeisanFn kfn,
    MpfrFn mfn,
    std::uint64_t max_ulp
) {
    std::vector<T> got(xs.size());
    keisan::assign(got, kfn(xs));

    MpfrVal mx, mr;
    std::uint64_t worst_ulp = 0;
    T worst_x{};
    for (std::size_t i = 0; i < xs.size(); ++i) {
        if constexpr (std::is_same_v<T, float>) {
            mpfr_set_flt(mx.v, xs[i], MPFR_RNDN);
            mfn(mr.v, mx.v, MPFR_RNDN);
            const float ref = mpfr_get_flt(mr.v, MPFR_RNDN);
            const std::uint64_t d = ulp_distance(got[i], ref);
            if (d > worst_ulp) {
                worst_ulp = d;
                worst_x = xs[i];
            }
            if (ref == 0.0f && !std::isnan(xs[i])) {
                EXPECT_EQ(std::signbit(got[i]), std::signbit(ref))
                    << name << " signed-zero mismatch at x=" << xs[i];
            }
        } else {
            mpfr_set_d(mx.v, xs[i], MPFR_RNDN);
            mfn(mr.v, mx.v, MPFR_RNDN);
            const double ref = mpfr_get_d(mr.v, MPFR_RNDN);
            const std::uint64_t d = ulp_distance(got[i], ref);
            if (d > worst_ulp) {
                worst_ulp = d;
                worst_x = xs[i];
            }
            if (ref == 0.0 && !std::isnan(xs[i])) {
                EXPECT_EQ(std::signbit(got[i]), std::signbit(ref))
                    << name << " signed-zero mismatch at x=" << xs[i];
            }
        }
    }
    EXPECT_LE(worst_ulp, max_ulp) << name << " worst_x=" << worst_x << " worst_ulp=" << worst_ulp;
}

template<typename T>
std::vector<T> sample_range(std::uint64_t seed, std::size_t count, T lo, T hi) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(static_cast<double>(lo), static_cast<double>(hi));
    std::vector<T> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(static_cast<T>(dist(rng)));
    }
    return out;
}

} // namespace

TEST(ElementaryMpfrOracleTest, ExpLogFloatAndDouble) {
    auto f_exp = sample_range<float>(1, 4096, -104.0f, 88.5f);
    f_exp.insert(f_exp.end(), {0.0f, -0.0f, -103.5f, -103.972f, 88.72f, 89.0f,
                               std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()});
    check_against_mpfr("exp_f32", f_exp, [](const auto& v) { return keisan::exp(v); }, mpfr_exp, 1);

    auto d_exp = sample_range<double>(2, 4096, -745.0, 709.5);
    d_exp.insert(d_exp.end(), {0.0, -0.0, -744.5, -745.1332, 709.78, 710.0,
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()});
    check_against_mpfr("exp_f64", d_exp, [](const auto& v) { return keisan::exp(v); }, mpfr_exp, 1);

    auto f_log = sample_range<float>(3, 4096, 1e-35f, 1e35f);
    f_log.insert(f_log.end(), {0.0f, -0.0f, -1.0f, 1.0f,
                               std::numeric_limits<float>::denorm_min(),
                               std::numeric_limits<float>::min(),
                               std::numeric_limits<float>::max(),
                               std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()});
    check_against_mpfr("log_f32", f_log, [](const auto& v) { return keisan::log(v); }, mpfr_log, 1);

    auto d_log = sample_range<double>(4, 4096, 1e-300, 1e300);
    d_log.insert(d_log.end(), {0.0, -0.0, -1.0, 1.0,
                               std::numeric_limits<double>::denorm_min(),
                               std::numeric_limits<double>::min(),
                               std::numeric_limits<double>::max(),
                               std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()});
    check_against_mpfr("log_f64", d_log, [](const auto& v) { return keisan::log(v); }, mpfr_log, 1);
}

TEST(ElementaryMpfrOracleTest, SinCosFloatAndDoubleFullRange) {
    auto f_trig = sample_range<float>(5, 4096, -39000.0f, 39000.0f);
    f_trig.insert(f_trig.end(), {0.0f, -0.0f, 1e6f, -1e6f, 1e12f, 1e20f, 1e38f,
                                 std::numeric_limits<float>::denorm_min(),
                                 std::numeric_limits<float>::infinity(),
                                 -std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::quiet_NaN()});
    check_against_mpfr("sin_f32", f_trig, [](const auto& v) { return keisan::sin(v); }, mpfr_sin, 1);
    check_against_mpfr("cos_f32", f_trig, [](const auto& v) { return keisan::cos(v); }, mpfr_cos, 1);

    auto d_trig = sample_range<double>(6, 4096, -39000.0, 39000.0);
    d_trig.insert(d_trig.end(), {0.0, -0.0, 1e6, -1e6, 1e12, 1e20, 1e300,
                                 std::numeric_limits<double>::denorm_min(),
                                 std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()});
    check_against_mpfr("sin_f64", d_trig, [](const auto& v) { return keisan::sin(v); }, mpfr_sin, 1);
    check_against_mpfr("cos_f64", d_trig, [](const auto& v) { return keisan::cos(v); }, mpfr_cos, 1);
}

TEST(ElementaryMpfrOracleTest, TanhExpm1Log1pFloatAndDouble) {
    auto f_xs = sample_range<float>(7, 4096, -20.0f, 20.0f);
    for (float e : {1e-1f, 1e-3f, 1e-6f, 1e-10f, 1e-20f}) {
        f_xs.push_back(e);
        f_xs.push_back(-e);
    }
    f_xs.insert(f_xs.end(), {0.0f, -0.0f, -1.0f, -2.0f,
                             std::numeric_limits<float>::denorm_min(),
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()});
    check_against_mpfr("tanh_f32", f_xs, [](const auto& v) { return keisan::tanh(v); }, mpfr_tanh, 1);
    check_against_mpfr("expm1_f32", f_xs, [](const auto& v) { return keisan::expm1(v); }, mpfr_expm1, 1);
    check_against_mpfr("log1p_f32", f_xs, [](const auto& v) { return keisan::log1p(v); }, mpfr_log1p, 1);

    auto d_xs = sample_range<double>(8, 4096, -40.0, 40.0);
    for (double e : {1e-1, 1e-4, 1e-8, 1e-12, 1e-15, 1e-16, 1e-30}) {
        d_xs.push_back(e);
        d_xs.push_back(-e);
    }
    d_xs.insert(d_xs.end(), {0.0, -0.0, -1.0, -2.0,
                             std::numeric_limits<double>::denorm_min(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()});
    check_against_mpfr("tanh_f64", d_xs, [](const auto& v) { return keisan::tanh(v); }, mpfr_tanh, 1);
    check_against_mpfr("expm1_f64", d_xs, [](const auto& v) { return keisan::expm1(v); }, mpfr_expm1, 1);
    check_against_mpfr("log1p_f64", d_xs, [](const auto& v) { return keisan::log1p(v); }, mpfr_log1p, 1);
}

TEST(ElementaryMpfrOracleTest, Exp2Log2SincosFloatAndDouble) {
    auto f_exp2 = sample_range<float>(9, 4096, -149.0f, 127.5f);
    f_exp2.insert(f_exp2.end(), {0.0f, -0.0f, -149.0f, -126.0f, 127.0f, 128.0f,
                                 std::numeric_limits<float>::infinity(),
                                 -std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::quiet_NaN()});
    check_against_mpfr("exp2_f32", f_exp2, [](const auto& v) { return keisan::exp2(v); }, mpfr_exp2, 1);

    auto d_exp2 = sample_range<double>(10, 4096, -1074.0, 1023.5);
    d_exp2.insert(d_exp2.end(), {0.0, -0.0, -1074.0, -1022.0, 1023.0, 1024.0,
                                 std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()});
    check_against_mpfr("exp2_f64", d_exp2, [](const auto& v) { return keisan::exp2(v); }, mpfr_exp2, 1);

    auto f_log2 = sample_range<float>(11, 4096, 1e-35f, 1e35f);
    f_log2.insert(f_log2.end(), {0.0f, -0.0f, -1.0f, 1.0f,
                                 std::numeric_limits<float>::denorm_min(),
                                 std::numeric_limits<float>::min(),
                                 std::numeric_limits<float>::max(),
                                 std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::quiet_NaN()});
    check_against_mpfr("log2_f32", f_log2, [](const auto& v) { return keisan::log2(v); }, mpfr_log2, 1);

    auto d_log2 = sample_range<double>(12, 4096, 1e-300, 1e300);
    d_log2.insert(d_log2.end(), {0.0, -0.0, -1.0, 1.0,
                                 std::numeric_limits<double>::denorm_min(),
                                 std::numeric_limits<double>::min(),
                                 std::numeric_limits<double>::max(),
                                 std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()});
    check_against_mpfr("log2_f64", d_log2, [](const auto& v) { return keisan::log2(v); }, mpfr_log2, 1);

    auto check_sincos_mpfr = [](const char* name, const auto& xs) {
        using T = typename std::decay_t<decltype(xs)>::value_type;
        std::vector<T> gs(xs.size()), gc(xs.size());
        keisan::sincos(xs, gs, gc);
        MpfrVal mx, ms, mc;
        std::uint64_t worst_s = 0, worst_c = 0;
        for (std::size_t i = 0; i < xs.size(); ++i) {
            T rs{}, rc{};
            if constexpr (std::is_same_v<T, float>) {
                mpfr_set_flt(mx.v, xs[i], MPFR_RNDN);
                mpfr_sin_cos(ms.v, mc.v, mx.v, MPFR_RNDN);
                rs = mpfr_get_flt(ms.v, MPFR_RNDN);
                rc = mpfr_get_flt(mc.v, MPFR_RNDN);
            } else {
                mpfr_set_d(mx.v, xs[i], MPFR_RNDN);
                mpfr_sin_cos(ms.v, mc.v, mx.v, MPFR_RNDN);
                rs = mpfr_get_d(ms.v, MPFR_RNDN);
                rc = mpfr_get_d(mc.v, MPFR_RNDN);
            }
            worst_s = std::max(worst_s, ulp_distance(gs[i], rs));
            worst_c = std::max(worst_c, ulp_distance(gc[i], rc));
            if (rs == T{0} && !std::isnan(xs[i])) {
                EXPECT_EQ(std::signbit(gs[i]), std::signbit(rs))
                    << name << " sin signed-zero mismatch at x=" << xs[i];
            }
        }
        EXPECT_LE(worst_s, 1u) << name << " sin worst_ulp=" << worst_s;
        EXPECT_LE(worst_c, 1u) << name << " cos worst_ulp=" << worst_c;
    };

    auto f_sc = sample_range<float>(13, 4096, -39000.0f, 39000.0f);
    f_sc.insert(f_sc.end(), {0.0f, -0.0f, 1e6f, -1e6f, 1e12f, 1e20f, 1e38f,
                             std::numeric_limits<float>::denorm_min(),
                             std::numeric_limits<float>::infinity(),
                             -std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN()});
    check_sincos_mpfr("sincos_f32", f_sc);

    auto d_sc = sample_range<double>(14, 4096, -39000.0, 39000.0);
    d_sc.insert(d_sc.end(), {0.0, -0.0, 1e6, -1e6, 1e12, 1e20, 1e300,
                             std::numeric_limits<double>::denorm_min(),
                             std::numeric_limits<double>::infinity(),
                             -std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::quiet_NaN()});
    check_sincos_mpfr("sincos_f64", d_sc);
}

TEST(ElementaryMpfrOracleTest, AlgebraicIdentities) {
    // float32 algebraic identities
    {
        const auto x = sample_range<float>(101, 2048, -10.0f, 10.0f);
        std::vector<float> nx(x.size()), ex(x.size()), enx(x.size()), sx(x.size()), cx(x.size()), scs(x.size()), scc(x.size());
        std::vector<float> s_nx(x.size()), c_nx(x.size()), th(x.size()), thn(x.size()), em(x.size()), lem(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) nx[i] = -x[i];
        keisan::assign(ex, keisan::exp(x));
        keisan::assign(enx, keisan::exp(nx));
        keisan::assign(sx, keisan::sin(x));
        keisan::assign(cx, keisan::cos(x));
        keisan::sincos(x, scs, scc);
        keisan::assign(s_nx, keisan::sin(nx));
        keisan::assign(c_nx, keisan::cos(nx));
        keisan::assign(th, keisan::tanh(x));
        keisan::assign(thn, keisan::tanh(nx));
        keisan::assign(em, keisan::expm1(x));
        keisan::assign(lem, keisan::log1p(em));
        for (std::size_t i = 0; i < x.size(); ++i) {
            EXPECT_NEAR(ex[i] * enx[i], 1.0f, 1e-5f);
            EXPECT_NEAR(sx[i] * sx[i] + cx[i] * cx[i], 1.0f, 1e-5f);
            EXPECT_EQ(scs[i], sx[i]);
            EXPECT_EQ(scc[i], cx[i]);
            EXPECT_EQ(s_nx[i], -sx[i]);
            EXPECT_EQ(c_nx[i], cx[i]);
            EXPECT_EQ(thn[i], -th[i]);
            // Condition number of log1p(expm1(x)) is ~exp(-x) for negative x due to float rounding of expm1(x).
            const float cond_tol = 2e-5f * (1.0f + std::abs(x[i])) + (x[i] < 0.0f ? 2e-7f * std::exp(-x[i]) : 0.0f);
            EXPECT_NEAR(lem[i], x[i], cond_tol);
        }

        const auto p = sample_range<float>(102, 2048, 0.001f, 1000.0f);
        std::vector<float> l2(p.size()), e2l2(p.size()), lg(p.size()), elg(p.size());
        keisan::assign(l2, keisan::log2(p));
        keisan::assign(e2l2, keisan::exp2(l2));
        keisan::assign(lg, keisan::log(p));
        keisan::assign(elg, keisan::exp(lg));
        for (std::size_t i = 0; i < p.size(); ++i) {
            EXPECT_NEAR(e2l2[i], p[i], 2e-5f * p[i]);
            EXPECT_NEAR(elg[i], p[i], 2e-5f * p[i]);
            EXPECT_NEAR(l2[i], lg[i] * 1.4426950408889634f, 2e-5f * (1.0f + std::abs(l2[i])));
        }
    }
    // double algebraic identities
    {
        const auto x = sample_range<double>(103, 2048, -10.0, 10.0);
        std::vector<double> nx(x.size()), ex(x.size()), enx(x.size()), sx(x.size()), cx(x.size()), scs(x.size()), scc(x.size());
        std::vector<double> s_nx(x.size()), c_nx(x.size()), th(x.size()), thn(x.size()), em(x.size()), lem(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) nx[i] = -x[i];
        keisan::assign(ex, keisan::exp(x));
        keisan::assign(enx, keisan::exp(nx));
        keisan::assign(sx, keisan::sin(x));
        keisan::assign(cx, keisan::cos(x));
        keisan::sincos(x, scs, scc);
        keisan::assign(s_nx, keisan::sin(nx));
        keisan::assign(c_nx, keisan::cos(nx));
        keisan::assign(th, keisan::tanh(x));
        keisan::assign(thn, keisan::tanh(nx));
        keisan::assign(em, keisan::expm1(x));
        keisan::assign(lem, keisan::log1p(em));
        for (std::size_t i = 0; i < x.size(); ++i) {
            EXPECT_NEAR(ex[i] * enx[i], 1.0, 1e-13);
            EXPECT_NEAR(sx[i] * sx[i] + cx[i] * cx[i], 1.0, 1e-14);
            EXPECT_EQ(scs[i], sx[i]);
            EXPECT_EQ(scc[i], cx[i]);
            EXPECT_EQ(s_nx[i], -sx[i]);
            EXPECT_EQ(c_nx[i], cx[i]);
            EXPECT_EQ(thn[i], -th[i]);
            EXPECT_NEAR(lem[i], x[i], 1e-12 * (1.0 + std::abs(x[i])));
        }
    }
    // tanh monotonicity on [-10, 10]
    {
        std::vector<float> grid;
        for (int i = -1000; i <= 1000; ++i) grid.push_back(static_cast<float>(i) * 0.01f);
        std::vector<float> out(grid.size());
        keisan::assign(out, keisan::tanh(grid));
        for (std::size_t i = 1; i < out.size(); ++i) {
            EXPECT_GE(out[i], out[i - 1]);
        }
    }
}

TEST(ElementaryMpfrOracleTest, SeamSweepsFloat32) {
    auto dense_window = [](std::vector<float>& dst, float lo, float hi, std::size_t steps) {
        const float dx = (hi - lo) / static_cast<float>(steps);
        for (std::size_t i = 0; i <= steps; ++i) {
            dst.push_back(lo + dx * static_cast<float>(i));
        }
    };
    auto ulp_window = [](std::vector<float>& dst, float c, int r) {
        dst.push_back(c);
        float hi = c, lo = c;
        for (int i = 0; i < r; ++i) {
            hi = std::nextafter(hi, std::numeric_limits<float>::infinity());
            lo = std::nextafter(lo, -std::numeric_limits<float>::infinity());
            dst.push_back(hi);
            dst.push_back(lo);
        }
    };

    // expm1 seams: k=-1/0/1, k=24/25, k=-25/-26, cold handoff at 87.3f
    std::vector<float> em_xs;
    dense_window(em_xs, -1.2f, 1.2f, 4096);
    dense_window(em_xs, 16.0f, 18.0f, 2048);
    dense_window(em_xs, -18.5f, -17.0f, 1024);
    dense_window(em_xs, 87.0f, 88.8f, 1024);
    for (float c : {-18.0f, -0.34657359f, -0.0f, 0.0f, 0.34657359f, 17.3286795f, 87.3f, 88.722839f}) {
        ulp_window(em_xs, c, 16);
    }
    check_against_mpfr("expm1_seam_f32", em_xs, [](const auto& v) { return keisan::expm1(v); }, mpfr_expm1, 1);

    // log1p seams: x->-1+, tiny x around 0, ±0.3, subnormals
    std::vector<float> l1p_xs;
    dense_window(l1p_xs, -0.9999f, -0.9f, 2048);
    dense_window(l1p_xs, -1e-3f, 1e-3f, 4096);
    dense_window(l1p_xs, -0.31f, -0.29f, 1024);
    dense_window(l1p_xs, 0.29f, 0.31f, 1024);
    for (float c : {-1.0f, -0.3f, -1e-7f, -0.0f, 0.0f, 1e-7f, 0.3f, std::numeric_limits<float>::denorm_min()}) {
        ulp_window(l1p_xs, c, 16);
    }
    check_against_mpfr("log1p_seam_f32", l1p_xs, [](const auto& v) { return keisan::log1p(v); }, mpfr_log1p, 1);

    // exp2 seams: [-0.5, 0.5], subnormal/overflow boundary
    std::vector<float> e2_xs;
    dense_window(e2_xs, -0.5f, 0.5f, 4096);
    dense_window(e2_xs, -127.5f, -125.5f, 1024);
    dense_window(e2_xs, 125.5f, 127.5f, 1024);
    for (float c : {-149.0f, -126.0f, -0.5f, -0.0f, 0.0f, 0.5f, 126.0f, 127.0f}) {
        ulp_window(e2_xs, c, 16);
    }
    check_against_mpfr("exp2_seam_f32", e2_xs, [](const auto& v) { return keisan::exp2(v); }, mpfr_exp2, 1);

    // tanh seams: ±0.625, ±10.0, NaN payloads, ±0, ±Inf
    std::vector<float> th_xs;
    dense_window(th_xs, -0.65f, 0.65f, 2048);
    dense_window(th_xs, 9.5f, 10.5f, 1024);
    dense_window(th_xs, -10.5f, -9.5f, 1024);
    for (float c : {-10.0f, -0.625f, -0.0f, 0.0f, 0.625f, 10.0f}) {
        ulp_window(th_xs, c, 16);
    }
    th_xs.insert(th_xs.end(), {std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()});
    check_against_mpfr("tanh_seam_f32", th_xs, [](const auto& v) { return keisan::tanh(v); }, mpfr_tanh, 1);
}
