#include <keisan/keisan.hpp>

#include <gtest/gtest.h>
#include <mpfr.h>

#include <bit>
#include <cfenv>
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
void check_unary_mpfr(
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
    T worst_got{};
    T worst_ref{};
    for (std::size_t i = 0; i < xs.size(); ++i) {
        if constexpr (std::is_same_v<T, float>) {
            mpfr_set_flt(mx.v, xs[i], MPFR_RNDN);
            mfn(mr.v, mx.v, MPFR_RNDN);
            const float ref = mpfr_get_flt(mr.v, MPFR_RNDN);
            const std::uint64_t d = ulp_distance(got[i], ref);
            if (d > worst_ulp) {
                worst_ulp = d;
                worst_x = xs[i];
                worst_got = got[i];
                worst_ref = ref;
            }
            if (ref == 0.0f && !std::isnan(xs[i]) && !std::isnan(ref)) {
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
                worst_got = got[i];
                worst_ref = ref;
            }
            if (ref == 0.0 && !std::isnan(xs[i]) && !std::isnan(ref)) {
                EXPECT_EQ(std::signbit(got[i]), std::signbit(ref))
                    << name << " signed-zero mismatch at x=" << xs[i];
            }
        }
    }
    EXPECT_LE(worst_ulp, max_ulp)
        << name << " worst_x=" << worst_x << " got=" << worst_got << " ref=" << worst_ref << " worst_ulp=" << worst_ulp;
}

template<typename T, typename KeisanFn, typename MpfrFn>
void check_binary_mpfr(
    const char* name,
    const std::vector<T>& xs,
    const std::vector<T>& ys,
    KeisanFn kfn,
    MpfrFn mfn,
    std::uint64_t max_ulp
) {
    ASSERT_EQ(xs.size(), ys.size());
    std::vector<T> got(xs.size());
    keisan::assign(got, kfn(xs, ys));

    MpfrVal mx, my, mr;
    std::uint64_t worst_ulp = 0;
    T worst_x{}, worst_y{}, worst_got{}, worst_ref{};
    for (std::size_t i = 0; i < xs.size(); ++i) {
        if constexpr (std::is_same_v<T, float>) {
            mpfr_set_flt(mx.v, xs[i], MPFR_RNDN);
            mpfr_set_flt(my.v, ys[i], MPFR_RNDN);
            mfn(mr.v, mx.v, my.v, MPFR_RNDN);
            const float ref = mpfr_get_flt(mr.v, MPFR_RNDN);
            const std::uint64_t d = ulp_distance(got[i], ref);
            if (d > worst_ulp) {
                worst_ulp = d; worst_x = xs[i]; worst_y = ys[i]; worst_got = got[i]; worst_ref = ref;
            }
        } else {
            mpfr_set_d(mx.v, xs[i], MPFR_RNDN);
            mpfr_set_d(my.v, ys[i], MPFR_RNDN);
            mfn(mr.v, mx.v, my.v, MPFR_RNDN);
            const double ref = mpfr_get_d(mr.v, MPFR_RNDN);
            const std::uint64_t d = ulp_distance(got[i], ref);
            if (d > worst_ulp) {
                worst_ulp = d; worst_x = xs[i]; worst_y = ys[i]; worst_got = got[i]; worst_ref = ref;
            }
        }
    }
    EXPECT_LE(worst_ulp, max_ulp)
        << name << " worst=(" << worst_x << ", " << worst_y << ") got=" << worst_got
        << " ref=" << worst_ref << " worst_ulp=" << worst_ulp;
}

template<typename T>
std::vector<T> sample_range(std::uint64_t seed, std::size_t count, double lo, double hi) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(lo, hi);
    std::vector<T> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        out.push_back(static_cast<T>(dist(rng)));
    }
    return out;
}

void mpfr_lgamma_nosign(mpfr_t rop, const mpfr_t op, mpfr_rnd_t rnd) {
    int signp = 0;
    mpfr_lgamma(rop, &signp, op, rnd);
}

} // namespace

TEST(SpecialMpfrOracleTest, TanAsinAcosAtanFloatAndDouble) {
    auto f_tan = sample_range<float>(201, 4096, -39000.0, 39000.0);
    f_tan.insert(f_tan.end(), {0.0f, -0.0f, 380.0f, 381.0f, 1e6f, 1e12f, 1e20f,
                               std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()});
    check_unary_mpfr("tan_f32", f_tan, [](const auto& v) { return keisan::tan(v); }, mpfr_tan, 1);

    auto d_tan = sample_range<double>(202, 4096, -39000.0, 39000.0);
    d_tan.insert(d_tan.end(), {0.0, -0.0, 6400.0, 6401.0, 1e6, 1e12, 1e20, 1e300,
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()});
    check_unary_mpfr("tan_f64", d_tan, [](const auto& v) { return keisan::tan(v); }, mpfr_tan, 1);

    auto f_unit = sample_range<float>(203, 4096, -1.0, 1.0);
    f_unit.insert(f_unit.end(), {0.0f, -0.0f, 0.5f, -0.5f, 1.0f, -1.0f, 1.01f, -1.01f,
                                 std::numeric_limits<float>::denorm_min(),
                                 std::numeric_limits<float>::quiet_NaN()});
    check_unary_mpfr("asin_f32", f_unit, [](const auto& v) { return keisan::asin(v); }, mpfr_asin, 1);
    check_unary_mpfr("acos_f32", f_unit, [](const auto& v) { return keisan::acos(v); }, mpfr_acos, 1);

    auto d_unit = sample_range<double>(204, 4096, -1.0, 1.0);
    d_unit.insert(d_unit.end(), {0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 1.01, -1.01,
                                 std::numeric_limits<double>::denorm_min(),
                                 std::numeric_limits<double>::quiet_NaN()});
    check_unary_mpfr("asin_f64", d_unit, [](const auto& v) { return keisan::asin(v); }, mpfr_asin, 1);
    check_unary_mpfr("acos_f64", d_unit, [](const auto& v) { return keisan::acos(v); }, mpfr_acos, 1);

    auto f_atan = sample_range<float>(205, 4096, -1000.0, 1000.0);
    f_atan.insert(f_atan.end(), {0.0f, -0.0f, 0.41421356f, 2.41421356f,
                                 std::numeric_limits<float>::max(), -std::numeric_limits<float>::max(),
                                 std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::quiet_NaN()});
    check_unary_mpfr("atan_f32", f_atan, [](const auto& v) { return keisan::atan(v); }, mpfr_atan, 1);

    auto d_atan = sample_range<double>(206, 4096, -1000.0, 1000.0);
    d_atan.insert(d_atan.end(), {0.0, -0.0, 0.41421356237309505, 2.41421356237309505,
                                 std::numeric_limits<double>::max(), -std::numeric_limits<double>::max(),
                                 std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()});
    check_unary_mpfr("atan_f64", d_atan, [](const auto& v) { return keisan::atan(v); }, mpfr_atan, 1);
}

TEST(SpecialMpfrOracleTest, Atan2PowSinhCoshFloatAndDouble) {
    auto f_y = sample_range<float>(211, 4096, -100.0, 100.0);
    auto f_x = sample_range<float>(212, 4096, -100.0, 100.0);
    check_binary_mpfr("atan2_f32", f_y, f_x,
                      [](const auto& y, const auto& x) { return keisan::atan2(y, x); }, mpfr_atan2, 1);

    auto d_y = sample_range<double>(213, 4096, -100.0, 100.0);
    auto d_x = sample_range<double>(214, 4096, -100.0, 100.0);
    check_binary_mpfr("atan2_f64", d_y, d_x,
                      [](const auto& y, const auto& x) { return keisan::atan2(y, x); }, mpfr_atan2, 1);

    auto f_b = sample_range<float>(215, 4096, 0.01, 50.0);
    auto f_e = sample_range<float>(216, 4096, -10.0, 10.0);
    check_binary_mpfr("pow_f32", f_b, f_e,
                      [](const auto& b, const auto& e) { return keisan::pow(b, e); }, mpfr_pow, 1);

    auto d_b = sample_range<double>(217, 4096, 0.01, 50.0);
    auto d_e = sample_range<double>(218, 4096, -10.0, 10.0);
    check_binary_mpfr("pow_f64", d_b, d_e,
                      [](const auto& b, const auto& e) { return keisan::pow(b, e); }, mpfr_pow, 1);

    auto f_hyp = sample_range<float>(219, 4096, -89.4, 89.4);
    f_hyp.insert(f_hyp.end(), {0.0f, -0.0f, 88.7f, 89.0f, 89.415f, -89.415f, 90.0f,
                               std::numeric_limits<float>::denorm_min(),
                               std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()});
    check_unary_mpfr("sinh_f32", f_hyp, [](const auto& v) { return keisan::sinh(v); }, mpfr_sinh, 1);
    check_unary_mpfr("cosh_f32", f_hyp, [](const auto& v) { return keisan::cosh(v); }, mpfr_cosh, 1);

    auto d_hyp = sample_range<double>(220, 4096, -710.4, 710.4);
    d_hyp.insert(d_hyp.end(), {0.0, -0.0, 709.78, 710.0, 710.475, -710.475, 711.0,
                               std::numeric_limits<double>::denorm_min(),
                               std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()});
    check_unary_mpfr("sinh_f64", d_hyp, [](const auto& v) { return keisan::sinh(v); }, mpfr_sinh, 1);
    check_unary_mpfr("cosh_f64", d_hyp, [](const auto& v) { return keisan::cosh(v); }, mpfr_cosh, 1);
}

TEST(SpecialMpfrOracleTest, ErfErfcLgammaTgammaFloatAndDouble) {
    auto f_erf = sample_range<float>(221, 4096, -4.0, 10.2);
    f_erf.insert(f_erf.end(), {0.0f, -0.0f, 9.38f, 9.8f, 10.05f, 10.2f,
                               std::numeric_limits<float>::denorm_min(),
                               std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()});
    check_unary_mpfr("erf_f32", f_erf, [](const auto& v) { return keisan::erf(v); }, mpfr_erf, 1);
    check_unary_mpfr("erfc_f32", f_erf, [](const auto& v) { return keisan::erfc(v); }, mpfr_erfc, 2);

    auto d_erf = sample_range<double>(222, 4096, -6.0, 27.4);
    d_erf.insert(d_erf.end(), {0.0, -0.0, 26.5, 27.0, 27.25, 27.4,
                               std::numeric_limits<double>::denorm_min(),
                               std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()});
    check_unary_mpfr("erf_f64", d_erf, [](const auto& v) { return keisan::erf(v); }, mpfr_erf, 1);
    check_unary_mpfr("erfc_f64", d_erf, [](const auto& v) { return keisan::erfc(v); }, mpfr_erfc, 2);

    auto f_gam = sample_range<float>(223, 4096, 0.05, 35.0);
    f_gam.insert(f_gam.end(), {0.0f, -0.0f, 1.0f, 2.0f, -0.5f, -1.5f, -2.5f, -1.0f, -2.0f,
                               35.04009f, 35.04010f,
                               std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                               std::numeric_limits<float>::quiet_NaN()});
    check_unary_mpfr("lgamma_f32", f_gam, [](const auto& v) { return keisan::lgamma(v); }, mpfr_lgamma_nosign, 2);
    check_unary_mpfr("tgamma_f32", f_gam, [](const auto& v) { return keisan::tgamma(v); }, mpfr_gamma, 2);

    auto d_gam = sample_range<double>(224, 4096, 0.05, 171.5);
    d_gam.insert(d_gam.end(), {0.0, -0.0, 1.0, 2.0, -0.5, -1.5, -2.5, -1.0, -2.0,
                               171.624, 171.625,
                               std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()});
    check_unary_mpfr("lgamma_f64", d_gam, [](const auto& v) { return keisan::lgamma(v); }, mpfr_lgamma_nosign, 2);
    check_unary_mpfr("tgamma_f64", d_gam, [](const auto& v) { return keisan::tgamma(v); }, mpfr_gamma, 2);
}

template<typename T>
void check_quiet_classifications() {
    using L = std::numeric_limits<T>;
    using V = keisan::simd::SimdVec<T>;
    constexpr std::size_t W = V::width;
    alignas(64) T buf[W];
    const T vals[] = {
        T{0}, -T{0}, T{1}, -T{1}, L::denorm_min(), -L::denorm_min(),
        L::infinity(), -L::infinity(), L::quiet_NaN(), L::signaling_NaN()
    };
    for (std::size_t base = 0; base < sizeof(vals) / sizeof(vals[0]); base += W) {
        for (std::size_t j = 0; j < W; ++j) {
            const std::size_t idx = base + j;
            buf[j] = (idx < sizeof(vals) / sizeof(vals[0])) ? vals[idx] : T{1};
        }
        const V v = V::loadu(buf);
        std::feclearexcept(FE_ALL_EXCEPT);
        const bool any_nan = keisan::simd::any_of(keisan::simd::is_nan(v));
        const bool any_inf = keisan::simd::any_of(keisan::simd::is_inf(v));
        const bool any_fin = keisan::simd::any_of(keisan::simd::is_finite(v));
        const bool any_sub = keisan::simd::any_of(keisan::simd::is_subnormal(v));
        const bool any_zer = keisan::simd::any_of(keisan::simd::is_zero(v));
        const bool any_neg = keisan::simd::any_of(keisan::simd::is_neg_sign(v));
        const int raised = std::fetestexcept(FE_INVALID);
        EXPECT_EQ(raised, 0) << "Bitwise classification raised FE_INVALID";
        (void)any_nan;
        (void)any_inf;
        (void)any_fin;
        (void)any_sub;
        (void)any_zer;
        (void)any_neg;
    }
}

TEST(SpecialMpfrOracleTest, QuietClassificationNoInvalidFlag) {
    check_quiet_classifications<float>();
    check_quiet_classifications<double>();
}

template<typename T>
std::vector<T> ulp_neighbors(T center, int radius) {
    std::vector<T> out;
    out.push_back(center);
    T hi = center;
    T lo = center;
    for (int i = 0; i < radius; ++i) {
        hi = std::nextafter(hi, std::numeric_limits<T>::infinity());
        lo = std::nextafter(lo, -std::numeric_limits<T>::infinity());
        out.push_back(hi);
        out.push_back(lo);
    }
    return out;
}

TEST(SpecialMpfrOracleTest, BoundaryNeighborhoods) {
    auto append = [](auto& dst, const auto& src) { dst.insert(dst.end(), src.begin(), src.end()); };

    // asin / acos at ±0.5 ± ulp and ±1.0
    std::vector<float> f_inv;
    for (float c : {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f}) append(f_inv, ulp_neighbors(c, 4));
    check_unary_mpfr("asin_bdry_f32", f_inv, [](const auto& v) { return keisan::asin(v); }, mpfr_asin, 1);
    check_unary_mpfr("acos_bdry_f32", f_inv, [](const auto& v) { return keisan::acos(v); }, mpfr_acos, 1);

    std::vector<double> d_inv;
    for (double c : {-1.0, -0.5, 0.0, 0.5, 1.0}) append(d_inv, ulp_neighbors(c, 4));
    check_unary_mpfr("asin_bdry_f64", d_inv, [](const auto& v) { return keisan::asin(v); }, mpfr_asin, 1);
    check_unary_mpfr("acos_bdry_f64", d_inv, [](const auto& v) { return keisan::acos(v); }, mpfr_acos, 1);

    // atan at tan(pi/8) and tan(3*pi/8) ± ulp
    std::vector<float> f_atan;
    for (float c : {-2.41421366f, -0.414213568f, 0.0f, 0.414213568f, 2.41421366f, 1e10f, -1e10f}) {
        append(f_atan, ulp_neighbors(c, 4));
    }
    check_unary_mpfr("atan_bdry_f32", f_atan, [](const auto& v) { return keisan::atan(v); }, mpfr_atan, 1);

    std::vector<double> d_atan;
    for (double c : {-2.414213562373095, -0.41421356237309505, 0.0, 0.41421356237309505, 2.414213562373095, 1e20, -1e20}) {
        append(d_atan, ulp_neighbors(c, 4));
    }
    check_unary_mpfr("atan_bdry_f64", d_atan, [](const auto& v) { return keisan::atan(v); }, mpfr_atan, 1);

    // tan odd-quadrant near-poles and Cody-Waite cutoff
    std::vector<float> f_tan;
    for (float c : {-15339.078125f, -380.0f, 380.0f, 1.57079f, -1.57079f, 4.71238f}) append(f_tan, ulp_neighbors(c, 4));
    check_unary_mpfr("tan_bdry_f32", f_tan, [](const auto& v) { return keisan::tan(v); }, mpfr_tan, 1);

    std::vector<double> d_tan;
    for (double c : {11745.104843805126, -6400.0, 6400.0, 1.5707963, -1.5707963}) append(d_tan, ulp_neighbors(c, 4));
    check_unary_mpfr("tan_bdry_f64", d_tan, [](const auto& v) { return keisan::tan(v); }, mpfr_tan, 1);

    // sinh / cosh around 1.0, hi_cutoff (9f/20d), and overflow window
    std::vector<float> f_hyp;
    for (float c : {-89.0f, -9.0f, -1.0f, 1.0f, 9.0f, 87.3f, 89.0f}) append(f_hyp, ulp_neighbors(c, 4));
    check_unary_mpfr("sinh_bdry_f32", f_hyp, [](const auto& v) { return keisan::sinh(v); }, mpfr_sinh, 1);
    check_unary_mpfr("cosh_bdry_f32", f_hyp, [](const auto& v) { return keisan::cosh(v); }, mpfr_cosh, 1);

    std::vector<double> d_hyp;
    for (double c : {-710.0, -20.0, -1.0, 1.0, 20.0, 708.0, 710.0}) append(d_hyp, ulp_neighbors(c, 4));
    check_unary_mpfr("sinh_bdry_f64", d_hyp, [](const auto& v) { return keisan::sinh(v); }, mpfr_sinh, 1);
    check_unary_mpfr("cosh_bdry_f64", d_hyp, [](const auto& v) { return keisan::cosh(v); }, mpfr_cosh, 1);

    // pow near x=1, integer/fractional y, and high |y|
    std::vector<float> f_px = {1.0f, std::nextafter(1.0f, 2.0f), std::nextafter(1.0f, 0.0f),
                               26.544290542602539f, 1.0001f, 0.9999f, 2.0f, 10.0f};
    std::vector<float> f_py = {100.0f, 1000.0f, -1000.0f, -6.8693962097167969f, 200.0f, -200.0f, 126.0f, -30.0f};
    check_binary_mpfr("pow_bdry_f32", f_px, f_py,
                      [](const auto& b, const auto& e) { return keisan::pow(b, e); }, mpfr_pow, 1);

    std::vector<double> d_px = {1.0, std::nextafter(1.0, 2.0), std::nextafter(1.0, 0.0),
                                35.836575754690969, 1.000001, 0.999999, 2.0, 10.0};
    std::vector<double> d_py = {1000.0, 10000.0, -10000.0, 6.3022085035163116, 1000.0, -1000.0, 1020.0, -200.0};
    check_binary_mpfr("pow_bdry_f64", d_px, d_py,
                      [](const auto& b, const auto& e) { return keisan::pow(b, e); }, mpfr_pow, 1);
}

TEST(SpecialMpfrOracleTest, AlgebraicIdentities) {
    // Inverse trig & hyperbolic identities
    {
        const auto x = sample_range<float>(201, 2048, -0.99f, 0.99f);
        std::vector<float> as(x.size()), ac(x.size()), sas(x.size()), cac(x.size());
        keisan::assign(as, keisan::asin(x));
        keisan::assign(ac, keisan::acos(x));
        keisan::assign(sas, keisan::sin(as));
        keisan::assign(cac, keisan::cos(ac));
        constexpr float kPi2 = 1.5707963267948966f;
        for (std::size_t i = 0; i < x.size(); ++i) {
            EXPECT_NEAR(as[i] + ac[i], kPi2, 1e-5f);
            EXPECT_NEAR(sas[i], x[i], 1e-5f);
            EXPECT_NEAR(cac[i], x[i], 1e-5f);
        }
    }
    {
        const auto x = sample_range<double>(202, 2048, -5.0, 5.0);
        std::vector<double> sh(x.size()), ch(x.size()), th(x.size()), nx(x.size()), shn(x.size()), chn(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) nx[i] = -x[i];
        keisan::assign(sh, keisan::sinh(x));
        keisan::assign(ch, keisan::cosh(x));
        keisan::assign(th, keisan::tanh(x));
        keisan::assign(shn, keisan::sinh(nx));
        keisan::assign(chn, keisan::cosh(nx));
        for (std::size_t i = 0; i < x.size(); ++i) {
            EXPECT_EQ(shn[i], -sh[i]);
            EXPECT_EQ(chn[i], ch[i]);
            EXPECT_NEAR(sh[i] / ch[i], th[i], 1e-13);
            EXPECT_NEAR(ch[i] * ch[i] - sh[i] * sh[i], 1.0, 1e-10 * (1.0 + ch[i] * ch[i]));
        }
    }
    // erf / erfc reflection & complement identities
    {
        const auto x = sample_range<double>(203, 2048, -3.5, 3.5);
        std::vector<double> nx(x.size()), e(x.size()), en(x.size()), ec(x.size()), ecn(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) nx[i] = -x[i];
        keisan::assign(e, keisan::erf(x));
        keisan::assign(en, keisan::erf(nx));
        keisan::assign(ec, keisan::erfc(x));
        keisan::assign(ecn, keisan::erfc(nx));
        for (std::size_t i = 0; i < x.size(); ++i) {
            EXPECT_EQ(en[i], -e[i]);
            EXPECT_NEAR(e[i] + ec[i], 1.0, 1e-14);
            EXPECT_NEAR(ec[i] + ecn[i], 2.0, 1e-14);
        }
    }
    // Gamma recurrence: tgamma(x+1) == x * tgamma(x), lgamma(x+1) == lgamma(x) + log(x), exact factorials
    {
        const auto x = sample_range<double>(204, 1024, 0.25, 20.0);
        std::vector<double> xp1(x.size()), gx(x.size()), gxp1(x.size()), lgx(x.size()), lgxp1(x.size()), lx(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) xp1[i] = x[i] + 1.0;
        keisan::assign(gx, keisan::tgamma(x));
        keisan::assign(gxp1, keisan::tgamma(xp1));
        keisan::assign(lgx, keisan::lgamma(x));
        keisan::assign(lgxp1, keisan::lgamma(xp1));
        keisan::assign(lx, keisan::log(x));
        for (std::size_t i = 0; i < x.size(); ++i) {
            EXPECT_NEAR(gxp1[i], x[i] * gx[i], 1e-12 * gxp1[i]);
            EXPECT_NEAR(lgxp1[i], lgx[i] + lx[i], 1e-12 * (1.0 + std::abs(lgxp1[i])));
        }
        std::vector<double> ints, gt;
        double fact = 1.0;
        std::vector<double> expected;
        for (int n = 1; n <= 20; ++n) {
            ints.push_back(static_cast<double>(n));
            expected.push_back(fact);
            fact *= static_cast<double>(n);
        }
        gt.resize(ints.size());
        keisan::assign(gt, keisan::tgamma(ints));
        for (std::size_t i = 0; i < ints.size(); ++i) {
            EXPECT_LE(ulp_distance(gt[i], expected[i]), 2u) << "tgamma(" << ints[i] << ")";
        }
    }
    // pow algebraic checks
    {
        const auto x = sample_range<double>(205, 1024, 0.1, 20.0);
        std::vector<double> half(x.size(), 0.5), two(x.size(), 2.0), pxh(x.size()), px2(x.size());
        keisan::assign(pxh, keisan::pow(x, half));
        keisan::assign(px2, keisan::pow(x, two));
        for (std::size_t i = 0; i < x.size(); ++i) {
            EXPECT_LE(ulp_distance(pxh[i], std::sqrt(x[i])), 1u);
            EXPECT_LE(ulp_distance(px2[i], x[i] * x[i]), 1u);
        }
    }
}

TEST(SpecialMpfrOracleTest, SeamSweepsAndCrossPathParityFloat32) {
    auto dense_window = [](std::vector<float>& dst, float lo, float hi, std::size_t steps) {
        const float dx = (hi - lo) / static_cast<float>(steps);
        for (std::size_t i = 0; i <= steps; ++i) dst.push_back(lo + dx * static_cast<float>(i));
    };

    // erfc seams: 0.75 boundary, tiny x, subnormal transition (~8.9f)
    std::vector<float> erfc_xs;
    dense_window(erfc_xs, 0.73f, 0.77f, 2048);
    dense_window(erfc_xs, 0.0f, 1e-3f, 1024);
    dense_window(erfc_xs, 8.6f, 9.2f, 2048);
    check_unary_mpfr("erfc_seam_f32", erfc_xs, [](const auto& v) { return keisan::erfc(v); }, mpfr_erfc, 2);

    // lgamma/tgamma seams: roots 1 & 2, Stirling cutoff 4.0f, near-zero
    std::vector<float> lg_xs;
    dense_window(lg_xs, 0.98f, 1.02f, 2048);
    dense_window(lg_xs, 1.98f, 2.02f, 2048);
    dense_window(lg_xs, 3.98f, 4.02f, 1024);
    dense_window(lg_xs, 0.05f, 0.25f, 1024);
    check_unary_mpfr("lgamma_seam_f32", lg_xs, [](const auto& v) { return keisan::lgamma(v); }, mpfr_lngamma, 2);
    check_unary_mpfr("tgamma_seam_f32", lg_xs, [](const auto& v) { return keisan::tgamma(v); }, mpfr_gamma, 2);

    // Cross-path parity: native SIMD fast path (AVX-512/AVX2/NEON) vs portable DoubleFloat fallback
    namespace ks = keisan::simd;
    using V = ks::SimdVec<float>;
    constexpr std::size_t W = V::width;
    const auto tail_xs = sample_range<float>(206, 1024, 0.75f, 8.8f);
    for (std::size_t i = 0; i + W <= tail_xs.size(); i += W) {
        const V vx = V::loadu(tail_xs.data() + i);
        const V pub = ks::erfc(vx);
        const auto g_df = ks::detail::erfcx_fast_df(vx);
        const V ref_df = ks::detail::exp_neg_z_mul_normal(ks::two_sqr(vx), g_df.hi, g_df.lo);
        alignas(64) float a[W], b[W];
        pub.storeu(a);
        ref_df.storeu(b);
        for (std::size_t lane = 0; lane < W; ++lane) {
            EXPECT_LE(ulp_distance(a[lane], b[lane]), 2u)
                << "erfc native vs DoubleFloat mismatch at x=" << tail_xs[i + lane];
        }
    }

    const auto g_xs = sample_range<float>(207, 1024, 0.2f, 25.0f);
    for (std::size_t i = 0; i + W <= g_xs.size(); i += W) {
        const V vx = V::loadu(g_xs.data() + i);
        const V pub = ks::lgamma(vx);
        const V kCut(ks::detail::SpecialConstants<float>::stirling_fast_cutoff);
        const auto need = vx < kCut;
        const auto w = ks::quick_two_sum(ks::select(need, kCut, V(0.0f)), vx);
        V ref_df;
        if (ks::any_of(need)) {
            ref_df = ks::detail::lgamma_shifted_batched_df(w, ks::detail::shift_prod_df(vx, need));
        } else {
            ref_df = ks::df_to_vec(ks::detail::lgamma_stirling_fast_df(w));
        }
        alignas(64) float a[W], b[W];
        pub.storeu(a);
        ref_df.storeu(b);
        for (std::size_t lane = 0; lane < W; ++lane) {
            if (std::abs(g_xs[i + lane] - 1.0f) < 0.1f || std::abs(g_xs[i + lane] - 2.0f) < 0.1f) {
                continue; // root guard uses lgamma1_p / lgamma2_q
            }
            EXPECT_LE(ulp_distance(a[lane], b[lane]), 2u)
                << "lgamma native vs DoubleFloat mismatch at x=" << g_xs[i + lane];
        }
    }
}
