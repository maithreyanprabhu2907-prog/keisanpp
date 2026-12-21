#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/kreduce.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace {

using keisan::ReductionPolicy;
using namespace keisan::ops;

constexpr std::array<ReductionPolicy, 3> kPolicies = {
    ReductionPolicy::FAST,
    ReductionPolicy::REPRODUCIBLE,
    ReductionPolicy::COMPENSATED,
};

template<typename T>
bool bit_eq(T a, T b) {
    return std::memcmp(static_cast<const void*>(&a), static_cast<const void*>(&b), sizeof(T)) == 0;
}

template<typename T>
bool bit_eq(std::complex<T> a, std::complex<T> b) {
    const T ar = a.real();
    const T ai = a.imag();
    const T br = b.real();
    const T bi = b.imag();
    return bit_eq(ar, br) && bit_eq(ai, bi);
}

template<typename T>
void fill_det(std::span<T> dst, std::uint64_t seed) {
    for (std::size_t i = 0; i < dst.size(); ++i) {
        const std::uint64_t x =
            (static_cast<std::uint64_t>(i) + 1ULL) * 0x9E3779B97F4A7C15ULL + seed;
        const std::uint64_t z = x ^ (x >> 29);
        const int q = static_cast<int>((z >> 33) % 65ULL) - 32;
        dst[i] = static_cast<T>(q) * static_cast<T>(0.0625);
    }
}

template<typename T>
void fill_complex(std::span<std::complex<T>> dst, std::uint64_t seed) {
    for (std::size_t i = 0; i < dst.size(); ++i) {
        const std::uint64_t x =
            (static_cast<std::uint64_t>(i) + 1ULL) * 0x9E3779B97F4A7C15ULL + seed;
        const std::uint64_t y =
            (static_cast<std::uint64_t>(i) + 3ULL) * 0xBF58476D1CE4E5B9ULL + seed * 17ULL;
        const int qr = static_cast<int>((x >> 33) % 33ULL) - 16;
        const int qi = static_cast<int>((y >> 33) % 29ULL) - 14;
        dst[i] = std::complex<T>(
            static_cast<T>(qr) * static_cast<T>(0.125),
            static_cast<T>(qi) * static_cast<T>(0.125)
        );
    }
}

void expect_close(long double actual, long double expected, long double atol,
                  long double rtol, const char* label) {
    EXPECT_FALSE(std::isnan(actual)) << label;
    const long double diff = std::fabs(actual - expected);
    const long double bound = atol + rtol * std::fabs(expected);
    EXPECT_LE(diff, bound)
        << label << " actual=" << actual << " expected=" << expected
        << " diff=" << diff << " bound=" << bound;
}

template<typename T>
void expect_complex_close(std::complex<T> actual, std::complex<long double> expected,
                          long double atol, long double rtol, const char* label) {
    expect_close(static_cast<long double>(actual.real()), expected.real(), atol, rtol, label);
    expect_close(static_cast<long double>(actual.imag()), expected.imag(), atol, rtol, label);
}

template<typename T>
long double sum_error_bound(std::size_t n, long double abs_terms) {
    const long double eps = static_cast<long double>(std::numeric_limits<T>::epsilon());
    return 8.0L * eps * static_cast<long double>(std::max<std::size_t>(n, 1)) *
           std::max(1.0L, abs_terms);
}

template<typename T>
long double complex_tol(std::size_t n) {
    return (std::is_same_v<T, float> ? 4e-4L : 2e-11L) *
           std::max(1.0L, std::sqrt(static_cast<long double>(n)));
}

template<typename T>
std::complex<long double> widen(std::complex<T> z) {
    return std::complex<long double>(
        static_cast<long double>(z.real()),
        static_cast<long double>(z.imag())
    );
}

struct RealRefs {
    long double sum{0};
    long double dot{0};
    long double abs_sum{0};
    long double abs_dot{0};
    long double min_val{0};
    long double max_val{0};
    bool has_values{false};
};

template<typename T>
RealRefs real_refs(std::span<const T> a, std::span<const T> b) {
    RealRefs refs;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const long double ai = static_cast<long double>(a[i]);
        const long double bi = static_cast<long double>(b[i]);
        refs.sum += ai;
        refs.dot += ai * bi;
        refs.abs_sum += std::fabs(ai);
        refs.abs_dot += std::fabs(ai * bi);
        if (!refs.has_values) {
            refs.min_val = ai;
            refs.max_val = ai;
            refs.has_values = true;
        } else {
            refs.min_val = std::min(refs.min_val, ai);
            refs.max_val = std::max(refs.max_val, ai);
        }
    }
    return refs;
}

template<typename T>
void check_real_tails() {
    constexpr std::size_t kMax = 33;
    std::array<T, kMax> a{};
    std::array<T, kMax> b{};
    fill_det(std::span<T>(a), 0x1010ULL + sizeof(T));
    fill_det(std::span<T>(b), 0x2020ULL + sizeof(T));

    for (std::size_t n = 0; n <= kMax; ++n) {
        const std::span<const T> sa(a.data(), n);
        const std::span<const T> sb(b.data(), n);
        const RealRefs refs = real_refs<T>(sa, sb);
        long double abs_a = 0;
        long double max_abs_a = 0;
        long double sq_a = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const long double v = static_cast<long double>(a[i]);
            const long double av = std::fabs(v);
            abs_a += av;
            max_abs_a = std::max(max_abs_a, av);
            sq_a += v * v;
        }
        const long double norm2_ref = std::sqrt(sq_a);
        const long double tol_sum = sum_error_bound<T>(n, refs.abs_sum);
        const long double tol_dot = sum_error_bound<T>(n, refs.abs_dot);
        const long double tol_sq = sum_error_bound<T>(n, sq_a);
        const long double tol_l1 = sum_error_bound<T>(n, abs_a);

        for (ReductionPolicy policy : kPolicies) {
            expect_close(static_cast<long double>(keisan::sum(sa, policy)),
                         refs.sum, tol_sum, 0.0L, "sum tail policy");
            expect_close(static_cast<long double>(keisan::dot(sa, sb, policy)),
                         refs.dot, tol_dot, 0.0L, "dot tail policy");
            expect_close(static_cast<long double>(keisan::norm_l2_squared(sa, policy)),
                         sq_a, tol_sq, 0.0L, "norm_l2_squared tail policy");
            expect_close(static_cast<long double>(keisan::norm_l2(sa, policy)),
                         norm2_ref, tol_sq, 0.0L, "norm_l2 tail policy");
            expect_close(static_cast<long double>(keisan::norm_l1(sa, policy)),
                         abs_a, tol_l1, 0.0L, "norm_l1 tail policy");
            expect_close(static_cast<long double>(keisan::norm_l1_parallel(sa, policy)),
                         abs_a, tol_l1, 0.0L, "norm_l1_parallel tail policy");
        }
        for (ReductionPolicy policy : kPolicies) {
            expect_close(static_cast<long double>(keisan::norm_l2_parallel(sa, policy)),
                         norm2_ref, tol_sq, 0.0L, "norm_l2_parallel tail policy");
        }

        expect_close(static_cast<long double>(keisan::sum_reproducible(sa)),
                     refs.sum, tol_sum, 0.0L, "sum_reproducible tail");
        expect_close(static_cast<long double>(keisan::sum_deterministic(sa)),
                     refs.sum, tol_sum, 0.0L, "sum_deterministic tail");
        expect_close(static_cast<long double>(keisan::sum_compensated(sa)),
                     refs.sum, tol_sum, 0.0L, "sum_compensated tail");
        expect_close(static_cast<long double>(keisan::dot_reproducible(sa, sb)),
                     refs.dot, tol_dot, 0.0L, "dot_reproducible tail");
        expect_close(static_cast<long double>(keisan::dot_deterministic(sa, sb)),
                     refs.dot, tol_dot, 0.0L, "dot_deterministic tail");
        expect_close(static_cast<long double>(keisan::dot_compensated(sa, sb)),
                     refs.dot, tol_dot, 0.0L, "dot_compensated tail");
        expect_close(static_cast<long double>(sa | sb),
                     refs.dot, tol_dot, 0.0L, "operator| tail");
        expect_close(static_cast<long double>(keisan::dot_conj(sa, sb)),
                     refs.dot, tol_dot, 0.0L, "dot_conj real tail");
        expect_close(static_cast<long double>(keisan::norm(sa)),
                     norm2_ref, tol_sq, 0.0L, "norm alias tail");
        expect_close(static_cast<long double>(keisan::norm_inf(sa)),
                     max_abs_a, 0.0L, 0.0L, "norm_inf tail");
        expect_close(static_cast<long double>(keisan::norm_inf_parallel(sa)),
                     max_abs_a, 0.0L, 0.0L, "norm_inf_parallel tail");

        if (n > 0) {
            EXPECT_EQ(static_cast<long double>(keisan::reduce_min(sa)),
                      refs.min_val) << "reduce_min tail n=" << n;
            EXPECT_EQ(static_cast<long double>(keisan::reduce_max(sa)),
                      refs.max_val) << "reduce_max tail n=" << n;
        }
    }
}

template<typename T>
void check_sum_policies_for_size(std::span<const T> sa, std::span<const T> sb) {
    const std::size_t n = sa.size();
    const RealRefs refs = real_refs<T>(sa, sb);
    const long double tol = sum_error_bound<T>(n, refs.abs_sum);

    const T s_repro = keisan::sum(sa, ReductionPolicy::REPRODUCIBLE);
    const T s_comp = keisan::sum(sa, ReductionPolicy::COMPENSATED);
    EXPECT_TRUE(bit_eq(s_repro, keisan::sum_reproducible(sa))) << "sum_reproducible alias n=" << n;
    EXPECT_TRUE(bit_eq(s_comp, keisan::sum_compensated(sa))) << "sum_compensated alias n=" << n;
    EXPECT_TRUE(bit_eq(s_repro, keisan::sum_parallel(sa, ReductionPolicy::REPRODUCIBLE)))
        << "sum_parallel reproducible n=" << n;
    EXPECT_TRUE(bit_eq(s_comp, keisan::sum_parallel(sa, ReductionPolicy::COMPENSATED)))
        << "sum_parallel compensated n=" << n;

    for (ReductionPolicy policy : kPolicies) {
        expect_close(static_cast<long double>(keisan::sum(sa, policy)),
                     refs.sum, tol, 0.0L, "sum policy");
        expect_close(static_cast<long double>(keisan::sum_parallel(sa, policy)),
                     refs.sum, tol, 0.0L, "sum_parallel policy");
    }
    expect_close(static_cast<long double>(keisan::sum_deterministic(sa)),
                 refs.sum, tol, 0.0L, "sum_deterministic");

    if (n > 0) {
        long double sum_b = 0;
        long double abs_expr = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const long double av = static_cast<long double>(sa[i]);
            const long double bv = static_cast<long double>(sb[i]);
            sum_b += bv;
            abs_expr += std::fabs(av + bv);
        }
        expect_close(static_cast<long double>(keisan::sum(sa + sb)),
                     refs.sum + sum_b, sum_error_bound<T>(n, abs_expr), 0.0L,
                     "sum(expr)");
    }
}

template<typename T>
void check_dot_policies_for_size(std::span<const T> sa, std::span<const T> sb) {
    const std::size_t n = sa.size();
    const RealRefs refs = real_refs<T>(sa, sb);
    const long double tol = sum_error_bound<T>(n, refs.abs_dot);

    const T d_repro = keisan::dot(sa, sb, ReductionPolicy::REPRODUCIBLE);
    const T d_comp = keisan::dot(sa, sb, ReductionPolicy::COMPENSATED);
    EXPECT_TRUE(bit_eq(d_repro, keisan::dot_reproducible(sa, sb))) << "dot_reproducible alias n=" << n;
    EXPECT_TRUE(bit_eq(d_comp, keisan::dot_compensated(sa, sb))) << "dot_compensated alias n=" << n;
    EXPECT_TRUE(bit_eq(d_repro, keisan::dot_parallel(sa, sb, ReductionPolicy::REPRODUCIBLE)))
        << "dot_parallel reproducible n=" << n;
    EXPECT_TRUE(bit_eq(d_comp, keisan::dot_parallel(sa, sb, ReductionPolicy::COMPENSATED)))
        << "dot_parallel compensated n=" << n;

    for (ReductionPolicy policy : kPolicies) {
        expect_close(static_cast<long double>(keisan::dot(sa, sb, policy)),
                     refs.dot, tol, 0.0L, "dot policy");
        expect_close(static_cast<long double>(keisan::dot_parallel(sa, sb, policy)),
                     refs.dot, tol, 0.0L, "dot_parallel policy");
    }
    expect_close(static_cast<long double>(keisan::dot_deterministic(sa, sb)),
                 refs.dot, tol, 0.0L, "dot_deterministic");
    expect_close(static_cast<long double>(sa | sb),
                 refs.dot, tol, 0.0L, "operator|");
    expect_close(static_cast<long double>(keisan::dot_conj(sa, sb)),
                 refs.dot, tol, 0.0L, "dot_conj real");
}

template<typename T>
void check_reproducible_for_size(std::span<const T> sa, std::span<const T> sb) {
    const std::size_t n = sa.size();
    const RealRefs refs = real_refs<T>(sa, sb);
    const long double tol_sum = sum_error_bound<T>(n, refs.abs_sum);
    const long double tol_dot = sum_error_bound<T>(n, refs.abs_dot);

    const T s_ref = keisan::sum_reproducible(sa);
    const T s_pol = keisan::sum(sa, ReductionPolicy::REPRODUCIBLE);
    const T s_par = keisan::sum_parallel(sa, ReductionPolicy::REPRODUCIBLE);
    EXPECT_TRUE(bit_eq(s_ref, s_pol)) << "sum reproducible policy n=" << n;
    EXPECT_TRUE(bit_eq(s_ref, s_par)) << "sum reproducible parallel n=" << n;
    EXPECT_TRUE(bit_eq(s_ref, keisan::sum_reproducible(sa))) << "sum reproducible repeat n=" << n;
    expect_close(static_cast<long double>(s_ref), refs.sum, tol_sum, 0.0L, "sum reproducible");

    const T d_ref = keisan::dot_reproducible(sa, sb);
    const T d_pol = keisan::dot(sa, sb, ReductionPolicy::REPRODUCIBLE);
    const T d_par = keisan::dot_parallel(sa, sb, ReductionPolicy::REPRODUCIBLE);
    EXPECT_TRUE(bit_eq(d_ref, d_pol)) << "dot reproducible policy n=" << n;
    EXPECT_TRUE(bit_eq(d_ref, d_par)) << "dot reproducible parallel n=" << n;
    EXPECT_TRUE(bit_eq(d_ref, keisan::dot_reproducible(sa, sb))) << "dot reproducible repeat n=" << n;
    expect_close(static_cast<long double>(d_ref), refs.dot, tol_dot, 0.0L, "dot reproducible");
}

template<typename T>
void check_roundoff_bounds() {
    constexpr std::size_t n = 2048;
    std::array<T, n> a{};
    std::array<T, n> b{};
    for (std::size_t i = 0; i < n; ++i) {
        const int qa = static_cast<int>((i * 37U) % 101U) - 50;
        const int qb = static_cast<int>((i * 53U) % 97U) - 48;
        a[i] = static_cast<T>(qa) * static_cast<T>(0.0625);
        b[i] = static_cast<T>(qb) * static_cast<T>(0.03125);
    }
    const RealRefs refs = real_refs<T>(std::span<const T>(a), std::span<const T>(b));
    const long double eps = static_cast<long double>(std::numeric_limits<T>::epsilon());
    const long double nd = static_cast<long double>(n);
    const long double gamma = (nd * eps) / (1.0L - nd * eps);
    const long double sum_bound = gamma * refs.abs_sum * 2.0L + 1e-30L;
    const long double dot_bound = gamma * refs.abs_dot * 2.0L + 1e-30L;
    const long double comp_sum_bound = 256.0L * eps *
        std::max(1.0L, std::fabs(refs.sum) + refs.abs_sum * eps);
    const long double comp_dot_bound = 256.0L * eps *
        std::max(1.0L, std::fabs(refs.dot) + refs.abs_dot * eps);

    auto err = [](auto actual, long double expected) {
        return std::fabs(static_cast<long double>(actual) - expected);
    };

    for (ReductionPolicy policy : kPolicies) {
        const long double s_err = err(keisan::sum(a, policy), refs.sum);
        const long double d_err = err(keisan::dot(a, b, policy), refs.dot);
        if (policy == ReductionPolicy::COMPENSATED) {
            EXPECT_LE(s_err, comp_sum_bound) << "compensated sum roundoff bound";
            EXPECT_LE(d_err, comp_dot_bound) << "compensated dot roundoff bound";
        } else {
            EXPECT_LE(s_err, sum_bound) << "sum roundoff bound";
            EXPECT_LE(d_err, dot_bound) << "dot roundoff bound";
        }
    }
    EXPECT_LE(err(keisan::sum_reproducible(a), refs.sum), sum_bound);
    EXPECT_LE(err(keisan::dot_reproducible(a, b), refs.dot), dot_bound);
    EXPECT_LE(err(keisan::sum_deterministic(a), refs.sum), sum_bound);
    EXPECT_LE(err(keisan::dot_deterministic(a, b), refs.dot), dot_bound);
    EXPECT_LE(err(keisan::sum_compensated(a), refs.sum), comp_sum_bound);
    EXPECT_LE(err(keisan::dot_compensated(a, b), refs.dot), comp_dot_bound);
}

template<typename T>
void check_large_parallel() {
    constexpr std::size_t kLarge = 131073;
    static std::array<T, kLarge> a{};
    static std::array<T, kLarge> b{};
    fill_det(std::span<T>(a), 0x7100ULL + sizeof(T));
    fill_det(std::span<T>(b), 0x7200ULL + sizeof(T));

    const std::span<const T> sa(a.data(), kLarge);
    const std::span<const T> sb(b.data(), kLarge);
    const RealRefs refs = real_refs<T>(sa, sb);
    const long double tol_sum = sum_error_bound<T>(kLarge, refs.abs_sum);
    const long double tol_dot = sum_error_bound<T>(kLarge, refs.abs_dot);
    long double abs_a = 0;
    long double max_abs_a = 0;
    long double sq_a = 0;
    for (std::size_t i = 0; i < kLarge; ++i) {
        const long double v = static_cast<long double>(a[i]);
        const long double av = std::fabs(v);
        abs_a += av;
        max_abs_a = std::max(max_abs_a, av);
        sq_a += v * v;
    }
    const long double tol_l1 = sum_error_bound<T>(kLarge, abs_a);
    const long double tol_l2 = sum_error_bound<T>(kLarge, sq_a);
    const long double norm2_ref = std::sqrt(sq_a);

    const T s_fast1 = keisan::sum_parallel(sa, ReductionPolicy::FAST);
    const T s_fast2 = keisan::sum_parallel(sa, ReductionPolicy::FAST);
    EXPECT_TRUE(bit_eq(s_fast1, s_fast2)) << "parallel FAST sum repeat";
    expect_close(static_cast<long double>(s_fast1), refs.sum, tol_sum, 0.0L,
                 "parallel FAST sum");
    expect_close(static_cast<long double>(keisan::sum_parallel(sa, ReductionPolicy::COMPENSATED)),
                 refs.sum, tol_sum, 0.0L, "parallel compensated sum");

    const T s_repro = keisan::sum_reproducible(sa);
    const T d_repro = keisan::dot_reproducible(sa, sb);
    const T l1_repro = keisan::norm_l1(sa, ReductionPolicy::REPRODUCIBLE);
    const T l2_repro = keisan::norm_l2(sa, ReductionPolicy::REPRODUCIBLE);

    EXPECT_TRUE(bit_eq(keisan::sum_parallel(sa, ReductionPolicy::REPRODUCIBLE), s_repro));
    EXPECT_TRUE(bit_eq(keisan::dot_parallel(sa, sb, ReductionPolicy::REPRODUCIBLE), d_repro));
    EXPECT_TRUE(bit_eq(keisan::norm_l1_parallel(sa, ReductionPolicy::REPRODUCIBLE), l1_repro));
    EXPECT_TRUE(bit_eq(keisan::norm_l2_parallel(sa, ReductionPolicy::REPRODUCIBLE), l2_repro));
    EXPECT_TRUE(bit_eq(keisan::norm_inf_parallel(sa), keisan::norm_inf(sa)));

    expect_close(static_cast<long double>(keisan::dot_parallel(sa, sb, ReductionPolicy::FAST)),
                 refs.dot, tol_dot, 0.0L, "parallel FAST dot");
    expect_close(static_cast<long double>(keisan::norm_l1_parallel(sa, ReductionPolicy::FAST)),
                 abs_a, tol_l1, 0.0L, "parallel FAST norm_l1");
    expect_close(static_cast<long double>(keisan::norm_l2_parallel(sa, ReductionPolicy::FAST)),
                 norm2_ref, tol_l2, 0.0L, "parallel FAST norm_l2");
    expect_close(static_cast<long double>(keisan::norm_inf_parallel(sa)),
                 max_abs_a, 0.0L, 0.0L, "parallel norm_inf");

#if defined(_OPENMP)
    const int prev_threads = omp_get_max_threads();
    for (int threads : {1, 2, 4}) {
        omp_set_num_threads(threads);
        EXPECT_TRUE(bit_eq(keisan::sum_parallel(sa, ReductionPolicy::REPRODUCIBLE), s_repro))
            << "threads=" << threads;
        EXPECT_TRUE(bit_eq(keisan::dot_parallel(sa, sb, ReductionPolicy::REPRODUCIBLE), d_repro))
            << "threads=" << threads;
        EXPECT_TRUE(bit_eq(keisan::norm_l1_parallel(sa, ReductionPolicy::REPRODUCIBLE), l1_repro))
            << "threads=" << threads;
        EXPECT_TRUE(bit_eq(keisan::norm_l2_parallel(sa, ReductionPolicy::REPRODUCIBLE), l2_repro))
            << "threads=" << threads;
    }
    omp_set_num_threads(prev_threads);
#endif
}

template<typename T>
void check_complex_reference_for_size(std::span<const std::complex<T>> sa,
                                      std::span<const std::complex<T>> sb) {
    const std::size_t n = sa.size();
    std::complex<long double> ref_sum{0.0L, 0.0L};
    std::complex<long double> ref_dot{0.0L, 0.0L};
    std::complex<long double> ref_dot_conj{0.0L, 0.0L};
    long double ref_sq = 0;
    long double ref_l1 = 0;
    long double ref_inf = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const auto ca = widen(sa[i]);
        const auto cb = widen(sb[i]);
        ref_sum += ca;
        ref_dot += ca * cb;
        ref_dot_conj += std::conj(ca) * cb;
        const long double ar = ca.real();
        const long double ai = ca.imag();
        const long double mag = std::sqrt(ar * ar + ai * ai);
        ref_sq += ar * ar + ai * ai;
        ref_l1 += mag;
        ref_inf = std::max(ref_inf, mag);
    }
    const long double tol = complex_tol<T>(n);
    const long double atol = tol * 0.25L;
    const long double rtol = std::is_same_v<T, float> ? 1e-4L : 2e-12L;

    expect_complex_close(keisan::sum(sa), ref_sum, atol, rtol, "complex sum");
    expect_complex_close(keisan::sum_reproducible(sa), ref_sum, atol, rtol,
                         "complex sum_reproducible");
    expect_complex_close(keisan::sum_compensated(sa), ref_sum, atol, rtol,
                         "complex sum_compensated");
    expect_complex_close(keisan::sum_deterministic(sa), ref_sum, atol, rtol,
                         "complex sum_deterministic");
    expect_complex_close(keisan::dot_reproducible(sa, sb), ref_dot, atol, rtol,
                         "complex dot_reproducible");
    expect_complex_close(keisan::dot_compensated(sa, sb), ref_dot, atol, rtol,
                         "complex dot_compensated");
    expect_complex_close(keisan::dot_deterministic(sa, sb), ref_dot, atol, rtol,
                         "complex dot_deterministic");
    expect_complex_close(keisan::dot_conj_compensated(sa, sb), ref_dot_conj, atol, rtol,
                         "complex dot_conj_compensated");
    expect_complex_close(sa | sb, ref_dot_conj, atol, rtol, "complex operator|");
    for (ReductionPolicy policy : kPolicies) {
        expect_complex_close(keisan::sum(sa, policy), ref_sum, atol, rtol,
                             "complex sum policy");
        expect_complex_close(keisan::sum_parallel(sa, policy), ref_sum, atol, rtol,
                             "complex sum_parallel policy");
        expect_complex_close(keisan::dot(sa, sb, policy), ref_dot, atol, rtol,
                             "complex dot policy");
        expect_complex_close(keisan::dot_parallel(sa, sb, policy), ref_dot, atol, rtol,
                             "complex dot_parallel policy");
        expect_complex_close(keisan::dot_conj(sa, sb, policy), ref_dot_conj, atol, rtol,
                             "complex dot_conj policy");
    }

    const std::complex<T> z_repro = keisan::sum_reproducible(sa);
    const std::complex<T> z_repro_pol = keisan::sum(sa, ReductionPolicy::REPRODUCIBLE);
    EXPECT_TRUE(bit_eq(z_repro, z_repro_pol)) << "complex reproducible alias n=" << n;
    EXPECT_TRUE(bit_eq(z_repro, keisan::sum_reproducible(sa)))
        << "complex reproducible repeat n=" << n;
    const std::complex<T> d_repro = keisan::dot_reproducible(sa, sb);
    const std::complex<T> d_repro_pol = keisan::dot(sa, sb, ReductionPolicy::REPRODUCIBLE);
    EXPECT_TRUE(bit_eq(d_repro, d_repro_pol)) << "complex dot reproducible alias n=" << n;
    EXPECT_TRUE(bit_eq(d_repro, keisan::dot_reproducible(sa, sb)))
        << "complex dot reproducible repeat n=" << n;
    const std::complex<T> c_repro = keisan::dot_conj(sa, sb, ReductionPolicy::REPRODUCIBLE);
    EXPECT_TRUE(bit_eq(c_repro, keisan::dot_conj(sa, sb, ReductionPolicy::REPRODUCIBLE)))
        << "complex dot_conj reproducible repeat n=" << n;
    const std::complex<T> c_comp = keisan::dot_conj_compensated(sa, sb);
    const std::complex<T> c_comp_pol = keisan::dot_conj(sa, sb, ReductionPolicy::COMPENSATED);
    EXPECT_TRUE(bit_eq(c_comp, c_comp_pol))
        << "complex dot_conj compensated alias n=" << n;

    const long double norm_tol = tol * 4.0L;
    const long double norm2_ref = std::sqrt(ref_sq);
    expect_close(static_cast<long double>(keisan::norm_l2(sa)), norm2_ref,
                 0.0L, norm_tol, "complex norm_l2");
    expect_close(static_cast<long double>(keisan::norm_l2_squared(sa)), ref_sq,
                 0.0L, norm_tol, "complex norm_l2_squared");
    expect_close(static_cast<long double>(keisan::norm_l1(sa)), ref_l1,
                 0.0L, norm_tol, "complex norm_l1");
    expect_close(static_cast<long double>(keisan::norm_inf(sa)), ref_inf,
                 0.0L, norm_tol, "complex norm_inf");
    expect_close(static_cast<long double>(keisan::norm(sa)), norm2_ref,
                 0.0L, norm_tol, "complex norm alias");
    expect_close(static_cast<long double>(keisan::norm_inf_parallel(sa)), ref_inf,
                 0.0L, norm_tol, "complex norm_inf_parallel");
    for (ReductionPolicy policy : kPolicies) {
        expect_close(static_cast<long double>(keisan::norm_l2(sa, policy)), norm2_ref,
                     0.0L, norm_tol, "complex norm_l2 policy");
        expect_close(static_cast<long double>(keisan::norm_l2_squared(sa, policy)), ref_sq,
                     0.0L, norm_tol, "complex norm_l2_squared policy");
        expect_close(static_cast<long double>(keisan::norm_l1(sa, policy)), ref_l1,
                     0.0L, norm_tol, "complex norm_l1 policy");
        expect_close(static_cast<long double>(keisan::norm_l1_parallel(sa, policy)), ref_l1,
                     0.0L, norm_tol, "complex norm_l1_parallel policy");
        expect_close(static_cast<long double>(keisan::norm_l2_parallel(sa, policy)), norm2_ref,
                     0.0L, norm_tol, "complex norm_l2_parallel policy");
    }
}

template<typename T>
void check_norm_policies(std::span<const T> sa) {
    const std::size_t n = sa.size();
    long double abs_sum = 0;
    long double sq = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const long double v = static_cast<long double>(sa[i]);
        const long double av = std::fabs(v);
        abs_sum += av;
        sq += v * v;
    }
    const long double norm_ref = std::sqrt(sq);
    const long double tol_sq = sum_error_bound<T>(n, sq);
    const long double tol_l1 = sum_error_bound<T>(n, abs_sum);
    const long double rtol = std::is_same_v<T, float> ? 1e-5L : 1e-12L;

    const T n2_fast = keisan::norm_l2(sa, ReductionPolicy::FAST);
    expect_close(static_cast<long double>(n2_fast), norm_ref, tol_sq, 0.0L, "norm_l2 FAST");
    expect_close(static_cast<long double>(keisan::norm(sa)), norm_ref,
                 0.0L, rtol, "norm alias");
    EXPECT_TRUE(bit_eq(keisan::norm(sa), n2_fast)) << "norm alias bit-equal norm_l2 FAST";

    for (ReductionPolicy policy : kPolicies) {
        const T n2 = keisan::norm_l2(sa, policy);
        expect_close(static_cast<long double>(n2), norm_ref, tol_sq, 0.0L, "norm_l2 policy");
        expect_close(static_cast<long double>(keisan::norm_l2_parallel(sa, policy)),
                     norm_ref, tol_sq, 0.0L, "norm_l2_parallel policy");
        EXPECT_TRUE(bit_eq(n2, keisan::norm_l2_parallel(sa, policy)))
            << "norm_l2 parallel delegation";
        expect_close(static_cast<long double>(keisan::norm_l2_squared(sa, policy)),
                     sq, tol_sq, 0.0L, "norm_l2_squared policy");
    }
    expect_close(static_cast<long double>(keisan::norm_l1(sa)), abs_sum,
                 0.0L, rtol, "norm_l1 default");
    expect_close(static_cast<long double>(keisan::norm_l1_parallel(sa)), abs_sum,
                 0.0L, rtol, "norm_l1_parallel default");
    (void)tol_l1;
}

template<typename T>
void check_norm_l1_policies(std::span<const T> sa) {
    const std::size_t n = sa.size();
    long double abs_sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        abs_sum += std::fabs(static_cast<long double>(sa[i]));
    }
    const long double tol = sum_error_bound<T>(n, abs_sum);
    const T l1_repro = keisan::norm_l1(sa, ReductionPolicy::REPRODUCIBLE);
    EXPECT_TRUE(bit_eq(l1_repro, keisan::norm_l1_parallel(sa, ReductionPolicy::REPRODUCIBLE)))
        << "norm_l1 parallel reproducible n=" << n;
    const T l1_comp = keisan::norm_l1(sa, ReductionPolicy::COMPENSATED);
    EXPECT_TRUE(bit_eq(l1_comp, keisan::norm_l1_parallel(sa, ReductionPolicy::COMPENSATED)))
        << "norm_l1 parallel compensated n=" << n;
    for (ReductionPolicy policy : kPolicies) {
        expect_close(static_cast<long double>(keisan::norm_l1(sa, policy)),
                     abs_sum, tol, 0.0L, "norm_l1 policy");
        expect_close(static_cast<long double>(keisan::norm_l1_parallel(sa, policy)),
                     abs_sum, tol, 0.0L, "norm_l1_parallel policy");
    }
}

template<typename T>
void check_norm_inf_policies(std::span<const T> sa) {
    long double max_abs = 0;
    for (T v : sa) {
        max_abs = std::max(max_abs, std::fabs(static_cast<long double>(v)));
    }
    const T inf_serial = keisan::norm_inf(sa);
    const T inf_parallel = keisan::norm_inf_parallel(sa);
    EXPECT_EQ(static_cast<long double>(inf_serial), max_abs);
    EXPECT_TRUE(bit_eq(inf_serial, inf_parallel)) << "norm_inf parallel bit-equal";
}

} // namespace

TEST(ReduceContract, CompensatedAccuracy) {
    KEISAN_CONTRACT("reduce.compensated.accuracy");

    constexpr std::size_t n = 400;
    std::array<float, n> vf{};
    std::array<float, n> wf{};
    for (std::size_t i = 0; i < n; i += 4) {
        vf[i + 0] = 1e8f;
        vf[i + 1] = 1.0f;
        vf[i + 2] = -1e8f;
        vf[i + 3] = 2.0f;
        wf[i + 0] = 1.0f;
        wf[i + 1] = 3.0f;
        wf[i + 2] = 1.0f;
        wf[i + 3] = 0.5f;
    }
    const std::span<const float> svf(vf.data(), n);
    const std::span<const float> swf(wf.data(), n);
    const RealRefs ref_f = real_refs<float>(svf, swf);

    const float s_comp = keisan::sum_compensated(svf);
    const float s_pol = keisan::sum(svf, ReductionPolicy::COMPENSATED);
    EXPECT_TRUE(bit_eq(s_comp, s_pol));
    expect_close(static_cast<long double>(s_comp), ref_f.sum, 1e-4L, 1e-5L,
                 "float compensated sum cancellation");

    const float d_comp = keisan::dot_compensated(svf, swf);
    const float d_pol = keisan::dot(svf, swf, ReductionPolicy::COMPENSATED);
    EXPECT_TRUE(bit_eq(d_comp, d_pol));
    expect_close(static_cast<long double>(d_comp), ref_f.dot, 1e-4L, 1e-5L,
                 "float compensated dot cancellation");

    const double d_acc = keisan::dot_compensated<double>(svf, swf);
    expect_close(static_cast<long double>(d_acc), ref_f.dot, 1e-9L, 1e-9L,
                 "float dot compensated with double accumulator");

    std::array<double, 8> dv = {1e16, 1.0, -1e16, 2.0, 3.0, -1.0, 0.5, -0.5};
    const long double dv_ref = 5.0L;
    const double dv_comp = keisan::sum_compensated(dv);
    expect_close(static_cast<long double>(dv_comp), dv_ref, 1e-9L, 1e-12L,
                 "double compensated sum cancellation");

    std::array<std::complex<float>, 4> cv = {
        std::complex<float>(1e8f, -1e8f),
        std::complex<float>(1.0f, 2.0f),
        std::complex<float>(-1e8f, 1e8f),
        std::complex<float>(3.0f, -1.0f),
    };
    const std::complex<float> cv_comp = keisan::sum_compensated(cv);
    expect_complex_close(cv_comp, std::complex<long double>(4.0L, 1.0L),
                         1e-4L, 1e-5L, "complex compensated sum cancellation");
}

TEST(ReduceContract, ComplexReference) {
    KEISAN_CONTRACT("reduce.complex.reference");

    constexpr std::array<std::size_t, 10> sizes = {0, 1, 2, 3, 7, 8, 15, 16, 17, 33};
    for (std::size_t n : sizes) {
        std::array<std::complex<float>, 33> af{};
        std::array<std::complex<float>, 33> bf{};
        fill_complex(std::span<std::complex<float>>(af), 0x3100ULL + n);
        fill_complex(std::span<std::complex<float>>(bf), 0x3200ULL + n);
        check_complex_reference_for_size<float>(
            std::span<const std::complex<float>>(af.data(), n),
            std::span<const std::complex<float>>(bf.data(), n));

        std::array<std::complex<double>, 33> ad{};
        std::array<std::complex<double>, 33> bd{};
        fill_complex(std::span<std::complex<double>>(ad), 0x3300ULL + n);
        fill_complex(std::span<std::complex<double>>(bd), 0x3400ULL + n);
        check_complex_reference_for_size<double>(
            std::span<const std::complex<double>>(ad.data(), n),
            std::span<const std::complex<double>>(bd.data(), n));
    }
}

TEST(ReduceContract, DotPolicies) {
    KEISAN_CONTRACT("reduce.dot.policies");

    constexpr std::size_t kMax = 1025;
    std::array<double, kMax> ad{};
    std::array<double, kMax> bd{};
    std::array<float, kMax> af{};
    std::array<float, kMax> bf{};
    fill_det(std::span<double>(ad), 0x4100ULL);
    fill_det(std::span<double>(bd), 0x4200ULL);
    fill_det(std::span<float>(af), 0x4300ULL);
    fill_det(std::span<float>(bf), 0x4400ULL);
    for (std::size_t n : {0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 511, 512, 513, 1025}) {
        check_dot_policies_for_size<double>(
            std::span<const double>(ad.data(), n), std::span<const double>(bd.data(), n));
        check_dot_policies_for_size<float>(
            std::span<const float>(af.data(), n), std::span<const float>(bf.data(), n));
    }
}

TEST(ReduceContract, DotReproducible) {
    KEISAN_CONTRACT("reduce.dot.reproducible");

    constexpr std::size_t kMax = 1025;
    std::array<double, kMax> ad{};
    std::array<double, kMax> bd{};
    std::array<float, kMax> af{};
    std::array<float, kMax> bf{};
    fill_det(std::span<double>(ad), 0x5100ULL);
    fill_det(std::span<double>(bd), 0x5200ULL);
    fill_det(std::span<float>(af), 0x5300ULL);
    fill_det(std::span<float>(bf), 0x5400ULL);
    for (std::size_t n : {0, 1, 2, 3, 7, 8, 15, 16, 17, 33, 511, 512, 513, 1025}) {
        check_reproducible_for_size<double>(
            std::span<const double>(ad.data(), n), std::span<const double>(bd.data(), n));
        check_reproducible_for_size<float>(
            std::span<const float>(af.data(), n), std::span<const float>(bf.data(), n));
    }
}

TEST(ReduceContract, MinMaxPolicies) {
    KEISAN_CONTRACT("reduce.minmax.policies");

    constexpr std::size_t kMax = 37;
    std::array<double, kMax> ad{};
    std::array<float, kMax> af{};
    fill_det(std::span<double>(ad), 0x6100ULL);
    fill_det(std::span<float>(af), 0x6200ULL);
    for (std::size_t n = 1; n <= 33; ++n) {
        const std::span<const double> sd(ad.data(), n);
        const std::span<const float> sf(af.data(), n);
        const double dmin = *std::min_element(ad.begin(), ad.begin() + static_cast<std::ptrdiff_t>(n));
        const double dmax = *std::max_element(ad.begin(), ad.begin() + static_cast<std::ptrdiff_t>(n));
        const float fmin = *std::min_element(af.begin(), af.begin() + static_cast<std::ptrdiff_t>(n));
        const float fmax = *std::max_element(af.begin(), af.begin() + static_cast<std::ptrdiff_t>(n));
        EXPECT_EQ(keisan::reduce_min(sd), dmin) << "double min n=" << n;
        EXPECT_EQ(keisan::reduce_max(sd), dmax) << "double max n=" << n;
        EXPECT_EQ(keisan::reduce_min(sf), fmin) << "float min n=" << n;
        EXPECT_EQ(keisan::reduce_max(sf), fmax) << "float max n=" << n;
    }

    for (std::size_t n : {std::size_t{1}, std::size_t{9}, std::size_t{37}}) {
        for (std::size_t pos : {std::size_t{0}, n / 2, n - 1}) {
            std::array<double, kMax> v{};
            for (std::size_t i = 0; i < n; ++i) v[i] = static_cast<double>(i) - 5.0;
            v[pos] = std::numeric_limits<double>::quiet_NaN();
            EXPECT_TRUE(std::isnan(keisan::reduce_min(std::span<const double>(v.data(), n))));
            EXPECT_TRUE(std::isnan(keisan::reduce_max(std::span<const double>(v.data(), n))));
        }
    }
    std::array<float, 9> nan_f{};
    for (std::size_t i = 0; i < nan_f.size(); ++i) nan_f[i] = static_cast<float>(i);
    nan_f[4] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(std::isnan(keisan::reduce_min(nan_f)));
    EXPECT_TRUE(std::isnan(keisan::reduce_max(nan_f)));

    std::array<double, 8> neg_zeros = {-0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0, -0.0};
    std::array<double, 8> pos_zeros = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    std::array<double, 8> mixed_zeros = {0.0, -0.0, 0.0, -0.0, 0.0, -0.0, 0.0, -0.0};
    const double mn_neg = keisan::reduce_min(neg_zeros);
    const double mx_neg = keisan::reduce_max(neg_zeros);
    EXPECT_EQ(mn_neg, 0.0);
    EXPECT_EQ(mx_neg, 0.0);
    EXPECT_TRUE(std::signbit(mn_neg));
    EXPECT_TRUE(std::signbit(mx_neg));
    const double mn_pos = keisan::reduce_min(pos_zeros);
    const double mx_pos = keisan::reduce_max(pos_zeros);
    EXPECT_EQ(mn_pos, 0.0);
    EXPECT_EQ(mx_pos, 0.0);
    EXPECT_FALSE(std::signbit(mn_pos));
    EXPECT_FALSE(std::signbit(mx_pos));
    const double mn_mixed = keisan::reduce_min(mixed_zeros);
    const double mx_mixed = keisan::reduce_max(mixed_zeros);
    EXPECT_EQ(mn_mixed, 0.0);
    EXPECT_EQ(mx_mixed, 0.0);
    EXPECT_FALSE(std::isnan(mn_mixed));
    EXPECT_FALSE(std::isnan(mx_mixed));

    std::array<int, 5> iv = {-7, 3, 12, 0, -2};
    EXPECT_EQ(keisan::reduce_min(iv), -7);
    EXPECT_EQ(keisan::reduce_max(iv), 12);
}

TEST(ReduceContract, MixedTypesReference) {
    KEISAN_CONTRACT("reduce.mixed_types.reference");

    constexpr std::size_t n = 400;
    std::array<float, n> vf{};
    std::array<float, n> wf{};
    for (std::size_t i = 0; i < n; i += 4) {
        vf[i + 0] = 1e8f;
        vf[i + 1] = 1.0f;
        vf[i + 2] = -1e8f;
        vf[i + 3] = 2.0f;
        wf[i + 0] = 1.0f;
        wf[i + 1] = 3.0f;
        wf[i + 2] = 1.0f;
        wf[i + 3] = 0.5f;
    }
    std::array<double, n> wd{};
    for (std::size_t i = 0; i < n; ++i) wd[i] = static_cast<double>(wf[i]);
    const std::span<const float> svf(vf.data(), n);
    const std::span<const float> swf(wf.data(), n);
    const std::span<const double> swd(wd.data(), n);
    const RealRefs ref = real_refs<float>(svf, swf);

    expect_close(static_cast<long double>(keisan::sum<double>(svf)), ref.sum,
                 1e-9L, 1e-9L, "sum<double>(float)");
    expect_close(static_cast<long double>(keisan::sum_compensated<double>(svf)), ref.sum,
                 1e-9L, 1e-9L, "sum_compensated<double>(float)");
    expect_close(static_cast<long double>(keisan::dot<double>(svf, swf)), ref.dot,
                 1e-9L, 1e-9L, "dot<double>(float,float)");
    expect_close(static_cast<long double>(keisan::dot_compensated<double>(svf, swf)), ref.dot,
                 1e-9L, 1e-9L, "dot_compensated<double>(float,float)");
    expect_close(static_cast<long double>(keisan::dot(svf, swd)), ref.dot,
                 1e-9L, 1e-9L, "dot(float,double)");
    expect_close(static_cast<long double>(keisan::dot_reproducible(svf, swd)), ref.dot,
                 1e-9L, 1e-9L, "dot_reproducible(float,double)");
    expect_close(static_cast<long double>(keisan::dot_deterministic(svf, swd)), ref.dot,
                 1e-9L, 1e-9L, "dot_deterministic(float,double)");
    expect_close(static_cast<long double>(keisan::dot_compensated(svf, swd)), ref.dot,
                 1e-9L, 1e-9L, "dot_compensated(float,double)");
    expect_close(static_cast<long double>(keisan::dot_parallel(svf, swd)), ref.dot,
                 1e-9L, 1e-9L, "dot_parallel(float,double)");

    std::array<float, 33> af{};
    fill_det(std::span<float>(af), 0x8300ULL);
    long double abs_sum = 0;
    long double sq = 0;
    for (float v : af) {
        const long double av = std::fabs(static_cast<long double>(v));
        abs_sum += av;
        sq += av * av;
    }
    const std::span<const float> saf(af.data(), af.size());
    const long double norm_ref = std::sqrt(sq);
    expect_close(static_cast<long double>(keisan::norm_l2<double>(saf)), norm_ref,
                 0.0L, 1e-9L, "norm_l2<double>(float)");
    expect_close(static_cast<long double>(keisan::norm<double>(saf)), norm_ref,
                 0.0L, 1e-9L, "norm<double>(float)");
    expect_close(static_cast<long double>(keisan::norm_l2_squared<double>(saf)), sq,
                 0.0L, 1e-9L, "norm_l2_squared<double>(float)");
    expect_close(static_cast<long double>(keisan::norm_l1<double>(saf)), abs_sum,
                 0.0L, 1e-9L, "norm_l1<double>(float)");
    expect_close(static_cast<long double>(keisan::norm_l2_parallel<double>(saf)), norm_ref,
                 0.0L, 1e-9L, "norm_l2_parallel<double>(float)");
    expect_close(static_cast<long double>(keisan::norm_l1_parallel<double>(saf)), abs_sum,
                 0.0L, 1e-9L, "norm_l1_parallel<double>(float)");

    std::array<int, 4> ii = {1, -2, 3, -4};
    expect_close(static_cast<long double>(keisan::sum<double>(ii)), -2.0L,
                 1e-12L, 0.0L, "sum<double>(int)");
}

TEST(ReduceContract, NanInfContract) {
    KEISAN_CONTRACT("reduce.nan_inf.contract");

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double ninf = -inf;
    std::array<double, 4> v_nan = {1.0, qnan, 3.0, 4.0};
    std::array<double, 4> v_inf = {1.0, inf, 3.0, -2.0};
    std::array<double, 4> v_ninf = {1.0, ninf, 3.0, -2.0};
    std::array<double, 4> v_pos = {1.0, 2.0, 3.0, 4.0};
    std::array<double, 4> v_zero = {0.0, 0.0, 0.0, 0.0};
    const std::span<const double> sn(v_nan);
    const std::span<const double> si(v_inf);
    const std::span<const double> sni(v_ninf);
    const std::span<const double> sp(v_pos);
    const std::span<const double> sz(v_zero);

    EXPECT_TRUE(std::isnan(keisan::sum(sn)));
    EXPECT_TRUE(std::isnan(keisan::sum(sn, ReductionPolicy::REPRODUCIBLE)));
    EXPECT_TRUE(std::isnan(keisan::sum(sn, ReductionPolicy::COMPENSATED)));
    EXPECT_TRUE(std::isnan(keisan::sum_reproducible(sn)));
    EXPECT_TRUE(std::isnan(keisan::sum_compensated(sn)));
    EXPECT_TRUE(std::isnan(keisan::sum_deterministic(sn)));
    EXPECT_TRUE(std::isnan(keisan::sum_parallel(sn, ReductionPolicy::FAST)));
    EXPECT_TRUE(std::isnan(keisan::sum_parallel(sn, ReductionPolicy::REPRODUCIBLE)));
    EXPECT_TRUE(std::isnan(keisan::sum_parallel(sn, ReductionPolicy::COMPENSATED)));
    EXPECT_TRUE(std::isnan(keisan::dot(sn, sp)));
    EXPECT_TRUE(std::isnan(keisan::dot_reproducible(sn, sp)));
    EXPECT_TRUE(std::isnan(keisan::dot_compensated(sn, sp)));
    EXPECT_TRUE(std::isnan(keisan::dot_conj(sn, sp)));
    EXPECT_TRUE(std::isnan(keisan::dot_conj_compensated(sn, sp)));
    EXPECT_TRUE(std::isnan((sn | sp)));
    EXPECT_TRUE(std::isnan(keisan::norm_l2(sn)));
    EXPECT_TRUE(std::isnan(keisan::norm_l2(sn, ReductionPolicy::REPRODUCIBLE)));
    EXPECT_TRUE(std::isnan(keisan::norm_l2_squared(sn)));
    EXPECT_TRUE(std::isnan(keisan::norm_l1(sn)));
    EXPECT_TRUE(std::isnan(keisan::norm_l1(sn, ReductionPolicy::REPRODUCIBLE)));
    EXPECT_TRUE(std::isnan(keisan::norm_inf(sn)));
    EXPECT_TRUE(std::isnan(keisan::norm_inf_parallel(sn)));
    EXPECT_TRUE(std::isnan(keisan::reduce_min(sn)));
    EXPECT_TRUE(std::isnan(keisan::reduce_max(sn)));

    EXPECT_TRUE(std::isinf(keisan::sum(si)));
    EXPECT_TRUE(std::isinf(keisan::sum(sni)));
    EXPECT_TRUE(std::isinf(keisan::sum_reproducible(si)));
    EXPECT_TRUE(std::isinf(keisan::sum_compensated(si)));
    EXPECT_TRUE(std::isinf(keisan::dot(si, sp)));
    EXPECT_TRUE(std::isinf(keisan::dot_conj(si, sp)));
    EXPECT_TRUE(std::isinf(keisan::dot_compensated(si, sp)));
    EXPECT_TRUE(std::isinf(keisan::norm_l2(si)));
    EXPECT_TRUE(std::isinf(keisan::norm_l2_squared(si)));
    EXPECT_TRUE(std::isinf(keisan::norm_l1(si)));
    EXPECT_TRUE(std::isinf(keisan::norm_inf(si)));
    EXPECT_TRUE(std::isnan(keisan::dot(si, sz)));
    EXPECT_TRUE(std::isinf(keisan::dot(si, sni)));
    std::array<double, 3> mixed_inf_a = {1.0, inf, 2.0};
    std::array<double, 3> mixed_inf_b = {1.0, 1.0, ninf};
    EXPECT_TRUE(std::isnan(keisan::dot(mixed_inf_a, mixed_inf_b)));
    std::array<double, 2> opposite_inf = {inf, ninf};
    EXPECT_TRUE(std::isnan(keisan::sum(opposite_inf)));

    const float qnan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();
    std::array<float, 4> f_nan = {1.0f, qnan_f, 3.0f, 4.0f};
    std::array<float, 4> f_inf = {1.0f, inf_f, 3.0f, 4.0f};
    EXPECT_TRUE(std::isnan(keisan::sum(f_nan)));
    EXPECT_TRUE(std::isnan(keisan::norm_l2(f_nan)));
    EXPECT_TRUE(std::isinf(keisan::sum(f_inf)));
    EXPECT_TRUE(std::isinf(keisan::norm_inf(f_inf)));
}

TEST(ReduceContract, NormEdgeScales) {
    KEISAN_CONTRACT("reduce.norm.edge_scales");

    const double dm_d = std::numeric_limits<double>::denorm_min();
    const float dm_f = std::numeric_limits<float>::denorm_min();
    const long double sub_d_expected = 5.0L * static_cast<long double>(dm_d);
    const long double sub_f_expected = 5.0L * static_cast<long double>(dm_f);

    std::array<double, 3> huge_d = {3e200, 4e200, 0.0};
    std::array<double, 3> tiny_d = {3e-200, 4e-200, 0.0};
    std::array<double, 3> sub_d = {3.0 * dm_d, 4.0 * dm_d, 0.0};
    std::array<double, 3> zero_d = {0.0, -0.0, 0.0};
    std::array<float, 3> huge_f = {3e25f, 4e25f, 0.0f};
    std::array<float, 3> tiny_f = {3e-25f, 4e-25f, 0.0f};
    std::array<float, 3> sub_f = {3.0f * dm_f, 4.0f * dm_f, 0.0f};
    std::array<std::complex<double>, 2> huge_c = {
        std::complex<double>(3e200, 4e200), std::complex<double>(0.0, 0.0)};
    std::array<std::complex<double>, 2> tiny_c = {
        std::complex<double>(3e-200, 4e-200), std::complex<double>(0.0, 0.0)};

    const long double r_d = 1e-12L;
    const long double r_f = 1e-5L;
    expect_close(static_cast<long double>(keisan::norm_l2(huge_d)), 5e200L, 0.0L, r_d,
                 "double huge norm_l2");
    expect_close(static_cast<long double>(keisan::norm_l2_parallel(huge_d)), 5e200L, 0.0L, r_d,
                 "double huge norm_l2_parallel");
    expect_close(static_cast<long double>(keisan::norm_l1(huge_d)), 7e200L, 0.0L, r_d,
                 "double huge norm_l1");
    expect_close(static_cast<long double>(keisan::norm_inf(huge_d)), 4e200L, 0.0L, r_d,
                 "double huge norm_inf");
    expect_close(static_cast<long double>(keisan::norm_l2(tiny_d)), 5e-200L, 0.0L, r_d,
                 "double tiny norm_l2");
    expect_close(static_cast<long double>(keisan::norm_l1(tiny_d)), 7e-200L, 0.0L, r_d,
                 "double tiny norm_l1");
    expect_close(static_cast<long double>(keisan::norm_inf(tiny_d)), 4e-200L, 0.0L, r_d,
                 "double tiny norm_inf");
    expect_close(static_cast<long double>(keisan::norm_l2(sub_d)), sub_d_expected, 0.0L, r_d,
                 "double subnormal norm_l2");
    expect_close(static_cast<long double>(keisan::norm_l1(sub_d)), 7.0L * dm_d, 0.0L, r_d,
                 "double subnormal norm_l1");
    expect_close(static_cast<long double>(keisan::norm_inf(sub_d)), 4.0L * dm_d, 0.0L, r_d,
                 "double subnormal norm_inf");
    EXPECT_EQ(keisan::norm_l2(zero_d), 0.0);
    EXPECT_EQ(keisan::norm_l1(zero_d), 0.0);
    EXPECT_EQ(keisan::norm_inf(zero_d), 0.0);

    expect_close(static_cast<long double>(keisan::norm_l2(huge_f)), 5e25L, 0.0L, r_f,
                 "float huge norm_l2");
    expect_close(static_cast<long double>(keisan::norm_l2_parallel(huge_f)), 5e25L, 0.0L, r_f,
                 "float huge norm_l2_parallel");
    expect_close(static_cast<long double>(keisan::norm_l1(huge_f)), 7e25L, 0.0L, r_f,
                 "float huge norm_l1");
    expect_close(static_cast<long double>(keisan::norm_inf(huge_f)), 4e25L, 0.0L, r_f,
                 "float huge norm_inf");
    expect_close(static_cast<long double>(keisan::norm_l2(tiny_f)), 5e-25L, 0.0L, r_f,
                 "float tiny norm_l2");
    expect_close(static_cast<long double>(keisan::norm_l1(tiny_f)), 7e-25L, 0.0L, r_f,
                 "float tiny norm_l1");
    expect_close(static_cast<long double>(keisan::norm_l2(sub_f)), sub_f_expected, 0.0L, r_f,
                 "float subnormal norm_l2");
    expect_close(static_cast<long double>(keisan::norm_l1(sub_f)), 7.0L * dm_f, 0.0L, r_f,
                 "float subnormal norm_l1");
    expect_close(static_cast<long double>(keisan::norm_inf(sub_f)), 4.0L * dm_f, 0.0L, r_f,
                 "float subnormal norm_inf");

    expect_close(static_cast<long double>(keisan::norm_l2(huge_c)), 5e200L, 0.0L, r_d,
                 "complex double huge norm_l2");
    expect_close(static_cast<long double>(keisan::norm_l1(huge_c)), 5e200L, 0.0L, r_d,
                 "complex double huge norm_l1");
    expect_close(static_cast<long double>(keisan::norm_inf(huge_c)), 5e200L, 0.0L, r_d,
                 "complex double huge norm_inf");
    expect_close(static_cast<long double>(keisan::norm_l2(tiny_c)), 5e-200L, 0.0L, r_d,
                 "complex double tiny norm_l2");

    std::array<double, 0> empty{};
    EXPECT_EQ(keisan::norm_l2(empty), 0.0);
    EXPECT_EQ(keisan::norm_l2_squared(empty), 0.0);
    EXPECT_EQ(keisan::norm_l1(empty), 0.0);
    EXPECT_EQ(keisan::norm_inf(empty), 0.0);
}

TEST(ReduceContract, NormPolicies) {
    KEISAN_CONTRACT("reduce.norm.policies");

    constexpr std::size_t kMax = 1025;
    std::array<double, kMax> ad{};
    std::array<float, kMax> af{};
    fill_det(std::span<double>(ad), 0x9100ULL);
    fill_det(std::span<float>(af), 0x9200ULL);
    for (std::size_t n : {0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 513, 1025}) {
        check_norm_policies<double>(std::span<const double>(ad.data(), n));
        check_norm_policies<float>(std::span<const float>(af.data(), n));
    }
}

TEST(ReduceContract, NormInfPolicies) {
    KEISAN_CONTRACT("reduce.norm_inf.policies");

    constexpr std::size_t kMax = 1025;
    std::array<double, kMax> ad{};
    std::array<float, kMax> af{};
    fill_det(std::span<double>(ad), 0xA100ULL);
    fill_det(std::span<float>(af), 0xA200ULL);
    for (std::size_t n : {0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 513, 1025}) {
        check_norm_inf_policies<double>(std::span<const double>(ad.data(), n));
        check_norm_inf_policies<float>(std::span<const float>(af.data(), n));
    }
    std::array<int, 4> ii = {-3, 7, -9, 2};
    EXPECT_EQ(keisan::norm_inf(ii), 9.0);
    EXPECT_EQ(keisan::norm_inf_parallel(ii), 9.0);
    std::array<double, 0> empty{};
    EXPECT_EQ(keisan::norm_inf(empty), 0.0);
    EXPECT_EQ(keisan::norm_inf_parallel(empty), 0.0);
}

TEST(ReduceContract, NormL1Policies) {
    KEISAN_CONTRACT("reduce.norm_l1.policies");

    constexpr std::size_t kMax = 1025;
    std::array<double, kMax> ad{};
    std::array<float, kMax> af{};
    fill_det(std::span<double>(ad), 0xB100ULL);
    fill_det(std::span<float>(af), 0xB200ULL);
    for (std::size_t n : {0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 513, 1025}) {
        check_norm_l1_policies<double>(std::span<const double>(ad.data(), n));
        check_norm_l1_policies<float>(std::span<const float>(af.data(), n));
    }
    std::array<int, 4> ii = {-3, 7, -9, 2};
    EXPECT_EQ(keisan::norm_l1(ii), 21.0);
    EXPECT_EQ(keisan::norm_l1_parallel(ii), 21.0);
    std::array<double, 0> empty{};
    EXPECT_EQ(keisan::norm_l1(empty), 0.0);
    EXPECT_EQ(keisan::norm_l1_parallel(empty), 0.0);
}

TEST(ReduceContract, ParallelDeterminism) {
    KEISAN_CONTRACT("reduce.parallel.determinism");
    check_large_parallel<double>();
    check_large_parallel<float>();
}

TEST(ReduceContract, ReproducibleDeterminism) {
    KEISAN_CONTRACT("reduce.reproducible.determinism");

    constexpr std::size_t kMax = 2049;
    std::array<double, kMax> ad{};
    std::array<double, kMax> bd{};
    std::array<float, kMax> af{};
    std::array<float, kMax> bf{};
    fill_det(std::span<double>(ad), 0xC100ULL);
    fill_det(std::span<double>(bd), 0xC200ULL);
    fill_det(std::span<float>(af), 0xC300ULL);
    fill_det(std::span<float>(bf), 0xC400ULL);
    for (std::size_t n : {0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 511, 512, 513,
                          1023, 1024, 1025, 2048, 2049}) {
        check_reproducible_for_size<double>(
            std::span<const double>(ad.data(), n), std::span<const double>(bd.data(), n));
        check_reproducible_for_size<float>(
            std::span<const float>(af.data(), n), std::span<const float>(bf.data(), n));
    }
}

TEST(ReduceContract, RoundoffExpectedBound) {
    KEISAN_CONTRACT("reduce.roundoff.expected_bound");
    check_roundoff_bounds<double>();
    check_roundoff_bounds<float>();
}

TEST(ReduceContract, SimdTailsReference) {
    KEISAN_CONTRACT("reduce.simd_tails.reference");
    check_real_tails<double>();
    check_real_tails<float>();

    std::array<double, 33> d{};
    fill_det(std::span<double>(d), 0xD100ULL);
    double sink = 0.0;
    {
        ZeroMallocGuard guard("reduce_contract_stack_no_malloc");
        for (std::size_t n = 1; n <= 33; ++n) {
            sink += keisan::sum(std::span<const double>(d.data(), n));
        }
    }
    EXPECT_TRUE(std::isfinite(sink));
}

TEST(ReduceContract, SumPolicies) {
    KEISAN_CONTRACT("reduce.sum.policies");

    constexpr std::size_t kMax = 1025;
    std::array<double, kMax> ad{};
    std::array<double, kMax> bd{};
    std::array<float, kMax> af{};
    std::array<float, kMax> bf{};
    fill_det(std::span<double>(ad), 0xE100ULL);
    fill_det(std::span<double>(bd), 0xE200ULL);
    fill_det(std::span<float>(af), 0xE300ULL);
    fill_det(std::span<float>(bf), 0xE400ULL);
    for (std::size_t n : {0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 511, 512, 513, 1025}) {
        check_sum_policies_for_size<double>(
            std::span<const double>(ad.data(), n), std::span<const double>(bd.data(), n));
        check_sum_policies_for_size<float>(
            std::span<const float>(af.data(), n), std::span<const float>(bf.data(), n));
    }
}

TEST(ReduceContract, SumReproducible) {
    KEISAN_CONTRACT("reduce.sum.reproducible");

    constexpr std::size_t kMax = 2049;
    std::array<double, kMax> ad{};
    std::array<double, kMax> bd{};
    std::array<float, kMax> af{};
    std::array<float, kMax> bf{};
    fill_det(std::span<double>(ad), 0xF100ULL);
    fill_det(std::span<double>(bd), 0xF200ULL);
    fill_det(std::span<float>(af), 0xF300ULL);
    fill_det(std::span<float>(bf), 0xF400ULL);
    for (std::size_t n : {0, 1, 2, 3, 7, 8, 15, 16, 17, 31, 32, 33, 511, 512, 513,
                          1023, 1024, 1025, 2048, 2049}) {
        check_reproducible_for_size<double>(
            std::span<const double>(ad.data(), n), std::span<const double>(bd.data(), n));
        check_reproducible_for_size<float>(
            std::span<const float>(af.data(), n), std::span<const float>(bf.data(), n));
    }
}

TEST(ReduceContract, ValidationNonFinite) {
    KEISAN_CONTRACT("reduce.validation.non_finite");

    std::array<double, 4> a = {1.0, 2.0, 3.0, 4.0};
    std::array<double, 5> b = {1.0, 2.0, 3.0, 4.0, 5.0};
    const std::span<const double> sa(a);
    const std::span<const double> sb(b);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((void)keisan::dot(sa, sb), std::invalid_argument);
    EXPECT_THROW((void)keisan::dot_reproducible(sa, sb), std::invalid_argument);
    EXPECT_THROW((void)keisan::dot_parallel(sa, sb), std::invalid_argument);
    EXPECT_THROW((void)keisan::dot_conj(sa, sb), std::invalid_argument);
    std::array<double, 0> empty{};
    EXPECT_THROW((void)keisan::reduce_min(empty), std::invalid_argument);
    EXPECT_THROW((void)keisan::reduce_max(empty), std::invalid_argument);
    std::array<double, 4> dst{};
    EXPECT_THROW(keisan::assign_parallel(std::span<double>(dst), sb), std::invalid_argument);
#elif defined(KEISAN_NO_CHECKS)
    EXPECT_DOUBLE_EQ(keisan::sum(sa), 10.0);
#else
    (void)sa;
    (void)sb;
#endif

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::array<double, 3> nan_vec = {1.0, qnan, 3.0};
    std::array<double, 3> inf_vec = {1.0, inf, 3.0};
    EXPECT_TRUE(std::isnan(keisan::sum(nan_vec)));
    EXPECT_TRUE(std::isnan(keisan::sum_compensated(nan_vec)));
    EXPECT_TRUE(std::isnan(keisan::norm_l1(nan_vec)));
    EXPECT_TRUE(std::isnan(keisan::norm_inf(nan_vec)));
    EXPECT_TRUE(std::isinf(keisan::sum(inf_vec)));
    EXPECT_TRUE(std::isinf(keisan::norm_l2(inf_vec)));
    EXPECT_TRUE(std::isnan(keisan::reduce_min(nan_vec)));
    EXPECT_TRUE(std::isnan(keisan::reduce_max(nan_vec)));
}

TEST(ReduceContract, ComplexIntMinParallelNormRegression) {
    KEISAN_CONTRACT("reduce.norm.edge_scales");

    // Regression (kmem-kreduce BUG-1): MaxAbsCompTransform::eval must not call
    // std::abs(int) on INT_MIN before widening to double in norm_l2_parallel.
    constexpr std::size_t n = 131072;
    std::vector<std::complex<int>> v(n, std::complex<int>{0, 0});
    v[0] = std::complex<int>{std::numeric_limits<int>::min(), 0};
    v[1] = std::complex<int>{0, std::numeric_limits<int>::min()};
    const double expected = std::sqrt(2.0) * 2147483648.0;
    const double got = keisan::norm_l2_parallel(v);
    EXPECT_TRUE(std::isfinite(got));
    EXPECT_NEAR(got, expected, expected * 1e-12);
}

TEST(ReduceContract, ComplexNanSubnormalAndFp32Swallowing) {
    KEISAN_CONTRACT(
        "reduce.nan_inf.contract",
        "reduce.norm.edge_scales",
        "reduce.sum.reproducible"
    );

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    std::vector<std::complex<double>> vec_nan(11, {1.0, 2.0});
    vec_nan[1] = {qnan, 3.0};
    EXPECT_TRUE(std::isnan(keisan::norm_inf(vec_nan)));
    EXPECT_TRUE(std::isnan(keisan::norm_l1(vec_nan)));

    std::vector<std::complex<double>> vec_inf(11, {1.0, 2.0});
    vec_inf[2] = {inf, qnan};
    EXPECT_TRUE(std::isinf(keisan::norm_inf(vec_inf)));

    std::vector<std::complex<double>> vec_l2_nan(8, {0.0, 0.0});
    vec_l2_nan[3] = {qnan, 0.0};
    EXPECT_TRUE(std::isnan(keisan::norm_l2(vec_l2_nan)));

    // Subnormal norm_l2 & norm_l2_parallel (real & complex) must not overflow inv_scale.
    const std::vector<double> sub_r{1e-315, 1e-315};
    EXPECT_NEAR(keisan::norm_l2(sub_r), std::sqrt(2.0) * 1e-315, 1e-322);
    std::vector<double> sub_par(131072, 0.0);
    sub_par[0] = 1e-315;
    sub_par[131071] = 1e-315;
    EXPECT_NEAR(keisan::norm_l2_parallel(sub_par), std::sqrt(2.0) * 1e-315, 1e-322);
    const std::vector<std::complex<double>> sub_c{{1e-315, 0.0}, {0.0, 1e-315}};
    EXPECT_NEAR(keisan::norm_l2(sub_c), std::sqrt(2.0) * 1e-315, 1e-322);

    // FP32 swallowing regression: sum_reproducible preserves precision over naive sequential sum.
    constexpr std::size_t count = 100000;
    std::vector<float> data(count + 1, 0.01f);
    data[0] = 1000000.0f;
    const float naive_sum = keisan::sum_deterministic(data);
    const float repro_sum = keisan::sum_reproducible(data);
    EXPECT_FLOAT_EQ(naive_sum, 1000000.0f);
    EXPECT_GT(repro_sum, naive_sum);
}
