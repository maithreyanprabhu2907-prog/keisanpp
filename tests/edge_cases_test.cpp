#include <keisan/keisan.hpp>
#include "test_harness.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if !defined(NDEBUG) && defined(__unix__)
#include <csignal>
#include <cstdio>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {

template <typename T, typename U>
bool approx_eq(T a, U b, double atol = 1e-12, double rtol = 1e-12) {
    const double da = static_cast<double>(a);
    const double db = static_cast<double>(b);
    const double scale = std::max(std::abs(da), std::abs(db));
    return std::abs(da - db) <= atol + rtol * scale;
}

template <typename T>
bool bitwise_eq(T a, T b) {
    static_assert(std::is_trivially_copyable_v<T>);
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

// ============================================================================
// 1. Concepts, Type Traits, and Constexpr Evaluation
// ============================================================================

constexpr double test_constexpr_ops() {
    using namespace keisan;
    constexpr std::array<double, 4> a{1.0, 2.0, 3.0, 4.0};
    constexpr std::array<double, 4> b{5.0, 6.0, 7.0, 8.0};
    constexpr std::array<double, 4> c{-1.0, 0.5, -2.0, 3.0};

    auto expr = 2.0 * a + b - c;
    static_assert(SyclCompatible<decltype(expr)>);
    static_assert(is_sycl_compatible_v<decltype(expr)>);

    const double s = sum(expr);
    const double d = a | b;
    const double d2 = dot(a, b);
    const double nsq = norm_l2_squared(a);
    const double mn = reduce_min(c);
    const double mx = reduce_max(c);
    const double s_abs = sum(abs(c));
    const double s_fma = sum(fma(a, 2.0, b));
    const double s_clamp = sum(clamp(c, 0.0, 2.0));
    const double s_minmax = sum(min(a, 2.5)) + sum(max(a, 2.5));
    const double s_repro = sum(a, ReductionPolicy::REPRODUCIBLE);
    const double d_repro = dot(a, b, ReductionPolicy::REPRODUCIBLE);

    return s + d + d2 + nsq + mn + mx + s_abs + s_fma + s_clamp + s_minmax + s_repro + d_repro;
}

constexpr int test_constexpr_integral() {
    using namespace keisan;
    constexpr std::array<int, 5> a{1, 2, 3, 4, 5};
    constexpr std::array<int, 5> b{2, 2, 2, 2, 2};
    return sum(3 * a - b) + dot(a, b);
}

void test_complex_runtime() {
    using namespace keisan;
    std::vector<std::complex<double>> zd{{1.0, 2.0}, {3.0, 4.0}};
    std::vector<std::complex<double>> wd{{1.0, 0.0}, {0.0, 1.0}};
    std::vector<std::complex<double>> outd(2);
    {
        ZeroMallocGuard guard("complex_double_ops");
        outd <<= zd + wd;
        const auto dc = dot_conj(zd, wd);
        TEST_ASSERT(approx_eq(dc.real(), 5.0));
        TEST_ASSERT(approx_eq(dc.imag(), 1.0));
        TEST_ASSERT(approx_eq(norm_l2_squared(zd), 30.0));
        TEST_ASSERT(approx_eq(norm_l2(zd), std::sqrt(30.0)));
    }
    TEST_ASSERT(approx_eq(outd[0].real(), 2.0) && approx_eq(outd[0].imag(), 2.0));

    std::vector<std::complex<float>> zf{{1.0f, 2.0f}, {3.0f, 4.0f}};
    std::vector<std::complex<float>> wf{{1.0f, 0.0f}, {0.0f, 1.0f}};
    {
        ZeroMallocGuard guard("complex_float_ops");
        const auto dc = dot_conj(zf, wf);
        TEST_ASSERT(approx_eq(dc.real(), 5.0f, 1e-5));
        TEST_ASSERT(approx_eq(dc.imag(), 1.0f, 1e-5));
        TEST_ASSERT(approx_eq(norm_l2_squared(zf), 30.0f, 1e-5));
    }

    // Issue #26: Large finite complex division must not overflow denominator to +inf -> NaN
    {
        constexpr std::size_t n_d = 9; // covers SIMD lanes (width 4 under AVX2) + scalar tail
        std::vector<std::complex<double>> a_large(n_d, {1e200, 1e200});
        std::vector<std::complex<double>> b_large(n_d, {1e200, 1e200});
        std::vector<std::complex<double>> q_large(n_d);
        {
            ZeroMallocGuard guard("complex_double_large_div");
            q_large <<= a_large / b_large;
        }
        for (std::size_t i = 0; i < n_d; ++i) {
            TEST_ASSERT(std::isfinite(q_large[i].real()) && std::isfinite(q_large[i].imag()));
            TEST_ASSERT(approx_eq(q_large[i].real(), 1.0, 1e-12));
            TEST_ASSERT(approx_eq(q_large[i].imag(), 0.0, 1e-12));
        }

        // Test both |c| >= |d| and |c| < |d| branches of Smith's scaling
        std::vector<std::complex<double>> a_mix(n_d);
        std::vector<std::complex<double>> b_mix(n_d);
        std::vector<std::complex<double>> q_mix(n_d);
        for (std::size_t i = 0; i < n_d; ++i) {
            if (i % 2 == 0) {
                a_mix[i] = {1e200, -2e200};
                b_mix[i] = {1e200, 0.5e200}; // |c| > |d|, quotient = (0, -2)
            } else {
                a_mix[i] = {1e200, 2e200};
                b_mix[i] = {0.5e200, -1e200}; // |c| < |d|, quotient = (-1.2, 1.6)
            }
        }
        q_mix <<= a_mix / b_mix;
        for (std::size_t i = 0; i < n_d; ++i) {
            TEST_ASSERT(std::isfinite(q_mix[i].real()) && std::isfinite(q_mix[i].imag()));
            if (i % 2 == 0) {
                TEST_ASSERT(approx_eq(q_mix[i].real(), 0.0, 1e-12));
                TEST_ASSERT(approx_eq(q_mix[i].imag(), -2.0, 1e-12));
            } else {
                TEST_ASSERT(approx_eq(q_mix[i].real(), -1.2, 1e-12));
                TEST_ASSERT(approx_eq(q_mix[i].imag(), 1.6, 1e-12));
            }
        }

        // Float complex large finite inputs (1e25^2 > FLT_MAX)
        constexpr std::size_t n_f = 17; // covers SIMD lanes (width 8 under AVX2) + scalar tail
        std::vector<std::complex<float>> af_large(n_f, {1e25f, 1e25f});
        std::vector<std::complex<float>> bf_large(n_f, {1e25f, 1e25f});
        std::vector<std::complex<float>> qf_large(n_f);
        {
            ZeroMallocGuard guard("complex_float_large_div");
            qf_large <<= af_large / bf_large;
        }
        for (std::size_t i = 0; i < n_f; ++i) {
            TEST_ASSERT(std::isfinite(qf_large[i].real()) && std::isfinite(qf_large[i].imag()));
            TEST_ASSERT(approx_eq(qf_large[i].real(), 1.0f, 1e-5));
            TEST_ASSERT(approx_eq(qf_large[i].imag(), 0.0f, 1e-5));
        }
    }
}

void test_concepts_and_constexpr() {
    using namespace keisan;

    // Positive concept checks
    static_assert(Scalar<float>);
    static_assert(Scalar<double>);
    static_assert(Scalar<int>);
    static_assert(Scalar<std::int64_t>);
    static_assert(Scalar<std::complex<float>>);
    static_assert(Scalar<std::complex<double>>);

    // Negative concept checks
    static_assert(!Scalar<bool>);
    static_assert(!Scalar<std::string>);
    static_assert(!NumericVector<std::vector<bool>>);
    static_assert(!NumericVector<std::string>);
    static_assert(!VectorExpression<std::vector<double>>);

    // NumericVector & VectorOperand checks
    static_assert(NumericVector<std::vector<double>>);
    static_assert(NumericVector<aligned_vector<float>>);
    static_assert(NumericVector<std::span<double>>);
    static_assert(NumericVector<std::span<const float>>);
    static_assert(NumericVector<std::array<int, 4>>);
    static_assert(NumericVector<StridedSpan<double>>);
    static_assert(NumericVector<StridedSpan<const double>>);

    static_assert(std::is_same_v<real_of_t<std::complex<double>>, double>);
    static_assert(std::is_same_v<real_of_t<std::complex<float>>, float>);
    static_assert(std::is_same_v<real_of_t<double>, double>);

    // Constexpr evaluation checks
    constexpr double ce_res = test_constexpr_ops();
    // 381.0 - (linf=3.0 + l1=6.5) = 371.5
    static_assert(ce_res == 371.5);

    constexpr int ce_int = test_constexpr_integral();
    // sum(3*a - b) = 3*15 - 10 = 35; dot(a, b) = 30 -> 65
    static_assert(ce_int == 65);
}

// ============================================================================
// 2. Empty (Size-0) and Tail Sizes (1, 3, 7, 15, 31, 37, 64, 1023)
// ============================================================================

template <typename T>
void test_sizes_for_type() {
    using namespace keisan;
    const std::vector<std::size_t> sizes = {0, 1, 3, 7, 15, 31, 37, 64, 511, 512, 513, 1023};

    for (std::size_t n : sizes) {
        std::vector<T> a(n), b(n), out(n, T{0});
        aligned_vector<T> aa(n), ab(n), aout(n, T{0});

        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<T>(i % 13) + T{1};
            b[i] = static_cast<T>((i * 3) % 11) + T{2};
            aa[i] = a[i];
            ab[i] = b[i];
        }

        // Expression evaluation & compound ops (ZeroMallocGuard)
        {
            ZeroMallocGuard guard("sizes_expr_eval");
            out <<= T{2} * a + b;
            aout <<= T{2} * aa + ab;
            assign(out, T{2} * a + b);
            assign_stream(aout, T{2} * aa + ab);
            assign_parallel(out, T{2} * a + b);
        }

        constexpr double atol = std::is_same_v<T, float> ? 1e-5 : 1e-11;
        constexpr double rtol = std::is_same_v<T, float> ? 1e-5 : 1e-11;

        for (std::size_t i = 0; i < n; ++i) {
            const T expected = T{2} * a[i] + b[i];
            TEST_ASSERT(approx_eq(out[i], expected, atol, rtol));
            TEST_ASSERT(approx_eq(aout[i], expected, atol, rtol));
        }

        // Reference reductions
        double ref_sum = 0.0;
        double ref_dot = 0.0;
        double ref_l1 = 0.0;
        double ref_linf = 0.0;
        T ref_min = n > 0 ? a[0] : std::numeric_limits<T>::max();
        T ref_max = n > 0 ? a[0] : std::numeric_limits<T>::lowest();
        for (std::size_t i = 0; i < n; ++i) {
            ref_sum += static_cast<double>(a[i]);
            ref_dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
            ref_l1 += std::abs(static_cast<double>(a[i]));
            ref_linf = std::max(ref_linf, std::abs(static_cast<double>(a[i])));
            ref_min = std::min(ref_min, a[i]);
            ref_max = std::max(ref_max, a[i]);
        }

        {
            ZeroMallocGuard guard("sizes_reductions");
            TEST_ASSERT(approx_eq(sum(a), ref_sum, atol, rtol));
            TEST_ASSERT(approx_eq(sum(a, ReductionPolicy::REPRODUCIBLE), ref_sum, atol, rtol));
            TEST_ASSERT(approx_eq(sum_deterministic(a), ref_sum, atol, rtol));
            TEST_ASSERT(approx_eq(sum_parallel(a), ref_sum, atol, rtol));

            TEST_ASSERT(approx_eq(dot(a, b), ref_dot, atol, rtol));
            TEST_ASSERT(approx_eq(dot(a, b, ReductionPolicy::REPRODUCIBLE), ref_dot, atol, rtol));
            TEST_ASSERT(approx_eq(dot_deterministic(a, b), ref_dot, atol, rtol));
            TEST_ASSERT(approx_eq(dot_parallel(a, b), ref_dot, atol, rtol));

            TEST_ASSERT(approx_eq(norm_l2_squared(a), static_cast<double>(dot(a, a)), atol, rtol));
            TEST_ASSERT(approx_eq(norm_l2(a), std::sqrt(static_cast<double>(dot(a, a))), atol, rtol));
            TEST_ASSERT(approx_eq(norm_l1(a), ref_l1, atol, rtol));
            TEST_ASSERT(approx_eq(norm_inf(a), ref_linf, atol, rtol));

            if (n > 0) {
                TEST_ASSERT(approx_eq(reduce_min(a), ref_min, atol, rtol));
                TEST_ASSERT(approx_eq(reduce_max(a), ref_max, atol, rtol));
            }
        }
#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
        if (n == 0) {
            bool threw_min = false;
            try { (void)reduce_min(a); } catch (const std::invalid_argument&) { threw_min = true; }
            TEST_ASSERT(threw_min);

            bool threw_max = false;
            try { (void)reduce_max(a); } catch (const std::invalid_argument&) { threw_max = true; }
            TEST_ASSERT(threw_max);
        }
#endif
    }
}

void test_integral_types() {
    using namespace keisan;
    const std::vector<std::size_t> sizes = {0, 1, 7, 15, 37, 64};
    for (std::size_t n : sizes) {
        std::vector<int> a(n), b(n), out(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<int>(i) - 10;
            b[i] = static_cast<int>(i % 5) + 1;
        }
        {
            ZeroMallocGuard guard("integral_ops");
            out <<= 3 * a + b;
            out += 2;
            out -= b;
        }
        for (std::size_t i = 0; i < n; ++i) {
            TEST_ASSERT(out[i] == 3 * a[i] + 2);
        }
        int expected_sum = 0;
        int expected_dot = 0;
        for (std::size_t i = 0; i < n; ++i) {
            expected_sum += a[i];
            expected_dot += a[i] * b[i];
        }
        TEST_ASSERT(sum(a) == expected_sum);
        TEST_ASSERT(dot(a, b) == expected_dot);
    }
}

// ============================================================================
// 3. StridedSpan, std::array, std::span Interop & Aliasing
// ============================================================================

void test_strided_span_and_views() {
    using namespace keisan;

    // Empty StridedSpan
    {
        StridedSpan<double> empty_ss(nullptr, 0, 3);
        TEST_ASSERT(empty_ss.empty());
        TEST_ASSERT(empty_ss.size() == 0);
        TEST_ASSERT(sum(empty_ss) == 0.0);
        TEST_ASSERT(dot(empty_ss, empty_ss) == 0.0);

        double dummy = 0.0;
        StridedSpan<double> empty_zero_stride(&dummy, 0, 0);
        TEST_ASSERT(empty_zero_stride.end() - empty_zero_stride.begin() == 0);
        StridedSpan<double> empty_null_zero(nullptr, 0, 0);
        TEST_ASSERT(empty_null_zero.end() - empty_null_zero.begin() == 0);
    }

    // Interleaved AoS data: [x, y, z]
    const std::size_t n = 37;
    std::vector<double> aos(n * 3);
    for (std::size_t i = 0; i < n; ++i) {
        aos[i * 3 + 0] = static_cast<double>(i) + 1.0;
        aos[i * 3 + 1] = static_cast<double>(i) * 2.0 - 5.0;
        aos[i * 3 + 2] = 0.5;
    }

    StridedSpan<double> x_view(aos.data(), n, 3);
    StridedSpan<double> y_view(aos.data() + 1, n, 3);
    StridedSpan<const double> x_cview(aos.data(), n, 3);
    TEST_ASSERT(approx_eq(x_cview[0], 1.0));
    std::vector<double> dense(n, 3.0);
    std::vector<double> out(n, 0.0);

    {
        ZeroMallocGuard guard("strided_span_expressions");
        out <<= 2.0 * x_view + y_view - dense;
        const double s = sum(x_view);
        const double sr = sum(x_view, ReductionPolicy::REPRODUCIBLE);
        const double d = dot(x_view, y_view);
        const double dr = dot(x_view, y_view, ReductionPolicy::REPRODUCIBLE);
        const double linf = norm_inf(y_view);
        const double l1_x = norm_l1(x_cview);
        const double l1_y = norm_l1(y_view);
        double ref_l1_x = 0.0;
        double ref_l1_y = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            ref_l1_x += std::abs(aos[i * 3 + 0]);
            ref_l1_y += std::abs(aos[i * 3 + 1]);
        }
        TEST_ASSERT(approx_eq(s, sr, 1e-12));
        TEST_ASSERT(approx_eq(d, dr, 1e-10));
        TEST_ASSERT(linf > 0.0);
        TEST_ASSERT(approx_eq(l1_x, ref_l1_x, 1e-12));
        TEST_ASSERT(approx_eq(l1_y, ref_l1_y, 1e-12));
    }

    // StridedSpan<const float> norm_l1
    {
        std::vector<float> faos(n * 2);
        double ref_l1_f = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            faos[i * 2] = static_cast<float>(i) * 1.5f - 10.0f;
            faos[i * 2 + 1] = 0.25f;
            ref_l1_f += std::abs(static_cast<double>(faos[i * 2]));
        }
        StridedSpan<const float> fcview(faos.data(), n, 2);
        ZeroMallocGuard guard("strided_span_const_float_norm_l1");
        TEST_ASSERT(approx_eq(norm_l1(fcview), ref_l1_f, 1e-4));
    }

    for (std::size_t i = 0; i < n; ++i) {
        const double expected = 2.0 * aos[i * 3] + aos[i * 3 + 1] - 3.0;
        TEST_ASSERT(approx_eq(out[i], expected));
    }

    // std::array & std::span compound ops + self-aliasing
    {
        std::array<double, 4> arr{1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> rhs{0.5, 1.5, 2.5, 3.5};
        std::vector<double> sp_buf{10.0, 20.0, 30.0, 40.0};
        std::span<double> sp(sp_buf);

        ZeroMallocGuard guard("array_span_compound");
        arr <<= 2.0 * arr + rhs;
        arr += arr;
        arr -= 1.0;
        arr *= 0.5;
        arr /= 1.0;

        sp <<= arr;
        sp <<= arr + 1.0;
        sp += arr;
        sp -= 2.0;
        sp *= 2.0;
        sp /= 4.0;

        for (std::size_t i = 0; i < 4; ++i) {
            const double orig = static_cast<double>(i + 1);
            const double expected_arr = (2.0 * (2.0 * orig + rhs[i]) - 1.0) * 0.5;
            TEST_ASSERT(approx_eq(arr[i], expected_arr));
            TEST_ASSERT(approx_eq(sp[i], (expected_arr * 2.0 - 1.0) * 0.5));
        }
    }
}

// ============================================================================
// 4. DG Kernels: Edge Cases, Tail Sizes, In-Place, & Error Handling
// ============================================================================

void test_dg_kernels_edge_cases() {
    using namespace keisan;

    // matvec_static & matvec_transposed_static: aliasing
    {
        constexpr std::size_t M = 4;
        double A[M * M] = {
            1.0, 2.0, 0.0, -1.0,
            0.5, 1.5, 2.0,  0.0,
            -1.0, 0.0, 3.0, 1.0,
            2.0, -0.5, 1.0, 4.0
        };
        double buf[M + 2] = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        double ref[M];
        for (std::size_t c = 0; c < M; ++c) {
            double s = 0.0;
            for (std::size_t r = 0; r < M; ++r) s += A[r * M + c] * buf[r];
            ref[c] = s;
        }
        // dst == src + 1 for matvec_transposed_static
        matvec_transposed_static<M, M>(A, buf, buf + 1);
        for (std::size_t c = 0; c < M; ++c) {
            TEST_ASSERT(approx_eq(buf[c + 1], ref[c]));
        }
    }

    // solve_4x4_batched_soa: size 0, tail sizes (1, 3, 7, 15, 31, 37, 64), float & double, in-place (x == b)
    for (std::size_t E : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{7},
                          std::size_t{15}, std::size_t{31}, std::size_t{37}, std::size_t{64}}) {
        std::vector<double> A16(16 * E), b(4 * E);
        std::vector<const double*> Ap(16), bp(4);
        std::vector<double*> xp_inplace(4);
        for (std::size_t i = 0; i < 16; ++i) Ap[i] = A16.data() + i * E;
        for (std::size_t i = 0; i < 4; ++i) {
            bp[i] = b.data() + i * E;
            xp_inplace[i] = b.data() + i * E; // in-place x == b
        }

        for (std::size_t e = 0; e < E; ++e) {
            // Diagonally dominant 4x4 system with known solution x = [1, 2, 3, 4]
            const double x_true[4] = {1.0, 2.0, 3.0, 4.0};
            for (int r = 0; r < 4; ++r) {
                double rhs = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const double val = (r == c ? 10.0 : 0.25) + 0.01 * static_cast<double>(e % 7 + r + c);
                    A16[(r * 4 + c) * E + e] = val;
                    rhs += val * x_true[c];
                }
                b[r * E + e] = rhs;
            }
        }

        solve_batched_soa<4>(Ap.data(), bp.data(), xp_inplace.data(), E);
        for (std::size_t e = 0; e < E; ++e) {
            for (int r = 0; r < 4; ++r) {
                TEST_ASSERT(approx_eq(b[r * E + e], static_cast<double>(r + 1), 1e-11));
            }
        }
    }

    // solve_batched_soa<N>: N in {2, 3, 4, 5, 6}, double & float, tail sizes, pivoting, in-place, singular
    auto run_solve_nxn = []<std::size_t N, typename T>() {
        const T tol = std::is_same_v<T, float> ? T{1e-4} : T{1e-10};
        for (std::size_t E : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{7},
                              std::size_t{15}, std::size_t{31}, std::size_t{37}, std::size_t{64}}) {
            std::vector<T> A(N * N * E, T{0}), b(N * E, T{0}), x(N * E, T{0});
            std::array<const T*, N * N> Ap{};
            std::array<const T*, N> bp{};
            std::array<T*, N> xp{}, xp_inplace{};
            for (std::size_t i = 0; i < N * N; ++i) Ap[i] = A.data() + i * E;
            for (std::size_t i = 0; i < N; ++i) {
                bp[i] = b.data() + i * E;
                xp[i] = x.data() + i * E;
                xp_inplace[i] = b.data() + i * E;
            }

            for (std::size_t e = 0; e < E; ++e) {
                for (std::size_t r = 0; r < N; ++r) {
                    T rhs{0};
                    for (std::size_t c = 0; c < N; ++c) {
                        // Shift pivot on odd elements to exercise branchless partial pivoting
                        const std::size_t rr = (e % 2 == 1 && N >= 2) ? ((r + 1) % N) : r;
                        const T val = (rr == c ? T{10} : T{0.25}) +
                                      T{0.01} * static_cast<T>(e % 7 + r + c);
                        A[(r * N + c) * E + e] = val;
                        rhs += val * static_cast<T>(c + 1);
                    }
                    b[r * E + e] = rhs;
                }
            }

            solve_batched_soa<N>(Ap.data(), bp.data(), xp.data(), E);
            for (std::size_t e = 0; e < E; ++e) {
                for (std::size_t r = 0; r < N; ++r) {
                    TEST_ASSERT(approx_eq(x[r * E + e], static_cast<T>(r + 1), tol));
                }
            }

            // In-place (x == b)
            solve_batched_soa<N>(Ap.data(), bp.data(), xp_inplace.data(), E);
            for (std::size_t e = 0; e < E; ++e) {
                for (std::size_t r = 0; r < N; ++r) {
                    TEST_ASSERT(approx_eq(b[r * E + e], static_cast<T>(r + 1), tol));
                }
            }
        }

#if !defined(KEISAN_NO_EXCEPTIONS)
        // Singular matrix check (both SIMD body at e=0 and tail at e=E-1)
        for (std::size_t E : {std::size_t{1}, std::size_t{9}}) {
            for (std::size_t bad_e : {std::size_t{0}, E - 1}) {
                std::vector<T> A_sing;
                A_sing.assign(N * N * E, T{0});
                std::vector<T> b_sing;
                b_sing.assign(N * E, T{1});
                std::vector<T> x_sing;
                x_sing.assign(N * E, T{0});
                std::array<const T*, N * N> Ap{};
                std::array<const T*, N> bp{};
                std::array<T*, N> xp{};
                for (std::size_t i = 0; i < N * N; ++i) Ap[i] = A_sing.data() + i * E;
                for (std::size_t i = 0; i < N; ++i) {
                    bp[i] = b_sing.data() + i * E;
                    xp[i] = x_sing.data() + i * E;
                }
                for (std::size_t e = 0; e < E; ++e) {
                    for (std::size_t r = 0; r < N; ++r) {
                        A_sing[(r * N + r) * E + e] = (e == bad_e && r == N - 1) ? T{0} : T{2};
                    }
                }
                bool threw = false;
                try {
                    solve_batched_soa<N>(Ap.data(), bp.data(), xp.data(), E);
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                TEST_ASSERT(threw);
            }
        }
#endif
    };

    run_solve_nxn.template operator()<2, double>();
    run_solve_nxn.template operator()<3, double>();
    run_solve_nxn.template operator()<4, double>();
    run_solve_nxn.template operator()<5, double>();
    run_solve_nxn.template operator()<6, double>();
    run_solve_nxn.template operator()<2, float>();
    run_solve_nxn.template operator()<3, float>();
    run_solve_nxn.template operator()<4, float>();
    run_solve_nxn.template operator()<5, float>();
    run_solve_nxn.template operator()<6, float>();

    // Scale-invariant singularity check for float:
    // 1) Small-scale well-conditioned (1e-8 * I) must succeed.
    // 2) O(1) numerically singular (pivot 1e-9 after elimination) must throw.
    {
        constexpr std::size_t E = 9; // exercises both SIMD body and scalar tail
        std::vector<float> A(4 * E, 0.0f), b(2 * E, 0.0f), x(2 * E, 0.0f);
        std::vector<const float*> Ap = {A.data(), A.data() + E, A.data() + 2 * E, A.data() + 3 * E};
        std::vector<const float*> bp = {b.data(), b.data() + E};
        std::vector<float*> xp = {x.data(), x.data() + E};
        for (std::size_t e = 0; e < E; ++e) {
            A[0 * E + e] = 1e-8f;
            A[3 * E + e] = 1e-8f;
            b[0 * E + e] = 2e-8f;
            b[1 * E + e] = 3e-8f;
        }
        solve_batched_soa<2>(Ap.data(), bp.data(), xp.data(), E);
        for (std::size_t e = 0; e < E; ++e) {
            TEST_ASSERT(approx_eq(x[0 * E + e], 2.0f, 1e-5f));
            TEST_ASSERT(approx_eq(x[1 * E + e], 3.0f, 1e-5f));
        }

#if !defined(KEISAN_NO_EXCEPTIONS)
        for (std::size_t bad_e : {std::size_t{0}, E - 1}) {
            std::fill(A.begin(), A.end(), 0.0f);
            std::fill(b.begin(), b.end(), 1.0f);
            for (std::size_t e = 0; e < E; ++e) {
                A[0 * E + e] = 1.0f;
                A[1 * E + e] = 1.0f;
                A[2 * E + e] = 1.0f;
                A[3 * E + e] = (e == bad_e) ? (1.0f + 2e-7f) : 2.0f;
            }
            bool threw = false;
            try {
                solve_batched_soa<2>(Ap.data(), bp.data(), xp.data(), E);
            } catch (const std::runtime_error&) {
                threw = true;
            }
            TEST_ASSERT(threw);
        }
#endif
    }

    // Latent bug regression checks: matvec_static<0,0> and sum(StridedSpan<const T>)
    {
        double dummy = 42.0;
        matvec_static<0, 0>(&dummy, &dummy, &dummy);
        matvec_transposed_static<0, 0>(&dummy, &dummy, &dummy);
        TEST_ASSERT(dummy == 42.0);

        const double arr[4] = {1.0, 2.0, 3.0, 4.0};
        StridedSpan<const double> cspan(arr, 4, 1);
        TEST_ASSERT(approx_eq(sum(cspan), 10.0));
    }

    // transpose_aos_to_soa / transpose_soa_to_aos with tail sizes
    for (std::size_t nelem : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{37}}) {
        for (std::size_t nvars : {std::size_t{1}, std::size_t{3}, std::size_t{4}, std::size_t{7}}) {
            std::vector<double> aos(nelem * nvars), soa(nelem * nvars), back(nelem * nvars);
            for (std::size_t i = 0; i < aos.size(); ++i) aos[i] = static_cast<double>(i) * 0.5 + 1.0;
            transpose_aos_to_soa(aos.data(), soa.data(), nelem, nvars);
            transpose_soa_to_aos(soa.data(), back.data(), nelem, nvars);
            TEST_ASSERT(aos == back);
        }
    }

    // gather / scatter_add / broadcast_multiply size-0 & tail sizes
    {
        double* null_d = nullptr;
        int* null_i = nullptr;
        gather(null_d, null_d, null_i, 0);
        scatter_add(null_d, null_d, null_i, 0);
        broadcast_multiply(null_d, 0, 2.0);
    }
}

// ============================================================================
// 5. NaN / Inf Propagation & Error Handling
// ============================================================================

void test_nan_inf_and_errors() {
    using namespace keisan;

    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    std::vector<double> v_nan{1.0, qnan, 3.0, 4.0};
    std::vector<double> v_ones{1.0, 1.0, 1.0, 1.0};
    TEST_ASSERT(std::isnan(sum(v_nan)));
    TEST_ASSERT(std::isnan(sum_reproducible(v_nan)));
    TEST_ASSERT(std::isnan(dot(v_nan, v_ones)));
    TEST_ASSERT(std::isnan(dot_reproducible(v_nan, v_ones)));
    TEST_ASSERT(std::isnan(norm_inf(v_nan)));
    TEST_ASSERT(std::isnan(norm_l1(v_nan)));

    std::vector<double> v_inf{1.0, inf, 3.0, -2.0};
    TEST_ASSERT(std::isinf(sum(v_inf)));
    TEST_ASSERT(std::isinf(dot(v_inf, v_ones)));
    TEST_ASSERT(std::isinf(norm_inf(v_inf)));
    TEST_ASSERT(std::isinf(norm_l1(v_inf)));

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    // Size mismatch exceptions
    std::vector<double> a(4, 1.0), b(5, 1.0);
    auto expect_throw = [](auto&& fn) {
        bool threw = false;
        try {
            fn();
        } catch (const std::exception&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    };
    expect_throw([&] { a <<= b; });
    expect_throw([&] { a += b; });
    expect_throw([&] { (void)dot(a, b); });
    expect_throw([&] { (void)dot_reproducible(a, b); });
    expect_throw([&] { (void)dot_parallel(a, b); });
    expect_throw([&] { assign_stream(a, b); });
#if defined(KEISAN_STRICT_ZERO_MALLOC)
    expect_throw([&] { assign_parallel(a, b); });
#endif
#endif
}

// ============================================================================
// 6. OpenMP Determinism & Reproducibility Across Thread Counts
// ============================================================================

void test_openmp_determinism() {
    using namespace keisan;

    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-100.0, 100.0);
    std::uniform_real_distribution<float> fdist(-100.0f, 100.0f);

    const std::size_t n = 100003;
    std::vector<double> ad(n), bd(n);
    std::vector<float> af(n), bf(n);
    for (std::size_t i = 0; i < n; ++i) {
        ad[i] = dist(rng);
        bd[i] = dist(rng);
        af[i] = fdist(rng);
        bf[i] = fdist(rng);
    }

    const double ref_sd = sum_reproducible(ad);
    const double ref_dd = dot_reproducible(ad, bd);
    const float ref_sf = sum_reproducible(af);
    const float ref_df = dot_reproducible(af, bf);

#if defined(_OPENMP)
    const int prev_threads = omp_get_max_threads();
    for (int t : {1, 2, 4}) {
        omp_set_num_threads(t);
        TEST_ASSERT(bitwise_eq(sum(ad, ReductionPolicy::REPRODUCIBLE), ref_sd));
        TEST_ASSERT(bitwise_eq(dot(ad, bd, ReductionPolicy::REPRODUCIBLE), ref_dd));
        TEST_ASSERT(bitwise_eq(sum(af, ReductionPolicy::REPRODUCIBLE), ref_sf));
        TEST_ASSERT(bitwise_eq(dot(af, bf, ReductionPolicy::REPRODUCIBLE), ref_df));

        // Parallel fast reductions match serial within floating-point tolerance
        TEST_ASSERT(approx_eq(sum_parallel(ad), ref_sd, 1e-8));
        TEST_ASSERT(approx_eq(dot_parallel(ad, bd), ref_dd, 1e-6));
        TEST_ASSERT(approx_eq(norm_l2_parallel(ad), norm_l2(ad), 1e-8));
        TEST_ASSERT(approx_eq(norm_inf_parallel(ad), norm_inf(ad), 1e-12));
        TEST_ASSERT(approx_eq(norm_l1_parallel(ad), norm_l1(ad), 1e-8));
    }
    omp_set_num_threads(prev_threads);
#else
    TEST_ASSERT(bitwise_eq(sum(ad, ReductionPolicy::REPRODUCIBLE), ref_sd));
    TEST_ASSERT(bitwise_eq(dot(ad, bd, ReductionPolicy::REPRODUCIBLE), ref_dd));
    TEST_ASSERT(bitwise_eq(sum(af, ReductionPolicy::REPRODUCIBLE), ref_sf));
    TEST_ASSERT(bitwise_eq(dot(af, bf, ReductionPolicy::REPRODUCIBLE), ref_df));
#endif
}

    // ============================================================================
// 7. SIMD Tail Coverage: Reductions + NaN, Fused eval_simd, and assign_parallel
// ============================================================================

template <typename T>
void test_simd_tails_reductions_and_fused() {
    using namespace keisan;
    const std::vector<std::size_t> tail_sizes = {0, 1, 3, 7, 15, 31, 37, 64, 511};
    const T qnan = std::numeric_limits<T>::quiet_NaN();
    const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;

    for (std::size_t n : tail_sizes) {
        std::vector<T> a(n), b(n), c(n), out_eval(n, T{0}), out_assign(n, T{0}), out_comp(n, T{1});
        for (std::size_t i = 0; i < n; ++i) {
            // Mix positive and negative values so abs/min/max/clamp are non-trivial
            a[i] = static_cast<T>(static_cast<int>(i % 19) - 9) * T{0.5};
            b[i] = static_cast<T>(static_cast<int>((i * 5) % 17) - 8) * T{0.25};
            c[i] = static_cast<T>(static_cast<int>((i * 7) % 13) - 6) * T{0.5};
        }

        // 1) norm_inf, norm_l1, reduce_min, reduce_max across tail sizes with negative/mixed values
        double ref_linf = 0.0;
        double ref_l1 = 0.0;
        T ref_min = n > 0 ? a[0] : std::numeric_limits<T>::max();
        T ref_max = n > 0 ? a[0] : std::numeric_limits<T>::lowest();
        for (std::size_t i = 0; i < n; ++i) {
            const double av = std::abs(static_cast<double>(a[i]));
            ref_linf = std::max(ref_linf, av);
            ref_l1 += av;
            ref_min = std::min(ref_min, a[i]);
            ref_max = std::max(ref_max, a[i]);
        }

        {
            ZeroMallocGuard guard("simd_tail_reductions");
            TEST_ASSERT(approx_eq(norm_inf(a), ref_linf, tol));
            TEST_ASSERT(approx_eq(norm_l1(a), ref_l1, tol));
            if (n > 0) {
                TEST_ASSERT(approx_eq(reduce_min(a), ref_min, tol));
                TEST_ASSERT(approx_eq(reduce_max(a), ref_max, tol));
            }
        }

        // 2) NaN propagation in norm_inf at head, middle, and scalar tail
        if (n > 0) {
            for (std::size_t pos : {std::size_t{0}, n / 2, n - 1}) {
                std::vector<T> v_nan = a;
                v_nan[pos] = qnan;
                ZeroMallocGuard guard("simd_tail_norm_inf_nan");
                TEST_ASSERT(std::isnan(norm_inf(v_nan)));
            }
        }

        // 3) assign_into / assign / compound += with fused fma / clamp / arithmetic
        {
            ZeroMallocGuard guard("simd_tail_fused_eval");
            auto expr = fma(a, T{1.5}, clamp(T{2} * b - c, T{-2}, T{2})) + T{0.5};
            assign_into(out_eval.data(), n, expr);
            assign(out_assign, expr);
            out_comp += expr;
        }

        for (std::size_t i = 0; i < n; ++i) {
            const T clamped = std::clamp(static_cast<T>(T{2} * b[i] - c[i]), T{-2}, T{2});
            const T expected = a[i] * T{1.5} + clamped + T{0.5};
            TEST_ASSERT(approx_eq(out_eval[i], expected, tol));
            TEST_ASSERT(approx_eq(out_assign[i], expected, tol));
            TEST_ASSERT(approx_eq(out_comp[i], T{1} + expected, tol));
        }
    }
}

void test_assign_par_paths() {
    using namespace keisan;

    // Serial path (< 16384) with pre-reserved capacity under ZeroMallocGuard
    {
        const std::size_t n_serial = 1023;
        std::vector<double> a(n_serial, 2.0), b(n_serial, 3.0), out(n_serial, 0.0);
        {
            ZeroMallocGuard guard("assign_par_serial_threshold");
            assign_parallel(out, 2.0 * a + b);
        }
        for (std::size_t i = 0; i < n_serial; ++i) {
            TEST_ASSERT(approx_eq(out[i], 7.0));
        }
    }

#if !defined(KEISAN_STRICT_ZERO_MALLOC)
    // Resizing without KEISAN_STRICT_ZERO_MALLOC on both serial (<16384) and parallel (>=16384) paths
    for (std::size_t n : {std::size_t{511}, std::size_t{20000}}) {
        std::vector<double> a;
        a.assign(n, 1.5);
        std::vector<double> b;
        b.assign(n, 2.5);
        std::vector<double> empty_dst; // capacity 0
        assign_parallel(empty_dst, 2.0 * a + b);
        TEST_ASSERT(empty_dst.size() == n);
        for (std::size_t i = 0; i < n; ++i) {
            TEST_ASSERT(approx_eq(empty_dst[i], 5.5));
        }
    }
#endif
}

// ============================================================================
// 8. Audit Regression Tests
// ============================================================================

void test_audit_regressions() {
    using namespace keisan;

    // 1) Complex abs() and signed INT_MIN abs()
    {
        std::vector<std::complex<double>> z = {{3.0, 4.0}, {-5.0, 12.0}, {0.0, -7.0}};
        std::vector<double> mags(3, 0.0);
        {
            ZeroMallocGuard guard("complex_abs");
            mags <<= abs(z);
        }
        TEST_ASSERT(approx_eq(mags[0], 5.0));
        TEST_ASSERT(approx_eq(mags[1], 13.0));
        TEST_ASSERT(approx_eq(mags[2], 7.0));

        std::vector<int> iv = {std::numeric_limits<int>::min(), -42, 7};
        std::vector<int> iout(3, 0);
        iout <<= abs(iv);
        TEST_ASSERT(iout[1] == 42 && iout[2] == 7);
    }

    // 2) Overlapping compound assignment (apply_vec_inplace_ptr) & assign_stream overlap
    {
        std::vector<double> v = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
        std::span<double> dst(v.data() + 1, 8);
        std::span<const double> src(v.data(), 8);
        {
            ZeroMallocGuard guard("inplace_overlap");
            dst += src;
        }
        // Expected: v[1..8] += original v[0..7] -> {2+1, 3+2, 4+3, 5+4, 6+5, 7+6, 8+7, 9+8}
        for (std::size_t i = 0; i < 8; ++i) {
            TEST_ASSERT(approx_eq(v[i + 1], static_cast<double>(i + 2) + static_cast<double>(i + 1)));
        }

        aligned_vector<double> av(16);
        for (std::size_t i = 0; i < 16; ++i) av[i] = static_cast<double>(i + 1);
        std::span<const double> av_src(av.data(), 16);
        assign_stream(av, 2.0 * av_src);
        for (std::size_t i = 0; i < 16; ++i) {
            TEST_ASSERT(approx_eq(av[i], 2.0 * static_cast<double>(i + 1)));
        }
    }

    // 3) matvec / matvec_static A-vs-y aliasing
    {
        std::vector<double> A = {1.0, 2.0, 3.0,
                                 4.0, 5.0, 6.0,
                                 7.0, 8.0, 9.0};
        std::vector<double> x = {1.0, 2.0, 3.0};
        {
            ZeroMallocGuard guard("matvec_A_vs_y_alias");
            matvec(A.data(), x.data(), A.data(), 3, 3);
        }
        TEST_ASSERT(approx_eq(A[0], 14.0));
        TEST_ASSERT(approx_eq(A[1], 32.0));
        TEST_ASSERT(approx_eq(A[2], 50.0));

        std::vector<double> Af = {1.0, 2.0, 3.0, 4.0};
        std::vector<double> xf = {2.0, 3.0};
        {
            ZeroMallocGuard guard("matvec_fixed_A_vs_y_alias");
            matvec_static<2, 2>(Af.data(), xf.data(), Af.data());
        }
        TEST_ASSERT(approx_eq(Af[0], 8.0));
        TEST_ASSERT(approx_eq(Af[1], 18.0));
    }

#if !defined(KEISAN_NO_EXCEPTIONS)
    // 4) WorkspaceArena size_t overflow guard
    {
        WorkspaceArena arena(1024);
        bool threw = false;
        try {
            [[maybe_unused]] auto sp = arena.allocate<double>(std::numeric_limits<std::size_t>::max() / sizeof(double));
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);
        TEST_ASSERT(arena.allocated_bytes() == 0);
    }

    // 5) solve_batched_soa NaN/Inf detection (SIMD N=4 and scalar tail)
    {
        constexpr std::size_t B = 9;
        std::vector<double> a_buf(16 * B, 0.0), b_buf(4 * B, 1.0), x_buf(4 * B, 0.0);
        std::array<const double*, 16> A_ptr{};
        std::array<const double*, 4> b_ptr{};
        std::array<double*, 4> x_ptr{};
        for (std::size_t i = 0; i < 16; ++i) A_ptr[i] = a_buf.data() + i * B;
        for (std::size_t i = 0; i < 4; ++i) {
            b_ptr[i] = b_buf.data() + i * B;
            x_ptr[i] = x_buf.data() + i * B;
            a_buf[(i * 4 + i) * B + 0] = 1.0;
        }
        for (std::size_t e = 0; e < B; ++e) {
            for (std::size_t i = 0; i < 4; ++i) a_buf[(i * 4 + i) * B + e] = 2.0;
        }
        // Inject NaN at element 0 (SIMD lane) and Inf at element 8 (scalar tail)
        a_buf[0] = std::numeric_limits<double>::quiet_NaN();
        bool threw_nan = false;
        try {
            solve_batched_soa<4>(A_ptr.data(), b_ptr.data(), x_ptr.data(), B);
        } catch (const std::runtime_error&) {
            threw_nan = true;
        }
        TEST_ASSERT(threw_nan);

        a_buf[0] = 2.0;
        a_buf[8] = std::numeric_limits<double>::infinity();
        bool threw_inf = false;
        try {
            solve_batched_soa<4>(A_ptr.data(), b_ptr.data(), x_ptr.data(), B);
        } catch (const std::runtime_error&) {
            threw_inf = true;
        }
        TEST_ASSERT(threw_inf);
    }
#endif

    // 6) reduce_min / reduce_max NaN propagation at head, middle, and tail
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        for (std::size_t n : {std::size_t{1}, std::size_t{9}, std::size_t{37}}) {
            for (std::size_t pos : {std::size_t{0}, n / 2, n - 1}) {
                std::vector<double> v(n, 1.0);
                v[pos] = qnan;
                ZeroMallocGuard guard("min_max_nan");
                TEST_ASSERT(std::isnan(reduce_min(v)));
                TEST_ASSERT(std::isnan(reduce_max(v)));
            }
        }
    }

    // 7) SIMD expression reductions + norm_l2() scaled overflow/underflow protection
    {
        const std::size_t n = 131;
        std::vector<double> a(n), b(n), c(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<double>(i % 11) - 5.0;
            b[i] = static_cast<double>(i % 7) + 1.0;
            c[i] = static_cast<double>(i % 5) - 2.0;
        }
        double ref_sum = 0.0, ref_dot = 0.0, ref_nsq = 0.0, ref_l1 = 0.0, ref_linf = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double ab = a[i] + b[i];
            ref_sum += ab;
            ref_dot += ab * c[i];
            ref_nsq += ab * ab;
            ref_l1 += std::abs(ab);
            ref_linf = std::max(ref_linf, std::abs(ab));
        }
        {
            ZeroMallocGuard guard("simd_expr_reductions");
            TEST_ASSERT(approx_eq(sum(a + b), ref_sum, 1e-11));
            TEST_ASSERT(approx_eq(dot(a + b, c), ref_dot, 1e-11));
            TEST_ASSERT(approx_eq(norm_l2_squared(a + b), ref_nsq, 1e-11));
            TEST_ASSERT(approx_eq(norm_l1(a + b), ref_l1, 1e-11));
            TEST_ASSERT(approx_eq(norm_inf(a + b), ref_linf, 1e-11));
        }

        std::vector<double> huge = {3.0e200, 4.0e200};
        std::vector<double> tiny = {3.0e-200, 4.0e-200};
        TEST_ASSERT(std::isfinite(norm_l2(huge)) && approx_eq(norm_l2(huge), 5.0e200, 1e188));
        TEST_ASSERT(norm_l2(tiny) > 0.0 && approx_eq(norm_l2(tiny), 5.0e-200, 1e-212));
    }

    // 8) StridedSpan<const T> with sum_deterministic, sum_reproducible, and sum_parallel
    {
        const std::vector<double> buf = {1.0, 100.0, 2.0, 200.0, 3.0, 300.0, 4.0, 400.0};
        StridedSpan<const double> cs(buf.data(), 4, 2);
        ZeroMallocGuard guard("strided_const_sum");
        TEST_ASSERT(approx_eq(sum_deterministic(cs), 10.0));
        TEST_ASSERT(approx_eq(sum_reproducible(cs), 10.0));
        TEST_ASSERT(approx_eq(sum_parallel(cs), 10.0));
    }
}

template<typename T>
void test_option_a_for_type() {
    using namespace keisan;
    const T tol = std::is_same_v<T, float> ? T{1e-4} : T{1e-11};

    // 1) contract_axis_rectangular across X, Y, Z axes (both M > N and M < N)
    {
        const std::size_t nx = 4, ny = 3, nz = 2;
        std::vector<T> in(nx * ny * nz);
        for (std::size_t i = 0; i < in.size(); ++i) {
            in[i] = static_cast<T>(i + 1) * T{0.25};
        }

        // Axis X: 4 -> 6
        {
            const std::size_t out_dim = 6;
            std::vector<T> D(out_dim * nx);
            for (std::size_t r = 0; r < out_dim; ++r) {
                for (std::size_t c = 0; c < nx; ++c) {
                    D[r * nx + c] = static_cast<T>((r + 1) * (c + 2)) * T{0.1};
                }
            }
            std::vector<T> out(out_dim * ny * nz);
            {
                ZeroMallocGuard guard("contract_axis_rect_x");
                contract_axis_rectangular<Axis::X, 6, 4>(D.data(), in.data(), out.data(), out_dim, nx, ny, nz);
            }
            for (std::size_t k = 0; k < nz; ++k) {
                for (std::size_t j = 0; j < ny; ++j) {
                    for (std::size_t i = 0; i < out_dim; ++i) {
                        T expected{0};
                        for (std::size_t c = 0; c < nx; ++c) {
                            expected += D[i * nx + c] * in[(k * ny + j) * nx + c];
                        }
                        TEST_ASSERT(approx_eq(out[(k * ny + j) * out_dim + i], expected, tol));
                    }
                }
            }
            // Aliasing between op_matrix and out_tensor
            {
                std::vector<T> op_alias_out(out_dim * ny * nz, T{0});
                std::copy(D.begin(), D.end(), op_alias_out.begin());
                ZeroMallocGuard guard("contract_axis_rect_x_op_alias");
                contract_axis_rectangular<Axis::X, 6, 4>(op_alias_out.data(), in.data(), op_alias_out.data(), out_dim, nx, ny, nz);
                for (std::size_t idx = 0; idx < out.size(); ++idx) {
                    TEST_ASSERT(approx_eq(op_alias_out[idx], out[idx], tol));
                }
            }
            // Aliasing / in-place when out_dim < nx (shrinks into same buffer)
            std::vector<T> alias_buf = in;
            std::vector<T> D_shrink(2 * nx, T{0.5});
            {
                ZeroMallocGuard guard("contract_axis_rect_x_alias");
                contract_axis_rectangular<Axis::X>(std::span<const T>(D_shrink), std::span<const T>(alias_buf),
                                            std::span<T>(alias_buf), 2, nx, ny, nz);
            }
            for (std::size_t k = 0; k < nz; ++k) {
                for (std::size_t j = 0; j < ny; ++j) {
                    T expected{0};
                    for (std::size_t c = 0; c < nx; ++c) {
                        expected += T{0.5} * in[(k * ny + j) * nx + c];
                    }
                    TEST_ASSERT(approx_eq(alias_buf[(k * ny + j) * 2 + 0], expected, tol));
                    TEST_ASSERT(approx_eq(alias_buf[(k * ny + j) * 2 + 1], expected, tol));
                }
            }
        }

        // Axis Y: 3 -> 5
        {
            const std::size_t out_dim = 5;
            std::vector<T> D(out_dim * ny);
            for (std::size_t r = 0; r < out_dim; ++r) {
                for (std::size_t c = 0; c < ny; ++c) {
                    D[r * ny + c] = static_cast<T>(r + 2 * c + 1) * T{0.15};
                }
            }
            std::vector<T> out(nx * out_dim * nz);
            {
                ZeroMallocGuard guard("contract_axis_rect_y");
                contract_axis_rectangular<Axis::Y>(std::span<const T>(D), std::span<const T>(in), std::span<T>(out),
                                            out_dim, nx, ny, nz);
            }
            for (std::size_t k = 0; k < nz; ++k) {
                for (std::size_t j = 0; j < out_dim; ++j) {
                    for (std::size_t i = 0; i < nx; ++i) {
                        T expected{0};
                        for (std::size_t q = 0; q < ny; ++q) {
                            expected += D[j * ny + q] * in[(k * ny + q) * nx + i];
                        }
                        TEST_ASSERT(approx_eq(out[(k * out_dim + j) * nx + i], expected, tol));
                    }
                }
            }
        }

        // Axis Z: 2 -> 4
        {
            const std::size_t out_dim = 4;
            std::vector<T> D(out_dim * nz, T{0});
            for (std::size_t r = 0; r < out_dim; ++r) {
                for (std::size_t c = 0; c < nz; ++c) {
                    D[r * nz + c] = static_cast<T>((r + 1) * 3 - c) * T{0.2};
                }
            }
            std::vector<T> out(nx * ny * out_dim, T{0});
            {
                ZeroMallocGuard guard("contract_axis_rect_z");
                contract_axis_rectangular<Axis::Z>(D.data(), in.data(), out.data(), out_dim, nx, ny, nz);
            }
            for (std::size_t k = 0; k < out_dim; ++k) {
                for (std::size_t j = 0; j < ny; ++j) {
                    for (std::size_t i = 0; i < nx; ++i) {
                        T expected{0};
                        for (std::size_t r = 0; r < nz; ++r) {
                            expected += D[k * nz + r] * in[(r * ny + j) * nx + i];
                        }
                        TEST_ASSERT(approx_eq(out[(k * ny + j) * nx + i], expected, tol));
                    }
                }
            }
        }
    }

    // 2) contract_axis_batched: square (including exact in-place for >1024 total) and rectangular
    {
        const std::size_t nx = 5, ny = 4, nz = 3;
        const std::size_t elem_in = nx * ny * nz; // 60
        const std::size_t B = 24;                 // 24 * 60 = 1440 > STACK_TOTAL_CAP (1024)
        std::vector<T> in(B * elem_in);
        for (std::size_t i = 0; i < in.size(); ++i) {
            in[i] = static_cast<T>((i % 19) + 1) * T{0.1};
        }

        // Square batched along Y (4 x 4)
        std::vector<T> D_sq(ny * ny);
        for (std::size_t r = 0; r < ny; ++r) {
            for (std::size_t c = 0; c < ny; ++c) {
                D_sq[r * ny + c] = (r == c) ? T{2} : T{-0.25};
            }
        }
        std::vector<T> out_sq(B * elem_in, T{0});
        {
            ZeroMallocGuard guard("contract_axis_batched_sq");
            contract_axis_batched<Axis::Y, 4>(D_sq.data(), in.data(), out_sq.data(), nx, ny, nz, B);
        }
        // Exact in-place batched (>1024 total elements, uses per-element stack buffer -> 0 mallocs)
        std::vector<T> inplace_sq = in;
        {
            ZeroMallocGuard guard("contract_axis_batched_sq_inplace");
            contract_axis_batched<Axis::Y, 4>(std::span<const T>(D_sq), std::span<const T>(inplace_sq),
                                              std::span<T>(inplace_sq), nx, ny, nz, B);
        }
        for (std::size_t i = 0; i < out_sq.size(); ++i) {
            TEST_ASSERT(approx_eq(inplace_sq[i], out_sq[i], tol));
        }

        // Rectangular batched along X (3 <- 5)
        const std::size_t out_dim = 3;
        std::vector<T> D_rect(out_dim * nx);
        for (std::size_t r = 0; r < out_dim; ++r) {
            for (std::size_t c = 0; c < nx; ++c) {
                D_rect[r * nx + c] = static_cast<T>(r + c + 1) * T{0.1};
            }
        }
        const std::size_t elem_out = out_dim * ny * nz;
        std::vector<T> out_rect(B * elem_out, T{0});
        {
            ZeroMallocGuard guard("contract_axis_batched_rect");
            contract_axis_batched<Axis::X>(std::span<const T>(D_rect), std::span<const T>(in),
                                           std::span<T>(out_rect), out_dim, nx, ny, nz, B);
        }
        for (std::size_t b = 0; b < B; ++b) {
            std::vector<T> single_out(elem_out, T{0});
            contract_axis_rectangular<Axis::X>(D_rect.data(), in.data() + b * elem_in, single_out.data(),
                                        out_dim, nx, ny, nz);
            for (std::size_t i = 0; i < elem_out; ++i) {
                TEST_ASSERT(approx_eq(out_rect[b * elem_out + i], single_out[i], tol));
            }
        }

        // Aliasing between op_matrix and out_tensor in contract_axis_batched (in != out and in == out)
        {
            const std::size_t b_small = 3;
            const std::size_t small_elem = nx * ny * nz;
            std::vector<T> D_batched(nx * nx);
            for (std::size_t r = 0; r < nx; ++r) {
                for (std::size_t c = 0; c < nx; ++c) {
                    D_batched[r * nx + c] = static_cast<T>((r + 1) * (c + 1)) * T{0.05};
                }
            }
            std::vector<T> ref_diff(b_small * small_elem, T{0});
            contract_axis_batched<Axis::X, 5>(D_batched.data(), in.data(), ref_diff.data(), nx, ny, nz, b_small);

            std::vector<T> op_alias_buf(b_small * small_elem, T{0});
            std::copy(D_batched.begin(), D_batched.end(), op_alias_buf.begin());
            {
                ZeroMallocGuard guard("contract_axis_batched_op_alias");
                contract_axis_batched<Axis::X, 5>(op_alias_buf.data(), in.data(), op_alias_buf.data(), nx, ny, nz, b_small);
            }
            for (std::size_t i = 0; i < ref_diff.size(); ++i) {
                TEST_ASSERT(approx_eq(op_alias_buf[i], ref_diff[i], tol));
            }

            // op_matrix == in_tensor == out_tensor with small_elem <= 1024
            std::vector<T> triple_alias(b_small * small_elem);
            for (std::size_t i = 0; i < triple_alias.size(); ++i) {
                triple_alias[i] = static_cast<T>((i % 7) + 1) * T{0.1};
            }
            std::vector<T> D_triple(triple_alias.begin(), triple_alias.begin() + nx * nx);
            std::vector<T> ref_triple(b_small * small_elem, T{0});
            contract_axis_batched<Axis::X, 5>(D_triple.data(), triple_alias.data(), ref_triple.data(), nx, ny, nz, b_small);
            {
                ZeroMallocGuard guard("contract_axis_batched_triple_alias");
                contract_axis_batched<Axis::X, 5>(triple_alias.data(), triple_alias.data(), triple_alias.data(), nx, ny, nz, b_small);
            }
            for (std::size_t i = 0; i < ref_triple.size(); ++i) {
                TEST_ASSERT(approx_eq(triple_alias[i], ref_triple[i], tol));
            }
        }
    }

    // 3) lu_factor_batched_soa + lu_solve_batched_soa (multi-RHS IMEX reuse, in-place, span)
    auto test_lu_n = [&](auto tag) {
        constexpr std::size_t N = decltype(tag)::value;
        for (std::size_t E : {std::size_t{1}, std::size_t{5}, std::size_t{17}}) {
            std::vector<T> A(N * N * E), LU(N * N * E);
            std::vector<std::uint8_t> piv(N * E, 0);
            std::vector<T> b1(N * E), b2(N * E), x1(N * E), x2(N * E);
            std::vector<T> x1_ref(N * E), x2_ref(N * E);

            std::array<const T*, N * N> Ap{};
            std::array<T*, N * N> LUp{};
            std::array<std::uint8_t*, N> pivp{};
            std::array<const T*, N> b1p{}, b2p{};
            std::array<T*, N> x1p{}, x2p{}, x1_refp{}, x2_refp{};

            for (std::size_t i = 0; i < N * N; ++i) {
                Ap[i] = A.data() + i * E;
                LUp[i] = LU.data() + i * E;
            }
            for (std::size_t i = 0; i < N; ++i) {
                pivp[i] = piv.data() + i * E;
                b1p[i] = b1.data() + i * E;
                b2p[i] = b2.data() + i * E;
                x1p[i] = x1.data() + i * E;
                x2p[i] = x2.data() + i * E;
                x1_refp[i] = x1_ref.data() + i * E;
                x2_refp[i] = x2_ref.data() + i * E;
            }

            for (std::size_t e = 0; e < E; ++e) {
                for (std::size_t r = 0; r < N; ++r) {
                    const std::size_t pr = (r + e + 1) % N; // forces pivoting
                    for (std::size_t c = 0; c < N; ++c) {
                        T val = static_cast<T>(((r + 1) * 3 + c + e) % 7 + 1) * T{0.1};
                        if (pr == c) val += static_cast<T>(N * 4);
                        A[(r * N + c) * E + e] = val;
                    }
                    b1[r * E + e] = static_cast<T>(r + 1 + (e % 5)) * T{0.5};
                    b2[r * E + e] = static_cast<T>(N - r + (e % 3)) * T{-0.75};
                }
            }

            solve_batched_soa<N>(Ap.data(), b1p.data(), x1_refp.data(), E);
            solve_batched_soa<N>(Ap.data(), b2p.data(), x2_refp.data(), E);

            std::vector<T> b2_inplace = b2;
            std::array<T*, N> b2_inp{};
            for (std::size_t i = 0; i < N; ++i) b2_inp[i] = b2_inplace.data() + i * E;

            {
                ZeroMallocGuard guard("lu_factor_solve_nxn");
                lu_factor_batched_soa<N>(std::span(Ap), std::span(LUp), std::span(pivp), E);
                lu_solve_batched_soa<N>(std::span(LUp), std::span(pivp), std::span(b1p), std::span(x1p), E);
                // Second RHS reusing the same LU factors + in-place x2 == b2
                lu_solve_batched_soa<N>(LUp.data(), pivp.data(), b2_inp.data(), b2_inp.data(), E);
            }
            x2 = b2_inplace;

            for (std::size_t i = 0; i < N * E; ++i) {
                TEST_ASSERT(approx_eq(x1[i], x1_ref[i], tol));
                TEST_ASSERT(approx_eq(x2[i], x2_ref[i], tol));
            }
        }
    };
    test_lu_n(std::integral_constant<std::size_t, 2>{});
    test_lu_n(std::integral_constant<std::size_t, 3>{});
    test_lu_n(std::integral_constant<std::size_t, 4>{});
    test_lu_n(std::integral_constant<std::size_t, 5>{});
    test_lu_n(std::integral_constant<std::size_t, 6>{});

#if !defined(KEISAN_NO_EXCEPTIONS)
    // Singular & NaN/Inf detection in lu_factor_batched_soa (SIMD N=4 + scalar tail)
    if constexpr (std::is_same_v<T, double>) {
        constexpr std::size_t B = 9;
        std::vector<double> A(16 * B, 0.0), LU(16 * B, 0.0);
        std::vector<std::uint8_t> piv(4 * B, 0);
        std::array<const double*, 16> Ap{};
        std::array<double*, 16> LUp{};
        std::array<std::uint8_t*, 4> pivp{};
        for (std::size_t i = 0; i < 16; ++i) {
            Ap[i] = A.data() + i * B;
            LUp[i] = LU.data() + i * B;
        }
        for (std::size_t i = 0; i < 4; ++i) pivp[i] = piv.data() + i * B;
        for (std::size_t e = 0; e < B; ++e) {
            for (std::size_t i = 0; i < 4; ++i) A[(i * 4 + i) * B + e] = 2.0;
        }

        // Singular in tail
        A[0 * B + (B - 1)] = 0.0;
        bool threw_sing = false;
        try {
            lu_factor_batched_soa<4>(Ap.data(), LUp.data(), pivp.data(), B);
        } catch (const std::runtime_error&) {
            threw_sing = true;
        }
        TEST_ASSERT(threw_sing);

        // NaN in SIMD lane
        A[0 * B + (B - 1)] = 2.0;
        A[0] = std::numeric_limits<double>::quiet_NaN();
        bool threw_nan = false;
        try {
            lu_factor_batched_soa<4>(Ap.data(), LUp.data(), pivp.data(), B);
        } catch (const std::runtime_error&) {
            threw_nan = true;
        }
        TEST_ASSERT(threw_nan);
    }
#endif
}

void test_static_extent_preservation() {
    using namespace keisan;
    std::array<float, 4> a_arr = {1.0f, 2.0f, 3.0f, 4.0f};
    std::array<float, 4> b_arr = {5.0f, 6.0f, 7.0f, 8.0f};
    std::array<float, 4> out_arr = {0.0f, 0.0f, 0.0f, 0.0f};
    std::span<float, 4> a_sp(a_arr);
    std::span<const float, 4> b_sp(b_arr);
    std::span<float, 4> out_sp(out_arr);

    auto expr = 2.0f * a_sp + b_sp;
    static_assert(detail::static_extent_v<decltype(a_sp)> == 4);
    static_assert(detail::static_extent_v<decltype(expr)> == 4);
    static_assert(detail::static_extent_v<decltype(-expr)> == 4);
    static_assert(detail::static_extent_v<decltype(fma(a_sp, 2.0f, b_sp))> == 4);
    static_assert(detail::static_extent_v<std::span<float>> == std::dynamic_extent);

    {
        ZeroMallocGuard guard("static_extent_span4");
        out_sp <<= expr;
    }
    TEST_ASSERT(approx_eq(out_arr[0], 7.0f) && approx_eq(out_arr[3], 16.0f));

    std::array<double, 3> d_a = {1.0, 2.0, 3.0};
    std::array<double, 3> d_out = {0.0, 0.0, 0.0};
    {
        ZeroMallocGuard guard("static_extent_array3");
        d_out <<= d_a * 3.0 + 1.0;
    }
    TEST_ASSERT(approx_eq(d_out[0], 4.0) && approx_eq(d_out[2], 10.0));
}

// ============================================================================
// 11. Section 3 Hardening: AST Lifetime, Scratch Spans, Complex, Math, StridedSpan, RK4 & Quadrature
// ============================================================================

void test_ast_lifetime_and_deleted_rvalues() {
    using namespace keisan;
    using namespace keisan::ops;

    // 1) OwnedVecLeaf safely holds moved std::vector rvalues across chained expressions
    std::vector<double> a = {1.0, 2.0, 3.0, 4.0};
    std::vector<double> b = {2.0, 3.0, 4.0, 5.0};
    std::vector<double> c = {3.0, 2.0, 1.0, 0.5};
    std::vector<double> out(4, 0.0);

    auto expr = (std::move(a) + b) * c;
    {
        ZeroMallocGuard guard("ast_owned_vec_leaf");
        out <<= expr;
    }
    TEST_ASSERT(approx_eq(out[0], 9.0));
    TEST_ASSERT(approx_eq(out[1], 10.0));
    TEST_ASSERT(approx_eq(out[2], 7.0));
    TEST_ASSERT(approx_eq(out[3], 4.5));

    // 2) explicit operator std::vector: implicit conversion disallowed, explicit allowed
    static_assert(!std::is_convertible_v<decltype(b + c), std::vector<double>>);
    static_assert(std::is_constructible_v<std::vector<double>, decltype(b + c)>);
    std::vector<double> explicit_vec(b + c);
    TEST_ASSERT(approx_eq(explicit_vec[0], 5.0) && approx_eq(explicit_vec[3], 5.5));

    // 3) Mixed-precision moved vector rvalues are safely owned by OwnedVecLeaf
    std::vector<float> vf = {1.0f, 2.0f, 3.0f, 4.0f};
    auto mixed_expr = std::vector<double>{10.0, 20.0, 30.0, 40.0} + vf;
    {
        ZeroMallocGuard guard("ast_mixed_owned_vec_leaf");
        out <<= mixed_expr;
    }
    TEST_ASSERT(approx_eq(out[0], 11.0) && approx_eq(out[3], 44.0));

    // 4) Mixed-precision rvalue where common_type_t<float, double> != float
    std::vector<double> vd = {10.0, 20.0, 30.0, 40.0};
    auto mixed_expr2 = (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f} + vd) * 2.0;
    {
        ZeroMallocGuard guard("ast_mixed_float_rvalue_plus_double");
        out <<= mixed_expr2;
    }
    TEST_ASSERT(approx_eq(out[0], 22.0) && approx_eq(out[1], 44.0) &&
                approx_eq(out[2], 66.0) && approx_eq(out[3], 88.0));

    // 5) Mixed-type rvalue + rvalue std::vector binary operations (Issue #27)
    auto both_rvalue_add = std::vector<double>{1.0, 2.0, 3.0, 4.0} + std::vector<float>{0.5f, 1.5f, 2.5f, 3.5f};
    {
        ZeroMallocGuard guard("ast_mixed_both_rvalue_add");
        out <<= both_rvalue_add;
    }
    TEST_ASSERT(approx_eq(out[0], 1.5) && approx_eq(out[1], 3.5) &&
                approx_eq(out[2], 5.5) && approx_eq(out[3], 7.5));

    auto both_rvalue_sub = std::vector<float>{10.0f, 20.0f, 30.0f, 40.0f} - std::vector<double>{1.0, 2.0, 3.0, 4.0};
    {
        ZeroMallocGuard guard("ast_mixed_both_rvalue_sub");
        out <<= both_rvalue_sub;
    }
    TEST_ASSERT(approx_eq(out[0], 9.0) && approx_eq(out[1], 18.0) &&
                approx_eq(out[2], 27.0) && approx_eq(out[3], 36.0));

    auto both_rvalue_mul = std::vector<double>{2.0, 3.0, 4.0, 5.0} * std::vector<float>{1.5f, 2.0f, 2.5f, 3.0f};
    {
        ZeroMallocGuard guard("ast_mixed_both_rvalue_mul");
        out <<= both_rvalue_mul;
    }
    TEST_ASSERT(approx_eq(out[0], 3.0) && approx_eq(out[1], 6.0) &&
                approx_eq(out[2], 10.0) && approx_eq(out[3], 15.0));

    auto both_rvalue_div = std::vector<float>{9.0f, 16.0f, 25.0f, 36.0f} / std::vector<double>{3.0, 4.0, 5.0, 6.0};
    {
        ZeroMallocGuard guard("ast_mixed_both_rvalue_div");
        out <<= both_rvalue_div;
    }
    TEST_ASSERT(approx_eq(out[0], 3.0) && approx_eq(out[1], 4.0) &&
                approx_eq(out[2], 5.0) && approx_eq(out[3], 6.0));

    // 6) std::complex scalar with rvalue real std::vector (Issue #27)
    const std::complex<double> cz{2.0, -3.0};
    std::vector<double> real_lval = {1.0, 2.0, 3.0, 4.0};
    std::vector<double> real_rval_src = {1.0, 2.0, 3.0, 4.0};
    std::vector<std::complex<double>> c_expected(4);
    std::vector<std::complex<double>> c_out(4);
    {
        ZeroMallocGuard guard("ast_complex_scalar_rvalue_real_vec");
        c_expected <<= cz * real_lval;
        c_out <<= cz * std::move(real_rval_src);
    }
    for (std::size_t i = 0; i < 4; ++i) {
        TEST_ASSERT(approx_eq(c_out[i].real(), c_expected[i].real()));
        TEST_ASSERT(approx_eq(c_out[i].imag(), c_expected[i].imag()));
    }
    std::vector<std::complex<double>> c_out_inline(cz * std::vector<double>{1.0, 2.0, 3.0, 4.0});
    for (std::size_t i = 0; i < 4; ++i) {
        TEST_ASSERT(approx_eq(c_out_inline[i].real(), c_expected[i].real()));
        TEST_ASSERT(approx_eq(c_out_inline[i].imag(), c_expected[i].imag()));
    }

    auto complex_rval_expr = std::complex<double>{1.0, 2.0} * std::vector<double>{3.0, 4.0, 5.0, 6.0};
    static_assert(std::is_same_v<typename decltype(complex_rval_expr)::value_type, std::complex<double>>);
    {
        ZeroMallocGuard guard("ast_complex_scalar_rvalue_real_vec_deferred");
        c_out <<= complex_rval_expr;
    }
    TEST_ASSERT(approx_eq(c_out[0].real(), 3.0) && approx_eq(c_out[0].imag(), 6.0));
    TEST_ASSERT(approx_eq(c_out[3].real(), 6.0) && approx_eq(c_out[3].imag(), 12.0));

    auto complex_rval_rhs = std::vector<double>{3.0, 4.0, 5.0, 6.0} * std::complex<double>{1.0, 2.0};
    {
        ZeroMallocGuard guard("ast_rvalue_real_vec_times_complex_scalar");
        c_out <<= complex_rval_rhs;
    }
    TEST_ASSERT(approx_eq(c_out[0].real(), 3.0) && approx_eq(c_out[0].imag(), 6.0));
    TEST_ASSERT(approx_eq(c_out[3].real(), 6.0) && approx_eq(c_out[3].imag(), 12.0));

    auto complex_rval_add = std::complex<double>{1.0, 2.0} + std::vector<double>{3.0, 4.0, 5.0, 6.0};
    auto complex_rval_sub = std::complex<double>{1.0, 2.0} - std::vector<double>{3.0, 4.0, 5.0, 6.0};
    auto complex_rval_div = std::complex<double>{2.0, 4.0} / std::vector<double>{2.0, 2.0, 2.0, 2.0};
    {
        ZeroMallocGuard guard("ast_complex_scalar_rvalue_add_sub_div");
        c_out <<= complex_rval_add;
        TEST_ASSERT(approx_eq(c_out[0].real(), 4.0) && approx_eq(c_out[0].imag(), 2.0));
        c_out <<= complex_rval_sub;
        TEST_ASSERT(approx_eq(c_out[0].real(), -2.0) && approx_eq(c_out[0].imag(), 2.0));
        c_out <<= complex_rval_div;
        TEST_ASSERT(approx_eq(c_out[0].real(), 1.0) && approx_eq(c_out[0].imag(), 2.0));
    }
}

void test_scratch_span_large_zero_malloc() {
    using namespace keisan;
    using namespace keisan::ops;

    // 1) assign_into with n > 1024 and aliasing using explicit scratch span
    constexpr std::size_t n = 1500;
    std::vector<double> buf(n);
    std::vector<double> scratch_buf(n);
    for (std::size_t i = 0; i < n; ++i) buf[i] = static_cast<double>(i);

    std::span<double> buf_sp(buf);
    std::span<double> scratch_sp(scratch_buf);
    {
        ZeroMallocGuard guard("scratch_assign_into_1500");
        assign_into(buf.data(), n, buf_sp * 2.0 + 1.0, scratch_sp);
    }
    TEST_ASSERT(approx_eq(buf[0], 1.0));
    TEST_ASSERT(approx_eq(buf[1499], 2999.0));

    // 2) matvec with rows > 128 and aliasing (y == x) using explicit scratch span
    constexpr std::size_t rows = 160;
    constexpr std::size_t cols = 160;
    std::vector<double> A(rows * cols, 0.0);
    std::vector<double> x(rows, 1.0);
    std::vector<double> mv_scratch(rows);
    for (std::size_t r = 0; r < rows; ++r) {
        A[r * cols + r] = 3.0;
    }
    {
        ZeroMallocGuard guard("scratch_matvec_160");
        matvec(A.data(), x.data(), x.data(), rows, cols, std::span<double>(mv_scratch));
    }
    TEST_ASSERT(approx_eq(x[0], 3.0) && approx_eq(x[159], 3.0));

    // 3) gather with n > 1024 and aliasing (dst == src) using explicit scratch span
    std::vector<double> gbuf(n);
    std::vector<std::size_t> gidx(n);
    for (std::size_t i = 0; i < n; ++i) {
        gbuf[i] = static_cast<double>(i);
        gidx[i] = n - 1 - i;
    }
    {
        ZeroMallocGuard guard("scratch_gather_1500");
        gather(std::span<double>(gbuf), std::span<const double>(gbuf), std::span<const std::size_t>(gidx), scratch_sp);
    }
    TEST_ASSERT(approx_eq(gbuf[0], 1499.0) && approx_eq(gbuf[1499], 0.0));

    // 4) contract_axis_rectangular with n = 11^3 = 1331 (> 1024) and in == out
    constexpr std::size_t P = 11;
    std::vector<double> D(P * P, 0.0);
    for (std::size_t r = 0; r < P; ++r) D[r * P + r] = 2.0;
    std::vector<double> field(P * P * P, 1.5);
    std::vector<double> c_scratch(P * P * P);
    {
        ZeroMallocGuard guard("scratch_contract_1331");
        contract_axis_rectangular<Axis::X>(D.data(), field.data(), field.data(), P, P, P, P, std::span<double>(c_scratch));
    }
    TEST_ASSERT(approx_eq(field[0], 3.0) && approx_eq(field[P * P * P - 1], 3.0));

    // 5) contract_axis_batched with total_out > 1024 and aliasing using scratch span and WorkspaceArena
    {
        constexpr std::size_t B = 12;
        constexpr std::size_t Q = 5; // 5^3 = 125; 12 * 125 = 1500 > 1024
        std::vector<double> D_b(Q * Q, 0.0);
        for (std::size_t r = 0; r < Q; ++r) D_b[r * Q + r] = 2.0;

        // 5a) span scratch with shifted overlap
        std::vector<double> b_buf(B * Q * Q * Q + 1, 1.5);
        std::vector<double> b_scratch(B * Q * Q * Q);
        {
            ZeroMallocGuard guard("scratch_contract_batched_1500");
            contract_axis_batched<Axis::X>(
                D_b.data(), b_buf.data() + 1, b_buf.data(), Q, Q, Q, B, std::span<double>(b_scratch));
        }
        TEST_ASSERT(approx_eq(b_buf[0], 3.0) && approx_eq(b_buf[B * Q * Q * Q - 1], 3.0));

        // 5b) WorkspaceArena with shifted overlap
        std::vector<double> a_buf(B * Q * Q * Q + 1, 1.5);
        WorkspaceArena arena(B * Q * Q * Q * sizeof(double) + 1024);
        {
            ZeroMallocGuard guard("arena_contract_batched_1500");
            contract_axis_batched<Axis::X>(
                D_b.data(), a_buf.data() + 1, a_buf.data(), Q, Q, Q, B, arena);
        }
        TEST_ASSERT(approx_eq(a_buf[0], 3.0) && approx_eq(a_buf[B * Q * Q * Q - 1], 3.0));
    }
}

void test_complex_extended_and_repro() {
    using namespace keisan;
    using namespace keisan::ops;

    // double complex
    {
        std::vector<std::complex<double>> u = {{3.0, 4.0}, {0.0, -5.0}, {1.0, 1.0}};
        std::vector<std::complex<double>> v = {{1.0, 2.0}, {2.0, 1.0}, {1.0, -1.0}};

        const double n_inf = norm_inf(u);
        const double n_l1 = norm_l1(u);
        TEST_ASSERT(approx_eq(n_inf, 5.0));
        TEST_ASSERT(approx_eq(n_l1, 5.0 + 5.0 + std::sqrt(2.0)));

        // u | v must compute conjugate dot product dot_conj(u, v) = sum(conj(u_i) * v_i)
        const auto uv_op = u | v;
        const auto uv_fn = dot_conj(u, v);
        // conj(3+4i)*(1+2i) = (3-4i)(1+2i) = 11 + 2i
        // conj(0-5i)*(2+1i) = (0+5i)(2+1i) = -5 + 10i
        // conj(1+1i)*(1-1i) = (1-1i)(1-1i) = 0 - 2i
        // total = 6 + 10i
        TEST_ASSERT(approx_eq(uv_op.real(), 6.0) && approx_eq(uv_op.imag(), 10.0));
        TEST_ASSERT(approx_eq(uv_fn.real(), 6.0) && approx_eq(uv_fn.imag(), 10.0));

        // REPRODUCIBLE reductions on complex
        const auto s_repro = sum(u, ReductionPolicy::REPRODUCIBLE);
        const auto d_repro = dot(u, v, ReductionPolicy::REPRODUCIBLE);
        const auto dc_repro = dot_conj(u, v, ReductionPolicy::REPRODUCIBLE);
        const double n2_repro = norm_l2(u, ReductionPolicy::REPRODUCIBLE);
        const double nsq_repro = norm_l2_squared(u, ReductionPolicy::REPRODUCIBLE);
        const double nl1_repro = norm_l1(u, ReductionPolicy::REPRODUCIBLE);

        TEST_ASSERT(approx_eq(s_repro.real(), 4.0) && approx_eq(s_repro.imag(), 0.0));
        TEST_ASSERT(approx_eq(dc_repro.real(), 6.0) && approx_eq(dc_repro.imag(), 10.0));
        TEST_ASSERT(approx_eq(d_repro.real(), (-5.0 + 5.0 + 2.0)) && approx_eq(d_repro.imag(), (10.0 - 10.0 + 0.0)));
        TEST_ASSERT(approx_eq(nsq_repro, 25.0 + 25.0 + 2.0));
        TEST_ASSERT(approx_eq(n2_repro, std::sqrt(52.0)));
        TEST_ASSERT(approx_eq(nl1_repro, n_l1));
    }

    // float complex
    {
        std::vector<std::complex<float>> uf = {{3.0f, 4.0f}, {0.0f, -5.0f}};
        std::vector<std::complex<float>> vf = {{1.0f, 2.0f}, {2.0f, 1.0f}};
        TEST_ASSERT(approx_eq(norm_inf(uf), 5.0f, 1e-5));
        TEST_ASSERT(approx_eq(norm_l1(uf), 10.0f, 1e-5));
        const auto dc = uf | vf;
        TEST_ASSERT(approx_eq(dc.real(), 6.0f, 1e-5) && approx_eq(dc.imag(), 12.0f, 1e-5));
    }
}

void test_new_math_functions() {
    using namespace keisan;
    using namespace keisan::ops;

    for (std::size_t n : {std::size_t(13), std::size_t(33)}) {
        std::vector<double> x(n), y(n), out(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = 0.05 * static_cast<double>(i + 1);
            y[i] = (i % 2 == 0) ? -0.3 : 0.7;
        }
        {
            ZeroMallocGuard guard("new_math_double");
            out <<= tan(x);
            for (std::size_t i = 0; i < n; ++i) TEST_ASSERT(approx_eq(out[i], std::tan(x[i]), 1e-12));

            out <<= tanh(x);
            for (std::size_t i = 0; i < n; ++i) TEST_ASSERT(approx_eq(out[i], std::tanh(x[i]), 1e-12));

            out <<= expm1(x);
            for (std::size_t i = 0; i < n; ++i) TEST_ASSERT(approx_eq(out[i], std::expm1(x[i]), 1e-12));

            out <<= log1p(x);
            for (std::size_t i = 0; i < n; ++i) TEST_ASSERT(approx_eq(out[i], std::log1p(x[i]), 1e-12));

            out <<= atan2(y, x);
            for (std::size_t i = 0; i < n; ++i) TEST_ASSERT(approx_eq(out[i], std::atan2(y[i], x[i]), 1e-12));

            out <<= copysign(x, y);
            for (std::size_t i = 0; i < n; ++i) TEST_ASSERT(approx_eq(out[i], std::copysign(x[i], y[i]), 1e-12));
        }
    }
}

void test_strided_span_operators_and_iterators() {
    using namespace keisan;
    using namespace keisan::ops;

    std::vector<double> buf(10, 0.0);
    std::vector<double> rhs = {1.0, 2.0, 3.0, 4.0, 5.0};
    StridedSpan<double> s(buf.data(), 5, 2);

    {
        ZeroMallocGuard guard("strided_span_ops");
        s <<= rhs * 2.0; // {2, 4, 6, 8, 10}
        s += 1.0;        // {3, 5, 7, 9, 11}
        s -= rhs;        // {2, 3, 4, 5, 6}
        s *= 2.0;        // {4, 6, 8, 10, 12}
        s /= 2.0;        // {2, 3, 4, 5, 6}
    }
    double sum_iter = 0.0;
    for (double val : s) {
        sum_iter += val;
    }
    TEST_ASSERT(approx_eq(sum_iter, 20.0));

    auto sub = s.subspan(1, 3);
    TEST_ASSERT(sub.size() == 3);
    TEST_ASSERT(approx_eq(sub[0], 3.0) && approx_eq(sub[2], 5.0));

    // Overlapping contiguous-to-strided assignment sharing base pointer with stride > 1
    {
        std::vector<double> overlap_buf = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        StridedSpan<double> dst(overlap_buf.data(), 4, 2);
        std::span<const double> src(overlap_buf.data(), 4);
        dst <<= src;
        TEST_ASSERT(approx_eq(dst[0], 1.0));
        TEST_ASSERT(approx_eq(dst[1], 2.0));
        TEST_ASSERT(approx_eq(dst[2], 3.0));
        TEST_ASSERT(approx_eq(dst[3], 4.0));
    }

    // Overlapping contiguous-to-strided compound update sharing base pointer with stride > 1
    {
        std::vector<double> overlap_buf = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        StridedSpan<double> dst(overlap_buf.data(), 4, 2);
        std::span<const double> src(overlap_buf.data(), 4);
        dst += src;
        TEST_ASSERT(approx_eq(dst[0], 2.0));
        TEST_ASSERT(approx_eq(dst[1], 5.0));
        TEST_ASSERT(approx_eq(dst[2], 8.0));
        TEST_ASSERT(approx_eq(dst[3], 11.0));
    }
}

void test_ode_rk4_convergence_and_quadrature_exactness() {
    using namespace keisan;
    using namespace keisan::ops;

    // 1) RK4 O(dt^4) convergence test for y' = -lambda * y, y(0) = 1 on [0, 1]
    constexpr std::size_t M = 16;
    std::vector<double> lambda(M);
    for (std::size_t i = 0; i < M; ++i) {
        lambda[i] = 0.5 + 0.1 * static_cast<double>(i);
    }

    WorkspaceArena arena(16 * 1024);
    auto run_rk4 = [&](std::size_t steps) -> double {
        const double dt = 1.0 / static_cast<double>(steps);
        std::vector<double> y(M, 1.0);
        for (std::size_t step = 0; step < steps; ++step) {
            arena.reset();
            auto k1 = arena.allocate<double>(M);
            auto k2 = arena.allocate<double>(M);
            auto k3 = arena.allocate<double>(M);
            auto k4 = arena.allocate<double>(M);
            auto tmp = arena.allocate<double>(M);

            assign_into(k1.data(), M, -lambda * y);
            assign_into(tmp.data(), M, y + (0.5 * dt) * k1);
            assign_into(k2.data(), M, -lambda * tmp);
            assign_into(tmp.data(), M, y + (0.5 * dt) * k2);
            assign_into(k3.data(), M, -lambda * tmp);
            assign_into(tmp.data(), M, y + dt * k3);
            assign_into(k4.data(), M, -lambda * tmp);
            y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        double max_err = 0.0;
        for (std::size_t i = 0; i < M; ++i) {
            max_err = std::max(max_err, std::abs(y[i] - std::exp(-lambda[i])));
        }
        return max_err;
    };

    const double err_10 = run_rk4(10);
    const double err_20 = run_rk4(20);
    const double err_40 = run_rk4(40);
    const double order_1 = std::log2(err_10 / err_20);
    const double order_2 = std::log2(err_20 / err_40);
    TEST_ASSERT(order_1 > 3.9 && order_2 > 3.95);

    // 2) 4-point Gauss-Legendre 3D tensor-product quadrature exactness (exact for degree <= 7)
    constexpr std::size_t Q = 4;
    // 4-point Gauss-Legendre nodes and weights on [-1, 1]
    const double x0 = std::sqrt(3.0 / 7.0 - (2.0 / 7.0) * std::sqrt(6.0 / 5.0));
    const double x1 = std::sqrt(3.0 / 7.0 + (2.0 / 7.0) * std::sqrt(6.0 / 5.0));
    const double w0 = (18.0 + std::sqrt(30.0)) / 36.0;
    const double w1 = (18.0 - std::sqrt(30.0)) / 36.0;
    const std::array<double, Q> nodes = {-x1, -x0, x0, x1};
    const std::array<double, Q> weights = {w1, w0, w0, w1};

    std::vector<double> f(Q * Q * Q);
    std::vector<double> W(Q * Q * Q);
    for (std::size_t kz = 0; kz < Q; ++kz) {
        for (std::size_t jy = 0; jy < Q; ++jy) {
            for (std::size_t ix = 0; ix < Q; ++ix) {
                const double xv = nodes[ix];
                const double yv = nodes[jy];
                const double zv = nodes[kz];
                const std::size_t idx = ix + Q * (jy + Q * kz);
                // Polynomial of degree 6: x^6 + y^4 z^2 + 3 x^2 y^2 z^2
                f[idx] = std::pow(xv, 6) + std::pow(yv, 4) * (zv * zv) + 3.0 * (xv * xv) * (yv * yv) * (zv * zv);
                W[idx] = weights[ix] * weights[jy] * weights[kz];
            }
        }
    }
    const double num_integral = dot(f, W);
    // Exact integral on [-1,1]^3:
    // int(x^6) = 2/7 * 2 * 2 = 8/7
    // int(y^4 z^2) = 2 * (2/5) * (2/3) = 8/15
    // int(3 x^2 y^2 z^2) = 3 * (2/3)^3 = 8/9
    const double exact_integral = 8.0 / 7.0 + 8.0 / 15.0 + 8.0 / 9.0;
    TEST_ASSERT(approx_eq(num_integral, exact_integral, 1e-13));
}

template <std::size_t N>
void verify_batched_solve_n(std::size_t E) {
    using namespace keisan;
    std::vector<double> A(N * N * E, 0.0);
    std::vector<double> b(N * E, 0.0);
    std::vector<double> x(N * E, 0.0);
    std::array<const double*, N * N> Ap{};
    std::array<const double*, N> bp{};
    std::array<double*, N> xp{};
    for (std::size_t i = 0; i < N * N; ++i) Ap[i] = A.data() + i * E;
    for (std::size_t i = 0; i < N; ++i) {
        bp[i] = b.data() + i * E;
        xp[i] = x.data() + i * E;
    }

    for (std::size_t e = 0; e < E; ++e) {
        for (std::size_t r = 0; r < N; ++r) {
            double row_sum = 0.0;
            for (std::size_t c = 0; c < N; ++c) {
                if (r != c) {
                    const double val = 0.05 * static_cast<double>((r + c + e) % 5 + 1);
                    A[(r * N + c) * E + e] = val;
                    row_sum += std::abs(val);
                }
            }
            A[(r * N + r) * E + e] = row_sum + 2.0 + 0.1 * static_cast<double>(r);
            // Exact solution x_true[c] = c + 1 + 0.01 * e
        }
        for (std::size_t r = 0; r < N; ++r) {
            double rhs = 0.0;
            for (std::size_t c = 0; c < N; ++c) {
                rhs += A[(r * N + c) * E + e] * (static_cast<double>(c + 1) + 0.01 * static_cast<double>(e));
            }
            b[r * E + e] = rhs;
        }
    }

    {
        ZeroMallocGuard guard("solve_batched_soa_large_n");
        auto res = try_solve_batched_soa<N>(std::span(Ap), std::span(bp), std::span(xp), E);
        TEST_ASSERT(static_cast<bool>(res) && res.ok);
    }

    for (std::size_t e = 0; e < E; ++e) {
        for (std::size_t r = 0; r < N; ++r) {
            const double x_true = static_cast<double>(r + 1) + 0.01 * static_cast<double>(e);
            TEST_ASSERT(approx_eq(x[r * E + e], x_true, 1e-10));
        }
    }
}

void test_batched_solvers_large_n_and_try_api() {
    using namespace keisan;

    // 1) Batched SIMD solvers for N > 4 (N = 5, 6, 8, 12) with tail batch size E = 17
    verify_batched_solve_n<5>(17);
    verify_batched_solve_n<6>(17);
    verify_batched_solve_n<8>(17);
    verify_batched_solve_n<12>(17);

    // 2) Poorly-scaled system (row equilibration prevents false singular)
    {
        constexpr std::size_t N = 4;
        constexpr std::size_t E = 5;
        std::vector<double> A(N * N * E, 0.0), b(N * E, 0.0), x(N * E, 0.0);
        std::array<const double*, N * N> Ap{};
        std::array<const double*, N> bp{};
        std::array<double*, N> xp{};
        for (std::size_t i = 0; i < N * N; ++i) Ap[i] = A.data() + i * E;
        for (std::size_t i = 0; i < N; ++i) {
            bp[i] = b.data() + i * E;
            xp[i] = x.data() + i * E;
        }
        const std::array<double, N> scales = {1e-12, 1e12, 1e-6, 1e6};
        for (std::size_t e = 0; e < E; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                A[(r * N + r) * E + e] = 2.0 * scales[r];
                b[r * E + e] = 2.0 * scales[r] * static_cast<double>(r + 1);
            }
        }
        auto res = try_solve_batched_soa<N>(Ap.data(), bp.data(), xp.data(), E);
        TEST_ASSERT(res.ok);
        for (std::size_t e = 0; e < E; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                TEST_ASSERT(approx_eq(x[r * E + e], static_cast<double>(r + 1), 1e-10));
            }
        }
    }

    // 3) Singular failure at batch index 5: non-mutation + failed_batch_index + exception message
    {
        constexpr std::size_t N = 5;
        constexpr std::size_t E = 10;
        std::vector<double> A(N * N * E, 0.0), b(N * E, 1.0), x(N * E, 999.0);
        std::array<const double*, N * N> Ap{};
        std::array<const double*, N> bp{};
        std::array<double*, N> xp{};
        for (std::size_t i = 0; i < N * N; ++i) Ap[i] = A.data() + i * E;
        for (std::size_t i = 0; i < N; ++i) {
            bp[i] = b.data() + i * E;
            xp[i] = x.data() + i * E;
        }
        for (std::size_t e = 0; e < E; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                A[(r * N + r) * E + e] = (e == 5 && r == 2) ? 0.0 : 3.0;
            }
        }

        const BatchSolveResult res = try_solve_batched_soa<N>(Ap.data(), bp.data(), xp.data(), E);
        TEST_ASSERT(!res && !res.ok && res.failed_batch_index == 5);
        // Must not mutate solution_soa_ptrs for the failing batch element
        for (std::size_t r = 0; r < N; ++r) {
            TEST_ASSERT(x[r * E + 5] == 999.0);
        }

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
        bool threw_with_idx = false;
        try {
            solve_batched_soa<N>(Ap.data(), bp.data(), xp.data(), E);
        } catch (const std::runtime_error& err) {
            std::string msg(err.what());
            threw_with_idx = (msg.find('5') != std::string::npos);
        }
        TEST_ASSERT(threw_with_idx);
#endif

        // Also check try_lu_factor_batched_soa (and verify singular lane does not partially mutate pivot_indices)
        std::vector<double> lu(N * N * E, 0.0);
        std::vector<std::size_t> piv(N * E, 99);
        std::array<double*, N * N> lup{};
        std::array<std::size_t*, N> pivp{};
        for (std::size_t i = 0; i < N * N; ++i) lup[i] = lu.data() + i * E;
        for (std::size_t i = 0; i < N; ++i) pivp[i] = piv.data() + i * E;
        const BatchSolveResult lu_res = try_lu_factor_batched_soa<N>(Ap.data(), lup.data(), pivp.data(), E);
        TEST_ASSERT(!lu_res && lu_res.failed_batch_index == 5);
        for (std::size_t i = 0; i + 1 < N; ++i) {
            TEST_ASSERT(piv[i * E + 5] == 99);
        }
    }
}

void test_views_and_sparse_krylov() {
    using namespace keisan;
    using namespace keisan::ops;

    // 1) MatrixView<double> + matvec / matvec_transposed
    {
        std::vector<double> mat_buf = {
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0
        };
        MatrixView<const double> M(mat_buf.data(), 2, 3);
        TEST_ASSERT(M(1, 2) == 6.0);
        TEST_ASSERT(M.row(0).size() == 3 && M.col(1).size() == 2 && M.col(1)[1] == 5.0);
        auto sub = M.subview(0, 1, 2, 2);
        TEST_ASSERT(sub(0, 0) == 2.0 && sub(1, 1) == 6.0);

        std::vector<double> x = {1.0, 2.0, 3.0};
        std::vector<double> y(2, 0.0);
        std::vector<double> yt(3, 0.0);
        {
            ZeroMallocGuard guard("matrix_view_matvec");
            matvec(M, std::span<const double>(x), std::span<double>(y));
            matvec_transposed(M, std::span<const double>(y), std::span<double>(yt));
        }
        TEST_ASSERT(approx_eq(y[0], 14.0) && approx_eq(y[1], 32.0));
        TEST_ASSERT(approx_eq(yt[0], 14.0 + 128.0) && approx_eq(yt[1], 28.0 + 160.0));

        // Strided aliased matvec / matvec_transposed with scratch and WorkspaceArena
        std::vector<double> v_alias = {1.0, 2.0};
        std::vector<double> mat_scratch(4, 0.0);
        WorkspaceArena arena(1024);
        {
            ZeroMallocGuard guard("matrix_view_matvec_scratch_arena");
            matvec(sub, std::span<const double>(v_alias), std::span<double>(v_alias), std::span<double>(mat_scratch));
            TEST_ASSERT(approx_eq(v_alias[0], 8.0) && approx_eq(v_alias[1], 17.0));
            matvec_transposed(sub, std::span<const double>(v_alias), std::span<double>(v_alias), arena);
            TEST_ASSERT(approx_eq(v_alias[0], 2.0 * 8.0 + 5.0 * 17.0) &&
                        approx_eq(v_alias[1], 3.0 * 8.0 + 6.0 * 17.0));
        }

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
        {
            bool csr_threw = false;
            try {
                std::array<int, 2> short_rp{0, 1};
                std::array<int, 1> ci{0};
                std::array<double, 1> vals{1.0};
                CsrMatrixView<const double, int> bad_csr(
                    3, 3,
                    std::span<const int>(short_rp),
                    std::span<const int>(ci),
                    std::span<const double>(vals)
                );
                (void)bad_csr;
            } catch (const std::invalid_argument&) {
                csr_threw = true;
            }
            TEST_ASSERT(csr_threw);

            bool flat_threw = false;
            try {
                std::vector<double> op_d(4, 1.0);
                std::vector<double> in_b(16, 1.0);
                std::vector<double> out_b(4, 0.0);
                MatrixView<const double> op_mv(op_d.data(), 2, 2);
                contract_axis_batched<Axis::X>(
                    op_mv,
                    std::span<const double>(in_b),
                    std::span<double>(out_b),
                    2, 2, 2, 2
                );
            } catch (const std::invalid_argument&) {
                flat_threw = true;
            }
            TEST_ASSERT(flat_threw);
        }
#endif
    }

    // 2) TensorView3D<double> + contract_axis
    {
        constexpr std::size_t N = 3;
        std::vector<double> D_buf(N * N, 0.0);
        for (std::size_t i = 0; i < N; ++i) D_buf[i * N + i] = 2.0;
        std::vector<double> in_buf(N * N * N, 1.5), out_buf(N * N * N, 0.0);

        MatrixView<const double> D(D_buf.data(), N, N);
        TensorView3D<const double> in_t(in_buf.data(), N, N, N);
        TensorView3D<double> out_t(out_buf.data(), N, N, N);
        {
            ZeroMallocGuard guard("tensor_view_3d_contract");
            contract_axis<Axis::X>(D, in_t, out_t);
            contract_axis<Axis::Y>(D, TensorView3D<const double>(out_t), out_t);
        }
        TEST_ASSERT(approx_eq(out_t(2, 1, 0), 6.0));
    }

    // 3) CsrMatrix, spmv, cg_solve (SPD 1D Poisson)
    {
        constexpr std::size_t n = 32;
        std::vector<double> dense(n * n, 0.0);
        std::vector<double> b(n, 1.0);
        std::vector<double> x(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            dense[i * n + i] = 2.0;
            if (i > 0) dense[i * n + (i - 1)] = -1.0;
            if (i + 1 < n) dense[i * n + (i + 1)] = -1.0;
        }
        auto csr = CsrMatrix<double>::from_dense(dense.data(), n, n);
        std::vector<double> scratch(cg_scratch_size(n));
        KrylovResult<double> res{};
        {
            ZeroMallocGuard guard("csr_cg_solve");
            res = cg_solve(csr, std::span<const double>(b), std::span<double>(x), std::span<double>(scratch), 1e-10, 500);
        }
        TEST_ASSERT(res.converged && res.residual_norm < 1e-9);

        std::vector<double> Ax(n, 0.0);
        {
            ZeroMallocGuard guard("csr_spmv");
            spmv(csr, std::span<const double>(x), std::span<double>(Ax));
        }
        TEST_ASSERT(approx_eq(norm_l2(Ax - b), 0.0, 1e-8));
    }

    // 4) gmres_solve on non-symmetric advection-diffusion matrix
    {
        constexpr std::size_t n = 16;
        std::vector<double> dense(n * n, 0.0);
        std::vector<double> b(n, 1.0);
        std::vector<double> x(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            dense[i * n + i] = 4.0;
            if (i > 0) dense[i * n + (i - 1)] = -1.5;
            if (i + 1 < n) dense[i * n + (i + 1)] = -0.5;
        }
        auto csr = CsrMatrix<double>::from_dense(dense.data(), n, n);
        constexpr std::size_t restart = 8;
        std::vector<double> scratch(gmres_scratch_size(n, restart));
        KrylovResult<double> res{};
        {
            ZeroMallocGuard guard("csr_gmres_solve");
            res = gmres_solve(csr, std::span<const double>(b), std::span<double>(x), std::span<double>(scratch), restart, 1e-10, 200);
        }
        TEST_ASSERT(res.converged && res.residual_norm < 1e-9);

        std::vector<double> Ax(n, 0.0);
        spmv(csr, std::span<const double>(x), std::span<double>(Ax));
        TEST_ASSERT(approx_eq(norm_l2(Ax - b), 0.0, 1e-8));
    }

    // 5) JacobiPreconditioner + preconditioned gmres_solve and cg_solve
    {
        constexpr std::size_t n = 16;
        std::vector<double> dense(n * n, 0.0);
        std::vector<double> b(n, 1.0);
        std::vector<double> x(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            // Vary diagonal strongly to exercise Jacobi scaling
            dense[i * n + i] = 10.0 * static_cast<double>(i + 1);
            if (i > 0) dense[i * n + (i - 1)] = -1.5;
            if (i + 1 < n) dense[i * n + (i + 1)] = -0.5;
        }
        auto csr = CsrMatrix<double>::from_dense(dense.data(), n, n);
        JacobiPreconditioner<double> jacobi(csr);
        constexpr std::size_t restart = 6;
        std::vector<double> scratch(gmres_preconditioned_scratch_size(n, restart));
        KrylovResult<double> res{};
        {
            ZeroMallocGuard guard("csr_precond_gmres_solve");
            res = gmres_solve(csr, std::span<const double>(b), std::span<double>(x),
                              std::span<double>(scratch), jacobi, restart, 1e-10, 200);
        }
        TEST_ASSERT(res.converged && res.residual_norm < 1e-9);

        std::vector<double> Ax(n, 0.0);
        spmv(csr, std::span<const double>(x), std::span<double>(Ax));
        TEST_ASSERT(approx_eq(norm_l2(Ax - b), 0.0, 1e-8));

        // Verify zero-diagonal fallback to 1.0 in JacobiPreconditioner::apply
        std::vector<double> zero_diag_dense = {0.0, 1.0, 1.0, 4.0};
        auto zd_csr = CsrMatrix<double>::from_dense(zero_diag_dense.data(), 2, 2);
        JacobiPreconditioner<double> zd_jacobi(zd_csr);
        std::vector<double> p_in = {3.0, 8.0}, p_out(2, 0.0);
        {
            ZeroMallocGuard guard("jacobi_apply");
            zd_jacobi.apply(std::span<const double>(p_in), std::span<double>(p_out));
        }
        TEST_ASSERT(approx_eq(p_out[0], 3.0) && approx_eq(p_out[1], 2.0));
    }

    // 6) WorkspaceArena-backed cg_solve & gmres_solve (arena offset restored automatically)
    {
        std::vector<double> dense = {4.0, -1.0, 0.0, -1.0, 4.0, -1.0, 0.0, -1.0, 4.0};
        auto csr = CsrMatrix<double>::from_dense(dense.data(), 3, 3);
        std::vector<double> b = {1.0, 2.0, 3.0};
        std::vector<double> x_cg(3, 0.0), x_gmres(3, 0.0);
        WorkspaceArena arena(16384);
        {
            ZeroMallocGuard guard("krylov_arena");
            auto rc = cg_solve(csr, std::span<const double>(b), std::span<double>(x_cg), arena, 1e-10, 50);
            TEST_ASSERT(rc.converged && arena.allocated_bytes() == 0);
            auto rg = gmres_solve(csr, std::span<const double>(b), std::span<double>(x_gmres), arena, 4, 1e-10, 50);
            TEST_ASSERT(rg.converged && arena.allocated_bytes() == 0);
        }
        TEST_ASSERT(approx_eq(norm_l2(x_cg - x_gmres), 0.0, 1e-9));
    }

    // 7) SoaBatchView batched solve & LU factorize (no raw pointer arrays)
    {
        constexpr std::size_t N = 4;
        constexpr std::size_t E = 11;
        std::vector<double> A(N * N * E, 0.0), b(N * E, 0.0), x(N * E, 0.0);
        std::vector<double> lu(N * N * E, 0.0);
        std::vector<std::uint8_t> piv((N - 1) * E, 0);
        for (std::size_t e = 0; e < E; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                A[(r * N + r) * E + e] = 5.0 + static_cast<double>(r);
                b[r * E + e] = (5.0 + static_cast<double>(r)) * static_cast<double>(r + 1);
            }
        }
        SoaBatchView<const double, N * N> Av(std::span<const double>(A), E);
        SoaBatchView<const double, N> bv(std::span<const double>(b), E);
        SoaBatchView<double, N> xv(std::span<double>(x), E);
        SoaBatchView<double, N * N> luv(std::span<double>(lu), E);
        SoaBatchView<std::uint8_t, N - 1> pivv(std::span<std::uint8_t>(piv), E);
        {
            ZeroMallocGuard guard("soa_batch_view");
            auto res = try_solve_batched_soa<N, double>(Av, bv, xv);
            TEST_ASSERT(res.ok);
            auto lu_res = try_lu_factor_batched_soa<N, double>(Av, luv, pivv);
            TEST_ASSERT(lu_res.ok);
        }
        for (std::size_t e = 0; e < E; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                TEST_ASSERT(approx_eq(x[r * E + e], static_cast<double>(r + 1), 1e-11));
            }
        }
    }

    // 7b) SoaLuWorkspace with float elements and uint64_t pivot indices on a 4-byte-aligned arena
    {
        constexpr std::size_t N = 4;
        for (std::size_t E : {std::size_t{1}, std::size_t{5}}) {
            using Ws = SoaLuWorkspace<N, float, std::uint64_t>;
            const std::size_t req = Ws::required_bytes(E);
            aligned_vector<std::byte> backing(req + sizeof(float), std::byte{0});
            // Offset by sizeof(float) so arena.data() is 4-byte aligned (backing is 64-byte aligned) but NOT 8-byte aligned.
            std::span<std::byte> arena(backing.data() + sizeof(float), req);

            std::vector<float> A(N * N * E, 0.0f), b(N * E, 0.0f), x(N * E, 0.0f);
            for (std::size_t e = 0; e < E; ++e) {
                // Row-permuted diagonally dominant matrix to exercise pivoting.
                for (std::size_t r = 0; r < N; ++r) {
                    const std::size_t pc = (r + 1) % N;
                    for (std::size_t c = 0; c < N; ++c) {
                        A[(r * N + c) * E + e] = (c == pc) ? (10.0f + static_cast<float>(r)) : 0.25f;
                    }
                }
                // Known solution x_true = [1, 2, 3, 4], compute b = A * x_true
                for (std::size_t r = 0; r < N; ++r) {
                    float rhs = 0.0f;
                    for (std::size_t c = 0; c < N; ++c) {
                        rhs += A[(r * N + c) * E + e] * static_cast<float>(c + 1);
                    }
                    b[r * E + e] = rhs;
                }
            }

            SoaBatchView<const float, N * N> Av(std::span<const float>(A), E);
            SoaBatchView<const float, N> bv(std::span<const float>(b), E);
            SoaBatchView<float, N> xv(std::span<float>(x), E);

            Ws ws(arena, E);
            auto lu_res = try_lu_factor_batched_soa<N, float, std::uint64_t>(Av, ws);
            TEST_ASSERT(lu_res.ok);
            lu_solve_batched_soa<N, float, std::uint64_t>(ws, bv, xv);

            for (std::size_t e = 0; e < E; ++e) {
                for (std::size_t r = 0; r < N; ++r) {
                    TEST_ASSERT(approx_eq(x[r * E + e], static_cast<float>(r + 1), 1e-5f));
                }
            }
        }
    }

    // 8) Strided MatrixView matvec & matvec_transposed with aliased input/output
    {
        std::vector<double> buf = {
            2.0, 1.0, 999.0,
            0.0, 3.0, 999.0
        };
        MatrixView<const double> M(buf.data(), 2, 2, 3);
        std::vector<double> xy = {3.0, 4.0};
        {
            ZeroMallocGuard guard("strided_matvec_alias");
            matvec(M, std::span<const double>(xy), std::span<double>(xy));
        }
        TEST_ASSERT(approx_eq(xy[0], 10.0) && approx_eq(xy[1], 12.0));

        std::vector<double> xy_t = {1.0, 2.0};
        {
            ZeroMallocGuard guard("strided_matvec_t_alias");
            matvec_transposed(M, std::span<const double>(xy_t), std::span<double>(xy_t));
        }
        TEST_ASSERT(approx_eq(xy_t[0], 2.0) && approx_eq(xy_t[1], 7.0));
    }
}

void test_openmp_large_parallel_and_repro() {
    using namespace keisan;

    // n = 262144 (>= 131072 parallel threshold and > 65536 block-tree threshold)
    constexpr std::size_t n = 262144;
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<double> dist(-10.0, 10.0);
    std::uniform_real_distribution<float> fdist(-10.0f, 10.0f);

    std::vector<double> ad(n), bd(n), out_d(n, 0.0), ref_out_d(n, 0.0);
    std::vector<float> af(n), bf(n);
    for (std::size_t i = 0; i < n; ++i) {
        ad[i] = dist(rng);
        bd[i] = dist(rng);
        af[i] = fdist(rng);
        bf[i] = fdist(rng);
        ref_out_d[i] = 2.0 * ad[i] + bd[i];
    }

    const double ref_sd = sum_reproducible(ad);
    const double ref_dd = dot_reproducible(ad, bd);
    const float ref_sf = sum_reproducible(af);
    const float ref_df = dot_reproducible(af, bf);
    const double ref_n2 = norm_l2(ad);
    const double ref_ninf = norm_inf(ad);
    const double ref_nl1 = norm_l1(ad);

    auto run_checks = [&]() {
        {
            ZeroMallocGuard guard("openmp_large_parallel");
            assign_parallel(out_d, 2.0 * ad + bd);

            const double sp_fast = sum_parallel(ad);
            const double sp_repro = sum_parallel(ad, ReductionPolicy::REPRODUCIBLE);
            const float sp_repro_f = sum_parallel(af, ReductionPolicy::REPRODUCIBLE);

            const double dp_fast = dot_parallel(ad, bd);
            const double dp_repro = dot_parallel(ad, bd, ReductionPolicy::REPRODUCIBLE);
            const float dp_repro_f = dot_parallel(af, bf, ReductionPolicy::REPRODUCIBLE);

            const double n2p = norm_l2_parallel(ad);
            const double ninfp = norm_inf_parallel(ad);
            const double nl1p = norm_l1_parallel(ad);

            TEST_ASSERT(bitwise_eq(sp_repro, ref_sd));
            TEST_ASSERT(bitwise_eq(sp_repro_f, ref_sf));
            TEST_ASSERT(bitwise_eq(dp_repro, ref_dd));
            TEST_ASSERT(bitwise_eq(dp_repro_f, ref_df));

            TEST_ASSERT(approx_eq(sp_fast, ref_sd, 1e-8, 1e-11));
            TEST_ASSERT(approx_eq(dp_fast, ref_dd, 1e-7, 1e-11));
            TEST_ASSERT(approx_eq(n2p, ref_n2, 1e-8, 1e-11));
            TEST_ASSERT(approx_eq(ninfp, ref_ninf, 1e-12, 1e-12));
            TEST_ASSERT(approx_eq(nl1p, ref_nl1, 1e-7, 1e-11));
        }

        for (std::size_t i = 0; i < n; i += 4093) {
            TEST_ASSERT(approx_eq(out_d[i], ref_out_d[i], 1e-12, 1e-12));
        }
    };

#if defined(_OPENMP)
    const int prev_threads = omp_get_max_threads();
    for (int t : {1, 2, 4}) {
        omp_set_num_threads(t);
        run_checks();
    }
    omp_set_num_threads(prev_threads);
#else
    run_checks();
#endif
}

void test_zero_malloc_guard_catches_aligned_new() {
#if !defined(KEISAN_TEST_TSAN)
    struct alignas(64) OverAligned {
        double data[8];
    };
    const std::size_t before = g_alloc_count.load(std::memory_order_acquire);
    g_track_allocs.store(true, std::memory_order_release);
    OverAligned* volatile p = new OverAligned{};
    volatile double p_sink = p->data[0];
    (void)p_sink;
    g_track_allocs.store(false, std::memory_order_release);
    const std::size_t after = g_alloc_count.load(std::memory_order_acquire);
    delete p;
    TEST_ASSERT(after > before);

    // aligned_vector must also be caught by ZeroMallocGuard
    const std::size_t before_av = g_alloc_count.load(std::memory_order_acquire);
    g_track_allocs.store(true, std::memory_order_release);
    keisan::aligned_vector<double> av(16, 1.0);
    volatile double av_sink = av[0];
    (void)av_sink;
    g_track_allocs.store(false, std::memory_order_release);
    const std::size_t after_av = g_alloc_count.load(std::memory_order_acquire);
    TEST_ASSERT(after_av > before_av);
#endif

    // Krylov solvers must fail fast on NaN without spinning max_iters
    {
        keisan::CsrMatrix<double> A(2, 2, {0, 1, 2}, {0, 1}, {1.0, 1.0});
        std::vector<double> b = {1.0, 1.0};
        std::vector<double> x_cg = {std::numeric_limits<double>::quiet_NaN(), 0.0};
        std::vector<double> x_gmres = x_cg;
        std::vector<double> scratch(keisan::gmres_scratch_size(2, 4), 0.0);
        auto res_cg = keisan::cg_solve(A, std::span<const double>(b), std::span<double>(x_cg), std::span<double>(scratch), 1e-8, 50);
        TEST_ASSERT(!res_cg.converged && res_cg.iterations == 0);
        auto res_gmres = keisan::gmres_solve(A, std::span<const double>(b), std::span<double>(x_gmres), std::span<double>(scratch), 4, 1e-8, 50);
        TEST_ASSERT(!res_gmres.converged && res_gmres.iterations == 0);
    }

    // Regression tests from /diagnosing-bugs:
    // 1) Subnormal norm_l2 & norm_l2_parallel (real & complex) must not overflow inv_scale
    {
        std::vector<double> sub_r = {1e-315, 1e-315};
        TEST_ASSERT(approx_eq(keisan::norm_l2(sub_r), std::sqrt(2.0) * 1e-315, 1e-322));
        std::vector<double> sub_par(131072, 0.0);
        sub_par[0] = 1e-315;
        sub_par[131071] = 1e-315;
        TEST_ASSERT(approx_eq(keisan::norm_l2_parallel(sub_par), std::sqrt(2.0) * 1e-315, 1e-322));
        std::vector<std::complex<double>> sub_c = {{1e-315, 0.0}, {0.0, 1e-315}};
        TEST_ASSERT(approx_eq(keisan::norm_l2(sub_c), std::sqrt(2.0) * 1e-315, 1e-322));
    }
    // 2) scatter_add with aliased dst == src
    {
        std::vector<double> buf = {1.0, 2.0, 3.0, 4.0};
        std::vector<std::size_t> idx = {3, 2, 1, 0};
        keisan::scatter_add(buf.data(), buf.data(), idx.data(), 4);
        TEST_ASSERT(approx_eq(buf[0], 5.0) && approx_eq(buf[1], 5.0) &&
                    approx_eq(buf[2], 5.0) && approx_eq(buf[3], 5.0));
    }
    // 3) norm_inf and norm_l1 on signed integers with INT_MIN
    {
        const int32_t imin = std::numeric_limits<int32_t>::min();
        std::vector<int32_t> vi = {1, -5, imin};
        const double expected_inf = -static_cast<double>(imin);
        TEST_ASSERT(approx_eq(keisan::norm_inf(vi), expected_inf, 1e-6));
        TEST_ASSERT(approx_eq(keisan::norm_l1(vi), expected_inf + 6.0, 1e-6));
    }
}

void test_matvec_fixed_extent_span() {
    using namespace keisan;

    // 2x3 matvec with fixed-extent spans
    {
        const std::array<double, 6> A_arr = {
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0
        };
        const std::array<double, 3> x_arr = {10.0, 20.0, 30.0};
        std::array<double, 2> y_arr = {0.0, 0.0};

        std::span<const double, 6> A(A_arr);
        std::span<const double, 3> x(x_arr);
        std::span<double, 2> y(y_arr);

        {
            ZeroMallocGuard guard("matvec_fixed_extent_span");
            matvec(A, x, y, 2, 3);
        }
        TEST_ASSERT(approx_eq(y_arr[0], 140.0));
        TEST_ASSERT(approx_eq(y_arr[1], 320.0));
    }

    // 2x3 matvec_transposed with fixed-extent spans
    {
        const std::array<double, 6> A_arr = {
            1.0, 2.0, 3.0,
            4.0, 5.0, 6.0
        };
        const std::array<double, 2> x_arr = {10.0, 20.0};
        std::array<double, 3> y_arr = {0.0, 0.0, 0.0};

        std::span<const double, 6> A(A_arr);
        std::span<const double, 2> x(x_arr);
        std::span<double, 3> y(y_arr);

        {
            ZeroMallocGuard guard("matvec_transposed_fixed_extent_span");
            matvec_transposed(A, x, y, 2, 3);
        }
        TEST_ASSERT(approx_eq(y_arr[0], 90.0));
        TEST_ASSERT(approx_eq(y_arr[1], 120.0));
        TEST_ASSERT(approx_eq(y_arr[2], 150.0));
    }

    // 2x2 aliased matvec and matvec_transposed with fixed-extent spans
    {
        const std::array<double, 4> A_arr = {
            2.0, 1.0,
            0.0, 3.0
        };
        std::array<double, 2> xy_arr = {3.0, 4.0};
        std::span<const double, 4> A(A_arr);
        std::span<const double, 2> x(xy_arr);
        std::span<double, 2> y(xy_arr);

        {
            ZeroMallocGuard guard("matvec_fixed_extent_span_alias");
            matvec(A, x, y, 2, 2);
        }
        TEST_ASSERT(approx_eq(xy_arr[0], 10.0));
        TEST_ASSERT(approx_eq(xy_arr[1], 12.0));

        std::array<double, 2> xyt_arr = {1.0, 2.0};
        std::span<const double, 2> xt(xyt_arr);
        std::span<double, 2> yt(xyt_arr);

        {
            ZeroMallocGuard guard("matvec_transposed_fixed_extent_span_alias");
            matvec_transposed(A, xt, yt, 2, 2);
        }
        TEST_ASSERT(approx_eq(xyt_arr[0], 2.0));
        TEST_ASSERT(approx_eq(xyt_arr[1], 7.0));
    }
}

void test_parallel_compensated_policy() {
    using namespace keisan;

    for (std::size_t n : {std::size_t{1024}, std::size_t{150000}}) {
        std::vector<double> a(n, 1.0);
        std::vector<double> b(n, 1.0);
        a[0] = 1e16;
        a[n - 1] = -1e16;
        b[n - 1] = -1.0;

        // sum_parallel(a, COMPENSATED): 1e16 + (n - 2)*1.0 + (-1e16) == n - 2
        const double expected_sum = static_cast<double>(n - 2);
        const double sp_comp = sum_parallel(a, ReductionPolicy::COMPENSATED);
        TEST_ASSERT(approx_eq(sp_comp, expected_sum, 1e-12, 1e-12));

        // dot_parallel(a, b, COMPENSATED): (1e16*1) + (n - 2)*1.0 + (1e16*(-1)) == n - 2
        a[n - 1] = 1e16;
        const double dp_comp = dot_parallel(a, b, ReductionPolicy::COMPENSATED);
        TEST_ASSERT(approx_eq(dp_comp, expected_sum, 1e-12, 1e-12));
    }
}

void test_zero_extent_view_slicing() {
    using namespace keisan;

    // MatrixView with zero rows and non-zero cols (nullptr data)
    {
        MatrixView<double> m_zero_rows(nullptr, 0, 3);
        auto c1 = m_zero_rows.col(1);
        TEST_ASSERT(c1.empty());
        TEST_ASSERT(c1.data() == nullptr);

        auto sub = m_zero_rows.subview(0, 1, 0, 2);
        TEST_ASSERT(sub.empty());
        TEST_ASSERT(sub.rows() == 0 && sub.cols() == 2);
        TEST_ASSERT(sub.data() == nullptr);
    }

    // MatrixView with non-zero rows, zero cols, and non-zero row_stride (nullptr data)
    {
        MatrixView<double> m_zero_cols(nullptr, 3, 0, 4);
        auto r1 = m_zero_cols.row(1);
        TEST_ASSERT(r1.empty());
        TEST_ASSERT(r1.data() == nullptr);

        auto sub = m_zero_cols.subview(1, 0, 2, 0);
        TEST_ASSERT(sub.empty());
        TEST_ASSERT(sub.rows() == 2 && sub.cols() == 0);
        TEST_ASSERT(sub.data() == nullptr);
    }

    // Static zero-extent MatrixView
    {
        MatrixView<double, 0, 3> m_static_zero_rows(nullptr);
        auto c2 = m_static_zero_rows.col(2);
        TEST_ASSERT(c2.empty());
        TEST_ASSERT(c2.data() == nullptr);
    }

    // TensorView3D with zero nx (nullptr data, non-zero strides)
    {
        TensorView3D<double> t_zero_x(nullptr, 0, 3, 2, 4, 12);
        auto s1 = t_zero_x.slice_z(1);
        TEST_ASSERT(s1.empty() && s1.rows() == 3 && s1.cols() == 0);
        TEST_ASSERT(s1.data() == nullptr);

        auto px = t_zero_x.pencil_x(1, 1);
        TEST_ASSERT(px.empty());
        TEST_ASSERT(px.data() == nullptr);

        auto sub = t_zero_x.subview(0, 1, 1, 0, 2, 1);
        TEST_ASSERT(sub.empty() && sub.nx() == 0 && sub.ny() == 2 && sub.nz() == 1);
        TEST_ASSERT(sub.data() == nullptr);
    }

    // TensorView3D with zero ny (nullptr data)
    {
        TensorView3D<double> t_zero_y(nullptr, 3, 0, 2, 3, 12);
        auto s1 = t_zero_y.slice_z(1);
        TEST_ASSERT(s1.empty() && s1.rows() == 0 && s1.cols() == 3);
        TEST_ASSERT(s1.data() == nullptr);

        auto py = t_zero_y.pencil_y(1, 1);
        TEST_ASSERT(py.empty());
        TEST_ASSERT(py.data() == nullptr);

        auto sub = t_zero_y.subview(1, 0, 1, 2, 0, 1);
        TEST_ASSERT(sub.empty() && sub.nx() == 2 && sub.ny() == 0 && sub.nz() == 1);
        TEST_ASSERT(sub.data() == nullptr);
    }

    // TensorView3D with zero nz (nullptr data)
    {
        TensorView3D<double> t_zero_z(nullptr, 3, 2, 0);
        auto pz = t_zero_z.pencil_z(1, 1);
        TEST_ASSERT(pz.empty());
        TEST_ASSERT(pz.data() == nullptr);

        auto sub = t_zero_z.subview(1, 1, 0, 2, 1, 0);
        TEST_ASSERT(sub.empty() && sub.nx() == 2 && sub.ny() == 1 && sub.nz() == 0);
        TEST_ASSERT(sub.data() == nullptr);
    }
}

void test_issue_41_and_45_regressions() {
    using namespace keisan;

    // Issue #45: 1-row MatrixView with row_stride == 0 must allow col(c) iteration
    {
        std::array<double, 3> row_buf{10.0, 20.0, 30.0};
        MatrixView<double> mv(row_buf.data(), 1, 3, 0);
        TEST_ASSERT(mv.row_stride() >= 1);
        for (std::size_t c = 0; c < mv.cols(); ++c) {
            auto col_span = mv.col(c);
            TEST_ASSERT(col_span.size() == 1);
            TEST_ASSERT(col_span.stride() > 0);
            double sum = 0.0;
            for (double v : col_span) {
                sum += v;
            }
            TEST_ASSERT(approx_eq(sum, row_buf[c]));
        }
    }

    // Issue #45: 1-row TensorView3D (ny == 1) with stride_y == 0 and valid stride_z >= nx
    {
        std::array<double, 8> buf{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        TensorView3D<double> tv(buf.data(), 4, 1, 2, 0, 4);
        TEST_ASSERT(tv.stride_y() >= 1);
        auto py = tv.pencil_y(2, 1);
        TEST_ASSERT(py.size() == 1);
        TEST_ASSERT(py.stride() > 0);
        TEST_ASSERT(approx_eq(py[0], 7.0));
        auto sz = tv.slice_z(1);
        TEST_ASSERT(approx_eq(sz(0, 3), 8.0));
        auto sz_col = sz.col(3);
        TEST_ASSERT(sz_col.size() == 1 && approx_eq(sz_col[0], 8.0));
    }

#if !defined(NDEBUG) && !defined(KEISAN_NO_CHECKS) && defined(__unix__)
    // Issue #45: TensorView3D must reject overlapping stride_z < nx when ny == 1, nz > 1
    {
        auto expect_abort = [](auto&& fn) {
            std::fflush(nullptr);
            pid_t pid = ::fork();
            TEST_ASSERT(pid >= 0);
            if (pid == 0) {
#if defined(__linux__)
                // Prevent systemd-coredump from walking ~86 TB of sanitizer shadow VMAs on SIGABRT.
                ::prctl(PR_SET_DUMPABLE, 0);
#endif
                fn();
                ::_exit(0);
            }
            int status = 0;
            TEST_ASSERT(::waitpid(pid, &status, 0) == pid);
            TEST_ASSERT(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
        };

        std::array<double, 8> buf{};
        expect_abort([&] {
            TensorView3D<double> bad(buf.data(), 4, 1, 2, 0, 2);
            (void)bad;
        });
        expect_abort([&] {
            TensorView3D<double> bad(buf.data(), 4, 1, 2, 2, 2);
            (void)bad;
        });
    }
#endif

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    // Issue #41: cross-aliased contract_axis_batched must validate dimensions
    {
        std::vector<double> op_buf(3 * 3, 1.0);
        std::vector<double> shared_buf(64, 1.0);
        MatrixView<const double> op(op_buf.data(), 3, 3);

        // Batch element 0: valid 3x3x3
        // Batch element 1: mismatched 3x4x3 in vs 3x3x3 out, cross-aliased with out[0]
        std::array<TensorView3D<const double>, 2> ins{
            TensorView3D<const double>(shared_buf.data(), 3, 3, 3),
            TensorView3D<const double>(shared_buf.data(), 3, 4, 3)
        };
        std::array<TensorView3D<double>, 2> outs{
            TensorView3D<double>(shared_buf.data(), 3, 3, 3),
            TensorView3D<double>(shared_buf.data() + 27, 3, 3, 3)
        };

        bool threw = false;
        try {
            contract_axis_batched<Axis::X>(op, std::span<const TensorView3D<const double>>(ins), std::span<TensorView3D<double>>(outs));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // Issue #41: contract_axis with empty vs non-empty views must throw invalid_argument
    {
        std::vector<double> op_buf(4 * 4, 1.0);
        std::vector<double> out_buf(4 * 4 * 4, 0.0);
        MatrixView<const double> op(op_buf.data(), 4, 4);

        TensorView3D<const double> empty_in(nullptr, 0, 4, 4);
        TensorView3D<double> nonempty_out(out_buf.data(), 4, 4, 4);

        bool threw_in_empty = false;
        try {
            contract_axis<Axis::Y>(op, empty_in, nonempty_out);
        } catch (const std::invalid_argument&) {
            threw_in_empty = true;
        }
        TEST_ASSERT(threw_in_empty);

        TensorView3D<const double> nonempty_in(out_buf.data(), 4, 4, 4);
        TensorView3D<double> empty_out(nullptr, 0, 4, 4);
        bool threw_out_empty = false;
        try {
            contract_axis<Axis::Y>(op, nonempty_in, empty_out);
        } catch (const std::invalid_argument&) {
            threw_out_empty = true;
        }
        TEST_ASSERT(threw_out_empty);

        // Matching empty views along Y should succeed cleanly
        contract_axis<Axis::Y>(op, empty_in, empty_out);
    }
#endif
}

void test_issue_36_37_43_regressions() {
    using namespace keisan;

    // Issue #36: contract_axis_batched WorkspaceArena scope, zero-alloc disjoint, widening in-place, overflow
    {
        constexpr std::size_t nx = 4, ny = 4, nz = 4, B = 32; // elem = 64, total_out = 2048 (> 1024)
        std::vector<double> op(nx * nx, 0.25);
        std::vector<double> in(B * nx * ny * nz, 1.0);
        std::vector<double> out(B * nx * ny * nz, 0.0);
        std::vector<double> ref(B * nx * ny * nz, 0.0);
        contract_axis_batched<Axis::X>(op.data(), in.data(), ref.data(), nx, ny, nz, B);

        // 1. Disjoint WorkspaceArena call must allocate 0 arena bytes
        WorkspaceArena arena(B * nx * ny * nz * sizeof(double) + 4096);
        const std::size_t before = arena.allocated_bytes();
        contract_axis_batched<Axis::X>(op.data(), in.data(), out.data(), nx, ny, nz, B, arena);
        TEST_ASSERT(arena.allocated_bytes() == before);
        for (std::size_t i = 0; i < out.size(); ++i) {
            TEST_ASSERT(approx_eq(out[i], ref[i]));
        }

        // 2. Repeated aliased WorkspaceArena calls exceeding total arena capacity must restore offset
        std::vector<double> aliased_buf = in;
        for (int iter = 0; iter < 10; ++iter) {
            const std::size_t iter_before = arena.allocated_bytes();
            contract_axis_batched<Axis::X>(op.data(), aliased_buf.data(), aliased_buf.data(), nx, ny, nz, B, arena);
            TEST_ASSERT(arena.allocated_bytes() == iter_before);
        }

        // 3. Widening in-place contraction: float input -> double output in shared byte buffer
        constexpr std::size_t w_nx = 2, w_ny = 2, w_nz = 2, w_B = 4;
        std::vector<double> w_op(w_nx * w_nx, 1.5);
        std::vector<float> w_in_ref(w_B * w_nx * w_ny * w_nz);
        for (std::size_t i = 0; i < w_in_ref.size(); ++i) {
            w_in_ref[i] = static_cast<float>(i + 1) * 0.5f;
        }
        std::vector<double> w_ref(w_B * w_nx * w_ny * w_nz, 0.0);
        contract_axis_batched<Axis::X>(w_op.data(), w_in_ref.data(), w_ref.data(), w_nx, w_ny, w_nz, w_B);

        aligned_vector<std::byte> shared_buf(w_B * w_nx * w_ny * w_nz * sizeof(double), std::byte{0});
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
        float* shared_in = std::start_lifetime_as_array<float>(
            static_cast<void*>(shared_buf.data()), w_in_ref.size());
#else
        float* shared_in = ::new (static_cast<void*>(shared_buf.data())) float[w_in_ref.size()];
#endif
        for (std::size_t i = 0; i < w_in_ref.size(); ++i) {
            shared_in[i] = w_in_ref[i];
        }
        auto* shared_out = reinterpret_cast<double*>(shared_buf.data());
        contract_axis_batched<Axis::X>(w_op.data(), shared_in, shared_out, w_nx, w_ny, w_nz, w_B);
        for (std::size_t i = 0; i < w_ref.size(); ++i) {
            TEST_ASSERT(approx_eq(shared_out[i], w_ref[i]));
        }

#if !defined(KEISAN_NO_EXCEPTIONS)
        // 4. Overflow rejection in WorkspaceArena overload
        bool threw_overflow = false;
        try {
            const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
            contract_axis_batched<Axis::X>(op.data(), in.data(), out.data(), huge, 2, 2, 1, arena);
        } catch (const std::length_error&) {
            threw_overflow = true;
        }
        TEST_ASSERT(threw_overflow);
#endif
    }

    // Issue #37: partial overlap in raw-pointer gather, and dst/indices overlap in scatter_add
    {
        // 1. Raw-pointer gather with dst = buf + 1, src = buf
        std::vector<double> buf = {10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
        const std::vector<double> orig = buf;
        const std::vector<std::size_t> idx = {0, 1, 2, 3, 4};
        std::vector<double> ref(5, 0.0);
        gather(ref.data(), orig.data(), idx.data(), 5);
        gather(buf.data() + 1, buf.data(), idx.data(), 5);
        for (std::size_t i = 0; i < 5; ++i) {
            TEST_ASSERT(approx_eq(buf[i + 1], ref[i]));
        }

        // 2. Raw-pointer scatter_add where dst and indices share the same buffer
        std::vector<std::size_t> dst_idx_raw = {2, 0, 3, 1};
        const std::vector<std::size_t> src_raw = {10, 20, 30, 40};
        std::vector<std::size_t> expected_raw = dst_idx_raw;
        for (std::size_t i = 0; i < 4; ++i) {
            expected_raw[dst_idx_raw[i]] += src_raw[i];
        }
        scatter_add(dst_idx_raw.data(), src_raw.data(), dst_idx_raw.data(), 4);
        for (std::size_t i = 0; i < 4; ++i) {
            TEST_ASSERT(dst_idx_raw[i] == expected_raw[i]);
        }

        // 3. std::span scatter_add where dst and indices share the same buffer
        std::vector<std::size_t> dst_idx_span = {3, 2, 1, 0};
        const std::vector<std::size_t> src_span = {5, 6, 7, 8};
        std::vector<std::size_t> expected_span = dst_idx_span;
        for (std::size_t i = 0; i < 4; ++i) {
            expected_span[dst_idx_span[i]] += src_span[i];
        }
        scatter_add(std::span<std::size_t>(dst_idx_span),
                    std::span<const std::size_t>(src_span),
                    std::span<const std::size_t>(dst_idx_span));
        for (std::size_t i = 0; i < 4; ++i) {
            TEST_ASSERT(dst_idx_span[i] == expected_span[i]);
        }
    }

    // Issue #43: SoaLuWorkspace pivot alignment, size_t overflow checks, and in-place transpose
    {
        // 1. SoaLuWorkspace<2, float, std::size_t> on a 4-byte-aligned (non-8-byte-aligned) span
        using Ws = SoaLuWorkspace<2, float, std::size_t>;
        const std::size_t req = Ws::required_bytes(4);
        aligned_vector<std::byte> backing(req + sizeof(float), std::byte{0});
        std::span<std::byte> arena_4b(backing.data() + sizeof(float), req);
        Ws ws(arena_4b, 4);
        const auto piv_addr = reinterpret_cast<std::uintptr_t>(ws.pivot_indices().data());
        TEST_ASSERT(piv_addr % alignof(std::size_t) == 0);

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
        // 2. Overflow checks on SoaBatchView, SoaLuWorkspace::required_bytes, matvec, matvec_transposed, transpose_*
        const std::size_t huge_b = std::numeric_limits<std::size_t>::max() / 2 + 1;
        std::vector<double> small_vec(4, 1.0);
        std::vector<float> small_f(4, 1.0f);

        bool threw_soa = false;
        try {
            SoaBatchView<float, 4> bv(std::span<float>(small_f), huge_b);
            (void)bv;
        } catch (const std::exception&) {
            threw_soa = true;
        }
        TEST_ASSERT(threw_soa);

        bool threw_req = false;
        try {
            const std::size_t r = Ws::required_bytes(huge_b);
            (void)r;
        } catch (const std::exception&) {
            threw_req = true;
        }
        TEST_ASSERT(threw_req);

        bool threw_mv = false;
        try {
            matvec(std::span<const double>(small_vec), std::span<const double>(small_vec),
                   std::span<double>(small_vec), huge_b, 4);
        } catch (const std::exception&) {
            threw_mv = true;
        }
        TEST_ASSERT(threw_mv);

        bool threw_mvt = false;
        try {
            matvec_transposed(std::span<const double>(small_vec), std::span<const double>(small_vec),
                              std::span<double>(small_vec), huge_b, 4);
        } catch (const std::exception&) {
            threw_mvt = true;
        }
        TEST_ASSERT(threw_mvt);

        bool threw_ta2s = false;
        try {
            transpose_aos_to_soa(std::span<const double>(small_vec), std::span<double>(small_vec), huge_b, 4);
        } catch (const std::exception&) {
            threw_ta2s = true;
        }
        TEST_ASSERT(threw_ta2s);

        bool threw_ts2a = false;
        try {
            transpose_soa_to_aos(std::span<const double>(small_vec), std::span<double>(small_vec), huge_b, 4);
        } catch (const std::exception&) {
            threw_ts2a = true;
        }
        TEST_ASSERT(threw_ts2a);
#endif

        // 3. In-place transpose_aos_to_soa and transpose_soa_to_aos (src == dst, tuple_size > 1)
        const std::size_t num_tuples = 5, tuple_size = 3;
        std::vector<double> aos_orig(num_tuples * tuple_size);
        for (std::size_t i = 0; i < aos_orig.size(); ++i) {
            aos_orig[i] = static_cast<double>(i + 1);
        }
        std::vector<double> soa_ref(num_tuples * tuple_size, 0.0);
        transpose_aos_to_soa(aos_orig.data(), soa_ref.data(), num_tuples, tuple_size);

        std::vector<double> inplace_buf = aos_orig;
        transpose_aos_to_soa(inplace_buf.data(), inplace_buf.data(), num_tuples, tuple_size);
        for (std::size_t i = 0; i < soa_ref.size(); ++i) {
            TEST_ASSERT(approx_eq(inplace_buf[i], soa_ref[i]));
        }

        transpose_soa_to_aos(std::span<const double>(inplace_buf), std::span<double>(inplace_buf), num_tuples, tuple_size);
        for (std::size_t i = 0; i < aos_orig.size(); ++i) {
            TEST_ASSERT(approx_eq(inplace_buf[i], aos_orig[i]));
        }
    }
}

void test_sparse_validation_and_safety() {
    using namespace keisan;

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    // Issue #38: CsrMatrixView & CsrMatrix validation
    {
        // Negative row_ptr[rows] in pointer and span constructors
        std::array<int, 2> neg_rp{0, -1};
        bool threw = false;
        try {
            CsrMatrixView<const double, int> v(1, 1, neg_rp.data(), nullptr, nullptr);
            (void)v;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            std::array<int, 1> ci{0};
            std::array<double, 1> vals{1.0};
            CsrMatrixView<const double, int> v(
                1, 1,
                std::span<const int>(neg_rp),
                std::span<const int>(ci),
                std::span<const double>(vals)
            );
            (void)v;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Non-monotonic row_ptr
        std::array<int, 3> nonmono_rp{0, 2, 1};
        std::array<int, 2> ci2{0, 0};
        std::array<double, 2> vals2{1.0, 2.0};
        threw = false;
        try {
            CsrMatrixView<const double, int> v(2, 2, nonmono_rp.data(), ci2.data(), vals2.data());
            (void)v;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Negative and out-of-range col_idx in CsrMatrixView
        std::array<int, 2> ok_rp{0, 1};
        std::array<int, 1> neg_ci{-1};
        std::array<double, 1> ok_vals{1.0};
        threw = false;
        try {
            CsrMatrixView<const double, int> v(1, 2, ok_rp.data(), neg_ci.data(), ok_vals.data());
            (void)v;
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        std::array<int, 1> oob_ci{2};
        threw = false;
        try {
            CsrMatrixView<const double, int> v(1, 2, ok_rp.data(), oob_ci.data(), ok_vals.data());
            (void)v;
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // CsrMatrix constructor validation
        threw = false;
        try {
            CsrMatrix<double, int> m(2, 2, {0, 2, 1}, {0}, {1.0});
            (void)m;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            CsrMatrix<double, int> m(1, 2, {0, 1}, {-1}, {1.0});
            (void)m;
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // Issue #38: spmv, JacobiPreconditioner::setup, BlockJacobiPreconditioner::setup
    // reject mutated/invalid row_ptr or col_idx
    {
        std::array<int, 3> rp{0, 1, 2};
        std::array<int, 2> ci{0, 1};
        std::array<double, 2> vals{2.0, 3.0};
        CsrMatrixView<double, int> view(2, 2, rp.data(), ci.data(), vals.data());

        // Mutate col_idx to negative after view construction
        ci[1] = -1;
        std::array<double, 2> x{1.0, 1.0};
        std::array<double, 2> y{0.0, 0.0};

        bool threw = false;
        try {
            spmv(CsrMatrixView<const double, int>(view), std::span<const double>(x), std::span<double>(y));
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            JacobiPreconditioner<double, int> jac(view);
            (void)jac;
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            BlockJacobiPreconditioner<double, int> bjac(view, 2);
            (void)bjac;
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // Issue #38: Ilu0Preconditioner::analyze exception safety
    {
        CsrMatrix<double, int> good(2, 2, {0, 1, 2}, {0, 1}, {2.0, 3.0});
        Ilu0Preconditioner<double, int> ilu;
        ilu.analyze(good);
        ilu.factorize(good);

        std::array<int, 3> rp{0, 1, 2};
        std::array<int, 2> ci{0, 1};
        std::array<double, 2> vals{2.0, 3.0};
        CsrMatrixView<double, int> bad_view(2, 2, rp.data(), ci.data(), vals.data());
        ci[1] = 5; // out-of-range after construction

        bool analyze_threw = false;
        try {
            ilu.analyze(bad_view);
        } catch (const std::out_of_range&) {
            analyze_threw = true;
        }
        TEST_ASSERT(analyze_threw);

        bool factorize_threw = false;
        try {
            ilu.factorize(good);
        } catch (const std::logic_error&) {
            factorize_threw = true;
        }
        TEST_ASSERT(factorize_threw);
    }

    // Issue #42: Preconditioner apply() exact in-place vs partial overlap
    {
        CsrMatrix<double> A(4, 4, {0, 1, 2, 3, 4}, {0, 1, 2, 3}, {2.0, 4.0, 5.0, 10.0});
        JacobiPreconditioner<double> jac_issue42(A);
        BlockJacobiPreconditioner<double> bjac1(A, 1);
        BlockJacobiPreconditioner<double> bjac2(A, 2);
        Ilu0Preconditioner<double> ilu(A);

        // Exact in-place should succeed for Jacobi, BlockJacobi(bs=1), and Ilu0
        std::vector<double> v_jac{2.0, 8.0, 10.0, 20.0};
        jac_issue42.apply(std::span<double>(v_jac), std::span<double>(v_jac));
        TEST_ASSERT(approx_eq(v_jac[0], 1.0) && approx_eq(v_jac[1], 2.0) &&
                    approx_eq(v_jac[2], 2.0) && approx_eq(v_jac[3], 2.0));

        std::vector<double> v_bjac1{2.0, 8.0, 10.0, 20.0};
        bjac1.apply(std::span<double>(v_bjac1), std::span<double>(v_bjac1));
        TEST_ASSERT(approx_eq(v_bjac1[0], 1.0) && approx_eq(v_bjac1[1], 2.0) &&
                    approx_eq(v_bjac1[2], 2.0) && approx_eq(v_bjac1[3], 2.0));

        std::vector<double> v_ilu{2.0, 8.0, 10.0, 20.0};
        ilu.apply(std::span<double>(v_ilu), std::span<double>(v_ilu));
        TEST_ASSERT(approx_eq(v_ilu[0], 1.0) && approx_eq(v_ilu[1], 2.0) &&
                    approx_eq(v_ilu[2], 2.0) && approx_eq(v_ilu[3], 2.0));

        // BlockJacobi(bs=2) exact in-place must throw
        std::vector<double> v_bjac2{2.0, 8.0, 10.0, 20.0};
        bool threw = false;
        try {
            bjac2.apply(std::span<double>(v_bjac2), std::span<double>(v_bjac2));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Partial overlap must throw for all three preconditioners
        std::vector<double> buf(5, 1.0);
        auto in_ov = std::span<const double>(buf.data(), 4);
        auto out_ov = std::span<double>(buf.data() + 1, 4);

        threw = false;
        try { jac_issue42.apply(in_ov, out_ov); } catch (const std::invalid_argument&) { threw = true; }
        TEST_ASSERT(threw);

        threw = false;
        try { bjac1.apply(in_ov, out_ov); } catch (const std::invalid_argument&) { threw = true; }
        TEST_ASSERT(threw);

        threw = false;
        try { bjac2.apply(in_ov, out_ov); } catch (const std::invalid_argument&) { threw = true; }
        TEST_ASSERT(threw);

        threw = false;
        try { ilu.apply(in_ov, out_ov); } catch (const std::invalid_argument&) { threw = true; }
        TEST_ASSERT(threw);

        // Same pointer but distinct same-size element types must not be treated as exact in-place
        {
            std::array<double, 2> alias_buf{1.0, 2.0};
            std::span<const std::uint64_t> in_u64(
                reinterpret_cast<const std::uint64_t*>(alias_buf.data()), 2);
            std::span<double> out_d(alias_buf.data(), 2);

            threw = false;
            try { jac_issue42.apply(in_u64, out_d); } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);

            threw = false;
            try { bjac1.apply(in_u64, out_d); } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);

            threw = false;
            try { ilu.apply(in_u64, out_d); } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);
        }
    }

    // Issue #42: CsrMatrix::from_dense & Ilu0Preconditioner narrow IndexT overflow
    {
        // cols > uint8_t max
        std::vector<double> wide_row(260, 0.0);
        bool threw = false;
        try {
            auto m = CsrMatrix<double, std::uint8_t>::from_dense(wide_row.data(), 1, 260);
            (void)m;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // nnz > uint8_t max
        std::vector<double> dense_20x20(400, 1.0);
        threw = false;
        try {
            auto m = CsrMatrix<double, std::uint8_t>::from_dense(dense_20x20.data(), 20, 20);
            (void)m;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Ilu0Preconditioner sentinel collision: 16x16 dense has 256 nonzeros >= kInvalidIndex (255)
        aligned_vector<std::uint8_t> rp(17);
        aligned_vector<std::uint8_t> ci;
        aligned_vector<double> vals;
        for (std::size_t r = 0; r < 16; ++r) {
            rp[r] = static_cast<std::uint8_t>(r * 16);
            for (std::size_t c = 0; c < 16; ++c) {
                if (r == 15 && c == 15) continue; // 255 entries total == kInvalidIndex
                ci.push_back(static_cast<std::uint8_t>(c));
                vals.push_back(r == c ? 20.0 : 0.1);
            }
        }
        rp[16] = 255;
        CsrMatrix<double, std::uint8_t> big_u8(16, 16, std::move(rp), std::move(ci), std::move(vals));
        Ilu0Preconditioner<double, std::uint8_t> ilu_u8;
        threw = false;
        try {
            ilu_u8.analyze(big_u8);
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // Issue #42: gmres_scratch_size overflow guard
    {
        bool threw = false;
        try {
            auto sz = gmres_scratch_size(std::numeric_limits<std::size_t>::max() / 2, 10);
            (void)sz;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            auto sz = gmres_preconditioned_scratch_size(std::numeric_limits<std::size_t>::max(), 1);
            (void)sz;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
        threw = false;
        try { (void)cg_scratch_size(max_sz / 3 + 1); } catch (const std::length_error&) { threw = true; }
        TEST_ASSERT(threw);
        threw = false;
        try { (void)cg_preconditioned_scratch_size(max_sz / 4 + 1); } catch (const std::length_error&) { threw = true; }
        TEST_ASSERT(threw);
        threw = false;
        try { (void)bicgstab_scratch_size(max_sz / 6 + 1); } catch (const std::length_error&) { threw = true; }
        TEST_ASSERT(threw);
        threw = false;
        try { (void)bicgstab_preconditioned_scratch_size(max_sz / 7 + 1); } catch (const std::length_error&) { threw = true; }
        TEST_ASSERT(threw);
        TEST_ASSERT(cg_scratch_size(max_sz / 3) == 3 * (max_sz / 3));
    }
    // Issue #42: Ilu0Preconditioner rejects stale sparsity patterns
    {
        CsrMatrix<double, int> A1(
            3, 3,
            {0, 2, 4, 6},
            {0, 1, 1, 2, 0, 2},
            {4.0, -1.0, 4.0, -1.0, -1.0, 4.0}
        );
        CsrMatrix<double, int> A2(
            3, 3,
            {0, 2, 4, 6},
            {0, 2, 0, 1, 1, 2},
            {4.0, -1.0, -1.0, 4.0, -1.0, 4.0}
        );
        Ilu0Preconditioner<double, int> reused;
        reused.analyze(A1);
        reused.factorize(A1);

        bool threw = false;
        try {
            reused.factorize(A2);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            reused.update(A2);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Reusing the analyzed pattern with new values still succeeds and matches a fresh setup.
        CsrMatrix<double, int> A1_scaled(
            3, 3,
            {0, 2, 4, 6},
            {0, 1, 1, 2, 0, 2},
            {8.0, -2.0, 8.0, -2.0, -2.0, 8.0}
        );
        reused.factorize(A1_scaled);
        Ilu0Preconditioner<double, int> fresh(A1_scaled);

        std::vector<double> in{1.0, 2.0, 3.0};
        std::vector<double> out_reused(3, 0.0);
        std::vector<double> out_fresh(3, 0.0);
        reused.apply(std::span<double>(in), std::span<double>(out_reused));
        fresh.apply(std::span<double>(in), std::span<double>(out_fresh));
        for (std::size_t i = 0; i < 3; ++i) {
            TEST_ASSERT(approx_eq(out_reused[i], out_fresh[i]));
        }
    }
#endif

    // Issue #42: gmres_solve with max_iters == 0 reports true initial residual norm
    {
        CsrMatrix<double> A(2, 2, {0, 1, 2}, {0, 1}, {2.0, 3.0});
        std::vector<double> b{3.0, 4.0};
        std::vector<double> x{0.0, 0.0};
        std::vector<double> scratch(gmres_scratch_size(2, 2), 0.0);
        auto res = gmres_solve(
            A,
            std::span<const double>(b),
            std::span<double>(x),
            std::span<double>(scratch),
            2, 1e-10, 0
        );
        TEST_ASSERT(!res.converged);
        TEST_ASSERT(res.iterations == 0);
        TEST_ASSERT(res.status == KrylovStatus::max_iterations);
        TEST_ASSERT(approx_eq(res.residual_norm, 5.0));
    }

    // Bug-hunter regressions: signed drop_tol extremes, zero-column GMRES
    // breakdown, subnormal GMRES normalization, and complex CG non-finite detection.
    {
        std::array<int, 4> dense{std::numeric_limits<int>::min(), 0, 0, 5};
        auto A = CsrMatrix<int>::from_dense(dense.data(), 2, 2, 1);
        TEST_ASSERT(A.nnz() == 2);
        TEST_ASSERT(A.values()[0] == std::numeric_limits<int>::min());
        TEST_ASSERT(A.values()[1] == 5);
        TEST_ASSERT(A.col_idx()[0] == 0 && A.col_idx()[1] == 1);
    }
    {
        std::array<double, 4> dense0{0.0, 0.0, 0.0, 1.0};
        auto A0 = CsrMatrix<double>::from_dense(dense0.data(), 2, 2);
        std::array<double, 2> b0{1.0, 0.0};
        std::array<double, 2> x0{0.0, 0.0};
        std::vector<double> scratch0(gmres_scratch_size(2, 2), 0.0);
        bool observed_zero = false;
        int callbacks = 0;
        auto obs0 = [&](std::size_t, double r) {
            ++callbacks;
            if (r == 0.0) observed_zero = true;
        };
        auto r0 = gmres_solve(A0.view(), std::span<const double>(b0), std::span<double>(x0),
                              std::span<double>(scratch0), obs0, 2, 1e-12, 20);
        TEST_ASSERT(!r0.converged && r0.status == KrylovStatus::breakdown);
        TEST_ASSERT(r0.iterations == 0 && r0.residual_norm == 1.0);
        TEST_ASSERT(callbacks == 1 && !observed_zero);

        std::array<double, 4> dense1{1.0, 0.0, 0.0, 0.0};
        auto A1 = CsrMatrix<double>::from_dense(dense1.data(), 2, 2);
        std::array<double, 2> b1{1.0, 1.0};
        std::array<double, 2> x1{0.0, 0.0};
        std::vector<double> scratch1(gmres_scratch_size(2, 1), 0.0);
        observed_zero = false;
        callbacks = 0;
        auto obs1 = [&](std::size_t, double r) {
            ++callbacks;
            if (r == 0.0) observed_zero = true;
        };
        auto r1 = gmres_solve(A1.view(), std::span<const double>(b1), std::span<double>(x1),
                              std::span<double>(scratch1), obs1, 1, 1e-12, 20);
        TEST_ASSERT(!r1.converged && r1.status == KrylovStatus::breakdown);
        TEST_ASSERT(std::isfinite(r1.residual_norm) && r1.residual_norm > 0.0);
        TEST_ASSERT(callbacks > 0 && !observed_zero);
        std::array<double, 2> y1{0.0, 0.0};
        spmv(A1.view(), std::span<const double>(x1), std::span<double>(y1));
        TEST_ASSERT(approx_eq(r1.residual_norm, std::hypot(b1[0] - y1[0], b1[1] - y1[1])));
    }
    {
        std::array<double, 4> dense{2.0, 0.0, 0.0, 2.0};
        auto A = CsrMatrix<double>::from_dense(dense.data(), 2, 2);
        std::array<double, 2> b{1e-320, 0.0};
        std::array<double, 2> x{0.0, 0.0};
        std::vector<double> scratch(gmres_scratch_size(2, 2), 0.0);
        KrylovResult<double> res{};
        {
            ZeroMallocGuard guard("gmres_subnormal");
            res = gmres_solve(A.view(), std::span<const double>(b), std::span<double>(x),
                              std::span<double>(scratch), 2, 1e-8, 20);
        }
        TEST_ASSERT(res.converged && res.status == KrylovStatus::converged);
        TEST_ASSERT(std::abs(2.0 * x[0] - 1e-320) <= 1e-323 && x[1] == 0.0);

        x = {0.0, 0.0};
        std::vector<double> precond_scratch(gmres_preconditioned_scratch_size(2, 2), 0.0);
        auto identity = [](std::span<const double> in, std::span<double> out) {
            for (std::size_t i = 0; i < in.size(); ++i) out[i] = in[i];
        };
        res = gmres_solve(A.view(), std::span<const double>(b), std::span<double>(x),
                          std::span<double>(precond_scratch), identity, 2, 1e-8, 20);
        TEST_ASSERT(res.converged && res.status == KrylovStatus::converged);
        TEST_ASSERT(std::abs(2.0 * x[0] - 1e-320) <= 1e-323 && x[1] == 0.0);

        std::array<float, 4> dense_f{1.0f, 0.0f, 1e-40f, 1.0f};
        auto Af = CsrMatrix<float>::from_dense(dense_f.data(), 2, 2);
        std::array<float, 2> bf{1.0f, 0.0f};
        std::array<float, 2> xf{0.0f, 0.0f};
        std::vector<float> scratch_f(gmres_scratch_size(2, 2), 0.0f);
        auto rf = gmres_solve(Af.view(), std::span<const float>(bf), std::span<float>(xf),
                              std::span<float>(scratch_f), 2, 0.0f, 20, 0.0f);
        TEST_ASSERT(rf.converged && rf.status == KrylovStatus::converged);
        TEST_ASSERT(std::abs(xf[1] + 1e-40f) <= 1e-43f);
    }
    {
        std::array<std::complex<double>, 1> dense{std::complex<double>{1.0, 0.0}};
        auto A = CsrMatrix<std::complex<double>>::from_dense(dense.data(), 1, 1);
        std::array<std::complex<double>, 1> b{std::complex<double>{1e200, 0.0}};
        std::array<std::complex<double>, 1> x{std::complex<double>{0.0, 0.0}};
        std::vector<std::complex<double>> scratch(
            cg_preconditioned_scratch_size(1), std::complex<double>{}
        );
        auto bad_precond = [](std::span<const std::complex<double>>, std::span<std::complex<double>> out) {
            for (auto& value : out) value = {0.0, 1e200};
        };
        auto res = cg_solve(
            A.view(), std::span<const std::complex<double>>(b),
            std::span<std::complex<double>>(x), std::span<std::complex<double>>(scratch),
            bad_precond, 1e-8, 10
        );
        TEST_ASSERT(!res.converged && res.status == KrylovStatus::non_finite);
        TEST_ASSERT(std::isfinite(res.residual_norm));
        TEST_ASSERT((x[0] == std::complex<double>{0.0, 0.0}));
    }
}

void test_issues_39_40_44() {
    using namespace keisan;

#if !defined(KEISAN_STRICT_ZERO_MALLOC)
    // Issue #39: assign_parallel into empty and growing std::vector without pointer UB
    {
        std::vector<double> src_small{1.0, 2.0, 3.0, 4.0, 5.0};
        std::vector<double> dst_empty_small;
        assign_parallel(dst_empty_small, 2.0 * src_small + 1.0);
        TEST_ASSERT(dst_empty_small.size() == src_small.size());
        for (std::size_t i = 0; i < src_small.size(); ++i) {
            TEST_ASSERT(approx_eq(dst_empty_small[i], 2.0 * src_small[i] + 1.0, 1e-12));
        }

        constexpr std::size_t large_n = 131072;
        std::vector<double> src_large(large_n);
        for (std::size_t i = 0; i < large_n; ++i) {
            src_large[i] = static_cast<double>(i % 17) * 0.5;
        }

        std::vector<double> dst_empty_large;
        assign_parallel(dst_empty_large, 2.0 * src_large + 3.0);
        TEST_ASSERT(dst_empty_large.size() == large_n);
        TEST_ASSERT(approx_eq(dst_empty_large[0], 3.0, 1e-12));
        TEST_ASSERT(approx_eq(dst_empty_large[large_n - 1], 2.0 * src_large[large_n - 1] + 3.0, 1e-12));

        std::vector<double> dst_grow(10, 1.0);
        dst_grow.shrink_to_fit();
        assign_parallel(dst_grow, src_large + 1.0);
        TEST_ASSERT(dst_grow.size() == large_n);
        TEST_ASSERT(approx_eq(dst_grow[0], 1.0, 1e-12));
        TEST_ASSERT(approx_eq(dst_grow[large_n - 1], src_large[large_n - 1] + 1.0, 1e-12));

        std::vector<double> dst_reserved;
        dst_reserved.reserve(10);
        assign_parallel(dst_reserved, src_large * 3.0);
        TEST_ASSERT(dst_reserved.size() == large_n);
        TEST_ASSERT(approx_eq(dst_reserved[5], src_large[5] * 3.0, 1e-12));
    }
#endif

    // Issue #40: assign_strided_impl exact overlap & tight buffer (no past-the-end pointer UB)
    {
        constexpr std::size_t stride = 3;
        const std::size_t lengths[] = {1, 3, 4, 5, 7, 8, 9, 12, 16, 17};
        for (const std::size_t n : lengths) {
            const std::size_t buf_len = (n - 1) * stride + 1;
            std::vector<double> buf(buf_len, -999.0);
            for (std::size_t i = 0; i < n; ++i) {
                buf[i * stride] = static_cast<double>(i + 1);
            }
            StridedSpan<double> s(buf.data(), n, stride);

            // Exact overlap: s = s * 2.0 (must not violate KEISAN_RESTRICT)
            assign(s, s * 2.0);
            for (std::size_t i = 0; i < n; ++i) {
                TEST_ASSERT(approx_eq(buf[i * stride], 2.0 * static_cast<double>(i + 1), 1e-12));
            }

            // Disjoint tight buffer: s = a + b
            std::vector<double> a(n), b(n);
            for (std::size_t i = 0; i < n; ++i) {
                a[i] = static_cast<double>(i) * 1.5;
                b[i] = 10.0;
            }
            assign(s, a + b);
            for (std::size_t i = 0; i < n; ++i) {
                TEST_ASSERT(approx_eq(buf[i * stride], a[i] + b[i], 1e-12));
            }
        }
    }

    // Issue #44 (1): OpConj on real SIMD-eligible vectors
    {
        std::vector<float> vf{1.0f, -2.5f, 3.25f, 4.0f, -5.0f, 6.0f, 7.0f, 8.0f, 9.0f};
        auto cf = keisan::conj(vf).eval();
        TEST_ASSERT(cf.size() == vf.size());
        for (std::size_t i = 0; i < vf.size(); ++i) {
            TEST_ASSERT(cf[i] == vf[i]);
        }

        std::vector<double> vd{1.0, -2.5, 3.25, 4.0, -5.0};
        auto cd = keisan::conj(vd).eval();
        TEST_ASSERT(cd.size() == vd.size());
        for (std::size_t i = 0; i < vd.size(); ++i) {
            TEST_ASSERT(cd[i] == vd[i]);
        }
    }

    // Issue #44 (2): norm_l2_parallel<double> on large complex<float> without float overflow
    {
        constexpr std::size_t large_n = 131072;
        std::vector<std::complex<float>> vc(large_n, std::complex<float>(0.0f, 0.0f));
        vc[0] = std::complex<float>(3e38f, 3e38f);
        vc[large_n - 1] = std::complex<float>(3e38f, 3e38f);
        const double expected = keisan::norm_l2<double>(vc);
        const double actual = keisan::norm_l2_parallel<double>(vc);
        TEST_ASSERT(std::isfinite(expected));
        TEST_ASSERT(std::isfinite(actual));
        TEST_ASSERT(approx_eq(actual, expected, expected * 1e-6));
    }

    // Issue #44 (3): constexpr NeumaierAcc::add overflow/inf returns +Inf, not NaN
    {
        constexpr auto inf_sum = []() {
            std::array<double, 2> arr{std::numeric_limits<double>::infinity(), 1.0};
            return keisan::sum_compensated(arr);
        }();
        static_assert(inf_sum == std::numeric_limits<double>::infinity());
        TEST_ASSERT(inf_sum == std::numeric_limits<double>::infinity());

        std::array<double, 2> runtime_overflow{1e308, 1e308};
        TEST_ASSERT(keisan::sum_compensated(runtime_overflow) == std::numeric_limits<double>::infinity());
    }
}

void test_issue_52_mdspan_regressions() {
#if defined(KEISAN_HAS_STD_MDSPAN)
    using namespace keisan;

    // 1. to_mdspan() on empty / zero-stride views must produce positive strides (>= 1)
    {
        MatrixView<double> empty_mv;
        auto m_empty = empty_mv.to_mdspan();
        TEST_ASSERT(m_empty.extent(0) == 0 && m_empty.extent(1) == 0);
        TEST_ASSERT(m_empty.mapping().stride(0) >= 1);
        TEST_ASSERT(m_empty.mapping().stride(1) == 1);

        MatrixView<double> zero_cols_mv(nullptr, 3, 0);
        auto m_zc = zero_cols_mv.to_mdspan();
        TEST_ASSERT(m_zc.extent(0) == 3 && m_zc.extent(1) == 0);
        TEST_ASSERT(m_zc.mapping().stride(0) >= 1);
        TEST_ASSERT(m_zc.mapping().stride(1) == 1);

        MatrixView<double> zero_rows_mv(nullptr, 0, 3);
        auto m_zr = zero_rows_mv.to_mdspan();
        TEST_ASSERT(m_zr.extent(0) == 0 && m_zr.extent(1) == 3);
        TEST_ASSERT(m_zr.mapping().stride(0) >= 1);
        TEST_ASSERT(m_zr.mapping().stride(1) == 1);

        TensorView3D<double> empty_tv;
        auto t_empty = empty_tv.to_mdspan();
        TEST_ASSERT(t_empty.extent(0) == 0 && t_empty.extent(1) == 0 && t_empty.extent(2) == 0);
        TEST_ASSERT(t_empty.mapping().stride(0) >= 1);
        TEST_ASSERT(t_empty.mapping().stride(1) >= 1);
        TEST_ASSERT(t_empty.mapping().stride(2) == 1);

        TensorView3D<double> zero_x_tv(nullptr, 0, 3, 2);
        auto t_zx = zero_x_tv.to_mdspan();
        TEST_ASSERT(t_zx.mapping().stride(0) >= 1);
        TEST_ASSERT(t_zx.mapping().stride(1) >= 1);
        TEST_ASSERT(t_zx.mapping().stride(2) == 1);

        TensorView3D<double> zero_y_tv(nullptr, 3, 0, 2);
        auto t_zy = zero_y_tv.to_mdspan();
        TEST_ASSERT(t_zy.mapping().stride(0) >= 1);
        TEST_ASSERT(t_zy.mapping().stride(1) >= 1);
        TEST_ASSERT(t_zy.mapping().stride(2) == 1);
    }

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    // 2. MatrixView(mdspan) must reject overlapping outer stride (stride(0) < extent(1)) when rows > 1
    {
        std::array<double, 16> buf{};
        using ext2_t = std::dextents<std::size_t, 2>;
        using map2_t = std::layout_stride::mapping<ext2_t>;

        map2_t bad_map(ext2_t(2, 4), std::array<std::size_t, 2>{2, 1});
        std::mdspan<double, ext2_t, std::layout_stride> bad_md(buf.data(), bad_map);
        bool threw = false;
        try {
            MatrixView<double> mv(bad_md);
            (void)mv;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Single-row view with stride(0) < extent(1) is non-overlapping and allowed
        map2_t single_row_map(ext2_t(1, 4), std::array<std::size_t, 2>{2, 1});
        std::mdspan<double, ext2_t, std::layout_stride> single_row_md(buf.data(), single_row_map);
        MatrixView<double> single_mv(single_row_md);
        TEST_ASSERT(single_mv.rows() == 1 && single_mv.cols() == 4);

        // Valid strided 2D mdspan
        map2_t ok_map(ext2_t(2, 4), std::array<std::size_t, 2>{5, 1});
        std::mdspan<double, ext2_t, std::layout_stride> ok_md(buf.data(), ok_map);
        MatrixView<double> ok_mv(ok_md);
        TEST_ASSERT(ok_mv.rows() == 2 && ok_mv.cols() == 4 && ok_mv.row_stride() == 5);
    }

    // 3. TensorView3D(mdspan) must reject overlapping stride_y and stride_z
    {
        std::array<double, 64> buf{};
        using ext3_t = std::dextents<std::size_t, 3>;
        using map3_t = std::layout_stride::mapping<ext3_t>;

        // Overlapping stride_y < nx when ny > 1
        map3_t bad_y_map(ext3_t(2, 3, 4), std::array<std::size_t, 3>{20, 2, 1});
        std::mdspan<double, ext3_t, std::layout_stride> bad_y_md(buf.data(), bad_y_map);
        bool threw = false;
        try {
            TensorView3D<double> tv(bad_y_md);
            (void)tv;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Overlapping stride_z < ny * stride_y when nz > 1, ny > 1
        map3_t bad_z_map(ext3_t(2, 3, 4), std::array<std::size_t, 3>{8, 4, 1});
        std::mdspan<double, ext3_t, std::layout_stride> bad_z_md(buf.data(), bad_z_map);
        threw = false;
        try {
            TensorView3D<double> tv(bad_z_md);
            (void)tv;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Overlapping stride_z < nx when nz > 1, ny == 1
        map3_t bad_z_ny1_map(ext3_t(2, 1, 4), std::array<std::size_t, 3>{2, 4, 1});
        std::mdspan<double, ext3_t, std::layout_stride> bad_z_ny1_md(buf.data(), bad_z_ny1_map);
        threw = false;
        try {
            TensorView3D<double> tv(bad_z_ny1_md);
            (void)tv;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        // Valid strided 3D mdspan
        map3_t ok_map(ext3_t(2, 3, 4), std::array<std::size_t, 3>{16, 5, 1});
        std::mdspan<double, ext3_t, std::layout_stride> ok_md(buf.data(), ok_map);
        TensorView3D<double> ok_tv(ok_md);
        TEST_ASSERT(ok_tv.nx() == 4 && ok_tv.ny() == 3 && ok_tv.nz() == 2);
        TEST_ASSERT(ok_tv.stride_y() == 5 && ok_tv.stride_z() == 16);
    }
#endif // !defined(KEISAN_NO_CHECKS)
#endif // defined(KEISAN_HAS_STD_MDSPAN)
}

void test_issues_47_51() {
    using namespace keisan;

    // Issue #47: gmres_solve must not silently corrupt b when x aliases b across restart cycles
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    {
        constexpr std::size_t n = 20;
        constexpr std::size_t restart = 5;
        aligned_vector<std::size_t> rp(n + 1, 0);
        aligned_vector<std::size_t> ci;
        aligned_vector<double> vals;
        for (std::size_t r = 0; r < n; ++r) {
            if (r > 0) {
                ci.push_back(r - 1);
                vals.push_back(-1.0);
            }
            ci.push_back(r);
            vals.push_back(4.0);
            if (r + 1 < n) {
                ci.push_back(r + 1);
                vals.push_back(-0.5);
            }
            rp[r + 1] = ci.size();
        }
        CsrMatrix<double> A(n, n, std::move(rp), std::move(ci), std::move(vals));
        std::vector<double> b(n, 1.0);
        std::vector<double> scratch(gmres_scratch_size(n, restart), 0.0);

        bool threw = false;
        try {
            (void)gmres_solve(A, std::span<const double>(b), std::span<double>(b), std::span<double>(scratch), restart, 1e-10, 50);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        WorkspaceArena arena((gmres_scratch_size(n, restart) + 16) * sizeof(double));
        threw = false;
        try {
            (void)gmres_solve(A, std::span<const double>(b), std::span<double>(b), arena, restart, 1e-10, 50);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
#endif

    // Krylov solvers reject scratch/b/x/matrix storage aliasing and report true residual on valid solves
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    {
        constexpr std::size_t n = 4;
        CsrMatrix<double> A(
            n, n,
            {0, 2, 5, 8, 10},
            {0, 1, 0, 1, 2, 1, 2, 3, 2, 3},
            {4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0}
        );
        std::vector<double> b{1.0, 2.0, 3.0, 4.0};
        const std::size_t cg_req = cg_scratch_size(n);
        const std::size_t bi_req = bicgstab_scratch_size(n);
        const std::size_t gm_req = gmres_scratch_size(n, 2);

        bool threw = false;

        // cg: scratch aliases x and b
        {
            std::vector<double> buf(cg_req, 0.0);
            threw = false;
            try {
                (void)cg_solve(A, std::span<const double>(b),
                    std::span<double>(buf.data(), n), std::span<double>(buf), 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);
        }
        {
            std::vector<double> bbuf(cg_req, 0.0);
            std::copy(b.begin(), b.end(), bbuf.begin());
            std::vector<double> x(n, 0.0);
            threw = false;
            try {
                (void)cg_solve(A, std::span<const double>(bbuf.data(), n),
                    std::span<double>(x), std::span<double>(bbuf), 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);
        }
        // bicgstab: scratch aliases x and b
        {
            std::vector<double> buf(bi_req, 0.0);
            threw = false;
            try {
                (void)bicgstab_solve(A, std::span<const double>(b),
                    std::span<double>(buf.data(), n), std::span<double>(buf), 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);
        }
        {
            std::vector<double> bbuf(bi_req, 0.0);
            std::copy(b.begin(), b.end(), bbuf.begin());
            std::vector<double> x(n, 0.0);
            threw = false;
            try {
                (void)bicgstab_solve(A, std::span<const double>(bbuf.data(), n),
                    std::span<double>(x), std::span<double>(bbuf), 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);
        }
        // gmres: scratch aliases x and b
        {
            std::vector<double> buf(gm_req, 0.0);
            threw = false;
            try {
                (void)gmres_solve(A, std::span<const double>(b),
                    std::span<double>(buf.data(), n), std::span<double>(buf), 2, 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);
        }
        {
            std::vector<double> bbuf(gm_req, 0.0);
            std::copy(b.begin(), b.end(), bbuf.begin());
            std::vector<double> x(n, 0.0);
            threw = false;
            try {
                (void)gmres_solve(A, std::span<const double>(bbuf.data(), n),
                    std::span<double>(x), std::span<double>(bbuf), 2, 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);
        }
        // scratch aliases matrix values; x aliases matrix values; b aliases x
        {
            std::vector<std::size_t> rp{0, 2, 5, 8, 10};
            std::vector<std::size_t> ci{0, 1, 0, 1, 2, 1, 2, 3, 2, 3};
            std::vector<double> storage(cg_req, 0.0);
            double vals_init[10] = {4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0};
            std::copy(vals_init, vals_init + 10, storage.begin());
            CsrMatrixView<double> alias_A(n, n, rp.data(), ci.data(), storage.data());
            std::vector<double> x(n, 0.0);
            std::vector<double> scratch(cg_req, 0.0);

            threw = false;
            try {
                (void)cg_solve(alias_A, std::span<const double>(b),
                    std::span<double>(x), std::span<double>(storage), 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);

            threw = false;
            try {
                (void)cg_solve(alias_A, std::span<const double>(b),
                    std::span<double>(storage.data(), n), std::span<double>(scratch), 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);

            threw = false;
            try {
                (void)cg_solve(A, std::span<const double>(b),
                    std::span<double>(b), std::span<double>(scratch), 1e-12, 100);
            } catch (const std::invalid_argument&) { threw = true; }
            TEST_ASSERT(threw);
        }
        // Valid non-aliased solves converge and satisfy the true residual
        {
            std::vector<double> x_cg(n, 0.0);
            std::vector<double> s_cg(cg_req, 0.0);
            auto r_cg = cg_solve(A, std::span<const double>(b), std::span<double>(x_cg), std::span<double>(s_cg), 1e-12, 100);
            std::vector<double> y(n, 0.0);
            spmv(A, std::span<const double>(x_cg), std::span<double>(y));
            double true_res_cg = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double d = b[i] - y[i];
                true_res_cg += d * d;
            }
            true_res_cg = std::sqrt(true_res_cg);
            TEST_ASSERT(r_cg.converged && true_res_cg < 1e-9);

            std::vector<double> x_bi(n, 0.0);
            std::vector<double> s_bi(bi_req, 0.0);
            auto r_bi = bicgstab_solve(A, std::span<const double>(b), std::span<double>(x_bi), std::span<double>(s_bi), 1e-12, 100);
            spmv(A, std::span<const double>(x_bi), std::span<double>(y));
            double true_res_bi = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double d = b[i] - y[i];
                true_res_bi += d * d;
            }
            true_res_bi = std::sqrt(true_res_bi);
            TEST_ASSERT(r_bi.converged && true_res_bi < 1e-9);
        }
    }
#endif

    // Issue #51 (1): spmv rejects output_vec aliasing matrix.values(), matrix.row_ptr(), or matrix.col_idx()
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    {
        std::vector<std::size_t> rp{0, 2, 4};
        std::vector<std::size_t> ci{0, 1, 0, 1};
        std::vector<double> vals{1.0, 2.0, 3.0, 4.0};
        std::vector<double> x{1.0, 1.0};

        CsrMatrixView<double, std::size_t> A_mut(2, 2, rp.data(), ci.data(), vals.data());
        bool threw = false;
        try {
            spmv(A_mut, std::span<const double>(x), std::span<double>(vals.data(), 2));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        std::vector<std::size_t> x_idx{1, 1};
        threw = false;
        try {
            spmv(A_mut, std::span<const std::size_t>(x_idx), std::span<std::size_t>(rp.data(), 2));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            spmv(A_mut, std::span<const std::size_t>(x_idx), std::span<std::size_t>(ci.data(), 2));
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
#endif

    // Issue #51 (2): spmv with rows > 0 && cols == 0 zeroes output_vec
    {
        std::array<std::size_t, 4> rp{0, 0, 0, 0};
        CsrMatrixView<const double, std::size_t> A(3, 0, rp.data(), nullptr, nullptr);
        std::vector<double> x;
        std::vector<double> y{1.5, -2.5, 3.5};
        spmv(A, std::span<const double>(x), std::span<double>(y));
        TEST_ASSERT(y[0] == 0.0 && y[1] == 0.0 && y[2] == 0.0);
    }

    // Issue #51 (3a): cg_solve with max_iters == 0 returns max_iterations without calling preconditioner
    {
        CsrMatrix<double> A(2, 2, {0, 1, 2}, {0, 1}, {2.0, 3.0});
        std::vector<double> b{2.0, 3.0};
        std::vector<double> x{0.0, 0.0};
        std::vector<double> scratch(cg_preconditioned_scratch_size(2), 0.0);
        int precond_calls = 0;
        auto precond = [&](std::span<const double> in, std::span<double> out) {
            ++precond_calls;
            for (std::size_t i = 0; i < in.size(); ++i) out[i] = in[i];
        };
        auto res = cg_solve(A, std::span<const double>(b), std::span<double>(x), std::span<double>(scratch), precond, 1e-10, 0);
        TEST_ASSERT(!res.converged);
        TEST_ASSERT(res.status == KrylovStatus::max_iterations);
        TEST_ASSERT(res.iterations == 0);
        TEST_ASSERT(precond_calls == 0);
    }

    // Issue #51 (3b): BlockJacobiPreconditioner::setup falls back to identity when block has NaN off-diagonal
    {
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        // Below-diagonal NaN
        {
            CsrMatrix<double> A(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {2.0, 0.5, qnan, 3.0});
            BlockJacobiPreconditioner<double> precond(A, 2);
            std::array<double, 2> in{1.5, -2.5};
            std::array<double, 2> out{0.0, 0.0};
            precond.apply(std::span<const double>(in), std::span<double>(out));
            TEST_ASSERT(out[0] == 1.5 && out[1] == -2.5);
        }
        // Above-diagonal NaN
        {
            CsrMatrix<double> A(2, 2, {0, 2, 4}, {0, 1, 0, 1}, {2.0, qnan, 0.5, 3.0});
            BlockJacobiPreconditioner<double> precond(A, 2);
            std::array<double, 2> in{1.5, -2.5};
            std::array<double, 2> out{0.0, 0.0};
            precond.apply(std::span<const double>(in), std::span<double>(out));
            TEST_ASSERT(out[0] == 1.5 && out[1] == -2.5);
            TEST_ASSERT(precond.has_singular_blocks() && precond.singular_blocks() == 1);
        }
        // Tiny finite pivot whose reciprocal overflows falls back to identity and stays finite
        {
            const double tiny = 1e-310;
            CsrMatrix<double> A(2, 2, {0, 1, 2}, {0, 1}, {tiny, 1.0});
            BlockJacobiPreconditioner<double> precond(A, 2);
            TEST_ASSERT(precond.has_singular_blocks() && precond.singular_blocks() == 1);
            const auto& inv = precond.inv_blocks();
            TEST_ASSERT(inv.size() == 4);
            TEST_ASSERT(inv[0] == 1.0 && inv[1] == 0.0 && inv[2] == 0.0 && inv[3] == 1.0);
            std::array<double, 2> in{3.0, -7.0};
            std::array<double, 2> out{0.0, 0.0};
            precond.apply(std::span<const double>(in), std::span<double>(out));
            TEST_ASSERT(out[0] == 3.0 && out[1] == -7.0);
        }
    }
}

void test_validation_and_overflow_hardening() {
    using namespace keisan;
    std::cout << "[TEST] Validation and size-overflow hardening...\n";

    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();

    // Pure overflow checks remain available in every macro configuration.
    {
        TEST_ASSERT(detail::check_matrix_mdspan_strides(2, 2, max_sz, 1) ==
                    detail::ViewCheckStatus::overflow);
        TEST_ASSERT(detail::check_matrix_mdspan_strides(max_sz / 2 + 1, 2, max_sz, 1) ==
                    detail::ViewCheckStatus::overflow);
        TEST_ASSERT(detail::check_tensor3d_mdspan_strides(2, 2, 2, 1, 2, max_sz) ==
                    detail::ViewCheckStatus::overflow);
        TEST_ASSERT(detail::check_tensor3d_mdspan_strides(2, 2, 2, 1, max_sz / 2 + 1, 4) ==
                    detail::ViewCheckStatus::overflow);
    }

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    // Raw view constructors validate dimensions, null pointers, and strides at runtime in
    // release builds (not only via debug assertions).
    {
        std::array<double, 8> buf{};
        bool threw = false;
        try {
            MatrixView<double> bad(buf.data(), max_sz / 2 + 1, 2);
            (void)bad;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            MatrixView<double> bad(nullptr, 2, 2);
            (void)bad;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            MatrixView<double> bad(buf.data(), 2, 2, max_sz);
            (void)bad;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            MatrixView<double, 2, 2> bad(nullptr);
            (void)bad;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            TensorView3D<double> bad(buf.data(), max_sz / 2 + 1, 2, 1);
            (void)bad;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            TensorView3D<double> bad(nullptr, 2, 2, 2);
            (void)bad;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            TensorView3D<double> bad(buf.data(), 4, 2, 2, 3, 8);
            (void)bad;
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            TensorView3D<double> bad(buf.data(), 2, 2, 2, 2, max_sz);
            (void)bad;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // CSR construction and dense conversion reject overflowing row_ptr sizes / element counts.
    {
        bool threw = false;
        try {
            aligned_vector<int> rp(1, 0);
            CsrMatrix<double, int> bad(max_sz, 1, std::move(rp), {}, {});
            (void)bad;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        std::array<double, 1> dense{1.0};
        threw = false;
        try {
            auto bad = CsrMatrix<double>::from_dense(dense.data(), max_sz, 1);
            (void)bad;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);

        threw = false;
        try {
            auto bad = CsrMatrix<double>::from_dense(dense.data(), 2, max_sz / 2 + 1);
            (void)bad;
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // CsrMatrixView::nnz validates mutated/invalid row_ptr instead of reading it unchecked.
    {
        std::array<int, 3> rp{0, 1, 2};
        std::array<int, 2> ci{0, 1};
        std::array<double, 2> vals{2.0, 3.0};
        CsrMatrixView<const double, int> view(2, 2, rp.data(), ci.data(), vals.data());
        TEST_ASSERT(view.nnz() == 2);
        rp[0] = 1;
        bool threw = false;
        try {
            (void)view.nnz();
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // spmv rejects overflowing byte spans before pointer arithmetic or workspace use.
    {
        std::array<int, 2> rp{0, 0};
        CsrMatrixView<const double, int> A(1, max_sz, rp.data(), nullptr, nullptr);
        double dummy_in = 0.0;
        std::span<const double> huge_in(&dummy_in, max_sz);
        std::array<double, 1> y{1.0};
        bool threw = false;
        try {
            spmv(A, huge_in, std::span<double>(y));
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
#endif
}

void test_issue_48_regressions() {
    using namespace keisan;
    std::cout << "[TEST] Issue #48 regressions (scatter_add negative signed index & contract_axis_rectangular overflow)...\n";

    // 1. scatter_add with signed negative index must throw std::out_of_range (under !KEISAN_NO_CHECKS)
    //    instead of wrapping max_idx + 1 to 0 and bypassing overlap detection.
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    {
        double buf[4] = {1.0, 2.0, 3.0, 4.0};
        const int neg_idx[2] = {-1, 0};
        bool threw = false;
        try {
            scatter_add(buf, buf, neg_idx, 2);
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
#endif

#if !defined(KEISAN_NO_EXCEPTIONS)
    // 2. contract_axis_rectangular: od * in_axis_dim overflow must throw std::length_error
    {
        const double dummy_mat[1] = {1.0};
        const float dummy_in[1] = {1.0f};
        float dummy_out[1] = {0.0f};
        const std::size_t dim_half = std::size_t{1} << ((std::numeric_limits<std::size_t>::digits / 2) + 1);
        // dim_x = dim_half, out_axis_dim = dim_half -> in_total * sizeof(float) and out_total * sizeof(float) fit,
        // but od * in_axis_dim overflows size_t.
        bool threw = false;
        try {
            contract_axis_rectangular<Axis::X>(dummy_mat, dummy_in, dummy_out, dim_half, dim_half, 1, 1);
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // 3. contract_axis_rectangular: op_elems * sizeof(MatT) overflow must throw std::length_error
    {
        const double dummy_mat[1] = {1.0};
        const float dummy_in[1] = {1.0f};
        float dummy_out[1] = {0.0f};
        // sizeof(double) == 8, sizeof(float) == 4.
        // dim_x = 4, out_axis_dim = (SIZE_MAX / 16) + 1:
        //   out_total * sizeof(float) <= SIZE_MAX / 4 + 4 (fits)
        //   op_elems = out_axis_dim * 4 <= SIZE_MAX / 4 + 4 (fits)
        //   op_elems * sizeof(double) > SIZE_MAX (overflows!)
        const std::size_t out_dim = (std::numeric_limits<std::size_t>::max() / (sizeof(double) * 2)) + 1;
        bool threw = false;
        try {
            contract_axis_rectangular<Axis::X>(dummy_mat, dummy_in, dummy_out, out_dim, 4, 1, 1);
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
#endif

    // 4. contract_axis_rectangular with in_axis_dim == 0 must return cleanly without SIGFPE
    {
        const double dummy_mat[1] = {1.0};
        const float dummy_in[1] = {1.0f};
        float dummy_out[1] = {42.0f};
        contract_axis_rectangular<Axis::X>(dummy_mat, dummy_in, dummy_out, 2, 0, 1, 1);
        contract_axis_rectangular<Axis::Y>(dummy_mat, dummy_in, dummy_out, 2, 1, 0, 1);
        contract_axis_rectangular<Axis::Z>(dummy_mat, dummy_in, dummy_out, 2, 1, 1, 0);
        TEST_ASSERT(dummy_out[0] == 42.0f);
    }
}

void test_issues_46_49_50_53() {
    using namespace keisan;

    // Issue #46: assign_parallel with exact self-overlap (vector, span, complex)
    {
        constexpr std::size_t n = 131072 + 17;
        std::vector<double> v(n);
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = static_cast<double>(i) * 0.5 - 3.0;
        }
        assign_parallel(v, v * 2.0 + 1.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double expected = (static_cast<double>(i) * 0.5 - 3.0) * 2.0 + 1.0;
            TEST_ASSERT(v[i] == expected);
        }

        std::vector<double> vs(n);
        for (std::size_t i = 0; i < n; ++i) {
            vs[i] = static_cast<double>(i) - 10.0;
        }
        std::span<double> sp(vs);
        assign_parallel(sp, sp * 2.0 + 1.0);
        for (std::size_t i = 0; i < n; ++i) {
            const double expected = (static_cast<double>(i) - 10.0) * 2.0 + 1.0;
            TEST_ASSERT(vs[i] == expected);
        }

        std::vector<std::complex<double>> vc(n);
        for (std::size_t i = 0; i < n; ++i) {
            vc[i] = std::complex<double>(static_cast<double>(i), -static_cast<double>(i) * 0.25);
        }
        assign_parallel(vc, vc * 2.0 + std::complex<double>(1.0, -0.5));
        for (std::size_t i = 0; i < n; ++i) {
            const std::complex<double> orig(static_cast<double>(i), -static_cast<double>(i) * 0.25);
            const std::complex<double> expected = orig * 2.0 + std::complex<double>(1.0, -0.5);
            TEST_ASSERT(vc[i] == expected);
        }
    }

    // Issue #49: conditional noexcept on detail::make_operand
    {
        static_assert(noexcept(detail::make_operand(std::declval<const std::vector<double>&>())));
        static_assert(noexcept(detail::make_operand(std::declval<double>())));
        auto owned_expr = std::vector<float>{1.0f, 2.0f} + std::vector<double>{3.0, 4.0};
        static_assert(!noexcept(detail::make_operand(owned_expr)));
        static_assert(noexcept(detail::make_operand(std::move(owned_expr))));

        std::vector<float> f{1.0f, -2.0f, 3.0f};
        std::vector<double> d{0.5, 1.5, -0.5};
        std::vector<double> res = ((std::move(f) + d) * 2.0).eval();
        TEST_ASSERT(res.size() == 3);
        TEST_ASSERT(approx_eq(res[0], 3.0, 1e-12));
        TEST_ASSERT(approx_eq(res[1], -1.0, 1e-12));
        TEST_ASSERT(approx_eq(res[2], 5.0, 1e-12));
    }

    // Issue #50: OpAbs on unsigned integers, complex (+inf, NaN) SIMD abs, assign_stream self-overlap
    {
        std::vector<unsigned int> uvec{0u, 1u, 42u, std::numeric_limits<unsigned int>::max()};
        std::vector<unsigned int> uout = keisan::abs(uvec).eval();
        TEST_ASSERT(uout == uvec);

        std::vector<std::size_t> svec{std::size_t{0}, std::size_t{7}, std::numeric_limits<std::size_t>::max()};
        std::vector<std::size_t> sout = keisan::abs(svec).eval();
        TEST_ASSERT(sout == svec);

        const double inf = std::numeric_limits<double>::infinity();
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::complex<double>> cvec(16, std::complex<double>(inf, qnan));
        std::vector<double> cabs = keisan::abs(cvec).eval();
        for (double val : cabs) {
            TEST_ASSERT(std::isinf(val) && val > 0.0);
        }

        std::vector<double> sdst(64);
        for (std::size_t i = 0; i < sdst.size(); ++i) {
            sdst[i] = static_cast<double>(i) + 1.0;
        }
        assign_stream(sdst, sdst * 2.0);
        for (std::size_t i = 0; i < sdst.size(); ++i) {
            TEST_ASSERT(sdst[i] == (static_cast<double>(i) + 1.0) * 2.0);
        }
        std::span<double> sspan(sdst);
        assign_stream(sspan, sspan + 3.0);
        for (std::size_t i = 0; i < sdst.size(); ++i) {
            TEST_ASSERT(sdst[i] == (static_cast<double>(i) + 1.0) * 2.0 + 3.0);
        }
    }

    // Issue #53: simd::abs(-0.0), norm_l2(complex<int> INT_MIN), norm_l1<double>(complex<float> large)
    {
        const auto abs_neg_zero_d = simd::abs(simd::SimdVec<double>(-0.0));
        double dbuf[simd::SimdVec<double>::width];
        abs_neg_zero_d.storeu(dbuf);
        TEST_ASSERT(dbuf[0] == 0.0 && !std::signbit(dbuf[0]));

        const auto abs_neg_zero_f = simd::abs(simd::SimdVec<float>(-0.0f));
        float fbuf[simd::SimdVec<float>::width];
        abs_neg_zero_f.storeu(fbuf);
        TEST_ASSERT(fbuf[0] == 0.0f && !std::signbit(fbuf[0]));

        std::vector<std::complex<int>> c_int_min{{std::numeric_limits<int>::min(), 0}};
        const double l2_int_min = norm_l2(c_int_min);
        TEST_ASSERT(approx_eq(l2_int_min, 2147483648.0, 1.0));

        std::vector<std::complex<float>> c_big{{3e38f, 3e38f}};
        const double l1_big = norm_l1<double>(c_big);
        TEST_ASSERT(std::isfinite(l1_big) && l1_big > 4e38);
    }
}

void test_issue_55_regressions() {
    using namespace keisan;
    std::cout << "[TEST] Issue #55 regressions (std::span gather/scatter_add index bounds)...\n";

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    // 1. std::span gather with negative signed index
    {
        std::array<double, 4> src = {10.0, 20.0, 30.0, 40.0};
        std::array<double, 2> dst = {-1.0, -1.0};
        std::array<int, 2> idx = {0, -1};
        bool threw = false;
        try {
            gather(std::span<double>(dst), std::span<const double>(src), std::span<const int>(idx));
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);
        TEST_ASSERT(dst[0] == -1.0 && dst[1] == -1.0);
    }

    // 2. std::span gather with out-of-range index (>= src.size()) for signed and unsigned
    {
        std::array<double, 4> src = {10.0, 20.0, 30.0, 40.0};
        std::array<double, 2> dst = {-1.0, -1.0};
        std::array<int, 2> s_idx = {1, 4};
        bool threw_signed = false;
        try {
            gather(std::span<double>(dst), std::span<const double>(src), std::span<const int>(s_idx));
        } catch (const std::out_of_range&) {
            threw_signed = true;
        }
        TEST_ASSERT(threw_signed);
        TEST_ASSERT(dst[0] == -1.0 && dst[1] == -1.0);

        std::array<std::size_t, 2> u_idx = {1, 4};
        bool threw_unsigned = false;
        try {
            gather(std::span<double>(dst), std::span<const double>(src), std::span<const std::size_t>(u_idx));
        } catch (const std::out_of_range&) {
            threw_unsigned = true;
        }
        TEST_ASSERT(threw_unsigned);
        TEST_ASSERT(dst[0] == -1.0 && dst[1] == -1.0);
    }

    // 3. std::span gather with aliased dst == src and out-of-range index
    {
        std::array<double, 4> buf = {10.0, 20.0, 30.0, 40.0};
        std::array<std::size_t, 4> idx = {0, 1, 2, 4};
        bool threw = false;
        try {
            gather(std::span<double>(buf), std::span<const double>(buf), std::span<const std::size_t>(idx));
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);
        TEST_ASSERT(buf[0] == 10.0 && buf[3] == 40.0);
    }

    // 4. std::span gather with empty src and non-empty dst/indices
    {
        std::span<const double> empty_src{};
        std::array<double, 1> dst = {-1.0};
        std::array<std::size_t, 1> idx = {0};
        bool threw = false;
        try {
            gather(std::span<double>(dst), empty_src, std::span<const std::size_t>(idx));
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }

    // 5. std::span scatter_add with negative signed index
    {
        std::array<double, 4> dst = {1.0, 2.0, 3.0, 4.0};
        std::array<double, 2> src = {10.0, 20.0};
        std::array<int, 2> idx = {0, -1};
        bool threw = false;
        try {
            scatter_add(std::span<double>(dst), std::span<const double>(src), std::span<const int>(idx));
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);
        TEST_ASSERT(dst[0] == 1.0 && dst[1] == 2.0);
    }

    // 6. std::span scatter_add with out-of-range index (>= dst.size()) for signed and unsigned
    {
        std::array<double, 4> dst = {1.0, 2.0, 3.0, 4.0};
        std::array<double, 2> src = {10.0, 20.0};
        std::array<int, 2> s_idx = {0, 4};
        bool threw_signed = false;
        try {
            scatter_add(std::span<double>(dst), std::span<const double>(src), std::span<const int>(s_idx));
        } catch (const std::out_of_range&) {
            threw_signed = true;
        }
        TEST_ASSERT(threw_signed);
        TEST_ASSERT(dst[0] == 1.0 && dst[1] == 2.0);

        std::array<std::size_t, 2> u_idx = {0, 4};
        bool threw_unsigned = false;
        try {
            scatter_add(std::span<double>(dst), std::span<const double>(src), std::span<const std::size_t>(u_idx));
        } catch (const std::out_of_range&) {
            threw_unsigned = true;
        }
        TEST_ASSERT(threw_unsigned);
        TEST_ASSERT(dst[0] == 1.0 && dst[1] == 2.0);
    }

    // 7. std::span scatter_add with empty dst and non-empty src/indices
    {
        std::span<double> empty_dst{};
        std::array<double, 1> src = {10.0};
        std::array<std::size_t, 1> idx = {0};
        bool threw = false;
        try {
            scatter_add(empty_dst, std::span<const double>(src), std::span<const std::size_t>(idx));
        } catch (const std::out_of_range&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    }
#endif
}
void test_issue_56_overlap_distinct_allocations() {
    std::cout << "[TEST] Issue #56 regressions (cross-allocation overlap checks)...\n";
    using namespace keisan;

    // 1. assign (VecRef and StridedSpan) across distinct allocations
    {
        std::vector<double> a = {1.0, 2.0, 3.0, 4.0};
        std::vector<double> b = {10.0, 20.0, 30.0, 40.0};
        std::vector<double> dst(4, 0.0);
        assign(dst, a + 2.0 * b);
        for (std::size_t i = 0; i < 4; ++i) {
            TEST_ASSERT(approx_eq(dst[i], a[i] + 2.0 * b[i]));
        }

        std::vector<double> s_src_buf = {1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0, 0.0};
        std::vector<double> s_dst_buf(8, 0.0);
        StridedSpan<const double> s_src(s_src_buf.data(), 4, 2);
        StridedSpan<double> s_dst(s_dst_buf.data(), 4, 2);
        assign(s_dst, s_src * 3.0);
        for (std::size_t i = 0; i < 4; ++i) {
            TEST_ASSERT(approx_eq(s_dst_buf[i * 2], s_src_buf[i * 2] * 3.0));
        }
    }

    // 2. matvec across distinct allocations
    {
        std::vector<double> mat = {1.0, 2.0, 3.0, 4.0};
        std::vector<double> x = {5.0, 6.0};
        std::vector<double> y(2, 0.0);
        matvec(mat.data(), x.data(), y.data(), 2, 2);
        TEST_ASSERT(approx_eq(y[0], 17.0));
        TEST_ASSERT(approx_eq(y[1], 39.0));
    }

    // 3. gather and scatter_add across distinct allocations
    {
        std::vector<double> src = {10.0, 20.0, 30.0, 40.0};
        std::vector<std::size_t> idx = {3, 1, 0, 2};
        std::vector<double> gathered(4, 0.0);
        gather(gathered.data(), src.data(), idx.data(), 4);
        TEST_ASSERT(approx_eq(gathered[0], 40.0));
        TEST_ASSERT(approx_eq(gathered[1], 20.0));
        TEST_ASSERT(approx_eq(gathered[2], 10.0));
        TEST_ASSERT(approx_eq(gathered[3], 30.0));

        std::vector<double> scattered(4, 1.0);
        scatter_add(scattered.data(), src.data(), idx.data(), 4);
        TEST_ASSERT(approx_eq(scattered[0], 31.0));
        TEST_ASSERT(approx_eq(scattered[1], 21.0));
        TEST_ASSERT(approx_eq(scattered[2], 41.0));
        TEST_ASSERT(approx_eq(scattered[3], 11.0));
    }

    // 4. contract_axis_batched across distinct per-batch allocations (views.hpp bounding check)
    {
        std::vector<double> op = {1.0, 0.0, 0.0, 1.0};
        std::vector<double> in0 = {1.0, 2.0, 3.0, 4.0};
        std::vector<double> in1 = {5.0, 6.0, 7.0, 8.0};
        std::vector<double> out0(4, 0.0);
        std::vector<double> out1(4, 0.0);
        std::vector<TensorView3D<const double>> ins = {
            TensorView3D<const double>(in0.data(), 2, 2, 1),
            TensorView3D<const double>(in1.data(), 2, 2, 1),
        };
        std::vector<TensorView3D<double>> outs = {
            TensorView3D<double>(out0.data(), 2, 2, 1),
            TensorView3D<double>(out1.data(), 2, 2, 1),
        };
        MatrixView<const double> op_v(op.data(), 2, 2);
        contract_axis_batched<Axis::X>(
            op_v,
            std::span<const TensorView3D<const double>>(ins),
            std::span<TensorView3D<double>>(outs));
        for (std::size_t i = 0; i < 4; ++i) {
            TEST_ASSERT(approx_eq(out0[i], in0[i]));
            TEST_ASSERT(approx_eq(out1[i], in1[i]));
        }
    }
}
void test_issue_54_kmem_regressions() {
    using namespace keisan;

    // Issue #54 (1): aligned_allocator valid power-of-two >= alignof(T) alignments
    {
        aligned_allocator<double, 64> alloc64;
        double* p64 = alloc64.allocate(4);
        TEST_ASSERT(p64 != nullptr);
        TEST_ASSERT(reinterpret_cast<std::uintptr_t>(p64) % 64 == 0);
        alloc64.deallocate(p64, 4);

        aligned_allocator<double, alignof(double)> alloc_min;
        double* p_min = alloc_min.allocate(2);
        TEST_ASSERT(p_min != nullptr);
        TEST_ASSERT(reinterpret_cast<std::uintptr_t>(p_min) % alignof(double) == 0);
        alloc_min.deallocate(p_min, 2);

        TEST_ASSERT(alloc64.allocate(0) == nullptr);
    }

    // Issue #54 (2): WorkspaceArena::allocate<T>(0) must be a true no-op
    {
        WorkspaceArena arena(64);
        auto sp1 = arena.allocate<double>(1);
        TEST_ASSERT(sp1.size() == 1);
        TEST_ASSERT(arena.allocated_bytes() == sizeof(double));

        auto sp0 = arena.allocate<double>(0);
        TEST_ASSERT(sp0.empty());
        TEST_ASSERT(arena.allocated_bytes() == sizeof(double));
    }
    {
        // When offset_ is within 63 bytes of capacity_, allocate<T>(0) must not throw length_error
        WorkspaceArena arena(32);
        auto sp1 = arena.allocate<double>(1);
        TEST_ASSERT(sp1.size() == 1);
        auto sp0 = arena.allocate<double>(0);
        TEST_ASSERT(sp0.empty());
        TEST_ASSERT(arena.allocated_bytes() == sizeof(double));
    }

    // Issue #54 (3): WorkspaceArena(0) handles empty capacity safely
    {
        WorkspaceArena arena(0);
        TEST_ASSERT(arena.capacity() == 0);
        auto sp0 = arena.allocate<double>(0);
        TEST_ASSERT(sp0.empty());
        TEST_ASSERT(arena.allocated_bytes() == 0);
#if !defined(KEISAN_NO_EXCEPTIONS)
        bool threw = false;
        try {
            [[maybe_unused]] auto sp1 = arena.allocate<double>(1);
        } catch (const std::length_error&) {
            threw = true;
        }
        TEST_ASSERT(threw);
#endif
    }
}

void test_issue_59_alias_assertions() {
    using namespace keisan;

#if !defined(NDEBUG) && !defined(KEISAN_NO_CHECKS) && defined(__unix__)
    {
        auto expect_abort = [](auto&& fn) {
            std::fflush(nullptr);
            pid_t pid = ::fork();
            TEST_ASSERT(pid >= 0);
            if (pid == 0) {
#if defined(__linux__)
                // Prevent systemd-coredump from walking ~86 TB of sanitizer shadow VMAs on SIGABRT.
                ::prctl(PR_SET_DUMPABLE, 0);
#endif
                fn();
                ::_exit(0);
            }
            int status = 0;
            TEST_ASSERT(::waitpid(pid, &status, 0) == pid);
            TEST_ASSERT(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
        };

        // 1. Direct KEISAN_ASSERT_NO_ALIAS checks: nullptr / 0-byte / disjoint must not trap
        std::array<double, 8> buf{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        KEISAN_ASSERT_NO_ALIAS(nullptr, 16, buf.data(), 16);
        KEISAN_ASSERT_NO_ALIAS(buf.data(), 16, nullptr, 16);
        KEISAN_ASSERT_NO_ALIAS(buf.data(), 0, buf.data(), 16);
        KEISAN_ASSERT_NO_ALIAS(buf.data(), 16, buf.data(), 0);
        KEISAN_ASSERT_NO_ALIAS(buf.data(), 4 * sizeof(double), buf.data() + 4, 4 * sizeof(double));

        // Overlapping ranges must trap with SIGABRT
        expect_abort([&] {
            KEISAN_ASSERT_NO_ALIAS(buf.data(), 4 * sizeof(double), buf.data() + 2, 4 * sizeof(double));
        });

        // 2. assign_simd_loop<..., RestrictDst=true> must trap on overlapping src
        expect_abort([&] {
            std::span<const double> src(buf.data() + 1, 4);
            detail::assign_simd_loop<std::dynamic_extent, false, false, true, double>(
                buf.data(), 4, detail::as_operand_ref(src));
        });

        // 3. assign_strided_direct_impl<true> must trap on overlapping src
        expect_abort([&] {
            std::span<const double> src(buf.data() + 1, 4);
            detail::assign_strided_direct_impl<true, double>(
                buf.data(), 4, 2, detail::as_operand_ref(src));
        });

        // 4. assign_stream_ptr<true> must trap on overlapping src
        expect_abort([&] {
            std::span<const double> src(buf.data() + 1, 4);
            detail::assign_stream_ptr<true, double>(buf.data(), 4, src);
        });

#if defined(_OPENMP)
        // 5. assign_par_omp_impl<true> must trap on overlapping src
        expect_abort([&] {
            std::span<const double> src(buf.data() + 1, 4);
            detail::assign_par_omp_impl<true, double>(
                buf.data(), 4, detail::as_operand_ref(src));
        });
#endif

        // 6. matvec_noalias must trap on overlapping output and input
        expect_abort([&] {
            std::array<double, 4> mat{1.0, 0.0, 0.0, 1.0};
            double* volatile p_out = buf.data();
            detail::matvec_noalias(mat.data(), buf.data(), p_out, 2, 2);
        });

        // 7. contract_axis_rect_noalias must trap on overlapping input and output
        expect_abort([&] {
            std::array<double, 4> op{1.0, 0.0, 0.0, 1.0};
            double* volatile p_out = buf.data();
            detail::contract_axis_rect_noalias<Axis::X>(
                op.data(), buf.data(), p_out, 2, 2, 2, 1);
        });
    }
#endif

    // Exercise Restrict=false (valid exact in-place) and Restrict=true (disjoint) paths
    {
        std::array<double, 8> in{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
        std::array<double, 8> out{};
        std::array<double, 8> inplace = in;

        // Restrict=true with disjoint buffers
        detail::assign_simd_loop<std::dynamic_extent, false, false, true, double>(
            out.data(), 8, detail::as_operand_ref(std::span<const double>(in)));
        for (std::size_t i = 0; i < 8; ++i) TEST_ASSERT(approx_eq(out[i], in[i]));

        // Restrict=false with exact in-place
        detail::assign_simd_loop<std::dynamic_extent, false, false, false, double>(
            inplace.data(), 8, detail::as_operand_ref(2.0 * std::span<const double>(inplace)));
        for (std::size_t i = 0; i < 8; ++i) TEST_ASSERT(approx_eq(inplace[i], 2.0 * in[i]));

        // Strided Restrict=true (disjoint) and Restrict=false (in-place)
        std::array<double, 8> strided_out{};
        detail::assign_strided_direct_impl<true, double>(
            strided_out.data(), 4, 2, detail::as_operand_ref(std::span<const double>(in.data(), 4)));
        for (std::size_t i = 0; i < 4; ++i) TEST_ASSERT(approx_eq(strided_out[i * 2], in[i]));

        StridedSpan<double> strided_inplace(strided_out.data(), 4, 2);
        detail::assign_strided_direct_impl<false, double>(
            strided_out.data(), 4, 2, detail::as_operand_ref(2.0 * strided_inplace));
        for (std::size_t i = 0; i < 4; ++i) TEST_ASSERT(approx_eq(strided_out[i * 2], 2.0 * in[i]));

        // Stream Restrict=true (disjoint) and Restrict=false (in-place)
        detail::assign_stream_ptr<true, double>(out.data(), 8, std::span<const double>(in));
        for (std::size_t i = 0; i < 8; ++i) TEST_ASSERT(approx_eq(out[i], in[i]));
        detail::assign_stream_ptr<false, double>(out.data(), 8, 0.5 * std::span<const double>(out));
        for (std::size_t i = 0; i < 8; ++i) TEST_ASSERT(approx_eq(out[i], 0.5 * in[i]));

#if defined(_OPENMP)
        detail::assign_par_omp_impl<true, double>(
            out.data(), 8, detail::as_operand_ref(std::span<const double>(in)));
        for (std::size_t i = 0; i < 8; ++i) TEST_ASSERT(approx_eq(out[i], in[i]));
        detail::assign_par_omp_impl<false, double>(
            out.data(), 8, detail::as_operand_ref(3.0 * std::span<const double>(out)));
        for (std::size_t i = 0; i < 8; ++i) TEST_ASSERT(approx_eq(out[i], 3.0 * in[i]));
#endif

        // Sparse preconditioners: Restrict=true (out-of-place) and Restrict=false (in-place)
        std::vector<double> dense{4.0, 1.0, 0.0, 1.0, 4.0, 1.0, 0.0, 1.0, 4.0};
        auto csr = CsrMatrix<double>::from_dense(dense.data(), 3, 3);
        JacobiPreconditioner<double> jacobi(csr);
        BlockJacobiPreconditioner<double> bjacobi(csr, 1);
        Ilu0Preconditioner<double> ilu0(csr);

        std::vector<double> v_in{4.0, 8.0, 12.0};
        std::vector<double> v_out(3, 0.0);
        jacobi.apply(std::span<const double>(v_in), std::span<double>(v_out));
        TEST_ASSERT(approx_eq(v_out[0], 1.0) && approx_eq(v_out[1], 2.0) && approx_eq(v_out[2], 3.0));
        jacobi.apply(std::span<const double>(v_out), std::span<double>(v_out));
        TEST_ASSERT(approx_eq(v_out[0], 0.25) && approx_eq(v_out[1], 0.5) && approx_eq(v_out[2], 0.75));

        bjacobi.apply(std::span<const double>(v_in), std::span<double>(v_out));
        TEST_ASSERT(approx_eq(v_out[0], 1.0) && approx_eq(v_out[1], 2.0) && approx_eq(v_out[2], 3.0));
        bjacobi.apply(std::span<const double>(v_out), std::span<double>(v_out));
        TEST_ASSERT(approx_eq(v_out[0], 0.25) && approx_eq(v_out[1], 0.5) && approx_eq(v_out[2], 0.75));

        ilu0.apply(std::span<const double>(v_in), std::span<double>(v_out));
        std::vector<double> v_inplace = v_in;
        ilu0.apply(std::span<const double>(v_inplace), std::span<double>(v_inplace));
        for (std::size_t i = 0; i < 3; ++i) TEST_ASSERT(approx_eq(v_out[i], v_inplace[i]));
    }
}

void test_preconditioner_status_and_staging() {
    using namespace keisan;
    std::cout << "[TEST] Preconditioner status queries and staged Krylov failure...\n";

    const double qnan = std::numeric_limits<double>::quiet_NaN();

#if !defined(KEISAN_NO_EXCEPTIONS)
    // Default-constructed preconditioners report uninitialized and reject apply().
    {
        std::array<double, 2> in{1.0, 2.0};
        std::array<double, 2> out{0.0, 0.0};

        JacobiPreconditioner<double> jac;
        TEST_ASSERT(jac.status() == PreconditionerStatus::uninitialized);
        bool threw = false;
        try { jac.apply(std::span<const double>(in), std::span<double>(out)); }
        catch (const std::logic_error&) { threw = true; }
        TEST_ASSERT(threw);

        BlockJacobiPreconditioner<double> bjac;
        TEST_ASSERT(bjac.status() == PreconditionerStatus::uninitialized);
        threw = false;
        try { bjac.apply(std::span<const double>(in), std::span<double>(out)); }
        catch (const std::logic_error&) { threw = true; }
        TEST_ASSERT(threw);

        Ilu0Preconditioner<double> ilu;
        TEST_ASSERT(ilu.status() == PreconditionerStatus::uninitialized);
        TEST_ASSERT(!ilu.is_analyzed() && !ilu.is_factorized());
        threw = false;
        try { ilu.apply(std::span<const double>(in), std::span<double>(out)); }
        catch (const std::logic_error&) { threw = true; }
        TEST_ASSERT(threw);
    }
#endif

    // Jacobi status and fallback diagnostics.
    {
        CsrMatrix<double> A_sing(2, 2, {0, 1, 2}, {0, 1}, {0.0, 4.0});
        JacobiPreconditioner<double> jac_sing(A_sing);
        TEST_ASSERT(jac_sing.status() == PreconditionerStatus::singular);
        TEST_ASSERT(jac_sing.singular_diagonals() == 1);
        TEST_ASSERT(jac_sing.non_finite_diagonals() == 0);
        TEST_ASSERT(jac_sing.has_singular_diagonals());
        TEST_ASSERT(jac_sing.inv_diagonal()[0] == 1.0);
        TEST_ASSERT(approx_eq(jac_sing.inv_diagonal()[1], 0.25));
        std::array<double, 2> in{8.0, 8.0};
        std::array<double, 2> out{0.0, 0.0};
        {
            ZeroMallocGuard guard("jacobi_apply_singular");
            jac_sing.apply(std::span<const double>(in), std::span<double>(out));
        }
        TEST_ASSERT(approx_eq(out[0], 8.0) && approx_eq(out[1], 2.0));

        CsrMatrix<double> A_nan(2, 2, {0, 1, 2}, {0, 1}, {qnan, 4.0});
        JacobiPreconditioner<double> jac_nan(A_nan);
        TEST_ASSERT(jac_nan.status() == PreconditionerStatus::non_finite);
        TEST_ASSERT(jac_nan.non_finite_diagonals() == 1);
        TEST_ASSERT(jac_nan.singular_diagonals() == 0);
        TEST_ASSERT(jac_nan.inv_diagonal()[0] == 1.0);
        TEST_ASSERT(approx_eq(jac_nan.inv_diagonal()[1], 0.25));

        CsrMatrix<double> A_tiny(2, 2, {0, 1, 2}, {0, 1}, {1e-310, 4.0});
        JacobiPreconditioner<double> jac_tiny(A_tiny);
        TEST_ASSERT(jac_tiny.status() == PreconditionerStatus::non_finite);
        TEST_ASSERT(jac_tiny.non_finite_diagonals() == 1);
        TEST_ASSERT(jac_tiny.inv_diagonal()[0] == 1.0);
    }

    // BlockJacobi block status counts, precedence, and identity fallback.
    {
        CsrMatrix<double> A_sing(4, 4, {0, 1, 2, 3, 4}, {0, 1, 2, 3}, {0.0, 0.0, 2.0, 4.0});
        BlockJacobiPreconditioner<double> bj_sing(A_sing, 2);
        TEST_ASSERT(bj_sing.status() == PreconditionerStatus::singular);
        TEST_ASSERT(bj_sing.singular_blocks() == 1);
        TEST_ASSERT(bj_sing.non_finite_blocks() == 0);
        TEST_ASSERT(bj_sing.has_singular_blocks());
        TEST_ASSERT(bj_sing.inv_blocks()[0] == 1.0 && bj_sing.inv_blocks()[1] == 0.0 &&
                    bj_sing.inv_blocks()[2] == 0.0 && bj_sing.inv_blocks()[3] == 1.0);
        TEST_ASSERT(approx_eq(bj_sing.inv_blocks()[4], 0.5) &&
                    approx_eq(bj_sing.inv_blocks()[7], 0.25));

        CsrMatrix<double> A_nan(4, 4, {0, 1, 2, 3, 4}, {0, 1, 2, 3}, {qnan, 1.0, 2.0, 4.0});
        BlockJacobiPreconditioner<double> bj_nan(A_nan, 2);
        TEST_ASSERT(bj_nan.status() == PreconditionerStatus::non_finite);
        TEST_ASSERT(bj_nan.singular_blocks() == 1);
        TEST_ASSERT(bj_nan.non_finite_blocks() == 1);
        TEST_ASSERT(bj_nan.has_non_finite_blocks());
        for (int i = 0; i < 4; ++i) {
            TEST_ASSERT(bj_nan.inv_blocks()[static_cast<std::size_t>(i)] ==
                        ((i == 0 || i == 3) ? 1.0 : 0.0));
        }

        CsrMatrix<double> A_tiny(4, 4, {0, 1, 2, 3, 4}, {0, 1, 2, 3}, {1e-310, 1.0, 2.0, 4.0});
        BlockJacobiPreconditioner<double> bj_tiny(A_tiny, 2);
        TEST_ASSERT(bj_tiny.status() == PreconditionerStatus::non_finite);
        TEST_ASSERT(bj_tiny.singular_blocks() == 1);
        TEST_ASSERT(bj_tiny.non_finite_blocks() == 1);
        TEST_ASSERT(bj_tiny.inv_blocks()[0] == 1.0 && bj_tiny.inv_blocks()[3] == 1.0);
    }

    // Ilu0 factorization status, singular substitution, and non-finite tracking.
    {
        CsrMatrix<double> A_ok(2, 2, {0, 1, 2}, {0, 1}, {2.0, 4.0});
        Ilu0Preconditioner<double> ilu;
        ilu.analyze(A_ok);
        TEST_ASSERT(ilu.is_analyzed() && !ilu.is_factorized());
        TEST_ASSERT(ilu.status() == PreconditionerStatus::uninitialized);
        ilu.factorize(A_ok);
        TEST_ASSERT(ilu.is_factorized());
        TEST_ASSERT(ilu.status() == PreconditionerStatus::ok);
        TEST_ASSERT(ilu.singular_diagonals() == 0 && ilu.non_finite_entries() == 0);
        std::array<double, 2> in{4.0, 12.0};
        std::array<double, 2> out{0.0, 0.0};
        {
            ZeroMallocGuard guard("ilu_apply_ok");
            ilu.apply(std::span<const double>(in), std::span<double>(out));
        }
        TEST_ASSERT(approx_eq(out[0], 2.0) && approx_eq(out[1], 3.0));

        CsrMatrix<double> A_sing(2, 2, {0, 1, 2}, {0, 1}, {0.0, 3.0});
        Ilu0Preconditioner<double> ilu_sing(A_sing);
        TEST_ASSERT(ilu_sing.status() == PreconditionerStatus::singular);
        TEST_ASSERT(ilu_sing.singular_diagonals() == 1);
        TEST_ASSERT(ilu_sing.non_finite_entries() == 0);
        TEST_ASSERT(ilu_sing.lu_values()[0] == 1.0);
        out = {0.0, 0.0};
        ilu_sing.apply(std::span<const double>(in), std::span<double>(out));
        TEST_ASSERT(approx_eq(out[0], 4.0) && approx_eq(out[1], 4.0));

        CsrMatrix<double> A_nan(2, 2, {0, 1, 2}, {0, 1}, {qnan, 3.0});
        Ilu0Preconditioner<double> ilu_nan(A_nan);
        TEST_ASSERT(ilu_nan.status() == PreconditionerStatus::non_finite);
        TEST_ASSERT(ilu_nan.non_finite_entries() >= 1);
        TEST_ASSERT(std::isnan(ilu_nan.lu_values()[0]));
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    // Failed analyze/factorize resets state to uninitialized and blocks apply().
    {
        CsrMatrix<double, int> A1(
            3, 3,
            {0, 2, 4, 6},
            {0, 1, 1, 2, 0, 2},
            {4.0, -1.0, 4.0, -1.0, -1.0, 4.0}
        );
        CsrMatrix<double, int> A2(
            3, 3,
            {0, 2, 4, 6},
            {0, 2, 0, 1, 1, 2},
            {4.0, -1.0, -1.0, 4.0, -1.0, 4.0}
        );
        CsrMatrix<double, int> rect(2, 3, {0, 1, 2}, {0, 1}, {1.0, 2.0});

        Ilu0Preconditioner<double, int> ilu(A1);
        TEST_ASSERT(ilu.status() == PreconditionerStatus::ok);

        bool threw = false;
        try { ilu.analyze(rect); } catch (const std::invalid_argument&) { threw = true; }
        TEST_ASSERT(threw);
        TEST_ASSERT(ilu.status() == PreconditionerStatus::uninitialized);
        TEST_ASSERT(!ilu.is_analyzed() && !ilu.is_factorized());

        std::array<double, 3> in{1.0, 2.0, 3.0};
        std::array<double, 3> out{0.0, 0.0, 0.0};
        threw = false;
        try { ilu.apply(std::span<const double>(in), std::span<double>(out)); }
        catch (const std::logic_error&) { threw = true; }
        TEST_ASSERT(threw);

        threw = false;
        try { ilu.factorize(A1); } catch (const std::logic_error&) { threw = true; }
        TEST_ASSERT(threw);

        ilu.analyze(A1);
        TEST_ASSERT(ilu.is_analyzed() && !ilu.is_factorized());
        TEST_ASSERT(ilu.status() == PreconditionerStatus::uninitialized);
        threw = false;
        try { ilu.factorize(A2); } catch (const std::invalid_argument&) { threw = true; }
        TEST_ASSERT(threw);
        TEST_ASSERT(ilu.status() == PreconditionerStatus::uninitialized);
        TEST_ASSERT(!ilu.is_factorized());

        threw = false;
        try { ilu.apply(std::span<const double>(in), std::span<double>(out)); }
        catch (const std::logic_error&) { threw = true; }
        TEST_ASSERT(threw);

        ilu.factorize(A1);
        TEST_ASSERT(ilu.is_factorized());
        TEST_ASSERT(ilu.status() == PreconditionerStatus::ok);
    }
#endif

    // BlockJacobi stack-work boundary (16x16 -> 256 elements) and heap fallback (> 256).
    {
        constexpr std::size_t bs = 16;
        std::vector<double> dense(bs * bs, 0.0);
        for (std::size_t i = 0; i < bs; ++i) dense[i * bs + i] = 2.0;
        auto A = CsrMatrix<double>::from_dense(dense.data(), bs, bs);
        BlockJacobiPreconditioner<double> bj(A, bs);
        TEST_ASSERT(bj.status() == PreconditionerStatus::ok);
        TEST_ASSERT(bj.inv_blocks().size() == bs * bs);
        for (std::size_t i = 0; i < bs; ++i) {
            TEST_ASSERT(approx_eq(bj.inv_blocks()[i * bs + i], 0.5));
        }
        std::vector<double> in(bs, 2.0);
        std::vector<double> out(bs, 0.0);
        {
            ZeroMallocGuard guard("block_jacobi_apply_bs16");
            bj.apply(std::span<const double>(in), std::span<double>(out));
        }
        for (std::size_t i = 0; i < bs; ++i) TEST_ASSERT(approx_eq(out[i], 1.0));
    }

    {
        constexpr std::size_t bs = 17;
        std::vector<double> dense(bs * bs, 0.0);
        for (std::size_t i = 0; i < bs; ++i) dense[i * bs + i] = 4.0;
        auto A = CsrMatrix<double>::from_dense(dense.data(), bs, bs);
#if !defined(KEISAN_STRICT_ZERO_MALLOC)
        BlockJacobiPreconditioner<double> bj(A, bs);
        TEST_ASSERT(bj.status() == PreconditionerStatus::ok);
        TEST_ASSERT(bj.inv_blocks().size() == bs * bs);
        TEST_ASSERT(approx_eq(bj.inv_blocks()[0], 0.25));
        std::vector<double> in(bs, 4.0);
        std::vector<double> out(bs, 0.0);
        {
            ZeroMallocGuard guard("block_jacobi_apply_bs17");
            bj.apply(std::span<const double>(in), std::span<double>(out));
        }
        for (std::size_t i = 0; i < bs; ++i) TEST_ASSERT(approx_eq(out[i], 1.0));
#elif !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
        bool threw = false;
        try {
            BlockJacobiPreconditioner<double> bj(A, bs);
            (void)bj;
        } catch (const std::bad_alloc&) {
            threw = true;
        }
        TEST_ASSERT(threw);
#endif
    }

    // Non-finite preconditioner output leaves x untouched and reports a known residual.
    {
        CsrMatrix<double> A(
            2, 2,
            {0, 2, 4},
            {0, 1, 0, 1},
            {4.0, 1.0, 1.0, 3.0}
        );
        std::array<double, 2> b{2.0, 4.0};
        auto poison = [qnan](std::span<const double>, std::span<double> out) {
            for (std::size_t i = 0; i < out.size(); ++i) out[i] = qnan;
        };

        std::array<double, 2> x{10.0, -10.0};
        std::vector<double> scratch(cg_preconditioned_scratch_size(2), 0.0);
        KrylovResult<double> res{};
        {
            ZeroMallocGuard guard("cg_poison_precond");
            res = cg_solve(A.view(), std::span<const double>(b), std::span<double>(x),
                           std::span<double>(scratch), poison, 1e-12, 20);
        }
        TEST_ASSERT(res.status == KrylovStatus::non_finite && !res.converged);
        TEST_ASSERT(std::isfinite(res.residual_norm));
        TEST_ASSERT(x[0] == 10.0 && x[1] == -10.0);

        x = {10.0, -10.0};
        scratch.assign(gmres_preconditioned_scratch_size(2, 2), 0.0);
        {
            ZeroMallocGuard guard("gmres_poison_precond");
            res = gmres_solve(A.view(), std::span<const double>(b), std::span<double>(x),
                              std::span<double>(scratch), poison, 2, 1e-12, 20);
        }
        TEST_ASSERT(res.status == KrylovStatus::non_finite && !res.converged);
        TEST_ASSERT(std::isfinite(res.residual_norm));
        TEST_ASSERT(x[0] == 10.0 && x[1] == -10.0);

        x = {10.0, -10.0};
        scratch.assign(bicgstab_preconditioned_scratch_size(2), 0.0);
        {
            ZeroMallocGuard guard("bicgstab_poison_precond");
            res = bicgstab_solve(A.view(), std::span<const double>(b), std::span<double>(x),
                                 std::span<double>(scratch), poison, 1e-12, 20);
        }
        TEST_ASSERT(res.status == KrylovStatus::non_finite && !res.converged);
        TEST_ASSERT(std::isfinite(res.residual_norm));
        TEST_ASSERT(x[0] == 10.0 && x[1] == -10.0);
    }

    // Mid-iteration preconditioner failure preserves the last committed finite iterate.
    {
        CsrMatrix<double> A(
            2, 2,
            {0, 2, 4},
            {0, 1, 0, 1},
            {4.0, 1.0, 1.0, 3.0}
        );
        std::array<double, 2> b{1.0, 0.0};

        // CG commits one finite iterate before the second preconditioner call fails.
        {
            std::array<double, 2> x{0.0, 0.0};
            int calls = 0;
            auto identity_then_poison = [&calls, qnan](std::span<const double> in, std::span<double> out) {
                ++calls;
                if (calls == 2) {
                    for (std::size_t i = 0; i < out.size(); ++i) out[i] = qnan;
                    return;
                }
                for (std::size_t i = 0; i < out.size(); ++i) out[i] = in[i];
            };
            std::vector<double> scratch(cg_preconditioned_scratch_size(2), 0.0);
            KrylovResult<double> res{};
            {
                ZeroMallocGuard guard("cg_mid_precond_fail");
                res = cg_solve(A.view(), std::span<const double>(b), std::span<double>(x),
                               std::span<double>(scratch), identity_then_poison, 1e-12, 5);
            }
            TEST_ASSERT(res.status == KrylovStatus::non_finite);
            TEST_ASSERT(calls == 2);
            TEST_ASSERT(approx_eq(x[0], 0.25) && approx_eq(x[1], 0.0));
        }

        // GMRES fails inside the first cycle before committing a candidate x.
        {
            std::array<double, 2> x{10.0, -5.0};
            int calls = 0;
            auto identity_then_poison = [&calls, qnan](std::span<const double> in, std::span<double> out) {
                ++calls;
                if (calls == 2) {
                    for (std::size_t i = 0; i < out.size(); ++i) out[i] = qnan;
                    return;
                }
                for (std::size_t i = 0; i < out.size(); ++i) out[i] = in[i];
            };
            std::vector<double> scratch(gmres_preconditioned_scratch_size(2, 2), 0.0);
            KrylovResult<double> res{};
            {
                ZeroMallocGuard guard("gmres_mid_precond_fail");
                res = gmres_solve(A.view(), std::span<const double>(b), std::span<double>(x),
                                  std::span<double>(scratch), identity_then_poison, 2, 1e-12, 10);
            }
            TEST_ASSERT(res.status == KrylovStatus::non_finite);
            TEST_ASSERT(calls == 2);
            TEST_ASSERT(x[0] == 10.0 && x[1] == -5.0);
        }

        // BiCGSTAB fails on the second preconditioner call before full-step x commit.
        {
            std::array<double, 2> b2{1.0, 2.0};
            std::array<double, 2> x{10.0, -5.0};
            int calls = 0;
            auto identity_then_poison = [&calls, qnan](std::span<const double> in, std::span<double> out) {
                ++calls;
                if (calls == 2) {
                    for (std::size_t i = 0; i < out.size(); ++i) out[i] = qnan;
                    return;
                }
                for (std::size_t i = 0; i < out.size(); ++i) out[i] = in[i];
            };
            std::vector<double> scratch(bicgstab_preconditioned_scratch_size(2), 0.0);
            KrylovResult<double> res{};
            {
                ZeroMallocGuard guard("bicgstab_mid_precond_fail");
                res = bicgstab_solve(A.view(), std::span<const double>(b2), std::span<double>(x),
                                     std::span<double>(scratch), identity_then_poison, 1e-12, 10);
            }
            TEST_ASSERT(res.status == KrylovStatus::non_finite);
            TEST_ASSERT(calls == 2);
            TEST_ASSERT(x[0] == 10.0 && x[1] == -5.0);
        }
    }

    // Zero RHS: finite A converges to x = 0; non-finite A reports non_finite and preserves x.
    {
        CsrMatrix<double> A(
            2, 2,
            {0, 2, 4},
            {0, 1, 0, 1},
            {4.0, 1.0, 1.0, 3.0}
        );
        CsrMatrix<double> A_nf(2, 2, {0, 1, 2}, {0, 1}, {qnan, 1.0});
        std::array<double, 2> zero_b{0.0, 0.0};

        std::array<double, 2> x{7.0, -3.0};
        std::vector<double> scratch(cg_scratch_size(2), 0.0);
        {
            ZeroMallocGuard guard("cg_zero_rhs");
            auto res = cg_solve(A.view(), std::span<const double>(zero_b), std::span<double>(x),
                                std::span<double>(scratch), 1e-12, 20);
            TEST_ASSERT(res.converged && res.status == KrylovStatus::converged);
        }
        TEST_ASSERT(x[0] == 0.0 && x[1] == 0.0);

        x = {7.0, -3.0};
        scratch.assign(gmres_scratch_size(2, 2), 0.0);
        {
            ZeroMallocGuard guard("gmres_zero_rhs");
            auto res = gmres_solve(A.view(), std::span<const double>(zero_b), std::span<double>(x),
                                   std::span<double>(scratch), 2, 1e-12, 20);
            TEST_ASSERT(res.converged && res.status == KrylovStatus::converged);
        }
        TEST_ASSERT(x[0] == 0.0 && x[1] == 0.0);

        x = {7.0, -3.0};
        scratch.assign(bicgstab_scratch_size(2), 0.0);
        {
            ZeroMallocGuard guard("bicgstab_zero_rhs");
            auto res = bicgstab_solve(A.view(), std::span<const double>(zero_b), std::span<double>(x),
                                      std::span<double>(scratch), 1e-12, 20);
            TEST_ASSERT(res.converged && res.status == KrylovStatus::converged);
        }
        TEST_ASSERT(x[0] == 0.0 && x[1] == 0.0);

        // Non-finite matrix entries must not be hidden by the zero-RHS shortcut.
        x = {7.0, -3.0};
        scratch.assign(cg_scratch_size(2), 0.0);
        {
            auto res = cg_solve(A_nf.view(), std::span<const double>(zero_b), std::span<double>(x),
                                std::span<double>(scratch), 1e-12, 20);
            TEST_ASSERT(res.status == KrylovStatus::non_finite && !res.converged);
            TEST_ASSERT(!std::isfinite(res.residual_norm));
        }
        TEST_ASSERT(x[0] == 7.0 && x[1] == -3.0);

        x = {7.0, -3.0};
        scratch.assign(gmres_scratch_size(2, 2), 0.0);
        {
            auto res = gmres_solve(A_nf.view(), std::span<const double>(zero_b), std::span<double>(x),
                                   std::span<double>(scratch), 2, 1e-12, 20);
            TEST_ASSERT(res.status == KrylovStatus::non_finite && !res.converged);
            TEST_ASSERT(!std::isfinite(res.residual_norm));
        }
        TEST_ASSERT(x[0] == 7.0 && x[1] == -3.0);

        x = {7.0, -3.0};
        scratch.assign(bicgstab_scratch_size(2), 0.0);
        {
            auto res = bicgstab_solve(A_nf.view(), std::span<const double>(zero_b), std::span<double>(x),
                                      std::span<double>(scratch), 1e-12, 20);
            TEST_ASSERT(res.status == KrylovStatus::non_finite && !res.converged);
            TEST_ASSERT(!std::isfinite(res.residual_norm));
        }
        TEST_ASSERT(x[0] == 7.0 && x[1] == -3.0);
    }

    // GMRES converged result also satisfies the recomputed true residual.
    {
        CsrMatrix<double> A(
            4, 4,
            {0, 2, 5, 8, 10},
            {0, 1, 0, 1, 2, 1, 2, 3, 2, 3},
            {4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0}
        );
        std::array<double, 4> b{1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> x{0.0, 0.0, 0.0, 0.0};
        std::vector<double> scratch(gmres_scratch_size(4, 2), 0.0);
        KrylovResult<double> res{};
        {
            ZeroMallocGuard guard("gmres_true_residual");
            res = gmres_solve(A.view(), std::span<const double>(b), std::span<double>(x),
                              std::span<double>(scratch), 2, 1e-12, 100);
        }
        TEST_ASSERT(res.converged);
        std::array<double, 4> y{};
        spmv(A.view(), std::span<const double>(x), std::span<double>(y));
        double true_sq = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            const double d = b[i] - y[i];
            true_sq += d * d;
        }
        TEST_ASSERT(std::sqrt(true_sq) < 1e-9);
    }
}

void test_no_checks_debug_does_not_assert() {
#if defined(KEISAN_NO_CHECKS) && !defined(NDEBUG)
    using namespace keisan;

    // With KEISAN_NO_CHECKS defined, constructor validation is disabled in every
    // build type. Before this fix, unconditional asserts aborted in Debug here.
    MatrixView<double, 2, 2> m(static_cast<double*>(nullptr));
    TEST_ASSERT(m.rows() == 2 && m.cols() == 2);

    TensorView3D<double, 2, 2, 2> t(static_cast<double*>(nullptr));
    TEST_ASSERT(t.nx() == 2 && t.ny() == 2 && t.nz() == 2);
#endif
}

void test_krylov_overload_conformance() {
    using namespace keisan;

    constexpr std::size_t n = 4;
    CsrMatrix<double> A(
        n, n,
        {0, 2, 5, 8, 10},
        {0, 1, 0, 1, 2, 1, 2, 3, 2, 3},
        {4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0, -1.0, -1.0, 4.0}
    );
    const auto A_const_view = static_cast<const CsrMatrix<double>&>(A).view();
    const std::array<double, n> b_data{1.0, 2.0, 3.0, 4.0};
    const std::span<const double> b_span(b_data);
    constexpr double rtol = 1e-10;
    constexpr std::size_t max_iters = 200;
    constexpr std::size_t restart = 2;

    JacobiPreconditioner<double> jac(A);
    auto observer = [](std::size_t, double) {};

    auto call = [](const char* label, auto&& fn) {
        ZeroMallocGuard guard(label);
        return fn();
    };

    auto check_match = [](const KrylovResult<double>& ref,
                          const std::array<double, n>& ref_x,
                          const KrylovResult<double>& got,
                          const std::array<double, n>& got_x) {
        TEST_ASSERT(got.status == ref.status);
        TEST_ASSERT(got.iterations == ref.iterations);
        TEST_ASSERT(std::abs(got.residual_norm - ref.residual_norm) <=
                    1e-9 * (std::max)(1.0, std::abs(ref.residual_norm)));
        for (std::size_t i = 0; i < n; ++i) {
            TEST_ASSERT(std::abs(got_x[i] - ref_x[i]) <=
                        1e-8 * (std::max)(1.0, std::abs(ref_x[i])));
        }
    };

    auto run_group = [&](std::size_t req_scratch,
                         const std::array<const char*, 8>& labels,
                         auto&& invoke_one) {
        std::vector<double> scratch_buf(req_scratch, 0.0);
        const std::span<double> scratch_span(scratch_buf);
        WorkspaceArena arena((req_scratch + 16) * sizeof(double));

        KrylovResult<double> ref{};
        std::array<double, n> ref_x{};

        for (std::size_t idx = 0; idx < 8; ++idx) {
            const bool use_view = (idx % 2) == 1;
            const bool use_arena = ((idx / 2) % 2) == 1;
            const bool use_obs = (idx / 4) == 1;

            std::array<double, n> x_arr{};
            const std::span<double> x_span(x_arr);
            if (use_arena) arena.reset();

            auto run_mat = [&](const auto& mat) {
                return call(labels[idx], [&] {
                    if (!use_arena && !use_obs) return invoke_one(mat, x_span, scratch_span);
                    if (use_arena && !use_obs)  return invoke_one(mat, x_span, arena);
                    if (!use_arena && use_obs)  return invoke_one(mat, x_span, scratch_span, observer);
                    return invoke_one(mat, x_span, arena, observer);
                });
            };
            const KrylovResult<double> res = use_view ? run_mat(A_const_view) : run_mat(A);

            if (idx == 0) {
                TEST_ASSERT(res.status == KrylovStatus::converged);
                ref = res;
                ref_x = x_arr;
            } else {
                check_match(ref, ref_x, res, x_arr);
            }
        }
    };

    // 1. cg_solve (8 unpreconditioned + 8 Jacobi-preconditioned)
    run_group(
        cg_scratch_size(n),
        {"cg_mat_scratch_unpre", "cg_view_scratch_unpre",
         "cg_mat_arena_unpre", "cg_view_arena_unpre",
         "cg_mat_scratch_obs_unpre", "cg_view_scratch_obs_unpre",
         "cg_mat_arena_obs_unpre", "cg_view_arena_obs_unpre"},
        [&](const auto& mat, std::span<double> x_sp, auto&& ws, auto&&... obs) {
            return cg_solve(mat, b_span, x_sp, ws, obs..., rtol, max_iters, 0.0);
        });

    run_group(
        cg_preconditioned_scratch_size(n),
        {"cg_mat_scratch_jac", "cg_view_scratch_jac",
         "cg_mat_arena_jac", "cg_view_arena_jac",
         "cg_mat_scratch_obs_jac", "cg_view_scratch_obs_jac",
         "cg_mat_arena_obs_jac", "cg_view_arena_obs_jac"},
        [&](const auto& mat, std::span<double> x_sp, auto&& ws, auto&&... obs) {
            return cg_solve(mat, b_span, x_sp, ws, jac, obs..., rtol, max_iters, 0.0);
        });

    // 2. gmres_solve (8 unpreconditioned + 8 Jacobi-preconditioned)
    run_group(
        gmres_scratch_size(n, restart),
        {"gmres_mat_scratch_unpre", "gmres_view_scratch_unpre",
         "gmres_mat_arena_unpre", "gmres_view_arena_unpre",
         "gmres_mat_scratch_obs_unpre", "gmres_view_scratch_obs_unpre",
         "gmres_mat_arena_obs_unpre", "gmres_view_arena_obs_unpre"},
        [&](const auto& mat, std::span<double> x_sp, auto&& ws, auto&&... obs) {
            return gmres_solve(mat, b_span, x_sp, ws, obs..., restart, rtol, max_iters, 0.0);
        });

    run_group(
        gmres_preconditioned_scratch_size(n, restart),
        {"gmres_mat_scratch_jac", "gmres_view_scratch_jac",
         "gmres_mat_arena_jac", "gmres_view_arena_jac",
         "gmres_mat_scratch_obs_jac", "gmres_view_scratch_obs_jac",
         "gmres_mat_arena_obs_jac", "gmres_view_arena_obs_jac"},
        [&](const auto& mat, std::span<double> x_sp, auto&& ws, auto&&... obs) {
            return gmres_solve(mat, b_span, x_sp, ws, jac, obs..., restart, rtol, max_iters, 0.0);
        });

    // 3. bicgstab_solve (8 unpreconditioned + 8 Jacobi-preconditioned)
    run_group(
        bicgstab_scratch_size(n),
        {"bicgstab_mat_scratch_unpre", "bicgstab_view_scratch_unpre",
         "bicgstab_mat_arena_unpre", "bicgstab_view_arena_unpre",
         "bicgstab_mat_scratch_obs_unpre", "bicgstab_view_scratch_obs_unpre",
         "bicgstab_mat_arena_obs_unpre", "bicgstab_view_arena_obs_unpre"},
        [&](const auto& mat, std::span<double> x_sp, auto&& ws, auto&&... obs) {
            return bicgstab_solve(mat, b_span, x_sp, ws, obs..., rtol, max_iters, 0.0);
        });

    run_group(
        bicgstab_preconditioned_scratch_size(n),
        {"bicgstab_mat_scratch_jac", "bicgstab_view_scratch_jac",
         "bicgstab_mat_arena_jac", "bicgstab_view_arena_jac",
         "bicgstab_mat_scratch_obs_jac", "bicgstab_view_scratch_obs_jac",
         "bicgstab_mat_arena_obs_jac", "bicgstab_view_arena_obs_jac"},
        [&](const auto& mat, std::span<double> x_sp, auto&& ws, auto&&... obs) {
            return bicgstab_solve(mat, b_span, x_sp, ws, jac, obs..., rtol, max_iters, 0.0);
        });

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    {
        auto expect_invalid_argument = [](auto&& fn) {
            bool threw = false;
            try {
                (void)fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            TEST_ASSERT(threw);
        };

        auto check_aliases_for_solver = [&](std::size_t required, auto&& call_with_spans) {
            auto run_for_mat = [&](const auto& mat) {
                // 1. b aliases x
                {
                    std::vector<double> bx{1.0, 2.0, 3.0, 4.0};
                    std::vector<double> scratch(required, 0.0);
                    expect_invalid_argument([&] {
                        return call_with_spans(mat, std::span<const double>(bx),
                                               std::span<double>(bx), std::span<double>(scratch));
                    });
                }
                // 2. scratch aliases x
                {
                    std::vector<double> buf((std::max)(required, n), 0.0);
                    std::vector<double> b_vec{1.0, 2.0, 3.0, 4.0};
                    expect_invalid_argument([&] {
                        return call_with_spans(mat, std::span<const double>(b_vec),
                                               std::span<double>(buf.data(), n),
                                               std::span<double>(buf.data(), required));
                    });
                }
                // 3. scratch aliases b
                {
                    std::vector<double> buf((std::max)(required, n), 0.0);
                    std::copy(b_data.begin(), b_data.end(), buf.begin());
                    std::vector<double> x_vec(n, 0.0);
                    expect_invalid_argument([&] {
                        return call_with_spans(mat, std::span<const double>(buf.data(), n),
                                               std::span<double>(x_vec),
                                               std::span<double>(buf.data(), required));
                    });
                }
            };
            run_for_mat(A);
            run_for_mat(A_const_view);
        };

        check_aliases_for_solver(cg_scratch_size(n),
            [&](const auto& mat, std::span<const double> b, std::span<double> x, std::span<double> sc) {
                return cg_solve(mat, b, x, sc, rtol, max_iters, 0.0);
            });
        check_aliases_for_solver(gmres_scratch_size(n, restart),
            [&](const auto& mat, std::span<const double> b, std::span<double> x, std::span<double> sc) {
                return gmres_solve(mat, b, x, sc, restart, rtol, max_iters, 0.0);
            });
        check_aliases_for_solver(bicgstab_scratch_size(n),
            [&](const auto& mat, std::span<const double> b, std::span<double> x, std::span<double> sc) {
                return bicgstab_solve(mat, b, x, sc, rtol, max_iters, 0.0);
            });
    }
#endif
}

void test_ilu0_state_transitions() {
    using namespace keisan;

    CsrMatrix<double, int> A1(
        3, 3,
        {0, 2, 4, 6},
        {0, 1, 1, 2, 0, 2},
        {4.0, -1.0, 4.0, -1.0, -1.0, 4.0}
    );
    CsrMatrix<double, int> A2(
        3, 3,
        {0, 2, 4, 6},
        {0, 2, 0, 1, 1, 2},
        {4.0, -1.0, -1.0, 4.0, -1.0, 4.0}
    );

    auto assert_invariants = [](const Ilu0Preconditioner<double, int>& p) {
        if (p.is_factorized()) {
            TEST_ASSERT(p.is_analyzed());
            TEST_ASSERT(p.status() != PreconditionerStatus::uninitialized);
        } else {
            TEST_ASSERT(p.status() == PreconditionerStatus::uninitialized);
        }
    };

    // 1. Default-constructed
    Ilu0Preconditioner<double, int> p;
    TEST_ASSERT(!p.is_analyzed());
    TEST_ASSERT(!p.is_factorized());
    TEST_ASSERT(p.status() == PreconditionerStatus::uninitialized);
    assert_invariants(p);

    // 2. After analyze(A1)
    p.analyze(A1);
    TEST_ASSERT(p.is_analyzed());
    TEST_ASSERT(!p.is_factorized());
    TEST_ASSERT(p.status() == PreconditionerStatus::uninitialized);
    assert_invariants(p);

    // 3. After factorize(A1) + numerical apply
    p.factorize(A1);
    TEST_ASSERT(p.is_analyzed());
    TEST_ASSERT(p.is_factorized());
    TEST_ASSERT(p.status() == PreconditionerStatus::ok);
    assert_invariants(p);
    {
        std::array<double, 3> in{1.0, 2.0, 3.0};
        std::array<double, 3> out{};
        {
            ZeroMallocGuard guard("ilu0_transitions_apply");
            p.apply(std::span<const double>(in), std::span<double>(out));
        }
        for (double v : out) {
            TEST_ASSERT(std::isfinite(v));
        }
    }

    // 4. Empty-matrix path
    {
        CsrMatrix<double, int> E(0, 0, {0}, {}, {});
        Ilu0Preconditioner<double, int> pe;
        pe.analyze(E);
        TEST_ASSERT(pe.is_analyzed() && !pe.is_factorized());
        TEST_ASSERT(pe.status() == PreconditionerStatus::uninitialized);
        assert_invariants(pe);

        pe.factorize(E);
        TEST_ASSERT(pe.is_analyzed() && pe.is_factorized());
        TEST_ASSERT(pe.status() == PreconditionerStatus::ok);
        assert_invariants(pe);
    }

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    auto expect_throw = [](auto tag, auto&& fn) {
        using Ex = typename decltype(tag)::type;
        bool threw = false;
        try {
            fn();
        } catch (const Ex&) {
            threw = true;
        }
        TEST_ASSERT(threw);
    };

    // 5. Factorize before analyze
    {
        Ilu0Preconditioner<double, int> q;
        expect_throw(std::type_identity<std::logic_error>{}, [&] { q.factorize(A1); });
        TEST_ASSERT(!q.is_analyzed() && !q.is_factorized());
        TEST_ASSERT(q.status() == PreconditionerStatus::uninitialized);
        assert_invariants(q);
    }

    // 6. Apply before factorize
    {
        Ilu0Preconditioner<double, int> q;
        q.analyze(A1);
        std::array<double, 3> in{1.0, 2.0, 3.0};
        std::array<double, 3> out{};
        expect_throw(std::type_identity<std::logic_error>{}, [&] {
            q.apply(std::span<const double>(in), std::span<double>(out));
        });
        TEST_ASSERT(q.is_analyzed() && !q.is_factorized());
        TEST_ASSERT(q.status() == PreconditionerStatus::uninitialized);
        assert_invariants(q);
    }

    // 7 & 8. Failed factorize (pattern mismatch) leaves analyzed & !factorized, then recovery succeeds
    {
        Ilu0Preconditioner<double, int> q;
        q.analyze(A1);
        q.factorize(A1);

        expect_throw(std::type_identity<std::invalid_argument>{}, [&] { q.factorize(A2); });
        TEST_ASSERT(q.is_analyzed() && !q.is_factorized());
        TEST_ASSERT(q.status() == PreconditionerStatus::uninitialized);
        assert_invariants(q);

        std::array<double, 3> in{1.0, 2.0, 3.0};
        std::array<double, 3> out{};
        expect_throw(std::type_identity<std::logic_error>{}, [&] {
            q.apply(std::span<const double>(in), std::span<double>(out));
        });

        // 8. Recovery
        q.factorize(A1);
        TEST_ASSERT(q.is_analyzed() && q.is_factorized());
        TEST_ASSERT(q.status() == PreconditionerStatus::ok);
        assert_invariants(q);
    }

    // 9. Failed analyze resets to uninitialized, then subsequent analyze succeeds
    {
        Ilu0Preconditioner<double, int> q;
        CsrMatrix<double, int> rect(2, 3, {0, 1, 2}, {0, 1}, {1.0, 1.0});
        expect_throw(std::type_identity<std::invalid_argument>{}, [&] { q.analyze(rect); });
        TEST_ASSERT(!q.is_analyzed() && !q.is_factorized());
        TEST_ASSERT(q.status() == PreconditionerStatus::uninitialized);
        assert_invariants(q);

        q.analyze(A1);
        TEST_ASSERT(q.is_analyzed() && !q.is_factorized());
        TEST_ASSERT(q.status() == PreconditionerStatus::uninitialized);
        assert_invariants(q);
    }
#endif
}

} // namespace

int main() {
#if defined(_OPENMP)
    // Warm up OpenMP runtime thread pool before ZeroMallocGuard checks.
    {
        using namespace keisan;
        std::vector<double> w_in(64, 1.0), w_out(64, 0.0);
        assign_parallel(w_out, 2.0 * w_in);
    }
#endif
    test_concepts_and_constexpr();
    test_complex_runtime();
    test_sizes_for_type<double>();
    test_sizes_for_type<float>();
    test_integral_types();
    test_strided_span_and_views();
    test_dg_kernels_edge_cases();
    test_nan_inf_and_errors();
    test_openmp_determinism();
    test_simd_tails_reductions_and_fused<double>();
    test_simd_tails_reductions_and_fused<float>();
    test_assign_par_paths();
    test_audit_regressions();
    test_option_a_for_type<double>();
    test_option_a_for_type<float>();
    test_static_extent_preservation();
    test_ast_lifetime_and_deleted_rvalues();
    test_scratch_span_large_zero_malloc();
    test_complex_extended_and_repro();
    test_new_math_functions();
    test_strided_span_operators_and_iterators();
    test_ode_rk4_convergence_and_quadrature_exactness();
    test_batched_solvers_large_n_and_try_api();
    test_views_and_sparse_krylov();
    test_openmp_large_parallel_and_repro();
    test_zero_malloc_guard_catches_aligned_new();
    test_matvec_fixed_extent_span();
    test_parallel_compensated_policy();
    test_zero_extent_view_slicing();
    test_issue_41_and_45_regressions();
    test_issue_36_37_43_regressions();
    test_sparse_validation_and_safety();
    test_issues_39_40_44();
    test_validation_and_overflow_hardening();
    test_issue_52_mdspan_regressions();
    test_issues_47_51();
    test_preconditioner_status_and_staging();
    test_issue_48_regressions();
    test_issues_46_49_50_53();
    test_issue_55_regressions();
    test_issue_56_overlap_distinct_allocations();
    test_issue_54_kmem_regressions();
    test_krylov_overload_conformance();
    test_ilu0_state_transitions();
    test_issue_59_alias_assertions();
    test_no_checks_debug_does_not_assert();

    std::cout << "ALL EDGE CASE, CONSTEXPR, AND DETERMINISM TESTS PASSED!\n";
    return 0;
}
