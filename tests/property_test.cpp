#include "test_harness.hpp"
#include <keisan/keisan.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

constexpr std::uint64_t kMasterSeed = 0x5EED1234CAFEBEEFULL;
constexpr std::array<std::size_t, 8> kPrimeOddLengths = {0, 1, 3, 7, 13, 31, 127, 1021};

template<typename T>
bool approx_or_special_eq(T actual, T expected, T rel_tol, T abs_tol) {
    if (std::isnan(expected)) {
        return std::isnan(actual);
    }
    if (std::isnan(actual)) {
        return false;
    }
    if (std::isinf(expected)) {
        return std::isinf(actual) && (std::signbit(actual) == std::signbit(expected));
    }
    if (std::isinf(actual)) {
        return false;
    }
    const T diff = std::abs(actual - expected);
    const T scale = std::max(std::abs(actual), std::abs(expected));
    return diff <= abs_tol + rel_tol * scale;
}

template<typename T>
T random_finite(std::mt19937_64& rng, T lo = T{-10}, T hi = T{10}) {
    std::uniform_real_distribution<T> dist(lo, hi);
    return dist(rng);
}

template<typename T>
T random_denormal(std::mt19937_64& rng) {
    const T dmin = std::numeric_limits<T>::denorm_min();
    std::uniform_int_distribution<int> mag(1, 255);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    const T val = dmin * static_cast<T>(mag(rng));
    return sign_dist(rng) == 0 ? val : -val;
}

template<typename T>
T random_edge_value(std::mt19937_64& rng) {
    std::uniform_int_distribution<int> kind(0, 9);
    const int k = kind(rng);
    if (k == 0) return std::numeric_limits<T>::quiet_NaN();
    if (k == 1) return std::numeric_limits<T>::infinity();
    if (k == 2) return -std::numeric_limits<T>::infinity();
    if (k == 3 || k == 4) return random_denormal<T>(rng);
    if (k == 5) return T{0};
    if (k == 6) return -T{0};
    return random_finite<T>(rng);
}

template<typename T>
void fill_finite(std::mt19937_64& rng, std::vector<T>& v, T lo = T{-10}, T hi = T{10}) {
    for (auto& x : v) x = random_finite<T>(rng, lo, hi);
}

template<typename T>
void fill_denormal(std::mt19937_64& rng, std::vector<T>& v) {
    for (auto& x : v) x = random_denormal<T>(rng);
}

template<typename T>
void fill_mixed_edge(std::mt19937_64& rng, std::vector<T>& v) {
    for (auto& x : v) x = random_edge_value<T>(rng);
}

inline std::size_t pick_injection_index(std::mt19937_64& rng, std::size_t n, int mode) {
    if (n <= 1) return 0;
    if (mode == 0) return 0;                                   // head
    if (mode == 1) return n - 1;                               // scalar tail
    std::uniform_int_distribution<std::size_t> dist(0, n - 1); // random middle/anywhere
    return dist(rng);
}

// ============================================================================
// 1. Vector Expressions & StridedSpan Properties
// ============================================================================
template<typename T>
void test_vector_expressions(std::mt19937_64& rng) {
    using namespace keisan;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};

    for (std::size_t n : kPrimeOddLengths) {
        aligned_vector<T> a(n), b(n), c(n), out(n), out_stream(n), out_par(n);
        std::vector<T> ref(n);

        for (int trial = 0; trial < 4; ++trial) {
            if (trial == 0) {
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = random_finite<T>(rng);
                    b[i] = random_finite<T>(rng);
                    c[i] = random_finite<T>(rng);
                }
            } else if (trial == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = random_denormal<T>(rng);
                    b[i] = random_denormal<T>(rng);
                    c[i] = random_finite<T>(rng, T{0.5}, T{2.0});
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = random_edge_value<T>(rng);
                    b[i] = random_edge_value<T>(rng);
                    c[i] = random_edge_value<T>(rng);
                }
            }

            const T alpha = random_finite<T>(rng, T{0.25}, T{3.0});
            for (std::size_t i = 0; i < n; ++i) {
                ref[i] = alpha * a[i] + b[i] - c[i];
            }

            {
                ZeroMallocGuard guard("vec_expr_assign");
                std::span<const T> sa(a.data(), n);
                std::span<const T> sb(b.data(), n);
                std::span<const T> sc(c.data(), n);
                std::span<T> sout(out.data(), n);
                std::span<T> sstream(out_stream.data(), n);
                std::span<T> spar(out_par.data(), n);

                assign(sout, alpha * sa + sb - sc);
                assign_stream(sstream, alpha * sa + sb - sc);
                assign_parallel(spar, alpha * sa + sb - sc);
            }

            for (std::size_t i = 0; i < n; ++i) {
                TEST_ASSERT(approx_or_special_eq(out[i], ref[i], rel_tol, abs_tol));
                TEST_ASSERT(approx_or_special_eq(out_stream[i], ref[i], rel_tol, abs_tol));
                TEST_ASSERT(approx_or_special_eq(out_par[i], ref[i], rel_tol, abs_tol));
            }

            // Element-wise math & compound ops
            for (std::size_t i = 0; i < n; ++i) {
                const T v = std::abs(a[i]);
                ref[i] = std::sqrt(v) + std::max(b[i], T{0});
            }
            {
                ZeroMallocGuard guard("vec_expr_math_compound");
                std::span<const T> sa(a.data(), n);
                std::span<const T> sb(b.data(), n);
                std::span<T> sout(out.data(), n);
                assign(sout, sqrt(abs(sa)) + max(sb, T{0}));
                sout += sb;
                sout -= sb;
            }
            for (std::size_t i = 0; i < n; ++i) {
                // sout += sb; sout -= sb can introduce Inf - Inf -> NaN if sb[i] is Inf, so only check when sb[i] is finite
                if (std::isfinite(b[i])) {
                    TEST_ASSERT(approx_or_special_eq(out[i], ref[i], rel_tol, abs_tol));
                } else {
                    TEST_ASSERT(std::isnan(out[i]) || std::isinf(out[i]));
                }
            }
        }

        // StridedSpan with odd stride = 3
        constexpr std::size_t kStride = 3;
        std::vector<T> strided_buf(n * kStride + 2, T{0});
        std::vector<T> strided_out_buf(n * kStride + 2, T{0});
        for (std::size_t i = 0; i < n; ++i) {
            strided_buf[i * kStride] = random_edge_value<T>(rng);
            ref[i] = T{2} * strided_buf[i * kStride] + T{1};
        }
        {
            ZeroMallocGuard guard("vec_expr_strided");
            StridedSpan<const T> sin(strided_buf.data(), n, kStride);
            StridedSpan<T> sout(strided_out_buf.data(), n, kStride);
            assign(sout, T{2} * sin + T{1});
        }
        for (std::size_t i = 0; i < n; ++i) {
            TEST_ASSERT(approx_or_special_eq(strided_out_buf[i * kStride], ref[i], rel_tol, abs_tol));
        }
    }
}

// ============================================================================
// 2. Reductions (sum, dot, norm_*, reduce_min, reduce_max)
// ============================================================================
template<typename T>
void test_reductions_nan_inf_denormal(std::mt19937_64& rng) {
    using namespace keisan;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};
    const T qnan = std::numeric_limits<T>::quiet_NaN();
    const T pinf = std::numeric_limits<T>::infinity();
    const T ninf = -std::numeric_limits<T>::infinity();

    // 2a. Zero-length span behavior
    {
        std::vector<T> empty_v;
        std::span<const T> se(empty_v);
        {
            ZeroMallocGuard guard("reduce_empty");
            TEST_ASSERT(sum(se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(sum(se, ReductionPolicy::REPRODUCIBLE) == T{0});
            TEST_ASSERT(dot(se, se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(dot(se, se, ReductionPolicy::REPRODUCIBLE) == T{0});
            TEST_ASSERT(norm_l2(se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(norm_l2(se, ReductionPolicy::REPRODUCIBLE) == T{0});
            TEST_ASSERT(norm_l2_squared(se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(norm_l1(se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(norm_l1(se, ReductionPolicy::REPRODUCIBLE) == T{0});
            TEST_ASSERT(norm_inf(se) == T{0});
        }
#if !defined(KEISAN_NO_EXCEPTIONS) && (defined(__EXCEPTIONS) || defined(_CPPUNWIND))
        bool threw_min = false;
        try {
            (void)reduce_min(se);
        } catch (const std::invalid_argument&) {
            threw_min = true;
        }
        TEST_ASSERT(threw_min);

        bool threw_max = false;
        try {
            (void)reduce_max(se);
        } catch (const std::invalid_argument&) {
            threw_max = true;
        }
        TEST_ASSERT(threw_max);
#endif
    }

    // 2b. Prime/odd lengths: finite, denormals, NaN propagation, Inf propagation
    for (std::size_t n : kPrimeOddLengths) {
        if (n == 0) continue;

        std::vector<T> x(n), y(n);

        // Finite random check + policy agreement + norm inequalities
        fill_finite(rng, x);
        fill_finite(rng, y);
        T ref_sum{0}, ref_dot{0}, ref_l1{0}, ref_inf{0};
        T ref_min = x[0], ref_max = x[0];
        for (std::size_t i = 0; i < n; ++i) {
            ref_sum += x[i];
            ref_dot += x[i] * y[i];
            ref_l1 += std::abs(x[i]);
            ref_inf = std::max(ref_inf, std::abs(x[i]));
            ref_min = std::min(ref_min, x[i]);
            ref_max = std::max(ref_max, x[i]);
        }
        {
            ZeroMallocGuard guard("reduce_finite");
            std::span<const T> sx(x), sy(y);
            const T s_fast = sum(sx, ReductionPolicy::FAST);
            const T s_repr = sum(sx, ReductionPolicy::REPRODUCIBLE);
            const T d_fast = dot(sx, sy, ReductionPolicy::FAST);
            const T d_repr = dot(sx, sy, ReductionPolicy::REPRODUCIBLE);
            const T l2_fast = norm_l2(sx, ReductionPolicy::FAST);
            const T l2_repr = norm_l2(sx, ReductionPolicy::REPRODUCIBLE);
            const T l1_fast = norm_l1(sx, ReductionPolicy::FAST);
            const T l1_repr = norm_l1(sx, ReductionPolicy::REPRODUCIBLE);
            const T linf = norm_inf(sx);
            const T rmin = reduce_min(sx);
            const T rmax = reduce_max(sx);

            TEST_ASSERT(approx_or_special_eq(s_fast, ref_sum, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(s_repr, ref_sum, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(d_fast, ref_dot, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(d_repr, ref_dot, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(l1_fast, ref_l1, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(l1_repr, ref_l1, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(linf, ref_inf, rel_tol, abs_tol));
            TEST_ASSERT(rmin == ref_min);
            TEST_ASSERT(rmax == ref_max);
            TEST_ASSERT(rmin <= rmax);
            TEST_ASSERT(linf <= l2_fast + abs_tol);
            TEST_ASSERT(l2_fast <= l1_fast + abs_tol);
            TEST_ASSERT(approx_or_special_eq(l2_fast, l2_repr, rel_tol, abs_tol));
        }

        // Denormal values: norm_l2 scaling must prevent underflow to 0
        fill_denormal(rng, x);
        {
            ZeroMallocGuard guard("reduce_denormal");
            std::span<const T> sx(x);
            const T l2 = norm_l2(sx, ReductionPolicy::FAST);
            const T l2_r = norm_l2(sx, ReductionPolicy::REPRODUCIBLE);
            const T l1 = norm_l1(sx, ReductionPolicy::FAST);
            const T linf = norm_inf(sx);
            const T rmin = reduce_min(sx);
            const T rmax = reduce_max(sx);
            TEST_ASSERT(l2 > T{0} && std::isfinite(l2));
            TEST_ASSERT(l2_r > T{0} && std::isfinite(l2_r));
            TEST_ASSERT(l1 > T{0} && std::isfinite(l1));
            TEST_ASSERT(linf > T{0} && std::isfinite(linf));
            TEST_ASSERT(rmin <= rmax);
        }

        // NaN propagation at head, tail, and random interior
        for (int mode = 0; mode < 3; ++mode) {
            fill_finite(rng, x);
            fill_finite(rng, y, T{1}, T{2});
            const std::size_t idx = pick_injection_index(rng, n, mode);
            x[idx] = qnan;

            ZeroMallocGuard guard("reduce_nan_prop");
            std::span<const T> sx(x), sy(y);
            TEST_ASSERT(std::isnan(sum(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(sum(sx, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(std::isnan(dot(sx, sy, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(dot(sx, sy, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(std::isnan(norm_l2(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(norm_l2(sx, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(std::isnan(norm_l2_squared(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(norm_l1(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(norm_l1(sx, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(std::isnan(norm_inf(sx)));
            TEST_ASSERT(std::isnan(reduce_min(sx)));
            TEST_ASSERT(std::isnan(reduce_max(sx)));
        }

        // Inf propagation (+Inf)
        for (int mode = 0; mode < 3; ++mode) {
            fill_finite(rng, x);
            fill_finite(rng, y, T{1}, T{2});
            const std::size_t idx = pick_injection_index(rng, n, mode);
            x[idx] = pinf;

            ZeroMallocGuard guard("reduce_inf_prop");
            std::span<const T> sx(x), sy(y);
            TEST_ASSERT(sum(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(sum(sx, ReductionPolicy::REPRODUCIBLE) == pinf);
            TEST_ASSERT(dot(sx, sy, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(dot(sx, sy, ReductionPolicy::REPRODUCIBLE) == pinf);
            TEST_ASSERT(norm_l2(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(norm_l2(sx, ReductionPolicy::REPRODUCIBLE) == pinf);
            TEST_ASSERT(norm_l1(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(norm_inf(sx) == pinf);
            TEST_ASSERT(reduce_max(sx) == pinf);
            TEST_ASSERT(std::isfinite(reduce_min(sx)) || n == 1);
        }

        // Opposite-sign Inf (+Inf and -Inf) for n >= 2
        if (n >= 2) {
            fill_finite(rng, x);
            x[0] = pinf;
            x[n - 1] = ninf;

            ZeroMallocGuard guard("reduce_opp_inf");
            std::span<const T> sx(x);
            TEST_ASSERT(std::isnan(sum(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(sum(sx, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(norm_l2(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(norm_l1(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(norm_inf(sx) == pinf);
            TEST_ASSERT(reduce_min(sx) == ninf);
            TEST_ASSERT(reduce_max(sx) == pinf);
        }
    }
}

// ============================================================================
// 3. Tensor Contractions & Matvec
// ============================================================================
template<typename T>
void test_tensor_contractions(std::mt19937_64& rng) {
    using namespace keisan;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};

    // Prime/odd 3D tensor shapes + zero-dim shape
    struct Shape { std::size_t x, y, z; };
    const std::array<Shape, 4> shapes = {{{0, 5, 7}, {1, 13, 1}, {3, 5, 7}, {7, 3, 11}}};

    for (const auto& s : shapes) {
        const std::size_t total = s.x * s.y * s.z;
        std::vector<T> in_t(total);
        std::vector<T> out_t(total, T{0});
        std::vector<T> ref_t(total, T{0});
        std::vector<T> scratch(total, T{0});

        // Test along X, Y, Z
        auto run_axis = [&]<Axis AxisDir>(std::size_t dim) {
            std::vector<T> op(dim * dim);
            fill_finite(rng, op, T{-2}, T{2});
            fill_finite(rng, in_t, T{-3}, T{3});

            // Inject NaN / Inf in one slice when non-empty
            if (total > 0) {
                in_t[0] = std::numeric_limits<T>::quiet_NaN();
                if (total > 1) {
                    in_t[total - 1] = std::numeric_limits<T>::infinity();
                }
            }

            // Scalar reference (keisan layout is x-innermost: (iz * dim_y + iy) * dim_x + ix)
            for (std::size_t iz = 0; iz < s.z; ++iz) {
                for (std::size_t iy = 0; iy < s.y; ++iy) {
                    for (std::size_t ix = 0; ix < s.x; ++ix) {
                        T acc{0};
                        if constexpr (static_cast<std::size_t>(AxisDir) == 0) {
                            for (std::size_t k = 0; k < s.x; ++k) {
                                acc += op[ix * s.x + k] * in_t[(iz * s.y + iy) * s.x + k];
                            }
                        } else if constexpr (static_cast<std::size_t>(AxisDir) == 1) {
                            for (std::size_t k = 0; k < s.y; ++k) {
                                acc += op[iy * s.y + k] * in_t[(iz * s.y + k) * s.x + ix];
                            }
                        } else {
                            for (std::size_t k = 0; k < s.z; ++k) {
                                acc += op[iz * s.z + k] * in_t[(k * s.y + iy) * s.x + ix];
                            }
                        }
                        ref_t[(iz * s.y + iy) * s.x + ix] = acc;
                    }
                }
            }

            {
                ZeroMallocGuard guard("contract_axis");
                contract_axis<AxisDir>(
                    std::span<const T>(op),
                    std::span<const T>(in_t),
                    std::span<T>(out_t),
                    s.x, s.y, s.z,
                    std::span<T>(scratch));
            }

            for (std::size_t idx = 0; idx < total; ++idx) {
                TEST_ASSERT(approx_or_special_eq(out_t[idx], ref_t[idx], rel_tol, abs_tol));
            }
        };

        run_axis.template operator()<Axis::X>(s.x);
        run_axis.template operator()<Axis::Y>(s.y);
        run_axis.template operator()<Axis::Z>(s.z);
    }

    // Rectangular matvec & matvec_transposed with prime/odd dimensions + denormals/NaN/Inf
    const std::array<std::pair<std::size_t, std::size_t>, 4> mat_dims = {{{0, 7}, {7, 0}, {13, 31}, {31, 13}}};
    for (const auto& [rows, cols] : mat_dims) {
        std::vector<T> M(rows * cols);
        std::vector<T> x(cols);
        std::vector<T> y(rows, T{0});
        std::vector<T> ref(rows, T{0});
        std::vector<T> scratch(rows, T{0});

        fill_finite(rng, M);
        fill_denormal(rng, x);
        if (cols > 0) x[cols / 2] = std::numeric_limits<T>::quiet_NaN();
        if (rows > 0 && cols > 0) M[0] = std::numeric_limits<T>::infinity();

        for (std::size_t r = 0; r < rows; ++r) {
            T acc{0};
            for (std::size_t c = 0; c < cols; ++c) {
                acc += M[r * cols + c] * x[c];
            }
            ref[r] = acc;
        }
        {
            ZeroMallocGuard guard("matvec_edge");
            matvec(std::span<const T>(M), std::span<const T>(x), std::span<T>(y), rows, cols, std::span<T>(scratch));
        }
        for (std::size_t r = 0; r < rows; ++r) {
            TEST_ASSERT(approx_or_special_eq(y[r], ref[r], rel_tol, abs_tol));
        }
    }
}

// ============================================================================
// 4. Batched SoA Solvers & Sparse Krylov Solvers
// ============================================================================
template<std::size_t N, typename T>
void test_batched_soa_for_n(std::mt19937_64& rng) {
    using namespace keisan;
    constexpr T tol = std::is_same_v<T, float> ? T{1e-3f} : T{1e-10};
    const std::array<std::size_t, 6> batch_sizes = {0, 1, 3, 7, 13, 31};

    for (std::size_t B : batch_sizes) {
        std::vector<aligned_vector<T>> mat_storage(N * N, aligned_vector<T>(B));
        std::vector<aligned_vector<T>> rhs_storage(N, aligned_vector<T>(B));
        std::vector<aligned_vector<T>> sol_storage(N, aligned_vector<T>(B, T{0}));
        std::vector<aligned_vector<T>> lu_storage(N * N, aligned_vector<T>(B));
        std::vector<aligned_vector<std::size_t>> piv_storage(N, aligned_vector<std::size_t>(B, 0));

        std::array<const T*, N * N> mat_ptrs{};
        std::array<const T*, N> rhs_ptrs{};
        std::array<T*, N> sol_ptrs{};
        std::array<T*, N * N> lu_ptrs{};
        std::array<const T*, N * N> lu_const_ptrs{};
        std::array<std::size_t*, N> piv_ptrs{};
        std::array<const std::size_t*, N> piv_const_ptrs{};

        for (std::size_t k = 0; k < N * N; ++k) {
            mat_ptrs[k] = mat_storage[k].data();
            lu_ptrs[k] = lu_storage[k].data();
            lu_const_ptrs[k] = lu_storage[k].data();
        }
        for (std::size_t r = 0; r < N; ++r) {
            rhs_ptrs[r] = rhs_storage[r].data();
            sol_ptrs[r] = sol_storage[r].data();
            piv_ptrs[r] = piv_storage[r].data();
            piv_const_ptrs[r] = piv_storage[r].data();
        }

        // Build strictly diagonally dominant systems
        for (std::size_t e = 0; e < B; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                T row_sum{0};
                for (std::size_t c = 0; c < N; ++c) {
                    if (r != c) {
                        const T v = random_finite<T>(rng, T{-1}, T{1});
                        mat_storage[r * N + c][e] = v;
                        row_sum += std::abs(v);
                    }
                }
                mat_storage[r * N + r][e] = row_sum + T{2};
                rhs_storage[r][e] = random_finite<T>(rng, T{-5}, T{5});
            }
        }

        BatchSolveResult res{};
        BatchSolveResult lu_res{};
        {
            ZeroMallocGuard guard("batched_soa_valid");
            res = try_solve_batched_soa<N, T>(mat_ptrs.data(), rhs_ptrs.data(), sol_ptrs.data(), B);
            lu_res = try_lu_factor_batched_soa<N, T, std::size_t>(mat_ptrs.data(), lu_ptrs.data(), piv_ptrs.data(), B);
            if (lu_res.ok) {
                lu_solve_batched_soa<N, T, std::size_t>(lu_const_ptrs.data(), piv_const_ptrs.data(), rhs_ptrs.data(), sol_ptrs.data(), B);
            }
        }
        TEST_ASSERT(res.ok);
        TEST_ASSERT(lu_res.ok);

        for (std::size_t e = 0; e < B; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                T ax{0};
                for (std::size_t c = 0; c < N; ++c) {
                    ax += mat_storage[r * N + c][e] * sol_storage[c][e];
                }
                TEST_ASSERT(std::abs(ax - rhs_storage[r][e]) <= tol);
            }
        }

        // Inject NaN or Inf into one batch element and verify it does not crash or corrupt valid neighbors
        if (B >= 1) {
            const std::size_t bad_e = B / 2;
            mat_storage[0][bad_e] = std::numeric_limits<T>::quiet_NaN();
            for (std::size_t e = 0; e < B; ++e) {
                for (std::size_t r = 0; r < N; ++r) {
                    sol_storage[r][e] = T{0};
                }
            }
            BatchSolveResult bad_res{};
            {
                ZeroMallocGuard guard("batched_soa_nan");
                bad_res = try_solve_batched_soa<N, T>(mat_ptrs.data(), rhs_ptrs.data(), sol_ptrs.data(), B);
            }
            // Either solver reports failure on bad_e or propagates NaN into sol_storage[*][bad_e]
            bool bad_has_nan = false;
            for (std::size_t r = 0; r < N; ++r) {
                if (std::isnan(sol_storage[r][bad_e])) bad_has_nan = true;
            }
            TEST_ASSERT(!bad_res.ok || bad_has_nan);

            // Valid neighbor elements must remain finite and accurate if bad_res.ok or for e != bad_e
            if (B >= 2) {
                const std::size_t good_e = (bad_e == 0) ? 1 : 0;
                // Only check if bad_res didn't abort the SIMD chunk before writing good_e
                bool good_written = false;
                for (std::size_t r = 0; r < N; ++r) {
                    if (sol_storage[r][good_e] != T{0}) good_written = true;
                }
                if (good_written) {
                    for (std::size_t r = 0; r < N; ++r) {
                        TEST_ASSERT(std::isfinite(sol_storage[r][good_e]));
                    }
                }
            }
        }
    }
}

template<typename T>
void test_sparse_krylov(std::mt19937_64& rng) {
    using namespace keisan;
    constexpr T tol = std::is_same_v<T, float> ? T{1e-3f} : T{1e-8};
    const std::array<std::size_t, 6> sizes = {0, 1, 3, 7, 13, 31};

    for (std::size_t n : sizes) {
        // Build SPD tridiagonal CSR matrix: diag = 4, off-diag = -1
        std::vector<std::size_t> row_ptr(n + 1, 0);
        std::vector<std::size_t> col_idx;
        std::vector<T> values;
        for (std::size_t r = 0; r < n; ++r) {
            if (r > 0) {
                col_idx.push_back(r - 1);
                values.push_back(T{-1});
            }
            col_idx.push_back(r);
            values.push_back(T{4});
            if (r + 1 < n) {
                col_idx.push_back(r + 1);
                values.push_back(T{-1});
            }
            row_ptr[r + 1] = col_idx.size();
        }

        CsrMatrixView<const T, const std::size_t> A(
            n, n,
            std::span<const std::size_t>(row_ptr),
            std::span<const std::size_t>(col_idx),
            std::span<const T>(values));

        std::vector<T> b(n), x_cg(n, T{0}), x_gmres(n, T{0}), y_spmv(n, T{0});
        for (std::size_t i = 0; i < n; ++i) {
            b[i] = random_finite<T>(rng, T{-5}, T{5});
        }

        constexpr std::size_t kRestart = 10;
        std::vector<T> cg_scratch(3 * n, T{0});
        std::vector<T> gmres_scratch(gmres_scratch_size(n, kRestart), T{0});

        KrylovResult<T> cg_res{}, gmres_res{};
        {
            ZeroMallocGuard guard("sparse_krylov_valid");
            spmv(A, std::span<const T>(b), std::span<T>(y_spmv));
            cg_res = cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_scratch), tol, 200);
            gmres_res = gmres_solve(A, std::span<const T>(b), std::span<T>(x_gmres), std::span<T>(gmres_scratch), kRestart, tol, 200);
        }
        TEST_ASSERT(cg_res.converged);
        TEST_ASSERT(gmres_res.converged);

        // Verify NaN and Inf propagation in b
        if (n >= 1) {
            b[n / 2] = std::numeric_limits<T>::quiet_NaN();
            std::fill(x_cg.begin(), x_cg.end(), T{0});
            std::fill(x_gmres.begin(), x_gmres.end(), T{0});
            KrylovResult<T> nan_cg{}, nan_gmres{};
            {
                ZeroMallocGuard guard("sparse_krylov_nan");
                spmv(A, std::span<const T>(b), std::span<T>(y_spmv));
                nan_cg = cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_scratch), tol, 50);
                nan_gmres = gmres_solve(A, std::span<const T>(b), std::span<T>(x_gmres), std::span<T>(gmres_scratch), kRestart, tol, 50);
            }
            TEST_ASSERT(std::isnan(y_spmv[n / 2]));
            TEST_ASSERT(!nan_cg.converged && std::isnan(nan_cg.residual_norm));
            TEST_ASSERT(!nan_gmres.converged && std::isnan(nan_gmres.residual_norm));

            b[n / 2] = std::numeric_limits<T>::infinity();
            KrylovResult<T> inf_cg{}, inf_gmres{};
            {
                ZeroMallocGuard guard("sparse_krylov_inf");
                spmv(A, std::span<const T>(b), std::span<T>(y_spmv));
                inf_cg = cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_scratch), tol, 50);
                inf_gmres = gmres_solve(A, std::span<const T>(b), std::span<T>(x_gmres), std::span<T>(gmres_scratch), kRestart, tol, 50);
            }
            TEST_ASSERT(std::isinf(y_spmv[n / 2]));
            TEST_ASSERT(!inf_cg.converged && std::isinf(inf_cg.residual_norm));
            TEST_ASSERT(!inf_gmres.converged && std::isinf(inf_gmres.residual_norm));
        }
    }
}

} // namespace

int main() {
#if defined(_OPENMP)
    // Warm up OpenMP runtime thread pool before ZeroMallocGuard checks.
    {
        int omp_warm = 0;
        #pragma omp parallel reduction(+:omp_warm)
        {
            omp_warm += 1;
        }
        volatile int omp_sink = omp_warm;
        (void)omp_sink;
    }
#endif

    std::mt19937_64 rng(kMasterSeed);

    test_vector_expressions<float>(rng);
    test_vector_expressions<double>(rng);

    test_reductions_nan_inf_denormal<float>(rng);
    test_reductions_nan_inf_denormal<double>(rng);

    test_tensor_contractions<float>(rng);
    test_tensor_contractions<double>(rng);

    test_batched_soa_for_n<2, float>(rng);
    test_batched_soa_for_n<3, float>(rng);
    test_batched_soa_for_n<4, float>(rng);
    test_batched_soa_for_n<2, double>(rng);
    test_batched_soa_for_n<3, double>(rng);
    test_batched_soa_for_n<4, double>(rng);

    test_sparse_krylov<float>(rng);
    test_sparse_krylov<double>(rng);

    std::cout << "ALL PROPERTY AND RANDOMIZED EDGE-CASE TESTS PASSED!\n";
    return 0;
}
