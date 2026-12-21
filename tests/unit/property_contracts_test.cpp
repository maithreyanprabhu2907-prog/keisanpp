#include "support/contract.hpp"
#include "support/rng.hpp"
#include "support/tolerance.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/keisan.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace {

constexpr std::array<std::size_t, 5> kPrimeOddLengths{0, 1, 7, 17, 65};

template<typename T>
bool approx_or_special_eq(T got, T expected, T rel_tol, T abs_tol) {
    if (std::isnan(expected)) return std::isnan(got);
    if (std::isinf(expected)) return std::isinf(got) && (std::signbit(got) == std::signbit(expected));
    return keisan_test::approx_equal(static_cast<double>(got), static_cast<double>(expected),
                                     static_cast<double>(rel_tol), static_cast<double>(abs_tol));
}

template<typename T>
void run_vector_expressions_property(keisan_test::Rng& rng) {
    using namespace keisan::ops;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};

    for (std::size_t n : kPrimeOddLengths) {
        keisan::aligned_vector<T> a(n), b(n), c(n), out(n), out_stream(n), out_par(n);
        std::vector<T> ref(n);

        for (int trial = 0; trial < 2; ++trial) {
            for (std::size_t i = 0; i < n; ++i) {
                if (trial == 0) {
                    a[i] = static_cast<T>(rng.uniform<double>(-5.0, 5.0));
                    b[i] = static_cast<T>(rng.uniform<double>(-5.0, 5.0));
                    c[i] = static_cast<T>(rng.uniform<double>(-5.0, 5.0));
                } else {
                    a[i] = rng.denormal<T>();
                    b[i] = rng.denormal<T>();
                    c[i] = static_cast<T>(rng.uniform<double>(0.5, 2.0));
                }
            }

            const T alpha = static_cast<T>(rng.uniform<double>(0.25, 3.0));
            for (std::size_t i = 0; i < n; ++i) {
                ref[i] = alpha * a[i] + b[i] - c[i];
            }

            std::span<const T> sa(a.data(), n);
            std::span<const T> sb(b.data(), n);
            std::span<const T> sc(c.data(), n);
            std::span<T> sout(out.data(), n);
            std::span<T> sstream(out_stream.data(), n);
            std::span<T> spar(out_par.data(), n);

            // Warm up OpenMP once outside ZeroMallocGuard.
            keisan::assign_parallel(spar, alpha * sa + sb - sc);
            {
                ZeroMallocGuard guard("prop_vec_expr");
                keisan::assign(sout, alpha * sa + sb - sc);
                keisan::assign_stream(sstream, alpha * sa + sb - sc);
                keisan::assign_parallel(spar, alpha * sa + sb - sc);
            }

            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_TRUE(approx_or_special_eq(out[i], ref[i], rel_tol, abs_tol));
                EXPECT_TRUE(approx_or_special_eq(out_stream[i], ref[i], rel_tol, abs_tol));
                EXPECT_TRUE(approx_or_special_eq(out_par[i], ref[i], rel_tol, abs_tol));
            }
        }

        // StridedSpan with odd stride = 3.
        constexpr std::size_t kStride = 3;
        std::vector<T> in_buf(n * kStride + 2, T{0});
        std::vector<T> out_buf(n * kStride + 2, T{0});
        for (std::size_t i = 0; i < n; ++i) {
            in_buf[i * kStride] = static_cast<T>(rng.uniform<double>(-3.0, 3.0));
            ref[i] = T{2} * in_buf[i * kStride] + T{1};
        }
        {
            ZeroMallocGuard guard("prop_vec_expr_strided");
            keisan::StridedSpan<const T> sin(in_buf.data(), n, kStride);
            keisan::StridedSpan<T> sout(out_buf.data(), n, kStride);
            keisan::assign(sout, T{2} * sin + T{1});
        }
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_TRUE(approx_or_special_eq(out_buf[i * kStride], ref[i], rel_tol, abs_tol));
        }
    }
}

template<typename T>
void run_reductions_property(keisan_test::Rng& rng) {
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};
    const T qnan = std::numeric_limits<T>::quiet_NaN();
    const T pinf = std::numeric_limits<T>::infinity();
    const T ninf = -std::numeric_limits<T>::infinity();

    // Zero-length span behavior.
    const std::span<const T> empty;
    EXPECT_EQ(keisan::sum(empty), T{0});
    EXPECT_EQ(keisan::dot(empty, empty), T{0});
    EXPECT_EQ(keisan::norm_l2(empty), T{0});
    EXPECT_EQ(keisan::norm_l1(empty), T{0});
    EXPECT_EQ(keisan::norm_inf(empty), T{0});

    for (std::size_t n : std::array<std::size_t, 3>{1, 17, 65}) {
        std::vector<T> a(n), b(n);
        T ref_sum{0};
        T ref_dot{0};
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = rng.denormal<T>();
            b[i] = static_cast<T>(rng.uniform<double>(0.5, 2.0));
            ref_sum += a[i];
            ref_dot += a[i] * b[i];
        }
        EXPECT_TRUE(approx_or_special_eq(keisan::sum(std::span<const T>(a)), ref_sum, rel_tol, abs_tol));
        EXPECT_TRUE(approx_or_special_eq(keisan::dot(std::span<const T>(a), std::span<const T>(b)), ref_dot, rel_tol, abs_tol));
        EXPECT_TRUE(std::isfinite(keisan::norm_l2(std::span<const T>(a))));

        // NaN propagation.
        a[n / 2] = qnan;
        EXPECT_TRUE(std::isnan(keisan::sum(std::span<const T>(a))));
        EXPECT_TRUE(std::isnan(keisan::dot(std::span<const T>(a), std::span<const T>(b))));
        EXPECT_TRUE(std::isnan(keisan::norm_l2(std::span<const T>(a))));
        EXPECT_TRUE(std::isnan(keisan::norm_inf(std::span<const T>(a))));
        EXPECT_TRUE(std::isnan(keisan::reduce_min(std::span<const T>(a))));
        EXPECT_TRUE(std::isnan(keisan::reduce_max(std::span<const T>(a))));

        // +Inf and -Inf propagation.
        std::fill(a.begin(), a.end(), T{1});
        a[0] = pinf;
        EXPECT_EQ(keisan::reduce_max(std::span<const T>(a)), pinf);
        EXPECT_EQ(keisan::norm_inf(std::span<const T>(a)), pinf);
        a[0] = ninf;
        EXPECT_EQ(keisan::reduce_min(std::span<const T>(a)), ninf);
        EXPECT_EQ(keisan::norm_inf(std::span<const T>(a)), pinf);
    }
}

template<typename T, keisan::Axis AxisDir>
void check_axis_shape(keisan_test::Rng& rng, std::size_t nx, std::size_t ny, std::size_t nz, T rel_tol, T abs_tol) {
    const std::size_t total = nx * ny * nz;
    const std::size_t dim = (AxisDir == keisan::Axis::X) ? nx : ((AxisDir == keisan::Axis::Y) ? ny : nz);
    std::vector<T> op(dim * dim), in_t(total), out_t(total, T{0}), ref_t(total, T{0});
    for (T& v : op) v = static_cast<T>(rng.uniform<double>(-2.0, 2.0));
    for (T& v : in_t) v = static_cast<T>(rng.uniform<double>(-3.0, 3.0));

    keisan::contract_axis<AxisDir>(op.data(), in_t.data(), out_t.data(), nx, ny, nz);
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                T acc{0};
                for (std::size_t k = 0; k < dim; ++k) {
                    const std::size_t ix = (AxisDir == keisan::Axis::X) ? k : x;
                    const std::size_t iy = (AxisDir == keisan::Axis::Y) ? k : y;
                    const std::size_t iz = (AxisDir == keisan::Axis::Z) ? k : z;
                    const std::size_t row = (AxisDir == keisan::Axis::X) ? x : ((AxisDir == keisan::Axis::Y) ? y : z);
                    acc += op[row * dim + k] * in_t[(iz * ny + iy) * nx + ix];
                }
                ref_t[(z * ny + y) * nx + x] = acc;
            }
        }
    }
    for (std::size_t i = 0; i < total; ++i) {
        EXPECT_TRUE(approx_or_special_eq(out_t[i], ref_t[i], rel_tol, abs_tol));
    }

    // Aliased in-place matches out-of-place.
    std::vector<T> aliased = in_t;
    keisan::contract_axis<AxisDir>(op.data(), aliased.data(), aliased.data(), nx, ny, nz);
    for (std::size_t i = 0; i < total; ++i) {
        EXPECT_TRUE(approx_or_special_eq(aliased[i], ref_t[i], rel_tol, abs_tol));
    }

    // NaN slice injection propagates cleanly.
    if (total > 0) {
        in_t[0] = std::numeric_limits<T>::quiet_NaN();
        keisan::contract_axis<AxisDir>(op.data(), in_t.data(), out_t.data(), nx, ny, nz);
        EXPECT_TRUE(std::isnan(out_t[0]));
    }
}

template<typename T, std::size_t N>
void run_batched_soa_property(keisan_test::Rng& rng) {
    constexpr T tol = std::is_same_v<T, float> ? T{1e-3f} : T{1e-10};
    for (std::size_t B : std::array<std::size_t, 5>{0, 1, 3, 7, 13}) {
        std::vector<keisan::aligned_vector<T>> mat(N * N, keisan::aligned_vector<T>(B));
        std::vector<keisan::aligned_vector<T>> rhs(N, keisan::aligned_vector<T>(B));
        std::vector<keisan::aligned_vector<T>> sol(N, keisan::aligned_vector<T>(B, T{0}));
        std::vector<keisan::aligned_vector<T>> lu(N * N, keisan::aligned_vector<T>(B));
        std::vector<keisan::aligned_vector<std::size_t>> piv(N, keisan::aligned_vector<std::size_t>(B, 0));

        std::array<const T*, N * N> m_ptrs{}, lu_c{};
        std::array<T*, N * N> lu_ptrs{};
        std::array<const T*, N> r_ptrs{};
        std::array<T*, N> s_ptrs{};
        std::array<std::size_t*, N> p_ptrs{};
        std::array<const std::size_t*, N> p_c{};

        for (std::size_t k = 0; k < N * N; ++k) {
            m_ptrs[k] = mat[k].data();
            lu_ptrs[k] = lu[k].data();
            lu_c[k] = lu[k].data();
        }
        for (std::size_t r = 0; r < N; ++r) {
            r_ptrs[r] = rhs[r].data();
            s_ptrs[r] = sol[r].data();
            p_ptrs[r] = piv[r].data();
            p_c[r] = piv[r].data();
        }

        for (std::size_t e = 0; e < B; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                T row_sum{0};
                for (std::size_t c = 0; c < N; ++c) {
                    if (r != c) {
                        const T v = static_cast<T>(rng.uniform<double>(-1.0, 1.0));
                        mat[r * N + c][e] = v;
                        row_sum += std::abs(v);
                    }
                }
                mat[r * N + r][e] = row_sum + T{2};
                rhs[r][e] = static_cast<T>(rng.uniform<double>(-5.0, 5.0));
            }
        }

        const auto res = keisan::try_solve_batched_soa<N, T>(m_ptrs.data(), r_ptrs.data(), s_ptrs.data(), B);
        const auto lu_res = keisan::try_lu_factor_batched_soa<N, T, std::size_t>(m_ptrs.data(), lu_ptrs.data(), p_ptrs.data(), B);
        ASSERT_TRUE(res.ok);
        ASSERT_TRUE(lu_res.ok);
        keisan::lu_solve_batched_soa<N, T, std::size_t>(lu_c.data(), p_c.data(), r_ptrs.data(), s_ptrs.data(), B);

        for (std::size_t e = 0; e < B; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                T ax{0};
                for (std::size_t c = 0; c < N; ++c) ax += mat[r * N + c][e] * sol[c][e];
                EXPECT_NEAR(static_cast<double>(ax), static_cast<double>(rhs[r][e]), static_cast<double>(tol));
            }
        }

        if (B >= 1) {
            const std::size_t bad_e = B / 2;
            mat[0][bad_e] = std::numeric_limits<T>::quiet_NaN();
            for (std::size_t r = 0; r < N; ++r) std::fill(sol[r].begin(), sol[r].end(), T{0});
            const auto bad_res = keisan::try_solve_batched_soa<N, T>(m_ptrs.data(), r_ptrs.data(), s_ptrs.data(), B);
            bool bad_has_nan = false;
            for (std::size_t r = 0; r < N; ++r) {
                if (std::isnan(sol[r][bad_e])) bad_has_nan = true;
            }
            EXPECT_TRUE(!bad_res.ok || bad_has_nan);
        }
    }
}

template<typename T>
void run_sparse_krylov_property(keisan_test::Rng& rng) {
    constexpr T tol = std::is_same_v<T, float> ? T{1e-3f} : T{1e-8};
    for (std::size_t n : std::array<std::size_t, 5>{0, 1, 3, 7, 13}) {
        std::vector<std::size_t> rp(n + 1, 0), ci;
        std::vector<T> vals;
        for (std::size_t r = 0; r < n; ++r) {
            if (r > 0) {
                ci.push_back(r - 1);
                vals.push_back(T{-1});
            }
            ci.push_back(r);
            vals.push_back(T{4});
            if (r + 1 < n) {
                ci.push_back(r + 1);
                vals.push_back(T{-1});
            }
            rp[r + 1] = ci.size();
        }
        const keisan::CsrMatrixView<const T, const std::size_t> A(n, n, rp.data(), ci.data(), vals.data());
        std::vector<T> b(n), x_cg(n, T{0}), x_gm(n, T{0}), y_spmv(n, T{0});
        for (T& v : b) v = static_cast<T>(rng.uniform<double>(-3.0, 3.0));
        std::vector<T> cg_sc(keisan::cg_scratch_size(n), T{0});
        std::vector<T> gm_sc(keisan::gmres_scratch_size(n, 8), T{0});

        const auto cg_res = keisan::cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_sc), tol, 64);
        const auto gm_res = keisan::gmres_solve(A, std::span<const T>(b), std::span<T>(x_gm), std::span<T>(gm_sc), 8, tol, 64);
        EXPECT_TRUE(cg_res.converged);
        EXPECT_TRUE(gm_res.converged);

        if (n > 0) {
            b[n / 2] = std::numeric_limits<T>::quiet_NaN();
            keisan::spmv(A, std::span<const T>(b), std::span<T>(y_spmv));
            EXPECT_TRUE(std::isnan(y_spmv[n / 2]));
            EXPECT_FALSE(keisan::cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_sc), tol, 20).converged);
            EXPECT_FALSE(keisan::gmres_solve(A, std::span<const T>(b), std::span<T>(x_gm), std::span<T>(gm_sc), 8, tol, 20).converged);

            b[n / 2] = std::numeric_limits<T>::infinity();
            keisan::spmv(A, std::span<const T>(b), std::span<T>(y_spmv));
            EXPECT_TRUE(std::isinf(y_spmv[n / 2]));
            EXPECT_FALSE(keisan::cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_sc), tol, 20).converged);
            EXPECT_FALSE(keisan::gmres_solve(A, std::span<const T>(b), std::span<T>(x_gm), std::span<T>(gm_sc), 8, tol, 20).converged);
        }
    }
}

template<typename T>
void run_inplace_equivalence_property(keisan_test::Rng& rng) {
    using namespace keisan::ops;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};

    for (std::size_t n : kPrimeOddLengths) {
        std::vector<T> a(n), b(n);
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = static_cast<T>(rng.uniform<double>(-5.0, 5.0));
            b[i] = static_cast<T>(rng.uniform<double>(-5.0, 5.0));
        }
        const T alpha = static_cast<T>(rng.uniform<double>(0.5, 2.5));

        std::vector<T> o1(n), o2(n), o3(n);
        std::vector<T> i1 = a, i2 = a, i3 = a;
        std::span<const T> sa(a), sb(b);
        keisan::assign(std::span<T>(o1), alpha * sa + sb);
        keisan::assign_parallel(std::span<T>(o2), alpha * sa + sb);
        keisan::assign_stream(std::span<T>(o3), alpha * sa + sb);

        keisan::assign(std::span<T>(i1), alpha * std::span<T>(i1) + sb);
        keisan::assign_parallel(std::span<T>(i2), alpha * std::span<T>(i2) + sb);
        keisan::assign_stream(std::span<T>(i3), alpha * std::span<T>(i3) + sb);

        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_TRUE(approx_or_special_eq(i1[i], o1[i], rel_tol, abs_tol));
            EXPECT_TRUE(approx_or_special_eq(i2[i], o2[i], rel_tol, abs_tol));
            EXPECT_TRUE(approx_or_special_eq(i3[i], o3[i], rel_tol, abs_tol));
        }

        // Strided in-place vs out-of-place for strides 2, 3, 5.
        for (std::size_t stride : std::array<std::size_t, 3>{2, 3, 5}) {
            std::vector<T> buf_in(n * stride, T{0});
            std::vector<T> buf_out(n * stride, T{0});
            std::vector<T> buf_ip(n * stride, T{0});
            for (std::size_t i = 0; i < n; ++i) {
                buf_in[i * stride] = a[i];
                buf_ip[i * stride] = a[i];
            }
            keisan::StridedSpan<const T> s_in(buf_in.data(), n, stride);
            keisan::StridedSpan<T> s_out(buf_out.data(), n, stride);
            keisan::StridedSpan<T> s_ip(buf_ip.data(), n, stride);
            keisan::assign(s_out, alpha * s_in + sb);
            keisan::assign(s_ip, alpha * s_ip + sb);
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_TRUE(approx_or_special_eq(buf_ip[i * stride], buf_out[i * stride], rel_tol, abs_tol));
            }
        }
    }
}

} // namespace

TEST(PropertyContracts, VectorExpressionsDenormalAndOddLengths) {
    KEISAN_CONTRACT("core.expression.arithmetic.reference", "core.expression.fused.reference", "math.elementwise.reference");
    keisan_test::Rng rng(20261220ULL);
    run_vector_expressions_property<float>(rng);
    run_vector_expressions_property<double>(rng);
}

TEST(PropertyContracts, ReductionsNanInfDenormal) {
    KEISAN_CONTRACT("reduce.sum.policies", "reduce.dot.policies", "reduce.norm.edge_scales", "reduce.nan_inf.contract");
    keisan_test::Rng rng(20261221ULL);
    run_reductions_property<float>(rng);
    run_reductions_property<double>(rng);
}

TEST(PropertyContracts, TensorContractionsOddAndZeroShapes) {
    KEISAN_CONTRACT("tensor.contract_axis.dense_reference", "tensor.contract_axis.aliasing", "tensor.contract_axis_batched.reference");
    keisan_test::Rng rng(20261222ULL);
    constexpr std::array<std::array<std::size_t, 3>, 4> shapes{{
        {{0, 5, 7}}, {{1, 13, 1}}, {{3, 5, 7}}, {{7, 3, 11}}
    }};
    for (const auto& s : shapes) {
        check_axis_shape<float, keisan::Axis::X>(rng, s[0], s[1], s[2], 1e-4f, 1e-6f);
        check_axis_shape<float, keisan::Axis::Y>(rng, s[0], s[1], s[2], 1e-4f, 1e-6f);
        check_axis_shape<float, keisan::Axis::Z>(rng, s[0], s[1], s[2], 1e-4f, 1e-6f);
        check_axis_shape<double, keisan::Axis::X>(rng, s[0], s[1], s[2], 1e-11, 1e-14);
        check_axis_shape<double, keisan::Axis::Y>(rng, s[0], s[1], s[2], 1e-11, 1e-14);
        check_axis_shape<double, keisan::Axis::Z>(rng, s[0], s[1], s[2], 1e-11, 1e-14);
    }
}

TEST(PropertyContracts, BatchedSoaOddBatchesAndNanLane) {
    KEISAN_CONTRACT("tensor.batched_soa.solve_accuracy", "tensor.batched_soa.lu_accuracy", "tensor.batched_soa.singularity");
    keisan_test::Rng rng(20261223ULL);
    run_batched_soa_property<float, 2>(rng);
    run_batched_soa_property<double, 2>(rng);
    run_batched_soa_property<float, 3>(rng);
    run_batched_soa_property<double, 3>(rng);
    run_batched_soa_property<double, 4>(rng);
}

TEST(PropertyContracts, SparseKrylovOddSizesAndNonFinite) {
    KEISAN_CONTRACT("sparse.solver.cg_accuracy", "sparse.solver.gmres_accuracy", "sparse.solver.bicgstab_accuracy", "sparse.preconditioner.contracts");
    keisan_test::Rng rng(20261224ULL);
    run_sparse_krylov_property<float>(rng);
    run_sparse_krylov_property<double>(rng);
}

TEST(PropertyContracts, InplaceVsOutOfPlaceEquivalence) {
    KEISAN_CONTRACT("core.expression.aliasing", "tensor.matvec.aliasing", "tensor.contract_axis.aliasing", "tensor.transpose.aliasing");
    keisan_test::Rng rng(20261225ULL);
    run_inplace_equivalence_property<float>(rng);
    run_inplace_equivalence_property<double>(rng);
}
