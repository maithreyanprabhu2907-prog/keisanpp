#include "support/contract.hpp"
#include "support/rng.hpp"
#include "support/tolerance.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/keisan.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using keisan::Axis;
using keisan::ReductionPolicy;
using namespace keisan::ops;

void expect_near_vector(
    const std::vector<double>& actual,
    const std::vector<double>& expected,
    double tol,
    const char* label
) {
    ASSERT_EQ(actual.size(), expected.size()) << label;
    const auto stats = keisan_test::compare_vectors(
        actual, expected, keisan_test::Tolerance{tol, tol}
    );
    EXPECT_TRUE(stats.ok())
        << label << " mismatches=" << stats.mismatches
        << " first=" << stats.first_mismatch
        << " max_abs=" << stats.max_abs
        << " max_rel=" << stats.max_rel;
}

void expect_near_complex_vector(
    const std::vector<std::complex<double>>& actual,
    const std::vector<std::complex<double>>& expected,
    double tol,
    const char* label
) {
    ASSERT_EQ(actual.size(), expected.size()) << label;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        ASSERT_TRUE(keisan_test::approx_equal(
            actual[i].real(), expected[i].real(), tol, tol
        )) << label << " real index=" << i;
        ASSERT_TRUE(keisan_test::approx_equal(
            actual[i].imag(), expected[i].imag(), tol, tol
        )) << label << " imag index=" << i;
    }
}

void dense_matvec(
    const std::vector<double>& matrix,
    std::size_t rows,
    std::size_t cols,
    const std::vector<double>& input,
    std::vector<double>& output,
    bool transposed = false
) {
    if (!transposed) {
        output.assign(rows, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            long double acc = 0.0L;
            for (std::size_t c = 0; c < cols; ++c) {
                acc += static_cast<long double>(matrix[r * cols + c]) *
                       static_cast<long double>(input[c]);
            }
            output[r] = static_cast<double>(acc);
        }
    } else {
        output.assign(cols, 0.0);
        for (std::size_t c = 0; c < cols; ++c) {
            long double acc = 0.0L;
            for (std::size_t r = 0; r < rows; ++r) {
                acc += static_cast<long double>(matrix[r * cols + c]) *
                       static_cast<long double>(input[r]);
            }
            output[c] = static_cast<double>(acc);
        }
    }
}

void ref_contract_axis(
    const std::vector<double>& op,
    std::size_t out_dim,
    std::size_t in_dim,
    const std::vector<double>& in,
    std::size_t nx,
    std::size_t ny,
    std::size_t nz,
    Axis axis,
    std::vector<double>& out
) {
    const std::size_t ox = (axis == Axis::X) ? out_dim : nx;
    const std::size_t oy = (axis == Axis::Y) ? out_dim : ny;
    const std::size_t oz = (axis == Axis::Z) ? out_dim : nz;
    out.assign(ox * oy * oz, 0.0);
    for (std::size_t z = 0; z < oz; ++z) {
        for (std::size_t y = 0; y < oy; ++y) {
            for (std::size_t x = 0; x < ox; ++x) {
                long double acc = 0.0L;
                for (std::size_t k = 0; k < in_dim; ++k) {
                    const std::size_t ix = (axis == Axis::X) ? k : x;
                    const std::size_t iy = (axis == Axis::Y) ? k : y;
                    const std::size_t iz = (axis == Axis::Z) ? k : z;
                    const std::size_t row =
                        (axis == Axis::X) ? x : ((axis == Axis::Y) ? y : z);
                    acc += static_cast<long double>(op[row * in_dim + k]) *
                           static_cast<long double>(
                               in[(iz * ny + iy) * nx + ix]
                           );
                }
                out[(z * oy + y) * ox + x] = static_cast<double>(acc);
            }
        }
    }
}

std::vector<double> make_dense_spd(std::size_t n) {
    std::vector<double> dense(n * n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        dense[r * n + r] = 4.0;
        if (r > 0) dense[r * n + (r - 1)] = -1.0;
        if (r + 1 < n) dense[r * n + (r + 1)] = -1.0;
    }
    return dense;
}

std::vector<double> make_dense_nonsym(std::size_t n) {
    std::vector<double> dense(n * n, 0.0);
    for (std::size_t r = 0; r < n; ++r) {
        dense[r * n + r] = 4.0;
        if (r > 0) dense[r * n + (r - 1)] = -0.5;
        if (r + 1 < n) dense[r * n + (r + 1)] = -1.5;
    }
    return dense;
}

double dense_residual_inf(
    const std::vector<double>& matrix,
    std::size_t n,
    const std::vector<double>& x,
    const std::vector<double>& b
) {
    long double max_error = 0.0L;
    for (std::size_t r = 0; r < n; ++r) {
        long double ax = 0.0L;
        for (std::size_t c = 0; c < n; ++c) {
            ax += static_cast<long double>(matrix[r * n + c]) *
                  static_cast<long double>(x[c]);
        }
        const long double error = std::fabs(ax - static_cast<long double>(b[r]));
        if (error > max_error) max_error = error;
    }
    return static_cast<double>(max_error);
}

template<std::size_t N>
void run_batched_lu_case(std::size_t batch, double tol) {
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 5000 + N * 31 + batch);
    std::array<std::vector<double>, N * N> mats;
    std::array<std::vector<double>, N> rhs;
    for (std::size_t k = 0; k < N * N; ++k) mats[k].assign(batch, 0.0);
    for (std::size_t i = 0; i < N; ++i) rhs[i].assign(batch, 0.0);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t r = 0; r < N; ++r) {
            double off_sum = 0.0;
            for (std::size_t c = 0; c < N; ++c) {
                if (r == c) continue;
                const double value = rng.uniform<double>(-0.25, 0.25);
                mats[r * N + c][b] = value;
                off_sum += std::abs(value);
            }
            mats[r * N + r][b] = off_sum + 2.0 + 0.1 * static_cast<double>(b % 5);
            rhs[r][b] = rng.uniform<double>(-1.0, 1.0);
        }
    }

    std::vector<double> m_buf(N * N * batch, 0.0);
    std::vector<double> r_buf(N * batch, 0.0);
    std::vector<double> s_buf(N * batch, 0.0);
    std::vector<double> lu_buf(N * N * batch, 0.0);
    constexpr std::size_t kPivotComponents = (N > 1 ? N - 1 : 0);
    std::vector<std::uint8_t> piv_buf(kPivotComponents * batch, 0);

    for (std::size_t k = 0; k < N * N; ++k) {
        for (std::size_t b = 0; b < batch; ++b) {
            m_buf[k * batch + b] = mats[k][b];
        }
    }
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t b = 0; b < batch; ++b) {
            r_buf[i * batch + b] = rhs[i][b];
        }
    }

    keisan::SoaBatchView<const double, N * N> m_view(m_buf.data(), batch);
    keisan::SoaBatchView<const double, N> r_view(r_buf.data(), batch);
    keisan::SoaBatchView<double, N> s_view(s_buf.data(), batch);
    keisan::SoaBatchView<double, N * N> lu_view(lu_buf.data(), batch);
    keisan::SoaBatchView<std::uint8_t, kPivotComponents> piv_view(
        piv_buf.data(), batch
    );
    keisan::SoaBatchView<const double, N * N> lu_const(lu_buf.data(), batch);
    keisan::SoaBatchView<const std::uint8_t, kPivotComponents> piv_const(
        piv_buf.data(), batch
    );

    // Warm up the runtime and OpenMP dispatch before measuring allocations.
    (void)keisan::try_lu_factor_batched_soa<N, double>(
        m_view, lu_view, piv_view
    );
    keisan::lu_solve_batched_soa<N, double>(
        lu_const, piv_const, r_view, s_view
    );
    (void)keisan::try_solve_batched_soa<N, double>(m_view, r_view, s_view);

    std::fill(s_buf.begin(), s_buf.end(), 0.0);
    keisan::BatchSolveResult lu_res{};
    {
        ZeroMallocGuard guard("e2e_batched_lu_solve");
        lu_res = keisan::try_lu_factor_batched_soa<N, double>(
            m_view, lu_view, piv_view
        );
        if (lu_res.ok) {
            keisan::lu_solve_batched_soa<N, double>(
                lu_const, piv_const, r_view, s_view
            );
        }
    }
    ASSERT_TRUE(lu_res.ok);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t r = 0; r < N; ++r) {
            long double ax = 0.0L;
            for (std::size_t c = 0; c < N; ++c) {
                ax += static_cast<long double>(mats[r * N + c][b]) *
                      static_cast<long double>(s_buf[c * batch + b]);
            }
            EXPECT_TRUE(keisan_test::approx_equal(
                static_cast<double>(ax), rhs[r][b], tol, tol
            )) << "LU b=" << b << " r=" << r;
        }
    }

    std::fill(s_buf.begin(), s_buf.end(), 0.0);
    keisan::BatchSolveResult solve_res{};
    {
        ZeroMallocGuard guard("e2e_batched_direct_solve");
        solve_res = keisan::try_solve_batched_soa<N, double>(
            m_view, r_view, s_view
        );
    }
    ASSERT_TRUE(solve_res.ok);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t r = 0; r < N; ++r) {
            long double ax = 0.0L;
            for (std::size_t c = 0; c < N; ++c) {
                ax += static_cast<long double>(mats[r * N + c][b]) *
                      static_cast<long double>(s_buf[c * batch + b]);
            }
            EXPECT_TRUE(keisan_test::approx_equal(
                static_cast<double>(ax), rhs[r][b], tol, tol
            )) << "direct b=" << b << " r=" << r;
        }
    }
}

} // namespace

TEST(E2E, VectorExpressionAndReductionWorkflow) {
    KEISAN_CONTRACT(
        "core.expression.arithmetic.reference",
        "core.expression.fused.reference",
        "core.ops.compound_assignment",
        "core.assign_parallel.reference",
        "core.assign_stream.reference",
        "reduce.sum.policies",
        "reduce.dot.policies",
        "reduce.norm.policies",
        "reduce.norm_inf.policies",
        "reduce.norm_l1.policies",
        "reduce.minmax.policies"
    );

    constexpr std::size_t kN = 259;
    std::vector<double> a(kN), b(kN), c(kN), out(kN, -99.0);
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 7001);
    for (std::size_t i = 0; i < kN; ++i) {
        a[i] = rng.uniform<double>(0.5, 2.0);
        b[i] = rng.uniform<double>(-1.25, 1.25);
        c[i] = rng.uniform<double>(-0.5, 0.5);
    }
    const std::span<const double> av(a);
    const std::span<const double> bv(b);
    const std::span<const double> cv(c);

    std::vector<double> expected(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        expected[i] = 1.5 * a[i] + b[i] * c[i] - 0.25;
    }
    {
        ZeroMallocGuard guard("e2e_vector_expression_assign");
        keisan::assign_into(out.data(), kN, 1.5 * av + bv * cv - 0.25);
    }
    expect_near_vector(out, expected, 1e-12, "expression assign");

    std::vector<double> streamed;
    streamed.reserve(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        expected[i] = 2.0 * a[i] - 0.5 * b[i] + c[i];
    }
    {
        ZeroMallocGuard guard("e2e_vector_expression_stream");
        keisan::assign_stream(streamed, 2.0 * av - 0.5 * bv + cv);
    }
    expect_near_vector(streamed, expected, 1e-12, "expression stream");

    std::vector<double> parallel_out(kN, -33.0);
    for (std::size_t i = 0; i < kN; ++i) {
        expected[i] = 0.5 * a[i] - c[i];
    }
    {
        ZeroMallocGuard guard("e2e_vector_expression_parallel");
        keisan::assign_parallel(parallel_out, 0.5 * av - cv);
    }
    expect_near_vector(parallel_out, expected, 1e-12, "expression parallel");

    {
        ZeroMallocGuard guard("e2e_vector_compound");
        out += 2.0 * bv;
    }
    for (std::size_t i = 0; i < kN; ++i) {
        expected[i] = 1.5 * a[i] + b[i] * c[i] - 0.25 + 2.0 * b[i];
    }
    expect_near_vector(out, expected, 1e-12, "compound add");

    for (std::size_t i = 0; i < kN; ++i) {
        expected[i] = std::abs(b[i]) + c[i];
    }
    {
        ZeroMallocGuard guard("e2e_vector_assign_abs");
        keisan::assign(out, keisan::abs(bv) + cv);
    }
    expect_near_vector(out, expected, 1e-12, "abs expression assign");

    long double ref_sum = 0.0L;
    long double ref_dot = 0.0L;
    long double ref_norm_sq = 0.0L;
    long double ref_l1 = 0.0L;
    long double ref_min = static_cast<long double>(a[0]);
    long double ref_max = static_cast<long double>(a[0]);
    for (std::size_t i = 0; i < kN; ++i) {
        const long double ai = static_cast<long double>(a[i]);
        const long double bi = static_cast<long double>(b[i]);
        ref_sum += 2.0L * ai + bi;
        ref_dot += ai * bi;
        ref_norm_sq += ai * ai;
        ref_l1 += std::fabs(ai);
        if (ai < ref_min) ref_min = ai;
        if (ai > ref_max) ref_max = ai;
    }
    const long double ref_norm = std::sqrt(ref_norm_sq);
    double ref_max_abs = 0.0;
    for (double value : a) {
        ref_max_abs = std::max(ref_max_abs, std::abs(value));
    }

    for (const ReductionPolicy policy : {
             ReductionPolicy::FAST,
             ReductionPolicy::REPRODUCIBLE,
             ReductionPolicy::COMPENSATED
         }) {
        EXPECT_TRUE(keisan_test::approx_equal(
            keisan::sum(2.0 * av + bv, policy),
            static_cast<double>(ref_sum), 1e-12, 1e-12
        ));
        EXPECT_TRUE(keisan_test::approx_equal(
            keisan::dot(av, bv, policy),
            static_cast<double>(ref_dot), 1e-12, 1e-12
        ));
        EXPECT_TRUE(keisan_test::approx_equal(
            keisan::norm_l2(av, policy),
            static_cast<double>(ref_norm), 1e-12, 1e-12
        ));
        EXPECT_TRUE(keisan_test::approx_equal(
            keisan::norm_l1(av, policy),
            static_cast<double>(ref_l1), 1e-12, 1e-12
        ));
    }
    EXPECT_TRUE(keisan_test::approx_equal(
        keisan::norm_inf(av), ref_max_abs, 1e-12, 1e-12
    ));
    EXPECT_TRUE(keisan_test::approx_equal(
        keisan::reduce_min(av), static_cast<double>(ref_min), 0.0, 1e-12
    ));
    EXPECT_TRUE(keisan_test::approx_equal(
        keisan::reduce_max(av), static_cast<double>(ref_max), 0.0, 1e-12
    ));
}

TEST(E2E, ComplexVectorWorkflow) {
    KEISAN_CONTRACT("core.complex.arithmetic", "reduce.complex.reference");

    using Complex = std::complex<double>;
    constexpr std::size_t kN = 129;
    std::vector<Complex> a(kN), b(kN), out(kN), expected(kN);
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 7101);
    for (std::size_t i = 0; i < kN; ++i) {
        a[i] = Complex(
            rng.uniform<double>(-1.5, 1.5),
            rng.uniform<double>(-1.5, 1.5)
        );
        b[i] = Complex(
            rng.uniform<double>(0.5, 2.0),
            rng.uniform<double>(-1.0, 1.0)
        );
    }
    const std::span<const Complex> av(a);
    const std::span<const Complex> bv(b);

    for (std::size_t i = 0; i < kN; ++i) {
        expected[i] = (a[i] + b[i]) * a[i] / b[i];
    }
    {
        ZeroMallocGuard guard("e2e_complex_arithmetic");
        out <<= (av + bv) * av / bv;
    }
    expect_near_complex_vector(out, expected, 1e-12, "complex arithmetic");

    for (std::size_t i = 0; i < kN; ++i) {
        expected[i] = std::conj(a[i]) * b[i] + 0.5 * a[i];
    }
    {
        ZeroMallocGuard guard("e2e_complex_conj_expression");
        out <<= keisan::conj(av) * bv + 0.5 * av;
    }
    expect_near_complex_vector(out, expected, 1e-12, "complex conj expression");

    std::complex<long double> ref_dot{0.0L, 0.0L};
    long double ref_norm_sq = 0.0L;
    for (std::size_t i = 0; i < kN; ++i) {
        const std::complex<long double> ai(
            static_cast<long double>(a[i].real()),
            static_cast<long double>(a[i].imag())
        );
        const std::complex<long double> bi(
            static_cast<long double>(b[i].real()),
            static_cast<long double>(b[i].imag())
        );
        ref_dot += std::conj(ai) * bi;
        ref_norm_sq += std::norm(ai);
    }
    const long double ref_norm = std::sqrt(ref_norm_sq);
    for (const ReductionPolicy policy : {
             ReductionPolicy::FAST,
             ReductionPolicy::REPRODUCIBLE,
             ReductionPolicy::COMPENSATED
         }) {
        const auto d = keisan::dot_conj(av, bv, policy);
        EXPECT_TRUE(keisan_test::approx_equal(
            d.real(), static_cast<double>(ref_dot.real()), 1e-11, 1e-11
        ));
        EXPECT_TRUE(keisan_test::approx_equal(
            d.imag(), static_cast<double>(ref_dot.imag()), 1e-11, 1e-11
        ));
        EXPECT_TRUE(keisan_test::approx_equal(
            keisan::norm_l2(av, policy),
            static_cast<double>(ref_norm), 1e-12, 1e-12
        ));
    }
}

TEST(E2E, StridedViewAndAliasingWorkflow) {
    KEISAN_CONTRACT(
        "kmem.strided_span.contract",
        "core.expression.aliasing",
        "views.matrix.contract",
        "tensor.matvec.reference",
        "tensor.matvec.dense_reference",
        "tensor.matvec.aliasing"
    );

    constexpr std::size_t kRows = 5;
    constexpr std::size_t kCols = 7;
    constexpr std::size_t kRowStride = 9;
    std::vector<double> storage(kRows * kRowStride, -7.0);
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 7201);
    for (std::size_t r = 0; r < kRows; ++r) {
        for (std::size_t c = 0; c < kCols; ++c) {
            storage[r * kRowStride + c] = rng.uniform<double>(-1.0, 1.0);
        }
    }
    keisan::MatrixView<double> matrix(storage.data(), kRows, kCols, kRowStride);
    std::vector<double> x(kCols), y(kRows, -5.0), yt(kCols, -5.0);
    for (double& value : x) value = rng.uniform<double>(-1.0, 1.0);

    std::vector<double> y_ref, yt_ref;
    {
        std::vector<double> dense(kRows * kCols);
        for (std::size_t r = 0; r < kRows; ++r) {
            for (std::size_t c = 0; c < kCols; ++c) {
                dense[r * kCols + c] = storage[r * kRowStride + c];
            }
        }
        dense_matvec(dense, kRows, kCols, x, y_ref, false);
        dense_matvec(dense, kRows, kCols, y_ref, yt_ref, true);
    }
    {
        ZeroMallocGuard guard("e2e_strided_matvec");
        keisan::matvec(
            matrix, std::span<const double>(x), std::span<double>(y)
        );
        keisan::matvec_transposed(
            matrix, std::span<const double>(y_ref), std::span<double>(yt)
        );
    }
    expect_near_vector(y, y_ref, 1e-12, "strided matvec");
    expect_near_vector(yt, yt_ref, 1e-12, "strided matvec transposed");

    const auto sub = matrix.subview(1, 2, 3, 4);
    EXPECT_EQ(sub.rows(), 3u);
    EXPECT_EQ(sub.cols(), 4u);
    EXPECT_FALSE(sub.is_contiguous());
    std::vector<double> sub_x(4), sub_y(3, -4.0);
    for (double& value : sub_x) value = rng.uniform<double>(-1.0, 1.0);
    std::vector<double> sub_dense(3 * 4);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            sub_dense[r * 4 + c] = sub(r, c);
        }
    }
    std::vector<double> sub_ref;
    dense_matvec(sub_dense, 3, 4, sub_x, sub_ref, false);
    keisan::WorkspaceArena arena(4096);
    {
        ZeroMallocGuard guard("e2e_subview_matvec_arena");
        keisan::matvec(
            sub, std::span<const double>(sub_x), std::span<double>(sub_y), arena
        );
    }
    expect_near_vector(sub_y, sub_ref, 1e-12, "subview matvec arena");

    std::vector<double> strided_buf(24);
    for (std::size_t i = 0; i < strided_buf.size(); ++i) {
        strided_buf[i] = static_cast<double>(i + 1) * 0.25;
    }
    const std::vector<double> strided_original = strided_buf;
    keisan::StridedSpan<double> dst(strided_buf.data(), 8, 2);
    const std::span<const double> src(strided_buf.data() + 1, 8);
    {
        ZeroMallocGuard guard("e2e_strided_partial_overlap");
        dst <<= 2.0 * src + 1.0;
    }
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_TRUE(keisan_test::approx_equal(
            strided_buf[i * 2],
            2.0 * strided_original[i + 1] + 1.0,
            1e-12, 1e-12
        ));
    }
    for (std::size_t i = 0; i < strided_buf.size(); ++i) {
        if (i % 2 != 0 || i / 2 >= 8) {
            EXPECT_DOUBLE_EQ(strided_buf[i], strided_original[i]);
        }
    }

    std::vector<double> shifted = strided_original;
    {
        ZeroMallocGuard guard("e2e_shifted_assign_into");
        keisan::assign_into(
            shifted.data() + 2, 8,
            1.5 * std::span<const double>(shifted.data(), 8) - 0.5
        );
    }
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_TRUE(keisan_test::approx_equal(
            shifted[i + 2], 1.5 * strided_original[i] - 0.5, 1e-12, 1e-12
        ));
    }
    EXPECT_DOUBLE_EQ(shifted[0], strided_original[0]);
    EXPECT_DOUBLE_EQ(shifted[1], strided_original[1]);
}

TEST(E2E, TensorContractionWorkflow) {
    KEISAN_CONTRACT(
        "views.tensor3d.contract",
        "tensor.contract_axis.reference",
        "tensor.contract_axis.dense_reference",
        "tensor.contract_axis_batched.reference",
        "tensor.contract_axis_batched.aliasing"
    );

    constexpr std::size_t nx = 4;
    constexpr std::size_t ny = 3;
    constexpr std::size_t nz = 2;
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 7301);
    std::vector<double> in(nx * ny * nz);
    for (double& value : in) value = rng.uniform<double>(-1.5, 1.5);
    const keisan::TensorView3D<double> in_view(in.data(), nx, ny, nz);

    // Contract X: (3 x 4) * tensor(4, 3, 2) -> tensor(3, 3, 2).
    std::vector<double> mx(3 * nx);
    for (double& value : mx) value = rng.uniform<double>(-1.0, 1.0);
    std::vector<double> out_x(3 * ny * nz, -9.0);
    const keisan::MatrixView<double> mx_view(mx.data(), 3, nx);
    const keisan::TensorView3D<double> out_x_view(
        out_x.data(), 3, ny, nz
    );
    {
        ZeroMallocGuard guard("e2e_contract_axis_x");
        keisan::contract_axis<Axis::X>(mx_view, in_view, out_x_view);
    }
    std::vector<double> ref_x;
    ref_contract_axis(mx, 3, nx, in, nx, ny, nz, Axis::X, ref_x);
    expect_near_vector(out_x, ref_x, 1e-12, "contract axis X");

    // Contract Y: (2 x 3) * tensor -> tensor(4, 2, 2).
    std::vector<double> my(2 * ny);
    for (double& value : my) value = rng.uniform<double>(-1.0, 1.0);
    std::vector<double> out_y(nx * 2 * nz, -9.0);
    const keisan::MatrixView<double> my_view(my.data(), 2, ny);
    const keisan::TensorView3D<double> out_y_view(
        out_y.data(), nx, 2, nz
    );
    {
        ZeroMallocGuard guard("e2e_contract_axis_y");
        keisan::contract_axis<Axis::Y>(my_view, in_view, out_y_view);
    }
    std::vector<double> ref_y;
    ref_contract_axis(my, 2, ny, in, nx, ny, nz, Axis::Y, ref_y);
    expect_near_vector(out_y, ref_y, 1e-12, "contract axis Y");

    // Contract Z: (5 x 2) * tensor -> tensor(4, 3, 5).
    std::vector<double> mz(5 * nz);
    for (double& value : mz) value = rng.uniform<double>(-1.0, 1.0);
    std::vector<double> out_z(nx * ny * 5, -9.0);
    const keisan::MatrixView<double> mz_view(mz.data(), 5, nz);
    const keisan::TensorView3D<double> out_z_view(
        out_z.data(), nx, ny, 5
    );
    {
        ZeroMallocGuard guard("e2e_contract_axis_z");
        keisan::contract_axis<Axis::Z>(mz_view, in_view, out_z_view);
    }
    std::vector<double> ref_z;
    ref_contract_axis(mz, 5, nz, in, nx, ny, nz, Axis::Z, ref_z);
    expect_near_vector(out_z, ref_z, 1e-12, "contract axis Z");

    // Batched flat-buffer contraction, Axis X, 4 batches of 3 x 2 x 2.
    constexpr std::size_t kBatch = 4;
    constexpr std::size_t kDim = 3;
    constexpr std::size_t kBatchNx = 3;
    constexpr std::size_t kBatchNy = 2;
    constexpr std::size_t kBatchNz = 2;
    constexpr std::size_t kTensorSize = kBatchNx * kBatchNy * kBatchNz;
    std::vector<double> batch_mat(kDim * kDim);
    for (double& value : batch_mat) value = rng.uniform<double>(-1.0, 1.0);
    std::vector<double> batch_in(kBatch * kTensorSize);
    for (double& value : batch_in) value = rng.uniform<double>(-1.5, 1.5);
    std::vector<double> batch_out(kBatch * kTensorSize, -8.0);
    // Warm up the OpenMP runtime once before measuring allocations.
    keisan::contract_axis_batched<Axis::X>(
        batch_mat.data(), batch_in.data(), batch_out.data(),
        kBatchNx, kBatchNy, kBatchNz, kBatch
    );
    std::fill(batch_out.begin(), batch_out.end(), -8.0);
    {
        ZeroMallocGuard guard("e2e_contract_axis_batched");
        keisan::contract_axis_batched<Axis::X>(
            batch_mat.data(), batch_in.data(), batch_out.data(),
            kBatchNx, kBatchNy, kBatchNz, kBatch
        );
    }
    for (std::size_t b = 0; b < kBatch; ++b) {
        const std::vector<double> single_in(
            batch_in.begin() + static_cast<std::ptrdiff_t>(b * kTensorSize),
            batch_in.begin() + static_cast<std::ptrdiff_t>((b + 1) * kTensorSize)
        );
        std::vector<double> single_ref;
        ref_contract_axis(
            batch_mat, kDim, kDim, single_in,
            kBatchNx, kBatchNy, kBatchNz, Axis::X, single_ref
        );
        const std::vector<double> single_out(
            batch_out.begin() + static_cast<std::ptrdiff_t>(b * kTensorSize),
            batch_out.begin() + static_cast<std::ptrdiff_t>((b + 1) * kTensorSize)
        );
        expect_near_vector(single_out, single_ref, 1e-12, "batched contract");
    }
}

TEST(E2E, BatchedSoaLuWorkflow) {
    KEISAN_CONTRACT(
        "tensor.batched_soa.lu_accuracy",
        "tensor.batched_soa.solve_accuracy",
        "tensor.batched_soa.overloads",
        "kmem.aligned_allocator.zero_malloc_tracking"
    );

    run_batched_lu_case<4>(11, 1e-10);
    run_batched_lu_case<3>(5, 1e-10);
}

TEST(E2E, SparseSolverWorkflow) {
    KEISAN_CONTRACT(
        "sparse.csr.construction",
        "sparse.csr.views",
        "sparse.spmv.reference",
        "sparse.preconditioner.jacobi",
        "sparse.preconditioner.block_jacobi",
        "sparse.preconditioner.ilu0",
        "sparse.preconditioner.status",
        "sparse.solver.accuracy",
        "sparse.solver.cg_accuracy",
        "sparse.solver.gmres_accuracy",
        "sparse.solver.bicgstab_accuracy",
        "sparse.solver.overloads"
    );

    constexpr std::size_t n = 12;
    const std::vector<double> dense_spd = make_dense_spd(n);
    const std::vector<double> dense_ns = make_dense_nonsym(n);
    const auto A = keisan::CsrMatrix<double>::from_dense(
        dense_spd.data(), n, n
    );
    const auto M = keisan::CsrMatrix<double>::from_dense(
        dense_ns.data(), n, n
    );
    ASSERT_EQ(A.nnz(), 3 * n - 2);
    ASSERT_EQ(M.nnz(), 3 * n - 2);

    keisan_test::Rng rng(keisan_test::kDefaultSeed + 7401);
    std::vector<double> x(n), y(n, -5.0), y_ref;
    for (double& value : x) value = rng.uniform<double>(-1.0, 1.0);
    {
        ZeroMallocGuard guard("e2e_spmv");
        keisan::spmv(
            A.view(), std::span<const double>(x), std::span<double>(y)
        );
    }
    dense_matvec(dense_spd, n, n, x, y_ref, false);
    expect_near_vector(y, y_ref, 1e-12, "spmv");

    std::vector<double> pre_in(n), pre_out(n, -3.0), block_out(n, -4.0);
    for (double& value : pre_in) value = rng.uniform<double>(-2.0, 2.0);
    keisan::JacobiPreconditioner<double> jac(A);
    EXPECT_EQ(jac.status(), keisan::PreconditionerStatus::ok);
    {
        ZeroMallocGuard guard("e2e_jacobi_apply");
        jac.apply(
            std::span<const double>(pre_in), std::span<double>(pre_out)
        );
    }
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_TRUE(keisan_test::approx_equal(
            pre_out[i], pre_in[i] / 4.0, 1e-12, 1e-12
        ));
    }

    keisan::BlockJacobiPreconditioner<double> block_jac;
    block_jac.setup(A, 3);
    EXPECT_EQ(block_jac.status(), keisan::PreconditionerStatus::ok);
    {
        ZeroMallocGuard guard("e2e_block_jacobi_apply");
        block_jac.apply(
            std::span<const double>(pre_in), std::span<double>(block_out)
        );
    }
    for (double value : block_out) EXPECT_TRUE(std::isfinite(value));

    keisan::Ilu0Preconditioner<double> ilu;
    ilu.analyze(A);
    ilu.factorize(A);
    EXPECT_EQ(ilu.status(), keisan::PreconditionerStatus::ok);
    {
        ZeroMallocGuard guard("e2e_ilu0_apply");
        ilu.apply(
            std::span<const double>(pre_in), std::span<double>(pre_out)
        );
    }
    for (double value : pre_out) EXPECT_TRUE(std::isfinite(value));

    std::vector<double> b(n);
    for (double& value : b) value = rng.uniform<double>(-1.0, 1.0);

    // Conjugate Gradient: plain scratch overload and preconditioned arena overload.
    std::vector<double> x_cg(n, 0.0);
    std::vector<double> cg_scratch(keisan::cg_scratch_size(n));
    keisan::KrylovResult<double> result{};
    {
        ZeroMallocGuard guard("e2e_cg_solve");
        result = keisan::cg_solve(
            A.view(), std::span<const double>(b), std::span<double>(x_cg),
            std::span<double>(cg_scratch), 1e-11, 200
        );
    }
    ASSERT_TRUE(result.converged);
    EXPECT_EQ(result.status, keisan::KrylovStatus::converged);
    EXPECT_LT(dense_residual_inf(dense_spd, n, x_cg, b), 1e-8);

    keisan::WorkspaceArena arena(65536);
    std::vector<double> x_cg_pre(n, 0.0);
    {
        ZeroMallocGuard guard("e2e_cg_preconditioned_arena");
        result = keisan::cg_solve(
            A, std::span<const double>(b), std::span<double>(x_cg_pre),
            arena, jac, 1e-11, 200
        );
    }
    ASSERT_TRUE(result.converged);
    EXPECT_EQ(result.status, keisan::KrylovStatus::converged);
    EXPECT_LT(dense_residual_inf(dense_spd, n, x_cg_pre, b), 1e-8);

    // GMRES: plain and ILU(0)-preconditioned scratch overloads.
    std::vector<double> x_gmres(n, 0.0);
    std::vector<double> gmres_scratch(keisan::gmres_scratch_size(n, 6));
    {
        ZeroMallocGuard guard("e2e_gmres_solve");
        result = keisan::gmres_solve(
            M.view(), std::span<const double>(b), std::span<double>(x_gmres),
            std::span<double>(gmres_scratch), 6, 1e-11, 200
        );
    }
    ASSERT_TRUE(result.converged);
    EXPECT_EQ(result.status, keisan::KrylovStatus::converged);
    EXPECT_LT(dense_residual_inf(dense_ns, n, x_gmres, b), 1e-8);

    keisan::Ilu0Preconditioner<double> ilu_m;
    ilu_m.analyze(M);
    ilu_m.factorize(M);
    EXPECT_EQ(ilu_m.status(), keisan::PreconditionerStatus::ok);
    std::vector<double> x_gmres_pre(n, 0.0);
    std::vector<double> gmres_pre_scratch(
        keisan::gmres_preconditioned_scratch_size(n, 6)
    );
    {
        ZeroMallocGuard guard("e2e_gmres_preconditioned");
        result = keisan::gmres_solve(
            M.view(), std::span<const double>(b),
            std::span<double>(x_gmres_pre),
            std::span<double>(gmres_pre_scratch), ilu_m, 6, 1e-11, 200
        );
    }
    ASSERT_TRUE(result.converged);
    EXPECT_EQ(result.status, keisan::KrylovStatus::converged);
    EXPECT_LT(dense_residual_inf(dense_ns, n, x_gmres_pre, b), 1e-8);

    // BiCGSTAB on the nonsymmetric system.
    std::vector<double> x_bicg(n, 0.0);
    std::vector<double> bicg_scratch(keisan::bicgstab_scratch_size(n));
    {
        ZeroMallocGuard guard("e2e_bicgstab_solve");
        result = keisan::bicgstab_solve(
            M.view(), std::span<const double>(b), std::span<double>(x_bicg),
            std::span<double>(bicg_scratch), 1e-11, 200
        );
    }
    ASSERT_TRUE(result.converged);
    EXPECT_EQ(result.status, keisan::KrylovStatus::converged);
    EXPECT_LT(dense_residual_inf(dense_ns, n, x_bicg, b), 1e-8);
}

TEST(E2E, RuntimeValidationAndEdgeWorkflow) {
    KEISAN_CONTRACT(
        "core.expression.empty_extent",
        "core.validation.size_mismatch",
        "views.matrix.zero_extent",
        "views.validation.subview",
        "views.validation.constructors",
        "sparse.validation.aliasing",
        "sparse.solver.aliasing",
        "sparse.validation.checked_sizes",
        "sparse.solver.recovery"
    );

    const std::vector<double> empty;
    std::vector<double> small(2, 1.0);
    std::vector<double> large(4, 2.0);
    EXPECT_DOUBLE_EQ(keisan::sum(empty), 0.0);
    EXPECT_DOUBLE_EQ(keisan::dot(empty, empty), 0.0);
    EXPECT_DOUBLE_EQ(keisan::norm_l2(empty), 0.0);
    keisan::assign_into(small.data(), 0, empty);
    keisan::assign_stream(std::span<double>(small.data(), 0), empty);

    keisan::MatrixView<double> zero_matrix(nullptr, 0, 3);
    EXPECT_TRUE(zero_matrix.empty());
    EXPECT_EQ(zero_matrix.rows(), 0u);
    EXPECT_EQ(zero_matrix.cols(), 3u);
    EXPECT_EQ(zero_matrix.size(), 0u);

    const std::array<double, 4> zero_dense{};
    const auto zero_csr = keisan::CsrMatrix<double>::from_dense(
        zero_dense.data(), 2, 2
    );
    const std::array<double, 2> rhs{1.0, 2.0};
    std::array<double, 2> solution{0.0, 0.0};
    std::vector<double> gmres_scratch(keisan::gmres_scratch_size(2, 2));
    const auto breakdown = keisan::gmres_solve(
        zero_csr.view(), std::span<const double>(rhs),
        std::span<double>(solution), std::span<double>(gmres_scratch),
        2, 1e-10, 5
    );
    EXPECT_FALSE(breakdown.converged);
    EXPECT_EQ(breakdown.status, keisan::KrylovStatus::breakdown);
    EXPECT_GT(breakdown.residual_norm, 0.0);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW(
        (void)(std::span<const double>(small) + std::span<const double>(large)),
        std::invalid_argument
    );
    EXPECT_THROW(
        keisan::assign_into(small.data(), 2, large), std::invalid_argument
    );
    EXPECT_THROW((void)keisan::dot(small, large), std::invalid_argument);
    EXPECT_THROW((void)keisan::reduce_min(empty), std::invalid_argument);

    std::vector<double> matrix_buf(12, 1.0);
    keisan::MatrixView<double> matrix(matrix_buf.data(), 3, 4);
    EXPECT_THROW((void)matrix.subview(2, 0, 2, 4), std::out_of_range);

    std::vector<double> strided_buf(20, 1.0);
    keisan::MatrixView<double> strided_matrix(
        strided_buf.data(), 3, 4, 5
    );
    EXPECT_THROW((void)strided_matrix.span(), std::logic_error);
    EXPECT_THROW(
        keisan::TensorView3D<double>(nullptr, 2, 2, 2),
        std::invalid_argument
    );

    const std::array<double, 4> diag_dense{4.0, 0.0, 0.0, 4.0};
    const auto diag = keisan::CsrMatrix<double>::from_dense(
        diag_dense.data(), 2, 2
    );
    std::vector<double> alias{1.0, 2.0};
    EXPECT_THROW(
        keisan::spmv(
            diag.view(), std::span<const double>(alias),
            std::span<double>(alias)
        ),
        std::invalid_argument
    );

    std::vector<double> solver_b(2, 1.0), solver_x(2, 0.0);
    std::vector<double> tiny_scratch(keisan::cg_scratch_size(2) - 1, 0.0);
    EXPECT_THROW(
        keisan::cg_solve(
            diag.view(), std::span<const double>(solver_b),
            std::span<double>(solver_x), std::span<double>(tiny_scratch),
            1e-8, 10
        ),
        std::invalid_argument
    );
    EXPECT_THROW(
        (void)keisan::cg_scratch_size(std::numeric_limits<std::size_t>::max()),
        std::length_error
    );
#endif
}
