#include "support/contract.hpp"
#include "support/rng.hpp"
#include "support/tolerance.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/ktensor.hpp>
#include <keisan/views.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using keisan::Axis;
using keisan::BatchSolveResult;
using keisan::SoaBatchView;
using keisan::SoaLuWorkspace;
using keisan::broadcast_multiply;
using keisan::contract_axis;
using keisan::contract_axis_batched;
using keisan::contract_axis_rectangular;
using keisan::gather;
using keisan::lu_solve_batched_soa;
using keisan::matvec;
using keisan::matvec_static;
using keisan::matvec_transposed;
using keisan::matvec_transposed_static;
using keisan::scatter_add;
using keisan::solve_batched_soa;
using keisan::transpose_aos_to_soa;
using keisan::transpose_soa_to_aos;
using keisan::try_lu_factor_batched_soa;
using keisan::try_solve_batched_soa;

template<typename T, std::size_t N>
void fill_spd_batch(
    std::array<std::vector<T>, N * N>& mats,
    std::array<std::vector<T>, N>& rhs,
    std::size_t batch,
    std::uint64_t seed
) {
    keisan_test::Rng rng(seed);
    for (std::size_t k = 0; k < N * N; ++k) mats[k].assign(batch, T{0});
    for (std::size_t i = 0; i < N; ++i) rhs[i].assign(batch, T{0});
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t r = 0; r < N; ++r) {
            T row_sum{0};
            for (std::size_t c = 0; c < N; ++c) {
                if (r == c) continue;
                const T v = static_cast<T>(rng.uniform<double>(-0.25, 0.25));
                mats[r * N + c][b] = v;
                row_sum += std::abs(v);
            }
            mats[r * N + r][b] = row_sum + static_cast<T>(2.0 + 0.1 * static_cast<double>(b % 5));
            rhs[r][b] = static_cast<T>(rng.uniform<double>(-1.0, 1.0));
        }
    }
}

template<typename T>
void ref_matvec(const T* A, std::size_t rows, std::size_t cols, const T* x, T* y, bool transposed = false) {
    if (!transposed) {
        for (std::size_t r = 0; r < rows; ++r) {
            T acc{0};
            for (std::size_t c = 0; c < cols; ++c) acc += A[r * cols + c] * x[c];
            y[r] = acc;
        }
    } else {
        for (std::size_t c = 0; c < cols; ++c) {
            T acc{0};
            for (std::size_t r = 0; r < rows; ++r) acc += A[r * cols + c] * x[r];
            y[c] = acc;
        }
    }
}

template<typename T>
void ref_contract_axis(
    const T* M,
    std::size_t out_dim,
    std::size_t in_dim,
    const T* in,
    std::size_t nx,
    std::size_t ny,
    std::size_t nz,
    Axis axis,
    T* out
) {
    const std::size_t ox = (axis == Axis::X) ? out_dim : nx;
    const std::size_t oy = (axis == Axis::Y) ? out_dim : ny;
    const std::size_t oz = (axis == Axis::Z) ? out_dim : nz;
    for (std::size_t z = 0; z < oz; ++z) {
        for (std::size_t y = 0; y < oy; ++y) {
            for (std::size_t x = 0; x < ox; ++x) {
                T acc{0};
                for (std::size_t k = 0; k < in_dim; ++k) {
                    const std::size_t ix = (axis == Axis::X) ? k : x;
                    const std::size_t iy = (axis == Axis::Y) ? k : y;
                    const std::size_t iz = (axis == Axis::Z) ? k : z;
                    const std::size_t m_row = (axis == Axis::X) ? x : ((axis == Axis::Y) ? y : z);
                    acc += M[m_row * in_dim + k] * in[(iz * ny + iy) * nx + ix];
                }
                out[(z * oy + y) * ox + x] = acc;
            }
        }
    }
}

template<typename T, std::size_t N>
void verify_batched_lu_case(std::size_t batch, double tol) {
    std::array<std::vector<T>, N * N> mats;
    std::array<std::vector<T>, N> rhs;
    fill_spd_batch<T, N>(mats, rhs, batch, keisan_test::kDefaultSeed + N * 17 + batch);

    std::vector<T> m_buf(N * N * batch, T{0});
    std::vector<T> r_buf(N * batch, T{0});
    std::vector<T> s_buf(N * batch, T{0});
    std::vector<T> lu_buf(N * N * batch, T{0});
    constexpr std::size_t piv_c = (N > 1 ? N - 1 : 0);
    std::vector<std::uint8_t> piv_buf(piv_c * batch, 0);

    for (std::size_t k = 0; k < N * N; ++k) {
        for (std::size_t b = 0; b < batch; ++b) m_buf[k * batch + b] = mats[k][b];
    }
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t b = 0; b < batch; ++b) r_buf[i * batch + b] = rhs[i][b];
    }

    SoaBatchView<const T, N * N> m_view(m_buf.data(), batch);
    SoaBatchView<const T, N> r_view(r_buf.data(), batch);
    SoaBatchView<T, N> s_view(s_buf.data(), batch);
    SoaBatchView<T, N * N> lu_view(lu_buf.data(), batch);
    SoaBatchView<std::uint8_t, piv_c> piv_view(piv_buf.data(), batch);

    SoaBatchView<const T, N * N> lu_c(lu_buf.data(), batch);
    SoaBatchView<const std::uint8_t, piv_c> piv_c_view(piv_buf.data(), batch);

    // Warm up OpenMP runtime once before zero-malloc measurement.
    (void)try_lu_factor_batched_soa<N, T>(m_view, lu_view, piv_view);
    lu_solve_batched_soa<N, T>(lu_c, piv_c_view, r_view, s_view);

    BatchSolveResult res{};
    {
        ZeroMallocGuard guard("batched_lu_factor_solve");
        res = try_lu_factor_batched_soa<N, T>(m_view, lu_view, piv_view);
        if (res.ok) {
            lu_solve_batched_soa<N, T>(lu_c, piv_c_view, r_view, s_view);
        }
    }
    ASSERT_TRUE(res.ok);

    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t r = 0; r < N; ++r) {
            T ax{0};
            for (std::size_t c = 0; c < N; ++c) ax += mats[r * N + c][b] * s_buf[c * batch + b];
            EXPECT_TRUE(keisan_test::approx_equal(static_cast<double>(ax), static_cast<double>(rhs[r][b]), tol, tol));
        }
    }
}

template<typename T, std::size_t N>
void verify_batched_solve_case(std::size_t batch, double tol) {
    std::array<std::vector<T>, N * N> mats;
    std::array<std::vector<T>, N> rhs;
    std::array<std::vector<T>, N> sol;
    fill_spd_batch<T, N>(mats, rhs, batch, keisan_test::kDefaultSeed + N * 31 + batch);

    std::array<const T*, N * N> m_ptrs{};
    std::array<const T*, N> r_ptrs{};
    std::array<T*, N> s_ptrs{};
    for (std::size_t k = 0; k < N * N; ++k) m_ptrs[k] = mats[k].data();
    for (std::size_t i = 0; i < N; ++i) {
        r_ptrs[i] = rhs[i].data();
        sol[i].assign(batch, T{0});
        s_ptrs[i] = sol[i].data();
    }

    // Warm up OpenMP runtime once before zero-malloc measurement.
    (void)try_solve_batched_soa<N, T>(m_ptrs.data(), r_ptrs.data(), s_ptrs.data(), batch);

    BatchSolveResult res{};
    {
        ZeroMallocGuard guard("batched_solve");
        res = try_solve_batched_soa<N, T>(m_ptrs.data(), r_ptrs.data(), s_ptrs.data(), batch);
    }
    ASSERT_TRUE(res.ok);

    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t r = 0; r < N; ++r) {
            T ax{0};
            for (std::size_t c = 0; c < N; ++c) ax += mats[r * N + c][b] * sol[c][b];
            EXPECT_TRUE(keisan_test::approx_equal(static_cast<double>(ax), static_cast<double>(rhs[r][b]), tol, tol));
        }
    }
}

} // namespace

TEST(TensorContract, BatchedSoaLuAccuracy) {
    KEISAN_CONTRACT("tensor.batched_soa.lu_accuracy");

    for (std::size_t batch : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{8}, std::size_t{17}}) {
        verify_batched_lu_case<double, 1>(batch, 1e-11);
        verify_batched_lu_case<double, 2>(batch, 1e-11);
        verify_batched_lu_case<double, 4>(batch, 1e-10);
        verify_batched_lu_case<float, 3>(batch, 1e-4);
    }
}

TEST(TensorContract, BatchedSoaSolveAccuracy) {
    KEISAN_CONTRACT("tensor.batched_soa.solve_accuracy");

    for (std::size_t batch : {std::size_t{0}, std::size_t{1}, std::size_t{4}, std::size_t{9}, std::size_t{16}}) {
        verify_batched_solve_case<double, 1>(batch, 1e-11);
        verify_batched_solve_case<double, 2>(batch, 1e-11);
        verify_batched_solve_case<double, 3>(batch, 1e-10);
        verify_batched_solve_case<double, 5>(batch, 1e-9);
        verify_batched_solve_case<float, 4>(batch, 1e-4);
    }
}

TEST(TensorContract, BatchedSoaOverloads) {
    KEISAN_CONTRACT("tensor.batched_soa.overloads");

    constexpr std::size_t N = 2;
    constexpr std::size_t B = 5;
    std::array<double, N * N * B> m_buf{};
    std::array<double, N * B> r_buf{};
    std::array<double, N * B> s_buf{};
    for (std::size_t b = 0; b < B; ++b) {
        m_buf[0 * B + b] = 4.0 + static_cast<double>(b);
        m_buf[1 * B + b] = 1.0;
        m_buf[2 * B + b] = 1.0;
        m_buf[3 * B + b] = 3.0;
        r_buf[0 * B + b] = 2.0 + static_cast<double>(b);
        r_buf[1 * B + b] = -1.0;
    }

    SoaBatchView<const double, N * N> m_view(m_buf.data(), B);
    SoaBatchView<const double, N> r_view(r_buf.data(), B);
    SoaBatchView<double, N> s_view(s_buf.data(), B);
    solve_batched_soa<N, double>(m_view, r_view, s_view);

    for (std::size_t b = 0; b < B; ++b) {
        const double ax0 = m_view.component(0)[b] * s_view.component(0)[b] + m_view.component(1)[b] * s_view.component(1)[b];
        const double ax1 = m_view.component(2)[b] * s_view.component(0)[b] + m_view.component(3)[b] * s_view.component(1)[b];
        EXPECT_TRUE(keisan_test::approx_equal(ax0, r_view.component(0)[b], 1e-12, 1e-12));
        EXPECT_TRUE(keisan_test::approx_equal(ax1, r_view.component(1)[b], 1e-12, 1e-12));
    }

    std::array<const double*, N * N> m_ptrs{};
    std::array<const double*, N> r_ptrs{};
    std::array<double*, N> s_ptrs{};
    for (std::size_t k = 0; k < N * N; ++k) m_ptrs[k] = m_buf.data() + k * B;
    for (std::size_t i = 0; i < N; ++i) {
        r_ptrs[i] = r_buf.data() + i * B;
        s_ptrs[i] = s_buf.data() + i * B;
    }
    solve_batched_soa<N>(std::span(m_ptrs), std::span(r_ptrs), std::span(s_ptrs), B);

#if !defined(KEISAN_NO_EXCEPTIONS)
    std::array<const double*, 1> short_m{m_buf.data()};
    EXPECT_THROW(
        solve_batched_soa<N>(std::span(short_m), std::span(r_ptrs), std::span(s_ptrs), B),
        std::invalid_argument
    );
#endif

    std::array<double, N * N * B> lu_buf{};
    std::array<std::uint8_t, (N - 1) * B> piv_buf{};
    SoaBatchView<double, N * N> lu_view(lu_buf.data(), B);
    SoaBatchView<std::uint8_t, N - 1> piv_view(piv_buf.data(), B);
    const BatchSolveResult ok = try_lu_factor_batched_soa<N, double>(m_view, lu_view, piv_view);
    ASSERT_TRUE(ok.ok);
    SoaBatchView<const double, N * N> lu_c(lu_buf.data(), B);
    SoaBatchView<const std::uint8_t, N - 1> piv_c(piv_buf.data(), B);
    lu_solve_batched_soa<N, double>(lu_c, piv_c, r_view, s_view);
    for (std::size_t b = 0; b < B; ++b) {
        const double ax0 = m_view.component(0)[b] * s_view.component(0)[b] + m_view.component(1)[b] * s_view.component(1)[b];
        EXPECT_TRUE(keisan_test::approx_equal(ax0, r_view.component(0)[b], 1e-12, 1e-12));
    }
}

TEST(TensorContract, BatchedSoaSingularity) {
    KEISAN_CONTRACT("tensor.batched_soa.singularity");

    constexpr std::size_t N = 2;
    constexpr std::size_t B = 8;
    std::array<double, N * N * B> m_buf{};
    std::array<double, N * B> r_buf{};
    std::array<double, N * B> s_buf{};
    for (std::size_t b = 0; b < B; ++b) {
        m_buf[0 * B + b] = 2.0;
        m_buf[3 * B + b] = 3.0;
        r_buf[0 * B + b] = 4.0;
        r_buf[1 * B + b] = 6.0;
    }
    m_buf[0 * B + 5] = 0.0;
    m_buf[3 * B + 5] = 0.0;

    SoaBatchView<const double, N * N> m_view(m_buf.data(), B);
    SoaBatchView<const double, N> r_view(r_buf.data(), B);
    SoaBatchView<double, N> s_view(s_buf.data(), B);

    const BatchSolveResult res = try_solve_batched_soa<N, double>(m_view, r_view, s_view);
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.failed_batch_index, 5u);

#if !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((solve_batched_soa<N, double>(m_view, r_view, s_view)), std::runtime_error);
#endif

    // Regression (ktensor BUG-3): subnormal diagonal overflows 1/diag;
    // try_solve_batched_soa falls back to direct division, while
    // try_lu_factor_batched_soa must report singular rather than storing inf.
    m_buf[0 * B + 5] = std::numeric_limits<double>::denorm_min();
    m_buf[3 * B + 5] = std::numeric_limits<double>::denorm_min();
    r_buf[0 * B + 5] = std::numeric_limits<double>::denorm_min();
    r_buf[1 * B + 5] = std::numeric_limits<double>::denorm_min();
    const BatchSolveResult sub_solve = try_solve_batched_soa<N, double>(m_view, r_view, s_view);
    EXPECT_TRUE(sub_solve.ok);
    EXPECT_DOUBLE_EQ(s_view.component(0)[5], 1.0);
    EXPECT_DOUBLE_EQ(s_view.component(1)[5], 1.0);

    std::array<double, N * N * B> lu_buf{};
    std::array<std::uint8_t, (N - 1) * B> piv_buf{};
    SoaBatchView<double, N * N> lu_view(lu_buf.data(), B);
    SoaBatchView<std::uint8_t, N - 1> piv_view(piv_buf.data(), B);
    const BatchSolveResult sub_lu = try_lu_factor_batched_soa<N, double>(m_view, lu_view, piv_view);
    EXPECT_FALSE(sub_lu.ok);
    EXPECT_EQ(sub_lu.failed_batch_index, 5u);

    // Also exercise scalar tail path (B = 1 < SIMD width).
    std::array<double, N * N> m1{std::numeric_limits<double>::denorm_min(), 0.0, 0.0, std::numeric_limits<double>::denorm_min()};
    std::array<double, N * N> lu1{};
    std::array<std::uint8_t, N - 1> piv1{};
    SoaBatchView<const double, N * N> m1_view(m1.data(), 1);
    SoaBatchView<double, N * N> lu1_view(lu1.data(), 1);
    SoaBatchView<std::uint8_t, N - 1> piv1_view(piv1.data(), 1);
    const BatchSolveResult sub_lu_scalar = try_lu_factor_batched_soa<N, double>(m1_view, lu1_view, piv1_view);
    EXPECT_FALSE(sub_lu_scalar.ok);
    EXPECT_EQ(sub_lu_scalar.failed_batch_index, 0u);

    // Regression (ktensor BUG-2): non-finite pivot must fail cleanly.
    m_buf[0 * B + 5] = std::numeric_limits<double>::quiet_NaN();
    m_buf[3 * B + 5] = 1.0;
    const BatchSolveResult nan_res = try_solve_batched_soa<N, double>(m_view, r_view, s_view);
    EXPECT_FALSE(nan_res.ok);
}

TEST(TensorContract, BroadcastReference) {
    KEISAN_CONTRACT("tensor.broadcast.reference");

    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{17}}) {
        std::vector<double> x(n), expected(n);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = -3.0 + 0.5 * static_cast<double>(i);
            expected[i] = x[i] * 2.5;
        }
        {
            ZeroMallocGuard guard("broadcast_multiply");
            broadcast_multiply(x.data(), n, 2.5);
        }
        for (std::size_t i = 0; i < n; ++i) EXPECT_DOUBLE_EQ(x[i], expected[i]);
    }
}

TEST(TensorContract, GatherScatterReference) {
    KEISAN_CONTRACT("tensor.gather_scatter.reference");

    std::array<double, 6> src{10.0, 20.0, 30.0, 40.0, 50.0, 60.0};
    std::array<std::size_t, 5> idx{5, 0, 2, 2, 4};
    std::array<double, 5> gathered{};
    {
        ZeroMallocGuard guard("gather_valid");
        gather(gathered.data(), src.data(), idx.data(), idx.size());
    }
    EXPECT_DOUBLE_EQ(gathered[0], 60.0);
    EXPECT_DOUBLE_EQ(gathered[1], 10.0);
    EXPECT_DOUBLE_EQ(gathered[2], 30.0);
    EXPECT_DOUBLE_EQ(gathered[3], 30.0);
    EXPECT_DOUBLE_EQ(gathered[4], 50.0);

    std::array<double, 6> acc{};
    {
        ZeroMallocGuard guard("scatter_add_valid");
        scatter_add(acc.data(), gathered.data(), idx.data(), idx.size());
    }
    EXPECT_DOUBLE_EQ(acc[0], 10.0);
    EXPECT_DOUBLE_EQ(acc[2], 60.0);
    EXPECT_DOUBLE_EQ(acc[4], 50.0);
    EXPECT_DOUBLE_EQ(acc[5], 60.0);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    // Regression (ktensor BUG-1): negative signed index and OOB span index must throw.
    std::array<int, 2> neg_idx{-1, 0};
    std::array<double, 2> out2{};
    EXPECT_THROW(gather(out2.data(), src.data(), neg_idx.data(), neg_idx.size()), std::out_of_range);
    std::array<std::size_t, 2> oob_idx{0, 6};
    EXPECT_THROW(gather(std::span<double>(out2), std::span<const double>(src), std::span<const std::size_t>(oob_idx)), std::out_of_range);
    EXPECT_THROW(scatter_add(std::span<double>(acc), std::span<const double>(out2), std::span<const std::size_t>(oob_idx)), std::out_of_range);
#endif
}

TEST(TensorContract, TransposeReferenceAndAliasing) {
    KEISAN_CONTRACT("tensor.transpose.reference", "tensor.transpose.aliasing");

    constexpr std::size_t N = 13;
    constexpr std::size_t C = 4;
    std::vector<double> aos(N * C), soa(N * C), back(N * C);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t c = 0; c < C; ++c) aos[i * C + c] = static_cast<double>(i * 10 + c);
    }
    {
        ZeroMallocGuard guard("transpose_roundtrip");
        transpose_aos_to_soa(aos.data(), soa.data(), N, C);
        transpose_soa_to_aos(soa.data(), back.data(), N, C);
    }
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t c = 0; c < C; ++c) {
            EXPECT_DOUBLE_EQ(soa[c * N + i], aos[i * C + c]);
            EXPECT_DOUBLE_EQ(back[i * C + c], aos[i * C + c]);
        }
    }

    // In-place transpose with scratch matches out-of-place exactly.
    std::vector<double> inplace = aos;
    std::vector<double> scratch(N * C);
    {
        ZeroMallocGuard guard("transpose_inplace_scratch");
        transpose_aos_to_soa(inplace.data(), inplace.data(), N, C, std::span<double>(scratch));
        transpose_soa_to_aos(inplace.data(), inplace.data(), N, C, std::span<double>(scratch));
    }
    for (std::size_t i = 0; i < N * C; ++i) EXPECT_DOUBLE_EQ(inplace[i], aos[i]);
}

TEST(TensorContract, MatvecReferenceAndDense) {
    KEISAN_CONTRACT("tensor.matvec.reference", "tensor.matvec.dense_reference");

    keisan_test::Rng rng(keisan_test::kDefaultSeed + 101);
    for (auto [rows, cols] : std::array<std::pair<std::size_t, std::size_t>, 4>{{{1, 1}, {3, 5}, {8, 4}, {7, 9}}}) {
        std::vector<double> A(rows * cols), x(cols), y(rows), y_ref(rows), xt(rows), yt(cols), yt_ref(cols);
        rng.fill_uniform(std::span<double>(A), -2.0, 2.0);
        rng.fill_uniform(std::span<double>(x), -1.0, 1.0);
        rng.fill_uniform(std::span<double>(xt), -1.0, 1.0);

        {
            ZeroMallocGuard guard("matvec_dense");
            matvec(A.data(), x.data(), y.data(), rows, cols);
            matvec_transposed(A.data(), xt.data(), yt.data(), rows, cols);
        }
        ref_matvec(A.data(), rows, cols, x.data(), y_ref.data(), false);
        ref_matvec(A.data(), rows, cols, xt.data(), yt_ref.data(), true);
        for (std::size_t r = 0; r < rows; ++r) EXPECT_TRUE(keisan_test::approx_equal(y[r], y_ref[r], 1e-12, 1e-12));
        for (std::size_t c = 0; c < cols; ++c) EXPECT_TRUE(keisan_test::approx_equal(yt[c], yt_ref[c], 1e-12, 1e-12));
    }
}

TEST(TensorContract, MatvecStaticMixedZeroAndAliasing) {
    KEISAN_CONTRACT(
        "tensor.matvec.static_extent",
        "tensor.matvec.mixed_types",
        "tensor.matvec.zero_extent",
        "tensor.matvec.aliasing"
    );

    std::array<double, 6> A{1, 2, 3, 4, 5, 6};
    std::array<double, 3> x{1, -1, 2};
    std::array<double, 2> y{};
    std::array<double, 3> yt{};
    matvec_static<2, 3>(A.data(), x.data(), y.data());
    matvec_transposed_static<2, 3>(A.data(), y.data(), yt.data());
    EXPECT_DOUBLE_EQ(y[0], 5.0);
    EXPECT_DOUBLE_EQ(y[1], 11.0);
    EXPECT_DOUBLE_EQ(yt[0], 49.0);
    EXPECT_DOUBLE_EQ(yt[1], 65.0);
    EXPECT_DOUBLE_EQ(yt[2], 81.0);

    // Mixed types (float matrix * double vec -> double out)
    std::array<float, 6> Af{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::array<double, 2> ym{};
    matvec(std::span<const float>(Af), std::span<const double>(x), std::span<double>(ym), 2, 3);
    EXPECT_DOUBLE_EQ(ym[0], 5.0);
    EXPECT_DOUBLE_EQ(ym[1], 11.0);

    // Zero extent
    matvec(static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0, 0);
    matvec_transposed(static_cast<const double*>(nullptr), static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0, 0);

    // Safe in-place aliasing matches out-of-place.
    std::array<double, 9> sq{2, 1, 0, 1, 3, 1, 0, 1, 4};
    std::array<double, 3> v{1, 2, 3};
    std::array<double, 3> ref{};
    ref_matvec(sq.data(), 3, 3, v.data(), ref.data(), false);
    matvec(sq.data(), v.data(), v.data(), 3, 3);
    for (std::size_t i = 0; i < 3; ++i) EXPECT_DOUBLE_EQ(v[i], ref[i]);
}

TEST(TensorContract, ContractAxisReferenceAndDense) {
    KEISAN_CONTRACT("tensor.contract_axis.reference", "tensor.contract_axis.dense_reference");

    constexpr std::size_t nx = 3, ny = 2, nz = 2;
    std::array<double, nx * ny * nz> in{};
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<double>(i + 1) * 0.25;

    std::array<double, 6> mx{1, -1, 0.5, 2, 0, -1};
    std::array<double, 2 * ny * nz> outx{}, refx{};
    contract_axis_rectangular<Axis::X>(mx.data(), in.data(), outx.data(), 2, nx, ny, nz);
    ref_contract_axis(mx.data(), 2, 3, in.data(), nx, ny, nz, Axis::X, refx.data());
    for (std::size_t i = 0; i < outx.size(); ++i) EXPECT_TRUE(keisan_test::approx_equal(outx[i], refx[i], 1e-12, 1e-12));

    std::array<double, 4> my{2, -1, 1, 3};
    std::array<double, nx * ny * nz> outy{}, refy{};
    contract_axis<Axis::Y>(my.data(), in.data(), outy.data(), nx, ny, nz);
    ref_contract_axis(my.data(), 2, 2, in.data(), nx, ny, nz, Axis::Y, refy.data());
    for (std::size_t i = 0; i < outy.size(); ++i) EXPECT_TRUE(keisan_test::approx_equal(outy[i], refy[i], 1e-12, 1e-12));

    std::array<double, 4> mz{0.5, 1.5, -1, 2};
    std::array<double, nx * ny * nz> outz{}, refz{};
    contract_axis<Axis::Z>(mz.data(), in.data(), outz.data(), nx, ny, nz);
    ref_contract_axis(mz.data(), 2, 2, in.data(), nx, ny, nz, Axis::Z, refz.data());
    for (std::size_t i = 0; i < outz.size(); ++i) EXPECT_TRUE(keisan_test::approx_equal(outz[i], refz[i], 1e-12, 1e-12));

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    // Regression (ktensor BUG-5): early-return zero extent must still validate static-dim mismatch.
    EXPECT_THROW(
        (contract_axis_rectangular<Axis::X, 2, 3>(mx.data(), in.data(), outx.data(), 4, 3, 0, 2)),
        std::invalid_argument
    );
#endif
}

TEST(TensorContract, ContractAxisBatchedAndAliasing) {
    KEISAN_CONTRACT(
        "tensor.contract_axis.aliasing",
        "tensor.contract_axis_batched.reference",
        "tensor.contract_axis_batched.aliasing"
    );

    constexpr std::size_t batch = 3, nx = 2, ny = 2, nz = 2;
    std::array<double, batch * nx * ny * nz> in{}, out{}, ref{};
    std::array<double, 4> mat{1, 2, -1, 3};
    for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<double>(i + 1) * 0.5;

    contract_axis_batched<Axis::X>(mat.data(), in.data(), out.data(), nx, ny, nz, batch);
    for (std::size_t b = 0; b < batch; ++b) {
        const std::size_t off = b * nx * ny * nz;
        ref_contract_axis(mat.data(), 2, 2, in.data() + off, nx, ny, nz, Axis::X, ref.data() + off);
    }
    for (std::size_t i = 0; i < out.size(); ++i) EXPECT_TRUE(keisan_test::approx_equal(out[i], ref[i], 1e-12, 1e-12));

    // Safe in-place aliasing matches out-of-place.
    auto in_alias = in;
    contract_axis_batched<Axis::X>(mat.data(), in_alias.data(), in_alias.data(), nx, ny, nz, batch);
    for (std::size_t i = 0; i < out.size(); ++i) EXPECT_TRUE(keisan_test::approx_equal(in_alias[i], ref[i], 1e-12, 1e-12));

    auto single_alias = in;
    std::array<double, nx * ny * nz> single_ref{};
    ref_contract_axis(mat.data(), 2, 2, in.data(), nx, ny, nz, Axis::X, single_ref.data());
    contract_axis<Axis::X>(mat.data(), single_alias.data(), single_alias.data(), nx, ny, nz);
    for (std::size_t i = 0; i < nx * ny * nz; ++i) EXPECT_TRUE(keisan_test::approx_equal(single_alias[i], single_ref[i], 1e-12, 1e-12));
}

TEST(TensorContract, BatchedSoaSingularSentinelHilbertAndNarrowing) {
    KEISAN_CONTRACT(
        "tensor.batched_soa.singularity",
        "tensor.batched_soa.solve_accuracy",
        "tensor.contract_axis.dense_reference",
        "tensor.contract_axis_batched.aliasing"
    );

    // Singular lane in batched SoA LU leaves sentinel LU and pivot values untouched.
    {
        constexpr std::size_t B = 4;
        std::array<std::vector<double>, 4> a_soa;
        std::array<std::vector<double>, 4> lu_soa;
        for (std::size_t k = 0; k < 4; ++k) {
            a_soa[k].assign(B, 0.0);
            lu_soa[k].assign(B, 999.0);
        }
        std::vector<std::uint8_t> piv_soa(B, 77);
        for (std::size_t b = 0; b < B; ++b) {
            if (b != 1) {
                a_soa[0][b] = 2.0;
                a_soa[3][b] = 2.0;
            }
        }
        const double* a_ptrs[4] = {a_soa[0].data(), a_soa[1].data(), a_soa[2].data(), a_soa[3].data()};
        double* lu_ptrs[4] = {lu_soa[0].data(), lu_soa[1].data(), lu_soa[2].data(), lu_soa[3].data()};
        std::uint8_t* piv_ptrs[1] = {piv_soa.data()};
        const auto lu_res = keisan::detail::try_lu_factor_batched_soa_impl<2, double, std::uint8_t>(a_ptrs, lu_ptrs, piv_ptrs, B);
        EXPECT_FALSE(lu_res.ok);
        EXPECT_EQ(lu_res.failed_batch_index, 1u);
        for (std::size_t k = 0; k < 4; ++k) {
            EXPECT_DOUBLE_EQ(lu_soa[k][1], 999.0);
        }
        EXPECT_EQ(piv_soa[1], 77u);
    }

    // solve_batched_soa<4>: pivoting (zero diagonal) + ill-conditioned Hilbert 4x4.
    {
        constexpr std::size_t B = 3;
        std::array<std::vector<double>, 16> A;
        std::array<std::vector<double>, 4> b;
        std::array<std::vector<double>, 4> x;
        for (std::size_t k = 0; k < 16; ++k) A[k].assign(B, 0.0);
        for (std::size_t r = 0; r < 4; ++r) {
            b[r].assign(B, 0.0);
            x[r].assign(B, 0.0);
        }
        const double A0[4][4] = {{4, 1, 0, 0}, {1, 4, 1, 0}, {0, 1, 4, 1}, {0, 0, 1, 4}};
        const double b0[4] = {5, 6, 6, 5};
        const double A1[4][4] = {{0, 2, 0, 1}, {3, 0, 1, 0}, {0, 0, 0, 1}, {1, 2, 3, 0}};
        const double b1[4] = {3, 4, 1, 6};
        const double x2_exact[4] = {1.0, 2.0, 3.0, 4.0};
        for (std::size_t r = 0; r < 4; ++r) {
            for (std::size_t c = 0; c < 4; ++c) {
                A[r * 4 + c][0] = A0[r][c];
                A[r * 4 + c][1] = A1[r][c];
                const double h = 1.0 / static_cast<double>(r + c + 1);
                A[r * 4 + c][2] = h;
                b[r][2] += h * x2_exact[c];
            }
            b[r][0] = b0[r];
            b[r][1] = b1[r];
        }
        std::array<const double*, 16> A_ptrs{};
        std::array<const double*, 4> b_ptrs{};
        std::array<double*, 4> x_ptrs{};
        for (std::size_t k = 0; k < 16; ++k) A_ptrs[k] = A[k].data();
        for (std::size_t r = 0; r < 4; ++r) {
            b_ptrs[r] = b[r].data();
            x_ptrs[r] = x[r].data();
        }
        solve_batched_soa<4>(A_ptrs.data(), b_ptrs.data(), x_ptrs.data(), B);
        for (std::size_t r = 0; r < 4; ++r) {
            EXPECT_NEAR(x[r][0], 1.0, 1e-12);
            EXPECT_NEAR(x[r][1], 1.0, 1e-12);
            EXPECT_NEAR(x[r][2], x2_exact[r], 1e-8);
        }
    }

    // OpenMP narrowing in-place contract_axis_batched<0> (double -> float).
    {
        constexpr std::size_t batch_size = 64;
        constexpr std::size_t dim = 4;
        std::vector<float> op(dim * dim, 0.0f);
        for (std::size_t i = 0; i < dim; ++i) op[i * dim + i] = 2.0f;
        std::vector<double> in_ref(batch_size * 64);
        for (std::size_t i = 0; i < in_ref.size(); ++i) in_ref[i] = static_cast<double>((i % 13) + 1);
        std::vector<float> out_ref(batch_size * 64, 0.0f);
        contract_axis_batched<0>(op.data(), in_ref.data(), out_ref.data(), dim, dim, dim, dim, batch_size);

        std::vector<double> in_place_buf = in_ref;
        float* out_aliased = reinterpret_cast<float*>(in_place_buf.data());
        contract_axis_batched<0>(op.data(), in_place_buf.data(), out_aliased, dim, dim, dim, dim, batch_size);
        for (std::size_t i = 0; i < out_ref.size(); ++i) {
            EXPECT_FLOAT_EQ(out_aliased[i], out_ref[i]);
        }
    }

    // Static-N contract_axis along X/Y/Z and large aliased (>1024) heap fallback.
    {
        constexpr std::size_t N = 4;
        std::vector<double> D(N * N, 0.5);
        for (std::size_t i = 0; i < N; ++i) D[i * N + i] = 2.0;

        std::vector<double> in(24, 1.0), out(24, 0.0);
        contract_axis<Axis::X, N>(D.data(), in.data(), out.data(), 4, 3, 2);
        for (double v : out) EXPECT_NEAR(v, 3.5, 1e-12);
        contract_axis<Axis::Y, N>(D.data(), in.data(), out.data(), 3, 4, 2);
        for (double v : out) EXPECT_NEAR(v, 3.5, 1e-12);
        contract_axis<Axis::Z, N>(D.data(), in.data(), out.data(), 3, 2, 4);
        for (double v : out) EXPECT_NEAR(v, 3.5, 1e-12);

        for (const auto [nx, ny, nz] : std::array<std::array<std::size_t, 3>, 2>{{{16, 16, 8}, {12, 12, 8}}}) {
            std::vector<double> Dl(nx * nx, 0.1);
            for (std::size_t i = 0; i < nx; ++i) Dl[i * nx + i] = 1.0;
            std::vector<double> in_out(nx * ny * nz, 1.0);
            contract_axis<Axis::X>(Dl.data(), in_out.data(), in_out.data(), nx, ny, nz);
            const double expected = 1.0 + 0.1 * static_cast<double>(nx - 1);
            for (double v : in_out) EXPECT_NEAR(v, expected, 1e-12);
        }
    }
}
