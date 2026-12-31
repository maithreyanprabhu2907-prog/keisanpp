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

TEST(TensorContract, ContractNdComprehensiveAndValidation) {
    KEISAN_CONTRACT("tensor.contract_axis.dense_reference", "tensor.contract_axis.aliasing");

    // Detail helpers: contiguous strides, numel, linear offset, unravel (including ext == 0), alias bytes.
    {
        std::array<std::size_t, 3> shape{2, 3, 4};
        std::array<std::ptrdiff_t, 3> strides{};
        std::size_t total = 0;
        EXPECT_TRUE(keisan::detail::compute_contiguous_strides_checked(shape, strides, total));
        EXPECT_EQ(total, 24u);
        EXPECT_EQ(strides[0], 12);
        EXPECT_EQ(strides[1], 4);
        EXPECT_EQ(strides[2], 1);

        std::size_t dyn_total = 0;
        EXPECT_TRUE(keisan::detail::compute_dyn_numel_checked(shape, dyn_total));
        EXPECT_EQ(dyn_total, 24u);

        std::array<std::size_t, 3> idx{};
        keisan::detail::unravel_index_row_major(17, shape, idx);
        EXPECT_EQ(idx[0], 1u);
        EXPECT_EQ(idx[1], 1u);
        EXPECT_EQ(idx[2], 1u);
        EXPECT_EQ(keisan::detail::compute_linear_offset(idx, strides), 17);

        std::array<std::size_t, 2> zero_ext_shape{2, 0};
        std::array<std::size_t, 2> zero_idx{9, 9};
        keisan::detail::unravel_index_row_major(1, zero_ext_shape, zero_idx);
        EXPECT_EQ(zero_idx[0], 1u);
        EXPECT_EQ(zero_idx[1], 0u);

        EXPECT_EQ(keisan::detail::dyn_tensor_alias_bytes<double>(shape, strides), 24u * sizeof(double));
        std::array<std::ptrdiff_t, 3> neg_strides{-12, 4, 1};
        EXPECT_EQ(
            keisan::detail::dyn_tensor_alias_bytes<double>(shape, neg_strides),
            std::numeric_limits<std::size_t>::max()
        );
    }

    // detail::contract_nd_scale_only: zero numel, beta==1, beta==0, beta!=0/1, and rank > 32 fallback.
    {
        std::array<double, 4> c{1.0, 2.0, 3.0, 4.0};
        std::array<std::size_t, 2> sh{2, 2};
        std::array<std::ptrdiff_t, 2> st{2, 1};
        keisan::detail::contract_nd_scale_only(c.data(), sh, st, 0, 0.0);
        EXPECT_DOUBLE_EQ(c[0], 1.0);
        keisan::detail::contract_nd_scale_only(c.data(), sh, st, 4, 1.0);
        EXPECT_DOUBLE_EQ(c[3], 4.0);
        keisan::detail::contract_nd_scale_only(c.data(), sh, st, 4, 2.5);
        EXPECT_DOUBLE_EQ(c[0], 2.5);
        EXPECT_DOUBLE_EQ(c[3], 10.0);
        keisan::detail::contract_nd_scale_only(c.data(), sh, st, 4, 0.0);
        for (double v : c) EXPECT_DOUBLE_EQ(v, 0.0);

        std::array<std::size_t, 33> sh33{};
        std::array<std::ptrdiff_t, 33> st33{};
        sh33.fill(1);
        st33.fill(1);
        sh33[32] = 2;
        std::array<double, 2> c33{3.0, 5.0};
        keisan::detail::contract_nd_scale_only(c33.data(), sh33, st33, 2, 2.0);
        EXPECT_DOUBLE_EQ(c33[0], 6.0);
        EXPECT_DOUBLE_EQ(c33[1], 10.0);
        keisan::detail::contract_nd_scale_only(c33.data(), sh33, st33, 2, 0.0);
        EXPECT_DOUBLE_EQ(c33[0], 0.0);
        EXPECT_DOUBLE_EQ(c33[1], 0.0);

        // detail::pack_tensor_to_mat_mk rank > 32 branch.
        std::array<std::size_t, 1> fa33{0};
        std::array<std::size_t, 32> ca33{};
        for (std::size_t i = 0; i < 32; ++i) ca33[i] = i + 1;
        std::array<double, 2> src33{7.0, 9.0};
        std::array<double, 2> dst33{};
        keisan::detail::pack_tensor_to_mat_mk(src33.data(), sh33, st33, fa33, ca33, 1, 2, dst33.data());
        EXPECT_DOUBLE_EQ(dst33[0], 7.0);
        EXPECT_DOUBLE_EQ(dst33[1], 9.0);
    }

    // Outer product (nc == 0) and full contraction to scalar (rc == 0) with TensorViewND and float.
    {
        std::array<float, 2> a{2.0f, 3.0f};
        std::array<float, 3> b{4.0f, 5.0f, 6.0f};
        std::array<float, 6> c{};
        keisan::TensorViewND<const float, 1> tA(a.data(), {2});
        keisan::TensorViewND<const float, 1> tB(b.data(), {3});
        keisan::TensorViewND<float, 2> tC(c.data(), {2, 3});
        std::array<std::size_t, 0> empty_axes{};
        keisan::contract_nd(tA, tB, tC, empty_axes, empty_axes, 2.0f, 0.0f);
        EXPECT_FLOAT_EQ(c[0], 16.0f);
        EXPECT_FLOAT_EQ(c[5], 36.0f);

        std::array<double, 6> mA{1, 2, 3, 4, 5, 6};
        std::array<double, 6> mB{2, 0, 1, -1, 3, 2};
        double scalar_out = 10.0;
        keisan::TensorViewND<const double, 2> vA(mA.data(), {2, 3});
        keisan::TensorViewND<const double, 2> vB(mB.data(), {2, 3});
        keisan::TensorViewND<double, 0> vC(&scalar_out, {});
        keisan::contract_nd(vA, vB, vC, std::array<std::size_t, 2>{0, 1}, std::array<std::size_t, 2>{0, 1}, 1.0, 0.5);
        double ref = 0.0;
        for (std::size_t i = 0; i < 6; ++i) ref += mA[i] * mB[i];
        EXPECT_DOUBLE_EQ(scalar_out, ref + 5.0);
    }

    // Zero-extent and alpha == 0 branches (normal and noalias).
    {
        std::array<double, 4> a{1, 2, 3, 4};
        std::array<double, 4> b{5, 6, 7, 8};
        std::array<double, 4> c{2, 3, 4, 5};
        std::array<std::size_t, 1> ax1{1};
        std::array<std::size_t, 1> bx0{0};
        keisan::TensorViewND<const double, 2> tA(a.data(), {2, 2});
        keisan::TensorViewND<const double, 2> tB(b.data(), {2, 2});
        keisan::TensorViewND<double, 2> tC(c.data(), {2, 2});
        keisan::contract_nd(tA, tB, tC, ax1, bx0, 0.0, 2.0);
        EXPECT_DOUBLE_EQ(c[0], 4.0);
        EXPECT_DOUBLE_EQ(c[3], 10.0);
        keisan::contract_nd(tA, tB, keisan::noalias(tC), ax1, bx0, 0.0, 0.0);
        for (double v : c) EXPECT_DOUBLE_EQ(v, 0.0);

        std::array<std::size_t, 2> sh_m0{0, 2};
        std::array<std::ptrdiff_t, 2> st_m0{2, 1};
        std::array<std::size_t, 2> sh_b2{2, 2};
        std::array<std::ptrdiff_t, 2> st_b2{2, 1};
        keisan::DynTensorView<const double> dA0(nullptr, sh_m0, st_m0);
        keisan::DynTensorView<const double> dB2(b.data(), sh_b2, st_b2);
        keisan::DynTensorView<double> dC0(nullptr, sh_m0, st_m0);
        keisan::contract_nd(dA0, dB2, dC0, ax1, bx0, 1.0, 0.0);
        keisan::contract_nd(dA0, dB2, keisan::noalias(dC0), ax1, bx0, 1.0, 0.0);

        std::array<std::size_t, 2> sh_ak0{2, 0};
        std::array<std::size_t, 2> sh_bk0{0, 2};
        std::array<std::ptrdiff_t, 2> st_k0{1, 1};
        std::array<double, 4> ck{3, 4, 5, 6};
        keisan::DynTensorView<const double> dAk0(nullptr, sh_ak0, st_k0);
        keisan::DynTensorView<const double> dBk0(nullptr, sh_bk0, st_k0);
        keisan::DynTensorView<double> dCk(ck.data(), sh_b2, st_b2);
        keisan::contract_nd(dAk0, dBk0, dCk, ax1, bx0, 1.0, 2.0);
        EXPECT_DOUBLE_EQ(ck[0], 6.0);
        keisan::contract_nd(dAk0, dBk0, keisan::noalias(dCk), ax1, bx0, 1.0, 0.0);
        EXPECT_DOUBLE_EQ(ck[0], 0.0);
    }

    // Large convenience overloads (need > STACK_SCRATCH_CAP = 8192) for both normal and noalias.
    {
        constexpr std::size_t D = 64;
        std::vector<double> a(D * D, 1.0);
        std::vector<double> b(D * D, 2.0);
        std::vector<double> c(D * D, 0.0);
        keisan::TensorViewND<const double, 2> tA(a.data(), {D, D});
        keisan::TensorViewND<const double, 2> tB(b.data(), {D, D});
        keisan::TensorViewND<double, 2> tC(c.data(), {D, D});
        const std::array<std::size_t, 1> ax1{1};
        const std::array<std::size_t, 1> bx0{0};
        keisan::contract_nd(tA, tB, tC, ax1, bx0, 1.0, 0.0);
        EXPECT_DOUBLE_EQ(c[0], 128.0);
        EXPECT_DOUBLE_EQ(c[D * D - 1], 128.0);
        keisan::contract_nd(tA, tB, keisan::noalias(tC), ax1, bx0, 1.0, 0.5);
        EXPECT_DOUBLE_EQ(c[0], 192.0);

        // DynTensorView Arena overload (normal and noalias) + non-contiguous beta accumulation.
        keisan::WorkspaceArena arena(1024 * 1024);
        std::array<double, 12> sa_buf{};
        std::array<double, 6> sb_buf{1, 2, 3, 4, 5, 6};
        std::array<double, 4> sc_buf{1, 1, 1, 1};
        for (std::size_t i = 0; i < 6; ++i) sa_buf[i * 2] = static_cast<double>(i + 1);
        std::array<std::size_t, 2> sha{2, 3};
        std::array<std::ptrdiff_t, 2> sta{6, 2};
        std::array<std::size_t, 2> shb{3, 2};
        std::array<std::ptrdiff_t, 2> stb{2, 1};
        std::array<std::size_t, 2> shc{2, 2};
        std::array<std::ptrdiff_t, 2> stc{2, 1};
        keisan::DynTensorView<const double> dA(sa_buf.data(), sha, sta);
        keisan::DynTensorView<const double> dB(sb_buf.data(), shb, stb);
        keisan::DynTensorView<double> dC(sc_buf.data(), shc, stc);
        keisan::contract_nd(dA, dB, dC, ax1, bx0, arena, 1.0, 1.0);
        EXPECT_DOUBLE_EQ(sc_buf[0], 23.0);
        keisan::contract_nd(dA, dB, keisan::noalias(dC), ax1, bx0, arena, 1.0, 0.0);
        EXPECT_DOUBLE_EQ(sc_buf[0], 22.0);
        // Empty scratch direct path with alpha != 1, beta != 0 on DynTensorView.
        keisan::contract_nd(dA, dB, dC, ax1, bx0, 2.0, 0.5, std::span<double>{});
        EXPECT_DOUBLE_EQ(sc_buf[0], 55.0);
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    // Validation branches in validate_and_plan_contract_nd and contract_nd.
    {
        std::array<double, 6> a{1, 2, 3, 4, 5, 6};
        std::array<double, 6> b{1, 2, 3, 4, 5, 6};
        std::array<double, 4> c{};
        std::array<std::size_t, 2> sha{2, 3};
        std::array<std::ptrdiff_t, 2> sta{3, 1};
        std::array<std::size_t, 2> shb{3, 2};
        std::array<std::ptrdiff_t, 2> stb{2, 1};
        std::array<std::size_t, 2> shc{2, 2};
        std::array<std::ptrdiff_t, 2> stc{2, 1};
        keisan::DynTensorView<const double> dA(a.data(), sha, sta);
        keisan::DynTensorView<const double> dB(b.data(), shb, stb);
        keisan::DynTensorView<double> dC(c.data(), shc, stc);

        // axes length mismatch
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC, std::array<std::size_t, 1>{1}, std::array<std::size_t, 2>{0, 1}),
            std::invalid_argument
        );
        // nc > ra
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC, std::array<std::size_t, 3>{0, 1, 0}, std::array<std::size_t, 3>{0, 1, 0}),
            std::invalid_argument
        );
        // output rank mismatch
        std::array<std::size_t, 1> shc1{4};
        std::array<std::ptrdiff_t, 1> stc1{1};
        keisan::DynTensorView<double> dC1(c.data(), shc1, stc1);
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC1, std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0}),
            std::invalid_argument
        );
        // axis out of bounds
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC, std::array<std::size_t, 1>{2}, std::array<std::size_t, 1>{0}),
            std::out_of_range
        );
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC, std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{2}),
            std::out_of_range
        );
        // duplicate contracted axis
        std::array<std::size_t, 2> sh_sq{2, 2};
        std::array<std::ptrdiff_t, 2> st_sq{2, 1};
        double sc0 = 0.0;
        std::array<std::size_t, 0> sh0{};
        std::array<std::ptrdiff_t, 0> st0{};
        keisan::DynTensorView<const double> dSqA(a.data(), sh_sq, st_sq);
        keisan::DynTensorView<const double> dSqB(b.data(), sh_sq, st_sq);
        keisan::DynTensorView<double> dSc(&sc0, sh0, st0);
        EXPECT_THROW(
            keisan::contract_nd(dSqA, dSqB, dSc, std::array<std::size_t, 2>{0, 0}, std::array<std::size_t, 2>{0, 1}),
            std::invalid_argument
        );
        EXPECT_THROW(
            keisan::contract_nd(dSqA, dSqB, dSc, std::array<std::size_t, 2>{0, 1}, std::array<std::size_t, 2>{1, 1}),
            std::invalid_argument
        );
        // output shape mismatch for A and B free axes
        std::array<std::size_t, 2> shc_bad_a{1, 2};
        std::array<std::size_t, 2> shc_bad_b{2, 1};
        keisan::DynTensorView<double> dC_bad_a(c.data(), shc_bad_a, stc);
        keisan::DynTensorView<double> dC_bad_b(c.data(), shc_bad_b, stc);
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC_bad_a, std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0}),
            std::invalid_argument
        );
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC_bad_b, std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0}),
            std::invalid_argument
        );

        // Rank > 32 rejected by both normal and noalias overloads.
        std::array<std::size_t, 33> sh33{};
        std::array<std::ptrdiff_t, 33> st33{};
        sh33.fill(1);
        st33.fill(1);
        double one = 1.0;
        keisan::DynTensorView<const double> d33(&one, sh33, st33);
        EXPECT_THROW(
            keisan::contract_nd(d33, dB, dC, std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{0}),
            std::invalid_argument
        );
        EXPECT_THROW(
            keisan::contract_nd(d33, dB, keisan::noalias(dC), std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{0}),
            std::invalid_argument
        );

        // M, N, K overflow in detail::validate_and_plan_contract_nd.
        const std::size_t huge = (std::size_t{1} << 40);
        std::array<std::size_t, 4> fa_buf{}, fb_buf{};
        std::size_t om = 0, on = 0, ok = 0;
        std::array<std::size_t, 3> sh_m_ovf{huge, huge, 2};
        std::array<std::size_t, 2> sh_small{2, 2};
        std::array<std::size_t, 3> shc_m_ovf{huge, huge, 2};
        EXPECT_THROW(
            keisan::detail::validate_and_plan_contract_nd(
                sh_m_ovf, sh_small, shc_m_ovf,
                std::array<std::size_t, 1>{2}, std::array<std::size_t, 1>{0},
                fa_buf, fb_buf, om, on, ok),
            std::length_error
        );
        std::array<std::size_t, 3> sh_n_ovf{2, huge, huge};
        std::array<std::size_t, 3> shc_n_ovf{2, huge, huge};
        EXPECT_THROW(
            keisan::detail::validate_and_plan_contract_nd(
                sh_small, sh_n_ovf, shc_n_ovf,
                std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0},
                fa_buf, fb_buf, om, on, ok),
            std::length_error
        );
        EXPECT_THROW(
            keisan::detail::validate_and_plan_contract_nd(
                sh_n_ovf, sh_m_ovf, sh_small,
                std::array<std::size_t, 2>{1, 2}, std::array<std::size_t, 2>{0, 1},
                fa_buf, fb_buf, om, on, ok),
            std::length_error
        );

        // contract_nd_scratch_size overflow: K overflow returns 0; M*K overflow throws length_error.
        EXPECT_EQ(
            keisan::contract_nd_scratch_size<double>(
                sh_n_ovf, sh_m_ovf,
                std::array<std::size_t, 2>{1, 2}, std::array<std::size_t, 2>{0, 1}),
            0u
        );
        const std::size_t half = (std::size_t{1} << 33);
        std::array<std::size_t, 2> sh_mk_a{half, half};
        std::array<std::size_t, 2> sh_mk_b{half, 1};
        EXPECT_THROW(
            (void)keisan::contract_nd_scratch_size<double>(
                sh_mk_a, sh_mk_b,
                std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0}),
            std::length_error
        );

        // contract_nd_gemm_with_scratch scratch too small.
        std::array<double, 1> tiny_scratch{};
        std::array<std::size_t, 1> fa1{0}, fb1{1}, ax1{1}, bx0{0};
        EXPECT_THROW(
            keisan::detail::contract_nd_gemm_with_scratch(
                a.data(), sha, sta, b.data(), shb, stb, c.data(), shc, stc,
                ax1, bx0, fa1, fb1, 2, 2, 3, 1.0, 0.0, std::span<double>(tiny_scratch)),
            std::invalid_argument
        );

        // Overlapping C with A and with B on direct path (empty scratch).
        keisan::DynTensorView<double> dC_ov_a(a.data(), shc, stc);
        keisan::DynTensorView<double> dC_ov_b(b.data(), shc, stc);
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC_ov_a, ax1, bx0, 1.0, 0.0, std::span<double>{}),
            std::invalid_argument
        );
        EXPECT_THROW(
            keisan::contract_nd(dA, dB, dC_ov_b, ax1, bx0, 1.0, 0.0, std::span<double>{}),
            std::invalid_argument
        );
    }
#endif
}

TEST(TensorContract, Contract3dComprehensiveAndValidation) {
    KEISAN_CONTRACT(
        "tensor.contract_axis.reference",
        "tensor.contract_axis.dense_reference",
        "tensor.contract_axis.aliasing",
        "tensor.contract_axis_batched.reference",
        "tensor.contract_axis_batched.aliasing"
    );

    // Non-divisible SIMD tails + mixed types + float for X, Y, Z.
    {
        constexpr std::size_t nx = 13, ny = 5, nz = 3, od = 4;
        std::vector<double> in_d(nx * ny * nz);
        std::vector<float> in_f(nx * ny * nz);
        for (std::size_t i = 0; i < in_d.size(); ++i) {
            in_d[i] = static_cast<double>((i % 11) + 1) * 0.25;
            in_f[i] = static_cast<float>(in_d[i]);
        }
        std::vector<double> mx_d(od * nx), my_d(od * ny), mz_d(od * nz);
        std::vector<float> mx_f(od * nx), my_f(od * ny), mz_f(od * nz);
        for (std::size_t i = 0; i < mx_d.size(); ++i) { mx_d[i] = 0.5 + 0.1 * static_cast<double>(i % 7); mx_f[i] = static_cast<float>(mx_d[i]); }
        for (std::size_t i = 0; i < my_d.size(); ++i) { my_d[i] = -0.5 + 0.2 * static_cast<double>(i % 5); my_f[i] = static_cast<float>(my_d[i]); }
        for (std::size_t i = 0; i < mz_d.size(); ++i) { mz_d[i] = 1.0 - 0.3 * static_cast<double>(i % 3); mz_f[i] = static_cast<float>(mz_d[i]); }

        // float same-type SIMD with tails
        std::vector<float> ox_f(od * ny * nz), oy_f(nx * od * nz), oz_f(nx * ny * od);
        contract_axis_rectangular<Axis::X>(std::span<const float>(mx_f), std::span<const float>(in_f), std::span<float>(ox_f), od, nx, ny, nz);
        contract_axis_rectangular<Axis::Y>(std::span<const float>(my_f), std::span<const float>(in_f), std::span<float>(oy_f), od, nx, ny, nz);
        contract_axis_rectangular<Axis::Z>(std::span<const float>(mz_f), std::span<const float>(in_f), std::span<float>(oz_f), od, nx, ny, nz);

        std::vector<float> rx_f(od * ny * nz), ry_f(nx * od * nz), rz_f(nx * ny * od);
        ref_contract_axis(mx_f.data(), od, nx, in_f.data(), nx, ny, nz, Axis::X, rx_f.data());
        ref_contract_axis(my_f.data(), od, ny, in_f.data(), nx, ny, nz, Axis::Y, ry_f.data());
        ref_contract_axis(mz_f.data(), od, nz, in_f.data(), nx, ny, nz, Axis::Z, rz_f.data());
        for (std::size_t i = 0; i < ox_f.size(); ++i) EXPECT_NEAR(ox_f[i], rx_f[i], 1e-4f);
        for (std::size_t i = 0; i < oy_f.size(); ++i) EXPECT_NEAR(oy_f[i], ry_f[i], 1e-4f);
        for (std::size_t i = 0; i < oz_f.size(); ++i) EXPECT_NEAR(oz_f[i], rz_f[i], 1e-4f);

        // Mixed-type (float mat, double in -> double out) hits scalar unrolled fallback.
        std::vector<double> ox_m(od * ny * nz), oy_m(nx * od * nz), oz_m(nx * ny * od);
        contract_axis_rectangular<Axis::X>(mx_f.data(), in_d.data(), ox_m.data(), od, nx, ny, nz);
        contract_axis_rectangular<Axis::Y>(my_f.data(), in_d.data(), oy_m.data(), od, nx, ny, nz);
        contract_axis_rectangular<Axis::Z>(mz_f.data(), in_d.data(), oz_m.data(), od, nx, ny, nz);
        for (std::size_t i = 0; i < ox_m.size(); ++i) EXPECT_NEAR(ox_m[i], static_cast<double>(rx_f[i]), 1e-4);
        for (std::size_t i = 0; i < oy_m.size(); ++i) EXPECT_NEAR(oy_m[i], static_cast<double>(ry_f[i]), 1e-4);
        for (std::size_t i = 0; i < oz_m.size(); ++i) EXPECT_NEAR(oz_m[i], static_cast<double>(rz_f[i]), 1e-4);

        // StaticNx/StaticNy <= 8 hits scale_slice<StaticLen> / axpy_slice<StaticLen>.
        std::array<double, 4> m2{2.0, -1.0, 1.0, 3.0};
        std::array<double, 16> in_s{};
        in_s.fill(1.0);
        std::array<double, 16> out_s{};
        keisan::detail::contract_axis_rect_noalias<Axis::Y, 2, 2, 4, 2, 2>(m2.data(), in_s.data(), out_s.data(), 2, 4, 2, 2);
        EXPECT_DOUBLE_EQ(out_s[0], 1.0);
        EXPECT_DOUBLE_EQ(out_s[4], 4.0);
        keisan::detail::contract_axis_rect_noalias<Axis::Z, 2, 2, 2, 2, 2>(m2.data(), in_s.data(), out_s.data(), 2, 2, 2, 2);
        EXPECT_DOUBLE_EQ(out_s[0], 1.0);
        EXPECT_DOUBLE_EQ(out_s[4], 4.0);
    }

    // Span overloads (square & rectangular), zero extents, and mixed-type placement-new aliasing.
    {
        std::array<double, 8> in{1, 2, 3, 4, 5, 6, 7, 8};
        std::array<double, 8> out{};
        std::array<double, 4> mat{1, 2, 3, 4};
        contract_axis<Axis::X>(std::span<const double>(mat), std::span<const double>(in), std::span<double>(out), 2, 2, 2);
        contract_axis<Axis::X>(std::span<const double>(mat), std::span<const double>(in), std::span<double>(out), 0, 2, 2);
        contract_axis_rectangular<Axis::X>(std::span<const double>(mat), std::span<const double>(in), std::span<double>(out), 2, 2, 0, 2);
        EXPECT_DOUBLE_EQ(out[0], 5.0);

        // Mixed-type aliased using signed char / unsigned char (strict-aliasing legal).
        std::array<signed char, 8> sc_buf{1, 2, 3, 4, 1, 2, 3, 4};
        std::array<double, 4> md{1.0, 2.0, 3.0, 4.0};
        auto* uc_ptr = reinterpret_cast<unsigned char*>(sc_buf.data());
        contract_axis_rectangular<Axis::X>(md.data(), sc_buf.data(), uc_ptr, 2, 2, 2, 2);
        EXPECT_EQ(uc_ptr[0], 5u);
        EXPECT_EQ(uc_ptr[1], 11u);
    }

    // Batched span overloads, zero extents, WorkspaceArena overload (large non-in-place-stack alias), and OpenMP.
    {
        constexpr std::size_t B = 64, nx = 4, ny = 4, nz = 8; // out_elem = 128, total_out = 8192
        std::vector<double> mat(nx * nx, 0.25);
        for (std::size_t i = 0; i < nx; ++i) mat[i * nx + i] = 1.0;
        std::vector<double> mat_z(nz * nz, 0.25);
        for (std::size_t i = 0; i < nz; ++i) mat_z[i * nz + i] = 1.0;
        std::vector<double> in(B * nx * ny * nz, 1.0);
        std::vector<double> out(B * nx * ny * nz, 0.0);

        contract_axis_batched<Axis::Y>(std::span<const double>(mat), std::span<const double>(in), std::span<double>(out), nx, ny, nz, B);
        EXPECT_NEAR(out[0], 1.75, 1e-12);
        contract_axis_batched<Axis::Z>(std::span<const double>(mat_z), std::span<const double>(in), std::span<double>(out), nz, nx, ny, nz, B);
        EXPECT_NEAR(out[0], 2.75, 1e-12);
        contract_axis_batched<Axis::X>(mat.data(), in.data(), out.data(), nx, ny, nz, 0);
        contract_axis_batched<Axis::X>(std::span<const double>(mat), std::span<const double>(in), std::span<double>(out), nx, ny, nz, 0);
        contract_axis_batched<Axis::X>(std::span<const double>(mat), std::span<const double>(in), std::span<double>(out), nx, nx, ny, nz, 0);

        // WorkspaceArena overload: large partial overlap triggers arena scratch allocation.
        keisan::WorkspaceArena arena(1024 * 1024);
        std::vector<double> partial_buf(B * nx * ny * nz + 4, 1.0);
        contract_axis_batched<Axis::X>(mat.data(), partial_buf.data(), partial_buf.data() + 1, nx, ny, nz, B, arena);
        EXPECT_NEAR(partial_buf[1], 1.75, 1e-12);
        // WorkspaceArena overload zero extent and small non-aliased.
        contract_axis_batched<Axis::X>(mat.data(), in.data(), out.data(), nx, ny, nz, 0, arena);
        contract_axis_batched<Axis::X>(mat.data(), in.data(), out.data(), nx, ny, nz, 2, arena);

        // Explicit scratch for large partial overlap.
        std::vector<double> scratch(B * nx * ny * nz, 0.0);
        std::vector<double> partial_buf2(B * nx * ny * nz + 4, 1.0);
        contract_axis_batched<Axis::X>(mat.data(), partial_buf2.data(), partial_buf2.data() + 1, nx, ny, nz, B, std::span<double>(scratch));
        EXPECT_NEAR(partial_buf2[1], 1.75, 1e-12);
    }

#if !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::array<double, 4> m4{1, 0, 0, 1};
        std::array<double, 2> m_short{1, 2};
        std::array<double, 8> t8{1, 2, 3, 4, 5, 6, 7, 8};
        std::array<double, 4> t_short{};
        EXPECT_THROW(
            contract_axis_rectangular<Axis::X>(std::span<const double>(m_short), std::span<const double>(t8), std::span<double>(t8), 2, 2, 2, 2),
            std::invalid_argument
        );
        EXPECT_THROW(
            contract_axis<Axis::X>(std::span<const double>(m4), std::span<const double>(t_short), std::span<double>(t8), 2, 2, 2),
            std::invalid_argument
        );
        EXPECT_THROW(
            contract_axis_batched<Axis::X>(std::span<const double>(m_short), std::span<const double>(t8), std::span<double>(t8), 2, 2, 2, 2, 1),
            std::invalid_argument
        );
        EXPECT_THROW(
            contract_axis_batched<Axis::X>(std::span<const double>(m4), std::span<const double>(t8), std::span<double>(t_short), 2, 2, 2, 1),
            std::invalid_argument
        );
        const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
        EXPECT_THROW(
            contract_axis<Axis::X>(std::span<const double>(m4), std::span<const double>(t8), std::span<double>(t8), huge, 4, 1),
            std::length_error
        );
        EXPECT_THROW(
            contract_axis_batched<Axis::X>(std::span<const double>(m4), std::span<const double>(t8), std::span<double>(t8), 2, 2, 2, huge),
            std::length_error
        );
    }
#endif
#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::array<double, 4> m4{1, 0, 0, 1};
        std::array<double, 8> t8{};
        EXPECT_THROW(
            (contract_axis_rectangular<Axis::Y, 2, 2>(m4.data(), t8.data(), t8.data(), 2, 2, 3, 2)),
            std::invalid_argument
        );
        EXPECT_THROW(
            (contract_axis_rectangular<Axis::Z, 2, 2>(m4.data(), t8.data(), t8.data(), 2, 2, 2, 3)),
            std::invalid_argument
        );
        EXPECT_THROW(
            (contract_axis_batched<Axis::X, 2, 2>(m4.data(), t8.data(), t8.data(), 2, 3, 2, 2, 1)),
            std::invalid_argument
        );
        EXPECT_THROW(
            (contract_axis_rectangular<Axis::X>(static_cast<const double*>(nullptr), t8.data(), t8.data(), 2, 2, 2, 2)),
            std::invalid_argument
        );
    }
#endif
}

TEST(TensorContract, MatvecComprehensiveAndValidation) {
    KEISAN_CONTRACT(
        "tensor.matvec.reference",
        "tensor.matvec.dense_reference",
        "tensor.matvec.static_extent",
        "tensor.matvec.mixed_types",
        "tensor.matvec.zero_extent",
        "tensor.matvec.aliasing"
    );

    // Hit 8-row block, 4-row block, 3-row remainder, 2*W, W, and scalar tails for double and float.
    for (std::size_t rows : {std::size_t{11}, std::size_t{12}}) {
        constexpr std::size_t cols = 23;
        std::vector<double> Ad(rows * cols), xd(cols), yd(rows), yd_ref(rows);
        std::vector<float> Af(rows * cols), xf(cols), yf(rows), yf_ref(rows);
        for (std::size_t i = 0; i < Ad.size(); ++i) { Ad[i] = static_cast<double>((i % 13) - 6) * 0.25; Af[i] = static_cast<float>(Ad[i]); }
        for (std::size_t i = 0; i < cols; ++i) { xd[i] = static_cast<double>((i % 7) - 3) * 0.5; xf[i] = static_cast<float>(xd[i]); }
        matvec(Ad.data(), xd.data(), yd.data(), rows, cols);
        matvec(Af.data(), xf.data(), yf.data(), rows, cols);
        ref_matvec(Ad.data(), rows, cols, xd.data(), yd_ref.data(), false);
        ref_matvec(Af.data(), rows, cols, xf.data(), yf_ref.data(), false);
        for (std::size_t r = 0; r < rows; ++r) {
            EXPECT_TRUE(keisan_test::approx_equal(yd[r], yd_ref[r], 1e-12, 1e-12));
            EXPECT_TRUE(keisan_test::approx_equal(static_cast<double>(yf[r]), static_cast<double>(yf_ref[r]), 1e-4, 1e-4));
        }

        // Mixed-type matvec with cols > 4 hits 4x unroll + tail.
        std::vector<double> ym(rows);
        matvec(Af.data(), xd.data(), ym.data(), rows, cols);
        for (std::size_t r = 0; r < rows; ++r) {
            EXPECT_TRUE(keisan_test::approx_equal(ym[r], yd_ref[r], 1e-4, 1e-4));
        }
    }

    // Parallel matvec path (rows >= 128 && rows * cols >= 1<<18).
    {
        constexpr std::size_t rows = 256, cols = 1025;
        std::vector<double> A(rows * cols, 0.5);
        std::vector<double> x(cols, 2.0);
        std::vector<double> y(rows, 0.0);
        matvec(A.data(), x.data(), y.data(), rows, cols);
        EXPECT_DOUBLE_EQ(y[0], 1025.0);
        EXPECT_DOUBLE_EQ(y[rows - 1], 1025.0);
    }

    // matvec_transposed: rows <= 64 (4*W, r+4, r tail, W, scalar c tail) & rows > 64 (BC=1024 tiling).
    {
        constexpr std::size_t rows = 10, cols = 45;
        std::vector<float> Af(rows * cols), xf(rows), yf(cols), yf_ref(cols);
        std::vector<double> xd(rows), ym(cols);
        for (std::size_t i = 0; i < Af.size(); ++i) Af[i] = static_cast<float>((i % 9) - 4) * 0.25f;
        for (std::size_t r = 0; r < rows; ++r) { xf[r] = static_cast<float>(r + 1) * 0.5f; xd[r] = static_cast<double>(xf[r]); }
        matvec_transposed(Af.data(), xf.data(), yf.data(), rows, cols);
        ref_matvec(Af.data(), rows, cols, xf.data(), yf_ref.data(), true);
        for (std::size_t c = 0; c < cols; ++c) EXPECT_NEAR(yf[c], yf_ref[c], 1e-4f);

        // Mixed-type matvec_transposed hits non-SIMD fallback.
        matvec_transposed(Af.data(), xd.data(), ym.data(), rows, cols);
        for (std::size_t c = 0; c < cols; ++c) EXPECT_NEAR(ym[c], static_cast<double>(yf_ref[c]), 1e-4);

        // Large rows > 64, cols > 1024 (BC tiling + 2*W + W + scalar tail + r tail).
        constexpr std::size_t lr = 69, lc = 1037;
        std::vector<double> lA(lr * lc, 0.25);
        std::vector<double> lx(lr, 4.0);
        std::vector<double> ly(lc, 0.0);
        matvec_transposed(lA.data(), lx.data(), ly.data(), lr, lc);
        EXPECT_DOUBLE_EQ(ly[0], 69.0);
        EXPECT_DOUBLE_EQ(ly[lc - 1], 69.0);
    }

    // Static > 8 cols, zero-extent static, static aliasing, and fixed-extent span dispatch.
    {
        constexpr std::size_t R = 2, C = 13;
        std::array<double, R * C> A{};
        std::array<double, C> x{};
        for (std::size_t i = 0; i < A.size(); ++i) A[i] = 1.0;
        for (std::size_t i = 0; i < C; ++i) x[i] = static_cast<double>(i + 1);
        std::array<double, R> y{};
        std::array<double, C> yt{};
        matvec_static<R, C>(std::span<const double, R * C>(A), std::span<const double, C>(x), std::span<double, R>(y));
        EXPECT_DOUBLE_EQ(y[0], 91.0);
        matvec_transposed_static<R, C>(std::span<const double, R * C>(A), std::span<const double, R>(y), std::span<double, C>(yt));
        EXPECT_DOUBLE_EQ(yt[0], 182.0);

        // Fixed-extent span dispatch through matvec / matvec_transposed.
        matvec(std::span<const double, R * C>(A), std::span<const double, C>(x), std::span<double, R>(y), R, C);
        EXPECT_DOUBLE_EQ(y[1], 91.0);
        matvec_transposed(std::span<const double, R * C>(A), std::span<const double, R>(y), std::span<double, C>(yt), R, C);
        EXPECT_DOUBLE_EQ(yt[C - 1], 182.0);

        // Static zero extents.
        matvec_static<0, 3>(static_cast<const double*>(nullptr), x.data(), static_cast<double*>(nullptr));
        matvec_transposed_static<3, 0>(static_cast<const double*>(nullptr), y.data(), static_cast<double*>(nullptr));

        // Static aliasing & transposed aliasing.
        std::array<double, 9> sq{2, 1, 0, 1, 3, 1, 0, 1, 4};
        std::array<double, 3> v{1, 2, 3};
        std::array<double, 3> ref{};
        ref_matvec(sq.data(), 3, 3, v.data(), ref.data(), false);
        matvec_static<3, 3>(sq.data(), v.data(), v.data());
        for (std::size_t i = 0; i < 3; ++i) EXPECT_DOUBLE_EQ(v[i], ref[i]);
        std::array<double, 3> vt{1, 2, 3};
        ref_matvec(sq.data(), 3, 3, vt.data(), ref.data(), true);
        matvec_transposed_static<3, 3>(sq.data(), vt.data(), vt.data());
        for (std::size_t i = 0; i < 3; ++i) EXPECT_DOUBLE_EQ(vt[i], ref[i]);

        // Output aliasing matrix.
        std::array<double, 4> m_alias{1, 2, 3, 4};
        std::array<double, 2> x2{1, 1};
        matvec_transposed(m_alias.data(), x2.data(), m_alias.data(), 2, 2);
        EXPECT_DOUBLE_EQ(m_alias[0], 4.0);
        EXPECT_DOUBLE_EQ(m_alias[1], 6.0);
    }

#if !defined(KEISAN_STRICT_ZERO_MALLOC)
    // Large aliased matvec / matvec_transposed (> 128 stack cap) without explicit scratch.
    // Run via a non-inlined helper so GCC 15 does not conflate vector bounds across test blocks.
    struct LargeAliasedMatvecHelper {
        static KEISAN_NOINLINE void run() {
            constexpr std::size_t N = 140;
            std::vector<double> A(N * N, 0.0);
            std::vector<double> v(N, 2.0);
            for (std::size_t i = 0; i < N; ++i) A[i * N + i] = 3.0;
            matvec(A.data(), v.data(), v.data(), N, N);
            EXPECT_DOUBLE_EQ(v[0], 6.0);
            matvec_transposed(A.data(), v.data(), v.data(), N, N);
            EXPECT_DOUBLE_EQ(v[N - 1], 18.0);
        }
    };
    LargeAliasedMatvecHelper::run();
#endif

#if !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::array<double, 4> A{1, 2, 3, 4};
        std::array<double, 2> x{1, 1};
        std::array<double, 1> short_y{};
        EXPECT_THROW(
            matvec(std::span<const double>(A), std::span<const double>(x), std::span<double>(short_y), 2, 2),
            std::invalid_argument
        );
        EXPECT_THROW(
            matvec_transposed(std::span<const double>(A), std::span<const double>(x), std::span<double>(short_y), 2, 2),
            std::invalid_argument
        );
        EXPECT_THROW(
            (matvec_static<2, 2>(std::span<const double>(A), std::span<const double>(x), std::span<double>(short_y))),
            std::invalid_argument
        );
        EXPECT_THROW(
            (matvec_transposed_static<2, 2>(std::span<const double>(A), std::span<const double>(x), std::span<double>(short_y))),
            std::invalid_argument
        );
        const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
        EXPECT_THROW(
            matvec(std::span<const double>(A), std::span<const double>(x), std::span<double>(short_y), huge, 4),
            std::length_error
        );
        EXPECT_THROW(
            matvec_transposed(std::span<const double>(A), std::span<const double>(x), std::span<double>(short_y), huge, 4),
            std::length_error
        );
    }
#endif
}

TEST(TensorContract, BatchedSoaWorkspaceAndEdgePaths) {
    KEISAN_CONTRACT(
        "tensor.batched_soa.lu_accuracy",
        "tensor.batched_soa.solve_accuracy",
        "tensor.batched_soa.overloads",
        "tensor.batched_soa.singularity"
    );

    // BatchSolveResult::operator bool and SoaBatchView constructors / accessors.
    {
        BatchSolveResult ok_res{true, 0};
        BatchSolveResult fail_res{false, 3};
        EXPECT_TRUE(static_cast<bool>(ok_res));
        EXPECT_FALSE(static_cast<bool>(fail_res));

        SoaBatchView<double, 2> empty_view;
        EXPECT_EQ(empty_view.batch_size(), 0u);
        EXPECT_EQ(empty_view.data(), nullptr);

        std::array<double, 12> strided_buf{};
        SoaBatchView<double, 2> strided(strided_buf.data(), 3, 6);
        EXPECT_EQ(strided.component_stride(), 6u);
        strided[1][2] = 42.0;
        SoaBatchView<const double, 2> cview(strided);
        EXPECT_DOUBLE_EQ(cview.component(1)[2], 42.0);
    }

    // SoaLuWorkspace constructors, required_bytes (N=1, N=3, PivotIndexT alignment > T), and overloads.
    {
        using Ws1 = SoaLuWorkspace<1, double>;
        Ws1 ws1_default;
        EXPECT_EQ(ws1_default.batch_size(), 0u);
        EXPECT_EQ(Ws1::required_bytes(4), 4u * sizeof(double));
        alignas(64) std::array<std::byte, 64> arena1{};
        Ws1 ws1_arena(std::span<std::byte>(arena1), 4);
        EXPECT_EQ(ws1_arena.batch_size(), 4u);
        Ws1 ws1_zero(std::span<std::byte>{}, 0);
        EXPECT_EQ(ws1_zero.batch_size(), 0u);

        using WsF = SoaLuWorkspace<3, float, std::size_t>;
        EXPECT_GE(WsF::required_bytes(5), WsF::required_lu_elements(5) * sizeof(float) + WsF::required_pivot_elements(5) * sizeof(std::size_t));

        constexpr std::size_t N = 3, B = 5;
        std::array<double, N * N * B> m_buf{};
        std::array<double, N * B> r_buf{}, s_buf{};
        for (std::size_t b = 0; b < B; ++b) {
            for (std::size_t r = 0; r < N; ++r) {
                m_buf[(r * N + r) * B + b] = 3.0 + static_cast<double>(r);
                r_buf[r * B + b] = 6.0;
            }
        }

        const std::size_t bytes = SoaLuWorkspace<N, double>::required_bytes(B);
        alignas(64) std::array<std::byte, 1024> ws_bytes{};
        ASSERT_LE(bytes, ws_bytes.size());
        SoaLuWorkspace<N, double> ws(std::span<std::byte>(ws_bytes.data(), bytes), B);
        SoaBatchView<const double, N * N> m_view(m_buf.data(), B);
        SoaBatchView<const double, N> r_view(r_buf.data(), B);
        SoaBatchView<double, N> s_view(s_buf.data(), B);

        const BatchSolveResult lu_ok = try_lu_factor_batched_soa<N, double>(m_view, ws);
        ASSERT_TRUE(static_cast<bool>(lu_ok));
        keisan::lu_factor_batched_soa<N, double>(m_view, ws);
        const SoaLuWorkspace<N, double>& cws = ws;
        lu_solve_batched_soa<N, double>(cws, r_view, s_view);
        for (std::size_t b = 0; b < B; ++b) {
            EXPECT_NEAR(s_view.component(0)[b], 2.0, 1e-12);
            EXPECT_NEAR(s_view.component(1)[b], 1.5, 1e-12);
            EXPECT_NEAR(s_view.component(2)[b], 1.2, 1e-12);
        }

        // Raw-ptr, strided, and span constructors + span overloads for lu_factor / lu_solve / try_solve.
        std::vector<double> lu_buf(N * N * B, 0.0);
        std::vector<std::uint8_t> piv_buf((N - 1) * B, 0);
        SoaLuWorkspace<N, double> ws_strided(lu_buf.data(), piv_buf.data(), B, B, B);
        SoaLuWorkspace<N, double> ws_span(std::span<double>(lu_buf), std::span<std::uint8_t>(piv_buf), B);
        EXPECT_EQ(ws_strided.batch_size(), B);
        EXPECT_EQ(ws_span.batch_size(), B);

        std::array<const double*, N * N> m_ptrs{};
        std::array<double*, N * N> lu_ptrs{};
        std::array<const double*, N * N> lu_cptrs{};
        std::array<std::uint8_t*, N - 1> piv_ptrs{};
        std::array<const std::uint8_t*, N - 1> piv_cptrs{};
        std::array<const double*, N> r_ptrs{};
        std::array<double*, N> s_ptrs{};
        for (std::size_t k = 0; k < N * N; ++k) {
            m_ptrs[k] = m_buf.data() + k * B;
            lu_ptrs[k] = lu_buf.data() + k * B;
            lu_cptrs[k] = lu_buf.data() + k * B;
        }
        for (std::size_t i = 0; i < N - 1; ++i) {
            piv_ptrs[i] = piv_buf.data() + i * B;
            piv_cptrs[i] = piv_buf.data() + i * B;
        }
        for (std::size_t i = 0; i < N; ++i) {
            r_ptrs[i] = r_buf.data() + i * B;
            s_ptrs[i] = s_buf.data() + i * B;
        }
        const BatchSolveResult try_s = try_solve_batched_soa<N>(std::span(m_ptrs), std::span(r_ptrs), std::span(s_ptrs), B);
        EXPECT_TRUE(try_s.ok);
        const BatchSolveResult try_lu = try_lu_factor_batched_soa<N>(std::span(m_ptrs), std::span(lu_ptrs), std::span(piv_ptrs), B);
        EXPECT_TRUE(try_lu.ok);
        keisan::lu_factor_batched_soa<N>(std::span(m_ptrs), std::span(lu_ptrs), std::span(piv_ptrs), B);
        lu_solve_batched_soa<N>(std::span(lu_cptrs), std::span(piv_cptrs), std::span(r_ptrs), std::span(s_ptrs), B);
        lu_solve_batched_soa<N, double>(lu_cptrs.data(), piv_cptrs.data(), r_ptrs.data(), s_ptrs.data(), B);
    }

    // N = 6 exercises the N >= 6 back-substitution branch in solve_batched_soa_scalar_elem.
    verify_batched_solve_case<double, 6>(9, 1e-9);

    // OpenMP parallel path (batch_size >= 256) with valid and singular lanes (SIMD + tail).
    {
        constexpr std::size_t N = 2, B = 260;
        std::vector<double> m_buf(N * N * B, 0.0), r_buf(N * B, 2.0), s_buf(N * B, 0.0);
        std::vector<double> lu_buf(N * N * B, 0.0);
        std::vector<std::uint8_t> piv_buf(B, 0);
        for (std::size_t b = 0; b < B; ++b) {
            m_buf[0 * B + b] = 2.0;
            m_buf[3 * B + b] = 4.0;
        }
        SoaBatchView<const double, N * N> m_v(m_buf.data(), B);
        SoaBatchView<const double, N> r_v(r_buf.data(), B);
        SoaBatchView<double, N> s_v(s_buf.data(), B);
        SoaBatchView<double, N * N> lu_v(lu_buf.data(), B);
        SoaBatchView<std::uint8_t, 1> piv_v(piv_buf.data(), B);

        EXPECT_TRUE((try_solve_batched_soa<N, double>(m_v, r_v, s_v).ok));
        EXPECT_TRUE((try_lu_factor_batched_soa<N, double>(m_v, lu_v, piv_v).ok));
        lu_solve_batched_soa<N, double>(
            SoaBatchView<const double, N * N>(lu_v),
            SoaBatchView<const std::uint8_t, 1>(piv_v),
            r_v, s_v);
        EXPECT_DOUBLE_EQ(s_v.component(0)[259], 1.0);
        EXPECT_DOUBLE_EQ(s_v.component(1)[259], 0.5);

        // Singular in SIMD chunk and scalar tail.
        m_buf[0 * B + 12] = 0.0;
        m_buf[3 * B + 12] = 0.0;
        m_buf[0 * B + 259] = 0.0;
        m_buf[3 * B + 259] = 0.0;
        const BatchSolveResult fail_s = try_solve_batched_soa<N, double>(m_v, r_v, s_v);
        EXPECT_FALSE(fail_s.ok);
        EXPECT_EQ(fail_s.failed_batch_index, 12u);
        const BatchSolveResult fail_lu = try_lu_factor_batched_soa<N, double>(m_v, lu_v, piv_v);
        EXPECT_FALSE(fail_lu.ok);
        EXPECT_EQ(fail_lu.failed_batch_index, 12u);
    }

    // Scalar non-finite (NaN) and SIMD NaN pivot + float subnormal paths.
    {
        constexpr std::size_t N = 2;
        std::array<double, 4> m_nan{std::numeric_limits<double>::quiet_NaN(), 0.0, 2.0, 1.0};
        std::array<double, 2> r1{1.0, 1.0}, s1{};
        std::array<double, 4> lu1{};
        std::array<std::uint8_t, 1> piv1{};
        SoaBatchView<const double, 4> m1_v(m_nan.data(), 1);
        SoaBatchView<const double, 2> r1_v(r1.data(), 1);
        SoaBatchView<double, 2> s1_v(s1.data(), 1);
        SoaBatchView<double, 4> lu1_v(lu1.data(), 1);
        SoaBatchView<std::uint8_t, 1> piv1_v(piv1.data(), 1);
        EXPECT_FALSE((try_solve_batched_soa<N, double>(m1_v, r1_v, s1_v).ok));
        EXPECT_FALSE((try_lu_factor_batched_soa<N, double>(m1_v, lu1_v, piv1_v).ok));

        constexpr std::size_t B = 8;
        std::array<float, 4 * B> mf{};
        std::array<float, 2 * B> rf{}, sf{};
        std::array<float, 4 * B> luf{};
        std::array<std::uint8_t, B> pivf{};
        for (std::size_t b = 0; b < B; ++b) {
            mf[0 * B + b] = 2.0f;
            mf[3 * B + b] = 2.0f;
            rf[0 * B + b] = 4.0f;
            rf[1 * B + b] = 4.0f;
        }
        mf[0 * B + 2] = std::numeric_limits<float>::denorm_min();
        mf[3 * B + 2] = std::numeric_limits<float>::denorm_min();
        rf[0 * B + 2] = std::numeric_limits<float>::denorm_min();
        rf[1 * B + 2] = std::numeric_limits<float>::denorm_min();
        EXPECT_TRUE((try_solve_batched_soa<N, float>(
            SoaBatchView<const float, 4>(mf.data(), B),
            SoaBatchView<const float, 2>(rf.data(), B),
            SoaBatchView<float, 2>(sf.data(), B)).ok));
        mf[0 * B + 3] = std::numeric_limits<float>::quiet_NaN();
        EXPECT_FALSE((try_lu_factor_batched_soa<N, float>(
            SoaBatchView<const float, 4>(mf.data(), B),
            SoaBatchView<float, 4>(luf.data(), B),
            SoaBatchView<std::uint8_t, 1>(pivf.data(), B)).ok));
    }

#if !defined(KEISAN_NO_EXCEPTIONS)
    {
        EXPECT_THROW(
            (void)(SoaLuWorkspace<2, double>::required_bytes(std::numeric_limits<std::size_t>::max())),
            std::length_error
        );
        std::array<double, 4> z{};
        std::array<const double*, 1> short_m{z.data()};
        std::array<const double*, 2> ok_r{z.data(), z.data()};
        std::array<double*, 2> ok_s{z.data(), z.data()};
        std::array<double*, 4> ok_lu{z.data(), z.data(), z.data(), z.data()};
        std::array<const double*, 4> ok_clu{z.data(), z.data(), z.data(), z.data()};
        std::array<std::uint8_t, 1> piv{};
        std::array<std::uint8_t*, 1> ok_piv{piv.data()};
        std::array<const std::uint8_t*, 1> ok_cpiv{piv.data()};
        std::array<std::uint8_t*, 0> short_piv{};
        EXPECT_THROW(
            (void)try_solve_batched_soa<2>(std::span(short_m), std::span(ok_r), std::span(ok_s), 1),
            std::invalid_argument
        );
        EXPECT_THROW(
            (void)try_lu_factor_batched_soa<2>(std::span(ok_clu), std::span(ok_lu), std::span(short_piv), 1),
            std::invalid_argument
        );
        EXPECT_THROW(
            keisan::lu_factor_batched_soa<2>(std::span(ok_clu), std::span(ok_lu), std::span(short_piv), 1),
            std::invalid_argument
        );
        EXPECT_THROW(
            lu_solve_batched_soa<2>(std::span(ok_clu), std::span(ok_cpiv), std::span(ok_r), std::span(ok_s).first(1), 1),
            std::invalid_argument
        );
        // Singular throw formatting at index 0.
        SoaBatchView<const double, 4> sing_v(z.data(), 1);
        SoaBatchView<double, 4> lu_v(z.data(), 1);
        SoaBatchView<std::uint8_t, 1> piv_v(piv.data(), 1);
        EXPECT_THROW((keisan::lu_factor_batched_soa<2, double>(sing_v, lu_v, piv_v)), std::runtime_error);
        EXPECT_THROW(
            (keisan::lu_factor_batched_soa<2, double>(ok_clu.data(), ok_lu.data(), ok_piv.data(), 1)),
            std::runtime_error
        );
        EXPECT_THROW(
            (solve_batched_soa<2, double>(ok_clu.data(), ok_r.data(), ok_s.data(), 1)),
            std::runtime_error
        );
    }
#endif
#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::array<double, 4> d{};
        EXPECT_THROW((SoaBatchView<double, 2>(static_cast<double*>(nullptr), 1)), std::invalid_argument);
        EXPECT_THROW((SoaBatchView<double, 2>(static_cast<double*>(nullptr), 1, 1)), std::invalid_argument);
        EXPECT_THROW((SoaBatchView<double, 2>(d.data(), 2, 1)), std::invalid_argument);
        EXPECT_THROW((SoaBatchView<double, 2>(std::span<double>(d), std::numeric_limits<std::size_t>::max())), std::length_error);
        EXPECT_THROW((SoaBatchView<double, 2>(std::span<double>(d).first(2), 2)), std::invalid_argument);

        SoaBatchView<double, 4> lu_v1(d.data(), 1);
        SoaBatchView<std::uint8_t, 1> piv_v0(nullptr, 0);
        EXPECT_THROW((SoaLuWorkspace<2, double>(lu_v1, piv_v0)), std::invalid_argument);

        alignas(64) std::array<std::byte, 64> raw{};
        EXPECT_THROW((SoaLuWorkspace<2, double>(std::span<std::byte>(raw).first(4), 1)), std::invalid_argument);
        EXPECT_THROW((SoaLuWorkspace<2, double>(std::span<std::byte>(raw).subspan(1), 1)), std::invalid_argument);
    }
#endif
}

TEST(TensorContract, GatherScatterAndTransposeEdgePaths) {
    KEISAN_CONTRACT(
        "tensor.broadcast.reference",
        "tensor.gather_scatter.reference",
        "tensor.transpose.reference",
        "tensor.transpose.aliasing"
    );

    // broadcast_multiply: float SIMD + tail, std::span overload, mixed scalar, integer.
    {
        std::array<float, 13> xf{};
        for (std::size_t i = 0; i < xf.size(); ++i) xf[i] = static_cast<float>(i + 1);
        broadcast_multiply(std::span<float>(xf), 2.0f);
        EXPECT_FLOAT_EQ(xf[12], 26.0f);
        broadcast_multiply(std::span<float>(xf), 0.5);
        EXPECT_FLOAT_EQ(xf[12], 13.0f);

        std::array<int, 5> xi{1, 2, 3, 4, 5};
        broadcast_multiply(xi.data(), xi.size(), 3);
        EXPECT_EQ(xi[4], 15);
    }

    // gather / scatter_add: zero count, mixed-type spans, src overlap, idx overlap, both overlapping.
    {
        gather(static_cast<double*>(nullptr), static_cast<const double*>(nullptr), static_cast<const std::size_t*>(nullptr), 0);
        scatter_add(static_cast<double*>(nullptr), static_cast<const double*>(nullptr), static_cast<const std::size_t*>(nullptr), 0);

        std::array<float, 4> src_f{1.0f, 2.0f, 3.0f, 4.0f};
        std::array<double, 4> dst_d{};
        std::array<std::size_t, 4> idx{3, 0, 2, 1};
        gather(std::span<double>(dst_d), std::span<const float>(src_f), std::span<const std::size_t>(idx));
        EXPECT_DOUBLE_EQ(dst_d[0], 4.0);
        EXPECT_DOUBLE_EQ(dst_d[3], 2.0);
        scatter_add(std::span<double>(dst_d), std::span<const float>(src_f), std::span<const std::size_t>(idx));
        EXPECT_DOUBLE_EQ(dst_d[0], 6.0);

        // gather with dst == src (aliasing).
        std::array<double, 5> g_alias{10, 20, 30, 40, 50};
        std::array<std::size_t, 5> rev{4, 3, 2, 1, 0};
        gather(g_alias.data(), g_alias.data(), rev.data(), rev.size());
        EXPECT_DOUBLE_EQ(g_alias[0], 50.0);
        EXPECT_DOUBLE_EQ(g_alias[4], 10.0);

        // gather with dst == indices (std::size_t, UB-free).
        std::array<std::size_t, 4> src_u{100, 200, 300, 400};
        std::array<std::size_t, 4> g_idx_alias{3, 1, 0, 2};
        gather(std::span<std::size_t>(g_idx_alias), std::span<const std::size_t>(src_u), std::span<const std::size_t>(g_idx_alias));
        EXPECT_EQ(g_idx_alias[0], 400u);
        EXPECT_EQ(g_idx_alias[3], 300u);

        // scatter_add with src == dst, idx == dst, and all three overlapping.
        std::array<double, 5> sa_src{1, 2, 3, 4, 5};
        scatter_add(sa_src.data(), sa_src.data(), rev.data(), rev.size());
        for (double v : sa_src) EXPECT_DOUBLE_EQ(v, 6.0);

        std::array<std::size_t, 5> sa_idx{1, 2, 0, 4, 3};
        std::array<std::size_t, 5> sa_vals{10, 20, 30, 40, 50};
        scatter_add(sa_idx.data(), sa_vals.data(), sa_idx.data(), sa_idx.size());
        EXPECT_EQ(sa_idx[0], 31u);
        EXPECT_EQ(sa_idx[4], 43u);

        std::array<std::size_t, 4> sa_all{3, 2, 1, 0};
        scatter_add(sa_all.data(), sa_all.data(), sa_all.data(), sa_all.size());
        for (std::size_t v : sa_all) EXPECT_EQ(v, 3u);

        // Overflow detection in compute_raw_index_byte_ranges (without dereferencing).
        std::array<std::size_t, 1> max_idx{std::numeric_limits<std::size_t>::max()};
        keisan::detail::RawIndexByteRanges ranges{};
        EXPECT_TRUE(keisan::detail::compute_raw_index_byte_ranges<double>(max_idx.data(), 1, "neg", ranges));
        EXPECT_TRUE(ranges.indexed_overflow);
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::array<double, 4> buf{1, 2, 3, 4};
        std::array<int, 2> neg{-1, 0};
        EXPECT_THROW(scatter_add(buf.data(), buf.data(), neg.data(), neg.size()), std::out_of_range);
        std::array<std::size_t, 2> idx2{0, 1};
        EXPECT_THROW(
            gather(std::span<double>(buf), std::span<const double>(buf), std::span<const std::size_t>(idx2)),
            std::invalid_argument
        );
        EXPECT_THROW(
            scatter_add(std::span<double>(buf), std::span<const double>(buf).first(2), std::span<const std::size_t>(idx2).first(1)),
            std::invalid_argument
        );
        EXPECT_THROW(
            gather(std::span<double>(buf).first(2), std::span<const double>(buf), std::span<const int>(neg)),
            std::out_of_range
        );
        EXPECT_THROW(
            scatter_add(std::span<double>(buf), std::span<const double>(buf).first(2), std::span<const int>(neg)),
            std::out_of_range
        );
    }
#endif

    // transpose_aos_to_soa / transpose_soa_to_aos: zero extents, tuple_size=1, 2, 3, 4, >BV/BI, aliasing, mixed.
    {
        transpose_aos_to_soa(static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 0, 4);
        transpose_soa_to_aos(static_cast<const double*>(nullptr), static_cast<double*>(nullptr), 4, 0);
        transpose_aos_to_soa(std::span<const double>{}, std::span<double>{}, 0, 3);
        transpose_soa_to_aos(std::span<const double>{}, std::span<double>{}, 3, 0);

        for (std::size_t ts : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
            constexpr std::size_t N = 11;
            std::vector<float> aos(N * ts), soa(N * ts), back(N * ts);
            for (std::size_t i = 0; i < aos.size(); ++i) aos[i] = static_cast<float>(i + 1);
            transpose_aos_to_soa(std::span<const float>(aos), std::span<float>(soa), N, ts);
            transpose_soa_to_aos(std::span<const float>(soa), std::span<float>(back), N, ts);
            for (std::size_t i = 0; i < aos.size(); ++i) EXPECT_FLOAT_EQ(back[i], aos[i]);
        }

        // Cross BI=64 and BV=8 tile boundaries + stack aliasing without explicit scratch.
        constexpr std::size_t N = 70, C = 11;
        std::vector<double> aos(N * C), soa(N * C), back(N * C);
        for (std::size_t i = 0; i < aos.size(); ++i) aos[i] = static_cast<double>(i);
        transpose_aos_to_soa(aos.data(), soa.data(), N, C);
        transpose_soa_to_aos(soa.data(), back.data(), N, C);
        for (std::size_t i = 0; i < aos.size(); ++i) EXPECT_DOUBLE_EQ(back[i], aos[i]);

        std::array<double, 12> alias_buf{};
        for (std::size_t i = 0; i < 12; ++i) alias_buf[i] = static_cast<double>(i);
        transpose_aos_to_soa(alias_buf.data(), alias_buf.data(), 4, 3);
        transpose_soa_to_aos(alias_buf.data(), alias_buf.data(), 4, 3);
        for (std::size_t i = 0; i < 12; ++i) EXPECT_DOUBLE_EQ(alias_buf[i], static_cast<double>(i));

        // Mixed-type spans (float -> double and double -> float) + legal char mixed-type overlap.
        std::array<float, 12> mf{};
        std::array<double, 12> md{}, mback{};
        for (std::size_t i = 0; i < 12; ++i) mf[i] = static_cast<float>(i + 1);
        transpose_aos_to_soa(std::span<const float>(mf), std::span<double>(md), 4, 3);
        transpose_soa_to_aos(std::span<const double>(md), std::span<double>(mback), 4, 3);
        for (std::size_t i = 0; i < 12; ++i) EXPECT_DOUBLE_EQ(mback[i], static_cast<double>(mf[i]));

        std::array<signed char, 12> sc{};
        for (std::size_t i = 0; i < 12; ++i) sc[i] = static_cast<signed char>(i);
        auto* uc = reinterpret_cast<unsigned char*>(sc.data());
        transpose_aos_to_soa(std::span<const signed char>(sc), std::span<unsigned char>(uc, 12), 4, 3);
        transpose_soa_to_aos(std::span<const unsigned char>(uc, 12), std::span<signed char>(sc), 4, 3);
        for (std::size_t i = 0; i < 12; ++i) EXPECT_EQ(sc[i], static_cast<signed char>(i));
    }

#if !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::array<double, 4> buf{};
        const std::size_t huge = std::numeric_limits<std::size_t>::max() / 2 + 1;
        EXPECT_THROW(transpose_aos_to_soa(buf.data(), buf.data(), huge, 4), std::length_error);
        EXPECT_THROW(transpose_soa_to_aos(buf.data(), buf.data(), huge, 4), std::length_error);
        EXPECT_THROW(
            transpose_aos_to_soa(std::span<const double>(buf), std::span<double>(buf), huge, 4),
            std::length_error
        );
        EXPECT_THROW(
            transpose_soa_to_aos(std::span<const double>(buf), std::span<double>(buf), 3, 3),
            std::invalid_argument
        );
    }
#endif
}
