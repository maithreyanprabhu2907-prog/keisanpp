#include "common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace keisan_diff;

template<typename T>
Eigen::Matrix<T, Eigen::Dynamic, 1> make_rhs_vec(Rng& rng, std::size_t n) {
    Eigen::Matrix<T, Eigen::Dynamic, 1> v(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        v(static_cast<Eigen::Index>(i)) = rng.uniform<T>(T{-2.0}, T{2.0});
    }
    return v;
}

template<typename T>
void test_matvec_dynamic_impl(std::size_t rows, std::size_t cols, std::uint64_t seed) {
    Rng rng(seed);
    const auto A_eigen = make_row_major_matrix<T>(rng, rows, cols, T{-2.0}, T{2.0});
    const auto x_vec = rng.make_vector<T>(cols, T{-2.0}, T{2.0});
    const auto x_eigen = to_eigen_vec(x_vec);

    std::vector<T> A_flat(rows * cols);
    std::copy(A_eigen.data(), A_eigen.data() + rows * cols, A_flat.begin());

    // Raw pointer matvec (without and with explicit scratch)
    std::vector<T> y_raw(rows, T{0});
    keisan::matvec(A_flat.data(), x_vec.data(), y_raw.data(), rows, cols);
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected = A_eigen * x_eigen;
    expect_vectors_near(y_raw, expected, Tolerance::for_type<T>(), "matvec raw");

    std::vector<T> scratch(rows);
    std::vector<T> y_scratch(rows, T{0});
    keisan::matvec(A_flat.data(), x_vec.data(), y_scratch.data(), rows, cols, std::span<T>(scratch));
    expect_vectors_near(y_scratch, expected, Tolerance::for_type<T>(), "matvec raw+scratch");

    // Span matvec
    std::vector<T> y_span(rows, T{0});
    keisan::matvec(std::span<const T>(A_flat), std::span<const T>(x_vec), std::span<T>(y_span), rows, cols);
    expect_vectors_near(y_span, expected, Tolerance::for_type<T>(), "matvec span");

    // Aliasing matvec (y overlaps x in-place, both small and >128 with explicit scratch)
    const std::size_t buf_sz = std::max(rows, cols);
    std::vector<T> aliased_buf(buf_sz, T{0});
    std::copy(x_vec.begin(), x_vec.end(), aliased_buf.begin());
    keisan::matvec(A_flat.data(), aliased_buf.data(), aliased_buf.data(), rows, cols, std::span<T>(scratch));
    expect_vectors_near(std::span<const T>(aliased_buf.data(), rows), expected, Tolerance::for_type<T>(), "matvec aliased");

    // Raw pointer matvec_transposed: y = A^T * x_t
    const auto xt_vec = rng.make_vector<T>(rows, T{-2.0}, T{2.0});
    const auto xt_eigen = to_eigen_vec(xt_vec);
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected_t = A_eigen.transpose() * xt_eigen;

    std::vector<T> yt_raw(cols, T{0});
    keisan::matvec_transposed(A_flat.data(), xt_vec.data(), yt_raw.data(), rows, cols);
    expect_vectors_near(yt_raw, expected_t, Tolerance::for_type<T>(), "matvec_transposed raw");

    std::vector<T> yt_span(cols, T{0});
    keisan::matvec_transposed(std::span<const T>(A_flat), std::span<const T>(xt_vec), std::span<T>(yt_span), rows, cols);
    expect_vectors_near(yt_span, expected_t, Tolerance::for_type<T>(), "matvec_transposed span");

    // Aliasing matvec_transposed
    std::vector<T> scratch_t(cols);
    std::vector<T> aliased_t_buf(buf_sz, T{0});
    std::copy(xt_vec.begin(), xt_vec.end(), aliased_t_buf.begin());
    keisan::matvec_transposed(A_flat.data(), aliased_t_buf.data(), aliased_t_buf.data(), rows, cols, std::span<T>(scratch_t));
    expect_vectors_near(std::span<const T>(aliased_t_buf.data(), cols), expected_t, Tolerance::for_type<T>(), "matvec_transposed aliased");
}

template<typename T, std::size_t Rows, std::size_t Cols>
void test_matvec_static_impl(std::uint64_t seed) {
    Rng rng(seed);
    const auto A_eigen = make_row_major_matrix<T>(rng, Rows, Cols, T{-2.0}, T{2.0});
    const auto x_vec = rng.make_vector<T>(Cols, T{-2.0}, T{2.0});
    const auto x_eigen = to_eigen_vec(x_vec);

    std::array<T, Rows * Cols> A_arr{};
    std::copy(A_eigen.data(), A_eigen.data() + Rows * Cols, A_arr.begin());
    std::array<T, Cols> x_arr{};
    std::copy(x_vec.begin(), x_vec.end(), x_arr.begin());
    std::array<T, Rows> y_arr{};

    keisan::matvec_static<Rows, Cols>(A_arr.data(), x_arr.data(), y_arr.data());
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected = A_eigen * x_eigen;
    expect_vectors_near(std::span<const T>(y_arr), expected, Tolerance::for_type<T>(), "matvec_static ptr");

    std::array<T, Rows> y_span_arr{};
    keisan::matvec_static<Rows, Cols>(
        std::span<const T, Rows * Cols>(A_arr),
        std::span<const T, Cols>(x_arr),
        std::span<T, Rows>(y_span_arr)
    );
    expect_vectors_near(std::span<const T>(y_span_arr), expected, Tolerance::for_type<T>(), "matvec_static span");

    // Static-extent span dispatch through keisan::matvec
    std::array<T, Rows> y_dispatch_arr{};
    keisan::matvec(
        std::span<const T, Rows * Cols>(A_arr),
        std::span<const T, Cols>(x_arr),
        std::span<T, Rows>(y_dispatch_arr),
        Rows, Cols
    );
    expect_vectors_near(std::span<const T>(y_dispatch_arr), expected, Tolerance::for_type<T>(), "matvec static-span dispatch");

    // Aliased matvec_static
    std::array<T, std::max(Rows, Cols)> alias_arr{};
    std::copy(x_arr.begin(), x_arr.end(), alias_arr.begin());
    keisan::matvec_static<Rows, Cols>(A_arr.data(), alias_arr.data(), alias_arr.data());
    expect_vectors_near(std::span<const T>(alias_arr.data(), Rows), expected, Tolerance::for_type<T>(), "matvec_static aliased");

    // Transposed static
    const auto xt_vec = rng.make_vector<T>(Rows, T{-2.0}, T{2.0});
    const auto xt_eigen = to_eigen_vec(xt_vec);
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected_t = A_eigen.transpose() * xt_eigen;

    std::array<T, Rows> xt_arr{};
    std::copy(xt_vec.begin(), xt_vec.end(), xt_arr.begin());
    std::array<T, Cols> yt_arr{};
    keisan::matvec_transposed_static<Rows, Cols>(A_arr.data(), xt_arr.data(), yt_arr.data());
    expect_vectors_near(std::span<const T>(yt_arr), expected_t, Tolerance::for_type<T>(), "matvec_transposed_static ptr");

    std::array<T, Cols> yt_span_arr{};
    keisan::matvec_transposed_static<Rows, Cols>(
        std::span<const T, Rows * Cols>(A_arr),
        std::span<const T, Rows>(xt_arr),
        std::span<T, Cols>(yt_span_arr)
    );
    expect_vectors_near(std::span<const T>(yt_span_arr), expected_t, Tolerance::for_type<T>(), "matvec_transposed_static span");

    std::array<T, Cols> yt_dispatch_arr{};
    keisan::matvec_transposed(
        std::span<const T, Rows * Cols>(A_arr),
        std::span<const T, Rows>(xt_arr),
        std::span<T, Cols>(yt_dispatch_arr),
        Rows, Cols
    );
    expect_vectors_near(
        std::span<const T>(yt_dispatch_arr), expected_t,
        Tolerance::for_type<T>(), "matvec_transposed static-span dispatch"
    );
}

template<typename T>
void test_broadcast_gather_scatter_impl(std::size_t n, std::uint64_t seed) {
    Rng rng(seed);
    const T factor = rng.uniform<T>(T{-3.0}, T{3.0});
    auto vec = rng.make_vector<T>(n, T{-5.0}, T{5.0});
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected_bm = to_eigen_vec(vec) * factor;
    keisan::broadcast_multiply(std::span<T>(vec), factor);
    expect_vectors_near(vec, expected_bm, Tolerance::for_type<T>(), "broadcast_multiply");

    // Gather
    const auto src = rng.make_vector<T>(n, T{-4.0}, T{4.0});
    const std::size_t m = n + 7;
    std::vector<std::size_t> indices(m);
    for (std::size_t i = 0; i < m; ++i) {
        indices[i] = rng.index(n);
    }
    std::vector<T> gathered(m, T{0});
    keisan::gather(std::span<T>(gathered), std::span<const T>(src), std::span<const std::size_t>(indices));
    Eigen::Matrix<T, Eigen::Dynamic, 1> expected_g(static_cast<Eigen::Index>(m));
    for (std::size_t i = 0; i < m; ++i) {
        expected_g(static_cast<Eigen::Index>(i)) = src[indices[i]];
    }
    expect_vectors_near(gathered, expected_g, Tolerance::exact(), "gather");

    // Aliased gather (in-place)
    std::vector<T> aliased_g = src;
    std::vector<std::size_t> idx_in(n);
    for (std::size_t i = 0; i < n; ++i) {
        idx_in[i] = rng.index(n);
    }
    Eigen::Matrix<T, Eigen::Dynamic, 1> expected_ag(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        expected_ag(static_cast<Eigen::Index>(i)) = src[idx_in[i]];
    }
    keisan::gather(aliased_g.data(), aliased_g.data(), idx_in.data(), n);
    expect_vectors_near(aliased_g, expected_ag, Tolerance::exact(), "gather aliased");

    // Scatter-add (non-aliased & aliased overlapping)
    std::vector<T> dst(n, T{1.0});
    Eigen::Matrix<T, Eigen::Dynamic, 1> expected_sa =
        Eigen::Matrix<T, Eigen::Dynamic, 1>::Constant(static_cast<Eigen::Index>(n), T{1.0});
    const auto s_vals = rng.make_vector<T>(m, T{-2.0}, T{2.0});
    for (std::size_t i = 0; i < m; ++i) {
        expected_sa(static_cast<Eigen::Index>(indices[i])) += s_vals[i];
    }
    keisan::scatter_add(std::span<T>(dst), std::span<const T>(s_vals), std::span<const std::size_t>(indices));
    expect_vectors_near(dst, expected_sa, Tolerance::for_type<T>(), "scatter_add");

    // Aliased scatter-add (src overlaps dst)
    std::vector<T> alias_sa = src;
    Eigen::Matrix<T, Eigen::Dynamic, 1> expected_asa = to_eigen_vec(src);
    for (std::size_t i = 0; i < n; ++i) {
        expected_asa(static_cast<Eigen::Index>(idx_in[i])) += src[i];
    }
    keisan::scatter_add(alias_sa.data(), alias_sa.data(), idx_in.data(), n);
    expect_vectors_near(alias_sa, expected_asa, Tolerance::for_type<T>(), "scatter_add aliased");
}

template<typename T>
void test_aos_soa_impl(std::size_t num_tuples, std::size_t tuple_size, std::uint64_t seed) {
    Rng rng(seed);
    const auto aos_mat = make_row_major_matrix<T>(rng, num_tuples, tuple_size, T{-10.0}, T{10.0});
    std::vector<T> aos(aos_mat.data(), aos_mat.data() + num_tuples * tuple_size);
    std::vector<T> soa(num_tuples * tuple_size, T{0});

    keisan::transpose_aos_to_soa(std::span<const T>(aos), std::span<T>(soa), num_tuples, tuple_size);

    const RowMajorMatrix<T> expected_soa = aos_mat.transpose();
    keisan::MatrixView<const T> soa_view(soa.data(), tuple_size, num_tuples);
    expect_matrices_near(soa_view, expected_soa, Tolerance::exact(), "transpose_aos_to_soa");

    std::vector<T> aos_roundtrip(num_tuples * tuple_size, T{0});
    keisan::transpose_soa_to_aos(std::span<const T>(soa), std::span<T>(aos_roundtrip), num_tuples, tuple_size);
    keisan::MatrixView<const T> aos_view(aos_roundtrip.data(), num_tuples, tuple_size);
    expect_matrices_near(aos_view, aos_mat, Tolerance::exact(), "transpose_soa_to_aos");
}

template<typename T, std::size_t N>
void test_batched_soa_solve_and_lu(std::size_t batch_size, std::uint64_t seed) {
    Rng rng(seed);

    std::vector<RowMajorMatrix<T>> eigen_mats;
    std::vector<Eigen::Matrix<T, Eigen::Dynamic, 1>> eigen_rhs;
    eigen_mats.reserve(batch_size);
    eigen_rhs.reserve(batch_size);

    std::vector<T> mat_soa_buf(N * N * batch_size);
    std::vector<T> rhs_soa_buf(N * batch_size);
    std::vector<T> sol_soa_buf(N * batch_size, T{0});

    keisan::SoaBatchView<T, N * N> mat_view(mat_soa_buf.data(), batch_size);
    keisan::SoaBatchView<T, N> rhs_view(rhs_soa_buf.data(), batch_size);
    keisan::SoaBatchView<T, N> sol_view(sol_soa_buf.data(), batch_size);

    for (std::size_t b = 0; b < batch_size; ++b) {
        auto A = make_well_conditioned_matrix<T>(rng, N);
        auto b_vec = make_rhs_vec<T>(rng, N);
        for (std::size_t r = 0; r < N; ++r) {
            for (std::size_t c = 0; c < N; ++c) {
                mat_view[r * N + c][b] = A(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
            }
            rhs_view[r][b] = b_vec(static_cast<Eigen::Index>(r));
        }
        eigen_mats.push_back(std::move(A));
        eigen_rhs.push_back(std::move(b_vec));
    }

    // 1) SoaBatchView overload
    const auto res = keisan::try_solve_batched_soa<N, T>(
        keisan::SoaBatchView<const T, N * N>(mat_view),
        keisan::SoaBatchView<const T, N>(rhs_view),
        sol_view
    );
    ASSERT_TRUE(res.ok) << "try_solve_batched_soa failed unexpectedly at batch " << res.failed_batch_index;

    const Tolerance tol = std::is_same_v<T, float> ? Tolerance{5e-4, 5e-4} : Tolerance{1e-11, 1e-11};

    for (std::size_t b = 0; b < batch_size; ++b) {
        const Eigen::Matrix<T, Eigen::Dynamic, 1> eigen_sol = eigen_mats[b].partialPivLu().solve(eigen_rhs[b]);
        std::vector<T> keisan_sol(N);
        for (std::size_t r = 0; r < N; ++r) {
            keisan_sol[r] = sol_view[r][b];
        }
        expect_vectors_near(keisan_sol, eigen_sol, tol, "solve_batched_soa");
    }

    // 2) Arena-backed SoaLuWorkspace: factor once, solve with different RHS
    const std::size_t arena_bytes = keisan::SoaLuWorkspace<N, T>::required_bytes(batch_size);
    std::vector<std::byte> arena_storage(arena_bytes + alignof(T));
    const auto raw_addr = reinterpret_cast<std::uintptr_t>(arena_storage.data());
    const std::uintptr_t aligned_addr = (raw_addr + alignof(T) - 1) & ~(alignof(T) - 1);
    std::span<std::byte> aligned_arena(reinterpret_cast<std::byte*>(aligned_addr), arena_bytes);

    keisan::SoaLuWorkspace<N, T> lu_ws(aligned_arena, batch_size);
    const auto lu_res = keisan::try_lu_factor_batched_soa<N, T>(
        keisan::SoaBatchView<const T, N * N>(mat_view), lu_ws
    );
    ASSERT_TRUE(lu_res.ok);

    std::vector<T> rhs2_soa_buf(N * batch_size);
    std::vector<T> sol2_soa_buf(N * batch_size, T{0});
    keisan::SoaBatchView<T, N> rhs2_view(rhs2_soa_buf.data(), batch_size);
    keisan::SoaBatchView<T, N> sol2_view(sol2_soa_buf.data(), batch_size);

    std::vector<Eigen::Matrix<T, Eigen::Dynamic, 1>> eigen_rhs2;
    eigen_rhs2.reserve(batch_size);
    for (std::size_t b = 0; b < batch_size; ++b) {
        auto b2 = make_rhs_vec<T>(rng, N);
        for (std::size_t r = 0; r < N; ++r) {
            rhs2_view[r][b] = b2(static_cast<Eigen::Index>(r));
        }
        eigen_rhs2.push_back(std::move(b2));
    }

    keisan::lu_solve_batched_soa<N, T>(
        lu_ws,
        keisan::SoaBatchView<const T, N>(rhs2_view),
        sol2_view
    );

    for (std::size_t b = 0; b < batch_size; ++b) {
        const Eigen::Matrix<T, Eigen::Dynamic, 1> eigen_sol = eigen_mats[b].partialPivLu().solve(eigen_rhs2[b]);
        std::vector<T> keisan_sol(N);
        for (std::size_t r = 0; r < N; ++r) {
            keisan_sol[r] = sol2_view[r][b];
        }
        expect_vectors_near(keisan_sol, eigen_sol, tol, "lu_solve_batched_soa");
    }
}

template<typename T, keisan::Axis AxisDir>
void test_contract_axis_impl(
    std::size_t out_dim, std::size_t nx, std::size_t ny, std::size_t nz, std::uint64_t seed
) {
    Rng rng(seed);
    const std::size_t in_dim = (AxisDir == keisan::Axis::X) ? nx : ((AxisDir == keisan::Axis::Y) ? ny : nz);
    const std::size_t out_nx = (AxisDir == keisan::Axis::X) ? out_dim : nx;
    const std::size_t out_ny = (AxisDir == keisan::Axis::Y) ? out_dim : ny;
    const std::size_t out_nz = (AxisDir == keisan::Axis::Z) ? out_dim : nz;

    const auto M_eigen = make_row_major_matrix<T>(rng, out_dim, in_dim, T{-1.5}, T{1.5});
    std::vector<T> M_flat(M_eigen.data(), M_eigen.data() + out_dim * in_dim);
    const auto in_buf = rng.make_vector<T>(nx * ny * nz, T{-2.0}, T{2.0});
    const auto expected = eigen_contract_reference<T>(AxisDir, M_eigen, in_buf, nx, ny, nz);

    // Raw pointer contract_axis_rectangular
    std::vector<T> out_rect(out_nx * out_ny * out_nz, T{0});
    keisan::contract_axis_rectangular<AxisDir>(M_flat.data(), in_buf.data(), out_rect.data(), out_dim, nx, ny, nz);
    expect_vectors_near(out_rect, expected, Tolerance::for_type<T>(), "contract_axis_rectangular ptr");

    // Span contract_axis_rectangular
    std::vector<T> out_span(out_nx * out_ny * out_nz, T{0});
    keisan::contract_axis_rectangular<AxisDir>(
        std::span<const T>(M_flat), std::span<const T>(in_buf), std::span<T>(out_span), out_dim, nx, ny, nz
    );
    expect_vectors_near(out_span, expected, Tolerance::for_type<T>(), "contract_axis_rectangular span");

    // Square contract_axis when out_dim == in_dim (ptr, span, aliased)
    if (out_dim == in_dim) {
        std::vector<T> out_sq(nx * ny * nz, T{0});
        keisan::contract_axis<AxisDir>(M_flat.data(), in_buf.data(), out_sq.data(), nx, ny, nz);
        expect_vectors_near(out_sq, expected, Tolerance::for_type<T>(), "contract_axis square ptr");

        std::vector<T> out_sq_span(nx * ny * nz, T{0});
        keisan::contract_axis<AxisDir>(
            std::span<const T>(M_flat), std::span<const T>(in_buf), std::span<T>(out_sq_span), nx, ny, nz
        );
        expect_vectors_near(out_sq_span, expected, Tolerance::for_type<T>(), "contract_axis square span");

        std::vector<T> in_out_alias = in_buf;
        keisan::contract_axis<AxisDir>(M_flat.data(), in_out_alias.data(), in_out_alias.data(), nx, ny, nz);
        expect_vectors_near(in_out_alias, expected, Tolerance::for_type<T>(), "contract_axis square aliased");
    }
}

template<typename T, keisan::Axis AxisDir>
void test_contract_axis_batched_impl(
    std::size_t out_dim, std::size_t nx, std::size_t ny, std::size_t nz,
    std::size_t batch, std::uint64_t seed
) {
    Rng rng(seed);
    const std::size_t in_dim = (AxisDir == keisan::Axis::X) ? nx : ((AxisDir == keisan::Axis::Y) ? ny : nz);
    const std::size_t out_nx = (AxisDir == keisan::Axis::X) ? out_dim : nx;
    const std::size_t out_ny = (AxisDir == keisan::Axis::Y) ? out_dim : ny;
    const std::size_t out_nz = (AxisDir == keisan::Axis::Z) ? out_dim : nz;

    const auto M_eigen = make_row_major_matrix<T>(rng, out_dim, in_dim, T{-1.5}, T{1.5});
    std::vector<T> M_flat(M_eigen.data(), M_eigen.data() + out_dim * in_dim);

    const std::size_t in_elem = nx * ny * nz;
    const std::size_t out_elem = out_nx * out_ny * out_nz;
    const auto in_batch = rng.make_vector<T>(batch * in_elem, T{-2.0}, T{2.0});
    std::vector<T> out_batch(batch * out_elem, T{0});

    keisan::contract_axis_batched<AxisDir>(
        std::span<const T>(M_flat), std::span<const T>(in_batch), std::span<T>(out_batch),
        out_dim, nx, ny, nz, batch
    );

    for (std::size_t b = 0; b < batch; ++b) {
        std::vector<T> in_b(
            in_batch.begin() + static_cast<std::ptrdiff_t>(b * in_elem),
            in_batch.begin() + static_cast<std::ptrdiff_t>((b + 1) * in_elem)
        );
        std::vector<T> out_b(
            out_batch.begin() + static_cast<std::ptrdiff_t>(b * out_elem),
            out_batch.begin() + static_cast<std::ptrdiff_t>((b + 1) * out_elem)
        );
        const auto expected = eigen_contract_reference<T>(AxisDir, M_eigen, in_b, nx, ny, nz);
        expect_vectors_near(out_b, expected, Tolerance::for_type<T>(), "contract_axis_batched");
    }

    if (out_dim == in_dim) {
        std::vector<T> out_sq(batch * in_elem, T{0});
        keisan::contract_axis_batched<AxisDir>(
            std::span<const T>(M_flat), std::span<const T>(in_batch), std::span<T>(out_sq),
            nx, ny, nz, batch
        );
        expect_vectors_near(out_sq, out_batch, Tolerance::exact(), "contract_axis_batched square");

        // Aliased in-place batched contraction
        std::vector<T> alias_buf = in_batch;
        keisan::contract_axis_batched<AxisDir>(
            M_flat.data(), alias_buf.data(), alias_buf.data(), nx, ny, nz, batch
        );
        expect_vectors_near(alias_buf, out_batch, Tolerance::for_type<T>(), "contract_axis_batched aliased");
    }
}

} // namespace

TEST(EigenKtensorTest, MatvecDynamicFloatAndDouble) {
    KEISAN_CONTRACT("tensor.matvec.dense_reference", "tensor.matvec.zero_extent");
    const std::pair<std::size_t, std::size_t> shapes[] = {
        {1, 1}, {3, 5}, {7, 11}, {16, 16}, {19, 9}, {65, 67}, {140, 70}
    };
    std::uint64_t seed = 1001;
    for (auto [r, c] : shapes) {
        test_matvec_dynamic_impl<float>(r, c, seed++);
        test_matvec_dynamic_impl<double>(r, c, seed++);
    }
    // Zero-dimension no-op
    double dummy = 42.0;
    keisan::matvec(&dummy, &dummy, &dummy, 0, 5);
    keisan::matvec_transposed(&dummy, &dummy, &dummy, 5, 0);
    expect_exact_scalars(dummy, 42.0, "matvec zero-dim no-op");
}

TEST(EigenKtensorTest, MatvecStaticAndMixedTypes) {
    KEISAN_CONTRACT("tensor.matvec.static_extent", "tensor.matvec.mixed_types");
    test_matvec_static_impl<float, 3, 3>(2001);
    test_matvec_static_impl<double, 3, 3>(2002);
    test_matvec_static_impl<float, 4, 7>(2003);
    test_matvec_static_impl<double, 5, 8>(2004);
    test_matvec_static_impl<float, 11, 13>(2005);
    test_matvec_static_impl<double, 12, 15>(2006);

    // Mixed types: float matrix * double vector -> double output
    Rng rng(2007);
    const std::size_t rows = 6;
    const std::size_t cols = 9;
    const auto A_f = make_row_major_matrix<float>(rng, rows, cols, -2.0f, 2.0f);
    const auto x_d = rng.make_vector<double>(cols, -2.0, 2.0);
    std::vector<float> A_buf(A_f.data(), A_f.data() + rows * cols);
    std::vector<double> y_d(rows, 0.0);
    keisan::matvec(A_buf.data(), x_d.data(), y_d.data(), rows, cols);
    const Eigen::VectorXd expected = A_f.cast<double>() * to_eigen_vec(x_d);
    expect_vectors_near(y_d, expected, Tolerance::for_type<double>(), "matvec mixed float*double");
}

TEST(EigenKtensorTest, BroadcastGatherScatterFloatAndDouble) {
    KEISAN_CONTRACT("tensor.broadcast.reference", "tensor.gather_scatter.reference");
    const std::pair<std::size_t, std::uint64_t> cases[] = {
        {19, 4001}, {65, 4003}
    };
    for (const auto [n, seed] : cases) {
        test_broadcast_gather_scatter_impl<float>(n, seed);
        test_broadcast_gather_scatter_impl<double>(n, seed + 1);
    }
}

TEST(EigenKtensorTest, AosSoaTransposeFloatAndDouble) {
    KEISAN_CONTRACT("tensor.transpose.reference");
    test_aos_soa_impl<float>(17, 5, 5001);
    test_aos_soa_impl<double>(17, 5, 5002);
    test_aos_soa_impl<double>(64, 9, 5003);

    // Mixed-type span overload (float -> double)
    Rng rng(5004);
    const std::size_t nt = 11;
    const std::size_t ts = 4;
    const auto aos_f = make_row_major_matrix<float>(rng, nt, ts, -5.0f, 5.0f);
    std::vector<float> aos_buf(aos_f.data(), aos_f.data() + nt * ts);
    std::vector<double> soa_d(nt * ts, 0.0);
    keisan::transpose_aos_to_soa(std::span<const float>(aos_buf), std::span<double>(soa_d), nt, ts);
    const RowMajorMatrix<double> expected_soa_d = aos_f.cast<double>().transpose();
    expect_matrices_near(
        keisan::MatrixView<const double>(soa_d.data(), ts, nt),
        expected_soa_d, Tolerance::exact(), "transpose_aos_to_soa mixed"
    );
}

TEST(EigenKtensorTest, BatchedSoaSolversAllRegimeSizes) {
    KEISAN_CONTRACT("tensor.batched_soa.solve_accuracy", "tensor.batched_soa.lu_accuracy");
    test_batched_soa_solve_and_lu<double, 1>(13, 6001);
    test_batched_soa_solve_and_lu<float, 1>(19, 6002);
    test_batched_soa_solve_and_lu<double, 2>(11, 6003);
    test_batched_soa_solve_and_lu<float, 3>(17, 6004);
    test_batched_soa_solve_and_lu<double, 4>(9, 6005);
    test_batched_soa_solve_and_lu<double, 5>(7, 6006);
    test_batched_soa_solve_and_lu<double, 6>(13, 6007);
    test_batched_soa_solve_and_lu<float, 7>(15, 6008);
    test_batched_soa_solve_and_lu<double, 8>(10, 6009);
    test_batched_soa_solve_and_lu<double, 16>(5, 6010);
    test_batched_soa_solve_and_lu<float, 24>(9, 6011);
    test_batched_soa_solve_and_lu<double, 32>(5, 6012);
    test_batched_soa_solve_and_lu<double, 4>(270, 6013);
}

TEST(EigenKtensorTest, BatchedSoaPtrSpanAndStridedOverloads) {
    KEISAN_CONTRACT("tensor.batched_soa.overloads", "tensor.batched_soa.strided_view");
    constexpr std::size_t N = 5;
    constexpr std::size_t B = 11;
    constexpr std::size_t stride = 16; // component_stride > batch_size
    Rng rng(6501);

    std::vector<double> mat_buf(N * N * stride, 0.0);
    std::vector<double> rhs_buf(N * stride, 0.0);
    std::vector<double> sol_buf(N * stride, 0.0);

    std::array<const double*, N * N> mat_ptrs{};
    std::array<const double*, N> rhs_ptrs{};
    std::array<double*, N> sol_ptrs{};
    for (std::size_t i = 0; i < N * N; ++i) {
        mat_ptrs[i] = mat_buf.data() + i * stride;
    }
    for (std::size_t i = 0; i < N; ++i) {
        rhs_ptrs[i] = rhs_buf.data() + i * stride;
        sol_ptrs[i] = sol_buf.data() + i * stride;
    }

    std::vector<RowMajorMatrix<double>> eigen_mats;
    std::vector<Eigen::VectorXd> eigen_rhs;
    for (std::size_t b = 0; b < B; ++b) {
        auto A = make_well_conditioned_matrix<double>(rng, N);
        auto bv = make_rhs_vec<double>(rng, N);
        for (std::size_t r = 0; r < N; ++r) {
            for (std::size_t c = 0; c < N; ++c) {
                mat_buf[(r * N + c) * stride + b] = A(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
            }
            rhs_buf[r * stride + b] = bv(static_cast<Eigen::Index>(r));
        }
        eigen_mats.push_back(std::move(A));
        eigen_rhs.push_back(std::move(bv));
    }

    // Span-of-pointers solve_batched_soa
    keisan::solve_batched_soa<N>(
        std::span<const double*, N * N>(mat_ptrs),
        std::span<const double*, N>(rhs_ptrs),
        std::span<double*, N>(sol_ptrs),
        B
    );

    for (std::size_t b = 0; b < B; ++b) {
        const Eigen::VectorXd expected = eigen_mats[b].partialPivLu().solve(eigen_rhs[b]);
        std::vector<double> actual(N);
        for (std::size_t r = 0; r < N; ++r) {
            actual[r] = sol_ptrs[r][b];
        }
        expect_vectors_near(actual, expected, Tolerance{1e-11, 1e-11}, "solve_batched_soa span-of-ptrs");
    }

    // Raw pointer-of-pointers lu_factor_batched_soa & lu_solve_batched_soa with uint16_t pivots
    std::vector<double> lu_buf(N * N * stride, 0.0);
    std::vector<std::uint16_t> piv_buf((N - 1) * stride, 0);
    std::array<double*, N * N> lu_ptrs{};
    std::array<std::uint16_t*, N - 1> piv_ptrs{};
    for (std::size_t i = 0; i < N * N; ++i) {
        lu_ptrs[i] = lu_buf.data() + i * stride;
    }
    for (std::size_t i = 0; i < N - 1; ++i) {
        piv_ptrs[i] = piv_buf.data() + i * stride;
    }

    keisan::lu_factor_batched_soa<N, double, std::uint16_t>(mat_ptrs.data(), lu_ptrs.data(), piv_ptrs.data(), B);
    std::fill(sol_buf.begin(), sol_buf.end(), 0.0);
    keisan::lu_solve_batched_soa<N, double, std::uint16_t>(
        const_cast<const double* const*>(lu_ptrs.data()),
        const_cast<const std::uint16_t* const*>(piv_ptrs.data()),
        rhs_ptrs.data(), sol_ptrs.data(), B
    );

    for (std::size_t b = 0; b < B; ++b) {
        const Eigen::VectorXd expected = eigen_mats[b].partialPivLu().solve(eigen_rhs[b]);
        std::vector<double> actual(N);
        for (std::size_t r = 0; r < N; ++r) {
            actual[r] = sol_ptrs[r][b];
        }
        expect_vectors_near(actual, expected, Tolerance{1e-11, 1e-11}, "lu_solve_batched_soa ptr-of-ptrs");
    }

    // Strided SoaBatchView + SoaLuWorkspace
    keisan::SoaBatchView<const double, N * N> mat_strided(mat_buf.data(), B, stride);
    keisan::SoaBatchView<const double, N> rhs_strided(rhs_buf.data(), B, stride);
    std::vector<double> sol3_buf(N * stride, 0.0);
    keisan::SoaBatchView<double, N> sol_strided(sol3_buf.data(), B, stride);
    keisan::SoaLuWorkspace<N, double, std::uint16_t> ws_strided(lu_buf.data(), piv_buf.data(), B, stride, stride);
    keisan::lu_factor_batched_soa<N>(mat_strided, ws_strided);
    keisan::lu_solve_batched_soa<N>(ws_strided, rhs_strided, sol_strided);
    for (std::size_t b = 0; b < B; ++b) {
        const Eigen::VectorXd expected = eigen_mats[b].partialPivLu().solve(eigen_rhs[b]);
        std::vector<double> actual(N);
        for (std::size_t r = 0; r < N; ++r) {
            actual[r] = sol_strided[r][b];
        }
        expect_vectors_near(actual, expected, Tolerance{1e-11, 1e-11}, "strided SoaLuWorkspace");
    }
}

TEST(EigenKtensorTest, BatchedSoaSingularityDetection) {
    KEISAN_CONTRACT("tensor.batched_soa.singularity");
    constexpr std::size_t N = 4;
    constexpr std::size_t B = 11;
    Rng rng(7001);

    std::vector<double> mat_buf(N * N * B);
    std::vector<double> rhs_buf(N * B);
    std::vector<double> sol_buf(N * B, -999.0);

    keisan::SoaBatchView<double, N * N> mat_v(mat_buf.data(), B);
    keisan::SoaBatchView<double, N> rhs_v(rhs_buf.data(), B);
    keisan::SoaBatchView<double, N> sol_v(sol_buf.data(), B);

    std::vector<RowMajorMatrix<double>> eigen_mats;
    std::vector<Eigen::VectorXd> eigen_rhs;
    for (std::size_t b = 0; b < B; ++b) {
        auto A = make_well_conditioned_matrix<double>(rng, N);
        if (b == 5) {
            A.col(2).setZero();
        }
        auto bv = make_rhs_vec<double>(rng, N);
        for (std::size_t r = 0; r < N; ++r) {
            for (std::size_t c = 0; c < N; ++c) {
                mat_v[r * N + c][b] = A(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
            }
            rhs_v[r][b] = bv(static_cast<Eigen::Index>(r));
        }
        eigen_mats.push_back(std::move(A));
        eigen_rhs.push_back(std::move(bv));
    }

    const auto res = keisan::try_solve_batched_soa<N, double>(
        keisan::SoaBatchView<const double, N * N>(mat_v),
        keisan::SoaBatchView<const double, N>(rhs_v),
        sol_v
    );
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.failed_batch_index, 5U);

    for (std::size_t r = 0; r < N; ++r) {
        expect_exact_scalars(sol_v[r][5], -999.0, "singular element untouched");
    }
    for (std::size_t b = 0; b < B; ++b) {
        if (b == 5) {
            continue;
        }
        const Eigen::VectorXd expected = eigen_mats[b].partialPivLu().solve(eigen_rhs[b]);
        std::vector<double> actual(N);
        for (std::size_t r = 0; r < N; ++r) {
            actual[r] = sol_v[r][b];
        }
        expect_vectors_near(actual, expected, Tolerance{1e-11, 1e-11}, "non-singular batch element");
    }

    EXPECT_THROW(
        (keisan::solve_batched_soa<N, double>(
            keisan::SoaBatchView<const double, N * N>(mat_v),
            keisan::SoaBatchView<const double, N>(rhs_v),
            sol_v
        )),
        std::runtime_error
    );

    // Also verify try_lu_factor_batched_soa & lu_factor_batched_soa singularity handling
    std::vector<double> lu_buf(N * N * B, 0.0);
    std::vector<std::uint8_t> piv_buf((N - 1) * B, 0);
    keisan::SoaLuWorkspace<N, double> ws(lu_buf.data(), piv_buf.data(), B);
    const auto lu_res = keisan::try_lu_factor_batched_soa<N, double>(
        keisan::SoaBatchView<const double, N * N>(mat_v), ws
    );
    EXPECT_FALSE(lu_res.ok);
    EXPECT_EQ(lu_res.failed_batch_index, 5U);

    EXPECT_THROW(
        (keisan::lu_factor_batched_soa<N, double>(
            keisan::SoaBatchView<const double, N * N>(mat_v), ws
        )),
        std::runtime_error
    );
}

TEST(EigenKtensorTest, BatchedSoaRuntimeNDifferentialAndSingularity) {
    const std::size_t dims[] = {1, 17, 32, 48, 64, 96};
    const std::size_t batch_size = 11; // spans SIMD chunks + scalar tail
    std::uint64_t seed = 7600;

    for (std::size_t n : dims) {
        Rng rng(seed++);
        std::vector<RowMajorMatrix<double>> eigen_mats;
        std::vector<Eigen::VectorXd> eigen_rhs;
        std::vector<Eigen::VectorXd> eigen_rhs2;
        eigen_mats.reserve(batch_size);
        eigen_rhs.reserve(batch_size);
        eigen_rhs2.reserve(batch_size);

        std::vector<double> mat_buf(n * n * batch_size, 0.0);
        std::vector<double> rhs_buf(n * batch_size, 0.0);
        std::vector<double> rhs2_buf(n * batch_size, 0.0);
        std::vector<double> sol_buf(n * batch_size, 0.0);

        keisan::SoaDynamicBatchView<double> mat_v(mat_buf.data(), n * n, batch_size);
        keisan::SoaDynamicBatchView<double> rhs_v(rhs_buf.data(), n, batch_size);
        keisan::SoaDynamicBatchView<double> rhs2_v(rhs2_buf.data(), n, batch_size);
        keisan::SoaDynamicBatchView<double> sol_v(sol_buf.data(), n, batch_size);

        for (std::size_t b = 0; b < batch_size; ++b) {
            auto A = make_well_conditioned_matrix<double>(rng, n);
            auto b1 = make_rhs_vec<double>(rng, n);
            auto b2 = make_rhs_vec<double>(rng, n);
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < n; ++c) {
                    mat_v[r * n + c][b] = A(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
                }
                rhs_v[r][b] = b1(static_cast<Eigen::Index>(r));
                rhs2_v[r][b] = b2(static_cast<Eigen::Index>(r));
            }
            eigen_mats.push_back(std::move(A));
            eigen_rhs.push_back(std::move(b1));
            eigen_rhs2.push_back(std::move(b2));
        }

        const std::size_t ws_bytes = keisan::SoaDynamicLuWorkspace<double>::required_bytes(n, batch_size);
        const std::size_t scr_bytes = std::max({
            keisan::batched_soa_solve_scratch_size<double>(n),
            keisan::batched_soa_lu_factor_scratch_size<double>(n),
            keisan::batched_soa_lu_solve_scratch_size<double>(n)
        });
        keisan::WorkspaceArena arena(ws_bytes + scr_bytes + 256);

        const auto s_res = keisan::try_solve_batched_soa<double>(
            n,
            keisan::SoaDynamicBatchView<const double>(mat_v),
            keisan::SoaDynamicBatchView<const double>(rhs_v),
            sol_v,
            arena
        );
        ASSERT_TRUE(s_res.ok) << "n=" << n << " failed at " << s_res.failed_batch_index;
        for (std::size_t b = 0; b < batch_size; ++b) {
            const Eigen::VectorXd expected = eigen_mats[b].partialPivLu().solve(eigen_rhs[b]);
            std::vector<double> actual(n);
            for (std::size_t r = 0; r < n; ++r) {
                actual[r] = sol_v[r][b];
            }
            expect_vectors_near(actual, expected, Tolerance{1e-10, 1e-10}, "runtime solve_batched_soa");
        }

        keisan::SoaDynamicLuWorkspace<double> ws(arena, n, batch_size);
        const auto lu_res = keisan::try_lu_factor_batched_soa<double>(
            keisan::SoaDynamicBatchView<const double>(mat_v), ws, arena
        );
        ASSERT_TRUE(lu_res.ok) << "n=" << n << " LU failed at " << lu_res.failed_batch_index;

        std::fill(sol_buf.begin(), sol_buf.end(), 0.0);
        const auto ls_res = keisan::try_lu_solve_batched_soa<double>(
            ws, keisan::SoaDynamicBatchView<const double>(rhs2_v), sol_v, arena
        );
        ASSERT_TRUE(ls_res.ok) << "n=" << n << " LU solve failed at " << ls_res.failed_batch_index;
        for (std::size_t b = 0; b < batch_size; ++b) {
            const Eigen::VectorXd expected = eigen_mats[b].partialPivLu().solve(eigen_rhs2[b]);
            std::vector<double> actual(n);
            for (std::size_t r = 0; r < n; ++r) {
                actual[r] = sol_v[r][b];
            }
            expect_vectors_near(actual, expected, Tolerance{1e-10, 1e-10}, "runtime lu_solve_batched_soa");
        }

        // Inject singular lane (index 3) and non-finite lane (index 9, tail)
        const std::size_t sing_col = (n > 1) ? 1 : 0;
        for (std::size_t r = 0; r < n; ++r) {
            mat_v[r * n + sing_col][3] = 0.0;
        }
        mat_v[0][9] = std::numeric_limits<double>::quiet_NaN();
        std::fill(sol_buf.begin(), sol_buf.end(), -888.0);

        const auto fail_res = keisan::try_solve_batched_soa<double>(
            n,
            keisan::SoaDynamicBatchView<const double>(mat_v),
            keisan::SoaDynamicBatchView<const double>(rhs_v),
            sol_v,
            arena
        );
        EXPECT_FALSE(fail_res.ok);
        EXPECT_EQ(fail_res.failed_batch_index, 3U);
        for (std::size_t b = 0; b < batch_size; ++b) {
            if (b == 3 || b == 9) {
                for (std::size_t r = 0; r < n; ++r) {
                    expect_exact_scalars(sol_v[r][b], -888.0, "runtime failing lane untouched");
                }
            } else {
                const Eigen::VectorXd expected = eigen_mats[b].partialPivLu().solve(eigen_rhs[b]);
                std::vector<double> actual(n);
                for (std::size_t r = 0; r < n; ++r) {
                    actual[r] = sol_v[r][b];
                }
                expect_vectors_near(actual, expected, Tolerance{1e-10, 1e-10}, "runtime valid lane");
            }
        }
    }
}

TEST(EigenKtensorTest, ContractAxisAllAxesFloatAndDouble) {
    KEISAN_CONTRACT("tensor.contract_axis.dense_reference", "tensor.contract_axis.aliasing");
    test_contract_axis_impl<float, keisan::Axis::X>(5, 7, 6, 4, 8001);
    test_contract_axis_impl<double, keisan::Axis::X>(9, 11, 5, 3, 8002);
    test_contract_axis_impl<float, keisan::Axis::Y>(6, 9, 4, 5, 8003);
    test_contract_axis_impl<double, keisan::Axis::Y>(8, 10, 7, 4, 8004);
    test_contract_axis_impl<float, keisan::Axis::Z>(4, 7, 5, 6, 8005);
    test_contract_axis_impl<double, keisan::Axis::Z>(7, 8, 6, 5, 8006);

    test_contract_axis_impl<double, keisan::Axis::X>(6, 6, 5, 4, 8007);
    test_contract_axis_impl<double, keisan::Axis::Y>(5, 7, 5, 4, 8008);
    test_contract_axis_impl<double, keisan::Axis::Z>(4, 7, 5, 4, 8009);
}

TEST(EigenKtensorTest, ContractAxisBatchedAllAxes) {
    KEISAN_CONTRACT("tensor.contract_axis_batched.reference", "tensor.contract_axis_batched.aliasing");
    test_contract_axis_batched_impl<float, keisan::Axis::X>(5, 6, 4, 3, 7, 9001);
    test_contract_axis_batched_impl<double, keisan::Axis::X>(6, 6, 4, 3, 7, 9002);
    test_contract_axis_batched_impl<float, keisan::Axis::Y>(7, 5, 4, 3, 6, 9003);
    test_contract_axis_batched_impl<double, keisan::Axis::Y>(4, 5, 4, 3, 6, 9004);
    test_contract_axis_batched_impl<float, keisan::Axis::Z>(5, 4, 3, 6, 5, 9005);
    test_contract_axis_batched_impl<double, keisan::Axis::Z>(6, 4, 3, 6, 5, 9006);
    // OpenMP threshold batch (>= 64 && total_out >= 4096)
    test_contract_axis_batched_impl<double, keisan::Axis::X>(5, 5, 4, 4, 70, 9007);
}

TEST(EigenKtensorTest, ContractNdCheckedAndNoAliasMatchEigen) {
    KEISAN_CONTRACT("tensor.contract_nd.reference", "core.expression.aliasing");
    Rng rng(9101);
    constexpr std::size_t m = 5, k = 7, n = 4;
    const auto A_e = make_row_major_matrix<double>(rng, m, k, -1.5, 1.5);
    const auto B_e = make_row_major_matrix<double>(rng, k, n, -1.5, 1.5);
    const auto C_init = make_row_major_matrix<double>(rng, m, n, -0.5, 0.5);
    const double alpha = 1.25;
    const double beta = -0.75;
    const RowMajorMatrix<double> C_exp = alpha * (A_e * B_e) + beta * C_init;

    std::vector<double> A_buf(A_e.data(), A_e.data() + m * k);
    std::vector<double> B_buf(B_e.data(), B_e.data() + k * n);
    std::vector<double> C_checked(C_init.data(), C_init.data() + m * n);
    std::vector<double> C_noalias(C_init.data(), C_init.data() + m * n);

    const std::array<std::size_t, 1> axes_a{1};
    const std::array<std::size_t, 1> axes_b{0};

    keisan::TensorViewND<const double, 2> A_v(A_buf.data(), {m, k});
    keisan::TensorViewND<const double, 2> B_v(B_buf.data(), {k, n});
    keisan::TensorViewND<double, 2> C_chk_v(C_checked.data(), {m, n});
    keisan::TensorViewND<double, 2> C_na_v(C_noalias.data(), {m, n});

    keisan::contract_nd(A_v, B_v, C_chk_v, axes_a, axes_b, alpha, beta);
    keisan::contract_nd(A_v, B_v, keisan::noalias(C_na_v), axes_a, axes_b, alpha, beta);

    std::vector<double> C_exp_vec(C_exp.data(), C_exp.data() + m * n);
    expect_vectors_near(C_checked, to_eigen_vec(C_exp_vec), Tolerance::for_type<double>(), "contract_nd checked");
    expect_vectors_near(C_noalias, to_eigen_vec(C_exp_vec), Tolerance::for_type<double>(), "contract_nd noalias");

    // Reversed (negative-stride) A with noalias direct path
    std::vector<double> A_rev_buf(A_buf.rbegin(), A_buf.rend());
    keisan::TensorViewND<const double, 2> A_rev_v(
        A_rev_buf.data() + (m * k - 1),
        {m, k},
        {-static_cast<std::ptrdiff_t>(k), -1});
    std::vector<double> C_rev(C_init.data(), C_init.data() + m * n);
    keisan::TensorViewND<double, 2> C_rev_v(C_rev.data(), {m, n});
    keisan::contract_nd(A_rev_v, B_v, keisan::noalias(C_rev_v), axes_a, axes_b, alpha, beta, std::span<double>{});
    expect_vectors_near(C_rev, to_eigen_vec(C_exp_vec), Tolerance::for_type<double>(), "contract_nd neg-stride noalias");
}

TEST(EigenKtensorTest, ContractNdFastPathsComplexParallelAndHighRankMatchEigen) {
    KEISAN_CONTRACT("tensor.contract_nd.reference", "core.expression.aliasing");
    Rng rng(9202);

    // 1. Real float & double zero-copy GEMM lowering with Trans/NoTrans, padded ld, and rank-4 coalescing.
    {
        constexpr std::size_t m = 24, k = 32, n = 20;
        const auto A_km = make_row_major_matrix<double>(rng, k, m, -1.2, 1.2);
        const auto B_nk = make_row_major_matrix<double>(rng, n, k, -1.2, 1.2);
        const auto C_init = make_row_major_matrix<double>(rng, m, n, -0.5, 0.5);
        const double alpha = -0.8, beta = 0.6;
        const RowMajorMatrix<double> C_exp = alpha * (A_km.transpose() * B_nk.transpose()) + beta * C_init;
        const std::vector<double> C_exp_vec(C_exp.data(), C_exp.data() + m * n);

        std::vector<double> A_buf(A_km.data(), A_km.data() + k * m);
        std::vector<double> B_buf(B_nk.data(), B_nk.data() + n * k);
        std::vector<double> C_buf(C_init.data(), C_init.data() + m * n);
        std::vector<double> zc_scratch(keisan::gemm_scratch_size<double>(m, n, k));

        keisan::TensorViewND<const double, 2> A_v(A_buf.data(), {k, m});
        keisan::TensorViewND<const double, 2> B_v(B_buf.data(), {n, k});
        keisan::TensorViewND<double, 2> C_v(C_buf.data(), {m, n});
        keisan::contract_nd(
            A_v, B_v, C_v,
            std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{1},
            alpha, beta, std::span<double>(zc_scratch)
        );
        expect_vectors_near(C_buf, to_eigen_vec(C_exp_vec), Tolerance::for_type<double>(), "contract_nd zero-copy TT");

        // Coalesced rank-4 (NoTrans x NoTrans) float
        const auto Af = make_row_major_matrix<float>(rng, m, k, -1.0f, 1.0f);
        const auto Bf = make_row_major_matrix<float>(rng, k, n, -1.0f, 1.0f);
        const auto Cf0 = make_row_major_matrix<float>(rng, m, n, -0.5f, 0.5f);
        const RowMajorMatrix<float> Cf_exp = 1.1f * (Af * Bf) - 0.3f * Cf0;
        const std::vector<float> Cf_exp_vec(Cf_exp.data(), Cf_exp.data() + m * n);
        std::vector<float> Af_buf(Af.data(), Af.data() + m * k);
        std::vector<float> Bf_buf(Bf.data(), Bf.data() + k * n);
        std::vector<float> Cf_buf(Cf0.data(), Cf0.data() + m * n);
        std::vector<float> zc_f(keisan::gemm_scratch_size<float>(m, n, k));
        keisan::TensorViewND<const float, 4> Af_v(Af_buf.data(), {4, 6, 4, 8});
        keisan::TensorViewND<const float, 4> Bf_v(Bf_buf.data(), {4, 8, 5, 4});
        keisan::TensorViewND<float, 4> Cf_v(Cf_buf.data(), {4, 6, 5, 4});
        keisan::contract_nd(
            Af_v, Bf_v, keisan::noalias(Cf_v),
            std::array<std::size_t, 2>{2, 3}, std::array<std::size_t, 2>{0, 1},
            1.1f, -0.3f, std::span<float>(zc_f)
        );
        expect_vectors_near(Cf_buf, to_eigen_vec(Cf_exp_vec), Tolerance::for_type<float>(), "contract_nd float rank-4 zero-copy");
    }

    // 2. std::complex<double>: ConjTrans zero-copy + ConjNoTrans packed fallback.
    {
        using C = std::complex<double>;
        constexpr std::size_t m = 18, k = 22, n = 16;
        using CMat = Eigen::Matrix<C, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        CMat A_km(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(m));
        CMat B_nk(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
        CMat C_init(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n));
        for (std::size_t i = 0; i < k; ++i)
            for (std::size_t j = 0; j < m; ++j)
                A_km(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                    C(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0));
        for (std::size_t i = 0; i < n; ++i)
            for (std::size_t j = 0; j < k; ++j)
                B_nk(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                    C(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0));
        for (std::size_t i = 0; i < m; ++i)
            for (std::size_t j = 0; j < n; ++j)
                C_init(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                    C(rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5));
        const C alpha(0.9, -0.4), beta(-0.3, 0.7);
        const CMat C_exp_hh = alpha * (A_km.adjoint() * B_nk.adjoint()) + beta * C_init;

        std::vector<C> A_buf(A_km.data(), A_km.data() + k * m);
        std::vector<C> B_buf(B_nk.data(), B_nk.data() + n * k);
        std::vector<C> C_buf(C_init.data(), C_init.data() + m * n);
        std::vector<C> zc_c(keisan::gemm_scratch_size<C>(m, n, k));
        keisan::TensorViewND<const C, 2> A_v(A_buf.data(), {k, m});
        keisan::TensorViewND<const C, 2> B_v(B_buf.data(), {n, k});
        keisan::TensorViewND<C, 2> C_v(C_buf.data(), {m, n});
        keisan::contract_nd(
            A_v, B_v, C_v,
            std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{1},
            alpha, beta, std::span<C>(zc_c), keisan::ContractNdOptions{1, true, true}
        );
        const double tol = 1e-11;
        for (std::size_t i = 0; i < m * n; ++i) {
            EXPECT_NEAR(std::real(C_buf[i]), std::real(C_exp_hh.data()[i]), tol);
            EXPECT_NEAR(std::imag(C_buf[i]), std::imag(C_exp_hh.data()[i]), tol);
        }

        // ConjNoTrans packed fallback: A[m, k] conjugated, B[k, n] normal (row-major).
        const Eigen::Map<const CMat> A_mk_map(
            A_buf.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(k)
        );
        const Eigen::Map<const CMat> B_kn_map(
            B_buf.data(), static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(n)
        );
        const CMat C_exp_cn = alpha * (A_mk_map.conjugate() * B_kn_map) + beta * C_init;
        C_buf.assign(C_init.data(), C_init.data() + m * n);
        keisan::TensorViewND<const C, 2> A_mk(A_buf.data(), {m, k});
        keisan::TensorViewND<const C, 2> B_kn(B_buf.data(), {k, n});
        std::vector<C> full_c(keisan::contract_nd_scratch_size<C>(
            A_mk.shape(), B_kn.shape(), std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0}
        ));
        keisan::contract_nd(
            A_mk, B_kn, C_v,
            std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0},
            alpha, beta, std::span<C>(full_c), keisan::ContractNdOptions{1, true, false}
        );
        for (std::size_t i = 0; i < m * n; ++i) {
            EXPECT_NEAR(std::real(C_buf[i]), std::real(C_exp_cn.data()[i]), tol);
            EXPECT_NEAR(std::imag(C_buf[i]), std::imag(C_exp_cn.data()[i]), tol);
        }
    }

    // 3. Aliased C == A == B (double) with scratch.
    {
        constexpr std::size_t n = 16;
        const auto A_e = make_row_major_matrix<double>(rng, n, n, -1.0, 1.0);
        const RowMajorMatrix<double> C_exp = 1.2 * (A_e * A_e) - 0.5 * A_e;
        const std::vector<double> C_exp_vec(C_exp.data(), C_exp.data() + n * n);
        std::vector<double> buf(A_e.data(), A_e.data() + n * n);
        keisan::TensorViewND<const double, 2> A_v(buf.data(), {n, n});
        keisan::TensorViewND<double, 2> C_v(buf.data(), {n, n});
        const std::array<std::size_t, 1> ax_a{1}, ax_b{0};
        std::vector<double> scratch(keisan::contract_nd_scratch_size<double>(
            A_v.shape(), A_v.shape(), ax_a, ax_b
        ));
        keisan::contract_nd(A_v, A_v, C_v, ax_a, ax_b, 1.2, -0.5, std::span<double>(scratch));
        expect_vectors_near(buf, to_eigen_vec(C_exp_vec), Tolerance::for_type<double>(), "contract_nd aliased A=A*A");
    }

    // 4. Parallel GEMM lowering (max_threads = 0, 2, 4) vs Eigen.
    {
        constexpr std::size_t m = 64, k = 32, n = 64;
        const auto A_e = make_row_major_matrix<double>(rng, m, k, -1.0, 1.0);
        const auto B_e = make_row_major_matrix<double>(rng, k, n, -1.0, 1.0);
        const auto C_init = make_row_major_matrix<double>(rng, m, n, -0.5, 0.5);
        const RowMajorMatrix<double> C_exp = 0.75 * (A_e * B_e) + 0.25 * C_init;
        const std::vector<double> C_exp_vec(C_exp.data(), C_exp.data() + m * n);
        std::vector<double> A_buf(A_e.data(), A_e.data() + m * k);
        std::vector<double> B_buf(B_e.data(), B_e.data() + k * n);
        keisan::TensorViewND<const double, 2> A_v(A_buf.data(), {m, k});
        keisan::TensorViewND<const double, 2> B_v(B_buf.data(), {k, n});
        const std::array<std::size_t, 1> ax_a{1}, ax_b{0};
        for (std::size_t t : {std::size_t{0}, std::size_t{2}, std::size_t{4}}) {
            std::vector<double> C_buf(C_init.data(), C_init.data() + m * n);
            keisan::TensorViewND<double, 2> C_v(C_buf.data(), {m, n});
            const std::size_t need = keisan::contract_nd_scratch_size<double>(
                A_v.shape(), B_v.shape(), ax_a, ax_b, t
            );
            std::vector<double> scratch(need);
            keisan::contract_nd(A_v, B_v, C_v, ax_a, ax_b, 0.75, 0.25, std::span<double>(scratch), t);
            expect_vectors_near(C_buf, to_eigen_vec(C_exp_vec), Tolerance::for_type<double>(), "contract_nd parallel GEMM");
        }
    }

    // 5. High-rank (> 32) packing helper vs Eigen GEMM.
    {
        constexpr std::size_t R = 34;
        std::array<std::size_t, R> sh{};
        sh.fill(1);
        sh[0] = 2;
        sh[16] = 3;
        sh[33] = 4;
        std::array<std::ptrdiff_t, R> st{};
        std::size_t numel = 0;
        ASSERT_TRUE(keisan::detail::compute_contiguous_strides_checked(sh, st, numel));
        std::vector<double> a_raw(numel);
        for (std::size_t i = 0; i < numel; ++i) a_raw[i] = rng.uniform(-1.0, 1.0);
        std::vector<std::size_t> free_a;
        for (std::size_t d = 0; d < R; ++d) {
            if (d != 33) free_a.push_back(d);
        }
        const std::array<std::size_t, 1> ax_k{33};
        std::vector<double> a_mk(6 * 4, 0.0);
        keisan::detail::pack_tensor_to_mat_mk(a_raw.data(), sh, st, free_a, ax_k, 6, 4, a_mk.data());
        const auto B_e = make_row_major_matrix<double>(rng, 4, 5, -1.0, 1.0);
        Eigen::Map<const RowMajorMatrix<double>> A_map(a_mk.data(), 6, 4);
        const RowMajorMatrix<double> C_exp = A_map * B_e;
        const std::vector<double> C_exp_vec(C_exp.data(), C_exp.data() + 30);
        std::vector<double> B_buf(B_e.data(), B_e.data() + 20);
        std::vector<double> C_buf(30, 0.0);
        keisan::gemm(
            keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
            6, 5, 4, 1.0, a_mk.data(), 4, B_buf.data(), 5, 0.0, C_buf.data(), 5
        );
        expect_vectors_near(C_buf, to_eigen_vec(C_exp_vec), Tolerance::for_type<double>(), "high-rank pack + gemm");
    }
}
