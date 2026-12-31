#include "common.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using namespace keisan_diff;

template<typename T>
std::vector<T> pack_tensor_view_3d(keisan::TensorView3D<const T> view) {
    const std::size_t nx = view.nx();
    const std::size_t ny = view.ny();
    const std::size_t nz = view.nz();
    std::vector<T> packed(nx * ny * nz);
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                packed[x + y * nx + z * nx * ny] = view(x, y, z);
            }
        }
    }
    return packed;
}

template<typename T>
void test_views_matvec_impl(std::uint64_t seed) {
    Rng rng(seed);
    const std::size_t full_r = 10;
    const std::size_t full_c = 13;
    const auto A_full = make_row_major_matrix<T>(rng, full_r, full_c, T{-1.5}, T{1.5});
    std::vector<T> A_buf(A_full.data(), A_full.data() + full_r * full_c);

    keisan::MatrixView<T> full_view(A_buf.data(), full_r, full_c);
    const std::size_t r0 = 2;
    const std::size_t c0 = 3;
    const std::size_t sr = 5;
    const std::size_t sc = 7;
    auto sub = full_view.subview(r0, c0, sr, sc);
    EXPECT_FALSE(sub.is_contiguous());

    const RowMajorMatrix<T> A_sub = A_full.block(
        static_cast<Eigen::Index>(r0), static_cast<Eigen::Index>(c0),
        static_cast<Eigen::Index>(sr), static_cast<Eigen::Index>(sc)
    );

    const auto x_vec = rng.make_vector<T>(sc, T{-2.0}, T{2.0});
    std::vector<T> y_vec(sr, T{0});
    keisan::WorkspaceArena arena(1024);

    // WorkspaceArena overload
    keisan::matvec(keisan::MatrixView<const T>(sub), std::span<const T>(x_vec), std::span<T>(y_vec), arena);
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected = A_sub * to_eigen_vec(x_vec);
    expect_vectors_near(y_vec, expected, Tolerance::for_type<T>(), "MatrixView matvec strided+arena");

    // Aliased in-place with scratch
    std::vector<T> alias_buf(std::max(sr, sc), T{0});
    std::copy(x_vec.begin(), x_vec.end(), alias_buf.begin());
    std::vector<T> scratch(sr);
    keisan::matvec(
        keisan::MatrixView<const T>(sub),
        std::span<const T>(alias_buf.data(), sc),
        std::span<T>(alias_buf.data(), sr),
        std::span<T>(scratch)
    );
    expect_vectors_near(std::span<const T>(alias_buf.data(), sr), expected, Tolerance::for_type<T>(), "MatrixView matvec aliased");

    // Transposed on strided subview
    const auto xt_vec = rng.make_vector<T>(sr, T{-2.0}, T{2.0});
    std::vector<T> yt_vec(sc, T{0});
    keisan::matvec_transposed(keisan::MatrixView<const T>(sub), std::span<const T>(xt_vec), std::span<T>(yt_vec), arena);
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected_t = A_sub.transpose() * to_eigen_vec(xt_vec);
    expect_vectors_near(yt_vec, expected_t, Tolerance::for_type<T>(), "MatrixView matvec_transposed strided+arena");
}

template<typename T, keisan::Axis AxisDir>
void test_views_contract_axis_strided_impl(std::uint64_t seed) {
    Rng rng(seed);
    constexpr std::size_t nx = 5;
    constexpr std::size_t ny = 6;
    constexpr std::size_t nz = 4;
    constexpr std::size_t out_dim = 7;
    constexpr std::size_t in_dim = (AxisDir == keisan::Axis::X) ? nx : ((AxisDir == keisan::Axis::Y) ? ny : nz);
    constexpr std::size_t out_nx = (AxisDir == keisan::Axis::X) ? out_dim : nx;
    constexpr std::size_t out_ny = (AxisDir == keisan::Axis::Y) ? out_dim : ny;
    constexpr std::size_t out_nz = (AxisDir == keisan::Axis::Z) ? out_dim : nz;

    const auto M_eigen = make_row_major_matrix<T>(rng, out_dim, in_dim, T{-1.5}, T{1.5});
    std::vector<T> M_flat(M_eigen.data(), M_eigen.data() + out_dim * in_dim);
    keisan::MatrixView<const T> M_view(M_flat.data(), out_dim, in_dim);

    const std::size_t big_nx = 8;
    const std::size_t big_ny = 9;
    const std::size_t big_nz = 7;
    const auto big_in = rng.make_vector<T>(big_nx * big_ny * big_nz, T{-1.0}, T{1.0});
    std::vector<T> big_out(10 * 10 * 9, T{0});

    keisan::TensorView3D<const T> big_in_v(big_in.data(), big_nx, big_ny, big_nz);
    keisan::TensorView3D<T> big_out_v(big_out.data(), 10, 10, 9);

    auto sub_in = big_in_v.subview(1, 2, 1, nx, ny, nz);
    auto sub_out = big_out_v.subview(1, 1, 1, out_nx, out_ny, out_nz);
    EXPECT_FALSE(sub_in.is_contiguous());
    EXPECT_FALSE(sub_out.is_contiguous());

    keisan::WorkspaceArena arena(4096);
    keisan::contract_axis<AxisDir>(M_view, sub_in, sub_out, arena);

    const auto sub_in_packed = pack_tensor_view_3d(sub_in);
    const auto sub_out_packed = pack_tensor_view_3d(keisan::TensorView3D<const T>(sub_out));
    const auto expected = eigen_contract_reference<T>(AxisDir, M_eigen, sub_in_packed, nx, ny, nz);
    expect_vectors_near(sub_out_packed, expected, Tolerance::for_type<T>(), "TensorView3D contract_axis strided");
}

template<keisan::Axis AxisDir>
void test_views_contract_axis_batched_impl(std::uint64_t seed) {
    Rng rng(seed);
    constexpr std::size_t batch = 4;
    constexpr std::size_t nx = 5;
    constexpr std::size_t ny = 6;
    constexpr std::size_t nz = 4;
    constexpr std::size_t out_dim = 7;
    constexpr std::size_t in_dim = (AxisDir == keisan::Axis::X) ? nx : ((AxisDir == keisan::Axis::Y) ? ny : nz);
    constexpr std::size_t out_nx = (AxisDir == keisan::Axis::X) ? out_dim : nx;
    constexpr std::size_t out_ny = (AxisDir == keisan::Axis::Y) ? out_dim : ny;
    constexpr std::size_t out_nz = (AxisDir == keisan::Axis::Z) ? out_dim : nz;

    const auto M_eigen = make_row_major_matrix<double>(rng, out_dim, in_dim, -1.5, 1.5);
    std::vector<double> M_flat(M_eigen.data(), M_eigen.data() + out_dim * in_dim);
    keisan::MatrixView<const double> M_view(M_flat.data(), out_dim, in_dim);

    const std::size_t in_elem = nx * ny * nz;
    const std::size_t out_elem = out_nx * out_ny * out_nz;
    const auto in_buf = rng.make_vector<double>(batch * in_elem, -2.0, 2.0);
    std::vector<double> out_buf(batch * out_elem, 0.0);

    // 1) Flat-buffer span overload
    keisan::contract_axis_batched<AxisDir>(
        M_view, std::span<const double>(in_buf), std::span<double>(out_buf), nx, ny, nz, batch
    );

    for (std::size_t b = 0; b < batch; ++b) {
        std::vector<double> in_b(
            in_buf.begin() + static_cast<std::ptrdiff_t>(b * in_elem),
            in_buf.begin() + static_cast<std::ptrdiff_t>((b + 1) * in_elem)
        );
        std::vector<double> out_b(
            out_buf.begin() + static_cast<std::ptrdiff_t>(b * out_elem),
            out_buf.begin() + static_cast<std::ptrdiff_t>((b + 1) * out_elem)
        );
        const auto expected = eigen_contract_reference<double>(AxisDir, M_eigen, in_b, nx, ny, nz);
        expect_vectors_near(out_b, expected, Tolerance::for_type<double>(), "views contract_axis_batched flat");
    }

    // 2) std::span<const TensorView3D> / std::span<TensorView3D> overload with WorkspaceArena
    std::vector<double> out_views_buf(batch * out_elem, 0.0);
    std::vector<keisan::TensorView3D<const double>> in_views;
    std::vector<keisan::TensorView3D<double>> out_views;
    for (std::size_t b = 0; b < batch; ++b) {
        in_views.emplace_back(in_buf.data() + b * in_elem, nx, ny, nz);
        out_views.emplace_back(out_views_buf.data() + b * out_elem, out_nx, out_ny, out_nz);
    }
    keisan::WorkspaceArena arena(8192);
    keisan::contract_axis_batched<AxisDir>(
        M_view,
        std::span<const keisan::TensorView3D<const double>>(in_views),
        std::span<keisan::TensorView3D<double>>(out_views),
        arena
    );
    expect_vectors_near(out_views_buf, out_buf, Tolerance::exact(), "views contract_axis_batched span<TensorView3D>");
}

} // namespace

TEST(EigenViewsTest, MatrixViewMethodsAndConversions) {
    KEISAN_CONTRACT("views.matrix.contract", "views.mdspan.interop");
    Rng rng(10001);
    constexpr std::size_t R = 4;
    constexpr std::size_t C = 5;
    const auto M = make_row_major_matrix<double>(rng, R, C, -1.0, 1.0);
    std::vector<double> m_buf(M.data(), M.data() + M.size());

    // Static-extent constructors (pointer & span) and static->dynamic / const conversions
    keisan::MatrixView<double, R, C> mv_static(std::span<double, R * C>(m_buf.data(), R * C));
    keisan::MatrixView<const double> mv_dyn_const = mv_static;
    EXPECT_EQ(mv_dyn_const.rows(), R);
    EXPECT_EQ(mv_dyn_const.cols(), C);
    EXPECT_EQ(mv_dyn_const.size(), R * C);
    EXPECT_FALSE(mv_dyn_const.empty());
    EXPECT_TRUE(mv_dyn_const.is_contiguous());
    EXPECT_EQ(mv_dyn_const.span().size(), R * C);

    for (std::size_t r = 0; r < R; ++r) {
        auto row_span = mv_static.row(r);
        for (std::size_t c = 0; c < C; ++c) {
            expect_exact_scalars(
                mv_static(r, c),
                M(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "MatrixView()"
            );
            expect_exact_scalars(
                row_span[c],
                M(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "MatrixView::row"
            );
        }
    }
    auto col2 = mv_static.col(2);
    for (std::size_t r = 0; r < R; ++r) {
        expect_exact_scalars(col2[r], M(static_cast<Eigen::Index>(r), 2), "MatrixView::col");
    }

    // Subview (non-contiguous) and error checks
    auto sub = mv_dyn_const.subview(1, 1, 2, 3);
    EXPECT_FALSE(sub.is_contiguous());
    EXPECT_EQ(sub.row_stride(), C);
    expect_exact_scalars(sub(1, 2), M(2, 3), "MatrixView::subview");

    EXPECT_THROW((void)sub.span(), std::logic_error);
    EXPECT_THROW((void)mv_dyn_const.subview(2, 0, 3, 2), std::out_of_range);

#if defined(KEISAN_HAS_STD_MDSPAN)
    auto md = mv_static.to_mdspan();
    keisan::MatrixView<double, R, C> mv_roundtrip(md);
    EXPECT_EQ(mv_roundtrip.rows(), R);
    EXPECT_EQ(mv_roundtrip.cols(), C);
    expect_exact_scalars(mv_roundtrip(2, 3), M(2, 3), "MatrixView mdspan roundtrip");
#endif
}

TEST(EigenViewsTest, TensorView3DMethodsAndConversions) {
    KEISAN_CONTRACT("views.tensor3d.contract", "views.mdspan.interop");
    Rng rng(10002);
    constexpr std::size_t Nx = 3;
    constexpr std::size_t Ny = 4;
    constexpr std::size_t Nz = 5;
    const auto t_buf = rng.make_vector<double>(Nx * Ny * Nz, -1.0, 1.0);

    keisan::TensorView3D<const double, Nx, Ny, Nz> tv_static(
        std::span<const double, Nx * Ny * Nz>(t_buf.data(), Nx * Ny * Nz)
    );
    keisan::TensorView3D<const double> tv = tv_static;
    EXPECT_EQ(tv.nx(), Nx);
    EXPECT_EQ(tv.ny(), Ny);
    EXPECT_EQ(tv.nz(), Nz);
    EXPECT_EQ(tv.size(), Nx * Ny * Nz);
    EXPECT_FALSE(tv.empty());
    EXPECT_TRUE(tv.is_contiguous());
    EXPECT_EQ(tv.span().size(), Nx * Ny * Nz);

    auto slice2 = tv.slice_z(2);
    EXPECT_EQ(slice2.rows(), Ny);
    EXPECT_EQ(slice2.cols(), Nx);
    expect_exact_scalars(slice2(3, 1), tv(1, 3, 2), "TensorView3D::slice_z");
    expect_exact_scalars(tv.pencil_x(2, 3)[1], tv(1, 2, 3), "TensorView3D::pencil_x");
    expect_exact_scalars(tv.pencil_y(1, 3)[2], tv(1, 2, 3), "TensorView3D::pencil_y");
    expect_exact_scalars(tv.pencil_z(1, 2)[3], tv(1, 2, 3), "TensorView3D::pencil_z");

    auto sub = tv.subview(1, 1, 1, 2, 2, 3);
    EXPECT_FALSE(sub.is_contiguous());
    expect_exact_scalars(sub(1, 1, 2), tv(2, 2, 3), "TensorView3D::subview");

    EXPECT_THROW((void)sub.span(), std::logic_error);
    EXPECT_THROW((void)tv.subview(1, 0, 0, 3, 2, 2), std::out_of_range);

#if defined(KEISAN_HAS_STD_MDSPAN)
    auto t_md = tv.to_mdspan();
    keisan::TensorView3D<const double> tv_roundtrip(t_md);
    EXPECT_EQ(tv_roundtrip.nx(), Nx);
    EXPECT_EQ(tv_roundtrip.ny(), Ny);
    EXPECT_EQ(tv_roundtrip.nz(), Nz);
    expect_exact_scalars(tv_roundtrip(1, 2, 3), tv(1, 2, 3), "TensorView3D mdspan roundtrip");
#endif
}

TEST(EigenViewsTest, MatvecStridedAliasedAndStatic) {
    KEISAN_CONTRACT("views.matrix.tensor.contract", "tensor.matvec.aliasing");
    test_views_matvec_impl<float>(3001);
    test_views_matvec_impl<double>(3002);

    // Static MatrixView<T, R, C> with static spans
    Rng rng(3003);
    constexpr std::size_t R = 4;
    constexpr std::size_t C = 6;
    const auto A = make_row_major_matrix<double>(rng, R, C, -1.0, 1.0);
    std::array<double, R * C> A_arr{};
    std::copy(A.data(), A.data() + R * C, A_arr.begin());
    const auto x_vec = rng.make_vector<double>(C, -1.0, 1.0);
    std::array<double, C> x_arr{};
    std::copy(x_vec.begin(), x_vec.end(), x_arr.begin());
    std::array<double, R> y_arr{};

    keisan::MatrixView<const double, R, C> mv(A_arr.data());
    keisan::matvec(mv, std::span<const double, C>(x_arr), std::span<double, R>(y_arr));
    expect_vectors_near(
        std::span<const double>(y_arr), A * to_eigen_vec(x_vec),
        Tolerance::for_type<double>(), "MatrixView static matvec"
    );

    const auto xt_vec = rng.make_vector<double>(R, -1.0, 1.0);
    std::array<double, R> xt_arr{};
    std::copy(xt_vec.begin(), xt_vec.end(), xt_arr.begin());
    std::array<double, C> yt_arr{};
    keisan::matvec_transposed(mv, std::span<const double, R>(xt_arr), std::span<double, C>(yt_arr));
    expect_vectors_near(
        std::span<const double>(yt_arr), A.transpose() * to_eigen_vec(xt_vec),
        Tolerance::for_type<double>(), "MatrixView static matvec_transposed"
    );
}

TEST(EigenViewsTest, ContractAxisStridedAllAxes) {
    KEISAN_CONTRACT("views.tensor3d.contract", "tensor.contract_axis.dense_reference");
    test_views_contract_axis_strided_impl<float, keisan::Axis::X>(11001);
    test_views_contract_axis_strided_impl<double, keisan::Axis::X>(11002);
    test_views_contract_axis_strided_impl<float, keisan::Axis::Y>(11003);
    test_views_contract_axis_strided_impl<double, keisan::Axis::Y>(11004);
    test_views_contract_axis_strided_impl<float, keisan::Axis::Z>(11005);
    test_views_contract_axis_strided_impl<double, keisan::Axis::Z>(11006);

    // Aliased in-place TensorView3D contraction (square)
    Rng rng(11007);
    constexpr std::size_t nx = 4;
    constexpr std::size_t ny = 4;
    constexpr std::size_t nz = 4;
    const auto M_eigen = make_row_major_matrix<double>(rng, nx, nx, -1.0, 1.0);
    std::vector<double> M_flat(M_eigen.data(), M_eigen.data() + nx * nx);
    auto buf = rng.make_vector<double>(nx * ny * nz, -1.0, 1.0);
    const auto expected = eigen_contract_reference<double>(keisan::Axis::X, M_eigen, buf, nx, ny, nz);
    keisan::MatrixView<const double> M_view(M_flat.data(), nx, nx);
    keisan::TensorView3D<double> tv(buf.data(), nx, ny, nz);
    keisan::contract_axis<keisan::Axis::X>(M_view, keisan::TensorView3D<const double>(tv), tv);
    expect_vectors_near(buf, expected, Tolerance::for_type<double>(), "TensorView3D contract_axis aliased");
}

TEST(EigenViewsTest, ContractAxisBatchedAllAxesAndCrossAlias) {
    KEISAN_CONTRACT("views.tensor3d.contract", "tensor.contract_axis_batched.aliasing");
    test_views_contract_axis_batched_impl<keisan::Axis::X>(12001);
    test_views_contract_axis_batched_impl<keisan::Axis::Y>(12002);
    test_views_contract_axis_batched_impl<keisan::Axis::Z>(12003);

    // Cross-batch aliasing: out_views[0] aliases in_views[1], out_views[1] aliases in_views[0]
    Rng rng(12004);
    constexpr std::size_t nx = 4;
    constexpr std::size_t ny = 4;
    constexpr std::size_t nz = 4;
    constexpr std::size_t elem = nx * ny * nz;
    const auto M_eigen = make_row_major_matrix<double>(rng, nx, nx, -1.0, 1.0);
    std::vector<double> M_flat(M_eigen.data(), M_eigen.data() + nx * nx);
    keisan::MatrixView<const double> M_view(M_flat.data(), nx, nx);

    auto buf = rng.make_vector<double>(2 * elem, -1.0, 1.0);
    std::vector<double> in0(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(elem));
    std::vector<double> in1(buf.begin() + static_cast<std::ptrdiff_t>(elem), buf.end());
    const auto exp0 = eigen_contract_reference<double>(keisan::Axis::Y, M_eigen, in0, nx, ny, nz);
    const auto exp1 = eigen_contract_reference<double>(keisan::Axis::Y, M_eigen, in1, nx, ny, nz);

    std::vector<keisan::TensorView3D<const double>> in_views = {
        keisan::TensorView3D<const double>(buf.data(), nx, ny, nz),
        keisan::TensorView3D<const double>(buf.data() + elem, nx, ny, nz)
    };
    std::vector<keisan::TensorView3D<double>> out_views = {
        keisan::TensorView3D<double>(buf.data() + elem, nx, ny, nz),
        keisan::TensorView3D<double>(buf.data(), nx, ny, nz)
    };
    std::vector<double> scratch(2 * elem);
    keisan::contract_axis_batched<keisan::Axis::Y>(
        M_view,
        std::span<const keisan::TensorView3D<const double>>(in_views),
        std::span<keisan::TensorView3D<double>>(out_views),
        std::span<double>(scratch)
    );

    std::vector<double> actual_out0(buf.begin() + static_cast<std::ptrdiff_t>(elem), buf.end());
    std::vector<double> actual_out1(buf.begin(), buf.begin() + static_cast<std::ptrdiff_t>(elem));
    expect_vectors_near(actual_out0, exp0, Tolerance::for_type<double>(), "cross-aliased out[0]");
    expect_vectors_near(actual_out1, exp1, Tolerance::for_type<double>(), "cross-aliased out[1]");
}

TEST(EigenViewsTest, NoAliasMatvecGemmAndContractAxisMatchEigen) {
    KEISAN_CONTRACT("views.noalias.proxy", "views.tensor3d.contract", "core.expression.aliasing");
    Rng rng(13001);

    // 1. MatrixView matvec & matvec_transposed (strided, noalias)
    const std::size_t full_r = 9;
    const std::size_t full_c = 11;
    const auto A_full = make_row_major_matrix<double>(rng, full_r, full_c, -2.0, 2.0);
    std::vector<double> A_buf(A_full.data(), A_full.data() + full_r * full_c);
    keisan::MatrixView<const double> A_sub_v = keisan::MatrixView<const double>(A_buf.data(), full_r, full_c).subview(1, 2, 6, 7);
    const RowMajorMatrix<double> A_sub = A_full.block(1, 2, 6, 7);

    const auto x_vec = rng.make_vector<double>(7, -1.5, 1.5);
    std::vector<double> y_noalias(6, 0.0);
    keisan::matvec(A_sub_v, std::span<const double>(x_vec), keisan::noalias(y_noalias));
    expect_vectors_near(y_noalias, A_sub * to_eigen_vec(x_vec), Tolerance::for_type<double>(), "matvec noalias");

    const auto xt_vec = rng.make_vector<double>(6, -1.5, 1.5);
    std::vector<double> yt_noalias(7, 0.0);
    keisan::matvec_transposed(A_sub_v, std::span<const double>(xt_vec), keisan::noalias(yt_noalias));
    expect_vectors_near(yt_noalias, A_sub.transpose() * to_eigen_vec(xt_vec), Tolerance::for_type<double>(), "matvec_transposed noalias");

    // 2. GEMM (NoTrans/Trans, padded C, noalias vs checked)
    const auto gA_e = make_row_major_matrix<double>(rng, 8, 9, -1.0, 1.0);
    const auto gB_e = make_row_major_matrix<double>(rng, 7, 9, -1.0, 1.0);
    const auto gC_init = make_row_major_matrix<double>(rng, 8, 7, -0.5, 0.5);
    std::vector<double> gA_buf(gA_e.data(), gA_e.data() + 8 * 9);
    std::vector<double> gB_buf(gB_e.data(), gB_e.data() + 7 * 9);
    std::vector<double> gC_buf(8 * 10, 0.0);
    for (std::size_t r = 0; r < 8; ++r) {
        for (std::size_t c = 0; c < 7; ++c) {
            gC_buf[r * 10 + c] = gC_init(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
        }
    }
    const double alpha = 1.75;
    const double beta = -0.5;
    const RowMajorMatrix<double> gC_exp = alpha * (gA_e * gB_e.transpose()) + beta * gC_init;
    keisan::MatrixView<const double> gA_v(gA_buf.data(), 8, 9);
    keisan::MatrixView<const double> gB_v(gB_buf.data(), 7, 9);
    keisan::MatrixView<double> gC_v(gC_buf.data(), 8, 7, 10);
    keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::Trans, alpha, gA_v, gB_v, beta, keisan::noalias(gC_v));
    for (std::size_t r = 0; r < 8; ++r) {
        for (std::size_t c = 0; c < 7; ++c) {
            EXPECT_NEAR(gC_v(r, c), gC_exp(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)), 1e-12);
        }
    }

    // 3. contract_axis and contract_axis_batched (noalias, X/Y/Z)
    constexpr std::size_t nx = 4, ny = 5, nz = 3, od = 6;
    const auto op_e = make_row_major_matrix<double>(rng, od, ny, -1.0, 1.0);
    std::vector<double> op_buf(op_e.data(), op_e.data() + od * ny);
    keisan::MatrixView<const double> op_v(op_buf.data(), od, ny);
    const auto in0 = rng.make_vector<double>(nx * ny * nz, -1.0, 1.0);
    const auto in1 = rng.make_vector<double>(nx * ny * nz, -1.0, 1.0);
    std::vector<double> out0(nx * od * nz, 0.0);
    std::vector<double> out1(nx * od * nz, 0.0);
    const auto exp0 = eigen_contract_reference<double>(keisan::Axis::Y, op_e, in0, nx, ny, nz);
    const auto exp1 = eigen_contract_reference<double>(keisan::Axis::Y, op_e, in1, nx, ny, nz);

    keisan::TensorView3D<const double> in0_v(in0.data(), nx, ny, nz);
    keisan::TensorView3D<const double> in1_v(in1.data(), nx, ny, nz);
    keisan::TensorView3D<double> out0_v(out0.data(), nx, od, nz);
    keisan::TensorView3D<double> out1_v(out1.data(), nx, od, nz);
    keisan::contract_axis<keisan::Axis::Y>(op_v, in0_v, keisan::noalias(out0_v));
    expect_vectors_near(out0, exp0, Tolerance::for_type<double>(), "contract_axis noalias Y");

    std::ranges::fill(out0, 0.0);
    std::array<keisan::TensorView3D<const double>, 2> in_batch{in0_v, in1_v};
    std::array<keisan::TensorView3D<double>, 2> out_batch{out0_v, out1_v};
    keisan::contract_axis_batched<keisan::Axis::Y>(
        op_v,
        std::span<const keisan::TensorView3D<const double>>(in_batch),
        keisan::noalias(std::span<keisan::TensorView3D<double>>(out_batch)));
    expect_vectors_near(out0, exp0, Tolerance::for_type<double>(), "contract_axis_batched noalias[0]");
    expect_vectors_near(out1, exp1, Tolerance::for_type<double>(), "contract_axis_batched noalias[1]");
}

TEST(EigenViewsTest, TensorViewNDSliceTransposeReverseReshapeRoundTrip) {
    KEISAN_CONTRACT("views.nd.strided_ops");
    Rng rng(13001);
    constexpr std::size_t R = 6;
    constexpr std::size_t C = 8;
    const auto mat = make_row_major_matrix<double>(rng, R, C, -5.0, 5.0);
    std::vector<double> buf(mat.data(), mat.data() + R * C);

    keisan::TensorViewND<double, 2> nd(buf.data(), {R, C});
    ASSERT_TRUE(nd.is_contiguous());

    // 1. Slice round-trip vs Eigen::block
    auto sliced = nd.slice(0, 1, 5).slice(1, 2, 7);
    const RowMajorMatrix<double> eig_block = mat.block(1, 2, 4, 5);
    ASSERT_EQ(sliced.shape(), (std::array<std::size_t, 2>{4, 5}));
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 5; ++c) {
            expect_exact_scalars(
                sliced(r, c),
                eig_block(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "TensorViewND slice vs Eigen::block"
            );
        }
    }

    // 2. Stepped slice + reverse round-trip vs Eigen::seq + reverse
    auto stepped_rev = nd.slice(0, 0, R, 2).reverse(0).slice(1, 1, C, 2).reverse(1);
    ASSERT_EQ(stepped_rev.shape(), (std::array<std::size_t, 2>{3, 4}));
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            const Eigen::Index er = static_cast<Eigen::Index>((2 - r) * 2);
            const Eigen::Index ec = static_cast<Eigen::Index>(1 + (3 - c) * 2);
            expect_exact_scalars(
                stepped_rev(r, c),
                mat(er, ec),
                "TensorViewND stepped slice + reverse vs Eigen"
            );
        }
    }

    // 3. Transpose round-trip vs Eigen::transpose()
    auto tr = nd.transpose();
    const RowMajorMatrix<double> eig_tr = mat.transpose();
    ASSERT_EQ(tr.shape(), (std::array<std::size_t, 2>{C, R}));
    for (std::size_t r = 0; r < C; ++r) {
        for (std::size_t c = 0; c < R; ++c) {
            expect_exact_scalars(
                tr(r, c),
                eig_tr(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "TensorViewND transpose vs Eigen::transpose"
            );
        }
    }
    // Double transpose returns original
    auto tr_rt = tr.transpose();
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t c = 0; c < C; ++c) {
            expect_exact_scalars(
                tr_rt(r, c),
                mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "TensorViewND double transpose round-trip"
            );
        }
    }

    // 4. Reshape round-trip vs Eigen::Map<RowMajorMatrix>
    auto rs = nd.reshape<2>({4, 12});
    Eigen::Map<const RowMajorMatrix<double>> eig_rs(buf.data(), 4, 12);
    ASSERT_TRUE(rs.is_contiguous());
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 12; ++c) {
            expect_exact_scalars(
                rs(r, c),
                eig_rs(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "TensorViewND reshape vs Eigen::Map"
            );
        }
    }
    // Reshape 2D -> 3D -> 2D round-trip
    auto rs3 = rs.reshape<3>({2, 4, 6});
    auto rs_back = rs3.reshape<2>({R, C});
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t c = 0; c < C; ++c) {
            expect_exact_scalars(
                rs_back(r, c),
                mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "TensorViewND reshape 2D->3D->2D round-trip"
            );
        }
    }

    // 5. DynTensorView slice / transpose / reshape differential parity
    std::array<std::size_t, 2> dsh{R, C};
    std::array<std::ptrdiff_t, 2> dst{static_cast<std::ptrdiff_t>(C), 1};
    keisan::DynTensorView<double> dnd(buf.data(), dsh, dst);
    std::array<std::size_t, 2> s1{}, s2{}, s3{};
    std::array<std::ptrdiff_t, 2> t1{}, t2{}, t3{};
    auto dsl = dnd.slice(0, 1, 5, s1, t1).slice(1, 2, 7, s2, t2);
    auto dtr = dsl.transpose(s3, t3);
    const RowMajorMatrix<double> eig_blk_tr = eig_block.transpose();
    for (std::size_t r = 0; r < 5; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            expect_exact_scalars(
                dtr(std::array<std::size_t, 2>{r, c}),
                eig_blk_tr(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "DynTensorView slice+transpose vs Eigen"
            );
        }
    }
    std::array<std::size_t, 2> rsh{4, 12};
    std::array<std::ptrdiff_t, 2> rst{};
    auto drs = dnd.reshape(rsh, rst);
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 12; ++c) {
            expect_exact_scalars(
                drs(std::array<std::size_t, 2>{r, c}),
                eig_rs(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)),
                "DynTensorView reshape vs Eigen::Map"
            );
        }
    }
}

namespace {

template<typename Real>
void expect_complex_near(
    std::complex<Real> actual,
    std::complex<Real> expected,
    double tol,
    const char* label
) {
    const double dre = std::abs(static_cast<double>(actual.real()) - static_cast<double>(expected.real()));
    const double dim = std::abs(static_cast<double>(actual.imag()) - static_cast<double>(expected.imag()));
    const double scale = std::max({
        1.0,
        static_cast<double>(std::abs(expected)),
        static_cast<double>(std::abs(actual))
    });
    EXPECT_LE(dre, tol * scale) << label << " real mismatch: actual=" << actual << " expected=" << expected;
    EXPECT_LE(dim, tol * scale) << label << " imag mismatch: actual=" << actual << " expected=" << expected;
}

template<typename Real, keisan::UpLo Mode>
void test_eigen_self_adjoint_real(std::uint64_t seed) {
    Rng rng(seed);
    constexpr std::size_t n = 11;
    constexpr std::size_t k = 7;
    constexpr std::size_t m = 5;
    const Real qnan = std::numeric_limits<Real>::quiet_NaN();

    const auto raw_full = make_row_major_matrix<Real>(rng, n, n, Real{-1.5}, Real{1.5});
    std::vector<Real> s_buf(n * n, qnan);
    RowMajorMatrix<Real> eig_raw(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    eig_raw.setConstant(qnan);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const bool keep = (Mode == keisan::UpLo::Lower) ? (i >= j) : (i <= j);
            if (keep) {
                const Real v = raw_full(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                s_buf[i * n + j] = v;
                eig_raw(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
            }
        }
    }

    constexpr unsigned int eig_uplo = (Mode == keisan::UpLo::Lower) ? Eigen::Lower : Eigen::Upper;
    const auto eig_sa = eig_raw.template selfadjointView<eig_uplo>();
    const Eigen::Matrix<Real, Eigen::Dynamic, Eigen::Dynamic> eig_dense = eig_sa;

    const auto x_vec = rng.make_vector<Real>(n, Real{-2}, Real{2});
    const auto B_eig = make_row_major_matrix<Real>(rng, n, k, Real{-1.5}, Real{1.5});
    const auto A_eig = make_row_major_matrix<Real>(rng, m, n, Real{-1.5}, Real{1.5});
    std::vector<Real> B_buf(B_eig.data(), B_eig.data() + n * k);
    std::vector<Real> A_buf(A_eig.data(), A_eig.data() + m * n);

    keisan::SelfAdjointView<keisan::MatrixView<const Real>, Mode> ks(
        keisan::MatrixView<const Real>(s_buf.data(), n, n));

    std::vector<Real> y(n, qnan);
    std::vector<Real> dense_out(n * n, qnan);
    std::vector<Real> sb_out(n * k, qnan);
    std::vector<Real> as_out(m * n, qnan);

    keisan::matvec(ks, std::span<const Real>(x_vec), std::span<Real>(y));
    keisan::to_dense(ks, keisan::MatrixView<Real>(dense_out.data(), n, n));
    keisan::self_adjoint_product(ks, keisan::MatrixView<const Real>(B_buf.data(), n, k),
                                 keisan::MatrixView<Real>(sb_out.data(), n, k));
    keisan::self_adjoint_product(keisan::MatrixView<const Real>(A_buf.data(), m, n), ks,
                                 keisan::MatrixView<Real>(as_out.data(), m, n));

    const Eigen::Matrix<Real, Eigen::Dynamic, 1> y_ref = eig_sa * to_eigen_vec(x_vec);
    const RowMajorMatrix<Real> sb_ref = eig_sa * B_eig;
    const RowMajorMatrix<Real> as_ref = A_eig * eig_sa;

    expect_vectors_near(y, y_ref, Tolerance::for_type<Real>(), "SelfAdjointView real matvec vs Eigen");
    expect_matrices_near(keisan::MatrixView<const Real>(dense_out.data(), n, n), eig_dense,
                         Tolerance::for_type<Real>(), "SelfAdjointView real to_dense vs Eigen");
    expect_matrices_near(keisan::MatrixView<const Real>(sb_out.data(), n, k), sb_ref,
                         Tolerance::for_type<Real>(), "SelfAdjointView real S*B vs Eigen");
    expect_matrices_near(keisan::MatrixView<const Real>(as_out.data(), m, n), as_ref,
                         Tolerance::for_type<Real>(), "SelfAdjointView real A*S vs Eigen");
}

template<typename Real, keisan::UpLo Mode>
void test_eigen_self_adjoint_hermitian(std::uint64_t seed) {
    using C = std::complex<Real>;
    Rng rng(seed);
    constexpr std::size_t n = 9;
    constexpr std::size_t k = 6;
    constexpr std::size_t m = 5;
    const Real qnan = std::numeric_limits<Real>::quiet_NaN();
    const C cnan(qnan, qnan);
    const double tol = std::is_same_v<Real, float> ? 1e-4 : 1e-12;

    std::vector<C> s_buf(n * n, cnan);
    RowMajorMatrix<C> eig_raw(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    eig_raw.setConstant(cnan);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const bool keep = (Mode == keisan::UpLo::Lower) ? (i >= j) : (i <= j);
            if (keep) {
                const C v(rng.uniform<Real>(Real{-1.5}, Real{1.5}),
                          rng.uniform<Real>(Real{-1.5}, Real{1.5}));
                // Deliberately keep non-zero imaginary diagonal to verify real projection parity with Eigen.
                s_buf[i * n + j] = v;
                eig_raw(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
            }
        }
    }

    constexpr unsigned int eig_uplo = (Mode == keisan::UpLo::Lower) ? Eigen::Lower : Eigen::Upper;
    const auto eig_sa = eig_raw.template selfadjointView<eig_uplo>();
    const RowMajorMatrix<C> eig_dense = eig_sa;

    std::vector<C> x_vec(n);
    Eigen::Matrix<C, Eigen::Dynamic, 1> eig_x(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        x_vec[i] = C(rng.uniform<Real>(Real{-2}, Real{2}), rng.uniform<Real>(Real{-2}, Real{2}));
        eig_x(static_cast<Eigen::Index>(i)) = x_vec[i];
    }

    RowMajorMatrix<C> B_eig(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
    std::vector<C> B_buf(n * k);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            const C v(rng.uniform<Real>(Real{-1.5}, Real{1.5}), rng.uniform<Real>(Real{-1.5}, Real{1.5}));
            B_buf[i * k + j] = v;
            B_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
        }
    }

    RowMajorMatrix<C> A_eig(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n));
    std::vector<C> A_buf(m * n);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const C v(rng.uniform<Real>(Real{-1.5}, Real{1.5}), rng.uniform<Real>(Real{-1.5}, Real{1.5}));
            A_buf[i * n + j] = v;
            A_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
        }
    }

    keisan::SelfAdjointView<keisan::MatrixView<const C>, Mode> ks(
        keisan::MatrixView<const C>(s_buf.data(), n, n));

    std::vector<C> y(n, cnan);
    std::vector<C> dense_out(n * n, cnan);
    std::vector<C> sb_out(n * k, cnan);
    std::vector<C> as_out(m * n, cnan);

    keisan::matvec(ks, std::span<const C>(x_vec), std::span<C>(y));
    keisan::to_dense(ks, keisan::MatrixView<C>(dense_out.data(), n, n));
    keisan::self_adjoint_product(ks, keisan::MatrixView<const C>(B_buf.data(), n, k),
                                 keisan::MatrixView<C>(sb_out.data(), n, k));
    keisan::self_adjoint_product(keisan::MatrixView<const C>(A_buf.data(), m, n), ks,
                                 keisan::MatrixView<C>(as_out.data(), m, n));

    const Eigen::Matrix<C, Eigen::Dynamic, 1> y_ref = eig_sa * eig_x;
    const RowMajorMatrix<C> sb_ref = eig_sa * B_eig;
    const RowMajorMatrix<C> as_ref = A_eig * eig_sa;

    for (std::size_t i = 0; i < n; ++i) {
        expect_complex_near(y[i], y_ref(static_cast<Eigen::Index>(i)), tol, "SelfAdjointView hermitian matvec vs Eigen");
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const C expected_ij = (i == j)
                ? C(eig_dense(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)).real(), Real{0})
                : eig_dense(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            expect_complex_near(dense_out[i * n + j], expected_ij, tol,
                                "SelfAdjointView hermitian to_dense vs Eigen (real diagonal projected)");
        }
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            expect_complex_near(sb_out[i * k + j],
                                sb_ref(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                                tol, "SelfAdjointView hermitian S*B vs Eigen");
        }
    }
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            expect_complex_near(as_out[i * n + j],
                                as_ref(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                                tol, "SelfAdjointView hermitian A*S vs Eigen");
        }
    }
}

template<typename T>
void test_diagonal_view_vs_eigen_impl(std::uint64_t seed) {
    Rng rng(seed);
    constexpr std::size_t rows = 7;
    constexpr std::size_t cols = 9;

    const auto d_row_vec = rng.make_vector<T>(rows, T{-2.0}, T{2.0});
    std::vector<T> d_row = d_row_vec;
    for (T& v : d_row) {
        if (std::abs(v) < 0.25) v = T{0.75}; // keep well-conditioned for solve
    }
    const auto d_col_vec = rng.make_vector<T>(cols, T{-2.0}, T{2.0});
    const auto x_vec = rng.make_vector<T>(rows, T{-3.0}, T{3.0});
    const auto A_eig = make_row_major_matrix<T>(rng, rows, cols, T{-2.0}, T{2.0});
    std::vector<T> A_buf(A_eig.data(), A_eig.data() + rows * cols);

    keisan::DiagonalView<const T> Dl(d_row);
    keisan::DiagonalView<const T> Dr(d_col_vec);
    keisan::MatrixView<const T> A(A_buf.data(), rows, cols);

    const Eigen::DiagonalMatrix<T, Eigen::Dynamic> eig_Dl = to_eigen_vec(d_row).asDiagonal();
    const Eigen::DiagonalMatrix<T, Eigen::Dynamic> eig_Dr = to_eigen_vec(d_col_vec).asDiagonal();

    // 1. matvec: y = D * x
    std::vector<T> y(rows, T{0});
    keisan::matvec(Dl, std::span<const T>(x_vec), keisan::noalias(y));
    const Eigen::Matrix<T, Eigen::Dynamic, 1> eig_y = eig_Dl * to_eigen_vec(x_vec);
    expect_vectors_near(y, eig_y, Tolerance::for_type<T>(), "DiagonalView matvec vs Eigen::DiagonalMatrix");

    // 2. diagonal_solve: D * x = b
    std::vector<T> sol(rows, T{0});
    ASSERT_EQ(keisan::diagonal_solve(Dl, std::span<const T>(x_vec), keisan::noalias(sol)),
              keisan::StructuredSolveStatus::ok);
    const Eigen::Matrix<T, Eigen::Dynamic, 1> eig_sol = eig_Dl.inverse() * to_eigen_vec(x_vec);
    expect_vectors_near(sol, eig_sol, Tolerance::for_type<T>(), "DiagonalView solve vs Eigen::DiagonalMatrix::inverse");

    // 3. Left scaling: C = D * A
    std::vector<T> Cl_buf(rows * cols, T{0});
    keisan::MatrixView<T> Cl(Cl_buf.data(), rows, cols);
    keisan::diagonal_left_scale(Dl, A, keisan::noalias(Cl));
    const RowMajorMatrix<T> eig_Cl = eig_Dl * A_eig;
    expect_vectors_near(
        std::span<const T>(Cl_buf),
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>(eig_Cl.data(), static_cast<Eigen::Index>(rows * cols)),
        Tolerance::for_type<T>(),
        "DiagonalView D*A vs Eigen::DiagonalMatrix");

    // 4. Right scaling: C = A * D
    std::vector<T> Cr_buf(rows * cols, T{0});
    keisan::MatrixView<T> Cr(Cr_buf.data(), rows, cols);
    keisan::diagonal_right_scale(A, Dr, keisan::noalias(Cr));
    const RowMajorMatrix<T> eig_Cr = A_eig * eig_Dr;
    expect_vectors_near(
        std::span<const T>(Cr_buf),
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>(eig_Cr.data(), static_cast<Eigen::Index>(rows * cols)),
        Tolerance::for_type<T>(),
        "DiagonalView A*D vs Eigen::DiagonalMatrix");

    // 5. to_dense (including strided diagonal source)
    std::vector<T> dense_buf(rows * rows, T{42});
    keisan::MatrixView<T> D_dense(dense_buf.data(), rows, rows);
    keisan::to_dense(Dl, keisan::noalias(D_dense));
    const RowMajorMatrix<T> eig_dense = eig_Dl.toDenseMatrix();
    expect_vectors_near(
        std::span<const T>(dense_buf),
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>(eig_dense.data(), static_cast<Eigen::Index>(rows * rows)),
        Tolerance::for_type<T>(),
        "DiagonalView to_dense vs Eigen::DiagonalMatrix::toDenseMatrix");

    // Strided diagonal from materialized dense matrix matches solve
    keisan::DiagonalView<const T> Dl_strided(
        keisan::StridedSpan<const T>(dense_buf.data(), rows, rows + 1));
    std::vector<T> sol_strided(rows, T{0});
    ASSERT_EQ(keisan::diagonal_solve(Dl_strided, std::span<const T>(x_vec), std::span<T>(sol_strided)),
              keisan::StructuredSolveStatus::ok);
    expect_vectors_near(sol_strided, eig_sol, Tolerance::for_type<T>(), "DiagonalView strided solve vs Eigen");
}

} // namespace

TEST(EigenViewsDifferential, SelfAdjointViewRealSymmetricLowerAndUpper) {
    KEISAN_CONTRACT("views.self_adjoint");
    test_eigen_self_adjoint_real<double, keisan::UpLo::Lower>(kDefaultSeed + 7001);
    test_eigen_self_adjoint_real<double, keisan::UpLo::Upper>(kDefaultSeed + 7002);
    test_eigen_self_adjoint_real<float, keisan::UpLo::Lower>(kDefaultSeed + 7003);
    test_eigen_self_adjoint_real<float, keisan::UpLo::Upper>(kDefaultSeed + 7004);
}

TEST(EigenViewsDifferential, SelfAdjointViewComplexHermitianLowerAndUpper) {
    KEISAN_CONTRACT("views.self_adjoint");
    test_eigen_self_adjoint_hermitian<double, keisan::UpLo::Lower>(kDefaultSeed + 7011);
    test_eigen_self_adjoint_hermitian<double, keisan::UpLo::Upper>(kDefaultSeed + 7012);
    test_eigen_self_adjoint_hermitian<float, keisan::UpLo::Lower>(kDefaultSeed + 7013);
    test_eigen_self_adjoint_hermitian<float, keisan::UpLo::Upper>(kDefaultSeed + 7014);
}

TEST(EigenViewsDifferential, DiagonalViewFloatDoubleComplex) {
    KEISAN_CONTRACT("views.diagonal", "views.diagonal.solve");
    test_diagonal_view_vs_eigen_impl<float>(0xD1A601ULL);
    test_diagonal_view_vs_eigen_impl<double>(0xD1A602ULL);

    // Complex differential test against Eigen::DiagonalMatrix<std::complex<double>>
    using cd = std::complex<double>;
    Rng rng(0xD1A603ULL);
    constexpr std::size_t rows = 5;
    constexpr std::size_t cols = 6;
    auto make_cvec = [&](std::size_t n, double lo, double hi) {
        const auto re = rng.make_vector<double>(n, lo, hi);
        const auto im = rng.make_vector<double>(n, lo, hi);
        std::vector<cd> v(n);
        for (std::size_t i = 0; i < n; ++i) v[i] = cd(re[i], im[i]);
        return v;
    };
    auto expect_cvec_near = [](std::span<const cd> actual, const auto& expected, double tol, const char* label) {
        ASSERT_EQ(actual.size(), static_cast<std::size_t>(expected.size())) << label;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const cd e = expected(static_cast<Eigen::Index>(i));
            EXPECT_NEAR(actual[i].real(), e.real(), tol) << label << " real[" << i << "]";
            EXPECT_NEAR(actual[i].imag(), e.imag(), tol) << label << " imag[" << i << "]";
        }
    };

    std::vector<cd> d_row = make_cvec(rows, -2.0, 2.0);
    for (cd& v : d_row) {
        if (std::abs(v) < 0.3) v = cd(0.75, -0.5);
    }
    const std::vector<cd> d_col = make_cvec(cols, -2.0, 2.0);
    const std::vector<cd> x_vec = make_cvec(rows, -3.0, 3.0);
    const std::vector<cd> A_buf = make_cvec(rows * cols, -2.0, 2.0);

    Eigen::Map<const Eigen::Matrix<cd, Eigen::Dynamic, 1>> eig_dl_vec(d_row.data(), static_cast<Eigen::Index>(rows));
    Eigen::Map<const Eigen::Matrix<cd, Eigen::Dynamic, 1>> eig_dr_vec(d_col.data(), static_cast<Eigen::Index>(cols));
    Eigen::Map<const Eigen::Matrix<cd, Eigen::Dynamic, 1>> eig_x(x_vec.data(), static_cast<Eigen::Index>(rows));
    Eigen::Map<const RowMajorMatrix<cd>> eig_A(A_buf.data(), static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
    const Eigen::DiagonalMatrix<cd, Eigen::Dynamic> eig_Dl = eig_dl_vec.asDiagonal();
    const Eigen::DiagonalMatrix<cd, Eigen::Dynamic> eig_Dr = eig_dr_vec.asDiagonal();

    keisan::DiagonalView<const cd> Dl(d_row);
    keisan::DiagonalView<const cd> Dr(d_col);
    keisan::MatrixView<const cd> A(A_buf.data(), rows, cols);

    std::vector<cd> y(rows);
    keisan::matvec(Dl, std::span<const cd>(x_vec), keisan::noalias(y));
    const Eigen::Matrix<cd, Eigen::Dynamic, 1> eig_y = eig_Dl * eig_x;
    expect_cvec_near(y, eig_y, 1e-12, "DiagonalView complex matvec");

    std::vector<cd> sol(rows);
    ASSERT_EQ(keisan::diagonal_solve(Dl, std::span<const cd>(x_vec), keisan::noalias(sol)),
              keisan::StructuredSolveStatus::ok);
    const Eigen::Matrix<cd, Eigen::Dynamic, 1> eig_sol = eig_Dl.inverse() * eig_x;
    expect_cvec_near(sol, eig_sol, 1e-12, "DiagonalView complex solve");

    std::vector<cd> Cl_buf(rows * cols);
    keisan::MatrixView<cd> Cl(Cl_buf.data(), rows, cols);
    keisan::diagonal_left_scale(Dl, A, keisan::noalias(Cl));
    const RowMajorMatrix<cd> eig_Cl = eig_Dl * eig_A;
    expect_cvec_near(
        Cl_buf,
        Eigen::Map<const Eigen::Matrix<cd, Eigen::Dynamic, 1>>(eig_Cl.data(), static_cast<Eigen::Index>(rows * cols)),
        1e-12, "DiagonalView complex D*A");

    std::vector<cd> Cr_buf(rows * cols);
    keisan::MatrixView<cd> Cr(Cr_buf.data(), rows, cols);
    keisan::diagonal_right_scale(A, Dr, keisan::noalias(Cr));
    const RowMajorMatrix<cd> eig_Cr = eig_A * eig_Dr;
    expect_cvec_near(
        Cr_buf,
        Eigen::Map<const Eigen::Matrix<cd, Eigen::Dynamic, 1>>(eig_Cr.data(), static_cast<Eigen::Index>(rows * cols)),
        1e-12, "DiagonalView complex A*D");

    std::vector<cd> dense_buf(rows * rows, cd(42.0, -42.0));
    keisan::MatrixView<cd> D_dense(dense_buf.data(), rows, rows);
    keisan::to_dense(Dl, keisan::noalias(D_dense));
    const RowMajorMatrix<cd> eig_dense = eig_Dl.toDenseMatrix();
    expect_cvec_near(
        dense_buf,
        Eigen::Map<const Eigen::Matrix<cd, Eigen::Dynamic, 1>>(eig_dense.data(), static_cast<Eigen::Index>(rows * rows)),
        1e-12, "DiagonalView complex to_dense");
}

namespace {

template<keisan::TriangularMode Mode>
constexpr unsigned int to_eigen_tri_mode() noexcept {
    if constexpr (Mode == keisan::TriangularMode::Lower) return Eigen::Lower;
    if constexpr (Mode == keisan::TriangularMode::Upper) return Eigen::Upper;
    if constexpr (Mode == keisan::TriangularMode::UnitLower) return Eigen::UnitLower;
    return Eigen::UnitUpper;
}

template<typename Real, keisan::TriangularMode Mode>
void test_eigen_triangular_real(std::uint64_t seed) {
    Rng rng(seed);
    constexpr std::size_t n = 9;
    constexpr std::size_t k = 6;
    constexpr std::size_t m = 5;
    const Real qnan = std::numeric_limits<Real>::quiet_NaN();
    const bool is_lower = (Mode == keisan::TriangularMode::Lower || Mode == keisan::TriangularMode::UnitLower);
    const bool is_unit = (Mode == keisan::TriangularMode::UnitLower || Mode == keisan::TriangularMode::UnitUpper);
    const Tolerance tol = Tolerance::for_type<Real>();

    std::vector<Real> t_buf(n * n, qnan);
    RowMajorMatrix<Real> eig_raw(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    eig_raw.setConstant(qnan);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const bool keep = (i == j) ? !is_unit : (is_lower ? (i > j) : (i < j));
            if (keep) {
                Real v = (i == j)
                    ? (rng.uniform<Real>(Real{1.5}, Real{3.0}) * ((i & 1u) ? Real{-1} : Real{1}))
                    : rng.uniform<Real>(Real{-0.3}, Real{0.3});
                t_buf[i * n + j] = v;
                eig_raw(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
            }
        }
    }

    constexpr unsigned int eig_mode = to_eigen_tri_mode<Mode>();
    const auto eig_tri = eig_raw.template triangularView<eig_mode>();
    const auto eig_trit = eig_raw.transpose().template triangularView<
        to_eigen_tri_mode<keisan::detail::effective_triangular_mode(Mode, keisan::TriangularOp::Transpose)>()>();
    const RowMajorMatrix<Real> eig_dense = eig_tri.toDenseMatrix();

    const auto x_vec = rng.make_vector<Real>(n, Real{-2}, Real{2});
    const auto b_vec = rng.make_vector<Real>(n, Real{-2}, Real{2});
    const auto B_eig = make_row_major_matrix<Real>(rng, n, k, Real{-1.5}, Real{1.5});
    const auto A_eig = make_row_major_matrix<Real>(rng, m, n, Real{-1.5}, Real{1.5});
    std::vector<Real> B_buf(B_eig.data(), B_eig.data() + n * k);
    std::vector<Real> A_buf(A_eig.data(), A_eig.data() + m * n);

    keisan::TriangularView<keisan::MatrixView<const Real>, Mode> kt(
        keisan::MatrixView<const Real>(t_buf.data(), n, n));

    std::vector<Real> y(n, qnan), yt(n, qnan), sol(n, qnan), solt(n, qnan);
    std::vector<Real> dense_out(n * n, qnan);
    std::vector<Real> tb_out(n * k, qnan), ttb_out(n * k, qnan);
    std::vector<Real> at_out(m * n, qnan), att_out(m * n, qnan);

    keisan::matvec(kt, std::span<const Real>(x_vec), std::span<Real>(y));
    keisan::matvec<keisan::TriangularOp::Transpose>(kt, std::span<const Real>(x_vec), std::span<Real>(yt));
    ASSERT_EQ(keisan::triangular_solve(kt, std::span<const Real>(b_vec), std::span<Real>(sol)),
              keisan::StructuredSolveStatus::ok);
    ASSERT_EQ(keisan::triangular_solve<keisan::TriangularOp::Transpose>(kt, std::span<const Real>(b_vec), std::span<Real>(solt)),
              keisan::StructuredSolveStatus::ok);
    keisan::to_dense(kt, keisan::MatrixView<Real>(dense_out.data(), n, n));
    keisan::triangular_product(kt, keisan::MatrixView<const Real>(B_buf.data(), n, k),
                               keisan::MatrixView<Real>(tb_out.data(), n, k));
    keisan::triangular_product<keisan::TriangularOp::Transpose>(
        kt, keisan::MatrixView<const Real>(B_buf.data(), n, k),
        keisan::MatrixView<Real>(ttb_out.data(), n, k));
    keisan::triangular_product(keisan::MatrixView<const Real>(A_buf.data(), m, n), kt,
                               keisan::MatrixView<Real>(at_out.data(), m, n));
    keisan::triangular_product<keisan::TriangularOp::Transpose>(
        keisan::MatrixView<const Real>(A_buf.data(), m, n), kt,
        keisan::MatrixView<Real>(att_out.data(), m, n));

    const Eigen::Matrix<Real, Eigen::Dynamic, 1> eig_x = to_eigen_vec(x_vec);
    const Eigen::Matrix<Real, Eigen::Dynamic, 1> eig_b = to_eigen_vec(b_vec);
    const Eigen::Matrix<Real, Eigen::Dynamic, 1> y_ref = eig_tri * eig_x;
    const Eigen::Matrix<Real, Eigen::Dynamic, 1> yt_ref = eig_trit * eig_x;
    const Eigen::Matrix<Real, Eigen::Dynamic, 1> sol_ref = eig_tri.solve(eig_b);
    const Eigen::Matrix<Real, Eigen::Dynamic, 1> solt_ref = eig_trit.solve(eig_b);
    const RowMajorMatrix<Real> tb_ref = eig_tri * B_eig;
    const RowMajorMatrix<Real> ttb_ref = eig_trit * B_eig;
    const RowMajorMatrix<Real> at_ref = A_eig * eig_tri;
    const RowMajorMatrix<Real> att_ref = A_eig * eig_trit;

    expect_vectors_near(y, y_ref, tol, "TriangularView real matvec vs Eigen");
    expect_vectors_near(yt, yt_ref, tol, "TriangularView real matvec^T vs Eigen");
    expect_vectors_near(sol, sol_ref, tol, "TriangularView real solve vs Eigen");
    expect_vectors_near(solt, solt_ref, tol, "TriangularView real solve^T vs Eigen");
    expect_matrices_near(keisan::MatrixView<const Real>(dense_out.data(), n, n), eig_dense,
                         tol, "TriangularView real to_dense vs Eigen");
    expect_matrices_near(keisan::MatrixView<const Real>(tb_out.data(), n, k), tb_ref,
                         tol, "TriangularView real T*B vs Eigen");
    expect_matrices_near(keisan::MatrixView<const Real>(ttb_out.data(), n, k), ttb_ref,
                         tol, "TriangularView real T^T*B vs Eigen");
    expect_matrices_near(keisan::MatrixView<const Real>(at_out.data(), m, n), at_ref,
                         tol, "TriangularView real A*T vs Eigen");
    expect_matrices_near(keisan::MatrixView<const Real>(att_out.data(), m, n), att_ref,
                         tol, "TriangularView real A*T^T vs Eigen");
}

template<typename Real, keisan::TriangularMode Mode>
void test_eigen_triangular_complex(std::uint64_t seed) {
    using C = std::complex<Real>;
    Rng rng(seed);
    constexpr std::size_t n = 8;
    constexpr std::size_t k = 5;
    constexpr std::size_t m = 4;
    const Real qnan = std::numeric_limits<Real>::quiet_NaN();
    const C cnan(qnan, qnan);
    const bool is_lower = (Mode == keisan::TriangularMode::Lower || Mode == keisan::TriangularMode::UnitLower);
    const bool is_unit = (Mode == keisan::TriangularMode::UnitLower || Mode == keisan::TriangularMode::UnitUpper);
    const double tol = std::is_same_v<Real, float> ? 1e-4 : 1e-11;

    std::vector<C> t_buf(n * n, cnan);
    RowMajorMatrix<C> eig_raw(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    eig_raw.setConstant(cnan);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const bool keep = (i == j) ? !is_unit : (is_lower ? (i > j) : (i < j));
            if (keep) {
                const C v = (i == j)
                    ? C(rng.uniform<Real>(Real{1.8}, Real{3.2}), rng.uniform<Real>(Real{-0.5}, Real{0.5}))
                    : C(rng.uniform<Real>(Real{-0.25}, Real{0.25}), rng.uniform<Real>(Real{-0.25}, Real{0.25}));
                t_buf[i * n + j] = v;
                eig_raw(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
            }
        }
    }

    constexpr unsigned int eig_mode = to_eigen_tri_mode<Mode>();
    constexpr unsigned int eig_tmode =
        to_eigen_tri_mode<keisan::detail::effective_triangular_mode(Mode, keisan::TriangularOp::ConjTranspose)>();
    const auto eig_tri = eig_raw.template triangularView<eig_mode>();
    const auto eig_trih = eig_raw.adjoint().template triangularView<eig_tmode>();

    std::vector<C> x_vec(n), b_vec(n);
    Eigen::Matrix<C, Eigen::Dynamic, 1> eig_x(static_cast<Eigen::Index>(n));
    Eigen::Matrix<C, Eigen::Dynamic, 1> eig_b(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        x_vec[i] = C(rng.uniform<Real>(Real{-2}, Real{2}), rng.uniform<Real>(Real{-2}, Real{2}));
        b_vec[i] = C(rng.uniform<Real>(Real{-2}, Real{2}), rng.uniform<Real>(Real{-2}, Real{2}));
        eig_x(static_cast<Eigen::Index>(i)) = x_vec[i];
        eig_b(static_cast<Eigen::Index>(i)) = b_vec[i];
    }

    RowMajorMatrix<C> B_eig(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
    std::vector<C> B_buf(n * k);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            const C v(rng.uniform<Real>(Real{-1.2}, Real{1.2}), rng.uniform<Real>(Real{-1.2}, Real{1.2}));
            B_buf[i * k + j] = v;
            B_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
        }
    }

    RowMajorMatrix<C> A_eig(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n));
    std::vector<C> A_buf(m * n);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const C v(rng.uniform<Real>(Real{-1.2}, Real{1.2}), rng.uniform<Real>(Real{-1.2}, Real{1.2}));
            A_buf[i * n + j] = v;
            A_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
        }
    }

    keisan::TriangularView<keisan::MatrixView<const C>, Mode> kt(
        keisan::MatrixView<const C>(t_buf.data(), n, n));

    std::vector<C> y(n, cnan), yh(n, cnan), sol(n, cnan), solh(n, cnan);
    std::vector<C> tb_out(n * k, cnan), thb_out(n * k, cnan);
    std::vector<C> at_out(m * n, cnan), ath_out(m * n, cnan);

    keisan::matvec(kt, std::span<const C>(x_vec), std::span<C>(y));
    keisan::matvec<keisan::TriangularOp::ConjTranspose>(kt, std::span<const C>(x_vec), std::span<C>(yh));
    ASSERT_EQ(keisan::triangular_solve(kt, std::span<const C>(b_vec), std::span<C>(sol)),
              keisan::StructuredSolveStatus::ok);
    ASSERT_EQ(keisan::triangular_solve<keisan::TriangularOp::ConjTranspose>(kt, std::span<const C>(b_vec), std::span<C>(solh)),
              keisan::StructuredSolveStatus::ok);
    keisan::triangular_product(kt, keisan::MatrixView<const C>(B_buf.data(), n, k),
                               keisan::MatrixView<C>(tb_out.data(), n, k));
    keisan::triangular_product<keisan::TriangularOp::ConjTranspose>(
        kt, keisan::MatrixView<const C>(B_buf.data(), n, k),
        keisan::MatrixView<C>(thb_out.data(), n, k));
    keisan::triangular_product(keisan::MatrixView<const C>(A_buf.data(), m, n), kt,
                               keisan::MatrixView<C>(at_out.data(), m, n));
    keisan::triangular_product<keisan::TriangularOp::ConjTranspose>(
        keisan::MatrixView<const C>(A_buf.data(), m, n), kt,
        keisan::MatrixView<C>(ath_out.data(), m, n));

    const Eigen::Matrix<C, Eigen::Dynamic, 1> y_ref = eig_tri * eig_x;
    const Eigen::Matrix<C, Eigen::Dynamic, 1> yh_ref = eig_trih * eig_x;
    const Eigen::Matrix<C, Eigen::Dynamic, 1> sol_ref = eig_tri.solve(eig_b);
    const Eigen::Matrix<C, Eigen::Dynamic, 1> solh_ref = eig_trih.solve(eig_b);
    const RowMajorMatrix<C> tb_ref = eig_tri * B_eig;
    const RowMajorMatrix<C> thb_ref = eig_trih * B_eig;
    const RowMajorMatrix<C> at_ref = A_eig * eig_tri;
    const RowMajorMatrix<C> ath_ref = A_eig * eig_trih;

    for (std::size_t i = 0; i < n; ++i) {
        expect_complex_near(y[i], y_ref(static_cast<Eigen::Index>(i)), tol, "TriangularView complex matvec vs Eigen");
        expect_complex_near(yh[i], yh_ref(static_cast<Eigen::Index>(i)), tol, "TriangularView complex matvec^H vs Eigen");
        expect_complex_near(sol[i], sol_ref(static_cast<Eigen::Index>(i)), tol, "TriangularView complex solve vs Eigen");
        expect_complex_near(solh[i], solh_ref(static_cast<Eigen::Index>(i)), tol, "TriangularView complex solve^H vs Eigen");
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            expect_complex_near(tb_out[i * k + j], tb_ref(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                                tol, "TriangularView complex T*B vs Eigen");
            expect_complex_near(thb_out[i * k + j], thb_ref(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                                tol, "TriangularView complex T^H*B vs Eigen");
        }
    }
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            expect_complex_near(at_out[i * n + j], at_ref(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                                tol, "TriangularView complex A*T vs Eigen");
            expect_complex_near(ath_out[i * n + j], ath_ref(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                                tol, "TriangularView complex A*T^H vs Eigen");
        }
    }
}

} // namespace

TEST(EigenViewsDifferential, TriangularViewAllModesReal) {
    KEISAN_CONTRACT("views.triangular");
    test_eigen_triangular_real<double, keisan::TriangularMode::Lower>(0x71A001ULL);
    test_eigen_triangular_real<double, keisan::TriangularMode::Upper>(0x71A002ULL);
    test_eigen_triangular_real<double, keisan::TriangularMode::UnitLower>(0x71A003ULL);
    test_eigen_triangular_real<double, keisan::TriangularMode::UnitUpper>(0x71A004ULL);
    test_eigen_triangular_real<float, keisan::TriangularMode::Lower>(0x71A005ULL);
    test_eigen_triangular_real<float, keisan::TriangularMode::Upper>(0x71A006ULL);
    test_eigen_triangular_real<float, keisan::TriangularMode::UnitLower>(0x71A007ULL);
    test_eigen_triangular_real<float, keisan::TriangularMode::UnitUpper>(0x71A008ULL);
}

TEST(EigenViewsDifferential, TriangularViewAllModesComplex) {
    KEISAN_CONTRACT("views.triangular");
    test_eigen_triangular_complex<double, keisan::TriangularMode::Lower>(0x71B001ULL);
    test_eigen_triangular_complex<double, keisan::TriangularMode::Upper>(0x71B002ULL);
    test_eigen_triangular_complex<double, keisan::TriangularMode::UnitLower>(0x71B003ULL);
    test_eigen_triangular_complex<double, keisan::TriangularMode::UnitUpper>(0x71B004ULL);
    test_eigen_triangular_complex<float, keisan::TriangularMode::Lower>(0x71B005ULL);
    test_eigen_triangular_complex<float, keisan::TriangularMode::Upper>(0x71B006ULL);
    test_eigen_triangular_complex<float, keisan::TriangularMode::UnitLower>(0x71B007ULL);
    test_eigen_triangular_complex<float, keisan::TriangularMode::UnitUpper>(0x71B008ULL);
}

TEST(EigenViewsTest, TensorViewNDBroadcastElementwiseAndNoAlias) {
    KEISAN_CONTRACT("views.nd.broadcast_expr", "views.noalias.proxy");
    using namespace keisan::ops;
    Rng rng(13002);
    constexpr std::size_t R = 7;
    constexpr std::size_t C = 13;

    const auto A_eig = make_row_major_matrix<double>(rng, R, C, -2.0, 2.0);
    const auto B_eig = make_row_major_matrix<double>(rng, R, C, -2.0, 2.0);
    const auto row_eig = rng.make_vector<double>(C, -1.5, 1.5);
    const auto col_eig = rng.make_vector<double>(R, -1.5, 1.5);

    std::vector<double> A_buf(A_eig.data(), A_eig.data() + R * C);
    std::vector<double> B_buf(B_eig.data(), B_eig.data() + R * C);
    std::vector<double> out_buf(R * C, 0.0);

    keisan::TensorViewND<const double, 2> A(A_buf.data(), {R, C});
    keisan::TensorViewND<const double, 2> B(B_buf.data(), {R, C});
    keisan::TensorViewND<const double, 1> row_v(row_eig.data(), {C});
    keisan::TensorViewND<const double, 2> col_v(col_eig.data(), {R, 1});
    keisan::TensorViewND<double, 2> out(out_buf.data(), {R, C});

    // Broadcast row + col + binary arithmetic
    keisan::noalias(out) <<= (A + row_v) * col_v - B * 0.5;
    RowMajorMatrix<double> expected =
        ((A_eig.rowwise() + to_eigen_vec(row_eig).transpose()).array().colwise() *
         to_eigen_vec(col_eig).array()) - (B_eig.array() * 0.5);
    expect_vectors_near(
        out_buf,
        Eigen::Map<const Eigen::VectorXd>(expected.data(), static_cast<Eigen::Index>(R * C)),
        Tolerance::for_type<double>(),
        "TensorViewND broadcast (A + row) * col - 0.5*B vs Eigen"
    );

    // Transposed & reversed broadcast expression vs Eigen
    std::vector<double> tr_out_buf(C * R, 0.0);
    keisan::TensorViewND<double, 2> tr_out(tr_out_buf.data(), {C, R});
    keisan::noalias(tr_out) <<= A.transpose().reverse(0) + B.transpose().reverse(1);
    const RowMajorMatrix<double> exp_tr =
        A_eig.transpose().colwise().reverse() + B_eig.transpose().rowwise().reverse();
    expect_vectors_near(
        tr_out_buf,
        Eigen::Map<const Eigen::VectorXd>(exp_tr.data(), static_cast<Eigen::Index>(C * R)),
        Tolerance::for_type<double>(),
        "TensorViewND transpose+reverse add vs Eigen"
    );

    // Broadcast FMA & elementwise math ops vs Eigen arrays
    out <<= keisan::exp(A * 0.25) + keisan::sin(row_v) + keisan::clamp(col_v, -0.5, 0.5);
    const RowMajorMatrix<double> exp_math =
        (A_eig.array() * 0.25).exp().matrix() +
        (to_eigen_vec(row_eig).array().sin().matrix().transpose()).replicate(static_cast<Eigen::Index>(R), 1) +
        (to_eigen_vec(col_eig).array().max(-0.5).min(0.5).matrix()).replicate(1, static_cast<Eigen::Index>(C));
    expect_vectors_near(
        out_buf,
        Eigen::Map<const Eigen::VectorXd>(exp_math.data(), static_cast<Eigen::Index>(R * C)),
        Tolerance::for_type<double>(),
        "TensorViewND broadcast exp+sin+clamp vs Eigen"
    );
}

namespace {

template<typename T>
void run_eigen_gemm_case(
    keisan_diff::Rng& rng,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    keisan::Transpose op_a,
    keisan::Transpose op_b,
    T alpha,
    T beta,
    std::size_t extra_lda,
    std::size_t extra_ldb,
    std::size_t extra_ldc,
    bool use_arena,
    bool use_noalias,
    bool poison_c_on_zero_beta
) {
    using namespace keisan_diff;
    const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? m : k;
    const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? k : m;
    const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? k : n;
    const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? n : k;
    const std::size_t lda = a_cols + extra_lda;
    const std::size_t ldb = b_cols + extra_ldb;
    const std::size_t ldc = n + extra_ldc;

    const auto A_eig = make_row_major_matrix<T>(rng, a_rows, a_cols, T{-1.25}, T{1.25});
    const auto B_eig = make_row_major_matrix<T>(rng, b_rows, b_cols, T{-1.25}, T{1.25});
    const auto C0_eig = make_row_major_matrix<T>(rng, m, n, T{-1.0}, T{1.0});

    const T sentinel = static_cast<T>(777.25);
    std::vector<T> A_buf(a_rows * lda, sentinel);
    std::vector<T> B_buf(b_rows * ldb, sentinel);
    std::vector<T> C_buf(m * ldc, sentinel);

    for (std::size_t i = 0; i < a_rows; ++i) {
        for (std::size_t j = 0; j < a_cols; ++j) {
            A_buf[i * lda + j] = A_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }
    for (std::size_t i = 0; i < b_rows; ++i) {
        for (std::size_t j = 0; j < b_cols; ++j) {
            B_buf[i * ldb + j] = B_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            C_buf[i * ldc + j] = (beta == T{0} && poison_c_on_zero_beta)
                ? std::numeric_limits<T>::quiet_NaN()
                : C0_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }

    RowMajorMatrix<T> A_eff = (op_a == keisan::Transpose::NoTrans)
        ? A_eig
        : RowMajorMatrix<T>(A_eig.transpose());
    RowMajorMatrix<T> B_eff = (op_b == keisan::Transpose::NoTrans)
        ? B_eig
        : RowMajorMatrix<T>(B_eig.transpose());
    RowMajorMatrix<T> expected = (beta == T{0})
        ? RowMajorMatrix<T>(alpha * (A_eff * B_eff))
        : RowMajorMatrix<T>(alpha * (A_eff * B_eff) + beta * C0_eig);

    const auto params = keisan::default_gemm_block_params<T>();
    if (use_noalias) {
        keisan::MatrixView<const T> vA(A_buf.data(), a_rows, a_cols, lda);
        keisan::MatrixView<const T> vB(B_buf.data(), b_rows, b_cols, ldb);
        keisan::MatrixView<T> vC(C_buf.data(), m, n, ldc);
        if (use_arena) {
            const std::size_t bytes = (keisan::gemm_scratch_size<T>(m, n, k, params) + 64) * sizeof(T);
            keisan::WorkspaceArena arena(bytes);
            keisan::gemm(op_a, op_b, alpha, vA, vB, beta, keisan::noalias(vC), arena, params);
        } else {
            keisan::gemm(op_a, op_b, alpha, vA, vB, beta, keisan::noalias(vC), params);
        }
    } else if (use_arena) {
        const std::size_t bytes = (keisan::gemm_scratch_size<T>(m, n, k, params) + 64) * sizeof(T);
        keisan::WorkspaceArena arena(bytes);
        keisan::gemm(op_a, op_b, m, n, k, alpha, A_buf.data(), lda, B_buf.data(), ldb,
                     beta, C_buf.data(), ldc, arena, params);
    } else {
        std::vector<T> scratch(keisan::gemm_scratch_size<T>(m, n, k, params));
        keisan::gemm(op_a, op_b, m, n, k, alpha, A_buf.data(), lda, B_buf.data(), ldb,
                     beta, C_buf.data(), ldc, std::span<T>(scratch), params);
    }

    // Scale tolerance with inner dimension k for GEMM accumulation.
    const double base_tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;
    const Tolerance tol{base_tol * std::max<double>(1.0, static_cast<double>(k) * 0.25),
                        base_tol * std::max<double>(1.0, std::sqrt(static_cast<double>(k)))};
    keisan::MatrixView<const T> C_view(C_buf.data(), m, n, ldc);
    expect_matrices_near(C_view, expected, tol, "gemm vs Eigen");

    // Verify padding columns after n were never overwritten.
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = n; j < ldc; ++j) {
            EXPECT_EQ(C_buf[i * ldc + j], sentinel);
        }
    }
}

template<typename T>
void run_eigen_gemm_suite(std::uint64_t seed) {
    keisan_diff::Rng rng(seed);
    struct Shape { std::size_t m, n, k; };
    const std::vector<Shape> shapes = {
        // Tiny shapes (pack-free fast path)
        {1, 1, 1}, {1, 7, 3}, {5, 1, 9}, {3, 5, 7}, {6, 8, 4}, {6, 16, 5},
        {8, 16, 8}, {12, 13, 11}, {16, 16, 16}, {1, 64, 32},
        // Odd/rectangular shapes around tile boundaries (packed path)
        {17, 23, 19}, {19, 33, 21}, {31, 49, 17}, {65, 37, 29},
        // Larger multi-panel shapes
        {113, 97, 73}, {140, 129, 150},
    };
    const std::array<keisan::Transpose, 3> ops = {
        keisan::Transpose::NoTrans,
        keisan::Transpose::Trans,
        keisan::Transpose::ConjTrans
    };

    for (std::size_t idx = 0; idx < shapes.size(); ++idx) {
        const auto s = shapes[idx];
        for (auto op_a : ops) {
            for (auto op_b : ops) {
                const bool use_arena = ((idx + static_cast<std::size_t>(op_a)) & 1U) != 0U;
                const bool use_noalias = ((idx + static_cast<std::size_t>(op_b)) & 1U) != 0U;
                const T alpha = static_cast<T>(1.25);
                const T beta = (idx % 3 == 0) ? T{0} : static_cast<T>(-0.5);
                run_eigen_gemm_case<T>(
                    rng, s.m, s.n, s.k, op_a, op_b, alpha, beta,
                    (idx % 4), ((idx + 1) % 5), ((idx + 2) % 7),
                    use_arena, use_noalias, /*poison_c_on_zero_beta=*/true
                );
            }
        }
    }

    // Explicit alpha == 0 check (tiny and packed).
    run_eigen_gemm_case<T>(rng, 5, 7, 9, keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                           T{0}, static_cast<T>(2.0), 1, 2, 3, false, false, false);
    run_eigen_gemm_case<T>(rng, 33, 35, 29, keisan::Transpose::ConjTrans, keisan::Transpose::NoTrans,
                           T{0}, T{0}, 2, 1, 4, true, true, true);
}

template<typename Real>
RowMajorMatrix<std::complex<Real>> make_complex_row_major_matrix(
    keisan_diff::Rng& rng, std::size_t rows, std::size_t cols, Real lo, Real hi
) {
    RowMajorMatrix<std::complex<Real>> mat(
        static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols)
    );
    for (Eigen::Index r = 0; r < mat.rows(); ++r) {
        for (Eigen::Index c = 0; c < mat.cols(); ++c) {
            mat(r, c) = std::complex<Real>(rng.uniform<Real>(lo, hi), rng.uniform<Real>(lo, hi));
        }
    }
    return mat;
}

template<typename Real>
void run_eigen_complex_gemm_case(
    keisan_diff::Rng& rng,
    std::size_t m,
    std::size_t n,
    std::size_t k,
    keisan::Transpose op_a,
    keisan::Transpose op_b,
    std::complex<Real> alpha,
    std::complex<Real> beta,
    std::size_t extra_lda,
    std::size_t extra_ldb,
    std::size_t extra_ldc,
    bool use_arena,
    bool use_noalias,
    bool poison_c_on_zero_beta
) {
    using namespace keisan_diff;
    using C = std::complex<Real>;
    const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? m : k;
    const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? k : m;
    const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? k : n;
    const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? n : k;
    const std::size_t lda = a_cols + extra_lda;
    const std::size_t ldb = b_cols + extra_ldb;
    const std::size_t ldc = n + extra_ldc;

    const auto A_eig = make_complex_row_major_matrix<Real>(rng, a_rows, a_cols, Real{-1.25}, Real{1.25});
    const auto B_eig = make_complex_row_major_matrix<Real>(rng, b_rows, b_cols, Real{-1.25}, Real{1.25});
    const auto C0_eig = make_complex_row_major_matrix<Real>(rng, m, n, Real{-1.0}, Real{1.0});

    const C sentinel(static_cast<Real>(777.25), static_cast<Real>(-555.5));
    const Real qnan = std::numeric_limits<Real>::quiet_NaN();
    std::vector<C> A_buf(a_rows * lda, sentinel);
    std::vector<C> B_buf(b_rows * ldb, sentinel);
    std::vector<C> C_buf(m * ldc, sentinel);

    for (std::size_t i = 0; i < a_rows; ++i) {
        for (std::size_t j = 0; j < a_cols; ++j) {
            A_buf[i * lda + j] = A_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }
    for (std::size_t i = 0; i < b_rows; ++i) {
        for (std::size_t j = 0; j < b_cols; ++j) {
            B_buf[i * ldb + j] = B_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            C_buf[i * ldc + j] = (beta == C{Real{0}, Real{0}} && poison_c_on_zero_beta)
                ? C(qnan, qnan)
                : C0_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }

    auto apply_op = [](const RowMajorMatrix<C>& M_in, keisan::Transpose op) -> RowMajorMatrix<C> {
        if (op == keisan::Transpose::NoTrans) {
            return M_in;
        }
        if (op == keisan::Transpose::Trans) {
            return RowMajorMatrix<C>(M_in.transpose());
        }
        return RowMajorMatrix<C>(M_in.adjoint());
    };
    const RowMajorMatrix<C> A_eff = apply_op(A_eig, op_a);
    const RowMajorMatrix<C> B_eff = apply_op(B_eig, op_b);
    const RowMajorMatrix<C> expected = (beta == C{Real{0}, Real{0}})
        ? RowMajorMatrix<C>(alpha * (A_eff * B_eff))
        : RowMajorMatrix<C>(alpha * (A_eff * B_eff) + beta * C0_eig);

    const auto params = keisan::default_gemm_block_params<C>();
    if (use_noalias) {
        keisan::MatrixView<const C> vA(A_buf.data(), a_rows, a_cols, lda);
        keisan::MatrixView<const C> vB(B_buf.data(), b_rows, b_cols, ldb);
        keisan::MatrixView<C> vC(C_buf.data(), m, n, ldc);
        if (use_arena) {
            const std::size_t bytes = (keisan::gemm_scratch_size<C>(m, n, k, params) + 64) * sizeof(C);
            keisan::WorkspaceArena arena(bytes);
            keisan::gemm(op_a, op_b, alpha, vA, vB, beta, keisan::noalias(vC), arena, params);
        } else {
            keisan::gemm(op_a, op_b, alpha, vA, vB, beta, keisan::noalias(vC), params);
        }
    } else if (use_arena) {
        const std::size_t bytes = (keisan::gemm_scratch_size<C>(m, n, k, params) + 64) * sizeof(C);
        keisan::WorkspaceArena arena(bytes);
        keisan::gemm(op_a, op_b, m, n, k, alpha, A_buf.data(), lda, B_buf.data(), ldb,
                     beta, C_buf.data(), ldc, arena, params);
    } else {
        std::vector<C> scratch(keisan::gemm_scratch_size<C>(m, n, k, params));
        keisan::gemm(op_a, op_b, m, n, k, alpha, A_buf.data(), lda, B_buf.data(), ldb,
                     beta, C_buf.data(), ldc, std::span<C>(scratch), params);
    }

    const double base_tol = std::is_same_v<Real, float> ? 1e-4 : 1e-11;
    const double tol = base_tol * std::max<double>(1.0, static_cast<double>(k) * 0.5);
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            expect_complex_near(
                C_buf[i * ldc + j],
                expected(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                tol, "complex gemm vs Eigen"
            );
        }
        for (std::size_t j = n; j < ldc; ++j) {
            EXPECT_EQ(C_buf[i * ldc + j].real(), sentinel.real());
            EXPECT_EQ(C_buf[i * ldc + j].imag(), sentinel.imag());
        }
    }
}

template<typename Real>
void run_eigen_complex_gemm_suite(std::uint64_t seed) {
    using C = std::complex<Real>;
    keisan_diff::Rng rng(seed);
    struct Shape { std::size_t m, n, k; };
    const std::vector<Shape> shapes = {
        // Tiny shapes (pack-free fast path)
        {1, 1, 1}, {3, 5, 7}, {4, 8, 5}, {12, 13, 11},
        // Odd/rectangular shapes around tile boundaries (planar packed path)
        {17, 23, 19}, {31, 49, 17},
        // Larger multi-panel shape
        {65, 53, 49},
    };
    const std::array<keisan::Transpose, 3> ops = {
        keisan::Transpose::NoTrans,
        keisan::Transpose::Trans,
        keisan::Transpose::ConjTrans
    };

    for (std::size_t idx = 0; idx < shapes.size(); ++idx) {
        const auto s = shapes[idx];
        for (auto op_a : ops) {
            for (auto op_b : ops) {
                const bool use_arena = ((idx + static_cast<std::size_t>(op_a)) & 1U) != 0U;
                const bool use_noalias = ((idx + static_cast<std::size_t>(op_b)) & 1U) != 0U;
                const C alpha = (idx % 4 == 0)
                    ? C(Real{1}, Real{0})
                    : C(static_cast<Real>(1.25), static_cast<Real>(-0.5));
                const C beta = (idx % 3 == 0)
                    ? C(Real{0}, Real{0})
                    : ((idx % 3 == 1)
                           ? C(Real{1}, Real{0})
                           : C(static_cast<Real>(-0.5), static_cast<Real>(0.75)));
                run_eigen_complex_gemm_case<Real>(
                    rng, s.m, s.n, s.k, op_a, op_b, alpha, beta,
                    (idx % 3), ((idx + 1) % 4), ((idx + 2) % 5),
                    use_arena, use_noalias, /*poison_c_on_zero_beta=*/true
                );
            }
        }
    }

    // Explicit alpha == 0 and pure-imaginary alpha/beta edge cases.
    run_eigen_complex_gemm_case<Real>(
        rng, 5, 7, 9, keisan::Transpose::ConjTrans, keisan::Transpose::NoTrans,
        C(Real{0}, Real{0}), C(Real{2}, Real{-1}), 1, 2, 3, false, false, false
    );
    run_eigen_complex_gemm_case<Real>(
        rng, 21, 25, 19, keisan::Transpose::ConjTrans, keisan::Transpose::ConjTrans,
        C(Real{0}, Real{1}), C(Real{0}, Real{-1}), 2, 1, 3, true, true, false
    );
    run_eigen_complex_gemm_case<Real>(
        rng, 21, 25, 19, keisan::Transpose::Trans, keisan::Transpose::ConjTrans,
        C(Real{0}, Real{0}), C(Real{0}, Real{0}), 1, 1, 2, false, true, true
    );

    // Aliased in-place complex GEMM (C == A) vs Eigen.
    constexpr std::size_t n = 18;
    const auto A_eig = make_complex_row_major_matrix<Real>(rng, n, n, Real{-1.0}, Real{1.0});
    const auto B_eig = make_complex_row_major_matrix<Real>(rng, n, n, Real{-1.0}, Real{1.0});
    std::vector<C> A_buf(n * n);
    std::vector<C> B_buf(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            A_buf[i * n + j] = A_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            B_buf[i * n + j] = B_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }
    const C alpha(static_cast<Real>(1.25), static_cast<Real>(-0.5));
    const C beta(static_cast<Real>(-0.25), static_cast<Real>(0.75));
    const RowMajorMatrix<C> expected_alias = alpha * (A_eig.adjoint() * B_eig.transpose()) + beta * A_eig;
    const auto params = keisan::default_gemm_block_params<C>();
    std::vector<C> scratch(keisan::gemm_scratch_size<C>(n, n, n, params));
    keisan::gemm(keisan::Transpose::ConjTrans, keisan::Transpose::Trans,
                 n, n, n, alpha, A_buf.data(), n, B_buf.data(), n, beta, A_buf.data(), n,
                 std::span<C>(scratch), params);
    const double tol = std::is_same_v<Real, float> ? 1e-3 : 1e-11;
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            expect_complex_near(
                A_buf[i * n + j],
                expected_alias(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                tol, "aliased complex gemm vs Eigen"
            );
        }
    }
}

} // namespace

TEST(EigenViewsTest, GemmDoubleAndFloatTinyOddRectangularLargeVsEigen) {
    KEISAN_CONTRACT("gemm.checks");
    run_eigen_gemm_suite<double>(0x6465676D6D3734ULL);
    run_eigen_gemm_suite<float>(0x7367656D6D3734ULL);
}

TEST(EigenViewsTest, GemmComplexDoubleAndFloatAll9TransposeCombosVsEigen) {
    KEISAN_CONTRACT("gemm.checks");
    run_eigen_complex_gemm_suite<double>(0x7A67656D6D3737ULL);
    run_eigen_complex_gemm_suite<float>(0x6367656D6D3737ULL);
}

namespace {

template<typename T>
void run_eigen_parallel_gemm_suite(std::uint64_t seed) {
    using namespace keisan_diff;
    Rng rng(seed);
    struct Shape { std::size_t m, n, k; };
    const std::vector<Shape> shapes = {
        // Above parallel threshold: multi-panel & odd/tail shapes
        {97, 83, 29},
        {65, 53, 31},
        // Skewed wide/tall shapes
        {1, 2048, 32},
        {2048, 1, 32},
        {3, 1025, 25},
        {1025, 3, 25},
        // Below-threshold and small fast-path fallback shapes
        {33, 35, 29},
        {5, 7, 9},
    };
    const std::array<std::size_t, 4> thread_counts = {1, 2, 4, 8};
    const std::array<keisan::Transpose, 3> ops = {
        keisan::Transpose::NoTrans,
        keisan::Transpose::Trans,
        keisan::Transpose::ConjTrans
    };

    const keisan::GemmBlockParams params{
        keisan::detail::gemm_default_mr<T>(),
        keisan::detail::gemm_default_nr<T>(),
        24, 16, 64
    };
    const T sentinel = static_cast<T>(777.25);
    const T qnan = std::numeric_limits<T>::quiet_NaN();

    auto apply_op = [](const RowMajorMatrix<T>& M_in, keisan::Transpose op) -> RowMajorMatrix<T> {
        return (op == keisan::Transpose::NoTrans) ? M_in : RowMajorMatrix<T>(M_in.transpose());
    };

    // 1. Skewed, regular, and fallback shapes across thread counts {1, 2, 4, 8}.
    for (std::size_t si = 0; si < shapes.size(); ++si) {
        const auto s = shapes[si];
        const auto op_a = ops[si % 3];
        const auto op_b = ops[(si + 1) % 3];
        const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? s.m : s.k;
        const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? s.k : s.m;
        const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? s.k : s.n;
        const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? s.n : s.k;
        const std::size_t lda = a_cols + (si % 3);
        const std::size_t ldb = b_cols + ((si + 1) % 3);
        const std::size_t ldc = s.n + ((si + 2) % 4);

        const auto A_eig = make_row_major_matrix<T>(rng, a_rows, a_cols, T{-1.25}, T{1.25});
        const auto B_eig = make_row_major_matrix<T>(rng, b_rows, b_cols, T{-1.25}, T{1.25});
        const auto C0_eig = make_row_major_matrix<T>(rng, s.m, s.n, T{-1.0}, T{1.0});

        std::vector<T> A_buf(a_rows * lda, sentinel);
        std::vector<T> B_buf(b_rows * ldb, sentinel);
        std::vector<T> C_init(s.m * ldc, sentinel);
        for (std::size_t i = 0; i < a_rows; ++i) {
            for (std::size_t j = 0; j < a_cols; ++j) {
                A_buf[i * lda + j] = A_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }
        for (std::size_t i = 0; i < b_rows; ++i) {
            for (std::size_t j = 0; j < b_cols; ++j) {
                B_buf[i * ldb + j] = B_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }
        const T alpha = static_cast<T>(1.25);
        const T beta = (si % 2 == 0) ? T{0} : static_cast<T>(-0.5);
        for (std::size_t i = 0; i < s.m; ++i) {
            for (std::size_t j = 0; j < s.n; ++j) {
                C_init[i * ldc + j] = (beta == T{0})
                    ? qnan
                    : C0_eig(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }
        const RowMajorMatrix<T> expected = (beta == T{0})
            ? RowMajorMatrix<T>(alpha * (apply_op(A_eig, op_a) * apply_op(B_eig, op_b)))
            : RowMajorMatrix<T>(alpha * (apply_op(A_eig, op_a) * apply_op(B_eig, op_b)) + beta * C0_eig);

        const double base_tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;
        const Tolerance tol{
            base_tol * std::max<double>(1.0, static_cast<double>(s.k) * 0.25),
            base_tol * std::max<double>(1.0, std::sqrt(static_cast<double>(s.k)))
        };

        keisan::MatrixView<const T> vA(A_buf.data(), a_rows, a_cols, lda);
        keisan::MatrixView<const T> vB(B_buf.data(), b_rows, b_cols, ldb);

        for (std::size_t t : thread_counts) {
            std::vector<T> C_buf = C_init;
            const std::size_t need = keisan::gemm_scratch_size<T>(s.m, s.n, s.k, params, t);
            if ((si + t) % 2 == 0) {
                std::vector<T> scratch(need);
                keisan::gemm(op_a, op_b, s.m, s.n, s.k, alpha, A_buf.data(), lda, B_buf.data(), ldb,
                             beta, C_buf.data(), ldc, std::span<T>(scratch), params, t);
            } else {
                keisan::WorkspaceArena arena((need + 64) * sizeof(T));
                keisan::MatrixView<T> vC(C_buf.data(), s.m, s.n, ldc);
                keisan::gemm(op_a, op_b, alpha, vA, vB, beta, keisan::noalias(vC), arena, params, t);
            }
            keisan::MatrixView<const T> C_view(C_buf.data(), s.m, s.n, ldc);
            expect_matrices_near(C_view, expected, tol, "parallel gemm vs Eigen");
            for (std::size_t i = 0; i < s.m; ++i) {
                for (std::size_t j = s.n; j < ldc; ++j) {
                    EXPECT_EQ(C_buf[i * ldc + j], sentinel);
                }
            }
        }
    }

    // 2. All 9 transpose combinations on a parallel-threshold shape with 4 threads.
    constexpr std::size_t M = 65, N = 53, K = 31;
    for (auto op_a : ops) {
        for (auto op_b : ops) {
            const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? M : K;
            const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? K : M;
            const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? K : N;
            const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? N : K;
            const auto A_eig = make_row_major_matrix<T>(rng, a_rows, a_cols, T{-1.0}, T{1.0});
            const auto B_eig = make_row_major_matrix<T>(rng, b_rows, b_cols, T{-1.0}, T{1.0});
            const auto C0_eig = make_row_major_matrix<T>(rng, M, N, T{-1.0}, T{1.0});
            std::vector<T> A_buf(A_eig.data(), A_eig.data() + a_rows * a_cols);
            std::vector<T> B_buf(B_eig.data(), B_eig.data() + b_rows * b_cols);
            std::vector<T> C_buf(C0_eig.data(), C0_eig.data() + M * N);
            const RowMajorMatrix<T> expected =
                static_cast<T>(1.5) * (apply_op(A_eig, op_a) * apply_op(B_eig, op_b)) +
                static_cast<T>(-0.25) * C0_eig;
            const std::size_t need = keisan::gemm_scratch_size<T>(M, N, K, params, 4);
            std::vector<T> scratch(need);
            keisan::gemm(op_a, op_b, M, N, K, static_cast<T>(1.5), A_buf.data(), a_cols,
                         B_buf.data(), b_cols, static_cast<T>(-0.25), C_buf.data(), N,
                         std::span<T>(scratch), params, 4);
            const double base_tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;
            const Tolerance tol{
                base_tol * std::max<double>(1.0, static_cast<double>(K) * 0.25),
                base_tol * std::max<double>(1.0, std::sqrt(static_cast<double>(K)))
            };
            expect_matrices_near(keisan::MatrixView<const T>(C_buf.data(), M, N), expected, tol,
                                 "parallel gemm 9-combo vs Eigen");
        }
    }
}

template<typename Real>
void run_eigen_parallel_complex_gemm_suite(std::uint64_t seed) {
    using namespace keisan_diff;
    using C = std::complex<Real>;
    Rng rng(seed);
    const keisan::GemmBlockParams params{
        keisan::detail::gemm_default_mr<C>(),
        keisan::detail::gemm_default_nr<C>(),
        24, 16, 48
    };
    const std::array<std::size_t, 4> thread_counts = {1, 2, 4, 8};
    const std::array<keisan::Transpose, 3> ops = {
        keisan::Transpose::NoTrans,
        keisan::Transpose::Trans,
        keisan::Transpose::ConjTrans
    };
    constexpr std::size_t M = 65, N = 53, K = 29;
    const C alpha(static_cast<Real>(1.25), static_cast<Real>(-0.5));
    const C beta(static_cast<Real>(-0.5), static_cast<Real>(0.75));
    const double base_tol = std::is_same_v<Real, float> ? 1e-4 : 1e-11;
    const double tol = base_tol * std::max<double>(1.0, static_cast<double>(K) * 0.5);

    auto apply_op = [](const RowMajorMatrix<C>& M_in, keisan::Transpose op) -> RowMajorMatrix<C> {
        if (op == keisan::Transpose::NoTrans) return M_in;
        if (op == keisan::Transpose::Trans) return RowMajorMatrix<C>(M_in.transpose());
        return RowMajorMatrix<C>(M_in.adjoint());
    };

    for (std::size_t ci = 0; ci < 3; ++ci) {
        const auto op_a = ops[ci];
        const auto op_b = ops[(ci + 2) % 3];
        const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? M : K;
        const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? K : M;
        const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? K : N;
        const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? N : K;
        const auto A_eig = make_complex_row_major_matrix<Real>(rng, a_rows, a_cols, Real{-1.0}, Real{1.0});
        const auto B_eig = make_complex_row_major_matrix<Real>(rng, b_rows, b_cols, Real{-1.0}, Real{1.0});
        const auto C0_eig = make_complex_row_major_matrix<Real>(rng, M, N, Real{-1.0}, Real{1.0});
        std::vector<C> A_buf(A_eig.data(), A_eig.data() + a_rows * a_cols);
        std::vector<C> B_buf(B_eig.data(), B_eig.data() + b_rows * b_cols);
        std::vector<C> C_init(C0_eig.data(), C0_eig.data() + M * N);
        const RowMajorMatrix<C> expected = alpha * (apply_op(A_eig, op_a) * apply_op(B_eig, op_b)) + beta * C0_eig;

        for (std::size_t t : thread_counts) {
            std::vector<C> C_buf = C_init;
            const std::size_t need = keisan::gemm_scratch_size<C>(M, N, K, params, t);
            std::vector<C> scratch(need);
            keisan::gemm(op_a, op_b, M, N, K, alpha, A_buf.data(), a_cols, B_buf.data(), b_cols,
                         beta, C_buf.data(), N, std::span<C>(scratch), params, t);
            for (std::size_t i = 0; i < M; ++i) {
                for (std::size_t j = 0; j < N; ++j) {
                    expect_complex_near(
                        C_buf[i * N + j],
                        expected(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)),
                        tol, "parallel complex gemm vs Eigen"
                    );
                }
            }
        }
    }
}

} // namespace

TEST(EigenViewsTest, ParallelGemmRealAndComplexVsEigenAcrossThreads) {
    KEISAN_CONTRACT("gemm.checks");
    run_eigen_parallel_gemm_suite<double>(0x64706172673738ULL);
    run_eigen_parallel_gemm_suite<float>(0x73706172673738ULL);
    run_eigen_parallel_complex_gemm_suite<double>(0x7A706172673738ULL);
    run_eigen_parallel_complex_gemm_suite<float>(0x63706172673738ULL);
}
