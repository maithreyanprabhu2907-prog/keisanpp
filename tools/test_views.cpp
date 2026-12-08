#include "common.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {

using namespace keisan_tools;

template<typename T>
std::vector<T> eigen_contract_reference(
    keisan::Axis axis,
    const RowMajorMatrix<T>& M,
    const std::vector<T>& in_tensor,
    std::size_t nx, std::size_t ny, std::size_t nz
) {
    const std::size_t od = static_cast<std::size_t>(M.rows());
    if (axis == keisan::Axis::X) {
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> X_mat(
            in_tensor.data(), static_cast<Eigen::Index>(nx), static_cast<Eigen::Index>(ny * nz));
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> Y_mat = M * X_mat;
        return std::vector<T>(Y_mat.data(), Y_mat.data() + Y_mat.size());
    }
    if (axis == keisan::Axis::Y) {
        std::vector<T> out(nx * od * nz);
        for (std::size_t z = 0; z < nz; ++z) {
            Eigen::Map<const RowMajorMatrix<T>> S_in(
                in_tensor.data() + z * nx * ny, static_cast<Eigen::Index>(ny), static_cast<Eigen::Index>(nx));
            Eigen::Map<RowMajorMatrix<T>> S_out(
                out.data() + z * nx * od, static_cast<Eigen::Index>(od), static_cast<Eigen::Index>(nx));
            S_out = M * S_in;
        }
        return out;
    }
    Eigen::Map<const RowMajorMatrix<T>> Z_in(
        in_tensor.data(), static_cast<Eigen::Index>(nz), static_cast<Eigen::Index>(nx * ny));
    RowMajorMatrix<T> Z_out = M * Z_in;
    return std::vector<T>(Z_out.data(), Z_out.data() + Z_out.size());
}

template<typename T>
std::vector<T> pack_tensor_view_3d(keisan::TensorView3D<const T> view) {
    const std::size_t nx = view.nx(), ny = view.ny(), nz = view.nz();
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

// ============================================================================
// 1. MatrixView & TensorView3D Structural, Conversion, Slicing, mdspan Tests
// ============================================================================

KEISAN_TEST(views_matrix_view_methods_and_conversions) {
    Rng rng(10001);
    constexpr std::size_t R = 4, C = 5;
    const auto M = rng.make_row_major_matrix<double>(R, C, -1.0, 1.0);
    std::vector<double> m_buf(M.data(), M.data() + M.size());

    // Static-extent constructors (pointer & span) and static->dynamic / const conversions
    keisan::MatrixView<double, R, C> mv_static(std::span<double, R * C>(m_buf.data(), R * C));
    keisan::MatrixView<const double> mv_dyn_const = mv_static;
    KEISAN_REQUIRE(mv_dyn_const.rows() == R && mv_dyn_const.cols() == C);
    KEISAN_REQUIRE(mv_dyn_const.size() == R * C);
    KEISAN_REQUIRE(!mv_dyn_const.empty());
    KEISAN_REQUIRE(mv_dyn_const.is_contiguous());
    KEISAN_REQUIRE(mv_dyn_const.span().size() == R * C);

    for (std::size_t r = 0; r < R; ++r) {
        auto row_span = mv_static.row(r);
        for (std::size_t c = 0; c < C; ++c) {
            compare_exact_scalars(mv_static(r, c), M(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)), "MatrixView()");
            compare_exact_scalars(row_span[c], M(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)), "MatrixView::row");
        }
    }
    auto col2 = mv_static.col(2);
    for (std::size_t r = 0; r < R; ++r) {
        compare_exact_scalars(col2[r], M(static_cast<Eigen::Index>(r), 2), "MatrixView::col");
    }

    // Subview (non-contiguous) and error checks
    auto sub = mv_dyn_const.subview(1, 1, 2, 3);
    KEISAN_REQUIRE(!sub.is_contiguous());
    KEISAN_REQUIRE(sub.row_stride() == C);
    compare_exact_scalars(sub(1, 2), M(2, 3), "MatrixView::subview");

    bool threw_span = false;
    try {
        (void)sub.span();
    } catch (const std::logic_error&) {
        threw_span = true;
    }
    KEISAN_REQUIRE(threw_span);

    bool threw_oob = false;
    try {
        (void)mv_dyn_const.subview(2, 0, 3, 2);
    } catch (const std::out_of_range&) {
        threw_oob = true;
    }
    KEISAN_REQUIRE(threw_oob);

#if defined(KEISAN_HAS_STD_MDSPAN)
    auto md = mv_static.to_mdspan();
    keisan::MatrixView<double, R, C> mv_roundtrip(md);
    KEISAN_REQUIRE(mv_roundtrip.rows() == R && mv_roundtrip.cols() == C);
    compare_exact_scalars(mv_roundtrip(2, 3), M(2, 3), "MatrixView mdspan roundtrip");
#endif
}

KEISAN_TEST(views_tensor_view_3d_methods_and_conversions) {
    Rng rng(10002);
    constexpr std::size_t Nx = 3, Ny = 4, Nz = 5;
    const auto t_buf = rng.make_vector<double>(Nx * Ny * Nz, -1.0, 1.0);

    keisan::TensorView3D<const double, Nx, Ny, Nz> tv_static(std::span<const double, Nx * Ny * Nz>(t_buf.data(), Nx * Ny * Nz));
    keisan::TensorView3D<const double> tv = tv_static;
    KEISAN_REQUIRE(tv.nx() == Nx && tv.ny() == Ny && tv.nz() == Nz);
    KEISAN_REQUIRE(tv.size() == Nx * Ny * Nz);
    KEISAN_REQUIRE(!tv.empty());
    KEISAN_REQUIRE(tv.is_contiguous());
    KEISAN_REQUIRE(tv.span().size() == Nx * Ny * Nz);

    auto slice2 = tv.slice_z(2);
    KEISAN_REQUIRE(slice2.rows() == Ny && slice2.cols() == Nx);
    compare_exact_scalars(slice2(3, 1), tv(1, 3, 2), "TensorView3D::slice_z");
    compare_exact_scalars(tv.pencil_x(2, 3)[1], tv(1, 2, 3), "TensorView3D::pencil_x");
    compare_exact_scalars(tv.pencil_y(1, 3)[2], tv(1, 2, 3), "TensorView3D::pencil_y");
    compare_exact_scalars(tv.pencil_z(1, 2)[3], tv(1, 2, 3), "TensorView3D::pencil_z");

    auto sub = tv.subview(1, 1, 1, 2, 2, 3);
    KEISAN_REQUIRE(!sub.is_contiguous());
    compare_exact_scalars(sub(1, 1, 2), tv(2, 2, 3), "TensorView3D::subview");

    bool threw_span = false;
    try {
        (void)sub.span();
    } catch (const std::logic_error&) {
        threw_span = true;
    }
    KEISAN_REQUIRE(threw_span);

    bool threw_oob = false;
    try {
        (void)tv.subview(1, 0, 0, 3, 2, 2);
    } catch (const std::out_of_range&) {
        threw_oob = true;
    }
    KEISAN_REQUIRE(threw_oob);

#if defined(KEISAN_HAS_STD_MDSPAN)
    auto t_md = tv.to_mdspan();
    keisan::TensorView3D<const double> tv_roundtrip(t_md);
    KEISAN_REQUIRE(tv_roundtrip.nx() == Nx && tv_roundtrip.ny() == Ny && tv_roundtrip.nz() == Nz);
    compare_exact_scalars(tv_roundtrip(1, 2, 3), tv(1, 2, 3), "TensorView3D mdspan roundtrip");
#endif
}

// ============================================================================
// 2. MatrixView matvec / matvec_transposed Overloads
// ============================================================================

template<typename T>
void test_views_matvec_impl(std::uint64_t seed) {
    Rng rng(seed);
    const std::size_t full_r = 10, full_c = 13;
    const auto A_full = rng.make_row_major_matrix<T>(full_r, full_c, T(-1.5), T(1.5));
    std::vector<T> A_buf(A_full.data(), A_full.data() + full_r * full_c);

    keisan::MatrixView<T> full_view(A_buf.data(), full_r, full_c);
    const std::size_t r0 = 2, c0 = 3, sr = 5, sc = 7;
    auto sub = full_view.subview(r0, c0, sr, sc);
    KEISAN_REQUIRE(!sub.is_contiguous());

    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> A_sub = A_full.block(
        static_cast<Eigen::Index>(r0), static_cast<Eigen::Index>(c0),
        static_cast<Eigen::Index>(sr), static_cast<Eigen::Index>(sc));

    const auto x_vec = rng.make_vector<T>(sc, T(-2.0), T(2.0));
    std::vector<T> y_vec(sr, T(0));
    keisan::WorkspaceArena arena(1024);

    // WorkspaceArena overload
    keisan::matvec(keisan::MatrixView<const T>(sub), std::span<const T>(x_vec), std::span<T>(y_vec), arena);
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected = A_sub * to_eigen_vec(x_vec);
    compare_vectors(y_vec, expected, Tolerance::for_type<T>(), "MatrixView matvec strided+arena");

    // Aliased in-place with scratch
    std::vector<T> alias_buf(std::max(sr, sc), T(0));
    std::copy(x_vec.begin(), x_vec.end(), alias_buf.begin());
    std::vector<T> scratch(sr);
    keisan::matvec(keisan::MatrixView<const T>(sub),
                   std::span<const T>(alias_buf.data(), sc),
                   std::span<T>(alias_buf.data(), sr),
                   std::span<T>(scratch));
    compare_vectors(std::span<const T>(alias_buf.data(), sr), expected, Tolerance::for_type<T>(), "MatrixView matvec aliased");

    // Transposed on strided subview
    const auto xt_vec = rng.make_vector<T>(sr, T(-2.0), T(2.0));
    std::vector<T> yt_vec(sc, T(0));
    keisan::matvec_transposed(keisan::MatrixView<const T>(sub), std::span<const T>(xt_vec), std::span<T>(yt_vec), arena);
    const Eigen::Matrix<T, Eigen::Dynamic, 1> expected_t = A_sub.transpose() * to_eigen_vec(xt_vec);
    compare_vectors(yt_vec, expected_t, Tolerance::for_type<T>(), "MatrixView matvec_transposed strided+arena");
}

KEISAN_TEST(views_matvec_strided_aliased_and_static) {
    test_views_matvec_impl<float>(3001);
    test_views_matvec_impl<double>(3002);

    // Static MatrixView<T, R, C> with static spans
    Rng rng(3003);
    constexpr std::size_t R = 4, C = 6;
    const auto A = rng.make_row_major_matrix<double>(R, C, -1.0, 1.0);
    std::array<double, R * C> A_arr{};
    std::copy(A.data(), A.data() + R * C, A_arr.begin());
    const auto x_vec = rng.make_vector<double>(C, -1.0, 1.0);
    std::array<double, C> x_arr{};
    std::copy(x_vec.begin(), x_vec.end(), x_arr.begin());
    std::array<double, R> y_arr{};

    keisan::MatrixView<const double, R, C> mv(A_arr.data());
    keisan::matvec(mv, std::span<const double, C>(x_arr), std::span<double, R>(y_arr));
    compare_vectors(std::span<const double>(y_arr), A * to_eigen_vec(x_vec), Tolerance::for_type<double>(), "MatrixView static matvec");

    const auto xt_vec = rng.make_vector<double>(R, -1.0, 1.0);
    std::array<double, R> xt_arr{};
    std::copy(xt_vec.begin(), xt_vec.end(), xt_arr.begin());
    std::array<double, C> yt_arr{};
    keisan::matvec_transposed(mv, std::span<const double, R>(xt_arr), std::span<double, C>(yt_arr));
    compare_vectors(std::span<const double>(yt_arr), A.transpose() * to_eigen_vec(xt_vec), Tolerance::for_type<double>(), "MatrixView static matvec_transposed");
}

// ============================================================================
// 3. TensorView3D contract_axis & contract_axis_batched Overloads
// ============================================================================

template<typename T, keisan::Axis AxisDir>
void test_views_contract_axis_strided_impl(std::uint64_t seed) {
    Rng rng(seed);
    constexpr std::size_t nx = 5, ny = 6, nz = 4;
    constexpr std::size_t out_dim = 7;
    constexpr std::size_t in_dim = (AxisDir == keisan::Axis::X) ? nx : ((AxisDir == keisan::Axis::Y) ? ny : nz);
    constexpr std::size_t out_nx = (AxisDir == keisan::Axis::X) ? out_dim : nx;
    constexpr std::size_t out_ny = (AxisDir == keisan::Axis::Y) ? out_dim : ny;
    constexpr std::size_t out_nz = (AxisDir == keisan::Axis::Z) ? out_dim : nz;

    const auto M_eigen = rng.make_row_major_matrix<T>(out_dim, in_dim, T(-1.5), T(1.5));
    std::vector<T> M_flat(M_eigen.data(), M_eigen.data() + out_dim * in_dim);
    keisan::MatrixView<const T> M_view(M_flat.data(), out_dim, in_dim);

    const std::size_t big_nx = 8, big_ny = 9, big_nz = 7;
    const auto big_in = rng.make_vector<T>(big_nx * big_ny * big_nz, T(-1.0), T(1.0));
    std::vector<T> big_out(10 * 10 * 9, T(0));

    keisan::TensorView3D<const T> big_in_v(big_in.data(), big_nx, big_ny, big_nz);
    keisan::TensorView3D<T> big_out_v(big_out.data(), 10, 10, 9);

    auto sub_in = big_in_v.subview(1, 2, 1, nx, ny, nz);
    auto sub_out = big_out_v.subview(1, 1, 1, out_nx, out_ny, out_nz);
    KEISAN_REQUIRE(!sub_in.is_contiguous());
    KEISAN_REQUIRE(!sub_out.is_contiguous());

    keisan::WorkspaceArena arena(4096);
    keisan::contract_axis<AxisDir>(M_view, sub_in, sub_out, arena);

    const auto sub_in_packed = pack_tensor_view_3d(sub_in);
    const auto sub_out_packed = pack_tensor_view_3d(keisan::TensorView3D<const T>(sub_out));
    const auto expected = eigen_contract_reference<T>(AxisDir, M_eigen, sub_in_packed, nx, ny, nz);
    compare_vectors(sub_out_packed, expected, Tolerance::for_type<T>(), "TensorView3D contract_axis strided");
}

KEISAN_TEST(views_contract_axis_strided_all_axes) {
    test_views_contract_axis_strided_impl<float, keisan::Axis::X>(11001);
    test_views_contract_axis_strided_impl<double, keisan::Axis::X>(11002);
    test_views_contract_axis_strided_impl<float, keisan::Axis::Y>(11003);
    test_views_contract_axis_strided_impl<double, keisan::Axis::Y>(11004);
    test_views_contract_axis_strided_impl<float, keisan::Axis::Z>(11005);
    test_views_contract_axis_strided_impl<double, keisan::Axis::Z>(11006);

    // Aliased in-place TensorView3D contraction (square)
    Rng rng(11007);
    constexpr std::size_t nx = 4, ny = 4, nz = 4;
    const auto M_eigen = rng.make_row_major_matrix<double>(nx, nx, -1.0, 1.0);
    std::vector<double> M_flat(M_eigen.data(), M_eigen.data() + nx * nx);
    auto buf = rng.make_vector<double>(nx * ny * nz, -1.0, 1.0);
    const auto expected = eigen_contract_reference<double>(keisan::Axis::X, M_eigen, buf, nx, ny, nz);
    keisan::MatrixView<const double> M_view(M_flat.data(), nx, nx);
    keisan::TensorView3D<double> tv(buf.data(), nx, ny, nz);
    keisan::contract_axis<keisan::Axis::X>(M_view, keisan::TensorView3D<const double>(tv), tv);
    compare_vectors(buf, expected, Tolerance::for_type<double>(), "TensorView3D contract_axis aliased");
}

template<keisan::Axis AxisDir>
void test_views_contract_axis_batched_impl(std::uint64_t seed) {
    Rng rng(seed);
    constexpr std::size_t batch = 4;
    constexpr std::size_t nx = 5, ny = 6, nz = 4;
    constexpr std::size_t out_dim = 7;
    constexpr std::size_t in_dim = (AxisDir == keisan::Axis::X) ? nx : ((AxisDir == keisan::Axis::Y) ? ny : nz);
    constexpr std::size_t out_nx = (AxisDir == keisan::Axis::X) ? out_dim : nx;
    constexpr std::size_t out_ny = (AxisDir == keisan::Axis::Y) ? out_dim : ny;
    constexpr std::size_t out_nz = (AxisDir == keisan::Axis::Z) ? out_dim : nz;

    const auto M_eigen = rng.make_row_major_matrix<double>(out_dim, in_dim, -1.5, 1.5);
    std::vector<double> M_flat(M_eigen.data(), M_eigen.data() + out_dim * in_dim);
    keisan::MatrixView<const double> M_view(M_flat.data(), out_dim, in_dim);

    const std::size_t in_elem = nx * ny * nz;
    const std::size_t out_elem = out_nx * out_ny * out_nz;
    const auto in_buf = rng.make_vector<double>(batch * in_elem, -2.0, 2.0);
    std::vector<double> out_buf(batch * out_elem, 0.0);

    // 1) Flat-buffer span overload
    keisan::contract_axis_batched<AxisDir>(
        M_view, std::span<const double>(in_buf), std::span<double>(out_buf), nx, ny, nz, batch);

    for (std::size_t b = 0; b < batch; ++b) {
        std::vector<double> in_b(in_buf.begin() + b * in_elem, in_buf.begin() + (b + 1) * in_elem);
        std::vector<double> out_b(out_buf.begin() + b * out_elem, out_buf.begin() + (b + 1) * out_elem);
        const auto expected = eigen_contract_reference<double>(AxisDir, M_eigen, in_b, nx, ny, nz);
        compare_vectors(out_b, expected, Tolerance::for_type<double>(), "views contract_axis_batched flat");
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
        arena);
    compare_vectors(out_views_buf, out_buf, Tolerance::exact(), "views contract_axis_batched span<TensorView3D>");
}

KEISAN_TEST(views_contract_axis_batched_all_axes_and_cross_alias) {
    test_views_contract_axis_batched_impl<keisan::Axis::X>(12001);
    test_views_contract_axis_batched_impl<keisan::Axis::Y>(12002);
    test_views_contract_axis_batched_impl<keisan::Axis::Z>(12003);

    // Cross-batch aliasing: out_views[0] aliases in_views[1], out_views[1] aliases in_views[0]
    Rng rng(12004);
    constexpr std::size_t nx = 4, ny = 4, nz = 4;
    constexpr std::size_t elem = nx * ny * nz;
    const auto M_eigen = rng.make_row_major_matrix<double>(nx, nx, -1.0, 1.0);
    std::vector<double> M_flat(M_eigen.data(), M_eigen.data() + nx * nx);
    keisan::MatrixView<const double> M_view(M_flat.data(), nx, nx);

    auto buf = rng.make_vector<double>(2 * elem, -1.0, 1.0);
    std::vector<double> in0(buf.begin(), buf.begin() + elem);
    std::vector<double> in1(buf.begin() + elem, buf.end());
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
        std::span<double>(scratch));

    std::vector<double> actual_out0(buf.begin() + elem, buf.end());
    std::vector<double> actual_out1(buf.begin(), buf.begin() + elem);
    compare_vectors(actual_out0, exp0, Tolerance::for_type<double>(), "cross-aliased out[0]");
    compare_vectors(actual_out1, exp1, Tolerance::for_type<double>(), "cross-aliased out[1]");
}

} // namespace
