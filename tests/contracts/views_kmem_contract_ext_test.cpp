#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/kmem.hpp>
#include <keisan/ktensor.hpp>
#include <keisan/views.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace {

using keisan::MatrixView;
using keisan::TensorView3D;
using keisan::detail::ArenaAllocStatus;
using keisan::detail::ViewCheckStatus;

constexpr std::size_t kMaxSize = std::numeric_limits<std::size_t>::max();

} // namespace

TEST(ViewsKmemContractExt, MatrixViewContract) {
    KEISAN_CONTRACT("views.matrix.contract");

    std::array<double, 12> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i + 1);
    }

    MatrixView<double> m(buf.data(), 3, 4);
    EXPECT_EQ(m.rows(), 3u);
    EXPECT_EQ(m.cols(), 4u);
    EXPECT_EQ(m.row_stride(), 4u);
    EXPECT_EQ(m.size(), 12u);
    EXPECT_FALSE(m.empty());
    EXPECT_TRUE(m.is_contiguous());
    EXPECT_EQ(m.data(), buf.data());
    for (std::size_t r = 0; r < m.rows(); ++r) {
        for (std::size_t c = 0; c < m.cols(); ++c) {
            EXPECT_DOUBLE_EQ(m(r, c), buf[r * 4 + c]);
        }
    }

    const auto r1 = m.row(1);
    EXPECT_EQ(r1.size(), 4u);
    EXPECT_EQ(r1.data(), buf.data() + 4);
    EXPECT_DOUBLE_EQ(r1[2], buf[6]);

    const auto c2 = m.col(2);
    EXPECT_EQ(c2.size(), 3u);
    EXPECT_EQ(c2.stride(), 4u);
    EXPECT_EQ(c2.data(), buf.data() + 2);
    EXPECT_DOUBLE_EQ(c2[1], buf[6]);

    const auto sub = m.subview(1, 1, 2, 2);
    EXPECT_EQ(sub.rows(), 2u);
    EXPECT_EQ(sub.cols(), 2u);
    EXPECT_EQ(sub.row_stride(), 4u);
    EXPECT_EQ(sub.data(), buf.data() + 5);
    EXPECT_FALSE(sub.is_contiguous());
    EXPECT_DOUBLE_EQ(sub(0, 0), buf[5]);
    EXPECT_DOUBLE_EQ(sub(1, 1), buf[10]);

    const auto flat = m.span();
    EXPECT_EQ(flat.size(), 12u);
    EXPECT_EQ(flat.data(), buf.data());
    EXPECT_DOUBLE_EQ(flat[11], buf[11]);

    MatrixView<const double> cm = m;
    EXPECT_EQ(cm.rows(), 3u);
    EXPECT_EQ(cm.cols(), 4u);
    EXPECT_DOUBLE_EQ(cm(2, 3), buf[11]);

    std::span<double> dyn_span(buf);
    MatrixView<double> from_span(dyn_span, 3, 4);
    EXPECT_EQ(from_span.size(), 12u);
    EXPECT_DOUBLE_EQ(from_span(2, 2), buf[10]);

    std::array<double, 12> strided_buf{};
    MatrixView<double> strided(strided_buf.data(), 2, 3, 5);
    EXPECT_EQ(strided.row_stride(), 5u);
    EXPECT_FALSE(strided.is_contiguous());
    strided(1, 2) = 42.0;
    EXPECT_DOUBLE_EQ(strided_buf[7], 42.0);

    MatrixView<double> default_view;
    EXPECT_EQ(default_view.rows(), 0u);
    EXPECT_EQ(default_view.cols(), 0u);
    EXPECT_EQ(default_view.size(), 0u);
    EXPECT_TRUE(default_view.empty());
    EXPECT_EQ(default_view.data(), nullptr);

    MatrixView<double, 2, 3> static_ptr(buf.data());
    MatrixView<double, 2, 3> static_span(std::span<double, 6>(buf.data(), 6));
    EXPECT_EQ(static_ptr.rows(), 2u);
    EXPECT_EQ(static_ptr.cols(), 3u);
    EXPECT_EQ(static_ptr.size(), 6u);
    EXPECT_EQ(static_ptr.span().size(), 6u);
    EXPECT_EQ(static_span.rows(), 2u);
    EXPECT_EQ(static_span.cols(), 3u);
    EXPECT_DOUBLE_EQ(static_ptr(1, 2), buf[5]);
    EXPECT_DOUBLE_EQ(static_span(1, 2), buf[5]);
}

TEST(ViewsKmemContractExt, MatrixStaticExtentContract) {
    KEISAN_CONTRACT("views.matrix.static_extent");

    static_assert(MatrixView<double, 2, 3>::static_rows == 2);
    static_assert(MatrixView<double, 2, 3>::static_cols == 3);
    static_assert(MatrixView<double, 2, 3>::has_static_rows);
    static_assert(MatrixView<double, 2, 3>::has_static_cols);
    static_assert(MatrixView<double, 2, 3>::has_static_extents);
    static_assert(!MatrixView<double, 2>::has_static_cols);
    static_assert(!MatrixView<double, 2>::has_static_extents);
    static_assert(!MatrixView<double>::has_static_extents);

    std::array<double, 12> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i + 10);
    }

    MatrixView<double, 2, 3> from_ptr(buf.data());
    static_assert(decltype(from_ptr.span())::extent == 6);
    static_assert(decltype(from_ptr.row(0))::extent == 3);
    EXPECT_EQ(from_ptr.rows(), 2u);
    EXPECT_EQ(from_ptr.cols(), 3u);
    EXPECT_EQ(from_ptr.row_stride(), 3u);
    EXPECT_EQ(from_ptr.size(), 6u);
    EXPECT_TRUE(from_ptr.is_contiguous());
    EXPECT_EQ(from_ptr.data(), buf.data());
    EXPECT_DOUBLE_EQ(from_ptr(1, 2), buf[5]);
    EXPECT_EQ(from_ptr.span().size(), 6u);

    MatrixView<double, 2, 3> from_static_span(std::span<double, 6>(buf.data(), 6));
    MatrixView<double, 2, 3> from_dyn_span(std::span<double>(buf), 2, 3);
    EXPECT_EQ(from_static_span.data(), buf.data());
    EXPECT_EQ(from_dyn_span.data(), buf.data());
    EXPECT_EQ(from_dyn_span.size(), 6u);

    MatrixView<double, 2, 3> from_matching_dims(buf.data(), 2, 3);
    EXPECT_EQ(from_matching_dims(0, 1), buf[1]);

    MatrixView<const double, 2, 3> const_static(buf.data());
    MatrixView<const double> to_dynamic = const_static;
    EXPECT_EQ(to_dynamic.rows(), 2u);
    EXPECT_EQ(to_dynamic.cols(), 3u);
    EXPECT_DOUBLE_EQ(to_dynamic(1, 1), buf[4]);

    MatrixView<double> dyn_from_static = from_ptr;
    EXPECT_EQ(dyn_from_static.size(), 6u);
    EXPECT_DOUBLE_EQ(dyn_from_static(1, 0), buf[3]);

    std::array<double, 16> strided_buf{};
    MatrixView<double, 2, 3> static_strided(strided_buf.data(), 2, 3, 5);
    EXPECT_EQ(static_strided.row_stride(), 5u);
    EXPECT_FALSE(static_strided.is_contiguous());
    static_strided(1, 2) = 7.0;
    EXPECT_DOUBLE_EQ(strided_buf[7], 7.0);

    MatrixView<double, 2> partial_rows(buf.data(), 2, 3);
    static_assert(MatrixView<double, 2>::has_static_rows);
    EXPECT_EQ(partial_rows.rows(), 2u);
    EXPECT_EQ(partial_rows.cols(), 3u);
    EXPECT_EQ(partial_rows.size(), 6u);
    EXPECT_EQ(partial_rows.span().size(), 6u);

    MatrixView<double, std::dynamic_extent, 3> partial_cols(buf.data(), 2, 3);
    static_assert(MatrixView<double, std::dynamic_extent, 3>::has_static_cols);
    EXPECT_EQ(partial_cols.rows(), 2u);
    EXPECT_EQ(partial_cols.cols(), 3u);
    EXPECT_DOUBLE_EQ(partial_cols(1, 2), buf[5]);

    MatrixView<double, 2, 3> default_static;
    EXPECT_EQ(default_static.rows(), 2u);
    EXPECT_EQ(default_static.cols(), 3u);
    EXPECT_EQ(default_static.row_stride(), 3u);
    EXPECT_EQ(default_static.data(), nullptr);
    EXPECT_EQ(default_static.size(), 6u);
}

TEST(ViewsKmemContractExt, TensorView3DContract) {
    KEISAN_CONTRACT("views.tensor3d.contract");

    constexpr std::size_t nx = 3;
    constexpr std::size_t ny = 4;
    constexpr std::size_t nz = 2;
    std::array<double, nx * ny * nz> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i + 1);
    }

    TensorView3D<double> tv(buf.data(), nx, ny, nz);
    EXPECT_EQ(tv.nx(), nx);
    EXPECT_EQ(tv.ny(), ny);
    EXPECT_EQ(tv.nz(), nz);
    EXPECT_EQ(tv.stride_y(), nx);
    EXPECT_EQ(tv.stride_z(), nx * ny);
    EXPECT_EQ(tv.size(), nx * ny * nz);
    EXPECT_FALSE(tv.empty());
    EXPECT_TRUE(tv.is_contiguous());
    EXPECT_EQ(tv.data(), buf.data());
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                EXPECT_DOUBLE_EQ(tv(x, y, z), buf[x + y * nx + z * nx * ny]);
            }
        }
    }

    const auto slice = tv.slice_z(1);
    EXPECT_EQ(slice.rows(), ny);
    EXPECT_EQ(slice.cols(), nx);
    EXPECT_EQ(slice.data(), buf.data() + nx * ny);
    EXPECT_DOUBLE_EQ(slice(3, 1), tv(1, 3, 1));

    const auto px = tv.pencil_x(2, 1);
    EXPECT_EQ(px.size(), nx);
    EXPECT_EQ(px.data(), buf.data() + 2 * nx + nx * ny);
    EXPECT_DOUBLE_EQ(px[1], tv(1, 2, 1));

    const auto py = tv.pencil_y(1, 0);
    EXPECT_EQ(py.size(), ny);
    EXPECT_EQ(py.stride(), nx);
    EXPECT_DOUBLE_EQ(py[3], tv(1, 3, 0));

    const auto pz = tv.pencil_z(1, 2);
    EXPECT_EQ(pz.size(), nz);
    EXPECT_EQ(pz.stride(), nx * ny);
    EXPECT_DOUBLE_EQ(pz[1], tv(1, 2, 1));

    const auto sub = tv.subview(1, 1, 1, 2, 2, 1);
    EXPECT_EQ(sub.nx(), 2u);
    EXPECT_EQ(sub.ny(), 2u);
    EXPECT_EQ(sub.nz(), 1u);
    EXPECT_EQ(sub.stride_y(), nx);
    EXPECT_EQ(sub.stride_z(), nx * ny);
    EXPECT_EQ(sub.data(), buf.data() + 1 + nx + nx * ny);
    EXPECT_DOUBLE_EQ(sub(1, 1, 0), tv(2, 2, 1));

    const auto flat = tv.span();
    EXPECT_EQ(flat.size(), nx * ny * nz);
    EXPECT_EQ(flat.data(), buf.data());
    EXPECT_DOUBLE_EQ(flat[23], buf[23]);

    TensorView3D<const double> ctv = tv;
    EXPECT_EQ(ctv.nx(), nx);
    EXPECT_DOUBLE_EQ(ctv(2, 3, 1), buf[23]);

    MatrixView<const double> slice_const = tv.slice_z(0);
    EXPECT_EQ(slice_const.rows(), ny);
    EXPECT_EQ(slice_const.cols(), nx);

    TensorView3D<double, nx, ny, nz> static_ptr(buf.data());
    static_assert(decltype(static_ptr.pencil_x(0, 0))::extent == nx);
    static_assert(decltype(static_ptr.slice_z(0))::static_rows == ny);
    static_assert(decltype(static_ptr.slice_z(0))::static_cols == nx);
    TensorView3D<double, nx, ny, nz> static_span(
        std::span<double, nx * ny * nz>(buf.data(), nx * ny * nz)
    );
    EXPECT_EQ(static_ptr.nx(), nx);
    EXPECT_EQ(static_ptr.ny(), ny);
    EXPECT_EQ(static_ptr.nz(), nz);
    EXPECT_EQ(static_ptr.size(), nx * ny * nz);
    EXPECT_EQ(static_ptr.span().size(), nx * ny * nz);
    EXPECT_EQ(static_span.data(), buf.data());

    TensorView3D<double, nx, ny, nz> static_dims(buf.data(), nx, ny, nz);
    EXPECT_DOUBLE_EQ(static_dims(1, 2, 1), buf[1 + 2 * nx + nx * ny]);

    TensorView3D<double> dyn_from_static = static_ptr;
    EXPECT_EQ(dyn_from_static.stride_z(), nx * ny);
    EXPECT_DOUBLE_EQ(dyn_from_static(2, 1, 0), buf[2 + nx]);

    std::array<double, 64> strided_buf{};
    TensorView3D<double> strided(strided_buf.data(), 2, 2, 2, 4, 12);
    EXPECT_EQ(strided.stride_y(), 4u);
    EXPECT_EQ(strided.stride_z(), 12u);
    EXPECT_FALSE(strided.is_contiguous());
    strided(1, 1, 1) = 9.0;
    EXPECT_DOUBLE_EQ(strided_buf[1 + 4 + 12], 9.0);

    TensorView3D<double> default_tv;
    EXPECT_EQ(default_tv.nx(), 0u);
    EXPECT_EQ(default_tv.ny(), 0u);
    EXPECT_EQ(default_tv.nz(), 0u);
    EXPECT_EQ(default_tv.size(), 0u);
    EXPECT_TRUE(default_tv.empty());
    EXPECT_EQ(default_tv.data(), nullptr);
}

TEST(ViewsKmemContractExt, MatrixZeroExtentContract) {
    KEISAN_CONTRACT("views.matrix.zero_extent");

    std::array<double, 8> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i);
    }

    MatrixView<double> zero_rows(nullptr, 0, 3);
    EXPECT_EQ(zero_rows.rows(), 0u);
    EXPECT_EQ(zero_rows.cols(), 3u);
    EXPECT_EQ(zero_rows.size(), 0u);
    EXPECT_TRUE(zero_rows.empty());
    const auto zr_col = zero_rows.col(1);
    EXPECT_TRUE(zr_col.empty());
    EXPECT_EQ(zr_col.data(), nullptr);
    const auto zr_sub = zero_rows.subview(0, 1, 0, 2);
    EXPECT_TRUE(zr_sub.empty());
    EXPECT_EQ(zr_sub.rows(), 0u);
    EXPECT_EQ(zr_sub.cols(), 2u);
    EXPECT_EQ(zr_sub.data(), nullptr);
    EXPECT_EQ(zero_rows.span().size(), 0u);

    MatrixView<double> zero_cols(nullptr, 3, 0, 4);
    EXPECT_EQ(zero_cols.rows(), 3u);
    EXPECT_EQ(zero_cols.cols(), 0u);
    EXPECT_EQ(zero_cols.size(), 0u);
    EXPECT_TRUE(zero_cols.empty());
    const auto zc_row = zero_cols.row(1);
    EXPECT_TRUE(zc_row.empty());
    EXPECT_EQ(zc_row.data(), nullptr);
    const auto zc_sub = zero_cols.subview(1, 0, 2, 0);
    EXPECT_TRUE(zc_sub.empty());
    EXPECT_EQ(zc_sub.rows(), 2u);
    EXPECT_EQ(zc_sub.cols(), 0u);
    EXPECT_EQ(zc_sub.data(), nullptr);

    MatrixView<double> zero_cols_contiguous(buf.data(), 3, 0);
    EXPECT_EQ(zero_cols_contiguous.row_stride(), 0u);
    EXPECT_TRUE(zero_cols_contiguous.is_contiguous());
    EXPECT_EQ(zero_cols_contiguous.span().size(), 0u);
    const auto zcc_row = zero_cols_contiguous.row(2);
    EXPECT_TRUE(zcc_row.empty());
    EXPECT_EQ(zcc_row.data(), nullptr);

    MatrixView<double> zero_both(buf.data(), 0, 0);
    EXPECT_EQ(zero_both.size(), 0u);
    EXPECT_TRUE(zero_both.empty());
    EXPECT_EQ(zero_both.span().size(), 0u);

    MatrixView<double> zero_from_nonzero_sub = MatrixView<double>(buf.data(), 2, 4).subview(1, 2, 0, 2);
    EXPECT_TRUE(zero_from_nonzero_sub.empty());
    EXPECT_EQ(zero_from_nonzero_sub.data(), nullptr);
    EXPECT_EQ(zero_from_nonzero_sub.row_stride(), 4u);

    MatrixView<double, 0, 3> static_zero_rows(nullptr);
    EXPECT_EQ(static_zero_rows.rows(), 0u);
    EXPECT_EQ(static_zero_rows.cols(), 3u);
    EXPECT_EQ(static_zero_rows.size(), 0u);
    EXPECT_TRUE(static_zero_rows.empty());
    const auto szr_col = static_zero_rows.col(2);
    EXPECT_TRUE(szr_col.empty());
    EXPECT_EQ(szr_col.data(), nullptr);
    EXPECT_EQ(static_zero_rows.span().size(), 0u);

    MatrixView<double, 3, 0> static_zero_cols(buf.data());
    EXPECT_EQ(static_zero_cols.rows(), 3u);
    EXPECT_EQ(static_zero_cols.cols(), 0u);
    EXPECT_EQ(static_zero_cols.size(), 0u);
    EXPECT_TRUE(static_zero_cols.empty());
    const auto szc_row = static_zero_cols.row(1);
    EXPECT_TRUE(szc_row.empty());
    EXPECT_EQ(szc_row.data(), nullptr);
    EXPECT_EQ(static_zero_cols.span().size(), 0u);

    MatrixView<const double> converted = static_zero_rows;
    EXPECT_EQ(converted.rows(), 0u);
    EXPECT_EQ(converted.cols(), 3u);
    EXPECT_TRUE(converted.empty());
}

TEST(ViewsKmemContractExt, MdspanInteropContract) {
    KEISAN_CONTRACT("views.mdspan.interop");

#if defined(KEISAN_HAS_STD_MDSPAN)
    [[maybe_unused]] std::array<double, 24> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i + 1);
    }

    MatrixView<double> m(buf.data(), 2, 3);
    const auto m_md = m.to_mdspan();
    EXPECT_EQ(m_md.extent(0), 2u);
    EXPECT_EQ(m_md.extent(1), 3u);
    EXPECT_EQ(m_md.stride(0), 3u);
    EXPECT_EQ(m_md.stride(1), 1u);
    EXPECT_DOUBLE_EQ((m_md[1, 2]), buf[5]);

    std::array<double, 16> strided_buf{};
    MatrixView<double> ms(strided_buf.data(), 2, 3, 5);
    const auto ms_md = ms.to_mdspan();
    EXPECT_EQ(ms_md.stride(0), 5u);
    EXPECT_EQ(ms_md.stride(1), 1u);
    ms(1, 2) = 11.0;
    EXPECT_DOUBLE_EQ((ms_md[1, 2]), 11.0);

    MatrixView<double> m_roundtrip(m_md);
    EXPECT_EQ(m_roundtrip.rows(), 2u);
    EXPECT_EQ(m_roundtrip.cols(), 3u);
    EXPECT_EQ(m_roundtrip.row_stride(), 3u);
    EXPECT_DOUBLE_EQ(m_roundtrip(1, 2), buf[5]);

    MatrixView<double> ms_roundtrip(ms_md);
    EXPECT_EQ(ms_roundtrip.row_stride(), 5u);
    EXPECT_DOUBLE_EQ(ms_roundtrip(1, 2), 11.0);

    using ext2_dyn = std::dextents<std::size_t, 2>;
    std::mdspan<double, ext2_dyn> right_md(buf.data(), 2, 3);
    MatrixView<double> from_right(right_md);
    EXPECT_EQ(from_right.rows(), 2u);
    EXPECT_EQ(from_right.cols(), 3u);
    EXPECT_EQ(from_right.row_stride(), 3u);
    EXPECT_DOUBLE_EQ(from_right(1, 2), buf[5]);

    using ext2_static = std::extents<std::size_t, 2, 3>;
    std::mdspan<double, ext2_static> static_md(buf.data());
    MatrixView<double, 2, 3> from_static_md(static_md);
    EXPECT_EQ(from_static_md.rows(), 2u);
    EXPECT_EQ(from_static_md.cols(), 3u);
    EXPECT_DOUBLE_EQ(from_static_md(1, 2), buf[5]);
    MatrixView deduced_mv(static_md);
    static_assert(decltype(deduced_mv)::static_rows == 2);
    static_assert(decltype(deduced_mv)::static_cols == 3);
    EXPECT_DOUBLE_EQ(deduced_mv(0, 2), buf[2]);

    using ext2_map = std::layout_stride::mapping<ext2_dyn>;
    std::mdspan<double, ext2_dyn, std::layout_stride> stride_md(
        buf.data(), ext2_map(ext2_dyn(2, 3), std::array<std::size_t, 2>{5, 1})
    );
    MatrixView<double> from_stride_md(stride_md);
    EXPECT_EQ(from_stride_md.row_stride(), 5u);
    EXPECT_DOUBLE_EQ(from_stride_md(1, 2), buf[7]);

    constexpr std::size_t nx = 3;
    constexpr std::size_t ny = 4;
    constexpr std::size_t nz = 2;
    TensorView3D<double> t(buf.data(), nx, ny, nz);
    const auto t_md = t.to_mdspan();
    EXPECT_EQ(t_md.extent(0), nz);
    EXPECT_EQ(t_md.extent(1), ny);
    EXPECT_EQ(t_md.extent(2), nx);
    EXPECT_EQ(t_md.stride(0), nx * ny);
    EXPECT_EQ(t_md.stride(1), nx);
    EXPECT_EQ(t_md.stride(2), 1u);
    EXPECT_DOUBLE_EQ((t_md[1, 2, 1]), t(1, 2, 1));

    TensorView3D<double> t_roundtrip(t_md);
    EXPECT_EQ(t_roundtrip.nx(), nx);
    EXPECT_EQ(t_roundtrip.ny(), ny);
    EXPECT_EQ(t_roundtrip.nz(), nz);
    EXPECT_EQ(t_roundtrip.stride_y(), nx);
    EXPECT_EQ(t_roundtrip.stride_z(), nx * ny);
    EXPECT_DOUBLE_EQ(t_roundtrip(1, 2, 1), t(1, 2, 1));

    using ext3_dyn = std::dextents<std::size_t, 3>;
    std::mdspan<double, ext3_dyn> right_t_md(buf.data(), nz, ny, nx);
    TensorView3D<double> t_from_right(right_t_md);
    EXPECT_EQ(t_from_right.nx(), nx);
    EXPECT_EQ(t_from_right.ny(), ny);
    EXPECT_EQ(t_from_right.nz(), nz);
    EXPECT_DOUBLE_EQ(t_from_right(1, 2, 1), t(1, 2, 1));

    using ext3_static = std::extents<std::size_t, nz, ny, nx>;
    std::mdspan<double, ext3_static> static_t_md(buf.data());
    TensorView3D<double, nx, ny, nz> t_from_static_md(static_t_md);
    EXPECT_EQ(t_from_static_md.nx(), nx);
    EXPECT_DOUBLE_EQ(t_from_static_md(2, 3, 1), buf[2 + 3 * nx + nx * ny]);
    TensorView3D deduced_tv(static_t_md);
    static_assert(decltype(deduced_tv)::static_nx == nx);
    static_assert(decltype(deduced_tv)::static_ny == ny);
    static_assert(decltype(deduced_tv)::static_nz == nz);
    EXPECT_DOUBLE_EQ(deduced_tv(1, 1, 1), buf[1 + nx + nx * ny]);

    using ext3_map = std::layout_stride::mapping<ext3_dyn>;
    std::mdspan<double, ext3_dyn, std::layout_stride> stride_t_md(
        buf.data(),
        ext3_map(ext3_dyn(nz, ny, nx), std::array<std::size_t, 3>{nx * ny + 4, nx + 1, 1})
    );
    TensorView3D<double> t_from_stride_md(stride_t_md);
    EXPECT_EQ(t_from_stride_md.nx(), nx);
    EXPECT_EQ(t_from_stride_md.ny(), ny);
    EXPECT_EQ(t_from_stride_md.nz(), nz);
    EXPECT_EQ(t_from_stride_md.stride_y(), nx + 1);
    EXPECT_EQ(t_from_stride_md.stride_z(), nx * ny + 4);

    MatrixView<double> empty_m;
    const auto empty_m_md = empty_m.to_mdspan();
    EXPECT_EQ(empty_m_md.extent(0), 0u);
    EXPECT_EQ(empty_m_md.extent(1), 0u);
    EXPECT_GE(empty_m_md.stride(0), 1u);
    EXPECT_EQ(empty_m_md.stride(1), 1u);

    MatrixView<double> zero_cols(nullptr, 3, 0);
    const auto zero_cols_md = zero_cols.to_mdspan();
    EXPECT_EQ(zero_cols_md.extent(0), 3u);
    EXPECT_EQ(zero_cols_md.extent(1), 0u);
    EXPECT_GE(zero_cols_md.stride(0), 1u);
    EXPECT_EQ(zero_cols_md.stride(1), 1u);

    TensorView3D<double> empty_t;
    const auto empty_t_md = empty_t.to_mdspan();
    EXPECT_EQ(empty_t_md.extent(0), 0u);
    EXPECT_EQ(empty_t_md.extent(1), 0u);
    EXPECT_EQ(empty_t_md.extent(2), 0u);
    EXPECT_GE(empty_t_md.stride(0), 1u);
    EXPECT_GE(empty_t_md.stride(1), 1u);
    EXPECT_EQ(empty_t_md.stride(2), 1u);

    TensorView3D<double> zero_x_t(nullptr, 0, 3, 2);
    const auto zero_x_md = zero_x_t.to_mdspan();
    EXPECT_GE(zero_x_md.stride(0), 1u);
    EXPECT_GE(zero_x_md.stride(1), 1u);
    EXPECT_EQ(zero_x_md.stride(2), 1u);
#else
    // std::mdspan unavailable: views retain structural, slicing, and span behavior.
    std::array<double, 12> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i + 1);
    }
    MatrixView<double> m(buf.data(), 3, 4);
    EXPECT_EQ(m.size(), 12u);
    EXPECT_EQ(m.row(1)[2], buf[6]);
    EXPECT_EQ(m.col(1)[2], buf[9]);
    EXPECT_EQ(m.subview(1, 1, 2, 2)(1, 1), buf[10]);
    EXPECT_EQ(m.span().size(), 12u);

    std::array<double, 12> tbuf{};
    for (std::size_t i = 0; i < tbuf.size(); ++i) {
        tbuf[i] = static_cast<double>(i + 1);
    }
    TensorView3D<double> t(tbuf.data(), 2, 2, 3);
    EXPECT_EQ(t.size(), 12u);
    EXPECT_EQ(t.slice_z(1)(1, 1), t(1, 1, 1));
    EXPECT_EQ(t.pencil_x(0, 2)[1], t(1, 0, 2));
    EXPECT_EQ(t.pencil_y(1, 2)[1], t(1, 1, 2));
    EXPECT_EQ(t.pencil_z(1, 1)[2], t(1, 1, 2));
    EXPECT_EQ(t.subview(0, 0, 1, 1, 2, 2)(0, 1, 0), t(0, 1, 1));
    EXPECT_EQ(t.span().size(), 12u);
    EXPECT_TRUE(std::is_copy_constructible_v<MatrixView<double>>);
#endif
}

TEST(ViewsKmemContractExt, TensorZeroExtentContract) {
    KEISAN_CONTRACT("views.tensor3d.zero_extent");

    TensorView3D<double> zero_x(nullptr, 0, 3, 2, 4, 12);
    EXPECT_EQ(zero_x.nx(), 0u);
    EXPECT_EQ(zero_x.ny(), 3u);
    EXPECT_EQ(zero_x.nz(), 2u);
    EXPECT_EQ(zero_x.size(), 0u);
    EXPECT_TRUE(zero_x.empty());
    const auto zx_slice = zero_x.slice_z(1);
    EXPECT_TRUE(zx_slice.empty());
    EXPECT_EQ(zx_slice.rows(), 3u);
    EXPECT_EQ(zx_slice.cols(), 0u);
    EXPECT_EQ(zx_slice.data(), nullptr);
    const auto zx_px = zero_x.pencil_x(1, 1);
    EXPECT_TRUE(zx_px.empty());
    EXPECT_EQ(zx_px.data(), nullptr);
    const auto zx_sub = zero_x.subview(0, 1, 1, 0, 2, 1);
    EXPECT_TRUE(zx_sub.empty());
    EXPECT_EQ(zx_sub.nx(), 0u);
    EXPECT_EQ(zx_sub.ny(), 2u);
    EXPECT_EQ(zx_sub.nz(), 1u);
    EXPECT_EQ(zx_sub.data(), nullptr);

    TensorView3D<double> zero_x_contig(nullptr, 0, 3, 2);
    EXPECT_TRUE(zero_x_contig.is_contiguous());
    EXPECT_EQ(zero_x_contig.span().size(), 0u);

    TensorView3D<double> zero_y(nullptr, 3, 0, 2, 3, 12);
    EXPECT_EQ(zero_y.nx(), 3u);
    EXPECT_EQ(zero_y.ny(), 0u);
    EXPECT_EQ(zero_y.nz(), 2u);
    EXPECT_EQ(zero_y.size(), 0u);
    EXPECT_TRUE(zero_y.empty());
    const auto zy_slice = zero_y.slice_z(1);
    EXPECT_TRUE(zy_slice.empty());
    EXPECT_EQ(zy_slice.rows(), 0u);
    EXPECT_EQ(zy_slice.cols(), 3u);
    EXPECT_EQ(zy_slice.data(), nullptr);
    const auto zy_py = zero_y.pencil_y(1, 1);
    EXPECT_TRUE(zy_py.empty());
    EXPECT_EQ(zy_py.data(), nullptr);
    const auto zy_sub = zero_y.subview(1, 0, 1, 2, 0, 1);
    EXPECT_TRUE(zy_sub.empty());
    EXPECT_EQ(zy_sub.nx(), 2u);
    EXPECT_EQ(zy_sub.ny(), 0u);
    EXPECT_EQ(zy_sub.nz(), 1u);
    EXPECT_EQ(zy_sub.data(), nullptr);

    TensorView3D<double> zero_y_contig(nullptr, 3, 0, 2);
    EXPECT_TRUE(zero_y_contig.is_contiguous());
    EXPECT_EQ(zero_y_contig.span().size(), 0u);

    TensorView3D<double> zero_z(nullptr, 3, 2, 0);
    EXPECT_EQ(zero_z.nx(), 3u);
    EXPECT_EQ(zero_z.ny(), 2u);
    EXPECT_EQ(zero_z.nz(), 0u);
    EXPECT_EQ(zero_z.size(), 0u);
    EXPECT_TRUE(zero_z.empty());
    EXPECT_TRUE(zero_z.is_contiguous());
    EXPECT_EQ(zero_z.span().size(), 0u);
    const auto zz_pz = zero_z.pencil_z(1, 1);
    EXPECT_TRUE(zz_pz.empty());
    EXPECT_EQ(zz_pz.data(), nullptr);
    const auto zz_sub = zero_z.subview(1, 1, 0, 2, 1, 0);
    EXPECT_TRUE(zz_sub.empty());
    EXPECT_EQ(zz_sub.nx(), 2u);
    EXPECT_EQ(zz_sub.ny(), 1u);
    EXPECT_EQ(zz_sub.nz(), 0u);
    EXPECT_EQ(zz_sub.data(), nullptr);

    TensorView3D<double, 0, 2, 3> static_zero_x(nullptr);
    EXPECT_EQ(static_zero_x.nx(), 0u);
    EXPECT_EQ(static_zero_x.ny(), 2u);
    EXPECT_EQ(static_zero_x.nz(), 3u);
    EXPECT_EQ(static_zero_x.size(), 0u);
    EXPECT_TRUE(static_zero_x.empty());
    EXPECT_EQ(static_zero_x.span().size(), 0u);
    const auto szx_slice = static_zero_x.slice_z(1);
    EXPECT_EQ(szx_slice.rows(), 2u);
    EXPECT_EQ(szx_slice.cols(), 0u);

    TensorView3D<double, 2, 0, 3> static_zero_y(nullptr);
    EXPECT_EQ(static_zero_y.nx(), 2u);
    EXPECT_EQ(static_zero_y.ny(), 0u);
    EXPECT_EQ(static_zero_y.nz(), 3u);
    EXPECT_EQ(static_zero_y.size(), 0u);
    EXPECT_EQ(static_zero_y.span().size(), 0u);

    TensorView3D<double, 2, 3, 0> static_zero_z(nullptr);
    EXPECT_EQ(static_zero_z.nx(), 2u);
    EXPECT_EQ(static_zero_z.ny(), 3u);
    EXPECT_EQ(static_zero_z.nz(), 0u);
    EXPECT_EQ(static_zero_z.size(), 0u);
    EXPECT_EQ(static_zero_z.span().size(), 0u);

    TensorView3D<const double> converted = static_zero_x;
    EXPECT_EQ(converted.nx(), 0u);
    EXPECT_EQ(converted.ny(), 2u);
    EXPECT_TRUE(converted.empty());
}

TEST(ViewsKmemContractExt, ValidationConstructorsContract) {
    KEISAN_CONTRACT("views.validation.constructors");

    static_assert(static_cast<unsigned char>(ViewCheckStatus::ok) == 0);
    static_assert(static_cast<unsigned char>(ViewCheckStatus::overflow) == 1);
    static_assert(static_cast<unsigned char>(ViewCheckStatus::size_too_small) == 2);
    static_assert(static_cast<unsigned char>(ViewCheckStatus::out_of_range) == 3);
    static_assert(static_cast<unsigned char>(ViewCheckStatus::invalid_stride) == 4);
    static_assert(static_cast<unsigned char>(ViewCheckStatus::not_contiguous) == 5);

    using keisan::detail::check_matrix_dimensions;
    using keisan::detail::check_matrix_span_bounds;
    using keisan::detail::check_tensor3d_plane_dims;
    using keisan::detail::check_tensor3d_span_bounds;
    using keisan::detail::check_tensor3d_static_extents;

    EXPECT_EQ(check_matrix_dimensions(3, 4), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_dimensions(1, kMaxSize), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_dimensions(kMaxSize, 1), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_dimensions(0, kMaxSize), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_dimensions(2, kMaxSize / 2 + 1), ViewCheckStatus::overflow);
    EXPECT_EQ(check_matrix_dimensions(kMaxSize / 2 + 1, 2), ViewCheckStatus::overflow);
    EXPECT_NE(check_matrix_dimensions(2, kMaxSize / 2 + 1), ViewCheckStatus::not_contiguous);

    EXPECT_EQ(check_matrix_span_bounds(0, kMaxSize, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_span_bounds(3, 0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_span_bounds(2, 2, 4), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_span_bounds(2, 2, 5), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_span_bounds(2, 2, 3), ViewCheckStatus::size_too_small);
    EXPECT_EQ(check_matrix_span_bounds(kMaxSize / 2 + 1, 2, kMaxSize),
              ViewCheckStatus::overflow);
    EXPECT_EQ(check_matrix_span_bounds(2, kMaxSize / 2 + 1, kMaxSize),
              ViewCheckStatus::overflow);

    EXPECT_EQ(check_tensor3d_plane_dims(0, kMaxSize), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_plane_dims(1, kMaxSize), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_plane_dims(kMaxSize, 1), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_plane_dims(2, kMaxSize / 2 + 1), ViewCheckStatus::overflow);
    EXPECT_EQ(check_tensor3d_plane_dims(kMaxSize / 2 + 1, 2), ViewCheckStatus::overflow);

    EXPECT_EQ(check_tensor3d_span_bounds(0, 2, 2, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_span_bounds(2, 0, 2, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_span_bounds(2, 2, 0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_span_bounds(2, 3, 4, 24), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_span_bounds(2, 3, 4, 23), ViewCheckStatus::size_too_small);
    EXPECT_EQ(check_tensor3d_span_bounds(kMaxSize / 2 + 1, 2, 1, kMaxSize),
              ViewCheckStatus::overflow);
    EXPECT_EQ(check_tensor3d_span_bounds(4, 4, kMaxSize / 8 + 1, kMaxSize),
              ViewCheckStatus::overflow);

    EXPECT_TRUE(check_tensor3d_static_extents(2, 3, 4));
    EXPECT_TRUE(check_tensor3d_static_extents(0, kMaxSize, kMaxSize));
    EXPECT_TRUE(check_tensor3d_static_extents(kMaxSize, 1, 1));
    EXPECT_FALSE(check_tensor3d_static_extents(2, kMaxSize / 2 + 1, 1));
    EXPECT_FALSE(check_tensor3d_static_extents(2, 2, kMaxSize / 2 + 1));

    [[maybe_unused]] std::array<double, 24> buf{};
    std::array<double, 24> snapshot{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i + 3);
        snapshot[i] = buf[i];
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((void)MatrixView<double>(nullptr, 2, 2), std::invalid_argument);
    EXPECT_THROW(((void)MatrixView<double, 2, 3>(nullptr)), std::invalid_argument);
    EXPECT_THROW(((void)MatrixView<double, 2, 3>(buf.data(), 3, 2)), std::invalid_argument);
    EXPECT_THROW((void)MatrixView<double>(std::span<double>(buf.data(), 3), 2, 2),
                 std::invalid_argument);
    EXPECT_THROW(((void)MatrixView<double, 2, 3>(std::span<double>(buf.data(), 5))),
                 std::invalid_argument);
    EXPECT_THROW((void)MatrixView<double>(buf.data(), kMaxSize / 2 + 1, 2),
                 std::length_error);
    EXPECT_THROW((void)MatrixView<double>(std::span<double>(buf), kMaxSize / 2 + 1, 2),
                 std::length_error);

    EXPECT_THROW((void)TensorView3D<double>(nullptr, 2, 2, 2), std::invalid_argument);
    EXPECT_THROW(((void)TensorView3D<double, 2, 3, 4>(nullptr)), std::invalid_argument);
    EXPECT_THROW(((void)TensorView3D<double, 2, 3, 4>(buf.data(), 2, 3, 5)),
                 std::invalid_argument);
    EXPECT_THROW((void)TensorView3D<double>(std::span<double>(buf.data(), 23), 2, 3, 4),
                 std::invalid_argument);
    EXPECT_THROW(((void)TensorView3D<double, 2, 3, 4>(std::span<double>(buf.data(), 23))),
                 std::invalid_argument);
    EXPECT_THROW((void)TensorView3D<double>(buf.data(), kMaxSize / 2 + 1, 2, 1),
                 std::length_error);
    EXPECT_THROW((void)TensorView3D<double>(buf.data(), 2, 2, kMaxSize / 2 + 1),
                 std::length_error);
    EXPECT_THROW((void)TensorView3D<double>(std::span<double>(buf), 2, 2, kMaxSize / 2 + 1),
                 std::length_error);

    // Failed validation must not write to caller storage.
    for (std::size_t i = 0; i < buf.size(); ++i) {
        EXPECT_DOUBLE_EQ(buf[i], snapshot[i]);
    }

    MatrixView<double> empty_ok(nullptr, 0, 0);
    EXPECT_TRUE(empty_ok.empty());
    TensorView3D<double> empty_t_ok(nullptr, 0, 2, 3);
    EXPECT_TRUE(empty_t_ok.empty());
#elif defined(KEISAN_NO_CHECKS)
    MatrixView<double> unchecked_null(nullptr, 2, 2);
    EXPECT_EQ(unchecked_null.rows(), 2u);
    EXPECT_EQ(unchecked_null.cols(), 2u);
    EXPECT_EQ(unchecked_null.data(), nullptr);

    MatrixView<double, 2, 3> unchecked_static_dims(buf.data(), 3, 2);
    EXPECT_EQ(unchecked_static_dims.rows(), 2u);
    EXPECT_EQ(unchecked_static_dims.cols(), 3u);

    MatrixView<double> unchecked_overflow(buf.data(), kMaxSize / 2 + 1, 2);
    EXPECT_EQ(unchecked_overflow.rows(), kMaxSize / 2 + 1);
    EXPECT_EQ(unchecked_overflow.cols(), 2u);

    TensorView3D<double> unchecked_tnull(nullptr, 2, 2, 2);
    EXPECT_EQ(unchecked_tnull.nx(), 2u);
    EXPECT_EQ(unchecked_tnull.data(), nullptr);

    TensorView3D<double> unchecked_toverflow(buf.data(), 2, 2, kMaxSize / 2 + 1);
    EXPECT_EQ(unchecked_toverflow.nx(), 2u);
    EXPECT_EQ(unchecked_toverflow.nz(), kMaxSize / 2 + 1);
#endif
}

TEST(ViewsKmemContractExt, ValidationOverflowContract) {
    KEISAN_CONTRACT("views.validation.overflow");

    using keisan::detail::check_matrix_dimensions;
    using keisan::detail::check_matrix_mdspan_strides;
    using keisan::detail::check_matrix_span_bounds;
    using keisan::detail::check_matrix_strides;
    using keisan::detail::check_tensor3d_mdspan_strides;
    using keisan::detail::check_tensor3d_plane_dims;
    using keisan::detail::check_tensor3d_span_bounds;
    using keisan::detail::check_tensor3d_static_extents;
    using keisan::detail::tensor3d_min_stride_z;

    EXPECT_EQ(check_matrix_dimensions(kMaxSize / 2 + 1, 2), ViewCheckStatus::overflow);
    EXPECT_EQ(check_matrix_strides(3, 1, kMaxSize / 2 + 1), ViewCheckStatus::overflow);
    EXPECT_EQ(check_matrix_strides(2, 2, kMaxSize - 1), ViewCheckStatus::overflow);
    EXPECT_EQ(check_matrix_strides(2, 2, kMaxSize - 2), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_span_bounds(kMaxSize / 2 + 1, 2, kMaxSize),
              ViewCheckStatus::overflow);
    EXPECT_EQ(check_matrix_mdspan_strides(2, 2, kMaxSize, 1), ViewCheckStatus::overflow);
    EXPECT_EQ(check_matrix_mdspan_strides(kMaxSize / 2 + 1, 2, kMaxSize, 1),
              ViewCheckStatus::overflow);

    EXPECT_EQ(check_tensor3d_plane_dims(2, kMaxSize / 2 + 1), ViewCheckStatus::overflow);
    EXPECT_EQ(tensor3d_min_stride_z(3, 2, kMaxSize / 2 + 1), kMaxSize);
    EXPECT_EQ(check_tensor3d_span_bounds(kMaxSize / 2 + 1, 2, 1, kMaxSize),
              ViewCheckStatus::overflow);
    EXPECT_EQ(check_tensor3d_span_bounds(4, 4, kMaxSize / 8 + 1, kMaxSize),
              ViewCheckStatus::overflow);
    EXPECT_FALSE(check_tensor3d_static_extents(2, kMaxSize / 2 + 1, 1));
    EXPECT_FALSE(check_tensor3d_static_extents(2, 2, kMaxSize / 2 + 1));

    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 2, 1, kMaxSize / 2 + 1, 4),
              ViewCheckStatus::overflow);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 2, 1, 2, kMaxSize / 2 + 1),
              ViewCheckStatus::overflow);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 1, 1, 2, kMaxSize), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 1, 1, 1, kMaxSize, 0), ViewCheckStatus::ok);

    [[maybe_unused]] std::array<double, 24> buf{};

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((void)MatrixView<double>(buf.data(), kMaxSize / 2 + 1, 2),
                 std::length_error);
    EXPECT_THROW(((void)MatrixView<double, 2, 3>(buf.data(), 2, 2)), std::invalid_argument);
    EXPECT_THROW((void)MatrixView<double>(std::span<double>(buf), kMaxSize / 2 + 1, 2),
                 std::length_error);
    EXPECT_THROW((void)TensorView3D<double>(buf.data(), kMaxSize / 2 + 1, 2, 1),
                 std::length_error);
    EXPECT_THROW((void)TensorView3D<double>(buf.data(), 2, 2, kMaxSize / 2 + 1),
                 std::length_error);
    EXPECT_THROW((void)TensorView3D<double>(std::span<double>(buf), kMaxSize / 2 + 1, 2, 1),
                 std::length_error);
#elif defined(KEISAN_NO_CHECKS)
    MatrixView<double> unchecked_m(buf.data(), kMaxSize / 2 + 1, 2);
    EXPECT_EQ(unchecked_m.rows(), kMaxSize / 2 + 1);
    EXPECT_EQ(unchecked_m.cols(), 2u);

    TensorView3D<double> unchecked_t(buf.data(), kMaxSize / 2 + 1, 2, 1);
    EXPECT_EQ(unchecked_t.nx(), kMaxSize / 2 + 1);
    EXPECT_EQ(unchecked_t.ny(), 2u);
    EXPECT_EQ(unchecked_t.nz(), 1u);
#endif
}

TEST(ViewsKmemContractExt, ValidationStridesContract) {
    KEISAN_CONTRACT("views.validation.strides");

    using keisan::detail::check_matrix_mdspan_strides;
    using keisan::detail::check_matrix_strides;
    using keisan::detail::check_tensor3d_mdspan_strides;
    using keisan::detail::normalize_unit_stride;
    using keisan::detail::tensor3d_min_stride_z;

    EXPECT_EQ(normalize_unit_stride(0, 0, 0), 1u);
    EXPECT_EQ(normalize_unit_stride(0, 0, 7), 7u);
    EXPECT_EQ(normalize_unit_stride(1, 0, 0), 1u);
    EXPECT_EQ(normalize_unit_stride(1, 0, 5), 5u);
    EXPECT_EQ(normalize_unit_stride(0, 0, 5), 5u);
    EXPECT_EQ(normalize_unit_stride(1, 3, 5), 3u);
    EXPECT_EQ(normalize_unit_stride(2, 0, 5), 0u);
    EXPECT_EQ(normalize_unit_stride(2, 4, 5), 4u);
    EXPECT_EQ(normalize_unit_stride(1, 0, 1), 1u);

    EXPECT_EQ(check_matrix_strides(1, 3, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_strides(0, 3, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_strides(2, 0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_strides(2, 3, 2), ViewCheckStatus::invalid_stride);
    EXPECT_EQ(check_matrix_strides(2, 3, 5), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_strides(3, 3, 3), ViewCheckStatus::ok);

    EXPECT_EQ(check_matrix_mdspan_strides(0, 3, 0, 2), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_mdspan_strides(2, 0, 0, 2), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_mdspan_strides(2, 2, 2, 2), ViewCheckStatus::invalid_stride);
    EXPECT_EQ(check_matrix_mdspan_strides(2, 3, 2, 1), ViewCheckStatus::invalid_stride);
    EXPECT_EQ(check_matrix_mdspan_strides(2, 3, 5, 1), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_mdspan_strides(1, 3, 0, 1), ViewCheckStatus::ok);

    EXPECT_EQ(tensor3d_min_stride_z(5, 2, 2), 5u);
    EXPECT_EQ(tensor3d_min_stride_z(3, 2, 2), 4u);
    EXPECT_EQ(tensor3d_min_stride_z(0, 0, 7), 0u);
    EXPECT_EQ(tensor3d_min_stride_z(4, 1, 4), 4u);
    EXPECT_EQ(tensor3d_min_stride_z(4, 2, kMaxSize / 2 + 1), kMaxSize);

    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 2, 1, 2, 4), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 2, 1, 4, 8), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_mdspan_strides(0, 2, 2, 5, 0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 0, 2, 5, 0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 0, 5, 0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 2, 2, 2, 4),
              ViewCheckStatus::invalid_stride);
    EXPECT_EQ(check_tensor3d_mdspan_strides(4, 2, 2, 1, 3, 6),
              ViewCheckStatus::invalid_stride);
    EXPECT_EQ(check_tensor3d_mdspan_strides(4, 2, 2, 1, 4, 7),
              ViewCheckStatus::invalid_stride);
    EXPECT_EQ(check_tensor3d_mdspan_strides(3, 1, 2, 1, 0, 2),
              ViewCheckStatus::invalid_stride);
    EXPECT_EQ(check_tensor3d_mdspan_strides(3, 1, 2, 1, 0, 3), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 2, 1, kMaxSize / 2 + 1, 4),
              ViewCheckStatus::overflow);
    EXPECT_EQ(check_tensor3d_mdspan_strides(2, 2, 2, 1, 2, kMaxSize / 2 + 1),
              ViewCheckStatus::overflow);

    std::array<double, 64> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i);
    }

    MatrixView<double> one_row(buf.data(), 1, 3, 0);
    EXPECT_EQ(one_row.row_stride(), 3u);
    EXPECT_EQ(one_row.col(2).stride(), 3u);
    EXPECT_DOUBLE_EQ(one_row.col(2)[0], buf[2]);

    MatrixView<double> zero_rows_stride(nullptr, 0, 3, 0);
    EXPECT_EQ(zero_rows_stride.row_stride(), 3u);
    MatrixView<double> one_row_zero_cols(nullptr, 1, 0, 0);
    EXPECT_EQ(one_row_zero_cols.row_stride(), 1u);

    MatrixView<double> one_row_custom(buf.data(), 1, 3, 7);
    EXPECT_EQ(one_row_custom.row_stride(), 7u);
    EXPECT_TRUE(one_row_custom.is_contiguous());

    MatrixView<double> strided(buf.data(), 2, 3, 5);
    EXPECT_EQ(strided.row_stride(), 5u);
    EXPECT_FALSE(strided.is_contiguous());

    TensorView3D<double> one_row_t(buf.data(), 4, 1, 2, 0, 4);
    EXPECT_EQ(one_row_t.stride_y(), 4u);
    EXPECT_EQ(one_row_t.stride_z(), 4u);
    EXPECT_EQ(one_row_t.pencil_y(2, 1).stride(), 4u);
    EXPECT_DOUBLE_EQ(one_row_t.pencil_y(2, 1)[0], buf[6]);

    TensorView3D<double> single_plane_t(buf.data(), 3, 1, 1, 0, 0);
    EXPECT_EQ(single_plane_t.stride_y(), 3u);
    EXPECT_EQ(single_plane_t.stride_z(), 3u);

    TensorView3D<double> padded_plane_t(buf.data(), 2, 2, 2, 4, 8);
    EXPECT_EQ(padded_plane_t.stride_y(), 4u);
    EXPECT_EQ(padded_plane_t.stride_z(), 8u);
    EXPECT_FALSE(padded_plane_t.is_contiguous());

    TensorView3D<double> max_plane_stride(buf.data(), 2, 2, 1, 4, kMaxSize);
    EXPECT_EQ(max_plane_stride.nz(), 1u);
    EXPECT_EQ(max_plane_stride.stride_z(), kMaxSize);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((void)MatrixView<double>(buf.data(), 2, 3, 2), std::invalid_argument);
    EXPECT_THROW((void)MatrixView<double>(buf.data(), 2, 1, kMaxSize), std::length_error);
    EXPECT_THROW((void)TensorView3D<double>(buf.data(), 3, 2, 2, 2, 8),
                 std::invalid_argument);
    EXPECT_THROW((void)TensorView3D<double>(buf.data(), 2, 2, 2, 4, 7),
                 std::invalid_argument);
    EXPECT_THROW((void)TensorView3D<double>(buf.data(), 2, 2, 2, 4, kMaxSize),
                 std::length_error);

    MatrixView<double> non_contig_m(buf.data(), 2, 3, 5);
    EXPECT_THROW((void)non_contig_m.span(), std::logic_error);
    TensorView3D<double> non_contig_t(buf.data(), 2, 2, 2, 4, 8);
    EXPECT_THROW((void)non_contig_t.span(), std::logic_error);

#if defined(KEISAN_HAS_STD_MDSPAN)
    using ext2_t = std::dextents<std::size_t, 2>;
    using map2_t = std::layout_stride::mapping<ext2_t>;
    std::mdspan<double, ext2_t, std::layout_stride> bad_col_md(
        buf.data(), map2_t(ext2_t(2, 2), std::array<std::size_t, 2>{2, 2})
    );
    EXPECT_THROW((void)MatrixView<double>(bad_col_md), std::invalid_argument);

    std::mdspan<double, ext2_t, std::layout_stride> bad_row_md(
        buf.data(), map2_t(ext2_t(2, 4), std::array<std::size_t, 2>{2, 1})
    );
    EXPECT_THROW((void)MatrixView<double>(bad_row_md), std::invalid_argument);

    using ext3_t = std::dextents<std::size_t, 3>;
    using map3_t = std::layout_stride::mapping<ext3_t>;
    std::mdspan<double, ext3_t, std::layout_stride> bad_x_md(
        buf.data(), map3_t(ext3_t(2, 2, 2), std::array<std::size_t, 3>{8, 2, 2})
    );
    EXPECT_THROW((void)TensorView3D<double>(bad_x_md), std::invalid_argument);

    std::mdspan<double, ext3_t, std::layout_stride> bad_y_md(
        buf.data(), map3_t(ext3_t(2, 2, 3), std::array<std::size_t, 3>{16, 2, 1})
    );
    EXPECT_THROW((void)TensorView3D<double>(bad_y_md), std::invalid_argument);

    std::mdspan<double, ext3_t, std::layout_stride> bad_z_md(
        buf.data(), map3_t(ext3_t(2, 2, 2), std::array<std::size_t, 3>{3, 2, 1})
    );
    EXPECT_THROW((void)TensorView3D<double>(bad_z_md), std::invalid_argument);
#endif
#elif defined(KEISAN_NO_CHECKS)
    MatrixView<double> unchecked_stride(buf.data(), 2, 3, 2);
    EXPECT_EQ(unchecked_stride.row_stride(), 2u);
    EXPECT_EQ(unchecked_stride.span().size(), 6u);

    TensorView3D<double> unchecked_tstride(buf.data(), 3, 2, 2, 2, 8);
    EXPECT_EQ(unchecked_tstride.stride_y(), 2u);
    EXPECT_EQ(unchecked_tstride.stride_z(), 8u);
    EXPECT_EQ(unchecked_tstride.span().size(), 12u);

#if defined(KEISAN_HAS_STD_MDSPAN)
    using ext2_t = std::dextents<std::size_t, 2>;
    using map2_t = std::layout_stride::mapping<ext2_t>;
    std::mdspan<double, ext2_t, std::layout_stride> bad_col_md(
        buf.data(), map2_t(ext2_t(2, 2), std::array<std::size_t, 2>{2, 2})
    );
    MatrixView<double> unchecked_md(bad_col_md);
    EXPECT_EQ(unchecked_md.cols(), 2u);
#endif
#endif
}

TEST(ViewsKmemContractExt, ValidationSubviewContract) {
    KEISAN_CONTRACT("views.validation.subview");

    using keisan::detail::check_matrix_subview;
    using keisan::detail::check_tensor3d_subview;

    EXPECT_EQ(check_matrix_subview(4, 4, 0, 0, 4, 4), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_subview(4, 4, 2, 2, 2, 2), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_subview(4, 4, 4, 4, 0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_matrix_subview(4, 4, 5, 0, 0, 0), ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_matrix_subview(4, 4, 2, 0, 3, 1), ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_matrix_subview(4, 4, 0, 5, 0, 0), ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_matrix_subview(4, 4, 0, 2, 0, 3), ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_matrix_subview(0, 0, 0, 0, 0, 0), ViewCheckStatus::ok);

    EXPECT_EQ(check_tensor3d_subview(2, 3, 4, 0, 0, 0, 2, 3, 4), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_subview(2, 3, 4, 2, 3, 4, 0, 0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(check_tensor3d_subview(2, 3, 4, 3, 0, 0, 0, 1, 1),
              ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_tensor3d_subview(2, 3, 4, 1, 0, 0, 2, 1, 1),
              ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_tensor3d_subview(2, 3, 4, 0, 4, 0, 1, 0, 1),
              ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_tensor3d_subview(2, 3, 4, 0, 2, 0, 1, 2, 1),
              ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_tensor3d_subview(2, 3, 4, 0, 0, 5, 1, 1, 0),
              ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_tensor3d_subview(2, 3, 4, 0, 0, 2, 1, 1, 3),
              ViewCheckStatus::out_of_range);
    EXPECT_EQ(check_tensor3d_subview(0, 0, 0, 0, 0, 0, 0, 0, 0), ViewCheckStatus::ok);

    std::array<double, 12> mbuf{};
    for (std::size_t i = 0; i < mbuf.size(); ++i) {
        mbuf[i] = static_cast<double>(i + 1);
    }
    MatrixView<double> m(mbuf.data(), 3, 4);
    const auto m_sub = m.subview(1, 1, 2, 2);
    EXPECT_DOUBLE_EQ(m_sub(0, 0), mbuf[5]);
    EXPECT_DOUBLE_EQ(m_sub(1, 1), mbuf[10]);
    const auto m_empty = m.subview(3, 4, 0, 0);
    EXPECT_TRUE(m_empty.empty());
    EXPECT_EQ(m_empty.data(), nullptr);

    std::array<double, 24> tbuf{};
    for (std::size_t i = 0; i < tbuf.size(); ++i) {
        tbuf[i] = static_cast<double>(i + 1);
    }
    TensorView3D<double> t(tbuf.data(), 2, 3, 4);
    const auto t_sub = t.subview(1, 1, 1, 1, 2, 2);
    EXPECT_EQ(t_sub.nx(), 1u);
    EXPECT_EQ(t_sub.ny(), 2u);
    EXPECT_EQ(t_sub.nz(), 2u);
    EXPECT_DOUBLE_EQ(t_sub(0, 1, 1), t(1, 2, 2));
    const auto t_empty = t.subview(2, 3, 4, 0, 0, 0);
    EXPECT_TRUE(t_empty.empty());
    EXPECT_EQ(t_empty.data(), nullptr);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    const auto m_snapshot = mbuf;
    const auto t_snapshot = tbuf;
    EXPECT_THROW((void)m.subview(4, 0, 0, 1), std::out_of_range);
    EXPECT_THROW((void)m.subview(0, 0, 4, 1), std::out_of_range);
    EXPECT_THROW((void)m.subview(0, 5, 1, 0), std::out_of_range);
    EXPECT_THROW((void)m.subview(0, 0, 1, 5), std::out_of_range);
    EXPECT_THROW((void)t.subview(3, 0, 0, 1, 1, 1), std::out_of_range);
    EXPECT_THROW((void)t.subview(0, 0, 0, 3, 1, 1), std::out_of_range);
    EXPECT_THROW((void)t.subview(0, 4, 0, 1, 1, 1), std::out_of_range);
    EXPECT_THROW((void)t.subview(0, 0, 0, 1, 4, 1), std::out_of_range);
    EXPECT_THROW((void)t.subview(0, 0, 5, 1, 1, 1), std::out_of_range);
    EXPECT_THROW((void)t.subview(0, 0, 0, 1, 1, 5), std::out_of_range);

    for (std::size_t i = 0; i < mbuf.size(); ++i) {
        EXPECT_DOUBLE_EQ(mbuf[i], m_snapshot[i]);
    }
    for (std::size_t i = 0; i < tbuf.size(); ++i) {
        EXPECT_DOUBLE_EQ(tbuf[i], t_snapshot[i]);
    }
#elif defined(KEISAN_NO_CHECKS)
    MatrixView<double> unchecked_m(nullptr, 3, 4);
    const auto unchecked_m_sub = unchecked_m.subview(5, 5, 1, 1);
    EXPECT_EQ(unchecked_m_sub.rows(), 1u);
    EXPECT_EQ(unchecked_m_sub.cols(), 1u);
    EXPECT_EQ(unchecked_m_sub.data(), nullptr);

    TensorView3D<double> unchecked_t(nullptr, 2, 3, 4);
    const auto unchecked_t_sub = unchecked_t.subview(5, 5, 5, 1, 1, 1);
    EXPECT_EQ(unchecked_t_sub.nx(), 1u);
    EXPECT_EQ(unchecked_t_sub.ny(), 1u);
    EXPECT_EQ(unchecked_t_sub.nz(), 1u);
    EXPECT_EQ(unchecked_t_sub.data(), nullptr);
#endif
}

TEST(ViewsKmemContractExt, MatrixTensorContract) {
    KEISAN_CONTRACT("views.matrix.tensor.contract");

    const std::array<double, 6> m_data{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    MatrixView<const double> m2x3(m_data.data(), 2, 3);
    const std::array<double, 3> x3{1.0, 1.0, 1.0};
    std::array<double, 2> y2{};
    keisan::matvec(m2x3, std::span<const double>(x3), std::span<double>(y2));
    EXPECT_DOUBLE_EQ(y2[0], 6.0);
    EXPECT_DOUBLE_EQ(y2[1], 15.0);

    MatrixView<const double, 2, 3> m_static(m_data.data());
    std::array<double, 3> x_static{1.0, 2.0, 3.0};
    std::array<double, 2> y_static{};
    keisan::matvec(
        m_static,
        std::span<const double, 3>(x_static),
        std::span<double, 2>(y_static)
    );
    EXPECT_DOUBLE_EQ(y_static[0], 14.0);
    EXPECT_DOUBLE_EQ(y_static[1], 32.0);

    std::array<double, 8> strided_data{1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0};
    MatrixView<const double> m_strided(strided_data.data(), 2, 3, 4);
    std::array<double, 2> y_strided{};
    keisan::matvec(
        m_strided,
        std::span<const double>(x3),
        std::span<double>(y_strided)
    );
    EXPECT_DOUBLE_EQ(y_strided[0], 6.0);
    EXPECT_DOUBLE_EQ(y_strided[1], 15.0);

    std::array<double, 4> alias_buf{1.0, 1.0, 0.0, 0.0};
    std::array<double, 4> alias_m{1.0, 2.0, 3.0, 4.0};
    MatrixView<const double> alias_view(alias_m.data(), 2, 2);
    keisan::WorkspaceArena arena(2048);
    keisan::matvec(
        alias_view,
        std::span<double>(alias_buf.data(), 2),
        std::span<double>(alias_buf.data(), 2),
        arena
    );
    EXPECT_DOUBLE_EQ(alias_buf[0], 3.0);
    EXPECT_DOUBLE_EQ(alias_buf[1], 7.0);

    const std::array<double, 6> mt_data{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    MatrixView<const double> mt3x2(mt_data.data(), 3, 2);
    const std::array<double, 3> xt3{1.0, 2.0, 3.0};
    std::array<double, 2> yt2{};
    keisan::matvec_transposed(
        mt3x2,
        std::span<const double>(xt3),
        std::span<double>(yt2)
    );
    EXPECT_DOUBLE_EQ(yt2[0], 22.0);
    EXPECT_DOUBLE_EQ(yt2[1], 28.0);

    const std::array<double, 6> op_data{1.0, 2.0, 0.0, 1.0, -1.0, 2.0};
    MatrixView<const double> op(op_data.data(), 2, 3);

    std::array<double, 12> x_in{};
    for (std::size_t i = 0; i < x_in.size(); ++i) {
        x_in[i] = static_cast<double>(i + 1);
    }
    std::array<double, 8> x_out{};
    TensorView3D<const double> tx(x_in.data(), 3, 2, 2);
    TensorView3D<double> tx_out(x_out.data(), 2, 2, 2);
    keisan::contract_axis<keisan::Axis::X>(op, tx, tx_out);
    for (std::size_t z = 0; z < 2; ++z) {
        for (std::size_t y = 0; y < 2; ++y) {
            for (std::size_t r = 0; r < 2; ++r) {
                double acc = 0.0;
                for (std::size_t c = 0; c < 3; ++c) {
                    acc += op_data[r * 3 + c] * x_in[c + y * 3 + z * 6];
                }
                EXPECT_DOUBLE_EQ(tx_out(r, y, z), acc);
            }
        }
    }

    std::array<double, 12> y_in{};
    for (std::size_t i = 0; i < y_in.size(); ++i) {
        y_in[i] = static_cast<double>(i + 1);
    }
    std::array<double, 8> y_out{};
    TensorView3D<const double> ty(y_in.data(), 2, 3, 2);
    TensorView3D<double> ty_out(y_out.data(), 2, 2, 2);
    keisan::contract_axis<keisan::Axis::Y>(op, ty, ty_out);
    for (std::size_t z = 0; z < 2; ++z) {
        for (std::size_t r = 0; r < 2; ++r) {
            for (std::size_t x = 0; x < 2; ++x) {
                double acc = 0.0;
                for (std::size_t c = 0; c < 3; ++c) {
                    acc += op_data[r * 3 + c] * y_in[x + c * 2 + z * 6];
                }
                EXPECT_DOUBLE_EQ(ty_out(x, r, z), acc);
            }
        }
    }

    std::array<double, 12> z_in{};
    for (std::size_t i = 0; i < z_in.size(); ++i) {
        z_in[i] = static_cast<double>(i + 1);
    }
    std::array<double, 8> z_out{};
    TensorView3D<const double> tz(z_in.data(), 2, 2, 3);
    TensorView3D<double, 2, 2, 2> tz_out(z_out.data());
    keisan::contract_axis<keisan::Axis::Z>(op, tz, tz_out);
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t y = 0; y < 2; ++y) {
            for (std::size_t x = 0; x < 2; ++x) {
                double acc = 0.0;
                for (std::size_t c = 0; c < 3; ++c) {
                    acc += op_data[r * 3 + c] * z_in[x + y * 2 + c * 4];
                }
                EXPECT_DOUBLE_EQ(tz_out(x, y, r), acc);
            }
        }
    }

    constexpr std::size_t batch = 2;
    std::array<double, batch * 12> batch_in{};
    for (std::size_t i = 0; i < batch_in.size(); ++i) {
        batch_in[i] = static_cast<double>(i + 1);
    }
    std::array<double, batch * 8> batch_out{};
    std::array<TensorView3D<const double>, batch> in_views{
        TensorView3D<const double>(batch_in.data(), 3, 2, 2),
        TensorView3D<const double>(batch_in.data() + 12, 3, 2, 2)
    };
    std::array<TensorView3D<double>, batch> out_views{
        TensorView3D<double>(batch_out.data(), 2, 2, 2),
        TensorView3D<double>(batch_out.data() + 8, 2, 2, 2)
    };
    keisan::contract_axis_batched<keisan::Axis::X>(
        op,
        std::span<const TensorView3D<const double>>(in_views),
        std::span<TensorView3D<double>>(out_views)
    );
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t z = 0; z < 2; ++z) {
            for (std::size_t y = 0; y < 2; ++y) {
                for (std::size_t r = 0; r < 2; ++r) {
                    double acc = 0.0;
                    for (std::size_t c = 0; c < 3; ++c) {
                        acc += op_data[r * 3 + c] *
                            batch_in[b * 12 + c + y * 3 + z * 6];
                    }
                    EXPECT_DOUBLE_EQ(batch_out[b * 8 + r + y * 2 + z * 4], acc);
                }
            }
        }
    }
}

TEST(ViewsKmemContractExt, AlignedAllocatorAlignmentContract) {
    KEISAN_CONTRACT("kmem.aligned_allocator.alignment");

    static_assert(keisan::aligned_allocator<double, 64>::alignment == 64);
    static_assert(std::is_same_v<keisan::aligned_allocator<double, 64>::value_type, double>);
    static_assert(
        std::is_same_v<
            typename keisan::aligned_allocator<double, 64>::template rebind<int>::other,
            keisan::aligned_allocator<int, 64>
        >
    );
    static_assert(keisan::aligned_vector<double>::allocator_type::alignment == 64);

    keisan::aligned_allocator<double, 64> alloc;
    EXPECT_EQ(alloc.allocate(0), nullptr);
    double* ptr = alloc.allocate(4);
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(ptr) % 64u, 0u);
    for (std::size_t i = 0; i < 4; ++i) {
        ptr[i] = static_cast<double>(i + 1);
    }
    EXPECT_DOUBLE_EQ(ptr[3], 4.0);
    alloc.deallocate(ptr, 4);
    alloc.deallocate(nullptr, 0);

    keisan::aligned_allocator<char, 128> wide_alloc;
    char* wide_ptr = wide_alloc.allocate(8);
    ASSERT_NE(wide_ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(wide_ptr) % 128u, 0u);
    wide_alloc.deallocate(wide_ptr, 8);

    struct alignas(32) OverAligned {
        double value;
        unsigned char pad[24];
    };
    static_assert(alignof(OverAligned) == 32);
    keisan::aligned_allocator<OverAligned, 64> over_alloc;
    OverAligned* over_ptr = over_alloc.allocate(2);
    ASSERT_NE(over_ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(over_ptr) % 64u, 0u);
    over_alloc.deallocate(over_ptr, 2);

    keisan::aligned_allocator<double, 64> a64;
    keisan::aligned_allocator<float, 64> other_type_same_align;
    keisan::aligned_allocator<double, 128> other_align;
    EXPECT_TRUE(a64 == other_type_same_align);
    EXPECT_FALSE(a64 != other_type_same_align);
    EXPECT_FALSE(a64 == other_align);
    EXPECT_TRUE(a64 != other_align);

    keisan::aligned_vector<double> vec(16, 2.5);
    ASSERT_EQ(vec.size(), 16u);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(vec.data()) % 64u, 0u);
    EXPECT_DOUBLE_EQ(vec[7], 2.5);
    vec.push_back(3.5);
    EXPECT_EQ(vec.size(), 17u);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(vec.data()) % 64u, 0u);
    EXPECT_DOUBLE_EQ(vec.back(), 3.5);
}

TEST(ViewsKmemContractExt, AlignedAllocatorOverflowContract) {
    KEISAN_CONTRACT("kmem.aligned_allocator.overflow");

    keisan::aligned_allocator<double, 64> alloc;
    const std::size_t overflow_count = kMaxSize / sizeof(double) + 1;
    EXPECT_GT(overflow_count, kMaxSize / sizeof(double));
    EXPECT_EQ(alloc.allocate(0), nullptr);
    alloc.deallocate(nullptr, 0);

    double* normal_ptr = alloc.allocate(2);
    ASSERT_NE(normal_ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(normal_ptr) % 64u, 0u);
    normal_ptr[0] = 1.0;
    normal_ptr[1] = 2.0;
    EXPECT_DOUBLE_EQ(normal_ptr[1], 2.0);
    alloc.deallocate(normal_ptr, 2);

#if !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((void)alloc.allocate(overflow_count), std::bad_array_new_length);

    keisan::aligned_allocator<int, 64> int_alloc;
    const std::size_t int_overflow_count = kMaxSize / sizeof(int) + 1;
    EXPECT_THROW((void)int_alloc.allocate(int_overflow_count), std::bad_array_new_length);
#else
    // Under KEISAN_NO_EXCEPTIONS the overflow path aborts; only safe paths run here.
    EXPECT_TRUE(overflow_count > kMaxSize / sizeof(double));
#endif
}

TEST(ViewsKmemContractExt, ArenaAlignmentContract) {
    KEISAN_CONTRACT("kmem.arena.alignment");

    keisan::WorkspaceArena arena(1024);
    EXPECT_EQ(arena.capacity(), 1024u);
    EXPECT_EQ(arena.allocated_bytes(), 0u);

    const auto doubles = arena.allocate<double>(3);
    ASSERT_EQ(doubles.size(), 3u);
    ASSERT_NE(doubles.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(doubles.data()) % 64u, 0u);
    EXPECT_EQ(arena.allocated_bytes(), 24u);
    doubles[0] = 1.0;
    doubles[1] = 2.0;
    doubles[2] = 3.0;
    EXPECT_DOUBLE_EQ(doubles[2], 3.0);

    const auto bytes = arena.allocate<char>(1);
    ASSERT_EQ(bytes.size(), 1u);
    ASSERT_NE(bytes.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(bytes.data()) % 64u, 0u);
    EXPECT_EQ(arena.allocated_bytes(), 65u);
    EXPECT_GT(reinterpret_cast<std::uintptr_t>(bytes.data()),
              reinterpret_cast<std::uintptr_t>(doubles.data()));

    const std::size_t before_zero = arena.allocated_bytes();
    const auto zero = arena.allocate<double>(0);
    EXPECT_TRUE(zero.empty());
    EXPECT_EQ(zero.data(), nullptr);
    EXPECT_EQ(arena.allocated_bytes(), before_zero);

    const auto wide = arena.allocate<std::uint8_t>(64);
    ASSERT_EQ(wide.size(), 64u);
    ASSERT_NE(wide.data(), nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(wide.data()) % 64u, 0u);
    EXPECT_EQ(arena.allocated_bytes(), 192u);

    keisan::WorkspaceArena exact(64);
    EXPECT_EQ(exact.capacity(), 64u);
    const auto full = exact.allocate<double>(8);
    ASSERT_EQ(full.size(), 8u);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(full.data()) % 64u, 0u);
    EXPECT_EQ(exact.allocated_bytes(), 64u);
#if !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((void)exact.allocate<double>(1), std::length_error);
#endif

    keisan::WorkspaceArena zero_capacity(0);
    EXPECT_EQ(zero_capacity.capacity(), 0u);
    EXPECT_EQ(zero_capacity.allocated_bytes(), 0u);
    const auto empty_from_zero = zero_capacity.allocate<double>(0);
    EXPECT_TRUE(empty_from_zero.empty());
    EXPECT_EQ(zero_capacity.allocated_bytes(), 0u);
}

TEST(ViewsKmemContractExt, ArenaCheckpointScopeContract) {
    KEISAN_CONTRACT("kmem.arena.checkpoint_scope");

    static_assert(!std::is_copy_constructible_v<keisan::WorkspaceArena>);
    static_assert(!std::is_copy_assignable_v<keisan::WorkspaceArena>);
    static_assert(std::is_move_constructible_v<keisan::WorkspaceArena>);
    static_assert(std::is_move_assignable_v<keisan::WorkspaceArena>);
    static_assert(!std::is_copy_constructible_v<keisan::WorkspaceArena::Scope>);
    static_assert(!std::is_copy_assignable_v<keisan::WorkspaceArena::Scope>);

    keisan::WorkspaceArena arena(2048);
    const auto first = arena.allocate<double>(4);
    ASSERT_EQ(first.size(), 4u);
    first[0] = 11.0;
    const std::size_t base_offset = arena.allocated_bytes();
    EXPECT_EQ(base_offset, 32u);

    {
        const auto outer = arena.scope();
        (void)outer;
        const auto scoped = arena.allocate<double>(2);
        ASSERT_EQ(scoped.size(), 2u);
        scoped[0] = 22.0;
        const std::size_t outer_offset = arena.allocated_bytes();
        EXPECT_GT(outer_offset, base_offset);
        {
            const auto inner = arena.scope();
            (void)inner;
            const auto inner_span = arena.allocate<char>(1);
            ASSERT_EQ(inner_span.size(), 1u);
            EXPECT_GT(arena.allocated_bytes(), outer_offset);
        }
        EXPECT_EQ(arena.allocated_bytes(), outer_offset);
    }
    EXPECT_EQ(arena.allocated_bytes(), base_offset);

    {
        const auto outer = arena.scope();
        (void)outer;
        arena.reset();
        EXPECT_EQ(arena.allocated_bytes(), 0u);
    }
    EXPECT_EQ(arena.allocated_bytes(), base_offset);

    arena.reset();
    EXPECT_EQ(arena.allocated_bytes(), 0u);
    const auto reused = arena.allocate<double>(4);
    ASSERT_EQ(reused.size(), 4u);
    EXPECT_EQ(reused.data(), first.data());
    EXPECT_EQ(arena.allocated_bytes(), base_offset);

    keisan::WorkspaceArena source(256);
    const auto source_span = source.allocate<double>(3);
    ASSERT_EQ(source_span.size(), 3u);
    source_span[0] = 5.0;
    const std::size_t source_offset = source.allocated_bytes();

    keisan::WorkspaceArena moved(std::move(source));
    EXPECT_EQ(moved.capacity(), 256u);
    EXPECT_EQ(moved.allocated_bytes(), source_offset);
    EXPECT_EQ(source.capacity(), 0u);
    EXPECT_EQ(source.allocated_bytes(), 0u);

    keisan::WorkspaceArena& moved_ref = moved;
    moved = std::move(moved_ref);
    EXPECT_EQ(moved.capacity(), 256u);
    EXPECT_EQ(moved.allocated_bytes(), source_offset);

    keisan::WorkspaceArena target(128);
    const auto target_span = target.allocate<int>(2);
    ASSERT_EQ(target_span.size(), 2u);
    target = std::move(moved);
    EXPECT_EQ(target.capacity(), 256u);
    EXPECT_EQ(target.allocated_bytes(), source_offset);
    EXPECT_EQ(moved.capacity(), 0u);
    EXPECT_EQ(moved.allocated_bytes(), 0u);
}

TEST(ViewsKmemContractExt, ArenaPlanAllocateContract) {
    KEISAN_CONTRACT("kmem.arena.plan_allocate");

    using keisan::detail::plan_arena_allocate;

    const auto zero_count = plan_arena_allocate(100, 50, 0, kMaxSize);
    EXPECT_EQ(zero_count.status, ArenaAllocStatus::ok);
    EXPECT_EQ(zero_count.aligned_offset, 100u);
    EXPECT_EQ(zero_count.next_offset, 100u);

    const auto zero_count_align = plan_arena_allocate(0, 1024, 0, sizeof(double));
    EXPECT_EQ(zero_count_align.status, ArenaAllocStatus::ok);
    EXPECT_EQ(zero_count_align.aligned_offset, 0u);
    EXPECT_EQ(zero_count_align.next_offset, 0u);

    const auto overflow_plan =
        plan_arena_allocate(0, 1024, kMaxSize / sizeof(double) + 1, sizeof(double));
    EXPECT_EQ(overflow_plan.status, ArenaAllocStatus::overflow);
    EXPECT_EQ(overflow_plan.aligned_offset, 0u);
    EXPECT_EQ(overflow_plan.next_offset, 0u);

    const auto overflow_precedence =
        plan_arena_allocate(100, 50, kMaxSize / sizeof(double) + 1, sizeof(double));
    EXPECT_EQ(overflow_precedence.status, ArenaAllocStatus::overflow);

    const auto zero_elem_size = plan_arena_allocate(0, 0, kMaxSize, 0);
    EXPECT_EQ(zero_elem_size.status, ArenaAllocStatus::ok);
    EXPECT_EQ(zero_elem_size.aligned_offset, 0u);
    EXPECT_EQ(zero_elem_size.next_offset, 0u);

    const auto offset_past_capacity = plan_arena_allocate(100, 50, 1, sizeof(double));
    EXPECT_EQ(offset_past_capacity.status, ArenaAllocStatus::capacity_exceeded);
    EXPECT_EQ(offset_past_capacity.aligned_offset, 100u);
    EXPECT_EQ(offset_past_capacity.next_offset, 100u);

    const auto exact_fit = plan_arena_allocate(0, 8, 1, 8);
    EXPECT_EQ(exact_fit.status, ArenaAllocStatus::ok);
    EXPECT_EQ(exact_fit.aligned_offset, 0u);
    EXPECT_EQ(exact_fit.next_offset, 8u);

    const auto aligned_plan = plan_arena_allocate(1, 256, 1, 8, 64);
    EXPECT_EQ(aligned_plan.status, ArenaAllocStatus::ok);
    EXPECT_EQ(aligned_plan.aligned_offset, 64u);
    EXPECT_EQ(aligned_plan.next_offset, 72u);

    const auto already_aligned = plan_arena_allocate(64, 256, 1, 8, 64);
    EXPECT_EQ(already_aligned.status, ArenaAllocStatus::ok);
    EXPECT_EQ(already_aligned.aligned_offset, 64u);
    EXPECT_EQ(already_aligned.next_offset, 72u);

    const auto custom_align = plan_arena_allocate(17, 100, 2, 4, 16);
    EXPECT_EQ(custom_align.status, ArenaAllocStatus::ok);
    EXPECT_EQ(custom_align.aligned_offset, 32u);
    EXPECT_EQ(custom_align.next_offset, 40u);

    const auto no_room_after_align = plan_arena_allocate(60, 64, 1, 8, 64);
    EXPECT_EQ(no_room_after_align.status, ArenaAllocStatus::capacity_exceeded);
    EXPECT_EQ(no_room_after_align.aligned_offset, 60u);
    EXPECT_EQ(no_room_after_align.next_offset, 60u);

    const auto offset_at_capacity = plan_arena_allocate(64, 64, 1, 1, 64);
    EXPECT_EQ(offset_at_capacity.status, ArenaAllocStatus::capacity_exceeded);
    EXPECT_EQ(offset_at_capacity.aligned_offset, 64u);
    EXPECT_EQ(offset_at_capacity.next_offset, 64u);

    const auto align_wrap = plan_arena_allocate(kMaxSize - 8, kMaxSize, 1, 8, 64);
    EXPECT_EQ(align_wrap.status, ArenaAllocStatus::capacity_exceeded);
    EXPECT_EQ(align_wrap.aligned_offset, kMaxSize - 8);
    EXPECT_EQ(align_wrap.next_offset, kMaxSize - 8);
}

TEST(ViewsKmemContractExt, ArenaZeroMallocContract) {
    KEISAN_CONTRACT("kmem.arena.zero_malloc");

    keisan::WorkspaceArena arena(4096);
    const double* first_ptr = nullptr;
    const double* second_ptr = nullptr;
    std::size_t span_size = 0;
    std::size_t after_first = 0;
    std::size_t after_scope = 0;
    std::size_t after_reset = 0;
    double reused_value = 0.0;

    {
        ZeroMallocGuard guard("keisan_arena_zero_malloc");
        auto first = arena.allocate<double>(8);
        first_ptr = first.data();
        span_size = first.size();
        after_first = arena.allocated_bytes();
        first[0] = 3.25;
        {
            auto scope = arena.scope();
            auto scoped = arena.allocate<int>(4);
            scoped[0] = 9;
        }
        after_scope = arena.allocated_bytes();
        arena.reset();
        after_reset = arena.allocated_bytes();
        auto second = arena.allocate<double>(8);
        second_ptr = second.data();
        second[0] = 7.5;
        reused_value = second[0];
    }

    EXPECT_EQ(span_size, 8u);
    ASSERT_NE(first_ptr, nullptr);
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(first_ptr) % 64u, 0u);
    EXPECT_EQ(after_first, 64u);
    EXPECT_EQ(after_scope, 64u);
    EXPECT_EQ(after_reset, 0u);
    EXPECT_EQ(second_ptr, first_ptr);
    EXPECT_DOUBLE_EQ(reused_value, 7.5);
    EXPECT_EQ(arena.allocated_bytes(), 64u);
}

#if !defined(KEISAN_NO_EXCEPTIONS)
namespace {
struct ThrowingTrivial {
    int x;
    ThrowingTrivial() : x(0) { throw std::runtime_error("boom"); }
};
static_assert(std::is_trivially_destructible_v<ThrowingTrivial>);
} // namespace

TEST(ViewsKmemContractExt, ArenaAllocateRollbackOnCtorThrow) {
    KEISAN_CONTRACT("kmem.arena.checkpoint_scope");

    keisan::WorkspaceArena arena(256);
    EXPECT_EQ(arena.allocated_bytes(), 0u);
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
    // In C++26 with start_lifetime_as_array, allocate starts implicit lifetime
    // without invoking T's default constructor.
    auto span = arena.allocate<ThrowingTrivial>(1);
    EXPECT_EQ(span.size(), 1u);
    EXPECT_EQ(arena.allocated_bytes(), sizeof(ThrowingTrivial));
#else
    // Regression (kmem-kreduce BUG-3): offset_ must not commit if T's ctor throws.
    EXPECT_THROW((void)arena.allocate<ThrowingTrivial>(1), std::runtime_error);
    EXPECT_EQ(arena.allocated_bytes(), 0u);
#endif
}
#endif

namespace {
struct StridedPoint {
    double x;
    double y;
};
} // namespace

TEST(ViewsKmemContractExt, StridedSpanIteratorAndSubspanContract) {
    KEISAN_CONTRACT("views.validation.subview");

    using keisan::StridedSpan;
    static_assert(std::random_access_iterator<StridedSpan<double>::iterator>);
    static_assert(std::random_access_iterator<StridedSpan<const double>::iterator>);

    // Default-constructed StridedSpan
    StridedSpan<double> def;
    EXPECT_TRUE(def.empty());
    EXPECT_EQ(def.size(), 0u);
    EXPECT_EQ(def.stride(), 1u);
    EXPECT_EQ(def.data(), nullptr);
    EXPECT_EQ(def.begin(), def.end());
    EXPECT_EQ(def.end() - def.begin(), 0);

    // Zero-size with null pointer and zero stride is valid.
    StridedSpan<double> zero_null(nullptr, 0, 0);
    EXPECT_TRUE(zero_null.empty());
    EXPECT_EQ(zero_null.size(), 0u);
    EXPECT_EQ(zero_null.stride(), 0u);
    EXPECT_EQ(zero_null.data(), nullptr);

    // Default-constructed iterator
    StridedSpan<double>::iterator default_it;
    StridedSpan<double>::iterator default_it2;
    EXPECT_EQ(default_it, default_it2);
    EXPECT_EQ(default_it - default_it2, 0);
    EXPECT_EQ(default_it <=> default_it2, std::strong_ordering::equal);

    // Constexpr iterator operations
    static constexpr std::array<int, 6> cbuf = {10, 11, 20, 21, 30, 31};
    constexpr StridedSpan<const int> cspan(cbuf.data(), 3, 2);
    static_assert(!cspan.empty());
    static_assert(cspan.size() == 3u);
    static_assert(cspan.stride() == 2u);
    static_assert(cspan.data() == cbuf.data());
    static_assert(cspan[0] == 10 && cspan[1] == 20 && cspan[2] == 30);
    static_assert(*(cspan.begin() + 2) == 30);
    static_assert(*(2 + cspan.begin()) == 30);
    static_assert((cspan.end() - cspan.begin()) == 3);
    static_assert(cspan.subspan(1)[1] == 30);
    static_assert(cspan.subspan(1, 1).size() == 1u);

    // Full runtime iterator API over stride-2 buffer
    std::array<double, 10> buf = {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0};
    StridedSpan<double> ss(buf.data(), 5, 2);
    EXPECT_FALSE(ss.empty());
    EXPECT_EQ(ss.size(), 5u);
    EXPECT_EQ(ss.stride(), 2u);
    EXPECT_EQ(ss.data(), buf.data());

    auto it = ss.begin();
    EXPECT_DOUBLE_EQ(*it, 0.0);
    EXPECT_DOUBLE_EQ(it[0], 0.0);
    EXPECT_DOUBLE_EQ(it[1], 2.0);
    EXPECT_DOUBLE_EQ(it[4], 8.0);

    // Pre- and post-increment
    auto prev = it++;
    EXPECT_DOUBLE_EQ(*prev, 0.0);
    EXPECT_DOUBLE_EQ(*it, 2.0);
    auto& inc_ref = ++it;
    EXPECT_EQ(&inc_ref, &it);
    EXPECT_DOUBLE_EQ(*it, 4.0);

    // Pre- and post-decrement
    auto prev_dec = it--;
    EXPECT_DOUBLE_EQ(*prev_dec, 4.0);
    EXPECT_DOUBLE_EQ(*it, 2.0);
    auto& dec_ref = --it;
    EXPECT_EQ(&dec_ref, &it);
    EXPECT_DOUBLE_EQ(*it, 0.0);

    // Compound +=, -=
    it += 3;
    EXPECT_DOUBLE_EQ(*it, 6.0);
    it -= 2;
    EXPECT_DOUBLE_EQ(*it, 2.0);

    // Binary +, - (both sides for +), and iterator - iterator
    auto it_plus_r = it + 2;
    auto it_plus_l = 2 + it;
    EXPECT_EQ(it_plus_r, it_plus_l);
    EXPECT_DOUBLE_EQ(*it_plus_r, 6.0);
    auto it_minus = it_plus_r - 3;
    EXPECT_EQ(it_minus, ss.begin());
    EXPECT_DOUBLE_EQ(*it_minus, 0.0);
    EXPECT_EQ(it_plus_r - it, 2);
    EXPECT_EQ(it - it_plus_r, -2);
    EXPECT_EQ(it - it, 0);
    EXPECT_EQ(ss.end() - ss.begin(), 5);

    // Comparisons (==, <=>)
    EXPECT_TRUE(ss.begin() < it);
    EXPECT_TRUE(it > ss.begin());
    EXPECT_TRUE(ss.begin() <= it);
    EXPECT_TRUE(it >= ss.begin());
    EXPECT_FALSE(ss.begin() == it);
    EXPECT_TRUE(ss.begin() != it);
    EXPECT_EQ(ss.begin() <=> it, std::strong_ordering::less);
    EXPECT_EQ(it <=> ss.begin(), std::strong_ordering::greater);
    EXPECT_EQ(it <=> it, std::strong_ordering::equal);

    // Zero-stride iterator subtraction returns 0 even when pointers differ.
    StridedSpan<double>::iterator z0(buf.data(), 0);
    StridedSpan<double>::iterator z1(buf.data() + 4, 0);
    EXPECT_EQ(z1 - z0, 0);
    EXPECT_EQ(z0 - z1, 0);
    EXPECT_DOUBLE_EQ(z0[5], 0.0);

    // operator->()
    std::array<StridedPoint, 4> pts = {{{1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}, {7.0, 8.0}}};
    StridedSpan<StridedPoint> pt_span(pts.data(), 2, 2);
    auto pit = pt_span.begin();
    EXPECT_DOUBLE_EQ(pit->x, 1.0);
    EXPECT_DOUBLE_EQ(pit->y, 2.0);
    pit->y = 20.0;
    EXPECT_DOUBLE_EQ(pts[0].y, 20.0);
    ++pit;
    EXPECT_DOUBLE_EQ(pit->x, 5.0);
    EXPECT_DOUBLE_EQ(pit->y, 6.0);

    // subspan default & explicit counts, including empty tail
    const auto sub_default = ss.subspan(2);
    EXPECT_EQ(sub_default.size(), 3u);
    EXPECT_EQ(sub_default.stride(), 2u);
    EXPECT_EQ(sub_default.data(), buf.data() + 4);
    EXPECT_DOUBLE_EQ(sub_default[0], 4.0);
    EXPECT_DOUBLE_EQ(sub_default[2], 8.0);

    const auto sub_explicit = ss.subspan(1, 2);
    EXPECT_EQ(sub_explicit.size(), 2u);
    EXPECT_EQ(sub_explicit.stride(), 2u);
    EXPECT_EQ(sub_explicit.data(), buf.data() + 2);
    EXPECT_DOUBLE_EQ(sub_explicit[0], 2.0);
    EXPECT_DOUBLE_EQ(sub_explicit[1], 4.0);

    const auto sub_empty = ss.subspan(5, 0);
    EXPECT_TRUE(sub_empty.empty());
    EXPECT_EQ(sub_empty.size(), 0u);
    EXPECT_EQ(sub_empty.stride(), 2u);

    const auto sub_empty_default = ss.subspan(5);
    EXPECT_TRUE(sub_empty_default.empty());
    EXPECT_EQ(sub_empty_default.size(), 0u);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((void)StridedSpan<double>(nullptr, 2, 1), std::invalid_argument);
    EXPECT_THROW((void)StridedSpan<double>(buf.data(), 2, 0), std::invalid_argument);
    EXPECT_THROW((void)StridedSpan<double>(buf.data(), kMaxSize / 2 + 1, 2), std::length_error);
    EXPECT_THROW((void)ss.subspan(6), std::out_of_range);
    EXPECT_THROW((void)ss.subspan(6, 0), std::out_of_range);
    EXPECT_THROW((void)ss.subspan(2, 4), std::out_of_range);
    EXPECT_THROW((void)ss.subspan(5, 1), std::out_of_range);
#endif

    // plan_arena_allocate edge branches (elem_size == 0, overflow, offset > capacity, align wrap, capacity_exceeded)
    {
        using keisan::detail::ArenaAllocStatus;
        using keisan::detail::plan_arena_allocate;
        // Prevent constant-folding so the runtime function body executes under -O0 coverage.
        const volatile std::size_t vzero = 0;
        const auto run_plan = [&](std::size_t off, std::size_t cap, std::size_t cnt,
                                  std::size_t esz, std::size_t align = 64) {
            return plan_arena_allocate(off + vzero, cap, cnt, esz, align);
        };

        const auto zero_cnt = run_plan(16, 64, 0, 8);
        EXPECT_EQ(zero_cnt.status, ArenaAllocStatus::ok);
        EXPECT_EQ(zero_cnt.aligned_offset, 16u);
        EXPECT_EQ(zero_cnt.next_offset, 16u);

        const auto zero_elem = run_plan(1, 128, 4, 0);
        EXPECT_EQ(zero_elem.status, ArenaAllocStatus::ok);
        EXPECT_EQ(zero_elem.aligned_offset, 64u);
        EXPECT_EQ(zero_elem.next_offset, 64u);

        const auto ovf = run_plan(0, 128, kMaxSize / 4 + 1, 8);
        EXPECT_EQ(ovf.status, ArenaAllocStatus::overflow);

        const auto off_gt_cap = run_plan(129, 128, 1, 8);
        EXPECT_EQ(off_gt_cap.status, ArenaAllocStatus::capacity_exceeded);

        const auto align_wrap = run_plan(kMaxSize - 1, kMaxSize, 1, 8, 64);
        EXPECT_EQ(align_wrap.status, ArenaAllocStatus::capacity_exceeded);

        const auto aligned_gt_cap = run_plan(1, 32, 1, 8, 64);
        EXPECT_EQ(aligned_gt_cap.status, ArenaAllocStatus::capacity_exceeded);

        const auto bytes_gt_rem = run_plan(0, 64, 9, 8, 64);
        EXPECT_EQ(bytes_gt_rem.status, ArenaAllocStatus::capacity_exceeded);

        const auto ok_plan = run_plan(1, 128, 4, 8, 64);
        EXPECT_EQ(ok_plan.status, ArenaAllocStatus::ok);
        EXPECT_EQ(ok_plan.aligned_offset, 64u);
        EXPECT_EQ(ok_plan.next_offset, 96u);
    }

    // WorkspaceArena move-assignment onto a moved-from (null buffer) arena
    {
        keisan::WorkspaceArena a(128);
        keisan::WorkspaceArena b(128);
        keisan::WorkspaceArena sink(std::move(a)); // a.buffer_ is now nullptr
        a = std::move(b);
        EXPECT_EQ(a.allocated_bytes(), 0u);
        EXPECT_EQ(sink.allocated_bytes(), 0u);
    }
}

TEST(ViewsKmemContractExt, MatrixAndTensor3DViewOpsEdgeBranches) {
    KEISAN_CONTRACT("views.validation.subview");

    // MatrixView static & dynamic edge paths
    {
        std::array<double, 16> buf{};
        for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<double>(i + 1);

        MatrixView<double, 2, 3> sm(buf.data());
        EXPECT_FALSE(sm.empty());
        EXPECT_TRUE(sm.is_contiguous());
        EXPECT_EQ(sm.size(), 6u);
        EXPECT_EQ(sm.span().size(), 6u);
        EXPECT_DOUBLE_EQ(sm.row(1)[2], 6.0);
        EXPECT_DOUBLE_EQ(sm.col(2)[1], 6.0);
        EXPECT_EQ(sm.view_as_nd()(1, 2), 6.0);
        EXPECT_TRUE(sm.subview(1, 1, 0, 2).empty());
        EXPECT_EQ(sm.subview(0, 1, 2, 2).row_stride(), 3u);

        MatrixView<double> def;
        EXPECT_TRUE(def.empty());
        EXPECT_EQ(def.size(), 0u);
        EXPECT_TRUE(def.is_contiguous());

        MatrixView<double> padded(buf.data(), 2, 3, 5);
        EXPECT_FALSE(padded.is_contiguous());
        EXPECT_DOUBLE_EQ(padded(1, 2), 8.0);
    }

    // TensorView3D static & dynamic edge paths
    {
        std::array<double, 32> buf{};
        for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<double>(i + 1);

        TensorView3D<double, 2, 2, 2> st(buf.data());
        EXPECT_FALSE(st.empty());
        EXPECT_TRUE(st.is_contiguous());
        EXPECT_EQ(st.size(), 8u);
        EXPECT_EQ(st.span().size(), 8u);
        EXPECT_DOUBLE_EQ(st(1, 0, 1), 6.0);
        EXPECT_DOUBLE_EQ(st.slice_z(1)(1, 0), 7.0);
        EXPECT_DOUBLE_EQ(st.pencil_x(1, 1)[0], 7.0);
        EXPECT_DOUBLE_EQ(st.pencil_y(1, 1)[1], 8.0);
        EXPECT_DOUBLE_EQ(st.pencil_z(0, 1)[1], 7.0);
        EXPECT_EQ(st.view_as_nd()(1, 0, 1), 6.0);
        EXPECT_TRUE(st.subview(0, 0, 0, 0, 1, 1).empty());
        EXPECT_TRUE(st.subview(0, 0, 0, 1, 0, 1).empty());
        EXPECT_TRUE(st.subview(0, 0, 0, 1, 1, 0).empty());

        TensorView3D<double> def;
        EXPECT_TRUE(def.empty());
        EXPECT_EQ(def.size(), 0u);
        EXPECT_TRUE(def.is_contiguous());

        TensorView3D<double> pad_y(buf.data(), 2, 2, 2, 3, 6);
        EXPECT_FALSE(pad_y.is_contiguous());

        TensorView3D<double> pad_z(buf.data(), 2, 2, 2, 2, 6);
        EXPECT_FALSE(pad_z.is_contiguous());

        TensorView3D<double> single_z(buf.data(), 2, 2, 1, 2, 10);
        EXPECT_TRUE(single_z.is_contiguous());

        // Static span constructor
        std::span<double, 8> exact_sp(buf.data(), 8);
        TensorView3D<double, 2, 2, 2> st_sp(exact_sp);
        EXPECT_EQ(st_sp.size(), 8u);
        EXPECT_EQ(st_sp.span().size(), 8u);

        MatrixView<double, 2, 3> sm_sp(std::span<double, 6>(buf.data(), 6));
        EXPECT_EQ(sm_sp.size(), 6u);
    }

    // MatrixView matvec / matvec_transposed: empty, disjoint, aliasing (x==y, A==y), scratch, arena, noalias
    // Use 4x4 so x/y are 32 bytes (full AVX2 lane width), avoiding GCC 15 -Werror=array-bounds=
    // on the unreachable SIMD path of dynamic-extent matvec.
    {
        std::array<double, 16> a_data = {
            1.0,  2.0,  3.0,  4.0,
            5.0,  6.0,  7.0,  8.0,
            9.0,  10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0
        };
        std::array<double, 4> x = {1.0, 0.0, -1.0, 0.0};
        std::array<double, 4> y{};
        std::array<double, 4> scratch{};
        keisan::WorkspaceArena arena(256);

        MatrixView<const double> dyn_a(a_data.data(), 4, 4);
        MatrixView<const double, 4, 4> stat_a(a_data.data());
        MatrixView<const double> empty_a(nullptr, 0, 4);

        // Empty matrix
        std::array<double, 0> empty_y{};
        keisan::matvec(empty_a, std::span<const double>(x), std::span<double>(empty_y));
        keisan::matvec_transposed(MatrixView<const double>(nullptr, 4, 0),
                                  std::span<const double>(x), std::span<double>(empty_y));

        // Disjoint dynamic & static
        keisan::matvec(dyn_a, std::span<const double>(x), std::span<double>(y));
        EXPECT_DOUBLE_EQ(y[0], -2.0);
        EXPECT_DOUBLE_EQ(y[1], -2.0);
        EXPECT_DOUBLE_EQ(y[2], -2.0);
        EXPECT_DOUBLE_EQ(y[3], -2.0);

        keisan::matvec(stat_a, std::span<const double>(x), keisan::noalias(y));
        EXPECT_DOUBLE_EQ(y[0], -2.0);
        keisan::matvec(dyn_a, std::span<const double>(x), keisan::noalias(y));
        EXPECT_DOUBLE_EQ(y[3], -2.0);

        // Aliasing x == y (default scratch, explicit scratch, arena)
        std::array<double, 4> xy = x;
        keisan::matvec(dyn_a, std::span<const double>(xy), std::span<double>(xy));
        EXPECT_DOUBLE_EQ(xy[0], -2.0);
        EXPECT_DOUBLE_EQ(xy[1], -2.0);
        EXPECT_DOUBLE_EQ(xy[2], -2.0);
        EXPECT_DOUBLE_EQ(xy[3], -2.0);

        xy = x;
        keisan::matvec(dyn_a, std::span<const double>(xy), std::span<double>(xy), std::span<double>(scratch));
        EXPECT_DOUBLE_EQ(xy[0], -2.0);

        xy = x;
        keisan::matvec(dyn_a, std::span<const double>(xy), std::span<double>(xy), arena);
        EXPECT_DOUBLE_EQ(xy[0], -2.0);
        arena.reset();

        // Aliasing A overlaps y
        std::array<double, 16> ay = a_data;
        MatrixView<double> ay_mat(ay.data(), 4, 4);
        keisan::matvec(ay_mat, std::span<const double>(x), std::span<double>(ay.data(), 4));
        EXPECT_DOUBLE_EQ(ay[0], -2.0);

        // matvec_transposed: disjoint, noalias, aliasing x == y, explicit scratch, arena, A overlaps y
        keisan::matvec_transposed(dyn_a, std::span<const double>(x), std::span<double>(y));
        EXPECT_DOUBLE_EQ(y[0], -8.0);
        EXPECT_DOUBLE_EQ(y[1], -8.0);
        EXPECT_DOUBLE_EQ(y[2], -8.0);
        EXPECT_DOUBLE_EQ(y[3], -8.0);

        keisan::matvec_transposed(stat_a, std::span<const double>(x), keisan::noalias(y));
        EXPECT_DOUBLE_EQ(y[0], -8.0);
        keisan::matvec_transposed(dyn_a, std::span<const double>(x), keisan::noalias(y));
        EXPECT_DOUBLE_EQ(y[3], -8.0);

        xy = x;
        keisan::matvec_transposed(dyn_a, std::span<const double>(xy), std::span<double>(xy));
        EXPECT_DOUBLE_EQ(xy[0], -8.0);

        xy = x;
        keisan::matvec_transposed(dyn_a, std::span<const double>(xy), std::span<double>(xy), std::span<double>(scratch));
        EXPECT_DOUBLE_EQ(xy[0], -8.0);

        xy = x;
        keisan::matvec_transposed(dyn_a, std::span<const double>(xy), std::span<double>(xy), arena);
        EXPECT_DOUBLE_EQ(xy[0], -8.0);

        ay = a_data;
        MatrixView<double> ay_tmat(ay.data(), 4, 4);
        keisan::matvec_transposed(ay_tmat, std::span<const double>(x), std::span<double>(ay.data(), 4));
        EXPECT_DOUBLE_EQ(ay[0], -8.0);
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::array<double, 16> buf{};
        EXPECT_THROW(((void)MatrixView<double, 2, 3>(std::span<double>(buf.data(), 5))), std::invalid_argument);
        EXPECT_THROW(((void)MatrixView<double, 2, 3>(buf.data(), 2, 4)), std::invalid_argument);
        EXPECT_THROW((void)MatrixView<double>(buf.data(), 2, 3, 5).span(), std::logic_error);
        EXPECT_THROW((void)MatrixView<double>(buf.data(), 2, 3).subview(1, 0, 2, 2), std::out_of_range);

        EXPECT_THROW(((void)TensorView3D<double, 2, 2, 2>(std::span<double>(buf.data(), 7))), std::invalid_argument);
        EXPECT_THROW(((void)TensorView3D<double, 2, 2, 2>(buf.data(), 2, 2, 3)), std::invalid_argument);
        EXPECT_THROW((void)TensorView3D<double>(buf.data(), 2, 2, 2, 3, 6).span(), std::logic_error);
        EXPECT_THROW((void)TensorView3D<double>(buf.data(), 2, 2, 2).subview(1, 0, 0, 2, 1, 1), std::out_of_range);
        EXPECT_THROW((void)TensorView3D<double>(nullptr, 2, 2, 2, 2, 4), std::invalid_argument);
        EXPECT_THROW((void)TensorView3D<double>(buf.data(), kMaxSize / 2 + 1, 2, 1, 0, 0), std::length_error);
        EXPECT_THROW((void)TensorView3D<double>(buf.data(), 2, 2, 2, 1, 4), std::invalid_argument);

        std::array<double, 9> a_data{};
        std::array<double, 2> short_v{};
        std::array<double, 3> v3{};
        MatrixView<const double> dyn_a(a_data.data(), 3, 3);
        EXPECT_THROW(keisan::matvec(dyn_a, std::span<const double>(short_v), std::span<double>(v3)), std::invalid_argument);
        EXPECT_THROW(keisan::matvec(dyn_a, std::span<const double>(v3), std::span<double>(short_v)), std::invalid_argument);
        EXPECT_THROW(keisan::matvec_transposed(dyn_a, std::span<const double>(short_v), std::span<double>(v3)), std::invalid_argument);
        EXPECT_THROW(keisan::matvec_transposed(dyn_a, std::span<const double>(v3), std::span<double>(short_v)), std::invalid_argument);
    }
#endif
}

TEST(ViewsKmemContractExt, ViewsBranchCoverageExt) {
    KEISAN_CONTRACT("views.validation.subview");

    // 1. views/view_ops.hpp: static-extent spans with dynamic & static MatrixView
    {
        std::array<double, 16> a_data = {
            1.0,  2.0,  3.0,  4.0,
            5.0,  6.0,  7.0,  8.0,
            9.0,  10.0, 11.0, 12.0,
            13.0, 14.0, 15.0, 16.0
        };
        std::array<double, 4> x = {1.0, 0.0, -1.0, 0.0};
        std::array<double, 4> y{};
        std::span<const double, 4> sx(x);
        std::span<double, 4> sy(y);
        MatrixView<const double> dyn_a(a_data.data(), 4, 4);
        MatrixView<const double, 4, 4> stat_a(a_data.data());

        keisan::matvec(dyn_a, sx, sy);
        EXPECT_DOUBLE_EQ(y[0], -2.0);
        keisan::matvec(stat_a, sx, sy);
        EXPECT_DOUBLE_EQ(y[1], -2.0);
        keisan::matvec_transposed(dyn_a, sx, sy);
        EXPECT_DOUBLE_EQ(y[0], -8.0);
        keisan::matvec_transposed(stat_a, sx, sy);
        EXPECT_DOUBLE_EQ(y[1], -8.0);
    }

    // 2. views/diagonal_view.hpp: empty & strided DiagonalView matvec + noalias + byte-span helpers
    {
        std::array<double, 8> d_buf = {2.0, 99.0, 3.0, 99.0, 4.0, 99.0, 5.0, 99.0};
        std::array<double, 4> x = {1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> y{};
        keisan::DiagonalView<const double> strided_d(d_buf.data(), 4, 2);
        keisan::matvec(strided_d, std::span<const double>(x), keisan::noalias(y));
        EXPECT_DOUBLE_EQ(y[0], 2.0);
        EXPECT_DOUBLE_EQ(y[1], 6.0);
        EXPECT_DOUBLE_EQ(y[2], 12.0);
        EXPECT_DOUBLE_EQ(y[3], 20.0);

        keisan::DiagonalView<const double> empty_d(nullptr, 0, 1);
        std::array<double, 0> ex{};
        std::array<double, 0> ey{};
        keisan::matvec(empty_d, std::span<const double>(ex), std::span<double>(ey));
        keisan::matvec(empty_d, std::span<const double>(ex), keisan::noalias(ey));

        std::size_t bytes = 99;
        EXPECT_TRUE(keisan::detail::diagonal_view_byte_span(empty_d, bytes));
        EXPECT_EQ(bytes, 0u);
    }

    // 3. views/triangular_view.hpp: effective_triangular_mode & classify_triangular_access
    {
        using keisan::TriangularMode;
        using keisan::TriangularOp;
        using keisan::TriangularAccess;
        using keisan::detail::TriangularCheckStatus;
        using keisan::detail::classify_triangular_access;
        using keisan::detail::effective_triangular_mode;

        EXPECT_EQ(effective_triangular_mode(TriangularMode::Lower, TriangularOp::Transpose),
                  TriangularMode::Upper);
        EXPECT_EQ(effective_triangular_mode(TriangularMode::Upper, TriangularOp::Transpose),
                  TriangularMode::Lower);
        EXPECT_EQ(effective_triangular_mode(TriangularMode::UnitLower, TriangularOp::Transpose),
                  TriangularMode::UnitUpper);
        EXPECT_EQ(effective_triangular_mode(TriangularMode::UnitUpper, TriangularOp::Transpose),
                  TriangularMode::UnitLower);
        EXPECT_EQ(effective_triangular_mode(TriangularMode::Upper, TriangularOp::None),
                  TriangularMode::Upper);

        TriangularAccess acc{};
        EXPECT_EQ(classify_triangular_access(static_cast<TriangularMode>(99), 3, 0, 0, acc),
                  TriangularCheckStatus::invalid_mode);
        EXPECT_EQ(classify_triangular_access(TriangularMode::Lower, 3, 3, 0, acc),
                  TriangularCheckStatus::out_of_bounds);
        EXPECT_EQ(classify_triangular_access(TriangularMode::Lower, 3, 0, 3, acc),
                  TriangularCheckStatus::out_of_bounds);
        EXPECT_EQ(classify_triangular_access(TriangularMode::UnitLower, 3, 1, 1, acc),
                  TriangularCheckStatus::ok);
        EXPECT_TRUE(acc.is_unit_diag);
        EXPECT_EQ(classify_triangular_access(TriangularMode::Upper, 3, 0, 2, acc),
                  TriangularCheckStatus::ok);
        EXPECT_TRUE(acc.in_triangle);
    }

    // 4. views/tensor_view_nd.hpp: DynTensorView empty slice/reverse/permute + error paths
    {
        std::array<std::size_t, 2> sh_empty = {0, 3};
        std::array<std::ptrdiff_t, 2> st_empty = {3, 1};
        std::array<std::size_t, 2> out_sh{};
        std::array<std::ptrdiff_t, 2> out_st{};
        std::array<std::size_t, 1> tiny_sh{};
        std::array<std::ptrdiff_t, 1> tiny_st{};
        std::array<std::size_t, 2> perm_swap = {1, 0};
        std::array<std::size_t, 2> perm_bad = {0, 0};

        keisan::DynTensorView<double> empty_nd(nullptr, sh_empty, st_empty);
        auto rev_empty = empty_nd.reverse(0, out_sh, out_st);
        EXPECT_EQ(rev_empty.size(), 0u);
        auto sl_empty = empty_nd.slice(0, 0, 0, out_sh, out_st);
        EXPECT_EQ(sl_empty.size(), 0u);
        auto pm_empty = empty_nd.permute(perm_swap, out_sh, out_st);
        EXPECT_EQ(pm_empty.size(), 0u);

        std::array<double, 6> nd_buf = {1, 2, 3, 4, 5, 6};
        std::array<std::size_t, 2> sh = {2, 3};
        std::array<std::ptrdiff_t, 2> st = {3, 1};
        keisan::DynTensorView<double> nd(nd_buf.data(), sh, st);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
        EXPECT_THROW((void)nd.slice(5, 0, 1, out_sh, out_st), std::invalid_argument);
        EXPECT_THROW((void)nd.slice(0, 0, 1, tiny_sh, out_st), std::invalid_argument);
        EXPECT_THROW((void)nd.slice(0, 0, 1, out_sh, tiny_st), std::invalid_argument);
        EXPECT_THROW((void)nd.slice(0, 0, 9, out_sh, out_st), std::out_of_range);
        EXPECT_THROW((void)nd.reverse(5, out_sh, out_st), std::invalid_argument);
        EXPECT_THROW((void)nd.reverse(0, tiny_sh, out_st), std::invalid_argument);
        EXPECT_THROW((void)nd.reverse(0, out_sh, tiny_st), std::invalid_argument);
        EXPECT_THROW((void)nd.permute(perm_bad, out_sh, out_st), std::invalid_argument);
        EXPECT_THROW((void)nd.permute(perm_swap, tiny_sh, out_st), std::invalid_argument);
        EXPECT_THROW((void)nd.permute(perm_swap, out_sh, tiny_st), std::invalid_argument);
#endif
        (void)tiny_sh;
        (void)tiny_st;
        (void)perm_bad;
        (void)nd;
    }

    // 5. views/checks.hpp: runtime-called ND byte-span, alias-range, and contiguous-strides edge branches
    {
        using keisan::NDAliasRange;
        using keisan::NDByteSpan;
        using keisan::detail::compute_nd_alias_range_checked;
        using keisan::detail::compute_nd_byte_span_checked;
        using keisan::detail::compute_nd_contiguous_strides_checked;
        using keisan::detail::check_matrix_strides;

        constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        constexpr std::uintptr_t kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
        const volatile std::size_t v0 = 0;

        // check_matrix_strides overflow branches
        EXPECT_EQ(check_matrix_strides(2 + v0, 1, kMaxSize), ViewCheckStatus::overflow);
        EXPECT_EQ(check_matrix_strides(2 + v0, 2, kMaxSize - 1), ViewCheckStatus::overflow);

        // compute_nd_byte_span_checked edge paths
        NDByteSpan span{};
        const std::array<std::size_t, 2> sh_2 = {2, 2};
        const std::array<std::ptrdiff_t, 1> st_1 = {1};
        EXPECT_EQ(compute_nd_byte_span_checked(sh_2, st_1, 8 + v0, span), ViewCheckStatus::rank_mismatch);

        const std::array<std::ptrdiff_t, 2> st_ok = {2, 1};
        EXPECT_EQ(compute_nd_byte_span_checked(sh_2, st_ok, 0 + v0, span), ViewCheckStatus::ok);
        EXPECT_EQ(span.span_bytes, 0u);

        const std::array<std::size_t, 2> sh_zero = {2, 0};
        EXPECT_EQ(compute_nd_byte_span_checked(sh_zero, st_ok, 8 + v0, span), ViewCheckStatus::ok);
        EXPECT_EQ(span.span_bytes, 0u);

        const std::array<std::size_t, 1> sh_1 = {2};
        const std::array<std::ptrdiff_t, 1> st_neg_half = {-static_cast<std::ptrdiff_t>(kMaxPos / 2 + 1)};
        EXPECT_EQ(compute_nd_byte_span_checked(sh_1, st_neg_half, 4 + v0, span), ViewCheckStatus::overflow);

        const std::array<std::size_t, 2> sh_exact_min = {2, 1};
        const std::array<std::ptrdiff_t, 2> st_exact_min = {-static_cast<std::ptrdiff_t>(kMaxPos / 2 + 1), 0};
        EXPECT_EQ(compute_nd_byte_span_checked(sh_exact_min, st_exact_min, 2 + v0, span), ViewCheckStatus::ok);
        EXPECT_EQ(span.min_byte_offset, std::numeric_limits<std::ptrdiff_t>::min());

        const std::array<std::ptrdiff_t, 2> st_pos_max = {static_cast<std::ptrdiff_t>(kMaxPos), 1};
        EXPECT_EQ(compute_nd_byte_span_checked(sh_2, st_pos_max, 2 + v0, span), ViewCheckStatus::overflow);

        // compute_nd_alias_range_checked edge paths
        NDAliasRange range{};
        EXPECT_EQ(compute_nd_alias_range_checked(1000 + v0, sh_2, st_1, 8, range), ViewCheckStatus::rank_mismatch);
        EXPECT_EQ(compute_nd_alias_range_checked(1000 + v0, sh_2, st_ok, 0, range), ViewCheckStatus::ok);
        EXPECT_EQ(range.bytes, 0u);
        EXPECT_EQ(compute_nd_alias_range_checked(0 + v0, sh_2, st_ok, 8, range), ViewCheckStatus::null_pointer);
        const std::array<std::ptrdiff_t, 2> st_neg = {-4, 1};
        EXPECT_EQ(compute_nd_alias_range_checked(8 + v0, sh_2, st_neg, 4, range), ViewCheckStatus::overflow);
        EXPECT_EQ(compute_nd_alias_range_checked(kMaxAddr - 4 + v0, sh_2, st_ok, 8, range), ViewCheckStatus::overflow);

        // compute_nd_contiguous_strides_checked edge paths
        std::array<std::ptrdiff_t, 2> out_st2{};
        std::array<std::ptrdiff_t, 1> out_st1{};
        std::size_t out_sz = 0;
        EXPECT_EQ(compute_nd_contiguous_strides_checked(sh_2, out_st1, out_sz), ViewCheckStatus::rank_mismatch);
        const std::array<std::size_t, 2> sh_ovf = {2, kMaxPos};
        EXPECT_EQ(compute_nd_contiguous_strides_checked(sh_ovf, out_st2, out_sz), ViewCheckStatus::overflow);
        const std::array<std::size_t, 1> sh_1_ovf = {kMaxPos + 2};
        EXPECT_EQ(compute_nd_contiguous_strides_checked(sh_1_ovf, out_st1, out_sz), ViewCheckStatus::overflow);
        const std::array<std::size_t, 1> sh_1_ok = {kMaxPos + 1};
        EXPECT_EQ(compute_nd_contiguous_strides_checked(sh_1_ok, out_st1, out_sz), ViewCheckStatus::ok);

        // Additional checks.hpp helpers: row_major_contiguous, reshape, strides_to_mdspan, broadcast, zero_stride
        using keisan::detail::check_nd_reshape;
        using keisan::detail::check_nd_row_major_contiguous;
        using keisan::detail::check_nd_strides_to_mdspan;
        using keisan::detail::compute_nd_broadcast_strides_checked;
        using keisan::detail::compute_nd_common_broadcast_shape_checked;
        using keisan::detail::has_nd_zero_stride_on_multi_extent;

        EXPECT_EQ(check_nd_row_major_contiguous(sh_2, st_1), ViewCheckStatus::rank_mismatch);
        EXPECT_EQ(check_nd_row_major_contiguous(sh_zero, st_ok), ViewCheckStatus::ok);
        const std::array<std::size_t, 2> sh_huge_c = {kMaxSize / 2 + 1 + v0, 2};
        const std::array<std::ptrdiff_t, 2> st_huge_c = {2, 1};
        EXPECT_EQ(check_nd_row_major_contiguous(sh_huge_c, st_huge_c), ViewCheckStatus::overflow);

        std::size_t out_n = 0;
        EXPECT_EQ(check_nd_reshape(sh_2, st_1, sh_2, out_n), ViewCheckStatus::rank_mismatch);
        EXPECT_EQ(check_nd_reshape(sh_huge_c, st_huge_c, sh_2, out_n), ViewCheckStatus::overflow);
        const std::array<std::size_t, 1> sh_one_el = {1 + v0};
        const std::array<std::ptrdiff_t, 1> st_one_el = {5};
        EXPECT_EQ(check_nd_reshape(sh_one_el, st_one_el, sh_one_el, out_n), ViewCheckStatus::ok);

        std::array<std::size_t, 2> md_st2{};
        std::array<std::size_t, 1> md_st1{};
        EXPECT_EQ(check_nd_strides_to_mdspan(sh_2, st_1, md_st2), ViewCheckStatus::rank_mismatch);
        EXPECT_EQ(check_nd_strides_to_mdspan(sh_2, st_ok, md_st1), ViewCheckStatus::rank_mismatch);
        const std::array<std::ptrdiff_t, 2> st_neg_zero = {-4, -2};
        EXPECT_EQ(check_nd_strides_to_mdspan(sh_zero, st_neg_zero, md_st2), ViewCheckStatus::ok);
        EXPECT_EQ(md_st2[0], 0u);
        EXPECT_EQ(md_st2[1], 0u);

        std::array<std::size_t, 1> bc_sh1{};
        std::array<std::size_t, 2> bc_sh2{};
        std::array<std::ptrdiff_t, 2> bc_st2{};
        EXPECT_EQ(compute_nd_common_broadcast_shape_checked(sh_2, sh_1, bc_sh1, out_n), ViewCheckStatus::rank_mismatch);
        EXPECT_EQ(compute_nd_common_broadcast_shape_checked(sh_2, sh_2, bc_sh2, out_n), ViewCheckStatus::ok);

        EXPECT_EQ(compute_nd_broadcast_strides_checked(sh_2, st_1, sh_2, bc_st2, out_n), ViewCheckStatus::rank_mismatch);
        EXPECT_EQ(compute_nd_broadcast_strides_checked(sh_2, st_ok, sh_2, out_st1, out_n), ViewCheckStatus::rank_mismatch);
        const std::array<std::ptrdiff_t, 2> st_bad_bc = {static_cast<std::ptrdiff_t>(kMaxPos), 1};
        EXPECT_EQ(compute_nd_broadcast_strides_checked(sh_2, st_bad_bc, sh_2, bc_st2, out_n), ViewCheckStatus::overflow);

        EXPECT_TRUE(has_nd_zero_stride_on_multi_extent(sh_2, st_1));
        const std::array<std::ptrdiff_t, 2> st_zero_bcast = {0, 1};
        EXPECT_TRUE(has_nd_zero_stride_on_multi_extent(sh_2, st_zero_bcast));
        EXPECT_FALSE(has_nd_zero_stride_on_multi_extent(sh_2, st_ok));

        // Additional tensor3d overflow branches in checks.hpp (L207, 210, 213, 214)
        using keisan::detail::check_tensor3d_mdspan_strides;
        EXPECT_EQ(check_tensor3d_mdspan_strides(2 + v0, 2, 2, 1, kMaxSize / 2 + 1, kMaxSize / 2 + 1), ViewCheckStatus::overflow);
        EXPECT_EQ(check_tensor3d_mdspan_strides(2 + v0, 2, 2, 1, 2, kMaxSize / 2 + 1), ViewCheckStatus::overflow);
    }

    // 6. views/self_adjoint_view.hpp: empty SelfAdjointView to_dense
    {
        MatrixView<const double> empty_m(nullptr, 0, 0);
        MatrixView<double> empty_dst(nullptr, 0, 0);
        keisan::SelfAdjointView<MatrixView<const double>, keisan::UpLo::Lower> empty_sa(empty_m);
        keisan::to_dense(empty_sa, empty_dst);
    }
}
