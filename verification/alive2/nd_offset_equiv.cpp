// Alive2 LLVM-IR equivalence target for contiguous N-D linear-offset calculation
// (compute_nd_linear_offset with row-major contiguous strides) vs scalar Horner reference.
// Bounded-safety BMC in verification/seahorn/seahorn_views_nd.cpp and
// verification/seahorn/seahorn_views_nd_offset.cpp covers check_nd_rank_match,
// check_nd_shape, check_nd_data_pointer, check_nd_strides (including combined
// pos_sum/neg_sum bounds), and compute_nd_linear_offset_checked (zero, positive,
// negative, and mixed-sign strides); compute_nd_contiguous_strides_checked is
// unit-tested in tests/unit/tensor_view_nd_test.cpp.
#include <array>
#include <cstddef>
#include "keisan/views/checks.hpp"

// --- Rank 1 ---
extern "C" std::ptrdiff_t src_nd_offset_rank1(
    std::size_t i0, std::size_t d0
) noexcept {
    (void)d0;
    return static_cast<std::ptrdiff_t>(i0);
}

extern "C" std::ptrdiff_t tgt_nd_offset_rank1(
    std::size_t i0, std::size_t d0
) noexcept {
    (void)d0;
    const std::array<std::ptrdiff_t, 1> strides{1};
    return keisan::detail::compute_nd_linear_offset<1>({i0}, strides);
}

// --- Rank 2 (contiguous row-major stride-dot-product vs Horner) ---
extern "C" std::ptrdiff_t src_nd_offset_rank2(
    std::size_t i0, std::size_t i1, std::size_t d1
) noexcept {
    return static_cast<std::ptrdiff_t>(i0 * d1 + i1);
}

extern "C" std::ptrdiff_t tgt_nd_offset_rank2(
    std::size_t i0, std::size_t i1, std::size_t d1
) noexcept {
    const std::array<std::ptrdiff_t, 2> strides{static_cast<std::ptrdiff_t>(d1), 1};
    return keisan::detail::compute_nd_linear_offset<2>({i0, i1}, strides);
}

// --- Rank 3 (contiguous row-major stride-dot-product vs Horner) ---
extern "C" std::ptrdiff_t src_nd_offset_rank3(
    std::size_t i0, std::size_t i1, std::size_t i2,
    std::size_t d1, std::size_t d2
) noexcept {
    return static_cast<std::ptrdiff_t>((i0 * d1 + i1) * d2 + i2);
}

extern "C" std::ptrdiff_t tgt_nd_offset_rank3(
    std::size_t i0, std::size_t i1, std::size_t i2,
    std::size_t d1, std::size_t d2
) noexcept {
    const std::array<std::ptrdiff_t, 3> strides{
        static_cast<std::ptrdiff_t>(d1 * d2),
        static_cast<std::ptrdiff_t>(d2),
        1
    };
    return keisan::detail::compute_nd_linear_offset<3>({i0, i1, i2}, strides);
}

// --- Rank 4 (contiguous row-major stride-dot-product vs Horner) ---
extern "C" std::ptrdiff_t src_nd_offset_rank4(
    std::size_t i0, std::size_t i1, std::size_t i2, std::size_t i3,
    std::size_t d1, std::size_t d2, std::size_t d3
) noexcept {
    return static_cast<std::ptrdiff_t>(((i0 * d1 + i1) * d2 + i2) * d3 + i3);
}

extern "C" std::ptrdiff_t tgt_nd_offset_rank4(
    std::size_t i0, std::size_t i1, std::size_t i2, std::size_t i3,
    std::size_t d1, std::size_t d2, std::size_t d3
) noexcept {
    const std::array<std::ptrdiff_t, 4> strides{
        static_cast<std::ptrdiff_t>(d1 * d2 * d3),
        static_cast<std::ptrdiff_t>(d2 * d3),
        static_cast<std::ptrdiff_t>(d3),
        1
    };
    return keisan::detail::compute_nd_linear_offset<4>({i0, i1, i2, i3}, strides);
}

// --- MatrixView::view_as_nd() (row_stride, 1) offset equivalence ---
extern "C" std::ptrdiff_t src_matrix_nd_offset(
    std::size_t r, std::size_t c, std::size_t row_stride
) noexcept {
    return static_cast<std::ptrdiff_t>(r * row_stride + c);
}

extern "C" std::ptrdiff_t tgt_matrix_nd_offset(
    std::size_t r, std::size_t c, std::size_t row_stride
) noexcept {
    return keisan::detail::compute_nd_linear_offset<2>(
        {r, c}, {static_cast<std::ptrdiff_t>(row_stride), 1}
    );
}

// --- TensorView3D::view_as_nd() (1, stride_y, stride_z) offset equivalence ---
extern "C" std::ptrdiff_t src_tensor3d_nd_offset(
    std::size_t x, std::size_t y, std::size_t z,
    std::size_t stride_y, std::size_t stride_z
) noexcept {
    return static_cast<std::ptrdiff_t>(x + y * stride_y + z * stride_z);
}

extern "C" std::ptrdiff_t tgt_tensor3d_nd_offset(
    std::size_t x, std::size_t y, std::size_t z,
    std::size_t stride_y, std::size_t stride_z
) noexcept {
    return keisan::detail::compute_nd_linear_offset<3>(
        {x, y, z},
        {1, static_cast<std::ptrdiff_t>(stride_y), static_cast<std::ptrdiff_t>(stride_z)}
    );
}
