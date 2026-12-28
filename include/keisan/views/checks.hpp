#pragma once

// keisan/views/checks.hpp - View dimension, stride, and mdspan validation helpers.

#include "../kcore.hpp"
#include "../kmem.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(__has_include)
#if __has_include(<mdspan>)
#include <mdspan>
#if defined(__cpp_lib_mdspan) && (__cpp_lib_mdspan >= 202207L)
#ifndef KEISAN_HAS_STD_MDSPAN
#define KEISAN_HAS_STD_MDSPAN 1
#endif
#endif
#endif
#endif

namespace keisan {

    struct NDOffsetRange {
        std::ptrdiff_t min_offset = 0;
        std::ptrdiff_t max_offset = 0;
    };

    struct NDByteSpan {
        std::ptrdiff_t min_byte_offset = 0;
        std::size_t span_bytes = 0;
    };

    struct NDAliasRange {
        std::uintptr_t begin = 0;
        std::size_t bytes = 0;
    };

    namespace detail {
        enum class ViewCheckStatus : unsigned char {
            ok = 0,
            overflow,
            size_too_small,
            out_of_range,
            invalid_stride,
            not_contiguous,
            null_pointer,
            rank_mismatch,
            invalid_axis,
            invalid_permutation,
            shape_mismatch
        };

        [[nodiscard]] constexpr std::size_t normalize_unit_stride(
            std::size_t dim,
            std::size_t stride,
            std::size_t min_non_zero_stride
        ) noexcept {
            return (dim <= 1 && stride == 0) ? (std::max<std::size_t>)(1, min_non_zero_stride) : stride;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_matrix_dimensions(
            std::size_t rows, std::size_t cols
        ) noexcept {
            if (rows != 0 && cols > std::numeric_limits<std::size_t>::max() / rows) {
                return ViewCheckStatus::overflow;
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_matrix_strides(
            std::size_t rows, std::size_t cols, std::size_t row_stride
        ) noexcept {
            if (rows > 1 && row_stride < cols) {
                return ViewCheckStatus::invalid_stride;
            }
            if (rows > 1 && cols > 0) {
                constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
                if (row_stride == 0 || (rows - 1) > max_sz / row_stride) {
                    return ViewCheckStatus::overflow;
                }
                const std::size_t row_off = (rows - 1) * row_stride;
                if (row_off > max_sz - cols) {
                    return ViewCheckStatus::overflow;
                }
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_matrix_span_bounds(
            std::size_t rows, std::size_t cols, std::size_t buffer_size
        ) noexcept {
            if (rows == 0 || cols == 0) {
                return ViewCheckStatus::ok;
            }
            if (check_matrix_dimensions(rows, cols) != ViewCheckStatus::ok) {
                return ViewCheckStatus::overflow;
            }
            if (buffer_size < rows * cols) {
                return ViewCheckStatus::size_too_small;
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_matrix_mdspan_strides(
            std::size_t rows, std::size_t cols, std::size_t row_stride, std::size_t col_stride
        ) noexcept {
            if (rows > 0 && cols > 0 && col_stride != 1) {
                return ViewCheckStatus::invalid_stride;
            }
            return check_matrix_strides(rows, cols, row_stride);
        }

        [[nodiscard]] constexpr ViewCheckStatus check_matrix_subview(
            std::size_t rows, std::size_t cols,
            std::size_t row_offset, std::size_t col_offset,
            std::size_t num_rows, std::size_t num_cols
        ) noexcept {
            if (row_offset > rows || num_rows > rows - row_offset ||
                col_offset > cols || num_cols > cols - col_offset) {
                return ViewCheckStatus::out_of_range;
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_tensor3d_plane_dims(
            std::size_t nx, std::size_t ny
        ) noexcept {
            if (nx != 0 && ny > std::numeric_limits<std::size_t>::max() / nx) {
                return ViewCheckStatus::overflow;
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr std::size_t tensor3d_min_stride_z(
            std::size_t nx, std::size_t ny, std::size_t stride_y
        ) noexcept {
            constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
            if (ny != 0 && stride_y > max_sz / ny) {
                return max_sz;
            }
            const std::size_t plane_stride = ny * stride_y;
            return (nx > plane_stride) ? nx : plane_stride;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_tensor3d_span_bounds(
            std::size_t nx, std::size_t ny, std::size_t nz, std::size_t buffer_size
        ) noexcept {
            if (nx == 0 || ny == 0 || nz == 0) {
                return ViewCheckStatus::ok;
            }
            constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
            if (nx > max_sz / ny || (nx * ny) > max_sz / nz) {
                return ViewCheckStatus::overflow;
            }
            if (buffer_size < nx * ny * nz) {
                return ViewCheckStatus::size_too_small;
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr bool check_tensor3d_static_extents(
            std::size_t nx, std::size_t ny, std::size_t nz
        ) noexcept {
            if (check_tensor3d_plane_dims(nx, ny) != ViewCheckStatus::ok) {
                return false;
            }
            std::size_t total = 0;
            return detail::checked_tensor_elements(nx, ny, nz, total);
        }

        [[nodiscard]] constexpr ViewCheckStatus check_tensor3d_mdspan_strides(
            std::size_t nx, std::size_t ny, std::size_t nz,
            std::size_t stride_x, std::size_t stride_y, std::size_t stride_z
        ) noexcept {
            if (nx == 0 || ny == 0 || nz == 0) {
                return ViewCheckStatus::ok;
            }
            constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
            if (stride_x != 1) {
                return ViewCheckStatus::invalid_stride;
            }
            if (ny > 1 && stride_y < nx) {
                return ViewCheckStatus::invalid_stride;
            }
            if (stride_y > max_sz / ny) {
                return ViewCheckStatus::overflow;
            }
            const std::size_t plane_stride = ny * stride_y;
            const std::size_t min_stride_z = (nx > plane_stride) ? nx : plane_stride;
            if (nz > 1 && stride_z < min_stride_z) {
                return ViewCheckStatus::invalid_stride;
            }
            if (stride_z > max_sz / nz) {
                return ViewCheckStatus::overflow;
            }
            std::size_t z_off = 0;
            std::size_t y_off = 0;
            std::size_t total_off = 0;
            if (nz > 1 && !detail::checked_size_mul(nz - 1, stride_z, z_off)) {
                return ViewCheckStatus::overflow;
            }
            if (ny > 1 && !detail::checked_size_mul(ny - 1, stride_y, y_off)) {
                return ViewCheckStatus::overflow;
            }
            if (!detail::checked_size_add(z_off, y_off, total_off) ||
                !detail::checked_size_add(total_off, nx - 1, total_off)) {
                return ViewCheckStatus::overflow;
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_tensor3d_subview(
            std::size_t nx, std::size_t ny, std::size_t nz,
            std::size_t x_offset, std::size_t y_offset, std::size_t z_offset,
            std::size_t sub_nx, std::size_t sub_ny, std::size_t sub_nz
        ) noexcept {
            if (x_offset > nx || sub_nx > nx - x_offset ||
                y_offset > ny || sub_ny > ny - y_offset ||
                z_offset > nz || sub_nz > nz - z_offset) {
                return ViewCheckStatus::out_of_range;
            }
            return ViewCheckStatus::ok;
        }

        // ====================================================================
        // Arbitrary-rank N-D view validation leaf kernels (pure, noexcept, zero-malloc)
        // ====================================================================

        [[nodiscard]] constexpr ViewCheckStatus check_nd_rank_match(
            std::size_t shape_rank,
            std::size_t strides_rank
        ) noexcept {
            return (shape_rank == strides_rank) ? ViewCheckStatus::ok : ViewCheckStatus::rank_mismatch;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_shape(
            std::span<const std::size_t> shape,
            std::size_t& out_numel
        ) noexcept {
            std::size_t total = 1;
            for (std::size_t d : shape) {
                if (!detail::checked_size_mul(total, d, total)) {
                    return ViewCheckStatus::overflow;
                }
            }
            out_numel = total;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_data_pointer(
            const void* data,
            std::size_t numel
        ) noexcept {
            return (numel == 0 || data != nullptr) ? ViewCheckStatus::ok : ViewCheckStatus::null_pointer;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_stride_fits_ptrdiff(
            std::size_t stride
        ) noexcept {
            return (stride <= static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
                ? ViewCheckStatus::ok
                : ViewCheckStatus::overflow;
        }

        [[nodiscard]] constexpr bool accumulate_signed_stride_term(
            std::size_t idx,
            std::ptrdiff_t stride,
            std::size_t& pos_sum,
            std::size_t& neg_sum
        ) noexcept {
            if (idx == 0 || stride == 0) {
                return true;
            }
            std::size_t term = 0;
            if (stride > 0) {
                const std::size_t abs_s = static_cast<std::size_t>(stride);
                return detail::checked_size_mul(idx, abs_s, term) &&
                       detail::checked_size_add(pos_sum, term, pos_sum);
            }
            const std::size_t abs_s = std::size_t{0} - static_cast<std::size_t>(stride);
            return detail::checked_size_mul(idx, abs_s, term) &&
                   detail::checked_size_add(neg_sum, term, neg_sum);
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_offset_range_checked(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            NDOffsetRange& out_range
        ) noexcept {
            if (check_nd_rank_match(shape.size(), strides.size()) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            for (std::size_t ext : shape) {
                if (ext == 0) {
                    out_range = NDOffsetRange{0, 0};
                    return ViewCheckStatus::ok;
                }
            }
            constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
            constexpr std::size_t kMaxNeg = kMaxPos + 1;
            std::size_t pos_sum = 0;
            std::size_t neg_sum = 0;
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] <= 1) {
                    continue;
                }
                if (!accumulate_signed_stride_term(shape[d] - 1, strides[d], pos_sum, neg_sum) ||
                    pos_sum > kMaxPos || neg_sum > kMaxNeg) {
                    return ViewCheckStatus::overflow;
                }
            }
            out_range.min_offset = (neg_sum == kMaxNeg) ? kMinDiff : -static_cast<std::ptrdiff_t>(neg_sum);
            out_range.max_offset = static_cast<std::ptrdiff_t>(pos_sum);
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_strides(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            NDOffsetRange range{};
            return compute_nd_offset_range_checked(shape, strides, range);
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_byte_span_checked(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::size_t elem_size,
            NDByteSpan& out_span
        ) noexcept {
            NDOffsetRange range{};
            const ViewCheckStatus st = compute_nd_offset_range_checked(shape, strides, range);
            if (st != ViewCheckStatus::ok) {
                return st;
            }
            if (elem_size == 0) {
                out_span = NDByteSpan{0, 0};
                return ViewCheckStatus::ok;
            }
            for (std::size_t ext : shape) {
                if (ext == 0) {
                    out_span = NDByteSpan{0, 0};
                    return ViewCheckStatus::ok;
                }
            }
            constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
            constexpr std::size_t kMaxNeg = kMaxPos + 1;
            const std::size_t neg_elems = std::size_t{0} - static_cast<std::size_t>(range.min_offset);
            const std::size_t pos_elems = static_cast<std::size_t>(range.max_offset);
            std::size_t neg_bytes = 0;
            std::size_t span_elems_minus_1 = 0;
            std::size_t span_elems = 0;
            std::size_t span_bytes = 0;
            if (!detail::checked_size_mul(neg_elems, elem_size, neg_bytes) || neg_bytes > kMaxNeg ||
                !detail::checked_size_add(pos_elems, neg_elems, span_elems_minus_1) ||
                !detail::checked_size_add(span_elems_minus_1, 1, span_elems) ||
                !detail::checked_size_mul(span_elems, elem_size, span_bytes)) {
                return ViewCheckStatus::overflow;
            }
            out_span.min_byte_offset = (neg_bytes == kMaxNeg) ? kMinDiff : -static_cast<std::ptrdiff_t>(neg_bytes);
            out_span.span_bytes = span_bytes;
            return ViewCheckStatus::ok;
        }

        // Note: intentionally distinct from core/aliasing.hpp::view_signed_byte_range_nd_checked, which uses
        // size_t/uintptr_t alias-safety policy (no null_pointer error) vs ptrdiff_t/null_pointer validation here.
        [[nodiscard]] constexpr ViewCheckStatus compute_nd_alias_range_checked(
            std::uintptr_t base_addr,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::size_t elem_size,
            NDAliasRange& out_range
        ) noexcept {
            NDByteSpan span{};
            const ViewCheckStatus st = compute_nd_byte_span_checked(shape, strides, elem_size, span);
            if (st != ViewCheckStatus::ok) {
                return st;
            }
            if (span.span_bytes == 0) {
                out_range = NDAliasRange{0, 0};
                return ViewCheckStatus::ok;
            }
            if (base_addr == 0) {
                return ViewCheckStatus::null_pointer;
            }
            const std::size_t neg_bytes = std::size_t{0} - static_cast<std::size_t>(span.min_byte_offset);
            if (neg_bytes > base_addr) {
                return ViewCheckStatus::overflow;
            }
            const std::uintptr_t start = base_addr - static_cast<std::uintptr_t>(neg_bytes);
            constexpr auto kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
            if (static_cast<std::uintptr_t>(span.span_bytes) > kMaxAddr - start) {
                return ViewCheckStatus::overflow;
            }
            out_range = NDAliasRange{start, span.span_bytes};
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_contiguous_strides_checked(
            std::span<const std::size_t> shape,
            std::span<std::ptrdiff_t> out_strides,
            std::size_t& out_size
        ) noexcept {
            if (check_nd_rank_match(shape.size(), out_strides.size()) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            const ViewCheckStatus shape_st = check_nd_shape(shape, out_size);
            if (shape_st != ViewCheckStatus::ok) {
                return shape_st;
            }
            constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
            std::size_t stride = 1;
            for (std::size_t ri = shape.size(); ri > 0; --ri) {
                const std::size_t idx = ri - 1;
                if (stride > kMaxPos) {
                    return ViewCheckStatus::overflow;
                }
                out_strides[idx] = static_cast<std::ptrdiff_t>(stride);
                if (shape[idx] > 0) {
                    // For inner axes (idx > 0) or non-unit outer stride, ensure stride * shape[idx]
                    // fits in ptrdiff_t. For a unit-stride outermost axis (e.g. {PTRDIFF_MAX + 1}),
                    // only the max reachable offset (shape[0] - 1) needs to fit in ptrdiff_t.
                    if (idx > 0 || stride > 1) {
                        if (!detail::checked_size_mul(stride, shape[idx], stride) || stride > kMaxPos) {
                            return ViewCheckStatus::overflow;
                        }
                    } else if (shape[idx] - 1 > kMaxPos) {
                        return ViewCheckStatus::overflow;
                    }
                }
            }
            return ViewCheckStatus::ok;
        }

        template<std::size_t N>
        [[nodiscard]] constexpr ViewCheckStatus compute_nd_contiguous_strides_checked(
            const std::array<std::size_t, N>& shape,
            std::array<std::ptrdiff_t, N>& out_strides,
            std::size_t& out_size
        ) noexcept {
            return compute_nd_contiguous_strides_checked(
                std::span<const std::size_t>(shape),
                std::span<std::ptrdiff_t>(out_strides),
                out_size
            );
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_axis(
            std::size_t axis,
            std::size_t rank
        ) noexcept {
            return (axis < rank) ? ViewCheckStatus::ok : ViewCheckStatus::invalid_axis;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_permutation(
            std::span<const std::size_t> perm,
            std::size_t rank
        ) noexcept {
            if (perm.size() != rank) {
                return ViewCheckStatus::rank_mismatch;
            }
            for (std::size_t i = 0; i < rank; ++i) {
                if (perm[i] >= rank) {
                    return ViewCheckStatus::invalid_permutation;
                }
                for (std::size_t j = 0; j < i; ++j) {
                    if (perm[j] == perm[i]) {
                        return ViewCheckStatus::invalid_permutation;
                    }
                }
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_row_major_contiguous(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            if (check_nd_rank_match(shape.size(), strides.size()) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            for (std::size_t ext : shape) {
                if (ext == 0) {
                    return ViewCheckStatus::ok;
                }
            }
            std::size_t expected = 1;
            for (std::size_t ri = shape.size(); ri > 0; --ri) {
                const std::size_t d = ri - 1;
                if (shape[d] <= 1) {
                    continue;
                }
                if (strides[d] <= 0 || static_cast<std::size_t>(strides[d]) != expected) {
                    return ViewCheckStatus::not_contiguous;
                }
                if (!detail::checked_size_mul(expected, shape[d], expected)) {
                    return ViewCheckStatus::overflow;
                }
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_reshape(
            std::span<const std::size_t> old_shape,
            std::span<const std::ptrdiff_t> old_strides,
            std::span<const std::size_t> new_shape,
            std::size_t& out_numel
        ) noexcept {
            if (check_nd_rank_match(old_shape.size(), old_strides.size()) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            std::size_t old_numel = 0;
            ViewCheckStatus st = check_nd_shape(old_shape, old_numel);
            if (st != ViewCheckStatus::ok) {
                return st;
            }
            std::size_t new_numel = 0;
            st = check_nd_shape(new_shape, new_numel);
            if (st != ViewCheckStatus::ok) {
                return st;
            }
            if (old_numel != new_numel) {
                return ViewCheckStatus::shape_mismatch;
            }
            if (old_numel > 1) {
                st = check_nd_row_major_contiguous(old_shape, old_strides);
                if (st != ViewCheckStatus::ok) {
                    return st;
                }
            }
            out_numel = new_numel;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_squeeze_axis(
            std::span<const std::size_t> shape,
            std::size_t axis
        ) noexcept {
            if (check_nd_axis(axis, shape.size()) != ViewCheckStatus::ok) {
                return ViewCheckStatus::invalid_axis;
            }
            if (shape[axis] != 1) {
                return ViewCheckStatus::shape_mismatch;
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_unsqueeze_axis(
            std::size_t rank,
            std::size_t axis
        ) noexcept {
            return (axis <= rank) ? ViewCheckStatus::ok : ViewCheckStatus::invalid_axis;
        }

        template<typename IndexType>
        [[nodiscard]] constexpr ViewCheckStatus check_mdspan_extent_to_size(
            IndexType extent,
            std::size_t& out_extent
        ) noexcept {
            if constexpr (std::is_signed_v<IndexType>) {
                if (extent < 0) {
                    return ViewCheckStatus::out_of_range;
                }
                if constexpr (sizeof(IndexType) > sizeof(std::size_t)) {
                    const auto u = static_cast<std::make_unsigned_t<IndexType>>(extent);
                    if (u > std::numeric_limits<std::size_t>::max()) {
                        return ViewCheckStatus::overflow;
                    }
                }
                out_extent = static_cast<std::size_t>(extent);
                return ViewCheckStatus::ok;
            } else {
                if constexpr (sizeof(IndexType) > sizeof(std::size_t)) {
                    if (extent > std::numeric_limits<std::size_t>::max()) {
                        return ViewCheckStatus::overflow;
                    }
                }
                out_extent = static_cast<std::size_t>(extent);
                return ViewCheckStatus::ok;
            }
        }

        template<typename StrideType>
        [[nodiscard]] constexpr ViewCheckStatus check_mdspan_stride_to_ptrdiff(
            StrideType stride,
            std::ptrdiff_t& out_stride
        ) noexcept {
            constexpr std::ptrdiff_t kMaxDiff = std::numeric_limits<std::ptrdiff_t>::max();
            constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
            if constexpr (std::is_signed_v<StrideType>) {
                if constexpr (sizeof(StrideType) > sizeof(std::ptrdiff_t)) {
                    if (stride > kMaxDiff || stride < kMinDiff) {
                        return ViewCheckStatus::overflow;
                    }
                }
                out_stride = static_cast<std::ptrdiff_t>(stride);
                return ViewCheckStatus::ok;
            } else {
                if constexpr (sizeof(StrideType) >= sizeof(std::ptrdiff_t)) {
                    if (stride > static_cast<StrideType>(kMaxDiff)) {
                        return ViewCheckStatus::overflow;
                    }
                }
                out_stride = static_cast<std::ptrdiff_t>(stride);
                return ViewCheckStatus::ok;
            }
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_strides_to_mdspan(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::span<std::size_t> out_strides
        ) noexcept {
            if (check_nd_rank_match(shape.size(), strides.size()) != ViewCheckStatus::ok ||
                check_nd_rank_match(shape.size(), out_strides.size()) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            bool empty = false;
            for (std::size_t ext : shape) {
                if (ext == 0) {
                    empty = true;
                    break;
                }
            }
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if (empty || shape[d] <= 1) {
                    out_strides[d] = (strides[d] >= 0) ? static_cast<std::size_t>(strides[d]) : 0;
                } else {
                    if (strides[d] < 0) {
                        return ViewCheckStatus::invalid_stride;
                    }
                    out_strides[d] = static_cast<std::size_t>(strides[d]);
                }
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_linear_offset_checked(
            std::span<const std::size_t> idx,
            std::span<const std::ptrdiff_t> strides,
            std::ptrdiff_t& out_offset
        ) noexcept {
            if (check_nd_rank_match(idx.size(), strides.size()) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
            constexpr std::size_t kMaxNeg = kMaxPos + 1;
            std::size_t pos_sum = 0;
            std::size_t neg_sum = 0;
            for (std::size_t d = 0; d < idx.size(); ++d) {
                if (!accumulate_signed_stride_term(idx[d], strides[d], pos_sum, neg_sum)) {
                    return ViewCheckStatus::overflow;
                }
            }
            if (pos_sum >= neg_sum) {
                const std::size_t mag = pos_sum - neg_sum;
                if (mag > kMaxPos) {
                    return ViewCheckStatus::overflow;
                }
                out_offset = static_cast<std::ptrdiff_t>(mag);
            } else {
                const std::size_t mag = neg_sum - pos_sum;
                if (mag > kMaxNeg) {
                    return ViewCheckStatus::overflow;
                }
                out_offset = (mag == kMaxNeg) ? kMinDiff : -static_cast<std::ptrdiff_t>(mag);
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_slice_axis(
            std::size_t extent,
            std::size_t start,
            std::size_t stop,
            std::size_t step,
            std::ptrdiff_t stride,
            std::size_t& out_count,
            std::ptrdiff_t& out_ptr_offset,
            std::ptrdiff_t& out_stride
        ) noexcept {
            if (step == 0) {
                return ViewCheckStatus::invalid_stride;
            }
            if (start > extent || stop > extent || start > stop) {
                return ViewCheckStatus::out_of_range;
            }
            if (start == stop) {
                out_count = 0;
                out_ptr_offset = 0;
                out_stride = stride;
                return ViewCheckStatus::ok;
            }
            const std::size_t diff = stop - start;
            const std::size_t count = 1 + (diff - 1) / step;
            const std::array<std::size_t, 1> start_arr{start};
            const std::array<std::ptrdiff_t, 1> stride_arr{stride};
            std::ptrdiff_t ptr_off = 0;
            if (compute_nd_linear_offset_checked(
                    std::span<const std::size_t>(start_arr),
                    std::span<const std::ptrdiff_t>(stride_arr),
                    ptr_off
                ) != ViewCheckStatus::ok) {
                return ViewCheckStatus::overflow;
            }
            std::ptrdiff_t new_stride = stride;
            if (count > 1) {
                const std::array<std::size_t, 1> step_arr{step};
                if (compute_nd_linear_offset_checked(
                        std::span<const std::size_t>(step_arr),
                        std::span<const std::ptrdiff_t>(stride_arr),
                        new_stride
                    ) != ViewCheckStatus::ok) {
                    return ViewCheckStatus::overflow;
                }
            }
            out_count = count;
            out_ptr_offset = ptr_off;
            out_stride = new_stride;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_reverse_axis(
            std::size_t extent,
            std::ptrdiff_t stride,
            std::ptrdiff_t& out_ptr_offset,
            std::ptrdiff_t& out_stride
        ) noexcept {
            if (extent <= 1) {
                out_ptr_offset = 0;
                out_stride = stride;
                return ViewCheckStatus::ok;
            }
            if (stride == std::numeric_limits<std::ptrdiff_t>::min()) {
                return ViewCheckStatus::overflow;
            }
            const std::array<std::size_t, 1> last_arr{extent - 1};
            const std::array<std::ptrdiff_t, 1> stride_arr{stride};
            std::ptrdiff_t ptr_off = 0;
            if (compute_nd_linear_offset_checked(
                    std::span<const std::size_t>(last_arr),
                    std::span<const std::ptrdiff_t>(stride_arr),
                    ptr_off
                ) != ViewCheckStatus::ok) {
                return ViewCheckStatus::overflow;
            }
            out_ptr_offset = ptr_off;
            out_stride = -stride;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_broadcast_shape(
            std::span<const std::size_t> src_shape,
            std::span<const std::size_t> dst_shape
        ) noexcept {
            if (src_shape.size() > dst_shape.size()) {
                return ViewCheckStatus::rank_mismatch;
            }
            const std::size_t lead = dst_shape.size() - src_shape.size();
            for (std::size_t d = 0; d < src_shape.size(); ++d) {
                const std::size_t s = src_shape[d];
                const std::size_t t = dst_shape[d + lead];
                if (s != t && s != 1) {
                    return ViewCheckStatus::shape_mismatch;
                }
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_common_broadcast_shape_checked(
            std::span<const std::size_t> shape_a,
            std::span<const std::size_t> shape_b,
            std::span<std::size_t> out_shape,
            std::size_t& out_numel
        ) noexcept {
            const std::size_t rank_a = shape_a.size();
            const std::size_t rank_b = shape_b.size();
            const std::size_t out_rank = (rank_a > rank_b) ? rank_a : rank_b;
            if (out_shape.size() != out_rank) {
                return ViewCheckStatus::rank_mismatch;
            }
            const std::size_t lead_a = out_rank - rank_a;
            const std::size_t lead_b = out_rank - rank_b;
            std::size_t total = 1;
            for (std::size_t d = 0; d < out_rank; ++d) {
                const std::size_t a = (d >= lead_a) ? shape_a[d - lead_a] : std::size_t{1};
                const std::size_t b = (d >= lead_b) ? shape_b[d - lead_b] : std::size_t{1};
                std::size_t dim = 0;
                if (a == b) {
                    dim = a;
                } else if (a == 1) {
                    dim = b;
                } else if (b == 1) {
                    dim = a;
                } else {
                    return ViewCheckStatus::shape_mismatch;
                }
                out_shape[d] = dim;
                if (!detail::checked_size_mul(total, dim, total)) {
                    return ViewCheckStatus::overflow;
                }
            }
            out_numel = total;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_broadcast_strides_checked(
            std::span<const std::size_t> src_shape,
            std::span<const std::ptrdiff_t> src_strides,
            std::span<const std::size_t> dst_shape,
            std::span<std::ptrdiff_t> out_strides,
            std::size_t& out_numel
        ) noexcept {
            if (check_nd_rank_match(src_shape.size(), src_strides.size()) != ViewCheckStatus::ok ||
                check_nd_rank_match(dst_shape.size(), out_strides.size()) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            const ViewCheckStatus bc_st = check_nd_broadcast_shape(src_shape, dst_shape);
            if (bc_st != ViewCheckStatus::ok) {
                return bc_st;
            }
            std::size_t dst_numel = 0;
            const ViewCheckStatus sh_st = check_nd_shape(dst_shape, dst_numel);
            if (sh_st != ViewCheckStatus::ok) {
                return sh_st;
            }
            const ViewCheckStatus st_st = check_nd_strides(src_shape, src_strides);
            if (st_st != ViewCheckStatus::ok) {
                return st_st;
            }
            const std::size_t lead = dst_shape.size() - src_shape.size();
            for (std::size_t d = 0; d < lead; ++d) {
                out_strides[d] = 0;
            }
            for (std::size_t d = 0; d < src_shape.size(); ++d) {
                out_strides[d + lead] = (src_shape[d] == 1) ? std::ptrdiff_t{0} : src_strides[d];
            }
            out_numel = dst_numel;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr bool has_nd_zero_stride_on_multi_extent(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            if (shape.size() != strides.size()) {
                return true;
            }
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] > 1 && strides[d] == 0) {
                    return true;
                }
            }
            return false;
        }

        template<std::size_t Rank>
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::ptrdiff_t compute_nd_linear_offset(
            const std::array<std::size_t, Rank>& idx,
            const std::array<std::ptrdiff_t, Rank>& strides
        ) noexcept {
            std::size_t off = 0;
            for (std::size_t d = 0; d < Rank; ++d) {
                off += idx[d] * static_cast<std::size_t>(strides[d]);
            }
            return static_cast<std::ptrdiff_t>(off);
        }
    } // namespace detail

} // namespace keisan
