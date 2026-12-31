#pragma once

// keisan/views/leaf_checks.hpp
// Pure, noexcept, zero-allocation leaf validation, stride/extent/offset/overlap,
// broadcast, and structured-view index/status kernels (ADR 0001 / ADR 0005 seam).
// Intentionally depends only on core/overlap_checks.hpp and minimal C/C++ headers
// (<cstddef>, <cstdint>, <limits>, <type_traits>) so SeaHorn, ESBMC, and Alive2
// can verify these kernels directly without parsing kcore.hpp, kmem.hpp, <span>,
// <array>, <mdspan>, or exception headers.

#include "../core/overlap_checks.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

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

    // Shared explicit status for structured linear solves (diagonal_solve, triangular_solve).
    // Aligned with GLOSSARY.md: Singular and Non-Finite.
    enum class StructuredSolveStatus : unsigned char {
        ok = 0,
        singular,
        non_finite
    };

    enum class UpLo : std::uint8_t {
        Lower = 0,
        Upper = 1
    };

    struct SelfAdjointIndex {
        std::size_t row = 0;
        std::size_t col = 0;
        bool mirrored = false;
    };

    enum class TriangularMode : std::uint8_t {
        Lower = 0,
        Upper = 1,
        UnitLower = 2,
        UnitUpper = 3
    };

    enum class TriangularOp : std::uint8_t {
        None = 0,
        Transpose = 1,
        ConjTranspose = 2
    };

    struct TriangularAccess {
        bool in_triangle = false;
        bool is_diag = false;
        bool is_unit_diag = false;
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
            return (dim <= 1 && stride == 0)
                ? (min_non_zero_stride > 1 ? min_non_zero_stride : std::size_t{1})
                : stride;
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
        // Arbitrary-rank N-D view validation leaf kernels (pointer + rank)
        // ====================================================================

        [[nodiscard]] constexpr ViewCheckStatus check_nd_rank_match(
            std::size_t shape_rank,
            std::size_t strides_rank
        ) noexcept {
            return (shape_rank == strides_rank) ? ViewCheckStatus::ok : ViewCheckStatus::rank_mismatch;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_shape_ptr(
            const std::size_t* shape,
            std::size_t rank,
            std::size_t& out_numel
        ) noexcept {
            std::size_t total = 1;
            for (std::size_t d = 0; d < rank; ++d) {
                if (!detail::checked_size_mul(total, shape[d], total)) {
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

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_offset_range_checked_ptr(
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank,
            NDOffsetRange& out_range
        ) noexcept {
            if (check_nd_rank_match(shape_rank, strides_rank) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] == 0) {
                    out_range = NDOffsetRange{0, 0};
                    return ViewCheckStatus::ok;
                }
            }
            constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
            constexpr std::size_t kMaxNeg = kMaxPos + 1;
            std::size_t pos_sum = 0;
            std::size_t neg_sum = 0;
            for (std::size_t d = 0; d < shape_rank; ++d) {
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

        [[nodiscard]] constexpr ViewCheckStatus check_nd_strides_ptr(
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank
        ) noexcept {
            NDOffsetRange range{};
            return compute_nd_offset_range_checked_ptr(shape, shape_rank, strides, strides_rank, range);
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_byte_span_checked_ptr(
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank,
            std::size_t elem_size,
            NDByteSpan& out_span
        ) noexcept {
            NDOffsetRange range{};
            const ViewCheckStatus st =
                compute_nd_offset_range_checked_ptr(shape, shape_rank, strides, strides_rank, range);
            if (st != ViewCheckStatus::ok) {
                return st;
            }
            if (elem_size == 0) {
                out_span = NDByteSpan{0, 0};
                return ViewCheckStatus::ok;
            }
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] == 0) {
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

        // Note: intentionally distinct from core/overlap_checks.hpp::view_signed_byte_range_nd_checked_ptr,
        // which uses size_t/uintptr_t alias-safety policy (no null_pointer error) vs ptrdiff_t/null_pointer
        // validation here.
        [[nodiscard]] constexpr ViewCheckStatus compute_nd_alias_range_checked_ptr(
            std::uintptr_t base_addr,
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank,
            std::size_t elem_size,
            NDAliasRange& out_range
        ) noexcept {
            NDByteSpan span{};
            const ViewCheckStatus st =
                compute_nd_byte_span_checked_ptr(shape, shape_rank, strides, strides_rank, elem_size, span);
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

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_contiguous_strides_checked_ptr(
            const std::size_t* shape,
            std::size_t shape_rank,
            std::ptrdiff_t* out_strides,
            std::size_t out_strides_rank,
            std::size_t& out_size
        ) noexcept {
            if (check_nd_rank_match(shape_rank, out_strides_rank) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            const ViewCheckStatus shape_st = check_nd_shape_ptr(shape, shape_rank, out_size);
            if (shape_st != ViewCheckStatus::ok) {
                return shape_st;
            }
            constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
            std::size_t stride = 1;
            for (std::size_t ri = shape_rank; ri > 0; --ri) {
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

        [[nodiscard]] constexpr ViewCheckStatus check_nd_axis(
            std::size_t axis,
            std::size_t rank
        ) noexcept {
            return (axis < rank) ? ViewCheckStatus::ok : ViewCheckStatus::invalid_axis;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_permutation_ptr(
            const std::size_t* perm,
            std::size_t perm_size,
            std::size_t rank
        ) noexcept {
            if (perm_size != rank) {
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

        [[nodiscard]] constexpr ViewCheckStatus check_nd_row_major_contiguous_ptr(
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank
        ) noexcept {
            if (check_nd_rank_match(shape_rank, strides_rank) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] == 0) {
                    return ViewCheckStatus::ok;
                }
            }
            std::size_t expected = 1;
            for (std::size_t ri = shape_rank; ri > 0; --ri) {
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

        [[nodiscard]] constexpr ViewCheckStatus check_nd_reshape_ptr(
            const std::size_t* old_shape,
            std::size_t old_shape_rank,
            const std::ptrdiff_t* old_strides,
            std::size_t old_strides_rank,
            const std::size_t* new_shape,
            std::size_t new_shape_rank,
            std::size_t& out_numel
        ) noexcept {
            if (check_nd_rank_match(old_shape_rank, old_strides_rank) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            std::size_t old_numel = 0;
            ViewCheckStatus st = check_nd_shape_ptr(old_shape, old_shape_rank, old_numel);
            if (st != ViewCheckStatus::ok) {
                return st;
            }
            std::size_t new_numel = 0;
            st = check_nd_shape_ptr(new_shape, new_shape_rank, new_numel);
            if (st != ViewCheckStatus::ok) {
                return st;
            }
            if (old_numel != new_numel) {
                return ViewCheckStatus::shape_mismatch;
            }
            if (old_numel > 1) {
                st = check_nd_row_major_contiguous_ptr(old_shape, old_shape_rank, old_strides, old_strides_rank);
                if (st != ViewCheckStatus::ok) {
                    return st;
                }
            }
            out_numel = new_numel;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_squeeze_axis_ptr(
            const std::size_t* shape,
            std::size_t rank,
            std::size_t axis
        ) noexcept {
            if (check_nd_axis(axis, rank) != ViewCheckStatus::ok) {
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

        [[nodiscard]] constexpr ViewCheckStatus check_nd_strides_to_mdspan_ptr(
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank,
            std::size_t* out_strides,
            std::size_t out_strides_rank
        ) noexcept {
            if (check_nd_rank_match(shape_rank, strides_rank) != ViewCheckStatus::ok ||
                check_nd_rank_match(shape_rank, out_strides_rank) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            bool empty = false;
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] == 0) {
                    empty = true;
                    break;
                }
            }
            for (std::size_t d = 0; d < shape_rank; ++d) {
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

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_linear_offset_checked_ptr(
            const std::size_t* idx,
            std::size_t idx_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank,
            std::ptrdiff_t& out_offset
        ) noexcept {
            if (check_nd_rank_match(idx_rank, strides_rank) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
            constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
            constexpr std::size_t kMaxNeg = kMaxPos + 1;
            std::size_t pos_sum = 0;
            std::size_t neg_sum = 0;
            for (std::size_t d = 0; d < idx_rank; ++d) {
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
            std::ptrdiff_t ptr_off = 0;
            if (compute_nd_linear_offset_checked_ptr(&start, 1, &stride, 1, ptr_off) != ViewCheckStatus::ok) {
                return ViewCheckStatus::overflow;
            }
            std::ptrdiff_t new_stride = stride;
            if (count > 1) {
                if (compute_nd_linear_offset_checked_ptr(&step, 1, &stride, 1, new_stride) != ViewCheckStatus::ok) {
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
            const std::size_t last = extent - 1;
            std::ptrdiff_t ptr_off = 0;
            if (compute_nd_linear_offset_checked_ptr(&last, 1, &stride, 1, ptr_off) != ViewCheckStatus::ok) {
                return ViewCheckStatus::overflow;
            }
            out_ptr_offset = ptr_off;
            out_stride = -stride;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_broadcast_shape_ptr(
            const std::size_t* src_shape,
            std::size_t src_rank,
            const std::size_t* dst_shape,
            std::size_t dst_rank
        ) noexcept {
            if (src_rank > dst_rank) {
                return ViewCheckStatus::rank_mismatch;
            }
            const std::size_t lead = dst_rank - src_rank;
            for (std::size_t d = 0; d < src_rank; ++d) {
                const std::size_t s = src_shape[d];
                const std::size_t t = dst_shape[d + lead];
                if (s != t && s != 1) {
                    return ViewCheckStatus::shape_mismatch;
                }
            }
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_common_broadcast_shape_checked_ptr(
            const std::size_t* shape_a,
            std::size_t rank_a,
            const std::size_t* shape_b,
            std::size_t rank_b,
            std::size_t* out_shape,
            std::size_t out_shape_rank,
            std::size_t& out_numel
        ) noexcept {
            const std::size_t out_rank = (rank_a > rank_b) ? rank_a : rank_b;
            if (out_shape_rank != out_rank) {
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

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_broadcast_strides_checked_ptr(
            const std::size_t* src_shape,
            std::size_t src_rank,
            const std::ptrdiff_t* src_strides,
            std::size_t src_strides_rank,
            const std::size_t* dst_shape,
            std::size_t dst_rank,
            std::ptrdiff_t* out_strides,
            std::size_t out_strides_rank,
            std::size_t& out_numel
        ) noexcept {
            if (check_nd_rank_match(src_rank, src_strides_rank) != ViewCheckStatus::ok ||
                check_nd_rank_match(dst_rank, out_strides_rank) != ViewCheckStatus::ok) {
                return ViewCheckStatus::rank_mismatch;
            }
            const ViewCheckStatus bc_st = check_nd_broadcast_shape_ptr(src_shape, src_rank, dst_shape, dst_rank);
            if (bc_st != ViewCheckStatus::ok) {
                return bc_st;
            }
            std::size_t dst_numel = 0;
            const ViewCheckStatus sh_st = check_nd_shape_ptr(dst_shape, dst_rank, dst_numel);
            if (sh_st != ViewCheckStatus::ok) {
                return sh_st;
            }
            const ViewCheckStatus st_st = check_nd_strides_ptr(src_shape, src_rank, src_strides, src_strides_rank);
            if (st_st != ViewCheckStatus::ok) {
                return st_st;
            }
            const std::size_t lead = dst_rank - src_rank;
            for (std::size_t d = 0; d < lead; ++d) {
                out_strides[d] = 0;
            }
            for (std::size_t d = 0; d < src_rank; ++d) {
                out_strides[d + lead] = (src_shape[d] == 1) ? std::ptrdiff_t{0} : src_strides[d];
            }
            out_numel = dst_numel;
            return ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr bool has_nd_zero_stride_on_multi_extent_ptr(
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank
        ) noexcept {
            if (shape_rank != strides_rank) {
                return true;
            }
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] > 1 && strides[d] == 0) {
                    return true;
                }
            }
            return false;
        }

        // ====================================================================
        // Structured solve status leaf kernels (diagonal_solve, triangular_solve)
        // ====================================================================

        // Pure leaf kernel: non-finite takes precedence over singular.
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr StructuredSolveStatus classify_pivot_value_status(
            bool is_finite,
            bool is_zero
        ) noexcept {
            if (!is_finite) {
                return StructuredSolveStatus::non_finite;
            }
            if (is_zero) {
                return StructuredSolveStatus::singular;
            }
            return StructuredSolveStatus::ok;
        }

        // Pure leaf kernel: RHS value finiteness check.
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr StructuredSolveStatus classify_rhs_value_status(
            bool is_finite
        ) noexcept {
            return is_finite ? StructuredSolveStatus::ok : StructuredSolveStatus::non_finite;
        }

        // Pure monoid combinator: ok is identity, non_finite is absorbing, singular is preserved.
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr StructuredSolveStatus combine_structured_solve_status(
            StructuredSolveStatus acc,
            StructuredSolveStatus next
        ) noexcept {
            if (acc == StructuredSolveStatus::non_finite || next == StructuredSolveStatus::non_finite) {
                return StructuredSolveStatus::non_finite;
            }
            if (acc == StructuredSolveStatus::singular || next == StructuredSolveStatus::singular) {
                return StructuredSolveStatus::singular;
            }
            return StructuredSolveStatus::ok;
        }

        // Pure leaf predicate guarding commit of staged structured solve outputs.
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr bool can_commit_structured_solve(
            StructuredSolveStatus status
        ) noexcept {
            return status == StructuredSolveStatus::ok;
        }

        // ====================================================================
        // SelfAdjointView leaf kernels
        // ====================================================================

        enum class SelfAdjointCheckStatus : std::uint8_t {
            ok = 0,
            not_square,
            out_of_bounds
        };

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr SelfAdjointCheckStatus check_self_adjoint_square(
            std::size_t rows,
            std::size_t cols
        ) noexcept {
            return (rows == cols) ? SelfAdjointCheckStatus::ok : SelfAdjointCheckStatus::not_square;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr SelfAdjointCheckStatus map_self_adjoint_index(
            UpLo mode,
            std::size_t dim,
            std::size_t r,
            std::size_t c,
            SelfAdjointIndex& out
        ) noexcept {
            if (r >= dim || c >= dim) {
                return SelfAdjointCheckStatus::out_of_bounds;
            }
            if (mode == UpLo::Lower) {
                if (r >= c) {
                    out = SelfAdjointIndex{r, c, false};
                } else {
                    out = SelfAdjointIndex{c, r, true};
                }
            } else {
                if (r <= c) {
                    out = SelfAdjointIndex{r, c, false};
                } else {
                    out = SelfAdjointIndex{c, r, true};
                }
            }
            return SelfAdjointCheckStatus::ok;
        }

        // ====================================================================
        // DiagonalView leaf kernels
        // ====================================================================

        // Pure noexcept, zero-malloc leaf kernel validating DiagonalView construction invariants.
        // Default matches std::dynamic_extent (std::numeric_limits<std::size_t>::max()).
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr ViewCheckStatus check_diagonal_bounds(
            std::size_t size,
            std::size_t stride,
            const void* data,
            std::size_t static_extent = std::numeric_limits<std::size_t>::max()
        ) noexcept {
            if (static_extent != std::numeric_limits<std::size_t>::max() && size != static_extent) {
                return ViewCheckStatus::shape_mismatch;
            }
            if (size == 0) {
                return ViewCheckStatus::ok;
            }
            if (data == nullptr) {
                return ViewCheckStatus::null_pointer;
            }
            if (stride == 0) {
                return ViewCheckStatus::invalid_stride;
            }
            if (size > std::numeric_limits<std::size_t>::max() / stride) {
                return ViewCheckStatus::overflow;
            }
            return ViewCheckStatus::ok;
        }

        // Pure noexcept, zero-malloc leaf kernel computing DiagonalView byte span for aliasing checks.
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr ViewCheckStatus compute_diagonal_byte_span_checked(
            std::size_t size,
            std::size_t stride,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (size == 0) {
                out_bytes = 0;
                return ViewCheckStatus::ok;
            }
            if (stride == 0) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewCheckStatus::invalid_stride;
            }
            if (!strided_span_byte_size_checked(size, stride, elem_size, out_bytes)) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewCheckStatus::overflow;
            }
            return ViewCheckStatus::ok;
        }

        // ====================================================================
        // TriangularView leaf kernels
        // ====================================================================

        enum class TriangularCheckStatus : std::uint8_t {
            ok = 0,
            not_square,
            out_of_bounds,
            overflow,
            invalid_mode
        };

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr bool triangular_mode_is_valid(
            TriangularMode mode
        ) noexcept {
            const std::uint8_t v = static_cast<std::uint8_t>(mode);
            return v <= static_cast<std::uint8_t>(TriangularMode::UnitUpper);
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr bool triangular_mode_is_lower(
            TriangularMode mode
        ) noexcept {
            return mode == TriangularMode::Lower || mode == TriangularMode::UnitLower;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr bool triangular_mode_is_unit(
            TriangularMode mode
        ) noexcept {
            return mode == TriangularMode::UnitLower || mode == TriangularMode::UnitUpper;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr bool triangular_op_is_valid(
            TriangularOp op
        ) noexcept {
            const std::uint8_t v = static_cast<std::uint8_t>(op);
            return v <= static_cast<std::uint8_t>(TriangularOp::ConjTranspose);
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr TriangularMode effective_triangular_mode(
            TriangularMode mode,
            TriangularOp op
        ) noexcept {
            if (op == TriangularOp::None) {
                return mode;
            }
            switch (mode) {
                case TriangularMode::Lower:
                    return TriangularMode::Upper;
                case TriangularMode::Upper:
                    return TriangularMode::Lower;
                case TriangularMode::UnitLower:
                    return TriangularMode::UnitUpper;
                case TriangularMode::UnitUpper:
                    return TriangularMode::UnitLower;
            }
            return mode;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr bool triangular_is_forward_solve(
            TriangularMode eff_mode
        ) noexcept {
            return triangular_mode_is_lower(eff_mode);
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr TriangularCheckStatus check_triangular_square(
            std::size_t rows,
            std::size_t cols
        ) noexcept {
            return (rows == cols) ? TriangularCheckStatus::ok : TriangularCheckStatus::not_square;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr TriangularCheckStatus classify_triangular_access(
            TriangularMode mode,
            std::size_t dim,
            std::size_t r,
            std::size_t c,
            TriangularAccess& out
        ) noexcept {
            if (!triangular_mode_is_valid(mode)) {
                return TriangularCheckStatus::invalid_mode;
            }
            if (r >= dim || c >= dim) {
                return TriangularCheckStatus::out_of_bounds;
            }
            if (r == c) {
                const bool unit = triangular_mode_is_unit(mode);
                out = TriangularAccess{!unit, true, unit};
                return TriangularCheckStatus::ok;
            }
            const bool in_tri = triangular_mode_is_lower(mode) ? (r > c) : (r < c);
            out = TriangularAccess{in_tri, false, false};
            return TriangularCheckStatus::ok;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr TriangularCheckStatus triangular_byte_span_checked(
            std::size_t dim,
            std::size_t row_stride,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (view_byte_span_2d_checked(dim, dim, row_stride, elem_size, out_bytes) != ViewSpanStatus::ok) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return TriangularCheckStatus::overflow;
            }
            return TriangularCheckStatus::ok;
        }

        // Pure pivot classification leaf for triangular_solve: unit diagonal is always ok
        // without inspecting memory; non-unit delegates to classify_pivot_value_status.
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr StructuredSolveStatus check_triangular_pivot_step(
            bool is_unit_diag,
            bool is_finite,
            bool is_zero
        ) noexcept {
            if (is_unit_diag) {
                return StructuredSolveStatus::ok;
            }
            return classify_pivot_value_status(is_finite, is_zero);
        }

    } // namespace detail

} // namespace keisan
