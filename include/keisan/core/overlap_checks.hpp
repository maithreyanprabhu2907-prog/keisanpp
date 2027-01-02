#pragma once

// keisan/core/overlap_checks.hpp
// Pure, noexcept, zero-allocation leaf arithmetic, tensor element-count,
// byte-span, and address-range disjointness kernels (ADR 0001 / ADR 0005 seam).
// Intentionally depends only on <cstddef>, <cstdint>, and <limits> so
// SeaHorn, ESBMC, and Alive2 can verify these functions without pulling in
// kmem.hpp, ksimd.hpp, <span>, <array>, or exception headers.

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(KEISAN_HOST_DEVICE)
#define KEISAN_LEAF_HOST_DEVICE KEISAN_HOST_DEVICE
#else
#define KEISAN_LEAF_HOST_DEVICE
#endif

#if defined(KEISAN_FORCE_INLINE)
#define KEISAN_LEAF_INLINE KEISAN_FORCE_INLINE
#elif defined(__GNUC__) || defined(__clang__)
#define KEISAN_LEAF_INLINE inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define KEISAN_LEAF_INLINE __forceinline
#else
#define KEISAN_LEAF_INLINE inline
#endif

#define KEISAN_LEAF_HOST_DEVICE_INLINE KEISAN_LEAF_HOST_DEVICE KEISAN_LEAF_INLINE

namespace keisan::detail {

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr bool addr_ranges_overlap(
            std::uintptr_t a_beg, std::uintptr_t a_end,
            std::uintptr_t b_beg, std::uintptr_t b_end) noexcept {
            return a_beg < b_end && b_beg < a_end;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE constexpr bool checked_size_add(
            std::size_t a,
            std::size_t b,
            std::size_t& out
        ) noexcept {
            if (a > std::numeric_limits<std::size_t>::max() - b) {
                return false;
            }
            out = a + b;
            return true;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE constexpr bool checked_size_mul(
            std::size_t a,
            std::size_t b,
            std::size_t& out
        ) noexcept {
            if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
                return false;
            }
            out = a * b;
            return true;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE constexpr bool checked_tensor_elements(
            std::size_t nx,
            std::size_t ny,
            std::size_t nz,
            std::size_t& out_total
        ) noexcept {
            if (nx == 0 || ny == 0 || nz == 0) {
                out_total = 0;
                return true;
            }
            if (nx > std::numeric_limits<std::size_t>::max() / ny ||
                (nx * ny) > std::numeric_limits<std::size_t>::max() / nz) [[unlikely]] {
                return false;
            }
            out_total = nx * ny * nz;
            return true;
        }

        enum class AliasPreconditionStatus : std::uint8_t { ok = 0, overlap, overflow };

        enum class ViewSpanStatus : std::uint8_t { ok = 0, overflow, negative_stride };

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr AliasPreconditionStatus check_disjoint_range(
            std::uintptr_t a_beg,
            std::size_t a_bytes,
            std::uintptr_t b_beg,
            std::size_t b_bytes
        ) noexcept {
            if (a_beg == 0 || b_beg == 0 || a_bytes == 0 || b_bytes == 0) {
                return AliasPreconditionStatus::ok;
            }
            constexpr auto kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
            const auto a_len = static_cast<std::uintptr_t>(a_bytes);
            const auto b_len = static_cast<std::uintptr_t>(b_bytes);
            if (a_len > kMaxAddr - a_beg || b_len > kMaxAddr - b_beg) {
                return AliasPreconditionStatus::overflow;
            }
            const auto a_end = a_beg + a_len;
            const auto b_end = b_beg + b_len;
            if (addr_ranges_overlap(a_beg, a_end, b_beg, b_end)) {
                return AliasPreconditionStatus::overlap;
            }
            return AliasPreconditionStatus::ok;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr AliasPreconditionStatus check_view_disjoint(
            std::uintptr_t a_beg,
            std::size_t a_bytes,
            ViewSpanStatus a_status,
            std::uintptr_t b_beg,
            std::size_t b_bytes,
            ViewSpanStatus b_status
        ) noexcept {
            if (a_beg == 0 || b_beg == 0) {
                return AliasPreconditionStatus::ok;
            }
            if ((a_status == ViewSpanStatus::ok && a_bytes == 0) ||
                (b_status == ViewSpanStatus::ok && b_bytes == 0)) {
                return AliasPreconditionStatus::ok;
            }
            if (a_status == ViewSpanStatus::overflow || b_status == ViewSpanStatus::overflow) {
                return AliasPreconditionStatus::overflow;
            }
            if (a_status == ViewSpanStatus::negative_stride || b_status == ViewSpanStatus::negative_stride) {
                return AliasPreconditionStatus::overlap;
            }
            return check_disjoint_range(a_beg, a_bytes, b_beg, b_bytes);
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr ViewSpanStatus view_byte_span_2d_checked(
            std::size_t rows,
            std::size_t cols,
            std::size_t row_stride,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (rows == 0 || cols == 0 || elem_size == 0) {
                out_bytes = 0;
                return ViewSpanStatus::ok;
            }
            std::size_t row_off = 0;
            if (rows > 1) {
                if (row_stride == 0 || !checked_size_mul(rows - 1, row_stride, row_off)) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::overflow;
                }
            }
            std::size_t span_elems = 0;
            if (!checked_size_add(row_off, cols, span_elems) ||
                !checked_size_mul(span_elems, elem_size, out_bytes)) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewSpanStatus::overflow;
            }
            return ViewSpanStatus::ok;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr ViewSpanStatus view_byte_span_3d_checked(
            std::size_t nx,
            std::size_t ny,
            std::size_t nz,
            std::size_t stride_y,
            std::size_t stride_z,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (nx == 0 || ny == 0 || nz == 0 || elem_size == 0) {
                out_bytes = 0;
                return ViewSpanStatus::ok;
            }
            std::size_t y_off = 0;
            std::size_t z_off = 0;
            if (ny > 1) {
                if (stride_y == 0 || !checked_size_mul(ny - 1, stride_y, y_off)) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::overflow;
                }
            }
            if (nz > 1) {
                if (stride_z == 0 || !checked_size_mul(nz - 1, stride_z, z_off)) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::overflow;
                }
            }
            std::size_t yz_off = 0;
            std::size_t span_elems = 0;
            if (!checked_size_add(y_off, z_off, yz_off) ||
                !checked_size_add(yz_off, nx, span_elems) ||
                !checked_size_mul(span_elems, elem_size, out_bytes)) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewSpanStatus::overflow;
            }
            return ViewSpanStatus::ok;
        }

        // Compute flat forward byte span covering a non-negative-stride N-D view.
        // Active axes with negative strides conservatively report ViewSpanStatus::negative_stride
        // and out_bytes = SIZE_MAX so runtime overlap checks fail safe.
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr ViewSpanStatus view_byte_span_nd_checked_ptr(
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (shape_rank != strides_rank) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewSpanStatus::overflow;
            }
            if (elem_size == 0) {
                out_bytes = 0;
                return ViewSpanStatus::ok;
            }
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] == 0) {
                    out_bytes = 0;
                    return ViewSpanStatus::ok;
                }
            }
            std::size_t max_off = 0;
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] <= 1 || strides[d] == 0) {
                    continue;
                }
                if (strides[d] < 0) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::negative_stride;
                }
                std::size_t term = 0;
                if (!checked_size_mul(shape[d] - 1, static_cast<std::size_t>(strides[d]), term) ||
                    !checked_size_add(max_off, term, max_off)) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::overflow;
                }
            }
            std::size_t elems = 0;
            if (!checked_size_add(max_off, 1, elems) ||
                !checked_size_mul(elems, elem_size, out_bytes)) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewSpanStatus::overflow;
            }
            return ViewSpanStatus::ok;
        }

        // Compute exact bounding byte range [out_begin, out_begin + out_bytes) for an N-D view,
        // supporting negative strides without signed integer overflow UB.
        // Note: intentionally distinct from views/leaf_checks.hpp::compute_nd_alias_range_checked_ptr,
        // which enforces ptrdiff_t offset-range & null_pointer checks for view construction vs
        // size_t/uintptr_t alias-safety here.
        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr AliasPreconditionStatus view_signed_byte_range_nd_checked_ptr(
            std::uintptr_t base_addr,
            const std::size_t* shape,
            std::size_t shape_rank,
            const std::ptrdiff_t* strides,
            std::size_t strides_rank,
            std::size_t elem_size,
            std::uintptr_t& out_begin,
            std::size_t& out_bytes
        ) noexcept {
            if (shape_rank != strides_rank) {
                return AliasPreconditionStatus::overflow;
            }
            if (elem_size == 0 || base_addr == 0) {
                out_begin = 0;
                out_bytes = 0;
                return AliasPreconditionStatus::ok;
            }
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] == 0) {
                    out_begin = 0;
                    out_bytes = 0;
                    return AliasPreconditionStatus::ok;
                }
            }
            std::size_t pos_sum = 0;
            std::size_t neg_sum = 0;
            for (std::size_t d = 0; d < shape_rank; ++d) {
                if (shape[d] <= 1 || strides[d] == 0) {
                    continue;
                }
                std::size_t term = 0;
                if (strides[d] > 0) {
                    const std::size_t abs_s = static_cast<std::size_t>(strides[d]);
                    if (!checked_size_mul(shape[d] - 1, abs_s, term) ||
                        !checked_size_add(pos_sum, term, pos_sum)) {
                        return AliasPreconditionStatus::overflow;
                    }
                } else {
                    const std::size_t abs_s = std::size_t{0} - static_cast<std::size_t>(strides[d]);
                    if (!checked_size_mul(shape[d] - 1, abs_s, term) ||
                        !checked_size_add(neg_sum, term, neg_sum)) {
                        return AliasPreconditionStatus::overflow;
                    }
                }
            }
            std::size_t neg_bytes = 0;
            std::size_t span_elems = 0;
            std::size_t total_elems = 0;
            std::size_t total_bytes = 0;
            if (!checked_size_mul(neg_sum, elem_size, neg_bytes) ||
                !checked_size_add(neg_sum, pos_sum, span_elems) ||
                !checked_size_add(span_elems, 1, total_elems) ||
                !checked_size_mul(total_elems, elem_size, total_bytes)) {
                return AliasPreconditionStatus::overflow;
            }
            constexpr auto kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
            const auto neg_addr = static_cast<std::uintptr_t>(neg_bytes);
            if (neg_addr > base_addr) {
                return AliasPreconditionStatus::overflow;
            }
            const auto lo = base_addr - neg_addr;
            const auto len = static_cast<std::uintptr_t>(total_bytes);
            if (len > kMaxAddr - lo) {
                return AliasPreconditionStatus::overflow;
            }
            out_begin = lo;
            out_bytes = total_bytes;
            return AliasPreconditionStatus::ok;
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE AliasPreconditionStatus check_nd_views_disjoint_ptr(
            const void* a_ptr,
            const std::size_t* a_shape,
            std::size_t a_shape_rank,
            const std::ptrdiff_t* a_strides,
            std::size_t a_strides_rank,
            std::size_t a_elem_size,
            const void* b_ptr,
            const std::size_t* b_shape,
            std::size_t b_shape_rank,
            const std::ptrdiff_t* b_strides,
            std::size_t b_strides_rank,
            std::size_t b_elem_size
        ) noexcept {
            std::uintptr_t a_beg = 0;
            std::size_t a_bytes = 0;
            const auto a_st = view_signed_byte_range_nd_checked_ptr(
                reinterpret_cast<std::uintptr_t>(a_ptr),
                a_shape, a_shape_rank, a_strides, a_strides_rank, a_elem_size, a_beg, a_bytes);
            if (a_st != AliasPreconditionStatus::ok) {
                return a_st;
            }
            std::uintptr_t b_beg = 0;
            std::size_t b_bytes = 0;
            const auto b_st = view_signed_byte_range_nd_checked_ptr(
                reinterpret_cast<std::uintptr_t>(b_ptr),
                b_shape, b_shape_rank, b_strides, b_strides_rank, b_elem_size, b_beg, b_bytes);
            if (b_st != AliasPreconditionStatus::ok) {
                return b_st;
            }
            return check_disjoint_range(a_beg, a_bytes, b_beg, b_bytes);
        }

        [[nodiscard]] KEISAN_LEAF_HOST_DEVICE_INLINE constexpr bool strided_span_byte_size_checked(
            std::size_t size,
            std::size_t stride,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (size == 0 || elem_size == 0) {
                out_bytes = 0;
                return true;
            }
            if (stride == 0) {
                out_bytes = elem_size;
                return true;
            }
            std::size_t span_off = 0;
            std::size_t span_elems = 0;
            if (!checked_size_mul(size - 1, stride, span_off) ||
                !checked_size_add(span_off, 1, span_elems) ||
                !checked_size_mul(span_elems, elem_size, out_bytes)) {
                return false;
            }
            return true;
        }

} // namespace keisan::detail
