#pragma once

// keisan/views/checks.hpp - View dimension, stride, and mdspan validation helpers.
// Pure noexcept, zero-allocation leaf kernels live in leaf_checks.hpp; this header
// re-includes leaf_checks.hpp and provides std::span/std::array wrappers plus
// optional <mdspan> feature detection for backwards compatibility.

#include "../kcore.hpp"
#include "../kmem.hpp"
#include "leaf_checks.hpp"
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

    namespace detail {

        [[nodiscard]] constexpr ViewCheckStatus check_nd_shape(
            std::span<const std::size_t> shape,
            std::size_t& out_numel
        ) noexcept {
            return check_nd_shape_ptr(shape.data(), shape.size(), out_numel);
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_offset_range_checked(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            NDOffsetRange& out_range
        ) noexcept {
            return compute_nd_offset_range_checked_ptr(
                shape.data(), shape.size(), strides.data(), strides.size(), out_range);
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_strides(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            return check_nd_strides_ptr(shape.data(), shape.size(), strides.data(), strides.size());
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_byte_span_checked(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::size_t elem_size,
            NDByteSpan& out_span
        ) noexcept {
            return compute_nd_byte_span_checked_ptr(
                shape.data(), shape.size(), strides.data(), strides.size(), elem_size, out_span);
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
            return compute_nd_alias_range_checked_ptr(
                base_addr, shape.data(), shape.size(), strides.data(), strides.size(), elem_size, out_range);
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_contiguous_strides_checked(
            std::span<const std::size_t> shape,
            std::span<std::ptrdiff_t> out_strides,
            std::size_t& out_size
        ) noexcept {
            return compute_nd_contiguous_strides_checked_ptr(
                shape.data(), shape.size(), out_strides.data(), out_strides.size(), out_size);
        }

        template<std::size_t N>
        [[nodiscard]] constexpr ViewCheckStatus compute_nd_contiguous_strides_checked(
            const std::array<std::size_t, N>& shape,
            std::array<std::ptrdiff_t, N>& out_strides,
            std::size_t& out_size
        ) noexcept {
            return compute_nd_contiguous_strides_checked_ptr(
                shape.data(), shape.size(), out_strides.data(), out_strides.size(), out_size);
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_permutation(
            std::span<const std::size_t> perm,
            std::size_t rank
        ) noexcept {
            return check_nd_permutation_ptr(perm.data(), perm.size(), rank);
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_row_major_contiguous(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            return check_nd_row_major_contiguous_ptr(
                shape.data(), shape.size(), strides.data(), strides.size());
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_reshape(
            std::span<const std::size_t> old_shape,
            std::span<const std::ptrdiff_t> old_strides,
            std::span<const std::size_t> new_shape,
            std::size_t& out_numel
        ) noexcept {
            return check_nd_reshape_ptr(
                old_shape.data(), old_shape.size(),
                old_strides.data(), old_strides.size(),
                new_shape.data(), new_shape.size(),
                out_numel);
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_squeeze_axis(
            std::span<const std::size_t> shape,
            std::size_t axis
        ) noexcept {
            return check_nd_squeeze_axis_ptr(shape.data(), shape.size(), axis);
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_strides_to_mdspan(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::span<std::size_t> out_strides
        ) noexcept {
            return check_nd_strides_to_mdspan_ptr(
                shape.data(), shape.size(),
                strides.data(), strides.size(),
                out_strides.data(), out_strides.size());
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_linear_offset_checked(
            std::span<const std::size_t> idx,
            std::span<const std::ptrdiff_t> strides,
            std::ptrdiff_t& out_offset
        ) noexcept {
            return compute_nd_linear_offset_checked_ptr(
                idx.data(), idx.size(), strides.data(), strides.size(), out_offset);
        }

        [[nodiscard]] constexpr ViewCheckStatus check_nd_broadcast_shape(
            std::span<const std::size_t> src_shape,
            std::span<const std::size_t> dst_shape
        ) noexcept {
            return check_nd_broadcast_shape_ptr(
                src_shape.data(), src_shape.size(), dst_shape.data(), dst_shape.size());
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_common_broadcast_shape_checked(
            std::span<const std::size_t> shape_a,
            std::span<const std::size_t> shape_b,
            std::span<std::size_t> out_shape,
            std::size_t& out_numel
        ) noexcept {
            return compute_nd_common_broadcast_shape_checked_ptr(
                shape_a.data(), shape_a.size(),
                shape_b.data(), shape_b.size(),
                out_shape.data(), out_shape.size(),
                out_numel);
        }

        [[nodiscard]] constexpr ViewCheckStatus compute_nd_broadcast_strides_checked(
            std::span<const std::size_t> src_shape,
            std::span<const std::ptrdiff_t> src_strides,
            std::span<const std::size_t> dst_shape,
            std::span<std::ptrdiff_t> out_strides,
            std::size_t& out_numel
        ) noexcept {
            return compute_nd_broadcast_strides_checked_ptr(
                src_shape.data(), src_shape.size(),
                src_strides.data(), src_strides.size(),
                dst_shape.data(), dst_shape.size(),
                out_strides.data(), out_strides.size(),
                out_numel);
        }

        [[nodiscard]] constexpr bool has_nd_zero_stride_on_multi_extent(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            return has_nd_zero_stride_on_multi_extent_ptr(
                shape.data(), shape.size(), strides.data(), strides.size());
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
