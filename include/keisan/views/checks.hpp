#pragma once

// keisan/views/checks.hpp - View dimension, stride, and mdspan validation helpers.

#include "../kcore.hpp"
#include "../kmem.hpp"
#include "../ktensor.hpp"
#include <algorithm>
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
        enum class ViewCheckStatus : unsigned char {
            ok = 0,
            overflow,
            size_too_small,
            out_of_range,
            invalid_stride,
            not_contiguous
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
    } // namespace detail

} // namespace keisan
