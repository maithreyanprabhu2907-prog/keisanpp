#pragma once

/*
 * keisan/views.hpp
 *
 * Lightweight, non-owning, zero-allocation 2D/3D views and optional std::mdspan
 * interoperability for keisan++.
 *
 * Layout conventions:
 *   - MatrixView<T>   : Row-major (row_stride >= cols, unit column stride).
 *                       Element (r, c) is at data[r * row_stride + c].
 *   - TensorView3D<T> : X-fastest, Z-slowest (unit X stride, stride_y >= nx, stride_z >= nx * ny).
 *                       Element (x, y, z) is at data[x + y * stride_y + z * stride_z].
 */

#include "kcore.hpp"
#include "kmem.hpp"
#include "ktensor.hpp"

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

        [[nodiscard]] constexpr ViewCheckStatus check_tensor3d_mdspan_strides(
            std::size_t nx, std::size_t ny, std::size_t nz,
            std::size_t stride_x, std::size_t stride_y, std::size_t stride_z
        ) noexcept {
            constexpr std::size_t max_sz = std::numeric_limits<std::size_t>::max();
            if (nx > 0 && ny > 0 && nz > 0 && stride_x != 1) {
                return ViewCheckStatus::invalid_stride;
            }
            if (ny > 1 && stride_y < nx) {
                return ViewCheckStatus::invalid_stride;
            }
            if (ny > 0 && stride_y > max_sz / ny) {
                return ViewCheckStatus::overflow;
            }
            const std::size_t plane_stride = ny * stride_y;
            const std::size_t min_stride_z = (nx > plane_stride) ? nx : plane_stride;
            if (nz > 1 && stride_z < min_stride_z) {
                return ViewCheckStatus::invalid_stride;
            }
            if (nz > 0 && stride_z > max_sz / nz) {
                return ViewCheckStatus::overflow;
            }
            if (nx > 0 && ny > 0 && nz > 0) {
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

    // ============================================================================
    // MatrixView<T, Rows, Cols>
    // ============================================================================

    template<typename T, std::size_t Rows = std::dynamic_extent, std::size_t Cols = std::dynamic_extent>
    class MatrixView {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;
        using reference = T&;
        using const_reference = const T&;
        using pointer = T*;
        using const_pointer = const T*;

        static constexpr std::size_t static_rows = Rows;
        static constexpr std::size_t static_cols = Cols;
        static constexpr bool has_static_rows = (Rows != std::dynamic_extent);
        static constexpr bool has_static_cols = (Cols != std::dynamic_extent);
        static constexpr bool has_static_extents = has_static_rows && has_static_cols;

        constexpr MatrixView() noexcept = default;

        constexpr explicit MatrixView(T* data)
            requires (has_static_extents)
            : data_(data), rows_(Rows), cols_(Cols), row_stride_(Cols) {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_matrix_dimensions(Rows, Cols) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView dimensions overflow");
            }
            if (Rows != 0 && Cols != 0 && data == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView null data pointer for non-empty dimensions");
            }
#endif
            assert((Rows == 0 || Cols == 0 || data != nullptr) &&
                   "keisan: MatrixView null data pointer for non-empty dimensions");
        }

        template<std::size_t N>
            requires (has_static_extents && (N == std::dynamic_extent || N >= Rows * Cols))
        constexpr explicit MatrixView(std::span<T, N> buffer)
            : data_(buffer.data()), rows_(Rows), cols_(Cols), row_stride_(Cols) {
#if !defined(KEISAN_NO_CHECKS)
            if constexpr (N == std::dynamic_extent) {
                const detail::ViewCheckStatus st = detail::check_matrix_span_bounds(Rows, Cols, buffer.size());
                if (st == detail::ViewCheckStatus::overflow) {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView dimensions overflow");
                } else if (st == detail::ViewCheckStatus::size_too_small) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView span size smaller than Rows * Cols");
                }
            } else if (detail::check_matrix_dimensions(Rows, Cols) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView dimensions overflow");
            }
#endif
        }

        constexpr MatrixView(T* data, std::size_t rows, std::size_t cols)
            : data_(data), rows_(rows), cols_(cols), row_stride_(cols) {
#if !defined(KEISAN_NO_CHECKS)
            if ((Rows != std::dynamic_extent && rows != Rows) ||
                (Cols != std::dynamic_extent && cols != Cols)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView dynamic extents must match static extents");
            }
            if (rows != 0 && cols != 0 && data == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView null data pointer for non-empty dimensions");
            }
            if (detail::check_matrix_dimensions(rows, cols) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView dimensions overflow");
            }
#endif
            assert((rows == 0 || cols == 0 || data != nullptr) &&
                   "keisan: MatrixView null data pointer for non-empty dimensions");
            assert((Rows == std::dynamic_extent || rows == Rows) &&
                   "keisan: MatrixView dynamic rows must match static Rows");
            assert((Cols == std::dynamic_extent || cols == Cols) &&
                   "keisan: MatrixView dynamic cols must match static Cols");
        }

        constexpr MatrixView(T* data, std::size_t rows, std::size_t cols, std::size_t row_stride)
            : data_(data),
              rows_(rows),
              cols_(cols),
              row_stride_(detail::normalize_unit_stride(rows, row_stride, cols)) {
#if !defined(KEISAN_NO_CHECKS)
            if ((Rows != std::dynamic_extent && rows != Rows) ||
                (Cols != std::dynamic_extent && cols != Cols)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView dynamic extents must match static extents");
            }
            if (rows != 0 && cols != 0 && data == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView null data pointer for non-empty dimensions");
            }
            if (detail::check_matrix_dimensions(rows, cols) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView dimensions overflow");
            }
            const detail::ViewCheckStatus st = detail::check_matrix_strides(rows, cols, row_stride_);
            if (st == detail::ViewCheckStatus::overflow) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView strided span overflow");
            } else if (st != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView row_stride must be >= cols");
            }
#endif
            assert((rows == 0 || cols == 0 || data != nullptr) &&
                   "keisan: MatrixView null data pointer for non-empty dimensions");
            assert((rows <= 1 || row_stride_ >= cols) &&
                   "keisan: MatrixView row_stride must be >= cols");
            assert((Rows == std::dynamic_extent || rows == Rows) &&
                   "keisan: MatrixView dynamic rows must match static Rows");
            assert((Cols == std::dynamic_extent || cols == Cols) &&
                   "keisan: MatrixView dynamic cols must match static Cols");
        }

        template<std::size_t N = std::dynamic_extent>
        constexpr MatrixView(std::span<T, N> buffer, std::size_t rows, std::size_t cols)
            : data_(buffer.data()), rows_(rows), cols_(cols), row_stride_(cols) {
            assert((Rows == std::dynamic_extent || rows == Rows) &&
                   "keisan: MatrixView dynamic rows must match static Rows");
            assert((Cols == std::dynamic_extent || cols == Cols) &&
                   "keisan: MatrixView dynamic cols must match static Cols");
#if !defined(KEISAN_NO_CHECKS)
            if ((Rows != std::dynamic_extent && rows != Rows) ||
                (Cols != std::dynamic_extent && cols != Cols)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView dynamic extents must match static extents");
            }
            const detail::ViewCheckStatus st = detail::check_matrix_span_bounds(rows, cols, buffer.size());
            if (st == detail::ViewCheckStatus::overflow) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView dimensions overflow");
            } else if (st == detail::ViewCheckStatus::size_too_small) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView span size smaller than rows * cols");
            }
#endif
        }

        // Implicit conversion from MatrixView<U, OtherRows, OtherCols> (const qualification and static->dynamic)
        template<typename U, std::size_t OtherRows, std::size_t OtherCols>
            requires (
                (std::is_same_v<T, U> || (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)) &&
                !(std::is_same_v<T, U> && Rows == OtherRows && Cols == OtherCols) &&
                (Rows == std::dynamic_extent || Rows == OtherRows) &&
                (Cols == std::dynamic_extent || Cols == OtherCols)
            )
        constexpr MatrixView(const MatrixView<U, OtherRows, OtherCols>& other) noexcept
            : data_(other.data()), rows_(other.rows()), cols_(other.cols()), row_stride_(other.row_stride()) {}

#if defined(KEISAN_HAS_STD_MDSPAN)
        template<typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
            requires (Extents::rank() == 2 &&
                      std::is_convertible_v<typename AccessorPolicy::data_handle_type, T*> &&
                      (std::is_same_v<LayoutPolicy, std::layout_right> ||
                       std::is_same_v<LayoutPolicy, std::layout_stride>) &&
                      (Rows == std::dynamic_extent || Extents::static_extent(0) == std::dynamic_extent || Extents::static_extent(0) == Rows) &&
                      (Cols == std::dynamic_extent || Extents::static_extent(1) == std::dynamic_extent || Extents::static_extent(1) == Cols))
        constexpr MatrixView(const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>& m)
            : data_(m.data_handle()),
              rows_(m.extent(0)),
              cols_(m.extent(1)),
              row_stride_(detail::normalize_unit_stride(m.extent(0), m.stride(0), m.extent(1))) {
            assert((Rows == std::dynamic_extent || rows_ == Rows) &&
                   "keisan: MatrixView mdspan rows must match static Rows");
            assert((Cols == std::dynamic_extent || cols_ == Cols) &&
                   "keisan: MatrixView mdspan cols must match static Cols");
            assert((rows_ == 0 || cols_ == 0 || data_ != nullptr) &&
                   "keisan: MatrixView mdspan null data pointer for non-empty dimensions");
#if !defined(KEISAN_NO_CHECKS)
            if ((Rows != std::dynamic_extent && rows_ != Rows) ||
                (Cols != std::dynamic_extent && cols_ != Cols)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView mdspan extents must match static extents");
            }
            if (rows_ != 0 && cols_ != 0 && data_ == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView mdspan null data pointer for non-empty dimensions");
            }
            const detail::ViewCheckStatus st = detail::check_matrix_mdspan_strides(rows_, cols_, row_stride_, m.stride(1));
            if (st == detail::ViewCheckStatus::overflow) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView mdspan strided span overflow");
            } else if (st != detail::ViewCheckStatus::ok) {
                if (rows_ > 0 && cols_ > 0 && m.stride(1) != 1) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView requires unit column stride from mdspan");
                } else {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView mdspan row_stride must be >= cols");
                }
            }
#endif
        }

        [[nodiscard]] constexpr auto to_mdspan() const noexcept {
            using extents_t = std::extents<std::size_t, Rows, Cols>;
            using mapping_t = std::layout_stride::mapping<extents_t>;
            return std::mdspan<T, extents_t, std::layout_stride>(
                data_,
                mapping_t(
                    extents_t(rows(), cols()),
                    std::array<std::size_t, 2>{(std::max<std::size_t>)(row_stride_, 1), 1}
                )
            );
        }
#endif

        [[nodiscard]] constexpr pointer data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::size_t rows() const noexcept {
            if constexpr (Rows != std::dynamic_extent) return Rows;
            else return rows_;
        }
        [[nodiscard]] constexpr std::size_t cols() const noexcept {
            if constexpr (Cols != std::dynamic_extent) return Cols;
            else return cols_;
        }
        [[nodiscard]] constexpr std::size_t row_stride() const noexcept { return row_stride_; }
        [[nodiscard]] constexpr std::size_t size() const {
#if !defined(KEISAN_NO_CHECKS)
            std::size_t total = 0;
            if (!detail::checked_size_mul(rows(), cols(), total)) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView size overflow");
                return 0;
            }
            return total;
#else
            return rows() * cols();
#endif
        }
        [[nodiscard]] constexpr bool empty() const noexcept { return rows() == 0 || cols() == 0; }
        [[nodiscard]] constexpr bool is_contiguous() const noexcept {
            return rows() <= 1 || row_stride_ == cols();
        }

        [[nodiscard]] constexpr reference operator()(std::size_t r, std::size_t c) const noexcept {
            assert(r < rows() && c < cols() && "keisan: MatrixView index out of bounds");
            return data_[r * row_stride_ + c];
        }

        [[nodiscard]] constexpr std::span<T, Cols> row(std::size_t r) const noexcept {
            assert(r < rows() && "keisan: MatrixView row index out of bounds");
            T* ptr = (cols() == 0 || data_ == nullptr) ? nullptr : (data_ + r * row_stride_);
            return std::span<T, Cols>(ptr, cols());
        }

        [[nodiscard]] constexpr StridedSpan<T> col(std::size_t c) const noexcept {
            assert(c < cols() && "keisan: MatrixView col index out of bounds");
            T* ptr = (rows() == 0 || data_ == nullptr) ? nullptr : (data_ + c);
            return StridedSpan<T>(ptr, rows(), row_stride_);
        }

        [[nodiscard]] constexpr MatrixView<T> subview(
            std::size_t row_offset,
            std::size_t col_offset,
            std::size_t num_rows,
            std::size_t num_cols
        ) const {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_matrix_subview(rows(), cols(), row_offset, col_offset, num_rows, num_cols) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: MatrixView subview out of range");
            }
#endif
            T* ptr = (num_rows == 0 || num_cols == 0 || data_ == nullptr)
                ? nullptr
                : (data_ + row_offset * row_stride_ + col_offset);
            return MatrixView<T>(
                ptr,
                num_rows,
                num_cols,
                row_stride_
            );
        }

        [[nodiscard]] constexpr auto span() const {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_matrix_dimensions(rows(), cols()) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView span dimensions overflow");
            }
            if (!is_contiguous()) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: MatrixView::span() requires contiguous row-major storage");
            }
#endif
            if constexpr (has_static_extents) {
                return std::span<T, Rows * Cols>(data_, Rows * Cols);
            } else {
                return std::span<T>(data_, size());
            }
        }

    private:
        T* data_ = nullptr;
        std::size_t rows_ = (Rows != std::dynamic_extent) ? Rows : 0;
        std::size_t cols_ = (Cols != std::dynamic_extent) ? Cols : 0;
        std::size_t row_stride_ = (Cols != std::dynamic_extent) ? Cols : 0;
    };

#if defined(KEISAN_HAS_STD_MDSPAN)
    template<typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
    MatrixView(const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>&)
        -> MatrixView<
            std::remove_pointer_t<typename AccessorPolicy::data_handle_type>,
            Extents::static_extent(0),
            Extents::static_extent(1)
        >;
#endif

    // ============================================================================
    // TensorView3D<T, Nx, Ny, Nz> (x-fastest, z-slowest)
    // ============================================================================

    template<typename T,
             std::size_t Nx = std::dynamic_extent,
             std::size_t Ny = std::dynamic_extent,
             std::size_t Nz = std::dynamic_extent>
    class TensorView3D {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;
        using reference = T&;
        using const_reference = const T&;
        using pointer = T*;
        using const_pointer = const T*;

        static constexpr std::size_t static_nx = Nx;
        static constexpr std::size_t static_ny = Ny;
        static constexpr std::size_t static_nz = Nz;
        static constexpr bool has_static_nx = (Nx != std::dynamic_extent);
        static constexpr bool has_static_ny = (Ny != std::dynamic_extent);
        static constexpr bool has_static_nz = (Nz != std::dynamic_extent);
        static constexpr bool has_static_extents = has_static_nx && has_static_ny && has_static_nz;

        constexpr TensorView3D() noexcept = default;

        constexpr explicit TensorView3D(T* data)
            requires (has_static_extents)
            : data_(data), nx_(Nx), ny_(Ny), nz_(Nz), stride_y_(Nx), stride_z_(Nx * Ny) {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_tensor3d_plane_dims(Nx, Ny) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            }
            std::size_t total = 0;
            if (!detail::checked_tensor_elements(Nx, Ny, Nz, total)) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            }
            if (Nx != 0 && Ny != 0 && Nz != 0 && data == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D null data pointer for non-empty dimensions");
            }
#endif
            assert((Nx == 0 || Ny == 0 || Nz == 0 || data != nullptr) &&
                   "keisan: TensorView3D null data pointer for non-empty dimensions");
        }

        template<std::size_t N>
            requires (has_static_extents && (N == std::dynamic_extent || N >= Nx * Ny * Nz))
        constexpr explicit TensorView3D(std::span<T, N> buffer)
            : data_(buffer.data()), nx_(Nx), ny_(Ny), nz_(Nz), stride_y_(Nx), stride_z_(Nx * Ny) {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_tensor3d_plane_dims(Nx, Ny) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            }
            const detail::ViewCheckStatus st = detail::check_tensor3d_span_bounds(Nx, Ny, Nz, buffer.size());
            if (st == detail::ViewCheckStatus::overflow) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            } else if (st == detail::ViewCheckStatus::size_too_small) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D span size smaller than Nx * Ny * Nz");
            }
#endif
        }

        constexpr TensorView3D(T* data, std::size_t nx, std::size_t ny, std::size_t nz)
            : data_(data), nx_(nx), ny_(ny), nz_(nz), stride_y_(nx), stride_z_(nx * ny) {
#if !defined(KEISAN_NO_CHECKS)
            if ((Nx != std::dynamic_extent && nx != Nx) ||
                (Ny != std::dynamic_extent && ny != Ny) ||
                (Nz != std::dynamic_extent && nz != Nz)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D dynamic extents must match static extents");
            }
            if (nx != 0 && ny != 0 && nz != 0 && data == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D null data pointer for non-empty dimensions");
            }
            if (detail::check_tensor3d_plane_dims(nx, ny) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            }
            std::size_t total = 0;
            if (!detail::checked_tensor_elements(nx, ny, nz, total)) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            }
#endif
            assert((nx == 0 || ny == 0 || nz == 0 || data != nullptr) &&
                   "keisan: TensorView3D null data pointer for non-empty dimensions");
            assert((Nx == std::dynamic_extent || nx == Nx) &&
                   "keisan: TensorView3D dynamic nx must match static Nx");
            assert((Ny == std::dynamic_extent || ny == Ny) &&
                   "keisan: TensorView3D dynamic ny must match static Ny");
            assert((Nz == std::dynamic_extent || nz == Nz) &&
                   "keisan: TensorView3D dynamic nz must match static Nz");
        }

        constexpr TensorView3D(
            T* data,
            std::size_t nx,
            std::size_t ny,
            std::size_t nz,
            std::size_t stride_y,
            std::size_t stride_z
        )
            : data_(data),
              nx_(nx),
              ny_(ny),
              nz_(nz),
              stride_y_(detail::normalize_unit_stride(ny, stride_y, nx)),
              stride_z_(detail::normalize_unit_stride(
                  nz, stride_z, detail::tensor3d_min_stride_z(nx, ny, stride_y_))) {
#if !defined(KEISAN_NO_CHECKS)
            if ((Nx != std::dynamic_extent && nx != Nx) ||
                (Ny != std::dynamic_extent && ny != Ny) ||
                (Nz != std::dynamic_extent && nz != Nz)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D dynamic extents must match static extents");
            }
            if (nx != 0 && ny != 0 && nz != 0 && data == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D null data pointer for non-empty dimensions");
            }
            if (detail::check_tensor3d_plane_dims(nx, ny) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            }
            std::size_t total = 0;
            if (!detail::checked_tensor_elements(nx, ny, nz, total)) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            }
            const detail::ViewCheckStatus st = detail::check_tensor3d_mdspan_strides(
                nx, ny, nz, 1, stride_y_, stride_z_
            );
            if (st == detail::ViewCheckStatus::overflow) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D stride span overflow");
            } else if (st != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument,
                    "keisan: TensorView3D strides must satisfy stride_y >= nx and stride_z >= max(nx, ny * stride_y)");
            }
#endif
            assert((nx == 0 || ny == 0 || nz == 0 || data != nullptr) &&
                   "keisan: TensorView3D null data pointer for non-empty dimensions");
            assert((ny <= 1 || stride_y_ >= nx) &&
                   "keisan: TensorView3D stride_y must be >= nx");
            assert((nz <= 1 || stride_z_ >= detail::tensor3d_min_stride_z(nx, ny, stride_y_)) &&
                   "keisan: TensorView3D stride_z must be >= max(nx, ny * stride_y)");
            assert((Nx == std::dynamic_extent || nx == Nx) &&
                   "keisan: TensorView3D dynamic nx must match static Nx");
            assert((Ny == std::dynamic_extent || ny == Ny) &&
                   "keisan: TensorView3D dynamic ny must match static Ny");
            assert((Nz == std::dynamic_extent || nz == Nz) &&
                   "keisan: TensorView3D dynamic nz must match static Nz");
        }

        template<std::size_t N = std::dynamic_extent>
        constexpr TensorView3D(std::span<T, N> buffer, std::size_t nx, std::size_t ny, std::size_t nz)
            : data_(buffer.data()), nx_(nx), ny_(ny), nz_(nz), stride_y_(nx), stride_z_(nx * ny) {
            assert((Nx == std::dynamic_extent || nx == Nx) &&
                   "keisan: TensorView3D dynamic nx must match static Nx");
            assert((Ny == std::dynamic_extent || ny == Ny) &&
                   "keisan: TensorView3D dynamic ny must match static Ny");
            assert((Nz == std::dynamic_extent || nz == Nz) &&
                   "keisan: TensorView3D dynamic nz must match static Nz");
#if !defined(KEISAN_NO_CHECKS)
            if ((Nx != std::dynamic_extent && nx != Nx) ||
                (Ny != std::dynamic_extent && ny != Ny) ||
                (Nz != std::dynamic_extent && nz != Nz)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D dynamic extents must match static extents");
            }
            if (detail::check_tensor3d_plane_dims(nx, ny) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            }
            const detail::ViewCheckStatus st = detail::check_tensor3d_span_bounds(nx, ny, nz, buffer.size());
            if (st == detail::ViewCheckStatus::overflow) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
            } else if (st == detail::ViewCheckStatus::size_too_small) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D span size smaller than nx * ny * nz");
            }
#endif
        }

        // Implicit conversion from TensorView3D<U, OtherNx, OtherNy, OtherNz> (const qualification and static->dynamic)
        template<typename U, std::size_t OtherNx, std::size_t OtherNy, std::size_t OtherNz>
            requires (
                (std::is_same_v<T, U> || (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)) &&
                !(std::is_same_v<T, U> && Nx == OtherNx && Ny == OtherNy && Nz == OtherNz) &&
                (Nx == std::dynamic_extent || Nx == OtherNx) &&
                (Ny == std::dynamic_extent || Ny == OtherNy) &&
                (Nz == std::dynamic_extent || Nz == OtherNz)
            )
        constexpr TensorView3D(const TensorView3D<U, OtherNx, OtherNy, OtherNz>& other) noexcept
            : data_(other.data()),
              nx_(other.nx()),
              ny_(other.ny()),
              nz_(other.nz()),
              stride_y_(other.stride_y()),
              stride_z_(other.stride_z()) {}

#if defined(KEISAN_HAS_STD_MDSPAN)
        // Interop with std::mdspan in (z, y, x) row-major order (x-fastest, z-slowest)
        template<typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
            requires (Extents::rank() == 3 &&
                      std::is_convertible_v<typename AccessorPolicy::data_handle_type, T*> &&
                      (std::is_same_v<LayoutPolicy, std::layout_right> ||
                       std::is_same_v<LayoutPolicy, std::layout_stride>) &&
                      (Nz == std::dynamic_extent || Extents::static_extent(0) == std::dynamic_extent || Extents::static_extent(0) == Nz) &&
                      (Ny == std::dynamic_extent || Extents::static_extent(1) == std::dynamic_extent || Extents::static_extent(1) == Ny) &&
                      (Nx == std::dynamic_extent || Extents::static_extent(2) == std::dynamic_extent || Extents::static_extent(2) == Nx))
        constexpr TensorView3D(const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>& m)
            : data_(m.data_handle()),
              nx_(m.extent(2)),
              ny_(m.extent(1)),
              nz_(m.extent(0)),
              stride_y_(detail::normalize_unit_stride(m.extent(1), m.stride(1), m.extent(2))),
              stride_z_(detail::normalize_unit_stride(
                  m.extent(0),
                  m.stride(0),
                  detail::tensor3d_min_stride_z(m.extent(2), m.extent(1), stride_y_))) {
            assert((Nz == std::dynamic_extent || nz_ == Nz) &&
                   "keisan: TensorView3D mdspan nz must match static Nz");
            assert((Ny == std::dynamic_extent || ny_ == Ny) &&
                   "keisan: TensorView3D mdspan ny must match static Ny");
            assert((Nx == std::dynamic_extent || nx_ == Nx) &&
                   "keisan: TensorView3D mdspan nx must match static Nx");
            assert((nx_ == 0 || ny_ == 0 || nz_ == 0 || data_ != nullptr) &&
                   "keisan: TensorView3D mdspan null data pointer for non-empty dimensions");
#if !defined(KEISAN_NO_CHECKS)
            if ((Nz != std::dynamic_extent && nz_ != Nz) ||
                (Ny != std::dynamic_extent && ny_ != Ny) ||
                (Nx != std::dynamic_extent && nx_ != Nx)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D mdspan extents must match static extents");
            }
            if (nx_ != 0 && ny_ != 0 && nz_ != 0 && data_ == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D mdspan null data pointer for non-empty dimensions");
            }
            const detail::ViewCheckStatus st = detail::check_tensor3d_mdspan_strides(
                nx_, ny_, nz_, m.stride(2), stride_y_, stride_z_
            );
            if (st == detail::ViewCheckStatus::overflow) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D mdspan stride span overflow");
            } else if (st != detail::ViewCheckStatus::ok) {
                if (nx_ > 0 && ny_ > 0 && nz_ > 0 && m.stride(2) != 1) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D requires unit X stride from mdspan(z, y, x)");
                } else if (ny_ > 1 && stride_y_ < nx_) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D mdspan stride_y must be >= nx");
                } else {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D mdspan stride_z must be >= max(nx, ny * stride_y)");
                }
            }
#endif
        }

        // Returns a std::mdspan indexed as (z, y, x) so x is fastest and z is slowest
        [[nodiscard]] constexpr auto to_mdspan() const noexcept {
            using extents_t = std::extents<std::size_t, Nz, Ny, Nx>;
            using mapping_t = std::layout_stride::mapping<extents_t>;
            return std::mdspan<T, extents_t, std::layout_stride>(
                data_,
                mapping_t(
                    extents_t(nz(), ny(), nx()),
                    std::array<std::size_t, 3>{
                        (std::max<std::size_t>)(stride_z_, 1),
                        (std::max<std::size_t>)(stride_y_, 1),
                        1
                    }
                )
            );
        }
#endif

        [[nodiscard]] constexpr pointer data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::size_t nx() const noexcept {
            if constexpr (Nx != std::dynamic_extent) return Nx;
            else return nx_;
        }
        [[nodiscard]] constexpr std::size_t ny() const noexcept {
            if constexpr (Ny != std::dynamic_extent) return Ny;
            else return ny_;
        }
        [[nodiscard]] constexpr std::size_t nz() const noexcept {
            if constexpr (Nz != std::dynamic_extent) return Nz;
            else return nz_;
        }
        [[nodiscard]] constexpr std::size_t stride_y() const noexcept { return stride_y_; }
        [[nodiscard]] constexpr std::size_t stride_z() const noexcept { return stride_z_; }
        [[nodiscard]] constexpr std::size_t size() const {
#if !defined(KEISAN_NO_CHECKS)
            std::size_t total = 0;
            if (!detail::checked_tensor_elements(nx(), ny(), nz(), total)) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D size overflow");
                return 0;
            }
            return total;
#else
            return nx() * ny() * nz();
#endif
        }
        [[nodiscard]] constexpr bool empty() const noexcept { return nx() == 0 || ny() == 0 || nz() == 0; }
        [[nodiscard]] constexpr bool is_contiguous() const noexcept {
            if (!(ny() <= 1 || stride_y_ == nx())) return false;
            if (nz() <= 1) return true;
            std::size_t plane_elems = 0;
            if (!detail::checked_size_mul(nx(), ny(), plane_elems)) return false;
            return stride_z_ == plane_elems;
        }

        [[nodiscard]] constexpr reference operator()(std::size_t x, std::size_t y, std::size_t z) const noexcept {
            assert(x < nx() && y < ny() && z < nz() && "keisan: TensorView3D index out of bounds");
            return data_[x + y * stride_y_ + z * stride_z_];
        }

        [[nodiscard]] constexpr MatrixView<T, Ny, Nx> slice_z(std::size_t z) const noexcept {
            assert(z < nz() && "keisan: TensorView3D z-slice out of bounds");
            T* ptr = (nx() == 0 || ny() == 0 || data_ == nullptr) ? nullptr : (data_ + z * stride_z_);
            return MatrixView<T, Ny, Nx>(ptr, ny(), nx(), stride_y_);
        }

        [[nodiscard]] constexpr std::span<T, Nx> pencil_x(std::size_t y, std::size_t z) const noexcept {
            assert(y < ny() && z < nz() && "keisan: TensorView3D pencil_x index out of bounds");
            T* ptr = (nx() == 0 || data_ == nullptr) ? nullptr : (data_ + y * stride_y_ + z * stride_z_);
            return std::span<T, Nx>(ptr, nx());
        }

        [[nodiscard]] constexpr StridedSpan<T> pencil_y(std::size_t x, std::size_t z) const noexcept {
            assert(x < nx() && z < nz() && "keisan: TensorView3D pencil_y index out of bounds");
            T* ptr = (ny() == 0 || data_ == nullptr) ? nullptr : (data_ + x + z * stride_z_);
            return StridedSpan<T>(ptr, ny(), stride_y_);
        }

        [[nodiscard]] constexpr StridedSpan<T> pencil_z(std::size_t x, std::size_t y) const noexcept {
            assert(x < nx() && y < ny() && "keisan: TensorView3D pencil_z index out of bounds");
            T* ptr = (nz() == 0 || data_ == nullptr) ? nullptr : (data_ + x + y * stride_y_);
            return StridedSpan<T>(ptr, nz(), stride_z_);
        }

        [[nodiscard]] constexpr TensorView3D<T> subview(
            std::size_t x_offset,
            std::size_t y_offset,
            std::size_t z_offset,
            std::size_t sub_nx,
            std::size_t sub_ny,
            std::size_t sub_nz
        ) const {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_tensor3d_subview(
                    nx(), ny(), nz(), x_offset, y_offset, z_offset, sub_nx, sub_ny, sub_nz
                ) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: TensorView3D subview out of range");
            }
#endif
            T* ptr = (sub_nx == 0 || sub_ny == 0 || sub_nz == 0 || data_ == nullptr)
                ? nullptr
                : (data_ + x_offset + y_offset * stride_y_ + z_offset * stride_z_);
            return TensorView3D<T>(
                ptr,
                sub_nx,
                sub_ny,
                sub_nz,
                stride_y_,
                stride_z_
            );
        }

        [[nodiscard]] constexpr auto span() const {
#if !defined(KEISAN_NO_CHECKS)
            std::size_t total = 0;
            if (!detail::checked_tensor_elements(nx(), ny(), nz(), total)) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D span dimensions overflow");
            }
            if (!is_contiguous()) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: TensorView3D::span() requires contiguous storage");
            }
#endif
            if constexpr (has_static_extents) {
                return std::span<T, Nx * Ny * Nz>(data_, Nx * Ny * Nz);
            } else {
                return std::span<T>(data_, size());
            }
        }

    private:
        T* data_ = nullptr;
        std::size_t nx_ = (Nx != std::dynamic_extent) ? Nx : 0;
        std::size_t ny_ = (Ny != std::dynamic_extent) ? Ny : 0;
        std::size_t nz_ = (Nz != std::dynamic_extent) ? Nz : 0;
        std::size_t stride_y_ = (Nx != std::dynamic_extent) ? Nx : 0;
        std::size_t stride_z_ = (Nx != std::dynamic_extent && Ny != std::dynamic_extent) ? (Nx * Ny) : 0;
    };

#if defined(KEISAN_HAS_STD_MDSPAN)
    template<typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
    TensorView3D(const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>&)
        -> TensorView3D<
            std::remove_pointer_t<typename AccessorPolicy::data_handle_type>,
            Extents::static_extent(2),
            Extents::static_extent(1),
            Extents::static_extent(0)
        >;
#endif

    // ============================================================================
    // MatrixView overloads for matvec / matvec_transposed
    // ============================================================================

    namespace detail {
        template<typename T, std::size_t Rows, std::size_t Cols>
        KEISAN_HOST_DEVICE inline bool matrix_view_byte_span(
            MatrixView<T, Rows, Cols> view,
            std::size_t& out_bytes
        ) noexcept {
            if (view.empty()) {
                out_bytes = 0;
                return true;
            }
            const std::size_t rows = view.rows();
            const std::size_t cols = view.cols();
            const std::size_t rs = view.row_stride();
            std::size_t row_off = 0;
            if (rows > 1) {
                if (rs == 0 || !checked_size_mul(rows - 1, rs, row_off)) return false;
            }
            if (row_off > std::numeric_limits<std::size_t>::max() - cols) return false;
            std::size_t span_elems = 0;
            if (!checked_size_add(row_off, cols, span_elems)) return false;
            std::size_t bytes = 0;
            if (!checked_size_mul(span_elems, sizeof(T), bytes)) return false;
            out_bytes = bytes;
            return true;
        }

        template<typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void matvec_view_impl(
            MatrixView<MatT, MatRows, MatCols> matrix,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(MatRows == std::dynamic_extent || OutExt == std::dynamic_extent || MatRows == OutExt,
                          "keisan: matvec static output_vec extent mismatch with MatrixView rows");
            static_assert(MatCols == std::dynamic_extent || InExt == std::dynamic_extent || MatCols == InExt,
                          "keisan: matvec static input_vec extent mismatch with MatrixView cols");
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.cols(), "keisan: matvec input_vec size mismatch with matrix.cols()");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.rows(), "keisan: matvec output_vec size mismatch with matrix.rows()");
            if (matrix.empty()) return;

            constexpr std::size_t eff_rows = (MatRows != std::dynamic_extent) ? MatRows : OutExt;
            constexpr std::size_t eff_cols = (MatCols != std::dynamic_extent) ? MatCols : InExt;
            constexpr std::size_t static_rows = (eff_rows != std::dynamic_extent) ? eff_rows : 0;
            constexpr std::size_t static_cols = (eff_cols != std::dynamic_extent) ? eff_cols : 0;

            const std::size_t rows = (eff_rows != std::dynamic_extent) ? eff_rows : matrix.rows();
            const std::size_t cols = (eff_cols != std::dynamic_extent) ? eff_cols : matrix.cols();
            const MatT* A = matrix.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

            std::size_t mat_bytes = 0;
            if (!matrix_view_byte_span(matrix, mat_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView::matvec byte span overflow");
                return;
            }
            std::size_t x_bytes = 0;
            std::size_t y_bytes = 0;
            if (!checked_size_mul(cols, sizeof(VecInT), x_bytes) ||
                !checked_size_mul(rows, sizeof(VecOutT), y_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView::matvec operand byte size overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(x, x_bytes, y, y_bytes) ||
                               memory_ranges_overlap(A, mat_bytes, y, y_bytes);
            if (alias) {
                with_overlap_scratch<VecOutT, 128>(
                    rows,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: MatrixView::matvec aliasing scratch/buffer error",
                    [&](VecOutT* tmp) {
                        matvec_noalias<static_rows, static_cols>(A, x, tmp, rows, cols, matrix.row_stride());
                    },
                    [&](const VecOutT* tmp) {
                        for (std::size_t r = 0; r < rows; ++r) {
                            y[r] = tmp[r];
                        }
                    }
                );
                return;
            }
            matvec_noalias<static_rows, static_cols>(A, x, y, rows, cols, matrix.row_stride());
        }

        template<typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void matvec_transposed_view_impl(
            MatrixView<MatT, MatRows, MatCols> matrix,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(MatRows == std::dynamic_extent || InExt == std::dynamic_extent || MatRows == InExt,
                          "keisan: matvec_transposed static input_vec extent mismatch with MatrixView rows");
            static_assert(MatCols == std::dynamic_extent || OutExt == std::dynamic_extent || MatCols == OutExt,
                          "keisan: matvec_transposed static output_vec extent mismatch with MatrixView cols");
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.rows(), "keisan: matvec_transposed input_vec size mismatch with matrix.rows()");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.cols(), "keisan: matvec_transposed output_vec size mismatch with matrix.cols()");
            if (matrix.empty()) return;

            constexpr std::size_t eff_rows = (MatRows != std::dynamic_extent) ? MatRows : InExt;
            constexpr std::size_t eff_cols = (MatCols != std::dynamic_extent) ? MatCols : OutExt;
            constexpr std::size_t static_rows = (eff_rows != std::dynamic_extent) ? eff_rows : 0;
            constexpr std::size_t static_cols = (eff_cols != std::dynamic_extent) ? eff_cols : 0;

            const std::size_t rows = (eff_rows != std::dynamic_extent) ? eff_rows : matrix.rows();
            const std::size_t cols = (eff_cols != std::dynamic_extent) ? eff_cols : matrix.cols();
            const MatT* A = matrix.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

            std::size_t mat_bytes = 0;
            if (!matrix_view_byte_span(matrix, mat_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView::matvec_transposed byte span overflow");
                return;
            }
            std::size_t x_bytes = 0;
            std::size_t y_bytes = 0;
            if (!checked_size_mul(rows, sizeof(VecInT), x_bytes) ||
                !checked_size_mul(cols, sizeof(VecOutT), y_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView::matvec_transposed operand byte size overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(x, x_bytes, y, y_bytes) ||
                               memory_ranges_overlap(A, mat_bytes, y, y_bytes);
            if (alias) {
                with_overlap_scratch<VecOutT, 128>(
                    cols,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: MatrixView::matvec_transposed aliasing scratch/buffer error",
                    [&](VecOutT* tmp) {
                        matvec_transposed_noalias<static_rows, static_cols>(A, x, tmp, rows, cols, matrix.row_stride());
                    },
                    [&](const VecOutT* tmp) {
                        for (std::size_t c = 0; c < cols; ++c) {
                            y[c] = tmp[c];
                        }
                    }
                );
                return;
            }
            matvec_transposed_noalias<static_rows, static_cols>(A, x, y, rows, cols, matrix.row_stride());
        }
    } // namespace detail

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        std::span<VecOutT> scratch = {}
    ) {
        detail::matvec_view_impl(matrix, input_vec, output_vec, scratch);
    }

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    inline void matvec(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        WorkspaceArena& arena
    ) {
        detail::matvec_view_impl(matrix, input_vec, output_vec, arena);
    }

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec_transposed(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        std::span<VecOutT> scratch = {}
    ) {
        detail::matvec_transposed_view_impl(matrix, input_vec, output_vec, scratch);
    }

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    inline void matvec_transposed(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        WorkspaceArena& arena
    ) {
        detail::matvec_transposed_view_impl(matrix, input_vec, output_vec, arena);
    }

    // ============================================================================
    // TensorView3D overloads for contract_axis / contract_axis_batched
    // ============================================================================

    namespace detail {

        template<typename T, std::size_t Nx, std::size_t Ny, std::size_t Nz>
        KEISAN_HOST_DEVICE inline bool tensor_view_3d_byte_span(
            TensorView3D<T, Nx, Ny, Nz> view,
            std::size_t& out_bytes
        ) noexcept {
            if (view.empty()) {
                out_bytes = 0;
                return true;
            }
            const std::size_t nx = view.nx();
            const std::size_t ny = view.ny();
            const std::size_t nz = view.nz();
            const std::size_t sy = view.stride_y();
            const std::size_t sz = view.stride_z();
            std::size_t y_off = 0;
            std::size_t z_off = 0;
            if (ny > 1) {
                if (sy == 0 || !checked_size_mul(ny - 1, sy, y_off)) return false;
            }
            if (nz > 1) {
                if (sz == 0 || !checked_size_mul(nz - 1, sz, z_off)) return false;
            }
            std::size_t yz_off = 0;
            if (!checked_size_add(y_off, z_off, yz_off)) return false;
            std::size_t span_elems = 0;
            if (!checked_size_add(yz_off, nx, span_elems)) return false;
            std::size_t bytes = 0;
            if (!checked_size_mul(span_elems, sizeof(T), bytes)) return false;
            out_bytes = bytes;
            return true;
        }

        template<typename OutT, std::size_t Nx, std::size_t Ny, std::size_t Nz>
        KEISAN_HOST_DEVICE inline void copy_contiguous_to_tensor_view_3d(
            const OutT* src,
            TensorView3D<OutT, Nx, Ny, Nz> dst
        ) noexcept {
            const std::size_t nx = dst.nx();
            const std::size_t ny = dst.ny();
            const std::size_t nz = dst.nz();
            if (dst.is_contiguous()) {
                const std::size_t total = nx * ny * nz;
                OutT* dst_ptr = dst.data();
                for (std::size_t i = 0; i < total; ++i) {
                    dst_ptr[i] = src[i];
                }
                return;
            }
            for (std::size_t z = 0; z < nz; ++z) {
                for (std::size_t y = 0; y < ny; ++y) {
                    auto dst_p = dst.pencil_x(y, z);
                    const OutT* src_p = src + (y + z * ny) * nx;
                    for (std::size_t x = 0; x < nx; ++x) {
                        dst_p[x] = src_p[x];
                    }
                }
            }
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        KEISAN_HOST_DEVICE inline void contract_axis_view_noalias(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            TensorView3D<InT, InNx, InNy, InNz> in_tensor,
            TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            constexpr std::size_t eff_out_dim =
                (OutDim > 0) ? OutDim :
                ((MatRows != std::dynamic_extent) ? MatRows :
                 ((axis_idx == 0 && OutNx != std::dynamic_extent) ? OutNx :
                  ((axis_idx == 1 && OutNy != std::dynamic_extent) ? OutNy :
                   ((axis_idx == 2 && OutNz != std::dynamic_extent) ? OutNz : 0))));
            constexpr std::size_t eff_in_dim =
                (InDim > 0) ? InDim :
                ((MatCols != std::dynamic_extent) ? MatCols :
                 ((axis_idx == 0 && InNx != std::dynamic_extent) ? InNx :
                  ((axis_idx == 1 && InNy != std::dynamic_extent) ? InNy :
                   ((axis_idx == 2 && InNz != std::dynamic_extent) ? InNz : 0))));
            constexpr std::size_t static_nx =
                (axis_idx == 0) ? eff_in_dim :
                ((InNx != std::dynamic_extent) ? InNx : ((OutNx != std::dynamic_extent) ? OutNx : 0));
            constexpr std::size_t static_ny =
                (axis_idx == 1) ? eff_in_dim :
                ((InNy != std::dynamic_extent) ? InNy : ((OutNy != std::dynamic_extent) ? OutNy : 0));
            constexpr std::size_t static_nz =
                (axis_idx == 2) ? eff_in_dim :
                ((InNz != std::dynamic_extent) ? InNz : ((OutNz != std::dynamic_extent) ? OutNz : 0));

            const std::size_t out_dim = (eff_out_dim > 0) ? eff_out_dim : op_matrix.rows();
            const std::size_t in_dim = (eff_in_dim > 0) ? eff_in_dim : op_matrix.cols();

            if constexpr (std::is_same_v<std::remove_const_t<InT>, OutT>) {
                if (op_matrix.is_contiguous() && in_tensor.is_contiguous() && out_tensor.is_contiguous()) {
                    contract_axis_rect_noalias<AxisDir, eff_out_dim, eff_in_dim, static_nx, static_ny, static_nz>(
                        op_matrix.data(),
                        in_tensor.data(),
                        out_tensor.data(),
                        out_dim,
                        in_tensor.nx(),
                        in_tensor.ny(),
                        in_tensor.nz()
                    );
                    return;
                }
            }

            if constexpr (axis_idx == 0) {
                for (std::size_t z = 0; z < in_tensor.nz(); ++z) {
                    for (std::size_t y = 0; y < in_tensor.ny(); ++y) {
                        const auto in_p = in_tensor.pencil_x(y, z);
                        auto out_p = out_tensor.pencil_x(y, z);
                        for (std::size_t i = 0; i < out_dim; ++i) {
                            const auto row_m = op_matrix.row(i);
                            OutT acc{0};
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t j = 0; j < in_dim; ++j) {
                                acc += static_cast<OutT>(row_m[j]) * static_cast<OutT>(in_p[j]);
                            }
                            out_p[i] = acc;
                        }
                    }
                }
            } else if constexpr (axis_idx == 1) {
                const std::size_t nx = in_tensor.nx();
                for (std::size_t z = 0; z < in_tensor.nz(); ++z) {
                    for (std::size_t j = 0; j < out_dim; ++j) {
                        const auto row_m = op_matrix.row(j);
                        auto out_p = out_tensor.pencil_x(j, z);
                        const auto in_p0 = in_tensor.pencil_x(0, z);
                        const OutT w0 = static_cast<OutT>(row_m[0]);
                        KEISAN_PRAGMA_SIMD
                        for (std::size_t x = 0; x < nx; ++x) {
                            out_p[x] = w0 * static_cast<OutT>(in_p0[x]);
                        }
                        for (std::size_t q = 1; q < in_dim; ++q) {
                            const auto in_pq = in_tensor.pencil_x(q, z);
                            const OutT wq = static_cast<OutT>(row_m[q]);
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t x = 0; x < nx; ++x) {
                                out_p[x] += wq * static_cast<OutT>(in_pq[x]);
                            }
                        }
                    }
                }
            } else {
                const std::size_t nx = in_tensor.nx();
                const std::size_t ny = in_tensor.ny();
                for (std::size_t k = 0; k < out_dim; ++k) {
                    const auto row_m = op_matrix.row(k);
                    const OutT w0 = static_cast<OutT>(row_m[0]);
                    for (std::size_t y = 0; y < ny; ++y) {
                        auto out_p = out_tensor.pencil_x(y, k);
                        const auto in_p0 = in_tensor.pencil_x(y, 0);
                        KEISAN_PRAGMA_SIMD
                        for (std::size_t x = 0; x < nx; ++x) {
                            out_p[x] = w0 * static_cast<OutT>(in_p0[x]);
                        }
                    }
                    for (std::size_t r = 1; r < in_dim; ++r) {
                        const OutT wr = static_cast<OutT>(row_m[r]);
                        for (std::size_t y = 0; y < ny; ++y) {
                            auto out_p = out_tensor.pencil_x(y, k);
                            const auto in_pr = in_tensor.pencil_x(y, r);
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t x = 0; x < nx; ++x) {
                                out_p[x] += wr * static_cast<OutT>(in_pr[x]);
                            }
                        }
                    }
                }
            }
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        KEISAN_HOST_DEVICE inline void validate_contract_axis_dims(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            TensorView3D<InT, InNx, InNy, InNz> in_tensor,
            TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor
        ) {
#if defined(KEISAN_NO_CHECKS)
            (void)op_matrix;
            (void)in_tensor;
            (void)out_tensor;
#else
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            static_assert(axis_idx <= 2, "keisan: contract_axis AxisDir must be 0 (X), 1 (Y), or 2 (Z)");

            if constexpr (OutDim > 0) {
                KEISAN_CHECK_SIZE_EQ(op_matrix.rows(), OutDim, "keisan: contract_axis op_matrix.rows() != OutDim");
            }
            if constexpr (InDim > 0) {
                KEISAN_CHECK_SIZE_EQ(op_matrix.cols(), InDim, "keisan: contract_axis op_matrix.cols() != InDim");
            }
            if constexpr (axis_idx == 0) {
                KEISAN_CHECK_SIZE_EQ(in_tensor.nx(), op_matrix.cols(), "keisan: contract_axis(X) in_tensor.nx() != op_matrix.cols()");
                KEISAN_CHECK_SIZE_EQ(out_tensor.nx(), op_matrix.rows(), "keisan: contract_axis(X) out_tensor.nx() != op_matrix.rows()");
                KEISAN_CHECK_SIZE_EQ(in_tensor.ny(), out_tensor.ny(), "keisan: contract_axis(X) ny mismatch");
                KEISAN_CHECK_SIZE_EQ(in_tensor.nz(), out_tensor.nz(), "keisan: contract_axis(X) nz mismatch");
            } else if constexpr (axis_idx == 1) {
                KEISAN_CHECK_SIZE_EQ(in_tensor.ny(), op_matrix.cols(), "keisan: contract_axis(Y) in_tensor.ny() != op_matrix.cols()");
                KEISAN_CHECK_SIZE_EQ(out_tensor.ny(), op_matrix.rows(), "keisan: contract_axis(Y) out_tensor.ny() != op_matrix.rows()");
                KEISAN_CHECK_SIZE_EQ(in_tensor.nx(), out_tensor.nx(), "keisan: contract_axis(Y) nx mismatch");
                KEISAN_CHECK_SIZE_EQ(in_tensor.nz(), out_tensor.nz(), "keisan: contract_axis(Y) nz mismatch");
            } else {
                KEISAN_CHECK_SIZE_EQ(in_tensor.nz(), op_matrix.cols(), "keisan: contract_axis(Z) in_tensor.nz() != op_matrix.cols()");
                KEISAN_CHECK_SIZE_EQ(out_tensor.nz(), op_matrix.rows(), "keisan: contract_axis(Z) out_tensor.nz() != op_matrix.rows()");
                KEISAN_CHECK_SIZE_EQ(in_tensor.nx(), out_tensor.nx(), "keisan: contract_axis(Z) nx mismatch");
                KEISAN_CHECK_SIZE_EQ(in_tensor.ny(), out_tensor.ny(), "keisan: contract_axis(Z) ny mismatch");
            }
#endif
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void contract_axis_view_impl(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            TensorView3D<InT, InNx, InNy, InNz> in_tensor,
            TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor,
            ScratchOrArena&& scratch_or_arena
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            static_assert(axis_idx <= 2, "keisan: contract_axis AxisDir must be 0 (X), 1 (Y), or 2 (Z)");

            validate_contract_axis_dims<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor);

            if (in_tensor.empty() || out_tensor.empty() || op_matrix.empty()) return;

            const std::size_t out_nx = out_tensor.nx();
            const std::size_t out_ny = out_tensor.ny();
            const std::size_t out_nz = out_tensor.nz();
            std::size_t out_total = 0;
            if (!checked_tensor_elements(out_nx, out_ny, out_nz, out_total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D::contract_axis output dimensions overflow");
                return;
            }

            std::size_t op_bytes = 0, in_bytes = 0, out_bytes = 0;
            if (!matrix_view_byte_span(op_matrix, op_bytes) ||
                !tensor_view_3d_byte_span(in_tensor, in_bytes) ||
                !tensor_view_3d_byte_span(out_tensor, out_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D::contract_axis byte span overflow");
                return;
            }

            const bool aliased =
                memory_ranges_overlap(in_tensor.data(), in_bytes, out_tensor.data(), out_bytes) ||
                memory_ranges_overlap(op_matrix.data(), op_bytes, out_tensor.data(), out_bytes);
            if (aliased) {
                with_overlap_scratch<OutT, 1024>(
                    out_total,
                    scratch_or_arena,
                    "keisan: TensorView3D::contract_axis aliasing scratch/buffer error",
                    [&](OutT* buf) {
                        TensorView3D<OutT, OutNx, OutNy, OutNz> tmp_out(buf, out_nx, out_ny, out_nz);
                        contract_axis_view_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, tmp_out);
                    },
                    [&](const OutT* buf) {
                        copy_contiguous_to_tensor_view_3d(buf, out_tensor);
                    }
                );
                return;
            }

            contract_axis_view_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor);
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void contract_axis_batched_view_impl(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            std::span<const TensorView3D<InT, InNx, InNy, InNz>> in_tensors,
            std::span<TensorView3D<OutT, OutNx, OutNy, OutNz>> out_tensors,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(in_tensors.size(), out_tensors.size(), "keisan: contract_axis_batched view count mismatch");
            const std::size_t batch_size = in_tensors.size();
            for (std::size_t b = 0; b < batch_size; ++b) {
                validate_contract_axis_dims<AxisDir, OutDim, InDim>(op_matrix, in_tensors[b], out_tensors[b]);
            }
            if (batch_size == 0 || op_matrix.empty()) return;

            std::size_t op_bytes = 0;
            if (!matrix_view_byte_span(op_matrix, op_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched op_matrix byte span overflow");
                return;
            }

            std::size_t total_out = 0;
            bool cross_aliased = false;
            for (std::size_t b = 0; b < batch_size; ++b) {
                const auto& out_v = out_tensors[b];
                if (out_v.empty()) continue;
                std::size_t out_bytes = 0;
                if (!tensor_view_3d_byte_span(out_v, out_bytes)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched output byte span overflow");
                    return;
                }
                if (memory_ranges_overlap(op_matrix.data(), op_bytes, out_v.data(), out_bytes)) {
                    cross_aliased = true;
                }
                std::size_t elem = 0;
                if (!checked_tensor_elements(out_v.nx(), out_v.ny(), out_v.nz(), elem)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched output dimensions overflow");
                    return;
                }
                if (total_out > std::numeric_limits<std::size_t>::max() - elem) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched total_out overflow");
                    return;
                }
                total_out += elem;
            }

            if (!cross_aliased) {
                // O(batch_size) bounding check before any O(batch_size^2) cross-batch check
                bool has_in = false;
                bool has_out = false;
                std::uintptr_t min_in = 0;
                std::uintptr_t max_in = 0;
                std::uintptr_t min_out = 0;
                std::uintptr_t max_out = 0;
                for (std::size_t b = 0; b < batch_size; ++b) {
                    if (!in_tensors[b].empty()) {
                        std::size_t in_bytes = 0;
                        if (!tensor_view_3d_byte_span(in_tensors[b], in_bytes)) [[unlikely]] {
                            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched input byte span overflow");
                            return;
                        }
                        const auto p0 = reinterpret_cast<std::uintptr_t>(in_tensors[b].data());
                        const auto p1 = p0 + static_cast<std::uintptr_t>(in_bytes);
                        if (!has_in) {
                            min_in = p0;
                            max_in = p1;
                            has_in = true;
                        } else {
                            if (p0 < min_in) min_in = p0;
                            if (max_in < p1) max_in = p1;
                        }
                    }
                    if (!out_tensors[b].empty()) {
                        std::size_t out_bytes = 0;
                        (void)tensor_view_3d_byte_span(out_tensors[b], out_bytes);
                        const auto p0 = reinterpret_cast<std::uintptr_t>(out_tensors[b].data());
                        const auto p1 = p0 + static_cast<std::uintptr_t>(out_bytes);
                        if (!has_out) {
                            min_out = p0;
                            max_out = p1;
                            has_out = true;
                        } else {
                            if (p0 < min_out) min_out = p0;
                            if (max_out < p1) max_out = p1;
                        }
                    }
                }
                if (has_in && has_out && detail::addr_ranges_overlap(min_in, max_in, min_out, max_out)) {
                    for (std::size_t b = 0; b < batch_size && !cross_aliased; ++b) {
                        if (out_tensors[b].empty()) continue;
                        std::size_t out_bytes = 0;
                        (void)tensor_view_3d_byte_span(out_tensors[b], out_bytes);
                        for (std::size_t b2 = 0; b2 < batch_size; ++b2) {
                            if (b == b2 || in_tensors[b2].empty()) continue;
                            std::size_t in_bytes = 0;
                            (void)tensor_view_3d_byte_span(in_tensors[b2], in_bytes);
                            if (memory_ranges_overlap(in_tensors[b2].data(), in_bytes, out_tensors[b].data(), out_bytes)) {
                                cross_aliased = true;
                                break;
                            }
                        }
                    }
                }
            }

            if (cross_aliased) {
                with_overlap_scratch<OutT, 1024>(
                    total_out,
                    scratch_or_arena,
                    "keisan: contract_axis_batched aliasing scratch/buffer error",
                    [&](OutT* buf) {
                        std::size_t offset = 0;
                        for (std::size_t b = 0; b < batch_size; ++b) {
                            const auto& in_v = in_tensors[b];
                            const auto& out_v = out_tensors[b];
                            if (in_v.empty() || out_v.empty()) continue;
                            TensorView3D<OutT, OutNx, OutNy, OutNz> tmp_out(buf + offset, out_v.nx(), out_v.ny(), out_v.nz());
                            contract_axis_view_noalias<AxisDir, OutDim, InDim>(op_matrix, in_v, tmp_out);
                            offset += out_v.nx() * out_v.ny() * out_v.nz();
                        }
                    },
                    [&](const OutT* buf) {
                        std::size_t offset = 0;
                        for (std::size_t b = 0; b < batch_size; ++b) {
                            const auto& in_v = in_tensors[b];
                            const auto& out_v = out_tensors[b];
                            if (in_v.empty() || out_v.empty()) continue;
                            copy_contiguous_to_tensor_view_3d(buf + offset, out_v);
                            offset += out_v.nx() * out_v.ny() * out_v.nz();
                        }
                    }
                );
                return;
            }

            for (std::size_t b = 0; b < batch_size; ++b) {
                contract_axis_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensors[b], out_tensors[b], scratch_or_arena);
            }
        }
    } // namespace detail

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        TensorView3D<InT, InNx, InNy, InNz> in_tensor,
        TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor,
        std::span<OutT> scratch = {}
    ) {
        detail::contract_axis_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor, scratch);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    inline void contract_axis(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        TensorView3D<InT, InNx, InNy, InNz> in_tensor,
        TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor,
        WorkspaceArena& arena
    ) {
        detail::contract_axis_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor, arena);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        std::span<const TensorView3D<InT, InNx, InNy, InNz>> in_tensors,
        std::span<TensorView3D<OutT, OutNx, OutNy, OutNz>> out_tensors,
        std::span<OutT> scratch = {}
    ) {
        detail::contract_axis_batched_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensors, out_tensors, scratch);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    inline void contract_axis_batched(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        std::span<const TensorView3D<InT, InNx, InNy, InNz>> in_tensors,
        std::span<TensorView3D<OutT, OutNx, OutNy, OutNz>> out_tensors,
        WorkspaceArena& arena
    ) {
        detail::contract_axis_batched_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensors, out_tensors, arena);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InExt,
             typename OutT, std::size_t OutExt>
        requires (!std::is_const_v<OutT> && std::is_same_v<std::remove_const_t<InT>, OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        std::span<InT, InExt> in_buffer,
        std::span<OutT, OutExt> out_buffer,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        std::size_t batch_size
    ) {
        if (batch_size == 0 || op_matrix.empty() || nx == 0 || ny == 0 || nz == 0) return;
#if !defined(KEISAN_NO_CHECKS)
        if (!op_matrix.is_contiguous()) {
            KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: contract_axis_batched flat-buffer overload requires contiguous op_matrix");
        }
#endif
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        constexpr std::size_t eff_out_dim = (OutDim > 0) ? OutDim : ((MatRows != std::dynamic_extent) ? MatRows : 0);
        constexpr std::size_t eff_in_dim = (InDim > 0) ? InDim : ((MatCols != std::dynamic_extent) ? MatCols : 0);
        [[maybe_unused]] const std::size_t in_axis_dim = (axis_idx == 0) ? nx : (axis_idx == 1 ? ny : nz);
        KEISAN_CHECK_SIZE_EQ(in_axis_dim, op_matrix.cols(), "keisan: contract_axis_batched flat-buffer input axis mismatch with op_matrix.cols()");
        const std::size_t out_dim = op_matrix.rows();
        const std::size_t out_nx = (axis_idx == 0) ? out_dim : nx;
        const std::size_t out_ny = (axis_idx == 1) ? out_dim : ny;
        const std::size_t out_nz = (axis_idx == 2) ? out_dim : nz;
        std::size_t in_elem = 0;
        std::size_t out_elem = 0;
        if (!detail::checked_tensor_elements(nx, ny, nz, in_elem) ||
            !detail::checked_tensor_elements(out_nx, out_ny, out_nz, out_elem)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched flat-buffer dimensions overflow");
            return;
        }
        if (batch_size > std::numeric_limits<std::size_t>::max() / in_elem ||
            batch_size > std::numeric_limits<std::size_t>::max() / out_elem) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched flat-buffer batch size overflow");
            return;
        }
        const std::size_t total_in = batch_size * in_elem;
        const std::size_t total_out = batch_size * out_elem;
        if (in_buffer.size() < total_in || out_buffer.size() < total_out) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_batched flat-buffer span size too small");
            return;
        }
        contract_axis_batched<AxisDir, eff_out_dim, eff_in_dim>(
            op_matrix.data(),
            in_buffer.data(),
            out_buffer.data(),
            out_dim,
            nx,
            ny,
            nz,
            batch_size
        );
    }

} // namespace keisan
