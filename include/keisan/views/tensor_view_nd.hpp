#pragma once

// keisan/views/tensor_view_nd.hpp
// Canonical arbitrary-rank non-owning strided tensor views (TensorViewND, DynTensorView).

#include "checks.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace keisan {

    // Forward declarations for explicit converting constructors from unit-stride fast-path views.
    template<typename T, std::size_t Rows = std::dynamic_extent, std::size_t Cols = std::dynamic_extent>
    class MatrixView;

    template<typename T,
             std::size_t Nx = std::dynamic_extent,
             std::size_t Ny = std::dynamic_extent,
             std::size_t Nz = std::dynamic_extent>
    class TensorView3D;

    // Non-owning arbitrary-rank strided tensor view (compile-time Rank, zero heap allocation).
    template<typename T, std::size_t Rank>
    class TensorViewND {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        static constexpr std::size_t rank_v = Rank;

        constexpr TensorViewND() noexcept = default;

        TensorViewND(T* data, const std::array<std::size_t, Rank>& shape)
            : data_(data), shape_(shape) {
            if (detail::compute_nd_contiguous_strides_checked(shape_, strides_, numel_) !=
                detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorViewND shape or stride overflow");
#endif
                numel_ = 0;
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_nd_data_pointer(data_, numel_) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorViewND null data pointer");
                return;
            }
#endif
        }

        TensorViewND(
            T* data,
            const std::array<std::size_t, Rank>& shape,
            const std::array<std::ptrdiff_t, Rank>& strides
        ) : data_(data), shape_(shape), strides_(strides) {
            if (detail::check_nd_shape(std::span<const std::size_t>(shape_), numel_) !=
                detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorViewND shape overflow");
#endif
                numel_ = 0;
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_nd_strides(
                    std::span<const std::size_t>(shape_),
                    std::span<const std::ptrdiff_t>(strides_)
                ) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorViewND stride overflow");
                numel_ = 0;
                return;
            }
            if (detail::check_nd_data_pointer(data_, numel_) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorViewND null data pointer");
                return;
            }
#endif
        }

        // Implicit const conversion (TensorViewND<T, Rank> -> TensorViewND<const T, Rank>).
        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr TensorViewND(const TensorViewND<U, Rank>& other) noexcept
            : data_(other.data()), shape_(other.shape()), strides_(other.strides()), numel_(other.size()) {}

        // Explicit conversion from MatrixView<U, Rows, Cols> -> TensorViewND<T, 2>
        // Preserves extents (rows, cols) and strides (row_stride, 1) so nd(r, c) == mv(r, c).
        template<typename U, std::size_t Rows, std::size_t Cols>
            requires (Rank == 2 &&
                      (std::is_same_v<T, U> || (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)))
        explicit constexpr TensorViewND(const MatrixView<U, Rows, Cols>& mv) noexcept;

        // Explicit conversion from TensorView3D<U, Nx, Ny, Nz> -> TensorViewND<T, 3>
        // Preserves extents (nx, ny, nz) and strides (1, stride_y, stride_z) so nd(x, y, z) == tv(x, y, z).
        template<typename U, std::size_t Nx, std::size_t Ny, std::size_t Nz>
            requires (Rank == 3 &&
                      (std::is_same_v<T, U> || (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)))
        explicit constexpr TensorViewND(const TensorView3D<U, Nx, Ny, Nz>& tv) noexcept;

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr const std::array<std::size_t, Rank>& shape() const noexcept { return shape_; }
        [[nodiscard]] constexpr const std::array<std::ptrdiff_t, Rank>& strides() const noexcept { return strides_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept { return numel_; }
        [[nodiscard]] static constexpr std::size_t rank() noexcept { return Rank; }
        [[nodiscard]] constexpr std::size_t extent(std::size_t axis) const noexcept { return shape_[axis]; }
        [[nodiscard]] constexpr std::ptrdiff_t stride(std::size_t axis) const noexcept { return strides_[axis]; }

        template<typename... Indices>
            requires (sizeof...(Indices) == Rank && (std::is_convertible_v<Indices, std::size_t> && ...))
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T& operator()(Indices... indices) const noexcept {
            const std::array<std::size_t, Rank> idx{static_cast<std::size_t>(indices)...};
            return data_[detail::compute_nd_linear_offset<Rank>(idx, strides_)];
        }

    private:
        T* data_ = nullptr;
        std::array<std::size_t, Rank> shape_{};
        std::array<std::ptrdiff_t, Rank> strides_{};
        std::size_t numel_ = 0;
    };

    // Non-owning runtime-rank strided tensor view (zero heap allocation).
    template<typename T>
    class DynTensorView {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;

        constexpr DynTensorView() noexcept = default;

        DynTensorView(
            T* data,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) : data_(data), shape_(shape), strides_(strides) {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_nd_rank_match(shape.size(), strides.size()) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: DynTensorView shape/strides rank mismatch");
                return;
            }
#endif
            if (detail::check_nd_shape(shape_, numel_) != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: DynTensorView shape overflow");
#endif
                numel_ = 0;
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_nd_strides(shape_, strides_) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: DynTensorView stride overflow");
                numel_ = 0;
                return;
            }
            if (detail::check_nd_data_pointer(data_, numel_) != detail::ViewCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: DynTensorView null data pointer");
                return;
            }
#endif
        }

        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr DynTensorView(const DynTensorView<U>& other) noexcept
            : data_(other.data()), shape_(other.shape()), strides_(other.strides()), numel_(other.size()) {}

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::span<const std::size_t> shape() const noexcept { return shape_; }
        [[nodiscard]] constexpr std::span<const std::ptrdiff_t> strides() const noexcept { return strides_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept { return numel_; }
        [[nodiscard]] constexpr std::size_t rank() const noexcept { return shape_.size(); }

    private:
        T* data_ = nullptr;
        std::span<const std::size_t> shape_{};
        std::span<const std::ptrdiff_t> strides_{};
        std::size_t numel_ = 0;
    };

} // namespace keisan
