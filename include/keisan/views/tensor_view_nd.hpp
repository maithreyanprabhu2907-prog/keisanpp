#pragma once

// keisan/views/tensor_view_nd.hpp
// Canonical arbitrary-rank non-owning strided tensor views (TensorViewND, DynTensorView).

#include "checks.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace keisan {

    namespace detail {
        struct UncheckedViewTag {};

#if !defined(KEISAN_NO_CHECKS)
        inline void report_nd_view_error(ViewCheckStatus st, const char* msg) {
            if (st == ViewCheckStatus::overflow) {
                KEISAN_THROW_OR_ABORT(std::length_error, msg);
            } else if (st == ViewCheckStatus::out_of_range) {
                KEISAN_THROW_OR_ABORT(std::out_of_range, msg);
            } else if (st == ViewCheckStatus::not_contiguous) {
                KEISAN_THROW_OR_ABORT(std::logic_error, msg);
            } else {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, msg);
            }
        }
#endif
    } // namespace detail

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
        explicit constexpr TensorViewND(const MatrixView<U, Rows, Cols>& mv);

        // Explicit conversion from TensorView3D<U, Nx, Ny, Nz> -> TensorViewND<T, 3>
        // Preserves extents (nx, ny, nz) and strides (1, stride_y, stride_z) so nd(x, y, z) == tv(x, y, z).
        template<typename U, std::size_t Nx, std::size_t Ny, std::size_t Nz>
            requires (Rank == 3 &&
                      (std::is_same_v<T, U> || (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)))
        explicit constexpr TensorViewND(const TensorView3D<U, Nx, Ny, Nz>& tv);

#if defined(KEISAN_HAS_STD_MDSPAN)
        // Bidirectional C++23 std::mdspan interop (layout_right, layout_left, layout_stride).
        template<typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
            requires (Extents::rank() == Rank &&
                      std::is_convertible_v<typename AccessorPolicy::data_handle_type, T*> &&
                      (std::is_same_v<LayoutPolicy, std::layout_right> ||
                       std::is_same_v<LayoutPolicy, std::layout_left> ||
                       std::is_same_v<LayoutPolicy, std::layout_stride>))
        explicit constexpr TensorViewND(const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>& m)
            : data_(m.data_handle()) {
            for (std::size_t d = 0; d < Rank; ++d) {
                const auto est = detail::check_mdspan_extent_to_size(m.extent(d), shape_[d]);
                if (est != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                    detail::report_nd_view_error(est, "keisan: TensorViewND mdspan extent overflow");
#endif
                    data_ = nullptr;
                    shape_ = {};
                    strides_ = {};
                    numel_ = 0;
                    return;
                }
            }
            const auto sh_st = detail::check_nd_shape(std::span<const std::size_t>(shape_), numel_);
            if (sh_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(sh_st, "keisan: TensorViewND mdspan shape overflow");
#endif
                data_ = nullptr;
                shape_ = {};
                strides_ = {};
                numel_ = 0;
                return;
            }
            for (std::size_t d = 0; d < Rank; ++d) {
                const auto sst = detail::check_mdspan_stride_to_ptrdiff(m.stride(d), strides_[d]);
                if (sst != detail::ViewCheckStatus::ok) {
                    if (numel_ == 0) {
                        strides_[d] = 0;
                    } else {
#if !defined(KEISAN_NO_CHECKS)
                        detail::report_nd_view_error(sst, "keisan: TensorViewND mdspan stride overflow");
#endif
                        data_ = nullptr;
                        shape_ = {};
                        strides_ = {};
                        numel_ = 0;
                        return;
                    }
                }
            }
#if !defined(KEISAN_NO_CHECKS)
            const auto st_check = detail::check_nd_strides(
                std::span<const std::size_t>(shape_),
                std::span<const std::ptrdiff_t>(strides_)
            );
            if (st_check != detail::ViewCheckStatus::ok) {
                detail::report_nd_view_error(st_check, "keisan: TensorViewND mdspan stride span overflow");
                data_ = nullptr;
                shape_ = {};
                strides_ = {};
                numel_ = 0;
                return;
            }
            const auto ptr_check = detail::check_nd_data_pointer(data_, numel_);
            if (ptr_check != detail::ViewCheckStatus::ok) {
                detail::report_nd_view_error(ptr_check, "keisan: TensorViewND mdspan null data pointer");
                data_ = nullptr;
                shape_ = {};
                strides_ = {};
                numel_ = 0;
                return;
            }
#endif
        }

        template<typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
            requires (Extents::rank() == Rank &&
                      std::is_convertible_v<typename AccessorPolicy::data_handle_type, T*> &&
                      (std::is_same_v<LayoutPolicy, std::layout_right> ||
                       std::is_same_v<LayoutPolicy, std::layout_left> ||
                       std::is_same_v<LayoutPolicy, std::layout_stride>))
        [[nodiscard]] static constexpr TensorViewND from_mdspan(
            const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>& m
        ) {
            return TensorViewND(m);
        }

        [[nodiscard]] constexpr auto to_mdspan() const {
            using extents_t = std::dextents<std::size_t, Rank>;
            using mapping_t = std::layout_stride::mapping<extents_t>;
            std::array<std::size_t, Rank> md_strides{};
            const auto st = detail::check_nd_strides_to_mdspan(
                std::span<const std::size_t>(shape_),
                std::span<const std::ptrdiff_t>(strides_),
                std::span<std::size_t>(md_strides)
            );
            if (st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(st, "keisan: TensorViewND negative stride cannot convert to std::mdspan");
#endif
                return std::mdspan<T, extents_t, std::layout_stride>(
                    nullptr,
                    mapping_t(extents_t{}, std::array<std::size_t, Rank>{})
                );
            }
            return std::mdspan<T, extents_t, std::layout_stride>(
                data_,
                mapping_t(extents_t(shape_), md_strides)
            );
        }
#endif

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr const std::array<std::size_t, Rank>& shape() const noexcept { return shape_; }
        [[nodiscard]] constexpr const std::array<std::ptrdiff_t, Rank>& strides() const noexcept { return strides_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept { return numel_; }
        [[nodiscard]] constexpr bool empty() const noexcept { return numel_ == 0; }
        [[nodiscard]] static constexpr std::size_t rank() noexcept { return Rank; }
        [[nodiscard]] constexpr std::size_t extent(std::size_t axis) const noexcept { return shape_[axis]; }
        [[nodiscard]] constexpr std::ptrdiff_t stride(std::size_t axis) const noexcept { return strides_[axis]; }

        [[nodiscard]] constexpr bool is_contiguous() const noexcept {
            return detail::check_nd_row_major_contiguous(
                std::span<const std::size_t>(shape_),
                std::span<const std::ptrdiff_t>(strides_)
            ) == detail::ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr detail::ViewCheckStatus offset_range(NDOffsetRange& out_range) const noexcept {
            return detail::compute_nd_offset_range_checked(
                std::span<const std::size_t>(shape_),
                std::span<const std::ptrdiff_t>(strides_),
                out_range
            );
        }

        [[nodiscard]] constexpr detail::ViewCheckStatus alias_byte_span(NDByteSpan& out_span) const noexcept {
            return detail::compute_nd_byte_span_checked(
                std::span<const std::size_t>(shape_),
                std::span<const std::ptrdiff_t>(strides_),
                sizeof(value_type),
                out_span
            );
        }

        [[nodiscard]] inline detail::ViewCheckStatus alias_range(NDAliasRange& out_range) const noexcept {
            return detail::compute_nd_alias_range_checked(
                reinterpret_cast<std::uintptr_t>(data_),
                std::span<const std::size_t>(shape_),
                std::span<const std::ptrdiff_t>(strides_),
                sizeof(value_type),
                out_range
            );
        }

        // Zero-allocation strided view manipulation operations.

        [[nodiscard]] constexpr TensorViewND slice(
            std::size_t axis,
            std::size_t start,
            std::size_t stop,
            std::size_t step = 1
        ) const {
            const auto ax_st = detail::check_nd_axis(axis, Rank);
            if (ax_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(ax_st, "keisan: TensorViewND::slice invalid axis");
#endif
                return {};
            }
            if constexpr (Rank == 0) {
                return {};
            } else {
                std::size_t new_ext = 0;
                std::ptrdiff_t ptr_off = 0;
                std::ptrdiff_t new_stride = 0;
                const auto sl_st = detail::check_nd_slice_axis(
                    shape_[axis], start, stop, step, strides_[axis],
                    new_ext, ptr_off, new_stride
                );
                if (sl_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                    detail::report_nd_view_error(sl_st, "keisan: TensorViewND::slice invalid bounds, step, or overflow");
#endif
                    return {};
                }
                std::array<std::size_t, Rank> new_shape = shape_;
                std::array<std::ptrdiff_t, Rank> new_strides = strides_;
                new_shape[axis] = new_ext;
                new_strides[axis] = new_stride;
                std::size_t new_numel = 0;
                const auto sh_st = detail::check_nd_shape(std::span<const std::size_t>(new_shape), new_numel);
                if (sh_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                    detail::report_nd_view_error(sh_st, "keisan: TensorViewND::slice shape overflow");
#endif
                    return {};
                }
                T* new_data = (new_numel == 0 || numel_ == 0) ? data_ : (data_ + ptr_off);
                return TensorViewND(detail::UncheckedViewTag{}, new_data, new_shape, new_strides, new_numel);
            }
        }

        [[nodiscard]] constexpr TensorViewND reverse(std::size_t axis) const {
            const auto ax_st = detail::check_nd_axis(axis, Rank);
            if (ax_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(ax_st, "keisan: TensorViewND::reverse invalid axis");
#endif
                return {};
            }
            if constexpr (Rank == 0) {
                return {};
            } else {
                std::ptrdiff_t ptr_off = 0;
                std::ptrdiff_t new_stride = 0;
                const auto rv_st = detail::check_nd_reverse_axis(
                    shape_[axis], strides_[axis], ptr_off, new_stride
                );
                if (rv_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                    detail::report_nd_view_error(rv_st, "keisan: TensorViewND::reverse stride overflow");
#endif
                    return {};
                }
                std::array<std::ptrdiff_t, Rank> new_strides = strides_;
                new_strides[axis] = new_stride;
                T* new_data = (numel_ == 0) ? data_ : (data_ + ptr_off);
                return TensorViewND(detail::UncheckedViewTag{}, new_data, shape_, new_strides, numel_);
            }
        }

        [[nodiscard]] constexpr TensorViewND permute(const std::array<std::size_t, Rank>& perm) const {
            const auto pm_st = detail::check_nd_permutation(std::span<const std::size_t>(perm), Rank);
            if (pm_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(pm_st, "keisan: TensorViewND::permute invalid permutation");
#endif
                return {};
            }
            std::array<std::size_t, Rank> new_shape{};
            std::array<std::ptrdiff_t, Rank> new_strides{};
            for (std::size_t i = 0; i < Rank; ++i) {
                new_shape[i] = shape_[perm[i]];
                new_strides[i] = strides_[perm[i]];
            }
            return TensorViewND(detail::UncheckedViewTag{}, data_, new_shape, new_strides, numel_);
        }

        [[nodiscard]] constexpr TensorViewND transpose(std::size_t axis0, std::size_t axis1) const {
            const auto st0 = detail::check_nd_axis(axis0, Rank);
            const auto st1 = detail::check_nd_axis(axis1, Rank);
            if (st0 != detail::ViewCheckStatus::ok || st1 != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::invalid_axis, "keisan: TensorViewND::transpose invalid axis");
#endif
                return {};
            }
            std::array<std::size_t, Rank> perm{};
            for (std::size_t i = 0; i < Rank; ++i) {
                perm[i] = i;
            }
            if constexpr (Rank > 0) {
                std::swap(perm[axis0], perm[axis1]);
            }
            return permute(perm);
        }

        [[nodiscard]] constexpr TensorViewND transpose() const noexcept {
            std::array<std::size_t, Rank> new_shape{};
            std::array<std::ptrdiff_t, Rank> new_strides{};
            for (std::size_t i = 0; i < Rank; ++i) {
                new_shape[i] = shape_[Rank - 1 - i];
                new_strides[i] = strides_[Rank - 1 - i];
            }
            return TensorViewND(detail::UncheckedViewTag{}, data_, new_shape, new_strides, numel_);
        }

        template<std::size_t NewRank>
        [[nodiscard]] constexpr TensorViewND<T, NewRank> reshape(
            const std::array<std::size_t, NewRank>& new_shape
        ) const {
            std::size_t new_numel = 0;
            const auto rs_st = detail::check_nd_reshape(
                std::span<const std::size_t>(shape_),
                std::span<const std::ptrdiff_t>(strides_),
                std::span<const std::size_t>(new_shape),
                new_numel
            );
            if (rs_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(rs_st, "keisan: TensorViewND::reshape requires contiguous view and matching non-overflowing shape");
#endif
                return {};
            }
            std::array<std::ptrdiff_t, NewRank> new_strides{};
            const auto cs_st = detail::compute_nd_contiguous_strides_checked(new_shape, new_strides, new_numel);
            if (cs_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(cs_st, "keisan: TensorViewND::reshape stride overflow");
#endif
                return {};
            }
            return TensorViewND<T, NewRank>(detail::UncheckedViewTag{}, data_, new_shape, new_strides, new_numel);
        }

        [[nodiscard]] constexpr TensorViewND<T, Rank - 1> squeeze(std::size_t axis) const
            requires (Rank >= 1) {
            const auto sq_st = detail::check_nd_squeeze_axis(std::span<const std::size_t>(shape_), axis);
            if (sq_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(sq_st, "keisan: TensorViewND::squeeze requires valid axis with extent 1");
#endif
                return {};
            }
            std::array<std::size_t, Rank - 1> new_shape{};
            std::array<std::ptrdiff_t, Rank - 1> new_strides{};
            std::size_t out_i = 0;
            for (std::size_t d = 0; d < Rank; ++d) {
                if (d == axis) continue;
                new_shape[out_i] = shape_[d];
                new_strides[out_i] = strides_[d];
                ++out_i;
            }
            return TensorViewND<T, Rank - 1>(detail::UncheckedViewTag{}, data_, new_shape, new_strides, numel_);
        }

        [[nodiscard]] constexpr TensorViewND<T, Rank + 1> unsqueeze(std::size_t axis) const {
            const auto uq_st = detail::check_nd_unsqueeze_axis(Rank, axis);
            if (uq_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(uq_st, "keisan: TensorViewND::unsqueeze invalid axis");
#endif
                return {};
            }
            std::array<std::size_t, Rank + 1> new_shape{};
            std::array<std::ptrdiff_t, Rank + 1> new_strides{};
            std::size_t in_i = 0;
            for (std::size_t d = 0; d < Rank + 1; ++d) {
                if (d == axis) {
                    new_shape[d] = 1;
                    new_strides[d] = 1;
                } else {
                    new_shape[d] = shape_[in_i];
                    new_strides[d] = strides_[in_i];
                    ++in_i;
                }
            }
            return TensorViewND<T, Rank + 1>(detail::UncheckedViewTag{}, data_, new_shape, new_strides, numel_);
        }

        template<std::size_t NewRank>
            requires (NewRank >= Rank)
        [[nodiscard]] constexpr TensorViewND<std::add_const_t<T>, NewRank> broadcast_to(
            const std::array<std::size_t, NewRank>& target_shape
        ) const {
            std::array<std::ptrdiff_t, NewRank> new_strides{};
            std::size_t new_numel = 0;
            const auto bc_st = detail::compute_nd_broadcast_strides_checked(
                std::span<const std::size_t>(shape_),
                std::span<const std::ptrdiff_t>(strides_),
                std::span<const std::size_t>(target_shape),
                std::span<std::ptrdiff_t>(new_strides),
                new_numel
            );
            if (bc_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(bc_st, "keisan: TensorViewND::broadcast_to incompatible shape or overflow");
#endif
                return {};
            }
            return TensorViewND<std::add_const_t<T>, NewRank>(
                detail::UncheckedViewTag{}, data_, target_shape, new_strides, new_numel
            );
        }

        template<typename... Indices>
            requires (sizeof...(Indices) == Rank && (std::is_convertible_v<Indices, std::size_t> && ...))
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T& operator()(Indices... indices) const noexcept {
            const std::array<std::size_t, Rank> idx{static_cast<std::size_t>(indices)...};
            return data_[detail::compute_nd_linear_offset<Rank>(idx, strides_)];
        }

    private:
        template<typename U, std::size_t OtherRank>
        friend class TensorViewND;

        constexpr TensorViewND(
            detail::UncheckedViewTag,
            T* data,
            const std::array<std::size_t, Rank>& shape,
            const std::array<std::ptrdiff_t, Rank>& strides,
            std::size_t numel
        ) noexcept : data_(data), shape_(shape), strides_(strides), numel_(numel) {}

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

#if defined(KEISAN_HAS_STD_MDSPAN)
        // Bidirectional C++23 std::mdspan interop (caller-provided shape/strides storage; zero heap allocation).
        template<typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
            requires (std::is_convertible_v<typename AccessorPolicy::data_handle_type, T*> &&
                      (std::is_same_v<LayoutPolicy, std::layout_right> ||
                       std::is_same_v<LayoutPolicy, std::layout_left> ||
                       std::is_same_v<LayoutPolicy, std::layout_stride>))
        [[nodiscard]] static constexpr DynTensorView from_mdspan(
            const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>& m,
            std::span<std::size_t> out_shape,
            std::span<std::ptrdiff_t> out_strides
        ) {
            constexpr std::size_t R = Extents::rank();
            if (out_shape.size() < R || out_strides.size() < R) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::from_mdspan output span too small");
#endif
                return {};
            }
            auto sh = out_shape.first(R);
            auto st = out_strides.first(R);
            for (std::size_t d = 0; d < R; ++d) {
                const auto est = detail::check_mdspan_extent_to_size(m.extent(d), sh[d]);
                if (est != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                    detail::report_nd_view_error(est, "keisan: DynTensorView::from_mdspan extent overflow");
#endif
                    return {};
                }
            }
            std::size_t numel = 0;
            const auto sh_st = detail::check_nd_shape(sh, numel);
            if (sh_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(sh_st, "keisan: DynTensorView::from_mdspan shape overflow");
#endif
                return {};
            }
            for (std::size_t d = 0; d < R; ++d) {
                const auto sst = detail::check_mdspan_stride_to_ptrdiff(m.stride(d), st[d]);
                if (sst != detail::ViewCheckStatus::ok) {
                    if (numel == 0) {
                        st[d] = 0;
                    } else {
#if !defined(KEISAN_NO_CHECKS)
                        detail::report_nd_view_error(sst, "keisan: DynTensorView::from_mdspan stride overflow");
#endif
                        return {};
                    }
                }
            }
#if !defined(KEISAN_NO_CHECKS)
            const auto st_check = detail::check_nd_strides(sh, st);
            if (st_check != detail::ViewCheckStatus::ok) {
                detail::report_nd_view_error(st_check, "keisan: DynTensorView::from_mdspan stride span overflow");
                return {};
            }
            const auto ptr_check = detail::check_nd_data_pointer(m.data_handle(), numel);
            if (ptr_check != detail::ViewCheckStatus::ok) {
                detail::report_nd_view_error(ptr_check, "keisan: DynTensorView::from_mdspan null data pointer");
                return {};
            }
#endif
            return DynTensorView(detail::UncheckedViewTag{}, m.data_handle(), sh, st, numel);
        }

        template<std::size_t Rank>
        [[nodiscard]] constexpr auto to_mdspan() const {
            using extents_t = std::dextents<std::size_t, Rank>;
            using mapping_t = std::layout_stride::mapping<extents_t>;
            if (shape_.size() != Rank) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::rank_mismatch, "keisan: DynTensorView::to_mdspan rank mismatch");
#endif
                return std::mdspan<T, extents_t, std::layout_stride>(
                    nullptr,
                    mapping_t(extents_t{}, std::array<std::size_t, Rank>{})
                );
            }
            std::array<std::size_t, Rank> md_ext{};
            std::array<std::size_t, Rank> md_strides{};
            for (std::size_t d = 0; d < Rank; ++d) {
                md_ext[d] = shape_[d];
            }
            const auto st = detail::check_nd_strides_to_mdspan(
                shape_, strides_, std::span<std::size_t>(md_strides)
            );
            if (st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(st, "keisan: DynTensorView negative stride cannot convert to std::mdspan");
#endif
                return std::mdspan<T, extents_t, std::layout_stride>(
                    nullptr,
                    mapping_t(extents_t{}, std::array<std::size_t, Rank>{})
                );
            }
            return std::mdspan<T, extents_t, std::layout_stride>(
                data_,
                mapping_t(extents_t(md_ext), md_strides)
            );
        }
#endif

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::span<const std::size_t> shape() const noexcept { return shape_; }
        [[nodiscard]] constexpr std::span<const std::ptrdiff_t> strides() const noexcept { return strides_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept { return numel_; }
        [[nodiscard]] constexpr bool empty() const noexcept { return numel_ == 0; }
        [[nodiscard]] constexpr std::size_t rank() const noexcept { return shape_.size(); }

        [[nodiscard]] constexpr bool is_contiguous() const noexcept {
            return detail::check_nd_row_major_contiguous(shape_, strides_) == detail::ViewCheckStatus::ok;
        }

        [[nodiscard]] constexpr detail::ViewCheckStatus offset_range(NDOffsetRange& out_range) const noexcept {
            return detail::compute_nd_offset_range_checked(shape_, strides_, out_range);
        }

        [[nodiscard]] constexpr detail::ViewCheckStatus alias_byte_span(NDByteSpan& out_span) const noexcept {
            return detail::compute_nd_byte_span_checked(shape_, strides_, sizeof(value_type), out_span);
        }

        [[nodiscard]] inline detail::ViewCheckStatus alias_range(NDAliasRange& out_range) const noexcept {
            return detail::compute_nd_alias_range_checked(
                reinterpret_cast<std::uintptr_t>(data_),
                shape_,
                strides_,
                sizeof(value_type),
                out_range
            );
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T& operator()(std::span<const std::size_t> idx) const noexcept {
            KEISAN_ASSERT(idx.size() == strides_.size());
            std::size_t off = 0;
            for (std::size_t d = 0; d < idx.size(); ++d) {
                off += idx[d] * static_cast<std::size_t>(strides_[d]);
            }
            return data_[static_cast<std::ptrdiff_t>(off)];
        }

        // Zero-allocation strided view manipulation operations (caller supplies metadata spans).

        [[nodiscard]] constexpr DynTensorView slice(
            std::size_t axis,
            std::size_t start,
            std::size_t stop,
            std::span<std::size_t> out_shape,
            std::span<std::ptrdiff_t> out_strides,
            std::size_t step = 1
        ) const {
            const std::size_t r = shape_.size();
            const auto ax_st = detail::check_nd_axis(axis, r);
            if (ax_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(ax_st, "keisan: DynTensorView::slice invalid axis");
#endif
                return {};
            }
            if (out_shape.size() < r || out_strides.size() < r) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::slice output span too small");
#endif
                return {};
            }
            std::size_t new_ext = 0;
            std::ptrdiff_t ptr_off = 0;
            std::ptrdiff_t new_stride = 0;
            const auto sl_st = detail::check_nd_slice_axis(
                shape_[axis], start, stop, step, strides_[axis],
                new_ext, ptr_off, new_stride
            );
            if (sl_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(sl_st, "keisan: DynTensorView::slice invalid bounds, step, or overflow");
#endif
                return {};
            }
            auto sh = out_shape.first(r);
            auto st = out_strides.first(r);
            for (std::size_t d = 0; d < r; ++d) {
                sh[d] = shape_[d];
                st[d] = strides_[d];
            }
            sh[axis] = new_ext;
            st[axis] = new_stride;
            std::size_t new_numel = 0;
            const auto sh_st = detail::check_nd_shape(sh, new_numel);
            if (sh_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(sh_st, "keisan: DynTensorView::slice shape overflow");
#endif
                return {};
            }
            T* new_data = (new_numel == 0 || numel_ == 0) ? data_ : (data_ + ptr_off);
            return DynTensorView(detail::UncheckedViewTag{}, new_data, sh, st, new_numel);
        }

        [[nodiscard]] constexpr DynTensorView reverse(
            std::size_t axis,
            std::span<std::size_t> out_shape,
            std::span<std::ptrdiff_t> out_strides
        ) const {
            const std::size_t r = shape_.size();
            const auto ax_st = detail::check_nd_axis(axis, r);
            if (ax_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(ax_st, "keisan: DynTensorView::reverse invalid axis");
#endif
                return {};
            }
            if (out_shape.size() < r || out_strides.size() < r) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::reverse output span too small");
#endif
                return {};
            }
            std::ptrdiff_t ptr_off = 0;
            std::ptrdiff_t new_stride = 0;
            const auto rv_st = detail::check_nd_reverse_axis(
                shape_[axis], strides_[axis], ptr_off, new_stride
            );
            if (rv_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(rv_st, "keisan: DynTensorView::reverse stride overflow");
#endif
                return {};
            }
            auto sh = out_shape.first(r);
            auto st = out_strides.first(r);
            for (std::size_t d = 0; d < r; ++d) {
                sh[d] = shape_[d];
                st[d] = strides_[d];
            }
            st[axis] = new_stride;
            T* new_data = (numel_ == 0) ? data_ : (data_ + ptr_off);
            return DynTensorView(detail::UncheckedViewTag{}, new_data, sh, st, numel_);
        }

        [[nodiscard]] constexpr DynTensorView permute(
            std::span<const std::size_t> perm,
            std::span<std::size_t> out_shape,
            std::span<std::ptrdiff_t> out_strides
        ) const {
            const std::size_t r = shape_.size();
            const auto pm_st = detail::check_nd_permutation(perm, r);
            if (pm_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(pm_st, "keisan: DynTensorView::permute invalid permutation");
#endif
                return {};
            }
            if (out_shape.size() < r || out_strides.size() < r) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::permute output span too small");
#endif
                return {};
            }
            auto sh = out_shape.first(r);
            auto st = out_strides.first(r);
            for (std::size_t i = 0; i < r; ++i) {
                sh[i] = shape_[perm[i]];
                st[i] = strides_[perm[i]];
            }
            return DynTensorView(detail::UncheckedViewTag{}, data_, sh, st, numel_);
        }

        [[nodiscard]] constexpr DynTensorView transpose(
            std::size_t axis0,
            std::size_t axis1,
            std::span<std::size_t> out_shape,
            std::span<std::ptrdiff_t> out_strides
        ) const {
            const std::size_t r = shape_.size();
            if (detail::check_nd_axis(axis0, r) != detail::ViewCheckStatus::ok ||
                detail::check_nd_axis(axis1, r) != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::invalid_axis, "keisan: DynTensorView::transpose invalid axis");
#endif
                return {};
            }
            if (out_shape.size() < r || out_strides.size() < r) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::transpose output span too small");
#endif
                return {};
            }
            auto sh = out_shape.first(r);
            auto st = out_strides.first(r);
            for (std::size_t i = 0; i < r; ++i) {
                sh[i] = shape_[i];
                st[i] = strides_[i];
            }
            std::swap(sh[axis0], sh[axis1]);
            std::swap(st[axis0], st[axis1]);
            return DynTensorView(detail::UncheckedViewTag{}, data_, sh, st, numel_);
        }

        [[nodiscard]] constexpr DynTensorView transpose(
            std::span<std::size_t> out_shape,
            std::span<std::ptrdiff_t> out_strides
        ) const {
            const std::size_t r = shape_.size();
            if (out_shape.size() < r || out_strides.size() < r) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::transpose output span too small");
#endif
                return {};
            }
            auto sh = out_shape.first(r);
            auto st = out_strides.first(r);
            for (std::size_t i = 0; i < r; ++i) {
                sh[i] = shape_[r - 1 - i];
                st[i] = strides_[r - 1 - i];
            }
            return DynTensorView(detail::UncheckedViewTag{}, data_, sh, st, numel_);
        }

        [[nodiscard]] constexpr DynTensorView reshape(
            std::span<const std::size_t> new_shape,
            std::span<std::ptrdiff_t> out_strides
        ) const {
            if (out_strides.size() < new_shape.size()) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::reshape output strides span too small");
#endif
                return {};
            }
            std::size_t new_numel = 0;
            const auto rs_st = detail::check_nd_reshape(shape_, strides_, new_shape, new_numel);
            if (rs_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(rs_st, "keisan: DynTensorView::reshape requires contiguous view and matching non-overflowing shape");
#endif
                return {};
            }
            auto st = out_strides.first(new_shape.size());
            const auto cs_st = detail::compute_nd_contiguous_strides_checked(new_shape, st, new_numel);
            if (cs_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(cs_st, "keisan: DynTensorView::reshape stride overflow");
#endif
                return {};
            }
            return DynTensorView(detail::UncheckedViewTag{}, data_, new_shape, st, new_numel);
        }

        [[nodiscard]] constexpr DynTensorView squeeze(
            std::size_t axis,
            std::span<std::size_t> out_shape,
            std::span<std::ptrdiff_t> out_strides
        ) const {
            const auto sq_st = detail::check_nd_squeeze_axis(shape_, axis);
            if (sq_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(sq_st, "keisan: DynTensorView::squeeze requires valid axis with extent 1");
#endif
                return {};
            }
            const std::size_t new_r = shape_.size() - 1;
            if (out_shape.size() < new_r || out_strides.size() < new_r) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::squeeze output span too small");
#endif
                return {};
            }
            auto sh = out_shape.first(new_r);
            auto st = out_strides.first(new_r);
            std::size_t out_i = 0;
            for (std::size_t d = 0; d < shape_.size(); ++d) {
                if (d == axis) continue;
                sh[out_i] = shape_[d];
                st[out_i] = strides_[d];
                ++out_i;
            }
            return DynTensorView(detail::UncheckedViewTag{}, data_, sh, st, numel_);
        }

        [[nodiscard]] constexpr DynTensorView unsqueeze(
            std::size_t axis,
            std::span<std::size_t> out_shape,
            std::span<std::ptrdiff_t> out_strides
        ) const {
            const std::size_t r = shape_.size();
            const auto uq_st = detail::check_nd_unsqueeze_axis(r, axis);
            if (uq_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(uq_st, "keisan: DynTensorView::unsqueeze invalid axis");
#endif
                return {};
            }
            const std::size_t new_r = r + 1;
            if (out_shape.size() < new_r || out_strides.size() < new_r) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(detail::ViewCheckStatus::size_too_small, "keisan: DynTensorView::unsqueeze output span too small");
#endif
                return {};
            }
            auto sh = out_shape.first(new_r);
            auto st = out_strides.first(new_r);
            std::size_t in_i = 0;
            for (std::size_t d = 0; d < new_r; ++d) {
                if (d == axis) {
                    sh[d] = 1;
                    st[d] = 1;
                } else {
                    sh[d] = shape_[in_i];
                    st[d] = strides_[in_i];
                    ++in_i;
                }
            }
            return DynTensorView(detail::UncheckedViewTag{}, data_, sh, st, numel_);
        }

        [[nodiscard]] constexpr DynTensorView<std::add_const_t<T>> broadcast_to(
            std::span<const std::size_t> target_shape,
            std::span<std::ptrdiff_t> out_strides
        ) const {
            if (out_strides.size() < target_shape.size()) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(
                    detail::ViewCheckStatus::size_too_small,
                    "keisan: DynTensorView::broadcast_to output strides span too small"
                );
#endif
                return {};
            }
            auto st = out_strides.first(target_shape.size());
            std::size_t new_numel = 0;
            const auto bc_st = detail::compute_nd_broadcast_strides_checked(
                shape_, strides_, target_shape, st, new_numel
            );
            if (bc_st != detail::ViewCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                detail::report_nd_view_error(bc_st, "keisan: DynTensorView::broadcast_to incompatible shape or overflow");
#endif
                return {};
            }
            return DynTensorView<std::add_const_t<T>>(
                detail::UncheckedViewTag{}, data_, target_shape, st, new_numel
            );
        }

    private:
        template<typename U>
        friend class DynTensorView;

        constexpr DynTensorView(
            detail::UncheckedViewTag,
            T* data,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::size_t numel
        ) noexcept : data_(data), shape_(shape), strides_(strides), numel_(numel) {}

        T* data_ = nullptr;
        std::span<const std::size_t> shape_{};
        std::span<const std::ptrdiff_t> strides_{};
        std::size_t numel_ = 0;
    };

    namespace detail {
        template<typename T, std::size_t Rank>
        struct is_noalias_view_target<TensorViewND<T, Rank>> : std::bool_constant<!std::is_const_v<T>> {};

        template<typename T>
        struct is_noalias_view_target<DynTensorView<T>> : std::bool_constant<!std::is_const_v<T>> {};
    } // namespace detail

    template<typename T, std::size_t Rank, std::size_t NewRank>
        requires (NewRank >= Rank)
    [[nodiscard]] constexpr TensorViewND<std::add_const_t<T>, NewRank> broadcast_to(
        const TensorViewND<T, Rank>& view,
        const std::array<std::size_t, NewRank>& target_shape
    ) {
        return view.broadcast_to(target_shape);
    }

} // namespace keisan
