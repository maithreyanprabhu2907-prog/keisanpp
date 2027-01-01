#pragma once

// keisan/views/tensor_view3d.hpp - Non-owning 3D TensorView3D<T, Nx, Ny, Nz>

#include "matrix_view.hpp"

namespace keisan {

    // ============================================================================
    // TensorView3D<T, Nx, Ny, Nz> (x-fastest, z-slowest)
    // ============================================================================

    template<typename T,
             std::size_t Nx,
             std::size_t Ny,
             std::size_t Nz>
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
        }

        template<std::size_t N>
            requires (has_static_extents &&
                      detail::check_tensor3d_static_extents(Nx, Ny, Nz) &&
                      (N == std::dynamic_extent || N >= Nx * Ny * Nz))
        constexpr explicit TensorView3D(std::span<T, N> buffer)
            : data_(buffer.data()), nx_(Nx), ny_(Ny), nz_(Nz), stride_y_(Nx), stride_z_(Nx * Ny) {
#if !defined(KEISAN_NO_CHECKS)
            if constexpr (N == std::dynamic_extent) {
                const detail::ViewCheckStatus st = detail::check_tensor3d_span_bounds(Nx, Ny, Nz, buffer.size());
                if (st == detail::ViewCheckStatus::size_too_small) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D span size smaller than Nx * Ny * Nz");
                }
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
        }

        template<std::size_t N = std::dynamic_extent>
        constexpr TensorView3D(std::span<T, N> buffer, std::size_t nx, std::size_t ny, std::size_t nz)
            : data_(buffer.data()), nx_(nx), ny_(ny), nz_(nz), stride_y_(nx), stride_z_(nx * ny) {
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
            KEISAN_ASSERT_MSG(x < nx() && y < ny() && z < nz(), "keisan: TensorView3D index out of bounds");
            return data_[x + y * stride_y_ + z * stride_z_];
        }

        [[nodiscard]] constexpr MatrixView<T, Ny, Nx> slice_z(std::size_t z) const noexcept {
            KEISAN_ASSERT_MSG(z < nz(), "keisan: TensorView3D z-slice out of bounds");
            T* ptr = (nx() == 0 || ny() == 0 || data_ == nullptr) ? nullptr : (data_ + z * stride_z_);
            return MatrixView<T, Ny, Nx>(ptr, ny(), nx(), stride_y_);
        }

        [[nodiscard]] constexpr std::span<T, Nx> pencil_x(std::size_t y, std::size_t z) const noexcept {
            KEISAN_ASSERT_MSG(y < ny() && z < nz(), "keisan: TensorView3D pencil_x index out of bounds");
            T* ptr = (nx() == 0 || data_ == nullptr) ? nullptr : (data_ + y * stride_y_ + z * stride_z_);
            return std::span<T, Nx>(ptr, nx());
        }

        [[nodiscard]] constexpr StridedSpan<T> pencil_y(std::size_t x, std::size_t z) const noexcept {
            KEISAN_ASSERT_MSG(x < nx() && z < nz(), "keisan: TensorView3D pencil_y index out of bounds");
            T* ptr = (ny() == 0 || data_ == nullptr) ? nullptr : (data_ + x + z * stride_z_);
            return StridedSpan<T>(ptr, ny(), stride_y_);
        }

        [[nodiscard]] constexpr StridedSpan<T> pencil_z(std::size_t x, std::size_t y) const noexcept {
            KEISAN_ASSERT_MSG(x < nx() && y < ny(), "keisan: TensorView3D pencil_z index out of bounds");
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

        // Preserves (x, y, z) axis ordering so nd(x, y, z) == tv(x, y, z).
        // Note: to_mdspan() uses (z, y, x) row-major order.
        [[nodiscard]] constexpr TensorViewND<T, 3> view_as_nd() const {
            return TensorViewND<T, 3>(*this);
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

    template<typename T, std::size_t Rank>
    template<typename U, std::size_t Nx, std::size_t Ny, std::size_t Nz>
        requires (Rank == 3 &&
                  (std::is_same_v<T, U> || (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)))
    constexpr TensorViewND<T, Rank>::TensorViewND(const TensorView3D<U, Nx, Ny, Nz>& tv)
        : data_(tv.data()),
          shape_{tv.nx(), tv.ny(), tv.nz()},
          strides_{},
          numel_(tv.nx() * tv.ny() * tv.nz()) {
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_stride_fits_ptrdiff(tv.stride_y()) != detail::ViewCheckStatus::ok ||
            detail::check_stride_fits_ptrdiff(tv.stride_z()) != detail::ViewCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D stride exceeds ptrdiff_t range");
            numel_ = 0;
            return;
        }
#endif
        strides_ = {
            1,
            static_cast<std::ptrdiff_t>(tv.stride_y()),
            static_cast<std::ptrdiff_t>(tv.stride_z())
        };
    }

} // namespace keisan
