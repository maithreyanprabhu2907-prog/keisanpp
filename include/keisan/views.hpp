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

#include <cassert>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>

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

    // ============================================================================
    // MatrixView<T>
    // ============================================================================

    template<typename T>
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

        constexpr MatrixView() noexcept = default;

        constexpr MatrixView(T* data, std::size_t rows, std::size_t cols) noexcept
            : data_(data), rows_(rows), cols_(cols), row_stride_(cols) {
            assert((rows == 0 || cols == 0 || data != nullptr) &&
                   "keisan: MatrixView null data pointer for non-empty dimensions");
        }

        constexpr MatrixView(T* data, std::size_t rows, std::size_t cols, std::size_t row_stride) noexcept
            : data_(data), rows_(rows), cols_(cols), row_stride_(row_stride) {
            assert((rows == 0 || cols == 0 || data != nullptr) &&
                   "keisan: MatrixView null data pointer for non-empty dimensions");
            assert((rows <= 1 || row_stride >= cols) &&
                   "keisan: MatrixView row_stride must be >= cols");
        }

        constexpr MatrixView(std::span<T> buffer, std::size_t rows, std::size_t cols)
            : data_(buffer.data()), rows_(rows), cols_(cols), row_stride_(cols) {
#if !defined(KEISAN_NO_CHECKS)
            if (rows > 0 && cols > 0) {
                if (rows > std::size_t(-1) / cols) {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView dimensions overflow");
                }
                if (buffer.size() < rows * cols) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView span size smaller than rows * cols");
                }
            }
#endif
        }

        // Implicit conversion from MatrixView<U> to MatrixView<const U>
        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr MatrixView(const MatrixView<U>& other) noexcept
            : data_(other.data()), rows_(other.rows()), cols_(other.cols()), row_stride_(other.row_stride()) {}

#if defined(KEISAN_HAS_STD_MDSPAN)
        template<typename ElementType, typename Extents, typename LayoutPolicy, typename AccessorPolicy>
            requires (Extents::rank() == 2 &&
                      std::is_convertible_v<typename AccessorPolicy::data_handle_type, T*> &&
                      (std::is_same_v<LayoutPolicy, std::layout_right> ||
                       std::is_same_v<LayoutPolicy, std::layout_stride>))
        constexpr MatrixView(const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>& m)
            : data_(m.data_handle()),
              rows_(m.extent(0)),
              cols_(m.extent(1)),
              row_stride_(m.stride(0)) {
#if !defined(KEISAN_NO_CHECKS)
            if (rows_ > 0 && cols_ > 0 && m.stride(1) != 1) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView requires unit column stride from mdspan");
            }
#endif
        }

        [[nodiscard]] constexpr auto to_mdspan() const noexcept {
            using extents_t = std::dextents<std::size_t, 2>;
            using mapping_t = std::layout_stride::mapping<extents_t>;
            return std::mdspan<T, extents_t, std::layout_stride>(
                data_,
                mapping_t(extents_t(rows_, cols_), std::array<std::size_t, 2>{row_stride_, 1})
            );
        }
#endif

        [[nodiscard]] constexpr pointer data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::size_t rows() const noexcept { return rows_; }
        [[nodiscard]] constexpr std::size_t cols() const noexcept { return cols_; }
        [[nodiscard]] constexpr std::size_t row_stride() const noexcept { return row_stride_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept { return rows_ * cols_; }
        [[nodiscard]] constexpr bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }
        [[nodiscard]] constexpr bool is_contiguous() const noexcept {
            return rows_ <= 1 || row_stride_ == cols_;
        }

        [[nodiscard]] constexpr reference operator()(std::size_t r, std::size_t c) const noexcept {
            assert(r < rows_ && c < cols_ && "keisan: MatrixView index out of bounds");
            return data_[r * row_stride_ + c];
        }

        [[nodiscard]] constexpr std::span<T> row(std::size_t r) const noexcept {
            assert(r < rows_ && "keisan: MatrixView row index out of bounds");
            return std::span<T>(data_ + r * row_stride_, cols_);
        }

        [[nodiscard]] constexpr StridedSpan<T> col(std::size_t c) const noexcept {
            assert(c < cols_ && "keisan: MatrixView col index out of bounds");
            return StridedSpan<T>(data_ + c, rows_, row_stride_);
        }

        [[nodiscard]] constexpr MatrixView subview(
            std::size_t row_offset,
            std::size_t col_offset,
            std::size_t num_rows,
            std::size_t num_cols
        ) const {
#if !defined(KEISAN_NO_CHECKS)
            if (row_offset > rows_ || num_rows > rows_ - row_offset ||
                col_offset > cols_ || num_cols > cols_ - col_offset) {
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: MatrixView subview out of range");
            }
#endif
            return MatrixView(
                data_ + row_offset * row_stride_ + col_offset,
                num_rows,
                num_cols,
                row_stride_
            );
        }

        [[nodiscard]] constexpr std::span<T> span() const {
#if !defined(KEISAN_NO_CHECKS)
            if (!is_contiguous()) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: MatrixView::span() requires contiguous row-major storage");
            }
#endif
            return std::span<T>(data_, rows_ * cols_);
        }

    private:
        T* data_ = nullptr;
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
        std::size_t row_stride_ = 0;
    };

    // ============================================================================
    // TensorView3D<T> (x-fastest, z-slowest)
    // ============================================================================

    template<typename T>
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

        constexpr TensorView3D() noexcept = default;

        constexpr TensorView3D(T* data, std::size_t nx, std::size_t ny, std::size_t nz) noexcept
            : data_(data), nx_(nx), ny_(ny), nz_(nz), stride_y_(nx), stride_z_(nx * ny) {
            assert((nx == 0 || ny == 0 || nz == 0 || data != nullptr) &&
                   "keisan: TensorView3D null data pointer for non-empty dimensions");
        }

        constexpr TensorView3D(
            T* data,
            std::size_t nx,
            std::size_t ny,
            std::size_t nz,
            std::size_t stride_y,
            std::size_t stride_z
        ) noexcept
            : data_(data), nx_(nx), ny_(ny), nz_(nz), stride_y_(stride_y), stride_z_(stride_z) {
            assert((nx == 0 || ny == 0 || nz == 0 || data != nullptr) &&
                   "keisan: TensorView3D null data pointer for non-empty dimensions");
            assert((ny <= 1 || stride_y >= nx) &&
                   "keisan: TensorView3D stride_y must be >= nx");
            assert((nz <= 1 || stride_z >= ny * stride_y) &&
                   "keisan: TensorView3D stride_z must be >= ny * stride_y");
        }

        constexpr TensorView3D(std::span<T> buffer, std::size_t nx, std::size_t ny, std::size_t nz)
            : data_(buffer.data()), nx_(nx), ny_(ny), nz_(nz), stride_y_(nx), stride_z_(nx * ny) {
#if !defined(KEISAN_NO_CHECKS)
            if (nx > 0 && ny > 0 && nz > 0) {
                if (nx > std::size_t(-1) / ny || (nx * ny) > std::size_t(-1) / nz) {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D dimensions overflow");
                }
                if (buffer.size() < nx * ny * nz) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D span size smaller than nx * ny * nz");
                }
            }
#endif
        }

        // Implicit conversion from TensorView3D<U> to TensorView3D<const U>
        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr TensorView3D(const TensorView3D<U>& other) noexcept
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
                       std::is_same_v<LayoutPolicy, std::layout_stride>))
        constexpr TensorView3D(const std::mdspan<ElementType, Extents, LayoutPolicy, AccessorPolicy>& m)
            : data_(m.data_handle()),
              nx_(m.extent(2)),
              ny_(m.extent(1)),
              nz_(m.extent(0)),
              stride_y_(m.stride(1)),
              stride_z_(m.stride(0)) {
#if !defined(KEISAN_NO_CHECKS)
            if (nx_ > 0 && ny_ > 0 && nz_ > 0 && m.stride(2) != 1) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorView3D requires unit X stride from mdspan(z, y, x)");
            }
#endif
        }

        // Returns a std::mdspan indexed as (z, y, x) so x is fastest and z is slowest
        [[nodiscard]] constexpr auto to_mdspan() const noexcept {
            using extents_t = std::dextents<std::size_t, 3>;
            using mapping_t = std::layout_stride::mapping<extents_t>;
            return std::mdspan<T, extents_t, std::layout_stride>(
                data_,
                mapping_t(extents_t(nz_, ny_, nx_), std::array<std::size_t, 3>{stride_z_, stride_y_, 1})
            );
        }
#endif

        [[nodiscard]] constexpr pointer data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::size_t nx() const noexcept { return nx_; }
        [[nodiscard]] constexpr std::size_t ny() const noexcept { return ny_; }
        [[nodiscard]] constexpr std::size_t nz() const noexcept { return nz_; }
        [[nodiscard]] constexpr std::size_t stride_y() const noexcept { return stride_y_; }
        [[nodiscard]] constexpr std::size_t stride_z() const noexcept { return stride_z_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept { return nx_ * ny_ * nz_; }
        [[nodiscard]] constexpr bool empty() const noexcept { return nx_ == 0 || ny_ == 0 || nz_ == 0; }
        [[nodiscard]] constexpr bool is_contiguous() const noexcept {
            return (ny_ <= 1 || stride_y_ == nx_) && (nz_ <= 1 || stride_z_ == nx_ * ny_);
        }

        [[nodiscard]] constexpr reference operator()(std::size_t x, std::size_t y, std::size_t z) const noexcept {
            assert(x < nx_ && y < ny_ && z < nz_ && "keisan: TensorView3D index out of bounds");
            return data_[x + y * stride_y_ + z * stride_z_];
        }

        [[nodiscard]] constexpr MatrixView<T> slice_z(std::size_t z) const noexcept {
            assert(z < nz_ && "keisan: TensorView3D z-slice out of bounds");
            return MatrixView<T>(data_ + z * stride_z_, ny_, nx_, stride_y_);
        }

        [[nodiscard]] constexpr std::span<T> pencil_x(std::size_t y, std::size_t z) const noexcept {
            assert(y < ny_ && z < nz_ && "keisan: TensorView3D pencil_x index out of bounds");
            return std::span<T>(data_ + y * stride_y_ + z * stride_z_, nx_);
        }

        [[nodiscard]] constexpr StridedSpan<T> pencil_y(std::size_t x, std::size_t z) const noexcept {
            assert(x < nx_ && z < nz_ && "keisan: TensorView3D pencil_y index out of bounds");
            return StridedSpan<T>(data_ + x + z * stride_z_, ny_, stride_y_);
        }

        [[nodiscard]] constexpr StridedSpan<T> pencil_z(std::size_t x, std::size_t y) const noexcept {
            assert(x < nx_ && y < ny_ && "keisan: TensorView3D pencil_z index out of bounds");
            return StridedSpan<T>(data_ + x + y * stride_y_, nz_, stride_z_);
        }

        [[nodiscard]] constexpr TensorView3D subview(
            std::size_t x_offset,
            std::size_t y_offset,
            std::size_t z_offset,
            std::size_t sub_nx,
            std::size_t sub_ny,
            std::size_t sub_nz
        ) const {
#if !defined(KEISAN_NO_CHECKS)
            if (x_offset > nx_ || sub_nx > nx_ - x_offset ||
                y_offset > ny_ || sub_ny > ny_ - y_offset ||
                z_offset > nz_ || sub_nz > nz_ - z_offset) {
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: TensorView3D subview out of range");
            }
#endif
            return TensorView3D(
                data_ + x_offset + y_offset * stride_y_ + z_offset * stride_z_,
                sub_nx,
                sub_ny,
                sub_nz,
                stride_y_,
                stride_z_
            );
        }

        [[nodiscard]] constexpr std::span<T> span() const {
#if !defined(KEISAN_NO_CHECKS)
            if (!is_contiguous()) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: TensorView3D::span() requires contiguous storage");
            }
#endif
            return std::span<T>(data_, nx_ * ny_ * nz_);
        }

    private:
        T* data_ = nullptr;
        std::size_t nx_ = 0;
        std::size_t ny_ = 0;
        std::size_t nz_ = 0;
        std::size_t stride_y_ = 0;
        std::size_t stride_z_ = 0;
    };

    // ============================================================================
    // MatrixView overloads for matvec / matvec_transposed
    // ============================================================================

    template<typename MatT, typename VecInT, typename VecOutT>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec(
        MatrixView<MatT> matrix,
        std::span<VecInT> input_vec,
        std::span<VecOutT> output_vec
    ) {
        KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.cols(), "keisan: matvec input_vec size mismatch with matrix.cols()");
        KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.rows(), "keisan: matvec output_vec size mismatch with matrix.rows()");
        if (matrix.empty()) return;

        if (matrix.is_contiguous()) {
            matvec(matrix.data(), input_vec.data(), output_vec.data(), matrix.rows(), matrix.cols());
            return;
        }

        const std::size_t rows = matrix.rows();
        const std::size_t cols = matrix.cols();
        const VecInT* x = input_vec.data();
        VecOutT* y = output_vec.data();

        auto run_strided = [&](VecOutT* dst) {
            for (std::size_t r = 0; r < rows; ++r) {
                const auto row_span = matrix.row(r);
                VecOutT acc{0};
                KEISAN_PRAGMA_SIMD
                for (std::size_t c = 0; c < cols; ++c) {
                    acc += static_cast<VecOutT>(row_span[c]) * static_cast<VecOutT>(x[c]);
                }
                dst[r] = acc;
            }
        };

        const bool alias = detail::memory_ranges_overlap(x, cols * sizeof(VecInT), y, rows * sizeof(VecOutT)) ||
                           detail::memory_ranges_overlap(matrix.data(), rows * matrix.row_stride() * sizeof(MatT), y, rows * sizeof(VecOutT));
        if (alias) {
            detail::with_overlap_scratch<VecOutT, 128>(
                rows, std::span<VecOutT>{}, "MatrixView::matvec",
                [&](VecOutT* tmp) { run_strided(tmp); },
                [&](const VecOutT* tmp) { for (std::size_t r = 0; r < rows; ++r) y[r] = tmp[r]; }
            );
            return;
        }
        run_strided(y);
    }

    template<typename MatT, typename VecInT, typename VecOutT>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec_transposed(
        MatrixView<MatT> matrix,
        std::span<VecInT> input_vec,
        std::span<VecOutT> output_vec
    ) {
        KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.rows(), "keisan: matvec_transposed input_vec size mismatch with matrix.rows()");
        KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.cols(), "keisan: matvec_transposed output_vec size mismatch with matrix.cols()");
        if (matrix.empty()) return;

        if (matrix.is_contiguous()) {
            matvec_transposed(matrix.data(), input_vec.data(), output_vec.data(), matrix.rows(), matrix.cols());
            return;
        }

        const std::size_t rows = matrix.rows();
        const std::size_t cols = matrix.cols();
        const VecInT* x = input_vec.data();
        VecOutT* y = output_vec.data();

        auto run_strided = [&](VecOutT* dst) {
            for (std::size_t c = 0; c < cols; ++c) {
                dst[c] = VecOutT{0};
            }
            for (std::size_t r = 0; r < rows; ++r) {
                const auto row_span = matrix.row(r);
                const auto xr = static_cast<VecOutT>(x[r]);
                KEISAN_PRAGMA_SIMD
                for (std::size_t c = 0; c < cols; ++c) {
                    dst[c] += static_cast<VecOutT>(row_span[c]) * xr;
                }
            }
        };

        const bool alias = detail::memory_ranges_overlap(x, rows * sizeof(VecInT), y, cols * sizeof(VecOutT)) ||
                           detail::memory_ranges_overlap(matrix.data(), rows * matrix.row_stride() * sizeof(MatT), y, cols * sizeof(VecOutT));
        if (alias) {
            detail::with_overlap_scratch<VecOutT, 128>(
                cols, std::span<VecOutT>{}, "MatrixView::matvec_transposed",
                [&](VecOutT* tmp) { run_strided(tmp); },
                [&](const VecOutT* tmp) { for (std::size_t c = 0; c < cols; ++c) y[c] = tmp[c]; }
            );
            return;
        }
        run_strided(y);
    }

    // ============================================================================
    // TensorView3D overloads for contract_axis / contract_axis_batched
    // ============================================================================

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis(
        MatrixView<MatT> op_matrix,
        TensorView3D<InT> in_tensor,
        TensorView3D<OutT> out_tensor
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        static_assert(axis_idx <= 2, "keisan: contract_axis AxisDir must be 0 (X), 1 (Y), or 2 (Z)");

        if (in_tensor.empty() || out_tensor.empty() || op_matrix.empty()) return;

#if !defined(KEISAN_NO_CHECKS)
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

        if constexpr (std::is_same_v<std::remove_const_t<InT>, OutT>) {
            if (op_matrix.is_contiguous() && in_tensor.is_contiguous() && out_tensor.is_contiguous()) {
                contract_axis_rectangular<AxisDir, OutDim, InDim>(
                    op_matrix.data(),
                    in_tensor.data(),
                    out_tensor.data(),
                    op_matrix.rows(),
                    in_tensor.nx(),
                    in_tensor.ny(),
                    in_tensor.nz()
                );
                return;
            }
        }

        // General strided / distinct-type path (no heap allocation)
        const std::size_t out_dim = (OutDim > 0) ? OutDim : op_matrix.rows();
        const std::size_t in_dim = (InDim > 0) ? InDim : op_matrix.cols();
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

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        MatrixView<MatT> op_matrix,
        std::span<const TensorView3D<InT>> in_tensors,
        std::span<TensorView3D<OutT>> out_tensors
    ) {
        KEISAN_CHECK_SIZE_EQ(in_tensors.size(), out_tensors.size(), "keisan: contract_axis_batched view count mismatch");
        const std::size_t batch_size = in_tensors.size();
        for (std::size_t b = 0; b < batch_size; ++b) {
            contract_axis<AxisDir, OutDim, InDim>(op_matrix, in_tensors[b], out_tensors[b]);
        }
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
        requires (!std::is_const_v<OutT> && std::is_same_v<std::remove_const_t<InT>, OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        MatrixView<MatT> op_matrix,
        std::span<InT> in_buffer,
        std::span<OutT> out_buffer,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        std::size_t batch_size
    ) {
        if (batch_size == 0 || op_matrix.empty()) return;
#if !defined(KEISAN_NO_CHECKS)
        if (!op_matrix.is_contiguous()) {
            KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: contract_axis_batched flat-buffer overload requires contiguous op_matrix");
        }
#endif
        contract_axis_batched<AxisDir, OutDim, InDim>(
            op_matrix.data(),
            in_buffer.data(),
            out_buffer.data(),
            op_matrix.rows(),
            nx,
            ny,
            nz,
            batch_size
        );
    }

} // namespace keisan
