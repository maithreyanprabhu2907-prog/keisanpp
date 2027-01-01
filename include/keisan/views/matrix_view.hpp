#pragma once

// keisan/views/matrix_view.hpp - Non-owning 2D MatrixView<T, Rows, Cols>

#include "tensor_view_nd.hpp"

namespace keisan {

    // ============================================================================
    // MatrixView<T, Rows, Cols>
    // ============================================================================

    template<typename T, std::size_t Rows, std::size_t Cols>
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
        }

        template<std::size_t N>
            requires (has_static_extents &&
                      detail::check_matrix_dimensions(Rows, Cols) == detail::ViewCheckStatus::ok &&
                      (N == std::dynamic_extent || N >= Rows * Cols))
        constexpr explicit MatrixView(std::span<T, N> buffer)
            : data_(buffer.data()), rows_(Rows), cols_(Cols), row_stride_(Cols) {
#if !defined(KEISAN_NO_CHECKS)
            if constexpr (N == std::dynamic_extent) {
                const detail::ViewCheckStatus st = detail::check_matrix_span_bounds(Rows, Cols, buffer.size());
                if (st == detail::ViewCheckStatus::size_too_small) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: MatrixView span size smaller than Rows * Cols");
                }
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
        }

        template<std::size_t N = std::dynamic_extent>
        constexpr MatrixView(std::span<T, N> buffer, std::size_t rows, std::size_t cols)
            : data_(buffer.data()), rows_(rows), cols_(cols), row_stride_(cols) {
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
            KEISAN_ASSERT_MSG(r < rows() && c < cols(), "keisan: MatrixView index out of bounds");
            return data_[r * row_stride_ + c];
        }

        [[nodiscard]] constexpr std::span<T, Cols> row(std::size_t r) const noexcept {
            KEISAN_ASSERT_MSG(r < rows(), "keisan: MatrixView row index out of bounds");
            T* ptr = (cols() == 0 || data_ == nullptr) ? nullptr : (data_ + r * row_stride_);
            return std::span<T, Cols>(ptr, cols());
        }

        [[nodiscard]] constexpr StridedSpan<T> col(std::size_t c) const noexcept {
            KEISAN_ASSERT_MSG(c < cols(), "keisan: MatrixView col index out of bounds");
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

        [[nodiscard]] constexpr TensorViewND<T, 2> view_as_nd() const {
            return TensorViewND<T, 2>(*this);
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

    template<typename T, std::size_t Rank>
    template<typename U, std::size_t Rows, std::size_t Cols>
        requires (Rank == 2 &&
                  (std::is_same_v<T, U> || (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)))
    constexpr TensorViewND<T, Rank>::TensorViewND(const MatrixView<U, Rows, Cols>& mv)
        : data_(mv.data()),
          shape_{mv.rows(), mv.cols()},
          strides_{},
          numel_(mv.rows() * mv.cols()) {
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_stride_fits_ptrdiff(mv.row_stride()) != detail::ViewCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView row_stride exceeds ptrdiff_t range");
            numel_ = 0;
            return;
        }
#endif
        strides_ = {static_cast<std::ptrdiff_t>(mv.row_stride()), 1};
    }

    namespace detail {

        template<typename T>
        struct is_matrix_view : std::false_type {};

        template<typename T, std::size_t Rows, std::size_t Cols>
        struct is_matrix_view<MatrixView<T, Rows, Cols>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_matrix_view_v = is_matrix_view<std::remove_cvref_t<T>>::value;

        template<typename T, std::size_t Rows, std::size_t Cols>
        KEISAN_HOST_DEVICE inline bool matrix_view_byte_span(
            MatrixView<T, Rows, Cols> view,
            std::size_t& out_bytes
        ) noexcept {
            return view_byte_span_2d_checked(
                       view.rows(), view.cols(), view.row_stride(), sizeof(T), out_bytes) ==
                   ViewSpanStatus::ok;
        }

        template<typename T, std::size_t R, std::size_t C>
        KEISAN_HOST_DEVICE inline void copy_contiguous_to_matrix_view(
            const T* src,
            MatrixView<T, R, C> dst
        ) noexcept {
            const std::size_t rows = dst.rows();
            const std::size_t cols = dst.cols();
            if (dst.is_contiguous()) {
                T* d = dst.data();
                const std::size_t total = rows * cols;
                for (std::size_t i = 0; i < total; ++i) {
                    d[i] = src[i];
                }
                return;
            }
            for (std::size_t r = 0; r < rows; ++r) {
                T* drow = dst.data() + r * dst.row_stride();
                const T* srow = src + r * cols;
                for (std::size_t c = 0; c < cols; ++c) {
                    drow[c] = srow[c];
                }
            }
        }

    } // namespace detail

} // namespace keisan
