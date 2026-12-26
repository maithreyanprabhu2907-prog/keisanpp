#pragma once

// keisan/sparse/csr.hpp - CsrMatrixView and owning CsrMatrix

#include "validation.hpp"

namespace keisan {

    // ============================================================================
    // CsrMatrixView<T, IndexT> (Non-owning, TriviallyCopyable)
    // ============================================================================

    template<typename T, typename IndexT = std::size_t>
    class CsrMatrixView {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        using index_type = IndexT;
        using size_type = std::size_t;
        using pointer = T*;
        using const_pointer = const T*;

        constexpr CsrMatrixView() noexcept = default;

        constexpr CsrMatrixView(
            std::size_t rows,
            std::size_t cols,
            const IndexT* row_ptr,
            const IndexT* col_idx,
            T* values
        )
            : rows_(rows),
              cols_(cols),
              row_ptr_(row_ptr),
              col_idx_(col_idx),
              values_(values) {
#if !defined(KEISAN_NO_CHECKS)
            if (rows_ > 0) {
                const std::size_t num_nz = detail::validate_csr_row_ptr(rows_, row_ptr_);
                if (num_nz > 0 && (col_idx_ == nullptr || values_ == nullptr)) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrixView null col_idx or values for nnz > 0");
                }
                detail::validate_csr_col_idx(num_nz, cols_, col_idx_);
            }
#endif
        }

        constexpr CsrMatrixView(
            std::size_t rows,
            std::size_t cols,
            std::span<const IndexT> row_ptr,
            std::span<const IndexT> col_idx,
            std::span<T> values
        )
            : rows_(rows),
              cols_(cols),
              row_ptr_(row_ptr.data()),
              col_idx_(col_idx.data()),
              values_(values.data()) {
#if !defined(KEISAN_NO_CHECKS)
            if (rows_ > 0) {
                if (row_ptr.size() <= rows_) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrixView row_ptr span smaller than rows + 1");
                }
                const std::size_t num_nz = detail::validate_csr_row_ptr(rows_, row_ptr_);
                if (col_idx.size() < num_nz || values.size() < num_nz) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrixView col_idx or values span smaller than nnz");
                }
                detail::validate_csr_col_idx(num_nz, cols_, col_idx_);
            }
#endif
        }

        // Implicit conversion from CsrMatrixView<U, IndexT> to CsrMatrixView<const U, IndexT>
        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr CsrMatrixView(const CsrMatrixView<U, IndexT>& other) noexcept
            : rows_(other.rows()),
              cols_(other.cols()),
              row_ptr_(other.row_ptr()),
              col_idx_(other.col_idx()),
              values_(other.values()) {}

        [[nodiscard]] constexpr std::size_t rows() const noexcept { return rows_; }
        [[nodiscard]] constexpr std::size_t cols() const noexcept { return cols_; }
        [[nodiscard]] constexpr std::size_t nnz() const {
#if !defined(KEISAN_NO_CHECKS)
            if (rows_ == 0) return 0;
            return detail::validate_csr_row_ptr(rows_, row_ptr_);
#else
            return (rows_ > 0 && row_ptr_ != nullptr) ? static_cast<std::size_t>(row_ptr_[rows_]) : 0;
#endif
        }
        [[nodiscard]] constexpr bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }

        [[nodiscard]] constexpr const IndexT* row_ptr() const noexcept { return row_ptr_; }
        [[nodiscard]] constexpr const IndexT* col_idx() const noexcept { return col_idx_; }
        [[nodiscard]] constexpr T* values() const noexcept { return values_; }

        [[nodiscard]] constexpr std::span<const IndexT> row_ptrs_span() const {
            if (rows_ == 0 || row_ptr_ == nullptr) {
                return {};
            }
            std::size_t count = 0;
            if (!detail::checked_size_add(rows_, 1, count)) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: CsrMatrixView row_ptrs_span size overflow");
                return {};
            }
            return std::span<const IndexT>(row_ptr_, count);
        }

        [[nodiscard]] constexpr std::span<const IndexT> col_indices_span() const {
            return std::span<const IndexT>(col_idx_, nnz());
        }

        [[nodiscard]] constexpr std::span<T> values_span() const {
            return std::span<T>(values_, nnz());
        }

    private:
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
        const IndexT* row_ptr_ = nullptr;
        const IndexT* col_idx_ = nullptr;
        T* values_ = nullptr;
    };

    // ============================================================================
    // CsrMatrix<T, IndexT> (Owning container using 64B-aligned storage)
    // ============================================================================

    template<typename T, typename IndexT = std::size_t>
    class CsrMatrix {
    public:
        using value_type = T;
        using index_type = IndexT;
        using size_type = std::size_t;

        CsrMatrix() noexcept = default;

        CsrMatrix(
            std::size_t rows,
            std::size_t cols,
            aligned_vector<IndexT> row_ptr,
            aligned_vector<IndexT> col_idx,
            aligned_vector<T> values
        )
            : rows_(rows),
              cols_(cols),
              row_ptr_(std::move(row_ptr)),
              col_idx_(std::move(col_idx)),
              values_(std::move(values)) {
#if !defined(KEISAN_NO_CHECKS)
            if (rows_ > 0) {
                const std::size_t expected_rp = detail::checked_add_size(rows_, 1, "keisan: CsrMatrix row_ptr size overflow");
                if (row_ptr_.size() != expected_rp) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrix row_ptr.size() must equal rows + 1");
                }
                const std::size_t num_nz = detail::validate_csr_row_ptr(rows_, row_ptr_.data());
                if (col_idx_.size() != num_nz || values_.size() != num_nz) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrix col_idx/values size mismatch with row_ptr.back()");
                }
                detail::validate_csr_col_idx(num_nz, cols_, col_idx_.data());
            }
#endif
        }

        [[nodiscard]] static CsrMatrix from_dense(
            const T* dense,
            std::size_t rows,
            std::size_t cols,
            real_of_t<T> drop_tol = real_of_t<T>{0}
        ) {
            const std::size_t row_ptr_len = detail::checked_add_size(
                rows, 1, "keisan: CsrMatrix::from_dense row_ptr size overflow"
            );
            if (rows != 0 && cols != 0) {
                if (dense == nullptr) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrix::from_dense null pointer");
                }
                (void)detail::checked_mul_size(
                    rows, cols, "keisan: CsrMatrix::from_dense element count overflow"
                );
            }

            aligned_vector<IndexT> row_ptr(row_ptr_len, IndexT{0});
            aligned_vector<IndexT> col_idx;
            aligned_vector<T> values;

            if (rows == 0 || cols == 0) {
                return CsrMatrix(rows, cols, std::move(row_ptr), std::move(col_idx), std::move(values));
            }

            constexpr std::size_t kMaxIndex = static_cast<std::size_t>(std::numeric_limits<IndexT>::max());
            if (cols - 1 > kMaxIndex) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: CsrMatrix::from_dense cols exceeds IndexT capacity");
            }

            std::size_t count = 0;
            const T* row_data = dense;
            for (std::size_t r = 0; r < rows; ++r) {
                row_ptr[r] = static_cast<IndexT>(count);
                for (std::size_t c = 0; c < cols; ++c) {
                    const T& val = row_data[c];
                    const bool keep = detail::exceeds_drop_tol(val, drop_tol);
                    if (keep) {
                        if (count >= kMaxIndex) {
                            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: CsrMatrix::from_dense nnz exceeds IndexT capacity");
                        }
                        col_idx.push_back(static_cast<IndexT>(c));
                        values.push_back(val);
                        ++count;
                    }
                }
                row_data += cols;
            }
            row_ptr[rows] = static_cast<IndexT>(count);
            return CsrMatrix(rows, cols, std::move(row_ptr), std::move(col_idx), std::move(values));
        }

        [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
        [[nodiscard]] std::size_t cols() const noexcept { return cols_; }
        [[nodiscard]] std::size_t nnz() const noexcept { return values_.size(); }
        [[nodiscard]] bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }

        [[nodiscard]] const aligned_vector<IndexT>& row_ptr() const noexcept { return row_ptr_; }
        [[nodiscard]] const aligned_vector<IndexT>& col_idx() const noexcept { return col_idx_; }
        [[nodiscard]] const aligned_vector<T>& values() const noexcept { return values_; }
        [[nodiscard]] aligned_vector<T>& values() noexcept { return values_; }

        [[nodiscard]] CsrMatrixView<T, IndexT> view() noexcept {
            return CsrMatrixView<T, IndexT>(rows_, cols_, row_ptr_.data(), col_idx_.data(), values_.data());
        }

        [[nodiscard]] CsrMatrixView<const T, IndexT> view() const noexcept {
            return CsrMatrixView<const T, IndexT>(rows_, cols_, row_ptr_.data(), col_idx_.data(), values_.data());
        }

        [[nodiscard]] CsrMatrixView<const T, IndexT> const_view() const noexcept {
            return view();
        }

        operator CsrMatrixView<T, IndexT>() noexcept { return view(); }
        operator CsrMatrixView<const T, IndexT>() const noexcept { return view(); }

    private:
        std::size_t rows_ = 0;
        std::size_t cols_ = 0;
        aligned_vector<IndexT> row_ptr_;
        aligned_vector<IndexT> col_idx_;
        aligned_vector<T> values_;
    };

} // namespace keisan
