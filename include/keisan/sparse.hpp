#pragma once

/*
 * keisan/sparse.hpp
 *
 * Zero-allocation Compressed Sparse Row (CSR) matrix views, owning container,
 * OpenMP-accelerated SpMV, and zero-allocation Krylov solvers (CG & GMRES(m)).
 */

#include "kcore.hpp"
#include "kmem.hpp"
#include "kreduce.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
#include <omp.h>
#endif

namespace keisan {

    namespace detail {

        enum class CsrStatus : unsigned char {
            ok = 0,
            overflow,
            null_row_ptr,
            non_zero_base,
            non_monotonic_row_ptr,
            null_col_idx,
            col_out_of_range
        };

        struct SizeCheckResult {
            CsrStatus status;
            std::size_t value;
        };

        struct CsrValidateResult {
            CsrStatus status;
            std::size_t nnz;
        };

        [[nodiscard]] KEISAN_HOST_DEVICE constexpr SizeCheckResult checked_add_size_leaf(
            std::size_t a,
            std::size_t b
        ) noexcept {
            if (a > std::numeric_limits<std::size_t>::max() - b) {
                return {CsrStatus::overflow, 0};
            }
            return {CsrStatus::ok, a + b};
        }

        [[nodiscard]] KEISAN_HOST_DEVICE constexpr SizeCheckResult checked_mul_size_leaf(
            std::size_t a,
            std::size_t b
        ) noexcept {
            if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
                return {CsrStatus::overflow, 0};
            }
            return {CsrStatus::ok, a * b};
        }

        template<typename IndexT>
        [[nodiscard]] KEISAN_HOST_DEVICE constexpr CsrValidateResult validate_csr_row_ptr_leaf(
            std::size_t rows,
            const IndexT* row_ptr
        ) noexcept {
            if (rows == 0) {
                return {CsrStatus::ok, 0};
            }
            if (row_ptr == nullptr) {
                return {CsrStatus::null_row_ptr, 0};
            }
            if (row_ptr[0] != IndexT{0}) {
                return {CsrStatus::non_zero_base, 0};
            }
            for (std::size_t r = 0; r < rows; ++r) {
                if (row_ptr[r + 1] < row_ptr[r]) {
                    return {CsrStatus::non_monotonic_row_ptr, 0};
                }
            }
            return {CsrStatus::ok, static_cast<std::size_t>(row_ptr[rows])};
        }

        template<typename IndexT>
        [[nodiscard]] KEISAN_HOST_DEVICE constexpr CsrStatus validate_csr_col_idx_leaf(
            std::size_t nnz,
            std::size_t cols,
            const IndexT* col_idx
        ) noexcept {
            if (nnz == 0) {
                return CsrStatus::ok;
            }
            if (col_idx == nullptr) {
                return CsrStatus::null_col_idx;
            }
            for (std::size_t k = 0; k < nnz; ++k) {
                if (col_idx[k] < IndexT{0} || static_cast<std::size_t>(col_idx[k]) >= cols) {
                    return CsrStatus::col_out_of_range;
                }
            }
            return CsrStatus::ok;
        }

        template<typename IndexT>
        [[nodiscard]] KEISAN_HOST_DEVICE constexpr CsrValidateResult validate_csr_structure_leaf(
            std::size_t rows,
            std::size_t cols,
            const IndexT* row_ptr,
            const IndexT* col_idx
        ) noexcept {
            const CsrValidateResult rp = validate_csr_row_ptr_leaf(rows, row_ptr);
            if (rp.status != CsrStatus::ok) {
                return rp;
            }
            const CsrStatus ci = validate_csr_col_idx_leaf(rp.nnz, cols, col_idx);
            if (ci != CsrStatus::ok) {
                return {ci, 0};
            }
            return rp;
        }

        [[nodiscard]] constexpr std::size_t checked_add_size(std::size_t a, std::size_t b, const char* msg) {
            const SizeCheckResult res = checked_add_size_leaf(a, b);
            if (res.status != CsrStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, msg);
            }
            return res.value;
        }

        [[nodiscard]] constexpr std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* msg) {
            const SizeCheckResult res = checked_mul_size_leaf(a, b);
            if (res.status != CsrStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::length_error, msg);
            }
            return res.value;
        }

        template<typename IndexT>
        KEISAN_HOST_DEVICE constexpr std::size_t validate_csr_row_ptr(std::size_t rows, const IndexT* row_ptr) {
            const CsrValidateResult res = validate_csr_row_ptr_leaf(rows, row_ptr);
            if (res.status == CsrStatus::null_row_ptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CSR null row_ptr for non-empty matrix");
            } else if (res.status == CsrStatus::non_zero_base) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CSR row_ptr[0] must be 0");
            } else if (res.status == CsrStatus::non_monotonic_row_ptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CSR row_ptr must be non-decreasing");
            }
            return res.nnz;
        }

        template<typename IndexT>
        KEISAN_HOST_DEVICE constexpr void validate_csr_col_idx(std::size_t nnz, std::size_t cols, const IndexT* col_idx) {
            const CsrStatus st = validate_csr_col_idx_leaf(nnz, cols, col_idx);
            if (st == CsrStatus::null_col_idx) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CSR null col_idx for nnz > 0");
            } else if (st == CsrStatus::col_out_of_range) {
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: CSR col_idx out of range");
            }
        }

        template<typename IndexT>
        KEISAN_HOST_DEVICE constexpr void validate_csr_structure(
            std::size_t rows,
            std::size_t cols,
            const IndexT* row_ptr,
            const IndexT* col_idx
        ) {
            const std::size_t nnz = validate_csr_row_ptr(rows, row_ptr);
            validate_csr_col_idx(nnz, cols, col_idx);
        }

    } // namespace detail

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
        [[nodiscard]] constexpr std::size_t nnz() const noexcept {
            return (rows_ > 0 && row_ptr_ != nullptr) ? static_cast<std::size_t>(row_ptr_[rows_]) : 0;
        }
        [[nodiscard]] constexpr bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }

        [[nodiscard]] constexpr const IndexT* row_ptr() const noexcept { return row_ptr_; }
        [[nodiscard]] constexpr const IndexT* col_idx() const noexcept { return col_idx_; }
        [[nodiscard]] constexpr T* values() const noexcept { return values_; }

        [[nodiscard]] constexpr std::span<const IndexT> row_ptrs_span() const noexcept {
            return (rows_ > 0 && row_ptr_ != nullptr)
                ? std::span<const IndexT>(row_ptr_, rows_ + 1)
                : std::span<const IndexT>();
        }

        [[nodiscard]] constexpr std::span<const IndexT> col_indices_span() const noexcept {
            return std::span<const IndexT>(col_idx_, nnz());
        }

        [[nodiscard]] constexpr std::span<T> values_span() const noexcept {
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
                if (row_ptr_.size() != rows_ + 1) {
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
            aligned_vector<IndexT> row_ptr(rows + 1, IndexT{0});
            aligned_vector<IndexT> col_idx;
            aligned_vector<T> values;

            if (rows == 0 || cols == 0) {
                return CsrMatrix(rows, cols, std::move(row_ptr), std::move(col_idx), std::move(values));
            }
            if (dense == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrix::from_dense null pointer");
            }

            constexpr std::size_t kMaxIndex = static_cast<std::size_t>(std::numeric_limits<IndexT>::max());
            if (cols - 1 > kMaxIndex) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: CsrMatrix::from_dense cols exceeds IndexT capacity");
            }

            std::size_t count = 0;
            for (std::size_t r = 0; r < rows; ++r) {
                row_ptr[r] = static_cast<IndexT>(count);
                const T* row_data = dense + r * cols;
                for (std::size_t c = 0; c < cols; ++c) {
                    const T& val = row_data[c];
                    const bool keep = (drop_tol == real_of_t<T>{0})
                        ? (val != T{0})
                        : (std::abs(val) > drop_tol);
                    if (keep) {
                        if (count >= kMaxIndex) {
                            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: CsrMatrix::from_dense nnz exceeds IndexT capacity");
                        }
                        col_idx.push_back(static_cast<IndexT>(c));
                        values.push_back(val);
                        ++count;
                    }
                }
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

    // ============================================================================
    // Zero-Malloc CSR SpMV (with OpenMP support)
    // ============================================================================

    template<typename MatT, typename IndexT, typename VecInT, typename VecOutT>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void spmv(
        CsrMatrixView<MatT, IndexT> matrix,
        std::span<VecInT> input_vec,
        std::span<VecOutT> output_vec
    ) {
        KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.cols(), "keisan: spmv input_vec size mismatch with matrix.cols()");
        KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.rows(), "keisan: spmv output_vec size mismatch with matrix.rows()");
        const std::size_t rows = matrix.rows();
        if (rows == 0) return;

        const std::size_t nnz = matrix.nnz();
        const IndexT* KEISAN_RESTRICT row_ptr = matrix.row_ptr();
        const IndexT* KEISAN_RESTRICT col_idx = matrix.col_idx();
        const MatT* KEISAN_RESTRICT vals = matrix.values();
        const VecInT* KEISAN_RESTRICT x = input_vec.data();
        VecOutT* KEISAN_RESTRICT y = output_vec.data();

#if !defined(KEISAN_NO_CHECKS)
        detail::validate_csr_structure(rows, matrix.cols(), row_ptr, col_idx);
        const std::size_t y_bytes = rows * sizeof(VecOutT);
        if (detail::memory_ranges_overlap(x, matrix.cols() * sizeof(VecInT), y, y_bytes)) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: spmv input_vec and output_vec must not alias");
        }
        if (detail::memory_ranges_overlap(vals, nnz * sizeof(MatT), y, y_bytes) ||
            detail::memory_ranges_overlap(row_ptr, (rows + 1) * sizeof(IndexT), y, y_bytes) ||
            detail::memory_ranges_overlap(col_idx, nnz * sizeof(IndexT), y, y_bytes)) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: spmv output_vec must not alias matrix storage");
        }
#endif
        KEISAN_ASSERT_NO_ALIAS(y, rows * sizeof(VecOutT), x, matrix.cols() * sizeof(VecInT));
        KEISAN_ASSERT_NO_ALIAS(y, rows * sizeof(VecOutT), vals, nnz * sizeof(MatT));
        KEISAN_ASSERT_NO_ALIAS(y, rows * sizeof(VecOutT), row_ptr, (rows + 1) * sizeof(IndexT));
        KEISAN_ASSERT_NO_ALIAS(y, rows * sizeof(VecOutT), col_idx, nnz * sizeof(IndexT));

        if (matrix.cols() == 0 || nnz == 0) {
            std::fill_n(y, rows, VecOutT{0});
            return;
        }

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        #pragma omp parallel for schedule(static) if(rows >= 1024 || nnz >= 4096)
        for (std::ptrdiff_t r_signed = 0; r_signed < static_cast<std::ptrdiff_t>(rows); ++r_signed) {
            const std::size_t r = static_cast<std::size_t>(r_signed);
            const std::size_t row_start = static_cast<std::size_t>(row_ptr[r]);
            const std::size_t row_end = static_cast<std::size_t>(row_ptr[r + 1]);
            VecOutT sum{0};
            for (std::size_t k = row_start; k < row_end; ++k) {
                sum += static_cast<VecOutT>(vals[k]) * static_cast<VecOutT>(x[static_cast<std::size_t>(col_idx[k])]);
            }
            y[r] = sum;
        }
#else
        (void)nnz;
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t row_start = static_cast<std::size_t>(row_ptr[r]);
            const std::size_t row_end = static_cast<std::size_t>(row_ptr[r + 1]);
            VecOutT sum{0};
            for (std::size_t k = row_start; k < row_end; ++k) {
                sum += static_cast<VecOutT>(vals[k]) * static_cast<VecOutT>(x[static_cast<std::size_t>(col_idx[k])]);
            }
            y[r] = sum;
        }
#endif
    }

    template<typename MatT, typename IndexT, typename VecInT, typename VecOutT>
        requires (!std::is_const_v<VecOutT>)
    inline void spmv(
        const CsrMatrix<MatT, IndexT>& matrix,
        std::span<VecInT> input_vec,
        std::span<VecOutT> output_vec
    ) {
        spmv(matrix.view(), input_vec, output_vec);
    }

    // ============================================================================
    // Preconditioners
    // ============================================================================

    template<typename T, typename IndexT = std::size_t>
    class JacobiPreconditioner {
    public:
        using value_type = T;
        using index_type = IndexT;
        using size_type = std::size_t;

        JacobiPreconditioner() noexcept = default;

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        explicit JacobiPreconditioner(CsrMatrixView<MatT, IndexT> A) {
            setup(A);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        explicit JacobiPreconditioner(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(CsrMatrixView<MatT, IndexT> A) {
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: JacobiPreconditioner requires a square matrix");
            const std::size_t n = A.rows();
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_csr_structure(n, A.cols(), A.row_ptr(), A.col_idx());
#endif
            inv_diag_.assign(n, T{1});
            if (n == 0) return;

            const IndexT* KEISAN_RESTRICT row_ptr = A.row_ptr();
            const IndexT* KEISAN_RESTRICT col_idx = A.col_idx();
            const MatT* KEISAN_RESTRICT vals = A.values();
            T* KEISAN_RESTRICT inv_d = inv_diag_.data();

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(n >= 4096)
            for (std::ptrdiff_t r_signed = 0; r_signed < static_cast<std::ptrdiff_t>(n); ++r_signed) {
                const std::size_t r = static_cast<std::size_t>(r_signed);
                const std::size_t row_start = static_cast<std::size_t>(row_ptr[r]);
                const std::size_t row_end = static_cast<std::size_t>(row_ptr[r + 1]);
                T diag_val{0};
                for (std::size_t k = row_start; k < row_end; ++k) {
                    if (static_cast<std::size_t>(col_idx[k]) == r) {
                        diag_val += static_cast<T>(vals[k]);
                    }
                }
                if (diag_val != T{0}) {
                    inv_d[r] = T{1} / diag_val;
                }
            }
#else
            for (std::size_t r = 0; r < n; ++r) {
                const std::size_t row_start = static_cast<std::size_t>(row_ptr[r]);
                const std::size_t row_end = static_cast<std::size_t>(row_ptr[r + 1]);
                T diag_val{0};
                for (std::size_t k = row_start; k < row_end; ++k) {
                    if (static_cast<std::size_t>(col_idx[k]) == r) {
                        diag_val += static_cast<T>(vals[k]);
                    }
                }
                if (diag_val != T{0}) {
                    inv_d[r] = T{1} / diag_val;
                }
            }
#endif
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void apply(std::span<VecInT> in, std::span<VecOutT> out) const {
            const std::size_t n = inv_diag_.size();
            KEISAN_CHECK_SIZE_EQ(in.size(), n, "keisan: JacobiPreconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n, "keisan: JacobiPreconditioner::apply output size mismatch");
            if (n == 0) return;

            const bool exact_inplace =
                (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && (sizeof(VecInT) == sizeof(VecOutT));
#if !defined(KEISAN_NO_CHECKS)
            if (!exact_inplace && detail::memory_ranges_overlap(in.data(), n * sizeof(VecInT), out.data(), n * sizeof(VecOutT))) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: JacobiPreconditioner::apply input and output must not partially overlap");
            }
#endif

            if (exact_inplace) {
                apply_impl<false, VecInT, VecOutT>(n, inv_diag_.data(), in.data(), out.data());
            } else {
                apply_impl<true, VecInT, VecOutT>(n, inv_diag_.data(), in.data(), out.data());
            }
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void operator()(std::span<VecInT> in, std::span<VecOutT> out) const {
            apply(in, out);
        }

        [[nodiscard]] std::size_t size() const noexcept { return inv_diag_.size(); }
        [[nodiscard]] const aligned_vector<T>& inv_diagonal() const noexcept { return inv_diag_; }
        [[nodiscard]] std::span<const T> inv_diagonal_span() const noexcept {
            return std::span<const T>(inv_diag_.data(), inv_diag_.size());
        }

    private:
        template<bool Restrict, typename VecInT, typename VecOutT>
        static void apply_impl(
            std::size_t n,
            const T* KEISAN_RESTRICT d,
            std::conditional_t<Restrict, const VecInT* KEISAN_RESTRICT, const VecInT*> x,
            std::conditional_t<Restrict, VecOutT* KEISAN_RESTRICT, VecOutT*> y
        ) noexcept {
            if constexpr (Restrict) {
                KEISAN_ASSERT_NO_ALIAS(y, n * sizeof(VecOutT), x, n * sizeof(VecInT));
            }
            KEISAN_ASSERT_NO_ALIAS(y, n * sizeof(VecOutT), d, n * sizeof(T));
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(n >= 131072)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                y[i] = static_cast<VecOutT>(d[i]) * static_cast<VecOutT>(x[i]);
            }
#else
            if constexpr (Restrict) {
                KEISAN_PRAGMA_SIMD
                for (std::size_t i = 0; i < n; ++i) {
                    y[i] = static_cast<VecOutT>(d[i]) * static_cast<VecOutT>(x[i]);
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    y[i] = static_cast<VecOutT>(d[i]) * static_cast<VecOutT>(x[i]);
                }
            }
#endif
        }
        aligned_vector<T> inv_diag_;
    };

    template<typename T, typename IndexT = std::size_t>
    class BlockJacobiPreconditioner {
    public:
        using value_type = T;
        using index_type = IndexT;
        using size_type = std::size_t;

        BlockJacobiPreconditioner() noexcept = default;

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        BlockJacobiPreconditioner(CsrMatrixView<MatT, IndexT> A, std::size_t block_size) {
            setup(A, block_size);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        BlockJacobiPreconditioner(const CsrMatrix<MatT, IndexT>& A, std::size_t block_size) {
            setup(A.view(), block_size);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(CsrMatrixView<MatT, IndexT> A, std::size_t block_size) {
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: BlockJacobiPreconditioner requires a square matrix");
            if (block_size == 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: BlockJacobiPreconditioner block_size must be >= 1");
            }
            const std::size_t n = A.rows();
            if (n % block_size != 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: BlockJacobiPreconditioner matrix size must be divisible by block_size");
            }

            n_ = n;
            block_size_ = block_size;
            num_blocks_ = n / block_size;
            if (n == 0) {
                inv_blocks_.clear();
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_csr_structure(n, A.cols(), A.row_ptr(), A.col_idx());
#endif
            const std::size_t bs_sq = detail::checked_mul_size(block_size, block_size, "keisan: BlockJacobiPreconditioner block_size overflow");
            const std::size_t total_inv = detail::checked_mul_size(num_blocks_, bs_sq, "keisan: BlockJacobiPreconditioner storage size overflow");
            inv_blocks_.assign(total_inv, T{0});

            const IndexT* KEISAN_RESTRICT row_ptr = A.row_ptr();
            const IndexT* KEISAN_RESTRICT col_idx = A.col_idx();
            const MatT* KEISAN_RESTRICT vals = A.values();

            aligned_vector<T> work(block_size * block_size, T{0});
            const std::size_t bs = block_size;
            using RealT = real_of_t<T>;

            auto set_identity = [&](T* blk) noexcept {
                std::fill_n(blk, bs * bs, T{0});
                for (std::size_t i = 0; i < bs; ++i) {
                    blk[i * bs + i] = T{1};
                }
            };

            for (std::size_t b = 0; b < num_blocks_; ++b) {
                const std::size_t row_base = b * bs;
                T* inv_blk = inv_blocks_.data() + b * bs * bs;
                std::fill_n(work.data(), bs * bs, T{0});
                set_identity(inv_blk);

                for (std::size_t r = 0; r < bs; ++r) {
                    const std::size_t global_r = row_base + r;
                    const std::size_t r_start = static_cast<std::size_t>(row_ptr[global_r]);
                    const std::size_t r_end = static_cast<std::size_t>(row_ptr[global_r + 1]);
                    for (std::size_t k = r_start; k < r_end; ++k) {
                        const std::size_t global_c = static_cast<std::size_t>(col_idx[k]);
                        if (global_c >= row_base && global_c < row_base + bs) {
                            work[r * bs + (global_c - row_base)] += static_cast<T>(vals[k]);
                        }
                    }
                }

                // Gauss-Jordan inversion with partial pivoting
                bool singular = false;
                for (std::size_t i = 0; i < bs * bs; ++i) {
                    if (!std::isfinite(std::abs(work[i]))) {
                        singular = true;
                        break;
                    }
                }
                for (std::size_t col = 0; !singular && col < bs; ++col) {
                    std::size_t piv = col;
                    RealT best = std::abs(work[col * bs + col]);
                    for (std::size_t r = col + 1; r < bs; ++r) {
                        const RealT cand = std::abs(work[r * bs + col]);
                        if (cand > best) {
                            best = cand;
                            piv = r;
                        }
                    }
                    if (!(best > RealT{0}) || !std::isfinite(best)) {
                        singular = true;
                        break;
                    }
                    if (piv != col) {
                        for (std::size_t c = 0; c < bs; ++c) {
                            std::swap(work[col * bs + c], work[piv * bs + c]);
                            std::swap(inv_blk[col * bs + c], inv_blk[piv * bs + c]);
                        }
                    }
                    const T inv_piv = T{1} / work[col * bs + col];
                    for (std::size_t c = 0; c < bs; ++c) {
                        work[col * bs + c] *= inv_piv;
                        inv_blk[col * bs + c] *= inv_piv;
                    }
                    for (std::size_t r = 0; r < bs; ++r) {
                        if (r == col) continue;
                        const T factor = work[r * bs + col];
                        if (factor == T{0}) continue;
                        for (std::size_t c = 0; c < bs; ++c) {
                            work[r * bs + c] -= factor * work[col * bs + c];
                            inv_blk[r * bs + c] -= factor * inv_blk[col * bs + c];
                        }
                    }
                }
                if (singular) {
                    set_identity(inv_blk);
                }
            }
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(const CsrMatrix<MatT, IndexT>& A, std::size_t block_size) {
            setup(A.view(), block_size);
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void apply(std::span<VecInT> in, std::span<VecOutT> out) const {
            KEISAN_CHECK_SIZE_EQ(in.size(), n_, "keisan: BlockJacobiPreconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n_, "keisan: BlockJacobiPreconditioner::apply output size mismatch");
            if (n_ == 0) return;

            const std::size_t bs = block_size_;
            const bool exact_inplace = (bs == 1)
                && (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && (sizeof(VecInT) == sizeof(VecOutT));

#if !defined(KEISAN_NO_CHECKS)
            if (!exact_inplace && detail::memory_ranges_overlap(in.data(), n_ * sizeof(VecInT), out.data(), n_ * sizeof(VecOutT))) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: BlockJacobiPreconditioner::apply input and output must not alias");
            }
#endif

            if (exact_inplace) {
                apply_impl<false, VecInT, VecOutT>(in.data(), out.data());
            } else {
                apply_impl<true, VecInT, VecOutT>(in.data(), out.data());
            }
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void operator()(std::span<VecInT> in, std::span<VecOutT> out) const {
            apply(in, out);
        }

        [[nodiscard]] std::size_t size() const noexcept { return n_; }
        [[nodiscard]] std::size_t block_size() const noexcept { return block_size_; }
        [[nodiscard]] std::size_t num_blocks() const noexcept { return num_blocks_; }
        [[nodiscard]] const aligned_vector<T>& inv_blocks() const noexcept { return inv_blocks_; }
        [[nodiscard]] std::span<const T> inv_blocks_span() const noexcept {
            return std::span<const T>(inv_blocks_.data(), inv_blocks_.size());
        }

    private:
        template<bool Restrict, typename VecInT, typename VecOutT>
        void apply_impl(
            std::conditional_t<Restrict, const VecInT* KEISAN_RESTRICT, const VecInT*> x,
            std::conditional_t<Restrict, VecOutT* KEISAN_RESTRICT, VecOutT*> y
        ) const noexcept {
            const T* KEISAN_RESTRICT blks = inv_blocks_.data();
            if constexpr (Restrict) {
                KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), x, n_ * sizeof(VecInT));
            }
            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), blks, inv_blocks_.size() * sizeof(T));
            const std::size_t bs = block_size_;
            auto apply_block = [&](std::size_t b) noexcept {
                if constexpr (!Restrict) {
                    // exact_inplace only happens when block_size_ == 1
                    y[b] = static_cast<VecOutT>(blks[b]) * static_cast<VecOutT>(x[b]);
                } else {
                    const std::size_t base = b * bs;
                    const T* KEISAN_RESTRICT blk = blks + b * bs * bs;
                    for (std::size_t r = 0; r < bs; ++r) {
                        VecOutT sum{0};
                        const T* KEISAN_RESTRICT row = blk + r * bs;
                        for (std::size_t c = 0; c < bs; ++c) {
                            sum += static_cast<VecOutT>(row[c]) * static_cast<VecOutT>(x[base + c]);
                        }
                        y[base + r] = sum;
                    }
                }
            };

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(num_blocks_ >= 1024)
            for (std::ptrdiff_t b_signed = 0; b_signed < static_cast<std::ptrdiff_t>(num_blocks_); ++b_signed) {
                apply_block(static_cast<std::size_t>(b_signed));
            }
#else
            for (std::size_t b = 0; b < num_blocks_; ++b) {
                apply_block(b);
            }
#endif
        }
        std::size_t n_ = 0;
        std::size_t block_size_ = 0;
        std::size_t num_blocks_ = 0;
        aligned_vector<T> inv_blocks_;
    };

    template<typename T, typename IndexT = std::size_t>
    class Ilu0Preconditioner {
    public:
        using value_type = T;
        using index_type = IndexT;
        using size_type = std::size_t;

        Ilu0Preconditioner() noexcept = default;

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        explicit Ilu0Preconditioner(CsrMatrixView<MatT, IndexT> A) {
            setup(A);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        explicit Ilu0Preconditioner(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void analyze(CsrMatrixView<MatT, IndexT> A) {
            analyzed_ = false;
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: Ilu0Preconditioner requires a square matrix");
            const std::size_t n = A.rows();
            n_ = n;
            expected_a_nnz_ = A.nnz();
            row_ptr_.assign(n + 1, IndexT{0});
            col_idx_.clear();
            diag_idx_.assign(n, IndexT{0});
            a_to_lu_.assign(expected_a_nnz_, IndexT{0});
            col_marker_.assign(n, kInvalidIndex);
            lu_vals_.clear();
            if (n == 0) {
                analyzed_ = true;
                return;
            }

            const IndexT* a_row_ptr = A.row_ptr();
            const IndexT* a_col_idx = A.col_idx();
            const std::size_t validated_nnz = detail::validate_csr_row_ptr(n, a_row_ptr);
            if (validated_nnz != expected_a_nnz_) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner row_ptr[rows] mismatch with nnz");
            }
            if (expected_a_nnz_ > 0 && a_col_idx == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner null col_idx for nnz > 0");
            }

            constexpr std::size_t kMaxValidPos = static_cast<std::size_t>(kInvalidIndex);
            col_idx_.reserve(expected_a_nnz_ + n);

            for (std::size_t r = 0; r < n; ++r) {
                const std::size_t r_start = static_cast<std::size_t>(a_row_ptr[r]);
                const std::size_t r_end = static_cast<std::size_t>(a_row_ptr[r + 1]);
                const std::size_t lu_row_start = col_idx_.size();
                if (lu_row_start >= kMaxValidPos) {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                }
                row_ptr_[r] = static_cast<IndexT>(lu_row_start);

                bool has_diag = false;
                for (std::size_t k = r_start; k < r_end; ++k) {
                    const IndexT raw_c = a_col_idx[k];
                    if (raw_c < IndexT{0} || static_cast<std::size_t>(raw_c) >= n) {
                        KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: Ilu0Preconditioner column index out of range");
                    }
                    const std::size_t c = static_cast<std::size_t>(raw_c);
                    if (col_marker_[c] == kInvalidIndex) {
                        col_marker_[c] = IndexT{1};
                        if (col_idx_.size() >= kMaxValidPos) {
                            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                        }
                        col_idx_.push_back(static_cast<IndexT>(c));
                        if (c == r) has_diag = true;
                    }
                }
                if (!has_diag) {
                    if (col_idx_.size() >= kMaxValidPos) {
                        KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                    }
                    col_idx_.push_back(static_cast<IndexT>(r));
                }

                const std::size_t lu_row_end = col_idx_.size();
                std::sort(
                    col_idx_.begin() + static_cast<std::ptrdiff_t>(lu_row_start),
                    col_idx_.begin() + static_cast<std::ptrdiff_t>(lu_row_end)
                );

                // Reset markers for row r
                for (std::size_t k = r_start; k < r_end; ++k) {
                    col_marker_[static_cast<std::size_t>(a_col_idx[k])] = kInvalidIndex;
                }

                auto row_begin_it = col_idx_.begin() + static_cast<std::ptrdiff_t>(lu_row_start);
                auto row_end_it = col_idx_.begin() + static_cast<std::ptrdiff_t>(lu_row_end);
                auto diag_it = std::lower_bound(row_begin_it, row_end_it, static_cast<IndexT>(r));
                diag_idx_[r] = static_cast<IndexT>(static_cast<std::size_t>(diag_it - col_idx_.begin()));

                for (std::size_t k = r_start; k < r_end; ++k) {
                    auto it = std::lower_bound(row_begin_it, row_end_it, a_col_idx[k]);
                    a_to_lu_[k] = static_cast<IndexT>(static_cast<std::size_t>(it - col_idx_.begin()));
                }
            }
            row_ptr_[n] = static_cast<IndexT>(col_idx_.size());
            lu_vals_.assign(col_idx_.size(), T{0});
            analyzed_ = true;
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void analyze(const CsrMatrix<MatT, IndexT>& A) {
            analyze(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void factorize(CsrMatrixView<MatT, IndexT> A) {
            if (!analyzed_) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: Ilu0Preconditioner::factorize called before analyze");
            }
            KEISAN_CHECK_SIZE_EQ(A.rows(), n_, "keisan: Ilu0Preconditioner::factorize matrix rows mismatch");
            KEISAN_CHECK_SIZE_EQ(A.cols(), n_, "keisan: Ilu0Preconditioner::factorize matrix cols mismatch");
            KEISAN_CHECK_SIZE_EQ(A.nnz(), expected_a_nnz_, "keisan: Ilu0Preconditioner::factorize matrix nnz mismatch");
            if (n_ == 0) return;

            std::fill_n(lu_vals_.data(), lu_vals_.size(), T{0});
            const MatT* KEISAN_RESTRICT a_vals = A.values();
            const IndexT* KEISAN_RESTRICT map = a_to_lu_.data();
            T* KEISAN_RESTRICT lu = lu_vals_.data();
            for (std::size_t k = 0; k < expected_a_nnz_; ++k) {
                lu[static_cast<std::size_t>(map[k])] += static_cast<T>(a_vals[k]);
            }

            const IndexT* KEISAN_RESTRICT rptr = row_ptr_.data();
            const IndexT* KEISAN_RESTRICT cidx = col_idx_.data();
            const IndexT* KEISAN_RESTRICT didx = diag_idx_.data();
            IndexT* KEISAN_RESTRICT marker = col_marker_.data();

            for (std::size_t i = 0; i < n_; ++i) {
                const std::size_t row_start = static_cast<std::size_t>(rptr[i]);
                const std::size_t row_end = static_cast<std::size_t>(rptr[i + 1]);
                const std::size_t diag_i = static_cast<std::size_t>(didx[i]);

                for (std::size_t p = row_start; p < row_end; ++p) {
                    marker[static_cast<std::size_t>(cidx[p])] = static_cast<IndexT>(p);
                }

                for (std::size_t p = row_start; p < diag_i; ++p) {
                    const std::size_t k = static_cast<std::size_t>(cidx[p]);
                    const std::size_t k_diag = static_cast<std::size_t>(didx[k]);
                    const T u_kk = lu[k_diag];
                    if (u_kk == T{0}) {
                        lu[p] = T{0};
                        continue;
                    }
                    const T l_ik = lu[p] / u_kk;
                    lu[p] = l_ik;

                    const std::size_t k_end = static_cast<std::size_t>(rptr[k + 1]);
                    for (std::size_t q = k_diag + 1; q < k_end; ++q) {
                        const IndexT pos_ij = marker[static_cast<std::size_t>(cidx[q])];
                        if (pos_ij != kInvalidIndex) {
                            lu[static_cast<std::size_t>(pos_ij)] -= l_ik * lu[q];
                        }
                    }
                }

                for (std::size_t p = row_start; p < row_end; ++p) {
                    marker[static_cast<std::size_t>(cidx[p])] = kInvalidIndex;
                }

                if (lu[diag_i] == T{0}) {
                    lu[diag_i] = T{1};
                }
            }
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void factorize(const CsrMatrix<MatT, IndexT>& A) {
            factorize(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void update(CsrMatrixView<MatT, IndexT> A) {
            factorize(A);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void update(const CsrMatrix<MatT, IndexT>& A) {
            factorize(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(CsrMatrixView<MatT, IndexT> A) {
            analyze(A);
            factorize(A);
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void apply(std::span<VecInT> in, std::span<VecOutT> out) const {
            KEISAN_CHECK_SIZE_EQ(in.size(), n_, "keisan: Ilu0Preconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n_, "keisan: Ilu0Preconditioner::apply output size mismatch");
            if (n_ == 0) return;

            [[maybe_unused]] const bool exact_inplace =
                (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && (sizeof(VecInT) == sizeof(VecOutT));
#if !defined(KEISAN_NO_CHECKS)
            if (!exact_inplace && detail::memory_ranges_overlap(in.data(), n_ * sizeof(VecInT), out.data(), n_ * sizeof(VecOutT))) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::apply input and output must not partially overlap");
            }
#endif

            const VecInT* x = in.data();
            VecOutT* y = out.data();
            const IndexT* KEISAN_RESTRICT rptr = row_ptr_.data();
            const IndexT* KEISAN_RESTRICT cidx = col_idx_.data();
            const IndexT* KEISAN_RESTRICT didx = diag_idx_.data();
            const T* KEISAN_RESTRICT lu = lu_vals_.data();

            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), lu, lu_vals_.size() * sizeof(T));
            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), rptr, row_ptr_.size() * sizeof(IndexT));
            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), cidx, col_idx_.size() * sizeof(IndexT));
            KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), didx, diag_idx_.size() * sizeof(IndexT));
            if (!exact_inplace) {
                KEISAN_ASSERT_NO_ALIAS(y, n_ * sizeof(VecOutT), x, n_ * sizeof(VecInT));
            }

            // Forward substitution: L * y = x (unit diagonal on L)
            for (std::size_t i = 0; i < n_; ++i) {
                const std::size_t row_start = static_cast<std::size_t>(rptr[i]);
                const std::size_t diag_i = static_cast<std::size_t>(didx[i]);
                VecOutT sum = static_cast<VecOutT>(x[i]);
                for (std::size_t p = row_start; p < diag_i; ++p) {
                    sum -= static_cast<VecOutT>(lu[p]) * y[static_cast<std::size_t>(cidx[p])];
                }
                y[i] = sum;
            }

            // Backward substitution: U * out = y
            for (std::size_t i = n_; i-- > 0;) {
                const std::size_t diag_i = static_cast<std::size_t>(didx[i]);
                const std::size_t row_end = static_cast<std::size_t>(rptr[i + 1]);
                VecOutT sum = y[i];
                for (std::size_t p = diag_i + 1; p < row_end; ++p) {
                    sum -= static_cast<VecOutT>(lu[p]) * y[static_cast<std::size_t>(cidx[p])];
                }
                y[i] = sum / static_cast<VecOutT>(lu[diag_i]);
            }
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void operator()(std::span<VecInT> in, std::span<VecOutT> out) const {
            apply(in, out);
        }

        [[nodiscard]] std::size_t size() const noexcept { return n_; }
        [[nodiscard]] std::size_t nnz() const noexcept { return lu_vals_.size(); }
        [[nodiscard]] const aligned_vector<T>& lu_values() const noexcept { return lu_vals_; }
        [[nodiscard]] std::span<const T> lu_values_span() const noexcept {
            return std::span<const T>(lu_vals_.data(), lu_vals_.size());
        }

    private:
        static constexpr IndexT kInvalidIndex = std::numeric_limits<IndexT>::max();

        std::size_t n_ = 0;
        std::size_t expected_a_nnz_ = 0;
        bool analyzed_ = false;
        aligned_vector<IndexT> row_ptr_;
        aligned_vector<IndexT> col_idx_;
        aligned_vector<IndexT> diag_idx_;
        aligned_vector<IndexT> a_to_lu_;
        aligned_vector<IndexT> col_marker_;
        aligned_vector<T> lu_vals_;
    };

    // ============================================================================
    // Zero-Malloc Krylov Solvers (CG & Restarted GMRES(m))
    // ============================================================================

    enum class KrylovStatus {
        converged,
        max_iterations,
        stagnated,
        breakdown,
        non_finite
    };

    template<typename RealT = double>
    struct KrylovResult {
        bool converged = false;
        std::size_t iterations = 0;
        RealT residual_norm = RealT{0};
        bool stagnated = false;
        KrylovStatus status = KrylovStatus::max_iterations;
    };

    [[nodiscard]] constexpr std::size_t cg_scratch_size(std::size_t n) noexcept {
        return 3 * n;
    }

    [[nodiscard]] constexpr std::size_t cg_preconditioned_scratch_size(std::size_t n) noexcept {
        return 4 * n;
    }

    [[nodiscard]] constexpr std::size_t gmres_scratch_size(std::size_t n, std::size_t restart = 30) {
        const std::size_t rp1 = detail::checked_add_size(restart, 1, "keisan: gmres_scratch_size overflow");
        const std::size_t v_size = detail::checked_mul_size(rp1, n, "keisan: gmres_scratch_size overflow");
        const std::size_t h_size = detail::checked_mul_size(rp1, restart, "keisan: gmres_scratch_size overflow");
        const std::size_t aux_base = detail::checked_mul_size(4, restart, "keisan: gmres_scratch_size overflow");
        const std::size_t aux_size = detail::checked_add_size(aux_base, 1, "keisan: gmres_scratch_size overflow");
        return detail::checked_add_size(
            detail::checked_add_size(v_size, h_size, "keisan: gmres_scratch_size overflow"),
            aux_size,
            "keisan: gmres_scratch_size overflow"
        );
    }

    [[nodiscard]] constexpr std::size_t gmres_preconditioned_scratch_size(std::size_t n, std::size_t restart = 30) {
        return detail::checked_add_size(
            gmres_scratch_size(n, restart),
            n,
            "keisan: gmres_preconditioned_scratch_size overflow"
        );
    }

    [[nodiscard]] constexpr std::size_t bicgstab_scratch_size(std::size_t n) noexcept {
        return 6 * n;
    }

    [[nodiscard]] constexpr std::size_t bicgstab_preconditioned_scratch_size(std::size_t n) noexcept {
        return bicgstab_scratch_size(n) + n;
    }

    namespace detail {
        struct IdentityPrecondTag {};
        struct NoopObserverTag {};

        template<typename Fn, typename RealT>
        concept KrylovObserver = std::invocable<Fn&, std::size_t, RealT>;

        template<typename RealT>
        struct StagnationTracker {
            RealT flat_tol;
            std::size_t window;
            RealT best_r_norm;
            RealT prev_r_norm;
            std::size_t flat_iters = 0;
            bool track_best = true;

            explicit StagnationTracker(RealT initial_r_norm, std::size_t stagnation_window = 16, bool use_best = true) noexcept
                : flat_tol(RealT{64} * std::numeric_limits<RealT>::epsilon()),
                  window(stagnation_window),
                  best_r_norm(initial_r_norm),
                  prev_r_norm(initial_r_norm),
                  track_best(use_best) {}

            void reset(RealT r_norm) noexcept {
                best_r_norm = r_norm;
                prev_r_norm = r_norm;
                flat_iters = 0;
            }

            [[nodiscard]] bool update(RealT r_norm) noexcept {
                if (track_best && r_norm < best_r_norm * (RealT{1} - flat_tol)) {
                    best_r_norm = r_norm;
                    flat_iters = 0;
                } else {
                    const RealT ref = track_best ? best_r_norm : prev_r_norm;
                    if (std::abs(r_norm - prev_r_norm) <= flat_tol * (ref > RealT{0} ? ref : RealT{1})) {
                        ++flat_iters;
                        if (flat_iters >= window) {
                            prev_r_norm = r_norm;
                            return true;
                        }
                    } else {
                        flat_iters = 0;
                    }
                }
                prev_r_norm = r_norm;
                return false;
            }
        };

        template<typename T>
        inline void apply_givens_rotation(T h0, T h1, real_of_t<T>& cs, T& sn, T& r_out) noexcept {
            using RealT = real_of_t<T>;
            const RealT abs0 = std::abs(h0);
            const RealT abs1 = std::abs(h1);
            if (abs1 == RealT{0}) {
                cs = RealT{1};
                sn = T{0};
                r_out = h0;
                return;
            }
            if (abs0 == RealT{0}) {
                cs = RealT{0};
                if constexpr (is_complex_v<T>) {
                    sn = std::conj(h1) / abs1;
                } else {
                    sn = (h1 > RealT{0}) ? RealT{1} : RealT{-1};
                }
                r_out = static_cast<T>(abs1);
                return;
            }
            const RealT denom = std::hypot(abs0, abs1);
            cs = abs0 / denom;
            if constexpr (is_complex_v<T>) {
                const T phase = h0 / abs0;
                sn = phase * (std::conj(h1) / denom);
                r_out = phase * denom;
            } else {
                const RealT sign = (h0 > RealT{0}) ? RealT{1} : RealT{-1};
                sn = sign * (h1 / denom);
                r_out = sign * denom;
            }
        }
    } // namespace detail

    namespace detail {
        template<bool HasPrecond, bool HasObserver = false, typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn = NoopObserverTag>
        inline KrylovResult<real_of_t<VecT>> cg_solve_impl(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch,
            PrecondFn&& apply_precond,
            ObserverFn&& observer,
            real_of_t<VecT> rtol,
            std::size_t max_iters,
            real_of_t<VecT> atol
        ) {
            using namespace keisan::ops;
            using RealT = real_of_t<VecT>;
            const std::size_t n = A.rows();
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: cg_solve requires a square matrix");
            KEISAN_CHECK_SIZE_EQ(b.size(), n, "keisan: cg_solve b size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), n, "keisan: cg_solve x size mismatch");
            const std::size_t req = HasPrecond ? cg_preconditioned_scratch_size(n) : cg_scratch_size(n);
            if (scratch.size() < req) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: cg_solve scratch span too small");
            }
            if (n == 0) {
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }

            std::span<VecT> r = scratch.subspan(0, n);
            std::span<VecT> p = HasPrecond ? scratch.subspan(2 * n, n) : scratch.subspan(n, n);
            std::span<VecT> Ap = HasPrecond ? scratch.subspan(3 * n, n) : scratch.subspan(2 * n, n);
            std::span<VecT> z{};
            if constexpr (HasPrecond) {
                z = scratch.subspan(n, n);
            } else {
                (void)apply_precond;
            }

            if constexpr (!HasObserver) {
                (void)observer;
            }

            const RealT b_norm = norm_l2(b);
            if (!std::isfinite(b_norm)) {
                return KrylovResult<RealT>{false, 0, b_norm, false, KrylovStatus::non_finite};
            }
            if (b_norm == RealT{0}) {
                std::fill_n(x.data(), n, VecT{0});
                if constexpr (HasObserver) {
                    observer(std::size_t{0}, RealT{0});
                }
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }
            const RealT tol_abs = (atol > RealT{0} ? atol : RealT{0}) + (rtol > RealT{0} ? rtol : RealT{0}) * b_norm;

            // r = b - A * x
            spmv(A, x, Ap);
            assign_into(r.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(Ap.data(), n));

            RealT r_norm = norm_l2(r);
            if (!std::isfinite(r_norm)) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::non_finite};
            }
            if constexpr (HasObserver) {
                observer(std::size_t{0}, r_norm);
            }
            if (r_norm <= tol_abs) {
                return KrylovResult<RealT>{true, 0, r_norm, false, KrylovStatus::converged};
            }
            if (max_iters == 0) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::max_iterations};
            }

            if constexpr (HasPrecond) {
                apply_precond(std::span<const VecT>(r.data(), n), z);
                assign_into(p.data(), n, std::span<const VecT>(z.data(), n));
            } else {
                assign_into(p.data(), n, std::span<const VecT>(r.data(), n));
            }
            RealT rz_old = std::real(HasPrecond ? dot_conj(r, z) : dot_conj(r, r));
            if (!std::isfinite(rz_old) || rz_old <= RealT{0}) {
                return KrylovResult<RealT>{false, 0, r_norm, false,
                    std::isfinite(rz_old) ? KrylovStatus::breakdown : KrylovStatus::non_finite};
            }

            detail::StagnationTracker<RealT> stagnation(r_norm, 16);

            for (std::size_t iter = 1; iter <= max_iters; ++iter) {
                spmv(A, p, Ap);
                const RealT pAp = std::real(dot_conj(p, Ap));
                if (!std::isfinite(pAp)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }
                if (!(pAp > RealT{0})) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::breakdown};
                }

                const VecT alpha = static_cast<VecT>(rz_old / pAp);
                if (!std::isfinite(std::real(alpha)) || !std::isfinite(std::imag(alpha))) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }
                if (alpha == VecT{0}) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, true, KrylovStatus::stagnated};
                }
                // Stage r_cand in r and x_cand in Ap before committing to x so non_finite never corrupts x
                assign_into(r.data(), n, std::span<const VecT>(r.data(), n) - alpha * std::span<const VecT>(Ap.data(), n));

                r_norm = norm_l2(r);
                if (!std::isfinite(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(Ap.data(), n, std::span<const VecT>(x.data(), n) + alpha * std::span<const VecT>(p.data(), n));
                if (!std::isfinite(norm_l2(Ap))) {
                    return KrylovResult<RealT>{false, iter, std::numeric_limits<RealT>::quiet_NaN(), false, KrylovStatus::non_finite};
                }
                assign_into(x.data(), n, std::span<const VecT>(Ap.data(), n));
                if constexpr (HasObserver) {
                    observer(iter, r_norm);
                }
                if (r_norm <= tol_abs) {
                    return KrylovResult<RealT>{true, iter, r_norm, false, KrylovStatus::converged};
                }

                if (stagnation.update(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, true, KrylovStatus::stagnated};
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(r.data(), n), z);
                }
                const RealT rz_new = std::real(HasPrecond ? dot_conj(r, z) : dot_conj(r, r));
                if (!std::isfinite(rz_new)) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                if (rz_old == RealT{0} || rz_new <= RealT{0}) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                }
                const VecT beta = static_cast<VecT>(rz_new / rz_old);
                const std::span<const VecT> dir = HasPrecond
                    ? std::span<const VecT>(z.data(), n)
                    : std::span<const VecT>(r.data(), n);
                assign_into(p.data(), n, dir + beta * std::span<const VecT>(p.data(), n));
                rz_old = rz_new;
            }

            return KrylovResult<RealT>{false, max_iters, r_norm, false, KrylovStatus::max_iterations};
        }
    } // namespace detail

    // Zero-malloc Conjugate Gradient (requires scratch.size() >= 3 * A.rows())
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::cg_solve_impl<false, false>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, detail::NoopObserverTag{}, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::cg_solve_impl<false, true>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, std::forward<ObserverFn>(observer), rtol, max_iters, atol
        );
    }

    // Zero-malloc Preconditioned Conjugate Gradient (requires scratch.size() >= 4 * A.rows())
    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::cg_solve_impl<true, false>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), detail::NoopObserverTag{}, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::cg_solve_impl<true, true>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol
        );
    }

    // WorkspaceArena overloads for Conjugate Gradient
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(cg_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(cg_preconditioned_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(cg_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(cg_preconditioned_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, scratch, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, scratch, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, arena, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, arena, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    namespace detail {

        template<bool HasPrecond, bool HasObserver = false, typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn = NoopObserverTag>
        inline KrylovResult<real_of_t<VecT>> gmres_solve_impl(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch,
            PrecondFn&& apply_precond,
            ObserverFn&& observer,
            std::size_t restart,
            real_of_t<VecT> rtol,
            std::size_t max_iters,
            real_of_t<VecT> atol
        ) {
            using namespace keisan::ops;
            using RealT = real_of_t<VecT>;
            const std::size_t n = A.rows();
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: gmres_solve requires a square matrix");
            KEISAN_CHECK_SIZE_EQ(b.size(), n, "keisan: gmres_solve b size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), n, "keisan: gmres_solve x size mismatch");
#if !defined(KEISAN_NO_CHECKS)
            if (detail::memory_ranges_overlap(b.data(), n * sizeof(B_T), x.data(), n * sizeof(VecT))) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gmres_solve b and x must not alias");
            }
#endif
            if (restart == 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gmres_solve restart must be >= 1");
            }
            const std::size_t required_scratch = HasPrecond
                ? gmres_preconditioned_scratch_size(n, restart)
                : gmres_scratch_size(n, restart);
            if (scratch.size() < required_scratch) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gmres_solve scratch span too small");
            }
            if (n == 0) {
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }

            if constexpr (!HasObserver) {
                (void)observer;
            }
            const RealT b_norm = norm_l2(b);
            if (!std::isfinite(b_norm)) {
                return KrylovResult<RealT>{false, 0, b_norm, false, KrylovStatus::non_finite};
            }
            if (b_norm == RealT{0}) {
                std::fill_n(x.data(), n, VecT{0});
                if constexpr (HasObserver) {
                    observer(std::size_t{0}, RealT{0});
                }
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }
            const RealT tol_abs = (atol > RealT{0} ? atol : RealT{0}) + (rtol > RealT{0} ? rtol : RealT{0}) * b_norm;

            // Partition scratch buffer:
            // V: (restart + 1) * n
            // H: (restart + 1) * restart  (stored column-major: H(i, j) = H[j * (restart + 1) + i])
            // cs: restart
            // sn: restart
            // g: restart + 1
            // y: restart
            // z (preconditioned only): n
            const std::size_t ldH = restart + 1;
            std::span<VecT> V_all = scratch.subspan(0, (restart + 1) * n);
            std::span<VecT> H = scratch.subspan((restart + 1) * n, ldH * restart);
            std::span<VecT> cs_buf = scratch.subspan((restart + 1) * n + ldH * restart, restart);
            std::span<VecT> sn_buf = scratch.subspan((restart + 1) * n + ldH * restart + restart, restart);
            std::span<VecT> g = scratch.subspan((restart + 1) * n + ldH * restart + 2 * restart, restart + 1);
            std::span<VecT> y = scratch.subspan((restart + 1) * n + ldH * restart + 3 * restart + 1, restart);
            std::span<VecT> z{};
            if constexpr (HasPrecond) {
                z = scratch.subspan(gmres_scratch_size(n, restart), n);
            } else {
                (void)apply_precond;
            }

            auto V_col = [&](std::size_t col) noexcept -> std::span<VecT> {
                return V_all.subspan(col * n, n);
            };
            auto H_at = [&](std::size_t row, std::size_t col) noexcept -> VecT& {
                return H[col * ldH + row];
            };

            RealT beta = RealT{0};
            RealT res_norm = RealT{0};

            // Recompute residual r0 = b - A * x into V_col(0) (use V_col(1) temporarily for A*x)
            auto recompute_residual = [&](std::size_t iters, bool notify_observer, KrylovResult<RealT>& result) -> bool {
                std::span<VecT> v0 = V_col(0);
                std::span<VecT> tmp = V_col(1);
                spmv(A, x, tmp);
                assign_into(v0.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(tmp.data(), n));

                beta = norm_l2(v0);
                res_norm = beta;
                if (!std::isfinite(beta)) {
                    result = KrylovResult<RealT>{false, iters, res_norm, false, KrylovStatus::non_finite};
                    return true;
                }
                if constexpr (HasObserver) {
                    if (notify_observer) {
                        observer(std::size_t{0}, res_norm);
                    }
                }
                if (res_norm <= tol_abs) {
                    result = KrylovResult<RealT>{true, iters, res_norm, false, KrylovStatus::converged};
                    return true;
                }
                return false;
            };

            KrylovResult<RealT> early_result{};
            if (recompute_residual(0, true, early_result)) {
                return early_result;
            }
            detail::StagnationTracker<RealT> stagnation(res_norm, 10, false);
            if (max_iters == 0) {
                return KrylovResult<RealT>{false, 0, res_norm, false, KrylovStatus::max_iterations};
            }

            std::size_t total_iters = 0;

            while (total_iters < max_iters) {
                std::span<VecT> v0 = V_col(0);
                if (total_iters > 0 && recompute_residual(total_iters, false, early_result)) {
                    return early_result;
                }

                assign_into(v0.data(), n, static_cast<VecT>(RealT{1} / beta) * std::span<const VecT>(v0.data(), n));
                std::fill_n(g.data(), g.size(), VecT{0});
                g[0] = static_cast<VecT>(beta);

                std::size_t inner_dim = 0;
                bool cycle_stagnated = false;
                bool cycle_breakdown = false;
                for (std::size_t j = 0; j < restart && total_iters < max_iters; ++j) {
                    std::span<VecT> vj = V_col(j);
                    std::span<VecT> w = V_col(j + 1);
                    if constexpr (HasPrecond) {
                        apply_precond(std::span<const VecT>(vj.data(), n), z);
                        spmv(A, z, w);
                    } else {
                        spmv(A, vj, w);
                    }

                    // Modified Gram-Schmidt
                    for (std::size_t i = 0; i <= j; ++i) {
                        std::span<VecT> vi = V_col(i);
                        const VecT hij = static_cast<VecT>(dot_conj(vi, w));
                        H_at(i, j) = hij;
                        assign_into(w.data(), n, std::span<const VecT>(w.data(), n) - hij * std::span<const VecT>(vi.data(), n));
                    }

                    const RealT h_next = norm_l2(w);
                    if (!std::isfinite(h_next)) {
                        return KrylovResult<RealT>{false, total_iters, h_next, false, KrylovStatus::non_finite};
                    }
                    H_at(j + 1, j) = static_cast<VecT>(h_next);
                    if (h_next > RealT{0}) {
                        assign_into(w.data(), n, static_cast<VecT>(RealT{1} / h_next) * std::span<const VecT>(w.data(), n));
                    }

                    // Apply previous Givens rotations to column j of H
                    for (std::size_t i = 0; i < j; ++i) {
                        const RealT c_i = std::real(cs_buf[i]);
                        const VecT s_i = sn_buf[i];
                        const VecT h_ij = H_at(i, j);
                        const VecT h_i1j = H_at(i + 1, j);
                        if constexpr (detail::is_complex_v<VecT>) {
                            H_at(i, j) = c_i * h_ij + s_i * h_i1j;
                            H_at(i + 1, j) = -std::conj(s_i) * h_ij + c_i * h_i1j;
                        } else {
                            H_at(i, j) = c_i * h_ij + s_i * h_i1j;
                            H_at(i + 1, j) = -s_i * h_ij + c_i * h_i1j;
                        }
                    }

                    // Compute new Givens rotation for (H(j, j), H(j+1, j))
                    RealT c_j = RealT{1};
                    VecT s_j{0};
                    VecT r_diag{0};
                    detail::apply_givens_rotation(H_at(j, j), H_at(j + 1, j), c_j, s_j, r_diag);
                    cs_buf[j] = static_cast<VecT>(c_j);
                    sn_buf[j] = s_j;
                    H_at(j, j) = r_diag;
                    H_at(j + 1, j) = VecT{0};

                    // Apply new Givens rotation to g
                    const VecT g_j = g[j];
                    g[j] = c_j * g_j;
                    if constexpr (detail::is_complex_v<VecT>) {
                        g[j + 1] = -std::conj(s_j) * g_j;
                    } else {
                        g[j + 1] = -s_j * g_j;
                    }

                    ++total_iters;
                    inner_dim = j + 1;
                    res_norm = std::abs(g[j + 1]);
                    if (!std::isfinite(res_norm)) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    if constexpr (HasObserver) {
                        observer(total_iters, res_norm);
                    }
                    if (res_norm <= tol_abs) {
                        break;
                    }
                    if (h_next == RealT{0}) {
                        cycle_breakdown = true;
                        break;
                    }
                    if (stagnation.update(res_norm)) {
                        cycle_stagnated = true;
                        break;
                    }
                }

                // Back-substitution for upper triangular H(0:inner_dim, 0:inner_dim) * y = g(0:inner_dim)
                for (std::size_t idx = inner_dim; idx-- > 0;) {
                    VecT sum = g[idx];
                    for (std::size_t k = idx + 1; k < inner_dim; ++k) {
                        sum -= H_at(idx, k) * y[k];
                    }
                    const VecT diag = H_at(idx, idx);
                    if (std::abs(diag) == RealT{0}) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::breakdown};
                    }
                    const VecT y_val = sum / diag;
                    if constexpr (detail::is_complex_v<VecT>) {
                        if (!std::isfinite(std::real(y_val)) || !std::isfinite(std::imag(y_val))) {
                            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                        }
                    } else {
                        if (!std::isfinite(y_val)) {
                            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                        }
                    }
                    y[idx] = y_val;
                }

                // Stage candidate x update before committing so non_finite leaves x untouched
                if constexpr (HasPrecond) {
                    std::fill_n(z.data(), n, VecT{0});
                    for (std::size_t j = 0; j < inner_dim; ++j) {
                        assign_into(z.data(), n, std::span<const VecT>(z.data(), n) + y[j] * std::span<const VecT>(V_col(j).data(), n));
                    }
                    std::span<VecT> precond_u = V_col(0);
                    apply_precond(std::span<const VecT>(z.data(), n), precond_u);
                    assign_into(z.data(), n, std::span<const VecT>(x.data(), n) + std::span<const VecT>(precond_u.data(), n));
                    if (!std::isfinite(norm_l2(z))) {
                        return KrylovResult<RealT>{false, total_iters, std::numeric_limits<RealT>::quiet_NaN(), false, KrylovStatus::non_finite};
                    }
                    assign_into(x.data(), n, std::span<const VecT>(z.data(), n));
                } else {
                    std::span<VecT> x_cand = V_col(inner_dim);
                    assign_into(x_cand.data(), n, std::span<const VecT>(x.data(), n));
                    for (std::size_t j = 0; j < inner_dim; ++j) {
                        assign_into(x_cand.data(), n, std::span<const VecT>(x_cand.data(), n) + y[j] * std::span<const VecT>(V_col(j).data(), n));
                    }
                    if (!std::isfinite(norm_l2(x_cand))) {
                        return KrylovResult<RealT>{false, total_iters, std::numeric_limits<RealT>::quiet_NaN(), false, KrylovStatus::non_finite};
                    }
                    assign_into(x.data(), n, std::span<const VecT>(x_cand.data(), n));
                }

                if (res_norm <= tol_abs) {
                    return KrylovResult<RealT>{true, total_iters, res_norm, false, KrylovStatus::converged};
                }
                if (cycle_breakdown) {
                    return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::breakdown};
                }
                if (cycle_stagnated) {
                    return KrylovResult<RealT>{false, total_iters, res_norm, true, KrylovStatus::stagnated};
                }
            }

            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::max_iterations};
        }
    } // namespace detail

    // Zero-malloc Restarted GMRES(m) (requires scratch.size() >= gmres_scratch_size(A.rows(), restart); b and x must not alias)
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::gmres_solve_impl<false, false>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, detail::NoopObserverTag{}, restart, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::gmres_solve_impl<false, true>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol
        );
    }

    // Zero-malloc Right-Preconditioned Restarted GMRES(m) (requires scratch.size() >= gmres_preconditioned_scratch_size(A.rows(), restart); b and x must not alias)
    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::gmres_solve_impl<true, false>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), detail::NoopObserverTag{}, restart, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::gmres_solve_impl<true, true>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, scratch, restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, scratch, std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(
            A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), restart, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(
            A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol
        );
    }

    // WorkspaceArena overloads for Restarted GMRES(m) (b and x must not alias)
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_preconditioned_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_preconditioned_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, arena, restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, arena, std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    // ============================================================================
    // Zero-Malloc BiCGSTAB Solver (Unpreconditioned & Right-Preconditioned)
    // ============================================================================

    namespace detail {
        template<bool HasPrecond, bool HasObserver = false, typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn = NoopObserverTag>
        inline KrylovResult<real_of_t<VecT>> bicgstab_solve_impl(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch,
            PrecondFn&& apply_precond,
            ObserverFn&& observer,
            real_of_t<VecT> rtol,
            std::size_t max_iters,
            real_of_t<VecT> atol
        ) {
            using namespace keisan::ops;
            using RealT = real_of_t<VecT>;
            const std::size_t n = A.rows();
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: bicgstab_solve requires a square matrix");
            KEISAN_CHECK_SIZE_EQ(b.size(), n, "keisan: bicgstab_solve b size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), n, "keisan: bicgstab_solve x size mismatch");
            const std::size_t req = HasPrecond
                ? bicgstab_preconditioned_scratch_size(n)
                : bicgstab_scratch_size(n);
            if (scratch.size() < req) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: bicgstab_solve scratch span too small");
            }
            if (n == 0) {
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }

            std::span<VecT> r = scratch.subspan(0, n);
            std::span<VecT> r_hat = scratch.subspan(n, n);
            std::span<VecT> p = scratch.subspan(2 * n, n);
            std::span<VecT> v = scratch.subspan(3 * n, n);
            std::span<VecT> s = scratch.subspan(4 * n, n);
            std::span<VecT> t = scratch.subspan(5 * n, n);
            std::span<VecT> z_pre{};
            if constexpr (HasPrecond) {
                z_pre = scratch.subspan(6 * n, n);
            } else {
                (void)apply_precond;
            }

            if constexpr (!HasObserver) {
                (void)observer;
            }

            const RealT b_norm = norm_l2(b);
            if (!std::isfinite(b_norm)) {
                return KrylovResult<RealT>{false, 0, b_norm, false, KrylovStatus::non_finite};
            }
            if (b_norm == RealT{0}) {
                std::fill_n(x.data(), n, VecT{0});
                if constexpr (HasObserver) {
                    observer(std::size_t{0}, RealT{0});
                }
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }
            const RealT tol_abs = (atol > RealT{0} ? atol : RealT{0}) + (rtol > RealT{0} ? rtol : RealT{0}) * b_norm;

            // r = b - A * x
            spmv(A, x, v);
            assign_into(r.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(v.data(), n));

            RealT r_norm = norm_l2(r);
            if (!std::isfinite(r_norm)) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::non_finite};
            }
            if constexpr (HasObserver) {
                observer(std::size_t{0}, r_norm);
            }
            if (r_norm <= tol_abs) {
                return KrylovResult<RealT>{true, 0, r_norm, false, KrylovStatus::converged};
            }

            assign_into(r_hat.data(), n, std::span<const VecT>(r.data(), n));
            std::fill_n(p.data(), n, VecT{0});
            std::fill_n(v.data(), n, VecT{0});

            VecT rho_old{1};
            VecT alpha{1};
            VecT omega{1};

            detail::StagnationTracker<RealT> stagnation(r_norm, 16);

            auto is_finite_scalar = [](VecT val) noexcept -> bool {
                if constexpr (detail::is_complex_v<VecT>) {
                    return std::isfinite(std::real(val)) && std::isfinite(std::imag(val));
                } else {
                    return std::isfinite(val);
                }
            };

            for (std::size_t iter = 1; iter <= max_iters; ++iter) {
                const VecT rho = static_cast<VecT>(dot_conj(r_hat, r));
                if (!is_finite_scalar(rho)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }
                if (rho == VecT{0}) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::breakdown};
                }

                const VecT beta = (rho / rho_old) * (alpha / omega);
                if (!is_finite_scalar(beta)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }

                assign_into(
                    p.data(),
                    n,
                    std::span<const VecT>(r.data(), n) + beta * (std::span<const VecT>(p.data(), n) - omega * std::span<const VecT>(v.data(), n))
                );

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(p.data(), n), z_pre);
                    spmv(A, z_pre, v);
                } else {
                    spmv(A, p, v);
                }

                const VecT rhat_v = static_cast<VecT>(dot_conj(r_hat, v));
                if (!is_finite_scalar(rhat_v)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }
                if (rhat_v == VecT{0}) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::breakdown};
                }

                alpha = rho / rhat_v;
                if (!is_finite_scalar(alpha)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }

                assign_into(s.data(), n, std::span<const VecT>(r.data(), n) - alpha * std::span<const VecT>(v.data(), n));
                const RealT s_norm = norm_l2(s);
                if (!std::isfinite(s_norm)) {
                    return KrylovResult<RealT>{false, iter, s_norm, false, KrylovStatus::non_finite};
                }

                const std::span<const VecT> p_dir = HasPrecond
                    ? std::span<const VecT>(z_pre.data(), n)
                    : std::span<const VecT>(p.data(), n);
                // Stage half-step candidate in r (r is unused after s = r - alpha * v; keep v = A*p_dir intact for next iter)
                assign_into(r.data(), n, std::span<const VecT>(x.data(), n) + alpha * p_dir);
                if (!std::isfinite(norm_l2(r))) {
                    return KrylovResult<RealT>{false, iter, std::numeric_limits<RealT>::quiet_NaN(), false, KrylovStatus::non_finite};
                }

                if (s_norm <= tol_abs) {
                    assign_into(x.data(), n, std::span<const VecT>(r.data(), n));
                    r_norm = s_norm;
                    if constexpr (HasObserver) {
                        observer(iter, r_norm);
                    }
                    return KrylovResult<RealT>{true, iter, r_norm, false, KrylovStatus::converged};
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(s.data(), n), z_pre);
                    spmv(A, z_pre, t);
                } else {
                    spmv(A, s, t);
                }

                const RealT tt = std::real(dot_conj(t, t));
                if (!std::isfinite(tt)) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                if (tt == RealT{0}) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                }

                const VecT ts = static_cast<VecT>(dot_conj(t, s));
                if (!is_finite_scalar(ts)) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }

                omega = ts / static_cast<VecT>(tt);
                if (!is_finite_scalar(omega)) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                if (omega == VecT{0}) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                }

                const std::span<const VecT> s_dir = HasPrecond
                    ? std::span<const VecT>(z_pre.data(), n)
                    : std::span<const VecT>(s.data(), n);
                // Stage full-step r_new in t and x_cand in s before committing to x and r (keeping v = A*p_dir intact)
                assign_into(t.data(), n, std::span<const VecT>(s.data(), n) - omega * std::span<const VecT>(t.data(), n));

                r_norm = norm_l2(t);
                if (!std::isfinite(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(s.data(), n, std::span<const VecT>(r.data(), n) + omega * s_dir);
                if (!std::isfinite(norm_l2(s))) {
                    return KrylovResult<RealT>{false, iter, std::numeric_limits<RealT>::quiet_NaN(), false, KrylovStatus::non_finite};
                }
                assign_into(x.data(), n, std::span<const VecT>(s.data(), n));
                assign_into(r.data(), n, std::span<const VecT>(t.data(), n));
                if constexpr (HasObserver) {
                    observer(iter, r_norm);
                }
                if (r_norm <= tol_abs) {
                    return KrylovResult<RealT>{true, iter, r_norm, false, KrylovStatus::converged};
                }

                if (stagnation.update(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, true, KrylovStatus::stagnated};
                }
                rho_old = rho;
            }

            return KrylovResult<RealT>{false, max_iters, r_norm, false, KrylovStatus::max_iterations};
        }
    } // namespace detail

    // Zero-malloc BiCGSTAB (requires scratch.size() >= bicgstab_scratch_size(A.rows()))
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::bicgstab_solve_impl<false, false>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, detail::NoopObserverTag{}, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::bicgstab_solve_impl<false, true>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, std::forward<ObserverFn>(observer), rtol, max_iters, atol
        );
    }

    // Zero-malloc Right-Preconditioned BiCGSTAB (requires scratch.size() >= bicgstab_preconditioned_scratch_size(A.rows()))
    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::bicgstab_solve_impl<true, false>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), detail::NoopObserverTag{}, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::bicgstab_solve_impl<true, true>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol
        );
    }

    // WorkspaceArena overloads for BiCGSTAB
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(bicgstab_scratch_size(A.rows()));
        return bicgstab_solve(A, b, x, scratch, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(bicgstab_scratch_size(A.rows()));
        return bicgstab_solve(A, b, x, scratch, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(bicgstab_preconditioned_scratch_size(A.rows()));
        return bicgstab_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(bicgstab_preconditioned_scratch_size(A.rows()));
        return bicgstab_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    // CsrMatrix overloads for BiCGSTAB
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, scratch, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, scratch, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, arena, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, arena, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

} // namespace keisan
