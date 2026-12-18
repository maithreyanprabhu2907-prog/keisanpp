#pragma once

/*
 * keisan/sparse.hpp
 *
 * Zero-allocation apply paths for Compressed Sparse Row (CSR) matrix views, owning
 * container, OpenMP-accelerated SpMV, and Krylov solvers (CG, GMRES, BiCGSTAB) that
 * consume caller-provided scratch spans or WorkspaceArena storage.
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

        template<typename T>
        [[nodiscard]] constexpr bool exceeds_drop_tol(const T& val, real_of_t<T> drop_tol) noexcept {
            if (drop_tol == real_of_t<T>{0}) {
                return val != T{0};
            }
            if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
                if (drop_tol < real_of_t<T>{0}) {
                    return true;
                }
                using U = std::make_unsigned_t<T>;
                const U mag = (val < T{0})
                    ? static_cast<U>(U{0} - static_cast<U>(val))
                    : static_cast<U>(val);
                return mag > static_cast<U>(drop_tol);
            } else if constexpr (std::is_integral_v<T>) {
                return val > drop_tol;
            } else {
                return std::abs(val) > drop_tol;
            }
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

        const IndexT* KEISAN_RESTRICT row_ptr = matrix.row_ptr();
        const IndexT* KEISAN_RESTRICT col_idx = matrix.col_idx();
        const MatT* KEISAN_RESTRICT vals = matrix.values();
        const VecInT* KEISAN_RESTRICT x = input_vec.data();
        VecOutT* KEISAN_RESTRICT y = output_vec.data();

        std::size_t nnz = 0;
#if !defined(KEISAN_NO_CHECKS)
        nnz = detail::validate_csr_row_ptr(rows, row_ptr);
        detail::validate_csr_col_idx(nnz, matrix.cols(), col_idx);
#else
        nnz = matrix.nnz();
#endif
        std::size_t y_bytes = 0;
        std::size_t x_bytes = 0;
        std::size_t vals_bytes = 0;
        std::size_t rp_count = 0;
        std::size_t rp_bytes = 0;
        std::size_t col_bytes = 0;
        if (!detail::checked_size_mul(rows, sizeof(VecOutT), y_bytes) ||
            !detail::checked_size_mul(matrix.cols(), sizeof(VecInT), x_bytes) ||
            !detail::checked_size_mul(nnz, sizeof(MatT), vals_bytes) ||
            !detail::checked_size_add(rows, 1, rp_count) ||
            !detail::checked_size_mul(rp_count, sizeof(IndexT), rp_bytes) ||
            !detail::checked_size_mul(nnz, sizeof(IndexT), col_bytes)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: spmv byte size overflow");
            return;
        }

#if !defined(KEISAN_NO_CHECKS)
        if (detail::memory_ranges_overlap(x, x_bytes, y, y_bytes)) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: spmv input_vec and output_vec must not alias");
        }
        if (detail::memory_ranges_overlap(vals, vals_bytes, y, y_bytes) ||
            detail::memory_ranges_overlap(row_ptr, rp_bytes, y, y_bytes) ||
            detail::memory_ranges_overlap(col_idx, col_bytes, y, y_bytes)) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: spmv output_vec must not alias matrix storage");
        }
#endif
        KEISAN_ASSERT_NO_ALIAS(y, y_bytes, x, x_bytes);
        KEISAN_ASSERT_NO_ALIAS(y, y_bytes, vals, vals_bytes);
        KEISAN_ASSERT_NO_ALIAS(y, y_bytes, row_ptr, rp_bytes);
        KEISAN_ASSERT_NO_ALIAS(y, y_bytes, col_idx, col_bytes);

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

    enum class PreconditionerStatus : unsigned char {
        ok = 0,
        singular,
        non_finite,
        uninitialized
    };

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
            initialized_ = false;
            singular_diagonals_ = 0;
            non_finite_diagonals_ = 0;
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: JacobiPreconditioner requires a square matrix");
            const std::size_t n = A.rows();
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_csr_structure(n, A.cols(), A.row_ptr(), A.col_idx());
#endif
            inv_diag_.assign(n, T{1});
            if (n == 0) {
                initialized_ = true;
                return;
            }

            const IndexT* KEISAN_RESTRICT row_ptr = A.row_ptr();
            const IndexT* KEISAN_RESTRICT col_idx = A.col_idx();
            const MatT* KEISAN_RESTRICT vals = A.values();
            T* KEISAN_RESTRICT inv_d = inv_diag_.data();
            auto finite_val = [](const T& val) noexcept {
                if constexpr (detail::is_complex_v<T>) {
                    return std::isfinite(std::real(val)) && std::isfinite(std::imag(val));
                } else {
                    return std::isfinite(val);
                }
            };

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t singular_count = 0;
            std::size_t non_finite_count = 0;
            #pragma omp parallel for schedule(static) reduction(+:singular_count, non_finite_count) if(n >= 4096)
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
                if (!finite_val(diag_val)) {
                    ++non_finite_count;
                    inv_d[r] = T{1};
                } else if (diag_val == T{0}) {
                    ++singular_count;
                    inv_d[r] = T{1};
                } else {
                    const T inv = T{1} / diag_val;
                    if (!finite_val(inv)) {
                        ++non_finite_count;
                        inv_d[r] = T{1};
                    } else {
                        inv_d[r] = inv;
                    }
                }
            }
            singular_diagonals_ = singular_count;
            non_finite_diagonals_ = non_finite_count;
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
                if (!finite_val(diag_val)) {
                    ++non_finite_diagonals_;
                    inv_d[r] = T{1};
                } else if (diag_val == T{0}) {
                    ++singular_diagonals_;
                    inv_d[r] = T{1};
                } else {
                    const T inv = T{1} / diag_val;
                    if (!finite_val(inv)) {
                        ++non_finite_diagonals_;
                        inv_d[r] = T{1};
                    } else {
                        inv_d[r] = inv;
                    }
                }
            }
#endif
            initialized_ = true;
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(const CsrMatrix<MatT, IndexT>& A) {
            setup(A.view());
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void apply(std::span<VecInT> in, std::span<VecOutT> out) const {
            if (!initialized_) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: JacobiPreconditioner::apply called before setup");
            }
            const std::size_t n = inv_diag_.size();
            KEISAN_CHECK_SIZE_EQ(in.size(), n, "keisan: JacobiPreconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n, "keisan: JacobiPreconditioner::apply output size mismatch");
            if (n == 0) return;

            const bool exact_inplace =
                (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && std::is_same_v<std::remove_cv_t<VecInT>, std::remove_cv_t<VecOutT>>;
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
        [[nodiscard]] std::size_t singular_diagonals() const noexcept { return singular_diagonals_; }
        [[nodiscard]] std::size_t non_finite_diagonals() const noexcept { return non_finite_diagonals_; }
        [[nodiscard]] bool has_singular_diagonals() const noexcept { return singular_diagonals_ > 0; }
        [[nodiscard]] bool has_non_finite_diagonals() const noexcept { return non_finite_diagonals_ > 0; }
        [[nodiscard]] PreconditionerStatus status() const noexcept {
            if (!initialized_) return PreconditionerStatus::uninitialized;
            if (non_finite_diagonals_ > 0) return PreconditionerStatus::non_finite;
            if (singular_diagonals_ > 0) return PreconditionerStatus::singular;
            return PreconditionerStatus::ok;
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
        std::size_t singular_diagonals_ = 0;
        std::size_t non_finite_diagonals_ = 0;
        bool initialized_ = false;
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
            initialized_ = false;
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: BlockJacobiPreconditioner requires a square matrix");
            if (block_size == 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: BlockJacobiPreconditioner block_size must be >= 1");
            }
            const std::size_t n = A.rows();
            if (n % block_size != 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: BlockJacobiPreconditioner matrix size must be divisible by block_size");
            }

            singular_blocks_ = 0;
            non_finite_blocks_ = 0;
            const std::size_t num_blocks = n / block_size;
            if (n == 0) {
                n_ = 0;
                block_size_ = block_size;
                num_blocks_ = 0;
                inv_blocks_.clear();
                initialized_ = true;
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_csr_structure(n, A.cols(), A.row_ptr(), A.col_idx());
#endif
            const std::size_t bs_sq = detail::checked_mul_size(block_size, block_size, "keisan: BlockJacobiPreconditioner block_size overflow");
            const std::size_t total_inv = detail::checked_mul_size(num_blocks, bs_sq, "keisan: BlockJacobiPreconditioner storage size overflow");

            const IndexT* KEISAN_RESTRICT row_ptr = A.row_ptr();
            const IndexT* KEISAN_RESTRICT col_idx = A.col_idx();
            const MatT* KEISAN_RESTRICT vals = A.values();

            constexpr std::size_t kStackWorkElems = 256;
            T stack_work[kStackWorkElems] = {};
            T* work = stack_work;
#if defined(KEISAN_STRICT_ZERO_MALLOC)
            if (bs_sq > kStackWorkElems) {
                KEISAN_THROW_BAD_ALLOC("keisan: BlockJacobiPreconditioner block too large for stack work buffer");
            }
#else
            aligned_vector<T> heap_work;
            if (bs_sq > kStackWorkElems) {
                heap_work.assign(bs_sq, T{0});
                work = heap_work.data();
            }
#endif
            // Commit persistent storage and dimensions only after validation and work setup succeed.
            inv_blocks_.assign(total_inv, T{0});
            n_ = n;
            block_size_ = block_size;
            num_blocks_ = num_blocks;
            const std::size_t bs = block_size;
            using RealT = real_of_t<T>;
            auto is_finite_entry = [](const T& val) noexcept {
                return std::isfinite(std::abs(val));
            };

            auto set_identity = [&](T* blk) noexcept {
                std::fill_n(blk, bs * bs, T{0});
                for (std::size_t i = 0; i < bs; ++i) {
                    blk[i * bs + i] = T{1};
                }
            };

            for (std::size_t b = 0; b < num_blocks_; ++b) {
                const std::size_t row_base = b * bs;
                T* inv_blk = inv_blocks_.data() + b * bs * bs;
                std::fill_n(work, bs * bs, T{0});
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
                bool non_finite = false;
                for (std::size_t i = 0; i < bs * bs; ++i) {
                    if (!is_finite_entry(work[i])) {
                        singular = true;
                        non_finite = true;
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
                        if (!std::isfinite(best)) {
                            non_finite = true;
                        }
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
                    if (!is_finite_entry(inv_piv)) {
                        non_finite = true;
                        singular = true;
                        break;
                    }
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
                if (!singular) {
                    for (std::size_t i = 0; i < bs * bs; ++i) {
                        if (!is_finite_entry(work[i]) || !is_finite_entry(inv_blk[i])) {
                            singular = true;
                            non_finite = true;
                            break;
                        }
                    }
                }
                if (singular) {
                    set_identity(inv_blk);
                    ++singular_blocks_;
                    if (non_finite) {
                        ++non_finite_blocks_;
                    }
                }
            }
            initialized_ = true;
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void setup(const CsrMatrix<MatT, IndexT>& A, std::size_t block_size) {
            setup(A.view(), block_size);
        }

        template<typename VecInT, typename VecOutT>
            requires (!std::is_const_v<VecOutT>)
        void apply(std::span<VecInT> in, std::span<VecOutT> out) const {
            if (!initialized_) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: BlockJacobiPreconditioner::apply called before setup");
            }
            KEISAN_CHECK_SIZE_EQ(in.size(), n_, "keisan: BlockJacobiPreconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n_, "keisan: BlockJacobiPreconditioner::apply output size mismatch");
            if (n_ == 0) return;

            const std::size_t bs = block_size_;
            const bool exact_inplace = (bs == 1)
                && (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && std::is_same_v<std::remove_cv_t<VecInT>, std::remove_cv_t<VecOutT>>;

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
        [[nodiscard]] std::size_t singular_blocks() const noexcept { return singular_blocks_; }
        [[nodiscard]] std::size_t non_finite_blocks() const noexcept { return non_finite_blocks_; }
        [[nodiscard]] bool has_singular_blocks() const noexcept { return singular_blocks_ > 0; }
        [[nodiscard]] bool has_non_finite_blocks() const noexcept { return non_finite_blocks_ > 0; }
        [[nodiscard]] PreconditionerStatus status() const noexcept {
            if (!initialized_) return PreconditionerStatus::uninitialized;
            if (non_finite_blocks_ > 0) return PreconditionerStatus::non_finite;
            if (singular_blocks_ > 0) return PreconditionerStatus::singular;
            return PreconditionerStatus::ok;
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
        std::size_t singular_blocks_ = 0;
        std::size_t non_finite_blocks_ = 0;
        bool initialized_ = false;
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
            stage_ = Stage::uninitialized;
            singular_diagonals_ = 0;
            non_finite_entries_ = 0;
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: Ilu0Preconditioner requires a square matrix");
            const std::size_t n = A.rows();
            if (n == 0) {
                n_ = 0;
                expected_a_nnz_ = 0;
                row_ptr_.assign(1, IndexT{0});
                col_idx_.clear();
                diag_idx_.clear();
                a_to_lu_.clear();
                col_marker_.clear();
                orig_row_ptr_.assign(1, IndexT{0});
                orig_col_idx_.clear();
                lu_vals_.clear();
                stage_ = Stage::analyzed;
                return;
            }

            const IndexT* a_row_ptr = A.row_ptr();
            const IndexT* a_col_idx = A.col_idx();
            const std::size_t validated_nnz = detail::validate_csr_row_ptr(n, a_row_ptr);
            if (validated_nnz > 0 && a_col_idx == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner null col_idx for nnz > 0");
            }
            detail::validate_csr_col_idx(validated_nnz, A.cols(), a_col_idx);

            const std::size_t row_ptr_len = detail::checked_add_size(
                n, 1, "keisan: Ilu0Preconditioner row_ptr size overflow");
            const std::size_t reserve_size = detail::checked_add_size(
                validated_nnz, n, "keisan: Ilu0Preconditioner storage size overflow");

            aligned_vector<IndexT> row_ptr(row_ptr_len, IndexT{0});
            aligned_vector<IndexT> col_idx;
            aligned_vector<IndexT> diag_idx(n, IndexT{0});
            aligned_vector<IndexT> a_to_lu(validated_nnz, IndexT{0});
            aligned_vector<IndexT> col_marker(n, kInvalidIndex);
            aligned_vector<IndexT> orig_row_ptr(a_row_ptr, a_row_ptr + row_ptr_len);
            aligned_vector<IndexT> orig_col_idx;
            if (validated_nnz > 0) {
                orig_col_idx.assign(a_col_idx, a_col_idx + validated_nnz);
            }

            constexpr std::size_t kMaxValidPos = static_cast<std::size_t>(kInvalidIndex);
            col_idx.reserve(reserve_size);

            for (std::size_t r = 0; r < n; ++r) {
                const std::size_t r_start = static_cast<std::size_t>(a_row_ptr[r]);
                const std::size_t r_end = static_cast<std::size_t>(a_row_ptr[r + 1]);
                const std::size_t lu_row_start = col_idx.size();
                if (lu_row_start >= kMaxValidPos) {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                }
                row_ptr[r] = static_cast<IndexT>(lu_row_start);

                bool has_diag = false;
                for (std::size_t k = r_start; k < r_end; ++k) {
                    const IndexT raw_c = a_col_idx[k];
                    if (raw_c < IndexT{0} || static_cast<std::size_t>(raw_c) >= n) {
                        KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: Ilu0Preconditioner column index out of range");
                    }
                    const std::size_t c = static_cast<std::size_t>(raw_c);
                    if (col_marker[c] == kInvalidIndex) {
                        col_marker[c] = IndexT{1};
                        if (col_idx.size() >= kMaxValidPos) {
                            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                        }
                        col_idx.push_back(static_cast<IndexT>(c));
                        if (c == r) has_diag = true;
                    }
                }
                if (!has_diag) {
                    if (col_idx.size() >= kMaxValidPos) {
                        KEISAN_THROW_OR_ABORT(std::length_error, "keisan: Ilu0Preconditioner IndexT capacity exceeded");
                    }
                    col_idx.push_back(static_cast<IndexT>(r));
                }

                const std::size_t lu_row_end = col_idx.size();
                std::sort(
                    col_idx.begin() + static_cast<std::ptrdiff_t>(lu_row_start),
                    col_idx.begin() + static_cast<std::ptrdiff_t>(lu_row_end)
                );

                // Reset markers for row r
                for (std::size_t k = r_start; k < r_end; ++k) {
                    col_marker[static_cast<std::size_t>(a_col_idx[k])] = kInvalidIndex;
                }

                auto row_begin_it = col_idx.begin() + static_cast<std::ptrdiff_t>(lu_row_start);
                auto row_end_it = col_idx.begin() + static_cast<std::ptrdiff_t>(lu_row_end);
                auto diag_it = std::lower_bound(row_begin_it, row_end_it, static_cast<IndexT>(r));
                diag_idx[r] = static_cast<IndexT>(static_cast<std::size_t>(diag_it - col_idx.begin()));

                for (std::size_t k = r_start; k < r_end; ++k) {
                    auto it = std::lower_bound(row_begin_it, row_end_it, a_col_idx[k]);
                    a_to_lu[k] = static_cast<IndexT>(static_cast<std::size_t>(it - col_idx.begin()));
                }
            }
            row_ptr[n] = static_cast<IndexT>(col_idx.size());
            aligned_vector<T> lu_vals(col_idx.size(), T{0});

            n_ = n;
            expected_a_nnz_ = validated_nnz;
            row_ptr_.swap(row_ptr);
            col_idx_.swap(col_idx);
            diag_idx_.swap(diag_idx);
            a_to_lu_.swap(a_to_lu);
            col_marker_.swap(col_marker);
            orig_row_ptr_.swap(orig_row_ptr);
            orig_col_idx_.swap(orig_col_idx);
            lu_vals_.swap(lu_vals);
            stage_ = Stage::analyzed;
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void analyze(const CsrMatrix<MatT, IndexT>& A) {
            analyze(A.view());
        }

        template<typename MatT>
            requires std::is_convertible_v<std::remove_const_t<MatT>, T>
        void factorize(CsrMatrixView<MatT, IndexT> A) {
            singular_diagonals_ = 0;
            non_finite_entries_ = 0;
            if (stage_ == Stage::uninitialized) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: Ilu0Preconditioner::factorize called before analyze");
            }
            stage_ = Stage::analyzed; // invalidate any previous factorization before recomputation
            KEISAN_CHECK_SIZE_EQ(A.rows(), n_, "keisan: Ilu0Preconditioner::factorize matrix rows mismatch");
            KEISAN_CHECK_SIZE_EQ(A.cols(), n_, "keisan: Ilu0Preconditioner::factorize matrix cols mismatch");
            if (n_ == 0) {
                stage_ = Stage::factorized;
                return;
            }

            const IndexT* a_row_ptr = A.row_ptr();
            const IndexT* a_col_idx = A.col_idx();
            const MatT* a_vals = A.values();
            const std::size_t validated_nnz = detail::validate_csr_row_ptr(n_, a_row_ptr);
            if (validated_nnz != expected_a_nnz_) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize matrix nnz mismatch");
            }
            if (expected_a_nnz_ > 0 && a_col_idx == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize null col_idx for nnz > 0");
            }
            if (expected_a_nnz_ > 0 && a_vals == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize null values for nnz > 0");
            }
            detail::validate_csr_col_idx(expected_a_nnz_, A.cols(), a_col_idx);
            if (!std::equal(orig_row_ptr_.begin(), orig_row_ptr_.end(), a_row_ptr) ||
                !std::equal(orig_col_idx_.begin(), orig_col_idx_.end(), a_col_idx)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Ilu0Preconditioner::factorize matrix sparsity pattern does not match analyzed pattern");
            }

            std::fill_n(lu_vals_.data(), lu_vals_.size(), T{0});
            const MatT* KEISAN_RESTRICT a_vals_r = a_vals;
            const IndexT* KEISAN_RESTRICT map = a_to_lu_.data();
            T* KEISAN_RESTRICT lu = lu_vals_.data();
            for (std::size_t k = 0; k < expected_a_nnz_; ++k) {
                lu[static_cast<std::size_t>(map[k])] += static_cast<T>(a_vals_r[k]);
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
                    ++singular_diagonals_;
                }
            }
            for (std::size_t i = 0; i < lu_vals_.size(); ++i) {
                const T val = lu_vals_[i];
                if constexpr (detail::is_complex_v<T>) {
                    if (!std::isfinite(std::real(val)) || !std::isfinite(std::imag(val))) {
                        ++non_finite_entries_;
                    }
                } else {
                    if (!std::isfinite(val)) {
                        ++non_finite_entries_;
                    }
                }
            }
            stage_ = Stage::factorized;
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
            if (stage_ != Stage::factorized) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: Ilu0Preconditioner::apply called before analyze/factorize");
            }
            KEISAN_CHECK_SIZE_EQ(in.size(), n_, "keisan: Ilu0Preconditioner::apply input size mismatch");
            KEISAN_CHECK_SIZE_EQ(out.size(), n_, "keisan: Ilu0Preconditioner::apply output size mismatch");
            if (n_ == 0) return;

            [[maybe_unused]] const bool exact_inplace =
                (static_cast<const void*>(in.data()) == static_cast<const void*>(out.data()))
                && std::is_same_v<std::remove_cv_t<VecInT>, std::remove_cv_t<VecOutT>>;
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
        [[nodiscard]] bool is_analyzed() const noexcept { return stage_ != Stage::uninitialized; }
        [[nodiscard]] bool is_factorized() const noexcept { return stage_ == Stage::factorized; }
        [[nodiscard]] std::size_t singular_diagonals() const noexcept { return singular_diagonals_; }
        [[nodiscard]] std::size_t non_finite_entries() const noexcept { return non_finite_entries_; }
        [[nodiscard]] bool has_singular_diagonals() const noexcept { return singular_diagonals_ > 0; }
        [[nodiscard]] bool has_non_finite_entries() const noexcept { return non_finite_entries_ > 0; }
        [[nodiscard]] PreconditionerStatus status() const noexcept {
            if (stage_ != Stage::factorized) return PreconditionerStatus::uninitialized;
            if (non_finite_entries_ > 0) return PreconditionerStatus::non_finite;
            if (singular_diagonals_ > 0) return PreconditionerStatus::singular;
            return PreconditionerStatus::ok;
        }

    private:
        enum class Stage : unsigned char {
            uninitialized = 0,
            analyzed,
            factorized
        };

        static constexpr IndexT kInvalidIndex = std::numeric_limits<IndexT>::max();

        std::size_t n_ = 0;
        std::size_t expected_a_nnz_ = 0;
        Stage stage_ = Stage::uninitialized;
        std::size_t singular_diagonals_ = 0;
        std::size_t non_finite_entries_ = 0;
        aligned_vector<IndexT> row_ptr_;
        aligned_vector<IndexT> col_idx_;
        aligned_vector<IndexT> diag_idx_;
        aligned_vector<IndexT> a_to_lu_;
        aligned_vector<IndexT> col_marker_;
        aligned_vector<IndexT> orig_row_ptr_;
        aligned_vector<IndexT> orig_col_idx_;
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

    [[nodiscard]] constexpr std::size_t cg_scratch_size(std::size_t n) {
        return detail::checked_mul_size(3, n, "keisan: cg_scratch_size overflow");
    }

    [[nodiscard]] constexpr std::size_t cg_preconditioned_scratch_size(std::size_t n) {
        return detail::checked_mul_size(4, n, "keisan: cg_preconditioned_scratch_size overflow");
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

    [[nodiscard]] constexpr std::size_t bicgstab_scratch_size(std::size_t n) {
        return detail::checked_mul_size(6, n, "keisan: bicgstab_scratch_size overflow");
    }

    [[nodiscard]] constexpr std::size_t bicgstab_preconditioned_scratch_size(std::size_t n) {
        return detail::checked_add_size(
            bicgstab_scratch_size(n),
            n,
            "keisan: bicgstab_preconditioned_scratch_size overflow"
        );
    }

    namespace detail {
        struct IdentityPrecondTag {};
        struct NoopObserverTag {};

        template<typename Fn, typename RealT>
        concept KrylovObserver = std::invocable<Fn&, std::size_t, RealT>;

        template<typename T>
        [[nodiscard]] inline bool finite_scalar_value(const T& value) noexcept {
            if constexpr (is_complex_v<T>) {
                return std::isfinite(std::real(value)) && std::isfinite(std::imag(value));
            } else {
                return std::isfinite(value);
            }
        }

        template<typename T>
        [[nodiscard]] inline bool all_finite(std::span<const T> values) noexcept {
            for (const T& value : values) {
                if (!finite_scalar_value(value)) {
                    return false;
                }
            }
            return true;
        }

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
#if !defined(KEISAN_NO_CHECKS)
        template<typename MatT, typename IndexT, typename B_T, typename VecT>
        inline void validate_krylov_aliasing(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch
        ) {
            const std::size_t n = A.rows();
            const std::size_t nnz = validate_csr_row_ptr(n, A.row_ptr());
            validate_csr_col_idx(nnz, A.cols(), A.col_idx());

            const std::size_t b_bytes = checked_mul_size(b.size(), sizeof(B_T), "keisan: Krylov b byte size overflow");
            const std::size_t x_bytes = checked_mul_size(x.size(), sizeof(VecT), "keisan: Krylov x byte size overflow");
            const std::size_t scratch_bytes = checked_mul_size(scratch.size(), sizeof(VecT), "keisan: Krylov scratch byte size overflow");
            const std::size_t rp_count = checked_add_size(n, 1, "keisan: Krylov row_ptr size overflow");
            const std::size_t rp_bytes = (n == 0) ? 0 : checked_mul_size(rp_count, sizeof(IndexT), "keisan: Krylov row_ptr byte size overflow");
            const std::size_t col_bytes = checked_mul_size(nnz, sizeof(IndexT), "keisan: Krylov col_idx byte size overflow");
            const std::size_t val_bytes = checked_mul_size(nnz, sizeof(MatT), "keisan: Krylov values byte size overflow");

            if (memory_ranges_overlap(b.data(), b_bytes, x.data(), x_bytes)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Krylov solver b and x must not alias");
            }
            if (memory_ranges_overlap(scratch.data(), scratch_bytes, b.data(), b_bytes) ||
                memory_ranges_overlap(scratch.data(), scratch_bytes, x.data(), x_bytes) ||
                memory_ranges_overlap(scratch.data(), scratch_bytes, A.row_ptr(), rp_bytes) ||
                memory_ranges_overlap(scratch.data(), scratch_bytes, A.col_idx(), col_bytes) ||
                memory_ranges_overlap(scratch.data(), scratch_bytes, A.values(), val_bytes)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Krylov solver scratch must not alias b, x, or matrix storage");
            }
            if (memory_ranges_overlap(x.data(), x_bytes, A.row_ptr(), rp_bytes) ||
                memory_ranges_overlap(x.data(), x_bytes, A.col_idx(), col_bytes) ||
                memory_ranges_overlap(x.data(), x_bytes, A.values(), val_bytes)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Krylov solver x must not alias matrix storage");
            }
        }
#endif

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
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_krylov_aliasing(A, b, x, scratch);
#endif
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
                // Candidate x = 0 is exact only when A * 0 is finite; non-finite matrix
                // entries still produce NaN/Inf when multiplied by zero.
                std::fill_n(r.data(), n, VecT{0});
                spmv(A, std::span<const VecT>(r.data(), n), Ap);
                const RealT zero_candidate_norm = norm_l2(std::span<const VecT>(Ap.data(), n));
                if (!std::isfinite(zero_candidate_norm)) {
                    return KrylovResult<RealT>{false, 0, zero_candidate_norm, false, KrylovStatus::non_finite};
                }
                std::fill_n(x.data(), n, VecT{0});
                if constexpr (HasObserver) {
                    observer(std::size_t{0}, RealT{0});
                }
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }
            const RealT tol_abs = (atol > RealT{0} ? atol : RealT{0}) + (rtol > RealT{0} ? rtol : RealT{0}) * b_norm;

            // True residual r = b - A * x, also used to validate candidate convergence.
            auto recompute_true_residual = [&]() -> RealT {
                spmv(A, x, Ap);
                assign_into(r.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(Ap.data(), n));
                return norm_l2(r);
            };

            RealT r_norm = recompute_true_residual();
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

            auto real_dot_conj_checked = [](const auto& a, const auto& b, RealT& out) noexcept -> bool {
                const auto raw = dot_conj(a, b);
                if (!detail::finite_scalar_value(raw)) {
                    return false;
                }
                out = std::real(raw);
                return true;
            };

            if constexpr (HasPrecond) {
                apply_precond(std::span<const VecT>(r.data(), n), z);
                if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                    return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(p.data(), n, std::span<const VecT>(z.data(), n));
            } else {
                assign_into(p.data(), n, std::span<const VecT>(r.data(), n));
            }
            RealT rz_old = RealT{0};
            if (!(HasPrecond ? real_dot_conj_checked(r, z, rz_old) : real_dot_conj_checked(r, r, rz_old))) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::non_finite};
            }
            if (rz_old <= RealT{0}) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::breakdown};
            }

            detail::StagnationTracker<RealT> stagnation(r_norm, 16);

            for (std::size_t iter = 1; iter <= max_iters; ++iter) {
                spmv(A, p, Ap);
                RealT pAp = RealT{0};
                if (!real_dot_conj_checked(p, Ap, pAp)) {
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
                if (!detail::all_finite(std::span<const VecT>(Ap.data(), n))) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(x.data(), n, std::span<const VecT>(Ap.data(), n));
                if constexpr (HasObserver) {
                    observer(iter, r_norm);
                }
                if (r_norm <= tol_abs) {
                    const RealT true_norm = recompute_true_residual();
                    if (!std::isfinite(true_norm)) {
                        return KrylovResult<RealT>{false, iter, true_norm, false, KrylovStatus::non_finite};
                    }
                    if (true_norm <= tol_abs) {
                        return KrylovResult<RealT>{true, iter, true_norm, false, KrylovStatus::converged};
                    }
                    // Recurrence residual under-estimated the true residual: restart from it.
                    r_norm = true_norm;
                    if constexpr (HasPrecond) {
                        apply_precond(std::span<const VecT>(r.data(), n), z);
                        if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                            return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                        }
                        assign_into(p.data(), n, std::span<const VecT>(z.data(), n));
                    } else {
                        assign_into(p.data(), n, std::span<const VecT>(r.data(), n));
                    }
                    if (!(HasPrecond ? real_dot_conj_checked(r, z, rz_old) : real_dot_conj_checked(r, r, rz_old))) {
                        return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                    }
                    if (rz_old <= RealT{0}) {
                        return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                    }
                    stagnation.reset(r_norm);
                    continue;
                }

                if (stagnation.update(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, true, KrylovStatus::stagnated};
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(r.data(), n), z);
                    if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                        return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                    }
                }
                RealT rz_new = RealT{0};
                if (!(HasPrecond ? real_dot_conj_checked(r, z, rz_new) : real_dot_conj_checked(r, r, rz_new))) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                if (rz_old == RealT{0} || rz_new <= RealT{0}) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                }
                const VecT beta = static_cast<VecT>(rz_new / rz_old);
                if (!detail::finite_scalar_value(beta)) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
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
            if (restart == 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gmres_solve restart must be >= 1");
            }
            const std::size_t required_scratch = HasPrecond
                ? gmres_preconditioned_scratch_size(n, restart)
                : gmres_scratch_size(n, restart);
            if (scratch.size() < required_scratch) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gmres_solve scratch span too small");
            }
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_krylov_aliasing(A, b, x, scratch);
#endif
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
                // Validate x = 0 against A * 0 before overwriting the caller output.
                std::span<VecT> zero_in = scratch.subspan(0, n);
                std::span<VecT> zero_out = scratch.subspan(n, n);
                std::fill_n(zero_in.data(), n, VecT{0});
                spmv(A, std::span<const VecT>(zero_in.data(), n), zero_out);
                const RealT zero_candidate_norm = norm_l2(std::span<const VecT>(zero_out.data(), n));
                if (!std::isfinite(zero_candidate_norm)) {
                    return KrylovResult<RealT>{false, 0, zero_candidate_norm, false, KrylovStatus::non_finite};
                }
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

            auto normalize_col = [&](std::span<VecT> col, RealT norm) {
                const RealT inv = RealT{1} / norm;
                if (std::isfinite(inv)) {
                    assign_into(col.data(), n, static_cast<VecT>(inv) * std::span<const VecT>(col.data(), n));
                } else {
                    assign_into(col.data(), n, std::span<const VecT>(col.data(), n) / static_cast<VecT>(norm));
                }
            };

            std::size_t total_iters = 0;

            while (total_iters < max_iters) {
                std::span<VecT> v0 = V_col(0);
                if (total_iters > 0 && recompute_residual(total_iters, false, early_result)) {
                    return early_result;
                }

                normalize_col(v0, beta);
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
                        if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                        }
                        spmv(A, z, w);
                    } else {
                        spmv(A, vj, w);
                    }
                    if (!detail::all_finite(std::span<const VecT>(w.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }

                    // Modified Gram-Schmidt
                    for (std::size_t i = 0; i <= j; ++i) {
                        std::span<VecT> vi = V_col(i);
                        const VecT hij = static_cast<VecT>(dot_conj(vi, w));
                        if (!detail::finite_scalar_value(hij)) {
                            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                        }
                        H_at(i, j) = hij;
                        assign_into(w.data(), n, std::span<const VecT>(w.data(), n) - hij * std::span<const VecT>(vi.data(), n));
                    }

                    const RealT h_next = norm_l2(w);
                    if (!std::isfinite(h_next)) {
                        return KrylovResult<RealT>{false, total_iters, h_next, false, KrylovStatus::non_finite};
                    }
                    H_at(j + 1, j) = static_cast<VecT>(h_next);
                    if (h_next > RealT{0}) {
                        normalize_col(w, h_next);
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
                    const RealT abs_r_diag = std::abs(r_diag);
                    if (!std::isfinite(abs_r_diag)) {
                        return KrylovResult<RealT>{false, total_iters, abs_r_diag, false, KrylovStatus::non_finite};
                    }
                    if (abs_r_diag == RealT{0}) {
                        return KrylovResult<RealT>{false, total_iters, beta, false, KrylovStatus::breakdown};
                    }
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
                        return KrylovResult<RealT>{false, total_iters, beta, false, KrylovStatus::breakdown};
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
                    if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    std::span<VecT> precond_u = V_col(0);
                    apply_precond(std::span<const VecT>(z.data(), n), precond_u);
                    if (!detail::all_finite(std::span<const VecT>(precond_u.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    assign_into(z.data(), n, std::span<const VecT>(x.data(), n) + std::span<const VecT>(precond_u.data(), n));
                    if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    assign_into(x.data(), n, std::span<const VecT>(z.data(), n));
                } else {
                    std::span<VecT> x_cand = V_col(inner_dim);
                    assign_into(x_cand.data(), n, std::span<const VecT>(x.data(), n));
                    for (std::size_t j = 0; j < inner_dim; ++j) {
                        assign_into(x_cand.data(), n, std::span<const VecT>(x_cand.data(), n) + y[j] * std::span<const VecT>(V_col(j).data(), n));
                    }
                    if (!detail::all_finite(std::span<const VecT>(x_cand.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    assign_into(x.data(), n, std::span<const VecT>(x_cand.data(), n));
                }

                if (res_norm <= tol_abs) {
                    KrylovResult<RealT> verified{};
                    if (recompute_residual(total_iters, false, verified)) {
                        return verified;
                    }
                    if (total_iters >= max_iters) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::max_iterations};
                    }
                    continue;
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
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_krylov_aliasing(A, b, x, scratch);
#endif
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
                // Validate x = 0 against A * 0 before overwriting the caller output.
                std::fill_n(r.data(), n, VecT{0});
                spmv(A, std::span<const VecT>(r.data(), n), v);
                const RealT zero_candidate_norm = norm_l2(std::span<const VecT>(v.data(), n));
                if (!std::isfinite(zero_candidate_norm)) {
                    return KrylovResult<RealT>{false, 0, zero_candidate_norm, false, KrylovStatus::non_finite};
                }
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

            auto verify_true_residual_and_restart = [&](std::size_t iter, KrylovResult<RealT>& result) -> bool {
                spmv(A, x, t);
                assign_into(r.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(t.data(), n));
                r_norm = norm_l2(r);
                if (!std::isfinite(r_norm)) {
                    result = KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                    return true;
                }
                if (r_norm <= tol_abs) {
                    result = KrylovResult<RealT>{true, iter, r_norm, false, KrylovStatus::converged};
                    return true;
                }
                // Recurrence residual under-estimated the true residual: restart from it.
                assign_into(r_hat.data(), n, std::span<const VecT>(r.data(), n));
                std::fill_n(p.data(), n, VecT{0});
                std::fill_n(v.data(), n, VecT{0});
                rho_old = VecT{1};
                alpha = VecT{1};
                omega = VecT{1};
                stagnation.reset(r_norm);
                return false;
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
                if (!detail::all_finite(std::span<const VecT>(p.data(), n))) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(p.data(), n), z_pre);
                    if (!detail::all_finite(std::span<const VecT>(z_pre.data(), n))) {
                        return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                    }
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
                if (!detail::all_finite(std::span<const VecT>(r.data(), n))) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }

                if (s_norm <= tol_abs) {
                    assign_into(x.data(), n, std::span<const VecT>(r.data(), n));
                    KrylovResult<RealT> verified{};
                    const bool done = verify_true_residual_and_restart(iter, verified);
                    if (done && verified.status == KrylovStatus::non_finite) {
                        return verified;
                    }
                    if constexpr (HasObserver) {
                        observer(iter, r_norm);
                    }
                    if (done) {
                        return verified;
                    }
                    continue;
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(s.data(), n), z_pre);
                    if (!detail::all_finite(std::span<const VecT>(z_pre.data(), n))) {
                        r_norm = s_norm;
                        return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                    }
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
                if (!detail::all_finite(std::span<const VecT>(s.data(), n))) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(x.data(), n, std::span<const VecT>(s.data(), n));
                if (r_norm <= tol_abs) {
                    KrylovResult<RealT> verified{};
                    const bool done = verify_true_residual_and_restart(iter, verified);
                    if (done && verified.status == KrylovStatus::non_finite) {
                        return verified;
                    }
                    if constexpr (HasObserver) {
                        observer(iter, r_norm);
                    }
                    if (done) {
                        return verified;
                    }
                    continue;
                }
                assign_into(r.data(), n, std::span<const VecT>(t.data(), n));
                if constexpr (HasObserver) {
                    observer(iter, r_norm);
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
