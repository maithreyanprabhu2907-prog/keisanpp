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
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
#include <omp.h>
#endif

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
                if (row_ptr_ == nullptr) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrixView null row_ptr for non-empty matrix");
                }
                if (row_ptr_[0] != IndexT{0}) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrixView row_ptr[0] must be 0");
                }
                if (row_ptr_[rows_] > IndexT{0} && (col_idx_ == nullptr || values_ == nullptr)) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrixView null col_idx or values for nnz > 0");
                }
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
            : CsrMatrixView(rows, cols, row_ptr.data(), col_idx.data(), values.data()) {
#if !defined(KEISAN_NO_CHECKS)
            if (rows_ > 0 && row_ptr.size() < rows_ + 1) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrixView row_ptr span smaller than rows + 1");
            }
            const std::size_t num_nz = nnz();
            if (col_idx.size() < num_nz || values.size() < num_nz) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrixView col_idx or values span smaller than nnz");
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
                if (row_ptr_[0] != IndexT{0}) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrix row_ptr[0] must be 0");
                }
                const std::size_t num_nz = static_cast<std::size_t>(row_ptr_.back());
                if (col_idx_.size() != num_nz || values_.size() != num_nz) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: CsrMatrix col_idx/values size mismatch with row_ptr.back()");
                }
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
        if (matrix.empty()) return;

        const std::size_t rows = matrix.rows();
        const std::size_t nnz = matrix.nnz();
        const IndexT* KEISAN_RESTRICT row_ptr = matrix.row_ptr();
        const IndexT* KEISAN_RESTRICT col_idx = matrix.col_idx();
        const MatT* KEISAN_RESTRICT vals = matrix.values();
        const VecInT* KEISAN_RESTRICT x = input_vec.data();
        VecOutT* KEISAN_RESTRICT y = output_vec.data();

#if !defined(KEISAN_NO_CHECKS)
        if (detail::memory_ranges_overlap(x, matrix.cols() * sizeof(VecInT), y, rows * sizeof(VecOutT))) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: spmv input_vec and output_vec must not alias");
        }
#endif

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

            const T* KEISAN_RESTRICT d = inv_diag_.data();
            const VecInT* KEISAN_RESTRICT x = in.data();
            VecOutT* KEISAN_RESTRICT y = out.data();

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(n >= 131072)
            for (std::ptrdiff_t i = 0; i < static_cast<std::ptrdiff_t>(n); ++i) {
                y[i] = static_cast<VecOutT>(d[i]) * static_cast<VecOutT>(x[i]);
            }
#else
            KEISAN_PRAGMA_SIMD
            for (std::size_t i = 0; i < n; ++i) {
                y[i] = static_cast<VecOutT>(d[i]) * static_cast<VecOutT>(x[i]);
            }
#endif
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
        aligned_vector<T> inv_diag_;
    };

    // ============================================================================
    // Zero-Malloc Krylov Solvers (CG & Restarted GMRES(m))
    // ============================================================================

    template<typename RealT = double>
    struct KrylovResult {
        bool converged = false;
        std::size_t iterations = 0;
        RealT residual_norm = RealT{0};
    };

    [[nodiscard]] constexpr std::size_t cg_scratch_size(std::size_t n) noexcept {
        return 3 * n;
    }

    [[nodiscard]] constexpr std::size_t cg_preconditioned_scratch_size(std::size_t n) noexcept {
        return 4 * n;
    }

    [[nodiscard]] constexpr std::size_t gmres_scratch_size(std::size_t n, std::size_t restart = 30) noexcept {
        return (restart + 1) * n + (restart + 1) * restart + 4 * restart + 1;
    }

    [[nodiscard]] constexpr std::size_t gmres_preconditioned_scratch_size(std::size_t n, std::size_t restart = 30) noexcept {
        return gmres_scratch_size(n, restart) + n;
    }

    namespace detail {
        struct IdentityPrecondTag {};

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
        template<bool HasPrecond, typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        inline KrylovResult<real_of_t<VecT>> cg_solve_impl(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch,
            PrecondFn&& apply_precond,
            real_of_t<VecT> tol,
            std::size_t max_iters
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
                return KrylovResult<RealT>{true, 0, RealT{0}};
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

            const RealT b_norm = norm_l2(b);
            if (!std::isfinite(b_norm)) {
                return KrylovResult<RealT>{false, 0, b_norm};
            }
            if (b_norm == RealT{0}) {
                std::fill_n(x.data(), n, VecT{0});
                return KrylovResult<RealT>{true, 0, RealT{0}};
            }
            const RealT tol_abs = tol * b_norm;

            // r = b - A * x
            spmv(A, x, Ap);
            assign_into(r.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(Ap.data(), n));

            RealT r_norm = norm_l2(r);
            if (!std::isfinite(r_norm)) {
                return KrylovResult<RealT>{false, 0, r_norm};
            }
            if (r_norm <= tol_abs) {
                return KrylovResult<RealT>{true, 0, r_norm};
            }

            if constexpr (HasPrecond) {
                apply_precond(std::span<const VecT>(r.data(), n), z);
                assign_into(p.data(), n, std::span<const VecT>(z.data(), n));
            } else {
                assign_into(p.data(), n, std::span<const VecT>(r.data(), n));
            }
            RealT rz_old = std::real(HasPrecond ? dot_conj(r, z) : dot_conj(r, r));

            for (std::size_t iter = 1; iter <= max_iters; ++iter) {
                spmv(A, p, Ap);
                const RealT pAp = std::real(dot_conj(p, Ap));
                if (!(pAp > RealT{0}) || !std::isfinite(pAp)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm};
                }

                const VecT alpha = static_cast<VecT>(rz_old / pAp);
                assign_into(x.data(), n, std::span<const VecT>(x.data(), n) + alpha * std::span<const VecT>(p.data(), n));
                assign_into(r.data(), n, std::span<const VecT>(r.data(), n) - alpha * std::span<const VecT>(Ap.data(), n));

                r_norm = norm_l2(r);
                if (!std::isfinite(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm};
                }
                if (r_norm <= tol_abs) {
                    return KrylovResult<RealT>{true, iter, r_norm};
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(r.data(), n), z);
                }
                const RealT rz_new = std::real(HasPrecond ? dot_conj(r, z) : dot_conj(r, r));
                if (rz_old == RealT{0}) {
                    return KrylovResult<RealT>{false, iter, r_norm};
                }
                const VecT beta = static_cast<VecT>(rz_new / rz_old);
                const std::span<const VecT> dir = HasPrecond
                    ? std::span<const VecT>(z.data(), n)
                    : std::span<const VecT>(r.data(), n);
                assign_into(p.data(), n, dir + beta * std::span<const VecT>(p.data(), n));
                rz_old = rz_new;
            }

            return KrylovResult<RealT>{false, max_iters, r_norm};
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
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return detail::cg_solve_impl<false>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, tol, max_iters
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
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return detail::cg_solve_impl<true>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), tol, max_iters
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
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(cg_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, tol, max_iters);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(cg_preconditioned_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), tol, max_iters);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return cg_solve(A.view(), b, x, scratch, tol, max_iters);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return cg_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), tol, max_iters);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return cg_solve(A.view(), b, x, arena, tol, max_iters);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return cg_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), tol, max_iters);
    }

    namespace detail {

        template<bool HasPrecond, typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        inline KrylovResult<real_of_t<VecT>> gmres_solve_impl(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch,
            PrecondFn&& apply_precond,
            std::size_t restart,
            real_of_t<VecT> tol,
            std::size_t max_iters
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
            if (n == 0) {
                return KrylovResult<RealT>{true, 0, RealT{0}};
            }

            const RealT b_norm = norm_l2(b);
            if (!std::isfinite(b_norm)) {
                return KrylovResult<RealT>{false, 0, b_norm};
            }
            if (b_norm == RealT{0}) {
                std::fill_n(x.data(), n, VecT{0});
                return KrylovResult<RealT>{true, 0, RealT{0}};
            }
            const RealT tol_abs = tol * b_norm;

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

            std::size_t total_iters = 0;
            RealT res_norm = RealT{0};

            while (total_iters < max_iters) {
                // Compute initial residual r0 = b - A * x into V_col(0) (use V_col(1) temporarily for A*x)
                std::span<VecT> v0 = V_col(0);
                std::span<VecT> tmp = V_col(1);
                spmv(A, x, tmp);
                assign_into(v0.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(tmp.data(), n));

                RealT beta = norm_l2(v0);
                res_norm = beta;
                if (!std::isfinite(beta)) {
                    return KrylovResult<RealT>{false, total_iters, res_norm};
                }
                if (res_norm <= tol_abs) {
                    return KrylovResult<RealT>{true, total_iters, res_norm};
                }

                assign_into(v0.data(), n, static_cast<VecT>(RealT{1} / beta) * std::span<const VecT>(v0.data(), n));
                std::fill_n(g.data(), g.size(), VecT{0});
                g[0] = static_cast<VecT>(beta);

                std::size_t inner_dim = 0;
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
                        return KrylovResult<RealT>{false, total_iters, h_next};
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
                        return KrylovResult<RealT>{false, total_iters, res_norm};
                    }
                    if (res_norm <= tol_abs) {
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
                        return KrylovResult<RealT>{false, total_iters, res_norm};
                    }
                    y[idx] = sum / diag;
                }

                // Update solution x
                if constexpr (HasPrecond) {
                    std::fill_n(z.data(), n, VecT{0});
                    for (std::size_t j = 0; j < inner_dim; ++j) {
                        assign_into(z.data(), n, std::span<const VecT>(z.data(), n) + y[j] * std::span<const VecT>(V_col(j).data(), n));
                    }
                    std::span<VecT> precond_u = V_col(0);
                    apply_precond(std::span<const VecT>(z.data(), n), precond_u);
                    assign_into(x.data(), n, std::span<const VecT>(x.data(), n) + std::span<const VecT>(precond_u.data(), n));
                } else {
                    for (std::size_t j = 0; j < inner_dim; ++j) {
                        assign_into(x.data(), n, std::span<const VecT>(x.data(), n) + y[j] * std::span<const VecT>(V_col(j).data(), n));
                    }
                }

                if (res_norm <= tol_abs) {
                    return KrylovResult<RealT>{true, total_iters, res_norm};
                }
            }

            return KrylovResult<RealT>{false, total_iters, res_norm};
        }
    } // namespace detail

    // Zero-malloc Restarted GMRES(m) (requires scratch.size() >= gmres_scratch_size(A.rows(), restart))
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        std::size_t restart = 30,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return detail::gmres_solve_impl<false>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, restart, tol, max_iters
        );
    }

    // Zero-malloc Right-Preconditioned Restarted GMRES(m) (requires scratch.size() >= gmres_preconditioned_scratch_size(A.rows(), restart))
    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return detail::gmres_solve_impl<true>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), restart, tol, max_iters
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
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return gmres_solve(A.view(), b, x, scratch, restart, tol, max_iters);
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
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return gmres_solve(
            A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), restart, tol, max_iters
        );
    }

    // WorkspaceArena overloads for Restarted GMRES(m)
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        std::size_t restart = 30,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, restart, tol, max_iters);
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
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_preconditioned_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), restart, tol, max_iters);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        std::size_t restart = 30,
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return gmres_solve(A.view(), b, x, arena, restart, tol, max_iters);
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
        real_of_t<VecT> tol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000
    ) {
        return gmres_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), restart, tol, max_iters);
    }

} // namespace keisan
