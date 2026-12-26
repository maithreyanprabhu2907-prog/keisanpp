#pragma once

// keisan/sparse/spmv.hpp - Zero-malloc CSR SpMV with OpenMP support

#include "csr.hpp"

namespace keisan {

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

} // namespace keisan
