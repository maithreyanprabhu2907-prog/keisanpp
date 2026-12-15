#include <cstddef>
#include <cstdint>
#include <span>
#include "keisan/sparse.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::size_t nd_size(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t rows = nd_size();
    const std::size_t cols = nd_size();
    __VERIFIER_assume(rows <= 4 && cols <= 4);

    std::size_t row_ptr[5];
    for (std::size_t r = 0; r <= rows; ++r) {
        row_ptr[r] = nd_size();
    }

    const auto row_chk = keisan::detail::validate_csr_row_ptr_leaf(rows, row_ptr);
    __VERIFIER_assume(row_chk.status == keisan::detail::CsrStatus::ok);
    const std::size_t nnz = row_chk.nnz;
    __VERIFIER_assume(nnz <= 8);

    std::size_t col_idx[8];
    std::uint64_t vals[8];
    for (std::size_t k = 0; k < nnz; ++k) {
        col_idx[k] = nd_size();
        vals[k] = 1ULL;
    }

    const auto csr_chk = keisan::detail::validate_csr_structure_leaf(rows, cols, row_ptr, col_idx);
    __VERIFIER_assume(csr_chk.status == keisan::detail::CsrStatus::ok);

    std::uint64_t x[4];
    for (std::size_t c = 0; c < 4; ++c) x[c] = 1ULL;

    std::uint64_t y_buf[8];
    for (std::size_t r = 0; r < 4; ++r) y_buf[r] = 42ULL;
    for (std::size_t r = 4; r < 8; ++r) y_buf[r] = 99ULL;

    // 1. Row-pointer monotonicity and nnz bound
    for (std::size_t r = 0; r < rows; ++r) {
        sassert(row_ptr[r] <= row_ptr[r + 1]);
        sassert(row_ptr[r + 1] <= nnz);
        sassert(nnz <= 8);
        // 2. Column-index bounds for every accessed entry in row r
        for (std::size_t k = row_ptr[r]; k < row_ptr[r + 1]; ++k) {
            sassert(k < nnz);
            sassert(col_idx[k] < cols);
        }
    }

    // 3. Disjoint row write indices (r1 != r2 => y[r1] and y[r2] are distinct)
    if (rows >= 2) {
        const std::size_t r1 = nd_size();
        const std::size_t r2 = nd_size();
        __VERIFIER_assume(r1 < rows && r2 < rows && r1 != r2);
        sassert(&y_buf[r1] != &y_buf[r2]);
    }

    const keisan::CsrMatrixView<const std::uint64_t, std::size_t> mat(
        rows, cols, row_ptr, col_idx, vals);
    keisan::spmv(
        mat,
        std::span<const std::uint64_t>(x, cols),
        std::span<std::uint64_t>(y_buf, rows)
    );

    // Guard elements beyond rows are never overwritten
    for (std::size_t g = rows; g < 8; ++g) {
        if (g < 4) {
            sassert(y_buf[g] == 42ULL);
        } else {
            sassert(y_buf[g] == 99ULL);
        }
    }

    // 4. Zero-cols or zero-nnz zeroes y[0..rows-1]
    if (cols == 0 || nnz == 0) {
        for (std::size_t r = 0; r < rows; ++r) {
            sassert(y_buf[r] == 0ULL);
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
