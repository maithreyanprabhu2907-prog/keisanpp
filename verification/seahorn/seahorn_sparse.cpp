#include <cstddef>
#include <cstdint>
#include <limits>
#include "keisan/sparse.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::size_t nd_size_t(void);
std::int32_t nd_i32(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t a = nd_size_t();
    const std::size_t b = nd_size_t();

    const auto add_res = keisan::detail::checked_add_size_leaf(a, b);
    if (add_res.status == keisan::detail::CsrStatus::ok) {
        sassert(add_res.value >= a);
        sassert(add_res.value >= b);
        sassert(add_res.value - a == b);
    }

    const auto mul_res = keisan::detail::checked_mul_size_leaf(a, b);
    if (mul_res.status == keisan::detail::CsrStatus::ok && (a == 0 || b == 0)) {
        sassert(mul_res.value == 0);
    }

    // Bounded CSR structural validation (unbounded array invariants proved in Lean 4)
    const std::size_t rows = nd_size_t();
    const std::size_t cols = nd_size_t();
    __VERIFIER_assume(rows <= 4);
    __VERIFIER_assume(cols <= 4);

    std::int32_t row_ptr[5] = { nd_i32(), nd_i32(), nd_i32(), nd_i32(), nd_i32() };
    std::int32_t col_idx[8] = {
        nd_i32(), nd_i32(), nd_i32(), nd_i32(),
        nd_i32(), nd_i32(), nd_i32(), nd_i32()
    };

    const auto rp_res = keisan::detail::validate_csr_row_ptr_leaf(rows, row_ptr);
    if (rp_res.status == keisan::detail::CsrStatus::ok) {
        if (rows > 0) {
            sassert(row_ptr[0] == 0);
        }
        if (rp_res.nnz <= 8) {
            const auto full_res = keisan::detail::validate_csr_structure_leaf(rows, cols, row_ptr, col_idx);
            if (full_res.status == keisan::detail::CsrStatus::ok) {
                sassert(full_res.nnz == rp_res.nnz);
                for (std::size_t k = 0; k < full_res.nnz; ++k) {
                    sassert(col_idx[k] >= 0);
                    sassert(static_cast<std::size_t>(col_idx[k]) < cols);
                }
            }
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
