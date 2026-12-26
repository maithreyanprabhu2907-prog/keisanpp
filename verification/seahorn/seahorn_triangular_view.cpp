#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/views/triangular_view.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::size_t nd_size(void);
std::uint8_t nd_u8(void);
int nd_bool(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    using keisan::StructuredSolveStatus;
    using keisan::TriangularAccess;
    using keisan::TriangularMode;
    using keisan::TriangularOp;
    using keisan::detail::TriangularCheckStatus;
    using keisan::detail::check_triangular_pivot_step;
    using keisan::detail::check_triangular_square;
    using keisan::detail::classify_triangular_access;
    using keisan::detail::effective_triangular_mode;
    using keisan::detail::triangular_byte_span_checked;
    using keisan::detail::triangular_is_forward_solve;
    using keisan::detail::triangular_mode_is_lower;
    using keisan::detail::triangular_mode_is_unit;
    using keisan::detail::triangular_mode_is_valid;
    using keisan::detail::triangular_op_is_valid;

    // 1. Square-view validation leaf kernel
    const std::size_t rows = nd_size();
    const std::size_t cols = nd_size();
    const TriangularCheckStatus sq_st = check_triangular_square(rows, cols);
    if (sq_st == TriangularCheckStatus::ok) {
        sassert(rows == cols);
    } else {
        sassert(sq_st == TriangularCheckStatus::not_square);
        sassert(rows != cols);
    }

    // 2. Diagonal-mode indexing & bounds leaf kernel across all 4 modes (+ invalid mode)
    const std::size_t dim = nd_size();
    const std::size_t r = nd_size();
    const std::size_t c = nd_size();
    const TriangularMode mode = static_cast<TriangularMode>(nd_u8());

    TriangularAccess acc{};
    acc.in_triangle = true;
    acc.is_diag = true;
    acc.is_unit_diag = true;
    const TriangularCheckStatus acc_st = classify_triangular_access(mode, dim, r, c, acc);

    if (!triangular_mode_is_valid(mode)) {
        sassert(acc_st == TriangularCheckStatus::invalid_mode);
        sassert(acc.in_triangle && acc.is_diag && acc.is_unit_diag);
    } else if (r >= dim || c >= dim) {
        sassert(acc_st == TriangularCheckStatus::out_of_bounds);
        sassert(acc.in_triangle && acc.is_diag && acc.is_unit_diag);
    } else {
        sassert(acc_st == TriangularCheckStatus::ok);
        sassert(r < dim && c < dim);
        const bool is_lower = triangular_mode_is_lower(mode);
        const bool is_unit = triangular_mode_is_unit(mode);
        if (r == c) {
            sassert(acc.is_diag);
            sassert(acc.is_unit_diag == is_unit);
            // Unit modes never read the diagonal from memory.
            sassert(acc.in_triangle == !is_unit);
        } else {
            sassert(!acc.is_diag && !acc.is_unit_diag);
            if (is_lower) {
                sassert(acc.in_triangle == (r > c));
            } else {
                sassert(acc.in_triangle == (r < c));
            }
        }
    }

    // 3. effective_triangular_mode involution and forward/back solve direction
    const TriangularOp op = static_cast<TriangularOp>(nd_u8());
    if (triangular_mode_is_valid(mode) && triangular_op_is_valid(op)) {
        const TriangularMode eff = effective_triangular_mode(mode, op);
        sassert(triangular_mode_is_valid(eff));
        sassert(triangular_mode_is_unit(eff) == triangular_mode_is_unit(mode));
        if (op == TriangularOp::None) {
            sassert(eff == mode);
        } else {
            sassert(triangular_mode_is_lower(eff) != triangular_mode_is_lower(mode));
            sassert(effective_triangular_mode(eff, op) == mode);
        }
        sassert(triangular_is_forward_solve(eff) == triangular_mode_is_lower(eff));
    }

    // 4. Checked byte-span overflow leaf kernel
    const std::size_t ld = nd_size();
    std::size_t out_bytes = 0;
    const TriangularCheckStatus span_st = triangular_byte_span_checked(dim, ld, sizeof(double), out_bytes);
    if (span_st == TriangularCheckStatus::overflow) {
        sassert(out_bytes == std::numeric_limits<std::size_t>::max());
    } else {
        sassert(span_st == TriangularCheckStatus::ok);
        if (dim == 0) {
            sassert(out_bytes == 0);
        }
    }

    // 5. Solve-status pivot classification leaf kernel (unit vs non-unit)
    const bool is_unit_diag = nd_bool() != 0;
    const bool is_finite = nd_bool() != 0;
    const bool is_zero = nd_bool() != 0;
    const StructuredSolveStatus piv_st = check_triangular_pivot_step(is_unit_diag, is_finite, is_zero);
    if (is_unit_diag) {
        // Unit diagonal never fails regardless of raw memory state.
        sassert(piv_st == StructuredSolveStatus::ok);
    } else if (!is_finite) {
        sassert(piv_st == StructuredSolveStatus::non_finite);
    } else if (is_zero) {
        sassert(piv_st == StructuredSolveStatus::singular);
    } else {
        sassert(piv_st == StructuredSolveStatus::ok);
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
