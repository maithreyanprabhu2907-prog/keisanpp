#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/views/leaf_checks.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::size_t nd_size(void);
std::uintptr_t nd_uptr(void);
int nd_bool(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    using keisan::StructuredSolveStatus;
    using keisan::detail::ViewCheckStatus;
    using keisan::detail::can_commit_structured_solve;
    using keisan::detail::check_diagonal_bounds;
    using keisan::detail::classify_pivot_value_status;
    using keisan::detail::classify_rhs_value_status;
    using keisan::detail::combine_structured_solve_status;
    using keisan::detail::compute_diagonal_byte_span_checked;

    // 1. DiagonalView bounds validation leaf kernel
    const std::size_t n = nd_size();
    const std::size_t stride = nd_size();
    const std::uintptr_t ptr_addr = nd_uptr();
    const std::size_t static_ext = nd_size();
    const ViewCheckStatus b_st = check_diagonal_bounds(
        n, stride, reinterpret_cast<const void*>(ptr_addr), static_ext);

    if (static_ext != std::numeric_limits<std::size_t>::max() && n != static_ext) {
        sassert(b_st == ViewCheckStatus::shape_mismatch);
    } else if (n == 0) {
        sassert(b_st == ViewCheckStatus::ok);
    } else if (ptr_addr == 0) {
        sassert(b_st == ViewCheckStatus::null_pointer);
    } else if (stride == 0) {
        sassert(b_st == ViewCheckStatus::invalid_stride);
    } else if (n > std::numeric_limits<std::size_t>::max() / stride) {
        sassert(b_st == ViewCheckStatus::overflow);
    } else {
        sassert(b_st == ViewCheckStatus::ok);
    }

    // 2. DiagonalView checked byte-span leaf kernel: no silent wraparound
    std::size_t out_bytes = 0;
    const ViewCheckStatus sp_st = compute_diagonal_byte_span_checked(n, stride, sizeof(double), out_bytes);
    if (n == 0) {
        sassert(sp_st == ViewCheckStatus::ok && out_bytes == 0);
    } else if (stride == 0) {
        sassert(sp_st == ViewCheckStatus::invalid_stride && out_bytes == std::numeric_limits<std::size_t>::max());
    } else if (sp_st == ViewCheckStatus::ok) {
        std::size_t span_off = 0;
        std::size_t chk_bytes = 0;
        sassert(keisan::detail::checked_size_mul(n - 1, stride, span_off));
        sassert(span_off <= std::numeric_limits<std::size_t>::max() - 1);
        sassert(keisan::detail::checked_size_mul(span_off + 1, sizeof(double), chk_bytes));
        sassert(out_bytes == chk_bytes);
    } else {
        sassert(sp_st == ViewCheckStatus::overflow && out_bytes == std::numeric_limits<std::size_t>::max());
    }

    // 3. Pivot and RHS classification leaf kernels
    const bool p0_fin = nd_bool() != 0;
    const bool p0_zero = nd_bool() != 0;
    const bool p1_fin = nd_bool() != 0;
    const bool p1_zero = nd_bool() != 0;
    const bool p2_fin = nd_bool() != 0;
    const bool p2_zero = nd_bool() != 0;
    const bool r0_fin = nd_bool() != 0;

    const StructuredSolveStatus s0 = classify_pivot_value_status(p0_fin, p0_zero);
    const StructuredSolveStatus s1 = classify_pivot_value_status(p1_fin, p1_zero);
    const StructuredSolveStatus s2 = classify_pivot_value_status(p2_fin, p2_zero);
    const StructuredSolveStatus r0 = classify_rhs_value_status(r0_fin);

    // Non-finite takes precedence over singular
    if (!p0_fin) {
        sassert(s0 == StructuredSolveStatus::non_finite);
    } else if (p0_zero) {
        sassert(s0 == StructuredSolveStatus::singular);
    } else {
        sassert(s0 == StructuredSolveStatus::ok);
    }
    sassert(r0 == (r0_fin ? StructuredSolveStatus::ok : StructuredSolveStatus::non_finite));

    // 4. Combinator monoid laws & commit guard
    sassert(combine_structured_solve_status(StructuredSolveStatus::ok, s0) == s0);
    sassert(combine_structured_solve_status(s0, StructuredSolveStatus::ok) == s0);
    sassert(combine_structured_solve_status(s0, s1) == combine_structured_solve_status(s1, s0));
    sassert(combine_structured_solve_status(combine_structured_solve_status(s0, s1), s2) ==
            combine_structured_solve_status(s0, combine_structured_solve_status(s1, s2)));
    sassert(combine_structured_solve_status(StructuredSolveStatus::non_finite, s0) ==
            StructuredSolveStatus::non_finite);
    sassert(combine_structured_solve_status(s0, StructuredSolveStatus::non_finite) ==
            StructuredSolveStatus::non_finite);

    const StructuredSolveStatus combined =
        combine_structured_solve_status(combine_structured_solve_status(s0, s1), r0);
    if (can_commit_structured_solve(combined)) {
        sassert(combined == StructuredSolveStatus::ok);
        sassert(p0_fin && !p0_zero && p1_fin && !p1_zero && r0_fin);
    } else {
        sassert(combined != StructuredSolveStatus::ok);
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
