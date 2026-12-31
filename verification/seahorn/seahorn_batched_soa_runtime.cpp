#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/tensor/batched_soa_checks.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
bool nd_bool(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t sel =
#if defined(KEISAN_BSOA_CHECKS_CASE)
        KEISAN_BSOA_CHECKS_CASE;
#else
        0;
#endif

    if (sel == 0) {
        // 1. Runtime-N LU workspace layout overflow / alignment / pivot-range invariants.
        const std::size_t n = nd_size_t();
        const std::size_t batch_size = nd_size_t();
        const bool is_f64 = nd_bool();
        const std::size_t scalar_size = is_f64 ? 8 : 4;
        const std::size_t scalar_align = is_f64 ? 8 : 4;
        const std::size_t piv_sel = nd_bool() ? (nd_bool() ? 1 : 2) : (nd_bool() ? 4 : 8);
        const std::size_t piv_max = (piv_sel == 1) ? 0xFFu
            : ((piv_sel == 2) ? 0xFFFFu
            : ((piv_sel == 4) ? 0xFFFFFFFFu : std::numeric_limits<std::size_t>::max()));

        keisan::detail::SoaDynamicLuLayout lu_layout{};
        if (keisan::detail::compute_dynamic_lu_workspace_layout_checked(
                n, batch_size, scalar_size, scalar_align, piv_sel, piv_sel, piv_max, lu_layout
            ) == keisan::detail::BatchedSoaCheckStatus::ok) {
            sassert(lu_layout.n == n);
            sassert(lu_layout.n >= 1);
            sassert(lu_layout.lu_components == n * n);
            sassert(lu_layout.pivot_components == (n > 1 ? n - 1 : 0));
            if (n > 1) {
                sassert((n - 1) <= piv_max);
            }
            sassert(lu_layout.total_bytes >= lu_layout.lu_bytes);
            if (n > 1 && batch_size > 0) {
                sassert(lu_layout.pivot_offset >= lu_layout.lu_bytes);
                sassert(lu_layout.total_bytes == lu_layout.pivot_offset + lu_layout.pivot_bytes);
            }
        }
    } else if (sel == 1) {
        // 2. Runtime-N per-thread scratch layout overflow / alignment / region-ordering invariants.
        const std::size_t n = nd_size_t();
        const bool is_f64 = nd_bool();
        const std::size_t scalar_size = is_f64 ? 8 : 4;
        const std::size_t scalar_align = is_f64 ? 8 : 4;
        const std::size_t piv_sel = is_f64 ? 8 : 4;
        const std::size_t ksel = nd_bool() ? 0 : (nd_bool() ? 1 : 2);
        const auto kind = (ksel == 0)
            ? keisan::detail::BatchedSoaKernelKind::solve
            : ((ksel == 1)
                ? keisan::detail::BatchedSoaKernelKind::lu_factor
                : keisan::detail::BatchedSoaKernelKind::lu_solve);
        const std::size_t lane_w = is_f64 ? 4 : 8;
        const std::size_t max_threads = nd_bool() ? 1 : 4;

        keisan::detail::SoaDynamicScratchLayout scr_layout{};
        if (keisan::detail::compute_dynamic_scratch_layout_checked(
                kind, n, lane_w, max_threads, scalar_size, scalar_align, piv_sel, piv_sel, scr_layout
            ) == keisan::detail::BatchedSoaCheckStatus::ok) {
            sassert(scr_layout.lane_width >= 1);
            sassert(scr_layout.max_threads >= 1);
            if (n == 0) {
                sassert(scr_layout.total_bytes == 0);
            } else {
                sassert(scr_layout.slice_align >= scalar_align);
                sassert((scr_layout.slice_align & (scr_layout.slice_align - 1)) == 0);
                sassert((scr_layout.per_thread_bytes & (scr_layout.slice_align - 1)) == 0);
                sassert(scr_layout.leading_pad_bound == scr_layout.slice_align - 1);
                sassert(scr_layout.total_bytes >= scr_layout.leading_pad_bound);
                sassert(scr_layout.total_bytes ==
                        scr_layout.leading_pad_bound + scr_layout.max_threads * scr_layout.per_thread_bytes);
                if (kind == keisan::detail::BatchedSoaKernelKind::solve) {
                    sassert(scr_layout.a_offset == 0);
                    sassert(scr_layout.rhs_offset >= scr_layout.a_offset);
                    sassert(scr_layout.sol_offset >= scr_layout.rhs_offset);
                    sassert(scr_layout.row_scale_offset >= scr_layout.sol_offset);
                    sassert(scr_layout.inv_ovf_offset >= scr_layout.row_scale_offset);
                    sassert(scr_layout.inv_ovf_offset < scr_layout.per_thread_bytes);
                } else if (kind == keisan::detail::BatchedSoaKernelKind::lu_factor) {
                    sassert(scr_layout.a_offset == 0);
                    sassert(scr_layout.row_scale_offset >= scr_layout.a_offset);
                    if (n > 1) {
                        sassert(scr_layout.piv_offset >= scr_layout.row_scale_offset);
                        sassert(scr_layout.piv_offset < scr_layout.per_thread_bytes);
                    }
                } else {
                    sassert(scr_layout.rhs_offset == 0);
                    sassert(scr_layout.sol_offset >= scr_layout.rhs_offset);
                    sassert(scr_layout.sol_offset < scr_layout.per_thread_bytes);
                }
            }
            const std::size_t avail = nd_size_t();
            if (keisan::detail::check_bsoa_scratch_capacity(avail, scr_layout.total_bytes) ==
                keisan::detail::BatchedSoaCheckStatus::ok) {
                sassert(avail >= scr_layout.total_bytes);
            }
        }
    } else if (sel == 2) {
        // 3. Stride/offset overflow, pivot index bounds, and pivot type range invariants.
        const std::size_t components = nd_size_t();
        const std::size_t batch_size = nd_size_t();
        const std::size_t stride = nd_size_t();
        const std::size_t comp_idx = nd_size_t();
        std::size_t out_offset = 0;
        if (keisan::detail::check_soa_stride_and_offset(
                components, batch_size, stride, comp_idx, out_offset
            ) == keisan::detail::BatchedSoaCheckStatus::ok) {
            sassert(comp_idx < components);
            if (batch_size > 0) {
                sassert(stride >= batch_size);
            }
            sassert(out_offset == comp_idx * stride);
            if (stride == 0 || comp_idx == 0) {
                sassert(out_offset == 0);
            }
        }

        const std::size_t n = nd_size_t();
        const std::size_t step_i = nd_size_t();
        const std::size_t pivot_idx = nd_size_t();
        if (keisan::detail::check_pivot_index_bounds(n, step_i, pivot_idx) ==
            keisan::detail::BatchedSoaCheckStatus::ok) {
            sassert(n > 0);
            sassert(step_i < n);
            sassert(pivot_idx >= step_i);
            sassert(pivot_idx < n);
        }

        const std::size_t piv_max = nd_size_t();
        if (keisan::detail::check_pivot_type_range(n, piv_max) ==
            keisan::detail::BatchedSoaCheckStatus::ok) {
            if (n > 1) {
                sassert((n - 1) <= piv_max);
            }
        }
    } else if (sel == 3) {
        // 4. Singularity-classification decision-table invariants across all predicate flags
        //    (IEEE-754 predicate lowering itself is checked in Alive2 batched_soa_elim_equiv).
        const bool nonfinite_mat = nd_bool();
        const bool row_scale_positive = nd_bool();
        const bool abs_diag_above_tol = nd_bool();
        const bool abs_diag_finite = nd_bool();
        const bool abs_inv_diag_finite = nd_bool();

        const bool base_sing = keisan::detail::bsoa_is_singular_from_flags(
            nonfinite_mat, row_scale_positive, abs_diag_above_tol, abs_diag_finite);
        const auto solve_cls = keisan::detail::bsoa_classify_solve_from_flags(
            nonfinite_mat, row_scale_positive, abs_diag_above_tol, abs_diag_finite, abs_inv_diag_finite);
        const bool lu_sing = keisan::detail::bsoa_is_singular_lu_from_flags(
            nonfinite_mat, row_scale_positive, abs_diag_above_tol, abs_diag_finite, abs_inv_diag_finite);

        sassert(solve_cls.is_singular == base_sing);
        if (nonfinite_mat || !row_scale_positive || !abs_diag_above_tol || !abs_diag_finite) {
            sassert(base_sing);
            sassert(lu_sing);
            sassert(!solve_cls.use_div_fallback);
        }
        if (solve_cls.is_singular) {
            sassert(lu_sing);
            sassert(!solve_cls.use_div_fallback);
        }
        if (solve_cls.use_div_fallback) {
            sassert(!solve_cls.is_singular);
            sassert(lu_sing);
            sassert(!abs_inv_diag_finite);
        }
        if (!lu_sing) {
            sassert(!solve_cls.is_singular);
            sassert(!solve_cls.use_div_fallback);
            sassert(!nonfinite_mat);
            sassert(row_scale_positive);
            sassert(abs_diag_above_tol);
            sassert(abs_diag_finite);
            sassert(abs_inv_diag_finite);
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
