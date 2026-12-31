#pragma once

// keisan/tensor/batched_soa_checks.hpp
// Pure, noexcept, zero-allocation leaf validation, workspace/scratch layout,
// stride/pivot bounds, and singularity-classification kernels for runtime-N
// batched SoA LU factorization and linear solvers (ADR 0001 / ADR 0004 seam).
// Intentionally independent of ksimd.hpp, OpenMP, and exception wrappers so
// Clang 14 SeaHorn and Alive2 can verify these functions directly.

#include <cstddef>
#include <cstdint>
#include <limits>

namespace keisan::detail {

    enum class BatchedSoaCheckStatus : std::uint8_t {
        ok = 0,
        invalid_dimension,
        invalid_stride,
        invalid_pivot_index,
        pivot_type_overflow,
        null_pointer,
        overflow,
        buffer_too_small,
        misaligned_buffer
    };

    enum class BatchedSoaKernelKind : std::uint8_t {
        solve = 0,
        lu_factor = 1,
        lu_solve = 2
    };

    [[nodiscard]] constexpr bool bsoa_checked_mul(
        std::size_t a,
        std::size_t b,
        std::size_t& out
    ) noexcept {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
            return false;
        }
        out = a * b;
        return true;
    }

    [[nodiscard]] constexpr bool bsoa_checked_add(
        std::size_t a,
        std::size_t b,
        std::size_t& out
    ) noexcept {
        if (a > std::numeric_limits<std::size_t>::max() - b) {
            return false;
        }
        out = a + b;
        return true;
    }

    [[nodiscard]] constexpr bool bsoa_is_pow2(std::size_t value) noexcept {
        return value != 0 && (value & (value - 1)) == 0;
    }

    [[nodiscard]] constexpr bool bsoa_align_up_checked(
        std::size_t value,
        std::size_t align,
        std::size_t& out
    ) noexcept {
        if (!bsoa_is_pow2(align)) {
            return false;
        }
        const std::size_t mask = align - 1;
        if (!bsoa_checked_add(value, mask, out)) {
            return false;
        }
        out &= ~mask;
        return true;
    }

    [[nodiscard]] constexpr BatchedSoaCheckStatus check_pivot_type_range(
        std::size_t n,
        std::size_t pivot_index_max
    ) noexcept {
        if (n <= 1) {
            return BatchedSoaCheckStatus::ok;
        }
        if ((n - 1) > pivot_index_max) {
            return BatchedSoaCheckStatus::pivot_type_overflow;
        }
        return BatchedSoaCheckStatus::ok;
    }

    [[nodiscard]] constexpr BatchedSoaCheckStatus check_pivot_index_bounds(
        std::size_t n,
        std::size_t step_i,
        std::size_t pivot_idx
    ) noexcept {
        if (n == 0 || step_i >= n) {
            return BatchedSoaCheckStatus::invalid_dimension;
        }
        if (pivot_idx < step_i || pivot_idx >= n) {
            return BatchedSoaCheckStatus::invalid_pivot_index;
        }
        return BatchedSoaCheckStatus::ok;
    }

    [[nodiscard]] constexpr BatchedSoaCheckStatus check_soa_stride_and_offset(
        std::size_t components,
        std::size_t batch_size,
        std::size_t component_stride,
        std::size_t comp_idx,
        std::size_t& out_offset
    ) noexcept {
        out_offset = 0;
        if (comp_idx >= components) {
            return BatchedSoaCheckStatus::invalid_dimension;
        }
        if (batch_size > 0 && component_stride < batch_size) {
            return BatchedSoaCheckStatus::invalid_stride;
        }
        std::size_t total_elems = 0;
        if (!bsoa_checked_mul(components, component_stride, total_elems)) {
            return BatchedSoaCheckStatus::overflow;
        }
        (void)total_elems;
        if (!bsoa_checked_mul(comp_idx, component_stride, out_offset)) {
            return BatchedSoaCheckStatus::overflow;
        }
        return BatchedSoaCheckStatus::ok;
    }

    struct SoaDynamicLuLayout {
        std::size_t n = 0;
        std::size_t batch_size = 0;
        std::size_t lu_components = 0;
        std::size_t pivot_components = 0;
        std::size_t lu_elems = 0;
        std::size_t pivot_elems = 0;
        std::size_t lu_bytes = 0;
        std::size_t pivot_offset = 0;
        std::size_t pivot_bytes = 0;
        std::size_t total_bytes = 0;
    };

    [[nodiscard]] constexpr BatchedSoaCheckStatus compute_dynamic_lu_workspace_layout_checked(
        std::size_t n,
        std::size_t batch_size,
        std::size_t scalar_size,
        std::size_t scalar_align,
        std::size_t pivot_size,
        std::size_t pivot_align,
        std::size_t pivot_index_max,
        SoaDynamicLuLayout& out
    ) noexcept {
        out = SoaDynamicLuLayout{};
        if (scalar_size == 0 || !bsoa_is_pow2(scalar_align)) {
            return BatchedSoaCheckStatus::invalid_dimension;
        }
        if (n == 0) {
            return BatchedSoaCheckStatus::invalid_dimension;
        }
        if (n > 1 && (pivot_size == 0 || !bsoa_is_pow2(pivot_align))) {
            return BatchedSoaCheckStatus::invalid_dimension;
        }
        if (check_pivot_type_range(n, pivot_index_max) != BatchedSoaCheckStatus::ok) {
            return BatchedSoaCheckStatus::pivot_type_overflow;
        }

        std::size_t lu_comps = 0;
        if (!bsoa_checked_mul(n, n, lu_comps)) {
            return BatchedSoaCheckStatus::overflow;
        }
        const std::size_t piv_comps = (n > 1) ? (n - 1) : 0;

        std::size_t lu_elems = 0;
        std::size_t lu_bytes = 0;
        if (!bsoa_checked_mul(lu_comps, batch_size, lu_elems) ||
            !bsoa_checked_mul(lu_elems, scalar_size, lu_bytes)) {
            return BatchedSoaCheckStatus::overflow;
        }

        if (piv_comps == 0 || batch_size == 0) {
            out.n = n;
            out.batch_size = batch_size;
            out.lu_components = lu_comps;
            out.pivot_components = piv_comps;
            out.lu_elems = lu_elems;
            out.lu_bytes = lu_bytes;
            out.total_bytes = lu_bytes;
            return BatchedSoaCheckStatus::ok;
        }

        const std::size_t worst_pad = (pivot_align > scalar_align) ? (pivot_align - scalar_align) : 0;
        std::size_t piv_offset_bound = 0;
        std::size_t piv_elems = 0;
        std::size_t piv_bytes = 0;
        std::size_t total_bytes = 0;
        if (!bsoa_checked_add(lu_bytes, worst_pad, piv_offset_bound) ||
            !bsoa_checked_mul(piv_comps, batch_size, piv_elems) ||
            !bsoa_checked_mul(piv_elems, pivot_size, piv_bytes) ||
            !bsoa_checked_add(piv_offset_bound, piv_bytes, total_bytes)) {
            return BatchedSoaCheckStatus::overflow;
        }

        out.n = n;
        out.batch_size = batch_size;
        out.lu_components = lu_comps;
        out.pivot_components = piv_comps;
        out.lu_elems = lu_elems;
        out.pivot_elems = piv_elems;
        out.lu_bytes = lu_bytes;
        out.pivot_offset = piv_offset_bound;
        out.pivot_bytes = piv_bytes;
        out.total_bytes = total_bytes;
        return BatchedSoaCheckStatus::ok;
    }

    struct SoaDynamicScratchLayout {
        std::size_t n = 0;
        std::size_t lane_width = 1;
        std::size_t max_threads = 1;
        std::size_t a_offset = 0;
        std::size_t rhs_offset = 0;
        std::size_t sol_offset = 0;
        std::size_t row_scale_offset = 0;
        std::size_t inv_ovf_offset = 0;
        std::size_t piv_offset = 0;
        std::size_t per_thread_bytes = 0;
        std::size_t leading_pad_bound = 0;
        std::size_t total_bytes = 0;
        std::size_t slice_align = 1;
    };

    [[nodiscard]] constexpr BatchedSoaCheckStatus compute_dynamic_scratch_layout_checked(
        BatchedSoaKernelKind kind,
        std::size_t n,
        std::size_t lane_width_in,
        std::size_t max_threads_in,
        std::size_t scalar_size,
        std::size_t scalar_align,
        std::size_t pivot_size,
        std::size_t pivot_align,
        SoaDynamicScratchLayout& out
    ) noexcept {
        out = SoaDynamicScratchLayout{};
        const std::size_t w = (lane_width_in == 0) ? 1 : lane_width_in;
        const std::size_t threads = (max_threads_in == 0) ? 1 : max_threads_in;
        if (scalar_size == 0 || !bsoa_is_pow2(scalar_align)) {
            return BatchedSoaCheckStatus::invalid_dimension;
        }
        if (kind == BatchedSoaKernelKind::lu_factor &&
            n > 1 && (pivot_size == 0 || !bsoa_is_pow2(pivot_align))) {
            return BatchedSoaCheckStatus::invalid_dimension;
        }
        if (n == 0) {
            out.lane_width = w;
            out.max_threads = threads;
            return BatchedSoaCheckStatus::ok;
        }

        std::size_t max_type_align = scalar_align;
        if (kind == BatchedSoaKernelKind::lu_factor && n > 1 && pivot_align > max_type_align) {
            max_type_align = pivot_align;
        }
        // Align per-thread slices to 64B when multi-threaded to avoid false sharing.
        const std::size_t slice_align = (threads > 1 && max_type_align < 64) ? 64 : max_type_align;

        std::size_t nn = 0;
        std::size_t nnw = 0;
        std::size_t nw = 0;
        std::size_t nm1w = 0;
        if (!bsoa_checked_mul(n, n, nn) ||
            !bsoa_checked_mul(nn, w, nnw) ||
            !bsoa_checked_mul(n, w, nw) ||
            !bsoa_checked_mul((n > 1) ? (n - 1) : 0, w, nm1w)) {
            return BatchedSoaCheckStatus::overflow;
        }

        std::size_t a_bytes = 0;
        std::size_t rhs_bytes = 0;
        std::size_t sol_bytes = 0;
        std::size_t scale_bytes = 0;
        std::size_t piv_bytes = 0;
        if (!bsoa_checked_mul(nnw, scalar_size, a_bytes) ||
            !bsoa_checked_mul(nw, scalar_size, rhs_bytes) ||
            !bsoa_checked_mul(nw, scalar_size, sol_bytes) ||
            !bsoa_checked_mul(nw, scalar_size, scale_bytes)) {
            return BatchedSoaCheckStatus::overflow;
        }
        if (kind == BatchedSoaKernelKind::lu_factor && n > 1) {
            if (!bsoa_checked_mul(nm1w, pivot_size, piv_bytes)) {
                return BatchedSoaCheckStatus::overflow;
            }
        }

        std::size_t cursor = 0;
        auto push_region = [&](std::size_t bytes, std::size_t align, std::size_t& region_off) noexcept -> bool {
            if (!bsoa_align_up_checked(cursor, align, region_off)) {
                return false;
            }
            if (!bsoa_checked_add(region_off, bytes, cursor)) {
                return false;
            }
            return true;
        };

        out.n = n;
        out.lane_width = w;
        out.max_threads = threads;
        out.slice_align = slice_align;

        if (kind == BatchedSoaKernelKind::solve) {
            if (!push_region(a_bytes, scalar_align, out.a_offset) ||
                !push_region(rhs_bytes, scalar_align, out.rhs_offset) ||
                !push_region(sol_bytes, scalar_align, out.sol_offset) ||
                !push_region(scale_bytes, scalar_align, out.row_scale_offset) ||
                !push_region(nw, 1, out.inv_ovf_offset)) {
                return BatchedSoaCheckStatus::overflow;
            }
        } else if (kind == BatchedSoaKernelKind::lu_factor) {
            if (!push_region(a_bytes, scalar_align, out.a_offset) ||
                !push_region(scale_bytes, scalar_align, out.row_scale_offset)) {
                return BatchedSoaCheckStatus::overflow;
            }
            if (n > 1) {
                if (!push_region(piv_bytes, pivot_align, out.piv_offset)) {
                    return BatchedSoaCheckStatus::overflow;
                }
            }
        } else {
            if (!push_region(rhs_bytes, scalar_align, out.rhs_offset) ||
                !push_region(sol_bytes, scalar_align, out.sol_offset)) {
                return BatchedSoaCheckStatus::overflow;
            }
        }

        std::size_t per_thread = 0;
        if (!bsoa_align_up_checked(cursor, slice_align, per_thread)) {
            return BatchedSoaCheckStatus::overflow;
        }
        const std::size_t leading_pad_bound = slice_align - 1;
        std::size_t all_threads_bytes = 0;
        std::size_t total_bytes = 0;
        if (!bsoa_checked_mul(per_thread, threads, all_threads_bytes) ||
            !bsoa_checked_add(leading_pad_bound, all_threads_bytes, total_bytes)) {
            return BatchedSoaCheckStatus::overflow;
        }

        out.per_thread_bytes = per_thread;
        out.leading_pad_bound = leading_pad_bound;
        out.total_bytes = total_bytes;
        return BatchedSoaCheckStatus::ok;
    }

    [[nodiscard]] constexpr BatchedSoaCheckStatus check_bsoa_scratch_capacity(
        std::size_t available_bytes,
        std::size_t required_bytes
    ) noexcept {
        return (available_bytes < required_bytes)
            ? BatchedSoaCheckStatus::buffer_too_small
            : BatchedSoaCheckStatus::ok;
    }

    struct SingularityClassification {
        bool is_singular = false;
        bool use_div_fallback = false;
    };

    [[nodiscard]] constexpr bool bsoa_is_singular_from_flags(
        bool nonfinite_mat,
        bool row_scale_positive,
        bool abs_diag_above_tol,
        bool abs_diag_finite
    ) noexcept {
        return nonfinite_mat || !row_scale_positive || !abs_diag_above_tol || !abs_diag_finite;
    }

    [[nodiscard]] constexpr SingularityClassification bsoa_classify_solve_from_flags(
        bool nonfinite_mat,
        bool row_scale_positive,
        bool abs_diag_above_tol,
        bool abs_diag_finite,
        bool abs_inv_diag_finite
    ) noexcept {
        const bool is_sing = bsoa_is_singular_from_flags(
            nonfinite_mat, row_scale_positive, abs_diag_above_tol, abs_diag_finite);
        return SingularityClassification{is_sing, !is_sing && !abs_inv_diag_finite};
    }

    [[nodiscard]] constexpr bool bsoa_is_singular_lu_from_flags(
        bool nonfinite_mat,
        bool row_scale_positive,
        bool abs_diag_above_tol,
        bool abs_diag_finite,
        bool abs_inv_diag_finite
    ) noexcept {
        return bsoa_is_singular_from_flags(
                   nonfinite_mat, row_scale_positive, abs_diag_above_tol, abs_diag_finite) ||
               !abs_inv_diag_finite;
    }

    template<typename T>
    [[nodiscard]] constexpr bool bsoa_is_singular_pivot(
        bool nonfinite_mat,
        T row_scale,
        T abs_diag,
        T rel_eps,
        T max_finite
    ) noexcept {
        const T sing_tol = row_scale * rel_eps;
        return bsoa_is_singular_from_flags(
            nonfinite_mat,
            row_scale > T{0},
            abs_diag > sing_tol,
            abs_diag <= max_finite);
    }

    template<typename T>
    [[nodiscard]] constexpr SingularityClassification bsoa_classify_solve_pivot(
        bool nonfinite_mat,
        T row_scale,
        T abs_diag,
        T rel_eps,
        T max_finite,
        T abs_inv_diag
    ) noexcept {
        const T sing_tol = row_scale * rel_eps;
        return bsoa_classify_solve_from_flags(
            nonfinite_mat,
            row_scale > T{0},
            abs_diag > sing_tol,
            abs_diag <= max_finite,
            abs_inv_diag <= max_finite);
    }

    template<typename T>
    [[nodiscard]] constexpr bool bsoa_is_singular_lu_pivot(
        bool nonfinite_mat,
        T row_scale,
        T abs_diag,
        T rel_eps,
        T max_finite,
        T abs_inv_diag
    ) noexcept {
        const T sing_tol = row_scale * rel_eps;
        return bsoa_is_singular_lu_from_flags(
            nonfinite_mat,
            row_scale > T{0},
            abs_diag > sing_tol,
            abs_diag <= max_finite,
            abs_inv_diag <= max_finite);
    }

    template<typename T>
    [[nodiscard]] constexpr T bsoa_elim_step_scalar(T a_kj, T factor, T a_ij) noexcept {
        return a_kj - factor * a_ij;
    }

} // namespace keisan::detail
