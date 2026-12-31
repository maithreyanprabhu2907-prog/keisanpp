#pragma once

// keisan/matrix_free/dg_sumfact_checks.hpp
// Pure, noexcept, zero-allocation leaf validation and index-geometry kernels
// for stateless DG sum-factorization, even-odd decomposition, and batched face
// trace interpolation/projection (ADR 0001 / ADR 0004 seam).
// Intentionally independent of ksimd.hpp, OpenMP, and exception wrappers so
// Clang 14 SeaHorn and Alive2 can verify these functions directly.

#include "checks.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace keisan::matrix_free::detail {

    struct TensorAxisGeometry {
        std::size_t inner = 0;
        std::size_t outer = 0;
        std::size_t n_in = 0;
        std::size_t n_out = 0;
        std::size_t in_dofs = 0;
        std::size_t out_dofs = 0;
    };

    struct EvenOddPairLayout {
        std::size_t half_in = 0;
        std::size_t half_out = 0;
        bool has_mid_in = false;
        bool has_mid_out = false;
        std::size_t mid_in = 0;
        std::size_t mid_out = 0;
        std::size_t mul_count_per_fiber = 0;
    };

    // Validates 1D/2D/3D tensor-product contraction dimensions and computes
    // (inner, outer, n_in, n_out, in_dofs, out_dofs) with checked std::size_t
    // arithmetic. Tensor storage is lexicographic with axis 0 (X) fastest:
    //   1D: (nx)          -> axis in {0}
    //   2D: (nx, ny)      -> axis in {0, 1}
    //   3D: (nx, ny, nz)  -> axis in {0, 1, 2}
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_tensor_axis_geometry_checked(
        std::size_t dim,
        std::size_t axis,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        std::size_t n_out,
        TensorAxisGeometry& out_geom
    ) noexcept {
        out_geom = TensorAxisGeometry{};
        if (dim == 0 || dim > 3 || axis >= dim) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }

        const std::size_t eff_ny = (dim >= 2) ? ny : std::size_t{1};
        const std::size_t eff_nz = (dim == 3) ? nz : std::size_t{1};

        std::size_t inner = 1;
        std::size_t n_in = 0;
        std::size_t outer = 1;

        if (axis == 0) {
            inner = 1;
            n_in = nx;
            if (!mf_checked_mul(eff_ny, eff_nz, outer)) {
                return MatrixFreeCheckStatus::overflow;
            }
        } else if (axis == 1) {
            inner = nx;
            n_in = eff_ny;
            outer = eff_nz;
        } else {
            if (!mf_checked_mul(nx, eff_ny, inner)) {
                return MatrixFreeCheckStatus::overflow;
            }
            n_in = eff_nz;
            outer = 1;
        }

        std::size_t tmp_in = 0;
        std::size_t in_dofs = 0;
        std::size_t tmp_out = 0;
        std::size_t out_dofs = 0;
        if (!mf_checked_mul(outer, n_in, tmp_in) ||
            !mf_checked_mul(tmp_in, inner, in_dofs) ||
            !mf_checked_mul(outer, n_out, tmp_out) ||
            !mf_checked_mul(tmp_out, inner, out_dofs)) {
            return MatrixFreeCheckStatus::overflow;
        }

        out_geom.inner = inner;
        out_geom.outer = outer;
        out_geom.n_in = n_in;
        out_geom.n_out = n_out;
        out_geom.in_dofs = in_dofs;
        out_geom.out_dofs = out_dofs;
        return MatrixFreeCheckStatus::ok;
    }

    // Validates a row-major (n_out x n_in) 1D operator matrix with leading dimension ld.
    [[nodiscard]] constexpr MatrixFreeCheckStatus check_dg_operator_dims(
        std::size_t n_out,
        std::size_t n_in,
        std::size_t ld
    ) noexcept {
        if (n_out == 0 || n_in == 0) {
            return MatrixFreeCheckStatus::ok;
        }
        if (ld < n_in) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        std::size_t last_row_off = 0;
        std::size_t max_idx = 0;
        if (!mf_checked_mul(n_out - 1, ld, last_row_off) ||
            !mf_checked_add(last_row_off, n_in - 1, max_idx)) {
            return MatrixFreeCheckStatus::overflow;
        }
        (void)max_idx;
        return MatrixFreeCheckStatus::ok;
    }

    // Validates EntityBatchView capacities, active lane bounds, and operator dims
    // for a batched tensor-product axis contraction.
    [[nodiscard]] constexpr MatrixFreeCheckStatus check_dg_batch_contract_args(
        const TensorAxisGeometry& geom,
        std::size_t in_dofs_per_entity,
        std::size_t out_dofs_per_entity,
        std::size_t lane_width,
        std::size_t active_lanes,
        std::size_t ld
    ) noexcept {
        if (lane_width == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        if (active_lanes > lane_width) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        const auto op_st = check_dg_operator_dims(geom.n_out, geom.n_in, ld);
        if (op_st != MatrixFreeCheckStatus::ok) {
            return op_st;
        }
        if (in_dofs_per_entity < geom.in_dofs || out_dofs_per_entity < geom.out_dofs) {
            return MatrixFreeCheckStatus::size_too_small;
        }
        std::size_t in_elems = 0;
        std::size_t out_elems = 0;
        if (!mf_checked_mul(geom.in_dofs, lane_width, in_elems) ||
            !mf_checked_mul(geom.out_dofs, lane_width, out_elems)) {
            return MatrixFreeCheckStatus::overflow;
        }
        (void)in_elems;
        (void)out_elems;
        return MatrixFreeCheckStatus::ok;
    }

    // Computes even-odd pairing layout and exact per-fiber multiply count for
    // a centrosymmetric (n_out x n_in) 1D operator:
    //   mul_count = 2 * half_out * half_in
    //             + (has_mid_in  ? half_out : 0)
    //             + (has_mid_out ? half_in  : 0)
    //             + ((has_mid_in && has_mid_out) ? 1 : 0)
    //             == ceil((n_out * n_in) / 2)
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_even_odd_pair_layout_checked(
        std::size_t n_out,
        std::size_t n_in,
        EvenOddPairLayout& out_layout
    ) noexcept {
        out_layout = EvenOddPairLayout{};
        if (n_out == 0 || n_in == 0) {
            return MatrixFreeCheckStatus::ok;
        }
        const std::size_t half_in = n_in / 2;
        const std::size_t half_out = n_out / 2;
        const bool has_mid_in = (n_in & std::size_t{1}) != 0;
        const bool has_mid_out = (n_out & std::size_t{1}) != 0;

        std::size_t pair_prod = 0;
        std::size_t two_pairs = 0;
        std::size_t total_muls = 0;
        if (!mf_checked_mul(half_out, half_in, pair_prod) ||
            !mf_checked_mul(pair_prod, 2, two_pairs)) {
            return MatrixFreeCheckStatus::overflow;
        }
        total_muls = two_pairs;
        if (has_mid_in && !mf_checked_add(total_muls, half_out, total_muls)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (has_mid_out && !mf_checked_add(total_muls, half_in, total_muls)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (has_mid_in && has_mid_out && !mf_checked_add(total_muls, 1, total_muls)) {
            return MatrixFreeCheckStatus::overflow;
        }

        out_layout.half_in = half_in;
        out_layout.half_out = half_out;
        out_layout.has_mid_in = has_mid_in;
        out_layout.has_mid_out = has_mid_out;
        out_layout.mid_in = half_in;
        out_layout.mid_out = half_out;
        out_layout.mul_count_per_fiber = total_muls;
        return MatrixFreeCheckStatus::ok;
    }

    // Validates an even-odd pair index (i, j) and computes mirrored indices
    // (ri, rj) = (n_out - 1 - i, n_in - 1 - j), guaranteeing i < ri < n_out
    // and j < rj < n_in with zero underflow.
    [[nodiscard]] constexpr MatrixFreeCheckStatus check_even_odd_pair_indices(
        std::size_t n_out,
        std::size_t n_in,
        std::size_t i,
        std::size_t j,
        std::size_t& out_ri,
        std::size_t& out_rj
    ) noexcept {
        out_ri = 0;
        out_rj = 0;
        const std::size_t half_out = n_out / 2;
        const std::size_t half_in = n_in / 2;
        if (i >= half_out || j >= half_in) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        out_ri = (n_out - 1) - i;
        out_rj = (n_in - 1) - j;
        return MatrixFreeCheckStatus::ok;
    }

    // Checked fiber linear offset: (o * n_q + q) * inner + inner_idx < total_dofs.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_dg_fiber_offset_checked(
        std::size_t o,
        std::size_t outer,
        std::size_t q,
        std::size_t n_q,
        std::size_t inner_idx,
        std::size_t inner,
        std::size_t total_dofs,
        std::size_t& out_offset
    ) noexcept {
        out_offset = 0;
        if (o >= outer || q >= n_q || inner_idx >= inner) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        std::size_t base = 0;
        std::size_t row = 0;
        std::size_t scaled = 0;
        std::size_t off = 0;
        if (!mf_checked_mul(o, n_q, base) ||
            !mf_checked_add(base, q, row) ||
            !mf_checked_mul(row, inner, scaled) ||
            !mf_checked_add(scaled, inner_idx, off)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (off >= total_dofs) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        out_offset = off;
        return MatrixFreeCheckStatus::ok;
    }

    // Validates local face index in [0, 2*dim) and computes the normal axis,
    // side (0 = low/minus, 1 = high/plus), and volume-to-face contraction geometry
    // (in_dofs = cell DoFs, out_dofs = face DoFs, n_in = normal extent, n_out = 1).
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_face_trace_geometry_checked(
        std::size_t dim,
        std::size_t local_face,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        std::size_t& out_norm_axis,
        std::size_t& out_side,
        TensorAxisGeometry& out_geom
    ) noexcept {
        out_norm_axis = 0;
        out_side = 0;
        out_geom = TensorAxisGeometry{};
        if (dim == 0 || dim > 3) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        if (local_face >= 2 * dim) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        const std::size_t norm_axis = local_face / 2;
        const std::size_t side = local_face & std::size_t{1};
        const auto st = compute_tensor_axis_geometry_checked(
            dim, norm_axis, nx, ny, nz, 1, out_geom
        );
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        out_norm_axis = norm_axis;
        out_side = side;
        return MatrixFreeCheckStatus::ok;
    }

    // Validates 1D operator centrosymmetry by delegating directly to the
    // pure noexcept leaf check in matrix_free/checks.hpp (ADR 0004).
    template<typename T>
        requires std::is_floating_point_v<T>
    [[nodiscard]] inline MatrixFreeCheckStatus check_even_odd_centrosymmetry(
        const T* op,
        std::size_t n_out,
        std::size_t n_in,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol
    ) noexcept {
        return check_centrosymmetric_1d(op, n_out, n_in, ld, mode, abs_tol);
    }

} // namespace keisan::matrix_free::detail
