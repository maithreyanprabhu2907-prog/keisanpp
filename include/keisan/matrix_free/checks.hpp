#pragma once

// keisan/matrix_free/checks.hpp
// Pure, noexcept, zero-allocation leaf validation kernels for matrix_free
// coloring, cell batching, scheduling, and 1D centrosymmetry checking
// (ADR 0001 / ADR 0004 seam).
// Intentionally independent of ksimd.hpp, OpenMP, and exception wrappers so
// Clang 14 SeaHorn and Alive2 can verify these functions directly.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace keisan::matrix_free::detail {

    enum class MatrixFreeCheckStatus : std::uint8_t {
        ok = 0,
        overflow,
        size_too_small,
        out_of_range,
        null_pointer,
        invalid_dimension,
        not_centrosymmetric
    };

    enum class CentrosymmetryMode : std::uint8_t {
        symmetric = 0,
        skew_symmetric = 1
    };

    // WorkspaceArena makes 5 64-byte-aligned allocations inside color_entities_exact:
    // dof_offsets, dof_cursor, entity_colors, forbidden_epoch, dof_entities.
    // Worst-case alignment slack is <= 5 * 63 = 315 bytes; round to 320 (5 * 64).
    inline constexpr std::size_t kColoringArenaAllocCount = 5;
    inline constexpr std::size_t kColoringArenaAlignBytes = 64;
    inline constexpr std::size_t kColoringArenaSlackBytes =
        kColoringArenaAllocCount * kColoringArenaAlignBytes;

    [[nodiscard]] constexpr bool mf_checked_mul(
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

    [[nodiscard]] constexpr bool mf_checked_add(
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

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_coloring_output_bounds(
        std::size_t num_entities,
        std::size_t ordered_ids_size,
        std::size_t color_offsets_size
    ) noexcept {
        if (num_entities == 0) {
            return MatrixFreeCheckStatus::ok;
        }
        std::size_t offsets_needed = 0;
        if (!mf_checked_add(num_entities, 1, offsets_needed)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (ordered_ids_size < num_entities || color_offsets_size < offsets_needed) {
            return MatrixFreeCheckStatus::size_too_small;
        }
        return MatrixFreeCheckStatus::ok;
    }

    // Exact element count of std::size_t scratch needed by color_entities_exact:
    //   (num_dofs + 1) + num_dofs + 2 * num_entities + total_incidence
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_coloring_scratch_elems_checked(
        std::size_t num_entities,
        std::size_t num_dofs,
        std::size_t total_incidence,
        std::size_t& out_elems
    ) noexcept {
        out_elems = 0;
        std::size_t dof_offsets_elems = 0;
        std::size_t two_entities = 0;
        std::size_t sum = 0;
        if (!mf_checked_add(num_dofs, 1, dof_offsets_elems) ||
            !mf_checked_mul(num_entities, 2, two_entities) ||
            !mf_checked_add(dof_offsets_elems, num_dofs, sum) ||
            !mf_checked_add(sum, two_entities, sum) ||
            !mf_checked_add(sum, total_incidence, out_elems)) {
            return MatrixFreeCheckStatus::overflow;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_coloring_arena_bytes_checked(
        std::size_t num_entities,
        std::size_t num_dofs,
        std::size_t total_incidence,
        std::size_t alignment_slack,
        std::size_t& out_bytes
    ) noexcept {
        out_bytes = 0;
        std::size_t elems = 0;
        const auto st = compute_coloring_scratch_elems_checked(
            num_entities, num_dofs, total_incidence, elems
        );
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        std::size_t raw_bytes = 0;
        if (!mf_checked_mul(elems, sizeof(std::size_t), raw_bytes) ||
            !mf_checked_add(raw_bytes, alignment_slack, out_bytes)) {
            return MatrixFreeCheckStatus::overflow;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_cell_incidence_checked(
        std::size_t num_cells,
        std::size_t dofs_per_cell,
        std::size_t& out_incidence
    ) noexcept {
        out_incidence = 0;
        if (!mf_checked_mul(num_cells, dofs_per_cell, out_incidence)) {
            return MatrixFreeCheckStatus::overflow;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_interior_face_incidence_checked(
        std::size_t num_faces,
        std::size_t dofs_per_cell,
        std::size_t& out_incidence
    ) noexcept {
        out_incidence = 0;
        std::size_t two_faces = 0;
        if (!mf_checked_mul(num_faces, 2, two_faces) ||
            !mf_checked_mul(two_faces, dofs_per_cell, out_incidence)) {
            return MatrixFreeCheckStatus::overflow;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_cell_connectivity_bounds(
        std::size_t num_cells,
        std::size_t dofs_per_cell,
        std::size_t cell_dofs_size
    ) noexcept {
        std::size_t needed = 0;
        if (!mf_checked_mul(num_cells, dofs_per_cell, needed)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (cell_dofs_size < needed) {
            return MatrixFreeCheckStatus::size_too_small;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_cell_index_bounds(
        std::size_t cell_id,
        std::size_t num_cells
    ) noexcept {
        return (cell_id < num_cells)
            ? MatrixFreeCheckStatus::ok
            : MatrixFreeCheckStatus::out_of_range;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_dof_index_bounds(
        std::size_t dof_id,
        std::size_t num_dofs
    ) noexcept {
        return (dof_id < num_dofs)
            ? MatrixFreeCheckStatus::ok
            : MatrixFreeCheckStatus::out_of_range;
    }

    // Validates interior face cell and local-face indices.
    // Pass faces_per_cell == 0 to skip local-face range checking.
    [[nodiscard]] constexpr MatrixFreeCheckStatus check_face_index_bounds(
        std::size_t cell_minus,
        std::size_t cell_plus,
        std::size_t num_cells,
        std::size_t local_face_minus,
        std::size_t local_face_plus,
        std::size_t faces_per_cell = 0
    ) noexcept {
        if (cell_minus >= num_cells || cell_plus >= num_cells) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        if (faces_per_cell > 0 &&
            (local_face_minus >= faces_per_cell || local_face_plus >= faces_per_cell)) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        return MatrixFreeCheckStatus::ok;
    }

    // Validates boundary face cell and local-face indices.
    // Pass faces_per_cell == 0 to skip local-face range checking.
    [[nodiscard]] constexpr MatrixFreeCheckStatus check_boundary_face_index_bounds(
        std::size_t cell_minus,
        std::size_t num_cells,
        std::size_t local_face_minus,
        std::size_t faces_per_cell = 0
    ) noexcept {
        if (cell_minus >= num_cells) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        if (faces_per_cell > 0 && local_face_minus >= faces_per_cell) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_loop_scratch_layout_checked(
        std::size_t buffers_per_thread,
        std::size_t dofs_per_entity,
        std::size_t lane_width,
        std::size_t max_threads,
        std::size_t& out_slot_elems,
        std::size_t& out_total_elems
    ) noexcept {
        out_slot_elems = 0;
        out_total_elems = 0;
        if (lane_width == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        const std::size_t eff_threads = (max_threads == 0) ? 1 : max_threads;
        std::size_t buf_elems = 0;
        std::size_t slot_elems = 0;
        if (!mf_checked_mul(dofs_per_entity, lane_width, buf_elems) ||
            !mf_checked_mul(buffers_per_thread, buf_elems, slot_elems) ||
            !mf_checked_mul(slot_elems, eff_threads, out_total_elems)) {
            return MatrixFreeCheckStatus::overflow;
        }
        out_slot_elems = slot_elems;
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_loop_scratch_elems_checked(
        std::size_t buffers_per_thread,
        std::size_t dofs_per_entity,
        std::size_t lane_width,
        std::size_t max_threads,
        std::size_t& out_elems
    ) noexcept {
        std::size_t slot_elems = 0;
        return compute_loop_scratch_layout_checked(
            buffers_per_thread, dofs_per_entity, lane_width, max_threads, slot_elems, out_elems
        );
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_loop_scratch_capacity(
        std::size_t available_elems,
        std::size_t buffers_per_thread,
        std::size_t dofs_per_entity,
        std::size_t lane_width,
        std::size_t max_threads,
        std::size_t& out_slot_elems
    ) noexcept {
        out_slot_elems = 0;
        std::size_t slot_elems = 0;
        std::size_t total_needed = 0;
        const auto st = compute_loop_scratch_layout_checked(
            buffers_per_thread, dofs_per_entity, lane_width, max_threads, slot_elems, total_needed
        );
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        out_slot_elems = slot_elems;
        if (available_elems < total_needed) {
            return MatrixFreeCheckStatus::size_too_small;
        }
        return MatrixFreeCheckStatus::ok;
    }

    // Checked ceiling division: ceil(n_entities / lane_width) without n_entities + lane_width - 1 overflow.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_batch_count_checked(
        std::size_t n_entities,
        std::size_t lane_width,
        std::size_t& out_batches
    ) noexcept {
        out_batches = 0;
        if (lane_width == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        if (n_entities == 0) {
            return MatrixFreeCheckStatus::ok;
        }
        out_batches = std::size_t{1} + ((n_entities - std::size_t{1}) / lane_width);
        return MatrixFreeCheckStatus::ok;
    }

    // Checked cell-to-DoF table offset: cell_id * dofs_per_cell + local_dof < cell_dofs_size.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_cell_dof_offset_checked(
        std::size_t cell_id,
        std::size_t num_cells,
        std::size_t local_dof,
        std::size_t dofs_per_cell,
        std::size_t cell_dofs_size,
        std::size_t& out_offset
    ) noexcept {
        out_offset = 0;
        if (cell_id >= num_cells || local_dof >= dofs_per_cell) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        std::size_t base = 0;
        std::size_t off = 0;
        if (!mf_checked_mul(cell_id, dofs_per_cell, base) ||
            !mf_checked_add(base, local_dof, off)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (off >= cell_dofs_size) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        out_offset = off;
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_batch_view_capacity(
        std::size_t dofs_per_entity,
        std::size_t lane_width,
        std::size_t active_lanes,
        std::size_t buffer_elems
    ) noexcept {
        if (lane_width == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        if (active_lanes > lane_width) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        std::size_t needed = 0;
        if (!mf_checked_mul(dofs_per_entity, lane_width, needed)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (buffer_elems < needed) {
            return MatrixFreeCheckStatus::size_too_small;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_coloring_scratch_capacity(
        std::size_t available_elems,
        std::size_t num_entities,
        std::size_t num_dofs,
        std::size_t total_incidence
    ) noexcept {
        if (num_entities == 0) {
            return MatrixFreeCheckStatus::ok;
        }
        std::size_t needed = 0;
        const auto st = compute_coloring_scratch_elems_checked(
            num_entities, num_dofs, total_incidence, needed
        );
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        if (available_elems < needed) {
            return MatrixFreeCheckStatus::size_too_small;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_color_range(
        std::size_t begin,
        std::size_t end,
        std::size_t ordered_ids_size
    ) noexcept {
        if (begin > end || end > ordered_ids_size) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus check_color_partition_valid(
        const std::size_t* color_offsets,
        std::size_t color_offsets_size,
        std::size_t ordered_ids_size
    ) noexcept {
        if (color_offsets_size == 0) {
            return MatrixFreeCheckStatus::ok;
        }
        if (color_offsets == nullptr) {
            return MatrixFreeCheckStatus::null_pointer;
        }
        std::size_t prev = color_offsets[0];
        if (prev > ordered_ids_size) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        for (std::size_t c = 1; c < color_offsets_size; ++c) {
            const std::size_t cur = color_offsets[c];
            if (cur < prev || cur > ordered_ids_size) {
                return MatrixFreeCheckStatus::out_of_range;
            }
            prev = cur;
        }
        return MatrixFreeCheckStatus::ok;
    }

    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_max_loop_scratch_elems_checked(
        std::size_t dofs_per_cell,
        std::size_t dofs_per_face,
        std::size_t lane_width,
        std::size_t max_threads,
        std::size_t& out_elems
    ) noexcept {
        out_elems = 0;
        std::size_t cell_need = 0;
        std::size_t face_need = 0;
        auto st = compute_loop_scratch_elems_checked(2, dofs_per_cell, lane_width, max_threads, cell_need);
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        st = compute_loop_scratch_elems_checked(4, dofs_per_face, lane_width, max_threads, face_need);
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        out_elems = (cell_need > face_need) ? cell_need : face_need;
        return MatrixFreeCheckStatus::ok;
    }

    // Pure centrosymmetry check for a row-major (n_out x n_in) 1D operator matrix
    // with leading dimension ld:
    //   symmetric:      op[i, j] ==  op[n_out - 1 - i, n_in - 1 - j] (within abs_tol)
    //   skew_symmetric: op[i, j] == -op[n_out - 1 - i, n_in - 1 - j] (within abs_tol)
    // Non-finite entries are rejected with not_centrosymmetric.
    template<typename T>
        requires std::is_floating_point_v<T>
    [[nodiscard]] inline MatrixFreeCheckStatus check_centrosymmetric_1d(
        const T* op,
        std::size_t n_out,
        std::size_t n_in,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol
    ) noexcept {
        if (n_out == 0 || n_in == 0) {
            return MatrixFreeCheckStatus::ok;
        }
        if (op == nullptr) {
            return MatrixFreeCheckStatus::null_pointer;
        }
        if (ld < n_in || !std::isfinite(abs_tol) || abs_tol < T{0}) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        std::size_t last_row_off = 0;
        std::size_t max_idx = 0;
        if (!mf_checked_mul(n_out - 1, ld, last_row_off) ||
            !mf_checked_add(last_row_off, n_in - 1, max_idx)) {
            return MatrixFreeCheckStatus::overflow;
        }
        (void)max_idx;

        const std::size_t half_rows = (n_out / 2) + (n_out & std::size_t{1});
        const std::size_t half_cols = (n_in / 2) + (n_in & std::size_t{1});
        const bool odd_rows = (n_out % 2) != 0;

        for (std::size_t i = 0; i < half_rows; ++i) {
            const std::size_t ri = (n_out - 1) - i;
            const std::size_t j_end = (odd_rows && i == ri) ? half_cols : n_in;
            const T* row_a = op + i * ld;
            const T* row_b = op + ri * ld;
            for (std::size_t j = 0; j < j_end; ++j) {
                const std::size_t rj = (n_in - 1) - j;
                const T a = row_a[j];
                const T b = row_b[rj];
                if (!std::isfinite(a) || !std::isfinite(b)) {
                    return MatrixFreeCheckStatus::not_centrosymmetric;
                }
                const T diff = (mode == CentrosymmetryMode::symmetric) ? (a - b) : (a + b);
                if (!std::isfinite(diff) || std::fabs(diff) > abs_tol) {
                    return MatrixFreeCheckStatus::not_centrosymmetric;
                }
            }
        }
        return MatrixFreeCheckStatus::ok;
    }

} // namespace keisan::matrix_free::detail
