#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/matrix_free/checks.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
bool nd_bool(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    using keisan::matrix_free::detail::MatrixFreeCheckStatus;

    const std::size_t sel =
#if defined(KEISAN_MF_CHECKS_CASE)
        KEISAN_MF_CHECKS_CASE;
#else
        0;
#endif

    if (sel == 0) {
        // 1. Coloring output bounds + scratch elems, capacity, & arena bytes overflow.
        const std::size_t num_entities = nd_size_t();
        const std::size_t ordered_sz = nd_size_t();
        const std::size_t offsets_sz = nd_size_t();
        if (keisan::matrix_free::detail::check_coloring_output_bounds(
                num_entities, ordered_sz, offsets_sz
            ) == MatrixFreeCheckStatus::ok && num_entities > 0) {
            sassert(num_entities < kMax);
            sassert(ordered_sz >= num_entities);
            sassert(offsets_sz >= num_entities + 1);
        }

        const std::size_t num_dofs = nd_size_t();
        const std::size_t total_inc = nd_size_t();
        const std::size_t slack = nd_size_t();
        const std::size_t avail = nd_size_t();
        std::size_t elems = 0;
        if (keisan::matrix_free::detail::compute_coloring_scratch_elems_checked(
                num_entities, num_dofs, total_inc, elems
            ) == MatrixFreeCheckStatus::ok) {
            sassert(num_dofs < kMax);
            sassert(num_entities <= kMax / 2);
            sassert(elems == (num_dofs + 1) + num_dofs + (2 * num_entities) + total_inc);
            if (keisan::matrix_free::detail::check_coloring_scratch_capacity(
                    avail, num_entities, num_dofs, total_inc
                ) == MatrixFreeCheckStatus::ok && num_entities > 0) {
                sassert(avail >= elems);
            }
        }
        std::size_t bytes = 0;
        if (keisan::matrix_free::detail::compute_coloring_arena_bytes_checked(
                num_entities, num_dofs, total_inc, slack, bytes
            ) == MatrixFreeCheckStatus::ok) {
            sassert(bytes >= slack);
            sassert(((bytes - slack) & (sizeof(std::size_t) - 1)) == 0);
        }
    } else if (sel == 1) {
        // 2. Cell, DoF, interior face, and boundary face index bounds + connectivity + color range.
        const std::size_t num_cells = nd_size_t();
        const std::size_t num_dofs = nd_size_t();
        const std::size_t dofs_per_cell = nd_size_t();
        const std::size_t conn_sz = nd_size_t();
        if (keisan::matrix_free::detail::check_cell_connectivity_bounds(
                num_cells, dofs_per_cell, conn_sz
            ) == MatrixFreeCheckStatus::ok) {
            sassert(conn_sz >= num_cells * dofs_per_cell);
        }

        const std::size_t c_minus = nd_size_t();
        const std::size_t c_plus = nd_size_t();
        const std::size_t dof_id = nd_size_t();
        const std::size_t lf_minus = nd_size_t();
        const std::size_t lf_plus = nd_size_t();
        const std::size_t faces_per_cell = nd_size_t();
        if (keisan::matrix_free::detail::check_cell_index_bounds(c_minus, num_cells) ==
            MatrixFreeCheckStatus::ok) {
            sassert(c_minus < num_cells);
        }
        if (keisan::matrix_free::detail::check_dof_index_bounds(dof_id, num_dofs) ==
            MatrixFreeCheckStatus::ok) {
            sassert(dof_id < num_dofs);
        }
        if (keisan::matrix_free::detail::check_face_index_bounds(
                c_minus, c_plus, num_cells, lf_minus, lf_plus, faces_per_cell
            ) == MatrixFreeCheckStatus::ok) {
            sassert(c_minus < num_cells && c_plus < num_cells);
            if (faces_per_cell > 0) {
                sassert(lf_minus < faces_per_cell && lf_plus < faces_per_cell);
            }
        }
        if (keisan::matrix_free::detail::check_boundary_face_index_bounds(
                c_minus, num_cells, lf_minus, faces_per_cell
            ) == MatrixFreeCheckStatus::ok) {
            sassert(c_minus < num_cells);
            if (faces_per_cell > 0) {
                sassert(lf_minus < faces_per_cell);
            }
        }
        const std::size_t begin = nd_size_t();
        const std::size_t end = nd_size_t();
        const std::size_t ord_sz = nd_size_t();
        if (keisan::matrix_free::detail::check_color_range(begin, end, ord_sz) ==
            MatrixFreeCheckStatus::ok) {
            sassert(begin <= end && end <= ord_sz);
        }
    } else if (sel == 2) {
        // 3. Loop scratch capacity & overflow + batch count + batch view capacity.
        const std::size_t avail = nd_size_t();
        const std::size_t bufs = nd_bool() ? 2 : 4;
        const std::size_t dofs_per_cell = nd_size_t();
        const std::size_t lane = nd_bool() ? 4 : 8;
        const std::size_t threads = nd_bool() ? (nd_bool() ? 0 : 1) : (nd_bool() ? 4 : 8);
        std::size_t slot = 0;
        if (keisan::matrix_free::detail::check_loop_scratch_capacity(
                avail, bufs, dofs_per_cell, lane, threads, slot
            ) == MatrixFreeCheckStatus::ok) {
            const std::size_t eff_t = (threads == 0) ? 1 : threads;
            sassert(slot == bufs * (dofs_per_cell * lane));
            sassert(avail >= slot * eff_t);
        }
        std::size_t tot = 0;
        if (keisan::matrix_free::detail::compute_loop_scratch_elems_checked(
                bufs, dofs_per_cell, lane, threads, tot
            ) == MatrixFreeCheckStatus::ok) {
            const std::size_t eff_t = (threads == 0) ? 1 : threads;
            sassert(tot == (bufs * (dofs_per_cell * lane)) * eff_t);
        }
        const std::size_t dofs_per_face = nd_size_t();
        std::size_t max_tot = 0;
        if (keisan::matrix_free::detail::compute_max_loop_scratch_elems_checked(
                dofs_per_cell, dofs_per_face, lane, threads, max_tot
            ) == MatrixFreeCheckStatus::ok) {
            const std::size_t eff_t = (threads == 0) ? 1 : threads;
            const std::size_t c_need = (2 * (dofs_per_cell * lane)) * eff_t;
            const std::size_t f_need = (4 * (dofs_per_face * lane)) * eff_t;
            sassert(max_tot >= c_need && max_tot >= f_need);
            sassert(max_tot == ((c_need > f_need) ? c_need : f_need));
        }
        const std::size_t n_entities = nd_size_t();
        std::size_t n_batches = 0;
        if (keisan::matrix_free::detail::compute_batch_count_checked(
                n_entities, lane, n_batches
            ) == MatrixFreeCheckStatus::ok) {
            if (n_entities == 0) {
                sassert(n_batches == 0);
            } else {
                sassert(n_batches >= 1);
                sassert(n_batches <= n_entities);
            }
        }
        const std::size_t active_lanes = nd_size_t();
        if (keisan::matrix_free::detail::check_batch_view_capacity(
                dofs_per_cell, lane, active_lanes, avail
            ) == MatrixFreeCheckStatus::ok) {
            sassert(active_lanes <= lane);
            sassert(avail >= dofs_per_cell * lane);
        }
    } else if (sel == 3) {
        // 4. Bounded color partition monotonicity and offset bounds check.
        const std::size_t offsets[4] = {nd_size_t(), nd_size_t(), nd_size_t(), nd_size_t()};
        const std::size_t n_off = nd_bool() ? (nd_bool() ? 0 : 1) : (nd_bool() ? 2 : 4);
        const std::size_t ord_sz = nd_size_t();
        if (keisan::matrix_free::detail::check_color_partition_valid(
                offsets, n_off, ord_sz
            ) == MatrixFreeCheckStatus::ok) {
            for (std::size_t i = 0; i < n_off; ++i) {
                sassert(offsets[i] <= ord_sz);
                if (i > 0) {
                    sassert(offsets[i - 1] <= offsets[i]);
                }
            }
        }
    } else if (sel == 4) {
        // 5. Incidence overflow (cell + interior face) & checked cell-DoF offset arithmetic.
        // Full 64-bit symbolic num_cells, num_faces, cid, and conn_sz (incl. overflow paths)
        // with realistic DoF counts matching Case 2's lane/thread encoding.
        const std::size_t num_cells = nd_size_t();
        const std::size_t num_faces = nd_size_t();
        const std::size_t dofs_per_cell = nd_bool() ? 4 : 8;
        const std::size_t conn_sz = nd_size_t();
        std::size_t cell_inc = 0;
        if (keisan::matrix_free::detail::compute_cell_incidence_checked(
                num_cells, dofs_per_cell, cell_inc
            ) == MatrixFreeCheckStatus::ok) {
            sassert(cell_inc == num_cells * dofs_per_cell);
            sassert(cell_inc >= num_cells);
        }
        std::size_t iface_inc = 0;
        if (keisan::matrix_free::detail::compute_interior_face_incidence_checked(
                num_faces, dofs_per_cell, iface_inc
            ) == MatrixFreeCheckStatus::ok) {
            sassert(num_faces <= kMax / 2);
            sassert(iface_inc == (2 * num_faces) * dofs_per_cell);
        }
        const std::size_t cid = nd_size_t();
        const std::size_t local_dof = nd_size_t();
        std::size_t cell_dof_off = 0;
        if (keisan::matrix_free::detail::compute_cell_dof_offset_checked(
                cid, num_cells, local_dof, dofs_per_cell, conn_sz, cell_dof_off
            ) == MatrixFreeCheckStatus::ok) {
            sassert(cid < num_cells);
            sassert(local_dof < dofs_per_cell);
            sassert(cell_dof_off == cid * dofs_per_cell + local_dof);
            sassert(cell_dof_off < conn_sz);
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
