#pragma once

// keisan/matrix_free/coloring.hpp
// Exact deterministic greedy graph coloring for conflict-free parallel mesh
// cell, interior-face, and boundary-face matrix-free execution.
// Uses CSR DoF->entity incidence so coloring is O(sum of degrees) and strictly
// conflict-free for any number of colors (zero atomics, zero data races).

#include "checks.hpp"
#include "../ksimd.hpp"
#include "../kmem.hpp"
#include "cell_batch.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace keisan::matrix_free {

    // Non-owning view over a completed color partition.
    // Color c contains entity IDs ordered_ids[color_offsets[c] .. color_offsets[c + 1]).
    struct ColorPartitionView {
        std::span<const std::size_t> color_offsets{};
        std::span<const std::size_t> ordered_ids{};

        [[nodiscard]] constexpr std::size_t num_colors() const noexcept {
            return color_offsets.size() > 0 ? (color_offsets.size() - 1) : 0;
        }

        [[nodiscard]] constexpr std::span<const std::size_t> color_entities(std::size_t c) const noexcept {
            return ordered_ids.subspan(color_offsets[c], color_offsets[c + 1] - color_offsets[c]);
        }
    };

    // Owning color partition backed by 64B-aligned vectors.
    struct ColorPartition {
        aligned_vector<std::size_t> color_offsets{};
        aligned_vector<std::size_t> ordered_ids{};

        [[nodiscard]] ColorPartitionView view() const noexcept {
            return ColorPartitionView{
                std::span<const std::size_t>(color_offsets.data(), color_offsets.size()),
                std::span<const std::size_t>(ordered_ids.data(), ordered_ids.size())
            };
        }

        [[nodiscard]] std::size_t num_colors() const noexcept {
            return color_offsets.size() > 0 ? (color_offsets.size() - 1) : 0;
        }
    };

    // Checked exact element count of std::size_t scratch needed by
    // try_color_entities_exact / color_entities_exact with caller std::span scratch:
    //   0 when num_entities == 0; otherwise
    //   (num_dofs + 1) + num_dofs + 2 * num_entities + total_incidence.
    [[nodiscard]] constexpr MatrixFreeStatus try_color_entities_exact_scratch_size(
        std::size_t num_entities,
        std::size_t num_dofs,
        std::size_t total_incidence,
        std::size_t& out_elems
    ) noexcept {
        if (num_entities == 0) {
            out_elems = 0;
            return MatrixFreeStatus::ok;
        }
        return detail::compute_coloring_scratch_elems_checked(
            num_entities, num_dofs, total_incidence, out_elems
        );
    }

    // Exact element count of std::size_t scratch needed by color_entities_exact.
    // Returns 0 when num_entities == 0 or on std::size_t overflow.
    [[nodiscard]] constexpr std::size_t color_entities_exact_scratch_size(
        std::size_t num_entities,
        std::size_t num_dofs,
        std::size_t total_incidence
    ) noexcept {
        std::size_t elems = 0;
        if (try_color_entities_exact_scratch_size(
                num_entities, num_dofs, total_incidence, elems
            ) != MatrixFreeStatus::ok) {
            return 0;
        }
        return elems;
    }

    // Byte count needed for a WorkspaceArena passed to color_entities_exact /
    // try_color_entities_exact (includes worst-case 64B alignment slack across
    // the 5 internal arena allocations). Returns 0 when num_entities == 0 or on overflow.
    [[nodiscard]] constexpr std::size_t color_entities_exact_arena_bytes(
        std::size_t num_entities,
        std::size_t num_dofs,
        std::size_t total_incidence,
        std::size_t alignment_slack = detail::kColoringArenaSlackBytes
    ) noexcept {
        if (num_entities == 0) {
            return 0;
        }
        std::size_t bytes = 0;
        if (detail::compute_coloring_arena_bytes_checked(
                num_entities, num_dofs, total_incidence, alignment_slack, bytes
            ) != MatrixFreeStatus::ok) {
            return 0;
        }
        return bytes;
    }

    namespace detail {

        template<typename EntityDofsFn>
        [[nodiscard]] inline MatrixFreeCheckStatus color_entities_exact_core(
            std::size_t num_entities,
            std::size_t num_dofs,
            EntityDofsFn&& entity_dofs,
            std::span<std::size_t> out_ordered_ids,
            std::span<std::size_t> out_color_offsets,
            std::span<std::size_t> dof_offsets,
            std::span<std::size_t> dof_cursor,
            std::span<std::size_t> entity_colors,
            std::span<std::size_t> forbidden_epoch,
            std::span<std::size_t> dof_entities,
            std::size_t total_incidence,
            std::size_t& out_num_colors
        ) noexcept {
            (void)total_incidence;
            for (std::size_t d = 0; d < num_dofs; ++d) {
                dof_offsets[d + 1] += dof_offsets[d];
                dof_cursor[d] = dof_offsets[d];
            }

            bool emit_ok = true;
            MatrixFreeCheckStatus emit_status = MatrixFreeCheckStatus::ok;
            for (std::size_t e = 0; e < num_entities; ++e) {
                entity_dofs(e, [&](std::size_t dof) noexcept {
                    if (!emit_ok) {
                        return;
                    }
                    if (check_dof_index_bounds(dof, num_dofs) != MatrixFreeCheckStatus::ok) {
                        emit_ok = false;
                        emit_status = MatrixFreeCheckStatus::out_of_range;
                        return;
                    }
                    if (dof_cursor[dof] >= dof_offsets[dof + 1] ||
                        dof_cursor[dof] >= dof_entities.size()) {
                        emit_ok = false;
                        emit_status = MatrixFreeCheckStatus::out_of_range;
                        return;
                    }
                    dof_entities[dof_cursor[dof]++] = e;
                });
                if (!emit_ok) {
                    return emit_status;
                }
            }

            constexpr std::size_t UNCOLORED = static_cast<std::size_t>(-1);
            for (std::size_t e = 0; e < num_entities; ++e) {
                entity_colors[e] = UNCOLORED;
                forbidden_epoch[e] = UNCOLORED;
            }

            std::size_t num_colors = 0;
            for (std::size_t e = 0; e < num_entities; ++e) {
                entity_dofs(e, [&](std::size_t dof) noexcept {
                    if (!emit_ok) {
                        return;
                    }
                    if (check_dof_index_bounds(dof, num_dofs) != MatrixFreeCheckStatus::ok) {
                        emit_ok = false;
                        emit_status = MatrixFreeCheckStatus::out_of_range;
                        return;
                    }
                    const std::size_t begin = dof_offsets[dof];
                    const std::size_t end = dof_offsets[dof + 1];
                    for (std::size_t idx = begin; idx < end; ++idx) {
                        const std::size_t other = dof_entities[idx];
                        const std::size_t oc = entity_colors[other];
                        if (oc != UNCOLORED) {
                            forbidden_epoch[oc] = e;
                        }
                    }
                });
                if (!emit_ok) {
                    return emit_status;
                }

                std::size_t chosen = num_colors;
                for (std::size_t c = 0; c < num_colors; ++c) {
                    if (forbidden_epoch[c] != e) {
                        chosen = c;
                        break;
                    }
                }
                if (chosen == num_colors) {
                    ++num_colors;
                }
                entity_colors[e] = chosen;
            }

            // Bucket entities by color into out_ordered_ids / out_color_offsets.
            for (std::size_t c = 0; c <= num_colors; ++c) {
                out_color_offsets[c] = 0;
            }
            for (std::size_t e = 0; e < num_entities; ++e) {
                ++out_color_offsets[entity_colors[e] + 1];
            }
            for (std::size_t c = 0; c < num_colors; ++c) {
                out_color_offsets[c + 1] += out_color_offsets[c];
                forbidden_epoch[c] = out_color_offsets[c];
            }
            for (std::size_t e = 0; e < num_entities; ++e) {
                const std::size_t c = entity_colors[e];
                out_ordered_ids[forbidden_epoch[c]++] = e;
            }
            out_num_colors = num_colors;
            return MatrixFreeCheckStatus::ok;
        }

        template<typename EntityDofsFn>
        [[nodiscard]] inline MatrixFreeCheckStatus scan_coloring_incidence(
            std::size_t num_entities,
            std::size_t num_dofs,
            EntityDofsFn&& entity_dofs,
            std::span<std::size_t> dof_offsets,
            std::size_t& out_total_incidence
        ) noexcept {
            out_total_incidence = 0;
            for (std::size_t d = 0; d <= num_dofs; ++d) {
                dof_offsets[d] = 0;
            }
            std::size_t total = 0;
            MatrixFreeCheckStatus st = MatrixFreeCheckStatus::ok;
            for (std::size_t e = 0; e < num_entities; ++e) {
                entity_dofs(e, [&](std::size_t dof) noexcept {
                    if (st != MatrixFreeCheckStatus::ok) {
                        return;
                    }
                    if (check_dof_index_bounds(dof, num_dofs) != MatrixFreeCheckStatus::ok) {
                        st = MatrixFreeCheckStatus::out_of_range;
                        return;
                    }
                    std::size_t next_total = 0;
                    if (!mf_checked_add(total, 1, next_total)) {
                        st = MatrixFreeCheckStatus::overflow;
                        return;
                    }
                    total = next_total;
                    ++dof_offsets[dof + 1];
                });
                if (st != MatrixFreeCheckStatus::ok) {
                    return st;
                }
            }
            out_total_incidence = total;
            return MatrixFreeCheckStatus::ok;
        }

        [[nodiscard]] inline MatrixFreeCheckStatus validate_coloring_outputs_and_base(
            std::size_t num_entities,
            std::size_t num_dofs,
            std::span<std::size_t> out_ordered_ids,
            std::span<std::size_t> out_color_offsets,
            std::size_t& out_base_elems
        ) noexcept {
            out_base_elems = 0;
            const auto out_st = check_coloring_output_bounds(
                num_entities, out_ordered_ids.size(), out_color_offsets.size()
            );
            if (out_st != MatrixFreeCheckStatus::ok) {
                return out_st;
            }
            if (out_ordered_ids.data() == nullptr || out_color_offsets.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            return compute_coloring_scratch_elems_checked(
                num_entities, num_dofs, 0, out_base_elems
            );
        }

        [[nodiscard]] inline MatrixFreeCheckStatus check_arena_plan_status(
            keisan::detail::ArenaAllocStatus s
        ) noexcept {
            switch (s) {
                case keisan::detail::ArenaAllocStatus::ok:
                    return MatrixFreeCheckStatus::ok;
                case keisan::detail::ArenaAllocStatus::overflow:
                    return MatrixFreeCheckStatus::overflow;
                case keisan::detail::ArenaAllocStatus::capacity_exceeded:
                    return MatrixFreeCheckStatus::size_too_small;
            }
            return MatrixFreeCheckStatus::size_too_small;
        }

    } // namespace detail

    // Non-throwing, zero-malloc exact deterministic greedy coloring over caller scratch span.
    // scratch must hold at least color_entities_exact_scratch_size(num_entities, num_dofs, total_incidence)
    // std::size_t elements. On error, returns a non-ok MatrixFreeStatus without throwing or aborting.
    template<typename EntityDofsFn>
    [[nodiscard]] inline MatrixFreeStatus try_color_entities_exact(
        std::size_t num_entities,
        std::size_t num_dofs,
        EntityDofsFn&& entity_dofs,
        std::span<std::size_t> out_ordered_ids,
        std::span<std::size_t> out_color_offsets,
        std::span<std::size_t> scratch,
        std::size_t& out_num_colors
    ) noexcept {
        out_num_colors = 0;
        if (num_entities == 0) {
            if (!out_color_offsets.empty()) {
                out_color_offsets[0] = 0;
            }
            return MatrixFreeStatus::ok;
        }
        std::size_t base_elems = 0;
        auto st = detail::validate_coloring_outputs_and_base(
            num_entities, num_dofs, out_ordered_ids, out_color_offsets, base_elems
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (scratch.size() < base_elems) {
            return MatrixFreeStatus::size_too_small;
        }
        if (scratch.data() == nullptr) {
            return MatrixFreeStatus::null_pointer;
        }

        const std::size_t n_offsets = num_dofs + 1;
        std::size_t off = 0;
        std::span<std::size_t> dof_offsets = scratch.subspan(off, n_offsets);
        off += n_offsets;
        std::span<std::size_t> dof_cursor = scratch.subspan(off, num_dofs);
        off += num_dofs;
        std::span<std::size_t> entity_colors = scratch.subspan(off, num_entities);
        off += num_entities;
        std::span<std::size_t> forbidden_epoch = scratch.subspan(off, num_entities);
        off += num_entities;

        std::size_t total_incidence = 0;
        st = detail::scan_coloring_incidence(
            num_entities, num_dofs, entity_dofs, dof_offsets, total_incidence
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }

        std::size_t total_needed = 0;
        st = detail::compute_coloring_scratch_elems_checked(
            num_entities, num_dofs, total_incidence, total_needed
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (scratch.size() < total_needed) {
            return MatrixFreeStatus::size_too_small;
        }
        std::span<std::size_t> dof_entities = scratch.subspan(off, total_incidence);

        return detail::color_entities_exact_core(
            num_entities, num_dofs, entity_dofs,
            out_ordered_ids, out_color_offsets,
            dof_offsets, dof_cursor, entity_colors, forbidden_epoch, dof_entities,
            total_incidence, out_num_colors
        );
    }

    // Non-throwing, zero-malloc exact deterministic greedy coloring backed by WorkspaceArena.
    // Pre-validates every arena allocation via plan_arena_allocate so insufficient capacity
    // or size overflow returns an explicit status without throwing, aborting, or allocating.
    template<typename EntityDofsFn>
    [[nodiscard]] inline MatrixFreeStatus try_color_entities_exact(
        std::size_t num_entities,
        std::size_t num_dofs,
        EntityDofsFn&& entity_dofs,
        std::span<std::size_t> out_ordered_ids,
        std::span<std::size_t> out_color_offsets,
        WorkspaceArena& arena,
        std::size_t& out_num_colors
    ) noexcept {
        out_num_colors = 0;
        if (num_entities == 0) {
            if (!out_color_offsets.empty()) {
                out_color_offsets[0] = 0;
            }
            return MatrixFreeStatus::ok;
        }
        std::size_t base_elems = 0;
        auto st = detail::validate_coloring_outputs_and_base(
            num_entities, num_dofs, out_ordered_ids, out_color_offsets, base_elems
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        (void)base_elems;

        const std::size_t n_offsets = num_dofs + 1;
        const std::size_t cap = arena.capacity();
        std::size_t off = arena.allocated_bytes();
        const auto p1 = keisan::detail::plan_arena_allocate(off, cap, n_offsets, sizeof(std::size_t), 64);
        if (p1.status != keisan::detail::ArenaAllocStatus::ok) {
            return detail::check_arena_plan_status(p1.status);
        }
        const auto p2 = keisan::detail::plan_arena_allocate(p1.next_offset, cap, num_dofs, sizeof(std::size_t), 64);
        if (p2.status != keisan::detail::ArenaAllocStatus::ok) {
            return detail::check_arena_plan_status(p2.status);
        }
        const auto p3 = keisan::detail::plan_arena_allocate(p2.next_offset, cap, num_entities, sizeof(std::size_t), 64);
        if (p3.status != keisan::detail::ArenaAllocStatus::ok) {
            return detail::check_arena_plan_status(p3.status);
        }
        const auto p4 = keisan::detail::plan_arena_allocate(p3.next_offset, cap, num_entities, sizeof(std::size_t), 64);
        if (p4.status != keisan::detail::ArenaAllocStatus::ok) {
            return detail::check_arena_plan_status(p4.status);
        }

        auto scope = arena.scope();
        std::span<std::size_t> dof_offsets = arena.allocate<std::size_t>(n_offsets);
        std::span<std::size_t> dof_cursor = arena.allocate<std::size_t>(num_dofs);
        std::span<std::size_t> entity_colors = arena.allocate<std::size_t>(num_entities);
        std::span<std::size_t> forbidden_epoch = arena.allocate<std::size_t>(num_entities);

        std::size_t total_incidence = 0;
        st = detail::scan_coloring_incidence(
            num_entities, num_dofs, entity_dofs, dof_offsets, total_incidence
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }

        std::size_t total_needed = 0;
        st = detail::compute_coloring_scratch_elems_checked(
            num_entities, num_dofs, total_incidence, total_needed
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }

        const auto p5 = keisan::detail::plan_arena_allocate(
            arena.allocated_bytes(), cap, total_incidence, sizeof(std::size_t), 64
        );
        if (p5.status != keisan::detail::ArenaAllocStatus::ok) {
            return detail::check_arena_plan_status(p5.status);
        }
        std::span<std::size_t> dof_entities = arena.allocate<std::size_t>(total_incidence);

        return detail::color_entities_exact_core(
            num_entities, num_dofs, entity_dofs,
            out_ordered_ids, out_color_offsets,
            dof_offsets, dof_cursor, entity_colors, forbidden_epoch, dof_entities,
            total_incidence, out_num_colors
        );
    }

    // Exact deterministic greedy coloring over arbitrary entity-to-DoF connectivity
    // using caller-supplied std::span<std::size_t> scratch (zero heap allocation).
    template<typename EntityDofsFn>
    inline std::size_t color_entities_exact(
        std::size_t num_entities,
        std::size_t num_dofs,
        EntityDofsFn&& entity_dofs,
        std::span<std::size_t> out_ordered_ids,
        std::span<std::size_t> out_color_offsets,
        std::span<std::size_t> scratch
    ) {
        std::size_t num_colors = 0;
        const MatrixFreeStatus st = try_color_entities_exact(
            num_entities, num_dofs, entity_dofs,
            out_ordered_ids, out_color_offsets, scratch, num_colors
        );
#if !defined(KEISAN_NO_CHECKS)
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: color_entities_exact invalid input or insufficient scratch");
            return 0;
        }
#else
        (void)st;
#endif
        return num_colors;
    }

    // Exact deterministic greedy coloring over arbitrary entity-to-DoF connectivity
    // backed by WorkspaceArena (zero heap allocation).
    template<typename EntityDofsFn>
    inline std::size_t color_entities_exact(
        std::size_t num_entities,
        std::size_t num_dofs,
        EntityDofsFn&& entity_dofs,
        std::span<std::size_t> out_ordered_ids,
        std::span<std::size_t> out_color_offsets,
        WorkspaceArena& arena
    ) {
        std::size_t num_colors = 0;
        const MatrixFreeStatus st = try_color_entities_exact(
            num_entities, num_dofs, entity_dofs,
            out_ordered_ids, out_color_offsets, arena, num_colors
        );
#if !defined(KEISAN_NO_CHECKS)
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: color_entities_exact invalid input or insufficient arena");
            return 0;
        }
#else
        (void)st;
#endif
        return num_colors;
    }

    namespace detail {

        [[nodiscard]] inline MatrixFreeCheckStatus validate_mesh_cell_dofs(
            const MeshCellConnectivity& mesh,
            std::size_t num_dofs
        ) noexcept {
            const auto conn_st = check_cell_connectivity_bounds(
                mesh.num_cells, mesh.dofs_per_cell, mesh.cell_dofs.size()
            );
            if (conn_st != MatrixFreeCheckStatus::ok) {
                return conn_st;
            }
            if (mesh.num_cells == 0 || mesh.dofs_per_cell == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (mesh.cell_dofs.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            const std::size_t total = mesh.num_cells * mesh.dofs_per_cell;
            for (std::size_t i = 0; i < total; ++i) {
                const auto dof_st = check_dof_index_bounds(mesh.cell_dofs[i], num_dofs);
                if (dof_st != MatrixFreeCheckStatus::ok) {
                    return dof_st;
                }
            }
            return MatrixFreeCheckStatus::ok;
        }

        [[nodiscard]] inline MatrixFreeCheckStatus validate_interior_faces_for_coloring(
            const MeshCellConnectivity& mesh,
            std::span<const InteriorFaceInfo> faces,
            std::size_t num_dofs,
            std::size_t faces_per_cell = 0
        ) noexcept {
            std::size_t incidence = 0;
            const auto inc_st = compute_interior_face_incidence_checked(
                faces.size(), mesh.dofs_per_cell, incidence
            );
            if (inc_st != MatrixFreeCheckStatus::ok) {
                return inc_st;
            }
            const auto conn_st = check_cell_connectivity_bounds(
                mesh.num_cells, mesh.dofs_per_cell, mesh.cell_dofs.size()
            );
            if (conn_st != MatrixFreeCheckStatus::ok) {
                return conn_st;
            }
            if (faces.empty()) {
                return MatrixFreeCheckStatus::ok;
            }
            if (faces.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            if (mesh.dofs_per_cell > 0 && mesh.cell_dofs.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            for (std::size_t fid = 0; fid < faces.size(); ++fid) {
                const InteriorFaceInfo& f = faces[fid];
                const auto face_st = check_face_index_bounds(
                    f.cell_minus, f.cell_plus, mesh.num_cells,
                    f.local_face_minus, f.local_face_plus, faces_per_cell
                );
                if (face_st != MatrixFreeCheckStatus::ok) {
                    return face_st;
                }
                for (std::size_t ld = 0; ld < mesh.dofs_per_cell; ++ld) {
                    if (check_dof_index_bounds(mesh.cell_dofs[f.cell_minus * mesh.dofs_per_cell + ld], num_dofs) !=
                            MatrixFreeCheckStatus::ok ||
                        check_dof_index_bounds(mesh.cell_dofs[f.cell_plus * mesh.dofs_per_cell + ld], num_dofs) !=
                            MatrixFreeCheckStatus::ok) {
                        return MatrixFreeCheckStatus::out_of_range;
                    }
                }
            }
            return MatrixFreeCheckStatus::ok;
        }

        [[nodiscard]] inline MatrixFreeCheckStatus validate_boundary_faces_for_coloring(
            const MeshCellConnectivity& mesh,
            std::span<const BoundaryFaceInfo> bfaces,
            std::size_t num_dofs,
            std::size_t faces_per_cell = 0
        ) noexcept {
            std::size_t incidence = 0;
            const auto inc_st = compute_cell_incidence_checked(
                bfaces.size(), mesh.dofs_per_cell, incidence
            );
            if (inc_st != MatrixFreeCheckStatus::ok) {
                return inc_st;
            }
            const auto conn_st = check_cell_connectivity_bounds(
                mesh.num_cells, mesh.dofs_per_cell, mesh.cell_dofs.size()
            );
            if (conn_st != MatrixFreeCheckStatus::ok) {
                return conn_st;
            }
            if (bfaces.empty()) {
                return MatrixFreeCheckStatus::ok;
            }
            if (bfaces.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            if (mesh.dofs_per_cell > 0 && mesh.cell_dofs.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            for (std::size_t fid = 0; fid < bfaces.size(); ++fid) {
                const BoundaryFaceInfo& f = bfaces[fid];
                const auto face_st = check_boundary_face_index_bounds(
                    f.cell_minus, mesh.num_cells, f.local_face_minus, faces_per_cell
                );
                if (face_st != MatrixFreeCheckStatus::ok) {
                    return face_st;
                }
                for (std::size_t ld = 0; ld < mesh.dofs_per_cell; ++ld) {
                    if (check_dof_index_bounds(mesh.cell_dofs[f.cell_minus * mesh.dofs_per_cell + ld], num_dofs) !=
                        MatrixFreeCheckStatus::ok) {
                        return MatrixFreeCheckStatus::out_of_range;
                    }
                }
            }
            return MatrixFreeCheckStatus::ok;
        }

        template<typename EntityDofsFn>
        [[nodiscard]] inline ColorPartition build_coloring_owning(
            std::size_t num_entities,
            std::size_t num_dofs,
            std::size_t total_incidence,
            EntityDofsFn&& entity_dofs
        ) {
            ColorPartition part;
            if (num_entities == 0) {
                part.color_offsets.push_back(0);
                return part;
            }
            std::size_t arena_bytes = 0;
            const auto bytes_st = compute_coloring_arena_bytes_checked(
                num_entities, num_dofs, total_incidence, kColoringArenaSlackBytes, arena_bytes
            );
            if (bytes_st != MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                throw_matrix_free_status(bytes_st, "keisan: coloring arena size overflow");
#endif
                return part;
            }
            WorkspaceArena arena(arena_bytes);
            part.ordered_ids.resize(num_entities);
            part.color_offsets.resize(num_entities + 1);
            std::size_t nc = 0;
            const auto st = try_color_entities_exact(
                num_entities, num_dofs, entity_dofs,
                std::span<std::size_t>(part.ordered_ids.data(), part.ordered_ids.size()),
                std::span<std::size_t>(part.color_offsets.data(), part.color_offsets.size()),
                arena, nc
            );
            if (st != MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                throw_matrix_free_status(st, "keisan: coloring failed");
#endif
                part.ordered_ids.clear();
                part.color_offsets.clear();
                return part;
            }
            part.color_offsets.resize(nc + 1);
            return part;
        }

    } // namespace detail

    // Non-throwing, zero-malloc cell coloring builder over caller scratch span.
    [[nodiscard]] inline MatrixFreeStatus try_build_cell_coloring(
        const MeshCellConnectivity& mesh,
        std::size_t num_dofs,
        std::span<std::size_t> out_ordered_ids,
        std::span<std::size_t> out_color_offsets,
        std::span<std::size_t> scratch,
        std::size_t& out_num_colors
    ) noexcept {
        out_num_colors = 0;
        std::size_t incidence = 0;
        auto st = detail::compute_cell_incidence_checked(
            mesh.num_cells, mesh.dofs_per_cell, incidence
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        (void)incidence;
        st = detail::validate_mesh_cell_dofs(mesh, num_dofs);
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        return try_color_entities_exact(
            mesh.num_cells, num_dofs,
            [&](std::size_t cell, auto&& emit) noexcept {
                for (std::size_t dof : mesh.dofs_of(cell)) {
                    emit(dof);
                }
            },
            out_ordered_ids, out_color_offsets, scratch, out_num_colors
        );
    }

    // Non-throwing, zero-malloc interior-face coloring builder over caller scratch span.
    [[nodiscard]] inline MatrixFreeStatus try_build_interior_face_coloring(
        const MeshCellConnectivity& mesh,
        std::span<const InteriorFaceInfo> faces,
        std::size_t num_dofs,
        std::span<std::size_t> out_ordered_ids,
        std::span<std::size_t> out_color_offsets,
        std::span<std::size_t> scratch,
        std::size_t& out_num_colors,
        std::size_t faces_per_cell = 0
    ) noexcept {
        out_num_colors = 0;
        const auto st = detail::validate_interior_faces_for_coloring(
            mesh, faces, num_dofs, faces_per_cell
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        return try_color_entities_exact(
            faces.size(), num_dofs,
            [&](std::size_t fid, auto&& emit) noexcept {
                const InteriorFaceInfo& f = faces[fid];
                for (std::size_t dof : mesh.dofs_of(f.cell_minus)) {
                    emit(dof);
                }
                for (std::size_t dof : mesh.dofs_of(f.cell_plus)) {
                    emit(dof);
                }
            },
            out_ordered_ids, out_color_offsets, scratch, out_num_colors
        );
    }

    // Non-throwing, zero-malloc boundary-face coloring builder over caller scratch span.
    [[nodiscard]] inline MatrixFreeStatus try_build_boundary_face_coloring(
        const MeshCellConnectivity& mesh,
        std::span<const BoundaryFaceInfo> bfaces,
        std::size_t num_dofs,
        std::span<std::size_t> out_ordered_ids,
        std::span<std::size_t> out_color_offsets,
        std::span<std::size_t> scratch,
        std::size_t& out_num_colors,
        std::size_t faces_per_cell = 0
    ) noexcept {
        out_num_colors = 0;
        const auto st = detail::validate_boundary_faces_for_coloring(
            mesh, bfaces, num_dofs, faces_per_cell
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        return try_color_entities_exact(
            bfaces.size(), num_dofs,
            [&](std::size_t fid, auto&& emit) noexcept {
                const BoundaryFaceInfo& f = bfaces[fid];
                for (std::size_t dof : mesh.dofs_of(f.cell_minus)) {
                    emit(dof);
                }
            },
            out_ordered_ids, out_color_offsets, scratch, out_num_colors
        );
    }

    // Convenience owning builder for conflict-free mesh cell coloring.
    [[nodiscard]] inline ColorPartition build_cell_coloring(
        const MeshCellConnectivity& mesh,
        std::size_t num_dofs
    ) {
        std::size_t incidence = 0;
        const auto inc_st = detail::compute_cell_incidence_checked(
            mesh.num_cells, mesh.dofs_per_cell, incidence
        );
        if (inc_st != detail::MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_matrix_free_status(inc_st, "keisan: cell coloring incidence overflow");
#endif
            return ColorPartition{};
        }
#if !defined(KEISAN_NO_CHECKS)
        const auto val_st = detail::validate_mesh_cell_dofs(mesh, num_dofs);
        if (val_st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(val_st, "keisan: cell coloring invalid mesh connectivity or DoF index");
            return ColorPartition{};
        }
#endif
        return detail::build_coloring_owning(
            mesh.num_cells, num_dofs, incidence,
            [&](std::size_t cell, auto&& emit) noexcept {
                for (std::size_t dof : mesh.dofs_of(cell)) {
                    emit(dof);
                }
            }
        );
    }

    // Convenience owning builder for conflict-free interior-face coloring.
    // Two interior faces conflict if their {cell_minus, cell_plus} DoF sets overlap.
    [[nodiscard]] inline ColorPartition build_interior_face_coloring(
        const MeshCellConnectivity& mesh,
        std::span<const InteriorFaceInfo> faces,
        std::size_t num_dofs,
        std::size_t faces_per_cell = 0
    ) {
        std::size_t incidence = 0;
        const auto inc_st = detail::compute_interior_face_incidence_checked(
            faces.size(), mesh.dofs_per_cell, incidence
        );
        if (inc_st != detail::MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_matrix_free_status(inc_st, "keisan: interior face coloring incidence overflow");
#endif
            return ColorPartition{};
        }
#if !defined(KEISAN_NO_CHECKS)
        const auto val_st = detail::validate_interior_faces_for_coloring(
            mesh, faces, num_dofs, faces_per_cell
        );
        if (val_st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(val_st, "keisan: interior face coloring invalid face or DoF index");
            return ColorPartition{};
        }
#else
        (void)faces_per_cell;
#endif
        return detail::build_coloring_owning(
            faces.size(), num_dofs, incidence,
            [&](std::size_t fid, auto&& emit) noexcept {
                const InteriorFaceInfo& f = faces[fid];
                for (std::size_t dof : mesh.dofs_of(f.cell_minus)) {
                    emit(dof);
                }
                for (std::size_t dof : mesh.dofs_of(f.cell_plus)) {
                    emit(dof);
                }
            }
        );
    }

    // Convenience owning builder for conflict-free boundary-face coloring.
    [[nodiscard]] inline ColorPartition build_boundary_face_coloring(
        const MeshCellConnectivity& mesh,
        std::span<const BoundaryFaceInfo> bfaces,
        std::size_t num_dofs,
        std::size_t faces_per_cell = 0
    ) {
        std::size_t incidence = 0;
        const auto inc_st = detail::compute_cell_incidence_checked(
            bfaces.size(), mesh.dofs_per_cell, incidence
        );
        if (inc_st != detail::MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_matrix_free_status(inc_st, "keisan: boundary face coloring incidence overflow");
#endif
            return ColorPartition{};
        }
#if !defined(KEISAN_NO_CHECKS)
        const auto val_st = detail::validate_boundary_faces_for_coloring(
            mesh, bfaces, num_dofs, faces_per_cell
        );
        if (val_st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(val_st, "keisan: boundary face coloring invalid face or DoF index");
            return ColorPartition{};
        }
#else
        (void)faces_per_cell;
#endif
        return detail::build_coloring_owning(
            bfaces.size(), num_dofs, incidence,
            [&](std::size_t fid, auto&& emit) noexcept {
                const BoundaryFaceInfo& f = bfaces[fid];
                for (std::size_t dof : mesh.dofs_of(f.cell_minus)) {
                    emit(dof);
                }
            }
        );
    }

} // namespace keisan::matrix_free
