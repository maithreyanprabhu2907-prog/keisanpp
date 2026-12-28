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

    // Exact deterministic greedy coloring over arbitrary entity-to-DoF connectivity.
    // entity_dofs(entity_id, emit_dof_fn) invokes emit_dof_fn(global_dof) for every DoF
    // touched by entity_id.
    //
    // Guarantees: no two entities assigned to the same color share any global DoF.
    // Zero heap allocation: caller supplies scratch via WorkspaceArena or std::span.
    template<typename EntityDofsFn>
    inline std::size_t color_entities_exact(
        std::size_t num_entities,
        std::size_t num_dofs,
        EntityDofsFn&& entity_dofs,
        std::span<std::size_t> out_ordered_ids,
        std::span<std::size_t> out_color_offsets,
        WorkspaceArena& arena
    ) {
        if (num_entities == 0) {
            if (!out_color_offsets.empty()) {
                out_color_offsets[0] = 0;
            }
            return 0;
        }
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_coloring_output_bounds(
                num_entities, out_ordered_ids.size(), out_color_offsets.size()
            ) != detail::MatrixFreeCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: color_entities_exact output buffer too small");
            return 0;
        }
#endif
        auto scope = arena.scope();
        std::span<std::size_t> dof_offsets = arena.allocate<std::size_t>(num_dofs + 1);
        std::span<std::size_t> dof_cursor = arena.allocate<std::size_t>(num_dofs);
        std::span<std::size_t> entity_colors = arena.allocate<std::size_t>(num_entities);
        std::span<std::size_t> forbidden_epoch = arena.allocate<std::size_t>(num_entities);

        for (std::size_t d = 0; d <= num_dofs; ++d) {
            dof_offsets[d] = 0;
        }
        std::size_t total_incidence = 0;
        for (std::size_t e = 0; e < num_entities; ++e) {
            entity_dofs(e, [&](std::size_t dof) noexcept {
                if (dof < num_dofs) {
                    ++dof_offsets[dof + 1];
                    ++total_incidence;
                }
            });
        }
        for (std::size_t d = 0; d < num_dofs; ++d) {
            dof_offsets[d + 1] += dof_offsets[d];
            dof_cursor[d] = dof_offsets[d];
        }

        std::span<std::size_t> dof_entities = arena.allocate<std::size_t>(total_incidence);
        for (std::size_t e = 0; e < num_entities; ++e) {
            entity_dofs(e, [&](std::size_t dof) noexcept {
                if (dof < num_dofs) {
                    dof_entities[dof_cursor[dof]++] = e;
                }
            });
        }

        constexpr std::size_t UNCOLORED = static_cast<std::size_t>(-1);
        for (std::size_t e = 0; e < num_entities; ++e) {
            entity_colors[e] = UNCOLORED;
            forbidden_epoch[e] = UNCOLORED;
        }

        std::size_t num_colors = 0;
        for (std::size_t e = 0; e < num_entities; ++e) {
            entity_dofs(e, [&](std::size_t dof) noexcept {
                if (dof >= num_dofs) {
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
        return num_colors;
    }

    namespace detail {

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
            // Compute exact arena bytes required (with generous alignment slack).
            std::size_t arena_bytes = 0;
            if (compute_coloring_arena_bytes_checked(
                    num_entities, num_dofs, total_incidence, 1024, arena_bytes
                ) != MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: coloring arena size overflow");
#endif
                return part;
            }
            WorkspaceArena arena(arena_bytes);
            part.ordered_ids.resize(num_entities);
            part.color_offsets.resize(num_entities + 1);
            const std::size_t nc = color_entities_exact(
                num_entities, num_dofs, entity_dofs,
                std::span<std::size_t>(part.ordered_ids.data(), part.ordered_ids.size()),
                std::span<std::size_t>(part.color_offsets.data(), part.color_offsets.size()),
                arena
            );
            part.color_offsets.resize(nc + 1);
            return part;
        }

    } // namespace detail

    // Convenience owning builder for conflict-free mesh cell coloring.
    [[nodiscard]] inline ColorPartition build_cell_coloring(
        const MeshCellConnectivity& mesh,
        std::size_t num_dofs
    ) {
        std::size_t incidence = 0;
        if (detail::compute_cell_incidence_checked(
                mesh.num_cells, mesh.dofs_per_cell, incidence
            ) != detail::MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: cell coloring incidence overflow");
#endif
            return ColorPartition{};
        }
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
        std::size_t num_dofs
    ) {
        std::size_t incidence = 0;
        if (detail::compute_interior_face_incidence_checked(
                faces.size(), mesh.dofs_per_cell, incidence
            ) != detail::MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: interior face coloring incidence overflow");
#endif
            return ColorPartition{};
        }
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
        std::size_t num_dofs
    ) {
        std::size_t incidence = 0;
        if (detail::compute_cell_incidence_checked(
                bfaces.size(), mesh.dofs_per_cell, incidence
            ) != detail::MatrixFreeCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: boundary face coloring incidence overflow");
#endif
            return ColorPartition{};
        }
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
