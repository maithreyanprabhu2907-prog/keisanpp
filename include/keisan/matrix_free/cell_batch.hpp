#pragma once

// keisan/matrix_free/cell_batch.hpp
// Mesh/element-aware SoA cell-batching and interior/boundary face layouts
// for SIMD-across-elements matrix-free DG / FEM execution.

#include "../ksimd.hpp"
#include "../kmem.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace keisan::matrix_free {

    // Non-owning mesh cell-to-DoF connectivity table.
    // Cell c owns global DoF indices cell_dofs[c * dofs_per_cell .. (c + 1) * dofs_per_cell).
    struct MeshCellConnectivity {
        std::size_t num_cells = 0;
        std::size_t dofs_per_cell = 0;
        std::span<const std::size_t> cell_dofs{};

        [[nodiscard]] constexpr std::span<const std::size_t> dofs_of(std::size_t cell) const noexcept {
            return cell_dofs.subspan(cell * dofs_per_cell, dofs_per_cell);
        }
    };

    // Interior face linking cell_minus and cell_plus.
    // local_face_minus / local_face_plus identify which local face maps to this shared interface.
    struct InteriorFaceInfo {
        std::size_t cell_minus = 0;
        std::size_t cell_plus = 0;
        std::uint32_t local_face_minus = 0;
        std::uint32_t local_face_plus = 0;
        std::uint32_t orientation = 0;
    };

    // Boundary face attached to cell_minus with caller-defined boundary_id.
    struct BoundaryFaceInfo {
        std::size_t cell_minus = 0;
        std::uint32_t local_face_minus = 0;
        std::uint32_t boundary_id = 0;
    };

    // SoA cell-batched view of shape (dofs_per_entity, LaneWidth).
    // Adjacent lanes hold the SAME local DoF across LaneWidth distinct cells/faces,
    // so every SIMD load/store across cells is contiguous and full-width.
    template<typename T, std::size_t LaneWidth>
    struct EntityBatchView {
        T* data = nullptr;
        std::size_t dofs_per_entity = 0;
        std::size_t active_lanes = 0;

        [[nodiscard]] constexpr T& operator()(std::size_t local_dof, std::size_t lane) noexcept {
            return data[local_dof * LaneWidth + lane];
        }

        [[nodiscard]] constexpr const T& operator()(std::size_t local_dof, std::size_t lane) const noexcept {
            return data[local_dof * LaneWidth + lane];
        }

        [[nodiscard]] constexpr T* dof_ptr(std::size_t local_dof) noexcept {
            return data + local_dof * LaneWidth;
        }

        [[nodiscard]] constexpr const T* dof_ptr(std::size_t local_dof) const noexcept {
            return data + local_dof * LaneWidth;
        }

        [[nodiscard]] KEISAN_FORCE_INLINE simd::SimdVec<T> load_vec(std::size_t local_dof) const noexcept
            requires (simd::is_supported_v<T> && LaneWidth == simd::SimdVec<T>::width)
        {
            return simd::SimdVec<T>::loadu(data + local_dof * LaneWidth);
        }

        KEISAN_FORCE_INLINE void store_vec(std::size_t local_dof, const simd::SimdVec<T>& v) noexcept
            requires (simd::is_supported_v<T> && LaneWidth == simd::SimdVec<T>::width)
        {
            v.storeu(data + local_dof * LaneWidth);
        }
    };

    template<typename T>
    [[nodiscard]] constexpr std::size_t default_lane_width() noexcept {
        if constexpr (simd::is_supported_v<T>) {
            return simd::SimdVec<T>::width;
        } else {
            return 1;
        }
    }

    // Gather LaneWidth (up to active_lanes) cells into an SoA batch buffer.
    // Inactive tail lanes [active_lanes, LaneWidth) are zero-filled so SIMD kernels stay finite.
    template<typename T, std::size_t LaneWidth>
    inline void gather_cell_batch(
        const MeshCellConnectivity& mesh,
        std::span<const std::size_t> batch_cell_ids,
        std::span<const T> global_src,
        EntityBatchView<T, LaneWidth> dst_batch
    ) noexcept {
        const std::size_t active = batch_cell_ids.size();
        const std::size_t n_dofs = mesh.dofs_per_cell;
        for (std::size_t ld = 0; ld < n_dofs; ++ld) {
            T* row = dst_batch.dof_ptr(ld);
            std::size_t l = 0;
            for (; l < active; ++l) {
                const std::size_t gdof = mesh.cell_dofs[batch_cell_ids[l] * n_dofs + ld];
                row[l] = global_src[gdof];
            }
            for (; l < LaneWidth; ++l) {
                row[l] = T{0};
            }
        }
    }

    // Scatter-add active lanes from an SoA cell batch back to global_dst.
    // Inactive tail lanes [active_lanes, LaneWidth) are strictly ignored.
    template<typename T, std::size_t LaneWidth>
    inline void scatter_add_cell_batch(
        const MeshCellConnectivity& mesh,
        std::span<const std::size_t> batch_cell_ids,
        EntityBatchView<const T, LaneWidth> src_batch,
        std::span<T> global_dst
    ) noexcept {
        const std::size_t active = batch_cell_ids.size();
        const std::size_t n_dofs = mesh.dofs_per_cell;
        for (std::size_t ld = 0; ld < n_dofs; ++ld) {
            const T* row = src_batch.dof_ptr(ld);
            for (std::size_t l = 0; l < active; ++l) {
                const std::size_t gdof = mesh.cell_dofs[batch_cell_ids[l] * n_dofs + ld];
                global_dst[gdof] += row[l];
            }
        }
    }

    // Gather a single local face trace across a batch of cells into SoA face storage.
    // face_to_cell_dof(local_face, face_dof, orientation) -> cell local DoF index.
    template<typename T, std::size_t LaneWidth, typename FaceMapFn>
    inline void gather_face_side_batch(
        const MeshCellConnectivity& mesh,
        std::span<const std::size_t> cell_ids,
        std::span<const std::uint32_t> local_faces,
        std::span<const std::uint32_t> orientations,
        std::size_t dofs_per_face,
        FaceMapFn&& face_to_cell_dof,
        std::span<const T> global_src,
        EntityBatchView<T, LaneWidth> dst_batch
    ) noexcept {
        const std::size_t active = cell_ids.size();
        const std::size_t n_dofs = mesh.dofs_per_cell;
        for (std::size_t fd = 0; fd < dofs_per_face; ++fd) {
            T* row = dst_batch.dof_ptr(fd);
            std::size_t l = 0;
            for (; l < active; ++l) {
                const std::size_t ld = face_to_cell_dof(local_faces[l], fd, orientations[l]);
                const std::size_t gdof = mesh.cell_dofs[cell_ids[l] * n_dofs + ld];
                row[l] = global_src[gdof];
            }
            for (; l < LaneWidth; ++l) {
                row[l] = T{0};
            }
        }
    }

    // Scatter-add a single local face trace across active lanes back to global_dst.
    template<typename T, std::size_t LaneWidth, typename FaceMapFn>
    inline void scatter_add_face_side_batch(
        const MeshCellConnectivity& mesh,
        std::span<const std::size_t> cell_ids,
        std::span<const std::uint32_t> local_faces,
        std::span<const std::uint32_t> orientations,
        std::size_t dofs_per_face,
        FaceMapFn&& face_to_cell_dof,
        EntityBatchView<const T, LaneWidth> src_batch,
        std::span<T> global_dst
    ) noexcept {
        const std::size_t active = cell_ids.size();
        const std::size_t n_dofs = mesh.dofs_per_cell;
        for (std::size_t fd = 0; fd < dofs_per_face; ++fd) {
            const T* row = src_batch.dof_ptr(fd);
            for (std::size_t l = 0; l < active; ++l) {
                const std::size_t ld = face_to_cell_dof(local_faces[l], fd, orientations[l]);
                const std::size_t gdof = mesh.cell_dofs[cell_ids[l] * n_dofs + ld];
                global_dst[gdof] += row[l];
            }
        }
    }

} // namespace keisan::matrix_free
