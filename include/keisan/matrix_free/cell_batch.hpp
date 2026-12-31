#pragma once

// keisan/matrix_free/cell_batch.hpp
// Mesh/element-aware SoA cell-batching and interior/boundary face layouts
// for SIMD-across-elements matrix-free DG / FEM execution.

#include "checks.hpp"
#include "../ksimd.hpp"
#include "../kmem.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace keisan::matrix_free {

    using MatrixFreeStatus = detail::MatrixFreeCheckStatus;

    namespace detail {

        inline void throw_matrix_free_status(MatrixFreeCheckStatus st, const char* msg) {
            switch (st) {
                case MatrixFreeCheckStatus::ok:
                    return;
                case MatrixFreeCheckStatus::overflow:
                    KEISAN_THROW_OR_ABORT(std::length_error, msg);
                    return;
                case MatrixFreeCheckStatus::out_of_range:
                    KEISAN_THROW_OR_ABORT(std::out_of_range, msg);
                    return;
                case MatrixFreeCheckStatus::size_too_small:
                case MatrixFreeCheckStatus::null_pointer:
                case MatrixFreeCheckStatus::invalid_dimension:
                case MatrixFreeCheckStatus::not_centrosymmetric:
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, msg);
                    return;
            }
        }

    } // namespace detail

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

    namespace detail {

        template<typename T, std::size_t LaneWidth>
        inline void gather_cell_batch_unchecked(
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

        template<typename T, std::size_t LaneWidth>
        inline void scatter_add_cell_batch_unchecked(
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

        template<typename T, std::size_t LaneWidth, typename FaceMapFn>
        inline void gather_face_side_batch_unchecked(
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

        template<typename T, std::size_t LaneWidth, typename FaceMapFn>
        inline void scatter_add_face_side_batch_unchecked(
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

        [[nodiscard]] inline MatrixFreeCheckStatus validate_cell_batch_args(
            const MeshCellConnectivity& mesh,
            std::span<const std::size_t> batch_cell_ids,
            std::size_t global_size,
            const void* batch_data,
            std::size_t batch_dofs_per_entity,
            std::size_t lane_width,
            const void* global_data
        ) noexcept {
            const auto conn_st = check_cell_connectivity_bounds(
                mesh.num_cells, mesh.dofs_per_cell, mesh.cell_dofs.size()
            );
            if (conn_st != MatrixFreeCheckStatus::ok) {
                return conn_st;
            }
            const std::size_t active = batch_cell_ids.size();
            if (lane_width == 0) {
                return MatrixFreeCheckStatus::invalid_dimension;
            }
            if (active > lane_width) {
                return MatrixFreeCheckStatus::out_of_range;
            }
            if (batch_dofs_per_entity < mesh.dofs_per_cell) {
                return MatrixFreeCheckStatus::size_too_small;
            }
            if (mesh.dofs_per_cell == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (batch_data == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            if (active == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (batch_cell_ids.data() == nullptr || mesh.cell_dofs.data() == nullptr ||
                global_data == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            for (std::size_t l = 0; l < active; ++l) {
                const std::size_t cid = batch_cell_ids[l];
                const auto cid_st = check_cell_index_bounds(cid, mesh.num_cells);
                if (cid_st != MatrixFreeCheckStatus::ok) {
                    return cid_st;
                }
                for (std::size_t ld = 0; ld < mesh.dofs_per_cell; ++ld) {
                    std::size_t off = 0;
                    const auto off_st = compute_cell_dof_offset_checked(
                        cid, mesh.num_cells, ld, mesh.dofs_per_cell, mesh.cell_dofs.size(), off
                    );
                    if (off_st != MatrixFreeCheckStatus::ok) {
                        return off_st;
                    }
                    const auto dof_st = check_dof_index_bounds(mesh.cell_dofs[off], global_size);
                    if (dof_st != MatrixFreeCheckStatus::ok) {
                        return dof_st;
                    }
                }
            }
            return MatrixFreeCheckStatus::ok;
        }

        template<typename FaceMapFn>
        [[nodiscard]] inline MatrixFreeCheckStatus validate_face_side_batch_args(
            const MeshCellConnectivity& mesh,
            std::span<const std::size_t> cell_ids,
            std::span<const std::uint32_t> local_faces,
            std::span<const std::uint32_t> orientations,
            std::size_t dofs_per_face,
            FaceMapFn&& face_to_cell_dof,
            std::size_t global_size,
            const void* batch_data,
            std::size_t batch_dofs_per_entity,
            std::size_t lane_width,
            const void* global_data,
            std::size_t faces_per_cell = 0
        ) noexcept {
            const auto conn_st = check_cell_connectivity_bounds(
                mesh.num_cells, mesh.dofs_per_cell, mesh.cell_dofs.size()
            );
            if (conn_st != MatrixFreeCheckStatus::ok) {
                return conn_st;
            }
            const std::size_t active = cell_ids.size();
            if (lane_width == 0) {
                return MatrixFreeCheckStatus::invalid_dimension;
            }
            if (active > lane_width) {
                return MatrixFreeCheckStatus::out_of_range;
            }
            if (local_faces.size() < active || orientations.size() < active) {
                return MatrixFreeCheckStatus::size_too_small;
            }
            if (batch_dofs_per_entity < dofs_per_face) {
                return MatrixFreeCheckStatus::size_too_small;
            }
            if (dofs_per_face == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (batch_data == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            if (active == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (cell_ids.data() == nullptr || local_faces.data() == nullptr ||
                orientations.data() == nullptr || mesh.cell_dofs.data() == nullptr ||
                global_data == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            for (std::size_t l = 0; l < active; ++l) {
                const std::size_t cid = cell_ids[l];
                const auto f_st = check_boundary_face_index_bounds(
                    cid, mesh.num_cells, static_cast<std::size_t>(local_faces[l]), faces_per_cell
                );
                if (f_st != MatrixFreeCheckStatus::ok) {
                    return f_st;
                }
                for (std::size_t fd = 0; fd < dofs_per_face; ++fd) {
                    const std::size_t ld = face_to_cell_dof(local_faces[l], fd, orientations[l]);
                    std::size_t off = 0;
                    const auto off_st = compute_cell_dof_offset_checked(
                        cid, mesh.num_cells, ld, mesh.dofs_per_cell, mesh.cell_dofs.size(), off
                    );
                    if (off_st != MatrixFreeCheckStatus::ok) {
                        return off_st;
                    }
                    const auto dof_st = check_dof_index_bounds(mesh.cell_dofs[off], global_size);
                    if (dof_st != MatrixFreeCheckStatus::ok) {
                        return dof_st;
                    }
                }
            }
            return MatrixFreeCheckStatus::ok;
        }

    } // namespace detail

    // Gather LaneWidth (up to active_lanes) cells into an SoA batch buffer.
    // Inactive tail lanes [active_lanes, LaneWidth) are zero-filled so SIMD kernels stay finite.
    template<typename T, std::size_t LaneWidth>
    inline void gather_cell_batch(
        const MeshCellConnectivity& mesh,
        std::span<const std::size_t> batch_cell_ids,
        std::span<const T> global_src,
        EntityBatchView<T, LaneWidth> dst_batch
    ) {
#if !defined(KEISAN_NO_CHECKS)
        const auto st = detail::validate_cell_batch_args(
            mesh, batch_cell_ids, global_src.size(),
            dst_batch.data, dst_batch.dofs_per_entity, LaneWidth, global_src.data()
        );
        if (st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: gather_cell_batch bounds or connectivity error");
            return;
        }
#endif
        detail::gather_cell_batch_unchecked(mesh, batch_cell_ids, global_src, dst_batch);
    }

    // Scatter-add active lanes from an SoA cell batch back to global_dst.
    // Inactive tail lanes [active_lanes, LaneWidth) are strictly ignored.
    template<typename T, std::size_t LaneWidth>
    inline void scatter_add_cell_batch(
        const MeshCellConnectivity& mesh,
        std::span<const std::size_t> batch_cell_ids,
        EntityBatchView<const T, LaneWidth> src_batch,
        std::span<T> global_dst
    ) {
#if !defined(KEISAN_NO_CHECKS)
        const auto st = detail::validate_cell_batch_args(
            mesh, batch_cell_ids, global_dst.size(),
            src_batch.data, src_batch.dofs_per_entity, LaneWidth, global_dst.data()
        );
        if (st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: scatter_add_cell_batch bounds or connectivity error");
            return;
        }
#endif
        detail::scatter_add_cell_batch_unchecked(mesh, batch_cell_ids, src_batch, global_dst);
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
        EntityBatchView<T, LaneWidth> dst_batch,
        std::size_t faces_per_cell = 0
    ) {
#if !defined(KEISAN_NO_CHECKS)
        const auto st = detail::validate_face_side_batch_args(
            mesh, cell_ids, local_faces, orientations, dofs_per_face, face_to_cell_dof,
            global_src.size(), dst_batch.data, dst_batch.dofs_per_entity, LaneWidth,
            global_src.data(), faces_per_cell
        );
        if (st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: gather_face_side_batch bounds or connectivity error");
            return;
        }
#else
        (void)faces_per_cell;
#endif
        detail::gather_face_side_batch_unchecked(
            mesh, cell_ids, local_faces, orientations, dofs_per_face,
            face_to_cell_dof, global_src, dst_batch
        );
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
        std::span<T> global_dst,
        std::size_t faces_per_cell = 0
    ) {
#if !defined(KEISAN_NO_CHECKS)
        const auto st = detail::validate_face_side_batch_args(
            mesh, cell_ids, local_faces, orientations, dofs_per_face, face_to_cell_dof,
            global_dst.size(), src_batch.data, src_batch.dofs_per_entity, LaneWidth,
            global_dst.data(), faces_per_cell
        );
        if (st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: scatter_add_face_side_batch bounds or connectivity error");
            return;
        }
#else
        (void)faces_per_cell;
#endif
        detail::scatter_add_face_side_batch_unchecked(
            mesh, cell_ids, local_faces, orientations, dofs_per_face,
            face_to_cell_dof, src_batch, global_dst
        );
    }

} // namespace keisan::matrix_free
