#pragma once

// keisan/matrix_free/scheduler.hpp
// Color-partitioned, SIMD cell-batched and face-integral matrix-free scheduler.
// Conflict-free parallel OpenMP execution across cells, interior faces, and
// boundary faces with zero atomics and zero hidden heap allocations.

#include "coloring.hpp"
#include "cell_batch.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
#include <omp.h>
#endif

namespace keisan::matrix_free {

    // Per-thread scratch elements required for cell_loop().
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
    [[nodiscard]] constexpr std::size_t cell_loop_scratch_size(
        std::size_t dofs_per_cell,
        std::size_t max_threads = 1
    ) noexcept {
        const std::size_t per_thread = 2 * dofs_per_cell * LaneWidth;
        return per_thread * (max_threads == 0 ? 1 : max_threads);
    }

    // Per-thread scratch elements required for interior + boundary face_loop().
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
    [[nodiscard]] constexpr std::size_t face_loop_scratch_size(
        std::size_t dofs_per_face,
        std::size_t max_threads = 1
    ) noexcept {
        // 4 buffers per thread: in_minus, in_plus, out_minus, out_plus.
        const std::size_t per_thread = 4 * dofs_per_face * LaneWidth;
        return per_thread * (max_threads == 0 ? 1 : max_threads);
    }

    // Execute a matrix-free cell loop over a conflict-free ColorPartitionView.
    // Within each color, distinct cell batches share no DoFs, so OpenMP threads
    // scatter-add into global_dst with zero atomics and zero data races.
    //
    // cell_kernel signature:
    //   void(std::size_t batch_idx,
    //        std::span<const std::size_t> cell_ids,
    //        EntityBatchView<const T, LaneWidth> in_batch,
    //        EntityBatchView<T, LaneWidth> out_batch)
    template<typename T, std::size_t LaneWidth = default_lane_width<T>(), typename CellKernelFn>
    inline void cell_loop(
        const MeshCellConnectivity& mesh,
        const ColorPartitionView& cell_colors,
        std::span<const T> global_src,
        std::span<T> global_dst,
        CellKernelFn&& cell_kernel,
        std::span<T> scratch,
        std::size_t max_threads = 1
    ) {
        const std::size_t n_dofs = mesh.dofs_per_cell;
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        std::size_t slot_elems = 0;
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_loop_scratch_capacity(
                scratch.size(), 2, n_dofs, LaneWidth, eff_threads, slot_elems
            ) != detail::MatrixFreeCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: cell_loop scratch buffer too small");
            return;
        }
#else
        slot_elems = 2 * n_dofs * LaneWidth;
        (void)slot_elems;
        (void)eff_threads;
#endif
        if (mesh.num_cells == 0 || n_dofs == 0) {
            return;
        }

        const std::size_t num_colors = cell_colors.num_colors();
        for (std::size_t c = 0; c < num_colors; ++c) {
            const std::span<const std::size_t> ids = cell_colors.color_entities(c);
            const std::size_t n_cells = ids.size();
            const std::size_t n_batches = (n_cells + LaneWidth - 1) / LaneWidth;
            if (n_batches == 0) {
                continue;
            }

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            const std::size_t run_threads = std::min(eff_threads, n_batches);
            auto run_batch = [&](std::size_t b, T* base) noexcept {
                const std::size_t offset = b * LaneWidth;
                const std::size_t active = std::min(LaneWidth, n_cells - offset);
                const std::span<const std::size_t> batch_ids = ids.subspan(offset, active);

                EntityBatchView<T, LaneWidth> in_view{base, n_dofs, active};
                EntityBatchView<T, LaneWidth> out_view{base + n_dofs * LaneWidth, n_dofs, active};

                gather_cell_batch(mesh, batch_ids, global_src, in_view);
                for (std::size_t i = 0; i < n_dofs * LaneWidth; ++i) {
                    out_view.data[i] = T{0};
                }

                EntityBatchView<const T, LaneWidth> in_const{in_view.data, n_dofs, active};
                cell_kernel(b, batch_ids, in_const, out_view);

                EntityBatchView<const T, LaneWidth> out_const{out_view.data, n_dofs, active};
                scatter_add_cell_batch(mesh, batch_ids, out_const, global_dst);
            };
            if (run_threads > 1) {
                #pragma omp parallel for schedule(static) num_threads(static_cast<int>(run_threads))
                for (std::size_t b = 0; b < n_batches; ++b) {
                    const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
                    run_batch(b, scratch.data() + tid * slot_elems);
                }
            } else {
                for (std::size_t b = 0; b < n_batches; ++b) {
                    run_batch(b, scratch.data());
                }
            }
#else
            for (std::size_t b = 0; b < n_batches; ++b) {
                T* base = scratch.data();
                const std::size_t offset = b * LaneWidth;
                const std::size_t active = std::min(LaneWidth, n_cells - offset);
                const std::span<const std::size_t> batch_ids = ids.subspan(offset, active);

                EntityBatchView<T, LaneWidth> in_view{base, n_dofs, active};
                EntityBatchView<T, LaneWidth> out_view{base + n_dofs * LaneWidth, n_dofs, active};

                gather_cell_batch(mesh, batch_ids, global_src, in_view);
                for (std::size_t i = 0; i < n_dofs * LaneWidth; ++i) {
                    out_view.data[i] = T{0};
                }

                EntityBatchView<const T, LaneWidth> in_const{in_view.data, n_dofs, active};
                cell_kernel(b, batch_ids, in_const, out_view);

                EntityBatchView<const T, LaneWidth> out_const{out_view.data, n_dofs, active};
                scatter_add_cell_batch(mesh, batch_ids, out_const, global_dst);
            }
#endif
        }
    }

    // Execute a matrix-free interior-face integral loop over conflict-free face colors.
    // Gathers minus and plus traces across LaneWidth faces into SoA buffers, invokes
    // interior_face_kernel once per batch, and scatter-adds both sides conflict-free.
    //
    // interior_face_kernel signature:
    //   void(std::size_t batch_idx,
    //        std::span<const std::size_t> face_ids,
    //        EntityBatchView<const T, LaneWidth> in_minus,
    //        EntityBatchView<const T, LaneWidth> in_plus,
    //        EntityBatchView<T, LaneWidth> out_minus,
    //        EntityBatchView<T, LaneWidth> out_plus)
    template<typename T,
             std::size_t LaneWidth = default_lane_width<T>(),
             typename FaceMapFn,
             typename InteriorFaceKernelFn>
    inline void interior_face_loop(
        const MeshCellConnectivity& mesh,
        std::span<const InteriorFaceInfo> faces,
        const ColorPartitionView& face_colors,
        std::size_t dofs_per_face,
        FaceMapFn&& face_to_cell_dof,
        std::span<const T> global_src,
        std::span<T> global_dst,
        InteriorFaceKernelFn&& interior_face_kernel,
        std::span<T> scratch,
        std::size_t max_threads = 1
    ) {
        const std::size_t buf_elems = dofs_per_face * LaneWidth;
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        std::size_t slot_elems = 0;
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_loop_scratch_capacity(
                scratch.size(), 4, dofs_per_face, LaneWidth, eff_threads, slot_elems
            ) != detail::MatrixFreeCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: interior_face_loop scratch buffer too small");
            return;
        }
#else
        slot_elems = 4 * buf_elems;
        (void)slot_elems;
        (void)eff_threads;
#endif
        if (faces.empty() || dofs_per_face == 0) {
            return;
        }

        const std::size_t num_colors = face_colors.num_colors();
        for (std::size_t c = 0; c < num_colors; ++c) {
            const std::span<const std::size_t> ids = face_colors.color_entities(c);
            const std::size_t n_faces = ids.size();
            const std::size_t n_batches = (n_faces + LaneWidth - 1) / LaneWidth;
            if (n_batches == 0) {
                continue;
            }

            auto run_iface_batch = [&](std::size_t b, T* base) {
                const std::size_t offset = b * LaneWidth;
                const std::size_t active = std::min(LaneWidth, n_faces - offset);
                const std::span<const std::size_t> batch_fids = ids.subspan(offset, active);

                std::array<std::size_t, LaneWidth> c_minus{};
                std::array<std::size_t, LaneWidth> c_plus{};
                std::array<std::uint32_t, LaneWidth> lf_minus{};
                std::array<std::uint32_t, LaneWidth> lf_plus{};
                std::array<std::uint32_t, LaneWidth> orient_m{};
                std::array<std::uint32_t, LaneWidth> orient_p{};
                for (std::size_t l = 0; l < active; ++l) {
                    const InteriorFaceInfo& f = faces[batch_fids[l]];
                    c_minus[l] = f.cell_minus;
                    c_plus[l] = f.cell_plus;
                    lf_minus[l] = f.local_face_minus;
                    lf_plus[l] = f.local_face_plus;
                    orient_m[l] = 0;
                    orient_p[l] = f.orientation;
                }

                EntityBatchView<T, LaneWidth> in_m{base, dofs_per_face, active};
                EntityBatchView<T, LaneWidth> in_p{base + buf_elems, dofs_per_face, active};
                EntityBatchView<T, LaneWidth> out_m{base + 2 * buf_elems, dofs_per_face, active};
                EntityBatchView<T, LaneWidth> out_p{base + 3 * buf_elems, dofs_per_face, active};

                gather_face_side_batch(
                    mesh,
                    std::span<const std::size_t>(c_minus.data(), active),
                    std::span<const std::uint32_t>(lf_minus.data(), active),
                    std::span<const std::uint32_t>(orient_m.data(), active),
                    dofs_per_face, face_to_cell_dof, global_src, in_m
                );
                gather_face_side_batch(
                    mesh,
                    std::span<const std::size_t>(c_plus.data(), active),
                    std::span<const std::uint32_t>(lf_plus.data(), active),
                    std::span<const std::uint32_t>(orient_p.data(), active),
                    dofs_per_face, face_to_cell_dof, global_src, in_p
                );
                for (std::size_t i = 0; i < buf_elems; ++i) {
                    out_m.data[i] = T{0};
                    out_p.data[i] = T{0};
                }

                interior_face_kernel(
                    b, batch_fids,
                    EntityBatchView<const T, LaneWidth>{in_m.data, dofs_per_face, active},
                    EntityBatchView<const T, LaneWidth>{in_p.data, dofs_per_face, active},
                    out_m, out_p
                );

                scatter_add_face_side_batch(
                    mesh,
                    std::span<const std::size_t>(c_minus.data(), active),
                    std::span<const std::uint32_t>(lf_minus.data(), active),
                    std::span<const std::uint32_t>(orient_m.data(), active),
                    dofs_per_face, face_to_cell_dof,
                    EntityBatchView<const T, LaneWidth>{out_m.data, dofs_per_face, active},
                    global_dst
                );
                scatter_add_face_side_batch(
                    mesh,
                    std::span<const std::size_t>(c_plus.data(), active),
                    std::span<const std::uint32_t>(lf_plus.data(), active),
                    std::span<const std::uint32_t>(orient_p.data(), active),
                    dofs_per_face, face_to_cell_dof,
                    EntityBatchView<const T, LaneWidth>{out_p.data, dofs_per_face, active},
                    global_dst
                );
            };
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            const std::size_t run_threads = std::min(eff_threads, n_batches);
            if (run_threads > 1) {
                #pragma omp parallel for schedule(static) num_threads(static_cast<int>(run_threads))
                for (std::size_t b = 0; b < n_batches; ++b) {
                    const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
                    run_iface_batch(b, scratch.data() + tid * slot_elems);
                }
            } else {
                for (std::size_t b = 0; b < n_batches; ++b) {
                    run_iface_batch(b, scratch.data());
                }
            }
#else
            for (std::size_t b = 0; b < n_batches; ++b) {
                run_iface_batch(b, scratch.data());
            }
#endif
        }
    }

    // Execute a matrix-free boundary-face integral loop over conflict-free boundary colors.
    template<typename T,
             std::size_t LaneWidth = default_lane_width<T>(),
             typename FaceMapFn,
             typename BoundaryFaceKernelFn>
    inline void boundary_face_loop(
        const MeshCellConnectivity& mesh,
        std::span<const BoundaryFaceInfo> bfaces,
        const ColorPartitionView& bface_colors,
        std::size_t dofs_per_face,
        FaceMapFn&& face_to_cell_dof,
        std::span<const T> global_src,
        std::span<T> global_dst,
        BoundaryFaceKernelFn&& boundary_face_kernel,
        std::span<T> scratch,
        std::size_t max_threads = 1
    ) {
        const std::size_t buf_elems = dofs_per_face * LaneWidth;
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        std::size_t slot_elems = 0;
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_loop_scratch_capacity(
                scratch.size(), 2, dofs_per_face, LaneWidth, eff_threads, slot_elems
            ) != detail::MatrixFreeCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: boundary_face_loop scratch buffer too small");
            return;
        }
#else
        slot_elems = 2 * buf_elems;
        (void)slot_elems;
        (void)eff_threads;
#endif
        if (bfaces.empty() || dofs_per_face == 0) {
            return;
        }

        const std::size_t num_colors = bface_colors.num_colors();
        for (std::size_t c = 0; c < num_colors; ++c) {
            const std::span<const std::size_t> ids = bface_colors.color_entities(c);
            const std::size_t n_faces = ids.size();
            const std::size_t n_batches = (n_faces + LaneWidth - 1) / LaneWidth;
            if (n_batches == 0) {
                continue;
            }

            auto run_bface_batch = [&](std::size_t b, T* base) {
                const std::size_t offset = b * LaneWidth;
                const std::size_t active = std::min(LaneWidth, n_faces - offset);
                const std::span<const std::size_t> batch_fids = ids.subspan(offset, active);

                std::array<std::size_t, LaneWidth> c_minus{};
                std::array<std::uint32_t, LaneWidth> lf_minus{};
                std::array<std::uint32_t, LaneWidth> orient_m{};
                for (std::size_t l = 0; l < active; ++l) {
                    const BoundaryFaceInfo& f = bfaces[batch_fids[l]];
                    c_minus[l] = f.cell_minus;
                    lf_minus[l] = f.local_face_minus;
                    orient_m[l] = 0;
                }

                EntityBatchView<T, LaneWidth> in_m{base, dofs_per_face, active};
                EntityBatchView<T, LaneWidth> out_m{base + buf_elems, dofs_per_face, active};

                gather_face_side_batch(
                    mesh,
                    std::span<const std::size_t>(c_minus.data(), active),
                    std::span<const std::uint32_t>(lf_minus.data(), active),
                    std::span<const std::uint32_t>(orient_m.data(), active),
                    dofs_per_face, face_to_cell_dof, global_src, in_m
                );
                for (std::size_t i = 0; i < buf_elems; ++i) {
                    out_m.data[i] = T{0};
                }

                boundary_face_kernel(
                    b, batch_fids,
                    EntityBatchView<const T, LaneWidth>{in_m.data, dofs_per_face, active},
                    out_m
                );

                scatter_add_face_side_batch(
                    mesh,
                    std::span<const std::size_t>(c_minus.data(), active),
                    std::span<const std::uint32_t>(lf_minus.data(), active),
                    std::span<const std::uint32_t>(orient_m.data(), active),
                    dofs_per_face, face_to_cell_dof,
                    EntityBatchView<const T, LaneWidth>{out_m.data, dofs_per_face, active},
                    global_dst
                );
            };
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            const std::size_t run_threads = std::min(eff_threads, n_batches);
            if (run_threads > 1) {
                #pragma omp parallel for schedule(static) num_threads(static_cast<int>(run_threads))
                for (std::size_t b = 0; b < n_batches; ++b) {
                    const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
                    run_bface_batch(b, scratch.data() + tid * slot_elems);
                }
            } else {
                for (std::size_t b = 0; b < n_batches; ++b) {
                    run_bface_batch(b, scratch.data());
                }
            }
#else
            for (std::size_t b = 0; b < n_batches; ++b) {
                run_bface_batch(b, scratch.data());
            }
#endif
        }
    }

    // Combined matrix-free DG loop: cell integrals + interior face integrals + boundary face integrals.
    template<typename T,
             std::size_t LaneWidth = default_lane_width<T>(),
             typename FaceMapFn,
             typename CellKernelFn,
             typename InteriorFaceKernelFn,
             typename BoundaryFaceKernelFn>
    inline void matrix_free_loop(
        const MeshCellConnectivity& mesh,
        const ColorPartitionView& cell_colors,
        std::span<const InteriorFaceInfo> interior_faces,
        const ColorPartitionView& interior_face_colors,
        std::span<const BoundaryFaceInfo> boundary_faces,
        const ColorPartitionView& boundary_face_colors,
        std::size_t dofs_per_face,
        FaceMapFn&& face_to_cell_dof,
        std::span<const T> global_src,
        std::span<T> global_dst,
        CellKernelFn&& cell_kernel,
        InteriorFaceKernelFn&& interior_face_kernel,
        BoundaryFaceKernelFn&& boundary_face_kernel,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        const std::size_t cell_need = cell_loop_scratch_size<T, LaneWidth>(mesh.dofs_per_cell, max_threads);
        const std::size_t face_need = face_loop_scratch_size<T, LaneWidth>(dofs_per_face, max_threads);
        const std::size_t need = std::max(cell_need, face_need);
        auto scope = arena.scope();
        std::span<T> scratch = arena.allocate<T>(need);
        if (scratch.size() < need) {
            return;
        }
        cell_loop<T, LaneWidth>(mesh, cell_colors, global_src, global_dst, cell_kernel, scratch, max_threads);
        interior_face_loop<T, LaneWidth>(
            mesh, interior_faces, interior_face_colors, dofs_per_face,
            face_to_cell_dof, global_src, global_dst, interior_face_kernel, scratch, max_threads
        );
        boundary_face_loop<T, LaneWidth>(
            mesh, boundary_faces, boundary_face_colors, dofs_per_face,
            face_to_cell_dof, global_src, global_dst, boundary_face_kernel, scratch, max_threads
        );
    }

} // namespace keisan::matrix_free
