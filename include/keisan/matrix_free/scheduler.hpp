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
#include <cstdlib>
#include <limits>
#include <span>
#include <stdexcept>

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
#include <omp.h>
#endif

namespace keisan::matrix_free {

    // Per-thread scratch elements required for cell_loop().
    // Returns 0 on std::size_t overflow or if LaneWidth == 0.
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
    [[nodiscard]] constexpr std::size_t cell_loop_scratch_size(
        std::size_t dofs_per_cell,
        std::size_t max_threads = 1
    ) noexcept {
        std::size_t total = 0;
        if (detail::compute_loop_scratch_elems_checked(
                2, dofs_per_cell, LaneWidth, max_threads, total
            ) != detail::MatrixFreeCheckStatus::ok) {
            return 0;
        }
        return total;
    }

    // Per-thread scratch elements required for interior + boundary face_loop().
    // Returns 0 on std::size_t overflow or if LaneWidth == 0.
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
    [[nodiscard]] constexpr std::size_t face_loop_scratch_size(
        std::size_t dofs_per_face,
        std::size_t max_threads = 1
    ) noexcept {
        // 4 buffers per thread: in_minus, in_plus, out_minus, out_plus.
        std::size_t total = 0;
        if (detail::compute_loop_scratch_elems_checked(
                4, dofs_per_face, LaneWidth, max_threads, total
            ) != detail::MatrixFreeCheckStatus::ok) {
            return 0;
        }
        return total;
    }

    // Scratch elements required for matrix_free_loop() / try_matrix_free_loop().
    // Returns 0 on std::size_t overflow or if LaneWidth == 0.
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
    [[nodiscard]] constexpr std::size_t matrix_free_loop_scratch_size(
        std::size_t dofs_per_cell,
        std::size_t dofs_per_face,
        std::size_t max_threads = 1
    ) noexcept {
        std::size_t total = 0;
        if (detail::compute_max_loop_scratch_elems_checked(
                dofs_per_cell, dofs_per_face, LaneWidth, max_threads, total
            ) != detail::MatrixFreeCheckStatus::ok) {
            return 0;
        }
        return total;
    }

    namespace detail {

        [[nodiscard]] inline std::size_t clamp_omp_threads(std::size_t n) noexcept {
            constexpr std::size_t kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
            return std::min(n, kMaxInt);
        }

        template<typename T, std::size_t LaneWidth>
        [[nodiscard]] inline MatrixFreeCheckStatus validate_cell_loop(
            const MeshCellConnectivity& mesh,
            const ColorPartitionView& cell_colors,
            std::span<const T> global_src,
            std::span<T> global_dst,
            std::span<T> scratch,
            std::size_t max_threads,
            std::size_t& out_slot_elems
        ) noexcept {
            const std::size_t n_dofs = mesh.dofs_per_cell;
            const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
            auto st = check_loop_scratch_capacity(
                scratch.size(), 2, n_dofs, LaneWidth, eff_threads, out_slot_elems
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            if (mesh.num_cells == 0 || n_dofs == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (scratch.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            st = check_cell_connectivity_bounds(mesh.num_cells, n_dofs, mesh.cell_dofs.size());
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            st = check_color_partition_valid(
                cell_colors.color_offsets.data(),
                cell_colors.color_offsets.size(),
                cell_colors.ordered_ids.size()
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            const std::size_t num_colors = cell_colors.num_colors();
            if (num_colors == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (mesh.cell_dofs.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            for (std::size_t c = 0; c < num_colors; ++c) {
                const std::span<const std::size_t> ids = cell_colors.color_entities(c);
                if (ids.empty()) {
                    continue;
                }
                if (ids.data() == nullptr || global_src.data() == nullptr || global_dst.data() == nullptr) {
                    return MatrixFreeCheckStatus::null_pointer;
                }
                std::size_t n_batches = 0;
                st = compute_batch_count_checked(ids.size(), LaneWidth, n_batches);
                if (st != MatrixFreeCheckStatus::ok) {
                    return st;
                }
                (void)n_batches;
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    const std::size_t cid = ids[i];
                    st = check_cell_index_bounds(cid, mesh.num_cells);
                    if (st != MatrixFreeCheckStatus::ok) {
                        return st;
                    }
                    for (std::size_t ld = 0; ld < n_dofs; ++ld) {
                        std::size_t off = 0;
                        st = compute_cell_dof_offset_checked(
                            cid, mesh.num_cells, ld, n_dofs, mesh.cell_dofs.size(), off
                        );
                        if (st != MatrixFreeCheckStatus::ok) {
                            return st;
                        }
                        const std::size_t gdof = mesh.cell_dofs[off];
                        if (check_dof_index_bounds(gdof, global_src.size()) != MatrixFreeCheckStatus::ok ||
                            check_dof_index_bounds(gdof, global_dst.size()) != MatrixFreeCheckStatus::ok) {
                            return MatrixFreeCheckStatus::out_of_range;
                        }
                    }
                }
            }
            return MatrixFreeCheckStatus::ok;
        }

        template<typename T, std::size_t LaneWidth, typename FaceMapFn>
        [[nodiscard]] inline MatrixFreeCheckStatus validate_interior_face_loop(
            const MeshCellConnectivity& mesh,
            std::span<const InteriorFaceInfo> faces,
            const ColorPartitionView& face_colors,
            std::size_t dofs_per_face,
            FaceMapFn&& face_to_cell_dof,
            std::span<const T> global_src,
            std::span<T> global_dst,
            std::span<T> scratch,
            std::size_t max_threads,
            std::size_t faces_per_cell,
            std::size_t& out_slot_elems
        ) noexcept {
            const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
            auto st = check_loop_scratch_capacity(
                scratch.size(), 4, dofs_per_face, LaneWidth, eff_threads, out_slot_elems
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            if (faces.empty() || dofs_per_face == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (scratch.data() == nullptr || faces.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            st = check_cell_connectivity_bounds(mesh.num_cells, mesh.dofs_per_cell, mesh.cell_dofs.size());
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            st = check_color_partition_valid(
                face_colors.color_offsets.data(),
                face_colors.color_offsets.size(),
                face_colors.ordered_ids.size()
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            const std::size_t num_colors = face_colors.num_colors();
            if (num_colors == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (mesh.dofs_per_cell > 0 && mesh.cell_dofs.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            for (std::size_t c = 0; c < num_colors; ++c) {
                const std::span<const std::size_t> ids = face_colors.color_entities(c);
                if (ids.empty()) {
                    continue;
                }
                if (ids.data() == nullptr || global_src.data() == nullptr || global_dst.data() == nullptr) {
                    return MatrixFreeCheckStatus::null_pointer;
                }
                std::size_t n_batches = 0;
                st = compute_batch_count_checked(ids.size(), LaneWidth, n_batches);
                if (st != MatrixFreeCheckStatus::ok) {
                    return st;
                }
                (void)n_batches;
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    const std::size_t fid = ids[i];
                    if (fid >= faces.size()) {
                        return MatrixFreeCheckStatus::out_of_range;
                    }
                    const InteriorFaceInfo& f = faces[fid];
                    st = check_face_index_bounds(
                        f.cell_minus, f.cell_plus, mesh.num_cells,
                        static_cast<std::size_t>(f.local_face_minus),
                        static_cast<std::size_t>(f.local_face_plus),
                        faces_per_cell
                    );
                    if (st != MatrixFreeCheckStatus::ok) {
                        return st;
                    }
                    for (std::size_t fd = 0; fd < dofs_per_face; ++fd) {
                        const std::size_t ld_m = face_to_cell_dof(f.local_face_minus, fd, 0u);
                        const std::size_t ld_p = face_to_cell_dof(f.local_face_plus, fd, f.orientation);
                        std::size_t off_m = 0;
                        std::size_t off_p = 0;
                        st = compute_cell_dof_offset_checked(
                            f.cell_minus, mesh.num_cells, ld_m, mesh.dofs_per_cell, mesh.cell_dofs.size(), off_m
                        );
                        if (st != MatrixFreeCheckStatus::ok) {
                            return st;
                        }
                        st = compute_cell_dof_offset_checked(
                            f.cell_plus, mesh.num_cells, ld_p, mesh.dofs_per_cell, mesh.cell_dofs.size(), off_p
                        );
                        if (st != MatrixFreeCheckStatus::ok) {
                            return st;
                        }
                        const std::size_t gdof_m = mesh.cell_dofs[off_m];
                        const std::size_t gdof_p = mesh.cell_dofs[off_p];
                        if (check_dof_index_bounds(gdof_m, global_src.size()) != MatrixFreeCheckStatus::ok ||
                            check_dof_index_bounds(gdof_m, global_dst.size()) != MatrixFreeCheckStatus::ok ||
                            check_dof_index_bounds(gdof_p, global_src.size()) != MatrixFreeCheckStatus::ok ||
                            check_dof_index_bounds(gdof_p, global_dst.size()) != MatrixFreeCheckStatus::ok) {
                            return MatrixFreeCheckStatus::out_of_range;
                        }
                    }
                }
            }
            return MatrixFreeCheckStatus::ok;
        }

        template<typename T, std::size_t LaneWidth, typename FaceMapFn>
        [[nodiscard]] inline MatrixFreeCheckStatus validate_boundary_face_loop(
            const MeshCellConnectivity& mesh,
            std::span<const BoundaryFaceInfo> bfaces,
            const ColorPartitionView& bface_colors,
            std::size_t dofs_per_face,
            FaceMapFn&& face_to_cell_dof,
            std::span<const T> global_src,
            std::span<T> global_dst,
            std::span<T> scratch,
            std::size_t max_threads,
            std::size_t faces_per_cell,
            std::size_t& out_slot_elems
        ) noexcept {
            const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
            auto st = check_loop_scratch_capacity(
                scratch.size(), 2, dofs_per_face, LaneWidth, eff_threads, out_slot_elems
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            if (bfaces.empty() || dofs_per_face == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (scratch.data() == nullptr || bfaces.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            st = check_cell_connectivity_bounds(mesh.num_cells, mesh.dofs_per_cell, mesh.cell_dofs.size());
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            st = check_color_partition_valid(
                bface_colors.color_offsets.data(),
                bface_colors.color_offsets.size(),
                bface_colors.ordered_ids.size()
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            const std::size_t num_colors = bface_colors.num_colors();
            if (num_colors == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (mesh.dofs_per_cell > 0 && mesh.cell_dofs.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            for (std::size_t c = 0; c < num_colors; ++c) {
                const std::span<const std::size_t> ids = bface_colors.color_entities(c);
                if (ids.empty()) {
                    continue;
                }
                if (ids.data() == nullptr || global_src.data() == nullptr || global_dst.data() == nullptr) {
                    return MatrixFreeCheckStatus::null_pointer;
                }
                std::size_t n_batches = 0;
                st = compute_batch_count_checked(ids.size(), LaneWidth, n_batches);
                if (st != MatrixFreeCheckStatus::ok) {
                    return st;
                }
                (void)n_batches;
                for (std::size_t i = 0; i < ids.size(); ++i) {
                    const std::size_t fid = ids[i];
                    if (fid >= bfaces.size()) {
                        return MatrixFreeCheckStatus::out_of_range;
                    }
                    const BoundaryFaceInfo& f = bfaces[fid];
                    st = check_boundary_face_index_bounds(
                        f.cell_minus, mesh.num_cells,
                        static_cast<std::size_t>(f.local_face_minus),
                        faces_per_cell
                    );
                    if (st != MatrixFreeCheckStatus::ok) {
                        return st;
                    }
                    for (std::size_t fd = 0; fd < dofs_per_face; ++fd) {
                        const std::size_t ld = face_to_cell_dof(f.local_face_minus, fd, 0u);
                        std::size_t off = 0;
                        st = compute_cell_dof_offset_checked(
                            f.cell_minus, mesh.num_cells, ld, mesh.dofs_per_cell, mesh.cell_dofs.size(), off
                        );
                        if (st != MatrixFreeCheckStatus::ok) {
                            return st;
                        }
                        const std::size_t gdof = mesh.cell_dofs[off];
                        if (check_dof_index_bounds(gdof, global_src.size()) != MatrixFreeCheckStatus::ok ||
                            check_dof_index_bounds(gdof, global_dst.size()) != MatrixFreeCheckStatus::ok) {
                            return MatrixFreeCheckStatus::out_of_range;
                        }
                    }
                }
            }
            return MatrixFreeCheckStatus::ok;
        }

        template<typename T, std::size_t LaneWidth, typename CellKernelFn>
        inline void cell_loop_unchecked(
            const MeshCellConnectivity& mesh,
            const ColorPartitionView& cell_colors,
            std::span<const T> global_src,
            std::span<T> global_dst,
            CellKernelFn&& cell_kernel,
            std::span<T> scratch,
            std::size_t eff_threads,
            std::size_t slot_elems
        ) {
            const std::size_t n_dofs = mesh.dofs_per_cell;
            if (mesh.num_cells == 0 || n_dofs == 0) {
                return;
            }

            const std::size_t num_colors = cell_colors.num_colors();
            for (std::size_t c = 0; c < num_colors; ++c) {
                const std::span<const std::size_t> ids = cell_colors.color_entities(c);
                const std::size_t n_cells = ids.size();
                if (n_cells == 0) {
                    continue;
                }
                const std::size_t n_batches = std::size_t{1} + ((n_cells - std::size_t{1}) / LaneWidth);

                auto run_batch = [&](std::size_t b, T* base) {
                    const std::size_t offset = b * LaneWidth;
                    const std::size_t active = std::min(LaneWidth, n_cells - offset);
                    const std::span<const std::size_t> batch_ids = ids.subspan(offset, active);

                    EntityBatchView<T, LaneWidth> in_view{base, n_dofs, active};
                    EntityBatchView<T, LaneWidth> out_view{base + n_dofs * LaneWidth, n_dofs, active};

                    gather_cell_batch_unchecked(mesh, batch_ids, global_src, in_view);
                    for (std::size_t i = 0; i < n_dofs * LaneWidth; ++i) {
                        out_view.data[i] = T{0};
                    }

                    EntityBatchView<const T, LaneWidth> in_const{in_view.data, n_dofs, active};
                    cell_kernel(b, batch_ids, in_const, out_view);

                    EntityBatchView<const T, LaneWidth> out_const{out_view.data, n_dofs, active};
                    scatter_add_cell_batch_unchecked(mesh, batch_ids, out_const, global_dst);
                };

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                const std::size_t run_threads = clamp_omp_threads(std::min(eff_threads, n_batches));
                if (run_threads > 1) {
                    #pragma omp parallel for schedule(static) num_threads(static_cast<int>(run_threads))
                    for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(n_batches); ++b_s) {
                        const std::size_t b = static_cast<std::size_t>(b_s);
                        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
                        run_batch(b, scratch.data() + tid * slot_elems);
                    }
                } else {
                    for (std::size_t b = 0; b < n_batches; ++b) {
                        run_batch(b, scratch.data());
                    }
                }
#else
                (void)eff_threads;
                (void)slot_elems;
                for (std::size_t b = 0; b < n_batches; ++b) {
                    run_batch(b, scratch.data());
                }
#endif
            }
        }

        template<typename T,
                 std::size_t LaneWidth,
                 typename FaceMapFn,
                 typename InteriorFaceKernelFn>
        inline void interior_face_loop_unchecked(
            const MeshCellConnectivity& mesh,
            std::span<const InteriorFaceInfo> faces,
            const ColorPartitionView& face_colors,
            std::size_t dofs_per_face,
            FaceMapFn&& face_to_cell_dof,
            std::span<const T> global_src,
            std::span<T> global_dst,
            InteriorFaceKernelFn&& interior_face_kernel,
            std::span<T> scratch,
            std::size_t eff_threads,
            std::size_t slot_elems
        ) {
            if (faces.empty() || dofs_per_face == 0) {
                return;
            }
            const std::size_t buf_elems = dofs_per_face * LaneWidth;
            const std::size_t num_colors = face_colors.num_colors();
            for (std::size_t c = 0; c < num_colors; ++c) {
                const std::span<const std::size_t> ids = face_colors.color_entities(c);
                const std::size_t n_faces = ids.size();
                if (n_faces == 0) {
                    continue;
                }
                const std::size_t n_batches = std::size_t{1} + ((n_faces - std::size_t{1}) / LaneWidth);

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

                    gather_face_side_batch_unchecked(
                        mesh,
                        std::span<const std::size_t>(c_minus.data(), active),
                        std::span<const std::uint32_t>(lf_minus.data(), active),
                        std::span<const std::uint32_t>(orient_m.data(), active),
                        dofs_per_face, face_to_cell_dof, global_src, in_m
                    );
                    gather_face_side_batch_unchecked(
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

                    scatter_add_face_side_batch_unchecked(
                        mesh,
                        std::span<const std::size_t>(c_minus.data(), active),
                        std::span<const std::uint32_t>(lf_minus.data(), active),
                        std::span<const std::uint32_t>(orient_m.data(), active),
                        dofs_per_face, face_to_cell_dof,
                        EntityBatchView<const T, LaneWidth>{out_m.data, dofs_per_face, active},
                        global_dst
                    );
                    scatter_add_face_side_batch_unchecked(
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
                const std::size_t run_threads = clamp_omp_threads(std::min(eff_threads, n_batches));
                if (run_threads > 1) {
                    #pragma omp parallel for schedule(static) num_threads(static_cast<int>(run_threads))
                    for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(n_batches); ++b_s) {
                        const std::size_t b = static_cast<std::size_t>(b_s);
                        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
                        run_iface_batch(b, scratch.data() + tid * slot_elems);
                    }
                } else {
                    for (std::size_t b = 0; b < n_batches; ++b) {
                        run_iface_batch(b, scratch.data());
                    }
                }
#else
                (void)eff_threads;
                (void)slot_elems;
                for (std::size_t b = 0; b < n_batches; ++b) {
                    run_iface_batch(b, scratch.data());
                }
#endif
            }
        }

        template<typename T,
                 std::size_t LaneWidth,
                 typename FaceMapFn,
                 typename BoundaryFaceKernelFn>
        inline void boundary_face_loop_unchecked(
            const MeshCellConnectivity& mesh,
            std::span<const BoundaryFaceInfo> bfaces,
            const ColorPartitionView& bface_colors,
            std::size_t dofs_per_face,
            FaceMapFn&& face_to_cell_dof,
            std::span<const T> global_src,
            std::span<T> global_dst,
            BoundaryFaceKernelFn&& boundary_face_kernel,
            std::span<T> scratch,
            std::size_t eff_threads,
            std::size_t slot_elems
        ) {
            if (bfaces.empty() || dofs_per_face == 0) {
                return;
            }
            const std::size_t buf_elems = dofs_per_face * LaneWidth;
            const std::size_t num_colors = bface_colors.num_colors();
            for (std::size_t c = 0; c < num_colors; ++c) {
                const std::span<const std::size_t> ids = bface_colors.color_entities(c);
                const std::size_t n_faces = ids.size();
                if (n_faces == 0) {
                    continue;
                }
                const std::size_t n_batches = std::size_t{1} + ((n_faces - std::size_t{1}) / LaneWidth);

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

                    gather_face_side_batch_unchecked(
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

                    scatter_add_face_side_batch_unchecked(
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
                const std::size_t run_threads = clamp_omp_threads(std::min(eff_threads, n_batches));
                if (run_threads > 1) {
                    #pragma omp parallel for schedule(static) num_threads(static_cast<int>(run_threads))
                    for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(n_batches); ++b_s) {
                        const std::size_t b = static_cast<std::size_t>(b_s);
                        const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
                        run_bface_batch(b, scratch.data() + tid * slot_elems);
                    }
                } else {
                    for (std::size_t b = 0; b < n_batches; ++b) {
                        run_bface_batch(b, scratch.data());
                    }
                }
#else
                (void)eff_threads;
                (void)slot_elems;
                for (std::size_t b = 0; b < n_batches; ++b) {
                    run_bface_batch(b, scratch.data());
                }
#endif
            }
        }

    } // namespace detail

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
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        std::size_t slot_elems = 0;
#if !defined(KEISAN_NO_CHECKS)
        const auto st = detail::validate_cell_loop<T, LaneWidth>(
            mesh, cell_colors, global_src, global_dst, scratch, eff_threads, slot_elems
        );
        if (st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: cell_loop invalid input or insufficient scratch");
            return;
        }
#else
        slot_elems = 2 * mesh.dofs_per_cell * LaneWidth;
#endif
        detail::cell_loop_unchecked<T, LaneWidth>(
            mesh, cell_colors, global_src, global_dst, cell_kernel, scratch, eff_threads, slot_elems
        );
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
        std::size_t max_threads = 1,
        std::size_t faces_per_cell = 0
    ) {
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        std::size_t slot_elems = 0;
#if !defined(KEISAN_NO_CHECKS)
        const auto st = detail::validate_interior_face_loop<T, LaneWidth>(
            mesh, faces, face_colors, dofs_per_face, face_to_cell_dof,
            global_src, global_dst, scratch, eff_threads, faces_per_cell, slot_elems
        );
        if (st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: interior_face_loop invalid input or insufficient scratch");
            return;
        }
#else
        (void)faces_per_cell;
        slot_elems = 4 * dofs_per_face * LaneWidth;
#endif
        detail::interior_face_loop_unchecked<T, LaneWidth>(
            mesh, faces, face_colors, dofs_per_face, face_to_cell_dof,
            global_src, global_dst, interior_face_kernel, scratch, eff_threads, slot_elems
        );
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
        std::size_t max_threads = 1,
        std::size_t faces_per_cell = 0
    ) {
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        std::size_t slot_elems = 0;
#if !defined(KEISAN_NO_CHECKS)
        const auto st = detail::validate_boundary_face_loop<T, LaneWidth>(
            mesh, bfaces, bface_colors, dofs_per_face, face_to_cell_dof,
            global_src, global_dst, scratch, eff_threads, faces_per_cell, slot_elems
        );
        if (st != detail::MatrixFreeCheckStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: boundary_face_loop invalid input or insufficient scratch");
            return;
        }
#else
        (void)faces_per_cell;
        slot_elems = 2 * dofs_per_face * LaneWidth;
#endif
        detail::boundary_face_loop_unchecked<T, LaneWidth>(
            mesh, bfaces, bface_colors, dofs_per_face, face_to_cell_dof,
            global_src, global_dst, boundary_face_kernel, scratch, eff_threads, slot_elems
        );
    }

    // Non-throwing, status-returning combined matrix-free DG loop.
    // Validates scratch overflow, arena capacity (via plan_arena_allocate), and all
    // cell/face/DoF/src/dst bounds before allocating from arena or executing any kernel.
    // On failure, leaves the arena offset unchanged and executes zero partial work.
    template<typename T,
             std::size_t LaneWidth = default_lane_width<T>(),
             typename FaceMapFn,
             typename CellKernelFn,
             typename InteriorFaceKernelFn,
             typename BoundaryFaceKernelFn>
    [[nodiscard]] inline MatrixFreeStatus try_matrix_free_loop(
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
        std::size_t max_threads = 1,
        std::size_t faces_per_cell = 0
    ) {
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        std::size_t need = 0;
        auto st = detail::compute_max_loop_scratch_elems_checked(
            mesh.dofs_per_cell, dofs_per_face, LaneWidth, eff_threads, need
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (need > 0) {
            const auto plan = keisan::detail::plan_arena_allocate(
                arena.allocated_bytes(), arena.capacity(), need, sizeof(T), 64
            );
            if (plan.status != keisan::detail::ArenaAllocStatus::ok) {
                return detail::check_arena_plan_status(plan.status);
            }
        }

        auto scope = arena.scope();
        std::span<T> scratch = (need > 0) ? arena.allocate<T>(need) : std::span<T>{};
        if (scratch.size() < need) {
            return MatrixFreeStatus::size_too_small;
        }

        std::size_t cell_slot = 0;
        std::size_t iface_slot = 0;
        std::size_t bface_slot = 0;
        st = detail::validate_cell_loop<T, LaneWidth>(
            mesh, cell_colors, global_src, global_dst, scratch, eff_threads, cell_slot
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        st = detail::validate_interior_face_loop<T, LaneWidth>(
            mesh, interior_faces, interior_face_colors, dofs_per_face, face_to_cell_dof,
            global_src, global_dst, scratch, eff_threads, faces_per_cell, iface_slot
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        st = detail::validate_boundary_face_loop<T, LaneWidth>(
            mesh, boundary_faces, boundary_face_colors, dofs_per_face, face_to_cell_dof,
            global_src, global_dst, scratch, eff_threads, faces_per_cell, bface_slot
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }

        detail::cell_loop_unchecked<T, LaneWidth>(
            mesh, cell_colors, global_src, global_dst, cell_kernel, scratch, eff_threads, cell_slot
        );
        detail::interior_face_loop_unchecked<T, LaneWidth>(
            mesh, interior_faces, interior_face_colors, dofs_per_face,
            face_to_cell_dof, global_src, global_dst, interior_face_kernel,
            scratch, eff_threads, iface_slot
        );
        detail::boundary_face_loop_unchecked<T, LaneWidth>(
            mesh, boundary_faces, boundary_face_colors, dofs_per_face,
            face_to_cell_dof, global_src, global_dst, boundary_face_kernel,
            scratch, eff_threads, bface_slot
        );
        return MatrixFreeStatus::ok;
    }

    // Combined matrix-free DG loop: cell integrals + interior face integrals + boundary face integrals.
    // Never silently skips work on insufficient arena space or scratch-size overflow.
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
        std::size_t max_threads = 1,
        std::size_t faces_per_cell = 0
    ) {
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        std::size_t need = 0;
        const auto size_st = detail::compute_max_loop_scratch_elems_checked(
            mesh.dofs_per_cell, dofs_per_face, LaneWidth, eff_threads, need
        );
        const std::size_t size_st_ok = (size_st == detail::MatrixFreeCheckStatus::ok) ? 1u : 0u;
        if (size_st_ok == 0u) {
            detail::throw_matrix_free_status(size_st, "keisan: matrix_free_loop scratch size overflow");
            return;
        }
        auto scope = arena.scope();
        std::span<T> scratch = (need > 0) ? arena.allocate<T>(need) : std::span<T>{};
        if (scratch.size() < need) {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: matrix_free_loop insufficient arena capacity");
            return;
        }
        cell_loop<T, LaneWidth>(
            mesh, cell_colors, global_src, global_dst, cell_kernel, scratch, eff_threads
        );
        interior_face_loop<T, LaneWidth>(
            mesh, interior_faces, interior_face_colors, dofs_per_face,
            face_to_cell_dof, global_src, global_dst, interior_face_kernel,
            scratch, eff_threads, faces_per_cell
        );
        boundary_face_loop<T, LaneWidth>(
            mesh, boundary_faces, boundary_face_colors, dofs_per_face,
            face_to_cell_dof, global_src, global_dst, boundary_face_kernel,
            scratch, eff_threads, faces_per_cell
        );
    }

} // namespace keisan::matrix_free
