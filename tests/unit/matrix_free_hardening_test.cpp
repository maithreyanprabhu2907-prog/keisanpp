#include <gtest/gtest.h>
#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/matrix_free.hpp>
#include <keisan/tensor/gather_scatter.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using keisan::matrix_free::BoundaryFaceInfo;
using keisan::matrix_free::ColorPartition;
using keisan::matrix_free::ColorPartitionView;
using keisan::matrix_free::EntityBatchView;
using keisan::matrix_free::InteriorFaceInfo;
using keisan::matrix_free::MatrixFreeStatus;
using keisan::matrix_free::MeshCellConnectivity;

using keisan::matrix_free::detail::check_batch_view_capacity;
using keisan::matrix_free::detail::check_color_partition_valid;
using keisan::matrix_free::detail::check_color_range;
using keisan::matrix_free::detail::check_coloring_scratch_capacity;
using keisan::matrix_free::detail::compute_batch_count_checked;
using keisan::matrix_free::detail::compute_cell_dof_offset_checked;
using keisan::matrix_free::detail::compute_max_loop_scratch_elems_checked;

TEST(MatrixFreeHardeningTest, NewLeafCheckKernelsCoverEdgeAndOverflowCases) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    // compute_batch_count_checked
    std::size_t batches = 99;
    EXPECT_EQ(compute_batch_count_checked(0, 4, batches), MatrixFreeStatus::ok);
    EXPECT_EQ(batches, 0u);
    EXPECT_EQ(compute_batch_count_checked(1, 4, batches), MatrixFreeStatus::ok);
    EXPECT_EQ(batches, 1u);
    EXPECT_EQ(compute_batch_count_checked(4, 4, batches), MatrixFreeStatus::ok);
    EXPECT_EQ(batches, 1u);
    EXPECT_EQ(compute_batch_count_checked(5, 4, batches), MatrixFreeStatus::ok);
    EXPECT_EQ(batches, 2u);
    EXPECT_EQ(compute_batch_count_checked(kMax, 4, batches), MatrixFreeStatus::ok);
    EXPECT_EQ(batches, (kMax / 4) + 1u);
    EXPECT_EQ(compute_batch_count_checked(10, 0, batches), MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(batches, 0u);

    // compute_cell_dof_offset_checked
    std::size_t off = 0;
    EXPECT_EQ(compute_cell_dof_offset_checked(2, 4, 3, 5, 20, off), MatrixFreeStatus::ok);
    EXPECT_EQ(off, 13u);
    EXPECT_EQ(compute_cell_dof_offset_checked(4, 4, 0, 5, 20, off), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(compute_cell_dof_offset_checked(0, 4, 5, 5, 20, off), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(compute_cell_dof_offset_checked(3, 4, 4, 5, 19, off), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(compute_cell_dof_offset_checked(kMax - 1, kMax, 0, 2, kMax, off), MatrixFreeStatus::overflow);

    // check_batch_view_capacity
    EXPECT_EQ(check_batch_view_capacity(4, 8, 5, 32), MatrixFreeStatus::ok);
    EXPECT_EQ(check_batch_view_capacity(4, 0, 0, 32), MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(check_batch_view_capacity(4, 8, 9, 32), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(check_batch_view_capacity(4, 8, 8, 31), MatrixFreeStatus::size_too_small);
    EXPECT_EQ(check_batch_view_capacity(kMax, 2, 1, kMax), MatrixFreeStatus::overflow);

    // check_coloring_scratch_capacity
    EXPECT_EQ(check_coloring_scratch_capacity(0, 0, 10, 0), MatrixFreeStatus::ok);
    EXPECT_EQ(check_coloring_scratch_capacity(29, 3, 5, 12), MatrixFreeStatus::ok);
    EXPECT_EQ(check_coloring_scratch_capacity(28, 3, 5, 12), MatrixFreeStatus::size_too_small);
    EXPECT_EQ(check_coloring_scratch_capacity(kMax, kMax, 1, 0), MatrixFreeStatus::overflow);

    // check_color_range & check_color_partition_valid
    EXPECT_EQ(check_color_range(2, 5, 5), MatrixFreeStatus::ok);
    EXPECT_EQ(check_color_range(5, 5, 5), MatrixFreeStatus::ok);
    EXPECT_EQ(check_color_range(4, 3, 5), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(check_color_range(0, 6, 5), MatrixFreeStatus::out_of_range);

    EXPECT_EQ(check_color_partition_valid(nullptr, 0, 0), MatrixFreeStatus::ok);
    EXPECT_EQ(check_color_partition_valid(nullptr, 2, 4), MatrixFreeStatus::null_pointer);
    const std::array<std::size_t, 4> good_off{0, 2, 2, 5};
    EXPECT_EQ(check_color_partition_valid(good_off.data(), good_off.size(), 5), MatrixFreeStatus::ok);
    const std::array<std::size_t, 3> non_mono{0, 3, 2};
    EXPECT_EQ(check_color_partition_valid(non_mono.data(), non_mono.size(), 5), MatrixFreeStatus::out_of_range);
    const std::array<std::size_t, 3> oob_off{0, 2, 6};
    EXPECT_EQ(check_color_partition_valid(oob_off.data(), oob_off.size(), 5), MatrixFreeStatus::out_of_range);

    // compute_max_loop_scratch_elems_checked
    std::size_t max_elems = 0;
    EXPECT_EQ(compute_max_loop_scratch_elems_checked(8, 2, 4, 2, max_elems), MatrixFreeStatus::ok);
    EXPECT_EQ(max_elems, 2u * 8u * 4u * 2u); // cell > face
    EXPECT_EQ(compute_max_loop_scratch_elems_checked(3, 4, 4, 2, max_elems), MatrixFreeStatus::ok);
    EXPECT_EQ(max_elems, 4u * 4u * 4u * 2u); // face > cell
    EXPECT_EQ(compute_max_loop_scratch_elems_checked(kMax, 1, 2, 1, max_elems), MatrixFreeStatus::overflow);
    EXPECT_EQ(compute_max_loop_scratch_elems_checked(1, kMax, 2, 1, max_elems), MatrixFreeStatus::overflow);
}

TEST(MatrixFreeHardeningTest, ExactScratchSizeAndZeroMallocNonThrowingColoring) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t num_cells = 12;
    constexpr std::size_t dofs_per_cell = 3;
    constexpr std::size_t num_dofs = num_cells * 2 + 1;
    std::vector<std::size_t> cell_dofs(num_cells * dofs_per_cell);
    for (std::size_t c = 0; c < num_cells; ++c) {
        cell_dofs[c * 3 + 0] = c * 2;
        cell_dofs[c * 3 + 1] = c * 2 + 1;
        cell_dofs[c * 3 + 2] = c * 2 + 2;
    }
    const MeshCellConnectivity mesh{
        num_cells, dofs_per_cell, std::span<const std::size_t>(cell_dofs)
    };

    const std::size_t total_inc = num_cells * dofs_per_cell;
    const std::size_t exact_scratch =
        keisan::matrix_free::color_entities_exact_scratch_size(num_cells, num_dofs, total_inc);
    EXPECT_EQ(exact_scratch, (num_dofs + 1) + num_dofs + 2 * num_cells + total_inc);
    EXPECT_EQ(keisan::matrix_free::color_entities_exact_scratch_size(0, num_dofs, 0), 0u);
    EXPECT_EQ(keisan::matrix_free::color_entities_exact_scratch_size(
                  std::numeric_limits<std::size_t>::max(), 1, 0), 0u);

    std::vector<std::size_t> ordered(num_cells);
    std::vector<std::size_t> offsets(num_cells + 1);
    std::vector<std::size_t> scratch(exact_scratch);
    std::size_t num_colors = 0;

    // 1 element short must fail cleanly without throwing or allocating.
    {
        ZeroMallocGuard guard("try_color_too_small");
        const auto st = keisan::matrix_free::try_build_cell_coloring(
            mesh, num_dofs, ordered, offsets,
            std::span<std::size_t>(scratch.data(), exact_scratch - 1),
            num_colors
        );
        EXPECT_EQ(st, MatrixFreeStatus::size_too_small);
        EXPECT_EQ(num_colors, 0u);
    }

    // Exact scratch must succeed with strictly zero heap allocations.
    {
        ZeroMallocGuard guard("try_color_exact_span");
        const auto st = keisan::matrix_free::try_build_cell_coloring(
            mesh, num_dofs, ordered, offsets, scratch, num_colors
        );
        EXPECT_EQ(st, MatrixFreeStatus::ok);
    }
    EXPECT_EQ(num_colors, 2u);
    EXPECT_EQ(offsets[0], 0u);
    EXPECT_EQ(offsets[num_colors], num_cells);

    // Compare against WorkspaceArena exact-bytes non-throwing path.
    const std::size_t exact_arena_bytes =
        keisan::matrix_free::color_entities_exact_arena_bytes(num_cells, num_dofs, total_inc);
    keisan::WorkspaceArena arena_exact(exact_arena_bytes);
    keisan::WorkspaceArena arena_tiny(16);
    std::vector<std::size_t> ordered_arena(num_cells);
    std::vector<std::size_t> offsets_arena(num_cells + 1);
    std::size_t num_colors_arena = 0;
    {
        ZeroMallocGuard guard("try_color_exact_arena");
        const auto st_tiny = keisan::matrix_free::try_color_entities_exact(
            num_cells, num_dofs,
            [&](std::size_t c, auto&& emit) noexcept {
                for (std::size_t d : mesh.dofs_of(c)) {
                    emit(d);
                }
            },
            ordered_arena, offsets_arena, arena_tiny, num_colors_arena
        );
        EXPECT_EQ(st_tiny, MatrixFreeStatus::size_too_small);
        EXPECT_EQ(arena_tiny.allocated_bytes(), 0u);

        const auto st_ok = keisan::matrix_free::try_color_entities_exact(
            num_cells, num_dofs,
            [&](std::size_t c, auto&& emit) noexcept {
                for (std::size_t d : mesh.dofs_of(c)) {
                    emit(d);
                }
            },
            ordered_arena, offsets_arena, arena_exact, num_colors_arena
        );
        EXPECT_EQ(st_ok, MatrixFreeStatus::ok);
        EXPECT_EQ(arena_exact.allocated_bytes(), 0u);
    }
    EXPECT_EQ(num_colors_arena, num_colors);
    EXPECT_EQ(ordered_arena, ordered);
    for (std::size_t c = 0; c <= num_colors; ++c) {
        EXPECT_EQ(offsets_arena[c], offsets[c]);
    }

    // Verify conflict-free property.
    const ColorPartitionView view{
        std::span<const std::size_t>(offsets.data(), num_colors + 1),
        std::span<const std::size_t>(ordered.data(), num_cells)
    };
    for (std::size_t c = 0; c < view.num_colors(); ++c) {
        std::set<std::size_t> seen;
        for (std::size_t cid : view.color_entities(c)) {
            for (std::size_t d : mesh.dofs_of(cid)) {
                EXPECT_TRUE(seen.insert(d).second);
            }
        }
    }

    // Out-of-range DoF emission must be rejected (no longer silently skipped).
    std::size_t bad_nc = 0;
    const auto st_bad_dof = keisan::matrix_free::try_color_entities_exact(
        2, 3,
        [](std::size_t /*e*/, auto&& emit) noexcept {
            emit(3); // out of range for num_dofs == 3
        },
        ordered, offsets, scratch, bad_nc
    );
    EXPECT_EQ(st_bad_dof, MatrixFreeStatus::out_of_range);

    // Non-deterministic callback emitting more DoFs on pass 2 must be caught.
    int call_pass = 0;
    const auto st_inconsistent = keisan::matrix_free::try_color_entities_exact(
        1, 2,
        [&](std::size_t /*e*/, auto&& emit) noexcept {
            ++call_pass;
            emit(0);
            if (call_pass >= 2) {
                emit(0);
            }
        },
        ordered, offsets, scratch, bad_nc
    );
    EXPECT_EQ(st_inconsistent, MatrixFreeStatus::out_of_range);

    // Zero DoFs with entities emitting nothing -> 1 color containing all entities.
    std::array<std::size_t, 3> z_ord{};
    std::array<std::size_t, 4> z_off{};
    std::array<std::size_t, 16> z_scr{};
    std::size_t z_nc = 0;
    EXPECT_EQ(keisan::matrix_free::try_color_entities_exact(
                  3, 0, [](std::size_t, auto&&) noexcept {},
                  z_ord, z_off, z_scr, z_nc),
              MatrixFreeStatus::ok);
    EXPECT_EQ(z_nc, 1u);
    EXPECT_EQ(z_off[0], 0u);
    EXPECT_EQ(z_off[1], 3u);

    // Interior & boundary face zero-malloc coloring.
    std::vector<InteriorFaceInfo> ifaces;
    for (std::size_t c = 0; c + 1 < num_cells; ++c) {
        ifaces.push_back({c, c + 1, 1u, 0u, 0u});
    }
    std::vector<BoundaryFaceInfo> bfaces{{0, 0u, 1u}, {num_cells - 1, 1u, 2u}};
    const std::size_t if_scr_sz = keisan::matrix_free::color_entities_exact_scratch_size(
        ifaces.size(), num_dofs, 2u * ifaces.size() * dofs_per_cell
    );
    std::vector<std::size_t> if_ord(ifaces.size()), if_off(ifaces.size() + 1), if_scr(if_scr_sz);
    std::size_t if_nc = 0;
    {
        ZeroMallocGuard guard("try_build_interior_face_coloring");
        EXPECT_EQ(keisan::matrix_free::try_build_interior_face_coloring(
                      mesh, ifaces, num_dofs, if_ord, if_off, if_scr, if_nc, 2u),
                  MatrixFreeStatus::ok);
    }
    EXPECT_GT(if_nc, 0u);
    EXPECT_EQ(if_off[if_nc], ifaces.size());

    // Out-of-range local_face rejected when faces_per_cell > 0.
    std::vector<InteriorFaceInfo> bad_ifaces{{0, 1, 2u, 0u, 0u}};
    EXPECT_EQ(keisan::matrix_free::try_build_interior_face_coloring(
                  mesh, bad_ifaces, num_dofs, if_ord, if_off, if_scr, if_nc, 2u),
              MatrixFreeStatus::out_of_range);

    const std::size_t bf_scr_sz = keisan::matrix_free::color_entities_exact_scratch_size(
        bfaces.size(), num_dofs, bfaces.size() * dofs_per_cell
    );
    std::vector<std::size_t> bf_ord(bfaces.size()), bf_off(bfaces.size() + 1), bf_scr(bf_scr_sz);
    std::size_t bf_nc = 0;
    {
        ZeroMallocGuard guard("try_build_boundary_face_coloring");
        EXPECT_EQ(keisan::matrix_free::try_build_boundary_face_coloring(
                      mesh, bfaces, num_dofs, bf_ord, bf_off, bf_scr, bf_nc, 2u),
                  MatrixFreeStatus::ok);
    }
    EXPECT_EQ(bf_nc, 1u);
}

TEST(MatrixFreeHardeningTest, MatrixFreeLoopNoSilentEmptyArenaAndTryStatus) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t num_cells = 16;
    constexpr std::size_t dofs_per_cell = 2;
    constexpr std::size_t num_dofs = num_cells + 1;
    std::vector<std::size_t> cell_dofs(num_cells * dofs_per_cell);
    for (std::size_t c = 0; c < num_cells; ++c) {
        cell_dofs[c * 2 + 0] = c;
        cell_dofs[c * 2 + 1] = c + 1;
    }
    const MeshCellConnectivity mesh{num_cells, dofs_per_cell, cell_dofs};
    std::vector<InteriorFaceInfo> ifaces;
    for (std::size_t c = 0; c + 1 < num_cells; ++c) {
        ifaces.push_back({c, c + 1, 1u, 0u, 0u});
    }
    std::vector<BoundaryFaceInfo> bfaces{{0, 0u, 1u}, {num_cells - 1, 1u, 2u}};
    const auto cell_colors = keisan::matrix_free::build_cell_coloring(mesh, num_dofs);
    const auto iface_colors = keisan::matrix_free::build_interior_face_coloring(mesh, ifaces, num_dofs, 2u);
    const auto bface_colors = keisan::matrix_free::build_boundary_face_coloring(mesh, bfaces, num_dofs, 2u);

    auto face_map = [](std::uint32_t lf, std::size_t /*fd*/, std::uint32_t /*orient*/) -> std::size_t {
        return static_cast<std::size_t>(lf);
    };

    std::vector<double> src(num_dofs), dst(num_dofs, 0.0), dst_ref(num_dofs, 0.0);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        src[i] = static_cast<double>(i + 1) * 0.25;
    }
    for (std::size_t c = 0; c < num_cells; ++c) {
        dst_ref[c] += 2.0 * src[c] + src[c + 1];
        dst_ref[c + 1] += src[c] + 3.0 * src[c + 1];
    }
    for (const auto& f : ifaces) {
        const std::size_t dm = mesh.dofs_of(f.cell_minus)[f.local_face_minus];
        const std::size_t dp = mesh.dofs_of(f.cell_plus)[f.local_face_plus];
        const double jump = src[dm] - src[dp];
        dst_ref[dm] += 0.25 * jump;
        dst_ref[dp] -= 0.25 * jump;
    }
    for (const auto& bf : bfaces) {
        const std::size_t dm = mesh.dofs_of(bf.cell_minus)[bf.local_face_minus];
        dst_ref[dm] += 0.5 * src[dm];
    }

    constexpr std::size_t W = keisan::matrix_free::default_lane_width<double>();
    auto cell_k = [](std::size_t, std::span<const std::size_t>,
                     EntityBatchView<const double, W> in, EntityBatchView<double, W> out) {
        for (std::size_t l = 0; l < in.active_lanes; ++l) {
            out(0, l) = 2.0 * in(0, l) + in(1, l);
            out(1, l) = in(0, l) + 3.0 * in(1, l);
        }
    };
    auto iface_k = [](std::size_t, std::span<const std::size_t>,
                      EntityBatchView<const double, W> in_m, EntityBatchView<const double, W> in_p,
                      EntityBatchView<double, W> out_m, EntityBatchView<double, W> out_p) {
        for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
            const double jump = in_m(0, l) - in_p(0, l);
            out_m(0, l) = 0.25 * jump;
            out_p(0, l) = -0.25 * jump;
        }
    };
    auto bface_k = [](std::size_t, std::span<const std::size_t>,
                      EntityBatchView<const double, W> in_m, EntityBatchView<double, W> out_m) {
        for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
            out_m(0, l) = 0.5 * in_m(0, l);
        }
    };

    // Scratch-size overflow returns 0.
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    EXPECT_EQ((keisan::matrix_free::cell_loop_scratch_size<double, W>(kMax, 1)), 0u);
    EXPECT_EQ((keisan::matrix_free::face_loop_scratch_size<double, W>(kMax, 1)), 0u);
    EXPECT_EQ((keisan::matrix_free::matrix_free_loop_scratch_size<double, W>(kMax, 1, 1)), 0u);

    // Empty arena MUST NOT silently skip work.
    keisan::WorkspaceArena empty_arena(0);
    std::size_t calls = 0;
    auto counting_cell_k = [&](std::size_t b, std::span<const std::size_t> ids,
                               EntityBatchView<const double, W> in, EntityBatchView<double, W> out) {
        ++calls;
        cell_k(b, ids, in, out);
    };
    {
        ZeroMallocGuard guard("try_matrix_free_empty_arena");
        const auto st = keisan::matrix_free::try_matrix_free_loop<double, W>(
            mesh, cell_colors.view(), ifaces, iface_colors.view(), bfaces, bface_colors.view(),
            1, face_map, src, dst, counting_cell_k, iface_k, bface_k, empty_arena, 2, 2u
        );
        EXPECT_EQ(st, MatrixFreeStatus::size_too_small);
        EXPECT_EQ(calls, 0u);
        EXPECT_EQ(empty_arena.allocated_bytes(), 0u);
    }

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    EXPECT_THROW(
        (keisan::matrix_free::matrix_free_loop<double, W>(
            mesh, cell_colors.view(), ifaces, iface_colors.view(), bfaces, bface_colors.view(),
            1, face_map, src, dst, counting_cell_k, iface_k, bface_k, empty_arena, 2, 2u
        )),
        std::length_error
    );
    EXPECT_EQ(calls, 0u);
#endif

    // Adequate arena: bit-identical across thread counts 1, 2, 4, 8 and zero-malloc (serial).
    const std::size_t need = keisan::matrix_free::matrix_free_loop_scratch_size<double, W>(2, 1, 8);
    keisan::WorkspaceArena arena(need * sizeof(double) + 128);
    std::vector<double> dst_t1(num_dofs, 0.0);
    for (std::size_t threads : {1u, 2u, 4u, 8u}) {
        std::fill(dst.begin(), dst.end(), 0.0);
        const auto st = keisan::matrix_free::try_matrix_free_loop<double, W>(
            mesh, cell_colors.view(), ifaces, iface_colors.view(), bfaces, bface_colors.view(),
            1, face_map, src, dst, cell_k, iface_k, bface_k, arena, threads, 2u
        );
        EXPECT_EQ(st, MatrixFreeStatus::ok);
        EXPECT_EQ(arena.allocated_bytes(), 0u);
        if (threads == 1u) {
            dst_t1 = dst;
            for (std::size_t i = 0; i < num_dofs; ++i) {
                EXPECT_NEAR(dst[i], dst_ref[i], 1e-12);
            }
        } else {
            for (std::size_t i = 0; i < num_dofs; ++i) {
                EXPECT_DOUBLE_EQ(dst[i], dst_t1[i]) << "threads=" << threads << " dof=" << i;
            }
        }
    }

    // Strict zero-malloc check on single-threaded try_matrix_free_loop.
    std::fill(dst.begin(), dst.end(), 0.0);
    {
        ZeroMallocGuard guard("try_matrix_free_serial");
        const auto st = keisan::matrix_free::try_matrix_free_loop<double, W>(
            mesh, cell_colors.view(), ifaces, iface_colors.view(), bfaces, bface_colors.view(),
            1, face_map, src, dst, cell_k, iface_k, bface_k, arena, 1, 2u
        );
        EXPECT_EQ(st, MatrixFreeStatus::ok);
    }

    // Bad local_face in try_matrix_free_loop rejected before any partial write.
    std::vector<InteriorFaceInfo> bad_ifaces = ifaces;
    bad_ifaces[0].local_face_minus = 5u;
    std::fill(dst.begin(), dst.end(), 0.0);
    EXPECT_EQ(
        (keisan::matrix_free::try_matrix_free_loop<double, W>(
            mesh, cell_colors.view(), bad_ifaces, iface_colors.view(), bfaces, bface_colors.view(),
            1, face_map, src, dst, cell_k, iface_k, bface_k, arena, 2, 2u
        )),
        MatrixFreeStatus::out_of_range
    );
    for (double v : dst) {
        EXPECT_DOUBLE_EQ(v, 0.0);
    }
}

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
TEST(MatrixFreeHardeningTest, BatchAndColoringRejectInvalidBounds) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t W = 4;
    std::vector<std::size_t> cell_dofs{0, 1, 1, 2};
    const MeshCellConnectivity mesh{2, 2, cell_dofs};
    std::vector<double> global{1.0, 2.0, 3.0};
    std::array<double, 2 * W> buf{};
    EntityBatchView<double, W> batch{buf.data(), 2, 1};
    EntityBatchView<const double, W> cbatch{buf.data(), 2, 1};

    // Out-of-range cell_id
    std::array<std::size_t, 1> bad_cid{2};
    EXPECT_THROW(
        keisan::matrix_free::gather_cell_batch(
            mesh, std::span<const std::size_t>(bad_cid), std::span<const double>(global), batch),
        std::out_of_range
    );
    EXPECT_THROW(
        keisan::matrix_free::scatter_add_cell_batch(
            mesh, std::span<const std::size_t>(bad_cid), cbatch, std::span<double>(global)),
        std::out_of_range
    );

    // Out-of-range global DoF
    std::vector<double> short_global{1.0, 2.0};
    std::array<std::size_t, 1> ok_cid{1};
    EXPECT_THROW(
        keisan::matrix_free::gather_cell_batch(
            mesh, std::span<const std::size_t>(ok_cid), std::span<const double>(short_global), batch),
        std::out_of_range
    );
    EXPECT_THROW(
        keisan::matrix_free::scatter_add_cell_batch(
            mesh, std::span<const std::size_t>(ok_cid), cbatch, std::span<double>(short_global)),
        std::out_of_range
    );

    // Active lanes exceeding LaneWidth
    std::array<std::size_t, 5> too_many{0, 0, 0, 0, 0};
    EXPECT_THROW(
        keisan::matrix_free::gather_cell_batch(
            mesh, std::span<const std::size_t>(too_many), std::span<const double>(global), batch),
        std::out_of_range
    );

    // Face side: out-of-range local_face and bad face_to_cell_dof result.
    std::array<std::uint32_t, 1> bad_lf{2u};
    std::array<std::uint32_t, 1> ok_lf{0u};
    std::array<std::uint32_t, 1> ok_or{0u};
    auto ok_map = [](std::uint32_t lf, std::size_t, std::uint32_t) -> std::size_t { return lf; };
    auto bad_map = [](std::uint32_t, std::size_t, std::uint32_t) -> std::size_t { return 99u; };
    EXPECT_THROW(
        keisan::matrix_free::gather_face_side_batch(
            mesh,
            std::span<const std::size_t>(ok_cid),
            std::span<const std::uint32_t>(bad_lf),
            std::span<const std::uint32_t>(ok_or),
            1, ok_map, std::span<const double>(global), batch, 2u),
        std::out_of_range
    );
    EXPECT_THROW(
        keisan::matrix_free::scatter_add_face_side_batch(
            mesh,
            std::span<const std::size_t>(ok_cid),
            std::span<const std::uint32_t>(ok_lf),
            std::span<const std::uint32_t>(ok_or),
            1, bad_map, cbatch, std::span<double>(global), 2u),
        std::out_of_range
    );

    // Owning coloring rejects bad cell_dofs.
    std::vector<std::size_t> bad_dofs{0, 99, 1, 2};
    const MeshCellConnectivity bad_mesh{2, 2, bad_dofs};
    EXPECT_THROW((void)keisan::matrix_free::build_cell_coloring(bad_mesh, 3), std::out_of_range);
}
#endif

TEST(MatrixFreeHardeningTest, ColoredParallelScatterAddDifferentialAndZeroMalloc) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t num_dst = 64;
    constexpr std::size_t num_entities = 512;

    std::vector<double> src_d(num_entities);
    std::vector<float> src_f(num_entities);
    std::vector<std::size_t> indices_u(num_entities);
    std::vector<int> indices_s(num_entities);
    for (std::size_t e = 0; e < num_entities; ++e) {
        const std::size_t target = (e * 17u + 3u) % num_dst;
        indices_u[e] = target;
        indices_s[e] = static_cast<int>(target);
        src_d[e] = static_cast<double>(e + 1) * 0.125 - 10.0;
        src_f[e] = static_cast<float>(src_d[e]);
    }

    // Build a conflict-free coloring where each entity maps to its single target DoF.
    const std::size_t scr_sz = keisan::matrix_free::color_entities_exact_scratch_size(
        num_entities, num_dst, num_entities
    );
    std::vector<std::size_t> ord(num_entities), off(num_entities + 1), scr(scr_sz);
    std::size_t nc = 0;
    ASSERT_EQ(keisan::matrix_free::try_color_entities_exact(
                  num_entities, num_dst,
                  [&](std::size_t e, auto&& emit) noexcept { emit(indices_u[e]); },
                  ord, off, scr, nc),
              MatrixFreeStatus::ok);
    const ColorPartitionView colors{
        std::span<const std::size_t>(off.data(), nc + 1),
        std::span<const std::size_t>(ord.data(), num_entities)
    };

    // Double reference via serial scatter_add in the exact color order.
    std::vector<double> dst_ref(num_dst, 1.5);
    for (std::size_t c = 0; c < colors.num_colors(); ++c) {
        for (std::size_t e : colors.color_entities(c)) {
            dst_ref[indices_u[e]] += src_d[e];
        }
    }

    // Differential against plain serial keisan::scatter_add too (within FP tolerance).
    std::vector<double> dst_plain(num_dst, 1.5);
    keisan::scatter_add(
        std::span<double>(dst_plain),
        std::span<const double>(src_d),
        std::span<const std::size_t>(indices_u)
    );

    // Warm up OpenMP pool once before ZeroMallocGuard on parallel path.
    std::vector<double> dst(num_dst, 1.5);
    keisan::scatter_add(
        std::span<double>(dst),
        std::span<const double>(src_d),
        std::span<const std::size_t>(indices_u),
        colors, 4
    );

    // Exact bit-identical match across max_threads = 0, 1, 2, 4, 8.
    for (std::size_t t : {0u, 1u, 2u, 4u, 8u}) {
        std::fill(dst.begin(), dst.end(), 1.5);
        keisan::scatter_add(
            std::span<double>(dst),
            std::span<const double>(src_d),
            std::span<const std::size_t>(indices_u),
            colors, t
        );
        for (std::size_t i = 0; i < num_dst; ++i) {
            EXPECT_DOUBLE_EQ(dst[i], dst_ref[i]) << "threads=" << t << " i=" << i;
            EXPECT_NEAR(dst[i], dst_plain[i], 1e-11) << "threads=" << t << " i=" << i;
        }
    }

    // Strict zero-malloc check on single-threaded colored scatter_add.
    std::fill(dst.begin(), dst.end(), 1.5);
    {
        ZeroMallocGuard guard("colored_scatter_add_serial");
        keisan::scatter_add(
            std::span<double>(dst),
            std::span<const double>(src_d),
            std::span<const std::size_t>(indices_u),
            colors, 1
        );
    }

    // Mixed types (float src -> double dst) with signed int indices.
    std::vector<double> dst_mixed_ref(num_dst, 0.0);
    for (std::size_t c = 0; c < colors.num_colors(); ++c) {
        for (std::size_t e : colors.color_entities(c)) {
            dst_mixed_ref[static_cast<std::size_t>(indices_s[e])] += static_cast<double>(src_f[e]);
        }
    }
    std::vector<double> dst_mixed(num_dst, 0.0);
    keisan::scatter_add(
        std::span<double>(dst_mixed),
        std::span<const float>(src_f),
        std::span<const int>(indices_s),
        colors, 4
    );
    for (std::size_t i = 0; i < num_dst; ++i) {
        EXPECT_DOUBLE_EQ(dst_mixed[i], dst_mixed_ref[i]);
    }

    // Aliasing fallback: src == dst (using permutation indices so each color is still conflict-free).
    std::vector<double> alias_buf(num_dst);
    std::vector<std::size_t> rev_idx(num_dst);
    for (std::size_t i = 0; i < num_dst; ++i) {
        alias_buf[i] = static_cast<double>(i + 1);
        rev_idx[i] = num_dst - 1 - i;
    }
    std::vector<std::size_t> p_ord(num_dst), p_off(2);
    for (std::size_t i = 0; i < num_dst; ++i) {
        p_ord[i] = i;
    }
    p_off[0] = 0;
    p_off[1] = num_dst;
    const ColorPartitionView perm_colors{p_off, p_ord};
    std::vector<double> alias_ref = alias_buf;
    keisan::scatter_add(alias_ref.data(), alias_ref.data(), rev_idx.data(), num_dst);
    keisan::scatter_add(
        std::span<double>(alias_buf),
        std::span<const double>(alias_buf),
        std::span<const std::size_t>(rev_idx),
        perm_colors, 4
    );
    for (std::size_t i = 0; i < num_dst; ++i) {
        EXPECT_DOUBLE_EQ(alias_buf[i], alias_ref[i]);
    }

    // Empty src / empty colors edge cases.
    std::vector<double> empty_d;
    std::vector<std::size_t> empty_i;
    const ColorPartitionView empty_c{};
    keisan::scatter_add(std::span<double>(dst), std::span<const double>(empty_d),
                        std::span<const std::size_t>(empty_i), empty_c, 4);
    keisan::scatter_add(std::span<double>(dst), std::span<const double>(src_d),
                        std::span<const std::size_t>(indices_u), empty_c, 4);

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    // Invalid color_offsets (non-monotonic) and OOB entity ID.
    std::array<std::size_t, 3> bad_off{0, 2, 1};
    const ColorPartitionView bad_cv1{bad_off, ord};
    EXPECT_THROW(
        keisan::scatter_add(std::span<double>(dst), std::span<const double>(src_d),
                            std::span<const std::size_t>(indices_u), bad_cv1, 2),
        std::out_of_range
    );
    std::array<std::size_t, 2> bad_ord{0, num_entities};
    std::array<std::size_t, 2> ok_off2{0, 2};
    const ColorPartitionView bad_cv2{ok_off2, bad_ord};
    EXPECT_THROW(
        keisan::scatter_add(std::span<double>(dst), std::span<const double>(src_d),
                            std::span<const std::size_t>(indices_u), bad_cv2, 2),
        std::out_of_range
    );
#endif
}

TEST(MatrixFreeHardeningTest, MultiThreadedTSanStressMatrixFreeAndScatterAdd) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t num_cells = 256;
    constexpr std::size_t dofs_per_cell = 4;
    constexpr std::size_t num_dofs = num_cells * 2 + 2;
    std::vector<std::size_t> cell_dofs(num_cells * dofs_per_cell);
    for (std::size_t c = 0; c < num_cells; ++c) {
        for (std::size_t d = 0; d < dofs_per_cell; ++d) {
            cell_dofs[c * dofs_per_cell + d] = c * 2 + d;
        }
    }
    const MeshCellConnectivity mesh{num_cells, dofs_per_cell, cell_dofs};
    std::vector<InteriorFaceInfo> ifaces;
    for (std::size_t c = 0; c + 1 < num_cells; ++c) {
        ifaces.push_back({c, c + 1, 1u, 0u, static_cast<std::uint32_t>(c & 1u)});
    }
    std::vector<BoundaryFaceInfo> bfaces{{0, 0u, 1u}, {num_cells - 1, 1u, 2u}};
    const auto cell_colors = keisan::matrix_free::build_cell_coloring(mesh, num_dofs);
    const auto iface_colors = keisan::matrix_free::build_interior_face_coloring(mesh, ifaces, num_dofs, 2u);
    const auto bface_colors = keisan::matrix_free::build_boundary_face_coloring(mesh, bfaces, num_dofs, 2u);

    auto face_map = [](std::uint32_t lf, std::size_t fd, std::uint32_t orient) -> std::size_t {
        const std::size_t pos = (orient == 0u) ? fd : (1u - fd);
        return static_cast<std::size_t>(lf) * 2u + pos;
    };

    std::vector<double> src(num_dofs), dst_ser(num_dofs, 0.0), dst_par(num_dofs, 0.0);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        src[i] = static_cast<double>((i * 7u) % 29u) * 0.5 - 3.0;
    }

    constexpr std::size_t W = keisan::matrix_free::default_lane_width<double>();
    constexpr std::size_t threads = 8;
    const std::size_t need = keisan::matrix_free::matrix_free_loop_scratch_size<double, W>(4, 2, threads);
    keisan::WorkspaceArena arena(need * sizeof(double) + 128);

    auto cell_k = [](std::size_t, std::span<const std::size_t>,
                     EntityBatchView<const double, W> in, EntityBatchView<double, W> out) {
        for (std::size_t ld = 0; ld < 4; ++ld) {
            for (std::size_t l = 0; l < in.active_lanes; ++l) {
                out(ld, l) = static_cast<double>(ld + 1) * in(ld, l) + 0.5 * in((ld + 1) % 4, l);
            }
        }
    };
    auto iface_k = [](std::size_t, std::span<const std::size_t>,
                      EntityBatchView<const double, W> in_m, EntityBatchView<const double, W> in_p,
                      EntityBatchView<double, W> out_m, EntityBatchView<double, W> out_p) {
        for (std::size_t fd = 0; fd < 2; ++fd) {
            for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                const double j = in_m(fd, l) - in_p(fd, l);
                out_m(fd, l) = 0.25 * j;
                out_p(fd, l) = -0.25 * j;
            }
        }
    };
    auto bface_k = [](std::size_t, std::span<const std::size_t>,
                      EntityBatchView<const double, W> in_m, EntityBatchView<double, W> out_m) {
        for (std::size_t fd = 0; fd < 2; ++fd) {
            for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                out_m(fd, l) = 0.125 * in_m(fd, l);
            }
        }
    };

    ASSERT_EQ((keisan::matrix_free::try_matrix_free_loop<double, W>(
                   mesh, cell_colors.view(), ifaces, iface_colors.view(), bfaces, bface_colors.view(),
                   2, face_map, src, dst_ser, cell_k, iface_k, bface_k, arena, 1, 2u)),
              MatrixFreeStatus::ok);
    ASSERT_EQ((keisan::matrix_free::try_matrix_free_loop<double, W>(
                   mesh, cell_colors.view(), ifaces, iface_colors.view(), bfaces, bface_colors.view(),
                   2, face_map, src, dst_par, cell_k, iface_k, bface_k, arena, threads, 2u)),
              MatrixFreeStatus::ok);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        EXPECT_DOUBLE_EQ(dst_par[i], dst_ser[i]) << "dof=" << i;
    }

    // Large colored parallel scatter_add race-freedom test.
    constexpr std::size_t N_ENT = 1024;
    constexpr std::size_t N_DST = 128;
    std::vector<double> vals(N_ENT);
    std::vector<std::size_t> idx(N_ENT);
    for (std::size_t e = 0; e < N_ENT; ++e) {
        vals[e] = static_cast<double>(e) * 0.25;
        idx[e] = (e * 13u + 5u) % N_DST;
    }
    const std::size_t cscr = keisan::matrix_free::color_entities_exact_scratch_size(N_ENT, N_DST, N_ENT);
    std::vector<std::size_t> ord(N_ENT), off(N_ENT + 1), scr(cscr);
    std::size_t nc = 0;
    ASSERT_EQ(keisan::matrix_free::try_color_entities_exact(
                  N_ENT, N_DST, [&](std::size_t e, auto&& emit) noexcept { emit(idx[e]); },
                  ord, off, scr, nc),
              MatrixFreeStatus::ok);
    const ColorPartitionView cv{
        std::span<const std::size_t>(off.data(), nc + 1),
        std::span<const std::size_t>(ord.data(), N_ENT)
    };
    std::vector<double> sa_ser(N_DST, 0.0), sa_par(N_DST, 0.0);
    keisan::scatter_add(std::span<double>(sa_ser), std::span<const double>(vals),
                        std::span<const std::size_t>(idx), cv, 1);
    keisan::scatter_add(std::span<double>(sa_par), std::span<const double>(vals),
                        std::span<const std::size_t>(idx), cv, threads);
    for (std::size_t i = 0; i < N_DST; ++i) {
        EXPECT_DOUBLE_EQ(sa_par[i], sa_ser[i]) << "dst=" << i;
    }
}

} // namespace
