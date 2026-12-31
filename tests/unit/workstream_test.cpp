#include <gtest/gtest.h>
#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/matrix_free.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using keisan::matrix_free::MatrixFreeStatus;
using keisan::matrix_free::MeshCellConnectivity;
using keisan::matrix_free::workstream_default_ring_slots;
using keisan::matrix_free::workstream_loop;
using keisan::matrix_free::workstream_loop_arena_bytes;
using keisan::matrix_free::workstream_loop_scratch_size;
using keisan::matrix_free::try_workstream_loop;
using keisan::matrix_free::try_workstream_loop_scratch_size;

using keisan::matrix_free::detail::WorkStreamLayout;
using keisan::matrix_free::detail::check_workstream_scratch_capacity;
using keisan::matrix_free::detail::compute_workstream_arena_bytes_checked;
using keisan::matrix_free::detail::compute_workstream_batch_range_checked;
using keisan::matrix_free::detail::compute_workstream_layout_checked;
using keisan::matrix_free::detail::compute_workstream_ring_slot_checked;
using keisan::matrix_free::detail::compute_workstream_slot_offset_checked;
using keisan::matrix_free::detail::compute_workstream_window_checked;
using keisan::matrix_free::detail::compute_workstream_window_step_checked;
using keisan::matrix_free::detail::workstream_ring_slot_offset_unchecked;

TEST(WorkStreamTest, ScratchSizingAndLeafChecksHandleOverflowAndEdgeCases) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    EXPECT_EQ(workstream_default_ring_slots(0), 1u);
    EXPECT_EQ(workstream_default_ring_slots(1), 1u);
    EXPECT_EQ(workstream_default_ring_slots(8), 8u);

    // Public scratch sizing helpers.
    EXPECT_EQ((workstream_loop_scratch_size<double>(16, 4)), 64u);
    EXPECT_EQ((workstream_loop_scratch_size<double>(0, 4)), 0u);
    EXPECT_EQ((workstream_loop_scratch_size<double>(16, 0)), 0u);
    EXPECT_EQ((workstream_loop_scratch_size<double>(kMax, 2)), 0u);
    EXPECT_EQ((workstream_loop_scratch_size<double>(2, kMax)), 0u);

    std::size_t checked_elems = 99;
    EXPECT_EQ(try_workstream_loop_scratch_size(0, 4, checked_elems), MatrixFreeStatus::ok);
    EXPECT_EQ(checked_elems, 0u);
    EXPECT_EQ(try_workstream_loop_scratch_size(16, 0, checked_elems), MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(checked_elems, 0u);
    EXPECT_EQ(try_workstream_loop_scratch_size(kMax, 2, checked_elems), MatrixFreeStatus::overflow);
    EXPECT_EQ(checked_elems, 0u);
    EXPECT_EQ(try_workstream_loop_scratch_size(16, 5, checked_elems), MatrixFreeStatus::ok);
    EXPECT_EQ(checked_elems, 80u);

    // Arena byte sizing includes slack and checks overflow.
    EXPECT_EQ((workstream_loop_arena_bytes<double>(10, 4)), 40u * sizeof(double) + 64u);
    EXPECT_EQ((workstream_loop_arena_bytes<double>(10, 0)), 0u);
    EXPECT_EQ((workstream_loop_arena_bytes<double>(kMax / 4u, 2)), 0u);
    std::size_t arena_bytes = 99;
    EXPECT_EQ(compute_workstream_arena_bytes_checked(10, 4, 0, 64, arena_bytes),
              MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(arena_bytes, 0u);
    EXPECT_EQ(compute_workstream_arena_bytes_checked(10, 4, sizeof(double), kMax, arena_bytes),
              MatrixFreeStatus::overflow);
    EXPECT_EQ(arena_bytes, 0u);

    // Layout and capacity checks.
    WorkStreamLayout layout{};
    EXPECT_EQ(compute_workstream_layout_checked(10, 4, 3, 8, layout), MatrixFreeStatus::ok);
    EXPECT_EQ(layout.num_entities, 10u);
    EXPECT_EQ(layout.batch_size, 4u);
    EXPECT_EQ(layout.num_batches, 3u);
    EXPECT_EQ(layout.ring_slots, 3u);
    EXPECT_EQ(layout.slot_elems, 8u);
    EXPECT_EQ(layout.total_elems, 24u);

    EXPECT_EQ(compute_workstream_layout_checked(10, 0, 3, 8, layout), MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(compute_workstream_layout_checked(10, 4, 0, 8, layout), MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(compute_workstream_layout_checked(10, 4, kMax, 2, layout), MatrixFreeStatus::overflow);

    std::size_t total_elems = 0;
    EXPECT_EQ(check_workstream_scratch_capacity(24, 8, 3, total_elems), MatrixFreeStatus::ok);
    EXPECT_EQ(total_elems, 24u);
    EXPECT_EQ(check_workstream_scratch_capacity(23, 8, 3, total_elems), MatrixFreeStatus::size_too_small);
    EXPECT_EQ(total_elems, 24u);
    EXPECT_EQ(check_workstream_scratch_capacity(kMax, kMax, 2, total_elems), MatrixFreeStatus::overflow);
    EXPECT_EQ(total_elems, 0u);

    // Window active count and overflow-safe stepping.
    std::size_t active = 0;
    EXPECT_EQ(compute_workstream_window_checked(0, 10, 4, active), MatrixFreeStatus::ok);
    EXPECT_EQ(active, 4u);
    EXPECT_EQ(compute_workstream_window_checked(8, 10, 4, active), MatrixFreeStatus::ok);
    EXPECT_EQ(active, 2u);
    EXPECT_EQ(compute_workstream_window_checked(10, 10, 4, active), MatrixFreeStatus::ok);
    EXPECT_EQ(active, 0u);
    EXPECT_EQ(compute_workstream_window_checked(0, 10, 0, active), MatrixFreeStatus::invalid_dimension);

    std::size_t next_base = 0;
    EXPECT_EQ(compute_workstream_window_step_checked(0, 10, 4, next_base), MatrixFreeStatus::ok);
    EXPECT_EQ(next_base, 4u);
    EXPECT_EQ(compute_workstream_window_step_checked(8, 10, 4, next_base), MatrixFreeStatus::ok);
    EXPECT_EQ(next_base, 10u);
    EXPECT_EQ(compute_workstream_window_step_checked(kMax - 1u, kMax, 4, next_base), MatrixFreeStatus::ok);
    EXPECT_EQ(next_base, kMax);
    EXPECT_EQ(compute_workstream_window_step_checked(0, 10, 0, next_base), MatrixFreeStatus::invalid_dimension);

    // Batch range bounds and overflow.
    std::size_t begin = 0;
    std::size_t end = 0;
    EXPECT_EQ(compute_workstream_batch_range_checked(0, 10, 4, begin, end), MatrixFreeStatus::ok);
    EXPECT_EQ(begin, 0u);
    EXPECT_EQ(end, 4u);
    EXPECT_EQ(compute_workstream_batch_range_checked(2, 10, 4, begin, end), MatrixFreeStatus::ok);
    EXPECT_EQ(begin, 8u);
    EXPECT_EQ(end, 10u);
    EXPECT_EQ(compute_workstream_batch_range_checked(3, 10, 4, begin, end), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(compute_workstream_batch_range_checked(kMax, 10, 2, begin, end), MatrixFreeStatus::overflow);
    EXPECT_EQ(compute_workstream_batch_range_checked(0, 10, 0, begin, end), MatrixFreeStatus::invalid_dimension);

    // Ring slot indexing and offset checks.
    std::size_t slot = 0;
    std::size_t off = 0;
    EXPECT_EQ(compute_workstream_ring_slot_checked(7, 3, slot), MatrixFreeStatus::ok);
    EXPECT_EQ(slot, 1u);
    EXPECT_EQ(compute_workstream_ring_slot_checked(7, 0, slot), MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(compute_workstream_slot_offset_checked(7, 3, 5, 15, slot, off), MatrixFreeStatus::ok);
    EXPECT_EQ(slot, 1u);
    EXPECT_EQ(off, 5u);
    EXPECT_EQ(compute_workstream_slot_offset_checked(2, 3, 5, 14, slot, off), MatrixFreeStatus::size_too_small);
    EXPECT_EQ(compute_workstream_slot_offset_checked(1, 3, kMax, kMax, slot, off), MatrixFreeStatus::overflow);
    EXPECT_EQ(compute_workstream_slot_offset_checked(0, 3, 0, 0, slot, off), MatrixFreeStatus::ok);
    EXPECT_EQ(off, 0u);
    EXPECT_EQ(workstream_ring_slot_offset_unchecked(6, 2, 3, 5), 10u);
}

TEST(WorkStreamTest, RejectsInvalidAndInsufficientScratchWithoutPartialExecution) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t num_entities = 20;
    constexpr std::size_t batch_size = 4;
    constexpr std::size_t slot_elems = 8;
    constexpr std::size_t ring_slots = 4;
    const std::size_t need = workstream_loop_scratch_size<double>(slot_elems, ring_slots);
    ASSERT_EQ(need, 32u);

    std::size_t worker_calls = 0;
    std::size_t copier_calls = 0;
    auto worker = [&](std::size_t, std::size_t, std::size_t, std::span<double>) { ++worker_calls; };
    auto copier = [&](std::size_t, std::size_t, std::size_t, std::span<const double>) { ++copier_calls; };

    std::vector<double> short_buf(need - 1, 0.0);
    std::vector<double> ok_buf(need, 0.0);
    keisan::WorkspaceArena empty_arena(0);
    keisan::WorkspaceArena small_arena(need * sizeof(double) - 1);

    {
        ZeroMallocGuard guard("try_workstream_invalid_and_short");
        EXPECT_EQ(try_workstream_loop<double>(
                      num_entities, 0, slot_elems, ring_slots, worker, copier, ok_buf, 2),
                  MatrixFreeStatus::invalid_dimension);
        EXPECT_EQ(try_workstream_loop<double>(
                      num_entities, batch_size, slot_elems, 0, worker, copier, ok_buf, 2),
                  MatrixFreeStatus::invalid_dimension);
        EXPECT_EQ(try_workstream_loop<double>(
                      num_entities, batch_size, std::numeric_limits<std::size_t>::max(), 2,
                      worker, copier, ok_buf, 2),
                  MatrixFreeStatus::overflow);
        EXPECT_EQ(try_workstream_loop<double>(
                      num_entities, batch_size, slot_elems, ring_slots, worker, copier,
                      std::span<double>(short_buf), 2),
                  MatrixFreeStatus::size_too_small);
        EXPECT_EQ(try_workstream_loop<double>(
                      num_entities, batch_size, slot_elems, ring_slots, worker, copier,
                      empty_arena, 2),
                  MatrixFreeStatus::size_too_small);
        EXPECT_EQ(empty_arena.allocated_bytes(), 0u);
        EXPECT_EQ(try_workstream_loop<double>(
                      num_entities, batch_size, slot_elems, ring_slots, worker, copier,
                      small_arena, 2),
                  MatrixFreeStatus::size_too_small);
        EXPECT_EQ(small_arena.allocated_bytes(), 0u);
    }
    EXPECT_EQ(worker_calls, 0u);
    EXPECT_EQ(copier_calls, 0u);

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    EXPECT_THROW(
        workstream_loop<double>(
            num_entities, batch_size, slot_elems, ring_slots, worker, copier,
            std::span<double>(short_buf), 2),
        std::invalid_argument
    );
    EXPECT_THROW(
        workstream_loop<double>(
            num_entities, batch_size, slot_elems, ring_slots, worker, copier,
            empty_arena, 2),
        std::invalid_argument
    );
    EXPECT_THROW(
        workstream_loop<double>(
            num_entities, batch_size, std::numeric_limits<std::size_t>::max(), 2,
            worker, copier, ok_buf, 2),
        std::length_error
    );
    EXPECT_EQ(worker_calls, 0u);
    EXPECT_EQ(copier_calls, 0u);
#endif
}

TEST(WorkStreamTest, EmptyEntitiesAndZeroSlotElemsEdgeCases) {
    KEISAN_CONTRACT("matrix_free.checks");
    std::size_t worker_calls = 0;
    std::size_t copier_calls = 0;

    // Empty entities: valid scratch -> ok, zero callbacks.
#if defined(_OPENMP)
    int warmup_sum = 0;
    #pragma omp parallel reduction(+:warmup_sum)
    { warmup_sum += 1; }
    (void)warmup_sum;
#endif
    std::array<double, 8> buf{};
    {
        ZeroMallocGuard guard("workstream_empty_entities");
        EXPECT_EQ(try_workstream_loop<double>(
                      0, 4, 2, 4,
                      [&](std::size_t, std::size_t, std::size_t, std::span<double>) { ++worker_calls; },
                      [&](std::size_t, std::size_t, std::size_t, std::span<const double>) { ++copier_calls; },
                      buf, 4),
                  MatrixFreeStatus::ok);
    }
    EXPECT_EQ(worker_calls, 0u);
    EXPECT_EQ(copier_calls, 0u);

    // Zero slot_elems: empty scratch span and empty arena both succeed.
    keisan::WorkspaceArena empty_arena(0);
    std::vector<std::size_t> seen_batches;
    seen_batches.reserve(4);
    std::array<unsigned char, 4> worker_empty_ok{};
    {
        ZeroMallocGuard guard("workstream_zero_slot_elems");
        EXPECT_EQ(try_workstream_loop<double>(
                      10, 3, 0, 2,
                      [&](std::size_t b, std::size_t, std::size_t, std::span<double> slot) {
                          worker_empty_ok[b] = slot.empty() ? 1u : 0u;
                      },
                      [&](std::size_t b, std::size_t, std::size_t, std::span<const double> slot) {
                          EXPECT_EQ(worker_empty_ok[b], 1u);
                          EXPECT_TRUE(slot.empty());
                          seen_batches.push_back(b);
                      },
                      empty_arena, 2),
                  MatrixFreeStatus::ok);
    }
    const std::vector<std::size_t> expected_batches{0u, 1u, 2u, 3u};
    EXPECT_EQ(seen_batches, expected_batches);
    EXPECT_EQ(empty_arena.allocated_bytes(), 0u);
}

TEST(WorkStreamTest, BitIdenticalNonColoredMatrixFreeAssemblyAndReduction) {
    KEISAN_CONTRACT("matrix_free.checks");
    // 1D P1 FEM mesh (shared DoFs between neighboring cells — intentionally uncolored).
    constexpr std::size_t num_cells = 137;
    constexpr std::size_t dofs_per_cell = 3;
    constexpr std::size_t num_dofs = num_cells * 2u + 1u;
    std::vector<std::size_t> cell_dofs(num_cells * dofs_per_cell);
    for (std::size_t c = 0; c < num_cells; ++c) {
        cell_dofs[c * 3u + 0u] = c * 2u;
        cell_dofs[c * 3u + 1u] = c * 2u + 1u;
        cell_dofs[c * 3u + 2u] = c * 2u + 2u;
    }
    const MeshCellConnectivity mesh{num_cells, dofs_per_cell, cell_dofs};

    std::vector<double> src(num_dofs);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        src[i] = static_cast<double>((i * 17u) % 31u) * 0.125 - 1.75;
    }

    constexpr std::size_t batch_size = 5;
    constexpr std::size_t slot_elems = batch_size * dofs_per_cell + 1u; // +1 for batch energy reduction

    // Serial reference in exact ascending batch order.
    std::vector<double> dst_ref(num_dofs, 0.0);
    double energy_ref = 0.0;
    const std::size_t num_batches = 1u + ((num_cells - 1u) / batch_size);
    for (std::size_t b = 0; b < num_batches; ++b) {
        const std::size_t begin = b * batch_size;
        const std::size_t end = std::min(begin + batch_size, num_cells);
        double batch_energy = 0.0;
        for (std::size_t c = begin; c < end; ++c) {
            const auto dofs = mesh.dofs_of(c);
            const double u0 = src[dofs[0]];
            const double u1 = src[dofs[1]];
            const double u2 = src[dofs[2]];
            const double r0 = 2.0 * u0 + 0.5 * u1 - 0.25 * u2;
            const double r1 = 0.5 * u0 + 3.0 * u1 + 0.5 * u2;
            const double r2 = -0.25 * u0 + 0.5 * u1 + 2.5 * u2;
            dst_ref[dofs[0]] += r0;
            dst_ref[dofs[1]] += r1;
            dst_ref[dofs[2]] += r2;
            batch_energy += u0 * r0 + u1 * r1 + u2 * r2;
        }
        energy_ref += batch_energy;
    }

    // Verify bit-identical results across thread counts {1, 2, 4, 8} AND ring sizes {1, 3, 4, 6, 8}.
    std::vector<double> dst(num_dofs, 0.0);
    std::vector<std::size_t> copier_order;
    copier_order.reserve(num_batches);
    std::vector<unsigned char> batch_zero_ok(num_batches, 0u);

    for (std::size_t ring_slots : {1u, 3u, 4u, 6u, 8u}) {
        const std::size_t need = workstream_loop_scratch_size<double>(slot_elems, ring_slots);
        // Pre-poison scratch to verify zero-initialization before every worker call.
        std::vector<double> scratch(need, 12345.6789);
        const std::size_t arena_bytes = workstream_loop_arena_bytes<double>(slot_elems, ring_slots);
        keisan::WorkspaceArena arena(arena_bytes);

        for (std::size_t threads : {1u, 2u, 4u, 8u}) {
            std::fill(dst.begin(), dst.end(), 0.0);
            std::fill(batch_zero_ok.begin(), batch_zero_ok.end(), 0u);
            double energy = 0.0;
            copier_order.clear();

            auto worker = [&](std::size_t b, std::size_t begin, std::size_t end,
                              std::span<double> slot) {
                // Record zero-init check per distinct batch index (no gtest calls in OMP region).
                unsigned char all_zero = 1u;
                for (double v : slot) {
                    if (v != 0.0) {
                        all_zero = 0u;
                    }
                }
                batch_zero_ok[b] = all_zero;
                double batch_energy = 0.0;
                for (std::size_t c = begin; c < end; ++c) {
                    const std::size_t local = c - begin;
                    const auto dofs = mesh.dofs_of(c);
                    const double u0 = src[dofs[0]];
                    const double u1 = src[dofs[1]];
                    const double u2 = src[dofs[2]];
                    const double r0 = 2.0 * u0 + 0.5 * u1 - 0.25 * u2;
                    const double r1 = 0.5 * u0 + 3.0 * u1 + 0.5 * u2;
                    const double r2 = -0.25 * u0 + 0.5 * u1 + 2.5 * u2;
                    slot[local * dofs_per_cell + 0u] += r0;
                    slot[local * dofs_per_cell + 1u] += r1;
                    slot[local * dofs_per_cell + 2u] += r2;
                    batch_energy += u0 * r0 + u1 * r1 + u2 * r2;
                }
                slot[batch_size * dofs_per_cell] = batch_energy;
            };

            auto copier = [&](std::size_t b, std::size_t begin, std::size_t end,
                              std::span<const double> slot) {
                EXPECT_EQ(batch_zero_ok[b], 1u)
                    << "ring=" << ring_slots << " threads=" << threads << " batch=" << b;
                copier_order.push_back(b);
                for (std::size_t c = begin; c < end; ++c) {
                    const std::size_t local = c - begin;
                    const auto dofs = mesh.dofs_of(c);
                    dst[dofs[0]] += slot[local * dofs_per_cell + 0u];
                    dst[dofs[1]] += slot[local * dofs_per_cell + 1u];
                    dst[dofs[2]] += slot[local * dofs_per_cell + 2u];
                }
                energy += slot[batch_size * dofs_per_cell];
            };

            // Span overload.
            ASSERT_EQ(try_workstream_loop<double>(
                          num_cells, batch_size, slot_elems, ring_slots,
                          worker, copier, std::span<double>(scratch), threads),
                      MatrixFreeStatus::ok);
            for (std::size_t i = 0; i < num_batches; ++i) {
                EXPECT_EQ(copier_order[i], i);
            }
            for (std::size_t i = 0; i < num_dofs; ++i) {
                EXPECT_DOUBLE_EQ(dst[i], dst_ref[i])
                    << "span ring=" << ring_slots << " threads=" << threads << " dof=" << i;
            }
            EXPECT_DOUBLE_EQ(energy, energy_ref)
                << "span ring=" << ring_slots << " threads=" << threads;

            // Arena overload.
            std::fill(dst.begin(), dst.end(), 0.0);
            std::fill(batch_zero_ok.begin(), batch_zero_ok.end(), 0u);
            energy = 0.0;
            copier_order.clear();
            ASSERT_EQ(try_workstream_loop<double>(
                          num_cells, batch_size, slot_elems, ring_slots,
                          worker, copier, arena, threads),
                      MatrixFreeStatus::ok);
            EXPECT_EQ(arena.allocated_bytes(), 0u);
            for (std::size_t i = 0; i < num_batches; ++i) {
                EXPECT_EQ(copier_order[i], i);
            }
            for (std::size_t i = 0; i < num_dofs; ++i) {
                EXPECT_DOUBLE_EQ(dst[i], dst_ref[i])
                    << "arena ring=" << ring_slots << " threads=" << threads << " dof=" << i;
            }
            EXPECT_DOUBLE_EQ(energy, energy_ref)
                << "arena ring=" << ring_slots << " threads=" << threads;
        }
    }
}

TEST(WorkStreamTest, ZeroMallocSerialAndTSanStressParallel) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t num_entities = 2003;
    constexpr std::size_t batch_size = 7;
    constexpr std::size_t slot_elems = 4;
    constexpr std::size_t ring_slots = 8;
    constexpr std::size_t num_dofs = 32;

    std::vector<double> input(num_entities);
    for (std::size_t i = 0; i < num_entities; ++i) {
        input[i] = static_cast<double>((i * 29u) % 97u) * 0.03125 - 1.5;
    }

    const std::size_t need = workstream_loop_scratch_size<double>(slot_elems, ring_slots);
    std::vector<double> scratch(need, 0.0);
    keisan::WorkspaceArena arena(workstream_loop_arena_bytes<double>(slot_elems, ring_slots));

    auto worker = [&](std::size_t /*b*/, std::size_t begin, std::size_t end,
                      std::span<double> slot) {
        double s0 = 0.0;
        double s1 = 0.0;
        double s2 = 0.0;
        double s3 = 0.0;
        for (std::size_t e = begin; e < end; ++e) {
            const double v = input[e];
            const std::size_t lane = e & 3u;
            if (lane == 0u) s0 += v;
            else if (lane == 1u) s1 += v;
            else if (lane == 2u) s2 += v;
            else s3 += v;
        }
        slot[0] = s0;
        slot[1] = s1;
        slot[2] = s2;
        slot[3] = s3;
    };

    std::vector<double> dst_ser(num_dofs, 0.0);
    std::vector<double> dst_par(num_dofs, 0.0);
    std::vector<double> dst_arena(num_dofs, 0.0);

    auto make_copier = [&](std::vector<double>& out) {
        return [&](std::size_t b, std::size_t /*begin*/, std::size_t /*end*/,
                   std::span<const double> slot) {
            const std::size_t base = (b * 4u) % num_dofs;
            out[base + 0u] += slot[0];
            out[base + 1u] += slot[1];
            out[base + 2u] += slot[2];
            out[base + 3u] += slot[3];
        };
    };

    // Strict zero-malloc check on both span and arena serial paths.
    {
        ZeroMallocGuard guard("workstream_serial_span_and_arena");
        workstream_loop<double>(
            num_entities, batch_size, slot_elems, ring_slots,
            worker, make_copier(dst_ser), std::span<double>(scratch), 1
        );
        workstream_loop<double>(
            num_entities, batch_size, slot_elems, ring_slots,
            worker, make_copier(dst_arena), arena, 1
        );
    }
    EXPECT_EQ(arena.allocated_bytes(), 0u);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        EXPECT_DOUBLE_EQ(dst_arena[i], dst_ser[i]);
    }

    // Parallel TSan stress across 8 threads (overlapping ring-window commits).
    std::fill(dst_par.begin(), dst_par.end(), 0.0);
    workstream_loop<double>(
        num_entities, batch_size, slot_elems, ring_slots,
        worker, make_copier(dst_par), std::span<double>(scratch), 8
    );
    for (std::size_t i = 0; i < num_dofs; ++i) {
        EXPECT_DOUBLE_EQ(dst_par[i], dst_ser[i]) << "dof=" << i;
    }

    std::fill(dst_arena.begin(), dst_arena.end(), 0.0);
    workstream_loop<double>(
        num_entities, batch_size, slot_elems, ring_slots,
        worker, make_copier(dst_arena), arena, 8
    );
    EXPECT_EQ(arena.allocated_bytes(), 0u);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        EXPECT_DOUBLE_EQ(dst_arena[i], dst_ser[i]) << "arena dof=" << i;
    }
}

} // namespace
