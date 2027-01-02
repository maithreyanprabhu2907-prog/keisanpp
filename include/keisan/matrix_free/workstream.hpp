#pragma once

// keisan/matrix_free/workstream.hpp
// Deterministic, zero-malloc, TBB-free, OpenMP-backed splitter-worker-copier
// matrix-free scheduler (deal.II WorkStream pattern) over caller-sized ring slots.
//
// Execution model per ring window [window_base, window_base + active_count):
//   1. Splitter assigns contiguous entity batches [begin, end) to distinct ring
//      slots slot = (window_base + s) % ring_slots (bijective within the window
//      because window_base is always a multiple of ring_slots).
//   2. Workers execute in parallel via OpenMP across the active window, each
//      writing exclusively to its own disjoint ring-slot buffer (zero atomics,
//      zero mutexes, zero data races).
//   3. The implicit barrier at the end of the OpenMP parallel region establishes
//      happens-before from all worker writes to all copier reads.
//   4. The serial copier commits active slots strictly in ascending batch_idx
//      order (0, 1, ..., num_batches - 1), guaranteeing bit-identical output
//      across thread counts (1, 2, 4, 8, ...) and clean serial fallback without
//      OpenMP.

#include "workstream_checks.hpp"
#include "cell_batch.hpp"
#include "coloring.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>

namespace keisan::matrix_free {

    // Default ring window size for a given thread budget.
    [[nodiscard]] constexpr std::size_t workstream_default_ring_slots(
        std::size_t max_threads
    ) noexcept {
        return (max_threads == 0) ? std::size_t{1} : max_threads;
    }

    // Checked scratch element count of T required for workstream_loop() /
    // try_workstream_loop() with a caller std::span<T> buffer.
    // Distinguishes slot_elems == 0 (ok, out_elems == 0) from ring_slots == 0
    // (invalid_dimension) and std::size_t overflow (overflow).
    [[nodiscard]] constexpr MatrixFreeStatus try_workstream_loop_scratch_size(
        std::size_t slot_elems,
        std::size_t ring_slots,
        std::size_t& out_elems
    ) noexcept {
        return detail::compute_workstream_scratch_elems_checked(
            slot_elems, ring_slots, out_elems
        );
    }

    // Overflow-checked total scratch element count of T required for a
    // WorkStream ring window of ring_slots slots holding slot_elems elements each.
    // Returns 0 when slot_elems == 0, ring_slots == 0, or on std::size_t overflow.
    template<typename T>
    [[nodiscard]] constexpr std::size_t workstream_loop_scratch_size(
        std::size_t slot_elems,
        std::size_t ring_slots = 1
    ) noexcept {
        std::size_t total = 0;
        if (detail::compute_workstream_scratch_elems_checked(
                slot_elems, ring_slots, total
            ) != detail::MatrixFreeCheckStatus::ok) {
            return 0;
        }
        return total;
    }

    // Byte count required for a WorkspaceArena passed to workstream_loop() /
    // try_workstream_loop() (includes worst-case 64B alignment slack).
    // Returns 0 when ring_slots == 0 or on std::size_t overflow.
    template<typename T>
    [[nodiscard]] constexpr std::size_t workstream_loop_arena_bytes(
        std::size_t slot_elems,
        std::size_t ring_slots = 1,
        std::size_t alignment_slack = detail::kWorkStreamArenaSlackBytes
    ) noexcept {
        std::size_t bytes = 0;
        if (detail::compute_workstream_arena_bytes_checked(
                slot_elems, ring_slots, sizeof(T), alignment_slack, bytes
            ) != detail::MatrixFreeCheckStatus::ok) {
            return 0;
        }
        return bytes;
    }

    namespace detail {

        [[nodiscard]] inline std::size_t workstream_clamp_omp_threads(std::size_t n) noexcept {
            constexpr std::size_t kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
            return std::min(n, kMaxInt);
        }

        template<typename T>
        [[nodiscard]] inline MatrixFreeCheckStatus validate_workstream_loop(
            std::size_t num_entities,
            std::size_t batch_size,
            std::size_t slot_elems,
            std::size_t ring_slots,
            std::span<T> scratch,
            WorkStreamLayout& out_layout
        ) noexcept {
            const auto st = compute_workstream_layout_checked(
                num_entities, batch_size, ring_slots, slot_elems, out_layout
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            if (scratch.size() < out_layout.total_elems) {
                return MatrixFreeCheckStatus::size_too_small;
            }
            if (out_layout.total_elems > 0 && scratch.data() == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            return MatrixFreeCheckStatus::ok;
        }

        template<typename T, typename WorkerFn, typename CopierFn>
        inline void workstream_loop_unchecked(
            const WorkStreamLayout& layout,
            WorkerFn&& worker,
            CopierFn&& copier,
            std::span<T> scratch,
            std::size_t eff_threads
        ) {
            if (layout.num_batches == 0) {
                return;
            }

            const std::size_t num_entities = layout.num_entities;
            const std::size_t batch_size = layout.batch_size;
            const std::size_t num_batches = layout.num_batches;
            const std::size_t ring_slots = layout.ring_slots;
            const std::size_t slot_elems = layout.slot_elems;
            T* const scratch_data = scratch.data();

            auto run_worker_slot = [&](std::size_t window_base, std::size_t s) {
                const std::size_t batch_idx = window_base + s;
                const std::size_t begin = batch_idx * batch_size;
                const std::size_t rem = num_entities - begin;
                const std::size_t end = begin + ((rem < batch_size) ? rem : batch_size);
                const std::size_t offset = workstream_ring_slot_offset_unchecked(
                    window_base, s, ring_slots, slot_elems
                );
                std::span<T> slot_buf{};
                if (slot_elems > 0) {
                    T* const slot_ptr = scratch_data + offset;
                    for (std::size_t k = 0; k < slot_elems; ++k) {
                        slot_ptr[k] = T{};
                    }
                    slot_buf = std::span<T>(slot_ptr, slot_elems);
                }
                worker(batch_idx, begin, end, slot_buf);
            };

            auto run_copier_slot = [&](std::size_t window_base, std::size_t s) {
                const std::size_t batch_idx = window_base + s;
                const std::size_t begin = batch_idx * batch_size;
                const std::size_t rem = num_entities - begin;
                const std::size_t end = begin + ((rem < batch_size) ? rem : batch_size);
                const std::size_t offset = workstream_ring_slot_offset_unchecked(
                    window_base, s, ring_slots, slot_elems
                );
                std::span<const T> slot_buf{};
                if (slot_elems > 0) {
                    slot_buf = std::span<const T>(scratch_data + offset, slot_elems);
                }
                copier(batch_idx, begin, end, slot_buf);
            };

            std::size_t window_base = 0;
            while (window_base < num_batches) {
                const std::size_t rem_batches = num_batches - window_base;
                const std::size_t active_count = (rem_batches < ring_slots) ? rem_batches : ring_slots;

                // Phase 1/2: parallel workers over disjoint active ring slots.
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                const std::size_t run_threads = workstream_clamp_omp_threads(
                    std::min(eff_threads, active_count)
                );
                if (run_threads > 1) {
                    #pragma omp parallel for schedule(static) num_threads(static_cast<int>(run_threads))
                    for (std::ptrdiff_t s_s = 0; s_s < static_cast<std::ptrdiff_t>(active_count); ++s_s) {
                        run_worker_slot(window_base, static_cast<std::size_t>(s_s));
                    }
                } else {
                    for (std::size_t s = 0; s < active_count; ++s) {
                        run_worker_slot(window_base, s);
                    }
                }
#else
                (void)eff_threads;
                for (std::size_t s = 0; s < active_count; ++s) {
                    run_worker_slot(window_base, s);
                }
#endif

                // Phase 3: deterministic serial copier strictly in batch_idx order.
                for (std::size_t s = 0; s < active_count; ++s) {
                    run_copier_slot(window_base, s);
                }

                // Overflow-safe window advance.
                window_base = (rem_batches <= ring_slots) ? num_batches : (window_base + ring_slots);
            }
        }

    } // namespace detail

    // Non-throwing, status-returning WorkStream splitter-worker-copier loop over
    // caller-provided std::span<T> scratch. Zero heap allocations.
    //
    // Callback signatures:
    //   worker(std::size_t batch_idx,
    //          std::size_t begin,
    //          std::size_t end,
    //          std::span<T> slot_scratch)
    //     Must only write to slot_scratch (and must not throw during parallel execution).
    //     slot_scratch is zero-initialized before each worker invocation.
    //
    //   copier(std::size_t batch_idx,
    //          std::size_t begin,
    //          std::size_t end,
    //          std::span<const T> slot_scratch)
    //     Invoked strictly serially in ascending batch_idx order (0, 1, ..., num_batches - 1).
    template<typename T, typename WorkerFn, typename CopierFn>
    [[nodiscard]] inline MatrixFreeStatus try_workstream_loop(
        std::size_t num_entities,
        std::size_t batch_size,
        std::size_t slot_elems,
        std::size_t ring_slots,
        WorkerFn&& worker,
        CopierFn&& copier,
        std::span<T> scratch,
        std::size_t max_threads = 1
    ) {
        detail::WorkStreamLayout layout{};
        const auto st = detail::validate_workstream_loop<T>(
            num_entities, batch_size, slot_elems, ring_slots, scratch, layout
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (layout.num_batches == 0) {
            return MatrixFreeStatus::ok;
        }
        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        detail::workstream_loop_unchecked<T>(
            layout, worker, copier, scratch, eff_threads
        );
        return MatrixFreeStatus::ok;
    }

    // Non-throwing, status-returning WorkStream splitter-worker-copier loop backed
    // by WorkspaceArena. Pre-validates layout overflow and arena capacity via
    // plan_arena_allocate before allocating or executing any worker/copier.
    // Leaves arena.allocated_bytes() unchanged on both success and failure.
    template<typename T, typename WorkerFn, typename CopierFn>
    [[nodiscard]] inline MatrixFreeStatus try_workstream_loop(
        std::size_t num_entities,
        std::size_t batch_size,
        std::size_t slot_elems,
        std::size_t ring_slots,
        WorkerFn&& worker,
        CopierFn&& copier,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        detail::WorkStreamLayout layout{};
        const auto st = detail::compute_workstream_layout_checked(
            num_entities, batch_size, ring_slots, slot_elems, layout
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (layout.total_elems > 0) {
            const auto plan = keisan::detail::plan_arena_allocate(
                arena.allocated_bytes(), arena.capacity(), layout.total_elems, sizeof(T), 64
            );
            if (plan.status != keisan::detail::ArenaAllocStatus::ok) {
                return detail::check_arena_plan_status(plan.status);
            }
        }

        auto scope = arena.scope();
        std::span<T> scratch = (layout.total_elems > 0)
            ? arena.allocate<T>(layout.total_elems)
            : std::span<T>{};
        if (scratch.size() < layout.total_elems) {
            return MatrixFreeStatus::size_too_small;
        }
        if (layout.total_elems > 0 && scratch.data() == nullptr) {
            return MatrixFreeStatus::null_pointer;
        }

        const std::size_t eff_threads = std::max<std::size_t>(1, max_threads);
        detail::workstream_loop_unchecked<T>(
            layout, worker, copier, scratch, eff_threads
        );
        return MatrixFreeStatus::ok;
    }

    // Throwing (or aborting under KEISAN_NO_EXCEPTIONS) WorkStream loop over
    // caller-provided std::span<T> scratch. Never silently skips work on
    // invalid dimensions, overflow, or insufficient scratch.
    template<typename T, typename WorkerFn, typename CopierFn>
    inline void workstream_loop(
        std::size_t num_entities,
        std::size_t batch_size,
        std::size_t slot_elems,
        std::size_t ring_slots,
        WorkerFn&& worker,
        CopierFn&& copier,
        std::span<T> scratch,
        std::size_t max_threads = 1
    ) {
        const MatrixFreeStatus st = try_workstream_loop<T>(
            num_entities, batch_size, slot_elems, ring_slots,
            worker, copier, scratch, max_threads
        );
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(
                st, "keisan: workstream_loop invalid input or insufficient scratch"
            );
            return;
        }
    }

    // Throwing (or aborting under KEISAN_NO_EXCEPTIONS) WorkStream loop backed
    // by WorkspaceArena. Never silently skips work on invalid dimensions,
    // overflow, or insufficient arena capacity.
    template<typename T, typename WorkerFn, typename CopierFn>
    inline void workstream_loop(
        std::size_t num_entities,
        std::size_t batch_size,
        std::size_t slot_elems,
        std::size_t ring_slots,
        WorkerFn&& worker,
        CopierFn&& copier,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        const MatrixFreeStatus st = try_workstream_loop<T>(
            num_entities, batch_size, slot_elems, ring_slots,
            worker, copier, arena, max_threads
        );
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(
                st, "keisan: workstream_loop invalid input or insufficient arena capacity"
            );
            return;
        }
    }

} // namespace keisan::matrix_free
