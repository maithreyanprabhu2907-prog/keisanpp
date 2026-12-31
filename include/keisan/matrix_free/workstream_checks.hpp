#pragma once

// keisan/matrix_free/workstream_checks.hpp
// Pure, noexcept, zero-allocation leaf validation, ring-window sizing, and
// slot/batch indexing kernels for the deterministic WorkStream scheduler
// (ADR 0001 / ADR 0004 seam).
// Intentionally independent of ksimd.hpp, OpenMP, std::span, and exception
// wrappers so Clang 14 SeaHorn and Alive2 can verify these functions directly.

#include "checks.hpp"

#include <cstddef>

namespace keisan::matrix_free::detail {

    // WorkspaceArena makes 1 64-byte-aligned allocation for workstream_loop.
    // Worst-case alignment slack is <= 63 bytes; round to 64.
    inline constexpr std::size_t kWorkStreamArenaAllocCount = 1;
    inline constexpr std::size_t kWorkStreamArenaAlignBytes = 64;
    inline constexpr std::size_t kWorkStreamArenaSlackBytes =
        kWorkStreamArenaAllocCount * kWorkStreamArenaAlignBytes;

    struct WorkStreamLayout {
        std::size_t num_entities = 0;
        std::size_t batch_size = 0;
        std::size_t num_batches = 0;
        std::size_t ring_slots = 0;
        std::size_t slot_elems = 0;
        std::size_t total_elems = 0;
    };

    // Overflow-checked total scratch elements required for a ring window of
    // ring_slots slots, each holding slot_elems elements of type T.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_workstream_scratch_elems_checked(
        std::size_t slot_elems,
        std::size_t ring_slots,
        std::size_t& out_total_elems
    ) noexcept {
        out_total_elems = 0;
        if (ring_slots == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        if (!mf_checked_mul(ring_slots, slot_elems, out_total_elems)) {
            out_total_elems = 0;
            return MatrixFreeCheckStatus::overflow;
        }
        return MatrixFreeCheckStatus::ok;
    }

    // Overflow-checked byte count required for a WorkspaceArena holding the
    // WorkStream ring window plus worst-case alignment slack.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_workstream_arena_bytes_checked(
        std::size_t slot_elems,
        std::size_t ring_slots,
        std::size_t elem_size,
        std::size_t alignment_slack,
        std::size_t& out_bytes
    ) noexcept {
        out_bytes = 0;
        if (elem_size == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        std::size_t total_elems = 0;
        const auto st = compute_workstream_scratch_elems_checked(
            slot_elems, ring_slots, total_elems
        );
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        std::size_t raw_bytes = 0;
        if (!mf_checked_mul(total_elems, elem_size, raw_bytes) ||
            !mf_checked_add(raw_bytes, alignment_slack, out_bytes)) {
            out_bytes = 0;
            return MatrixFreeCheckStatus::overflow;
        }
        return MatrixFreeCheckStatus::ok;
    }

    // Validates WorkStream dimensions and computes batch count and scratch total.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_workstream_layout_checked(
        std::size_t num_entities,
        std::size_t batch_size,
        std::size_t ring_slots,
        std::size_t slot_elems,
        WorkStreamLayout& out_layout
    ) noexcept {
        out_layout = WorkStreamLayout{};
        if (batch_size == 0 || ring_slots == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        std::size_t num_batches = 0;
        auto st = compute_batch_count_checked(num_entities, batch_size, num_batches);
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        std::size_t total_elems = 0;
        st = compute_workstream_scratch_elems_checked(slot_elems, ring_slots, total_elems);
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        out_layout.num_entities = num_entities;
        out_layout.batch_size = batch_size;
        out_layout.num_batches = num_batches;
        out_layout.ring_slots = ring_slots;
        out_layout.slot_elems = slot_elems;
        out_layout.total_elems = total_elems;
        return MatrixFreeCheckStatus::ok;
    }

    // Validates that available_elems can hold ring_slots * slot_elems without overflow.
    [[nodiscard]] constexpr MatrixFreeCheckStatus check_workstream_scratch_capacity(
        std::size_t available_elems,
        std::size_t slot_elems,
        std::size_t ring_slots,
        std::size_t& out_total_elems
    ) noexcept {
        out_total_elems = 0;
        std::size_t needed = 0;
        const auto st = compute_workstream_scratch_elems_checked(
            slot_elems, ring_slots, needed
        );
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        out_total_elems = needed;
        if (available_elems < needed) {
            return MatrixFreeCheckStatus::size_too_small;
        }
        return MatrixFreeCheckStatus::ok;
    }

    // Computes active batch count in the ring window starting at window_base.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_workstream_window_checked(
        std::size_t window_base,
        std::size_t num_batches,
        std::size_t ring_slots,
        std::size_t& out_active_count
    ) noexcept {
        out_active_count = 0;
        if (ring_slots == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        if (window_base >= num_batches) {
            return MatrixFreeCheckStatus::ok;
        }
        const std::size_t rem = num_batches - window_base;
        out_active_count = (rem < ring_slots) ? rem : ring_slots;
        return MatrixFreeCheckStatus::ok;
    }

    // Advances window_base by ring_slots without exceeding num_batches or wrapping.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_workstream_window_step_checked(
        std::size_t window_base,
        std::size_t num_batches,
        std::size_t ring_slots,
        std::size_t& out_next_base
    ) noexcept {
        out_next_base = num_batches;
        if (ring_slots == 0) {
            out_next_base = 0;
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        if (window_base >= num_batches) {
            return MatrixFreeCheckStatus::ok;
        }
        if (num_batches - window_base <= ring_slots) {
            return MatrixFreeCheckStatus::ok;
        }
        out_next_base = window_base + ring_slots;
        return MatrixFreeCheckStatus::ok;
    }

    // Computes contiguous entity range [out_begin, out_end) for batch_idx.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_workstream_batch_range_checked(
        std::size_t batch_idx,
        std::size_t num_entities,
        std::size_t batch_size,
        std::size_t& out_begin,
        std::size_t& out_end
    ) noexcept {
        out_begin = 0;
        out_end = 0;
        if (batch_size == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        std::size_t begin = 0;
        if (!mf_checked_mul(batch_idx, batch_size, begin)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (begin >= num_entities) {
            return MatrixFreeCheckStatus::out_of_range;
        }
        const std::size_t rem = num_entities - begin;
        const std::size_t active = (rem < batch_size) ? rem : batch_size;
        out_begin = begin;
        out_end = begin + active;
        return MatrixFreeCheckStatus::ok;
    }

    // Maps global batch_idx onto ring slot index in [0, ring_slots).
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_workstream_ring_slot_checked(
        std::size_t batch_idx,
        std::size_t ring_slots,
        std::size_t& out_slot
    ) noexcept {
        out_slot = 0;
        if (ring_slots == 0) {
            return MatrixFreeCheckStatus::invalid_dimension;
        }
        out_slot = batch_idx % ring_slots;
        return MatrixFreeCheckStatus::ok;
    }

    // Maps global batch_idx onto ring slot index and element offset within a
    // scratch buffer of available_elems elements, verifying offset + slot_elems <= available_elems.
    [[nodiscard]] constexpr MatrixFreeCheckStatus compute_workstream_slot_offset_checked(
        std::size_t batch_idx,
        std::size_t ring_slots,
        std::size_t slot_elems,
        std::size_t available_elems,
        std::size_t& out_slot,
        std::size_t& out_offset
    ) noexcept {
        out_slot = 0;
        out_offset = 0;
        std::size_t slot = 0;
        const auto st = compute_workstream_ring_slot_checked(batch_idx, ring_slots, slot);
        if (st != MatrixFreeCheckStatus::ok) {
            return st;
        }
        std::size_t offset = 0;
        std::size_t end_offset = 0;
        if (!mf_checked_mul(slot, slot_elems, offset) ||
            !mf_checked_add(offset, slot_elems, end_offset)) {
            return MatrixFreeCheckStatus::overflow;
        }
        if (end_offset > available_elems) {
            return MatrixFreeCheckStatus::size_too_small;
        }
        out_slot = slot;
        out_offset = offset;
        return MatrixFreeCheckStatus::ok;
    }

    // Unchecked ring-slot offset helper for window-local indexing where callers
    // have already validated layout, capacity, and window_base = k * ring_slots.
    [[nodiscard]] constexpr std::size_t workstream_ring_slot_offset_unchecked(
        std::size_t window_base,
        std::size_t local_idx,
        std::size_t ring_slots,
        std::size_t slot_elems
    ) noexcept {
        const std::size_t batch_idx = window_base + local_idx;
        const std::size_t slot = batch_idx % ring_slots;
        return slot * slot_elems;
    }

} // namespace keisan::matrix_free::detail
