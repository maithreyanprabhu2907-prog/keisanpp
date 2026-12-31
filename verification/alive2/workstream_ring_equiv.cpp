// Alive2 LLVM-IR equivalence target for WorkStream ring-slot indexing vs linear
// batch indexing under -fno-fast-math -ffp-contract=off.
//
// Pairs verified:
//   (1) workstream_ring_slot_offset_unchecked (ring_slots=4, aligned window) vs linear slot offset
//   (2) workstream_ring_slot_offset_unchecked (ring_slots=3, aligned window) vs linear slot offset
//   (3) compute_workstream_slot_offset_checked (ring_slots=6, overflow + capacity check)
//   (4) compute_workstream_window_checked (ring_slots=4) vs direct remaining clamp
//   (5) compute_workstream_batch_range_checked (batch_size=4) vs linear batch end slicing
//   (6) Ring-buffered IEEE-754 double reduction (2 batches, 2 ring slots, aligned window_base=2) vs linear order
//   (7) Ring-buffered IEEE-754 float scatter-add (3 batches, 2 ring slots, partial tail) vs linear order

#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/matrix_free/workstream_checks.hpp"

// 1. Power-of-two ring_slots=4: aligned ring-slot offset equals linear window-local offset.
extern "C" std::size_t src_ring_slot_offset_w4(
    std::size_t k,
    std::size_t local_idx,
    std::size_t slot_elems
) noexcept {
    (void)k;
    const std::size_t s = local_idx & std::size_t{3};
    return s * slot_elems;
}

extern "C" std::size_t tgt_ring_slot_offset_w4(
    std::size_t k,
    std::size_t local_idx,
    std::size_t slot_elems
) noexcept {
    const std::size_t window_base = (k & std::size_t{15}) * std::size_t{4};
    const std::size_t s = local_idx & std::size_t{3};
    return keisan::matrix_free::detail::workstream_ring_slot_offset_unchecked(
        window_base, s, std::size_t{4}, slot_elems
    );
}

// 2. Non-power-of-two ring_slots=3: aligned ring-slot offset equals linear window-local offset.
extern "C" std::size_t src_ring_slot_offset_w3(
    std::size_t k,
    std::size_t local_idx,
    std::size_t slot_elems
) noexcept {
    (void)k;
    const std::size_t s = local_idx % std::size_t{3};
    return s * slot_elems;
}

extern "C" std::size_t tgt_ring_slot_offset_w3(
    std::size_t k,
    std::size_t local_idx,
    std::size_t slot_elems
) noexcept {
    const std::size_t window_base = (k & std::size_t{15}) * std::size_t{3};
    const std::size_t s = local_idx % std::size_t{3};
    return keisan::matrix_free::detail::workstream_ring_slot_offset_unchecked(
        window_base, s, std::size_t{3}, slot_elems
    );
}

// 3. Checked slot offset (ring_slots=6): overflow and capacity checks match direct formula.
extern "C" std::size_t src_slot_offset_checked_w6(
    std::size_t batch_idx,
    std::size_t slot_elems,
    std::size_t available_elems
) noexcept {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    const std::size_t slot = batch_idx % std::size_t{6};
    if (slot != 0 && slot_elems > kMax / slot) {
        return 0;
    }
    const std::size_t off = slot * slot_elems;
    if (off > kMax - slot_elems) {
        return 0;
    }
    if (off + slot_elems > available_elems) {
        return 0;
    }
    return off;
}

extern "C" std::size_t tgt_slot_offset_checked_w6(
    std::size_t batch_idx,
    std::size_t slot_elems,
    std::size_t available_elems
) noexcept {
    std::size_t slot = 0;
    std::size_t off = 0;
    (void)keisan::matrix_free::detail::compute_workstream_slot_offset_checked(
        batch_idx, std::size_t{6}, slot_elems, available_elems, slot, off
    );
    return off;
}

// 4. Ring window active count (ring_slots=4) vs direct remaining clamp.
extern "C" std::size_t src_window_active_w4(
    std::size_t window_base,
    std::size_t num_batches
) noexcept {
    if (window_base >= num_batches) {
        return 0;
    }
    const std::size_t rem = num_batches - window_base;
    return (rem < std::size_t{4}) ? rem : std::size_t{4};
}

extern "C" std::size_t tgt_window_active_w4(
    std::size_t window_base,
    std::size_t num_batches
) noexcept {
    std::size_t active = 0;
    (void)keisan::matrix_free::detail::compute_workstream_window_checked(
        window_base, num_batches, std::size_t{4}, active
    );
    return active;
}

// 5. Checked batch range end (batch_size=4) vs linear batch slicing.
extern "C" std::size_t src_batch_range_end_w4(
    std::size_t batch_idx,
    std::size_t num_entities
) noexcept {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    if (batch_idx > kMax / std::size_t{4}) {
        return 0;
    }
    const std::size_t begin = batch_idx * std::size_t{4};
    if (begin >= num_entities) {
        return 0;
    }
    const std::size_t rem = num_entities - begin;
    return begin + ((rem < std::size_t{4}) ? rem : std::size_t{4});
}

extern "C" std::size_t tgt_batch_range_end_w4(
    std::size_t batch_idx,
    std::size_t num_entities
) noexcept {
    std::size_t begin = 0;
    std::size_t end = 0;
    (void)keisan::matrix_free::detail::compute_workstream_batch_range_checked(
        batch_idx, num_entities, std::size_t{4}, begin, end
    );
    return end;
}

// 6. IEEE-754 double reduction: 2-slot ring window over 2 batches (aligned window_base=2) vs linear order.
// (Put `init` first and match loop structure on both sides so Clang -O2 emits identical
//  fadd operand ordering, avoiding Z3 QF_FP commutativity timeouts in alive-tv.)
extern "C" double src_ring_reduce_w2_b2(
    double init, double x0, double x1
) noexcept {
    const double xs[2] = {x0, x1};
    double acc = init;
    for (std::size_t s = 0; s < std::size_t{2}; ++s) {
        acc = acc + xs[s];
    }
    return acc;
}

extern "C" double tgt_ring_reduce_w2_b2(
    double init, double x0, double x1
) noexcept {
    const double xs[2] = {x0, x1};
    double ring[2] = {0.0, 0.0};
    double acc = init;
    for (std::size_t s = 0; s < std::size_t{2}; ++s) {
        const std::size_t off = keisan::matrix_free::detail::workstream_ring_slot_offset_unchecked(
            std::size_t{2}, s, std::size_t{2}, std::size_t{1}
        );
        ring[off] = xs[s];
    }
    for (std::size_t s = 0; s < std::size_t{2}; ++s) {
        const std::size_t off = keisan::matrix_free::detail::workstream_ring_slot_offset_unchecked(
            std::size_t{2}, s, std::size_t{2}, std::size_t{1}
        );
        acc = acc + ring[off];
    }
    return acc;
}

// 7. IEEE-754 float scatter-add: 2-slot ring window over 3 batches (partial tail) vs linear order.
extern "C" float src_ring_scatter_w2_b3_tail(
    float a0, float b0,
    float a1, float b1,
    float a2, float b2,
    float d0, float d1,
    std::size_t out_idx
) noexcept {
    const float in_a[3] = {a0, a1, a2};
    const float in_b[3] = {b0, b1, b2};
    float dst[2] = {d0, d1};
    for (std::size_t b = 0; b < std::size_t{3}; ++b) {
        dst[0] += in_a[b];
        dst[1] += in_b[b];
    }
    return dst[out_idx & std::size_t{1}];
}

extern "C" float tgt_ring_scatter_w2_b3_tail(
    float a0, float b0,
    float a1, float b1,
    float a2, float b2,
    float d0, float d1,
    std::size_t out_idx
) noexcept {
    const float in_a[3] = {a0, a1, a2};
    const float in_b[3] = {b0, b1, b2};
    float ring[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dst[2] = {d0, d1};
    for (std::size_t window_base = 0; window_base < std::size_t{3}; window_base += std::size_t{2}) {
        const std::size_t rem = std::size_t{3} - window_base;
        const std::size_t active = (rem < std::size_t{2}) ? rem : std::size_t{2};
        for (std::size_t s = 0; s < active; ++s) {
            const std::size_t off = keisan::matrix_free::detail::workstream_ring_slot_offset_unchecked(
                window_base, s, std::size_t{2}, std::size_t{2}
            );
            ring[off] = in_a[window_base + s];
            ring[off + std::size_t{1}] = in_b[window_base + s];
        }
        for (std::size_t s = 0; s < active; ++s) {
            const std::size_t off = keisan::matrix_free::detail::workstream_ring_slot_offset_unchecked(
                window_base, s, std::size_t{2}, std::size_t{2}
            );
            dst[0] += ring[off];
            dst[1] += ring[off + std::size_t{1}];
        }
    }
    return dst[out_idx & std::size_t{1}];
}
