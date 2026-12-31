#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/matrix_free/workstream_checks.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
bool nd_bool(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    using keisan::matrix_free::detail::MatrixFreeCheckStatus;
    using keisan::matrix_free::detail::WorkStreamLayout;

    const std::size_t sel =
#if defined(KEISAN_WS_CHECKS_CASE)
        KEISAN_WS_CHECKS_CASE;
#else
        0;
#endif

    if (sel == 0) {
        // 1. Scratch sizing, capacity check, and arena bytes overflow safety.
        // Keep divisor/multiplier widths small (matching seahorn_matrix_free_checks Case 2)
        // while slot_elems, avail, slack, and sym_ring stay full unconstrained 64-bit symbolic.
        const std::size_t slot_elems = nd_size_t();
        const std::size_t ring_slots = nd_bool()
            ? (nd_bool() ? 0u : 1u)
            : (nd_bool() ? 3u : (nd_bool() ? 4u : 8u));
        const std::size_t avail = nd_size_t();
        const std::size_t slack = nd_size_t();
        const std::size_t elem_size = nd_bool() ? 4u : 8u;

        std::size_t total_elems = 0;
        if (keisan::matrix_free::detail::compute_workstream_scratch_elems_checked(
                slot_elems, ring_slots, total_elems
            ) == MatrixFreeCheckStatus::ok) {
            sassert(ring_slots > 0);
            sassert(total_elems == ring_slots * slot_elems);
            if (slot_elems > 0) {
                sassert(total_elems >= ring_slots);
                sassert(total_elems >= slot_elems);
            } else {
                sassert(total_elems == 0);
            }
            std::size_t cap_elems = 0;
            if (keisan::matrix_free::detail::check_workstream_scratch_capacity(
                    avail, slot_elems, ring_slots, cap_elems
                ) == MatrixFreeCheckStatus::ok) {
                sassert(cap_elems == total_elems);
                sassert(avail >= total_elems);
            }
        } else {
            sassert(total_elems == 0);
            sassert(ring_slots == 0 || slot_elems > kMax / ring_slots);
        }

        // Symmetric operand check: full 64-bit symbolic ring_slots with small slot_elems.
        const std::size_t sym_ring = nd_size_t();
        const std::size_t fixed_slot = nd_bool() ? 2u : 4u;
        std::size_t sym_total = 0;
        if (keisan::matrix_free::detail::compute_workstream_scratch_elems_checked(
                fixed_slot, sym_ring, sym_total
            ) == MatrixFreeCheckStatus::ok) {
            sassert(sym_ring > 0);
            sassert(sym_total == sym_ring * fixed_slot);
            sassert(sym_total >= sym_ring);
        } else {
            sassert(sym_total == 0);
            sassert(sym_ring == 0 || sym_ring > kMax / fixed_slot);
        }

        std::size_t bytes = 0;
        if (keisan::matrix_free::detail::compute_workstream_arena_bytes_checked(
                slot_elems, ring_slots, elem_size, slack, bytes
            ) == MatrixFreeCheckStatus::ok) {
            sassert(ring_slots > 0);
            sassert(bytes >= slack);
            sassert(bytes - slack == (ring_slots * slot_elems) * elem_size);
        } else {
            sassert(bytes == 0);
        }
    } else if (sel == 1) {
        // 2. Ring window active count, overflow-safe step, and layout validation.
        const std::size_t window_base = nd_size_t();
        const std::size_t num_batches = nd_size_t();
        const std::size_t ring_slots = nd_size_t();

        std::size_t active = 0;
        if (keisan::matrix_free::detail::compute_workstream_window_checked(
                window_base, num_batches, ring_slots, active
            ) == MatrixFreeCheckStatus::ok) {
            sassert(ring_slots > 0);
            if (window_base >= num_batches) {
                sassert(active == 0);
            } else {
                sassert(active >= 1);
                sassert(active <= ring_slots);
                sassert(active <= num_batches - window_base);
            }
        }

        std::size_t next_base = 0;
        if (keisan::matrix_free::detail::compute_workstream_window_step_checked(
                window_base, num_batches, ring_slots, next_base
            ) == MatrixFreeCheckStatus::ok) {
            sassert(ring_slots > 0);
            if (window_base >= num_batches) {
                sassert(next_base == num_batches);
            } else {
                sassert(next_base > window_base);
                sassert(next_base <= num_batches);
                sassert(next_base - window_base <= ring_slots);
            }
        }

        const std::size_t num_entities = nd_size_t();
        const std::size_t batch_size = nd_bool() ? (nd_bool() ? 0u : 1u) : (nd_bool() ? 4u : 8u);
        const std::size_t slot_elems = nd_size_t();
        WorkStreamLayout layout{};
        if (keisan::matrix_free::detail::compute_workstream_layout_checked(
                num_entities, batch_size, ring_slots, slot_elems, layout
            ) == MatrixFreeCheckStatus::ok) {
            sassert(batch_size > 0 && ring_slots > 0);
            sassert(layout.num_entities == num_entities);
            sassert(layout.batch_size == batch_size);
            sassert(layout.ring_slots == ring_slots);
            sassert(layout.slot_elems == slot_elems);
            sassert(layout.total_elems == ring_slots * slot_elems);
            if (num_entities == 0) {
                sassert(layout.num_batches == 0);
            } else {
                sassert(layout.num_batches >= 1);
                sassert(layout.num_batches <= num_entities);
            }
        }
    } else if (sel == 2) {
        // 3. Ring-slot indexing bounds, slot offset overflow/capacity, and window bijection.
        // Pass compile-time constant ring_slots (no runtime phi) so LLVM lowers % 1/4/8 to
        // bitmasks and % 3 to constant arithmetic with zero symbolic BVUREM nodes.
        auto check_ring_invalid = [](std::size_t batch_idx, std::size_t slot_elems, std::size_t avail) {
            std::size_t slot = 0;
            std::size_t off = 0;
            sassert(keisan::matrix_free::detail::compute_workstream_ring_slot_checked(
                        batch_idx, 0u, slot) == MatrixFreeCheckStatus::invalid_dimension);
            sassert(slot == 0);
            sassert(keisan::matrix_free::detail::compute_workstream_slot_offset_checked(
                        batch_idx, 0u, slot_elems, avail, slot, off) == MatrixFreeCheckStatus::invalid_dimension);
            sassert(slot == 0 && off == 0);
        };

        auto check_ring_pow2 = [](auto ring_c, std::size_t batch_idx, std::size_t slot_elems, std::size_t avail) {
            (void)ring_c;
            constexpr std::size_t kR = decltype(ring_c)::value;
            std::size_t slot = 0;
            sassert(keisan::matrix_free::detail::compute_workstream_ring_slot_checked(
                        batch_idx, kR, slot) == MatrixFreeCheckStatus::ok);
            sassert(slot < kR);

            std::size_t off = 0;
            if (keisan::matrix_free::detail::compute_workstream_slot_offset_checked(
                    batch_idx, kR, slot_elems, avail, slot, off
                ) == MatrixFreeCheckStatus::ok) {
                sassert(slot < kR);
                sassert(off == slot * slot_elems);
                sassert(off <= avail);
                sassert(avail - off >= slot_elems);
            } else {
                sassert(slot == 0 && off == 0);
            }

            // Bijection within any aligned window [k * kR, k * kR + kR).
            const std::size_t k = nd_size_t() & 15u;
            const std::size_t window_base = k * kR;
            const std::size_t s0 = nd_size_t() & (kR - 1u);
            const std::size_t s1 = nd_size_t() & (kR - 1u);
            std::size_t r0 = 0;
            std::size_t r1 = 0;
            sassert(keisan::matrix_free::detail::compute_workstream_ring_slot_checked(
                        window_base + s0, kR, r0) == MatrixFreeCheckStatus::ok);
            sassert(keisan::matrix_free::detail::compute_workstream_ring_slot_checked(
                        window_base + s1, kR, r1) == MatrixFreeCheckStatus::ok);
            sassert(r0 == s0);
            sassert(r1 == s1);
            if (s0 != s1) {
                sassert(r0 != r1);
            }
        };

        struct Ring1 { enum : std::size_t { value = 1u }; };
        struct Ring4 { enum : std::size_t { value = 4u }; };
        struct Ring8 { enum : std::size_t { value = 8u }; };

        check_ring_invalid(nd_size_t(), nd_size_t(), nd_size_t());
        check_ring_pow2(Ring1{}, nd_size_t(), nd_size_t(), nd_size_t());
        check_ring_pow2(Ring4{}, nd_size_t(), nd_size_t(), nd_size_t());
        check_ring_pow2(Ring8{}, nd_size_t(), nd_size_t(), nd_size_t());

        // Odd non-power-of-two ring_slots=3 (compile-time constant 3u, bounded inputs).
        const std::size_t b3 = nd_size_t() & 255u;
        const std::size_t se3 = nd_size_t() & 1023u;
        const std::size_t avail3 = nd_size_t();
        std::size_t slot3 = 0;
        std::size_t off3 = 0;
        if (keisan::matrix_free::detail::compute_workstream_slot_offset_checked(
                b3, 3u, se3, avail3, slot3, off3
            ) == MatrixFreeCheckStatus::ok) {
            sassert(slot3 < 3u);
            sassert(off3 == slot3 * se3);
            sassert(off3 <= avail3);
            sassert(avail3 - off3 >= se3);
        } else {
            sassert(slot3 == 0 && off3 == 0);
        }

        const std::size_t k3 = nd_size_t() & 15u;
        const std::size_t wb3 = k3 * 3u;
        const std::size_t s0_3 = nd_size_t() & 3u;
        const std::size_t s1_3 = nd_size_t() & 3u;
        if (s0_3 < 3u && s1_3 < 3u) {
            std::size_t r0 = 0;
            std::size_t r1 = 0;
            sassert(keisan::matrix_free::detail::compute_workstream_ring_slot_checked(
                        wb3 + s0_3, 3u, r0) == MatrixFreeCheckStatus::ok);
            sassert(keisan::matrix_free::detail::compute_workstream_ring_slot_checked(
                        wb3 + s1_3, 3u, r1) == MatrixFreeCheckStatus::ok);
            sassert(r0 == s0_3);
            sassert(r1 == s1_3);
            if (s0_3 != s1_3) {
                sassert(r0 != r1);
            }
        }
    } else if (sel == 3) {
        // 4. Contiguous batch range bounds and batch_idx * batch_size overflow safety.
        const std::size_t batch_idx = nd_size_t();
        const std::size_t num_entities = nd_size_t();
        const std::size_t batch_size = nd_bool() ? (nd_bool() ? 0u : 1u) : (nd_bool() ? 4u : 8u);

        std::size_t begin = 0;
        std::size_t end = 0;
        const auto st = keisan::matrix_free::detail::compute_workstream_batch_range_checked(
            batch_idx, num_entities, batch_size, begin, end
        );
        if (st == MatrixFreeCheckStatus::ok) {
            sassert(batch_size > 0);
            sassert(begin == batch_idx * batch_size);
            sassert(begin < end);
            sassert(end <= num_entities);
            sassert(end - begin <= batch_size);
        } else {
            sassert(begin == 0 && end == 0);
            if (batch_size == 0) {
                sassert(st == MatrixFreeCheckStatus::invalid_dimension);
            } else if (batch_idx > kMax / batch_size) {
                sassert(st == MatrixFreeCheckStatus::overflow);
            } else {
                sassert(st == MatrixFreeCheckStatus::out_of_range);
                sassert(batch_idx * batch_size >= num_entities);
            }
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
