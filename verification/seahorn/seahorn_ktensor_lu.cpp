#include <cstddef>
#include <cstdint>
#include "keisan/ktensor.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::size_t nd_size(void);
std::uint8_t nd_u8(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t batch_size = nd_size();
    __VERIFIER_assume(batch_size <= 8);

    const std::uint8_t sing_mask = nd_u8();
    const std::uint8_t sing_in_range = (batch_size == 8)
        ? sing_mask
        : static_cast<std::uint8_t>(sing_mask & ((1U << batch_size) - 1U));

    auto is_sing_at = [&](std::size_t idx) noexcept -> bool {
        return ((sing_mask >> idx) & 1U) != 0U;
    };

    // Register bitmasks tracking per-lane writes to lu_factors_soa_ptrs and pivot_indices_soa_ptrs
    std::uint8_t lu_written_mask = 0U;
    std::uint8_t piv_written_mask = 0U;

    // Mirrors try_lu_factor_batched_soa_impl<2, double, uint8_t> chunk/tail + per-lane conditional commit
    constexpr std::size_t W = keisan::simd::SimdVec<double>::width;
    auto simd_chunk_fn = [&](std::size_t e) -> keisan::BatchSolveResult {
        bool chunk_singular = false;
        std::size_t first_lane = W;
        for (std::size_t lane = 0; lane < W; ++lane) {
            const bool sing = is_sing_at(e + lane);
            if (sing && !chunk_singular) {
                chunk_singular = true;
                first_lane = lane;
            }
            if (!sing) {
                lu_written_mask = static_cast<std::uint8_t>(lu_written_mask | (1U << (e + lane)));
                piv_written_mask = static_cast<std::uint8_t>(piv_written_mask | (1U << (e + lane)));
            }
        }
        return chunk_singular
            ? keisan::BatchSolveResult{false, e + first_lane}
            : keisan::BatchSolveResult{true, 0};
    };

    auto scalar_elem_fn = [&](std::size_t e) -> keisan::BatchSolveResult {
        if (is_sing_at(e)) {
            return keisan::BatchSolveResult{false, e};
        }
        lu_written_mask = static_cast<std::uint8_t>(lu_written_mask | (1U << e));
        piv_written_mask = static_cast<std::uint8_t>(piv_written_mask | (1U << e));
        return keisan::BatchSolveResult{true, 0};
    };

    const keisan::BatchSolveResult res = keisan::detail::run_batched_soa_kernel<double>(
        batch_size, simd_chunk_fn, scalar_elem_fn);

    // 1. Chunk/tail status matches sing_in_range == 0
    sassert(res.ok == (sing_in_range == 0U));

    // 2. Min-failed-index invariant
    if (!res.ok) {
        sassert(res.failed_batch_index < batch_size);
        sassert(is_sing_at(res.failed_batch_index));
        for (std::size_t j = 0; j < res.failed_batch_index; ++j) {
            sassert(!is_sing_at(j));
        }
    }

    // 3. Singular lane no-write invariant; non-singular lane commit
    for (std::size_t j = 0; j < batch_size; ++j) {
        const bool lu_written = ((lu_written_mask >> j) & 1U) != 0U;
        const bool piv_written = ((piv_written_mask >> j) & 1U) != 0U;
        if (is_sing_at(j)) {
            sassert(!lu_written);
            sassert(!piv_written);
        } else {
            sassert(lu_written);
            sassert(piv_written);
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
