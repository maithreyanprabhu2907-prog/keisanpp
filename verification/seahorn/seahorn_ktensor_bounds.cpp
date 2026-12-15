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

template<std::size_t W>
static void check_partition(std::size_t batch_size) {
    __VERIFIER_assume(batch_size <= (SIZE_MAX / 16));
    const std::size_t num_chunks = batch_size / W;
    const std::size_t simd_end = num_chunks * W;
    const std::size_t tail_count = batch_size - simd_end;

    sassert(simd_end <= batch_size);
    sassert(simd_end + tail_count == batch_size);
    sassert(tail_count < W);

    if (num_chunks > 0) {
        const std::size_t c = nd_size();
        __VERIFIER_assume(c < num_chunks);
        const std::size_t c_start = c * W;
        const std::size_t c_end = c_start + W;
        sassert(c_end <= simd_end);
        sassert(c_end <= batch_size);

        const std::size_t c2 = nd_size();
        __VERIFIER_assume(c2 < num_chunks && c2 != c);
        const std::size_t c2_start = c2 * W;
        const std::size_t c2_end = c2_start + W;
        sassert(c_end <= c2_start || c2_end <= c_start);
    }
}

int main() {
    // 1. Chunk + Tail Partitioning for W in {1, 2, 4, 8, 16}
    const std::size_t batch_size = nd_size();
    const std::size_t w_sel = nd_size();
    __VERIFIER_assume(w_sel <= 4);
    switch (w_sel) {
        case 0: check_partition<1>(batch_size); break;
        case 1: check_partition<2>(batch_size); break;
        case 2: check_partition<4>(batch_size); break;
        case 3: check_partition<8>(batch_size); break;
        default: check_partition<16>(batch_size); break;
    }

    // 2. Min-Failed-Index Reduction via run_batched_soa_kernel<double> (batch_size <= 8)
    const std::size_t b = nd_size();
    __VERIFIER_assume(b <= 8);

    const std::uint8_t fail_mask = nd_u8();
    auto fail_at = [&](std::size_t idx) noexcept -> bool {
        return ((fail_mask >> idx) & 1U) != 0U;
    };
    const std::uint8_t active_mask = (b == 8) ? fail_mask : static_cast<std::uint8_t>(fail_mask & ((1U << b) - 1U));
    const bool any_expected = (active_mask != 0U);

    constexpr std::size_t W_dbl = keisan::simd::SimdVec<double>::width;
    auto simd_fn = [&](std::size_t chunk_base) -> keisan::BatchSolveResult {
        for (std::size_t lane = 0; lane < W_dbl; ++lane) {
            if (fail_at(chunk_base + lane)) {
                return keisan::BatchSolveResult{false, chunk_base + lane};
            }
        }
        return keisan::BatchSolveResult{true, 0};
    };
    auto scalar_fn = [&](std::size_t e) -> keisan::BatchSolveResult {
        if (fail_at(e)) {
            return keisan::BatchSolveResult{false, e};
        }
        return keisan::BatchSolveResult{true, 0};
    };

    const keisan::BatchSolveResult res = keisan::detail::run_batched_soa_kernel<double>(b, simd_fn, scalar_fn);

    if (!any_expected) {
        sassert(res.ok && res.failed_batch_index == 0);
    } else {
        sassert(!res.ok);
        sassert(res.failed_batch_index < b);
        sassert(fail_at(res.failed_batch_index));
        for (std::size_t j = 0; j < res.failed_batch_index; ++j) {
            sassert(!fail_at(j));
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
