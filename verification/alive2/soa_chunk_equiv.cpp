// Standalone LLVM-IR equivalence target for Alive2 (`alive-tv`):
// Compares 4x scalar batched SoA solve against AVX2 <4 x double> simd_chunk for N=2.
#include <cstddef>
#include "keisan/ktensor.hpp"

extern "C" int src_soa_4x(
    const double* const* a,
    const double* const* rhs,
    double* const* sol,
    std::size_t* failed_idx
) noexcept {
    for (std::size_t lane = 0; lane < 4; ++lane) {
        const auto res = keisan::detail::solve_batched_soa_scalar_elem<2, double>(a, rhs, sol, lane);
        if (!res.ok) {
            if (failed_idx) *failed_idx = res.failed_batch_index;
            return 0;
        }
    }
    return 1;
}

extern "C" int tgt_soa_4x(
    const double* const* a,
    const double* const* rhs,
    double* const* sol,
    std::size_t* failed_idx
) noexcept {
    const auto res = keisan::detail::try_solve_batched_soa_impl<2, double>(a, rhs, sol, 4);
    if (!res.ok) {
        if (failed_idx) *failed_idx = res.failed_batch_index;
        return 0;
    }
    return 1;
}
