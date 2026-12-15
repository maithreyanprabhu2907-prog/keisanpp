// Alive2 LLVM-IR equivalence target for ktensor batched SoA singular-lane
// no-write preservation and min-failed-index refinement (<4 x double>).
#include <cstddef>
#include "keisan/ksimd.hpp"

// 1. Singular-lane no-write preservation:
// If lane k is singular, old[k] is preserved; otherwise newv[k] is written.
extern "C" double src_soa_singular_preserve_lane2(
    double old0, double old1, double old2, double old3,
    double new0, double new1, double new2, double new3,
    double diag0, double diag1, double diag2, double diag3
) noexcept {
    (void)old0; (void)old1; (void)old3;
    (void)new0; (void)new1; (void)new3;
    (void)diag0; (void)diag1; (void)diag3;
    const bool is_sing = !(diag2 > 0.0);
    return is_sing ? old2 : new2;
}

extern "C" double tgt_soa_singular_preserve_lane2(
    double old0, double old1, double old2, double old3,
    double new0, double new1, double new2, double new3,
    double diag0, double diag1, double diag2, double diag3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double old_arr[4] = {old0, old1, old2, old3};
    const double new_arr[4] = {new0, new1, new2, new3};
    const double diag_arr[4] = {diag0, diag1, diag2, diag3};
    double out[4];
    const auto is_sing = !(V::loadu(diag_arr) > V(0.0));
    keisan::simd::select(is_sing, V::loadu(old_arr), V::loadu(new_arr)).storeu(out);
    return out[2];
}

// 2. Min-failed-index refinement:
// SimdMask::any_of + SimdMask::first_true matches scalar lowest-index scan.
extern "C" int src_soa_min_failed_index(
    double d0, double d1, double d2, double d3
) noexcept {
    const double d[4] = {d0, d1, d2, d3};
    for (int i = 0; i < 4; ++i) {
        if (!(d[i] > 0.0)) {
            return i;
        }
    }
    return -1;
}

extern "C" int tgt_soa_min_failed_index(
    double d0, double d1, double d2, double d3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double d[4] = {d0, d1, d2, d3};
    const auto is_sing = !(V::loadu(d) > V(0.0));
    if (keisan::simd::any_of(is_sing)) {
        return static_cast<int>(keisan::simd::first_true_lane(is_sing));
    }
    return -1;
}
