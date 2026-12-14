// Alive2 LLVM-IR equivalence target for ksimd <4 x double> / <8 x float> lane-level refinement.
#include <cstddef>
#include "keisan/ksimd.hpp"

extern "C" double src_ksimd_add4_lane0(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    (void)a1; (void)a2; (void)a3;
    (void)b1; (void)b2; (void)b3;
    return a0 + b0;
}

extern "C" double tgt_ksimd_add4_lane0(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double out[4];
    (V::loadu(a) + V::loadu(b)).storeu(out);
    return out[0];
}

extern "C" double src_ksimd_sub4_lane2(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    (void)a0; (void)a1; (void)a3;
    (void)b0; (void)b1; (void)b3;
    return a2 - b2;
}

extern "C" double tgt_ksimd_sub4_lane2(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double out[4];
    (V::loadu(a) - V::loadu(b)).storeu(out);
    return out[2];
}
