// Alive2 LLVM-IR equivalence target for ksimd <4 x double> and <8 x float> lane-level refinement.
#include <cmath>
#include <cstddef>
#include "keisan/ksimd.hpp"

// --- <4 x double> add (all 4 lanes) ---
extern "C" double src_ksimd_add4_lane0(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    (void)a1; (void)a2; (void)a3; (void)b1; (void)b2; (void)b3;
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

extern "C" double src_ksimd_add4_lane3(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    (void)a0; (void)a1; (void)a2; (void)b0; (void)b1; (void)b2;
    return a3 + b3;
}

extern "C" double tgt_ksimd_add4_lane3(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double out[4];
    (V::loadu(a) + V::loadu(b)).storeu(out);
    return out[3];
}

// --- <4 x double> sub ---
extern "C" double src_ksimd_sub4_lane2(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    (void)a0; (void)a1; (void)a3; (void)b0; (void)b1; (void)b3;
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

// --- <4 x double> mul ---
extern "C" double src_ksimd_mul4_lane1(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    (void)a0; (void)a2; (void)a3; (void)b0; (void)b2; (void)b3;
    return a1 * b1;
}

extern "C" double tgt_ksimd_mul4_lane1(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double out[4];
    (V::loadu(a) * V::loadu(b)).storeu(out);
    return out[1];
}

// --- <8 x float> sub ---
extern "C" float src_ksimd_fsub8_lane5(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    (void)a0; (void)a1; (void)a2; (void)a3; (void)a4; (void)a6; (void)a7;
    (void)b0; (void)b1; (void)b2; (void)b3; (void)b4; (void)b6; (void)b7;
    return a5 - b5;
}

extern "C" float tgt_ksimd_fsub8_lane5(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    using V = keisan::simd::SimdVec<float>;
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const float b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    float out[8];
    (V::loadu(a) - V::loadu(b)).storeu(out);
    return out[5];
}

// --- <4 x double> masked select ---
extern "C" double src_ksimd_select4_lane1(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    (void)a0; (void)a2; (void)a3; (void)b0; (void)b2; (void)b3;
    return (a1 > b1) ? a1 : b1;
}

extern "C" double tgt_ksimd_select4_lane1(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double out[4];
    const V va = V::loadu(a);
    const V vb = V::loadu(b);
    keisan::simd::select(va > vb, va, vb).storeu(out);
    return out[1];
}

// --- <8 x float> add / mul / fma ---
extern "C" float src_ksimd_fadd8_lane7(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    (void)a0; (void)a1; (void)a2; (void)a3; (void)a4; (void)a5; (void)a6;
    (void)b0; (void)b1; (void)b2; (void)b3; (void)b4; (void)b5; (void)b6;
    return a7 + b7;
}

extern "C" float tgt_ksimd_fadd8_lane7(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    using V = keisan::simd::SimdVec<float>;
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const float b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    float out[8];
    (V::loadu(a) + V::loadu(b)).storeu(out);
    return out[7];
}

extern "C" float src_ksimd_fmul8_lane3(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    (void)a0; (void)a1; (void)a2; (void)a4; (void)a5; (void)a6; (void)a7;
    (void)b0; (void)b1; (void)b2; (void)b4; (void)b5; (void)b6; (void)b7;
    return a3 * b3;
}

extern "C" float tgt_ksimd_fmul8_lane3(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    using V = keisan::simd::SimdVec<float>;
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const float b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    float out[8];
    (V::loadu(a) * V::loadu(b)).storeu(out);
    return out[3];
}

// --- <8 x float> masked select ---
extern "C" float src_ksimd_fselect8_lane4(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    (void)a0; (void)a1; (void)a2; (void)a3; (void)a5; (void)a6; (void)a7;
    (void)b0; (void)b1; (void)b2; (void)b3; (void)b5; (void)b6; (void)b7;
    return (a4 > b4) ? a4 : b4;
}

extern "C" float tgt_ksimd_fselect8_lane4(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    using V = keisan::simd::SimdVec<float>;
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const float b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    float out[8];
    const V va = V::loadu(a);
    const V vb = V::loadu(b);
    keisan::simd::select(va > vb, va, vb).storeu(out);
    return out[4];
}
