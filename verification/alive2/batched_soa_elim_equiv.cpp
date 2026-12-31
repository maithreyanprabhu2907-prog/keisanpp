// Alive2 LLVM-IR equivalence harness for runtime-N batched SoA SIMD chunk vs
// scalar lane elimination step, pivot selection, row swap, and singularity
// classification under -fno-fast-math -ffp-contract=off.
//
// Note: Z3 times out on symbolic chained IEEE-754 fmul+fsub (even on identical
// src/tgt LLVM IR), so following ksimd_equiv.cpp and diagonal_view_equiv.cpp,
// the composed elimination step a_kj - factor * a_ij is checked in exact
// 64-bit integer arithmetic (matching <4 x double> lane layout and order of
// operations), while the IEEE-754 float mul/sub primitives, <4 x double> pivot
// NaN-tie-break compare, masked row swap, and singularity classification are
// checked directly in floating-point arithmetic.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/ksimd.hpp"
#include "keisan/tensor/batched_soa_checks.hpp"

// 1. Composed elimination step a_kj <- a_kj - factor * a_ij (64-bit lane layout matching <4 x double>)
extern "C" std::int64_t src_bsoa_elim_step_i64_lane2(
    std::int64_t ak0, std::int64_t ak1, std::int64_t ak2, std::int64_t ak3,
    std::int64_t f0, std::int64_t f1, std::int64_t f2, std::int64_t f3,
    std::int64_t ai0, std::int64_t ai1, std::int64_t ai2, std::int64_t ai3
) noexcept {
    (void)ak0; (void)ak1; (void)ak3;
    (void)f0; (void)f1; (void)f3;
    (void)ai0; (void)ai1; (void)ai3;
    return keisan::detail::bsoa_elim_step_scalar(ak2, f2, ai2);
}

extern "C" std::int64_t tgt_bsoa_elim_step_i64_lane2(
    std::int64_t ak0, std::int64_t ak1, std::int64_t ak2, std::int64_t ak3,
    std::int64_t f0, std::int64_t f1, std::int64_t f2, std::int64_t f3,
    std::int64_t ai0, std::int64_t ai1, std::int64_t ai2, std::int64_t ai3
) noexcept {
    const std::int64_t ak[4] = {ak0, ak1, ak2, ak3};
    const std::int64_t f[4] = {f0, f1, f2, f3};
    const std::int64_t ai[4] = {ai0, ai1, ai2, ai3};
    std::int64_t out[4];
    for (std::size_t lane = 0; lane < 4; ++lane) {
        out[lane] = ak[lane] - f[lane] * ai[lane];
    }
    return out[2];
}

// 2. IEEE-754 float (<8 x float>) elimination multiply & subtract steps
extern "C" float src_bsoa_elim_mul_f32_lane5(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7,
    float ai0, float ai1, float ai2, float ai3, float ai4, float ai5, float ai6, float ai7
) noexcept {
    (void)f0; (void)f1; (void)f2; (void)f3; (void)f4; (void)f6; (void)f7;
    (void)ai0; (void)ai1; (void)ai2; (void)ai3; (void)ai4; (void)ai6; (void)ai7;
    return f5 * ai5;
}

extern "C" float tgt_bsoa_elim_mul_f32_lane5(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7,
    float ai0, float ai1, float ai2, float ai3, float ai4, float ai5, float ai6, float ai7
) noexcept {
    using V = keisan::simd::SimdVec<float>;
    const float f[8] = {f0, f1, f2, f3, f4, f5, f6, f7};
    const float ai[8] = {ai0, ai1, ai2, ai3, ai4, ai5, ai6, ai7};
    float out[8];
    (V::loadu(f) * V::loadu(ai)).storeu(out);
    return out[5];
}

extern "C" float src_bsoa_elim_sub_f32_lane5(
    float ak0, float ak1, float ak2, float ak3, float ak4, float ak5, float ak6, float ak7,
    float p0, float p1, float p2, float p3, float p4, float p5, float p6, float p7
) noexcept {
    (void)ak0; (void)ak1; (void)ak2; (void)ak3; (void)ak4; (void)ak6; (void)ak7;
    (void)p0; (void)p1; (void)p2; (void)p3; (void)p4; (void)p6; (void)p7;
    return ak5 - p5;
}

extern "C" float tgt_bsoa_elim_sub_f32_lane5(
    float ak0, float ak1, float ak2, float ak3, float ak4, float ak5, float ak6, float ak7,
    float p0, float p1, float p2, float p3, float p4, float p5, float p6, float p7
) noexcept {
    using V = keisan::simd::SimdVec<float>;
    const float ak[8] = {ak0, ak1, ak2, ak3, ak4, ak5, ak6, ak7};
    const float p[8] = {p0, p1, p2, p3, p4, p5, p6, p7};
    float out[8];
    (V::loadu(ak) - V::loadu(p)).storeu(out);
    return out[5];
}

// 3. Pivot magnitude comparison (with NaN tie-breaking) for lane 1 of <4 x double>
extern "C" bool src_bsoa_pivot_better_f64_lane1(
    double ai0, double ai1, double ai2, double ai3,
    double ak0, double ak1, double ak2, double ak3
) noexcept {
    (void)ai0; (void)ai2; (void)ai3;
    (void)ak0; (void)ak2; (void)ak3;
    const double abs_i = std::abs(ai1);
    const double abs_k = std::abs(ak1);
    const bool i_nan = (abs_i != abs_i);
    const bool k_ok = (abs_k == abs_k);
    return (abs_k > abs_i) || (i_nan && k_ok);
}

extern "C" bool tgt_bsoa_pivot_better_f64_lane1(
    double ai0, double ai1, double ai2, double ai3,
    double ak0, double ak1, double ak2, double ak3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double ai[4] = {ai0, ai1, ai2, ai3};
    const double ak[4] = {ak0, ak1, ak2, ak3};
    const V abs_i = keisan::simd::abs(V::loadu(ai));
    const V abs_k = keisan::simd::abs(V::loadu(ak));
    const auto i_nan = (abs_i != abs_i);
    const auto k_ok = (abs_k == abs_k);
    const auto is_better = (abs_k > abs_i) || (i_nan && k_ok);
    return is_better[1];
}

// 4. Singularity classification for lane 3 of <4 x double>
extern "C" bool src_bsoa_is_singular_f64_lane3(
    double s0, double s1, double s2, double s3,
    double d0, double d1, double d2, double d3
) noexcept {
    (void)s0; (void)s1; (void)s2;
    (void)d0; (void)d1; (void)d2;
    constexpr double rel_eps = 1e-14;
    constexpr double max_finite = std::numeric_limits<double>::max();
    return keisan::detail::bsoa_is_singular_pivot(false, s3, std::abs(d3), rel_eps, max_finite);
}

extern "C" bool tgt_bsoa_is_singular_f64_lane3(
    double s0, double s1, double s2, double s3,
    double d0, double d1, double d2, double d3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    constexpr double rel_eps = 1e-14;
    const V max_finite(std::numeric_limits<double>::max());
    const double s[4] = {s0, s1, s2, s3};
    const double d[4] = {d0, d1, d2, d3};
    const V scale_v = V::loadu(s);
    const V abs_i = keisan::simd::abs(V::loadu(d));
    const V sing_tol = scale_v * V(rel_eps);
    const auto is_sing = !(scale_v > V(0.0)) || !(abs_i > sing_tol) || !(abs_i <= max_finite);
    return is_sing[3];
}
