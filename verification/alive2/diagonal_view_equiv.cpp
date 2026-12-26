// Alive2 LLVM-IR equivalence harness comparing scalar reference vs SIMD fast paths
// for DiagonalView matvec and left/right row scaling under -fno-fast-math -ffp-contract=off.
// Uses float (IEEE-754 fmul, AVX2 width 8 + tail) and int64_t (64-bit element width matching
// double, AVX2 width 4 + tail) because Z3 times out on symbolic 64-bit fmul even on
// syntactically identical IR functions (matching views_noalias_equiv.cpp conventions).
#define KEISAN_NO_CHECKS
#define KEISAN_NO_EXCEPTIONS
#include <cstddef>
#include <cstdint>

#include "keisan/views/diagonal_view.hpp"

// --- 1. diagonal_matvec: float, n=8 (exact AVX2 width) ---
extern "C" float src_diag_matvec_f8_lane6(
    float d0, float d1, float d2, float d3, float d4, float d5, float d6, float d7,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) noexcept {
    const float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const float x[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    float y[8] = {};
    keisan::detail::diagonal_matvec_scalar_kernel(d, 1, x, y, 8);
    return y[6];
}

extern "C" float tgt_diag_matvec_f8_lane6(
    float d0, float d1, float d2, float d3, float d4, float d5, float d6, float d7,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) noexcept {
    const float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const float x[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    float y[8] = {};
    keisan::detail::diagonal_matvec_simd_noalias_kernel(d, x, y, 8);
    return y[6];
}

// --- 2. diagonal_matvec: float, n=9 (AVX2 width 8 + scalar tail) ---
extern "C" float src_diag_matvec_f9_lane8(
    float d0, float d1, float d2, float d3, float d4, float d5, float d6, float d7, float d8,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, float x8
) noexcept {
    const float d[9] = {d0, d1, d2, d3, d4, d5, d6, d7, d8};
    const float x[9] = {x0, x1, x2, x3, x4, x5, x6, x7, x8};
    float y[9] = {};
    keisan::detail::diagonal_matvec_scalar_kernel(d, 1, x, y, 9);
    return y[8];
}

extern "C" float tgt_diag_matvec_f9_lane8(
    float d0, float d1, float d2, float d3, float d4, float d5, float d6, float d7, float d8,
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, float x8
) noexcept {
    const float d[9] = {d0, d1, d2, d3, d4, d5, d6, d7, d8};
    const float x[9] = {x0, x1, x2, x3, x4, x5, x6, x7, x8};
    float y[9] = {};
    keisan::detail::diagonal_matvec_simd_noalias_kernel(d, x, y, 9);
    return y[8];
}

// --- 3. diagonal_matvec: int64_t, n=4 (64-bit width matching double) ---
extern "C" std::int64_t src_diag_matvec_i64_4_lane2(
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3
) noexcept {
    const std::int64_t d[4] = {d0, d1, d2, d3};
    const std::int64_t x[4] = {x0, x1, x2, x3};
    std::int64_t y[4] = {};
    keisan::detail::diagonal_matvec_scalar_kernel(d, 1, x, y, 4);
    return y[2];
}

extern "C" std::int64_t tgt_diag_matvec_i64_4_lane2(
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3
) noexcept {
    const std::int64_t d[4] = {d0, d1, d2, d3};
    const std::int64_t x[4] = {x0, x1, x2, x3};
    std::int64_t y[4] = {};
    keisan::detail::diagonal_matvec_simd_noalias_kernel(d, x, y, 4);
    return y[2];
}

// --- 4. diagonal_matvec: int64_t, n=5 (64-bit AVX2 + scalar tail) ---
extern "C" std::int64_t src_diag_matvec_i64_5_lane4(
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3, std::int64_t d4,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3, std::int64_t x4
) noexcept {
    const std::int64_t d[5] = {d0, d1, d2, d3, d4};
    const std::int64_t x[5] = {x0, x1, x2, x3, x4};
    std::int64_t y[5] = {};
    keisan::detail::diagonal_matvec_scalar_kernel(d, 1, x, y, 5);
    return y[4];
}

extern "C" std::int64_t tgt_diag_matvec_i64_5_lane4(
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3, std::int64_t d4,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3, std::int64_t x4
) noexcept {
    const std::int64_t d[5] = {d0, d1, d2, d3, d4};
    const std::int64_t x[5] = {x0, x1, x2, x3, x4};
    std::int64_t y[5] = {};
    keisan::detail::diagonal_matvec_simd_noalias_kernel(d, x, y, 5);
    return y[4];
}

// --- 5. diagonal_left_scale row: float, cols=8 ---
extern "C" float src_diag_lscale_f8_lane5(
    float s,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7
) noexcept {
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    float c[8] = {};
    keisan::detail::diagonal_left_scale_row_scalar_kernel(s, a, c, 8);
    return c[5];
}

extern "C" float tgt_diag_lscale_f8_lane5(
    float s,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7
) noexcept {
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    float c[8] = {};
    keisan::detail::diagonal_left_scale_row_simd_noalias_kernel(s, a, c, 8);
    return c[5];
}

// --- 6. diagonal_left_scale row: int64_t, cols=5 (64-bit AVX2 + tail) ---
extern "C" std::int64_t src_diag_lscale_i64_5_lane4(
    std::int64_t s,
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, std::int64_t a4
) noexcept {
    const std::int64_t a[5] = {a0, a1, a2, a3, a4};
    std::int64_t c[5] = {};
    keisan::detail::diagonal_left_scale_row_scalar_kernel(s, a, c, 5);
    return c[4];
}

extern "C" std::int64_t tgt_diag_lscale_i64_5_lane4(
    std::int64_t s,
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, std::int64_t a4
) noexcept {
    const std::int64_t a[5] = {a0, a1, a2, a3, a4};
    std::int64_t c[5] = {};
    keisan::detail::diagonal_left_scale_row_simd_noalias_kernel(s, a, c, 5);
    return c[4];
}

// --- 7. diagonal_right_scale row: float, cols=8 ---
extern "C" float src_diag_rscale_f8_lane7(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float d0, float d1, float d2, float d3, float d4, float d5, float d6, float d7
) noexcept {
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    float c[8] = {};
    keisan::detail::diagonal_right_scale_row_scalar_kernel(a, d, 1, c, 8);
    return c[7];
}

extern "C" float tgt_diag_rscale_f8_lane7(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float d0, float d1, float d2, float d3, float d4, float d5, float d6, float d7
) noexcept {
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    float c[8] = {};
    keisan::detail::diagonal_right_scale_row_simd_noalias_kernel(a, d, c, 8);
    return c[7];
}

// --- 8. diagonal_right_scale row: int64_t, cols=5 (64-bit AVX2 + tail) ---
extern "C" std::int64_t src_diag_rscale_i64_5_lane4(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, std::int64_t a4,
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3, std::int64_t d4
) noexcept {
    const std::int64_t a[5] = {a0, a1, a2, a3, a4};
    const std::int64_t d[5] = {d0, d1, d2, d3, d4};
    std::int64_t c[5] = {};
    keisan::detail::diagonal_right_scale_row_scalar_kernel(a, d, 1, c, 5);
    return c[4];
}

extern "C" std::int64_t tgt_diag_rscale_i64_5_lane4(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, std::int64_t a4,
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3, std::int64_t d4
) noexcept {
    const std::int64_t a[5] = {a0, a1, a2, a3, a4};
    const std::int64_t d[5] = {d0, d1, d2, d3, d4};
    std::int64_t c[5] = {};
    keisan::detail::diagonal_right_scale_row_simd_noalias_kernel(a, d, c, 5);
    return c[4];
}
