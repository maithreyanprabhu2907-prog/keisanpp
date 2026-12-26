// Alive2 LLVM-IR equivalence harness comparing scalar vs SIMD inner triangular
// dot and axpy leaf kernels under -fno-fast-math -ffp-contract=off.
#define KEISAN_NO_CHECKS
#define KEISAN_NO_EXCEPTIONS
// Alive2's IR parser rejects @llvm.experimental.noalias.scope.decl emitted for
// un-unrolled __restrict__ parameters; all buffers below are disjoint locals.
#define KEISAN_RESTRICT
#include <cstddef>
#include <cstdint>

#include "keisan/views/triangular_view.hpp"

// --- 1. triangular_dot: int64_t len=4 (full AVX2 <4 x i64> vector width) ---
extern "C" std::int64_t src_tri_dot_i64_len4(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3,
    std::int64_t init
) noexcept {
    const std::int64_t a[4] = {a0, a1, a2, a3};
    const std::int64_t x[4] = {x0, x1, x2, x3};
    return keisan::detail::triangular_dot_scalar(a, x, 4, init);
}

extern "C" std::int64_t tgt_tri_dot_i64_len4(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3,
    std::int64_t init
) noexcept {
    const std::int64_t a[4] = {a0, a1, a2, a3};
    const std::int64_t x[4] = {x0, x1, x2, x3};
    return keisan::detail::triangular_dot_simd(a, x, 4, init);
}

// --- 2. triangular_dot: int64_t len=7 (AVX2 <4 x i64> block + scalar tail) ---
extern "C" std::int64_t src_tri_dot_i64_len7(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3,
    std::int64_t x4, std::int64_t x5, std::int64_t x6,
    std::int64_t init
) noexcept {
    const std::int64_t a[7] = {a0, a1, a2, a3, a4, a5, a6};
    const std::int64_t x[7] = {x0, x1, x2, x3, x4, x5, x6};
    return keisan::detail::triangular_dot_scalar(a, x, 7, init);
}

extern "C" std::int64_t tgt_tri_dot_i64_len7(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3,
    std::int64_t x4, std::int64_t x5, std::int64_t x6,
    std::int64_t init
) noexcept {
    const std::int64_t a[7] = {a0, a1, a2, a3, a4, a5, a6};
    const std::int64_t x[7] = {x0, x1, x2, x3, x4, x5, x6};
    return keisan::detail::triangular_dot_simd(a, x, 7, init);
}

// --- 3. triangular_dot: int32_t len=11 (AVX2 <8 x i32> block + scalar tail) ---
extern "C" std::int32_t src_tri_dot_i32_len11(
    std::int32_t a0, std::int32_t a1, std::int32_t a2, std::int32_t a3,
    std::int32_t a4, std::int32_t a5, std::int32_t a6, std::int32_t a7,
    std::int32_t a8, std::int32_t a9, std::int32_t a10,
    std::int32_t x0, std::int32_t x1, std::int32_t x2, std::int32_t x3,
    std::int32_t x4, std::int32_t x5, std::int32_t x6, std::int32_t x7,
    std::int32_t x8, std::int32_t x9, std::int32_t x10,
    std::int32_t init
) noexcept {
    const std::int32_t a[11] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10};
    const std::int32_t x[11] = {x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10};
    return keisan::detail::triangular_dot_scalar(a, x, 11, init);
}

extern "C" std::int32_t tgt_tri_dot_i32_len11(
    std::int32_t a0, std::int32_t a1, std::int32_t a2, std::int32_t a3,
    std::int32_t a4, std::int32_t a5, std::int32_t a6, std::int32_t a7,
    std::int32_t a8, std::int32_t a9, std::int32_t a10,
    std::int32_t x0, std::int32_t x1, std::int32_t x2, std::int32_t x3,
    std::int32_t x4, std::int32_t x5, std::int32_t x6, std::int32_t x7,
    std::int32_t x8, std::int32_t x9, std::int32_t x10,
    std::int32_t init
) noexcept {
    const std::int32_t a[11] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10};
    const std::int32_t x[11] = {x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10};
    return keisan::detail::triangular_dot_simd(a, x, 11, init);
}

// --- 4. triangular_axpy: float len=8 (exact AVX2 IEEE-754 lane-wise) ---
extern "C" float src_tri_axpy_f8_lane6(
    float alpha,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float y0, float y1, float y2, float y3, float y4, float y5, float y6, float y7
) noexcept {
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    float y[8] = {y0, y1, y2, y3, y4, y5, y6, y7};
    keisan::detail::triangular_axpy_scalar(alpha, a, y, 8);
    return y[6];
}

extern "C" float tgt_tri_axpy_f8_lane6(
    float alpha,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float y0, float y1, float y2, float y3, float y4, float y5, float y6, float y7
) noexcept {
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    float y[8] = {y0, y1, y2, y3, y4, y5, y6, y7};
    keisan::detail::triangular_axpy_simd(alpha, a, y, 8);
    return y[6];
}

// --- 5. triangular_axpy: float len=9 (AVX2 block + scalar tail) ---
extern "C" float src_tri_axpy_f9_lane8(
    float alpha,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, float a8,
    float y0, float y1, float y2, float y3, float y4, float y5, float y6, float y7, float y8
) noexcept {
    const float a[9] = {a0, a1, a2, a3, a4, a5, a6, a7, a8};
    float y[9] = {y0, y1, y2, y3, y4, y5, y6, y7, y8};
    keisan::detail::triangular_axpy_scalar(alpha, a, y, 9);
    return y[8];
}

extern "C" float tgt_tri_axpy_f9_lane8(
    float alpha,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7, float a8,
    float y0, float y1, float y2, float y3, float y4, float y5, float y6, float y7, float y8
) noexcept {
    const float a[9] = {a0, a1, a2, a3, a4, a5, a6, a7, a8};
    float y[9] = {y0, y1, y2, y3, y4, y5, y6, y7, y8};
    keisan::detail::triangular_axpy_simd(alpha, a, y, 9);
    return y[8];
}

// --- 6. triangular_axpy: int64_t len=5 (64-bit AVX2 + scalar tail) ---
extern "C" std::int64_t src_tri_axpy_i64_len5(
    std::int64_t alpha,
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, std::int64_t a4,
    std::int64_t y0, std::int64_t y1, std::int64_t y2, std::int64_t y3, std::int64_t y4
) noexcept {
    const std::int64_t a[5] = {a0, a1, a2, a3, a4};
    std::int64_t y[5] = {y0, y1, y2, y3, y4};
    keisan::detail::triangular_axpy_scalar(alpha, a, y, 5);
    return y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4];
}

extern "C" std::int64_t tgt_tri_axpy_i64_len5(
    std::int64_t alpha,
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3, std::int64_t a4,
    std::int64_t y0, std::int64_t y1, std::int64_t y2, std::int64_t y3, std::int64_t y4
) noexcept {
    const std::int64_t a[5] = {a0, a1, a2, a3, a4};
    std::int64_t y[5] = {y0, y1, y2, y3, y4};
    keisan::detail::triangular_axpy_simd(alpha, a, y, 5);
    return y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4];
}
