// Alive2 LLVM-IR equivalence harness comparing scalar vs SIMD symmetric
// row/column accumulation leaf kernels and Lower/Upper matvec under
// -fno-fast-math -ffp-contract=off.
#define KEISAN_NO_CHECKS
#define KEISAN_NO_EXCEPTIONS
// Alive2's IR parser rejects @llvm.experimental.noalias.scope.decl emitted for
// un-unrolled __restrict__ parameters; all buffers below are disjoint locals.
#define KEISAN_RESTRICT
#include <cstddef>
#include <cstdint>

#include "keisan/views/self_adjoint_view.hpp"

// --- 1. int64_t len=4 (full AVX2 <4 x i64> vector width) ---
extern "C" std::int64_t src_sa_row_col_i64_len4(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3,
    std::int64_t y0, std::int64_t y1, std::int64_t y2, std::int64_t y3,
    std::int64_t xi
) noexcept {
    const std::int64_t row[4] = {a0, a1, a2, a3};
    const std::int64_t x[4] = {x0, x1, x2, x3};
    std::int64_t y[4] = {y0, y1, y2, y3};
    std::int64_t acc = 0;
    keisan::detail::self_adjoint_row_col_acc_scalar(row, x, y, xi, 4, acc);
    return acc ^ y[0] ^ y[1] ^ y[2] ^ y[3];
}

extern "C" std::int64_t tgt_sa_row_col_i64_len4(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3,
    std::int64_t y0, std::int64_t y1, std::int64_t y2, std::int64_t y3,
    std::int64_t xi
) noexcept {
    const std::int64_t row[4] = {a0, a1, a2, a3};
    const std::int64_t x[4] = {x0, x1, x2, x3};
    std::int64_t y[4] = {y0, y1, y2, y3};
    std::int64_t acc = 0;
    keisan::detail::self_adjoint_row_col_acc_simd(row, x, y, xi, 4, acc);
    return acc ^ y[0] ^ y[1] ^ y[2] ^ y[3];
}

// --- 2. int64_t len=7 (AVX2 <4 x i64> block + scalar tail) ---
extern "C" std::int64_t src_sa_row_col_i64_len7(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3,
    std::int64_t x4, std::int64_t x5, std::int64_t x6,
    std::int64_t y0, std::int64_t y1, std::int64_t y2, std::int64_t y3,
    std::int64_t y4, std::int64_t y5, std::int64_t y6,
    std::int64_t xi
) noexcept {
    const std::int64_t row[7] = {a0, a1, a2, a3, a4, a5, a6};
    const std::int64_t x[7] = {x0, x1, x2, x3, x4, x5, x6};
    std::int64_t y[7] = {y0, y1, y2, y3, y4, y5, y6};
    std::int64_t acc = 0;
    keisan::detail::self_adjoint_row_col_acc_scalar(row, x, y, xi, 7, acc);
    return acc ^ y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4] ^ y[5] ^ y[6];
}

extern "C" std::int64_t tgt_sa_row_col_i64_len7(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6,
    std::int64_t x0, std::int64_t x1, std::int64_t x2, std::int64_t x3,
    std::int64_t x4, std::int64_t x5, std::int64_t x6,
    std::int64_t y0, std::int64_t y1, std::int64_t y2, std::int64_t y3,
    std::int64_t y4, std::int64_t y5, std::int64_t y6,
    std::int64_t xi
) noexcept {
    const std::int64_t row[7] = {a0, a1, a2, a3, a4, a5, a6};
    const std::int64_t x[7] = {x0, x1, x2, x3, x4, x5, x6};
    std::int64_t y[7] = {y0, y1, y2, y3, y4, y5, y6};
    std::int64_t acc = 0;
    keisan::detail::self_adjoint_row_col_acc_simd(row, x, y, xi, 7, acc);
    return acc ^ y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4] ^ y[5] ^ y[6];
}

// --- 3. int32_t len=8 (full AVX2 <8 x i32> vector width) ---
extern "C" std::int32_t src_sa_row_col_i32_len8(
    std::int32_t a0, std::int32_t a1, std::int32_t a2, std::int32_t a3,
    std::int32_t a4, std::int32_t a5, std::int32_t a6, std::int32_t a7,
    std::int32_t x0, std::int32_t x1, std::int32_t x2, std::int32_t x3,
    std::int32_t x4, std::int32_t x5, std::int32_t x6, std::int32_t x7,
    std::int32_t y0, std::int32_t y1, std::int32_t y2, std::int32_t y3,
    std::int32_t y4, std::int32_t y5, std::int32_t y6, std::int32_t y7,
    std::int32_t xi
) noexcept {
    const std::int32_t row[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const std::int32_t x[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    std::int32_t y[8] = {y0, y1, y2, y3, y4, y5, y6, y7};
    std::int32_t acc = 0;
    keisan::detail::self_adjoint_row_col_acc_scalar(row, x, y, xi, 8, acc);
    return acc ^ y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4] ^ y[5] ^ y[6] ^ y[7];
}

extern "C" std::int32_t tgt_sa_row_col_i32_len8(
    std::int32_t a0, std::int32_t a1, std::int32_t a2, std::int32_t a3,
    std::int32_t a4, std::int32_t a5, std::int32_t a6, std::int32_t a7,
    std::int32_t x0, std::int32_t x1, std::int32_t x2, std::int32_t x3,
    std::int32_t x4, std::int32_t x5, std::int32_t x6, std::int32_t x7,
    std::int32_t y0, std::int32_t y1, std::int32_t y2, std::int32_t y3,
    std::int32_t y4, std::int32_t y5, std::int32_t y6, std::int32_t y7,
    std::int32_t xi
) noexcept {
    const std::int32_t row[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const std::int32_t x[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    std::int32_t y[8] = {y0, y1, y2, y3, y4, y5, y6, y7};
    std::int32_t acc = 0;
    keisan::detail::self_adjoint_row_col_acc_simd(row, x, y, xi, 8, acc);
    return acc ^ y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4] ^ y[5] ^ y[6] ^ y[7];
}

// --- 4. int32_t len=11 (AVX2 <8 x i32> block + scalar tail) ---
extern "C" std::int32_t src_sa_row_col_i32_len11(
    std::int32_t a0, std::int32_t a1, std::int32_t a2, std::int32_t a3,
    std::int32_t a4, std::int32_t a5, std::int32_t a6, std::int32_t a7,
    std::int32_t a8, std::int32_t a9, std::int32_t a10,
    std::int32_t x0, std::int32_t x1, std::int32_t x2, std::int32_t x3,
    std::int32_t x4, std::int32_t x5, std::int32_t x6, std::int32_t x7,
    std::int32_t x8, std::int32_t x9, std::int32_t x10,
    std::int32_t y0, std::int32_t y1, std::int32_t y2, std::int32_t y3,
    std::int32_t y4, std::int32_t y5, std::int32_t y6, std::int32_t y7,
    std::int32_t y8, std::int32_t y9, std::int32_t y10,
    std::int32_t xi
) noexcept {
    const std::int32_t row[11] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10};
    const std::int32_t x[11] = {x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10};
    std::int32_t y[11] = {y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10};
    std::int32_t acc = 0;
    keisan::detail::self_adjoint_row_col_acc_scalar(row, x, y, xi, 11, acc);
    return acc ^ y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4] ^ y[5] ^ y[6] ^ y[7] ^ y[8] ^ y[9] ^ y[10];
}

extern "C" std::int32_t tgt_sa_row_col_i32_len11(
    std::int32_t a0, std::int32_t a1, std::int32_t a2, std::int32_t a3,
    std::int32_t a4, std::int32_t a5, std::int32_t a6, std::int32_t a7,
    std::int32_t a8, std::int32_t a9, std::int32_t a10,
    std::int32_t x0, std::int32_t x1, std::int32_t x2, std::int32_t x3,
    std::int32_t x4, std::int32_t x5, std::int32_t x6, std::int32_t x7,
    std::int32_t x8, std::int32_t x9, std::int32_t x10,
    std::int32_t y0, std::int32_t y1, std::int32_t y2, std::int32_t y3,
    std::int32_t y4, std::int32_t y5, std::int32_t y6, std::int32_t y7,
    std::int32_t y8, std::int32_t y9, std::int32_t y10,
    std::int32_t xi
) noexcept {
    const std::int32_t row[11] = {a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10};
    const std::int32_t x[11] = {x0, x1, x2, x3, x4, x5, x6, x7, x8, x9, x10};
    std::int32_t y[11] = {y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10};
    std::int32_t acc = 0;
    keisan::detail::self_adjoint_row_col_acc_simd(row, x, y, xi, 11, acc);
    return acc ^ y[0] ^ y[1] ^ y[2] ^ y[3] ^ y[4] ^ y[5] ^ y[6] ^ y[7] ^ y[8] ^ y[9] ^ y[10];
}

// --- 5. Lower symmetric 3x3 matvec (opposite triangle poisoned) vs dense reference ---
extern "C" std::int64_t src_sa_matvec_lower_3x3_i64(
    std::int64_t a00,
    std::int64_t a10, std::int64_t a11,
    std::int64_t a20, std::int64_t a21, std::int64_t a22,
    std::int64_t x0, std::int64_t x1, std::int64_t x2
) noexcept {
    const std::int64_t A[9] = {a00, a10, a20, a10, a11, a21, a20, a21, a22};
    const std::int64_t x[3] = {x0, x1, x2};
    std::int64_t y[3] = {};
    for (std::size_t i = 0; i < 3; ++i) {
        std::int64_t s = 0;
        for (std::size_t j = 0; j < 3; ++j) {
            s += A[i * 3 + j] * x[j];
        }
        y[i] = s;
    }
    return y[0] ^ y[1] ^ y[2];
}

extern "C" std::int64_t tgt_sa_matvec_lower_3x3_i64(
    std::int64_t a00,
    std::int64_t a10, std::int64_t a11,
    std::int64_t a20, std::int64_t a21, std::int64_t a22,
    std::int64_t x0, std::int64_t x1, std::int64_t x2
) noexcept {
    const std::int64_t S[9] = {a00, 12345, -67890, a10, a11, 54321, a20, a21, a22};
    const std::int64_t x[3] = {x0, x1, x2};
    std::int64_t y[3] = {};
    keisan::detail::self_adjoint_matvec_noalias<keisan::UpLo::Lower, false>(S, 3, 3, x, y);
    return y[0] ^ y[1] ^ y[2];
}

// --- 6. Upper symmetric 2x2 matvec (opposite triangle poisoned) vs dense reference ---
extern "C" std::int64_t src_sa_matvec_upper_2x2_i64(
    std::int64_t a00, std::int64_t a01,
    std::int64_t a11,
    std::int64_t x0, std::int64_t x1
) noexcept {
    const std::int64_t A[4] = {a00, a01, a01, a11};
    const std::int64_t x[2] = {x0, x1};
    std::int64_t y[2] = {};
    for (std::size_t i = 0; i < 2; ++i) {
        std::int64_t s = 0;
        for (std::size_t j = 0; j < 2; ++j) {
            s += A[i * 2 + j] * x[j];
        }
        y[i] = s;
    }
    return y[0] ^ y[1];
}

extern "C" std::int64_t tgt_sa_matvec_upper_2x2_i64(
    std::int64_t a00, std::int64_t a01,
    std::int64_t a11,
    std::int64_t x0, std::int64_t x1
) noexcept {
    const std::int64_t S[4] = {a00, a01, 12345, a11};
    const std::int64_t x[2] = {x0, x1};
    std::int64_t y[2] = {};
    keisan::detail::self_adjoint_matvec_noalias<keisan::UpLo::Upper, false>(S, 2, 2, x, y);
    return y[0] ^ y[1];
}
