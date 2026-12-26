// Alive2 LLVM-IR equivalence harness comparing disjoint noalias view/tensor fast paths
// against scalar reference kernels under -fno-fast-math -ffp-contract=off.
#define KEISAN_NO_CHECKS
#define KEISAN_NO_EXCEPTIONS
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "keisan/views.hpp"

// --- 1. matvec_noalias (int64_t, 2x2 contiguous) vs scalar reference ---
extern "C" std::int64_t src_matvec_noalias_i64_r1(
    std::int64_t a00, std::int64_t a01, std::int64_t a10, std::int64_t a11,
    std::int64_t x0, std::int64_t x1
) noexcept {
    const std::int64_t A[4] = {a00, a01, a10, a11};
    const std::int64_t x[2] = {x0, x1};
    std::int64_t y[2] = {};
    for (std::size_t r = 0; r < 2; ++r) {
        std::int64_t s = 0;
        for (std::size_t c = 0; c < 2; ++c) {
            s += A[r * 2 + c] * x[c];
        }
        y[r] = s;
    }
    return y[1];
}

extern "C" std::int64_t tgt_matvec_noalias_i64_r1(
    std::int64_t a00, std::int64_t a01, std::int64_t a10, std::int64_t a11,
    std::int64_t x0, std::int64_t x1
) noexcept {
    const std::int64_t A[4] = {a00, a01, a10, a11};
    const std::int64_t x[2] = {x0, x1};
    std::int64_t y[2] = {};
    keisan::detail::matvec_noalias<2, 2>(A, x, y, 2, 2, 2);
    return y[1];
}

// --- 2. matvec_noalias (int64_t, strided 2x3, row_stride=4) vs scalar reference ---
extern "C" std::int64_t src_matvec_strided_i64_r1(
    std::int64_t a00, std::int64_t a01, std::int64_t a02,
    std::int64_t a10, std::int64_t a11, std::int64_t a12,
    std::int64_t x0, std::int64_t x1, std::int64_t x2
) noexcept {
    const std::int64_t A[8] = {a00, a01, a02, 0, a10, a11, a12, 0};
    const std::int64_t x[3] = {x0, x1, x2};
    std::int64_t y[2] = {};
    for (std::size_t r = 0; r < 2; ++r) {
        std::int64_t s = 0;
        for (std::size_t c = 0; c < 3; ++c) {
            s += A[r * 4 + c] * x[c];
        }
        y[r] = s;
    }
    return y[1];
}

extern "C" std::int64_t tgt_matvec_strided_i64_r1(
    std::int64_t a00, std::int64_t a01, std::int64_t a02,
    std::int64_t a10, std::int64_t a11, std::int64_t a12,
    std::int64_t x0, std::int64_t x1, std::int64_t x2
) noexcept {
    const std::int64_t A[8] = {a00, a01, a02, 0, a10, a11, a12, 0};
    const std::int64_t x[3] = {x0, x1, x2};
    std::int64_t y[2] = {};
    keisan::detail::matvec_noalias<2, 3>(A, x, y, 2, 3, 4);
    return y[1];
}

// --- 3. matvec_transposed_noalias (int64_t, 2x3) vs scalar reference ---
extern "C" std::int64_t src_matvec_transposed_i64_c2(
    std::int64_t a00, std::int64_t a01, std::int64_t a02,
    std::int64_t a10, std::int64_t a11, std::int64_t a12,
    std::int64_t x0, std::int64_t x1
) noexcept {
    const std::int64_t A[6] = {a00, a01, a02, a10, a11, a12};
    const std::int64_t x[2] = {x0, x1};
    std::int64_t y[3] = {};
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            y[c] += A[r * 3 + c] * x[r];
        }
    }
    return y[2];
}

extern "C" std::int64_t tgt_matvec_transposed_i64_c2(
    std::int64_t a00, std::int64_t a01, std::int64_t a02,
    std::int64_t a10, std::int64_t a11, std::int64_t a12,
    std::int64_t x0, std::int64_t x1
) noexcept {
    const std::int64_t A[6] = {a00, a01, a02, a10, a11, a12};
    const std::int64_t x[2] = {x0, x1};
    std::int64_t y[3] = {};
    keisan::detail::matvec_transposed_noalias<2, 3>(A, x, y, 2, 3, 3);
    return y[2];
}

// --- 4. gemm_micro_kernel_scalar (int64_t, 2x2x2, beta != 0 and beta == 0) ---
extern "C" std::int64_t src_gemm_micro_beta_i64(
    std::int64_t a00, std::int64_t a01, std::int64_t a10, std::int64_t a11,
    std::int64_t b00, std::int64_t b01, std::int64_t b10, std::int64_t b11,
    std::int64_t c00, std::int64_t c01, std::int64_t c10, std::int64_t c11
) noexcept {
    const std::int64_t A[4] = {a00, a01, a10, a11};
    const std::int64_t B[4] = {b00, b01, b10, b11};
    std::int64_t C[4] = {c00, c01, c10, c11};
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            std::int64_t acc = 0;
            for (std::size_t p = 0; p < 2; ++p) {
                acc += A[i * 2 + p] * B[p * 2 + j];
            }
            C[i * 2 + j] = std::int64_t{2} * acc + std::int64_t{3} * C[i * 2 + j];
        }
    }
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}

extern "C" std::int64_t tgt_gemm_micro_beta_i64(
    std::int64_t a00, std::int64_t a01, std::int64_t a10, std::int64_t a11,
    std::int64_t b00, std::int64_t b01, std::int64_t b10, std::int64_t b11,
    std::int64_t c00, std::int64_t c01, std::int64_t c10, std::int64_t c11
) noexcept {
    // packed_a is column-major [k * mr + i], packed_b is row-major [k * nr + j]
    const std::int64_t packed_a[4] = {a00, a10, a01, a11};
    const std::int64_t packed_b[4] = {b00, b01, b10, b11};
    std::int64_t C[4] = {c00, c01, c10, c11};
    keisan::detail::gemm_micro_kernel_scalar(
        2, 2, 2, std::int64_t{2}, packed_a, packed_b, std::int64_t{3}, C, 2, 2, 2);
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}

extern "C" std::int64_t src_gemm_micro_zero_beta_i64(
    std::int64_t a00, std::int64_t a01, std::int64_t a10, std::int64_t a11,
    std::int64_t b00, std::int64_t b01, std::int64_t b10, std::int64_t b11
) noexcept {
    const std::int64_t A[4] = {a00, a01, a10, a11};
    const std::int64_t B[4] = {b00, b01, b10, b11};
    std::int64_t C[4] = {};
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            std::int64_t acc = 0;
            for (std::size_t p = 0; p < 2; ++p) {
                acc += A[i * 2 + p] * B[p * 2 + j];
            }
            C[i * 2 + j] = std::int64_t{2} * acc;
        }
    }
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}

extern "C" std::int64_t tgt_gemm_micro_zero_beta_i64(
    std::int64_t a00, std::int64_t a01, std::int64_t a10, std::int64_t a11,
    std::int64_t b00, std::int64_t b01, std::int64_t b10, std::int64_t b11
) noexcept {
    const std::int64_t packed_a[4] = {a00, a10, a01, a11};
    const std::int64_t packed_b[4] = {b00, b01, b10, b11};
    std::int64_t C[4] = {};
    keisan::detail::gemm_micro_kernel_scalar(
        2, 2, 2, std::int64_t{2}, packed_a, packed_b, std::int64_t{0}, C, 2, 2, 2);
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}

// --- 5. scale_slice / axpy_slice (used by contract_axis_rect_noalias) ---
extern "C" std::int64_t src_contract_scale_axpy_i64(
    std::int64_t m0, std::int64_t m1,
    std::int64_t s0_0, std::int64_t s0_1, std::int64_t s0_2, std::int64_t s0_3,
    std::int64_t s1_0, std::int64_t s1_1, std::int64_t s1_2, std::int64_t s1_3
) noexcept {
    const std::int64_t in0[4] = {s0_0, s0_1, s0_2, s0_3};
    const std::int64_t in1[4] = {s1_0, s1_1, s1_2, s1_3};
    std::int64_t out[4] = {};
    for (std::size_t i = 0; i < 4; ++i) {
        out[i] = m0 * in0[i] + m1 * in1[i];
    }
    return out[0] ^ out[1] ^ out[2] ^ out[3];
}

extern "C" std::int64_t tgt_contract_scale_axpy_i64(
    std::int64_t m0, std::int64_t m1,
    std::int64_t s0_0, std::int64_t s0_1, std::int64_t s0_2, std::int64_t s0_3,
    std::int64_t s1_0, std::int64_t s1_1, std::int64_t s1_2, std::int64_t s1_3
) noexcept {
    const std::int64_t in0[4] = {s0_0, s0_1, s0_2, s0_3};
    const std::int64_t in1[4] = {s1_0, s1_1, s1_2, s1_3};
    std::int64_t out[4] = {};
    keisan::detail::scale_slice<4>(out, in0, m0, 4);
    keisan::detail::axpy_slice<4>(out, in1, m1, 4);
    return out[0] ^ out[1] ^ out[2] ^ out[3];
}

// --- 6. contract_nd_direct_zero_alloc (int64_t, 2x3 * 3x2) vs scalar reference ---
extern "C" std::int64_t src_contract_nd_noalias_i64(
    std::int64_t a00, std::int64_t a01, std::int64_t a02,
    std::int64_t a10, std::int64_t a11, std::int64_t a12,
    std::int64_t b00, std::int64_t b01,
    std::int64_t b10, std::int64_t b11,
    std::int64_t b20, std::int64_t b21,
    std::int64_t alpha
) noexcept {
    const std::int64_t A[6] = {a00, a01, a02, a10, a11, a12};
    const std::int64_t B[6] = {b00, b01, b10, b11, b20, b21};
    std::int64_t C[4] = {};
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            std::int64_t acc = 0;
            for (std::size_t p = 0; p < 3; ++p) {
                acc += A[i * 3 + p] * B[p * 2 + j];
            }
            C[i * 2 + j] = alpha * acc;
        }
    }
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}

extern "C" std::int64_t tgt_contract_nd_noalias_i64(
    std::int64_t a00, std::int64_t a01, std::int64_t a02,
    std::int64_t a10, std::int64_t a11, std::int64_t a12,
    std::int64_t b00, std::int64_t b01,
    std::int64_t b10, std::int64_t b11,
    std::int64_t b20, std::int64_t b21,
    std::int64_t alpha
) noexcept {
    const std::int64_t A[6] = {a00, a01, a02, a10, a11, a12};
    const std::int64_t B[6] = {b00, b01, b10, b11, b20, b21};
    std::int64_t C[4] = {};
    const std::array<std::size_t, 2> sh_a{2, 3};
    const std::array<std::ptrdiff_t, 2> st_a{3, 1};
    const std::array<std::size_t, 2> sh_b{3, 2};
    const std::array<std::ptrdiff_t, 2> st_b{2, 1};
    const std::array<std::size_t, 2> sh_c{2, 2};
    const std::array<std::ptrdiff_t, 2> st_c{2, 1};
    const std::array<std::size_t, 1> ax_a{1};
    const std::array<std::size_t, 1> ax_b{0};
    const std::array<std::size_t, 1> fr_a{0};
    const std::array<std::size_t, 1> fr_b{1};
    keisan::detail::contract_nd_direct_zero_alloc(
        A, sh_a, st_a, B, sh_b, st_b, C, sh_c, st_c,
        ax_a, ax_b, fr_a, fr_b, 2, 2, 3, alpha, std::int64_t{0});
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}

// --- 7. contract_nd_direct_zero_alloc with negative stride (reversed A) ---
extern "C" std::int64_t src_contract_nd_neg_stride_i64(
    std::int64_t a00, std::int64_t a01, std::int64_t a02,
    std::int64_t a10, std::int64_t a11, std::int64_t a12,
    std::int64_t b00, std::int64_t b01,
    std::int64_t b10, std::int64_t b11,
    std::int64_t b20, std::int64_t b21
) noexcept {
    const std::int64_t A[6] = {a00, a01, a02, a10, a11, a12};
    const std::int64_t B[6] = {b00, b01, b10, b11, b20, b21};
    std::int64_t C[4] = {};
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            std::int64_t acc = 0;
            for (std::size_t p = 0; p < 3; ++p) {
                acc += A[i * 3 + p] * B[p * 2 + j];
            }
            C[i * 2 + j] = acc;
        }
    }
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}

extern "C" std::int64_t tgt_contract_nd_neg_stride_i64(
    std::int64_t a00, std::int64_t a01, std::int64_t a02,
    std::int64_t a10, std::int64_t a11, std::int64_t a12,
    std::int64_t b00, std::int64_t b01,
    std::int64_t b10, std::int64_t b11,
    std::int64_t b20, std::int64_t b21
) noexcept {
    const std::int64_t A_rev[6] = {a12, a11, a10, a02, a01, a00};
    const std::int64_t B[6] = {b00, b01, b10, b11, b20, b21};
    std::int64_t C[4] = {};
    const std::array<std::size_t, 2> sh_a{2, 3};
    const std::array<std::ptrdiff_t, 2> st_a{-3, -1};
    const std::array<std::size_t, 2> sh_b{3, 2};
    const std::array<std::ptrdiff_t, 2> st_b{2, 1};
    const std::array<std::size_t, 2> sh_c{2, 2};
    const std::array<std::ptrdiff_t, 2> st_c{2, 1};
    const std::array<std::size_t, 1> ax_a{1};
    const std::array<std::size_t, 1> ax_b{0};
    const std::array<std::size_t, 1> fr_a{0};
    const std::array<std::size_t, 1> fr_b{1};
    keisan::detail::contract_nd_direct_zero_alloc(
        A_rev + 5, sh_a, st_a, B, sh_b, st_b, C, sh_c, st_c,
        ax_a, ax_b, fr_a, fr_b, 2, 2, 3, std::int64_t{1}, std::int64_t{0});
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}
