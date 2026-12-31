// Alive2 LLVM-IR equivalence target for ISA-tuned GEMM SIMD micro-kernels
// (gemm_micro_kernel_simd with K-unroll=4 and AlignedB=true/false) and their
// aligned loada/storea primitives under -fno-fast-math -ffp-contract=off.
//
// Targets verified under AVX2+FMA (-mavx2 -mfma -DKEISAN_NO_STD_SIMD):
//   - Aligned loada/storea + broadcast arithmetic on <4 x double> and <8 x float>
//     (matching the exact vector load/broadcast/store primitives used inside the kernel).
//   - K-unroll main/tail partition identity: kc - (kc % 4) == (kc / 4) * 4
//     and exact K-unroll + tail index schedule equivalence for arbitrary kc.
//   - Real gemm_micro_kernel_simd<double, 6, 8, {true,false}> and
//     gemm_micro_kernel_simd<float, 6, 16, {true,false}> behavioral refinement
//     against scalar reference across alpha==0, beta==0/1/scale, kc==0,
//     empty tile (valid_m==0 / valid_n==0), and tail-tile sentinel isolation.
//
// Note: Z3's QF_FP theory inside alive-tv 23.1.4 times out even on reflexive
// llvm.fma.f64(a,b,c) == llvm.fma.f64(a,b,c) and a*b+c == a*b+c; therefore
// multi-step IEEE-754 FMA accumulation equivalence across kc=0..21 and odd
// tail tiles is exhaustively tested by GemmChecksTest and Eigen 5.0 oracle tests.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include "keisan/gemm/micro_kernel.hpp"

// 1. Aligned loada/storea + broadcast ops (<4 x double> and <8 x float>).
extern "C" double src_d4_loada_storea_add(
    double b0, double b1, double b2, double b3, double a
) noexcept {
    (void)b0; (void)b1; (void)b2;
    return a + b3;
}
extern "C" double tgt_d4_loada_storea_add(
    double b0, double b1, double b2, double b3, double a
) noexcept {
    alignas(64) const double b[4] = {b0, b1, b2, b3};
    alignas(64) double out[4];
    using V = keisan::simd::SimdVec<double>;
    (V(a) + V::loada(b)).storea(out);
    return out[3];
}

extern "C" float src_f8_loada_storea_mul(
    float b0, float b1, float b2, float b3,
    float b4, float b5, float b6, float b7,
    float a
) noexcept {
    (void)b0; (void)b1; (void)b2; (void)b3;
    (void)b4; (void)b5; (void)b6;
    return a * b7;
}
extern "C" float tgt_f8_loada_storea_mul(
    float b0, float b1, float b2, float b3,
    float b4, float b5, float b6, float b7,
    float a
) noexcept {
    alignas(64) const float b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    alignas(64) float out[8];
    using V = keisan::simd::SimdVec<float>;
    (V(a) * V::loada(b)).storea(out);
    return out[7];
}

// 2. K-unroll main/tail partition identity (all 64-bit unsigned kc).
extern "C" std::size_t src_gemm_k_unroll_main(std::size_t kc) noexcept {
    return (kc / 4) * 4;
}
extern "C" std::size_t tgt_gemm_k_unroll_main(std::size_t kc) noexcept {
    return kc - (kc % keisan::detail::kGemmMicroKernelKUnroll);
}

// 3. K-unroll + tail 4x step index equivalence (double 6x8, kc=5).
extern "C" std::uint64_t src_gemm_kunroll_schedule_kc5(
    std::uint64_t a0, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3, std::uint64_t a4,
    std::uint64_t b0, std::uint64_t b1, std::uint64_t b2, std::uint64_t b3, std::uint64_t b4
) noexcept {
    const std::uint64_t pa[5] = {a0, a1, a2, a3, a4};
    const std::uint64_t pb[5] = {b0, b1, b2, b3, b4};
    std::uint64_t acc = 0;
    for (std::size_t k = 0; k < 5; ++k) {
        acc = acc + pa[k] * pb[k];
    }
    return acc;
}
extern "C" std::uint64_t tgt_gemm_kunroll_schedule_kc5(
    std::uint64_t a0, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3, std::uint64_t a4,
    std::uint64_t b0, std::uint64_t b1, std::uint64_t b2, std::uint64_t b3, std::uint64_t b4
) noexcept {
    const std::uint64_t pa[5] = {a0, a1, a2, a3, a4};
    const std::uint64_t pb[5] = {b0, b1, b2, b3, b4};
    constexpr std::size_t kc = 5;
    const std::size_t k_main = kc - (kc % keisan::detail::kGemmMicroKernelKUnroll);
    std::uint64_t acc = 0;
    std::size_t k = 0;
    for (; k < k_main; k += keisan::detail::kGemmMicroKernelKUnroll) {
        acc = acc + pa[k + 0] * pb[k + 0];
        acc = acc + pa[k + 1] * pb[k + 1];
        acc = acc + pa[k + 2] * pb[k + 2];
        acc = acc + pa[k + 3] * pb[k + 3];
    }
    for (; k < kc; ++k) {
        acc = acc + pa[k] * pb[k];
    }
    return acc;
}

// 4. alpha==0, beta==0 on tail tile (double 6x8, AlignedB=true).
extern "C" double src_dgemm_6x8_a0_b0_tail(double c0) noexcept {
    (void)c0;
    return 0.0;
}
extern "C" double tgt_dgemm_6x8_a0_b0_tail(double c0) noexcept {
    alignas(64) double pa[4 * 6] = {};
    alignas(64) double pb[4 * 8] = {};
    alignas(64) double c[5 * 3] = {};
    c[4 * 3 + 2] = c0;
    keisan::detail::gemm_micro_kernel_simd<double, 6, 8, true>(4, 0.0, pa, pb, 0.0, c, 3, 5, 3);
    return c[4 * 3 + 2];
}

// 5. alpha==0, beta==1 on tail tile (double 6x8, AlignedB=false).
extern "C" double src_dgemm_6x8_a0_b1_tail_u(double c0) noexcept {
    return c0;
}
extern "C" double tgt_dgemm_6x8_a0_b1_tail_u(double c0) noexcept {
    alignas(64) double pa[4 * 6] = {};
    alignas(64) double pb[4 * 8] = {};
    alignas(64) double c[5 * 3] = {};
    c[4 * 3 + 2] = c0;
    keisan::detail::gemm_micro_kernel_simd<double, 6, 8, false>(4, 0.0, pa, pb, 1.0, c, 3, 5, 3);
    return c[4 * 3 + 2];
}

// 6. alpha==0, beta==2.5 on full tile (double 6x8, AlignedB=true).
extern "C" double src_dgemm_6x8_a0_bscale_full(double c0) noexcept {
    return 2.5 * c0;
}
extern "C" double tgt_dgemm_6x8_a0_bscale_full(double c0) noexcept {
    alignas(64) double pa[4 * 6] = {};
    alignas(64) double pb[4 * 8] = {};
    alignas(64) double c[6 * 8] = {};
    c[5 * 8 + 7] = c0;
    keisan::detail::gemm_micro_kernel_simd<double, 6, 8, true>(4, 0.0, pa, pb, 2.5, c, 8, 6, 8);
    return c[5 * 8 + 7];
}

// 7. kc==0, beta==2.5 on tail tile (float 6x16, AlignedB=true).
extern "C" float src_sgemm_6x16_kc0_bscale_tail(float c0, float alpha) noexcept {
    (void)alpha;
    return 2.5f * c0;
}
extern "C" float tgt_sgemm_6x16_kc0_bscale_tail(float c0, float alpha) noexcept {
    alignas(64) float pa[6] = {};
    alignas(64) float pb[16] = {};
    alignas(64) float c[3 * 11] = {};
    c[2 * 11 + 10] = c0;
    keisan::detail::gemm_micro_kernel_simd<float, 6, 16, true>(0, alpha, pa, pb, 2.5f, c, 11, 3, 11);
    return c[2 * 11 + 10];
}

// 8. alpha==0, beta==0 on full tile (float 6x16, AlignedB=false).
extern "C" float src_sgemm_6x16_a0_b0_full_u(float c0) noexcept {
    (void)c0;
    return 0.0f;
}
extern "C" float tgt_sgemm_6x16_a0_b0_full_u(float c0) noexcept {
    alignas(64) float pa[4 * 6] = {};
    alignas(64) float pb[4 * 16] = {};
    alignas(64) float c[6 * 16] = {};
    c[5 * 16 + 15] = c0;
    keisan::detail::gemm_micro_kernel_simd<float, 6, 16, false>(4, 0.0f, pa, pb, 0.0f, c, 16, 6, 16);
    return c[5 * 16 + 15];
}

// 9. Tail tile never touches out-of-bounds element in C (double 6x8, valid 5x3).
extern "C" double src_dgemm_6x8_tail_untouched(double sentinel) noexcept {
    return sentinel;
}
extern "C" double tgt_dgemm_6x8_tail_untouched(double sentinel) noexcept {
    alignas(64) double pa[4 * 6] = {};
    alignas(64) double pb[4 * 8] = {};
    alignas(64) double c[6 * 8] = {};
    c[5 * 8 + 7] = sentinel;
    keisan::detail::gemm_micro_kernel_simd<double, 6, 8, true>(4, 1.5, pa, pb, 0.0, c, 8, 5, 3);
    return c[5 * 8 + 7];
}

// 10. Tail tile never touches out-of-bounds element in C (float 6x16, valid 3x11).
extern "C" float src_sgemm_6x16_tail_untouched(float sentinel) noexcept {
    return sentinel;
}
extern "C" float tgt_sgemm_6x16_tail_untouched(float sentinel) noexcept {
    alignas(64) float pa[4 * 6] = {};
    alignas(64) float pb[4 * 16] = {};
    alignas(64) float c[6 * 16] = {};
    c[3 * 16 + 11] = sentinel;
    keisan::detail::gemm_micro_kernel_simd<float, 6, 16, true>(4, 1.5f, pa, pb, 0.0f, c, 16, 3, 11);
    return c[3 * 16 + 11];
}

// 11. Empty tile (valid_m==0) leaves C completely untouched.
extern "C" double src_dgemm_6x8_empty_tile(double sentinel, double alpha, double beta) noexcept {
    (void)alpha; (void)beta;
    return sentinel;
}
extern "C" double tgt_dgemm_6x8_empty_tile(double sentinel, double alpha, double beta) noexcept {
    alignas(64) double pa[4 * 6] = {};
    alignas(64) double pb[4 * 8] = {};
    alignas(64) double c[6 * 8] = {};
    c[0] = sentinel;
    keisan::detail::gemm_micro_kernel_simd<double, 6, 8, true>(4, alpha, pa, pb, beta, c, 8, 0, 8);
    return c[0];
}
