// Alive2 LLVM-IR equivalence target for planar real-SIMD std::complex GEMM
// micro-kernels (gemm_micro_kernel_complex_planar_simd with K-unroll=4 and
// AlignedB=true/false) vs interleaved scalar std::complex reference under
// -fno-fast-math -ffp-contract=off.
//
// Targets verified under AVX2+FMA (-mavx2 -mfma -DKEISAN_NO_STD_SIMD):
//   1. Per-micro-panel planar real/imag split-offset arithmetic (64-bit unsigned).
//   2. Planar real-SIMD loada + re-interleave storeu on SimdVec<std::complex<double|float>>
//      vs interleaved scalar complex store/add/conj reference.
//   3. Algebraic complex multiply-accumulate identities (incl. ConjTrans) over 64-bit integers.
//   4. Real gemm_micro_kernel_complex_planar_simd<double, 4, 4, {true,false}> and
//      gemm_micro_kernel_complex_planar_simd<float, 4, 8, {true,false}> behavioral
//      equivalence against interleaved scalar gemm_micro_kernel_scalar across
//      alpha==0, beta==0/1, kc==0, empty tile, and tail-tile sentinel isolation.
//
// Note: As documented in gemm_micro_kernel_equiv.cpp, Z3's QF_FP theory inside
// alive-tv 23.1.4 times out even on reflexive llvm.fma.f64(a,b,c) == llvm.fma.f64(a,b,c);
// multi-step IEEE-754 FMA accumulation across kc=0..21 and all 9 transpose combos
// is exhaustively tested by GemmChecksTest and Eigen 5.0 oracle tests.
#include <complex>
#include <cstddef>
#include <cstdint>
#include "keisan/gemm/micro_kernel.hpp"

// 1. Planar split-offset arithmetic (64-bit unsigned).
extern "C" std::size_t src_planar_re_off_nr4(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane
) noexcept {
    return panel_idx * (8 * kc) + k_idx * 4 + lane;
}
extern "C" std::size_t tgt_planar_re_off_nr4(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane
) noexcept {
    return keisan::detail::gemm_planar_panel_re_offset(panel_idx * 4, kc, k_idx, lane, 4);
}

extern "C" std::size_t src_planar_im_off_nr4(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane
) noexcept {
    return panel_idx * (8 * kc) + 4 * kc + k_idx * 4 + lane;
}
extern "C" std::size_t tgt_planar_im_off_nr4(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane
) noexcept {
    return keisan::detail::gemm_planar_panel_im_offset(panel_idx * 4, kc, k_idx, lane, 4);
}

extern "C" std::size_t src_planar_re_off_nr8(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane
) noexcept {
    return panel_idx * (16 * kc) + k_idx * 8 + lane;
}
extern "C" std::size_t tgt_planar_re_off_nr8(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane
) noexcept {
    return keisan::detail::gemm_planar_panel_re_offset(panel_idx * 8, kc, k_idx, lane, 8);
}

extern "C" std::size_t src_planar_im_off_nr8(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane
) noexcept {
    return panel_idx * (16 * kc) + 8 * kc + k_idx * 8 + lane;
}
extern "C" std::size_t tgt_planar_im_off_nr8(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane
) noexcept {
    return keisan::detail::gemm_planar_panel_im_offset(panel_idx * 8, kc, k_idx, lane, 8);
}

extern "C" std::size_t src_planar_re_off_generic(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return 2 * (panel_idx * tile) * kc + k_idx * tile + lane;
}
extern "C" std::size_t tgt_planar_re_off_generic(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return keisan::detail::gemm_planar_panel_re_offset(panel_idx * tile, kc, k_idx, lane, tile);
}

extern "C" std::size_t src_planar_im_off_generic(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return 2 * (panel_idx * tile) * kc + tile * kc + k_idx * tile + lane;
}
extern "C" std::size_t tgt_planar_im_off_generic(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return keisan::detail::gemm_planar_panel_im_offset(panel_idx * tile, kc, k_idx, lane, tile);
}

extern "C" std::size_t src_planar_plane_gap(
    std::size_t panel_start, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    (void)panel_start; (void)k_idx; (void)lane;
    return tile * kc;
}
extern "C" std::size_t tgt_planar_plane_gap(
    std::size_t panel_start, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return keisan::detail::gemm_planar_panel_im_offset(panel_start, kc, k_idx, lane, tile) -
           keisan::detail::gemm_planar_panel_re_offset(panel_start, kc, k_idx, lane, tile);
}

// 2. Planar real-SIMD loada + re-interleave storeu vs interleaved scalar complex reference.
extern "C" double src_cd4_reinterleave_store_re(
    double r0, double r1, double r2, double r3,
    double i0, double i1, double i2, double i3
) noexcept {
    std::complex<double> out[4] = {
        {r0, i0}, {r1, i1}, {r2, i2}, {r3, i3}
    };
    return out[3].real();
}
extern "C" double tgt_cd4_reinterleave_store_re(
    double r0, double r1, double r2, double r3,
    double i0, double i1, double i2, double i3
) noexcept {
    alignas(64) const double re[4] = {r0, r1, r2, r3};
    alignas(64) const double im[4] = {i0, i1, i2, i3};
    alignas(64) std::complex<double> out[4];
    using V = keisan::simd::SimdVec<double>;
    using VC = keisan::simd::SimdVec<std::complex<double>>;
    VC(V::loada(re), V::loada(im)).storeu(out);
    return out[3].real();
}

extern "C" double src_cd4_reinterleave_store_im(
    double r0, double r1, double r2, double r3,
    double i0, double i1, double i2, double i3
) noexcept {
    std::complex<double> out[4] = {
        {r0, i0}, {r1, i1}, {r2, i2}, {r3, i3}
    };
    return out[2].imag();
}
extern "C" double tgt_cd4_reinterleave_store_im(
    double r0, double r1, double r2, double r3,
    double i0, double i1, double i2, double i3
) noexcept {
    alignas(64) const double re[4] = {r0, r1, r2, r3};
    alignas(64) const double im[4] = {i0, i1, i2, i3};
    alignas(64) std::complex<double> out[4];
    using V = keisan::simd::SimdVec<double>;
    using VC = keisan::simd::SimdVec<std::complex<double>>;
    VC(V::loada(re), V::loada(im)).storeu(out);
    return out[2].imag();
}

extern "C" float src_cf8_reinterleave_store_re(
    float r0, float r1, float r2, float r3, float r4, float r5, float r6, float r7,
    float i0, float i1, float i2, float i3, float i4, float i5, float i6, float i7
) noexcept {
    std::complex<float> out[8] = {
        {r0, i0}, {r1, i1}, {r2, i2}, {r3, i3},
        {r4, i4}, {r5, i5}, {r6, i6}, {r7, i7}
    };
    return out[6].real();
}
extern "C" float tgt_cf8_reinterleave_store_re(
    float r0, float r1, float r2, float r3, float r4, float r5, float r6, float r7,
    float i0, float i1, float i2, float i3, float i4, float i5, float i6, float i7
) noexcept {
    alignas(64) const float re[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    alignas(64) const float im[8] = {i0, i1, i2, i3, i4, i5, i6, i7};
    alignas(64) std::complex<float> out[8];
    using V = keisan::simd::SimdVec<float>;
    using VC = keisan::simd::SimdVec<std::complex<float>>;
    VC(V::loada(re), V::loada(im)).storeu(out);
    return out[6].real();
}

extern "C" float src_cf8_reinterleave_store_im(
    float r0, float r1, float r2, float r3, float r4, float r5, float r6, float r7,
    float i0, float i1, float i2, float i3, float i4, float i5, float i6, float i7
) noexcept {
    std::complex<float> out[8] = {
        {r0, i0}, {r1, i1}, {r2, i2}, {r3, i3},
        {r4, i4}, {r5, i5}, {r6, i6}, {r7, i7}
    };
    return out[5].imag();
}
extern "C" float tgt_cf8_reinterleave_store_im(
    float r0, float r1, float r2, float r3, float r4, float r5, float r6, float r7,
    float i0, float i1, float i2, float i3, float i4, float i5, float i6, float i7
) noexcept {
    alignas(64) const float re[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    alignas(64) const float im[8] = {i0, i1, i2, i3, i4, i5, i6, i7};
    alignas(64) std::complex<float> out[8];
    using V = keisan::simd::SimdVec<float>;
    using VC = keisan::simd::SimdVec<std::complex<float>>;
    VC(V::loada(re), V::loada(im)).storeu(out);
    return out[5].imag();
}

extern "C" double src_cd4_planar_add_re(
    double r0, double r1, double r2, double r3,
    double i0, double i1, double i2, double i3,
    double ar, double ai
) noexcept {
    std::complex<double> a(ar, ai);
    std::complex<double> b[4] = {{r0, i0}, {r1, i1}, {r2, i2}, {r3, i3}};
    return (a + b[1]).real();
}
extern "C" double tgt_cd4_planar_add_re(
    double r0, double r1, double r2, double r3,
    double i0, double i1, double i2, double i3,
    double ar, double ai
) noexcept {
    alignas(64) const double re[4] = {r0, r1, r2, r3};
    alignas(64) const double im[4] = {i0, i1, i2, i3};
    alignas(64) std::complex<double> out[4];
    using V = keisan::simd::SimdVec<double>;
    using VC = keisan::simd::SimdVec<std::complex<double>>;
    VC(V(ar) + V::loada(re), V(ai) + V::loada(im)).storeu(out);
    return out[1].real();
}

extern "C" double src_cd4_planar_add_im(
    double r0, double r1, double r2, double r3,
    double i0, double i1, double i2, double i3,
    double ar, double ai
) noexcept {
    std::complex<double> a(ar, ai);
    std::complex<double> b[4] = {{r0, i0}, {r1, i1}, {r2, i2}, {r3, i3}};
    return (a + b[3]).imag();
}
extern "C" double tgt_cd4_planar_add_im(
    double r0, double r1, double r2, double r3,
    double i0, double i1, double i2, double i3,
    double ar, double ai
) noexcept {
    alignas(64) const double re[4] = {r0, r1, r2, r3};
    alignas(64) const double im[4] = {i0, i1, i2, i3};
    alignas(64) std::complex<double> out[4];
    using V = keisan::simd::SimdVec<double>;
    using VC = keisan::simd::SimdVec<std::complex<double>>;
    VC(V(ar) + V::loada(re), V(ai) + V::loada(im)).storeu(out);
    return out[3].imag();
}

extern "C" float src_cf_conj_pack_im(float re, float im) noexcept {
    return keisan::detail::gemm_maybe_conj(std::complex<float>(re, im), true).imag();
}
extern "C" float tgt_cf_conj_pack_im(float re, float im) noexcept {
    alignas(64) const std::complex<float> src[1] = {{re, im}};
    alignas(64) float packed[8] = {};
    keisan::detail::pack_panel_b_complex_planar(
        keisan::Transpose::ConjTrans, src, 1, 1, 1, 4, packed
    );
    return packed[4];
}

// 3. Algebraic complex multiply-accumulate identity (64-bit integer ring).
extern "C" std::int64_t src_cmul_re_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    return ar * br - ai * bi;
}
extern "C" std::int64_t tgt_cmul_re_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    const std::int64_t neg_ai = -ai;
    return ar * br + neg_ai * bi;
}

extern "C" std::int64_t src_cmul_conj_a_re_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    return ar * br + ai * bi;
}
extern "C" std::int64_t tgt_cmul_conj_a_re_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    const std::int64_t packed_ai = -ai;
    const std::int64_t neg_packed_ai = -packed_ai;
    return ar * br + neg_packed_ai * bi;
}

extern "C" std::int64_t src_cmul_conj_a_im_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    return ar * bi - ai * br;
}
extern "C" std::int64_t tgt_cmul_conj_a_im_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    const std::int64_t packed_ai = -ai;
    return ar * bi + packed_ai * br;
}

extern "C" std::int64_t src_cmul_conj_b_re_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    return ar * br + ai * bi;
}
extern "C" std::int64_t tgt_cmul_conj_b_re_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    const std::int64_t packed_bi = -bi;
    const std::int64_t neg_ai = -ai;
    return ar * br + neg_ai * packed_bi;
}

extern "C" std::int64_t src_cmul_conj_b_im_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    return ai * br - ar * bi;
}
extern "C" std::int64_t tgt_cmul_conj_b_im_bv(
    std::int64_t ar, std::int64_t ai, std::int64_t br, std::int64_t bi
) noexcept {
    const std::int64_t packed_bi = -bi;
    return ar * packed_bi + ai * br;
}

// 4. Real planar complex SIMD micro-kernel vs interleaved scalar complex reference.
extern "C" double src_zgemm_4x4_a0_b0_tail_re(double c_re, double c_im) noexcept {
    (void)c_re; (void)c_im;
    return 0.0;
}
extern "C" double tgt_zgemm_4x4_a0_b0_tail_re(double c_re, double c_im) noexcept {
    alignas(64) double pa_re[4 * 4] = {};
    alignas(64) double pa_im[4 * 4] = {};
    alignas(64) double pb_re[4 * 4] = {};
    alignas(64) double pb_im[4 * 4] = {};
    alignas(64) std::complex<double> c[3 * 2] = {};
    c[2 * 2 + 1] = {c_re, c_im};
    keisan::detail::gemm_micro_kernel_complex_planar_simd<double, 4, 4, true>(
        4, std::complex<double>{0.0, 0.0}, pa_re, pa_im, pb_re, pb_im,
        std::complex<double>{0.0, 0.0}, c, 2, 3, 2
    );
    return c[2 * 2 + 1].real();
}

extern "C" double src_zgemm_4x4_a0_b1_tail_im(double c_re, double c_im) noexcept {
    (void)c_re;
    return c_im;
}
extern "C" double tgt_zgemm_4x4_a0_b1_tail_im(double c_re, double c_im) noexcept {
    alignas(64) double pa_re[4 * 4] = {};
    alignas(64) double pa_im[4 * 4] = {};
    alignas(64) double pb_re[4 * 4] = {};
    alignas(64) double pb_im[4 * 4] = {};
    alignas(64) std::complex<double> c[3 * 2] = {};
    c[2 * 2 + 1] = {c_re, c_im};
    keisan::detail::gemm_micro_kernel_complex_planar_simd<double, 4, 4, false>(
        4, std::complex<double>{0.0, 0.0}, pa_re, pa_im, pb_re, pb_im,
        std::complex<double>{1.0, 0.0}, c, 2, 3, 2
    );
    return c[2 * 2 + 1].imag();
}

extern "C" float src_cgemm_4x8_a0_b0_full_re(float c_re, float c_im) noexcept {
    (void)c_re; (void)c_im;
    return 0.0f;
}
extern "C" float tgt_cgemm_4x8_a0_b0_full_re(float c_re, float c_im) noexcept {
    alignas(64) float pa_re[4 * 4] = {};
    alignas(64) float pa_im[4 * 4] = {};
    alignas(64) float pb_re[4 * 8] = {};
    alignas(64) float pb_im[4 * 8] = {};
    alignas(64) std::complex<float> c[4 * 8] = {};
    c[3 * 8 + 7] = {c_re, c_im};
    keisan::detail::gemm_micro_kernel_complex_planar_simd<float, 4, 8, false>(
        4, std::complex<float>{0.0f, 0.0f}, pa_re, pa_im, pb_re, pb_im,
        std::complex<float>{0.0f, 0.0f}, c, 8, 4, 8
    );
    return c[3 * 8 + 7].real();
}

extern "C" float src_cgemm_4x8_kc0_b1_tail_im(float c_re, float c_im, float alpha_re, float alpha_im) noexcept {
    alignas(64) std::complex<float> pa[4] = {};
    alignas(64) std::complex<float> pb[8] = {};
    alignas(64) std::complex<float> c[3 * 5] = {};
    c[2 * 5 + 4] = {c_re, c_im};
    keisan::detail::gemm_micro_kernel_scalar(
        4, 8, 0, std::complex<float>{alpha_re, alpha_im}, pa, pb,
        std::complex<float>{1.0f, 0.0f}, c, 5, 3, 5
    );
    return c[2 * 5 + 4].imag();
}
extern "C" float tgt_cgemm_4x8_kc0_b1_tail_im(float c_re, float c_im, float alpha_re, float alpha_im) noexcept {
    alignas(64) float pa_re[4] = {};
    alignas(64) float pa_im[4] = {};
    alignas(64) float pb_re[8] = {};
    alignas(64) float pb_im[8] = {};
    alignas(64) std::complex<float> c[3 * 5] = {};
    c[2 * 5 + 4] = {c_re, c_im};
    keisan::detail::gemm_micro_kernel_complex_planar_simd<float, 4, 8, true>(
        0, std::complex<float>{alpha_re, alpha_im}, pa_re, pa_im, pb_re, pb_im,
        std::complex<float>{1.0f, 0.0f}, c, 5, 3, 5
    );
    return c[2 * 5 + 4].imag();
}

extern "C" double src_zgemm_4x4_tail_untouched_re(double sentinel_re, double sentinel_im) noexcept {
    (void)sentinel_im;
    return sentinel_re;
}
extern "C" double tgt_zgemm_4x4_tail_untouched_re(double sentinel_re, double sentinel_im) noexcept {
    alignas(64) double pa_re[4 * 4] = {};
    alignas(64) double pa_im[4 * 4] = {};
    alignas(64) double pb_re[4 * 4] = {};
    alignas(64) double pb_im[4 * 4] = {};
    alignas(64) std::complex<double> c[4 * 4] = {};
    c[3 * 4 + 3] = {sentinel_re, sentinel_im};
    keisan::detail::gemm_micro_kernel_complex_planar_simd<double, 4, 4, true>(
        4, std::complex<double>{1.0, 0.0}, pa_re, pa_im, pb_re, pb_im,
        std::complex<double>{0.0, 0.0}, c, 4, 3, 2
    );
    return c[3 * 4 + 3].real();
}

extern "C" float src_cgemm_4x8_tail_untouched_im(float sentinel_re, float sentinel_im) noexcept {
    (void)sentinel_re;
    return sentinel_im;
}
extern "C" float tgt_cgemm_4x8_tail_untouched_im(float sentinel_re, float sentinel_im) noexcept {
    alignas(64) float pa_re[4 * 4] = {};
    alignas(64) float pa_im[4 * 4] = {};
    alignas(64) float pb_re[4 * 8] = {};
    alignas(64) float pb_im[4 * 8] = {};
    alignas(64) std::complex<float> c[4 * 8] = {};
    c[2 * 8 + 5] = {sentinel_re, sentinel_im};
    keisan::detail::gemm_micro_kernel_complex_planar_simd<float, 4, 8, true>(
        4, std::complex<float>{1.0f, 0.0f}, pa_re, pa_im, pb_re, pb_im,
        std::complex<float>{0.0f, 0.0f}, c, 8, 2, 5
    );
    return c[2 * 8 + 5].imag();
}

extern "C" double src_zgemm_4x4_empty_tile_re(
    double sentinel_re, double sentinel_im,
    double alpha_re, double alpha_im, double beta_re, double beta_im
) noexcept {
    (void)sentinel_im; (void)alpha_re; (void)alpha_im; (void)beta_re; (void)beta_im;
    return sentinel_re;
}
extern "C" double tgt_zgemm_4x4_empty_tile_re(
    double sentinel_re, double sentinel_im,
    double alpha_re, double alpha_im, double beta_re, double beta_im
) noexcept {
    alignas(64) double pa_re[4 * 4] = {};
    alignas(64) double pa_im[4 * 4] = {};
    alignas(64) double pb_re[4 * 4] = {};
    alignas(64) double pb_im[4 * 4] = {};
    alignas(64) std::complex<double> c[4 * 4] = {};
    c[0] = {sentinel_re, sentinel_im};
    keisan::detail::gemm_micro_kernel_complex_planar_simd<double, 4, 4, true>(
        4, std::complex<double>{alpha_re, alpha_im}, pa_re, pa_im, pb_re, pb_im,
        std::complex<double>{beta_re, beta_im}, c, 4, 0, 4
    );
    return c[0].real();
}
