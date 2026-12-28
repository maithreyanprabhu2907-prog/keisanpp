#pragma once

// keisan/simd/math/exp_log.hpp - Wave 1 SIMD exponential, logarithm, and tanh functions
//
// Provides: exp, exp2, log, log2, expm1, log1p, tanh
// Plus extended-precision helpers for Wave 2/3 (pow, sinh, cosh, erf, erfc, lgamma, tgamma):
//   log_df, log2_df, exp_df, exp2_df, exp_scaled_pow2
//
// All polynomial coefficients and constants generated and verified via 512-bit MPFR Remez/Taylor.
// Original C++20 implementation, zero heap allocations, strict IEEE-754 compatibility.

#include "common.hpp"

namespace keisan::simd {

    namespace math_detail {

        // Fundamental constants (512-bit MPFR verified)
        inline constexpr float kLn2DfF32Hi = 0x1.62e43p-1f;
        inline constexpr float kLn2DfF32Lo = -0x1.05c61p-29f;
        inline constexpr float kLn2CwF32Hi = 0x1.62e4p-1f;
        inline constexpr float kLn2CwF32Mid = 0x1.7f7ep-20f;
        inline constexpr float kLn2CwF32Lo = -0x1.c610cap-37f;
        inline constexpr float kLn23F32Hi = 0x1.62e43p-1f;
        inline constexpr float kLn23F32Mid = -0x1.05c61p-29f;
        inline constexpr float kLn23F32Lo = -0x1.950d88p-54f;
        inline constexpr float kInvLn2F32 = 0x1.715476p+0f;
        inline constexpr float kLog2eDfF32Hi = 0x1.715476p+0f;
        inline constexpr float kLog2eDfF32Lo = 0x1.4ae0cp-26f;
        inline constexpr float kHalfLn2F32 = 0x1.62e43p-2f;
        inline constexpr float kSqrt2F32 = 0x1.6a09e6p+0f;

        inline constexpr double kLn2DfF64Hi = 0x1.62e42fefa39efp-1;
        inline constexpr double kLn2DfF64Lo = 0x1.abc9e3b39803fp-56;
        inline constexpr double kLn2CwF64Hi = 0x1.62e42fefa4p-1;
        inline constexpr double kLn2CwF64Mid = -0x1.8432a1b0e2p-43;
        inline constexpr double kLn2CwF64Lo = -0x1.8cff81a12a17ep-85;
        inline constexpr double kLn23F64Hi = 0x1.62e42fefa39efp-1;
        inline constexpr double kLn23F64Mid = 0x1.abc9e3b39803fp-56;
        inline constexpr double kLn23F64Lo = 0x1.7b57a079a1934p-111;
        inline constexpr double kInvLn2F64 = 0x1.71547652b82fep+0;
        inline constexpr double kLog2eDfF64Hi = 0x1.71547652b82fep+0;
        inline constexpr double kLog2eDfF64Lo = 0x1.777d0ffda0d24p-56;
        inline constexpr double kHalfLn2F64 = 0x1.62e42fefa39efp-2;
        inline constexpr double kSqrt2F64 = 0x1.6a09e667f3bcdp+0;
        inline constexpr double kQrt2F64 = 0x1.306fe0a31b715p+0;
        inline constexpr double kInvQrt2F64 = 0x1.ae89f995ad3adp-1;
        inline constexpr double kSqrt2DfF64Hi = 0x1.6a09e667f3bcdp+0;
        inline constexpr double kSqrt2DfF64Lo = -0x1.bdd3413b26456p-54;
        inline constexpr double kInvSqrt2DfF64Hi = 0x1.6a09e667f3bcdp-1;
        inline constexpr double kInvSqrt2DfF64Lo = -0x1.bdd3413b26456p-55;

        // EXP: (exp(r) - 1 - r) / r^2 on [-ln2/2, ln2/2]
        inline constexpr float kExpPolyF32[6] = {
            0x1p-1f,
            0x1.555556p-3f,
            0x1.5554eap-5f,
            0x1.1110acp-7f,
            0x1.6d4318p-10f,
            0x1.a17dfap-13f
        };
        inline constexpr double kExpPolyF64[11] = {
            0x1p-1,
            0x1.5555555555557p-3,
            0x1.5555555555558p-5,
            0x1.11111111100dfp-7,
            0x1.6c16c16c15201p-10,
            0x1.a01a01abe651dp-13,
            0x1.a01a01acf8f25p-16,
            0x1.71de0236f26c8p-19,
            0x1.27e4ccd26d29ap-22,
            0x1.af4dde3d63398p-26,
            0x1.1f8b44bf88a69p-29
        };

        // EXP2: (2^r - 1 - r*ln2) / r^2 on [-0.5, 0.5]
        inline constexpr float kExp2PolyF32[6] = {
            0x1.ebfbep-3f,
            0x1.c6b08ep-5f,
            0x1.3b2a54p-7f,
            0x1.5d877cp-10f,
            0x1.44138cp-13f,
            0x1.00c0e8p-16f
        };
        // Direct 2^r = 1 + r*P(r) on [-0.5, 0.5] (ln(2)^n / n!, n=1..7, max err <= 1 f32 ULP).
        inline constexpr float kExp2DirectF32[7] = {
            0x1.62e430p-1f,
            0x1.ebfbe0p-3f,
            0x1.c6b08ep-5f,
            0x1.3b2ab6p-7f,
            0x1.5d87fep-10f,
            0x1.430912p-13f,
            0x1.ffcbfcp-17f
        };
        inline constexpr double kExp2PolyF64[12] = {
            0x1.ebfbdff82c58fp-3,
            0x1.c6b08d704a0cp-5,
            0x1.3b2ab6fba4e79p-7,
            0x1.5d87fe78a6733p-10,
            0x1.430912f86b7dap-13,
            0x1.ffcbfc588943p-17,
            0x1.62c02242b88dcp-20,
            0x1.b5253d4467fb3p-24,
            0x1.e4cf10de658d8p-28,
            0x1.e8ca841cd79edp-32,
            0x1.c4a293b6e16b6p-36,
            0x1.822743bbd372dp-40
        };

        // EXPM1: (expm1(r) - r - 0.5*r^2) / r^3 on [-ln2/2, ln2/2]
        inline constexpr float kExpm1PolyF32[6] = {
            0x1.555556p-3f,
            0x1.555556p-5f,
            0x1.111112p-7f,
            0x1.6c16c2p-10f,
            0x1.a01a02p-13f,
            0x1.a01a02p-16f
        };
        inline constexpr double kExpm1PolyF64[11] = {
            0x1.5555555555555p-3,
            0x1.5555555555543p-5,
            0x1.11111111112c7p-7,
            0x1.6c16c16c2149dp-10,
            0x1.a01a019f3b808p-13,
            0x1.a01a01631076bp-16,
            0x1.71de3d85189ddp-19,
            0x1.27e5801f65067p-22,
            0x1.ae5974f49b95p-26,
            0x1.1e5d5dbbe36c1p-29,
            0x1.6f73b9bbbe553p-33
        };

        // LOG: ln((1+u)/(1-u)) = 2*u*(1 + s*P(s)), s = u^2 on [0, ((sqrt2-1)/(sqrt2+1))^2]
        inline constexpr float kLogPolyF32[4] = {
            0x1.555554p-2f,
            0x1.999a7ap-3f,
            0x1.2438d8p-3f,
            0x1.e2f664p-4f
        };
        // Division-free LOG(f32): ln(1+f) = f - 0.5*f^2 + f^3 * P(f) on [sqrt(0.5)-1, sqrt(2)-1]
        inline constexpr float kLogFastPolyF32[9] = {
            0x1.555554p-2f,
            -0x1.fffffcp-3f,
            0x1.999d5ap-3f,
            -0x1.555b4ap-3f,
            0x1.23d21ap-3f,
            -0x1.fcf4c6p-4f,
            0x1.dea282p-4f,
            -0x1.d635bcp-4f,
            0x1.1d8ea4p-4f
        };
        inline constexpr double kLogPolyF64[9] = {
            0x1.5555555555555p-2,
            0x1.999999999998ep-3,
            0x1.24924924939abp-3,
            0x1.c71c71c4bfff2p-4,
            0x1.745d1877b5f11p-4,
            0x1.3b1353e03a058p-4,
            0x1.11229280c6724p-4,
            0x1.ddf2752c56e93p-5,
            0x1.ecebc92516feap-5
        };

        // Exact 1/(2k+1) double-double pairs for log_df (105-bit precision on [2^(-1/4), 2^(1/4)])
        inline constexpr double kLogDfHiF64[7] = {
            0x1.5555555555555p-2, // 1/3
            0x1.999999999999ap-3, // 1/5
            0x1.2492492492492p-3, // 1/7
            0x1.c71c71c71c71cp-4, // 1/9
            0x1.745d1745d1746p-4, // 1/11
            0x1.3b13b13b13b14p-4, // 1/13
            0x1.1111111111111p-4  // 1/15
        };
        inline constexpr double kLogDfLoF64[7] = {
            0x1.5555555555555p-56,
            -0x1.999999999999ap-57,
            0x1.2492492492492p-57,
            0x1.c71c71c71c71cp-58,
            -0x1.745d1745d1746p-59,
            -0x1.3b13b13b13b14p-58,
            0x1.1111111111111p-60
        };
        inline constexpr double kLogDfTailF64[7] = {
            0x1.e1e1e1e1e1e1ep-5, // 1/17
            0x1.af286bca1af28p-5, // 1/19
            0x1.8618618618618p-5, // 1/21
            0x1.642c8590b2164p-5, // 1/23
            0x1.47ae147ae147bp-5, // 1/25
            0x1.2f684bda12f68p-5, // 1/27
            0x1.1a7b9611a7b96p-5  // 1/29
        };

        // Exact 1/(2k+1) float df pairs for log_df<float>
        inline constexpr float kLogDfHiF32[4] = {
            0x1.555556p-2f, // 1/3
            0x1.99999ap-3f, // 1/5
            0x1.24924ap-3f, // 1/7
            0x1.c71c72p-4f  // 1/9
        };
        inline constexpr float kLogDfLoF32[4] = {
            -0x1.555556p-27f,
            -0x1.99999ap-29f,
            -0x1.b6db6ep-28f,
            -0x1.c71c72p-31f
        };

        // TANH: (tanh(x)/x - 1) / x^2 on |x| <= 0.625
        inline constexpr float kTanhPolyF32[7] = {
            -0x1.555556p-2f,
            0x1.11111p-3f,
            -0x1.ba1a64p-5f,
            0x1.662812p-6f,
            -0x1.201a64p-7f,
            0x1.b1b708p-9f,
            -0x1.c54594p-11f
        };
        inline constexpr double kTanhPolyF64[13] = {
            -0x1.5555555555555p-2,
            0x1.111111111110dp-3,
            -0x1.ba1ba1ba1b072p-5,
            0x1.664f48827c2c6p-6,
            -0x1.226e354e7527p-7,
            0x1.d6d3cc7807773p-9,
            -0x1.7da2ffe7e7b9ep-10,
            0x1.3552227b674a7p-11,
            -0x1.f4feabafb4435p-13,
            0x1.92dd5ec7bf49p-14,
            -0x1.373106f72f762p-15,
            0x1.9a371a43997fep-17,
            -0x1.4837e194940e6p-19
        };

        // Fast register-only frexp for guaranteed finite NORMAL positive x (zero subnormal check).
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE FrexpResult<T> frexp_normal_pos(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            (void)sizeof(Tr);
            if constexpr (std::is_same_v<T, float>) {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
                const __m512i xi = _mm512_castps_si512(x.v_);
                const __m512i mb = _mm512_or_si512(_mm512_and_si512(xi, _mm512_set1_epi32(static_cast<int>(Tr::mant_mask))),
                                                   _mm512_set1_epi32(static_cast<int>(Tr::one_bits)));
                const __m512i ei = _mm512_sub_epi32(_mm512_srli_epi32(xi, Tr::mant_bits), _mm512_set1_epi32(Tr::exp_bias));
                return FrexpResult<float>{SimdVec<float>(_mm512_castsi512_ps(mb)), SimdVec<float>(_mm512_cvtepi32_ps(ei))};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
                const __m256i xi = _mm256_castps_si256(x.v_);
                const __m256i mb = _mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(static_cast<int>(Tr::mant_mask))),
                                                   _mm256_set1_epi32(static_cast<int>(Tr::one_bits)));
                const __m256i ei = _mm256_sub_epi32(_mm256_srli_epi32(xi, Tr::mant_bits), _mm256_set1_epi32(Tr::exp_bias));
                return FrexpResult<float>{SimdVec<float>(_mm256_castsi256_ps(mb)), SimdVec<float>(_mm256_cvtepi32_ps(ei))};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX__) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
                const __m128i xi = _mm_castps_si128(x.v_);
                const __m128i mb = _mm_or_si128(_mm_and_si128(xi, _mm_set1_epi32(static_cast<int>(Tr::mant_mask))),
                                                _mm_set1_epi32(static_cast<int>(Tr::one_bits)));
                const __m128i ei = _mm_sub_epi32(_mm_srli_epi32(xi, Tr::mant_bits), _mm_set1_epi32(Tr::exp_bias));
                return FrexpResult<float>{SimdVec<float>(_mm_castsi128_ps(mb)), SimdVec<float>(_mm_cvtepi32_ps(ei))};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
                const uint32x4_t xi = vreinterpretq_u32_f32(x.v_);
                const uint32x4_t mb = vorrq_u32(vandq_u32(xi, vdupq_n_u32(Tr::mant_mask)), vdupq_n_u32(Tr::one_bits));
                const int32x4_t ei = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(xi, Tr::mant_bits)), vdupq_n_s32(Tr::exp_bias));
                return FrexpResult<float>{SimdVec<float>(vreinterpretq_f32_u32(mb)), SimdVec<float>(vcvtq_f32_s32(ei))};
#else
                return frexp_pos(x);
#endif
            } else {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
                const __m512i xi = _mm512_castpd_si512(x.v_);
                const __m512i mb = _mm512_or_si512(_mm512_and_si512(xi, _mm512_set1_epi64(static_cast<long long>(Tr::mant_mask))),
                                                   _mm512_set1_epi64(static_cast<long long>(Tr::one_bits)));
                const __m512i ei64 = _mm512_sub_epi64(_mm512_srli_epi64(xi, Tr::mant_bits), _mm512_set1_epi64(Tr::exp_bias));
                return FrexpResult<double>{SimdVec<double>(_mm512_castsi512_pd(mb)),
                                           SimdVec<double>(_mm512_cvtepi32_pd(_mm512_cvtepi64_epi32(ei64)))};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
                const __m256i xi = _mm256_castpd_si256(x.v_);
                const __m256i mb = _mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi64x(static_cast<long long>(Tr::mant_mask))),
                                                   _mm256_set1_epi64x(static_cast<long long>(Tr::one_bits)));
                const __m256i ei64 = _mm256_sub_epi64(_mm256_srli_epi64(xi, Tr::mant_bits), _mm256_set1_epi64x(Tr::exp_bias));
                const __m256i shuf = _mm256_permutevar8x32_epi32(ei64, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
                return FrexpResult<double>{SimdVec<double>(_mm256_castsi256_pd(mb)),
                                           SimdVec<double>(_mm256_cvtepi32_pd(_mm256_castsi256_si128(shuf)))};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX__) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
                const __m128i xi = _mm_castpd_si128(x.v_);
                const __m128i mb = _mm_or_si128(_mm_and_si128(xi, _mm_set1_epi64x(static_cast<long long>(Tr::mant_mask))),
                                                _mm_set1_epi64x(static_cast<long long>(Tr::one_bits)));
                const __m128i ehi = _mm_shuffle_epi32(_mm_srli_epi32(xi, 20), _MM_SHUFFLE(3, 1, 3, 1));
                const __m128i ei32 = _mm_sub_epi32(ehi, _mm_set1_epi32(Tr::exp_bias));
                return FrexpResult<double>{SimdVec<double>(_mm_castsi128_pd(mb)), SimdVec<double>(_mm_cvtepi32_pd(ei32))};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
                const uint64x2_t xi = vreinterpretq_u64_f64(x.v_);
                const uint64x2_t mb = vorrq_u64(vandq_u64(xi, vdupq_n_u64(Tr::mant_mask)), vdupq_n_u64(Tr::one_bits));
                const int64x2_t ei = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xi, Tr::mant_bits)), vdupq_n_s64(Tr::exp_bias));
                return FrexpResult<double>{SimdVec<double>(vreinterpretq_f64_u64(mb)), SimdVec<double>(vcvtq_f64_s64(ei))};
#else
                return frexp_pos(x);
#endif
            }
        }

        // Fast normal-range exp(x) kernel (caller guarantees |x| <= 87.3f / 708.0).
        // Zero DoubleFloat overhead, branchless ldexp_normal.
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp_fast_normal(const SimdVec<T>& x) noexcept {
            if constexpr (std::is_same_v<T, float>) {
                const SimdVec<float> k = rint(x * SimdVec<float>(kInvLn2F32));
#if KEISAN_MATH_HAS_FMA
                const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(kLn2DfF32Hi), x);
                const SimdVec<float> r = fnma_op(k, SimdVec<float>(kLn2DfF32Lo), t1);
#else
                const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(kLn2CwF32Hi), x);
                const SimdVec<float> t2 = fnma_op(k, SimdVec<float>(kLn2CwF32Mid), t1);
                const SimdVec<float> r = fnma_op(k, SimdVec<float>(kLn2CwF32Lo), t2);
#endif
                const SimdVec<float> p = estrin(r, kExpPolyF32);
                const SimdVec<float> m = fma_op(r, fma_op(r, p, SimdVec<float>(1.0f)), SimdVec<float>(1.0f));
                return ldexp_normal(m, k);
            } else {
                const SimdVec<double> k = rint(x * SimdVec<double>(kInvLn2F64));
                const SimdVec<double> t1 = fnma_op(k, SimdVec<double>(kLn2CwF64Hi), x);
                const SimdVec<double> t2 = fnma_op(k, SimdVec<double>(kLn2CwF64Mid), t1);
                const DoubleFloat<double> r = quick_two_sum(t2, -k * SimdVec<double>(kLn2CwF64Lo));
                const SimdVec<double> p = estrin(r.hi, kExpPolyF64);
                const SimdVec<double> tail = fma_op(r.hi * r.hi, p, fma_op(r.hi, r.lo, r.lo));
                const DoubleFloat<double> one_r = quick_two_sum(SimdVec<double>(1.0), r.hi);
                const SimdVec<double> m = one_r.hi + (one_r.lo + tail);
                return ldexp_normal(m, k);
            }
        }

        // Fast normal-range exp2(x) kernel (caller guarantees |x| <= 126.0f / 1022.0).
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp2_fast_normal(const SimdVec<T>& x) noexcept {
            const SimdVec<T> k = rint(x);
            const SimdVec<T> r = x - k; // Exact by Sterbenz lemma; 0.0 for integers.
            if constexpr (std::is_same_v<T, float>) {
                const SimdVec<float> p = estrin(r, kExp2DirectF32);
                const SimdVec<float> m = fma_op(r, p, SimdVec<float>(1.0f));
                return ldexp_normal(m, k);
            } else {
                const SimdVec<double> p = estrin(r, kExp2PolyF64);
                const DoubleFloat<double> t_prod = two_prod(r, SimdVec<double>(kLn2DfF64Hi));
                const SimdVec<double> t_lo = fma_op(r, SimdVec<double>(kLn2DfF64Lo), t_prod.lo);
                const DoubleFloat<double> one_t = quick_two_sum(SimdVec<double>(1.0), t_prod.hi);
                const SimdVec<double> m = one_t.hi + (one_t.lo + fma_op(r * r, p, t_lo));
                return ldexp_normal(m, k);
            }
        }

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> exp_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            constexpr T kOv = std::is_same_v<T, float> ? 88.72283935546875f : 709.78271289338397;
            constexpr T kUn = std::is_same_v<T, float> ? -104.0f : -746.0;
            const SimdMask<T> bad = is_nan(x);
            const SimdMask<T> is_ov = x > SimdVec<T>(kOv);
            const SimdMask<T> is_un = x < SimdVec<T>(kUn);
            const SimdVec<T> xs = select(bad || is_ov || is_un, SimdVec<T>(T{0}), x);

            SimdVec<T> k, m;
            if constexpr (std::is_same_v<T, float>) {
                k = rint(xs * SimdVec<float>(kInvLn2F32));
                const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(kLn2CwF32Hi), xs);
                const SimdVec<float> t2 = fnma_op(k, SimdVec<float>(kLn2CwF32Mid), t1);
                const DoubleFloat<float> r = two_sum(t2, -k * SimdVec<float>(kLn2CwF32Lo));
                const SimdVec<float> p = estrin(r.hi, kExpPolyF32);
                const SimdVec<float> tail = fma_op(r.hi * r.hi, p, r.lo);
                const DoubleFloat<float> one_r = two_sum(SimdVec<float>(1.0f), r.hi);
                m = df_to_vec(quick_two_sum(one_r.hi, one_r.lo + tail));
            } else {
                k = rint(xs * SimdVec<double>(kInvLn2F64));
                const SimdVec<double> t1 = fnma_op(k, SimdVec<double>(kLn2CwF64Hi), xs);
                const SimdVec<double> t2 = fnma_op(k, SimdVec<double>(kLn2CwF64Mid), t1);
                const DoubleFloat<double> r = two_sum(t2, -k * SimdVec<double>(kLn2CwF64Lo));
                const SimdVec<double> p = estrin(r.hi, kExpPolyF64);
                const SimdVec<double> tail = fma_op(r.hi * r.hi, p, fma_op(r.hi, r.lo, r.lo));
                const DoubleFloat<double> one_r = two_sum(SimdVec<double>(1.0), r.hi);
                m = df_to_vec(quick_two_sum(one_r.hi, one_r.lo + tail));
            }
            SimdVec<T> res = ldexp_split(m, k);
            res = select(is_un, SimdVec<T>(T{0}), res);
            res = select(is_ov, SimdVec<T>(Tr::inf), res);
            res = select(is_zero(x), SimdVec<T>(T{1}), res);
            res = select(bad, x, res);
            return res;
        }

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> exp2_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            constexpr T kOv = std::is_same_v<T, float> ? 128.0f : 1024.0;
            constexpr T kUn = std::is_same_v<T, float> ? -150.0f : -1075.0;
            const SimdMask<T> bad = is_nan(x);
            const SimdMask<T> is_ov = x >= SimdVec<T>(kOv);
            const SimdMask<T> is_un = x < SimdVec<T>(kUn);
            const SimdVec<T> xs = select(bad || is_ov || is_un, SimdVec<T>(T{0}), x);

            const SimdVec<T> k = rint(xs);
            const SimdVec<T> r = xs - k;
            SimdVec<T> m;
            if constexpr (std::is_same_v<T, float>) {
                const SimdVec<float> p = estrin(r, kExp2PolyF32);
                const DoubleFloat<float> r_ln2 = df_mul(
                    DoubleFloat<float>{SimdVec<float>(kLn2DfF32Hi), SimdVec<float>(kLn2DfF32Lo)}, r);
                const DoubleFloat<float> one_t = df_add(r_ln2, SimdVec<float>(1.0f));
                m = df_to_vec(df_add(one_t, (r * r) * p));
            } else {
                const SimdVec<double> p = estrin(r, kExp2PolyF64);
                const DoubleFloat<double> r_ln2 = df_mul(
                    DoubleFloat<double>{SimdVec<double>(kLn2DfF64Hi), SimdVec<double>(kLn2DfF64Lo)}, r);
                const DoubleFloat<double> one_t = df_add(r_ln2, SimdVec<double>(1.0));
                m = df_to_vec(df_add(one_t, (r * r) * p));
            }
            SimdVec<T> res = ldexp_split(m, k);
            res = select(is_un, SimdVec<T>(T{0}), res);
            res = select(is_ov, SimdVec<T>(Tr::inf), res);
            res = select(is_zero(x), SimdVec<T>(T{1}), res);
            res = select(bad, x, res);
            return res;
        }

        // Returns compensated (ln_hi, ln_lo) for float log1p without full log_df.
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<float> log_hi_lo_f32(const SimdVec<float>& x) noexcept {
            const FrexpResult<float> fr = frexp_normal_pos(x);
            const SimdMask<float> big = fr.m > SimdVec<float>(kSqrt2F32);
            const SimdVec<float> m = select(big, fr.m * SimdVec<float>(0.5f), fr.m);
            const SimdVec<float> k = fr.k + select(big, SimdVec<float>(1.0f), SimdVec<float>(0.0f));
            const SimdVec<float> f = m - SimdVec<float>(1.0f);
            const SimdVec<float> f2 = f * f;
            const SimdVec<float> p = estrin(f, kLogFastPolyF32);
            const SimdVec<float> r_hi = fma_op(f2, SimdVec<float>(-0.5f), f);
            const SimdVec<float> r_lo = (f2 * f) * p;
            const DoubleFloat<float> k_ln2 = two_prod(k, SimdVec<float>(kLn2DfF32Hi));
            const SimdVec<float> k_ln2_lo = fma_op(k, SimdVec<float>(kLn2DfF32Lo), k_ln2.lo);
            const DoubleFloat<float> s = two_sum(k_ln2.hi, r_hi);
            return quick_two_sum(s.hi, s.lo + (k_ln2_lo + r_lo));
        }

        // Evaluates expm1(r_hi + r_lo) for |r_hi| <= ln(2)/2 in double-double precision.
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> expm1_kernel_df(const DoubleFloat<T>& r) noexcept {
            const SimdVec<T> r2 = r.hi * r.hi;
            SimdVec<T> p;
            if constexpr (std::is_same_v<T, float>) {
                p = estrin(r.hi, kExpm1PolyF32);
            } else {
                p = estrin(r.hi, kExpm1PolyF64);
            }
            const DoubleFloat<T> r2_full = two_sqr(r.hi);
            const DoubleFloat<T> half_exact{r2_full.hi * SimdVec<T>(T{0.5}), r2_full.lo * SimdVec<T>(T{0.5})};
            const SimdVec<T> tail = fma_op(r.hi * r2, p, fma_op(r.lo, SimdVec<T>(T{1}) + r.hi, SimdVec<T>(T{0})));
            const DoubleFloat<T> lin = df_add(r.hi, half_exact.hi);
            const SimdVec<T> lo_sum = (r.lo + half_exact.lo) + tail;
            return quick_two_sum(lin.hi, lin.lo + lo_sum);
        }

    } // namespace math_detail

    // =========================================================================
    // Extended-precision helpers exposed for Wave 2 / Wave 3
    // =========================================================================

    // Computes high-precision natural logarithm ln(x) as DoubleFloat for finite x > 0.
    // Accurate to ~100 bits for double, ~46 bits for float.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> log_df(const SimdVec<T>& x) noexcept {
        const FrexpResult<T> fr = frexp_pos(x);
        if constexpr (std::is_same_v<T, float>) {
            const SimdMask<float> big = fr.m > SimdVec<float>(math_detail::kSqrt2F32);
            const SimdVec<float> m = select(big, fr.m * SimdVec<float>(0.5f), fr.m);
            const SimdVec<float> k = fr.k + select(big, SimdVec<float>(1.0f), SimdVec<float>(0.0f));
            const DoubleFloat<float> num{m - SimdVec<float>(1.0f), SimdVec<float>(0.0f)};
            const DoubleFloat<float> den = two_sum(m, SimdVec<float>(1.0f));
            const DoubleFloat<float> u = df_div(num, den);
            const DoubleFloat<float> s = df_sqr(u);
            // Evaluate 1/3 + s/5 + s^2/7 + s^3/9 + s^4/11 + s^5/13 in df
            DoubleFloat<float> p{SimdVec<float>(0x1.3b13b2p-4f), SimdVec<float>(-0x1.89d89ep-29f)}; // 1/13
            p = df_add(df_mul(p, s), DoubleFloat<float>{SimdVec<float>(0x1.745d18p-4f), SimdVec<float>(-0x1.745d18p-29f)}); // 1/11
            for (int i = 3; i >= 0; --i) {
                p = df_add(df_mul(p, s), DoubleFloat<float>{SimdVec<float>(math_detail::kLogDfHiF32[i]),
                                                            SimdVec<float>(math_detail::kLogDfLoF32[i])});
            }
            const DoubleFloat<float> two_u{u.hi + u.hi, u.lo + u.lo};
            const DoubleFloat<float> ln_m = df_add(two_u, df_mul(df_mul(two_u, s), p));
            const DoubleFloat<float> k_ln2 = df_mul(
                DoubleFloat<float>{SimdVec<float>(math_detail::kLn2DfF32Hi), SimdVec<float>(math_detail::kLn2DfF32Lo)}, k);
            return df_add(k_ln2, ln_m);
        } else {
            // Fold m into [2^(-1/4), 2^(1/4)] so u^2 <= 0.00747 (14 terms give < 2^-105!).
            const SimdMask<double> gt_s2 = fr.m > SimdVec<double>(math_detail::kSqrt2F64);
            SimdVec<double> m_hi = select(gt_s2, fr.m * SimdVec<double>(0.5), fr.m);
            SimdVec<double> m_lo(0.0);
            SimdVec<double> k = fr.k + select(gt_s2, SimdVec<double>(1.0), SimdVec<double>(0.0));

            const SimdMask<double> gt_q2 = m_hi > SimdVec<double>(math_detail::kQrt2F64);
            const SimdMask<double> lt_q2 = m_hi < SimdVec<double>(math_detail::kInvQrt2F64);
            const DoubleFloat<double> inv_s2{SimdVec<double>(math_detail::kInvSqrt2DfF64Hi),
                                             SimdVec<double>(math_detail::kInvSqrt2DfF64Lo)};
            const DoubleFloat<double> s2{SimdVec<double>(math_detail::kSqrt2DfF64Hi),
                                         SimdVec<double>(math_detail::kSqrt2DfF64Lo)};
            const DoubleFloat<double> m_down = df_mul(inv_s2, m_hi);
            const DoubleFloat<double> m_up = df_mul(s2, m_hi);
            m_hi = select(gt_q2, m_down.hi, select(lt_q2, m_up.hi, m_hi));
            m_lo = select(gt_q2, m_down.lo, select(lt_q2, m_up.lo, m_lo));
            const SimdVec<double> half_k = select(gt_q2, SimdVec<double>(0.5),
                                                  select(lt_q2, SimdVec<double>(-0.5), SimdVec<double>(0.0)));

            const DoubleFloat<double> m_df{m_hi, m_lo};
            const DoubleFloat<double> num = df_add(m_df, SimdVec<double>(-1.0));
            const DoubleFloat<double> den = df_add(m_df, SimdVec<double>(1.0));
            const DoubleFloat<double> u = df_div(num, den);
            const DoubleFloat<double> s = df_sqr(u);

            SimdVec<double> pt = estrin(s.hi, math_detail::kLogDfTailF64);
            DoubleFloat<double> p{pt, SimdVec<double>(0.0)};
            for (int i = 6; i >= 0; --i) {
                p = df_add(df_mul(p, s), DoubleFloat<double>{SimdVec<double>(math_detail::kLogDfHiF64[i]),
                                                             SimdVec<double>(math_detail::kLogDfLoF64[i])});
            }
            const DoubleFloat<double> two_u{u.hi + u.hi, u.lo + u.lo};
            const DoubleFloat<double> ln_m = df_add(two_u, df_mul(df_mul(two_u, s), p));
            const DoubleFloat<double> k_ln2 = df_mul(
                DoubleFloat<double>{SimdVec<double>(math_detail::kLn2DfF64Hi), SimdVec<double>(math_detail::kLn2DfF64Lo)},
                k + half_k);
            return df_add(k_ln2, ln_m);
        }
    }

    // Computes high-precision base-2 logarithm log2(x) as DoubleFloat for finite x > 0.
    // Exact integer results {k, 0} when x == 2^k.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> log2_df(const SimdVec<T>& x) noexcept {
        const FrexpResult<T> fr = frexp_pos(x);
        if constexpr (std::is_same_v<T, float>) {
            const SimdMask<float> big = fr.m > SimdVec<float>(math_detail::kSqrt2F32);
            const SimdVec<float> m = select(big, fr.m * SimdVec<float>(0.5f), fr.m);
            const SimdVec<float> k = fr.k + select(big, SimdVec<float>(1.0f), SimdVec<float>(0.0f));
            const DoubleFloat<float> num{m - SimdVec<float>(1.0f), SimdVec<float>(0.0f)};
            const DoubleFloat<float> den = two_sum(m, SimdVec<float>(1.0f));
            const DoubleFloat<float> u = df_div(num, den);
            const DoubleFloat<float> s = df_sqr(u);
            DoubleFloat<float> p{SimdVec<float>(0x1.3b13b2p-4f), SimdVec<float>(-0x1.89d89ep-29f)};
            p = df_add(df_mul(p, s), DoubleFloat<float>{SimdVec<float>(0x1.745d18p-4f), SimdVec<float>(-0x1.745d18p-29f)});
            for (int i = 3; i >= 0; --i) {
                p = df_add(df_mul(p, s), DoubleFloat<float>{SimdVec<float>(math_detail::kLogDfHiF32[i]),
                                                            SimdVec<float>(math_detail::kLogDfLoF32[i])});
            }
            const DoubleFloat<float> two_u{u.hi + u.hi, u.lo + u.lo};
            const DoubleFloat<float> ln_m = df_add(two_u, df_mul(df_mul(two_u, s), p));
            const DoubleFloat<float> log2_m = df_mul(
                ln_m, DoubleFloat<float>{SimdVec<float>(math_detail::kLog2eDfF32Hi), SimdVec<float>(math_detail::kLog2eDfF32Lo)});
            return df_add(log2_m, k);
        } else {
            const SimdMask<double> gt_s2 = fr.m > SimdVec<double>(math_detail::kSqrt2F64);
            SimdVec<double> m_hi = select(gt_s2, fr.m * SimdVec<double>(0.5), fr.m);
            SimdVec<double> m_lo(0.0);
            SimdVec<double> k = fr.k + select(gt_s2, SimdVec<double>(1.0), SimdVec<double>(0.0));

            const SimdMask<double> gt_q2 = m_hi > SimdVec<double>(math_detail::kQrt2F64);
            const SimdMask<double> lt_q2 = m_hi < SimdVec<double>(math_detail::kInvQrt2F64);
            const DoubleFloat<double> inv_s2{SimdVec<double>(math_detail::kInvSqrt2DfF64Hi),
                                             SimdVec<double>(math_detail::kInvSqrt2DfF64Lo)};
            const DoubleFloat<double> s2{SimdVec<double>(math_detail::kSqrt2DfF64Hi),
                                         SimdVec<double>(math_detail::kSqrt2DfF64Lo)};
            const DoubleFloat<double> m_down = df_mul(inv_s2, m_hi);
            const DoubleFloat<double> m_up = df_mul(s2, m_hi);
            m_hi = select(gt_q2, m_down.hi, select(lt_q2, m_up.hi, m_hi));
            m_lo = select(gt_q2, m_down.lo, select(lt_q2, m_up.lo, m_lo));
            const SimdVec<double> half_k = select(gt_q2, SimdVec<double>(0.5),
                                                  select(lt_q2, SimdVec<double>(-0.5), SimdVec<double>(0.0)));

            const DoubleFloat<double> m_df{m_hi, m_lo};
            const DoubleFloat<double> num = df_add(m_df, SimdVec<double>(-1.0));
            const DoubleFloat<double> den = df_add(m_df, SimdVec<double>(1.0));
            const DoubleFloat<double> u = df_div(num, den);
            const DoubleFloat<double> s = df_sqr(u);

            SimdVec<double> pt = estrin(s.hi, math_detail::kLogDfTailF64);
            DoubleFloat<double> p{pt, SimdVec<double>(0.0)};
            for (int i = 6; i >= 0; --i) {
                p = df_add(df_mul(p, s), DoubleFloat<double>{SimdVec<double>(math_detail::kLogDfHiF64[i]),
                                                             SimdVec<double>(math_detail::kLogDfLoF64[i])});
            }
            const DoubleFloat<double> two_u{u.hi + u.hi, u.lo + u.lo};
            const DoubleFloat<double> ln_m = df_add(two_u, df_mul(df_mul(two_u, s), p));
            const DoubleFloat<double> log2_m = df_mul(
                ln_m, DoubleFloat<double>{SimdVec<double>(math_detail::kLog2eDfF64Hi), SimdVec<double>(math_detail::kLog2eDfF64Lo)});
            return df_add(log2_m, k + half_k);
        }
    }

    // Computes exp(x.hi + x.lo) with subnormal-safe and overflow-safe scaling.
    // Ideal for erfc(-x^2) where x^2 is split error-free via two_sqr(x).
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp_df(const DoubleFloat<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        constexpr T kOv = std::is_same_v<T, float> ? 88.72283935546875f : 709.78271289338397;
        constexpr T kUn = std::is_same_v<T, float> ? -105.0f : -746.0;
        const SimdMask<T> is_ov = x.hi > SimdVec<T>(kOv);
        const SimdMask<T> is_un = x.hi < SimdVec<T>(kUn);
        const SimdMask<T> bad = is_nan(x.hi) || is_nan(x.lo);
        const DoubleFloat<T> xs = df_select(bad || is_ov || is_un, DoubleFloat<T>{SimdVec<T>(T{0}), SimdVec<T>(T{0})}, x);

        SimdVec<T> k;
        DoubleFloat<T> r;
        if constexpr (std::is_same_v<T, float>) {
            k = rint(xs.hi * SimdVec<float>(math_detail::kInvLn2F32));
            const DoubleFloat<float> ln2_df{SimdVec<float>(math_detail::kLn23F32Hi), SimdVec<float>(math_detail::kLn23F32Mid)};
            r = df_sub(xs, df_mul(ln2_df, k));
            r = df_add(r, -k * SimdVec<float>(math_detail::kLn23F32Lo));
        } else {
            k = rint(xs.hi * SimdVec<double>(math_detail::kInvLn2F64));
            const DoubleFloat<double> ln2_df{SimdVec<double>(math_detail::kLn23F64Hi), SimdVec<double>(math_detail::kLn23F64Mid)};
            r = df_sub(xs, df_mul(ln2_df, k));
            r = df_add(r, -k * SimdVec<double>(math_detail::kLn23F64Lo));
        }
        const DoubleFloat<T> em = math_detail::expm1_kernel_df(r);
        const SimdVec<T> m = df_to_vec(df_add(em, SimdVec<T>(T{1})));
        SimdVec<T> res = ldexp_split(m, k);
        res = select(is_un, SimdVec<T>(T{0}), res);
        res = select(is_ov, SimdVec<T>(Tr::inf), res);
        res = select(bad, x.hi + x.lo, res);
        return res;
    }

    // Computes 2^(x.hi + x.lo) with subnormal-safe and overflow-safe scaling.
    // Ideal for pow(x, y) where (y * log2(x)) is kept in DoubleFloat precision.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp2_df(const DoubleFloat<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        constexpr T kOv = std::is_same_v<T, float> ? 128.0f : 1024.0;
        constexpr T kUn = std::is_same_v<T, float> ? -151.0f : -1076.0;
        const SimdMask<T> is_ov = x.hi >= SimdVec<T>(kOv);
        const SimdMask<T> is_un = x.hi <= SimdVec<T>(kUn);
        const SimdMask<T> bad = is_nan(x.hi) || is_nan(x.lo);
        const DoubleFloat<T> xs = df_select(bad || is_ov || is_un, DoubleFloat<T>{SimdVec<T>(T{0}), SimdVec<T>(T{0})}, x);

        const SimdVec<T> k = rint(xs.hi);
        const DoubleFloat<T> r = df_add(xs, -k);
        DoubleFloat<T> t;
        if constexpr (std::is_same_v<T, float>) {
            t = df_mul(r, DoubleFloat<float>{SimdVec<float>(math_detail::kLn23F32Hi), SimdVec<float>(math_detail::kLn23F32Mid)});
        } else {
            t = df_mul(r, DoubleFloat<double>{SimdVec<double>(math_detail::kLn23F64Hi), SimdVec<double>(math_detail::kLn23F64Mid)});
        }
        const DoubleFloat<T> em = math_detail::expm1_kernel_df(t);
        const SimdVec<T> m = df_to_vec(df_add(em, SimdVec<T>(T{1})));
        SimdVec<T> res = ldexp_split(m, k);
        res = select(is_un, SimdVec<T>(T{0}), res);
        res = select(is_ov, SimdVec<T>(Tr::inf), res);
        res = select(bad, x.hi + x.lo, res);
        return res;
    }

    namespace math_detail {

        // Fractional bits of 1/ln(2) = 1.4426950408889634..., 2048-bit MPFR (1280 fractional bits).
        // Covers exact cancellation of x / ln(2) + s for all finite IEEE-754 float/double inputs.
        inline constexpr std::uint32_t kLog2eFracU32[40] = {
            0x71547652u, 0xb82fe177u, 0x7d0ffda0u, 0xd23a7d11u,
            0xd6aef551u, 0xbad2b4b1u, 0x164a2cd9u, 0xa342648fu,
            0xbc3887eeu, 0xaa2ed9acu, 0x49b25eebu, 0x82d7c167u,
            0xd52173ccu, 0x1895213fu, 0x897f5e06u, 0xa7be7366u,
            0x5fc52926u, 0x4c2fb3abu, 0x643687aau, 0xf3ab440cu,
            0x16bd777eu, 0x75050a8du, 0x1a39e8afu, 0x56c64a78u,
            0x33352906u, 0xdeb692ceu, 0x4f199e10u, 0x8cf39281u,
            0x9cfc406bu, 0x19abb71eu, 0xc25e11f7u, 0x5c6142e6u,
            0x4ca16da2u, 0x0b1d74a1u, 0x2c719098u, 0xb4040cbeu,
            0x82351bd8u, 0xbd422427u, 0x231f9ee2u, 0x5bd0c470u,
        };

        // Exact scalar fallback for exp(x) * 2^s when |x| > kMaxSafeX and x/ln(2) + s cancels.
        // Computes x * log2(e) + s using fixed-point 32-bit limbs with ~128 fractional bits.
        [[nodiscard]] KEISAN_NOINLINE inline double exp_scaled_pow2_huge_scalar(double x, double s) noexcept {
            // Fixed-point accumulator spanning bit positions [2^-128, 2^1088) in 32-bit limbs.
            // Limb index 0 corresponds to 2^-128, limb index 4 corresponds to 2^0 (LSB of integer part).
            constexpr int kFracLimbs = 4; // 128 fractional bits
            constexpr int kIntLimbs = 34; // 1088 integer bits (> DBL_MAX exponent 1024)
            constexpr int kTotalLimbs = kFracLimbs + kIntLimbs;
            std::int64_t acc[kTotalLimbs] = {};

            auto add_signed_mag = [&](bool neg, int bit_pos, std::uint64_t mag) noexcept {
                // Adds (+/-) mag * 2^bit_pos into acc (bit_pos relative to 2^0).
                const int shifted = bit_pos + kFracLimbs * 32;
                if (shifted <= -64) return;
                int limb = shifted >= 0 ? (shifted / 32) : ((shifted - 31) / 32);
                const int bit_off = shifted - limb * 32;
                const std::uint64_t lo = mag << bit_off;
                const std::uint64_t hi = bit_off > 0 ? (mag >> (64 - bit_off)) : 0ULL;
                const std::int64_t sign = neg ? -1LL : 1LL;
                const std::uint64_t parts[3] = {
                    lo & 0xFFFFFFFFULL,
                    lo >> 32,
                    hi & 0xFFFFFFFFULL
                };
                for (int j = 0; j < 3; ++j) {
                    const int idx = limb + j;
                    if (idx >= 0 && idx < kTotalLimbs && parts[j] != 0ULL) {
                        acc[idx] += sign * static_cast<std::int64_t>(parts[j]);
                    }
                }
            };

            auto decompose_f64 = [](double v, bool& neg, std::uint64_t& m, int& e_lsb) noexcept -> bool {
                const std::uint64_t b = std::bit_cast<std::uint64_t>(v);
                neg = (b >> 63) != 0ULL;
                const int exp_field = static_cast<int>((b >> 52) & 0x7FFULL);
                const std::uint64_t frac = b & 0x000FFFFFFFFFFFFFULL;
                if (exp_field == 0) {
                    if (frac == 0ULL) return false;
                    m = frac;
                    e_lsb = -1074;
                } else {
                    m = (1ULL << 52) | frac;
                    e_lsb = exp_field - 1075;
                }
                return true;
            };

            bool x_neg = false;
            std::uint64_t xm = 0ULL;
            int xe = 0;
            if (decompose_f64(x, x_neg, xm, xe)) {
                // Integer part of log2(e) is 1.
                add_signed_mag(x_neg, xe, xm);
                // Fractional words kLog2eFracU32[j] carry weight 2^(-32*(j+1)).
                for (int j = 0; j < 40; ++j) {
                    const int wbit = xe - 32 * (j + 1);
                    if (wbit + 53 + 32 < -kFracLimbs * 32) break;
                    if (wbit > kIntLimbs * 32) continue;
                    const std::uint64_t w = kLog2eFracU32[j];
                    const std::uint64_t p_lo = (xm & 0xFFFFFFFFULL) * w;
                    const std::uint64_t p_hi = (xm >> 32) * w;
                    add_signed_mag(x_neg, wbit, p_lo);
                    add_signed_mag(x_neg, wbit + 32, p_hi);
                }
            }

            bool s_neg = false;
            std::uint64_t sm = 0ULL;
            int se = 0;
            if (decompose_f64(s, s_neg, sm, se)) {
                add_signed_mag(s_neg, se, sm);
            }

            // Normalize acc into signed base-2^32 limbs (borrow/carry propagation).
            std::int64_t carry = 0;
            for (int i = 0; i < kTotalLimbs; ++i) {
                const std::int64_t cur = acc[i] + carry;
                const std::int64_t rem = cur & 0xFFFFFFFFLL;
                acc[i] = rem;
                carry = (cur - rem) >> 32;
            }
            const bool total_neg = carry < 0;
            if (total_neg) {
                // Two's complement negate to obtain exact magnitude.
                std::int64_t borrow = 0;
                for (int i = 0; i < kTotalLimbs; ++i) {
                    const std::int64_t cur = (i == 0 ? 0x100000000LL : 0xFFFFFFFFLL) - acc[i] - borrow;
                    if (cur >= 0x100000000LL) {
                        acc[i] = cur - 0x100000000LL;
                        borrow = -1;
                    } else if (cur < 0) {
                        acc[i] = cur + 0x100000000LL;
                        borrow = 1;
                    } else {
                        acc[i] = cur;
                        borrow = 0;
                    }
                }
            }

            // Check if |total| >= 2^32 (well beyond overflow/underflow range).
            for (int i = kFracLimbs + 1; i < kTotalLimbs; ++i) {
                if (acc[i] != 0) {
                    return total_neg ? 0.0 : std::numeric_limits<double>::infinity();
                }
            }
            const std::int64_t int_mag = acc[kFracLimbs];
            if (int_mag > 1080) {
                return total_neg ? 0.0 : std::numeric_limits<double>::infinity();
            }
            // Extract top fractional bits as (r_hi, r_lo) in double.
            const double f0 = static_cast<double>(acc[kFracLimbs - 1]) * 0x1p-32;
            const double f1 = static_cast<double>(acc[kFracLimbs - 2]) * 0x1p-64;
            const double f2 = static_cast<double>(acc[kFracLimbs - 3]) * 0x1p-96;
            const double frac = (f0 + f1) + f2;
            const double signed_total = total_neg ? -(static_cast<double>(int_mag) + frac)
                                                  : (static_cast<double>(int_mag) + frac);
            const double k = std::rint(signed_total);
            const double r_hi = (total_neg ? -static_cast<double>(int_mag) - k : static_cast<double>(int_mag) - k) +
                                (total_neg ? -f0 : f0);
            const double r_lo = total_neg ? -(f1 + f2) : (f1 + f2);
            if (k > 1025.0) return std::numeric_limits<double>::infinity();
            if (k < -1077.0) return 0.0;
            // Compute 2^(k + r_hi + r_lo) using exp2_df (exact zero-libm reproducibility!).
            const DoubleFloat<double> arg = two_sum(SimdVec<double>(k), SimdVec<double>(r_hi));
            const SimdVec<double> res_v = exp2_df(DoubleFloat<double>{arg.hi, arg.lo + SimdVec<double>(r_lo)});
            alignas(64) double out[SimdVec<double>::width];
            res_v.storeu(out);
            return out[0];
        }

    } // namespace math_detail

    // Computes exp(x) * 2^s without intermediate overflow or underflow.
    // Essential for sinh/cosh in the (ln(MAX), ln(2*MAX)] window where s = -1.
    // Uses EFT two_prod reduction with 3-part ln(2) so non-FMA targets preserve full accuracy
    // even for large |x| with cancelling s (e.g. x=1e6, s=-1442695).
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp_scaled_pow2(const SimdVec<T>& x, const SimdVec<T>& s) noexcept {
        using Tr = IeeeTraits<T>;
        constexpr T kInvLn2 = std::is_same_v<T, float> ? math_detail::kInvLn2F32 : math_detail::kInvLn2F64;
        constexpr T kOvLog2 = std::is_same_v<T, float> ? 132.0f : 1028.0;
        constexpr T kUnLog2 = std::is_same_v<T, float> ? -156.0f : -1080.0;
        // Max |x| where rint(x / ln(2)) is exact with full 3-part ln(2) precision on both FMA and non-FMA.
        constexpr T kMaxSafeX = std::is_same_v<T, float> ? 0x1.0p+21f : 0x1.0p+31;

        const SimdMask<T> bad = is_nan(x) || is_nan(s);
        const SimdMask<T> x_pinf = is_inf(x) && !is_neg_sign(x);
        const SimdMask<T> x_ninf = is_inf(x) && is_neg_sign(x);
        const SimdMask<T> s_pinf = is_inf(s) && !is_neg_sign(s);
        const SimdMask<T> s_ninf = is_inf(s) && is_neg_sign(s);
        const SimdMask<T> indet = (x_pinf && s_ninf) || (x_ninf && s_pinf);

        // Estimate combined exponent x/ln(2) + s safely without overflowing finite core inputs.
        const SimdVec<T> log2_est = x * SimdVec<T>(kInvLn2) + s;
        const SimdMask<T> est_ov = !bad && (log2_est > SimdVec<T>(kOvLog2));
        const SimdMask<T> est_un = !bad && (log2_est < SimdVec<T>(kUnLog2));
        const SimdMask<T> huge_x = !bad && (abs(x) > SimdVec<T>(kMaxSafeX));

        const SimdMask<T> skip = bad || x_pinf || x_ninf || s_pinf || s_ninf || est_ov || est_un || huge_x;
        const SimdVec<T> xs = select(skip, SimdVec<T>(T{0}), x);
        const SimdVec<T> ss = select(skip, SimdVec<T>(T{0}), s);

        SimdVec<T> k;
        DoubleFloat<T> r;
        if constexpr (std::is_same_v<T, float>) {
            k = rint(xs * SimdVec<float>(math_detail::kInvLn2F32));
            const DoubleFloat<float> p1 = two_prod(k, SimdVec<float>(math_detail::kLn23F32Hi));
            const DoubleFloat<float> t1 = df_sub(DoubleFloat<float>{xs, SimdVec<float>(0.0f)}, p1);
            const DoubleFloat<float> p2 = two_prod(k, SimdVec<float>(math_detail::kLn23F32Mid));
            const DoubleFloat<float> t2 = df_sub(t1, p2);
            r = df_add(t2, -k * SimdVec<float>(math_detail::kLn23F32Lo));
        } else {
            k = rint(xs * SimdVec<double>(math_detail::kInvLn2F64));
            const DoubleFloat<double> p1 = two_prod(k, SimdVec<double>(math_detail::kLn23F64Hi));
            const DoubleFloat<double> t1 = df_sub(DoubleFloat<double>{xs, SimdVec<double>(0.0)}, p1);
            const DoubleFloat<double> p2 = two_prod(k, SimdVec<double>(math_detail::kLn23F64Mid));
            const DoubleFloat<double> t2 = df_sub(t1, p2);
            r = df_add(t2, -k * SimdVec<double>(math_detail::kLn23F64Lo));
        }
        const DoubleFloat<T> em = math_detail::expm1_kernel_df(r);
        const SimdVec<T> m = df_to_vec(df_add(em, SimdVec<T>(T{1})));
        SimdVec<T> res = ldexp_split(m, k + ss);

        // Apply exact overflow/underflow/Inf/NaN results.
        res = select(est_un || x_ninf || s_ninf, SimdVec<T>(T{0}), res);
        res = select(est_ov || x_pinf || s_pinf, SimdVec<T>(Tr::inf), res);
        // Exact multi-word reduction for huge cancelling inputs (|x| > kMaxSafeX with finite log2_est).
        const SimdMask<T> huge_cancel = huge_x && !x_pinf && !x_ninf && !s_pinf && !s_ninf && !est_ov && !est_un;
        if (any_of(huge_cancel)) [[unlikely]] {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) T x_arr[W], s_arr[W], r_arr[W];
            x.storeu(x_arr);
            s.storeu(s_arr);
            res.storeu(r_arr);
            for (std::size_t i = 0; i < W; ++i) {
                if (std::isfinite(x_arr[i]) && std::isfinite(s_arr[i]) &&
                    std::abs(x_arr[i]) > kMaxSafeX) {
                    const double val = math_detail::exp_scaled_pow2_huge_scalar(
                        static_cast<double>(x_arr[i]), static_cast<double>(s_arr[i]));
                    r_arr[i] = static_cast<T>(val);
                }
            }
            res = SimdVec<T>::loadu(r_arr);
        }
        res = select(indet, SimdVec<T>(Tr::qnan), res);
        res = select(bad, x + s, res);
        return res;
    }

    // =========================================================================
    // Wave 1 public math functions
    // =========================================================================

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp(const SimdVec<T>& x) noexcept {
        constexpr T kNormLim = std::is_same_v<T, float> ? 87.3f : 708.0;
        if (any_of(!(abs(x) <= SimdVec<T>(kNormLim)))) [[unlikely]] {
            return math_detail::exp_cold(x);
        }
        return math_detail::exp_fast_normal(x);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp2(const SimdVec<T>& x) noexcept {
        constexpr T kNormLim = std::is_same_v<T, float> ? 126.0f : 1022.0;
        if (any_of(!(abs(x) <= SimdVec<T>(kNormLim)))) [[unlikely]] {
            return math_detail::exp2_cold(x);
        }
        return math_detail::exp2_fast_normal(x);
    }

    namespace math_detail {

        template<typename T, bool Base2>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> log_core_from_frexp(const FrexpResult<T>& fr) noexcept {
            if constexpr (std::is_same_v<T, float>) {
                const SimdMask<float> big = fr.m > SimdVec<float>(kSqrt2F32);
                const SimdVec<float> m = select(big, fr.m * SimdVec<float>(0.5f), fr.m);
                const SimdVec<float> k = fr.k + select(big, SimdVec<float>(1.0f), SimdVec<float>(0.0f));
                // Exact Sterbenz subtraction: f in [sqrt(0.5)-1, sqrt(2)-1]
                const SimdVec<float> f = m - SimdVec<float>(1.0f);
                const SimdVec<float> f2 = f * f;
                const SimdVec<float> p = estrin(f, kLogFastPolyF32);
                // ln(1+f) = f - 0.5*f^2 + f^3 * P(f), ZERO divisions.
                const SimdVec<float> r_hi = fma_op(f2, SimdVec<float>(-0.5f), f);
                const SimdVec<float> r_lo = (f2 * f) * p;
                if constexpr (!Base2) {
                    const SimdVec<float> k_ln2_lo = k * SimdVec<float>(kLn2DfF32Lo);
                    const SimdVec<float> ln_m = r_hi + r_lo;
                    return fma_op(k, SimdVec<float>(kLn2DfF32Hi), ln_m + k_ln2_lo);
                } else {
                    const SimdVec<float> log2_m_lo = fma_op(r_hi, SimdVec<float>(kLog2eDfF32Lo), r_lo * SimdVec<float>(kLog2eDfF32Hi));
                    return fma_op(r_hi, SimdVec<float>(kLog2eDfF32Hi), log2_m_lo) + k;
                }
            } else {
                const SimdMask<double> big = fr.m > SimdVec<double>(kSqrt2F64);
                const SimdVec<double> m = select(big, fr.m * SimdVec<double>(0.5), fr.m);
                const SimdVec<double> k = fr.k + select(big, SimdVec<double>(1.0), SimdVec<double>(0.0));
                const SimdVec<double> f = m - SimdVec<double>(1.0); // Exact by Sterbenz
                const DoubleFloat<double> den = quick_two_sum(SimdVec<double>(1.0), m);
                const SimdVec<double> inv_d = SimdVec<double>(1.0) / den.hi;
                const SimdVec<double> u_hi = f * inv_d;
                const SimdVec<double> u_lo = (fnma_op(u_hi, den.hi, f) - u_hi * den.lo) * inv_d;
                const SimdVec<double> s = u_hi * u_hi;
                const SimdVec<double> p = estrin(s, kLogPolyF64);
                const SimdVec<double> two_u_hi = u_hi + u_hi;
                const SimdVec<double> two_u_lo = (u_lo + u_lo) + (two_u_hi * s) * p;
                if constexpr (!Base2) {
                    const DoubleFloat<double> k_ln2 = two_prod(k, SimdVec<double>(kLn2DfF64Hi));
                    const SimdVec<double> k_ln2_lo = fma_op(k, SimdVec<double>(kLn2DfF64Lo), k_ln2.lo);
                    const DoubleFloat<double> sum = two_sum(k_ln2.hi, two_u_hi);
                    return sum.hi + (sum.lo + (k_ln2_lo + two_u_lo));
                } else {
                    const DoubleFloat<double> p = two_prod(two_u_hi, SimdVec<double>(kLog2eDfF64Hi));
                    const SimdVec<double> p_lo = fma_op(
                        two_u_hi, SimdVec<double>(kLog2eDfF64Lo),
                        fma_op(two_u_lo, SimdVec<double>(kLog2eDfF64Hi), p.lo));
                    const DoubleFloat<double> sum = two_sum(k, p.hi);
                    return sum.hi + (sum.lo + p_lo);
                }
            }
        }

    } // namespace math_detail

    namespace math_detail {

        template<typename T, bool Base2>
        KEISAN_NOINLINE inline SimdVec<T> log_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            const SimdMask<T> bad = is_nan(x);
            const SimdMask<T> zero = is_zero(x);
            const SimdMask<T> neg = is_neg_sign(x) && !zero && !bad;
            const SimdMask<T> pinf = is_inf(x) && !is_neg_sign(x);
            const SimdVec<T> xs = select(bad || zero || neg || pinf, SimdVec<T>(T{1}), x);

            SimdVec<T> res = log_core_from_frexp<T, Base2>(frexp_pos(xs));
            res = select(zero, SimdVec<T>(-Tr::inf), res);
            res = select(neg, SimdVec<T>(Tr::qnan), res);
            res = select(pinf, SimdVec<T>(Tr::inf), res);
            res = select(bad, x, res);
            return res;
        }

    } // namespace math_detail

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> log(const SimdVec<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        const SimdMask<T> normal_pos = (x >= SimdVec<T>(Tr::min_normal)) && (x < SimdVec<T>(Tr::inf));
        if (any_of(!normal_pos)) [[unlikely]] {
            return math_detail::log_cold<T, false>(x);
        }
        return math_detail::log_core_from_frexp<T, false>(math_detail::frexp_normal_pos(x));
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> log2(const SimdVec<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        const SimdMask<T> normal_pos = (x >= SimdVec<T>(Tr::min_normal)) && (x < SimdVec<T>(Tr::inf));
        if (any_of(!normal_pos)) [[unlikely]] {
            return math_detail::log_cold<T, true>(x);
        }
        return math_detail::log_core_from_frexp<T, true>(math_detail::frexp_normal_pos(x));
    }

    namespace math_detail {

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> expm1_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            constexpr T kOv = std::is_same_v<T, float> ? 88.72283935546875f : 709.78271289338397;
            constexpr T kUn = std::is_same_v<T, float> ? -18.0f : -38.0;
            constexpr T kSmall = std::is_same_v<T, float> ? kHalfLn2F32 : kHalfLn2F64;
            constexpr T kBigK = std::is_same_v<T, float> ? 25.0f : 54.0;
            constexpr T kNegK = std::is_same_v<T, float> ? -25.0f : -54.0;

            const SimdMask<T> bad = is_nan(x);
            const SimdMask<T> is_ov = x > SimdVec<T>(kOv);
            const SimdMask<T> is_un = x < SimdVec<T>(kUn);
            const SimdMask<T> small = abs(x) <= SimdVec<T>(kSmall);
            const SimdVec<T> xs = select(bad || is_ov || is_un, SimdVec<T>(T{0}), x);

            SimdVec<T> res_small(T{0});
            if (any_of(small)) {
                res_small = df_to_vec(expm1_kernel_df(DoubleFloat<T>{xs, SimdVec<T>(T{0})}));
            }

            SimdVec<T> res_gen(T{0});
            if (any_of(!small && !(bad || is_ov || is_un))) {
                SimdVec<T> k;
                DoubleFloat<T> r;
                if constexpr (std::is_same_v<T, float>) {
                    k = rint(xs * SimdVec<float>(kInvLn2F32));
                    const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(kLn2CwF32Hi), xs);
                    const SimdVec<float> t2 = fnma_op(k, SimdVec<float>(kLn2CwF32Mid), t1);
                    r = two_sum(t2, -k * SimdVec<float>(kLn2CwF32Lo));
                } else {
                    k = rint(xs * SimdVec<double>(kInvLn2F64));
                    const SimdVec<double> t1 = fnma_op(k, SimdVec<double>(kLn2CwF64Hi), xs);
                    const SimdVec<double> t2 = fnma_op(k, SimdVec<double>(kLn2CwF64Mid), t1);
                    r = two_sum(t2, -k * SimdVec<double>(kLn2CwF64Lo));
                }
                const DoubleFloat<T> em = expm1_kernel_df(r);
                const DoubleFloat<T> one_em = df_add(em, SimdVec<T>(T{1}));
                const SimdVec<T> k_clamped = max(min(k, SimdVec<T>(kBigK + T{2})), SimdVec<T>(kNegK - T{2}));
                const DoubleFloat<T> scaled{ldexp_normal(one_em.hi, k_clamped), ldexp_normal(one_em.lo, k_clamped)};
                const SimdVec<T> res_mid = df_to_vec(df_add(scaled, SimdVec<T>(T{-1})));
                const SimdVec<T> res_big = ldexp_split(df_to_vec(one_em), k);
                res_gen = select(k >= SimdVec<T>(kBigK), res_big, res_mid);
            }

            SimdVec<T> res = select(small, res_small, res_gen);
            res = select(is_un, SimdVec<T>(T{-1}), res);
            res = select(is_ov, SimdVec<T>(Tr::inf), res);
            res = select(is_zero(x), x, res);
            res = select(bad, x, res);
            return res;
        }

    } // namespace math_detail

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> expm1(const SimdVec<T>& x) noexcept {
        constexpr T kOv = std::is_same_v<T, float> ? 87.3f : 709.78271289338397;
        constexpr T kUn = std::is_same_v<T, float> ? -18.0f : -38.0;
        constexpr T kSmall = std::is_same_v<T, float> ? math_detail::kHalfLn2F32 : math_detail::kHalfLn2F64;
        constexpr T kBigX = std::is_same_v<T, float> ? 17.5f : 37.5;

        const SimdMask<T> normal = (x >= SimdVec<T>(kUn)) && (x <= SimdVec<T>(kOv));
        if (any_of(!normal)) [[unlikely]] {
            return math_detail::expm1_cold(x);
        }

        if constexpr (std::is_same_v<T, float>) {
            // Unified branchless expm1(x) = 2^k * ((1 - 2^-k) + expm1(r)) for k <= 126.
            // Exact for k=0 (1 - 1 = 0 -> expm1(x)) and k=1..24 (1 - 2^-k exact in float).
            const SimdVec<float> k = rint(x * SimdVec<float>(math_detail::kInvLn2F32));
#if KEISAN_MATH_HAS_FMA
            const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(math_detail::kLn2DfF32Hi), x);
            const SimdVec<float> r = fnma_op(k, SimdVec<float>(math_detail::kLn2DfF32Lo), t1);
#else
            const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(math_detail::kLn2CwF32Hi), x);
            const SimdVec<float> t2 = fnma_op(k, SimdVec<float>(math_detail::kLn2CwF32Mid), t1);
            const SimdVec<float> r = fnma_op(k, SimdVec<float>(math_detail::kLn2CwF32Lo), t2);
#endif
            const SimdVec<float> p = estrin(r, math_detail::kExpm1PolyF32);
            const SimdVec<float> e = fma_op(r * r, fma_op(r, p, SimdVec<float>(0.5f)), r);
            // For k <= -24, 1 - 2^-k loses bits of 1 and e; compute 2^k * (1 + e) - 1 directly.
            const SimdVec<float> two2mk = select(
                k >= SimdVec<float>(25.0f),
                SimdVec<float>(0.0f),
                pow2i(max(-k, SimdVec<float>(-24.0f))));
            const SimdVec<float> m = (SimdVec<float>(1.0f) - two2mk) + e;
            const SimdVec<float> res_mid = ldexp_normal(m, k);
            const SimdVec<float> res_neg_big = ldexp_normal(SimdVec<float>(1.0f) + e, k) - SimdVec<float>(1.0f);
            const SimdVec<float> res = select(k <= SimdVec<float>(-24.0f), res_neg_big, res_mid);
            return select(is_zero(x), x, res);
        } else {
            const SimdMask<double> small = abs(x) <= SimdVec<double>(kSmall);
            if (!any_of(!small)) {
                const SimdVec<double> res = df_to_vec(math_detail::expm1_kernel_df(DoubleFloat<double>{x, SimdVec<double>(0.0)}));
                return select(is_zero(x), x, res);
            }
            const SimdVec<double> k = rint(x * SimdVec<double>(math_detail::kInvLn2F64));
            const SimdVec<double> t1 = fnma_op(k, SimdVec<double>(math_detail::kLn2CwF64Hi), x);
            const SimdVec<double> t2 = fnma_op(k, SimdVec<double>(math_detail::kLn2CwF64Mid), t1);
            const SimdVec<double> r_lo = -k * SimdVec<double>(math_detail::kLn2CwF64Lo);
            const DoubleFloat<double> r = quick_two_sum(t2, r_lo);
            const SimdVec<double> p = estrin(r.hi, math_detail::kExpm1PolyF64);
            const SimdVec<double> tail = fma_op(r.hi * r.hi, fma_op(r.hi, p, SimdVec<double>(0.5)), fma_op(r.hi, r.lo, r.lo));
            const DoubleFloat<double> em = quick_two_sum(r.hi, tail);
            const DoubleFloat<double> one_em = quick_two_sum(SimdVec<double>(1.0), em.hi);
            const SimdVec<double> hi_s = ldexp_split(one_em.hi, k);
            const SimdVec<double> lo_s = ldexp_split(one_em.lo + em.lo, k);
            const DoubleFloat<double> sub = two_sum(hi_s, SimdVec<double>(-1.0));
            const SimdVec<double> res_gen = sub.hi + (sub.lo + lo_s);
            if (!any_of(small)) [[likely]] {
                return select(x > SimdVec<double>(kBigX), hi_s + lo_s, res_gen);
            }
            const SimdVec<double> res_small = df_to_vec(math_detail::expm1_kernel_df(DoubleFloat<double>{x, SimdVec<double>(0.0)}));
            const SimdVec<double> res = select(small, res_small, res_gen);
            return select(is_zero(x), x, res);
        }
    }

    namespace math_detail {

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> log1p_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            const SimdMask<T> bad = is_nan(x);
            const SimdMask<T> eq_m1 = x == SimdVec<T>(T{-1});
            const SimdMask<T> lt_m1 = !bad && (x < SimdVec<T>(T{-1}));
            const SimdMask<T> pinf = is_inf(x) && !is_neg_sign(x);
            const SimdMask<T> small = abs(x) <= SimdVec<T>(static_cast<T>(0.3));
            const SimdMask<T> tiny = abs(x) < SimdVec<T>(std::is_same_v<T, float> ? 0x1p-25f : 0x1p-54);
            const SimdVec<T> xs = select(bad || eq_m1 || lt_m1 || pinf, SimdVec<T>(T{0}), x);

            SimdVec<T> res_small(T{0});
            if (any_of(small)) {
                if constexpr (std::is_same_v<T, float>) {
                    const SimdVec<float> u = xs / (SimdVec<float>(2.0f) + xs);
                    const SimdVec<float> s = u * u;
                    const SimdVec<float> p = estrin(s, kLogPolyF32);
                    const SimdVec<float> two_u = u + u;
                    res_small = fma_op(two_u * s, p, two_u);
                } else {
                    const DoubleFloat<double> den = quick_two_sum(SimdVec<double>(2.0), xs);
                    const DoubleFloat<double> u = df_div(DoubleFloat<double>{xs, SimdVec<double>(0.0)}, den);
                    const SimdVec<double> s = u.hi * u.hi;
                    const SimdVec<double> p = estrin(s, kLogPolyF64);
                    const DoubleFloat<double> two_u{u.hi + u.hi, u.lo + u.lo};
                    res_small = df_to_vec(df_add(two_u, (two_u.hi * s) * p));
                }
            }

            SimdVec<T> res_gen(T{0});
            if (any_of(!small && !(bad || eq_m1 || lt_m1 || pinf))) {
                const SimdVec<T> xs_gen = select(small, SimdVec<T>(T{1}), xs);
                const DoubleFloat<T> one_x = two_sum(SimdVec<T>(T{1}), xs_gen);
                if constexpr (std::is_same_v<T, float>) {
                    const DoubleFloat<float> l = log_hi_lo_f32(one_x.hi);
                    res_gen = l.hi + (l.lo + one_x.lo / one_x.hi);
                } else {
                    const SimdVec<double> l = log_core_from_frexp<double, false>(frexp_normal_pos(one_x.hi));
                    res_gen = l + one_x.lo / one_x.hi;
                }
            }

            SimdVec<T> res = select(small, res_small, res_gen);
            res = select(tiny, x, res);
            res = select(eq_m1, SimdVec<T>(-Tr::inf), res);
            res = select(lt_m1, SimdVec<T>(Tr::qnan), res);
            res = select(pinf, SimdVec<T>(Tr::inf), res);
            res = select(is_zero(x), x, res);
            res = select(bad, x, res);
            return res;
        }

    } // namespace math_detail

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> log1p(const SimdVec<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        const SimdMask<T> safe_gen = (x > SimdVec<T>(T{-1})) && (x < SimdVec<T>(Tr::inf));
        if constexpr (std::is_same_v<T, float>) {
            // Unified branchless log1p(float): two_sum(1, x) + division-free log(u.hi) + u.lo/u.hi.
            // Eliminates the small-branch cold call triggered on [-0.3, 0.3].
            if (any_of(!safe_gen)) [[unlikely]] {
                return math_detail::log1p_cold(x);
            }
            const DoubleFloat<float> u = two_sum(SimdVec<float>(1.0f), x);
            const FrexpResult<float> fr = math_detail::frexp_normal_pos(u.hi);
            const SimdMask<float> big = fr.m > SimdVec<float>(math_detail::kSqrt2F32);
            const SimdVec<float> m = select(big, fr.m * SimdVec<float>(0.5f), fr.m);
            const SimdVec<float> k = fr.k + select(big, SimdVec<float>(1.0f), SimdVec<float>(0.0f));
            const SimdVec<float> f = m - SimdVec<float>(1.0f);
            const SimdVec<float> f2 = f * f;
            const SimdVec<float> p = estrin(f, math_detail::kLogFastPolyF32);
            // |f| <= sqrt(2)-1 < 2, so |f| > |0.5*f^2| strictly; quick_two_sum preserves -0.5*f^2 tail.
            const DoubleFloat<float> r_lead = quick_two_sum(f, f2 * SimdVec<float>(-0.5f));
            const SimdVec<float> r_lo = fma_op(f2 * f, p, r_lead.lo);
            const SimdVec<float> c = u.lo / u.hi;
            const SimdVec<float> res = fma_op(
                k, SimdVec<float>(math_detail::kLn2DfF32Hi),
                r_lead.hi + (r_lo + fma_op(k, SimdVec<float>(math_detail::kLn2DfF32Lo), c)));
            return select(is_zero(x), x, res);
        } else {
            const SimdMask<double> small = abs(x) <= SimdVec<double>(0.3);
            if (any_of(!safe_gen) || any_of(small)) [[unlikely]] {
                return math_detail::log1p_cold(x);
            }
            const DoubleFloat<double> one_x = two_sum(SimdVec<double>(1.0), x);
            const SimdVec<double> l = math_detail::log_core_from_frexp<double, false>(math_detail::frexp_normal_pos(one_x.hi));
            return l + one_x.lo / one_x.hi;
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> tanh(const SimdVec<T>& x) noexcept {
        constexpr T kSmall = static_cast<T>(0.625);
        constexpr T kSat = std::is_same_v<T, float> ? 10.0f : 20.0;
        const SimdVec<T> ax = abs(x);
        const SimdMask<T> small = ax <= SimdVec<T>(kSmall);
        // min(kSat, NaN) == kSat (second-operand rule) keeps exp_fast_normal strictly finite;
        // exp(2*kSat) saturates 1 - 2/(e+1) to exact 1.0 in IEEE-754.
        const SimdVec<T> ax_safe = min(SimdVec<T>(kSat), ax);
        SimdVec<T> mag;
        if constexpr (std::is_same_v<T, double>) {
            const SimdVec<double> e = expm1(ax_safe + ax_safe);
            const SimdVec<double> res_med = e / (e + SimdVec<double>(2.0));
            if (any_of(small)) {
                const SimdVec<double> s = ax_safe * ax_safe;
                const SimdVec<double> p = estrin(s, math_detail::kTanhPolyF64);
                const SimdVec<double> res_small = fma_op(ax_safe * s, p, ax_safe);
                if (all_of(small)) {
                    return copysign_pos(res_small, x);
                }
                mag = select(small, res_small, res_med);
            } else {
                mag = res_med;
            }
            return select(is_nan(x), x, copysign_pos(mag, x));
        } else {
            if (any_of(small)) {
                const SimdVec<T> s = ax_safe * ax_safe;
                const SimdVec<T> p = estrin(s, math_detail::kTanhPolyF32);
                const SimdVec<T> res_small = fma_op(ax_safe * s, p, ax_safe);
                if (all_of(small)) {
                    return copysign_pos(res_small, x);
                }
                const SimdVec<T> e = math_detail::exp_fast_normal(ax_safe + ax_safe);
                const SimdVec<T> res_med = fma_op(SimdVec<T>(T{-2}), SimdVec<T>(T{1}) / (e + SimdVec<T>(T{1})), SimdVec<T>(T{1}));
                mag = select(small, res_small, res_med);
            } else {
                const SimdVec<T> e = math_detail::exp_fast_normal(ax_safe + ax_safe);
                mag = fma_op(SimdVec<T>(T{-2}), SimdVec<T>(T{1}) / (e + SimdVec<T>(T{1})), SimdVec<T>(T{1}));
            }
            return select(is_nan(x), x, copysign_pos(mag, x));
        }
    }

} // namespace keisan::simd
