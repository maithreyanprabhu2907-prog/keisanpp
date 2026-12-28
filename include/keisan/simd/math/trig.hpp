#pragma once

// keisan/simd/math/trig.hpp - Wave 1 & Wave 2 SIMD trigonometric and inverse trigonometric functions
//
// Provides:
//   Wave 1: sin, cos, sincos
//   Wave 2: tan, asin, acos, atan, atan2
//
// Uses full-domain Cody-Waite + Payne-Hanek reduction from trig_reduce.hpp.
// All polynomial coefficients and constants verified with 512-bit MPFR Remez/Taylor.
// Original C++20 implementation, zero heap allocations, strict IEEE-754 compatibility.

#include "trig_reduce.hpp"

namespace keisan::simd {

    template<typename T>
    struct SinCosResult {
        SimdVec<T> sin;
        SimdVec<T> cos;
    };

    namespace math_detail {

        // Constants (512-bit MPFR verified)
        inline constexpr float kPiDfF32Hi = 0x1.921fb6p+1f;
        inline constexpr float kPiDfF32Lo = -0x1.777a5cp-24f;
        inline constexpr float kPiLoRatioF32 = -0x1.de12cap-26f;
        inline constexpr float kPi4DfF32Hi = 0x1.921fb6p-1f;
        inline constexpr float kPi4DfF32Lo = -0x1.777a5cp-26f;
        inline constexpr float kPi34DfF32Hi = 0x1.2d97c8p+1f;
        inline constexpr float kPi34DfF32Lo = -0x1.99bc5cp-28f;
        inline constexpr float kTanPi8F32 = 0x1.a8279ap-2f;
        inline constexpr float kTan3Pi8F32 = 0x1.3504f4p+1f;

        inline constexpr double kPiDfF64Hi = 0x1.921fb54442d18p+1;
        inline constexpr double kPiDfF64Lo = 0x1.1a62633145c07p-53;
        inline constexpr double kPiLoRatioF64 = 0x1.678afae35cdd1p-55;
        inline constexpr double kPi4DfF64Hi = 0x1.921fb54442d18p-1;
        inline constexpr double kPi4DfF64Lo = 0x1.1a62633145c07p-55;
        inline constexpr double kPi34DfF64Hi = 0x1.2d97c7f3321d2p+1;
        inline constexpr double kPi34DfF64Lo = 0x1.a79394c9e8a0ap-54;
        inline constexpr double kTanPi8F64 = 0x1.a827999fcef32p-2;
        inline constexpr double kTan3Pi8F64 = 0x1.3504f333f9de6p+1;

        // SIN: (sin(r)/r - 1) / r^2 on r^2 in [0, (pi/4)^2]
        inline constexpr float kSinPolyF32[4] = {
            -0x1.555556p-3f,
            0x1.11110ep-7f,
            -0x1.a013a8p-13f,
            0x1.6dbe4ap-19f
        };
        inline constexpr double kSinPolyF64[8] = {
            -0x1.5555555555555p-3,
            0x1.1111111111111p-7,
            -0x1.a01a01a01a019p-13,
            0x1.71de3a556c2c9p-19,
            -0x1.ae64567e732fp-26,
            0x1.61245fb51769ep-33,
            -0x1.ae7c53dfda86p-41,
            0x1.9242c5427963cp-49
        };

        // COS: (cos(r) - 1 + 0.5*r^2) / r^4 on r^2 in [0, (pi/4)^2]
        inline constexpr float kCosPolyF32[4] = {
            0x1.555556p-5f,
            -0x1.6c16cp-10f,
            0x1.a015c6p-16f,
            -0x1.252474p-22f
        };
        inline constexpr double kCosPolyF64[7] = {
            0x1.5555555555555p-5,
            -0x1.6c16c16c16c16p-10,
            0x1.a01a01a019d0bp-16,
            -0x1.27e4fb7712dfcp-22,
            0x1.1eed8deba664cp-29,
            -0x1.9394ba22114dp-37,
            0x1.ab7866794c597p-45
        };

        // TAN: (tan(r)/r - 1) / r^2 on r^2 in [0, (pi/4)^2] (60-digit Chebyshev minimax)
        inline constexpr float kTanPolyF32[7] = {
            0x1.555556p-2f,
            0x1.111088p-3f,
            0x1.ba529ap-5f,
            0x1.623d94p-6f,
            0x1.46708cp-7f,
            0x1.36b996p-10f,
            0x1.f7ba60p-9f
        };
        inline constexpr double kTanPolyF64[15] = {
            0x1.5555555555555p-2,
            0x1.1111111111099p-3,
            0x1.ba1ba1ba29c21p-5,
            0x1.664f487d825e1p-6,
            0x1.226e3662c71bfp-7,
            0x1.d6d3944502de5p-9,
            0x1.7da7fa99fca91p-10,
            0x1.351b7f935bf85p-11,
            0x1.f9e369939f5edp-13,
            0x1.796ce0408401dp-14,
            0x1.d24dfe20bc85bp-15,
            -0x1.718e379a38132p-17,
            0x1.3251e75204828p-15,
            -0x1.3347cc60aa3fcp-16,
            0x1.1ca765e4c0039p-17
        };

        // ASIN: (asin(x)/x - 1) / x^2 on x^2 in [0, 0.25]
        inline constexpr float kAsinPolyF32[6] = {
            0x1.555554p-3f,
            0x1.333448p-4f,
            0x1.6d55e6p-5f,
            0x1.fe10bap-6f,
            0x1.169f76p-6f,
            0x1.15e1a4p-5f
        };
        // 60-digit Chebyshev minimax deg=15 (16 coeffs vs 26 Taylor, approx err 0.056 f64 eps)
        inline constexpr double kAsinPolyF64[16] = {
            0x1.5555555555555p-3,
            0x1.3333333333334p-4,
            0x1.6db6db6db6c75p-5,
            0x1.f1c71c71dc217p-6,
            0x1.6e8ba2e2f8089p-6,
            0x1.1c4ec5dfe81d9p-6,
            0x1.c99964e8e2de8p-7,
            0x1.7a8b73dc1b007p-7,
            0x1.3fa92e3923959p-7,
            0x1.14f7ebcffc822p-7,
            0x1.c232290f7ae75p-8,
            0x1.1e6dafec868fcp-7,
            -0x1.641b6703bb104p-9,
            0x1.b20b9dc229eb5p-6,
            -0x1.dfdd83264a978p-6,
            0x1.06c051be25377p-5
        };

        // ATAN on t in [0, 1]: (atan(t)/t - 1) / t^2 (80-digit relative-weighted Chebyshev minimax)
        //   F32[8]  max rel err = 1.680e-08 (0.28 f32 ULP)
        //   F64[20] max rel err = 8.809e-18 (0.08 f64 ULP)
        inline constexpr float kAtan01PolyF32[8] = {
            -0x1.5554dcp-2f,
            0x1.9978d2p-3f,
            -0x1.2309e8p-3f,
            0x1.b4da68p-4f,
            -0x1.35497ep-4f,
            0x1.61e0eep-5f,
            -0x1.0c0ad4p-6f,
            0x1.7e9396p-9f
        };
        inline constexpr double kAtan01PolyF64[20] = {
            -0x1.5555555555545p-2,
            0x1.999999999783cp-3,
            -0x1.24924923ea4a7p-3,
            0x1.c71c7194e5217p-4,
            -0x1.745d12ed44e90p-4,
            0x1.3b1372f657e1cp-4,
            -0x1.110ea65d53fbbp-4,
            0x1.e1bef4f97f603p-5,
            -0x1.ae6a8f33d89d0p-5,
            0x1.82fbf3fcabacap-5,
            -0x1.59e7b3e91d91bp-5,
            0x1.2c94c08f528b8p-5,
            -0x1.ead73473914e1p-6,
            0x1.68d72cf9c07fep-6,
            -0x1.c7e5de3cdcd33p-7,
            0x1.d7254506a523dp-8,
            -0x1.789e09d47b3a7p-9,
            0x1.b05e4ff07dfe8p-11,
            -0x1.3afe2459d358cp-13,
            0x1.b385b7db5966dp-17
        };

        // ATAN on |t| <= tan(pi/8) (used by atan2_cold DF path)
        inline constexpr float kAtanPolyF32[6] = {
            -0x1.555556p-2f,
            0x1.99997cp-3f,
            -0x1.248a58p-3f,
            0x1.c583eap-4f,
            -0x1.617b08p-4f,
            0x1.9e89f4p-5f
        };
        inline constexpr double kAtanPolyF64[12] = {
            -0x1.5555555555555p-2,
            0x1.9999999999957p-3,
            -0x1.249249248dbabp-3,
            0x1.c71c71c32f1acp-4,
            -0x1.745d1665a8a07p-4,
            0x1.3b1393ab21c08p-4,
            -0x1.110e95e0b00fep-4,
            0x1.e19b40a53c754p-5,
            -0x1.ac82c9bebff1fp-5,
            0x1.750173d8ccb71p-5,
            -0x1.1b8b10e6bb8abp-5,
            0x1.0b8c602ae581ap-6
        };

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> sin_kernel_df(const SimdVec<T>& r_hi, const SimdVec<T>& r_lo) noexcept {
            const SimdVec<T> r2 = r_hi * r_hi;
            SimdVec<T> ps;
            if constexpr (std::is_same_v<T, float>) {
                ps = estrin(r2, kSinPolyF32);
            } else {
                ps = estrin(r2, kSinPolyF64);
            }
            const SimdVec<T> r3 = r_hi * r2;
            const SimdVec<T> corr = fma_op(r3, ps, r_lo * fma_op(SimdVec<T>(T{-0.5}), r2, SimdVec<T>(T{1})));
            return two_sum(r_hi, corr);
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> cos_kernel_df(const SimdVec<T>& r_hi, const SimdVec<T>& r_lo) noexcept {
            const DoubleFloat<T> r2_exact = two_sqr(r_hi);
            SimdVec<T> pc;
            if constexpr (std::is_same_v<T, float>) {
                pc = estrin(r2_exact.hi, kCosPolyF32);
            } else {
                pc = estrin(r2_exact.hi, kCosPolyF64);
            }
            const SimdVec<T> r4 = r2_exact.hi * r2_exact.hi;
            const DoubleFloat<T> neg_half_r2{r2_exact.hi * SimdVec<T>(T{-0.5}), r2_exact.lo * SimdVec<T>(T{-0.5})};
            const DoubleFloat<T> one_m = two_sum(SimdVec<T>(T{1}), neg_half_r2.hi);
            const SimdVec<T> tail = fma_op(r4, pc, fnma_op(r_hi, r_lo, neg_half_r2.lo));
            return quick_two_sum(one_m.hi, one_m.lo + tail);
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> asin_small_df(const SimdVec<T>& x) noexcept {
            const SimdVec<T> x2 = x * x;
            SimdVec<T> p;
            if constexpr (std::is_same_v<T, float>) {
                p = estrin(x2, kAsinPolyF32);
            } else {
                p = estrin(x2, kAsinPolyF64);
            }
            return quick_two_sum(x, (x * x2) * p);
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> pi_df() noexcept {
            if constexpr (std::is_same_v<T, float>) {
                return DoubleFloat<float>{SimdVec<float>(kPiDfF32Hi), SimdVec<float>(kPiDfF32Lo)};
            } else {
                return DoubleFloat<double>{SimdVec<double>(kPiDfF64Hi), SimdVec<double>(kPiDfF64Lo)};
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> pi2_df() noexcept {
            if constexpr (std::is_same_v<T, float>) {
                return DoubleFloat<float>{SimdVec<float>(kPi2DfF32Hi), SimdVec<float>(kPi2DfF32Lo)};
            } else {
                return DoubleFloat<double>{SimdVec<double>(kPi2DfF64Hi), SimdVec<double>(kPi2DfF64Lo)};
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> pi4_df() noexcept {
            if constexpr (std::is_same_v<T, float>) {
                return DoubleFloat<float>{SimdVec<float>(kPi4DfF32Hi), SimdVec<float>(kPi4DfF32Lo)};
            } else {
                return DoubleFloat<double>{SimdVec<double>(kPi4DfF64Hi), SimdVec<double>(kPi4DfF64Lo)};
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> pi34_df() noexcept {
            if constexpr (std::is_same_v<T, float>) {
                return DoubleFloat<float>{SimdVec<float>(kPi34DfF32Hi), SimdVec<float>(kPi34DfF32Lo)};
            } else {
                return DoubleFloat<double>{SimdVec<double>(kPi34DfF64Hi), SimdVec<double>(kPi34DfF64Lo)};
            }
        }

        // 2-stream Horner for even-length float polynomials: only 1 extra mul (x^2), minimal regs.
        template<typename T, std::size_t N>
            requires (N >= 4 && N % 2 == 0)
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> dual_horner(const SimdVec<T>& x, const T (&c)[N]) noexcept {
            const SimdVec<T> x2 = x * x;
            SimdVec<T> pe(c[N - 2]);
            SimdVec<T> po(c[N - 1]);
            for (std::size_t i = N - 2; i >= 2; i -= 2) {
                pe = fma_op(pe, x2, SimdVec<T>(c[i - 2]));
                po = fma_op(po, x2, SimdVec<T>(c[i - 1]));
            }
            return fma_op(po, x, pe);
        }

        // Single-fold [0, 1] atan(|x|): only 1 compare, 1 divide, zero m_mid / pi/4 cancellation!
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> atan_pos_fast(const SimdVec<T>& ax) noexcept {
            const SimdVec<T> one(T{1});
            const SimdMask<T> hi = ax > one;
            // Guard divisor against 0 (e.g. atan_cold masks NaN/Inf to 0) to avoid spurious FE_DIVBYZERO.
            const SimdVec<T> ax_div = select(hi, ax, one);
            const SimdVec<T> t = select(hi, one / ax_div, ax);
            const SimdVec<T> s = t * t;
            SimdVec<T> p;
            if constexpr (std::is_same_v<T, float>) {
                p = dual_horner(s, kAtan01PolyF32);
            } else {
                p = estrin(s, kAtan01PolyF64);
            }
            constexpr T kPi2Hi = std::is_same_v<T, float> ? kPi2DfF32Hi : kPi2DfF64Hi;
            constexpr T kPi2Lo = std::is_same_v<T, float> ? kPi2DfF32Lo : kPi2DfF64Lo;
            if constexpr (std::is_same_v<T, float>) {
                if (any_of(hi)) {
                    const SimdVec<float> t_lo = select(hi, fnma_op(t, ax_div, one) / ax_div, SimdVec<float>(0.0f));
                    const SimdVec<float> corr = fma_op(t * s, p, t_lo / (one + s));
                    const DoubleFloat<float> at = quick_two_sum(t, corr);
                    const SimdVec<float> hi_res = (SimdVec<float>(kPi2Hi) - at.hi) + (SimdVec<float>(kPi2Lo) - at.lo);
                    return select(hi, hi_res, fma_op(t * s, p, t));
                }
                return fma_op(t * s, p, t);
            } else {
                const SimdVec<T> at = fma_op(t * s, p, t);
                return select(hi, (SimdVec<T>(kPi2Hi) - at) + SimdVec<T>(kPi2Lo), at);
            }
        }

        // Exact DoubleFloat atan(|x|) used by atan2 (single division + residual!).
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> atan_pos_df(const SimdVec<T>& ax, const SimdVec<T>& ax_lo = SimdVec<T>(T{0})) noexcept {
            constexpr T kT1 = std::is_same_v<T, float> ? kTanPi8F32 : kTanPi8F64;
            constexpr T kT2 = std::is_same_v<T, float> ? kTan3Pi8F32 : kTan3Pi8F64;
            const SimdVec<T> one(T{1});
            const SimdMask<T> m_hi = ax > SimdVec<T>(kT2);
            const SimdMask<T> m_mid = (!m_hi) && (ax > SimdVec<T>(kT1));

            const SimdVec<T> num_hi = select(m_hi, SimdVec<T>(T{-1}), select(m_mid, ax - one, ax));
            const SimdVec<T> num_lo = select(m_hi, SimdVec<T>(T{0}), ax_lo);
            const SimdVec<T> den_hi = select(m_hi, ax, select(m_mid, ax + one, one));
            const SimdVec<T> den_lo = select(m_hi, ax_lo, select(m_mid, ax_lo, SimdVec<T>(T{0})));

            const SimdVec<T> inv_d = one / den_hi;
            const SimdVec<T> t_hi = num_hi * inv_d;
            const SimdVec<T> t_lo = (fnma_op(t_hi, den_hi, num_hi) + fnma_op(t_hi, den_lo, num_lo)) * inv_d;
            const SimdVec<T> s = t_hi * t_hi;
            SimdVec<T> p;
            if constexpr (std::is_same_v<T, float>) {
                p = estrin(s, kAtanPolyF32);
            } else {
                p = estrin(s, kAtanPolyF64);
            }
            const DoubleFloat<T> at = df_add(DoubleFloat<T>{t_hi, t_lo}, (t_hi * s) * p);
            DoubleFloat<T> off{SimdVec<T>(T{0}), SimdVec<T>(T{0})};
            off = df_select(m_mid, pi4_df<T>(), off);
            off = df_select(m_hi, pi2_df<T>(), off);
            return df_add(off, at);
        }

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> tan_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            const SimdMask<T> bad = !is_finite(x);
            const TrigReduceResult<T> red = trig_reduce_pi_2(x);
            const DoubleFloat<T> sr = sin_kernel_df(red.r_hi, red.r_lo);
            const DoubleFloat<T> cr = cos_kernel_df(red.r_hi, red.r_lo);
            const SimdMask<T> odd_q = (red.q == SimdVec<T>(T{1})) || (red.q == SimdVec<T>(T{3}));
            const DoubleFloat<T> num = df_select(odd_q, df_neg(cr), sr);
            const DoubleFloat<T> den = df_select(odd_q, sr, cr);
            SimdVec<T> res = df_to_vec(df_div(num, den));
            const SimdVec<T> nan_val = select(is_nan(x), x, SimdVec<T>(Tr::qnan));
            res = select(is_zero(x), x, res);
            res = select(bad, nan_val, res);
            return res;
        }

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> asin_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            const SimdMask<T> bad = is_nan(x);
            const SimdVec<T> ax = abs(x);
            const SimdMask<T> oob = !bad && (ax > SimdVec<T>(T{1}));
            const SimdVec<T> ax_safe = select(bad || oob, SimdVec<T>(T{0}), ax);
            const SimdMask<T> hi = ax_safe > SimdVec<T>(T{0.5});
            const SimdVec<T> t = select(hi, sqrt((SimdVec<T>(T{1}) - ax_safe) * SimdVec<T>(T{0.5})), ax_safe);
            const DoubleFloat<T> a = asin_small_df(t);
            const DoubleFloat<T> two_a{a.hi + a.hi, a.lo + a.lo};
            const DoubleFloat<T> a_hi = df_sub(pi2_df<T>(), two_a);
            SimdVec<T> res = copysign(df_to_vec(df_select(hi, a_hi, a)), x);
            res = select(is_zero(x), x, res);
            res = select(oob, SimdVec<T>(Tr::qnan), res);
            res = select(bad, x, res);
            return res;
        }

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> acos_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            const SimdMask<T> bad = is_nan(x);
            const SimdVec<T> ax = abs(x);
            const SimdMask<T> oob = !bad && (ax > SimdVec<T>(T{1}));
            const SimdVec<T> xs = select(bad || oob, SimdVec<T>(T{0}), x);
            const SimdVec<T> axs = abs(xs);
            const SimdMask<T> pos_hi = xs > SimdVec<T>(T{0.5});
            const SimdMask<T> neg_hi = xs < SimdVec<T>(T{-0.5});
            const SimdMask<T> hi = pos_hi || neg_hi;
            const SimdVec<T> t = select(hi, sqrt((SimdVec<T>(T{1}) - axs) * SimdVec<T>(T{0.5})), xs);
            const DoubleFloat<T> a = asin_small_df(t);
            const DoubleFloat<T> two_a{a.hi + a.hi, a.lo + a.lo};
            const SimdVec<T> res_mid = df_to_vec(df_sub(pi2_df<T>(), a));
            const SimdVec<T> res_pos = df_to_vec(two_a);
            const SimdVec<T> res_neg = df_to_vec(df_sub(pi_df<T>(), two_a));
            SimdVec<T> res = select(pos_hi, res_pos, select(neg_hi, res_neg, res_mid));
            res = select(oob, SimdVec<T>(Tr::qnan), res);
            res = select(bad, x, res);
            return res;
        }

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> atan_cold(const SimdVec<T>& x) noexcept {
            constexpr T kHuge = std::is_same_v<T, float> ? 1e10f : 1e20;
            const SimdMask<T> bad = is_nan(x);
            const SimdVec<T> ax = abs(x);
            const SimdMask<T> huge = is_inf(x) || (!bad && (ax > SimdVec<T>(kHuge)));
            const SimdVec<T> ax_safe = select(bad || huge, SimdVec<T>(T{1}), ax);
            SimdVec<T> mag = atan_pos_fast(ax_safe);
            mag = select(huge, pi2_df<T>().hi, mag);
            SimdVec<T> res = copysign(mag, x);
            res = select(is_zero(x), x, res);
            res = select(bad, x, res);
            return res;
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> tan_fast_core(const TrigReduceResult<T>& red) noexcept {
            const SimdVec<T> r2 = red.r_hi * red.r_hi;
            SimdVec<T> pt;
            if constexpr (std::is_same_v<T, float>) {
                pt = estrin(r2, kTanPolyF32);
            } else {
                pt = estrin(r2, kTanPolyF64);
            }
            // Keep split (t_hi, t_lo) and red.r_lo (nonzero from Payne-Hanek when |x| > kCwLimit)
            // so odd-quadrant -1/t retains <= 1 ULP accuracy across the full finite domain.
            const SimdVec<T> poly_tail = fma_op(red.r_hi * r2, pt, red.r_lo * fma_op(red.r_hi, red.r_hi, SimdVec<T>(T{1})));
            const DoubleFloat<T> t = quick_two_sum(red.r_hi, poly_tail);
            const SimdMask<T> odd_q = (red.q == SimdVec<T>(T{1})) || (red.q == SimdVec<T>(T{3}));
            if (any_of(odd_q)) {
                const SimdVec<T> inv = SimdVec<T>(T{-1}) / t.hi;
                // 1 Newton residual refinement avoids 0.5-ULP rounding loss of inv and inv*inv overflow.
                const SimdVec<T> err = fma_op(inv, t.lo, fma_op(inv, t.hi, SimdVec<T>(T{1})));
                const SimdVec<T> t_neg = fma_op(inv, err, inv);
                return select(odd_q, t_neg, t.hi + t.lo);
            }
            return t.hi + t.lo;
        }

        template<typename T>
        KEISAN_NOINLINE inline SimdVec<T> atan2_cold(const SimdVec<T>& y, const SimdVec<T>& x) noexcept {
            const SimdMask<T> y_nan = is_nan(y);
            const SimdMask<T> x_nan = is_nan(x);
            const SimdMask<T> y_zero = is_zero(y);
            const SimdMask<T> x_zero = is_zero(x);
            const SimdMask<T> y_inf = is_inf(y);
            const SimdMask<T> x_inf = is_inf(x);
            const SimdMask<T> x_neg = is_neg_sign(x);

            const SimdMask<T> special = y_nan || x_nan || y_zero || x_zero || y_inf || x_inf;
            const SimdVec<T> ax = select(special, SimdVec<T>(T{1}), abs(x));
            const SimdVec<T> ay = select(special, SimdVec<T>(T{1}), abs(y));
            const SimdMask<T> swap = ay > ax;
            const SimdVec<T> num = select(swap, ax, ay);
            const SimdVec<T> den = select(swap, ay, ax);
            // Pre-scale (num, den) by a power of 2 so non-FMA two_prod(r_hi, den) never underflows
            // into subnormal cross-terms (which /den amplifies) or overflows huge denominators.
            using Tr = IeeeTraits<T>;
            constexpr T kUpNumLim = std::is_same_v<T, float> ? 0x1p-74f : 0x1p-908;
            constexpr T kUpDenLim = std::is_same_v<T, float> ? 0x1p+50f : 0x1p+850;
            constexpr T kScaleUp  = std::is_same_v<T, float> ? 0x1p+76f : 0x1p+164;
            constexpr T kMinRForLo = std::is_same_v<T, float> ? 0x1p-16f : 0x1p-30;
            const SimdMask<T> up = (num < SimdVec<T>(kUpNumLim)) && (den < SimdVec<T>(kUpDenLim));
            const SimdMask<T> dn = den > SimdVec<T>(Tr::max_val * T{0.25});
            const SimdVec<T> sc = select(up, SimdVec<T>(kScaleUp),
                                         select(dn, SimdVec<T>(T{0.25}), SimdVec<T>(T{1})));
            const SimdVec<T> ns = num * sc;
            const SimdVec<T> ds = den * sc;
            // Direct divide avoids 1/den overflow when den is subnormal (e.g. denorm_min).
            const SimdVec<T> r_hi = ns / ds;
            // For r_hi < 2^-16 (f32) / 2^-30 (f64), atan(r) == r to full RNE precision, so r_lo == 0.
            const SimdMask<T> r_lo_ok = (r_hi >= SimdVec<T>(kMinRForLo)) && (ns >= SimdVec<T>(kUpNumLim));
            const SimdVec<T> r_lo = select(r_lo_ok, fnma_op(r_hi, ds, ns) / ds, SimdVec<T>(T{0}));

            const DoubleFloat<T> a0 = atan_pos_df(r_hi, r_lo);
            const DoubleFloat<T> a1 = df_select(swap, df_sub(pi2_df<T>(), a0), a0);
            const DoubleFloat<T> a2 = df_select(x_neg, df_sub(pi_df<T>(), a1), a1);
            SimdVec<T> res = copysign(df_to_vec(a2), y);

            const SimdVec<T> pi = pi_df<T>().hi;
            const SimdVec<T> pi2 = pi2_df<T>().hi;
            const SimdVec<T> pi4 = pi4_df<T>().hi;
            const SimdVec<T> pi34 = pi34_df<T>().hi;

            res = select(y_zero && !x_nan, copysign(select(x_neg, pi, SimdVec<T>(T{0})), y), res);
            res = select(x_zero && !y_zero && !y_nan, copysign(pi2, y), res);
            res = select(y_inf && !x_nan, copysign(select(x_inf, select(x_neg, pi34, pi4), pi2), y), res);
            res = select(x_inf && !y_inf && !y_zero && !y_nan, copysign(select(x_neg, pi, SimdVec<T>(T{0})), y), res);
            res = select(y_nan || x_nan, y + x, res);
            return res;
        }

    } // namespace math_detail

    // =========================================================================
    // Wave 1: sincos, sin, cos
    // =========================================================================

    namespace math_detail {

        template<typename T>
        KEISAN_NOINLINE inline SinCosResult<T> sincos_cold(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            const SimdMask<T> bad = !is_finite(x);
            const TrigReduceResult<T> red = trig_reduce_pi_2(x);
            const SimdVec<T> sr = df_to_vec(sin_kernel_df(red.r_hi, red.r_lo));
            const SimdVec<T> cr = df_to_vec(cos_kernel_df(red.r_hi, red.r_lo));

            const SimdMask<T> q1 = red.q == SimdVec<T>(T{1});
            const SimdMask<T> q2 = red.q == SimdVec<T>(T{2});
            const SimdMask<T> q3 = red.q == SimdVec<T>(T{3});
            const SimdMask<T> swap = q1 || q3;
            const SimdMask<T> neg_s = q2 || q3;
            const SimdMask<T> neg_c = q1 || q2;

            SimdVec<T> s = set_sign_if(neg_s, select(swap, cr, sr));
            SimdVec<T> c = set_sign_if(neg_c, select(swap, sr, cr));

            const SimdVec<T> nan_val = select(is_nan(x), x, SimdVec<T>(Tr::qnan));
            s = select(is_zero(x), x, s);
            c = select(is_zero(x), SimdVec<T>(T{1}), c);
            s = select(bad, nan_val, s);
            c = select(bad, nan_val, c);
            return SinCosResult<T>{s, c};
        }

    } // namespace math_detail

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SinCosResult<T> sincos(const SimdVec<T>& x) noexcept {
        constexpr T kCwLimit = std::is_same_v<T, float> ? math_detail::kCwLimitF32 : math_detail::kCwLimitF64;
        if (!all_of(abs(x) <= SimdVec<T>(kCwLimit))) [[unlikely]] {
            return math_detail::sincos_cold(x);
        }
        const TrigReduceResult<T> red = trig_reduce_pi_2(x);
        SimdVec<T> sr, cr;
        if constexpr (std::is_same_v<T, float>) {
            const SimdVec<float> r2 = red.r_hi * red.r_hi;
            const SimdVec<float> r2_lo = fma_op(red.r_hi, red.r_hi, -r2);
            const SimdVec<float> ps = estrin(r2, math_detail::kSinPolyF32);
            const SimdVec<float> pc = estrin(r2, math_detail::kCosPolyF32);
#if KEISAN_MATH_HAS_FMA
            sr = red.r_hi + (red.r_hi * r2) * ps;
            const SimdVec<float> c_hi = fma_op(SimdVec<float>(-0.5f), r2, SimdVec<float>(1.0f));
            const SimdVec<float> c_err = fma_op(SimdVec<float>(-0.5f), r2, SimdVec<float>(1.0f) - c_hi);
            cr = c_hi + fma_op(r2 * r2, pc, fma_op(SimdVec<float>(-0.5f), r2_lo, c_err));
#else
            const SimdVec<float> s_tail = fma_op(red.r_hi * r2, ps, red.r_lo * fma_op(SimdVec<float>(-0.5f), r2, SimdVec<float>(1.0f)));
            sr = red.r_hi + s_tail;
            const SimdVec<float> c_hi = fma_op(SimdVec<float>(-0.5f), r2, SimdVec<float>(1.0f));
            const SimdVec<float> c_err = fma_op(SimdVec<float>(-0.5f), r2, SimdVec<float>(1.0f) - c_hi);
            const SimdVec<float> c_tail = fma_op(r2 * r2, pc, fma_op(SimdVec<float>(-0.5f), r2_lo, fnma_op(red.r_hi, red.r_lo, c_err)));
            cr = c_hi + c_tail;
#endif
        } else {
            // Share r2 = two_sqr(r_hi) and skip redundant quick_two_sum/df_to_vec.
            const DoubleFloat<double> r2 = two_sqr(red.r_hi);
            const SimdVec<double> r3 = red.r_hi * r2.hi;
            const SimdVec<double> r4 = r2.hi * r2.hi;
            const SimdVec<double> ps = estrin(r2.hi, math_detail::kSinPolyF64);
            const SimdVec<double> pc = estrin(r2.hi, math_detail::kCosPolyF64);
            const SimdVec<double> s_corr = fma_op(r3, ps, red.r_lo * fma_op(SimdVec<double>(-0.5), r2.hi, SimdVec<double>(1.0)));
            sr = red.r_hi + s_corr;
            const SimdVec<double> nh_r2_hi = r2.hi * SimdVec<double>(-0.5);
            const SimdVec<double> nh_r2_lo = r2.lo * SimdVec<double>(-0.5);
            const DoubleFloat<double> one_m = two_sum(SimdVec<double>(1.0), nh_r2_hi);
            const SimdVec<double> c_tail = fma_op(r4, pc, fnma_op(red.r_hi, red.r_lo, nh_r2_lo));
            cr = one_m.hi + (one_m.lo + c_tail);
        }

        const SimdMask<T> q1 = red.q == SimdVec<T>(T{1});
        const SimdMask<T> q2 = red.q == SimdVec<T>(T{2});
        const SimdMask<T> q3 = red.q == SimdVec<T>(T{3});
        const SimdMask<T> swap = q1 || q3;
        const SimdMask<T> neg_s = q2 || q3;
        const SimdMask<T> neg_c = q1 || q2;
        SimdVec<T> s = set_sign_if(neg_s, select(swap, cr, sr));
        s = select(is_zero(x), x, s);
        const SimdVec<T> c = set_sign_if(neg_c, select(swap, sr, cr));
        return SinCosResult<T>{s, c};
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sin(const SimdVec<T>& x) noexcept {
        return sincos(x).sin;
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> cos(const SimdVec<T>& x) noexcept {
        return sincos(x).cos;
    }

    // =========================================================================
    // Wave 2: tan, asin, acos, atan, atan2
    // =========================================================================

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> tan(const SimdVec<T>& x) noexcept {
        if (!all_of(is_finite(x))) [[unlikely]] {
            return math_detail::tan_cold(x);
        }
        const SimdVec<T> res = math_detail::tan_fast_core(trig_reduce_pi_2(x));
        return select(is_zero(x), x, res);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> asin(const SimdVec<T>& x) noexcept {
        const SimdVec<T> ax = abs(x);
        if (!all_of(ax <= SimdVec<T>(T{1}))) [[unlikely]] {
            return math_detail::asin_cold(x);
        }
        const SimdMask<T> hi = ax > SimdVec<T>(T{0.5});
        // Compute z before sqrt so estrin(z, kAsinPoly) overlaps with hardware sqrt latency.
        const SimdVec<T> z = select(hi, fnma_op(SimdVec<T>(T{0.5}), ax, SimdVec<T>(T{0.5})), ax * ax);
        const SimdVec<T> t = select(hi, sqrt(z), ax);
        if constexpr (std::is_same_v<T, float>) {
            const SimdVec<float> p = estrin(z, math_detail::kAsinPolyF32);
            const DoubleFloat<float> a = quick_two_sum(t, (t * z) * p);
            const SimdVec<float> hi_mag =
                (SimdVec<float>(math_detail::kPi2DfF32Hi) - (a.hi + a.hi)) +
                (SimdVec<float>(math_detail::kPi2DfF32Lo) - (a.lo + a.lo));
            return copysign_pos(select(hi, hi_mag, a.hi), x);
        } else {
            const SimdVec<double> p = estrin(z, math_detail::kAsinPolyF64);
            const DoubleFloat<double> a = quick_two_sum(t, (t * z) * p);
            const SimdVec<double> hi_mag =
                (math_detail::pi2_df<double>().hi - (a.hi + a.hi)) +
                (math_detail::pi2_df<double>().lo - (a.lo + a.lo));
            return copysign_pos(select(hi, hi_mag, a.hi + a.lo), x);
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> acos(const SimdVec<T>& x) noexcept {
        const SimdVec<T> ax = abs(x);
        if (!all_of(ax <= SimdVec<T>(T{1}))) [[unlikely]] {
            return math_detail::acos_cold(x);
        }
        const SimdMask<T> pos_hi = x > SimdVec<T>(T{0.5});
        const SimdMask<T> neg_hi = x < SimdVec<T>(T{-0.5});
        const SimdMask<T> hi = pos_hi || neg_hi;
        // Single sqrt overlapped with polynomial evaluation across all three regions!
        const SimdVec<T> z = select(hi, fnma_op(SimdVec<T>(T{0.5}), ax, SimdVec<T>(T{0.5})), ax * ax);
        const SimdVec<T> t = select(hi, sqrt(z), x);
        if constexpr (std::is_same_v<T, float>) {
            const SimdVec<float> p = estrin(z, math_detail::kAsinPolyF32);
            const SimdVec<float> tail = (t * z) * p;
            const SimdVec<float> res_mid = (SimdVec<float>(math_detail::kPi2DfF32Hi) - t) +
                                           (SimdVec<float>(math_detail::kPi2DfF32Lo) - tail);
            const SimdVec<float> res_pos = (t + tail) * SimdVec<float>(2.0f);
            const SimdVec<float> res_neg =
                fma_op(SimdVec<float>(-2.0f), t, SimdVec<float>(math_detail::kPiDfF32Hi)) +
                fma_op(SimdVec<float>(-2.0f), tail, SimdVec<float>(math_detail::kPiDfF32Lo));
            return select(pos_hi, res_pos, select(neg_hi, res_neg, res_mid));
        } else {
            const SimdVec<double> p = estrin(z, math_detail::kAsinPolyF64);
            const DoubleFloat<double> a = quick_two_sum(t, (t * z) * p);
            const SimdVec<double> two_hi = a.hi + a.hi;
            const SimdVec<double> two_lo = a.lo + a.lo;
            const SimdVec<double> res_mid = (math_detail::pi2_df<double>().hi - a.hi) +
                                            (math_detail::pi2_df<double>().lo - a.lo);
            const SimdVec<double> res_pos = two_hi + two_lo;
            const SimdVec<double> res_neg = (math_detail::pi_df<double>().hi - two_hi) +
                                            (math_detail::pi_df<double>().lo - two_lo);
            return select(pos_hi, res_pos, select(neg_hi, res_neg, res_mid));
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> atan(const SimdVec<T>& x) noexcept {
        constexpr T kHuge = std::is_same_v<T, float> ? 1e10f : 1e20;
        const SimdVec<T> ax = abs(x);
        if (!all_of(ax <= SimdVec<T>(kHuge))) [[unlikely]] {
            return math_detail::atan_cold(x);
        }
        return copysign_pos(math_detail::atan_pos_fast(ax), x);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> atan2(const SimdVec<T>& y, const SimdVec<T>& x) noexcept {
        const SimdVec<T> ax = abs(x);
        const SimdVec<T> ay = abs(y);
        const SimdMask<T> swap = ay > ax;
        const SimdVec<T> num = select(swap, ax, ay); // min(|x|, |y|), NaN if x is NaN
        const SimdVec<T> den = select(swap, ay, ax); // max(|x|, |y|), NaN if y is NaN
        using Tr = IeeeTraits<T>;
        const SimdMask<T> ok = (num >= SimdVec<T>(Tr::min_normal)) && (den < SimdVec<T>(Tr::max_val * T{0.4}));
        if (!all_of(ok)) [[unlikely]] {
            return math_detail::atan2_cold(y, x);
        }
        // ok guarantees |x| >= min_normal > 0, so (x < 0) equals is_neg_sign(x) (1 cmp vs 4 ops).
        const SimdMask<T> xneg = x < SimdVec<T>(T{0});
        // Single-fold [0, 1] atan2: t = num / den is already in [0, 1], eliminating m_mid,
        // num-den/num+den, inv_td/td_lo/t_lo, pi/4, 3pi/4, and quick_two_sum completely!
        const SimdVec<T> t = num / den;
        const SimdVec<T> s = t * t;
        SimdVec<T> p;
        if constexpr (std::is_same_v<T, float>) {
            p = math_detail::dual_horner(s, math_detail::kAtan01PolyF32);
        } else {
            p = estrin(s, math_detail::kAtan01PolyF64);
        }
        const SimdVec<T> at = fma_op(t * s, p, t);
        const SimdVec<T> sign_bit(T{-0.0});
        const SimdVec<T> neg_sign = math_detail::bit_xor(
            math_detail::bit_and(x, sign_bit),
            select(swap, sign_bit, SimdVec<T>(T{0})));
        const SimdVec<T> st = math_detail::bit_xor(at, neg_sign);
        constexpr T kPiHi = std::is_same_v<T, float> ? math_detail::kPiDfF32Hi : math_detail::kPiDfF64Hi;
        constexpr T kPi2Hi = std::is_same_v<T, float> ? math_detail::kPi2DfF32Hi : math_detail::kPi2DfF64Hi;
        constexpr T kPiLoRatio = std::is_same_v<T, float> ? math_detail::kPiLoRatioF32 : math_detail::kPiLoRatioF64;
        const SimdVec<T> base_hi = select(swap, SimdVec<T>(kPi2Hi), select(xneg, SimdVec<T>(kPiHi), SimdVec<T>(T{0})));
        // Exact bit-for-bit for base_hi in {0, pi/2, pi} (saves 2 blends + 1 broadcast!).
        const SimdVec<T> base_lo = base_hi * SimdVec<T>(kPiLoRatio);
        return copysign_pos((base_hi + st) + base_lo, y);
    }

} // namespace keisan::simd
