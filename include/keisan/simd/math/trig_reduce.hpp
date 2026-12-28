#pragma once

// keisan/simd/math/trig_reduce.hpp - Cody-Waite fast path + full-domain Payne-Hanek slow path
//
// Original C++20 implementation covering the FULL finite IEEE-754 domain up to FLT_MAX / DBL_MAX.
// Returns reduced angle r = r_hi + r_lo in [-pi/4, pi/4] and quadrant q in {0, 1, 2, 3}
// such that x ≡ q * (pi/2) + (r_hi + r_lo) (mod 2*pi).
//
// All hex-float constants and the 1536-bit 2/pi table generated and verified with 512/2048-bit MPFR.

#include "common.hpp"

namespace keisan::simd {

    template<typename T>
    struct TrigReduceResult {
        SimdVec<T> r_hi;
        SimdVec<T> r_lo;
        SimdVec<T> q; // exact integer value in {0, 1, 2, 3}
    };

    namespace math_detail {

        // 48 x uint32_t = 1536 fractional bits of 2/pi (exact via 2048-bit MPFR).
        inline constexpr std::uint32_t kTwoOverPiU32[48] = {
            0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u,
            0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u,
            0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu,
            0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u,
            0xE99C7026u, 0xB45F7E41u, 0x3991D639u, 0x835339F4u,
            0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu,
            0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu, 0x27CB09B7u,
            0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu,
            0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u,
            0x56033046u, 0xFC7B6BABu, 0xF0CFBC20u, 0x9AF4361Du,
            0xA9E39161u, 0x5EE61B08u, 0x6599855Fu, 0x14A06840u,
            0x8DFFD880u, 0x4D732731u, 0x06061556u, 0xCA73A8C9u
        };

        // 2/pi = 0.6366197723675813...
        inline constexpr float kInvPi2F32 = 0x1.45f306p-1f;
        inline constexpr double kInvPi2F64 = 0x1.45f306dc9c883p-1;

        // Exact pi/2 splits (512-bit MPFR verified)
        inline constexpr float kPi2CwF32Hi = 0x1.922p+0f;
        inline constexpr float kPi2CwF32Mid = -0x1.2aeep-18f;
        inline constexpr float kPi2CwF32Lo = -0x1.e973dcp-35f;

        inline constexpr float kPi2DfF32Hi = 0x1.921fb6p+0f;
        inline constexpr float kPi2DfF32Lo = -0x1.777a5cp-25f;
        inline constexpr float kPi2DfF32Tail = -0x1.ee59dap-50f;

        inline constexpr double kPi2CwF64Hi = 0x1.921fb54443p+0;
        inline constexpr double kPi2CwF64Mid = -0x1.73dcb3b39ap-43;
        inline constexpr double kPi2CwF64Lo = 0x1.45c06e0e69p-86;
        inline constexpr double kPi2CwF64Tail = -0x1.adfb63eeeb306p-128;

        inline constexpr double kPi2DfF64Hi = 0x1.921fb54442d18p+0;
        inline constexpr double kPi2DfF64Lo = 0x1.1a62633145c07p-54;

        // Cody-Waite cutoffs chosen so k * PI2_HI is exact on non-FMA targets too:
        //   float:  24 - 8 = 16 exact bits -> |k| <= 255  -> |x| <= 380.0f
        //   double: 53 - 12 = 41 exact bits -> |k| <= 4095 -> |x| <= 6400.0
        inline constexpr float kCwLimitF32 = 380.0f;
        inline constexpr double kCwLimitF64 = 6400.0;

        // Exact multi-word Payne-Hanek reduction for a single finite scalar float |x| > 0.
        // Computes (r_hi, r_lo) in [-pi/4, pi/4] and quadrant q in {0, 1, 2, 3}.
        // Handles EVERY finite IEEE-754 float up to FLT_MAX (including worst-case multiples of pi/2).
        inline void payne_hanek_scalar_f32(float x, float& r_hi, float& r_lo, float& q_out) noexcept {
            const std::uint32_t bits = std::bit_cast<std::uint32_t>(x);
            const bool neg = (bits & 0x80000000u) != 0u;
            const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
            const std::uint64_t mant = static_cast<std::uint64_t>((bits & 0x007FFFFFu) | 0x00800000u);

            // Exact value: |x| = mant * 2^(exp - 23).
            // We want fractional part of mant * 2^(exp - 23) * (2/pi) mod 4.
            // Bit weight of kTwoOverPiU32[j] LSB is 2^(-32*(j+1)).
            // Product word j contributes bits from 2^(exp - 23 - 32*(j+1)) to 2^(exp - 32*j).
            // We accumulate into a 5-word (160-bit) signed/unsigned buffer representing
            // integer bits [3:0] (mod 4) at top and 128 fractional bits below.
            const int e_lsb = exp - 23; // |x| = mant * 2^e_lsb
            // Shift amount relative to 2^0: bit b of kTwoOverPiU32 (b = -1, -2, ..., -1536)
            // multiplied by mant * 2^e_lsb produces bits starting at e_lsb + b.
            // We want product bits at positions [2 - 160, 1], i.e. 2^1 down to 2^-158.
            // Use 6 words (192 bits) anchored so word 0 holds bits [31..0] (we only need mod 4).
            // For simplicity & zero off-by-one bugs: represent bits in a 7-word (224-bit) array
            // covering bit positions from +31 (word 0 MSB) down to -192 (word 6 LSB).
            std::uint64_t acc[7] = {};
            for (int j = 0; j < 12; ++j) {
                const int w_lsb = -32 * (j + 1);       // bit weight of LSB of kTwoOverPiU32[j]
                const int prod_lsb = e_lsb + w_lsb;    // bit weight of LSB of (mant * word[j])
                if (prod_lsb > 1) continue;            // entirely >= 2^2 (multiple of 4, vanishes mod 4)
                if (prod_lsb + 56 < -192) break;       // entirely below our 192-bit window

                const std::uint64_t prod = mant * static_cast<std::uint64_t>(kTwoOverPiU32[j]);
                // Place prod into acc[] where bit index idx = pos + 192 (LSB of acc[6] is bit -192).
                const int base_idx = prod_lsb + 192;
                if (base_idx >= 0) {
                    const int wi = base_idx / 32;
                    const int sh = base_idx % 32;
                    const std::uint64_t lo_part = prod << sh;
                    if (wi < 7) acc[6 - wi] += lo_part & 0xFFFFFFFFULL;
                    if (wi + 1 < 7) acc[6 - (wi + 1)] += (lo_part >> 32) & 0xFFFFFFFFULL;
                    if (sh != 0 && wi + 2 < 7) acc[6 - (wi + 2)] += prod >> (64 - sh);
                } else {
                    const int rsh = -base_idx;
                    if (rsh < 64) {
                        const std::uint64_t shifted = prod >> rsh;
                        acc[6] += shifted & 0xFFFFFFFFULL;
                        acc[5] += (shifted >> 32) & 0xFFFFFFFFULL;
                    }
                }
            }
            // Carry propagate from LSB (acc[6]) to MSB (acc[0])
            std::uint64_t carry = 0;
            for (int i = 6; i >= 0; --i) {
                const std::uint64_t s = acc[i] + carry;
                acc[i] = s & 0xFFFFFFFFULL;
                carry = s >> 32;
            }
            // acc[0] bits [1..0] are the integer part mod 4 (quadrant).
            int q = static_cast<int>(acc[0] & 3u);
            // Fractional part is in acc[1..6] (192 bits, MSB = 2^-1).
            bool frac_neg = false;
            std::uint32_t fw[6];
            for (int i = 0; i < 6; ++i) fw[i] = static_cast<std::uint32_t>(acc[i + 1]);
            if ((fw[0] & 0x80000000u) != 0u) {
                // frac >= 0.5 -> round q up and take two's complement (frac - 1)
                q = (q + 1) & 3;
                frac_neg = true;
                std::uint64_t bor = 1;
                for (int i = 5; i >= 0; --i) {
                    const std::uint64_t v = static_cast<std::uint64_t>(~fw[i]) + bor;
                    fw[i] = static_cast<std::uint32_t>(v & 0xFFFFFFFFULL);
                    bor = v >> 32;
                }
            }

            // Convert 192-bit unsigned fraction fw[] to double (53-bit exact >= 48-bit float df!)
            // Find highest nonzero word to handle catastrophic cancellation near pi/2 multiples!
            int top = 0;
            while (top < 6 && fw[top] == 0u) ++top;
            double frac_d = 0.0;
            if (top < 6) {
                // Combine top 3 words (up to 96 bits -> way more than double's 53 bits)
                double scale = std::ldexp(1.0, -32 * (top + 1));
                for (int i = top; i < 6 && i < top + 3; ++i) {
                    frac_d += static_cast<double>(fw[i]) * scale;
                    scale *= 0x1.0p-32;
                }
            }
            if (frac_neg) frac_d = -frac_d;
            // Multiply by exact pi/2 in double to get full 53-bit reduced angle, then split to float df.
            constexpr double kPi2Full = 0x1.921fb54442d18p+0;
            constexpr double kPi2FullLo = 0x1.1a62633145c07p-54;
            const double rad = frac_d * kPi2Full + frac_d * kPi2FullLo;

            if (neg) {
                q = (4 - q) & 3;
                const float hi = static_cast<float>(-rad);
                const float lo = static_cast<float>(-rad - static_cast<double>(hi));
                r_hi = hi;
                r_lo = lo;
            } else {
                const float hi = static_cast<float>(rad);
                const float lo = static_cast<float>(rad - static_cast<double>(hi));
                r_hi = hi;
                r_lo = lo;
            }
            q_out = static_cast<float>(q);
        }

        // Exact multi-word Payne-Hanek reduction for a single finite scalar double.
        // Covers the FULL finite IEEE-754 double domain up to DBL_MAX (~1.79e308)
        // with 192 fractional bits (survives Kahan's 61-bit worst-case cancellation with >130 bits!).
        inline void payne_hanek_scalar_f64(double x, double& r_hi, double& r_lo, double& q_out) noexcept {
            const std::uint64_t bits = std::bit_cast<std::uint64_t>(x);
            const bool neg = (bits & 0x8000000000000000ULL) != 0ULL;
            const int exp = static_cast<int>((bits >> 52) & 0x7FFu) - 1023;
            const std::uint64_t mant = (bits & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL;
            const std::uint64_t m_lo = mant & 0xFFFFFFFFULL;
            const std::uint64_t m_hi = mant >> 32; // 21 bits

            const int e_lsb = exp - 52; // |x| = mant * 2^e_lsb
            // 7 x uint32_t accumulator: word 0 holds bits [31..0] (mod 4),
            // words 1..6 hold 192 fractional bits (bit -1 down to bit -192).
            // Use 8 words (word 7 = 32 extra guard bits down to -224) to eliminate boundary rounding error.
            std::uint64_t acc[8] = {};
            constexpr int kFracBits = 224;

            auto add_prod = [&](std::uint64_t prod, int prod_lsb) noexcept {
                if (prod == 0ULL || prod_lsb > 1 || prod_lsb + 64 < -kFracBits) return;
                const int base_idx = prod_lsb + kFracBits;
                if (base_idx >= 0) {
                    const int wi = base_idx / 32;
                    const int sh = base_idx % 32;
                    const std::uint64_t p0 = prod << sh;
                    if (wi < 8) acc[7 - wi] += p0 & 0xFFFFFFFFULL;
                    if (wi + 1 < 8) acc[7 - (wi + 1)] += (p0 >> 32) & 0xFFFFFFFFULL;
                    if (sh != 0 && wi + 2 < 8) acc[7 - (wi + 2)] += prod >> (64 - sh);
                } else {
                    const int rsh = -base_idx;
                    if (rsh < 64) {
                        const std::uint64_t shifted = prod >> rsh;
                        acc[7] += shifted & 0xFFFFFFFFULL;
                        acc[6] += (shifted >> 32) & 0xFFFFFFFFULL;
                    }
                }
            };

            // Determine range of 2/pi words that can overlap [-(kFracBits+64), 1]
            // Word j covers bits [e_lsb - 32*(j+1), e_lsb + 53 - 32*j].
            int j_start = (e_lsb - 2) / 32 - 1;
            if (j_start < 0) j_start = 0;
            int j_end = (e_lsb + 54 + kFracBits) / 32 + 1;
            if (j_end > 48) j_end = 48;

            for (int j = j_start; j < j_end; ++j) {
                const std::uint64_t w = static_cast<std::uint64_t>(kTwoOverPiU32[j]);
                const int w_lsb = e_lsb - 32 * (j + 1);
                add_prod(m_lo * w, w_lsb);
                add_prod(m_hi * w, w_lsb + 32);
            }

            // Carry propagate across 8 words
            std::uint64_t carry = 0;
            for (int i = 7; i >= 0; --i) {
                const std::uint64_t s = acc[i] + carry;
                acc[i] = s & 0xFFFFFFFFULL;
                carry = s >> 32;
            }

            int q = static_cast<int>(acc[0] & 3u);
            bool frac_neg = false;
            std::uint32_t fw[7];
            for (int i = 0; i < 7; ++i) fw[i] = static_cast<std::uint32_t>(acc[i + 1]);
            if ((fw[0] & 0x80000000u) != 0u) {
                q = (q + 1) & 3;
                frac_neg = true;
                std::uint64_t bor = 1;
                for (int i = 6; i >= 0; --i) {
                    const std::uint64_t v = static_cast<std::uint64_t>(~fw[i]) + bor;
                    fw[i] = static_cast<std::uint32_t>(v & 0xFFFFFFFFULL);
                    bor = v >> 32;
                }
            }

            // Extract normalized double-double (f_hi, f_lo) from 224-bit unsigned fraction fw[].
            // Handles arbitrary leading zeros (cancellation up to 120+ bits!).
            int top = 0;
            while (top < 7 && fw[top] == 0u) ++top;
            double f_hi = 0.0;
            double f_lo = 0.0;
            if (top < 7) {
                // Build a 128-bit window starting at the highest nonzero word fw[top]
                // using exact non-overlapping double additions.
                const double base_scale = std::ldexp(1.0, -32 * (top + 1));
                const double w0 = static_cast<double>(fw[top]) * base_scale;
                const double w1 = (top + 1 < 7) ? static_cast<double>(fw[top + 1]) * (base_scale * 0x1.0p-32) : 0.0;
                const double w2 = (top + 2 < 7) ? static_cast<double>(fw[top + 2]) * (base_scale * 0x1.0p-64) : 0.0;
                const double w3 = (top + 3 < 7) ? static_cast<double>(fw[top + 3]) * (base_scale * 0x1.0p-96) : 0.0;
                // Exact accumulation using scalar two_sum (w0 >= w1 >= w2 >= w3)
                double s1 = w0 + w1;
                double e1 = w1 - (s1 - w0);
                double s2 = s1 + w2;
                double e2 = w2 - (s2 - s1);
                double t = e1 + e2 + w3;
                f_hi = s2 + t;
                f_lo = t - (f_hi - s2);
            }
            if (frac_neg) {
                f_hi = -f_hi;
                f_lo = -f_lo;
            }

            // Multiply (f_hi, f_lo) by 3-part pi/2 (159 bits exact via MPFR) using exact EFT.
            // (f_hi + f_lo) * (PI2_HI + PI2_LO + PI2_TAIL)
            constexpr double p0 = 0x1.921fb54442d18p+0;
            constexpr double p1 = 0x1.1a62633145c07p-54;
            constexpr double p2 = -0x1.f1976b7ed8fbcp-110;
            auto scalar_two_prod = [](double a, double b, double& hi, double& lo) noexcept {
                hi = a * b;
#if KEISAN_MATH_HAS_FMA
                lo = std::fma(a, b, -hi);
#else
                constexpr double split = 0x1.0000002p+27;
                const double ca = split * a;
                const double ah = ca - (ca - a);
                const double al = a - ah;
                const double cb = split * b;
                const double bh = cb - (cb - b);
                const double bl = b - bh;
                lo = ((ah * bh - hi) + ah * bl + al * bh) + al * bl;
#endif
            };
            double pr_hi = 0.0, pr_lo = 0.0;
            scalar_two_prod(f_hi, p0, pr_hi, pr_lo);
            const double low = pr_lo + f_hi * p1 + f_lo * p0 + f_hi * p2 + f_lo * p1;
            const double rh = pr_hi + low;
            const double rl = low - (rh - pr_hi);

            if (neg) {
                q = (4 - q) & 3;
                r_hi = -rh;
                r_lo = -rl;
            } else {
                r_hi = rh;
                r_lo = rl;
            }
            q_out = static_cast<double>(q);
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> mod4_quadrant(const SimdVec<T>& k) noexcept {
            const SimdVec<T> k4 = floor(k * SimdVec<T>(T{0.25}));
            return k - k4 * SimdVec<T>(T{4});
        }

        template<typename T>
        KEISAN_NOINLINE inline TrigReduceResult<T> trig_reduce_pi_2_cold(const SimdVec<T>& x) noexcept {
            constexpr T kCwLimit = std::is_same_v<T, float> ? kCwLimitF32 : kCwLimitF64;
            const SimdMask<T> fin = is_finite(x);
            const SimdMask<T> slow = fin && (abs(x) > SimdVec<T>(kCwLimit));
            const SimdVec<T> x_fast = select(slow || !fin, SimdVec<T>(T{0}), x);

            SimdVec<T> r_hi, r_lo, q;
            if constexpr (std::is_same_v<T, float>) {
                const SimdVec<float> k = rint(x_fast * SimdVec<float>(kInvPi2F32));
                q = mod4_quadrant(k);
                const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(kPi2CwF32Hi), x_fast);
                const DoubleFloat<float> s2 = two_sum(t1, -k * SimdVec<float>(kPi2CwF32Mid));
                const DoubleFloat<float> res = df_add(s2, -k * SimdVec<float>(kPi2CwF32Lo));
                r_hi = select(is_zero(x_fast), x_fast, res.hi);
                r_lo = select(is_zero(x_fast), SimdVec<float>(0.0f), res.lo);
            } else {
                const SimdVec<double> k = rint(x_fast * SimdVec<double>(kInvPi2F64));
                q = mod4_quadrant(k);
                const SimdVec<double> t1 = fnma_op(k, SimdVec<double>(kPi2CwF64Hi), x_fast);
                const DoubleFloat<double> s2 = two_sum(t1, -k * SimdVec<double>(kPi2CwF64Mid));
                const DoubleFloat<double> s3 = df_add(s2, -k * SimdVec<double>(kPi2CwF64Lo));
                const DoubleFloat<double> res = df_add(s3, -k * SimdVec<double>(kPi2CwF64Tail));
                r_hi = select(is_zero(x_fast), x_fast, res.hi);
                r_lo = select(is_zero(x_fast), SimdVec<double>(0.0), res.lo);
            }

            if (any_of(slow)) {
                constexpr std::size_t W = SimdVec<T>::width;
                alignas(64) T xv[W], rh[W], rl[W], qv[W];
                x.storeu(xv);
                r_hi.storeu(rh);
                r_lo.storeu(rl);
                q.storeu(qv);
                for (std::size_t i = 0; i < W; ++i) {
                    if (slow[i]) {
                        if constexpr (std::is_same_v<T, float>) {
                            payne_hanek_scalar_f32(xv[i], rh[i], rl[i], qv[i]);
                        } else {
                            payne_hanek_scalar_f64(xv[i], rh[i], rl[i], qv[i]);
                        }
                    }
                }
                r_hi = SimdVec<T>::loadu(rh);
                r_lo = SimdVec<T>::loadu(rl);
                q = SimdVec<T>::loadu(qv);
            }
            return TrigReduceResult<T>{r_hi, r_lo, q};
        }

    } // namespace math_detail

    // Fast Cody-Waite range reduction with out-of-line KEISAN_NOINLINE Payne-Hanek slow path.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE TrigReduceResult<T> trig_reduce_pi_2(const SimdVec<T>& x) noexcept {
        constexpr T kCwLimit = std::is_same_v<T, float> ? math_detail::kCwLimitF32 : math_detail::kCwLimitF64;
        if (!all_of(abs(x) <= SimdVec<T>(kCwLimit))) [[unlikely]] {
            return math_detail::trig_reduce_pi_2_cold(x);
        }
        if constexpr (std::is_same_v<T, float>) {
            const SimdVec<float> k = rint(x * SimdVec<float>(math_detail::kInvPi2F32));
            const SimdVec<float> q = math_detail::mod4_quadrant(k);
#if KEISAN_MATH_HAS_FMA
            const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(math_detail::kPi2DfF32Hi), x);
            const DoubleFloat<float> p2 = two_prod(-k, SimdVec<float>(math_detail::kPi2DfF32Lo));
            const DoubleFloat<float> s2 = two_sum(t1, p2.hi);
            const SimdVec<float> lo = fnma_op(k, SimdVec<float>(math_detail::kPi2DfF32Tail), s2.lo + p2.lo);
            const DoubleFloat<float> res = two_sum(s2.hi, lo);
            return TrigReduceResult<float>{res.hi, res.lo, q};
#else
            const SimdVec<float> t1 = fnma_op(k, SimdVec<float>(math_detail::kPi2CwF32Hi), x);
            const DoubleFloat<float> s2 = two_sum(t1, -k * SimdVec<float>(math_detail::kPi2CwF32Mid));
            const DoubleFloat<float> res = df_add(s2, -k * SimdVec<float>(math_detail::kPi2CwF32Lo));
            return TrigReduceResult<float>{res.hi, res.lo, q};
#endif
        } else {
            const SimdVec<double> k = rint(x * SimdVec<double>(math_detail::kInvPi2F64));
            const SimdVec<double> q = math_detail::mod4_quadrant(k);
            const SimdVec<double> t1 = fnma_op(k, SimdVec<double>(math_detail::kPi2CwF64Hi), x);
            const SimdVec<double> t2 = fnma_op(k, SimdVec<double>(math_detail::kPi2CwF64Mid), t1);
            const DoubleFloat<double> res = two_sum(t2, fnma_op(k, SimdVec<double>(math_detail::kPi2CwF64Tail),
                                                                -k * SimdVec<double>(math_detail::kPi2CwF64Lo)));
            return TrigReduceResult<double>{res.hi, res.lo, q};
        }
    }

} // namespace keisan::simd
