#pragma once

// keisan/simd/math/special.hpp - Strict IEEE-754 SIMD special functions
//   erf, erfc, lgamma (thread-safe, no signgam), tgamma
//
// Original BSL-1.0-clean C++20 implementation.
// Built on keisan::simd::math::{common,exp_log}.hpp.
// All polynomial coefficients generated and verified at 512-bit MPFR precision.

#include "common.hpp"
#include "exp_log.hpp"

namespace keisan::simd {

namespace detail {

template<typename T>
struct SpecialConstants;

template<>
struct SpecialConstants<float> {
    // 2 / sqrt(pi) split (hi, lo)
    static constexpr float two_over_sqrt_pi_hi = 0x1.20dd76p+0f;
    static constexpr float two_over_sqrt_pi_lo = -0x1.f7ac92p-25f;

    // pi split (hi, lo)
    static constexpr float pi_hi = 0x1.921fb6p+1f;
    static constexpr float pi_lo = -0x1.777a5cp-24f;

    // ln(pi) split (hi, lo)
    static constexpr float ln_pi_hi = 0x1.250d04p+0f;
    static constexpr float ln_pi_lo = 0x1.1cf438p-25f;

    // 0.5 * ln(2*pi) split (hi, lo)
    static constexpr float half_ln2pi_hi = 0x1.d67f1cp-1f;
    static constexpr float half_ln2pi_lo = 0x1.0c97d6p-26f;

    // log2(e) split (hi, lo)
    static constexpr float log2e_hi = 0x1.715476p+0f;
    static constexpr float log2e_lo = 0x1.4ae0cp-26f;

    // ln(2) split (hi, lo)
    static constexpr float ln2_hi = 0x1.62e43p-1f;
    static constexpr float ln2_lo = -0x1.05c61p-29f;

    // 1 - EulerGamma split (hi, lo)
    static constexpr float one_minus_euler_hi = 0x1.b0ee6p-2f;
    static constexpr float one_minus_euler_lo = 0x1.c824f4p-28f;

    // tgamma(2.5) split (hi, lo)
    static constexpr float tgamma25_0_hi = 0x1.544fa6p+0f;
    static constexpr float tgamma25_0_lo = 0x1.a8f672p-25f;

    // -EulerGamma split (hi, lo)
    static constexpr float neg_euler_hi = -0x1.2788dp-1f;
    static constexpr float neg_euler_lo = 0x1.c824f4p-28f;
    // (pi^2/6 - 1) / 2 low part (exact matches lgamma2_q[0])
    static constexpr float lgamma2_q0_lo = 0x1.2983eap-28f;

    // (2^r - 1 - r*ln2) / r^2 on [-0.5, 0.5], deg=5
    // 512-bit MPFR Remez: abs_exact=6.473e-10, abs_rounded=1.321e-09
    static constexpr float exp2_q[6] = {
        0x1.ebfbep-3f,
        0x1.c6b08ep-5f,
        0x1.3b2a54p-7f,
        0x1.5d877cp-10f,
        0x1.44138cp-13f,
        0x1.00c0eap-16f,
    };

    // Exact df Taylor terms for (sin(pi * r) / r - pi) / r^2 on r in [0, 0.5]
    // (gives ~45-bit accuracy in DoubleFloat<float>, eliminating cancellation in lgamma reflection)
    static constexpr float sinpi_t_hi[6] = {
        -0x1.4abbcep+2f,
        0x1.466bc6p+1f,
        -0x1.32d2ccp-1f,
        0x1.507834p-4f,
        -0x1.e3075p-8f,
        0x1.e8f434p-12f,
    };
    static constexpr float sinpi_t_lo[6] = {
        -0x1.896f94p-24f,
        0x1.dd6ab8p-25f,
        -0x1.cc57bp-26f,
        0x1.0fdcfp-29f,
        0x1.0bbc7p-35f,
        0x1.a031acp-37f,
    };

    // (erf(sqrt(t))/sqrt(t) - 2/sqrt(pi)) / t on t = x^2 in [0, 0.5625], deg=4
    // 512-bit MPFR Remez: abs_exact=1.079e-08, abs_rounded=1.213e-08
    static constexpr float erf_q[5] = {
        -0x1.812746p-2f,
        0x1.ce2e1cp-4f,
        -0x1.b7f1fp-6f,
        0x1.51abb4p-8f,
        -0x1.70d1b8p-11f,
    };

    // exp(x^2) * erfc(x) on x in [0.75, 2.0], u = (x - 1.375) / 0.625, deg=9
    // 512-bit MPFR Remez: exact_err=1.930e-09, rounded_err=4.917e-08
    static constexpr float erfc_mid_p[10] = {
        0x1.5f88f6p-2f,
        -0x1.d7d8fcp-4f,
        0x1.1f8efap-5f,
        -0x1.4406f2p-7f,
        0x1.55bc2p-9f,
        -0x1.543c4cp-11f,
        0x1.407612p-13f,
        -0x1.2286b2p-15f,
        0x1.19185ap-17f,
        -0x1.cc2292p-20f,
    };

    // x * exp(x^2) * erfc(x) on v = 1/x in [1/10.5, 0.5] (x in [2.0, 10.5]), deg=8
    // 512-bit MPFR Remez: exact_err=3.724e-09, rounded_err=3.713e-08
    static constexpr float erfc_hi_p[9] = {
        0x1.20de24p-1f,
        -0x1.c48988p-13f,
        -0x1.1d072ep-2f,
        -0x1.2412ap-5f,
        0x1.3f837ap-1f,
        -0x1.50bd1p-1f,
        -0x1.f1c0eap-5f,
        0x1.25d138p-1f,
        -0x1.4409eep-2f,
    };

    // Division-free erfcx(x) on [0.75, 4.0], u = (x - 2.375) / 1.625 (deg 12, 1 ULP for erf_f32!)
    static constexpr float erf_df_f32_p[13] = {
        0x1.c3987ep-3f,
        -0x1.0d7de2p-3f,
        0x1.30d956p-4f,
        -0x1.48fc5ap-5f,
        0x1.546148p-6f,
        -0x1.527f84p-7f,
        0x1.45bbfp-8f,
        -0x1.36bac2p-9f,
        0x1.181f8cp-10f,
        -0x1.8bffdap-12f,
        0x1.5b121ap-13f,
        -0x1.2cda44p-13f,
        0x1.e0b9e6p-15f,
    };
    static constexpr float erf_df_f32_scale = 1.0f / 1.625f;
    static constexpr float erf_df_f32_bias = -2.375f / 1.625f;

    // Stieltjes-like all-positive rational erfcx(x) ≈ P(x) / Q(x) on [0.75, 10.5] ([4/5], exact=3.65e-10)
    static constexpr float erfcx_r_p[5] = {
        0x1.62d40ep+3f,
        0x1.e0be62p+3f,
        0x1.33ca7cp+3f,
        0x1.a921e4p+1f,
        0x1.20dd96p-1f,
    };
    static constexpr float erfcx_r_q[6] = {
        0x1.62d03p+3f,
        0x1.b89d54p+4f,
        0x1.d970a8p+4f,
        0x1.18bf3cp+4f,
        0x1.78c4d8p+2f,
        0x1p+0f,
    };

    // Single-interval (x + 3) * exp(x^2) * erfc(x) on [0.75, 10.5],
    // t = 1/(x + 3), u = 8*t - 1.375 (exact power-of-two mapping; covers x in [0.37, 18.3])
    static constexpr float erfcx_f32_p[12] = {
        0x1.1a29b6p+0f,
        0x1.61be6ep-1f,
        0x1.652516p-2f,
        0x1.1960dcp-3f,
        0x1.40a0b4p-5f,
        0x1.9cb282p-8f,
        -0x1.61801p-12f,
        -0x1.ba408ap-12f,
        -0x1.7c0b82p-15f,
        0x1.7ebf4p-16f,
        0x1.16ec9cp-18f,
        -0x1.427324p-20f,
    };
    static constexpr float erfcx_f32_c0_lo = 0x1.54b57cp-27f;
    static constexpr float erfcx_f32_c1_lo = 0x1.9808bp-26f;
    static constexpr float erfcx_f32_c2_lo = -0x1.092c12p-28f;
    static constexpr float erfcx_fast_max = 8.9f;
    static constexpr float stirling_fast_cutoff = 4.0f;
    static constexpr float tgamma_fast_min = 1e-6f;
    static constexpr float tgamma_fast_max = 34.0f;
    static constexpr float lgamma_fast_min = 0.05f;
    static constexpr float stirling4_p[4] = {
        0x1.555556p-4f,
        -0x1.6c16c2p-9f,
        0x1.a01a02p-11f,
        -0x1.381382p-11f,
    };

    // Exact 1/(2k+1) series tails for fast log_fast_df<float> on u in [-(sqrt2-1)/(sqrt2+1), ...]
    static constexpr float log_f_c1_hi = 0x1.555556p-2f;  // 1/3
    static constexpr float log_f_c1_lo = -0x1.555556p-27f;
    static constexpr float log_f_tail[4] = {
        0x1.99999ap-3f, // 1/5
        0x1.24924ap-3f, // 1/7
        0x1.c71c72p-4f, // 1/9
        0x1.745d18p-4f, // 1/11
    };

    // lgamma(1 + t) / t on t in [-0.25, 0.25], deg=9
    // 512-bit MPFR Remez: exact_err=3.392e-10, rounded_err=2.007e-08
    static constexpr float lgamma1_p[10] = {
        -0x1.2788dp-1f,
        0x1.a51a66p-1f,
        -0x1.9a4d4cp-2f,
        0x1.151326p-2f,
        -0x1.a8c41ap-3f,
        0x1.5b448ep-3f,
        -0x1.2539d6p-3f,
        0x1.ffc22cp-4f,
        -0x1.03d15p-3f,
        0x1.cd9a12p-4f,
    };

    // (lgamma(2 + t) / t - (1 - EulerGamma)) / t on t in [-0.75, 0.5], deg=9
    // 512-bit MPFR Remez: abs_exact=9.665e-10, abs_rounded=6.819e-09
    static constexpr float lgamma2_q[10] = {
        0x1.4a34ccp-2f,
        -0x1.13e004p-4f,
        0x1.513284p-6f,
        -0x1.e3fc4p-8f,
        0x1.7aa972p-9f,
        -0x1.3a737ep-10f,
        0x1.0f8dap-11f,
        -0x1.8b3a4ep-13f,
        0x1.7f492ap-14f,
        -0x1.c75784p-14f,
    };

    // Stirling correction: x * (lgamma(x) - ((x-0.5)ln(x) - x + 0.5 ln(2pi)))
    // on u = 1/x^2 in [0, 1/64] (x >= 8.0f), deg=3
    // 512-bit MPFR Remez: exact_err=4.319e-12, rounded_err=2.981e-08
    static constexpr float stirling_p[4] = {
        0x1.555556p-4f,
        -0x1.6c16bcp-9f,
        0x1.9ff9cp-11f,
        -0x1.2af27cp-11f,
    };

    // tgamma(2.5 + t) on t in [-0.5, 0.5] (x in [2.0, 3.0]), deg=9
    // 512-bit MPFR Remez: abs_exact=1.285e-10, abs_rounded=5.337e-08
    static constexpr float tgamma25_p[10] = {
        0x1.544fa6p+0f,
        0x1.de9586p-1f,
        0x1.4f224cp-1f,
        0x1.03f6d4p-2f,
        0x1.c13992p-4f,
        0x1.d0a828p-6f,
        0x1.543e86p-7f,
        0x1.a6292ep-10f,
        0x1.a0b3bp-11f,
        -0x1.bdc7b8p-18f,
    };

    static constexpr float erf_sat = 4.0f;
    static constexpr float erfc_zero_x = 10.15f;
    static constexpr float exp2_ovf = 128.0f;
    static constexpr float exp2_unf = -155.0f;
    static constexpr float stirling_cutoff = 8.0f;
    static constexpr int lgamma_max_steps = 6;
    static constexpr float tgamma_max_x = 0x1.18521ep+5f; // 35.0400963f
    static constexpr float tgamma_neg_df_cutoff = -8.0f;
    static constexpr float tgamma_neg_zero_x = -43.0f;
    static constexpr float lgamma_max_x = 0x1.895f1ap+121f; // 4.08500311e+36f
    static constexpr float lgamma_big_x = 1e9f;
    static constexpr float tgamma_tiny_x = 1e-9f;
};

template<>
struct SpecialConstants<double> {
    // 2 / sqrt(pi) split (hi, lo)
    static constexpr double two_over_sqrt_pi_hi = 0x1.20dd750429b6dp+0;
    static constexpr double two_over_sqrt_pi_lo = 0x1.1ae3a914fed8p-56;

    // pi split (hi, lo)
    static constexpr double pi_hi = 0x1.921fb54442d18p+1;
    static constexpr double pi_lo = 0x1.1a62633145c07p-53;

    // ln(pi) split (hi, lo)
    static constexpr double ln_pi_hi = 0x1.250d048e7a1bdp+0;
    static constexpr double ln_pi_lo = 0x1.7abf2ad8d5088p-57;

    // 0.5 * ln(2*pi) split (hi, lo)
    static constexpr double half_ln2pi_hi = 0x1.d67f1c864beb5p-1;
    static constexpr double half_ln2pi_lo = -0x1.65b5a1b7ff5dfp-55;

    // log2(e) split (hi, lo)
    static constexpr double log2e_hi = 0x1.71547652b82fep+0;
    static constexpr double log2e_lo = 0x1.777d0ffda0d24p-56;

    // ln(2) split (hi, lo)
    static constexpr double ln2_hi = 0x1.62e42fefa39efp-1;
    static constexpr double ln2_lo = 0x1.abc9e3b39803fp-56;

    // 1 - EulerGamma split (hi, lo)
    static constexpr double one_minus_euler_hi = 0x1.b0ee6072093cep-2;
    static constexpr double one_minus_euler_lo = 0x1.6cb90701fbfabp-58;

    // tgamma(2.5) split (hi, lo)
    static constexpr double tgamma25_0_hi = 0x1.544fa6d47b39p+0;
    static constexpr double tgamma25_0_lo = -0x1.2569de13afcdbp-59;

    // -EulerGamma split (hi, lo)
    static constexpr double neg_euler_hi = -0x1.2788cfc6fb619p-1;
    static constexpr double neg_euler_lo = 0x1.6cb90701fbfabp-58;
    // (pi^2/6 - 1) / 2 low part (exact matches lgamma2_q[0])
    static constexpr double lgamma2_q0_lo = 0x1.1873d8912200cp-56;

    // (2^r - 1 - r*ln2) / r^2 on [-0.5, 0.5], deg=11
    // 512-bit MPFR Remez: abs_exact=8.096e-21, abs_rounded=1.129e-17
    static constexpr double exp2_q[12] = {
        0x1.ebfbdff82c58fp-3,
        0x1.c6b08d704a0cp-5,
        0x1.3b2ab6fba4e79p-7,
        0x1.5d87fe78a6733p-10,
        0x1.430912f86b7dap-13,
        0x1.ffcbfc588942ep-17,
        0x1.62c02242b88dfp-20,
        0x1.b5253d446858dp-24,
        0x1.e4cf10de647a3p-28,
        0x1.e8ca841b74138p-32,
        0x1.c4a293b92465bp-36,
        0x1.822745baf5877p-40,
    };

    // Exact df Taylor terms for (sin(pi * r) / r - pi) / r^2 on r in [0, 0.5]:
    // (-1)^(k+1) * pi^(2k+3) / (2k+3)! for k = 0..15 (full 106-bit accuracy in DoubleFloat<double>).
    static constexpr double sinpi_t_hi[16] = {
        -0x1.4abbce625be53p+2, 0x1.466bc6775aae2p+1,
        -0x1.32d2cce62bd86p-1, 0x1.50783487ee782p-4,
        -0x1.e3074fde8871fp-8, 0x1.e8f434d018d63p-12,
        -0x1.6fadb9f155744p-16, 0x1.aaec32af93359p-21,
        -0x1.8a404211f9547p-26, 0x1.2877020d52cf0p-31,
        -0x1.7215f879e1ac9p-37, 0x1.859c594ba4573p-43,
        -0x1.5e91aac4928dbp-49, 0x1.10b5242e256ccp-55,
        -0x1.7271f9271ad31p-62, 0x1.bb2b5ea2cae7fp-69,
    };
    static constexpr double sinpi_t_lo[16] = {
        0x1.05511c68476a8p-52, -0x1.6dc0cbddb0fc3p-54,
        0x1.066847a026e69p-55, -0x1.1be14e6e8854ap-58,
        -0x1.88ef203b0a336p-62, 0x1.94682b2571263p-67,
        0x1.bab97c50b4cd0p-70, 0x1.4fe55050e576ap-76,
        -0x1.6d424c0620248p-84, -0x1.c9db31d99b9a3p-85,
        0x1.a2cc59fc2e3e8p-91, 0x1.46446588874ecp-98,
        0x1.36e8311afce96p-103, -0x1.163d6ee411febp-112,
        -0x1.548bf9784d77bp-119, 0x1.d9c3a11fbc5ecp-123,
    };

    // Exact df Bernoulli Stirling coefficients B_{2m} / (2m * (2m-1)) for m = 1..12
    // (reaches < 2^-106 for w >= 32, eliminating double lgamma reflection cancellation).
    static constexpr double stirling_b_hi[12] = {
        0x1.5555555555555p-4, -0x1.6c16c16c16c17p-9,
        0x1.a01a01a01a01ap-11, -0x1.3813813813814p-11,
        0x1.b951e2b18ff23p-11, -0x1.f6ab0d9993c7dp-10,
        0x1.a41a41a41a41ap-8, -0x1.e4286cb0f5398p-6,
        0x1.6fe96381e0680p-3, -0x1.6476701181f3ap+0,
        0x1.ace44322ce006p+3, -0x1.39b2525cccc1bp+7,
    };
    static constexpr double stirling_b_lo[12] = {
        0x1.5555555555555p-58, 0x1.f49f49f49f49fp-64,
        0x1.a01a01a01a01ap-71, 0x1.fb1fb1fb1fb20p-65,
        0x1.5c3a9ce01b952p-65, 0x1.f82553c999b0ep-64,
        0x1.0690690690690p-62, 0x1.1efcdab896745p-61,
        -0x1.79e2405a71f88p-61, 0x1.24246319da678p-56,
        -0x1.62c2b1bbcdd32p-51, 0x1.52604768a30fcp-47,
    };

    // (sin(pi * r) / r - pi) / r^2 on t = r^2 in [0, 0.25], deg=8
    // 512-bit MPFR Remez: abs_exact=1.532e-20, abs_rounded=2.267e-16
    static constexpr double sinpi_q[9] = {
        -0x1.4abbce625be53p+2,
        0x1.466bc6775aae2p+1,
        -0x1.32d2cce62bd7cp-1,
        0x1.50783487edb3fp-4,
        -0x1.e3074fdd8c12dp-8,
        0x1.e8f43419a6695p-12,
        -0x1.6fad6c6ee0dbap-16,
        0x1.aac5c87bf6f4fp-21,
        -0x1.7ff64d12d8b51p-26,
    };
    static constexpr double sinpi_q0_lo = 0x1.05511c68476a8p-52;

    // (erf(sqrt(t))/sqrt(t) - 2/sqrt(pi)) / t on t = x^2 in [0, 0.5625], deg=10
    // 512-bit MPFR Remez: abs_exact=6.314e-20, abs_rounded=1.348e-17
    static constexpr double erf_q[11] = {
        -0x1.812746b0379e7p-2,
        0x1.ce2f21a042bep-4,
        -0x1.b82ce3128892p-6,
        0x1.565bcd0e5b141p-8,
        -0x1.c02db3f971b56p-11,
        0x1.f9a325335be7bp-14,
        -0x1.f4d2124deae2bp-17,
        0x1.b9df0b37695e9p-20,
        -0x1.5eee3884e5633p-23,
        0x1.f16f6a7ed9d67p-27,
        -0x1.0afa33e66d137p-30,
    };

    // exp(x^2) * erfc(x) on x in [0.75, 2.0], u = (x - 1.375) / 0.625, deg=19
    // 512-bit MPFR Remez: exact_err=4.926e-20, rounded_err=3.564e-17
    static constexpr double erfc_mid_p[20] = {
        0x1.5f88f52f3c76bp-2,
        -0x1.d7d8fc84e1745p-4,
        0x1.1f8f0c2f3973p-5,
        -0x1.4406e77df20aap-7,
        0x1.55b328331b74ep-9,
        -0x1.543aeb74975e9p-11,
        0x1.4207109f98ea1p-13,
        -0x1.2346d8b375b96p-15,
        0x1.f9b44f738ac32p-18,
        -0x1.a6ccd6206bc94p-20,
        0x1.5574929fac0b2p-22,
        -0x1.0b0b8d810574p-24,
        0x1.955f91cdae07ap-27,
        -0x1.2b2a90be93c71p-29,
        0x1.ae2f13d23807p-32,
        -0x1.2d8a55791f2ep-34,
        0x1.998f76bf4ee12p-37,
        -0x1.12ef550c54a5fp-39,
        0x1.9b28e929358fp-42,
        -0x1.02f6cdc0c23b2p-44,
    };

    // x * exp(x^2) * erfc(x) on x in [2.0, 4.0], v=1/x in [0.25, 0.5], u = 8*v - 3 (EXACT)
    // 512-bit MPFR Remez: exact_err=1.199e-17, rounded_err=7.508e-17
    static constexpr double erfc_hi1_p[15] = {
        0x1.0fcced7e1e7c8p-1,
        -0x1.367279608af1ap-6,
        -0x1.78feec1253fe6p-10,
        0x1.6b0b80c9a485cp-12,
        -0x1.dc4a7013d058dp-16,
        -0x1.35b948a8fbdd9p-20,
        0x1.91e7806d9c7c3p-21,
        -0x1.05d20e54e65c2p-23,
        0x1.16c393ecd5e58p-27,
        0x1.5c9ebedd6cba1p-30,
        -0x1.1c29632b43de3p-31,
        0x1.927b5731af987p-34,
        -0x1.14d39c3ce2916p-37,
        -0x1.489287dd37beep-40,
        0x1.225e3d6fc926p-41,
    };

    // x * exp(x^2) * erfc(x) on x in [4.0, 27.5], v = 1/x in [1/27.5, 0.25], deg=16
    // 512-bit MPFR Remez: exact_err=2.711e-19, rounded_err=6.189e-17
    static constexpr double erfc_hi2_p[17] = {
        0x1.20dd750429c77p-1,
        -0x1.d107720d0eb9p-38,
        -0x1.20dd74f8ca7dbp-2,
        -0x1.54bf581453b12p-25,
        0x1.b14c9adf8213ep-2,
        -0x1.83b7996a18db6p-15,
        -0x1.0e8e7da21602ep+0,
        -0x1.0ab3a2af8dabfp-6,
        0x1.f44b53ef205cep+1,
        -0x1.03b56da4b5657p+1,
        -0x1.21ab14a7c8e39p+0,
        -0x1.6df41d354f9fbp+6,
        0x1.f097212f66b5bp+8,
        -0x1.3f4d9458cd54p+10,
        0x1.de4003d7c9278p+10,
        -0x1.9771896f59df3p+10,
        0x1.35b08bb79bd0cp+9,
    };

    // Plain (x + 3) * erfcx(x) on [0.75, 6.0], t = 1/(x + 3), u = 8*t - 1.5 (deg 18, no df!)
    static constexpr double erf_tail_f64_p[19] = {
        0x1.31bcfbbe161c9p+0,
        0x1.91d847ba035e9p-1,
        0x1.9dc8f9a89138ep-2,
        0x1.436ff54fd2328p-3,
        0x1.5ffb09aa99bfcp-5,
        0x1.82cdebc78236p-8,
        -0x1.7a892eaf6c71ep-11,
        -0x1.dc7e96626fb11p-12,
        -0x1.22922165fc7f6p-16,
        0x1.dce4a67d30c72p-16,
        0x1.814a6265d8d23p-19,
        -0x1.16f5eba236ab6p-19,
        -0x1.d20942d3fe17ap-23,
        0x1.83f533f58e229p-23,
        0x1.226a6e5f079d1p-27,
        -0x1.186288b32f631p-26,
        0x1.9115a7672ca2ap-31,
        0x1.2914e3a526552p-30,
        -0x1.3e1a127fb4018p-33,
    };

    // Single-interval (x + 3) * exp(x^2) * erfc(x) on [0.75, 27.5],
    // t = 1/(x + 3), u = 8*t - 1.25 (exact power-of-two mapping; covers x in [0.556, 29.0])
    static constexpr double erfcx_f64_p[21] = {
        0x1.0561fb5819762p+0,
        0x1.383ede1ebaeabp-1,
        0x1.34044fd29ad12p-2,
        0x1.e6ab752d07269p-4,
        0x1.1ff7a4f05c8a5p-5,
        0x1.a48aad5ed1fa9p-8,
        0x1.28c7079f3c1ffp-17,
        -0x1.7d4fbae31e5fep-12,
        -0x1.1f3728790aba9p-14,
        0x1.00fcebbff4a3ep-16,
        0x1.d35d12de4a3dbp-18,
        -0x1.6d4fe62fed4e6p-21,
        -0x1.58579a62a8cbap-21,
        0x1.934ea602a6e7p-25,
        0x1.09e9d53823555p-24,
        -0x1.a80f4e8c2cca5p-28,
        -0x1.a8b37ad626347p-28,
        0x1.ff5d4482881bfp-31,
        0x1.3b3b9f3e22cabp-31,
        -0x1.83e9b5be7d943p-34,
        -0x1.3e226a31d93f6p-35,
    };
    static constexpr double erfcx_f64_c0_lo = 0x1.b11d8f56b9af4p-54;
    static constexpr double erfcx_f64_c1_lo = 0x1.4a3a85d1b3982p-56;
    static constexpr double erfcx_f64_c2_lo = -0x1.49d998a0a2153p-59;
    static constexpr double erfcx_fast_max = 26.1;
    static constexpr double stirling_fast_cutoff = 6.0;
    static constexpr double tgamma_fast_min = 1e-12;
    static constexpr double tgamma_fast_max = 170.0;
    static constexpr double lgamma_fast_min = 0.05;
    static constexpr double stirling6_p[8] = {
        0x1.552d09b42450ap-4,
        -0x1.411aebd8efff3p-15,
        0x1.3ee194cbd0a08p-23,
        -0x1.966b496ce8c79p-30,
        0x1.da70c4f0b4abcp-36,
        -0x1.aef545a74e49dp-41,
        0x1.1627dcf962d59p-45,
        -0x1.d8b27db202e05p-50,
    };

    // lgamma(1 + t) / t on t in [-0.25, 0.25], deg=20
    // 512-bit MPFR Remez: exact_err=2.358e-20, rounded_err=2.132e-17
    static constexpr double lgamma1_p[21] = {
        -0x1.2788cfc6fb619p-1,
        0x1.a51a6625307d3p-1,
        -0x1.9a4d55beab2d7p-2,
        0x1.151322ac7d86p-2,
        -0x1.a8b9c17aa6116p-3,
        0x1.5b40cb10082c4p-3,
        -0x1.2703a1dceb318p-3,
        0x1.010b36b2006b3p-3,
        -0x1.c806706e30335p-4,
        0x1.9a01e1d86e30ep-4,
        -0x1.748c325ea0e59p-4,
        0x1.556b2d642b73ap-4,
        -0x1.3b1dc9a3d6796p-4,
        0x1.248bd00f4b6e6p-4,
        -0x1.110b827df5691p-4,
        0x1.00e27b5255bbap-4,
        -0x1.e343f15bf045ep-5,
        0x1.b15856781ad5cp-5,
        -0x1.9ca14bb7aa72p-5,
        0x1.15f06c8a73ef1p-4,
        -0x1.055c268c7b194p-4,
    };

    // (lgamma(2 + t) / t - (1 - EulerGamma)) / t on t in [-0.75, 0.5], deg=21
    // 512-bit MPFR Remez: abs_exact=3.115e-19, abs_rounded=1.792e-17
    static constexpr double lgamma2_q[22] = {
        0x1.4a34cc4a60fa6p-2,
        -0x1.13e001a557606p-4,
        0x1.51322ac7d8482p-6,
        -0x1.e404fc2190094p-8,
        0x1.7add6eadb675dp-9,
        -0x1.38ac5c2b52881p-10,
        0x1.0b36af870778p-11,
        -0x1.d3fd4d0b01a39p-13,
        0x1.a127afd31c14dp-14,
        -0x1.78de3830e24dep-15,
        0x1.580e2b9cc0f09p-16,
        -0x1.3cc18e03240bep-17,
        0x1.2587325790db4p-18,
        -0x1.114c114b8c7adp-19,
        0x1.021659bfab2a3p-20,
        -0x1.eb2466f71172ap-22,
        0x1.93bdc96d28df4p-23,
        -0x1.93070784a4d71p-24,
        0x1.9f926f7e220d1p-24,
        -0x1.646ac1b3db311p-28,
        -0x1.fc79cc938b218p-26,
        -0x1.4981ce31e2a3bp-25,
    };

    // Stirling correction: x * (lgamma(x) - ((x-0.5)ln(x) - x + 0.5 ln(2pi)))
    // on u = 1/x^2 in [0, 1/144] (x >= 12.0), deg=7
    // 512-bit MPFR Remez: exact_err=2.828e-22, rounded_err=5.553e-17
    static constexpr double stirling_p[8] = {
        0x1.5555555555555p-4,
        -0x1.6c16c16c16c16p-9,
        0x1.a01a01a01702bp-11,
        -0x1.3813812a7e05ap-11,
        0x1.b951c462bc4ffp-11,
        -0x1.f6989ef8bacd1p-10,
        0x1.a0f8e171f77dp-8,
        -0x1.9bcf60869f904p-6,
    };

    // tgamma(2.5 + t) on t in [-0.5, 0.5] (x in [2.0, 3.0]), deg=18
    // 512-bit MPFR Remez: exact_err=7.554e-20, rounded_err=1.174e-17
    static constexpr double tgamma25_p[19] = {
        0x1.544fa6d47b39p+0,
        0x1.de9585f1a7093p-1,
        0x1.4f224d4b7e01cp-1,
        0x1.03f6d2fa4f507p-2,
        0x1.c138b89492b33p-4,
        0x1.d0a9bc493119cp-6,
        0x1.5489cc6bc2eaap-7,
        0x1.a55ed216b555p-10,
        0x1.8b8fcd88b7e5p-11,
        0x1.0886cc2756eb2p-18,
        0x1.013c9d0cf4449p-14,
        -0x1.ad8a7e0e78fa3p-17,
        0x1.e6c62e3c166e3p-18,
        -0x1.57e8193896753p-19,
        0x1.22fae157d3d98p-20,
        -0x1.c0b1e70895b34p-22,
        0x1.654fe0b6310c7p-23,
        -0x1.64942ebc86aa9p-24,
        0x1.2e3fa65dae3fbp-25,
    };

    static constexpr double erf_sat = 6.0;
    static constexpr double erfc_zero_x = 27.3;
    static constexpr double exp2_ovf = 1024.0;
    static constexpr double exp2_unf = -1085.0;
    static constexpr double stirling_cutoff = 12.0;
    static constexpr int lgamma_max_steps = 10;
    static constexpr double tgamma_max_x = 0x1.573fae561f647p+7; // 171.62437695630271
    static constexpr double tgamma_neg_df_cutoff = -12.0;
    static constexpr double tgamma_neg_zero_x = -185.0;
    static constexpr double lgamma_max_x = 0x1.754d9278b51a7p+1014; // 2.5599833278516383e+305
    static constexpr double lgamma_big_x = 1e18;
    static constexpr double tgamma_tiny_x = 1e-18;
};

// Doubled-precision Horner evaluation for a polynomial with scalar coefficients.
template<typename T, std::size_t N>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_horner(
    const DoubleFloat<T>& x,
    const T (&c)[N]
) noexcept {
    using V = SimdVec<T>;
    DoubleFloat<T> acc{V(c[N - 1]), V(T{0})};
    for (std::size_t i = N - 1; i > 0; --i) {
        acc = df_add(df_mul(acc, x), V(c[i - 1]));
    }
    return acc;
}

// Computes exp(x.hi + x.lo) * factor without premature subnormal rounding or
// intermediate overflow by multiplying factor BEFORE subnormal-safe ldexp_split.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp_df_mul_df(
    const DoubleFloat<T>& x,
    const DoubleFloat<T>& factor
) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V zero(T{0});
    const V inf(std::numeric_limits<T>::infinity());

    const DoubleFloat<T> t = df_mul(x, DoubleFloat<T>{V(C::log2e_hi), V(C::log2e_lo)});
    const auto ovf = t.hi > V(C::exp2_ovf);
    const auto unf = t.hi < V(C::exp2_unf);

    const DoubleFloat<T> t_safe = df_select(ovf || unf, DoubleFloat<T>{zero, zero}, t);
    const V k = rint(t_safe.hi);
    // t_safe.hi - k is exact; combine with t_safe.lo.
    const DoubleFloat<T> r = quick_two_sum(t_safe.hi - k, t_safe.lo);

    const DoubleFloat<T> ln2{V(C::ln2_hi), V(C::ln2_lo)};
    const DoubleFloat<T> r_ln2 = df_mul(ln2, r);
    const V q = estrin(r.hi, C::exp2_q);
    // 2^(r.hi + r.lo) = 1 + r*ln2 + r^2*q evaluated in doubled precision!
    const DoubleFloat<T> m_df = df_add(df_add(r_ln2, V(T{1})), (r.hi * r.hi) * q);
    const V scaled = ldexp_split(df_to_vec(df_mul(m_df, factor)), k);

    V res = select(unf, zero, scaled);
    res = select(ovf, inf, res);
    return res;
}

template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp_df_mul(
    const DoubleFloat<T>& x,
    const SimdVec<T>& factor
) noexcept {
    return exp_df_mul_df(x, DoubleFloat<T>{factor, SimdVec<T>(T{0})});
}

// Accurate sin(|pi * x|) in doubled precision for finite x using exact
// fractional reduction. r in [0, 0.5] has 0 ULP range-reduction loss.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> sinpi_abs_df(const SimdVec<T>& ax) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V one(T{1});
    const V zero(T{0});
    const V f = ax - trunc(ax);
    const V r = min(f, one - f);
    const DoubleFloat<T> r_df{r, zero};
    const DoubleFloat<T> t_df = df_sqr(r_df);
    const DoubleFloat<T> pi_df{V(C::pi_hi), V(C::pi_lo)};
    DoubleFloat<T> q_df{zero, zero};
    if constexpr (std::is_same_v<T, float>) {
        q_df = DoubleFloat<float>{V(C::sinpi_t_hi[5]), V(C::sinpi_t_lo[5])};
        for (std::size_t i = 5; i > 0; --i) {
            const DoubleFloat<float> ci{V(C::sinpi_t_hi[i - 1]), V(C::sinpi_t_lo[i - 1])};
            q_df = df_add(df_mul(q_df, t_df), ci);
        }
    } else {
        q_df = DoubleFloat<double>{V(C::sinpi_t_hi[15]), V(C::sinpi_t_lo[15])};
        for (std::size_t i = 15; i > 0; --i) {
            const DoubleFloat<double> ci{V(C::sinpi_t_hi[i - 1]), V(C::sinpi_t_lo[i - 1])};
            q_df = df_add(df_mul(q_df, t_df), ci);
        }
    }
    return df_mul(df_add(pi_df, df_mul(t_df, q_df)), r_df);
}

template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sinpi_abs_finite(const SimdVec<T>& ax) noexcept {
    return df_to_vec(sinpi_abs_df(ax));
}

// Exact sign of Gamma(x) for negative non-integer finite x:
//   Gamma(x) < 0  <=>  trunc(x) is EVEN (equivalently floor(x) is ODD).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> tgamma_neg_is_negative(const SimdVec<T>& x) noexcept {
    return !is_odd_int(trunc(x));
}

// Fast single-interval (x + 3) * exp(x^2) * erfc(x) / (x + 3) with compensated bottom-2
// Horner steps. One division, one estrin evaluation, zero mid/hi branching.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> erfcx_fast_df(const SimdVec<T>& ax) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V one(T{1});
    const V two(T{2});
    const V three(T{3});
    const V eight(T{8});
    const DoubleFloat<T> xp3 = two_sum(ax, three);
    const V t = one / xp3.hi;
    const V t_lo = (fnma_op(t, xp3.hi, one) - t * xp3.lo) * t;

    if constexpr (std::is_same_v<T, float>) {
        const V bias(-1.375f);
        const DoubleFloat<float> u_df = two_sum(eight * t, bias);
        const V u = u_df.hi;
        const V u_err = u_df.lo + eight * t_lo;
        // Estrin over erfcx_f32_p[1..11] (11 coeffs) + exact bottom-1 Horner step.
        const V u2 = u * u;
        const V u4 = u2 * u2;
        const V q0 = fma_op(u, V(C::erfcx_f32_p[2]), V(C::erfcx_f32_p[1]));
        const V q1 = fma_op(u, V(C::erfcx_f32_p[4]), V(C::erfcx_f32_p[3]));
        const V q2 = fma_op(u, V(C::erfcx_f32_p[6]), V(C::erfcx_f32_p[5]));
        const V q3 = fma_op(u, V(C::erfcx_f32_p[8]), V(C::erfcx_f32_p[7]));
        const V q4 = fma_op(u, V(C::erfcx_f32_p[10]), V(C::erfcx_f32_p[9]));
        const V q5 = V(C::erfcx_f32_p[11]);
        const V r0 = fma_op(u2, q1, q0);
        const V r1 = fma_op(u2, q3, q2);
        const V r2 = fma_op(u2, q5, q4);
        const V p1 = fma_op(u4, fma_op(u4, r2, r1), r0);
        const DoubleFloat<float> p1u = two_prod(p1, u);
        const DoubleFloat<float> s0 = two_sum(V(C::erfcx_f32_p[0]), p1u.hi);
        const V dpu = fma_op(two * V(C::erfcx_f32_p[2]), u, V(C::erfcx_f32_p[1]));
        const V p0_lo = s0.lo + p1u.lo + fma_op(u_err, dpu, fma_op(u, V(C::erfcx_f32_c1_lo), V(C::erfcx_f32_c0_lo)));
        const DoubleFloat<float> g = two_prod(s0.hi, t);
        return DoubleFloat<float>{g.hi, g.lo + fma_op(s0.hi, t_lo, p0_lo * t)};
    } else {
        const V bias(-1.25);
        const DoubleFloat<double> u_df = two_sum(eight * t, bias);
        const V u = u_df.hi;
        const V u_err = u_df.lo + eight * t_lo;
        // Estrin over erfcx_f64_p[1..20] (20 coeffs) + exact bottom-1 Horner step.
        const V u2 = u * u;
        const V u4 = u2 * u2;
        const V u8 = u4 * u4;
        const V q0 = fma_op(u, V(C::erfcx_f64_p[2]), V(C::erfcx_f64_p[1]));
        const V q1 = fma_op(u, V(C::erfcx_f64_p[4]), V(C::erfcx_f64_p[3]));
        const V q2 = fma_op(u, V(C::erfcx_f64_p[6]), V(C::erfcx_f64_p[5]));
        const V q3 = fma_op(u, V(C::erfcx_f64_p[8]), V(C::erfcx_f64_p[7]));
        const V q4 = fma_op(u, V(C::erfcx_f64_p[10]), V(C::erfcx_f64_p[9]));
        const V q5 = fma_op(u, V(C::erfcx_f64_p[12]), V(C::erfcx_f64_p[11]));
        const V q6 = fma_op(u, V(C::erfcx_f64_p[14]), V(C::erfcx_f64_p[13]));
        const V q7 = fma_op(u, V(C::erfcx_f64_p[16]), V(C::erfcx_f64_p[15]));
        const V q8 = fma_op(u, V(C::erfcx_f64_p[18]), V(C::erfcx_f64_p[17]));
        const V q9 = fma_op(u, V(C::erfcx_f64_p[20]), V(C::erfcx_f64_p[19]));
        const V r0 = fma_op(u2, q1, q0);
        const V r1 = fma_op(u2, q3, q2);
        const V r2 = fma_op(u2, q5, q4);
        const V r3 = fma_op(u2, q7, q6);
        const V r4 = fma_op(u2, q9, q8);
        const V s_lo = fma_op(u4, r1, r0);
        const V s_hi = fma_op(u4, r3, r2);
        const V p1 = fma_op(u8, fma_op(u8, r4, s_hi), s_lo);
        const DoubleFloat<double> p1u = two_prod(p1, u);
        const DoubleFloat<double> s0 = two_sum(V(C::erfcx_f64_p[0]), p1u.hi);
        const V dpu = fma_op(two * V(C::erfcx_f64_p[2]), u, V(C::erfcx_f64_p[1]));
        const V p0_lo = s0.lo + p1u.lo + fma_op(u_err, dpu, fma_op(u, V(C::erfcx_f64_c1_lo), V(C::erfcx_f64_c0_lo)));
        const DoubleFloat<double> g = two_prod(s0.hi, t);
        return DoubleFloat<double>{g.hi, g.lo + fma_op(s0.hi, t_lo, p0_lo * t)};
    }
}

// Fast normal-range exp(-ax^2) * (g_hi + g_lo) using exp(-z_hi) * (1 - z_lo).
// Caller guarantees ax <= erfcx_fast_max so -z_hi and scaled result stay strictly normal.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp_neg_x2_mul_normal(
    const SimdVec<T>& ax,
    const SimdVec<T>& g_hi,
    const SimdVec<T>& g_lo
) noexcept {
    using V = SimdVec<T>;
    const DoubleFloat<T> z = two_sqr(ax);
    const V e_hi = math_detail::exp_fast_normal(-z.hi);
    const DoubleFloat<T> prod = two_prod(e_hi, g_hi);
    return prod.hi + (prod.lo + fma_op(e_hi, fma_op(-g_hi, z.lo, g_lo), V(T{0})));
}

// Fast ~40-bit (f32) / ~68-bit (f64) ln(x) for strictly positive finite normal x.
// Zero df_mul loops; 1 vector division with 1 FMA residual refinement.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> log_fast_df(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V one(T{1});
    const V zero(T{0});
    const FrexpResult<T> fr = math_detail::frexp_normal_pos(x);
    if constexpr (std::is_same_v<T, float>) {
        const auto big = fr.m > V(math_detail::kSqrt2F32);
        const V m = select(big, fr.m * V(0.5f), fr.m);
        const V k = fr.k + select(big, one, zero);
        const V num = m - one;
        const DoubleFloat<float> den = two_sum(m, one);
        const V inv_den = one / den.hi;
        const V u_hi = num * inv_den;
        const V u_lo = (fnma_op(u_hi, den.hi, num) - u_hi * den.lo) * inv_den;
        const V s = u_hi * u_hi;
        const V two_u_hi = u_hi + u_hi;
        const V two_u_lo = u_lo + u_lo;
        const V pt = estrin(s, C::log_f_tail);
        const V p_hi = fma_op(s, pt, V(C::log_f_c1_hi));
        const V p_lo = V(C::log_f_c1_lo);
        const DoubleFloat<float> ln_m = quick_two_sum(
            two_u_hi,
            fma_op(two_u_hi * s, p_hi, fma_op(two_u_hi * s, p_lo, two_u_lo))
        );
        const DoubleFloat<float> k_ln2 = two_prod(k, V(math_detail::kLn2DfF32Hi));
        const V k_ln2_lo = fma_op(k, V(math_detail::kLn2DfF32Lo), k_ln2.lo);
        const DoubleFloat<float> sum = two_sum(k_ln2.hi, ln_m.hi);
        return quick_two_sum(sum.hi, sum.lo + (k_ln2_lo + ln_m.lo));
    } else {
        const auto big = fr.m > V(math_detail::kSqrt2F64);
        const V m = select(big, fr.m * V(0.5), fr.m);
        const V k = fr.k + select(big, one, zero);
        const V num = m - one;
        const DoubleFloat<double> den = two_sum(m, one);
        const V inv_den = one / den.hi;
        const V u_hi = num * inv_den;
        const V u_lo = (fnma_op(u_hi, den.hi, num) - u_hi * den.lo) * inv_den;
        const DoubleFloat<double> s = two_sqr(u_hi);
        const V two_u_hi = u_hi + u_hi;
        const V two_u_lo = u_lo + u_lo;
        // kLogPolyF64 covers 1/3..1/19 (s <= 0.02944, accuracy < 2^-68!)
        const V p_hi = estrin(s.hi, math_detail::kLogPolyF64);
        const DoubleFloat<double> us = two_prod(two_u_hi, s.hi);
        const V us_lo = fma_op(two_u_hi, s.lo, fma_op(two_u_lo, s.hi, us.lo));
        // Add leading 1/3 exact residual so ln_m is accurate to ~68+ bits.
        const DoubleFloat<double> t_lead = two_prod(us.hi, p_hi);
        const V tail = t_lead.lo + fma_op(us_lo, p_hi, fma_op(us.hi, V(math_detail::kLogDfLoF64[0]), two_u_lo));
        const DoubleFloat<double> ln_m_s = two_sum(two_u_hi, t_lead.hi);
        const DoubleFloat<double> ln_m = quick_two_sum(ln_m_s.hi, ln_m_s.lo + tail);
        const DoubleFloat<double> k_ln2 = two_prod(k, V(math_detail::kLn2DfF64Hi));
        const V k_ln2_lo = fma_op(k, V(math_detail::kLn2DfF64Lo), k_ln2.lo);
        const DoubleFloat<double> sum = two_sum(k_ln2.hi, ln_m.hi);
        return quick_two_sum(sum.hi, sum.lo + (k_ln2_lo + ln_m.lo));
    }
}

// Evaluates the exact all-positive [4/5] rational erfcx(x) in double (0.003 f32 ULP, zero DoubleFloat overhead).
// Native paths: AVX-512F (2x8-wide __m512d), AVX2 (2x4-wide __m256d), AArch64 NEON (2x2-wide float64x2_t).
// Falls back to erfcx_fast_df on other ISAs.
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> erfcx_f32_rat_avx512(const SimdVec<float>& ax) noexcept {
    using C = SpecialConstants<float>;
    // Use AVX-512F baseline extractf64x4/insertf64x4 (no AVX-512DQ dependency).
    const __m256 ax_lo = _mm512_castps512_ps256(ax.v_);
    const __m256 ax_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(ax.v_), 1));
    auto eval_half = [](__m512d x) noexcept -> __m512d {
        const __m512d x2 = _mm512_mul_pd(x, x);
        const __m512d x4 = _mm512_mul_pd(x2, x2);
        const __m512d p01 = _mm512_fmadd_pd(x, _mm512_set1_pd(static_cast<double>(C::erfcx_r_p[1])),
                                            _mm512_set1_pd(static_cast<double>(C::erfcx_r_p[0])));
        const __m512d p23 = _mm512_fmadd_pd(x, _mm512_set1_pd(static_cast<double>(C::erfcx_r_p[3])),
                                            _mm512_set1_pd(static_cast<double>(C::erfcx_r_p[2])));
        const __m512d p = _mm512_fmadd_pd(x4, _mm512_set1_pd(static_cast<double>(C::erfcx_r_p[4])),
                                          _mm512_fmadd_pd(x2, p23, p01));
        const __m512d q01 = _mm512_fmadd_pd(x, _mm512_set1_pd(static_cast<double>(C::erfcx_r_q[1])),
                                            _mm512_set1_pd(static_cast<double>(C::erfcx_r_q[0])));
        const __m512d q23 = _mm512_fmadd_pd(x, _mm512_set1_pd(static_cast<double>(C::erfcx_r_q[3])),
                                            _mm512_set1_pd(static_cast<double>(C::erfcx_r_q[2])));
        const __m512d q45 = _mm512_fmadd_pd(x, _mm512_set1_pd(static_cast<double>(C::erfcx_r_q[5])),
                                            _mm512_set1_pd(static_cast<double>(C::erfcx_r_q[4])));
        const __m512d q = _mm512_fmadd_pd(x4, q45, _mm512_fmadd_pd(x2, q23, q01));
        return _mm512_div_pd(p, q);
    };
    const __m256 r_lo = _mm512_cvtpd_ps(eval_half(_mm512_cvtps_pd(ax_lo)));
    const __m256 r_hi = _mm512_cvtpd_ps(eval_half(_mm512_cvtps_pd(ax_hi)));
    const __m512d lo512 = _mm512_castps_pd(_mm512_castps256_ps512(r_lo));
    return SimdVec<float>(_mm512_castpd_ps(_mm512_insertf64x4(lo512, _mm256_castps_pd(r_hi), 1)));
}
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__) && !defined(__AVX512F__)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> erfcx_f32_rat_avx2(const SimdVec<float>& ax) noexcept {
    using C = SpecialConstants<float>;
    const __m256d x_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(ax.v_));
    const __m256d x_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(ax.v_, 1));
    auto eval_half = [](__m256d x) noexcept -> __m256d {
        const __m256d x2 = _mm256_mul_pd(x, x);
        const __m256d x4 = _mm256_mul_pd(x2, x2);
        auto fm = [](__m256d a, __m256d b, __m256d c) noexcept -> __m256d {
#if KEISAN_MATH_HAS_FMA
            return _mm256_fmadd_pd(a, b, c);
#else
            return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
        };
        const __m256d p01 = fm(x, _mm256_set1_pd(static_cast<double>(C::erfcx_r_p[1])),
                                  _mm256_set1_pd(static_cast<double>(C::erfcx_r_p[0])));
        const __m256d p23 = fm(x, _mm256_set1_pd(static_cast<double>(C::erfcx_r_p[3])),
                                  _mm256_set1_pd(static_cast<double>(C::erfcx_r_p[2])));
        const __m256d p = fm(x4, _mm256_set1_pd(static_cast<double>(C::erfcx_r_p[4])), fm(x2, p23, p01));
        const __m256d q01 = fm(x, _mm256_set1_pd(static_cast<double>(C::erfcx_r_q[1])),
                                  _mm256_set1_pd(static_cast<double>(C::erfcx_r_q[0])));
        const __m256d q23 = fm(x, _mm256_set1_pd(static_cast<double>(C::erfcx_r_q[3])),
                                  _mm256_set1_pd(static_cast<double>(C::erfcx_r_q[2])));
        const __m256d q45 = fm(x, _mm256_set1_pd(static_cast<double>(C::erfcx_r_q[5])),
                                  _mm256_set1_pd(static_cast<double>(C::erfcx_r_q[4])));
        const __m256d q = fm(x4, q45, fm(x2, q23, q01));
        return _mm256_div_pd(p, q);
    };
    const __m128 r_lo = _mm256_cvtpd_ps(eval_half(x_lo));
    const __m128 r_hi = _mm256_cvtpd_ps(eval_half(x_hi));
    return SimdVec<float>(_mm256_insertf128_ps(_mm256_castps128_ps256(r_lo), r_hi, 1));
}
#elif !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && defined(KEISAN_HAS_NEON)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> erfcx_f32_rat_neon(const SimdVec<float>& ax) noexcept {
    using C = SpecialConstants<float>;
    const float64x2_t x_lo = vcvt_f64_f32(vget_low_f32(ax.v_));
    const float64x2_t x_hi = vcvt_high_f64_f32(ax.v_);
    auto eval_half = [](float64x2_t x) noexcept -> float64x2_t {
        const float64x2_t x2 = vmulq_f64(x, x);
        const float64x2_t x4 = vmulq_f64(x2, x2);
        // Note: NEON vfmaq_f64(c, a, b) computes c + a * b.
        const float64x2_t p01 = vfmaq_f64(vdupq_n_f64(static_cast<double>(C::erfcx_r_p[0])),
                                          x, vdupq_n_f64(static_cast<double>(C::erfcx_r_p[1])));
        const float64x2_t p23 = vfmaq_f64(vdupq_n_f64(static_cast<double>(C::erfcx_r_p[2])),
                                          x, vdupq_n_f64(static_cast<double>(C::erfcx_r_p[3])));
        const float64x2_t p = vfmaq_f64(vfmaq_f64(p01, x2, p23),
                                        x4, vdupq_n_f64(static_cast<double>(C::erfcx_r_p[4])));
        const float64x2_t q01 = vfmaq_f64(vdupq_n_f64(static_cast<double>(C::erfcx_r_q[0])),
                                          x, vdupq_n_f64(static_cast<double>(C::erfcx_r_q[1])));
        const float64x2_t q23 = vfmaq_f64(vdupq_n_f64(static_cast<double>(C::erfcx_r_q[2])),
                                          x, vdupq_n_f64(static_cast<double>(C::erfcx_r_q[3])));
        const float64x2_t q45 = vfmaq_f64(vdupq_n_f64(static_cast<double>(C::erfcx_r_q[4])),
                                          x, vdupq_n_f64(static_cast<double>(C::erfcx_r_q[5])));
        const float64x2_t q = vfmaq_f64(vfmaq_f64(q01, x2, q23), x4, q45);
        return vdivq_f64(p, q);
    };
    return SimdVec<float>(vcombine_f32(vcvt_f32_f64(eval_half(x_lo)), vcvt_f32_f64(eval_half(x_hi))));
}
#endif

// Compensated bottom-1 Horner evaluation of lgamma(1 + t) / t using (neg_euler_hi, neg_euler_lo).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> lgamma1_eval_df(const SimdVec<T>& t) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    constexpr std::size_t N = sizeof(C::lgamma1_p) / sizeof(C::lgamma1_p[0]);
    V acc(C::lgamma1_p[N - 1]);
    for (std::size_t i = N - 1; i > 1; --i) {
        acc = fma_op(acc, t, V(C::lgamma1_p[i - 1]));
    }
    const DoubleFloat<T> c0{V(C::neg_euler_hi), V(C::neg_euler_lo)};
    return df_add(c0, df_mul(DoubleFloat<T>{acc, V(T{0})}, t));
}

// Fast normal-range exp(-z_hi - z_lo) * (g_hi + g_lo) sharing precomputed z = two_sqr(ax).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp_neg_z_mul_normal(
    const DoubleFloat<T>& z,
    const SimdVec<T>& g_hi,
    const SimdVec<T>& g_lo
) noexcept {
    using V = SimdVec<T>;
    const V e_hi = math_detail::exp_fast_normal(-z.hi);
    const DoubleFloat<T> prod = two_prod(e_hi, g_hi);
    return prod.hi + (prod.lo + fma_op(e_hi, fma_op(-g_hi, z.lo, g_lo), V(T{0})));
}

// Fast Stirling ln(Gamma(w)) in doubled precision for exact shifted w = w.hi + w.lo >= 4.0f / 6.0.
// Reuses inv_w = 1 / w.hi for w.lo * inv_w and uses df_add_ordered where |a.hi| >= |b.hi| holds.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> lgamma_stirling_fast_df(const DoubleFloat<T>& w) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V half(T{0.5});
    const V one(T{1});
    const V inv_w = one / w.hi;
    const DoubleFloat<T> lw = df_add_ordered(log_fast_df(w.hi), w.lo * inv_w);
    const DoubleFloat<T> wm = {w.hi - half, w.lo};
    const DoubleFloat<T> t1 = df_mul(lw, wm);
    const DoubleFloat<T> t2 = df_add_ordered(t1, df_neg(w));
    const DoubleFloat<T> t3 = df_add(t2, DoubleFloat<T>{V(C::half_ln2pi_hi), V(C::half_ln2pi_lo)});
    const V s = inv_w * inv_w;
    V corr;
    if constexpr (std::is_same_v<T, float>) {
        corr = inv_w * estrin(s, C::stirling4_p);
    } else {
        const V u = fma_op(s, V(72.0), V(-1.0));
        corr = inv_w * estrin(u, C::stirling6_p);
    }
    return df_add_ordered(t3, corr);
}

// Native lgamma(float) using doubled-width double lanes (zero DoubleFloat overhead):
//   - w = x + 4 and prod = x*(x+1)*(x+2)*(x+3) are exact with 29 spare bits beyond float.
//   - 2 batched double divisions total (1/(den_w*den_p) and 1/w) instead of 4-5 divisions.
//   - Only shrinks root fallback to [0.99, 1.01] u [1.99, 2.01] (~0.6% of benchmark vectors).
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> lgamma_f32_avx512(const SimdVec<float>& x) noexcept {
    using C32 = SpecialConstants<float>;
    using C64 = SpecialConstants<double>;
    auto frexp_pair = [](__m512d v, __m512d& m_out, __m512d& k_out) noexcept {
        const __m512i xi = _mm512_castpd_si512(v);
        const __m512i mb = _mm512_or_si512(
            _mm512_and_si512(xi, _mm512_set1_epi64(0x000FFFFFFFFFFFFFLL)),
            _mm512_set1_epi64(0x3FF0000000000000LL));
        const __m512i ei64 = _mm512_sub_epi64(_mm512_srli_epi64(xi, 52), _mm512_set1_epi64(1023));
        const __m512d m_raw = _mm512_castsi512_pd(mb);
        const __m512d k_raw = _mm512_cvtepi32_pd(_mm512_cvtepi64_epi32(ei64));
        const __mmask8 big = _mm512_cmp_pd_mask(m_raw, _mm512_set1_pd(math_detail::kSqrt2F64), _CMP_GT_OQ);
        m_out = _mm512_mask_mul_pd(m_raw, big, m_raw, _mm512_set1_pd(0.5));
        k_out = _mm512_mask_add_pd(k_raw, big, k_raw, _mm512_set1_pd(1.0));
    };
    auto eval_half = [&](__m512d xv) noexcept -> __m512d {
        const __m512d one = _mm512_set1_pd(1.0);
        const __m512d zero = _mm512_setzero_pd();
        const __mmask8 need = _mm512_cmp_pd_mask(xv, _mm512_set1_pd(4.0), _CMP_LT_OQ);
        const __m512d w = _mm512_mask_add_pd(xv, need, xv, _mm512_set1_pd(4.0));
        const __m512d p0 = _mm512_mask_blend_pd(need, one, xv);
        const __m512d p1 = _mm512_mask_add_pd(one, need, xv, one);
        const __m512d p2 = _mm512_mask_add_pd(one, need, xv, _mm512_set1_pd(2.0));
        const __m512d p3 = _mm512_mask_add_pd(one, need, xv, _mm512_set1_pd(3.0));
        const __m512d prod = _mm512_mul_pd(_mm512_mul_pd(p0, p1), _mm512_mul_pd(p2, p3));

        __m512d mw, kw, mp, kp;
        frexp_pair(w, mw, kw);
        frexp_pair(prod, mp, kp);
        const __m512d den_w = _mm512_add_pd(mw, one);
        const __m512d den_p = _mm512_add_pd(mp, one);
        // Batched Montgomery reciprocal: 1 vdivpd for both logs!
        const __m512d inv_dd = _mm512_div_pd(one, _mm512_mul_pd(den_w, den_p));
        const __m512d uw = _mm512_mul_pd(_mm512_sub_pd(mw, one), _mm512_mul_pd(den_p, inv_dd));
        const __m512d up = _mm512_mul_pd(_mm512_sub_pd(mp, one), _mm512_mul_pd(den_w, inv_dd));
        const __m512d inv_w = _mm512_div_pd(one, w);

        // Degree-3 series in s = u^2 gives ~44 bits (> 20 spare bits beyond float!)
        auto log_from_uk = [&](__m512d u, __m512d k) noexcept -> __m512d {
            const __m512d s = _mm512_mul_pd(u, u);
            const __m512d c01 = _mm512_fmadd_pd(s, _mm512_set1_pd(1.0 / 5.0), _mm512_set1_pd(1.0 / 3.0));
            const __m512d c23 = _mm512_fmadd_pd(s, _mm512_set1_pd(1.0 / 9.0), _mm512_set1_pd(1.0 / 7.0));
            const __m512d poly = _mm512_fmadd_pd(s, _mm512_fmadd_pd(_mm512_mul_pd(s, s), c23, c01), one);
            const __m512d lnm = _mm512_mul_pd(_mm512_add_pd(u, u), poly);
            return _mm512_fmadd_pd(k, _mm512_set1_pd(math_detail::kLn2DfF64Hi), lnm);
        };
        const __m512d lw = log_from_uk(uw, kw);
        const __m512d lp = log_from_uk(up, kp);
        const __m512d sw = _mm512_mul_pd(inv_w, inv_w);
        const __m512d st01 = _mm512_fmadd_pd(sw, _mm512_set1_pd(-1.0 / 360.0), _mm512_set1_pd(1.0 / 12.0));
        const __m512d st23 = _mm512_fmadd_pd(sw, _mm512_set1_pd(-1.0 / 1680.0), _mm512_set1_pd(1.0 / 1260.0));
        const __m512d corr = _mm512_mul_pd(inv_w, _mm512_fmadd_pd(_mm512_mul_pd(sw, sw), st23, st01));
        const __m512d st = _mm512_add_pd(
            _mm512_fmadd_pd(_mm512_sub_pd(w, _mm512_set1_pd(0.5)), lw,
                            _mm512_add_pd(_mm512_set1_pd(C64::half_ln2pi_hi), corr)),
            _mm512_sub_pd(zero, w));
        return _mm512_sub_pd(st, lp);
    };

    // Use AVX-512F baseline extractf64x4/insertf64x4 (no AVX-512DQ dependency).
    const __m256 x_lo = _mm512_castps512_ps256(x.v_);
    const __m256 x_hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x.v_), 1));
    const __m256 r_lo = _mm512_cvtpd_ps(eval_half(_mm512_cvtps_pd(x_lo)));
    const __m256 r_hi = _mm512_cvtpd_ps(eval_half(_mm512_cvtps_pd(x_hi)));
    const __m512d lo512 = _mm512_castps_pd(_mm512_castps256_ps512(r_lo));
    SimdVec<float> res(_mm512_castpd_ps(_mm512_insertf64x4(lo512, _mm256_castps_pd(r_hi), 1)));

    const auto near1 = (x >= SimdVec<float>(0.90f)) && (x <= SimdVec<float>(1.10f));
    const auto near2 = (x >= SimdVec<float>(1.90f)) && (x <= SimdVec<float>(2.10f));
    if (any_of(near1 || near2)) {
        const SimdVec<float> zero(0.0f);
        const SimdVec<float> t1 = select(near1, x - SimdVec<float>(1.0f), zero);
        const SimdVec<float> r1 = df_to_vec(df_mul(lgamma1_eval_df(t1), t1));
        const SimdVec<float> t2 = select(near2, x - SimdVec<float>(2.0f), zero);
        const SimdVec<float> q2 = estrin(t2, C32::lgamma2_q);
        const DoubleFloat<float> c0{SimdVec<float>(C32::one_minus_euler_hi), SimdVec<float>(C32::one_minus_euler_lo)};
        const SimdVec<float> r2 = df_to_vec(df_mul(df_add(c0, t2 * (q2 + SimdVec<float>(C32::lgamma2_q0_lo))), t2));
        res = select(near1, r1, select(near2, r2, res));
        res = select((x == SimdVec<float>(1.0f)) || (x == SimdVec<float>(2.0f)), zero, res);
    }
    return res;
}
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__) && !defined(__AVX512F__)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> lgamma_f32_avx2(const SimdVec<float>& x) noexcept {
    using C32 = SpecialConstants<float>;
    using C64 = SpecialConstants<double>;
    auto fm = [](__m256d a, __m256d b, __m256d c) noexcept -> __m256d {
#if KEISAN_MATH_HAS_FMA
        return _mm256_fmadd_pd(a, b, c);
#else
        return _mm256_add_pd(_mm256_mul_pd(a, b), c);
#endif
    };
    auto frexp_pair = [](__m256d v, __m256d& m_out, __m256d& k_out) noexcept {
        const __m256i xi = _mm256_castpd_si256(v);
        const __m256i mb = _mm256_or_si256(
            _mm256_and_si256(xi, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
            _mm256_set1_epi64x(0x3FF0000000000000LL));
        const __m256i ei64 = _mm256_sub_epi64(_mm256_srli_epi64(xi, 52), _mm256_set1_epi64x(1023));
        const __m256i shuf = _mm256_permutevar8x32_epi32(ei64, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
        const __m256d m_raw = _mm256_castsi256_pd(mb);
        const __m256d k_raw = _mm256_cvtepi32_pd(_mm256_castsi256_si128(shuf));
        const __m256d big = _mm256_cmp_pd(m_raw, _mm256_set1_pd(math_detail::kSqrt2F64), _CMP_GT_OQ);
        m_out = _mm256_blendv_pd(m_raw, _mm256_mul_pd(m_raw, _mm256_set1_pd(0.5)), big);
        k_out = _mm256_add_pd(k_raw, _mm256_and_pd(big, _mm256_set1_pd(1.0)));
    };
    auto eval_half = [&](__m256d xv) noexcept -> __m256d {
        const __m256d one = _mm256_set1_pd(1.0);
        const __m256d zero = _mm256_setzero_pd();
        const __m256d need = _mm256_cmp_pd(xv, _mm256_set1_pd(4.0), _CMP_LT_OQ);
        const __m256d w = _mm256_add_pd(xv, _mm256_and_pd(need, _mm256_set1_pd(4.0)));
        const __m256d p0 = _mm256_blendv_pd(one, xv, need);
        const __m256d p1 = _mm256_blendv_pd(one, _mm256_add_pd(xv, one), need);
        const __m256d p2 = _mm256_blendv_pd(one, _mm256_add_pd(xv, _mm256_set1_pd(2.0)), need);
        const __m256d p3 = _mm256_blendv_pd(one, _mm256_add_pd(xv, _mm256_set1_pd(3.0)), need);
        const __m256d prod = _mm256_mul_pd(_mm256_mul_pd(p0, p1), _mm256_mul_pd(p2, p3));

        __m256d mw, kw, mp, kp;
        frexp_pair(w, mw, kw);
        frexp_pair(prod, mp, kp);
        const __m256d den_w = _mm256_add_pd(mw, one);
        const __m256d den_p = _mm256_add_pd(mp, one);
        // Batched Montgomery reciprocal: 1 vdivpd for both logs!
        const __m256d inv_dd = _mm256_div_pd(one, _mm256_mul_pd(den_w, den_p));
        const __m256d uw = _mm256_mul_pd(_mm256_sub_pd(mw, one), _mm256_mul_pd(den_p, inv_dd));
        const __m256d up = _mm256_mul_pd(_mm256_sub_pd(mp, one), _mm256_mul_pd(den_w, inv_dd));
        const __m256d inv_w = _mm256_div_pd(one, w);

        // Degree-3 series in s = u^2 gives ~44 bits (> 20 spare bits beyond float!)
        auto log_from_uk = [&](__m256d u, __m256d k) noexcept -> __m256d {
            const __m256d s = _mm256_mul_pd(u, u);
            const __m256d c01 = fm(s, _mm256_set1_pd(1.0 / 5.0), _mm256_set1_pd(1.0 / 3.0));
            const __m256d c23 = fm(s, _mm256_set1_pd(1.0 / 9.0), _mm256_set1_pd(1.0 / 7.0));
            const __m256d poly = fm(s, fm(_mm256_mul_pd(s, s), c23, c01), one);
            const __m256d lnm = _mm256_mul_pd(_mm256_add_pd(u, u), poly);
            return fm(k, _mm256_set1_pd(math_detail::kLn2DfF64Hi), lnm);
        };
        const __m256d lw = log_from_uk(uw, kw);
        const __m256d lp = log_from_uk(up, kp);
        const __m256d sw = _mm256_mul_pd(inv_w, inv_w);
        const __m256d st01 = fm(sw, _mm256_set1_pd(-1.0 / 360.0), _mm256_set1_pd(1.0 / 12.0));
        const __m256d st23 = fm(sw, _mm256_set1_pd(-1.0 / 1680.0), _mm256_set1_pd(1.0 / 1260.0));
        const __m256d corr = _mm256_mul_pd(inv_w, fm(_mm256_mul_pd(sw, sw), st23, st01));
        const __m256d st = _mm256_add_pd(
            fm(_mm256_sub_pd(w, _mm256_set1_pd(0.5)), lw,
               _mm256_add_pd(_mm256_set1_pd(C64::half_ln2pi_hi), corr)),
            _mm256_sub_pd(zero, w));
        return _mm256_sub_pd(st, lp);
    };

    const __m256d x_lo = _mm256_cvtps_pd(_mm256_castps256_ps128(x.v_));
    const __m256d x_hi = _mm256_cvtps_pd(_mm256_extractf128_ps(x.v_, 1));
    const __m128 r_lo = _mm256_cvtpd_ps(eval_half(x_lo));
    const __m128 r_hi = _mm256_cvtpd_ps(eval_half(x_hi));
    SimdVec<float> res(_mm256_insertf128_ps(_mm256_castps128_ps256(r_lo), r_hi, 1));

    // Unified root guard [0.90, 1.10] u [1.90, 2.10], matching portable lgamma<T>.
    const auto near1 = (x >= SimdVec<float>(0.90f)) && (x <= SimdVec<float>(1.10f));
    const auto near2 = (x >= SimdVec<float>(1.90f)) && (x <= SimdVec<float>(2.10f));
    if (any_of(near1 || near2)) {
        const SimdVec<float> zero(0.0f);
        const SimdVec<float> t1 = select(near1, x - SimdVec<float>(1.0f), zero);
        const SimdVec<float> r1 = df_to_vec(df_mul(lgamma1_eval_df(t1), t1));
        const SimdVec<float> t2 = select(near2, x - SimdVec<float>(2.0f), zero);
        const SimdVec<float> q2 = estrin(t2, C32::lgamma2_q);
        const DoubleFloat<float> c0{SimdVec<float>(C32::one_minus_euler_hi), SimdVec<float>(C32::one_minus_euler_lo)};
        const SimdVec<float> r2 = df_to_vec(df_mul(df_add(c0, t2 * (q2 + SimdVec<float>(C32::lgamma2_q0_lo))), t2));
        res = select(near1, r1, select(near2, r2, res));
        res = select((x == SimdVec<float>(1.0f)) || (x == SimdVec<float>(2.0f)), zero, res);
    }
    return res;
}
#elif !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && defined(KEISAN_HAS_NEON)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> lgamma_f32_neon(const SimdVec<float>& x) noexcept {
    using C32 = SpecialConstants<float>;
    using C64 = SpecialConstants<double>;
    auto frexp_pair = [](float64x2_t v, float64x2_t& m_out, float64x2_t& k_out) noexcept {
        const uint64x2_t xi = vreinterpretq_u64_f64(v);
        const uint64x2_t mb = vorrq_u64(
            vandq_u64(xi, vdupq_n_u64(0x000FFFFFFFFFFFFFULL)),
            vdupq_n_u64(0x3FF0000000000000ULL));
        const int64x2_t ei64 = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xi, 52)), vdupq_n_s64(1023));
        const float64x2_t m_raw = vreinterpretq_f64_u64(mb);
        const float64x2_t k_raw = vcvtq_f64_s64(ei64);
        const uint64x2_t big = vcgtq_f64(m_raw, vdupq_n_f64(math_detail::kSqrt2F64));
        m_out = vbslq_f64(big, vmulq_f64(m_raw, vdupq_n_f64(0.5)), m_raw);
        k_out = vbslq_f64(big, vaddq_f64(k_raw, vdupq_n_f64(1.0)), k_raw);
    };
    auto eval_half = [&](float64x2_t xv) noexcept -> float64x2_t {
        const float64x2_t one = vdupq_n_f64(1.0);
        const float64x2_t zero = vdupq_n_f64(0.0);
        const uint64x2_t need = vcltq_f64(xv, vdupq_n_f64(4.0));
        const float64x2_t w = vbslq_f64(need, vaddq_f64(xv, vdupq_n_f64(4.0)), xv);
        const float64x2_t p0 = vbslq_f64(need, xv, one);
        const float64x2_t p1 = vbslq_f64(need, vaddq_f64(xv, one), one);
        const float64x2_t p2 = vbslq_f64(need, vaddq_f64(xv, vdupq_n_f64(2.0)), one);
        const float64x2_t p3 = vbslq_f64(need, vaddq_f64(xv, vdupq_n_f64(3.0)), one);
        const float64x2_t prod = vmulq_f64(vmulq_f64(p0, p1), vmulq_f64(p2, p3));

        float64x2_t mw, kw, mp, kp;
        frexp_pair(w, mw, kw);
        frexp_pair(prod, mp, kp);
        const float64x2_t den_w = vaddq_f64(mw, one);
        const float64x2_t den_p = vaddq_f64(mp, one);
        // Batched Montgomery reciprocal: 1 vdivq_f64 for both logs!
        const float64x2_t inv_dd = vdivq_f64(one, vmulq_f64(den_w, den_p));
        const float64x2_t uw = vmulq_f64(vsubq_f64(mw, one), vmulq_f64(den_p, inv_dd));
        const float64x2_t up = vmulq_f64(vsubq_f64(mp, one), vmulq_f64(den_w, inv_dd));
        const float64x2_t inv_w = vdivq_f64(one, w);

        // Degree-3 series in s = u^2 gives ~44 bits (> 20 spare bits beyond float!)
        auto log_from_uk = [&](float64x2_t u, float64x2_t k) noexcept -> float64x2_t {
            const float64x2_t s = vmulq_f64(u, u);
            const float64x2_t c01 = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), s, vdupq_n_f64(1.0 / 5.0));
            const float64x2_t c23 = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), s, vdupq_n_f64(1.0 / 9.0));
            const float64x2_t poly = vfmaq_f64(one, s, vfmaq_f64(c01, vmulq_f64(s, s), c23));
            const float64x2_t lnm = vmulq_f64(vaddq_f64(u, u), poly);
            return vfmaq_f64(lnm, k, vdupq_n_f64(math_detail::kLn2DfF64Hi));
        };
        const float64x2_t lw = log_from_uk(uw, kw);
        const float64x2_t lp = log_from_uk(up, kp);
        const float64x2_t sw = vmulq_f64(inv_w, inv_w);
        const float64x2_t st01 = vfmaq_f64(vdupq_n_f64(1.0 / 12.0), sw, vdupq_n_f64(-1.0 / 360.0));
        const float64x2_t st23 = vfmaq_f64(vdupq_n_f64(1.0 / 1260.0), sw, vdupq_n_f64(-1.0 / 1680.0));
        const float64x2_t corr = vmulq_f64(inv_w, vfmaq_f64(st01, vmulq_f64(sw, sw), st23));
        const float64x2_t st = vaddq_f64(
            vfmaq_f64(vaddq_f64(vdupq_n_f64(C64::half_ln2pi_hi), corr),
                      vsubq_f64(w, vdupq_n_f64(0.5)), lw),
            vsubq_f64(zero, w));
        return vsubq_f64(st, lp);
    };

    const float64x2_t x_lo = vcvt_f64_f32(vget_low_f32(x.v_));
    const float64x2_t x_hi = vcvt_high_f64_f32(x.v_);
    SimdVec<float> res(vcombine_f32(vcvt_f32_f64(eval_half(x_lo)), vcvt_f32_f64(eval_half(x_hi))));

    const auto near1 = (x >= SimdVec<float>(0.90f)) && (x <= SimdVec<float>(1.10f));
    const auto near2 = (x >= SimdVec<float>(1.90f)) && (x <= SimdVec<float>(2.10f));
    if (any_of(near1 || near2)) {
        const SimdVec<float> zero(0.0f);
        const SimdVec<float> t1 = select(near1, x - SimdVec<float>(1.0f), zero);
        const SimdVec<float> r1 = df_to_vec(df_mul(lgamma1_eval_df(t1), t1));
        const SimdVec<float> t2 = select(near2, x - SimdVec<float>(2.0f), zero);
        const SimdVec<float> q2 = estrin(t2, C32::lgamma2_q);
        const DoubleFloat<float> c0{SimdVec<float>(C32::one_minus_euler_hi), SimdVec<float>(C32::one_minus_euler_lo)};
        const SimdVec<float> r2 = df_to_vec(df_mul(df_add(c0, t2 * (q2 + SimdVec<float>(C32::lgamma2_q0_lo))), t2));
        res = select(near1, r1, select(near2, r2, res));
        res = select((x == SimdVec<float>(1.0f)) || (x == SimdVec<float>(2.0f)), zero, res);
    }
    return res;
}
#endif

// Batched-reciprocal Stirling ln(Gamma(w)) - ln(prod) for double using 2 vdivpd total
// instead of 4 (1/(den_w*den_p) and 1/(w.hi*prod.hi)).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> lgamma_shifted_batched_df(
    const DoubleFloat<T>& w,
    const DoubleFloat<T>& prod
) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V one(T{1});
    const V zero(T{0});
    const V half(T{0.5});

    // 1. Batched reciprocal for w.hi and prod.hi (reuses inv_w and inv_p!).
    const V inv_wp = one / (w.hi * prod.hi);
    const V inv_w = prod.hi * inv_wp;
    const V inv_p = w.hi * inv_wp;

    // 2. Batched reciprocal for frexp denominators of w.hi and prod.hi!
    const FrexpResult<T> frw = math_detail::frexp_normal_pos(w.hi);
    const FrexpResult<T> frp = math_detail::frexp_normal_pos(prod.hi);
    const V s2 = V(std::is_same_v<T, float> ? math_detail::kSqrt2F32 : math_detail::kSqrt2F64);
    const auto bw = frw.m > s2;
    const auto bp = frp.m > s2;
    const V mw = select(bw, frw.m * half, frw.m);
    const V kw = frw.k + select(bw, one, zero);
    const V mp = select(bp, frp.m * half, frp.m);
    const V kp = frp.k + select(bp, one, zero);

    const V num_w = mw - one;
    const V num_p = mp - one;
    const DoubleFloat<T> den_w = two_sum(mw, one);
    const DoubleFloat<T> den_p = two_sum(mp, one);
    const V inv_dd = one / (den_w.hi * den_p.hi);
    const V inv_dw = den_p.hi * inv_dd;
    const V inv_dp = den_w.hi * inv_dd;

    auto finish_log = [&](const V& num, const DoubleFloat<T>& den, const V& inv_d, const V& k, const V& lo_corr) noexcept -> DoubleFloat<T> {
        const V u_hi = num * inv_d;
        const V u_lo = (fnma_op(u_hi, den.hi, num) - u_hi * den.lo) * inv_d;
        const V two_u_hi = u_hi + u_hi;
        const V two_u_lo = u_lo + u_lo;
        DoubleFloat<T> ln_m;
        if constexpr (std::is_same_v<T, float>) {
            const V s = u_hi * u_hi;
            const V pt = estrin(s, C::log_f_tail);
            const V p_hi = fma_op(s, pt, V(C::log_f_c1_hi));
            ln_m = quick_two_sum(two_u_hi, fma_op(two_u_hi * s, p_hi, fma_op(two_u_hi * s, V(C::log_f_c1_lo), two_u_lo)));
        } else {
            const DoubleFloat<double> s = two_sqr(u_hi);
            const V p_hi = estrin(s.hi, math_detail::kLogPolyF64);
            const DoubleFloat<double> us = two_prod(two_u_hi, s.hi);
            const V us_lo = fma_op(two_u_hi, s.lo, fma_op(two_u_lo, s.hi, us.lo));
            const DoubleFloat<double> t_lead = two_prod(us.hi, p_hi);
            const V tail = t_lead.lo + fma_op(us_lo, p_hi, fma_op(us.hi, V(math_detail::kLogDfLoF64[0]), two_u_lo));
            const DoubleFloat<double> ln_m_s = two_sum(two_u_hi, t_lead.hi);
            ln_m = quick_two_sum(ln_m_s.hi, ln_m_s.lo + tail);
        }
        const V ln2_hi(std::is_same_v<T, float> ? math_detail::kLn2DfF32Hi : math_detail::kLn2DfF64Hi);
        const V ln2_lo(std::is_same_v<T, float> ? math_detail::kLn2DfF32Lo : math_detail::kLn2DfF64Lo);
        const DoubleFloat<T> k_ln2 = two_prod(k, ln2_hi);
        const V k_ln2_lo = fma_op(k, ln2_lo, k_ln2.lo);
        const DoubleFloat<T> sum = two_sum(k_ln2.hi, ln_m.hi);
        const DoubleFloat<T> base = quick_two_sum(sum.hi, sum.lo + (k_ln2_lo + ln_m.lo));
        return df_add_ordered(base, lo_corr);
    };

    const DoubleFloat<T> lw = finish_log(num_w, den_w, inv_dw, kw, w.lo * inv_w);
    const DoubleFloat<T> ln_prod = finish_log(num_p, den_p, inv_dp, kp, prod.lo * inv_p);

    const DoubleFloat<T> wm = {w.hi - half, w.lo};
    const DoubleFloat<T> t1 = df_mul(lw, wm);
    const DoubleFloat<T> t2 = df_add_ordered(t1, df_neg(w));
    const DoubleFloat<T> t3 = df_add(t2, DoubleFloat<T>{V(C::half_ln2pi_hi), V(C::half_ln2pi_lo)});
    const V sw = inv_w * inv_w;
    V corr;
    if constexpr (std::is_same_v<T, float>) {
        corr = inv_w * estrin(sw, C::stirling4_p);
    } else {
        corr = inv_w * estrin(fma_op(sw, V(72.0), V(-1.0)), C::stirling6_p);
    }
    const DoubleFloat<T> st = df_add_ordered(t3, corr);
    return df_to_vec(df_sub(st, ln_prod));
}

// Unnormalized double-double multiply (skips intermediate quick_two_sum inside product trees).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_mul_raw(
    const DoubleFloat<T>& a,
    const DoubleFloat<T>& b
) noexcept {
    const DoubleFloat<T> p = two_prod(a.hi, b.hi);
    return DoubleFloat<T>{p.hi, fma_op(a.hi, b.lo, fma_op(a.lo, b.hi, p.lo))};
}

// Fast fixed-shift product prod = prod_{j=0}^{K-1} (x + j) for lanes where need is true.
// Exact two_sum(x, j) preserves every low bit of x across all factors (zero cancellation loss).
// K = 4 for float (3 raw muls), K = 6 for double (5 raw muls, depth-3 tree), normalized once at end.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> shift_prod_df(
    const SimdVec<T>& x,
    const SimdMask<T>& need
) noexcept {
    using V = SimdVec<T>;
    const V zero(T{0});
    const V one(T{1});
    const DoubleFloat<T> unit{one, zero};
    const DoubleFloat<T> f0{select(need, x, one), zero};
    const DoubleFloat<T> f1 = df_select(need, two_sum(x, one), unit);
    const DoubleFloat<T> f2 = df_select(need, two_sum(x, V(T{2})), unit);
    const DoubleFloat<T> f3 = df_select(need, two_sum(x, V(T{3})), unit);
    const DoubleFloat<T> p0123 = df_mul_raw(df_mul_raw(f0, f1), df_mul_raw(f2, f3));
    if constexpr (std::is_same_v<T, float>) {
        return quick_two_sum(p0123.hi, p0123.lo);
    } else {
        const DoubleFloat<double> f4 = df_select(need, two_sum(x, V(4.0)), unit);
        const DoubleFloat<double> f5 = df_select(need, two_sum(x, V(5.0)), unit);
        const DoubleFloat<double> full = df_mul_raw(p0123, df_mul_raw(f4, f5));
        return quick_two_sum(full.hi, full.lo);
    }
}

// Fast normal-range exp(st.hi + st.lo) / (prod.hi + prod.lo) using exp_fast_normal(st.hi).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> exp_df_normal_div(
    const DoubleFloat<T>& st,
    const DoubleFloat<T>& prod
) noexcept {
    using V = SimdVec<T>;
    const V one(T{1});
    const V inv_p = one / prod.hi;
    const V inv_p_lo = fnma_op(inv_p, prod.hi, fnma_op(inv_p, prod.lo, one)) * inv_p;
    const V e_hi = math_detail::exp_fast_normal(st.hi);
    const DoubleFloat<T> mp = two_prod(e_hi, inv_p);
    return mp.hi + (mp.lo + fma_op(e_hi, fma_op(inv_p, st.lo, inv_p_lo), V(T{0})));
}

// High-precision positive lgamma(x) in full ~104-bit DoubleFloat<double> using exact Bernoulli
// Stirling series after shifting w = x + K >= 32 (eliminates reflection cancellation at irrational roots).
// Accepts DoubleFloat<double> so axn + 1 never drops low bits of axn during the shift loop.
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<double> lgamma_pos_high_df(const DoubleFloat<double>& x) noexcept {
    using V = SimdVec<double>;
    using C = SpecialConstants<double>;
    const V zero(0.0);
    const V one(1.0);
    const V half(0.5);

    DoubleFloat<double> w = x;
    DoubleFloat<double> prod{one, zero};
    for (int step = 0; step < 32; ++step) {
        const auto need = w.hi < V(32.0);
        if (none_of(need)) break;
        prod = df_select(need, df_mul(prod, w), prod);
        w = df_select(need, df_add(w, one), w);
    }
    const DoubleFloat<double> inv_w = df_recip(w);
    const DoubleFloat<double> inv_w2 = df_sqr(inv_w);
    DoubleFloat<double> corr{V(C::stirling_b_hi[11]), V(C::stirling_b_lo[11])};
    for (std::size_t i = 11; i > 0; --i) {
        const DoubleFloat<double> ci{V(C::stirling_b_hi[i - 1]), V(C::stirling_b_lo[i - 1])};
        corr = df_add(df_mul(corr, inv_w2), ci);
    }
    corr = df_mul(corr, inv_w);
    const DoubleFloat<double> lw = df_add(log_df(w.hi), df_div(DoubleFloat<double>{w.lo, zero}, w));
    const DoubleFloat<double> wm = df_add(w, -half);
    const DoubleFloat<double> t1 = df_mul(lw, wm);
    const DoubleFloat<double> t2 = df_sub(t1, w);
    const DoubleFloat<double> t3 = df_add(t2, DoubleFloat<double>{V(C::half_ln2pi_hi), V(C::half_ln2pi_lo)});
    const DoubleFloat<double> st = df_add(t3, corr);
    const DoubleFloat<double> ln_prod = df_add(log_df(prod.hi), df_div(DoubleFloat<double>{prod.lo, zero}, prod));
    return df_sub(st, ln_prod);
}

// Pure-scalar IEEE double reflection kernel for lgamma_cold<float> (self-contained, zero libm calls).
// Provides ~52 bits of precision, crushing float negative irrational-root cancellation (<= 24 bits) to 0-1 ULP.
[[nodiscard]] KEISAN_NOINLINE inline float lgamma_neg_refl_f32_scalar(float xn) noexcept {
    using C64 = SpecialConstants<double>;
    const double axn = -static_cast<double>(xn);
    auto log_f64 = [](double v) noexcept -> double {
        const std::uint64_t b = std::bit_cast<std::uint64_t>(v);
        const int exp_field = static_cast<int>((b >> 52) & 0x7FFULL);
        int k_int = 0;
        double m = 0.0;
        if (exp_field == 0) {
            const std::uint64_t scaled_b = std::bit_cast<std::uint64_t>(v * 0x1p+64);
            k_int = static_cast<int>((scaled_b >> 52) & 0x7FFULL) - 1023 - 64;
            m = std::bit_cast<double>((scaled_b & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);
        } else {
            k_int = exp_field - 1023;
            m = std::bit_cast<double>((b & 0x000FFFFFFFFFFFFFULL) | 0x3FF0000000000000ULL);
        }
        if (m > math_detail::kSqrt2F64) {
            m *= 0.5;
            k_int += 1;
        }
        const double u = (m - 1.0) / (m + 1.0);
        const double s = u * u;
        double p = math_detail::kLogPolyF64[8];
        for (int i = 7; i >= 0; --i) {
            p = p * s + math_detail::kLogPolyF64[i];
        }
        const double two_u = u + u;
        const double lnm = two_u + (two_u * s) * p;
        const double k = static_cast<double>(k_int);
        return (k * math_detail::kLn2DfF64Hi) + (lnm + k * math_detail::kLn2DfF64Lo);
    };
    const double f = axn - std::trunc(axn);
    const double r = f < (1.0 - f) ? f : (1.0 - f);
    const double t = r * r;
    double q = C64::sinpi_t_hi[7];
    for (int i = 6; i >= 0; --i) {
        q = q * t + C64::sinpi_t_hi[i];
    }
    const double s_val = r * (C64::pi_hi + t * q);
    const double ln_s = log_f64(s_val);
    // Compute lgamma(axn + 1) directly via Stirling shift to >= 12.0 (avoids ln(axn) cancellation for tiny axn).
    double w = axn + 1.0;
    double prod = 1.0;
    while (w < 12.0) {
        prod *= w;
        w += 1.0;
    }
    const double inv_w = 1.0 / w;
    const double inv_w2 = inv_w * inv_w;
    double corr = C64::stirling_b_hi[5];
    for (int i = 4; i >= 0; --i) {
        corr = corr * inv_w2 + C64::stirling_b_hi[i];
    }
    corr *= inv_w;
    const double lg_w = (w - 0.5) * log_f64(w) - w + C64::half_ln2pi_hi + corr;
    const double lg_axn1 = lg_w - log_f64(prod);
    return static_cast<float>((C64::ln_pi_hi - ln_s) - lg_axn1);
}

// Accurate erf(ax) for ax in [0, 0.75) without full DoubleFloat overhead.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> erf_small_eval(const SimdVec<T>& ax) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V t = ax * ax;
    const V q = estrin(t, C::erf_q);
    return fma_op(ax, fma_op(t, q, V(C::two_over_sqrt_pi_hi)), ax * V(C::two_over_sqrt_pi_lo));
}

// Accurate exp(x^2) * erfc(x) for x in [0.75, erfc_zero_x] in doubled precision.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> erfc_scaled_poly_df(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V zero(T{0});
    const V two(T{2});

    const auto is_mid = x < two;
    // [0.75, 2.0]: u = (x - 1.375) / 0.625 = (8*x - 11) / 5 — exact numerator!
    const DoubleFloat<T> u_mid = df_div(
        df_add(x * V(T{8}), V(T{-11})),
        DoubleFloat<T>{V(T{5}), zero}
    );
    const DoubleFloat<T> g_mid = df_horner(u_mid, C::erfc_mid_p);

    const DoubleFloat<T> inv_x = df_recip(DoubleFloat<T>{x, zero});
    if constexpr (std::is_same_v<T, float>) {
        const DoubleFloat<T> g_hi = df_mul(df_horner(inv_x, C::erfc_hi_p), inv_x);
        return df_select(is_mid, g_mid, g_hi);
    } else {
        const auto is_hi1 = x < V(4.0);
        // x in [2.0, 4.0]: v in [0.25, 0.5], u = 8*v - 3 is exact in df.
        const DoubleFloat<T> u_hi1 = df_add(df_mul(inv_x, V(8.0)), V(-3.0));
        const DoubleFloat<T> g_hi1 = df_mul(df_horner(u_hi1, C::erfc_hi1_p), inv_x);
        const DoubleFloat<T> g_hi2 = df_mul(df_horner(inv_x, C::erfc_hi2_p), inv_x);
        return df_select(is_mid, g_mid, df_select(is_hi1, g_hi1, g_hi2));
    }
}

// Evaluates erfc(ax) for finite ax >= 0.75 with error-free x^2 splitting
// and subnormal-safe scaling before gradual underflow (cold path).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> erfc_tail_pos(const SimdVec<T>& ax) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V zero(T{0});
    const auto over = ax > V(C::erfc_zero_x);
    const V ax_safe = select(over, V(T{1.0}), ax);
    const DoubleFloat<T> x2 = two_sqr(ax_safe);
    const DoubleFloat<T> g = erfcx_fast_df(ax_safe);
    const V res = exp_df_mul_df(df_neg(x2), g);
    return select(over, zero, res);
}

template<typename T>
KEISAN_NOINLINE inline SimdVec<T> erfc_cold(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V zero(T{0});
    const V one(T{1});
    const V two(T{2});
    const V ax = abs(x);
    const auto neg = is_neg_sign(x);
    const auto is_small = ax < V(T{0.75});
    const auto is_sat = ax > V(C::erfc_zero_x);

    const V ax_small = select(is_small, ax, zero);
    const V erf_small = erf_small_eval(ax_small);
    const V small_res = select(neg, one + erf_small, one - erf_small);

    const V ax_tail = select(!is_small && !is_sat && is_finite(x), ax, one);
    const V pos_tail = erfc_tail_pos(ax_tail);
    const V tail_res = select(neg, two - pos_tail, pos_tail);

    V res = select(is_small, small_res, tail_res);
    res = select(is_sat, select(neg, two, zero), res);
    res = select(is_zero(x), one, res);
    res = select(is_inf(x), select(neg, two, zero), res);
    res = select(is_nan(x), x, res);
    return res;
}

// Stirling ln(Gamma(x)) in doubled precision for finite x >= stirling_cutoff.
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> lgamma_stirling_df(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V half(T{0.5});
    const V one(T{1});
    const DoubleFloat<T> lx = log_df(x);
    const DoubleFloat<T> term1 = df_mul(lx, x - half);
    const DoubleFloat<T> term2 = df_add(term1, -x);
    const DoubleFloat<T> term3 = df_add(term2, DoubleFloat<T>{V(C::half_ln2pi_hi), V(C::half_ln2pi_lo)});
    const V inv_x = one / x;
    const V corr = inv_x * estrin(inv_x * inv_x, C::stirling_p);
    return df_add(term3, corr);
}

// Evaluates ln(Gamma(x)) for finite positive x in doubled precision.
// Used by lgamma (for cancellation-free reflection) and tgamma (negative subnormals).
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> lgamma_pos_df(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V zero(T{0});
    const V one(T{1});
    const V two(T{2});

    const auto is_stirling = x >= V(C::stirling_cutoff);
    const auto is_near1 = (x >= V(T{0.75})) && (x <= V(T{1.25}));
    const auto is_tiny = x < V(T{0.75});

    // Stirling path for x >= stirling_cutoff.
    const V x_st = select(is_stirling, x, V(C::stirling_cutoff));
    const DoubleFloat<T> st_res = lgamma_stirling_df(x_st);

    // Near 1: x in [0.75, 1.25] -> t = x - 1 (exact), zero-preserving compensated poly.
    const V t1 = select(is_near1, x - one, zero);
    const DoubleFloat<T> near1_res = df_mul(lgamma1_eval_df(t1), t1);

    // Tiny: x in (0, 0.75) -> lgamma(1 + x) - ln(x).
    // For x in (0, 0.25]: lgamma1(x) - log(x).
    // For x in (0.25, 0.75): lgamma2(x - 1) - log(x).
    // General path reduces [2.5, stirling_cutoff) down to [1.25, 2.5) in doubled precision!
    const V x_rec_init = select(is_tiny, x + one, select(is_stirling || is_near1, two, x));
    V z = x_rec_init;
    DoubleFloat<T> prod{one, zero};
    for (int step = 0; step < C::lgamma_max_steps; ++step) {
        const auto need = z >= V(T{2.5});
        if (none_of(need)) break;
        const V zm1 = z - one;
        prod = df_select(need, df_mul(prod, zm1), prod);
        z = select(need, zm1, z);
    }

    // Now z is in [1.25, 2.5) for all non-stirling, non-near1 lanes (except tiny <= 0.25).
    const auto tiny_le_q = is_tiny && (x <= V(T{0.25}));
    const V z_safe = select(tiny_le_q, V(T{1.5}), z);
    const V t2 = z_safe - two;
    const DoubleFloat<T> t2_df{t2, zero};
    const DoubleFloat<T> c0_lg2{V(C::one_minus_euler_hi), V(C::one_minus_euler_lo)};
    const DoubleFloat<T> q2_df = df_add(df_horner(t2_df, C::lgamma2_q), V(C::lgamma2_q0_lo));
    const DoubleFloat<T> p2_df = df_add(c0_lg2, df_mul(t2_df, q2_df));
    const DoubleFloat<T> lg_z_df = df_mul(p2_df, t2_df);
    const DoubleFloat<T> lg_tiny1_df = df_select(
        tiny_le_q,
        df_mul(df_horner(DoubleFloat<T>{x, zero}, C::lgamma1_p), x),
        DoubleFloat<T>{zero, zero}
    );
    const DoubleFloat<T> lg_base_df = df_select(tiny_le_q, lg_tiny1_df, lg_z_df);

    const V x_tiny_safe = select(is_tiny, x, one);
    const DoubleFloat<T> ln_prod = df_add(log_df(prod.hi), df_div(DoubleFloat<T>{prod.lo, zero}, prod));
    const DoubleFloat<T> ln_x_tiny = log_df(x_tiny_safe);
    DoubleFloat<T> mid_res = df_add(ln_prod, lg_base_df);
    mid_res = df_select(is_tiny, df_sub(mid_res, ln_x_tiny), mid_res);

    DoubleFloat<T> res = df_select(is_near1, near1_res, mid_res);
    res = df_select(is_stirling, st_res, res);
    return res;
}

// Evaluates Gamma(x) for finite positive x in [0, tgamma_max_x].
template<typename T>
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> tgamma_pos_finite(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = SpecialConstants<T>;
    const V one(T{1});
    const V two(T{2});
    const V three(T{3});
    const V two_half(T{2.5});

    const auto is_stirling = x >= V(C::stirling_cutoff);
    const auto is_tiny = x < V(C::tgamma_tiny_x);

    // Stirling extended-precision path: exp_df_mul(lgamma_stirling_df(x), 1.0).
    const V x_st = select(is_stirling, x, V(C::stirling_cutoff));
    const V st_res = exp_df_mul(lgamma_stirling_df(x_st), one);

    // Recurrence path for (0, stirling_cutoff) -> reduce into [2.0, 3.0).
    const V x_mid_init = select(is_stirling || is_tiny, two_half, x);
    V z = x_mid_init;
    const V zero(T{0});
    DoubleFloat<T> mul_acc{one, zero};
    DoubleFloat<T> div_acc{one, zero};
    for (int step = 0; step < 3; ++step) {
        const auto lt2 = z < two;
        if (none_of(lt2)) break;
        div_acc = df_select(lt2, df_mul(div_acc, z), div_acc);
        z = select(lt2, z + one, z);
    }

    // Shift down if z >= 3.0 (at most stirling_cutoff - 3 steps).
    for (int step = 0; step < C::lgamma_max_steps; ++step) {
        const auto ge3 = z >= three;
        if (none_of(ge3)) break;
        const V zm1 = z - one;
        mul_acc = df_select(ge3, df_mul(mul_acc, zm1), mul_acc);
        z = select(ge3, zm1, z);
    }

    // Evaluate Gamma(z) directly on [2.0, 3.0] via t = z - 2.5 in [-0.5, 0.5] in doubled precision.
    const V t_g = z - two_half;
    DoubleFloat<T> g_base = df_horner(DoubleFloat<T>{t_g, zero}, C::tgamma25_p);
    // Replace c[0] rounding residual with exact (tgamma25_0_hi + tgamma25_0_lo) - tgamma25_p[0].
    g_base = df_add(g_base, V(C::tgamma25_0_lo));
    const V mid_res = df_to_vec(df_div(df_mul(mul_acc, g_base), div_acc));

    // For tiny positive x (< 1e-9f / 1e-18), Gamma(x) = 1 / x to full precision.
    const V tiny_res = one / select(is_tiny, x, one);

    V res = select(is_stirling, st_res, mid_res);
    res = select(is_tiny, tiny_res, res);
    return res;
}

template<typename T>
KEISAN_NOINLINE inline SimdVec<T> lgamma_cold(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = detail::SpecialConstants<T>;
    const V zero(T{0});
    const V one(T{1});
    const V two(T{2});
    const V inf(std::numeric_limits<T>::infinity());

    const auto x_nan = is_nan(x);
    const auto x_inf = is_inf(x);
    const auto x_zero = is_zero(x);
    const auto x_neg = is_neg_sign(x) && !x_zero;
    const auto x_neg_int = x_neg && is_int(x);
    const auto x_is_root = (x == one) || (x == two);
    const auto x_ovf = abs(x) > V(C::lgamma_max_x);
    const auto x_big = abs(x) > V(C::lgamma_big_x);
    const auto special = x_nan || x_inf || x_zero || x_neg_int || x_is_root || x_ovf;

    const auto pos_mask = !x_neg && !special && !x_big;
    const V x_pos_safe = select(pos_mask, x, one);
    V res = df_to_vec(detail::lgamma_pos_df(x_pos_safe));

    if (any_of(!x_neg && x_big && !special)) {
        const V xb = select(!x_neg && x_big && !special, x, V(C::lgamma_big_x));
        const V big_res = xb * (log(xb) - one);
        res = select(!x_neg && x_big && !special, big_res, res);
    }

    const auto neg_mask = x_neg && !special;
    if (any_of(neg_mask)) {
        if constexpr (std::is_same_v<T, float>) {
            const V axn_all = select(neg_mask, -x, V(0.5f));
            const auto sub_neg = axn_all < V(std::numeric_limits<float>::min());
            const V ln_axn_sub = -df_to_vec(log_df(axn_all));
            constexpr std::size_t W = SimdVec<float>::width;
            alignas(64) float x_arr[W], r_arr[W], sub_arr[W];
            x.storeu(x_arr);
            res.storeu(r_arr);
            ln_axn_sub.storeu(sub_arr);
            for (std::size_t i = 0; i < W; ++i) {
                const float xi = x_arr[i];
                if (std::isfinite(xi) && xi < 0.0f && xi >= -C::lgamma_max_x && std::trunc(xi) != xi) {
                    const float axn = -xi;
                    r_arr[i] = (axn < std::numeric_limits<float>::min())
                        ? sub_arr[i]
                        : detail::lgamma_neg_refl_f32_scalar(xi);
                }
            }
            res = SimdVec<float>::loadu(r_arr);
            (void)sub_neg;
        } else {
            const V xn = select(neg_mask, x, V(-0.5));
            const V axn = -xn;
            const auto sub_neg = axn < V(std::numeric_limits<double>::min());
            const V axn_safe = select(sub_neg, V(0.5), axn);
            const DoubleFloat<double> s_df = detail::sinpi_abs_df(axn_safe);
            const DoubleFloat<double> ln_s = log_df(s_df.hi);
            const DoubleFloat<double> ln_s_corr = df_add(ln_s, df_div(DoubleFloat<double>{s_df.lo, zero}, s_df));
            const DoubleFloat<double> ln_pi{V(C::ln_pi_hi), V(C::ln_pi_lo)};
            // Use identity ln(axn) + lgamma(axn) = lgamma(axn + 1) in full ~104-bit precision.
            const DoubleFloat<double> lg_axn1 = detail::lgamma_pos_high_df(two_sum(axn_safe, one));
            const DoubleFloat<double> refl = df_sub(df_sub(ln_pi, ln_s_corr), lg_axn1);
            const V refl_res = select(sub_neg, -df_to_vec(log_df(axn)), df_to_vec(refl));
            res = select(neg_mask, refl_res, res);
        }
    }

    res = select(x_is_root, zero, res);
    res = select(x_ovf || x_neg_int || x_zero || x_inf, inf, res);
    res = select(x_nan, x, res);
    return res;
}

template<typename T>
KEISAN_NOINLINE inline SimdVec<T> tgamma_cold(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = detail::SpecialConstants<T>;
    const V zero(T{0});
    const V one(T{1});
    const V inf(std::numeric_limits<T>::infinity());
    const V qnan(std::numeric_limits<T>::quiet_NaN());

    const auto x_nan = is_nan(x);
    const auto x_inf = is_inf(x);
    const auto x_zero = is_zero(x);
    const auto x_neg = is_neg_sign(x) && !x_zero;
    const auto x_neg_int = x_neg && is_int(x);
    const auto x_ovf = !x_neg && (x > V(C::tgamma_max_x));
    const auto x_neg_unf = x_neg && (x < V(C::tgamma_neg_zero_x));
    const auto special = x_nan || x_inf || x_zero || x_neg_int || x_ovf || x_neg_unf;

    const auto pos_mask = !x_neg && !special;
    const V x_pos_safe = select(pos_mask, x, one);
    V res = detail::tgamma_pos_finite(x_pos_safe);

    const auto neg_mask = x_neg && !special;
    if (any_of(neg_mask)) {
        const V xn = select(neg_mask, x, V(T{-0.5}));
        const V axn = -xn;
        const auto neg_tiny = axn < V(C::tgamma_tiny_x);
        const auto res_is_neg = detail::tgamma_neg_is_negative(xn);
        const V axn_nt = select(neg_tiny, V(T{0.5}), axn);

        const auto neg_df_mask = neg_mask && !neg_tiny && (xn < V(C::tgamma_neg_df_cutoff));
        const V axn_mod = select(neg_mask && !neg_tiny && !neg_df_mask, axn_nt, one);
        const DoubleFloat<T> lg_axn_mod = detail::lgamma_pos_df(axn_mod);
        const DoubleFloat<T> s_df_mod = detail::sinpi_abs_df(axn_nt);
        const DoubleFloat<T> ln_pi_mod{V(C::ln_pi_hi), V(C::ln_pi_lo)};
        const DoubleFloat<T> ln_s_mod = df_add(log_df(s_df_mod.hi), df_div(DoubleFloat<T>{s_df_mod.lo, zero}, s_df_mod));
        const DoubleFloat<T> ln_axn_mod = log_df(axn_mod);
        const DoubleFloat<T> log_mag_mod = df_sub(df_sub(df_sub(ln_pi_mod, ln_s_mod), ln_axn_mod), lg_axn_mod);
        const V mag_mod = detail::exp_df_mul(log_mag_mod, one);

        V mag = mag_mod;
        if (any_of(neg_df_mask)) {
            const V xn_df = select(neg_df_mask, xn, V(C::tgamma_neg_df_cutoff));
            const V axn_df = -xn_df;
            const DoubleFloat<T> s_df = detail::sinpi_abs_df(axn_df);
            const DoubleFloat<T> ln_pi{V(C::ln_pi_hi), V(C::ln_pi_lo)};
            const DoubleFloat<T> ln_s = df_add(log_df(s_df.hi), df_div(DoubleFloat<T>{s_df.lo, zero}, s_df));
            const DoubleFloat<T> ln_axn = log_df(axn_df);
            const DoubleFloat<T> lg_axn = detail::lgamma_stirling_df(axn_df);
            const DoubleFloat<T> log_mag = df_sub(df_sub(df_sub(ln_pi, ln_s), ln_axn), lg_axn);
            const V mag_df = detail::exp_df_mul(log_mag, one);
            mag = select(neg_df_mask, mag_df, mag);
        }

        V neg_res = select(res_is_neg, -mag, mag);
        neg_res = select(neg_tiny, one / select(neg_tiny, xn, V(T{-0.5})), neg_res);
        res = select(neg_mask, neg_res, res);
    }

    if (any_of(x_neg_unf)) {
        const V z_sign = select(detail::tgamma_neg_is_negative(x), -zero, zero);
        res = select(x_neg_unf, z_sign, res);
    }
    res = select(x_ovf, inf, res);
    res = select(x_zero, copysign(inf, x), res);
    res = select(x_neg_int, qnan, res);
    res = select(x_inf, select(x_neg, qnan, inf), res);
    res = select(x_nan, x, res);
    return res;
}

} // namespace detail

template<typename T>
    requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> erf(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = detail::SpecialConstants<T>;
    const V zero(T{0});
    const V one(T{1});
    const V ax = abs(x);

    const auto is_small = ax < V(T{0.75});
    const auto is_sat = ax >= V(C::erf_sat);

    // Small region [0, 0.75): ax * (2/sqrt(pi) + ax^2 * P(ax^2)) in compensated precision.
    const V ax_small = select(is_small, ax, zero);
    const V small_res = detail::erf_small_eval(ax_small);

    // Tail region [0.75, erf_sat):
    //   float:  division-free erfcx(ax) deg 12 + exp_fast_normal(-ax^2)
    //   double: plain (ax+3)*erfcx(ax) deg 18 + exp_fast_normal(-z.hi) with z.lo compensation
    // Guard ax_tail against NaN (both is_small and is_sat are false for NaN) to avoid UB in portable pow2i.
    const auto in_tail = (ax >= V(T{0.75})) && (ax < V(C::erf_sat));
    const V ax_tail = select(in_tail, ax, one);
    V e_tail, g_tail;
    if constexpr (std::is_same_v<T, float>) {
        e_tail = math_detail::exp_fast_normal(-(ax_tail * ax_tail));
        const V u = fma_op(ax_tail, V(C::erf_df_f32_scale), V(C::erf_df_f32_bias));
        g_tail = estrin(u, C::erf_df_f32_p);
    } else {
        const DoubleFloat<double> z = two_sqr(ax_tail);
        e_tail = math_detail::exp_fast_normal(-z.hi);
        const DoubleFloat<double> xp3 = two_sum(ax_tail, V(3.0));
        const V t = one / xp3.hi;
        const V t_lo = (fnma_op(t, xp3.hi, one) - t * xp3.lo) * t;
        const V u = fma_op(t, V(8.0), V(-1.5));
        const V p_u = estrin(u, C::erf_tail_f64_p);
        const V g_raw = p_u * t;
        // Compensate t_lo (and z.lo from two_sqr) so erf_f64 holds <= 1 ULP across x86 and ARM64.
        g_tail = fma_op(p_u, t_lo, fnma_op(g_raw, z.lo, g_raw));
    }
    const V tail_res = fnma_op(e_tail, g_tail, one);

    V res = select(is_small, small_res, tail_res);
    res = select(is_sat, one, res);
    // Preserves erf(±0) = ±0 and erf(±Inf) = ±1; restore NaN payload quietly.
    res = copysign_pos(res, x);
    if (!all_of(is_finite(x))) {
        res = select(is_nan(x), x, res);
    }
    return res;
}

template<typename T>
    requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> erfc(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = detail::SpecialConstants<T>;
    const V zero(T{0});
    const V one(T{1});
    const V two(T{2});
    const V ax = abs(x);

    if (!all_of(is_finite(x) && (ax <= V(C::erfcx_fast_max)))) {
        return detail::erfc_cold(x);
    }

    const auto neg = is_neg_sign(x);
    const auto is_small = ax < V(T{0.75});

    const V ax_small = select(is_small, ax, zero);
    const V erf_small = detail::erf_small_eval(ax_small);
    const V small_res = select(neg, one + erf_small, one - erf_small);

    const V ax_tail = select(is_small, one, ax);
    const DoubleFloat<T> z = two_sqr(ax_tail);
    V pos_tail;
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
    if constexpr (std::is_same_v<T, float>) {
        const V g = detail::erfcx_f32_rat_avx512(ax_tail);
        pos_tail = detail::exp_neg_z_mul_normal(z, g, zero);
    } else {
        const DoubleFloat<double> g = detail::erfcx_fast_df(ax_tail);
        pos_tail = detail::exp_neg_z_mul_normal(z, g.hi, g.lo);
    }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__) && !defined(__AVX512F__)
    if constexpr (std::is_same_v<T, float>) {
        const V g = detail::erfcx_f32_rat_avx2(ax_tail);
        pos_tail = detail::exp_neg_z_mul_normal(z, g, zero);
    } else {
        const DoubleFloat<double> g = detail::erfcx_fast_df(ax_tail);
        pos_tail = detail::exp_neg_z_mul_normal(z, g.hi, g.lo);
    }
#elif !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && defined(KEISAN_HAS_NEON)
    if constexpr (std::is_same_v<T, float>) {
        const V g = detail::erfcx_f32_rat_neon(ax_tail);
        pos_tail = detail::exp_neg_z_mul_normal(z, g, zero);
    } else {
        const DoubleFloat<double> g = detail::erfcx_fast_df(ax_tail);
        pos_tail = detail::exp_neg_z_mul_normal(z, g.hi, g.lo);
    }
#else
    const DoubleFloat<T> g = detail::erfcx_fast_df(ax_tail);
    pos_tail = detail::exp_neg_z_mul_normal(z, g.hi, g.lo);
#endif
    const V tail_res = select(neg, two - pos_tail, pos_tail);

    return select(is_small, small_res, tail_res);
}

// Thread-safe lgamma(x) (no global signgam state).
// Negative integer poles and ±0 return +Inf; roots at x=1 and x=2 return +0.
template<typename T>
    requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> lgamma(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = detail::SpecialConstants<T>;
    constexpr T kCut = C::stirling_fast_cutoff;
    if (!all_of((x >= V(C::lgamma_fast_min)) && (x <= V(C::lgamma_big_x)))) {
        return detail::lgamma_cold(x);
    }

#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
    if constexpr (std::is_same_v<T, float>) {
        return detail::lgamma_f32_avx512(x);
    }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__) && !defined(__AVX512F__)
    if constexpr (std::is_same_v<T, float>) {
        return detail::lgamma_f32_avx2(x);
    }
#elif !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && defined(KEISAN_HAS_NEON)
    if constexpr (std::is_same_v<T, float>) {
        return detail::lgamma_f32_neon(x);
    }
#endif

    const V zero(T{0});
    const auto need = x < V(kCut);
    // For all lanes with need, kCut >= x so quick_two_sum(kCut, x) is exact; for !need shift=0 is exact.
    const DoubleFloat<T> w = quick_two_sum(select(need, V(kCut), zero), x);
    V res;
    if (any_of(need)) {
        const DoubleFloat<T> prod = detail::shift_prod_df(x, need);
        res = detail::lgamma_shifted_batched_df(w, prod);
    } else {
        res = df_to_vec(detail::lgamma_stirling_fast_df(w));
    }

    // Unified root guard [0.90, 1.10] u [1.90, 2.10], matching native lgamma_f32_* paths.
    const auto near1 = (x >= V(T{0.90})) && (x <= V(T{1.10}));
    const auto near2 = (x >= V(T{1.90})) && (x <= V(T{2.10}));
    if (any_of(near1 || near2)) {
        const V one(T{1});
        const V two(T{2});
        const V t1 = select(near1, x - one, zero);
        const V r1 = df_to_vec(df_mul(detail::lgamma1_eval_df(t1), t1));
        const V t2 = select(near2, x - two, zero);
        const V q2 = estrin(t2, C::lgamma2_q);
        const DoubleFloat<T> c0{V(C::one_minus_euler_hi), V(C::one_minus_euler_lo)};
        const DoubleFloat<T> p2 = df_add(c0, t2 * (q2 + V(C::lgamma2_q0_lo)));
        const V r2 = df_to_vec(df_mul(p2, t2));
        res = select(near1, r1, select(near2, r2, res));
        res = select((x == one) || (x == two), zero, res);
    }
    return res;
}

template<typename T>
    requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
[[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> tgamma(const SimdVec<T>& x) noexcept {
    using V = SimdVec<T>;
    using C = detail::SpecialConstants<T>;
    constexpr T kCut = C::stirling_fast_cutoff;
    if (!all_of((x >= V(C::tgamma_fast_min)) && (x <= V(C::tgamma_fast_max)))) {
        return detail::tgamma_cold(x);
    }

    const V zero(T{0});
    const V one(T{1});
    const auto need = x < V(kCut);
    const DoubleFloat<T> w = two_sum(x, select(need, V(kCut), zero));
    const DoubleFloat<T> st = detail::lgamma_stirling_fast_df(w);
    const DoubleFloat<T> prod = any_of(need)
        ? detail::shift_prod_df(x, need)
        : DoubleFloat<T>{one, zero};
    return detail::exp_df_normal_div(st, prod);
}

} // namespace keisan::simd
