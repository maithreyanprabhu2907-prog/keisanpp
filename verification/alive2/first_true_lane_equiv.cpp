// Alive2 LLVM-IR equivalence target for first_true_lane bitmask + count-trailing-zeros logic
// (NEON little-endian narrowing, NEON big-endian weighted bitmask, generic std::simd bitmask,
// and live ksimd AVX2 float/double SimdMask::first_true_lane) vs scalar lane-by-lane reference.
#include <bit>
#include <cstddef>
#include <cstdint>
#include "keisan/ksimd.hpp"

// 1. NEON little-endian double (2 x uint64_t): vtstq_u64 + vmovn_u64 pack + countr_zero >> 5
extern "C" std::size_t src_first_true_neon_f64(std::uint64_t m0, std::uint64_t m1) noexcept {
    if (m0 != 0) return 0;
    if (m1 != 0) return 1;
    return 2;
}

extern "C" std::size_t tgt_first_true_neon_f64(std::uint64_t m0, std::uint64_t m1) noexcept {
    const std::uint64_t nz0 = (m0 != 0) ? ~std::uint64_t{0} : std::uint64_t{0};
    const std::uint64_t nz1 = (m1 != 0) ? ~std::uint64_t{0} : std::uint64_t{0};
    const std::uint64_t bits = static_cast<std::uint64_t>(static_cast<std::uint32_t>(nz0)) |
                               (static_cast<std::uint64_t>(static_cast<std::uint32_t>(nz1)) << 32);
    return bits ? (static_cast<std::size_t>(std::countr_zero(bits)) >> 5) : std::size_t{2};
}

// 2. NEON little-endian float (4 x uint32_t): vtstq_u32 + vmovn_u32 pack + countr_zero >> 4
extern "C" std::size_t src_first_true_neon_f32(
    std::uint32_t m0, std::uint32_t m1, std::uint32_t m2, std::uint32_t m3
) noexcept {
    if (m0 != 0) return 0;
    if (m1 != 0) return 1;
    if (m2 != 0) return 2;
    if (m3 != 0) return 3;
    return 4;
}

extern "C" std::size_t tgt_first_true_neon_f32(
    std::uint32_t m0, std::uint32_t m1, std::uint32_t m2, std::uint32_t m3
) noexcept {
    const std::uint32_t nz0 = (m0 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const std::uint32_t nz1 = (m1 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const std::uint32_t nz2 = (m2 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const std::uint32_t nz3 = (m3 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const std::uint64_t bits =
        static_cast<std::uint64_t>(static_cast<std::uint16_t>(nz0)) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(nz1)) << 16) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(nz2)) << 32) |
        (static_cast<std::uint64_t>(static_cast<std::uint16_t>(nz3)) << 48);
    return bits ? (static_cast<std::size_t>(std::countr_zero(bits)) >> 4) : std::size_t{4};
}

// 3. NEON big-endian double (2 x uint64_t): vtstq_u64 + vmovn_u64 + weighted vaddv_u32 + countr_zero
extern "C" std::size_t src_first_true_neon_be_f64(std::uint64_t m0, std::uint64_t m1) noexcept {
    if (m0 != 0) return 0;
    if (m1 != 0) return 1;
    return 2;
}

extern "C" std::size_t tgt_first_true_neon_be_f64(std::uint64_t m0, std::uint64_t m1) noexcept {
    const std::uint32_t nz0 = (m0 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const std::uint32_t nz1 = (m1 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const unsigned mask = (nz0 & 1U) + (nz1 & 2U);
    return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : std::size_t{2};
}

// 4. NEON big-endian float (4 x uint32_t): vtstq_u32 + weighted vaddvq_u32 + countr_zero
extern "C" std::size_t src_first_true_neon_be_f32(
    std::uint32_t m0, std::uint32_t m1, std::uint32_t m2, std::uint32_t m3
) noexcept {
    if (m0 != 0) return 0;
    if (m1 != 0) return 1;
    if (m2 != 0) return 2;
    if (m3 != 0) return 3;
    return 4;
}

extern "C" std::size_t tgt_first_true_neon_be_f32(
    std::uint32_t m0, std::uint32_t m1, std::uint32_t m2, std::uint32_t m3
) noexcept {
    const std::uint32_t nz0 = (m0 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const std::uint32_t nz1 = (m1 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const std::uint32_t nz2 = (m2 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const std::uint32_t nz3 = (m3 != 0) ? ~std::uint32_t{0} : std::uint32_t{0};
    const unsigned mask = (nz0 & 1U) + (nz1 & 2U) + (nz2 & 4U) + (nz3 & 8U);
    return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : std::size_t{4};
}

// 5. Generic std::simd bitmask + countr_zero (width 4 and width 8)
extern "C" std::size_t src_first_true_bitmask_w4(bool b0, bool b1, bool b2, bool b3) noexcept {
    if (b0) return 0;
    if (b1) return 1;
    if (b2) return 2;
    if (b3) return 3;
    return 4;
}

extern "C" std::size_t tgt_first_true_bitmask_w4(bool b0, bool b1, bool b2, bool b3) noexcept {
    const unsigned long long bits =
        (b0 ? 1ULL : 0ULL) | (b1 ? 2ULL : 0ULL) | (b2 ? 4ULL : 0ULL) | (b3 ? 8ULL : 0ULL);
    return bits ? static_cast<std::size_t>(std::countr_zero(bits)) : std::size_t{4};
}

extern "C" std::size_t src_first_true_bitmask_w8(
    bool b0, bool b1, bool b2, bool b3, bool b4, bool b5, bool b6, bool b7
) noexcept {
    if (b0) return 0;
    if (b1) return 1;
    if (b2) return 2;
    if (b3) return 3;
    if (b4) return 4;
    if (b5) return 5;
    if (b6) return 6;
    if (b7) return 7;
    return 8;
}

extern "C" std::size_t tgt_first_true_bitmask_w8(
    bool b0, bool b1, bool b2, bool b3, bool b4, bool b5, bool b6, bool b7
) noexcept {
    const unsigned long long bits =
        (b0 ? 1ULL : 0ULL) | (b1 ? 2ULL : 0ULL) | (b2 ? 4ULL : 0ULL) | (b3 ? 8ULL : 0ULL) |
        (b4 ? 16ULL : 0ULL) | (b5 ? 32ULL : 0ULL) | (b6 ? 64ULL : 0ULL) | (b7 ? 128ULL : 0ULL);
    return bits ? static_cast<std::size_t>(std::countr_zero(bits)) : std::size_t{8};
}

// 6. Live ksimd AVX2 SimdMask::first_true_lane (<4 x double> and <8 x float>)
extern "C" std::size_t src_first_true_ksimd_f64x4(
    double d0, double d1, double d2, double d3
) noexcept {
    if (d0 > 0.0) return 0;
    if (d1 > 0.0) return 1;
    if (d2 > 0.0) return 2;
    if (d3 > 0.0) return 3;
    return 4;
}

extern "C" std::size_t tgt_first_true_ksimd_f64x4(
    double d0, double d1, double d2, double d3
) noexcept {
    using V = keisan::simd::SimdVec<double>;
    const double d[4] = {d0, d1, d2, d3};
    const auto mask = V::loadu(d) > V(0.0);
    return keisan::simd::first_true_lane(mask);
}

extern "C" std::size_t src_first_true_ksimd_f32x8(
    float d0, float d1, float d2, float d3,
    float d4, float d5, float d6, float d7
) noexcept {
    if (d0 > 0.0f) return 0;
    if (d1 > 0.0f) return 1;
    if (d2 > 0.0f) return 2;
    if (d3 > 0.0f) return 3;
    if (d4 > 0.0f) return 4;
    if (d5 > 0.0f) return 5;
    if (d6 > 0.0f) return 6;
    if (d7 > 0.0f) return 7;
    return 8;
}

extern "C" std::size_t tgt_first_true_ksimd_f32x8(
    float d0, float d1, float d2, float d3,
    float d4, float d5, float d6, float d7
) noexcept {
    using V = keisan::simd::SimdVec<float>;
    const float d[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const auto mask = V::loadu(d) > V(0.0f);
    return keisan::simd::first_true_lane(mask);
}
