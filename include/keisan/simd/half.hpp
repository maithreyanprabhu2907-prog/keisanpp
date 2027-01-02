#pragma once

// keisan/simd/half.hpp - C++20-compatible float16_t & bfloat16_t storage + bulk conversion
//
// Phase 1 per ADR 0002: compact 16-bit IEEE-754 storage (no C++23 <stdfloat> required)
// and exact round-to-nearest-even bulk conversion to/from float32 handling NaN, ±Inf,
// ±0, and subnormals.

#include "../config/platform.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>

namespace keisan::simd {

    namespace detail_half {

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::uint16_t f32_to_f16_bits(float f) noexcept {
            const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
            const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000U);
            const std::int32_t exp = static_cast<std::int32_t>((u >> 23) & 0xFFU);
            const std::uint32_t mant = u & 0x007FFFFFU;

            if (exp == 0xFF) {
                if (mant == 0U) {
                    return static_cast<std::uint16_t>(sign | 0x7C00U);
                }
                // Preserve sign & high payload bits; force quiet bit (bit 9) so sNaN never turns into Inf.
                return static_cast<std::uint16_t>(sign | 0x7E00U | static_cast<std::uint16_t>(mant >> 13));
            }
            if (exp > 142) {
                return static_cast<std::uint16_t>(sign | 0x7C00U);
            }
            if (exp >= 113) {
                const std::uint32_t h_exp = static_cast<std::uint32_t>(exp - 112);
                std::uint32_t half_val = (h_exp << 10) | (mant >> 13);
                const std::uint32_t rem = mant & 0x1FFFU;
                if (rem > 0x1000U || (rem == 0x1000U && (half_val & 1U) != 0U)) {
                    ++half_val; // Carry from 0x7BFF naturally produces 0x7C00 (+Inf).
                }
                return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(half_val));
            }
            if (exp >= 102) {
                // Subnormal f16 range: unbiased exponent in [-25, -15].
                const std::uint32_t shift = static_cast<std::uint32_t>(126 - exp); // [14, 24]
                const std::uint32_t sig = mant | 0x00800000U;
                const std::uint32_t mask = (std::uint32_t{1} << shift) - 1U;
                const std::uint32_t halfway = std::uint32_t{1} << (shift - 1U);
                const std::uint32_t rem = sig & mask;
                std::uint32_t q = sig >> shift;
                if (rem > halfway || (rem == halfway && (q & 1U) != 0U)) {
                    ++q; // Carry from max subnormal (0x03FF) naturally produces min normal (0x0400).
                }
                return static_cast<std::uint16_t>(sign | static_cast<std::uint16_t>(q));
            }
            // |f| < 2^-25 (including f32 ±0 and subnormals): rounds to signed zero.
            return sign;
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr float f16_bits_to_f32(std::uint16_t h) noexcept {
            const std::uint32_t sign = (static_cast<std::uint32_t>(h) & 0x8000U) << 16;
            const std::uint32_t exp = (static_cast<std::uint32_t>(h) >> 10) & 0x1FU;
            const std::uint32_t mant = static_cast<std::uint32_t>(h) & 0x03FFU;

            if (exp == 0U) {
                if (mant == 0U) {
                    return std::bit_cast<float>(sign);
                }
                const int lz = std::countl_zero(mant); // mant in [1, 1023] => lz in [22, 31]
                const std::uint32_t shift = static_cast<std::uint32_t>(lz - 8);
                const std::uint32_t f_exp = static_cast<std::uint32_t>(134 - lz);
                const std::uint32_t f_mant = (mant << shift) & 0x007FFFFFU;
                return std::bit_cast<float>(sign | (f_exp << 23) | f_mant);
            }
            if (exp == 0x1FU) {
                if (mant == 0U) {
                    return std::bit_cast<float>(sign | 0x7F800000U);
                }
                return std::bit_cast<float>(sign | 0x7FC00000U | (mant << 13));
            }
            const std::uint32_t f_exp = exp + 112U;
            return std::bit_cast<float>(sign | (f_exp << 23) | (mant << 13));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::uint16_t f32_to_bf16_bits(float f) noexcept {
            const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
            if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
                // NaN: preserve sign & high payload bits; force quiet bit so sNaN never becomes Inf.
                return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
            }
            const std::uint32_t lsb = (u >> 16) & 1U;
            const std::uint32_t bias = 0x7FFFU + lsb;
            return static_cast<std::uint16_t>((u + bias) >> 16);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr float bf16_bits_to_f32(std::uint16_t b) noexcept {
            return std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16);
        }

    } // namespace detail_half

    struct alignas(2) float16_t {
        std::uint16_t bits{0};

        constexpr float16_t() noexcept = default;
        KEISAN_FORCE_INLINE constexpr explicit float16_t(float f) noexcept
            : bits(detail_half::f32_to_f16_bits(f)) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr float16_t from_bits(std::uint16_t raw) noexcept {
            float16_t out;
            out.bits = raw;
            return out;
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::uint16_t to_bits() const noexcept {
            return bits;
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr float to_float() const noexcept {
            return detail_half::f16_bits_to_f32(bits);
        }
        KEISAN_FORCE_INLINE constexpr explicit operator float() const noexcept {
            return to_float();
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool operator==(const float16_t& o) const noexcept {
            return to_float() == o.to_float();
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool operator!=(const float16_t& o) const noexcept {
            return to_float() != o.to_float();
        }
    };

    struct alignas(2) bfloat16_t {
        std::uint16_t bits{0};

        constexpr bfloat16_t() noexcept = default;
        KEISAN_FORCE_INLINE constexpr explicit bfloat16_t(float f) noexcept
            : bits(detail_half::f32_to_bf16_bits(f)) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr bfloat16_t from_bits(std::uint16_t raw) noexcept {
            bfloat16_t out;
            out.bits = raw;
            return out;
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::uint16_t to_bits() const noexcept {
            return bits;
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr float to_float() const noexcept {
            return detail_half::bf16_bits_to_f32(bits);
        }
        KEISAN_FORCE_INLINE constexpr explicit operator float() const noexcept {
            return to_float();
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool operator==(const bfloat16_t& o) const noexcept {
            return to_float() == o.to_float();
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool operator!=(const bfloat16_t& o) const noexcept {
            return to_float() != o.to_float();
        }
    };

    static_assert(sizeof(float16_t) == 2 && alignof(float16_t) == 2);
    static_assert(sizeof(bfloat16_t) == 2 && alignof(bfloat16_t) == 2);
    static_assert(std::is_trivially_copyable_v<float16_t> && std::is_standard_layout_v<float16_t>);
    static_assert(std::is_trivially_copyable_v<bfloat16_t> && std::is_standard_layout_v<bfloat16_t>);

    inline void f32_to_f16(const float* src, float16_t* dst, std::size_t count) noexcept {
        std::size_t i = 0;
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
        for (; i + 16 <= count; i += 16) {
            const __m512 vf = _mm512_loadu_ps(src + i);
            const __m256i vh = _mm512_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), vh);
        }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && (defined(__F16C__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__)))) && defined(__AVX__)
        for (; i + 8 <= count; i += 8) {
            const __m256 vf = _mm256_loadu_ps(src + i);
            const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), vh);
        }
#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__F16C__)
        for (; i + 4 <= count; i += 4) {
            const __m128 vf = _mm_loadu_ps(src + i);
            const __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + i), vh);
        }
#endif
        for (; i < count; ++i) {
            dst[i] = float16_t::from_bits(detail_half::f32_to_f16_bits(src[i]));
        }
    }

    inline void f16_to_f32(const float16_t* src, float* dst, std::size_t count) noexcept {
        std::size_t i = 0;
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
        for (; i + 16 <= count; i += 16) {
            const __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m512 vf = _mm512_cvtph_ps(vh);
            _mm512_storeu_ps(dst + i, vf);
        }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && (defined(__F16C__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__)))) && defined(__AVX__)
        for (; i + 8 <= count; i += 8) {
            const __m128i vh = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m256 vf = _mm256_cvtph_ps(vh);
            _mm256_storeu_ps(dst + i, vf);
        }
#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__F16C__)
        for (; i + 4 <= count; i += 4) {
            const __m128i vh = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
            const __m128 vf = _mm_cvtph_ps(vh);
            _mm_storeu_ps(dst + i, vf);
        }
#endif
        for (; i < count; ++i) {
            dst[i] = detail_half::f16_bits_to_f32(src[i].bits);
        }
    }

    inline void f32_to_bf16(const float* src, bfloat16_t* dst, std::size_t count) noexcept {
        std::size_t i = 0;
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
        const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i inf_bits = _mm256_set1_epi32(0x7F800000);
        const __m256i one = _mm256_set1_epi32(1);
        const __m256i round_base = _mm256_set1_epi32(0x7FFF);
        const __m256i qnan_bit = _mm256_set1_epi32(0x0040);
        for (; i + 8 <= count; i += 8) {
            const __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
            const __m256i is_nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, abs_mask), inf_bits);
            const __m256i shifted = _mm256_srli_epi32(u, 16);
            const __m256i lsb = _mm256_and_si256(shifted, one);
            const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(round_base, lsb)), 16);
            const __m256i qnan = _mm256_or_si256(shifted, qnan_bit);
            const __m256i res32 = _mm256_blendv_epi8(rounded, qnan, is_nan);
            const __m128i lo = _mm256_castsi256_si128(res32);
            const __m128i hi = _mm256_extracti128_si256(res32, 1);
            // Values are guaranteed to be in [0, 65535], so packus_epi32 is exact.
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), _mm_packus_epi32(lo, hi));
        }
#endif
        for (; i < count; ++i) {
            dst[i] = bfloat16_t::from_bits(detail_half::f32_to_bf16_bits(src[i]));
        }
    }

    inline void bf16_to_f32(const bfloat16_t* src, float* dst, std::size_t count) noexcept {
        std::size_t i = 0;
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
        const __m128i zero = _mm_setzero_si128();
        for (; i + 8 <= count; i += 8) {
            const __m128i hb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            const __m128i lo = _mm_unpacklo_epi16(zero, hb);
            const __m128i hi = _mm_unpackhi_epi16(zero, hb);
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(dst + i),
                _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1)
            );
        }
#elif defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
        const __m128i zero = _mm_setzero_si128();
        for (; i + 4 <= count; i += 4) {
            const __m128i hb = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i));
            const __m128i f32 = _mm_unpacklo_epi16(zero, hb);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), f32);
        }
#elif defined(KEISAN_HAS_NEON)
        for (; i + 4 <= count; i += 4) {
            const uint16x4_t hb = vld1_u16(reinterpret_cast<const std::uint16_t*>(src + i));
            const uint32x4_t f32 = vshll_n_u16(hb, 16);
            vst1q_u32(reinterpret_cast<std::uint32_t*>(dst + i), f32);
        }
#endif
        for (; i < count; ++i) {
            dst[i] = detail_half::bf16_bits_to_f32(src[i].bits);
        }
    }

    inline void f32_to_f16(std::span<const float> src, std::span<float16_t> dst) {
        KEISAN_CHECK_SIZE_EQ(src.size(), dst.size(), "keisan::simd::f32_to_f16: span size mismatch");
        f32_to_f16(src.data(), dst.data(), src.size());
    }

    inline void f16_to_f32(std::span<const float16_t> src, std::span<float> dst) {
        KEISAN_CHECK_SIZE_EQ(src.size(), dst.size(), "keisan::simd::f16_to_f32: span size mismatch");
        f16_to_f32(src.data(), dst.data(), src.size());
    }

    inline void f32_to_bf16(std::span<const float> src, std::span<bfloat16_t> dst) {
        KEISAN_CHECK_SIZE_EQ(src.size(), dst.size(), "keisan::simd::f32_to_bf16: span size mismatch");
        f32_to_bf16(src.data(), dst.data(), src.size());
    }

    inline void bf16_to_f32(std::span<const bfloat16_t> src, std::span<float> dst) {
        KEISAN_CHECK_SIZE_EQ(src.size(), dst.size(), "keisan::simd::bf16_to_f32: span size mismatch");
        bf16_to_f32(src.data(), dst.data(), src.size());
    }

} // namespace keisan::simd
