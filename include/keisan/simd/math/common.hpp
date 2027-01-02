#pragma once

// keisan/simd/math/common.hpp - Core IEEE-754 bitwise, EFT, double-double, and polynomial helpers
//
// Original C++20 implementation inspired by SLEEF (BSL-1.0) design principles:
// strictly IEEE-754 compatible, zero heap allocations, zero external dependencies,
// compatible with -fno-fast-math -ffp-contract=off and KEISAN_NO_INTRINSICS.

#include "../ops.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

// Compile-time detection of guaranteed single-rounding hardware FMA via intrinsics.
// Note: sse2.hpp and avx.hpp fall back to (a * b + c) in simd::fma when __FMA__ is absent,
// so two_prod MUST check this macro (never assume simd::fma is fused on non-FMA builds).
#if !defined(KEISAN_NO_INTRINSICS) && !defined(__SYCL_DEVICE_ONLY__) && \
    (defined(__AVX512F__) || defined(__FMA__) || \
     (defined(_MSC_VER) && defined(__AVX2__)) || \
     (defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_X86_INTRIN)) || \
     defined(KEISAN_HAS_SVE) || defined(KEISAN_HAS_RVV))
#define KEISAN_MATH_HAS_FMA 1
#else
#define KEISAN_MATH_HAS_FMA 0
#endif

namespace keisan::simd {

    template<typename T>
    using math_uint_t = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;

    template<typename T>
    using math_int_t = std::conditional_t<sizeof(T) == 4, std::int32_t, std::int64_t>;

    template<typename T>
    struct IeeeTraits;

    template<>
    struct IeeeTraits<float> {
        using uint_t = std::uint32_t;
        using int_t = std::int32_t;
        static constexpr int mant_bits = 23;
        static constexpr int exp_bits = 8;
        static constexpr int exp_bias = 127;
        static constexpr int min_normal_exp = -126;
        static constexpr int max_normal_exp = 127;
        static constexpr uint_t sign_mask = 0x80000000u;
        static constexpr uint_t abs_mask = 0x7FFFFFFFu;
        static constexpr uint_t exp_mask = 0x7F800000u;
        static constexpr uint_t mant_mask = 0x007FFFFFu;
        static constexpr uint_t one_bits = 0x3F800000u;
        static constexpr float subnorm_scale = 0x1.0p+25f;       // 2^25
        static constexpr float subnorm_unscale = 25.0f;
        static constexpr float veltkamp_split = 0x1.002p+12f;    // 2^12 + 1
        static constexpr float magic_rint = 0x1.8p+23f;          // 1.5 * 2^23
        static constexpr float max_rint = 0x1.0p+23f;            // 2^23
        static constexpr float qnan = std::numeric_limits<float>::quiet_NaN();
        static constexpr float inf = std::numeric_limits<float>::infinity();
        static constexpr float min_normal = std::numeric_limits<float>::min();
        static constexpr float max_val = std::numeric_limits<float>::max();
    };

    template<>
    struct IeeeTraits<double> {
        using uint_t = std::uint64_t;
        using int_t = std::int64_t;
        static constexpr int mant_bits = 52;
        static constexpr int exp_bits = 11;
        static constexpr int exp_bias = 1023;
        static constexpr int min_normal_exp = -1022;
        static constexpr int max_normal_exp = 1023;
        static constexpr uint_t sign_mask = 0x8000000000000000ULL;
        static constexpr uint_t abs_mask = 0x7FFFFFFFFFFFFFFFULL;
        static constexpr uint_t exp_mask = 0x7FF0000000000000ULL;
        static constexpr uint_t mant_mask = 0x000FFFFFFFFFFFFFULL;
        static constexpr uint_t one_bits = 0x3FF0000000000000ULL;
        static constexpr double subnorm_scale = 0x1.0p+54;       // 2^54
        static constexpr double subnorm_unscale = 54.0;
        static constexpr double veltkamp_split = 0x1.0000002p+27; // 2^27 + 1
        static constexpr double magic_rint = 0x1.8p+52;          // 1.5 * 2^52
        static constexpr double max_rint = 0x1.0p+52;            // 2^52
        static constexpr double qnan = std::numeric_limits<double>::quiet_NaN();
        static constexpr double inf = std::numeric_limits<double>::infinity();
        static constexpr double min_normal = std::numeric_limits<double>::min();
        static constexpr double max_val = std::numeric_limits<double>::max();
    };

    // Double-double (unevaluated sum hi + lo with |lo| <= 0.5 ulp(hi))
    template<typename T>
    struct DoubleFloat {
        SimdVec<T> hi;
        SimdVec<T> lo;
    };

    template<typename T>
    struct FrexpResult {
        SimdVec<T> m; // mantissa in [1, 2)
        SimdVec<T> k; // unbiased exponent as integer-valued float
    };

    namespace math_detail {

        // Bit-level lane storage helpers (strict-aliasing safe, zero UB, zero heap).
        template<typename T>
        KEISAN_FORCE_INLINE void vec_to_uints(const SimdVec<T>& v, math_uint_t<T>* out) noexcept {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) T tmp[W];
            v.storeu(tmp);
            for (std::size_t i = 0; i < W; ++i) {
                out[i] = std::bit_cast<math_uint_t<T>>(tmp[i]);
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> uints_to_vec(const math_uint_t<T>* in) noexcept {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) T tmp[W];
            for (std::size_t i = 0; i < W; ++i) {
                tmp[i] = std::bit_cast<T>(in[i]);
            }
            return SimdVec<T>::loadu(tmp);
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> bools_to_mask(const bool* b) noexcept {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) math_uint_t<T> bits[W];
            using U = typename IeeeTraits<T>::uint_t;
            for (std::size_t i = 0; i < W; ++i) {
                bits[i] = b[i] ? U{1} : U{0};
            }
            // Compare integer-cast floats against +0.0 without NaN payloads.
            const SimdVec<T> v = uints_to_vec<T>(bits);
            return v != SimdVec<T>(T{0});
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> make_mask_vec(bool b) noexcept {
            using U = math_uint_t<T>;
            return SimdVec<T>(std::bit_cast<T>(b ? ~U{0} : U{0}));
        }

        // Fast native bitwise ops on SimdVec<T> (reinterpret as integer bits).
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> bit_and(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<float>(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(a.v_), _mm512_castps_si512(b.v_))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<float>(_mm256_and_ps(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            return SimdVec<float>(_mm_and_ps(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<float>(vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(a.v_), vreinterpretq_u32_f32(b.v_))));
#else
            constexpr std::size_t W = SimdVec<float>::width;
            alignas(64) std::uint32_t ba[W], bb[W], bo[W];
            vec_to_uints(a, ba);
            vec_to_uints(b, bb);
            for (std::size_t i = 0; i < W; ++i) bo[i] = ba[i] & bb[i];
            return uints_to_vec<float>(bo);
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> bit_and(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<double>(_mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(a.v_), _mm512_castpd_si512(b.v_))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<double>(_mm256_and_pd(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            return SimdVec<double>(_mm_and_pd(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<double>(vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(a.v_), vreinterpretq_u64_f64(b.v_))));
#else
            constexpr std::size_t W = SimdVec<double>::width;
            alignas(64) std::uint64_t ba[W], bb[W], bo[W];
            vec_to_uints(a, ba);
            vec_to_uints(b, bb);
            for (std::size_t i = 0; i < W; ++i) bo[i] = ba[i] & bb[i];
            return uints_to_vec<double>(bo);
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> bit_or(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<float>(_mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(a.v_), _mm512_castps_si512(b.v_))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<float>(_mm256_or_ps(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            return SimdVec<float>(_mm_or_ps(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<float>(vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(a.v_), vreinterpretq_u32_f32(b.v_))));
#else
            constexpr std::size_t W = SimdVec<float>::width;
            alignas(64) std::uint32_t ba[W], bb[W], bo[W];
            vec_to_uints(a, ba);
            vec_to_uints(b, bb);
            for (std::size_t i = 0; i < W; ++i) bo[i] = ba[i] | bb[i];
            return uints_to_vec<float>(bo);
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> bit_or(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<double>(_mm512_castsi512_pd(_mm512_or_si512(_mm512_castpd_si512(a.v_), _mm512_castpd_si512(b.v_))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<double>(_mm256_or_pd(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            return SimdVec<double>(_mm_or_pd(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<double>(vreinterpretq_f64_u64(vorrq_u64(vreinterpretq_u64_f64(a.v_), vreinterpretq_u64_f64(b.v_))));
#else
            constexpr std::size_t W = SimdVec<double>::width;
            alignas(64) std::uint64_t ba[W], bb[W], bo[W];
            vec_to_uints(a, ba);
            vec_to_uints(b, bb);
            for (std::size_t i = 0; i < W; ++i) bo[i] = ba[i] | bb[i];
            return uints_to_vec<double>(bo);
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> bit_xor(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<float>(_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(a.v_), _mm512_castps_si512(b.v_))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<float>(_mm256_xor_ps(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            return SimdVec<float>(_mm_xor_ps(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<float>(vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(a.v_), vreinterpretq_u32_f32(b.v_))));
#else
            constexpr std::size_t W = SimdVec<float>::width;
            alignas(64) std::uint32_t ba[W], bb[W], bo[W];
            vec_to_uints(a, ba);
            vec_to_uints(b, bb);
            for (std::size_t i = 0; i < W; ++i) bo[i] = ba[i] ^ bb[i];
            return uints_to_vec<float>(bo);
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> bit_xor(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<double>(_mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(a.v_), _mm512_castpd_si512(b.v_))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<double>(_mm256_xor_pd(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            return SimdVec<double>(_mm_xor_pd(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<double>(vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(a.v_), vreinterpretq_u64_f64(b.v_))));
#else
            constexpr std::size_t W = SimdVec<double>::width;
            alignas(64) std::uint64_t ba[W], bb[W], bo[W];
            vec_to_uints(a, ba);
            vec_to_uints(b, bb);
            for (std::size_t i = 0; i < W; ++i) bo[i] = ba[i] ^ bb[i];
            return uints_to_vec<double>(bo);
#endif
        }

        // (~a) & b
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> bit_andnot(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<float>(_mm512_castsi512_ps(_mm512_andnot_si512(_mm512_castps_si512(a.v_), _mm512_castps_si512(b.v_))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<float>(_mm256_andnot_ps(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            return SimdVec<float>(_mm_andnot_ps(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<float>(vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(b.v_), vreinterpretq_u32_f32(a.v_))));
#else
            constexpr std::size_t W = SimdVec<float>::width;
            alignas(64) std::uint32_t ba[W], bb[W], bo[W];
            vec_to_uints(a, ba);
            vec_to_uints(b, bb);
            for (std::size_t i = 0; i < W; ++i) bo[i] = (~ba[i]) & bb[i];
            return uints_to_vec<float>(bo);
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> bit_andnot(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<double>(_mm512_castsi512_pd(_mm512_andnot_si512(_mm512_castpd_si512(a.v_), _mm512_castpd_si512(b.v_))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<double>(_mm256_andnot_pd(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            return SimdVec<double>(_mm_andnot_pd(a.v_, b.v_));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<double>(vreinterpretq_f64_u64(vbicq_u64(vreinterpretq_u64_f64(b.v_), vreinterpretq_u64_f64(a.v_))));
#else
            constexpr std::size_t W = SimdVec<double>::width;
            alignas(64) std::uint64_t ba[W], bb[W], bo[W];
            vec_to_uints(a, ba);
            vec_to_uints(b, bb);
            for (std::size_t i = 0; i < W; ++i) bo[i] = (~ba[i]) & bb[i];
            return uints_to_vec<double>(bo);
#endif
        }

        // Convert mask to all-1s / all-0s float vector (for branchless sign xor etc.)
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> mask_to_sign_bits(const SimdMask<T>& m) noexcept {
            const SimdVec<T> neg_zero(std::bit_cast<T>(IeeeTraits<T>::sign_mask));
            return select(m, neg_zero, SimdVec<T>(T{0}));
        }

        // Pure integer-mask helper from per-lane uint equality (zero FP exceptions)
        template<typename T, typename Pred>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> classify_bitwise(const SimdVec<T>& x, Pred&& pred) noexcept {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) math_uint_t<T> bits[W];
            vec_to_uints(x, bits);
            bool b[W];
            for (std::size_t i = 0; i < W; ++i) b[i] = pred(bits[i]);
            return bools_to_mask<T>(b);
        }

        // Register-only bitwise masked equality: ((bits(x) & mask) == target), zero FP exceptions.
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<float> bits_and_eq(
            const SimdVec<float>& x, std::uint32_t mask, std::uint32_t target
        ) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i xi = _mm512_castps_si512(x.v_);
            const __m512i masked = _mm512_and_si512(xi, _mm512_set1_epi32(static_cast<int>(mask)));
            return SimdMask<float>(_mm512_cmpeq_epi32_mask(masked, _mm512_set1_epi32(static_cast<int>(target))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i xi = _mm256_castps_si256(x.v_);
            const __m256i masked = _mm256_and_si256(xi, _mm256_set1_epi32(static_cast<int>(mask)));
            return SimdMask<float>(_mm256_castsi256_ps(_mm256_cmpeq_epi32(masked, _mm256_set1_epi32(static_cast<int>(target)))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            const __m128i mv = _mm_set1_epi32(static_cast<int>(mask));
            const __m128i tv = _mm_set1_epi32(static_cast<int>(target));
            const __m128i lo = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(_mm256_castps256_ps128(x.v_)), mv), tv);
            const __m128i hi = _mm_cmpeq_epi32(_mm_and_si128(_mm_castps_si128(_mm256_extractf128_ps(x.v_, 1)), mv), tv);
            return SimdMask<float>(_mm256_castsi256_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i xi = _mm_castps_si128(x.v_);
            const __m128i masked = _mm_and_si128(xi, _mm_set1_epi32(static_cast<int>(mask)));
            return SimdMask<float>(_mm_castsi128_ps(_mm_cmpeq_epi32(masked, _mm_set1_epi32(static_cast<int>(target)))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const uint32x4_t masked = vandq_u32(vreinterpretq_u32_f32(x.v_), vdupq_n_u32(mask));
            return SimdMask<float>(vceqq_u32(masked, vdupq_n_u32(target)));
#else
            return classify_bitwise(x, [mask, target](std::uint32_t b) noexcept {
                return (b & mask) == target;
            });
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<double> bits_and_eq(
            const SimdVec<double>& x, std::uint64_t mask, std::uint64_t target
        ) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i xi = _mm512_castpd_si512(x.v_);
            const __m512i masked = _mm512_and_si512(xi, _mm512_set1_epi64(static_cast<long long>(mask)));
            return SimdMask<double>(_mm512_cmpeq_epi64_mask(masked, _mm512_set1_epi64(static_cast<long long>(target))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i xi = _mm256_castpd_si256(x.v_);
            const __m256i masked = _mm256_and_si256(xi, _mm256_set1_epi64x(static_cast<long long>(mask)));
            return SimdMask<double>(_mm256_castsi256_pd(_mm256_cmpeq_epi64(masked, _mm256_set1_epi64x(static_cast<long long>(target)))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            const __m128i mv = _mm_set1_epi64x(static_cast<long long>(mask));
            const __m128i tv = _mm_set1_epi64x(static_cast<long long>(target));
            const __m128i lo = _mm_cmpeq_epi64(_mm_and_si128(_mm_castpd_si128(_mm256_castpd256_pd128(x.v_)), mv), tv);
            const __m128i hi = _mm_cmpeq_epi64(_mm_and_si128(_mm_castpd_si128(_mm256_extractf128_pd(x.v_, 1)), mv), tv);
            return SimdMask<double>(_mm256_castsi256_pd(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i xi = _mm_castpd_si128(x.v_);
            const __m128i masked = _mm_and_si128(xi, _mm_set1_epi64x(static_cast<long long>(mask)));
            const __m128i tv = _mm_set1_epi64x(static_cast<long long>(target));
#if defined(__SSE4_1__)
            return SimdMask<double>(_mm_castsi128_pd(_mm_cmpeq_epi64(masked, tv)));
#else
            const __m128i eq32 = _mm_cmpeq_epi32(masked, tv);
            const __m128i eq_hi = _mm_shuffle_epi32(eq32, _MM_SHUFFLE(2, 3, 0, 1));
            return SimdMask<double>(_mm_castsi128_pd(_mm_and_si128(eq32, eq_hi)));
#endif
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const uint64x2_t masked = vandq_u64(vreinterpretq_u64_f64(x.v_), vdupq_n_u64(mask));
            return SimdMask<double>(vceqq_u64(masked, vdupq_n_u64(target)));
#else
            return classify_bitwise(x, [mask, target](std::uint64_t b) noexcept {
                return (b & mask) == target;
            });
#endif
        }

#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX512F__) && !defined(__AVX2__) && !defined(__SSE4_2__) && \
    (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
        // SSE2 helper: signed 64-bit a > b for non-negative values (MSB == 0).
        [[nodiscard]] KEISAN_FORCE_INLINE __m128i sse2_cmpgt_u64_nonneg(__m128i a, __m128i b) noexcept {
            // Exact high-32 / low-32 comparison (with MSB of low-32 biased via XOR sign bit).
            const __m128i sign32 = _mm_set1_epi32(static_cast<int>(0x80000000u));
            const __m128i a_b = _mm_xor_si128(a, sign32);
            const __m128i b_b = _mm_xor_si128(b, sign32);
            const __m128i gt = _mm_cmpgt_epi32(a_b, b_b);
            const __m128i eq = _mm_cmpeq_epi32(a, b);
            const __m128i gt_lo_in_hi = _mm_shuffle_epi32(gt, _MM_SHUFFLE(2, 2, 0, 0));
            const __m128i hi_res = _mm_or_si128(gt, _mm_and_si128(eq, gt_lo_in_hi));
            return _mm_shuffle_epi32(hi_res, _MM_SHUFFLE(3, 3, 1, 1));
        }
#endif

        // Register-only bitwise masked greater-than: ((bits(x) & abs_mask) > target)
        // Caller guarantees both (bits(x) & abs_mask) and target have MSB == 0.
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<float> bits_abs_gt(
            const SimdVec<float>& x, std::uint32_t target
        ) noexcept {
            constexpr std::uint32_t abs_m = IeeeTraits<float>::abs_mask;
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i ab = _mm512_and_si512(_mm512_castps_si512(x.v_), _mm512_set1_epi32(static_cast<int>(abs_m)));
            return SimdMask<float>(_mm512_cmpgt_epu32_mask(ab, _mm512_set1_epi32(static_cast<int>(target))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i ab = _mm256_and_si256(_mm256_castps_si256(x.v_), _mm256_set1_epi32(static_cast<int>(abs_m)));
            return SimdMask<float>(_mm256_castsi256_ps(_mm256_cmpgt_epi32(ab, _mm256_set1_epi32(static_cast<int>(target)))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            const __m128i am = _mm_set1_epi32(static_cast<int>(abs_m));
            const __m128i tv = _mm_set1_epi32(static_cast<int>(target));
            const __m128i lo = _mm_cmpgt_epi32(_mm_and_si128(_mm_castps_si128(_mm256_castps256_ps128(x.v_)), am), tv);
            const __m128i hi = _mm_cmpgt_epi32(_mm_and_si128(_mm_castps_si128(_mm256_extractf128_ps(x.v_, 1)), am), tv);
            return SimdMask<float>(_mm256_castsi256_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i ab = _mm_and_si128(_mm_castps_si128(x.v_), _mm_set1_epi32(static_cast<int>(abs_m)));
            return SimdMask<float>(_mm_castsi128_ps(_mm_cmpgt_epi32(ab, _mm_set1_epi32(static_cast<int>(target)))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const uint32x4_t ab = vandq_u32(vreinterpretq_u32_f32(x.v_), vdupq_n_u32(abs_m));
            return SimdMask<float>(vcgtq_u32(ab, vdupq_n_u32(target)));
#else
            return classify_bitwise(x, [target](std::uint32_t b) noexcept {
                return (b & abs_m) > target;
            });
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<double> bits_abs_gt(
            const SimdVec<double>& x, std::uint64_t target
        ) noexcept {
            constexpr std::uint64_t abs_m = IeeeTraits<double>::abs_mask;
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i ab = _mm512_and_si512(_mm512_castpd_si512(x.v_), _mm512_set1_epi64(static_cast<long long>(abs_m)));
            return SimdMask<double>(_mm512_cmpgt_epu64_mask(ab, _mm512_set1_epi64(static_cast<long long>(target))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i ab = _mm256_and_si256(_mm256_castpd_si256(x.v_), _mm256_set1_epi64x(static_cast<long long>(abs_m)));
            return SimdMask<double>(_mm256_castsi256_pd(_mm256_cmpgt_epi64(ab, _mm256_set1_epi64x(static_cast<long long>(target)))));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            const __m128i am = _mm_set1_epi64x(static_cast<long long>(abs_m));
            const __m128i tv = _mm_set1_epi64x(static_cast<long long>(target));
            const __m128i lo = _mm_cmpgt_epi64(_mm_and_si128(_mm_castpd_si128(_mm256_castpd256_pd128(x.v_)), am), tv);
            const __m128i hi = _mm_cmpgt_epi64(_mm_and_si128(_mm_castpd_si128(_mm256_extractf128_pd(x.v_, 1)), am), tv);
            return SimdMask<double>(_mm256_castsi256_pd(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i ab = _mm_and_si128(_mm_castpd_si128(x.v_), _mm_set1_epi64x(static_cast<long long>(abs_m)));
            const __m128i tv = _mm_set1_epi64x(static_cast<long long>(target));
#if defined(__SSE4_2__)
            return SimdMask<double>(_mm_castsi128_pd(_mm_cmpgt_epi64(ab, tv)));
#else
            return SimdMask<double>(_mm_castsi128_pd(sse2_cmpgt_u64_nonneg(ab, tv)));
#endif
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const uint64x2_t ab = vandq_u64(vreinterpretq_u64_f64(x.v_), vdupq_n_u64(abs_m));
            return SimdMask<double>(vcgtq_u64(ab, vdupq_n_u64(target)));
#else
            return classify_bitwise(x, [target](std::uint64_t b) noexcept {
                return (b & abs_m) > target;
            });
#endif
        }

        // Register-only subnormal predicate: (0 < abs_bits) && (abs_bits < min_normal_bits).
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<float> bits_is_subnormal(const SimdVec<float>& x) noexcept {
            constexpr std::uint32_t abs_m = IeeeTraits<float>::abs_mask;
            constexpr std::uint32_t min_norm = 0x00800000u;
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i ab = _mm512_and_si512(_mm512_castps_si512(x.v_), _mm512_set1_epi32(static_cast<int>(abs_m)));
            const __mmask16 pos = _mm512_cmpgt_epu32_mask(ab, _mm512_setzero_si512());
            const __mmask16 small = _mm512_cmplt_epu32_mask(ab, _mm512_set1_epi32(static_cast<int>(min_norm)));
            return SimdMask<float>(_kand_mask16(pos, small));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i ab = _mm256_and_si256(_mm256_castps_si256(x.v_), _mm256_set1_epi32(static_cast<int>(abs_m)));
            const __m256i pos = _mm256_cmpgt_epi32(ab, _mm256_setzero_si256());
            const __m256i small = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(min_norm)), ab);
            return SimdMask<float>(_mm256_castsi256_ps(_mm256_and_si256(pos, small)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            const __m128i am = _mm_set1_epi32(static_cast<int>(abs_m));
            const __m128i mn = _mm_set1_epi32(static_cast<int>(min_norm));
            const __m128i z = _mm_setzero_si128();
            const __m128i ab_lo = _mm_and_si128(_mm_castps_si128(_mm256_castps256_ps128(x.v_)), am);
            const __m128i ab_hi = _mm_and_si128(_mm_castps_si128(_mm256_extractf128_ps(x.v_, 1)), am);
            const __m128i lo = _mm_and_si128(_mm_cmpgt_epi32(ab_lo, z), _mm_cmpgt_epi32(mn, ab_lo));
            const __m128i hi = _mm_and_si128(_mm_cmpgt_epi32(ab_hi, z), _mm_cmpgt_epi32(mn, ab_hi));
            return SimdMask<float>(_mm256_castsi256_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i ab = _mm_and_si128(_mm_castps_si128(x.v_), _mm_set1_epi32(static_cast<int>(abs_m)));
            const __m128i pos = _mm_cmpgt_epi32(ab, _mm_setzero_si128());
            const __m128i small = _mm_cmpgt_epi32(_mm_set1_epi32(static_cast<int>(min_norm)), ab);
            return SimdMask<float>(_mm_castsi128_ps(_mm_and_si128(pos, small)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const uint32x4_t ab = vandq_u32(vreinterpretq_u32_f32(x.v_), vdupq_n_u32(abs_m));
            return SimdMask<float>(vandq_u32(vcgtq_u32(ab, vdupq_n_u32(0u)), vcltq_u32(ab, vdupq_n_u32(min_norm))));
#else
            return classify_bitwise(x, [](std::uint32_t b) noexcept {
                const std::uint32_t ab = b & abs_m;
                return ab != 0u && ab < min_norm;
            });
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<double> bits_is_subnormal(const SimdVec<double>& x) noexcept {
            constexpr std::uint64_t abs_m = IeeeTraits<double>::abs_mask;
            constexpr std::uint64_t min_norm = 0x0010000000000000ULL;
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i ab = _mm512_and_si512(_mm512_castpd_si512(x.v_), _mm512_set1_epi64(static_cast<long long>(abs_m)));
            const __mmask8 pos = _mm512_cmpgt_epu64_mask(ab, _mm512_setzero_si512());
            const __mmask8 small = _mm512_cmplt_epu64_mask(ab, _mm512_set1_epi64(static_cast<long long>(min_norm)));
            return SimdMask<double>(static_cast<__mmask8>(pos & small));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i ab = _mm256_and_si256(_mm256_castpd_si256(x.v_), _mm256_set1_epi64x(static_cast<long long>(abs_m)));
            const __m256i pos = _mm256_cmpgt_epi64(ab, _mm256_setzero_si256());
            const __m256i small = _mm256_cmpgt_epi64(_mm256_set1_epi64x(static_cast<long long>(min_norm)), ab);
            return SimdMask<double>(_mm256_castsi256_pd(_mm256_and_si256(pos, small)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            const __m128i am = _mm_set1_epi64x(static_cast<long long>(abs_m));
            const __m128i mn = _mm_set1_epi64x(static_cast<long long>(min_norm));
            const __m128i z = _mm_setzero_si128();
            const __m128i ab_lo = _mm_and_si128(_mm_castpd_si128(_mm256_castpd256_pd128(x.v_)), am);
            const __m128i ab_hi = _mm_and_si128(_mm_castpd_si128(_mm256_extractf128_pd(x.v_, 1)), am);
            const __m128i lo = _mm_and_si128(_mm_cmpgt_epi64(ab_lo, z), _mm_cmpgt_epi64(mn, ab_lo));
            const __m128i hi = _mm_and_si128(_mm_cmpgt_epi64(ab_hi, z), _mm_cmpgt_epi64(mn, ab_hi));
            return SimdMask<double>(_mm256_castsi256_pd(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i ab = _mm_and_si128(_mm_castpd_si128(x.v_), _mm_set1_epi64x(static_cast<long long>(abs_m)));
            const __m128i z = _mm_setzero_si128();
            const __m128i mn = _mm_set1_epi64x(static_cast<long long>(min_norm));
#if defined(__SSE4_2__)
            const __m128i pos = _mm_cmpgt_epi64(ab, z);
            const __m128i small = _mm_cmpgt_epi64(mn, ab);
#else
            const __m128i pos = sse2_cmpgt_u64_nonneg(ab, z);
            const __m128i small = sse2_cmpgt_u64_nonneg(mn, ab);
#endif
            return SimdMask<double>(_mm_castsi128_pd(_mm_and_si128(pos, small)));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const uint64x2_t ab = vandq_u64(vreinterpretq_u64_f64(x.v_), vdupq_n_u64(abs_m));
            return SimdMask<double>(vandq_u64(vcgtq_u64(ab, vdupq_n_u64(0ULL)), vcltq_u64(ab, vdupq_n_u64(min_norm))));
#else
            return classify_bitwise(x, [](std::uint64_t b) noexcept {
                const std::uint64_t ab = b & abs_m;
                return ab != 0ULL && ab < min_norm;
            });
#endif
        }

        // Rounding-mode-independent IEEE-754 bitwise RNE (rint) and RTZ (trunc).
        // Preserves -0.0, +/-Inf, and NaN payloads; raises zero FP exceptions.
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> bitwise_rint(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            using U = typename Tr::uint_t;
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) U bits[W];
            vec_to_uints(x, bits);
            for (std::size_t i = 0; i < W; ++i) {
                const U u = bits[i];
                const U sign = u & Tr::sign_mask;
                const U mag = u & Tr::abs_mask;
                const int exp = static_cast<int>(mag >> Tr::mant_bits) - Tr::exp_bias;
                if (exp >= Tr::mant_bits) {
                    continue;
                }
                if (exp < -1) {
                    bits[i] = sign;
                } else if (exp == -1) {
                    constexpr U half_bits = static_cast<U>(Tr::exp_bias - 1) << Tr::mant_bits;
                    bits[i] = (mag > half_bits) ? (sign | Tr::one_bits) : sign;
                } else {
                    const int frac_bits = Tr::mant_bits - exp;
                    const U half = U{1} << (frac_bits - 1);
                    const U inc = U{1} << frac_bits;
                    const U frac_mask = inc - U{1};
                    const U frac = u & frac_mask;
                    const U trunc_u = u & ~frac_mask;
                    const bool round_up = (frac > half) || ((frac == half) && ((trunc_u & inc) != U{0}));
                    bits[i] = round_up ? (trunc_u + inc) : trunc_u;
                }
            }
            return uints_to_vec<T>(bits);
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> bitwise_trunc(const SimdVec<T>& x) noexcept {
            using Tr = IeeeTraits<T>;
            using U = typename Tr::uint_t;
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) U bits[W];
            vec_to_uints(x, bits);
            for (std::size_t i = 0; i < W; ++i) {
                const U u = bits[i];
                const U mag = u & Tr::abs_mask;
                const int exp = static_cast<int>(mag >> Tr::mant_bits) - Tr::exp_bias;
                if (exp >= Tr::mant_bits) {
                    continue;
                }
                if (exp < 0) {
                    bits[i] = u & Tr::sign_mask;
                } else {
                    const int frac_bits = Tr::mant_bits - exp;
                    const U frac_mask = (U{1} << frac_bits) - U{1};
                    bits[i] = u & ~frac_mask;
                }
            }
            return uints_to_vec<T>(bits);
        }

        // Round-to-odd helper for Boldo-Melquiond exact 3-term sum:
        // Given (hi, lo) with |lo| <= 0.5 ulp(hi), returns hi adjusted by 1 ulp toward lo
        // when lo != 0, hi != 0, and hi has an even significand LSB.
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> round_to_odd(
            const SimdVec<T>& hi, const SimdVec<T>& lo
        ) noexcept {
            using Tr = IeeeTraits<T>;
            using U = typename Tr::uint_t;
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) U hb[W], lb[W];
            vec_to_uints(hi, hb);
            vec_to_uints(lo, lb);
            for (std::size_t i = 0; i < W; ++i) {
                const U lmag = lb[i] & Tr::abs_mask;
                const U hmag = hb[i] & Tr::abs_mask;
                if (lmag != U{0} && hmag != U{0} && ((hb[i] & U{1}) == U{0})) {
                    const bool same_sign = ((hb[i] ^ lb[i]) & Tr::sign_mask) == U{0};
                    hb[i] = same_sign ? (hb[i] + U{1}) : (hb[i] - U{1});
                }
            }
            return uints_to_vec<T>(hb);
        }

        template<typename T>
        [[nodiscard]] KEISAN_NOINLINE SimdVec<T> fma_scalar_exact(
            const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c
        ) noexcept {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) T ba[W], bb[W], bc[W], bo[W];
            a.storeu(ba);
            b.storeu(bb);
            c.storeu(bc);
            for (std::size_t i = 0; i < W; ++i) {
                bo[i] = std::fma(ba[i], bb[i], bc[i]);
            }
            return SimdVec<T>::loadu(bo);
        }

    } // namespace math_detail

    // =========================================================================
    // Mask helpers
    // =========================================================================

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE bool all_of(const SimdMask<T>& m) noexcept {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
        if constexpr (std::is_same_v<T, float>) {
            return static_cast<unsigned>(m.m_) == 0xFFFFU;
        } else if constexpr (std::is_same_v<T, double>) {
            return static_cast<unsigned>(m.m_) == 0xFFU;
        } else {
            return !any_of(!m);
        }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__) && !defined(__AVX512F__)
        if constexpr (std::is_same_v<T, float>) {
            return _mm256_movemask_ps(m.m_) == 0xFF;
        } else if constexpr (std::is_same_v<T, double>) {
            return _mm256_movemask_pd(m.m_) == 0xF;
        } else {
            return !any_of(!m);
        }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)) && !defined(__AVX512F__)
        if constexpr (std::is_same_v<T, float>) {
            return _mm_movemask_ps(m.m_) == 0xF;
        } else if constexpr (std::is_same_v<T, double>) {
            return _mm_movemask_pd(m.m_) == 0x3;
        } else {
            return !any_of(!m);
        }
#elif !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && defined(KEISAN_HAS_NEON)
        if constexpr (std::is_same_v<T, float>) {
            return vminvq_u32(m.m_) != 0U;
        } else if constexpr (std::is_same_v<T, double>) {
            return vminvq_u32(vreinterpretq_u32_u64(m.m_)) != 0U;
        } else {
            return !any_of(!m);
        }
#else
        return !any_of(!m);
#endif
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE bool none_of(const SimdMask<T>& m) noexcept {
        return !any_of(m);
    }

    // =========================================================================
    // Bitwise sign helpers (0 ULP exact, preserve NaN payloads and ±0.0)
    // =========================================================================

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> copysign(const SimdVec<T>& mag, const SimdVec<T>& sgn) noexcept {
        const SimdVec<T> smask(std::bit_cast<T>(IeeeTraits<T>::sign_mask));
        return math_detail::bit_or(math_detail::bit_andnot(smask, mag), math_detail::bit_and(smask, sgn));
    }

    // Faster copysign when caller guarantees mag is non-negative (+0.0 sign bit = 0).
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> copysign_pos(const SimdVec<T>& mag, const SimdVec<T>& sgn) noexcept {
        const SimdVec<T> smask(std::bit_cast<T>(IeeeTraits<T>::sign_mask));
        return math_detail::bit_or(mag, math_detail::bit_and(smask, sgn));
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sign_bit(const SimdVec<T>& x) noexcept {
        const SimdVec<T> smask(std::bit_cast<T>(IeeeTraits<T>::sign_mask));
        return math_detail::bit_and(x, smask);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> xor_sign(const SimdVec<T>& x, const SimdVec<T>& sgn) noexcept {
        return math_detail::bit_xor(x, sign_bit(sgn));
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> set_sign_if(const SimdMask<T>& m, const SimdVec<T>& x) noexcept {
        return math_detail::bit_xor(x, math_detail::mask_to_sign_bits(m));
    }

    // =========================================================================
    // IEEE-754 classification (pure bitwise, quiet — never raises FE_INVALID)
    // =========================================================================

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> is_nan(const SimdVec<T>& x) noexcept {
        return math_detail::bits_abs_gt(x, IeeeTraits<T>::exp_mask);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> is_inf(const SimdVec<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        return math_detail::bits_and_eq(x, Tr::abs_mask, Tr::exp_mask);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> is_finite(const SimdVec<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        return !math_detail::bits_and_eq(x, Tr::exp_mask, Tr::exp_mask);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> is_subnormal(const SimdVec<T>& x) noexcept {
        return math_detail::bits_is_subnormal(x);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> is_zero(const SimdVec<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        return math_detail::bits_and_eq(x, Tr::abs_mask, 0);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> is_neg_sign(const SimdVec<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        return !math_detail::bits_and_eq(x, Tr::sign_mask, 0);
    }

    // =========================================================================
    // Rounding helpers (rint: round-to-nearest-even, trunc, floor)
    // =========================================================================

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> rint(const SimdVec<T>& x) noexcept {
        if constexpr (std::is_same_v<T, float>) {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<float>(_mm512_roundscale_ps(x.v_, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<float>(_mm256_round_ps(x.v_, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__SSE4_1__)
            return SimdVec<float>(_mm_round_ps(x.v_, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<float>(vrndnq_f32(x.v_));
#else
            return math_detail::bitwise_rint(x);
#endif
        } else {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<double>(_mm512_roundscale_pd(x.v_, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<double>(_mm256_round_pd(x.v_, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__SSE4_1__)
            return SimdVec<double>(_mm_round_pd(x.v_, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<double>(vrndnq_f64(x.v_));
#else
            return math_detail::bitwise_rint(x);
#endif
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> trunc(const SimdVec<T>& x) noexcept {
        if constexpr (std::is_same_v<T, float>) {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<float>(_mm512_roundscale_ps(x.v_, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<float>(_mm256_round_ps(x.v_, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__SSE4_1__)
            return SimdVec<float>(_mm_round_ps(x.v_, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<float>(vrndq_f32(x.v_));
#else
            return math_detail::bitwise_trunc(x);
#endif
        } else {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<double>(_mm512_roundscale_pd(x.v_, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<double>(_mm256_round_pd(x.v_, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__SSE4_1__)
            return SimdVec<double>(_mm_round_pd(x.v_, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<double>(vrndq_f64(x.v_));
#else
            return math_detail::bitwise_trunc(x);
#endif
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> floor(const SimdVec<T>& x) noexcept {
        if constexpr (std::is_same_v<T, float>) {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<float>(_mm512_roundscale_ps(x.v_, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<float>(_mm256_round_ps(x.v_, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__SSE4_1__)
            return SimdVec<float>(_mm_round_ps(x.v_, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<float>(vrndmq_f32(x.v_));
#else
            const SimdVec<float> r = math_detail::bitwise_trunc(x);
            const SimdMask<float> adj = is_finite(x) && (r > x);
            return select(adj, r - SimdVec<float>(1.0f), r);
#endif
        } else {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return SimdVec<double>(_mm512_roundscale_pd(x.v_, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return SimdVec<double>(_mm256_round_pd(x.v_, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__SSE4_1__)
            return SimdVec<double>(_mm_round_pd(x.v_, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            return SimdVec<double>(vrndmq_f64(x.v_));
#else
            const SimdVec<double> r = math_detail::bitwise_trunc(x);
            const SimdMask<double> adj = is_finite(x) && (r > x);
            return select(adj, r - SimdVec<double>(1.0), r);
#endif
        }
    }

    // =========================================================================
    // Exact integer & parity checks (for pow, lgamma, tgamma)
    // =========================================================================

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> is_int(const SimdVec<T>& x) noexcept {
        return is_finite(x) && (trunc(x) == x);
    }

    // Exact integer odd-parity check (pure vector, single is_finite):
    // For any finite |x| >= 1, multiplying by 0.5 only decrements the exponent by 1 with
    // zero rounding and zero underflow, so x is an odd integer iff
    // is_finite(x) && (trunc(x) == x) && (trunc(x * 0.5) != x * 0.5).
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdMask<T> is_odd_int(const SimdVec<T>& x) noexcept {
        const SimdMask<T> fin = is_finite(x);
        const SimdVec<T> h = x * SimdVec<T>(T{0.5});
        return fin && (trunc(x) == x) && (trunc(h) != h);
    }

    // =========================================================================
    // Exponent scaling (subnormal-safe split 2^n1 * 2^n2) & frexp_pos
    // =========================================================================

    // Returns exact 2^n for integer-valued n in [min_normal_exp, max_normal_exp].
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> pow2i(const SimdVec<T>& n) noexcept {
        using Tr = IeeeTraits<T>;
        if constexpr (std::is_same_v<T, float>) {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i k = _mm512_cvttps_epi32(n.v_);
            const __m512i bits = _mm512_slli_epi32(_mm512_add_epi32(k, _mm512_set1_epi32(Tr::exp_bias)), Tr::mant_bits);
            return SimdVec<float>(_mm512_castsi512_ps(bits));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i k = _mm256_cvttps_epi32(n.v_);
            const __m256i bits = _mm256_slli_epi32(_mm256_add_epi32(k, _mm256_set1_epi32(Tr::exp_bias)), Tr::mant_bits);
            return SimdVec<float>(_mm256_castsi256_ps(bits));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX__) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i k = _mm_cvttps_epi32(n.v_);
            const __m128i bits = _mm_slli_epi32(_mm_add_epi32(k, _mm_set1_epi32(Tr::exp_bias)), Tr::mant_bits);
            return SimdVec<float>(_mm_castsi128_ps(bits));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const int32x4_t k = vcvtq_s32_f32(n.v_);
            const int32x4_t bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(Tr::exp_bias)), Tr::mant_bits);
            return SimdVec<float>(vreinterpretq_f32_s32(bits));
#else
            constexpr std::size_t W = SimdVec<float>::width;
            alignas(64) float nv[W];
            n.storeu(nv);
            alignas(64) std::uint32_t bits[W];
            for (std::size_t i = 0; i < W; ++i) {
                const float x = nv[i];
                if (x >= static_cast<float>(Tr::min_normal_exp) && x <= static_cast<float>(Tr::max_normal_exp)) {
                    const std::int32_t k = static_cast<std::int32_t>(x);
                    bits[i] = static_cast<std::uint32_t>(k + Tr::exp_bias) << Tr::mant_bits;
                } else {
                    bits[i] = 0u;
                }
            }
            return math_detail::uints_to_vec<float>(bits);
#endif
        } else {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m256i k32 = _mm512_cvttpd_epi32(n.v_);
            const __m512i k64 = _mm512_cvtepi32_epi64(k32);
            const __m512i bits = _mm512_slli_epi64(_mm512_add_epi64(k64, _mm512_set1_epi64(Tr::exp_bias)), Tr::mant_bits);
            return SimdVec<double>(_mm512_castsi512_pd(bits));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m128i k32 = _mm256_cvttpd_epi32(n.v_);
            const __m256i k64 = _mm256_cvtepi32_epi64(k32);
            const __m256i bits = _mm256_slli_epi64(_mm256_add_epi64(k64, _mm256_set1_epi64x(Tr::exp_bias)), Tr::mant_bits);
            return SimdVec<double>(_mm256_castsi256_pd(bits));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX__) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i k32 = _mm_cvttpd_epi32(n.v_);
            const __m128i hi = _mm_slli_epi32(_mm_add_epi32(k32, _mm_set1_epi32(Tr::exp_bias)), 20);
            const __m128i bits = _mm_unpacklo_epi32(_mm_setzero_si128(), hi);
            return SimdVec<double>(_mm_castsi128_pd(bits));
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const int64x2_t k = vcvtq_s64_f64(n.v_);
            const int64x2_t bits = vshlq_n_s64(vaddq_s64(k, vdupq_n_s64(Tr::exp_bias)), Tr::mant_bits);
            return SimdVec<double>(vreinterpretq_f64_s64(bits));
#else
            constexpr std::size_t W = SimdVec<double>::width;
            alignas(64) double nv[W];
            n.storeu(nv);
            alignas(64) std::uint64_t bits[W];
            for (std::size_t i = 0; i < W; ++i) {
                const double x = nv[i];
                if (x >= static_cast<double>(Tr::min_normal_exp) && x <= static_cast<double>(Tr::max_normal_exp)) {
                    const std::int64_t k = static_cast<std::int64_t>(x);
                    bits[i] = static_cast<std::uint64_t>(k + Tr::exp_bias) << Tr::mant_bits;
                } else {
                    bits[i] = 0ULL;
                }
            }
            return math_detail::uints_to_vec<double>(bits);
#endif
        }
    }

    // Branchless normal-range scaling: caller guarantees finite integer-valued n
    // in [min_normal_exp, max_normal_exp]. Zero any_of barriers, zero NaN checks.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> ldexp_normal(const SimdVec<T>& x, const SimdVec<T>& n) noexcept {
        return x * pow2i(n);
    }

    // Subnormal-safe and overflow-safe scaling: fast 1-step register pow2i when all lanes
    // lie within [min_normal_exp, max_normal_exp]; exact 3-part split otherwise.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> ldexp_split(const SimdVec<T>& x, const SimdVec<T>& n) noexcept {
        using Tr = IeeeTraits<T>;
        constexpr T kPartLo = static_cast<T>(Tr::min_normal_exp);
        constexpr T kPartHi = static_cast<T>(Tr::max_normal_exp);

        const SimdMask<T> n_nan = is_nan(n);
        if (!any_of(n_nan || (n < SimdVec<T>(kPartLo)) || (n > SimdVec<T>(kPartHi)))) [[likely]] {
            return x * pow2i(n);
        }

        constexpr T kLoClamp = std::is_same_v<T, float> ? static_cast<T>(-300.0f) : static_cast<T>(-2200.0);
        constexpr T kHiClamp = std::is_same_v<T, float> ? static_cast<T>(300.0f) : static_cast<T>(2200.0);
        const SimdVec<T> n_safe = select(n_nan, SimdVec<T>(T{0}), n);
        const SimdVec<T> nc = max(min(n_safe, SimdVec<T>(kHiClamp)), SimdVec<T>(kLoClamp));
        const SimdVec<T> n1 = max(min(nc, SimdVec<T>(kPartHi)), SimdVec<T>(kPartLo));
        const SimdVec<T> r1 = nc - n1;
        const SimdVec<T> n2 = max(min(r1, SimdVec<T>(kPartHi)), SimdVec<T>(kPartLo));
        const SimdVec<T> n3 = r1 - n2;
        const SimdVec<T> res = ((x * pow2i(n1)) * pow2i(n2)) * pow2i(n3);
        return select(n_nan, n, res);
    }

    // Splits finite positive x > 0 into x = m * 2^k with m in [1, 2) and integer k.
    // Subnormal inputs are pre-scaled by 2^25 (float) / 2^54 (double) before extraction.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE FrexpResult<T> frexp_pos(const SimdVec<T>& x) noexcept {
        using Tr = IeeeTraits<T>;
        const SimdMask<T> sub = is_subnormal(x);
        const SimdVec<T> xs = select(sub, x * SimdVec<T>(Tr::subnorm_scale), x);
        const SimdVec<T> bias_adj = select(sub, SimdVec<T>(Tr::subnorm_unscale), SimdVec<T>(T{0}));

        if constexpr (std::is_same_v<T, float>) {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i xi = _mm512_castps_si512(xs.v_);
            const __m512i mb = _mm512_or_si512(_mm512_and_si512(xi, _mm512_set1_epi32(static_cast<int>(Tr::mant_mask))),
                                               _mm512_set1_epi32(static_cast<int>(Tr::one_bits)));
            const __m512i ei = _mm512_sub_epi32(_mm512_srli_epi32(xi, Tr::mant_bits), _mm512_set1_epi32(Tr::exp_bias));
            return FrexpResult<float>{SimdVec<float>(_mm512_castsi512_ps(mb)), SimdVec<float>(_mm512_cvtepi32_ps(ei)) - bias_adj};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i xi = _mm256_castps_si256(xs.v_);
            const __m256i mb = _mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(static_cast<int>(Tr::mant_mask))),
                                               _mm256_set1_epi32(static_cast<int>(Tr::one_bits)));
            const __m256i ei = _mm256_sub_epi32(_mm256_srli_epi32(xi, Tr::mant_bits), _mm256_set1_epi32(Tr::exp_bias));
            return FrexpResult<float>{SimdVec<float>(_mm256_castsi256_ps(mb)), SimdVec<float>(_mm256_cvtepi32_ps(ei)) - bias_adj};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX__) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i xi = _mm_castps_si128(xs.v_);
            const __m128i mb = _mm_or_si128(_mm_and_si128(xi, _mm_set1_epi32(static_cast<int>(Tr::mant_mask))),
                                            _mm_set1_epi32(static_cast<int>(Tr::one_bits)));
            const __m128i ei = _mm_sub_epi32(_mm_srli_epi32(xi, Tr::mant_bits), _mm_set1_epi32(Tr::exp_bias));
            return FrexpResult<float>{SimdVec<float>(_mm_castsi128_ps(mb)), SimdVec<float>(_mm_cvtepi32_ps(ei)) - bias_adj};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const uint32x4_t xi = vreinterpretq_u32_f32(xs.v_);
            const uint32x4_t mb = vorrq_u32(vandq_u32(xi, vdupq_n_u32(Tr::mant_mask)), vdupq_n_u32(Tr::one_bits));
            const int32x4_t ei = vsubq_s32(vreinterpretq_s32_u32(vshrq_n_u32(xi, Tr::mant_bits)), vdupq_n_s32(Tr::exp_bias));
            return FrexpResult<float>{SimdVec<float>(vreinterpretq_f32_u32(mb)), SimdVec<float>(vcvtq_f32_s32(ei)) - bias_adj};
#else
            constexpr std::size_t W = SimdVec<float>::width;
            alignas(64) std::uint32_t bits[W], mbits[W];
            alignas(64) float kv[W];
            math_detail::vec_to_uints(xs, bits);
            for (std::size_t i = 0; i < W; ++i) {
                const std::int32_t e = static_cast<std::int32_t>((bits[i] & Tr::exp_mask) >> Tr::mant_bits) - Tr::exp_bias;
                mbits[i] = (bits[i] & Tr::mant_mask) | Tr::one_bits;
                kv[i] = static_cast<float>(e);
            }
            return FrexpResult<float>{math_detail::uints_to_vec<float>(mbits), SimdVec<float>::loadu(kv) - bias_adj};
#endif
        } else {
#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const __m512i xi = _mm512_castpd_si512(xs.v_);
            const __m512i mb = _mm512_or_si512(_mm512_and_si512(xi, _mm512_set1_epi64(static_cast<long long>(Tr::mant_mask))),
                                               _mm512_set1_epi64(static_cast<long long>(Tr::one_bits)));
            const __m512i ei64 = _mm512_sub_epi64(_mm512_srli_epi64(xi, Tr::mant_bits), _mm512_set1_epi64(Tr::exp_bias));
            const __m256i ei32 = _mm512_cvtepi64_epi32(ei64);
            return FrexpResult<double>{SimdVec<double>(_mm512_castsi512_pd(mb)), SimdVec<double>(_mm512_cvtepi32_pd(ei32)) - bias_adj};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)
            const __m256i xi = _mm256_castpd_si256(xs.v_);
            const __m256i mb = _mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi64x(static_cast<long long>(Tr::mant_mask))),
                                               _mm256_set1_epi64x(static_cast<long long>(Tr::one_bits)));
            const __m256i ei64 = _mm256_sub_epi64(_mm256_srli_epi64(xi, Tr::mant_bits), _mm256_set1_epi64x(Tr::exp_bias));
            // Pack low 32-bit halves of the 4 int64 exponents into the low 128-bit lane for _mm256_cvtepi32_pd.
            const __m256i shuf = _mm256_permutevar8x32_epi32(ei64, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7));
            return FrexpResult<double>{
                SimdVec<double>(_mm256_castsi256_pd(mb)),
                SimdVec<double>(_mm256_cvtepi32_pd(_mm256_castsi256_si128(shuf))) - bias_adj
            };
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX__) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const __m128i xi = _mm_castpd_si128(xs.v_);
            const __m128i mb = _mm_or_si128(_mm_and_si128(xi, _mm_set1_epi64x(static_cast<long long>(Tr::mant_mask))),
                                            _mm_set1_epi64x(static_cast<long long>(Tr::one_bits)));
            // Upper 32 bits hold [sign(1), exp(11), mant_hi(20)]. Shift right by 20 for positive x.
            const __m128i ehi = _mm_shuffle_epi32(_mm_srli_epi32(xi, 20), _MM_SHUFFLE(3, 1, 3, 1));
            const __m128i ei32 = _mm_sub_epi32(ehi, _mm_set1_epi32(Tr::exp_bias));
            return FrexpResult<double>{SimdVec<double>(_mm_castsi128_pd(mb)), SimdVec<double>(_mm_cvtepi32_pd(ei32)) - bias_adj};
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_NEON)
            const uint64x2_t xi = vreinterpretq_u64_f64(xs.v_);
            const uint64x2_t mb = vorrq_u64(vandq_u64(xi, vdupq_n_u64(Tr::mant_mask)), vdupq_n_u64(Tr::one_bits));
            const int64x2_t ei = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xi, Tr::mant_bits)), vdupq_n_s64(Tr::exp_bias));
            return FrexpResult<double>{SimdVec<double>(vreinterpretq_f64_u64(mb)), SimdVec<double>(vcvtq_f64_s64(ei)) - bias_adj};
#else
            constexpr std::size_t W = SimdVec<double>::width;
            alignas(64) std::uint64_t bits[W], mbits[W];
            alignas(64) double kv[W];
            math_detail::vec_to_uints(xs, bits);
            for (std::size_t i = 0; i < W; ++i) {
                const std::int64_t e = static_cast<std::int64_t>((bits[i] & Tr::exp_mask) >> Tr::mant_bits) - Tr::exp_bias;
                mbits[i] = (bits[i] & Tr::mant_mask) | Tr::one_bits;
                kv[i] = static_cast<double>(e);
            }
            return FrexpResult<double>{math_detail::uints_to_vec<double>(mbits), SimdVec<double>::loadu(kv) - bias_adj};
#endif
        }
    }

    // =========================================================================
    // Error-Free Transformations (EFT) & Double-Double (DoubleFloat) arithmetic
    // =========================================================================

    // Requires |a| >= |b| (or a == 0). Fast 3-op FastTwoSum.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> quick_two_sum(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        const SimdVec<T> s = a + b;
        const SimdVec<T> e = b - (s - a);
        return DoubleFloat<T>{s, e};
    }

    // General Knuth 6-op TwoSum (no ordering requirement on |a|, |b|).
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> two_sum(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        const SimdVec<T> s = a + b;
        const SimdVec<T> v = s - a;
        const SimdVec<T> e = (a - (s - v)) + (b - v);
        return DoubleFloat<T>{s, e};
    }

#if !KEISAN_MATH_HAS_FMA
    namespace math_detail {
        // Out-of-line cold paths: normalize finite nonzero operands to [1, 2) so Veltkamp
        // never overflows or underflows on extreme finite inputs (MAX, DENORM_MIN, huge*tiny),
        // without causing recursive force-inline code bloat across callers.
        template<typename T>
        [[nodiscard]] KEISAN_NOINLINE DoubleFloat<T> two_prod_cold(
            const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& p
        ) noexcept {
            const SimdVec<T> split(IeeeTraits<T>::veltkamp_split);
            const SimdVec<T> zero(T{0});
            const SimdVec<T> one(T{1});
            const SimdMask<T> both_fin = is_finite(a) && is_finite(b);
            const SimdMask<T> fin_nz = both_fin && !is_zero(a) && !is_zero(b);
            const FrexpResult<T> fa = frexp_pos(select(fin_nz, abs(a), one));
            const FrexpResult<T> fb = frexp_pos(select(fin_nz, abs(b), one));
            const SimdVec<T> am = copysign_pos(fa.m, a);
            const SimdVec<T> bm = copysign_pos(fb.m, b);
            const SimdVec<T> ca = split * am;
            const SimdVec<T> a_hi = ca - (ca - am);
            const SimdVec<T> a_lo = am - a_hi;
            const SimdVec<T> cb = split * bm;
            const SimdVec<T> b_hi = cb - (cb - bm);
            const SimdVec<T> b_lo = bm - b_hi;
            const SimdVec<T> pm = am * bm;
            const SimdVec<T> em = ((a_hi * b_hi - pm) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
            const SimdVec<T> etot = select(fin_nz, fa.k + fb.k, zero);
            const SimdMask<T> p_fin_nz = fin_nz && is_finite(p) && !is_zero(p);
            const SimdVec<T> p_m = ldexp_split(select(p_fin_nz, p, one), select(p_fin_nz, -etot, zero));
            const SimdVec<T> e_norm = ldexp_split((pm - p_m) + em, select(p_fin_nz, etot, zero));
            const SimdMask<T> exact_zero_err = both_fin && (is_zero(a) || is_zero(b) || is_zero(p));
            const SimdMask<T> fin_overflow = fin_nz && !is_finite(p);
            const SimdVec<T> e_fallback = select(exact_zero_err, zero,
                                                 select(fin_overflow, -p, a * b - p));
            return DoubleFloat<T>{p, select(p_fin_nz, e_norm, e_fallback)};
        }

        template<typename T>
        [[nodiscard]] KEISAN_NOINLINE DoubleFloat<T> two_sqr_cold(
            const SimdVec<T>& a, const SimdVec<T>& p
        ) noexcept {
            const SimdVec<T> split(IeeeTraits<T>::veltkamp_split);
            const SimdVec<T> zero(T{0});
            const SimdVec<T> one(T{1});
            const SimdMask<T> fin = is_finite(a);
            const SimdMask<T> fin_nz = fin && !is_zero(a);
            const FrexpResult<T> fa = frexp_pos(select(fin_nz, abs(a), one));
            const SimdVec<T> am = copysign_pos(fa.m, a);
            const SimdVec<T> ca = split * am;
            const SimdVec<T> a_hi = ca - (ca - am);
            const SimdVec<T> a_lo = am - a_hi;
            const SimdVec<T> pm = am * am;
            const SimdVec<T> cross = a_hi * a_lo;
            const SimdVec<T> em = ((a_hi * a_hi - pm) + (cross + cross)) + a_lo * a_lo;
            const SimdVec<T> etot = select(fin_nz, fa.k + fa.k, zero);
            const SimdMask<T> p_fin_nz = fin_nz && is_finite(p) && !is_zero(p);
            const SimdVec<T> p_m = ldexp_split(select(p_fin_nz, p, one), select(p_fin_nz, -etot, zero));
            const SimdVec<T> e_norm = ldexp_split((pm - p_m) + em, select(p_fin_nz, etot, zero));
            const SimdMask<T> exact_zero_err = fin && (is_zero(a) || is_zero(p));
            const SimdMask<T> fin_overflow = fin_nz && !is_finite(p);
            const SimdVec<T> e_fallback = select(exact_zero_err, zero,
                                                 select(fin_overflow, -p, a * a - p));
            return DoubleFloat<T>{p, select(p_fin_nz, e_norm, e_fallback)};
        }
    } // namespace math_detail
#endif

    // Exact product a * b = p + e. Uses hardware FMA when guaranteed, Veltkamp split otherwise.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> two_prod(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
#if KEISAN_MATH_HAS_FMA
        const SimdVec<T> p = a * b;
        const SimdVec<T> e = fms(a, b, p);
        return DoubleFloat<T>{p, e};
#else
        const SimdVec<T> split(IeeeTraits<T>::veltkamp_split);
        const SimdVec<T> p = a * b;
        constexpr T kSafeLo = std::is_same_v<T, float>
            ? static_cast<T>(0x1p-36f) : static_cast<T>(0x1p-450);
        constexpr T kSafeHi = std::is_same_v<T, float>
            ? static_cast<T>(0x1p+48f) : static_cast<T>(0x1p+450);
        const SimdVec<T> aa = abs(a);
        const SimdVec<T> ab = abs(b);
        const SimdMask<T> safe = (aa >= SimdVec<T>(kSafeLo)) && (aa <= SimdVec<T>(kSafeHi)) &&
                                 (ab >= SimdVec<T>(kSafeLo)) && (ab <= SimdVec<T>(kSafeHi));
        if (all_of(safe)) [[likely]] {
            const SimdVec<T> ca = split * a;
            const SimdVec<T> a_hi = ca - (ca - a);
            const SimdVec<T> a_lo = a - a_hi;
            const SimdVec<T> cb = split * b;
            const SimdVec<T> b_hi = cb - (cb - b);
            const SimdVec<T> b_lo = b - b_hi;
            const SimdVec<T> e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
            return DoubleFloat<T>{p, e};
        }
        return math_detail::two_prod_cold(a, b, p);
#endif
    }

    // Exact square a * a = p + e.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> two_sqr(const SimdVec<T>& a) noexcept {
#if KEISAN_MATH_HAS_FMA
        const SimdVec<T> p = a * a;
        const SimdVec<T> e = fms(a, a, p);
        return DoubleFloat<T>{p, e};
#else
        const SimdVec<T> split(IeeeTraits<T>::veltkamp_split);
        const SimdVec<T> p = a * a;
        constexpr T kSafeLo = std::is_same_v<T, float>
            ? static_cast<T>(0x1p-36f) : static_cast<T>(0x1p-450);
        constexpr T kSafeHi = std::is_same_v<T, float>
            ? static_cast<T>(0x1p+48f) : static_cast<T>(0x1p+450);
        const SimdVec<T> aa = abs(a);
        const SimdMask<T> safe = (aa >= SimdVec<T>(kSafeLo)) && (aa <= SimdVec<T>(kSafeHi));
        if (all_of(safe)) [[likely]] {
            const SimdVec<T> ca = split * a;
            const SimdVec<T> a_hi = ca - (ca - a);
            const SimdVec<T> a_lo = a - a_hi;
            const SimdVec<T> cross = a_hi * a_lo;
            const SimdVec<T> e = ((a_hi * a_hi - p) + (cross + cross)) + a_lo * a_lo;
            return DoubleFloat<T>{p, e};
        }
        return math_detail::two_sqr_cold(a, p);
#endif
    }

    // =========================================================================
    // Explicit FMA / FNMA / FMS wrappers (respect -ffp-contract=off).
    // Non-FMA targets emulate single-rounding FMA with EFT + round-to-odd on the
    // fast normal path and per-lane std::fma on extreme/non-finite lanes (no
    // cross-lane contamination, no false overflow, no double rounding).
    // =========================================================================

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma_op(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
#if KEISAN_MATH_HAS_FMA
        return fma(a, b, c);
#else
        constexpr T kMinSafe = std::is_same_v<T, float>
            ? static_cast<T>(0x1p-36f) : static_cast<T>(0x1p-450);
        constexpr T kMaxSafe = std::is_same_v<T, float>
            ? static_cast<T>(0x1p+48f) : static_cast<T>(0x1p+450);
        constexpr T kMaxSafeC = std::is_same_v<T, float>
            ? static_cast<T>(0x1p+120f) : static_cast<T>(0x1p+1000);
        const SimdVec<T> aa = abs(a);
        const SimdVec<T> ab = abs(b);
        const SimdVec<T> ac = abs(c);
        const SimdMask<T> safe =
            (aa >= SimdVec<T>(kMinSafe)) && (aa <= SimdVec<T>(kMaxSafe)) &&
            (ab >= SimdVec<T>(kMinSafe)) && (ab <= SimdVec<T>(kMaxSafe)) &&
            (ac <= SimdVec<T>(kMaxSafeC));
        if (all_of(safe)) [[likely]] {
            const DoubleFloat<T> pr = two_prod(a, b);
            const DoubleFloat<T> s = two_sum(pr.hi, c);
            const DoubleFloat<T> t = two_sum(s.lo, pr.lo);
            return s.hi + math_detail::round_to_odd(t.hi, t.lo);
        }
        return math_detail::fma_scalar_exact(a, b, c);
#endif
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fnma_op(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
#if KEISAN_MATH_HAS_FMA
        return fnma(a, b, c);
#else
        return fma_op(-a, b, c);
#endif
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fms_op(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
#if KEISAN_MATH_HAS_FMA
        return fms(a, b, c);
#else
        return fma_op(a, b, -c);
#endif
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_normalize(const DoubleFloat<T>& a) noexcept {
        return quick_two_sum(a.hi, a.lo);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_neg(const DoubleFloat<T>& a) noexcept {
        return DoubleFloat<T>{-a.hi, -a.lo};
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_select(
        const SimdMask<T>& m, const DoubleFloat<T>& a, const DoubleFloat<T>& b
    ) noexcept {
        return DoubleFloat<T>{select(m, a.hi, b.hi), select(m, a.lo, b.lo)};
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_add(const DoubleFloat<T>& a, const DoubleFloat<T>& b) noexcept {
        const DoubleFloat<T> s = two_sum(a.hi, b.hi);
        const DoubleFloat<T> t = two_sum(a.lo, b.lo);
        const DoubleFloat<T> v = quick_two_sum(s.hi, s.lo + t.hi);
        return quick_two_sum(v.hi, v.lo + t.lo);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_add(const DoubleFloat<T>& a, const SimdVec<T>& b) noexcept {
        const DoubleFloat<T> s = two_sum(a.hi, b);
        return quick_two_sum(s.hi, s.lo + a.lo);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_add(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return two_sum(a, b);
    }

    // Ordered double-double addition: requires |a.hi| >= |b.hi| (or a.hi == 0).
    // Uses 3-op quick_two_sum instead of 6-op two_sum for the high terms.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_add_ordered(const DoubleFloat<T>& a, const DoubleFloat<T>& b) noexcept {
        const DoubleFloat<T> s = quick_two_sum(a.hi, b.hi);
        const SimdVec<T> e = (s.lo + b.lo) + a.lo;
        return quick_two_sum(s.hi, e);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_add_ordered(const DoubleFloat<T>& a, const SimdVec<T>& b) noexcept {
        const DoubleFloat<T> s = quick_two_sum(a.hi, b);
        return quick_two_sum(s.hi, s.lo + a.lo);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_sub(const DoubleFloat<T>& a, const DoubleFloat<T>& b) noexcept {
        return df_add(a, df_neg(b));
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_mul(const DoubleFloat<T>& a, const DoubleFloat<T>& b) noexcept {
        const DoubleFloat<T> p = two_prod(a.hi, b.hi);
        const SimdVec<T> e = fma_op(a.hi, b.lo, fma_op(a.lo, b.hi, p.lo));
        return quick_two_sum(p.hi, e);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_mul(const DoubleFloat<T>& a, const SimdVec<T>& b) noexcept {
        const DoubleFloat<T> p = two_prod(a.hi, b);
        const SimdVec<T> e = fma_op(a.lo, b, p.lo);
        return quick_two_sum(p.hi, e);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_sqr(const DoubleFloat<T>& a) noexcept {
        const DoubleFloat<T> p = two_sqr(a.hi);
        const SimdVec<T> two_al = a.lo + a.lo;
        return quick_two_sum(p.hi, fma_op(a.hi, two_al, p.lo));
    }

    namespace math_detail {
        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_div_normal(
            const DoubleFloat<T>& a, const DoubleFloat<T>& b
        ) noexcept {
#if KEISAN_MATH_HAS_FMA
            const SimdVec<T> inv_b = SimdVec<T>(T{1}) / b.hi;
            const SimdVec<T> q1 = a.hi * inv_b;
            const SimdVec<T> r = fnma_op(q1, b.hi, a.hi) + fnma_op(q1, b.lo, a.lo);
            const SimdVec<T> q2 = r * inv_b;
            return quick_two_sum(q1, q2);
#else
            const SimdVec<T> q1 = a.hi / b.hi;
            const DoubleFloat<T> r1 = df_sub(a, df_mul(b, q1));
            const SimdVec<T> q2 = r1.hi / b.hi;
            const DoubleFloat<T> r2 = df_sub(r1, df_mul(b, q2));
            const SimdVec<T> q3 = r2.hi / b.hi;
            const DoubleFloat<T> s = quick_two_sum(q1, q2);
            return df_add(s, q3);
#endif
        }

        template<typename T>
        [[nodiscard]] KEISAN_NOINLINE DoubleFloat<T> df_div_cold(
            const DoubleFloat<T>& a_in, const DoubleFloat<T>& b_in
        ) noexcept {
            const SimdVec<T> zero(T{0});
            const SimdVec<T> one(T{1});
            const SimdMask<T> a_unnorm = is_zero(a_in.hi) && !is_zero(a_in.lo);
            const SimdMask<T> b_unnorm = is_zero(b_in.hi) && !is_zero(b_in.lo);
            const DoubleFloat<T> a{select(a_unnorm, a_in.lo, a_in.hi), select(a_unnorm, zero, a_in.lo)};
            const DoubleFloat<T> b{select(b_unnorm, b_in.lo, b_in.hi), select(b_unnorm, zero, b_in.lo)};
            const SimdMask<T> a_ok = is_finite(a.hi) && !is_zero(a.hi);
            const SimdMask<T> b_ok = is_finite(b.hi) && !is_zero(b.hi);
            const SimdMask<T> both_ok = a_ok && b_ok;
            const FrexpResult<T> fa = frexp_pos(select(a_ok, abs(a.hi), one));
            const FrexpResult<T> fb = frexp_pos(select(b_ok, abs(b.hi), one));
            const SimdVec<T> sa_neg = select(a_ok, -fa.k, zero);
            const SimdVec<T> sb_neg = select(b_ok, -fb.k, zero);
            const DoubleFloat<T> a_s{
                select(both_ok, copysign_pos(fa.m, a.hi), one),
                select(both_ok, ldexp_split(a.lo, sa_neg), zero)
            };
            const DoubleFloat<T> b_s{
                select(both_ok, copysign_pos(fb.m, b.hi), one),
                select(both_ok, ldexp_split(b.lo, sb_neg), zero)
            };
            const DoubleFloat<T> q_s = df_div_normal(a_s, b_s);
            const SimdVec<T> etot = select(both_ok, fa.k - fb.k, zero);
            const SimdVec<T> q_hi_raw = ldexp_split(q_s.hi, etot);
            const SimdVec<T> q_lo_raw = ldexp_split(q_s.lo, etot);
            const SimdMask<T> q_fin = is_finite(q_hi_raw);
            const DoubleFloat<T> q_norm = quick_two_sum(
                select(q_fin, q_hi_raw, zero),
                select(q_fin, q_lo_raw, zero));
            const DoubleFloat<T> q_scaled = df_select(q_fin, q_norm, DoubleFloat<T>{q_hi_raw, zero});
            const DoubleFloat<T> q_fallback{a.hi / b.hi, zero};
            return df_select(both_ok, q_scaled, q_fallback);
        }
    } // namespace math_detail

    // Accurate double-double division (a / b):
    // - When KEISAN_MATH_HAS_FMA is enabled, uses 1 vector division + FMA residual refinement.
    // - Otherwise retains the exact 3-division refinement fallback.
    // - Extreme/subnormal/non-finite inputs fall back to exponent-normalized scaling so
    //   1/DENORM_MIN yields +Inf and MAX/MAX yields 1.0 instead of NaN.
    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_div(const DoubleFloat<T>& a, const DoubleFloat<T>& b) noexcept {
        constexpr T kLo = std::is_same_v<T, float>
            ? static_cast<T>(0x1p-60f) : static_cast<T>(0x1p-450);
        constexpr T kHi = std::is_same_v<T, float>
            ? static_cast<T>(0x1p+60f) : static_cast<T>(0x1p+450);
        const SimdVec<T> aa = abs(a.hi);
        const SimdVec<T> ab = abs(b.hi);
        const SimdMask<T> fast =
            (ab >= SimdVec<T>(kLo)) && (ab <= SimdVec<T>(kHi)) &&
            (aa <= SimdVec<T>(kHi)) && ((aa >= SimdVec<T>(kLo)) || is_zero(a.hi));
        if (all_of(fast)) [[likely]] {
            return math_detail::df_div_normal(a, b);
        }
        return math_detail::df_div_cold(a, b);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE DoubleFloat<T> df_recip(const DoubleFloat<T>& b) noexcept {
        constexpr T kLo = std::is_same_v<T, float>
            ? static_cast<T>(0x1p-60f) : static_cast<T>(0x1p-450);
        constexpr T kHi = std::is_same_v<T, float>
            ? static_cast<T>(0x1p+60f) : static_cast<T>(0x1p+450);
        const SimdVec<T> ab = abs(b.hi);
        if (all_of((ab >= SimdVec<T>(kLo)) && (ab <= SimdVec<T>(kHi)))) [[likely]] {
#if KEISAN_MATH_HAS_FMA
            const SimdVec<T> one(T{1});
            const SimdVec<T> q1 = one / b.hi;
            const SimdVec<T> r = fnma_op(q1, b.hi, one) - q1 * b.lo;
            const SimdVec<T> q2 = r * q1;
            return quick_two_sum(q1, q2);
#else
            const SimdVec<T> one(T{1});
            const SimdVec<T> q1 = one / b.hi;
            const DoubleFloat<T> r1 = df_sub(DoubleFloat<T>{one, SimdVec<T>(T{0})}, df_mul(b, q1));
            const SimdVec<T> q2 = r1.hi / b.hi;
            const DoubleFloat<T> r2 = df_sub(r1, df_mul(b, q2));
            const SimdVec<T> q3 = r2.hi / b.hi;
            const DoubleFloat<T> s = quick_two_sum(q1, q2);
            return df_add(s, q3);
#endif
        }
        return math_detail::df_div_cold(DoubleFloat<T>{SimdVec<T>(T{1}), SimdVec<T>(T{0})}, b);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> df_to_vec(const DoubleFloat<T>& a) noexcept {
        return a.hi + a.lo;
    }

    // =========================================================================
    // Horner & Estrin polynomial evaluation (c[0] + c[1]*x + c[2]*x^2 + ...)
    // =========================================================================

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> horner(const SimdVec<T>&, T c0) noexcept {
        return SimdVec<T>(c0);
    }

    template<typename T, typename... Coeffs>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> horner(const SimdVec<T>& x, T c0, Coeffs... cs) noexcept {
        return fma_op(x, horner(x, cs...), SimdVec<T>(c0));
    }

    namespace math_detail {

        template<typename T, std::size_t N>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> estrin_impl(
            const SimdVec<T>& x, const SimdVec<T>& x2, const T* c
        ) noexcept {
            static_assert(N >= 1 && N <= 4, "estrin_impl handles base sizes 1..4");
            if constexpr (N == 1) {
                (void)x;
                (void)x2;
                return SimdVec<T>(c[0]);
            } else if constexpr (N == 2) {
                (void)x2;
                return fma_op(x, SimdVec<T>(c[1]), SimdVec<T>(c[0]));
            } else if constexpr (N == 3) {
                const SimdVec<T> lo = fma_op(x, SimdVec<T>(c[1]), SimdVec<T>(c[0]));
                return fma_op(x2, SimdVec<T>(c[2]), lo);
            } else {
                const SimdVec<T> lo = fma_op(x, SimdVec<T>(c[1]), SimdVec<T>(c[0]));
                const SimdVec<T> hi = fma_op(x, SimdVec<T>(c[3]), SimdVec<T>(c[2]));
                return fma_op(x2, hi, lo);
            }
        }

        template<typename T, std::size_t N>
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> estrin_pow2_split(
            const SimdVec<T>& x, const SimdVec<T>& x2, const T* c
        ) noexcept {
            if constexpr (N <= 4) {
                return estrin_impl<T, N>(x, x2, c);
            } else {
                // Largest power of 2 strictly less than N so x^M is exact binary-tree power
                constexpr std::size_t M = std::bit_floor(N - 1);
                const SimdVec<T> lo = estrin_pow2_split<T, M>(x, x2, c);
                const SimdVec<T> hi = estrin_pow2_split<T, N - M>(x, x2, c + M);
                SimdVec<T> xp = x;
                for (std::size_t bit = 1; bit < M; bit <<= 1) {
                    xp = xp * xp;
                }
                return fma_op(xp, hi, lo);
            }
        }

    } // namespace math_detail

    // Estrin binary-tree evaluation for array of coefficients c[0..N-1].
    template<typename T, std::size_t N>
        requires ((std::is_same_v<T, float> || std::is_same_v<T, double>) && (N >= 1))
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> estrin(const SimdVec<T>& x, const T (&c)[N]) noexcept {
        return math_detail::estrin_pow2_split<T, N>(x, x * x, c);
    }

    template<typename T, typename... Coeffs>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> estrin_eval(const SimdVec<T>& x, Coeffs... cs) noexcept {
        const T arr[sizeof...(Coeffs)] = {static_cast<T>(cs)...};
        return estrin(x, arr);
    }

} // namespace keisan::simd
