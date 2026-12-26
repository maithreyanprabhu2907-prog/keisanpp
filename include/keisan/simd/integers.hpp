#pragma once

// keisan/simd/integers.hpp - SimdTraits/SimdMask/SimdVec for int32_t, uint32_t, int64_t, uint64_t
//
// Signed arithmetic (+, -, *, unary -, abs, reduce_add) uses wrapping two's-complement
// semantics with zero signed-overflow undefined behavior across all backends.
// Shift counts >= bit width yield 0 for << and logical >>, and sign-fill (0 or -1)
// for arithmetic >>; shift counts <= 0 return the input unchanged.

#include "ops.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace keisan::simd {

    namespace detail_int {

        template<typename T>
        inline constexpr bool is_supported_int_v =
            std::is_same_v<T, std::int32_t> ||
            std::is_same_v<T, std::uint32_t> ||
            std::is_same_v<T, std::int64_t> ||
            std::is_same_v<T, std::uint64_t>;

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T wrap_neg(T x) noexcept {
            using U = std::make_unsigned_t<T>;
            return static_cast<T>(U{0} - static_cast<U>(x));
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T wrap_add(T a, T b) noexcept {
            using U = std::make_unsigned_t<T>;
            return static_cast<T>(static_cast<U>(a) + static_cast<U>(b));
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T wrap_sub(T a, T b) noexcept {
            using U = std::make_unsigned_t<T>;
            return static_cast<T>(static_cast<U>(a) - static_cast<U>(b));
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T wrap_mul(T a, T b) noexcept {
            using U = std::make_unsigned_t<T>;
            return static_cast<T>(static_cast<U>(a) * static_cast<U>(b));
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T wrap_abs(T x) noexcept {
            if constexpr (std::is_signed_v<T>) {
                return x < T{0} ? wrap_neg(x) : x;
            } else {
                return x;
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T safe_shl(T x, int count) noexcept {
            constexpr int bits = static_cast<int>(sizeof(T) * 8);
            if (count <= 0) return x;
            if (count >= bits) return T{0};
            using U = std::make_unsigned_t<T>;
            return static_cast<T>(static_cast<U>(x) << count);
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T safe_shr(T x, int count) noexcept {
            constexpr int bits = static_cast<int>(sizeof(T) * 8);
            if (count <= 0) return x;
            using U = std::make_unsigned_t<T>;
            if (count >= bits) {
                if constexpr (std::is_signed_v<T>) {
                    return x < T{0} ? T{-1} : T{0};
                } else {
                    return T{0};
                }
            }
            const U u = static_cast<U>(x);
            if constexpr (std::is_signed_v<T>) {
                const U m = U{1} << (bits - 1 - count);
                return static_cast<T>(((u >> count) ^ m) - m);
            } else {
                return static_cast<T>(u >> count);
            }
        }

    } // namespace detail_int

// ============================================================================
// Backend 1: C++26 std::simd
// ============================================================================
#if defined(KEISAN_HAS_STD_SIMD)

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdTraits<T> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = std::simd::vec<T>::size();
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdMask<T> {
        using raw_type = typename std::simd::vec<T>::mask_type;
        static constexpr std::size_t width = std::simd::vec<T>::size();
        raw_type m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept : m_(b) {}
        KEISAN_FORCE_INLINE constexpr explicit SimdMask(raw_type m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept { return SimdMask(!m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept { return SimdMask(m_ && o.m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept { return SimdMask(m_ || o.m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept { return m_[lane]; }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdVec<T> {
        using value_type = T;
        using mask_type = SimdMask<T>;
        using raw_type = std::simd::vec<T>;
        using u_raw_type = std::simd::vec<std::make_unsigned_t<T>>;
        static constexpr std::size_t width = raw_type::size();
        raw_type v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(T s) noexcept : v_(s) {}
        KEISAN_FORCE_INLINE constexpr explicit SimdVec(raw_type v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const T* p) noexcept {
            return SimdVec(std::simd::unchecked_load<raw_type>(std::span<const T>(p, width)));
        }
        KEISAN_FORCE_INLINE void storeu(T* p) const noexcept {
            std::simd::unchecked_store(v_, std::span<T>(p, width));
        }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const T* p) noexcept {
            return SimdVec(std::simd::unchecked_load<raw_type>(
                std::span<const T>(std::assume_aligned<alignof(raw_type)>(p), width)));
        }
        KEISAN_FORCE_INLINE void storea(T* p) const noexcept {
            std::simd::unchecked_store(v_, std::span<T>(std::assume_aligned<alignof(raw_type)>(p), width));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE T operator[](std::size_t lane) const noexcept { return v_[lane]; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            alignas(64) T buf[width];
            storeu(buf);
            for (std::size_t i = 0; i < width; ++i) buf[i] = detail_int::wrap_neg(buf[i]);
            return loadu(buf);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept {
            if constexpr (std::is_unsigned_v<T>) {
                return SimdVec(v_ + o.v_);
            } else {
                alignas(64) T a[width], b[width], r[width];
                storeu(a); o.storeu(b);
                for (std::size_t i = 0; i < width; ++i) r[i] = detail_int::wrap_add(a[i], b[i]);
                return loadu(r);
            }
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept {
            if constexpr (std::is_unsigned_v<T>) {
                return SimdVec(v_ - o.v_);
            } else {
                alignas(64) T a[width], b[width], r[width];
                storeu(a); o.storeu(b);
                for (std::size_t i = 0; i < width; ++i) r[i] = detail_int::wrap_sub(a[i], b[i]);
                return loadu(r);
            }
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept {
            if constexpr (std::is_unsigned_v<T>) {
                return SimdVec(v_ * o.v_);
            } else {
                alignas(64) T a[width], b[width], r[width];
                storeu(a); o.storeu(b);
                for (std::size_t i = 0; i < width; ++i) r[i] = detail_int::wrap_mul(a[i], b[i]);
                return loadu(r);
            }
        }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { *this = *this + o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { *this = *this - o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { *this = *this * o; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator~() const noexcept { return SimdVec(~v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator&(const SimdVec& o) const noexcept { return SimdVec(v_ & o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator|(const SimdVec& o) const noexcept { return SimdVec(v_ | o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator^(const SimdVec& o) const noexcept { return SimdVec(v_ ^ o.v_); }
        KEISAN_FORCE_INLINE SimdVec& operator&=(const SimdVec& o) noexcept { v_ &= o.v_; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator|=(const SimdVec& o) noexcept { v_ |= o.v_; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator^=(const SimdVec& o) noexcept { v_ ^= o.v_; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator<<(int count) const noexcept {
            alignas(64) T buf[width];
            storeu(buf);
            for (std::size_t i = 0; i < width; ++i) buf[i] = detail_int::safe_shl(buf[i], count);
            return loadu(buf);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator>>(int count) const noexcept {
            alignas(64) T buf[width];
            storeu(buf);
            for (std::size_t i = 0; i < width; ++i) buf[i] = detail_int::safe_shr(buf[i], count);
            return loadu(buf);
        }
        KEISAN_FORCE_INLINE SimdVec& operator<<=(int count) noexcept { *this = *this << count; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator>>=(int count) noexcept { *this = *this >> count; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(v_ == o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(v_ != o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(v_ < o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(v_ <= o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(v_ > o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(v_ >= o.v_); }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return SimdVec<T>(std::simd::select(m.m_, a.v_, b.v_));
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select(b < a, b, a);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select(a < b, b, a);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        if constexpr (std::is_unsigned_v<T>) {
            return a;
        } else {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) T buf[W];
            a.storeu(buf);
            for (std::size_t i = 0; i < W; ++i) buf[i] = detail_int::wrap_abs(buf[i]);
            return SimdVec<T>::loadu(buf);
        }
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return a * b + c;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_add(const SimdVec<T>& a) noexcept {
        using U = std::make_unsigned_t<T>;
        U acc{0};
        for (std::size_t i = 0; i < SimdVec<T>::width; ++i) acc += static_cast<U>(a[i]);
        return static_cast<T>(acc);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<T>& m) noexcept {
        return std::simd::any_of(m.m_);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        for (std::size_t lane = 0; lane < SimdMask<T>::width; ++lane) {
            if (m[lane]) return lane;
        }
        return SimdMask<T>::width;
    }

// ============================================================================
// Backend 2: x86 AVX-512F
// ============================================================================
#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)

    namespace detail_avx512_int {

        [[nodiscard]] KEISAN_FORCE_INLINE __m512i mul_epi64(__m512i a, __m512i b) noexcept {
#if defined(__AVX512DQ__)
            return _mm512_mullo_epi64(a, b);
#else
            const __m512i a_hi = _mm512_srli_epi64(a, 32);
            const __m512i b_hi = _mm512_srli_epi64(b, 32);
            const __m512i lo_lo = _mm512_mul_epu32(a, b);
            const __m512i lo_hi = _mm512_mul_epu32(a, b_hi);
            const __m512i hi_lo = _mm512_mul_epu32(a_hi, b);
            return _mm512_add_epi64(lo_lo, _mm512_slli_epi64(_mm512_add_epi64(lo_hi, hi_lo), 32));
#endif
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE __m512i shift_left(__m512i v, int count) noexcept {
            if (count <= 0) return v;
            if constexpr (sizeof(T) == 4) {
                return count >= 32 ? _mm512_setzero_si512() : _mm512_slli_epi32(v, static_cast<unsigned>(count));
            } else {
                return count >= 64 ? _mm512_setzero_si512() : _mm512_slli_epi64(v, static_cast<unsigned>(count));
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE __m512i shift_right(__m512i v, int count) noexcept {
            if (count <= 0) return v;
            if constexpr (sizeof(T) == 4) {
                if constexpr (std::is_signed_v<T>) {
                    return _mm512_srai_epi32(v, static_cast<unsigned>(count >= 32 ? 31 : count));
                } else {
                    return count >= 32 ? _mm512_setzero_si512() : _mm512_srli_epi32(v, static_cast<unsigned>(count));
                }
            } else {
                if constexpr (std::is_signed_v<T>) {
                    return _mm512_srai_epi64(v, static_cast<unsigned>(count >= 64 ? 63 : count));
                } else {
                    return count >= 64 ? _mm512_setzero_si512() : _mm512_srli_epi64(v, static_cast<unsigned>(count));
                }
            }
        }

        [[nodiscard]] KEISAN_FORCE_INLINE __m512i set1_32(std::uint32_t x) noexcept {
            return _mm512_set1_epi32(static_cast<int>(x));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE __m512i set1_64(std::uint64_t x) noexcept {
            return _mm512_set1_epi64(static_cast<long long>(x));
        }

    } // namespace detail_avx512_int

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdTraits<T> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 16 : 8;
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdMask<T> {
        using raw_type = std::conditional_t<sizeof(T) == 4, __mmask16, __mmask8>;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 16 : 8;
        static constexpr unsigned all_bits = (sizeof(T) == 4) ? 0xFFFFU : 0xFFU;
        raw_type m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? static_cast<raw_type>(all_bits) : raw_type{0}) {}
        KEISAN_FORCE_INLINE explicit SimdMask(raw_type m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(static_cast<raw_type>(~m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<raw_type>(m_ & o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<raw_type>(m_ | o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(m_) >> lane) & 1U) != 0U;
        }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdVec<T> {
        using value_type = T;
        using mask_type = SimdMask<T>;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 16 : 8;
        __m512i v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(T s) noexcept
            : v_([s]() noexcept {
                if constexpr (sizeof(T) == 4) {
                    return detail_avx512_int::set1_32(static_cast<std::uint32_t>(s));
                } else {
                    return detail_avx512_int::set1_64(static_cast<std::uint64_t>(s));
                }
            }()) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m512i v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const T* p) noexcept {
            return SimdVec(_mm512_loadu_si512(p));
        }
        KEISAN_FORCE_INLINE void storeu(T* p) const noexcept {
            _mm512_storeu_si512(p, v_);
        }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const T* p) noexcept {
            return SimdVec(_mm512_load_si512(p));
        }
        KEISAN_FORCE_INLINE void storea(T* p) const noexcept {
            _mm512_store_si512(p, v_);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE T operator[](std::size_t lane) const noexcept {
            alignas(64) T tmp[width];
            _mm512_store_si512(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            if constexpr (sizeof(T) == 4) {
                return SimdVec(_mm512_sub_epi32(_mm512_setzero_si512(), v_));
            } else {
                return SimdVec(_mm512_sub_epi64(_mm512_setzero_si512(), v_));
            }
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm512_add_epi32(v_, o.v_));
            else return SimdVec(_mm512_add_epi64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm512_sub_epi32(v_, o.v_));
            else return SimdVec(_mm512_sub_epi64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm512_mullo_epi32(v_, o.v_));
            else return SimdVec(detail_avx512_int::mul_epi64(v_, o.v_));
        }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { *this = *this + o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { *this = *this - o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { *this = *this * o; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator~() const noexcept {
            return SimdVec(_mm512_xor_si512(v_, _mm512_set1_epi32(-1)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator&(const SimdVec& o) const noexcept {
            return SimdVec(_mm512_and_si512(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator|(const SimdVec& o) const noexcept {
            return SimdVec(_mm512_or_si512(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator^(const SimdVec& o) const noexcept {
            return SimdVec(_mm512_xor_si512(v_, o.v_));
        }
        KEISAN_FORCE_INLINE SimdVec& operator&=(const SimdVec& o) noexcept { v_ = _mm512_and_si512(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator|=(const SimdVec& o) noexcept { v_ = _mm512_or_si512(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator^=(const SimdVec& o) noexcept { v_ = _mm512_xor_si512(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator<<(int count) const noexcept {
            return SimdVec(detail_avx512_int::shift_left<T>(v_, count));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator>>(int count) const noexcept {
            return SimdVec(detail_avx512_int::shift_right<T>(v_, count));
        }
        KEISAN_FORCE_INLINE SimdVec& operator<<=(int count) noexcept { *this = *this << count; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator>>=(int count) noexcept { *this = *this >> count; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return mask_type(_mm512_cmpeq_epi32_mask(v_, o.v_));
            else return mask_type(_mm512_cmpeq_epi64_mask(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return mask_type(_mm512_cmpneq_epi32_mask(v_, o.v_));
            else return mask_type(_mm512_cmpneq_epi64_mask(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(_mm512_cmplt_epi32_mask(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(_mm512_cmplt_epu32_mask(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(_mm512_cmplt_epi64_mask(v_, o.v_));
            else return mask_type(_mm512_cmplt_epu64_mask(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(_mm512_cmple_epi32_mask(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(_mm512_cmple_epu32_mask(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(_mm512_cmple_epi64_mask(v_, o.v_));
            else return mask_type(_mm512_cmple_epu64_mask(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(_mm512_cmpgt_epi32_mask(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(_mm512_cmpgt_epu32_mask(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(_mm512_cmpgt_epi64_mask(v_, o.v_));
            else return mask_type(_mm512_cmpgt_epu64_mask(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(_mm512_cmpge_epi32_mask(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(_mm512_cmpge_epu32_mask(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(_mm512_cmpge_epi64_mask(v_, o.v_));
            else return mask_type(_mm512_cmpge_epu64_mask(v_, o.v_));
        }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        if constexpr (sizeof(T) == 4) return SimdVec<T>(_mm512_mask_blend_epi32(m.m_, b.v_, a.v_));
        else return SimdVec<T>(_mm512_mask_blend_epi64(m.m_, b.v_, a.v_));
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(_mm512_min_epi32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(_mm512_min_epu32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec<T>(_mm512_min_epi64(a.v_, b.v_));
        else return SimdVec<T>(_mm512_min_epu64(a.v_, b.v_));
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(_mm512_max_epi32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(_mm512_max_epu32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec<T>(_mm512_max_epi64(a.v_, b.v_));
        else return SimdVec<T>(_mm512_max_epu64(a.v_, b.v_));
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(_mm512_abs_epi32(a.v_));
        else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec<T>(_mm512_abs_epi64(a.v_));
        else return a;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return a * b + c;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_add(const SimdVec<T>& a) noexcept {
        if constexpr (sizeof(T) == 4) {
            return static_cast<T>(static_cast<std::uint32_t>(_mm512_reduce_add_epi32(a.v_)));
        } else {
            return static_cast<T>(static_cast<std::uint64_t>(_mm512_reduce_add_epi64(a.v_)));
        }
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<T>& m) noexcept {
        return m.m_ != 0;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(m.m_);
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<T>::width;
    }

// ============================================================================
// Backend 3: x86 AVX2
// ============================================================================
#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX2__)

    namespace detail_avx2_int {

        [[nodiscard]] KEISAN_FORCE_INLINE __m256i mul_epi64(__m256i a, __m256i b) noexcept {
            const __m256i a_hi = _mm256_srli_epi64(a, 32);
            const __m256i b_hi = _mm256_srli_epi64(b, 32);
            const __m256i lo_lo = _mm256_mul_epu32(a, b);
            const __m256i lo_hi = _mm256_mul_epu32(a, b_hi);
            const __m256i hi_lo = _mm256_mul_epu32(a_hi, b);
            return _mm256_add_epi64(lo_lo, _mm256_slli_epi64(_mm256_add_epi64(lo_hi, hi_lo), 32));
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE __m256i shift_left(__m256i v, int count) noexcept {
            if (count <= 0) return v;
            if constexpr (sizeof(T) == 4) {
                return count >= 32 ? _mm256_setzero_si256() : _mm256_slli_epi32(v, count);
            } else {
                return count >= 64 ? _mm256_setzero_si256() : _mm256_slli_epi64(v, count);
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE __m256i shift_right(__m256i v, int count) noexcept {
            if (count <= 0) return v;
            if constexpr (sizeof(T) == 4) {
                if constexpr (std::is_signed_v<T>) {
                    return _mm256_srai_epi32(v, count >= 32 ? 31 : count);
                } else {
                    return count >= 32 ? _mm256_setzero_si256() : _mm256_srli_epi32(v, count);
                }
            } else {
                if constexpr (std::is_signed_v<T>) {
                    if (count >= 64) {
                        return _mm256_cmpgt_epi64(_mm256_setzero_si256(), v);
                    }
                    const __m256i m = _mm256_set1_epi64x(static_cast<long long>(std::uint64_t{1} << (63 - count)));
                    const __m256i shr = _mm256_srli_epi64(v, count);
                    return _mm256_sub_epi64(_mm256_xor_si256(shr, m), m);
                } else {
                    return count >= 64 ? _mm256_setzero_si256() : _mm256_srli_epi64(v, count);
                }
            }
        }

    } // namespace detail_avx2_int

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdTraits<T> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 8 : 4;
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdMask<T> {
        static constexpr std::size_t width = (sizeof(T) == 4) ? 8 : 4;
        __m256i m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm256_set1_epi32(-1) : _mm256_setzero_si256()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m256i m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE int movemask() const noexcept {
            if constexpr (sizeof(T) == 4) {
                return _mm256_movemask_ps(_mm256_castsi256_ps(m_));
            } else {
                return _mm256_movemask_pd(_mm256_castsi256_pd(m_));
            }
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm256_xor_si256(m_, _mm256_set1_epi32(-1)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_and_si256(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_or_si256(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(movemask()) >> lane) & 1U) != 0U;
        }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdVec<T> {
        using value_type = T;
        using mask_type = SimdMask<T>;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 8 : 4;
        __m256i v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(T s) noexcept
            : v_([s]() noexcept {
                if constexpr (sizeof(T) == 4) {
                    return _mm256_set1_epi32(static_cast<int>(static_cast<std::uint32_t>(s)));
                } else {
                    return _mm256_set1_epi64x(static_cast<long long>(static_cast<std::uint64_t>(s)));
                }
            }()) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m256i v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const T* p) noexcept {
            return SimdVec(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
        }
        KEISAN_FORCE_INLINE void storeu(T* p) const noexcept {
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v_);
        }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const T* p) noexcept {
            return SimdVec(_mm256_load_si256(reinterpret_cast<const __m256i*>(p)));
        }
        KEISAN_FORCE_INLINE void storea(T* p) const noexcept {
            _mm256_store_si256(reinterpret_cast<__m256i*>(p), v_);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE T operator[](std::size_t lane) const noexcept {
            alignas(32) T tmp[width];
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm256_sub_epi32(_mm256_setzero_si256(), v_));
            else return SimdVec(_mm256_sub_epi64(_mm256_setzero_si256(), v_));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm256_add_epi32(v_, o.v_));
            else return SimdVec(_mm256_add_epi64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm256_sub_epi32(v_, o.v_));
            else return SimdVec(_mm256_sub_epi64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm256_mullo_epi32(v_, o.v_));
            else return SimdVec(detail_avx2_int::mul_epi64(v_, o.v_));
        }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { *this = *this + o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { *this = *this - o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { *this = *this * o; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator~() const noexcept {
            return SimdVec(_mm256_xor_si256(v_, _mm256_set1_epi32(-1)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator&(const SimdVec& o) const noexcept {
            return SimdVec(_mm256_and_si256(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator|(const SimdVec& o) const noexcept {
            return SimdVec(_mm256_or_si256(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator^(const SimdVec& o) const noexcept {
            return SimdVec(_mm256_xor_si256(v_, o.v_));
        }
        KEISAN_FORCE_INLINE SimdVec& operator&=(const SimdVec& o) noexcept { v_ = _mm256_and_si256(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator|=(const SimdVec& o) noexcept { v_ = _mm256_or_si256(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator^=(const SimdVec& o) noexcept { v_ = _mm256_xor_si256(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator<<(int count) const noexcept {
            return SimdVec(detail_avx2_int::shift_left<T>(v_, count));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator>>(int count) const noexcept {
            return SimdVec(detail_avx2_int::shift_right<T>(v_, count));
        }
        KEISAN_FORCE_INLINE SimdVec& operator<<=(int count) noexcept { *this = *this << count; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator>>=(int count) noexcept { *this = *this >> count; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return mask_type(_mm256_cmpeq_epi32(v_, o.v_));
            else return mask_type(_mm256_cmpeq_epi64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept {
            return !(*this == o);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) {
                return mask_type(_mm256_cmpgt_epi32(v_, o.v_));
            } else if constexpr (std::is_same_v<T, std::uint32_t>) {
                const __m256i sb = _mm256_set1_epi32(static_cast<int>(0x80000000U));
                return mask_type(_mm256_cmpgt_epi32(_mm256_xor_si256(v_, sb), _mm256_xor_si256(o.v_, sb)));
            } else if constexpr (std::is_same_v<T, std::int64_t>) {
                return mask_type(_mm256_cmpgt_epi64(v_, o.v_));
            } else {
                const __m256i sb = _mm256_set1_epi64x(static_cast<long long>(0x8000000000000000ULL));
                return mask_type(_mm256_cmpgt_epi64(_mm256_xor_si256(v_, sb), _mm256_xor_si256(o.v_, sb)));
            }
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return o > *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return !(*this > o); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return !(*this < o); }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return SimdVec<T>(_mm256_blendv_epi8(b.v_, a.v_, m.m_));
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(_mm256_min_epi32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(_mm256_min_epu32(a.v_, b.v_));
        else return select(b < a, b, a);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(_mm256_max_epi32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(_mm256_max_epu32(a.v_, b.v_));
        else return select(a < b, b, a);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) {
            return SimdVec<T>(_mm256_abs_epi32(a.v_));
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
            const __m256i neg_mask = _mm256_cmpgt_epi64(_mm256_setzero_si256(), a.v_);
            return SimdVec<T>(_mm256_sub_epi64(_mm256_xor_si256(a.v_, neg_mask), neg_mask));
        } else {
            return a;
        }
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return a * b + c;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_add(const SimdVec<T>& a) noexcept {
        const __m128i lo = _mm256_castsi256_si128(a.v_);
        const __m128i hi = _mm256_extracti128_si256(a.v_, 1);
        if constexpr (sizeof(T) == 4) {
            const __m128i s4 = _mm_add_epi32(lo, hi);
            const __m128i s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
            return static_cast<T>(static_cast<std::uint32_t>(_mm_cvtsi128_si32(s1)));
        } else {
            const __m128i s2 = _mm_add_epi64(lo, hi);
            const __m128i s1 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
            return static_cast<T>(static_cast<std::uint64_t>(_mm_cvtsi128_si64(s1)));
        }
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<T>& m) noexcept {
        return m.movemask() != 0;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(m.movemask());
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<T>::width;
    }

// ============================================================================
// Backend 4: x86 SSE2 (also used when __AVX__ is set without __AVX2__)
// ============================================================================
#elif defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))

    namespace detail_sse2_int {

        [[nodiscard]] KEISAN_FORCE_INLINE __m128i mul_epi32(__m128i a, __m128i b) noexcept {
#if defined(__SSE4_1__)
            return _mm_mullo_epi32(a, b);
#else
            const __m128i p02 = _mm_mul_epu32(a, b);
            const __m128i p13 = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
            return _mm_unpacklo_epi32(
                _mm_shuffle_epi32(p02, _MM_SHUFFLE(0, 0, 2, 0)),
                _mm_shuffle_epi32(p13, _MM_SHUFFLE(0, 0, 2, 0))
            );
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE __m128i mul_epi64(__m128i a, __m128i b) noexcept {
            const __m128i a_hi = _mm_srli_epi64(a, 32);
            const __m128i b_hi = _mm_srli_epi64(b, 32);
            const __m128i lo_lo = _mm_mul_epu32(a, b);
            const __m128i lo_hi = _mm_mul_epu32(a, b_hi);
            const __m128i hi_lo = _mm_mul_epu32(a_hi, b);
            return _mm_add_epi64(lo_lo, _mm_slli_epi64(_mm_add_epi64(lo_hi, hi_lo), 32));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE __m128i cmpeq_epi64(__m128i a, __m128i b) noexcept {
#if defined(__SSE4_1__)
            return _mm_cmpeq_epi64(a, b);
#else
            const __m128i eq32 = _mm_cmpeq_epi32(a, b);
            return _mm_and_si128(eq32, _mm_shuffle_epi32(eq32, _MM_SHUFFLE(2, 3, 0, 1)));
#endif
        }

        [[nodiscard]] KEISAN_FORCE_INLINE __m128i cmpgt_epi64(__m128i a, __m128i b) noexcept {
#if defined(__SSE4_2__)
            return _mm_cmpgt_epi64(a, b);
#else
            const __m128i sb = _mm_set1_epi32(static_cast<int>(0x80000000U));
            const __m128i gt_hi = _mm_cmpgt_epi32(a, b);
            const __m128i eq_hi = _mm_cmpeq_epi32(a, b);
            const __m128i gt_lo_u = _mm_cmpgt_epi32(_mm_xor_si128(a, sb), _mm_xor_si128(b, sb));
            const __m128i lo_in_hi = _mm_and_si128(eq_hi, _mm_slli_epi64(gt_lo_u, 32));
            const __m128i res_hi = _mm_or_si128(gt_hi, lo_in_hi);
            return _mm_shuffle_epi32(res_hi, _MM_SHUFFLE(3, 3, 1, 1));
#endif
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE __m128i shift_left(__m128i v, int count) noexcept {
            if (count <= 0) return v;
            if constexpr (sizeof(T) == 4) {
                return count >= 32 ? _mm_setzero_si128() : _mm_slli_epi32(v, count);
            } else {
                return count >= 64 ? _mm_setzero_si128() : _mm_slli_epi64(v, count);
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE __m128i shift_right(__m128i v, int count) noexcept {
            if (count <= 0) return v;
            if constexpr (sizeof(T) == 4) {
                if constexpr (std::is_signed_v<T>) {
                    return _mm_srai_epi32(v, count >= 32 ? 31 : count);
                } else {
                    return count >= 32 ? _mm_setzero_si128() : _mm_srli_epi32(v, count);
                }
            } else {
                if constexpr (std::is_signed_v<T>) {
                    if (count >= 64) {
                        return cmpgt_epi64(_mm_setzero_si128(), v);
                    }
                    const __m128i m = _mm_set1_epi64x(static_cast<long long>(std::uint64_t{1} << (63 - count)));
                    const __m128i shr = _mm_srli_epi64(v, count);
                    return _mm_sub_epi64(_mm_xor_si128(shr, m), m);
                } else {
                    return count >= 64 ? _mm_setzero_si128() : _mm_srli_epi64(v, count);
                }
            }
        }

    } // namespace detail_sse2_int

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdTraits<T> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 4 : 2;
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdMask<T> {
        static constexpr std::size_t width = (sizeof(T) == 4) ? 4 : 2;
        __m128i m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm_set1_epi32(-1) : _mm_setzero_si128()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m128i m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE int movemask() const noexcept {
            if constexpr (sizeof(T) == 4) {
                return _mm_movemask_ps(_mm_castsi128_ps(m_));
            } else {
                return _mm_movemask_pd(_mm_castsi128_pd(m_));
            }
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm_xor_si128(m_, _mm_set1_epi32(-1)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm_and_si128(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm_or_si128(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(movemask()) >> lane) & 1U) != 0U;
        }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdVec<T> {
        using value_type = T;
        using mask_type = SimdMask<T>;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 4 : 2;
        __m128i v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(T s) noexcept
            : v_([s]() noexcept {
                if constexpr (sizeof(T) == 4) {
                    return _mm_set1_epi32(static_cast<int>(static_cast<std::uint32_t>(s)));
                } else {
                    return _mm_set1_epi64x(static_cast<long long>(static_cast<std::uint64_t>(s)));
                }
            }()) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m128i v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const T* p) noexcept {
            return SimdVec(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
        }
        KEISAN_FORCE_INLINE void storeu(T* p) const noexcept {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v_);
        }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const T* p) noexcept {
            return SimdVec(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
        }
        KEISAN_FORCE_INLINE void storea(T* p) const noexcept {
            _mm_store_si128(reinterpret_cast<__m128i*>(p), v_);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE T operator[](std::size_t lane) const noexcept {
            alignas(16) T tmp[width];
            _mm_store_si128(reinterpret_cast<__m128i*>(tmp), v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm_sub_epi32(_mm_setzero_si128(), v_));
            else return SimdVec(_mm_sub_epi64(_mm_setzero_si128(), v_));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm_add_epi32(v_, o.v_));
            else return SimdVec(_mm_add_epi64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(_mm_sub_epi32(v_, o.v_));
            else return SimdVec(_mm_sub_epi64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdVec(detail_sse2_int::mul_epi32(v_, o.v_));
            else return SimdVec(detail_sse2_int::mul_epi64(v_, o.v_));
        }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { *this = *this + o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { *this = *this - o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { *this = *this * o; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator~() const noexcept {
            return SimdVec(_mm_xor_si128(v_, _mm_set1_epi32(-1)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator&(const SimdVec& o) const noexcept {
            return SimdVec(_mm_and_si128(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator|(const SimdVec& o) const noexcept {
            return SimdVec(_mm_or_si128(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator^(const SimdVec& o) const noexcept {
            return SimdVec(_mm_xor_si128(v_, o.v_));
        }
        KEISAN_FORCE_INLINE SimdVec& operator&=(const SimdVec& o) noexcept { v_ = _mm_and_si128(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator|=(const SimdVec& o) noexcept { v_ = _mm_or_si128(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator^=(const SimdVec& o) noexcept { v_ = _mm_xor_si128(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator<<(int count) const noexcept {
            return SimdVec(detail_sse2_int::shift_left<T>(v_, count));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator>>(int count) const noexcept {
            return SimdVec(detail_sse2_int::shift_right<T>(v_, count));
        }
        KEISAN_FORCE_INLINE SimdVec& operator<<=(int count) noexcept { *this = *this << count; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator>>=(int count) noexcept { *this = *this >> count; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept {
            if constexpr (sizeof(T) == 4) return mask_type(_mm_cmpeq_epi32(v_, o.v_));
            else return mask_type(detail_sse2_int::cmpeq_epi64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept {
            return !(*this == o);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) {
                return mask_type(_mm_cmpgt_epi32(v_, o.v_));
            } else if constexpr (std::is_same_v<T, std::uint32_t>) {
                const __m128i sb = _mm_set1_epi32(static_cast<int>(0x80000000U));
                return mask_type(_mm_cmpgt_epi32(_mm_xor_si128(v_, sb), _mm_xor_si128(o.v_, sb)));
            } else if constexpr (std::is_same_v<T, std::int64_t>) {
                return mask_type(detail_sse2_int::cmpgt_epi64(v_, o.v_));
            } else {
                const __m128i sb = _mm_set1_epi64x(static_cast<long long>(0x8000000000000000ULL));
                return mask_type(detail_sse2_int::cmpgt_epi64(_mm_xor_si128(v_, sb), _mm_xor_si128(o.v_, sb)));
            }
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return o > *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return !(*this > o); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return !(*this < o); }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
#if defined(__SSE4_1__)
        return SimdVec<T>(_mm_blendv_epi8(b.v_, a.v_, m.m_));
#else
        return SimdVec<T>(_mm_or_si128(_mm_and_si128(m.m_, a.v_), _mm_andnot_si128(m.m_, b.v_)));
#endif
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
#if defined(__SSE4_1__)
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(_mm_min_epi32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(_mm_min_epu32(a.v_, b.v_));
#endif
        return select(b < a, b, a);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
#if defined(__SSE4_1__)
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(_mm_max_epi32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(_mm_max_epu32(a.v_, b.v_));
#endif
        return select(a < b, b, a);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) {
#if defined(__SSSE3__)
            return SimdVec<T>(_mm_abs_epi32(a.v_));
#else
            const __m128i sign = _mm_srai_epi32(a.v_, 31);
            return SimdVec<T>(_mm_sub_epi32(_mm_xor_si128(a.v_, sign), sign));
#endif
        } else if constexpr (std::is_same_v<T, std::int64_t>) {
            const __m128i neg_mask = detail_sse2_int::cmpgt_epi64(_mm_setzero_si128(), a.v_);
            return SimdVec<T>(_mm_sub_epi64(_mm_xor_si128(a.v_, neg_mask), neg_mask));
        } else {
            return a;
        }
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return a * b + c;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_add(const SimdVec<T>& a) noexcept {
        if constexpr (sizeof(T) == 4) {
            const __m128i s2 = _mm_add_epi32(a.v_, _mm_shuffle_epi32(a.v_, _MM_SHUFFLE(1, 0, 3, 2)));
            const __m128i s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, _MM_SHUFFLE(2, 3, 0, 1)));
            return static_cast<T>(static_cast<std::uint32_t>(_mm_cvtsi128_si32(s1)));
        } else {
            const __m128i s1 = _mm_add_epi64(a.v_, _mm_unpackhi_epi64(a.v_, a.v_));
            return static_cast<T>(static_cast<std::uint64_t>(_mm_cvtsi128_si64(s1)));
        }
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<T>& m) noexcept {
        return m.movemask() != 0;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(m.movemask());
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<T>::width;
    }

// ============================================================================
// Backend 5: ARM64 NEON
// ============================================================================
#elif defined(KEISAN_HAS_NEON)

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdTraits<T> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 4 : 2;
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdMask<T> {
        using raw_type = std::conditional_t<sizeof(T) == 4, uint32x4_t, uint64x2_t>;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 4 : 2;
        raw_type m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_([b]() noexcept {
                if constexpr (sizeof(T) == 4) return vdupq_n_u32(b ? ~std::uint32_t{0} : std::uint32_t{0});
                else return vdupq_n_u64(b ? ~std::uint64_t{0} : std::uint64_t{0});
            }()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(raw_type m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            if constexpr (sizeof(T) == 4) return SimdMask(veorq_u32(m_, vdupq_n_u32(~std::uint32_t{0})));
            else return SimdMask(veorq_u64(m_, vdupq_n_u64(~std::uint64_t{0})));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdMask(vandq_u32(m_, o.m_));
            else return SimdMask(vandq_u64(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            if constexpr (sizeof(T) == 4) return SimdMask(vorrq_u32(m_, o.m_));
            else return SimdMask(vorrq_u64(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            if constexpr (sizeof(T) == 4) {
                std::uint32_t tmp[4];
                vst1q_u32(tmp, m_);
                return tmp[lane] != 0;
            } else {
                std::uint64_t tmp[2];
                vst1q_u64(tmp, m_);
                return tmp[lane] != 0;
            }
        }
    };

    namespace detail_neon_int {
        template<typename T>
        struct vec_raw;
        template<> struct vec_raw<std::int32_t> { using type = int32x4_t; };
        template<> struct vec_raw<std::uint32_t> { using type = uint32x4_t; };
        template<> struct vec_raw<std::int64_t> { using type = int64x2_t; };
        template<> struct vec_raw<std::uint64_t> { using type = uint64x2_t; };

        [[nodiscard]] KEISAN_FORCE_INLINE int64x2_t mul_s64(int64x2_t a, int64x2_t b) noexcept {
            std::int64_t abuf[2], bbuf[2], out[2];
            vst1q_s64(abuf, a);
            vst1q_s64(bbuf, b);
            out[0] = detail_int::wrap_mul(abuf[0], bbuf[0]);
            out[1] = detail_int::wrap_mul(abuf[1], bbuf[1]);
            return vld1q_s64(out);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE uint64x2_t mul_u64(uint64x2_t a, uint64x2_t b) noexcept {
            std::uint64_t abuf[2], bbuf[2], out[2];
            vst1q_u64(abuf, a);
            vst1q_u64(bbuf, b);
            out[0] = abuf[0] * bbuf[0];
            out[1] = abuf[1] * bbuf[1];
            return vld1q_u64(out);
        }
    } // namespace detail_neon_int

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdVec<T> {
        using value_type = T;
        using mask_type = SimdMask<T>;
        using raw_type = typename detail_neon_int::vec_raw<T>::type;
        static constexpr std::size_t width = (sizeof(T) == 4) ? 4 : 2;
        raw_type v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(T s) noexcept
            : v_([s]() noexcept {
                if constexpr (std::is_same_v<T, std::int32_t>) return vdupq_n_s32(s);
                else if constexpr (std::is_same_v<T, std::uint32_t>) return vdupq_n_u32(s);
                else if constexpr (std::is_same_v<T, std::int64_t>) return vdupq_n_s64(s);
                else return vdupq_n_u64(s);
            }()) {}
        KEISAN_FORCE_INLINE explicit SimdVec(raw_type v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const T* p) noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vld1q_s32(p));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vld1q_u32(p));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(vld1q_s64(p));
            else return SimdVec(vld1q_u64(p));
        }
        KEISAN_FORCE_INLINE void storeu(T* p) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) vst1q_s32(p, v_);
            else if constexpr (std::is_same_v<T, std::uint32_t>) vst1q_u32(p, v_);
            else if constexpr (std::is_same_v<T, std::int64_t>) vst1q_s64(p, v_);
            else vst1q_u64(p, v_);
        }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const T* p) noexcept {
            return loadu(std::assume_aligned<16>(p));
        }
        KEISAN_FORCE_INLINE void storea(T* p) const noexcept {
            storeu(std::assume_aligned<16>(p));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE T operator[](std::size_t lane) const noexcept {
            alignas(16) T tmp[width];
            storeu(tmp);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vsubq_s32(vdupq_n_s32(0), v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vsubq_u32(vdupq_n_u32(0), v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(vsubq_s64(vdupq_n_s64(0), v_));
            else return SimdVec(vsubq_u64(vdupq_n_u64(0), v_));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vaddq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vaddq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(vaddq_s64(v_, o.v_));
            else return SimdVec(vaddq_u64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vsubq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vsubq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(vsubq_s64(v_, o.v_));
            else return SimdVec(vsubq_u64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vmulq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vmulq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(detail_neon_int::mul_s64(v_, o.v_));
            else return SimdVec(detail_neon_int::mul_u64(v_, o.v_));
        }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { *this = *this + o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { *this = *this - o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { *this = *this * o; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator~() const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vmvnq_s32(v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vmvnq_u32(v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(veorq_s64(v_, vdupq_n_s64(-1)));
            else return SimdVec(veorq_u64(v_, vdupq_n_u64(~std::uint64_t{0})));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator&(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vandq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vandq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(vandq_s64(v_, o.v_));
            else return SimdVec(vandq_u64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator|(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vorrq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vorrq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(vorrq_s64(v_, o.v_));
            else return SimdVec(vorrq_u64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator^(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(veorq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(veorq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(veorq_s64(v_, o.v_));
            else return SimdVec(veorq_u64(v_, o.v_));
        }
        KEISAN_FORCE_INLINE SimdVec& operator&=(const SimdVec& o) noexcept { *this = *this & o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator|=(const SimdVec& o) noexcept { *this = *this | o; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator^=(const SimdVec& o) noexcept { *this = *this ^ o; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator<<(int count) const noexcept {
            constexpr int bits = static_cast<int>(sizeof(T) * 8);
            if (count <= 0) return *this;
            if (count >= bits) return SimdVec(T{0});
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vshlq_s32(v_, vdupq_n_s32(count)));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vshlq_u32(v_, vdupq_n_s32(count)));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(vshlq_s64(v_, vdupq_n_s64(count)));
            else return SimdVec(vshlq_u64(v_, vdupq_n_s64(count)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator>>(int count) const noexcept {
            constexpr int bits = static_cast<int>(sizeof(T) * 8);
            if (count <= 0) return *this;
            if (count >= bits) {
                if constexpr (std::is_signed_v<T>) {
                    const int c = bits - 1;
                    if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vshlq_s32(v_, vdupq_n_s32(-c)));
                    else return SimdVec(vshlq_s64(v_, vdupq_n_s64(-c)));
                } else {
                    return SimdVec(T{0});
                }
            }
            if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec(vshlq_s32(v_, vdupq_n_s32(-count)));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec(vshlq_u32(v_, vdupq_n_s32(-count)));
            else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec(vshlq_s64(v_, vdupq_n_s64(-count)));
            else return SimdVec(vshlq_u64(v_, vdupq_n_s64(-count)));
        }
        KEISAN_FORCE_INLINE SimdVec& operator<<=(int count) noexcept { *this = *this << count; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator>>=(int count) noexcept { *this = *this >> count; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(vceqq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(vceqq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(vceqq_s64(v_, o.v_));
            else return mask_type(vceqq_u64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return !(*this == o); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(vcltq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(vcltq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(vcltq_s64(v_, o.v_));
            else return mask_type(vcltq_u64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(vcleq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(vcleq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(vcleq_s64(v_, o.v_));
            else return mask_type(vcleq_u64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(vcgtq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(vcgtq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(vcgtq_s64(v_, o.v_));
            else return mask_type(vcgtq_u64(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept {
            if constexpr (std::is_same_v<T, std::int32_t>) return mask_type(vcgeq_s32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::uint32_t>) return mask_type(vcgeq_u32(v_, o.v_));
            else if constexpr (std::is_same_v<T, std::int64_t>) return mask_type(vcgeq_s64(v_, o.v_));
            else return mask_type(vcgeq_u64(v_, o.v_));
        }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(vbslq_s32(m.m_, a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(vbslq_u32(m.m_, a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec<T>(vbslq_s64(m.m_, a.v_, b.v_));
        else return SimdVec<T>(vbslq_u64(m.m_, a.v_, b.v_));
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(vminq_s32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(vminq_u32(a.v_, b.v_));
        else return select(b < a, b, a);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(vmaxq_s32(a.v_, b.v_));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return SimdVec<T>(vmaxq_u32(a.v_, b.v_));
        else return select(a < b, b, a);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return SimdVec<T>(vabsq_s32(a.v_));
        else if constexpr (std::is_same_v<T, std::int64_t>) return SimdVec<T>(vabsq_s64(a.v_));
        else return a;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return a * b + c;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_add(const SimdVec<T>& a) noexcept {
        if constexpr (std::is_same_v<T, std::int32_t>) return static_cast<std::int32_t>(vaddvq_u32(vreinterpretq_u32_s32(a.v_)));
        else if constexpr (std::is_same_v<T, std::uint32_t>) return vaddvq_u32(a.v_);
        else if constexpr (std::is_same_v<T, std::int64_t>) return static_cast<std::int64_t>(vaddvq_u64(vreinterpretq_u64_s64(a.v_)));
        else return vaddvq_u64(a.v_);
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<T>& m) noexcept {
        if constexpr (sizeof(T) == 4) return vmaxvq_u32(m.m_) != 0;
        else return vmaxvq_u32(vreinterpretq_u32_u64(m.m_)) != 0;
    }
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        for (std::size_t lane = 0; lane < SimdMask<T>::width; ++lane) {
            if (m[lane]) return lane;
        }
        return SimdMask<T>::width;
    }

// ============================================================================
// Backend 6: Portable scalar fallback
// ============================================================================
#else

    // SimdTraits<T> stays is_supported = false, width = 1 (matching float/double on scalar).
    // Specialize SimdVec<T> directly for 32/64-bit integers so wrapping arithmetic,
    // bitwise ops, and safe shifts are available without modifying scalar.hpp.
    template<typename T>
        requires detail_int::is_supported_int_v<T>
    struct SimdVec<T> {
        using value_type = T;
        using mask_type = SimdMask<T>;
        static constexpr std::size_t width = 1;
        T v_{};

        constexpr SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE constexpr explicit SimdVec(T s) noexcept : v_(s) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return 1; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const T* p) noexcept { return SimdVec(*p); }
        KEISAN_FORCE_INLINE void storeu(T* p) const noexcept { *p = v_; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const T* p) noexcept { return SimdVec(*p); }
        KEISAN_FORCE_INLINE void storea(T* p) const noexcept { *p = v_; }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T operator[](std::size_t) const noexcept { return v_; }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator-() const noexcept {
            return SimdVec(detail_int::wrap_neg(v_));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator+(const SimdVec& o) const noexcept {
            return SimdVec(detail_int::wrap_add(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator-(const SimdVec& o) const noexcept {
            return SimdVec(detail_int::wrap_sub(v_, o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator*(const SimdVec& o) const noexcept {
            return SimdVec(detail_int::wrap_mul(v_, o.v_));
        }

        KEISAN_FORCE_INLINE constexpr SimdVec& operator+=(const SimdVec& o) noexcept { *this = *this + o; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator-=(const SimdVec& o) noexcept { *this = *this - o; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator*=(const SimdVec& o) noexcept { *this = *this * o; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator~() const noexcept {
            return SimdVec(static_cast<T>(~static_cast<std::make_unsigned_t<T>>(v_)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator&(const SimdVec& o) const noexcept {
            return SimdVec(static_cast<T>(v_ & o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator|(const SimdVec& o) const noexcept {
            return SimdVec(static_cast<T>(v_ | o.v_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator^(const SimdVec& o) const noexcept {
            return SimdVec(static_cast<T>(v_ ^ o.v_));
        }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator&=(const SimdVec& o) noexcept { *this = *this & o; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator|=(const SimdVec& o) noexcept { *this = *this | o; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator^=(const SimdVec& o) noexcept { *this = *this ^ o; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator<<(int count) const noexcept {
            return SimdVec(detail_int::safe_shl(v_, count));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator>>(int count) const noexcept {
            return SimdVec(detail_int::safe_shr(v_, count));
        }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator<<=(int count) noexcept { *this = *this << count; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator>>=(int count) noexcept { *this = *this >> count; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator==(const SimdVec& o) const noexcept { return mask_type(v_ == o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(v_ != o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator<(const SimdVec& o) const noexcept { return mask_type(v_ < o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(v_ <= o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator>(const SimdVec& o) const noexcept { return mask_type(v_ > o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(v_ >= o.v_); }
    };

    template<typename T>
        requires detail_int::is_supported_int_v<T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> fma(
        const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return a * b + c;
    }

#endif

} // namespace keisan::simd
