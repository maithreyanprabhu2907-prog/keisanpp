#pragma once

// keisan/simd/backends/std_simd.hpp - C++26 std::simd backend

#include "../traits.hpp"

namespace keisan::simd {

#if defined(KEISAN_HAS_STD_SIMD)

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    struct SimdTraits<T> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = std::simd::vec<T>::size();
    };

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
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
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    struct SimdVec<T> {
        using value_type = T;
        using mask_type = SimdMask<T>;
        using raw_type = std::simd::vec<T>;
        static constexpr std::size_t width = raw_type::size();
        raw_type v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(T s) noexcept : v_(s) {}
        KEISAN_FORCE_INLINE constexpr explicit SimdVec(raw_type v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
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
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(-v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(v_ + o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(v_ - o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(v_ * o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(v_ / o.v_); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ += o.v_; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ -= o.v_; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ *= o.v_; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ /= o.v_; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(v_ == o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(v_ != o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(v_ < o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(v_ <= o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(v_ > o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(v_ >= o.v_); }
    };

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return SimdVec<T>(std::simd::select(m.m_, a.v_, b.v_));
    }

    namespace detail_std_simd {
        using std::abs;
        using std::fma;
        using std::sqrt;

        template<typename X>
        concept has_adl_abs = requires(const X& x) { abs(x); };

        template<typename X>
        concept has_adl_fma = requires(const X& x) { fma(x, x, x); };

        template<typename X>
        concept has_adl_sqrt = requires(const X& x) { sqrt(x); };

        template<typename K>
        concept has_adl_reduce_min_index = requires(const K& k) { reduce_min_index(k); };

        template<typename Raw, typename Bits>
        struct has_rebind_int_vec : std::false_type {};

        template<typename Raw, typename Bits>
            requires requires { typename std::simd::rebind_t<Bits, Raw>; }
        struct has_rebind_int_vec<Raw, Bits> : std::bool_constant<
            std::is_trivially_copyable_v<Raw> &&
            std::is_trivially_copyable_v<std::simd::rebind_t<Bits, Raw>> &&
            sizeof(std::simd::rebind_t<Bits, Raw>) == sizeof(Raw) &&
            requires(const std::simd::rebind_t<Bits, Raw>& iv, Bits mask) {
                iv & std::simd::rebind_t<Bits, Raw>(mask);
            }> {};
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        using raw_type = typename SimdVec<T>::raw_type;
        using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
        if constexpr (detail_std_simd::has_adl_abs<raw_type>) {
            using std::abs;
            return SimdVec<T>(abs(a.v_));
        } else if constexpr (std::numeric_limits<T>::is_iec559 &&
                             (sizeof(T) == 4 || sizeof(T) == 8) &&
                             detail_std_simd::has_rebind_int_vec<raw_type, Bits>::value) {
            // IEEE 754 abs clears the sign bit (including -0.0 and -qNaN) without raising FE_INVALID.
            using IntVec = std::simd::rebind_t<Bits, raw_type>;
            constexpr Bits sign_clear = ~Bits{0} >> 1;
            const IntVec masked = std::bit_cast<IntVec>(a.v_) & IntVec(sign_clear);
            return SimdVec<T>(std::bit_cast<raw_type>(masked));
        } else {
            return SimdVec<T>(raw_type([&](std::size_t i) noexcept -> T {
                return std::fabs(a.v_[i]);
            }));
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        using raw_type = typename SimdVec<T>::raw_type;
        if constexpr (detail_std_simd::has_adl_fma<raw_type>) {
            using std::fma;
            return SimdVec<T>(fma(a.v_, b.v_, c.v_));
        }
#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
        else if constexpr (std::is_same_v<T, double> && SimdVec<T>::width == 8 &&
                             sizeof(raw_type) == sizeof(__m512d) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm512_fmadd_pd(
                __builtin_bit_cast(__m512d, a.v_),
                __builtin_bit_cast(__m512d, b.v_),
                __builtin_bit_cast(__m512d, c.v_))));
        } else if constexpr (std::is_same_v<T, float> && SimdVec<T>::width == 16 &&
                             sizeof(raw_type) == sizeof(__m512) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm512_fmadd_ps(
                __builtin_bit_cast(__m512, a.v_),
                __builtin_bit_cast(__m512, b.v_),
                __builtin_bit_cast(__m512, c.v_))));
        }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__) && defined(__FMA__)
        else if constexpr (std::is_same_v<T, double> && SimdVec<T>::width == 4 &&
                             sizeof(raw_type) == sizeof(__m256d) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm256_fmadd_pd(
                __builtin_bit_cast(__m256d, a.v_),
                __builtin_bit_cast(__m256d, b.v_),
                __builtin_bit_cast(__m256d, c.v_))));
        } else if constexpr (std::is_same_v<T, float> && SimdVec<T>::width == 8 &&
                             sizeof(raw_type) == sizeof(__m256) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm256_fmadd_ps(
                __builtin_bit_cast(__m256, a.v_),
                __builtin_bit_cast(__m256, b.v_),
                __builtin_bit_cast(__m256, c.v_))));
        }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__FMA__) && \
    (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
        else if constexpr (std::is_same_v<T, double> && SimdVec<T>::width == 2 &&
                             sizeof(raw_type) == sizeof(__m128d) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm_fmadd_pd(
                __builtin_bit_cast(__m128d, a.v_),
                __builtin_bit_cast(__m128d, b.v_),
                __builtin_bit_cast(__m128d, c.v_))));
        } else if constexpr (std::is_same_v<T, float> && SimdVec<T>::width == 4 &&
                             sizeof(raw_type) == sizeof(__m128) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm_fmadd_ps(
                __builtin_bit_cast(__m128, a.v_),
                __builtin_bit_cast(__m128, b.v_),
                __builtin_bit_cast(__m128, c.v_))));
        }
#endif
#if defined(KEISAN_HAS_NEON)
        else if constexpr (std::is_same_v<T, double> && SimdVec<T>::width == 2 &&
                             sizeof(raw_type) == sizeof(float64x2_t) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, vfmaq_f64(
                __builtin_bit_cast(float64x2_t, c.v_),
                __builtin_bit_cast(float64x2_t, a.v_),
                __builtin_bit_cast(float64x2_t, b.v_))));
        } else if constexpr (std::is_same_v<T, float> && SimdVec<T>::width == 4 &&
                             sizeof(raw_type) == sizeof(float32x4_t) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, vfmaq_f32(
                __builtin_bit_cast(float32x4_t, c.v_),
                __builtin_bit_cast(float32x4_t, a.v_),
                __builtin_bit_cast(float32x4_t, b.v_))));
        }
#endif
#endif // __GNUC__ || __clang__ || _MSC_VER
        else {
            return SimdVec<T>(raw_type([&](std::size_t i) noexcept -> T {
                return std::fma(a.v_[i], b.v_[i], c.v_[i]);
            }));
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sqrt(const SimdVec<T>& a) noexcept {
        using raw_type = typename SimdVec<T>::raw_type;
        if constexpr (detail_std_simd::has_adl_sqrt<raw_type>) {
            using std::sqrt;
            return SimdVec<T>(sqrt(a.v_));
        }
#if defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
        else if constexpr (std::is_same_v<T, double> && SimdVec<T>::width == 8 &&
                             sizeof(raw_type) == sizeof(__m512d) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm512_sqrt_pd(
                __builtin_bit_cast(__m512d, a.v_))));
        } else if constexpr (std::is_same_v<T, float> && SimdVec<T>::width == 16 &&
                             sizeof(raw_type) == sizeof(__m512) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm512_sqrt_ps(
                __builtin_bit_cast(__m512, a.v_))));
        }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
        else if constexpr (std::is_same_v<T, double> && SimdVec<T>::width == 4 &&
                             sizeof(raw_type) == sizeof(__m256d) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm256_sqrt_pd(
                __builtin_bit_cast(__m256d, a.v_))));
        } else if constexpr (std::is_same_v<T, float> && SimdVec<T>::width == 8 &&
                             sizeof(raw_type) == sizeof(__m256) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm256_sqrt_ps(
                __builtin_bit_cast(__m256, a.v_))));
        }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && \
    (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
        else if constexpr (std::is_same_v<T, double> && SimdVec<T>::width == 2 &&
                             sizeof(raw_type) == sizeof(__m128d) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm_sqrt_pd(
                __builtin_bit_cast(__m128d, a.v_))));
        } else if constexpr (std::is_same_v<T, float> && SimdVec<T>::width == 4 &&
                             sizeof(raw_type) == sizeof(__m128) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, _mm_sqrt_ps(
                __builtin_bit_cast(__m128, a.v_))));
        }
#endif
#if defined(KEISAN_HAS_NEON)
        else if constexpr (std::is_same_v<T, double> && SimdVec<T>::width == 2 &&
                             sizeof(raw_type) == sizeof(float64x2_t) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, vsqrtq_f64(
                __builtin_bit_cast(float64x2_t, a.v_))));
        } else if constexpr (std::is_same_v<T, float> && SimdVec<T>::width == 4 &&
                             sizeof(raw_type) == sizeof(float32x4_t) &&
                             std::is_trivially_copyable_v<raw_type>) {
            return SimdVec<T>(__builtin_bit_cast(raw_type, vsqrtq_f32(
                __builtin_bit_cast(float32x4_t, a.v_))));
        }
#endif
#endif // __GNUC__ || __clang__ || _MSC_VER
        else {
            return SimdVec<T>(raw_type([&](std::size_t i) noexcept -> T {
                return std::sqrt(a.v_[i]);
            }));
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select(b < a, b, a);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select(a < b, b, a);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_add(const SimdVec<T>& a) noexcept {
        return std::simd::reduce(a.v_);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<T>& m) noexcept {
        return std::simd::any_of(m.m_);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        using raw_mask = typename SimdMask<T>::raw_type;
        if constexpr (detail_std_simd::has_adl_reduce_min_index<raw_mask>) {
            return std::simd::any_of(m.m_)
                ? static_cast<std::size_t>(reduce_min_index(m.m_))
                : SimdMask<T>::width;
        } else if constexpr (SimdMask<T>::width <= 64 &&
                             requires(const raw_mask& k) { k.to_ullong(); }) {
            const unsigned long long bits = m.m_.to_ullong();
            return bits ? static_cast<std::size_t>(std::countr_zero(bits)) : SimdMask<T>::width;
        } else if constexpr (SimdMask<T>::width <= 64 &&
                             requires(const raw_mask& k) { k.to_bitset().to_ullong(); }) {
            const unsigned long long bits = m.m_.to_bitset().to_ullong();
            return bits ? static_cast<std::size_t>(std::countr_zero(bits)) : SimdMask<T>::width;
        } else {
            if (!std::simd::any_of(m.m_)) return SimdMask<T>::width;
            for (std::size_t lane = 0; lane < SimdMask<T>::width; ++lane) {
                if (m[lane]) return lane;
            }
            return SimdMask<T>::width;
        }
    }

#endif // KEISAN_HAS_STD_SIMD

} // namespace keisan::simd
