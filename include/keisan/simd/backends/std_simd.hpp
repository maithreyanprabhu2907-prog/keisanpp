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

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        using std::abs;
        if constexpr (requires(const typename SimdVec<T>::raw_type& x) { abs(x); }) {
            return SimdVec<T>(abs(a.v_));
        } else {
            // IEEE 754 abs clears the sign bit (including -0.0 and -qNaN) without raising FE_INVALID.
            alignas(64) T buf[SimdVec<T>::width];
            a.storeu(buf);
            for (std::size_t i = 0; i < SimdVec<T>::width; ++i) {
                buf[i] = std::fabs(buf[i]);
            }
            return SimdVec<T>::loadu(buf);
        }
    }

    namespace detail_std_simd {
        using std::sqrt;
        template<typename X>
        concept has_adl_sqrt = requires(const X& x) { sqrt(x); };

        template<typename T, std::size_t W>
        KEISAN_FORCE_INLINE void fma_lanes(
            T* KEISAN_RESTRICT dst,
            const T* KEISAN_RESTRICT a,
            const T* KEISAN_RESTRICT b,
            const T* KEISAN_RESTRICT c) noexcept {
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            if constexpr (std::is_same_v<T, double> && W == 8) {
                _mm512_store_pd(dst, _mm512_fmadd_pd(_mm512_load_pd(a), _mm512_load_pd(b), _mm512_load_pd(c)));
                return;
            } else if constexpr (std::is_same_v<T, float> && W == 16) {
                _mm512_store_ps(dst, _mm512_fmadd_ps(_mm512_load_ps(a), _mm512_load_ps(b), _mm512_load_ps(c)));
                return;
            }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__) && defined(__FMA__)
            if constexpr (std::is_same_v<T, double> && W == 4) {
                _mm256_store_pd(dst, _mm256_fmadd_pd(_mm256_load_pd(a), _mm256_load_pd(b), _mm256_load_pd(c)));
                return;
            } else if constexpr (std::is_same_v<T, float> && W == 8) {
                _mm256_store_ps(dst, _mm256_fmadd_ps(_mm256_load_ps(a), _mm256_load_ps(b), _mm256_load_ps(c)));
                return;
            }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__FMA__) && \
    (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            if constexpr (std::is_same_v<T, double> && W == 2) {
                _mm_store_pd(dst, _mm_fmadd_pd(_mm_load_pd(a), _mm_load_pd(b), _mm_load_pd(c)));
                return;
            } else if constexpr (std::is_same_v<T, float> && W == 4) {
                _mm_store_ps(dst, _mm_fmadd_ps(_mm_load_ps(a), _mm_load_ps(b), _mm_load_ps(c)));
                return;
            }
#endif
#if defined(KEISAN_HAS_NEON)
            if constexpr (std::is_same_v<T, double> && W == 2) {
                vst1q_f64(dst, vfmaq_f64(vld1q_f64(c), vld1q_f64(a), vld1q_f64(b)));
                return;
            } else if constexpr (std::is_same_v<T, float> && W == 4) {
                vst1q_f32(dst, vfmaq_f32(vld1q_f32(c), vld1q_f32(a), vld1q_f32(b)));
                return;
            }
#endif
            for (std::size_t i = 0; i < W; ++i) {
                dst[i] = std::fma(a[i], b[i], c[i]);
            }
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        using std::fma;
        if constexpr (requires(const typename SimdVec<T>::raw_type& x) { fma(x, x, x); }) {
            return SimdVec<T>(fma(a.v_, b.v_, c.v_));
        } else {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) T ba[W], bb[W], bc[W], bo[W];
            a.storeu(ba);
            b.storeu(bb);
            c.storeu(bc);
            detail_std_simd::fma_lanes<T, W>(bo, ba, bb, bc);
            return SimdVec<T>::loadu(bo);
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sqrt(const SimdVec<T>& a) noexcept {
        if constexpr (detail_std_simd::has_adl_sqrt<typename SimdVec<T>::raw_type>) {
            using std::sqrt;
            return SimdVec<T>(sqrt(a.v_));
        } else {
            alignas(64) T buf[SimdVec<T>::width];
            a.storeu(buf);
            for (std::size_t i = 0; i < SimdVec<T>::width; ++i) {
                buf[i] = std::sqrt(buf[i]);
            }
            return SimdVec<T>::loadu(buf);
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
        for (std::size_t lane = 0; lane < SimdMask<T>::width; ++lane) {
            if (m[lane]) return lane;
        }
        return SimdMask<T>::width;
    }

#endif // KEISAN_HAS_STD_SIMD

} // namespace keisan::simd
