#pragma once

// keisan/simd/complex.hpp - SimdVec<std::complex<T>> specialization

#include "ops.hpp"
#include <complex>
#include <limits>

namespace keisan::simd {

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    struct SimdTraits<std::complex<T>> {
        static constexpr bool is_supported = SimdTraits<T>::is_supported;
        static constexpr std::size_t width = SimdTraits<T>::width;
    };

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    struct SimdVec<std::complex<T>> {
        using value_type = std::complex<T>;
        using real_vec = SimdVec<T>;
        static constexpr std::size_t width = real_vec::width;
        real_vec re_{};
        real_vec im_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(value_type s) noexcept
            : re_(s.real()), im_(s.imag()) {}
        KEISAN_FORCE_INLINE SimdVec(real_vec re, real_vec im) noexcept
            : re_(re), im_(im) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }

        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const value_type* p) noexcept {
#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
            if constexpr (std::is_same_v<T, double>) {
                const float64x2x2_t d = vld2q_f64(reinterpret_cast<const double*>(p));
                return SimdVec(real_vec(d.val[0]), real_vec(d.val[1]));
            } else {
                const float32x4x2_t d = vld2q_f32(reinterpret_cast<const float*>(p));
                return SimdVec(real_vec(d.val[0]), real_vec(d.val[1]));
            }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            const T* raw = reinterpret_cast<const T*>(p);
            if constexpr (std::is_same_v<T, double>) {
                const __m512d lo = _mm512_loadu_pd(raw);
                const __m512d hi = _mm512_loadu_pd(raw + 8);
                const __m512i idx_re = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
                const __m512i idx_im = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
                return SimdVec(
                    real_vec(_mm512_permutex2var_pd(lo, idx_re, hi)),
                    real_vec(_mm512_permutex2var_pd(lo, idx_im, hi))
                );
            } else {
                const __m512 lo = _mm512_loadu_ps(raw);
                const __m512 hi = _mm512_loadu_ps(raw + 16);
                const __m512i idx_re = _mm512_setr_epi32(
                    0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
                const __m512i idx_im = _mm512_setr_epi32(
                    1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
                return SimdVec(
                    real_vec(_mm512_permutex2var_ps(lo, idx_re, hi)),
                    real_vec(_mm512_permutex2var_ps(lo, idx_im, hi))
                );
            }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            const T* raw = reinterpret_cast<const T*>(p);
            if constexpr (std::is_same_v<T, double>) {
                const __m256d lo = _mm256_loadu_pd(raw);
                const __m256d hi = _mm256_loadu_pd(raw + 4);
                const __m256d p0 = _mm256_permute2f128_pd(lo, hi, 0x20);
                const __m256d p1 = _mm256_permute2f128_pd(lo, hi, 0x31);
                return SimdVec(
                    real_vec(_mm256_unpacklo_pd(p0, p1)),
                    real_vec(_mm256_unpackhi_pd(p0, p1))
                );
            } else {
                const __m256 lo = _mm256_loadu_ps(raw);
                const __m256 hi = _mm256_loadu_ps(raw + 8);
                const __m256 p0 = _mm256_permute2f128_ps(lo, hi, 0x20);
                const __m256 p1 = _mm256_permute2f128_ps(lo, hi, 0x31);
                return SimdVec(
                    real_vec(_mm256_shuffle_ps(p0, p1, _MM_SHUFFLE(2, 0, 2, 0))),
                    real_vec(_mm256_shuffle_ps(p0, p1, _MM_SHUFFLE(3, 1, 3, 1)))
                );
            }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            const T* raw = reinterpret_cast<const T*>(p);
            if constexpr (std::is_same_v<T, double>) {
                const __m128d lo = _mm_loadu_pd(raw);
                const __m128d hi = _mm_loadu_pd(raw + 2);
                return SimdVec(
                    real_vec(_mm_unpacklo_pd(lo, hi)),
                    real_vec(_mm_unpackhi_pd(lo, hi))
                );
            } else {
                const __m128 lo = _mm_loadu_ps(raw);
                const __m128 hi = _mm_loadu_ps(raw + 4);
                return SimdVec(
                    real_vec(_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0))),
                    real_vec(_mm_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1)))
                );
            }
#else
            const T* raw = reinterpret_cast<const T*>(p);
            alignas(alignof(real_vec)) T re_buf[width];
            alignas(alignof(real_vec)) T im_buf[width];
            for (std::size_t k = 0; k < width; ++k) {
                re_buf[k] = raw[2 * k];
                im_buf[k] = raw[2 * k + 1];
            }
            return SimdVec(real_vec::loada(re_buf), real_vec::loada(im_buf));
#endif
        }

        KEISAN_FORCE_INLINE void storeu(value_type* p) const noexcept {
#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
            if constexpr (std::is_same_v<T, double>) {
                const float64x2x2_t d{{re_.v_, im_.v_}};
                vst2q_f64(reinterpret_cast<double*>(p), d);
            } else {
                const float32x4x2_t d{{re_.v_, im_.v_}};
                vst2q_f32(reinterpret_cast<float*>(p), d);
            }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            T* raw = reinterpret_cast<T*>(p);
            if constexpr (std::is_same_v<T, double>) {
                const __m512i idx_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
                const __m512i idx_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
                _mm512_storeu_pd(raw, _mm512_permutex2var_pd(re_.v_, idx_lo, im_.v_));
                _mm512_storeu_pd(raw + 8, _mm512_permutex2var_pd(re_.v_, idx_hi, im_.v_));
            } else {
                const __m512i idx_lo = _mm512_setr_epi32(
                    0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
                const __m512i idx_hi = _mm512_setr_epi32(
                    8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
                _mm512_storeu_ps(raw, _mm512_permutex2var_ps(re_.v_, idx_lo, im_.v_));
                _mm512_storeu_ps(raw + 16, _mm512_permutex2var_ps(re_.v_, idx_hi, im_.v_));
            }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            T* raw = reinterpret_cast<T*>(p);
            if constexpr (std::is_same_v<T, double>) {
                const __m256d t0 = _mm256_unpacklo_pd(re_.v_, im_.v_);
                const __m256d t1 = _mm256_unpackhi_pd(re_.v_, im_.v_);
                _mm256_storeu_pd(raw, _mm256_permute2f128_pd(t0, t1, 0x20));
                _mm256_storeu_pd(raw + 4, _mm256_permute2f128_pd(t0, t1, 0x31));
            } else {
                const __m256 t0 = _mm256_unpacklo_ps(re_.v_, im_.v_);
                const __m256 t1 = _mm256_unpackhi_ps(re_.v_, im_.v_);
                _mm256_storeu_ps(raw, _mm256_permute2f128_ps(t0, t1, 0x20));
                _mm256_storeu_ps(raw + 8, _mm256_permute2f128_ps(t0, t1, 0x31));
            }
#elif !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && \
      (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            T* raw = reinterpret_cast<T*>(p);
            if constexpr (std::is_same_v<T, double>) {
                _mm_storeu_pd(raw, _mm_unpacklo_pd(re_.v_, im_.v_));
                _mm_storeu_pd(raw + 2, _mm_unpackhi_pd(re_.v_, im_.v_));
            } else {
                _mm_storeu_ps(raw, _mm_unpacklo_ps(re_.v_, im_.v_));
                _mm_storeu_ps(raw + 4, _mm_unpackhi_ps(re_.v_, im_.v_));
            }
#else
            T* raw = reinterpret_cast<T*>(p);
            alignas(alignof(real_vec)) T re_buf[width];
            alignas(alignof(real_vec)) T im_buf[width];
            re_.storea(re_buf);
            im_.storea(im_buf);
            for (std::size_t k = 0; k < width; ++k) {
                raw[2 * k] = re_buf[k];
                raw[2 * k + 1] = im_buf[k];
            }
#endif
        }

        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const value_type* p) noexcept {
            return loadu(p);
        }

        KEISAN_FORCE_INLINE void storea(value_type* p) const noexcept {
            storeu(p);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE value_type operator[](std::size_t lane) const noexcept {
            return value_type(re_[lane], im_[lane]);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(-re_, -im_);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept {
            return SimdVec(re_ + o.re_, im_ + o.im_);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept {
            return SimdVec(re_ - o.re_, im_ - o.im_);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept {
            return SimdVec(
                re_ * o.re_ - im_ * o.im_,
                re_ * o.im_ + im_ * o.re_
            );
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept {
            // Smith's scaled complex division to prevent denominator overflow/underflow
            const auto c_ge_d = abs(o.re_) >= abs(o.im_);
            const real_vec r = select(c_ge_d, o.im_ / o.re_, o.re_ / o.im_);
            const real_vec denom = select(c_ge_d, o.re_ + o.im_ * r, o.im_ + o.re_ * r);
            const real_vec num_re = select(c_ge_d, re_ + im_ * r, re_ * r + im_);
            const real_vec num_im = select(c_ge_d, im_ - re_ * r, im_ * r - re_);
            return SimdVec(num_re / denom, num_im / denom);
        }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept {
            re_ += o.re_;
            im_ += o.im_;
            return *this;
        }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept {
            re_ -= o.re_;
            im_ -= o.im_;
            return *this;
        }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept {
            *this = (*this) * o;
            return *this;
        }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept {
            *this = (*this) / o;
            return *this;
        }
    };

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<std::complex<T>> conj(const SimdVec<std::complex<T>>& a) noexcept {
        return SimdVec<std::complex<T>>(a.re_, -a.im_);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<std::complex<T>> conj_mul(
        const SimdVec<std::complex<T>>& a,
        const SimdVec<std::complex<T>>& b) noexcept {
        return SimdVec<std::complex<T>>(
            a.re_ * b.re_ + a.im_ * b.im_,
            a.re_ * b.im_ - a.im_ * b.re_
        );
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> mag2(const SimdVec<std::complex<T>>& a) noexcept {
        return a.re_ * a.re_ + a.im_ * a.im_;
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<std::complex<T>>& a) noexcept {
        using V = SimdVec<T>;
        const V ar = abs(a.re_);
        const V ai = abs(a.im_);
        const V inf_v(std::numeric_limits<T>::infinity());
        const auto is_inf = (ar == inf_v) || (ai == inf_v);
        const auto is_nan = (ar != ar) || (ai != ai);
        const V m = max(ar, ai);
        const V mn = min(ar, ai);
        const auto is_zero = (ar == V(T{0})) && (ai == V(T{0}));
        const auto special = is_zero || is_inf || is_nan;
        const V safe_m = select(special, V(T{1}), m);
        const V r = mn / safe_m;
        const V hyp = m * sqrt(V(T{1}) + r * r);
        const V nan_v(std::numeric_limits<T>::quiet_NaN());
        const V special_val = select(is_inf, inf_v, select(is_nan, nan_v, V(T{0})));
        return select(special, special_val, hyp);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<std::complex<T>> fma(
        const SimdVec<std::complex<T>>& a,
        const SimdVec<std::complex<T>>& b,
        const SimdVec<std::complex<T>>& c) noexcept {
        return SimdVec<std::complex<T>>(
            fma(a.re_, b.re_, c.re_) - a.im_ * b.im_,
            fma(a.re_, b.im_, c.im_) + a.im_ * b.re_
        );
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> real(const SimdVec<std::complex<T>>& a) noexcept {
        return a.re_;
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> imag(const SimdVec<std::complex<T>>& a) noexcept {
        return a.im_;
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> norm(const SimdVec<std::complex<T>>& a) noexcept {
        return mag2(a);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> arg(const SimdVec<std::complex<T>>& a) noexcept {
        if constexpr (requires(const SimdVec<T>& y, const SimdVec<T>& x) { atan2(y, x); }) {
            return atan2(a.im_, a.re_);
        } else {
            alignas(64) T re_buf[SimdVec<T>::width];
            alignas(64) T im_buf[SimdVec<T>::width];
            alignas(64) T out_buf[SimdVec<T>::width];
            a.re_.storeu(re_buf);
            a.im_.storeu(im_buf);
            for (std::size_t k = 0; k < SimdVec<T>::width; ++k) {
                out_buf[k] = std::atan2(im_buf[k], re_buf[k]);
            }
            return SimdVec<T>::loadu(out_buf);
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE std::complex<T> reduce_add(const SimdVec<std::complex<T>>& a) noexcept {
        return std::complex<T>(reduce_add(a.re_), reduce_add(a.im_));
    }

} // namespace keisan::simd
