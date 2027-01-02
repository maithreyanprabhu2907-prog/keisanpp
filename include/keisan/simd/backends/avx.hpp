#pragma once

// keisan/simd/backends/avx.hpp - x86 AVX/AVX2(+FMA) backend

#include "../traits.hpp"

namespace keisan::simd {

#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX512F__) && defined(__AVX__)

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 4;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 8;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = 4;
        __m256d m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm256_castsi256_pd(_mm256_set1_epi64x(-1)) : _mm256_setzero_pd()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m256d m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm256_xor_pd(m_, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_and_pd(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_or_pd(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(_mm256_movemask_pd(m_)) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = 8;
        __m256 m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm256_castsi256_ps(_mm256_set1_epi32(-1)) : _mm256_setzero_ps()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m256 m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm256_xor_ps(m_, _mm256_castsi256_ps(_mm256_set1_epi32(-1))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_and_ps(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_or_ps(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(_mm256_movemask_ps(m_)) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = 4;
        __m256d v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(_mm256_set1_pd(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m256d v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(_mm256_loadu_pd(p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { _mm256_storeu_pd(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return SimdVec(_mm256_load_pd(p));
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { _mm256_store_pd(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            double tmp[4];
            _mm256_storeu_pd(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm256_xor_pd(v_, _mm256_set1_pd(-0.0)));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm256_add_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm256_sub_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm256_mul_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm256_div_pd(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm256_add_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm256_sub_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm256_mul_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm256_div_pd(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_EQ_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_NEQ_UQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_LT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_LE_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_GT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_GE_OQ)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = 8;
        __m256 v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(_mm256_set1_ps(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m256 v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(_mm256_loadu_ps(p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { _mm256_storeu_ps(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return SimdVec(_mm256_load_ps(p));
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { _mm256_store_ps(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            float tmp[8];
            _mm256_storeu_ps(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm256_xor_ps(v_, _mm256_set1_ps(-0.0f)));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm256_add_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm256_sub_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm256_mul_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm256_div_ps(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm256_add_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm256_sub_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm256_mul_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm256_div_ps(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_EQ_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_NEQ_UQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_LT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_LE_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_GT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_GE_OQ)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm256_blendv_pd(b.v_, a.v_, m.m_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm256_blendv_ps(b.v_, a.v_, m.m_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm256_andnot_pd(_mm256_set1_pd(-0.0), a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
#if defined(__FMA__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__)))
        return SimdVec<double>(_mm256_fmadd_pd(a.v_, b.v_, c.v_));
#else
        return a * b + c;
#endif
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
#if defined(__FMA__) || (defined(_MSC_VER) && (defined(__AVX2__) || defined(__AVX512F__)))
        return SimdVec<float>(_mm256_fmadd_ps(a.v_, b.v_, c.v_));
#else
        return a * b + c;
#endif
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm256_sqrt_pd(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm256_sqrt_ps(a.v_));
    }

    // x86 VMIN*/VMAX* return the second operand on NaN or signed-zero tie; swap (b, a)
    // so min/max match std::min/std::max (b < a ? b : a and a < b ? b : a).
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm256_min_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm256_min_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm256_max_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm256_max_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        const __m128d lo = _mm256_castpd256_pd128(a.v_);
        const __m128d hi = _mm256_extractf128_pd(a.v_, 1);
        const __m128d sum2 = _mm_add_pd(lo, hi);
        const __m128d shuf = _mm_unpackhi_pd(sum2, sum2);
        return _mm_cvtsd_f64(_mm_add_sd(sum2, shuf));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        const __m128 lo = _mm256_castps256_ps128(a.v_);
        const __m128 hi = _mm256_extractf128_ps(a.v_, 1);
        const __m128 sum4 = _mm_add_ps(lo, hi);
        const __m128 shuf1 = _mm_movehdup_ps(sum4);
        const __m128 sum2 = _mm_add_ps(sum4, shuf1);
        const __m128 shuf2 = _mm_movehl_ps(sum2, sum2);
        return _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return _mm256_movemask_pd(m.m_) != 0;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return _mm256_movemask_ps(m.m_) != 0;
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(_mm256_movemask_pd(m.m_));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<double>::width;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(m.m_));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<float>::width;
    }

#endif // AVX

} // namespace keisan::simd
