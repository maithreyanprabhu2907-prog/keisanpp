#pragma once

// keisan/simd/backends/sse2.hpp - x86 SSE2 backend

#include "../traits.hpp"

namespace keisan::simd {

#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && !defined(__AVX512F__) && !defined(__AVX__) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 2;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 4;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = 2;
        __m128d m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm_castsi128_pd(_mm_set1_epi64x(-1)) : _mm_setzero_pd()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m128d m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm_xor_pd(m_, _mm_castsi128_pd(_mm_set1_epi64x(-1))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm_and_pd(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm_or_pd(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(_mm_movemask_pd(m_)) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = 4;
        __m128 m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm_castsi128_ps(_mm_set1_epi32(-1)) : _mm_setzero_ps()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m128 m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm_xor_ps(m_, _mm_castsi128_ps(_mm_set1_epi32(-1))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm_and_ps(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm_or_ps(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(_mm_movemask_ps(m_)) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = 2;
        __m128d v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(_mm_set1_pd(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m128d v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(_mm_loadu_pd(p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { _mm_storeu_pd(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return SimdVec(_mm_load_pd(p));
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { _mm_store_pd(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            alignas(16) double tmp[2];
            _mm_store_pd(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm_xor_pd(v_, _mm_set1_pd(-0.0)));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm_add_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm_sub_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm_mul_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm_div_pd(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm_add_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm_sub_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm_mul_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm_div_pd(v_, o.v_); return *this; }

        // Note: SSE2 CMPPD/CMPPS lacks quiet ordered <, <=, >, >= predicates; like scalar
        // x86-64 '<' and std::simd, relational ops (and min_nan/max_nan) may raise FE_INVALID on qNaN.
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm_cmpeq_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm_cmpneq_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm_cmplt_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm_cmple_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm_cmpgt_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm_cmpge_pd(v_, o.v_)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = 4;
        __m128 v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(_mm_set1_ps(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m128 v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(_mm_loadu_ps(p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { _mm_storeu_ps(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return SimdVec(_mm_load_ps(p));
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { _mm_store_ps(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm_xor_ps(v_, _mm_set1_ps(-0.0f)));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm_add_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm_sub_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm_mul_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm_div_ps(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm_add_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm_sub_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm_mul_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm_div_ps(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm_cmpeq_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm_cmpneq_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm_cmplt_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm_cmple_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm_cmpgt_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm_cmpge_ps(v_, o.v_)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm_or_pd(_mm_and_pd(m.m_, a.v_), _mm_andnot_pd(m.m_, b.v_)));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm_or_ps(_mm_and_ps(m.m_, a.v_), _mm_andnot_ps(m.m_, b.v_)));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm_andnot_pd(_mm_set1_pd(-0.0), a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm_andnot_ps(_mm_set1_ps(-0.0f), a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
#if defined(__FMA__)
        return SimdVec<double>(_mm_fmadd_pd(a.v_, b.v_, c.v_));
#else
        return a * b + c;
#endif
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
#if defined(__FMA__)
        return SimdVec<float>(_mm_fmadd_ps(a.v_, b.v_, c.v_));
#else
        return a * b + c;
#endif
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm_sqrt_pd(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm_sqrt_ps(a.v_));
    }

    // x86 MIN*/MAX* return the second operand on NaN or signed-zero tie; swap (b, a)
    // so min/max match std::min/std::max (b < a ? b : a and a < b ? b : a).
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm_min_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm_min_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm_max_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm_max_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        const __m128d shuf = _mm_unpackhi_pd(a.v_, a.v_);
        return _mm_cvtsd_f64(_mm_add_sd(a.v_, shuf));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        const __m128 shuf1 = _mm_shuffle_ps(a.v_, a.v_, _MM_SHUFFLE(2, 3, 0, 1));
        const __m128 sum2 = _mm_add_ps(a.v_, shuf1);
        const __m128 shuf2 = _mm_movehl_ps(sum2, sum2);
        return _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return _mm_movemask_pd(m.m_) != 0;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return _mm_movemask_ps(m.m_) != 0;
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(_mm_movemask_pd(m.m_));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<double>::width;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(_mm_movemask_ps(m.m_));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<float>::width;
    }

#endif // SSE2

} // namespace keisan::simd
