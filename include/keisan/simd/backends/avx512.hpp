#pragma once

// keisan/simd/backends/avx512.hpp - x86 AVX-512F backend

#include "../traits.hpp"

namespace keisan::simd {

#if !defined(KEISAN_HAS_STD_SIMD) && defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 8;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 16;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = 8;
        __mmask8 m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? __mmask8{0xFFU} : __mmask8{0U}) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__mmask8 m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(static_cast<__mmask8>(~m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<__mmask8>(m_ & o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<__mmask8>(m_ | o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(m_) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = 16;
        __mmask16 m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? __mmask16{0xFFFFU} : __mmask16{0U}) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__mmask16 m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(static_cast<__mmask16>(~m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<__mmask16>(m_ & o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<__mmask16>(m_ | o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(m_) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = 8;
        __m512d v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(_mm512_set1_pd(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m512d v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(_mm512_loadu_pd(p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { _mm512_storeu_pd(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return SimdVec(_mm512_load_pd(p));
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { _mm512_store_pd(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            alignas(64) double tmp[8];
            _mm512_store_pd(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_castpd_si512(v_),
                _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL)))));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm512_add_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm512_sub_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm512_mul_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm512_div_pd(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm512_add_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm512_sub_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm512_mul_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm512_div_pd(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_EQ_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_NEQ_UQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_LT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_LE_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_GT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_GE_OQ)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = 16;
        __m512 v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(_mm512_set1_ps(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m512 v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(_mm512_loadu_ps(p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { _mm512_storeu_ps(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return SimdVec(_mm512_load_ps(p));
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { _mm512_store_ps(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            alignas(64) float tmp[16];
            _mm512_store_ps(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm512_castsi512_ps(_mm512_xor_si512(
                _mm512_castps_si512(v_),
                _mm512_set1_epi32(static_cast<int>(0x80000000U)))));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm512_add_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm512_sub_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm512_mul_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm512_div_ps(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm512_add_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm512_sub_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm512_mul_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm512_div_ps(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_EQ_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_NEQ_UQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_LT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_LE_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_GT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_GE_OQ)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm512_mask_blend_pd(m.m_, b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm512_mask_blend_ps(m.m_, b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm512_abs_pd(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm512_abs_ps(a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(_mm512_fmadd_pd(a.v_, b.v_, c.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(_mm512_fmadd_ps(a.v_, b.v_, c.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm512_sqrt_pd(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm512_sqrt_ps(a.v_));
    }

    // x86 VMIN*/VMAX* return the second operand on NaN or signed-zero tie; swap (b, a)
    // so min/max match std::min/std::max (b < a ? b : a and a < b ? b : a).
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm512_min_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm512_min_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm512_max_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm512_max_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        return _mm512_reduce_add_pd(a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        return _mm512_reduce_add_ps(a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return m.m_ != 0;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return m.m_ != 0;
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(m.m_);
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<double>::width;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(m.m_);
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<float>::width;
    }

#endif // AVX-512F

} // namespace keisan::simd
