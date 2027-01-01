#pragma once

// keisan/simd/backends/neon.hpp - ARM64 NEON backend

#include "../traits.hpp"

namespace keisan::simd {

#if !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && defined(KEISAN_HAS_NEON)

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
        uint64x2_t m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept : m_(vdupq_n_u64(b ? ~0ULL : 0ULL)) {}
        KEISAN_FORCE_INLINE explicit SimdMask(uint64x2_t m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(veorq_u64(m_, vdupq_n_u64(~0ULL)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(vandq_u64(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(vorrq_u64(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            uint64_t tmp[2];
            vst1q_u64(tmp, m_);
            return tmp[lane] != 0;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = 4;
        uint32x4_t m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept : m_(vdupq_n_u32(b ? ~0U : 0U)) {}
        KEISAN_FORCE_INLINE explicit SimdMask(uint32x4_t m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(veorq_u32(m_, vdupq_n_u32(~0U)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(vandq_u32(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(vorrq_u32(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            uint32_t tmp[4];
            vst1q_u32(tmp, m_);
            return tmp[lane] != 0;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = 2;
        float64x2_t v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(vdupq_n_f64(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(float64x2_t v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(vld1q_f64(p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { vst1q_f64(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return SimdVec(vld1q_f64(std::assume_aligned<16>(p)));
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { vst1q_f64(std::assume_aligned<16>(p), v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            return (lane == 0) ? vgetq_lane_f64(v_, 0) : vgetq_lane_f64(v_, 1);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(vnegq_f64(v_)); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(vaddq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(vsubq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(vmulq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(vdivq_f64(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = vaddq_f64(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = vsubq_f64(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = vmulq_f64(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = vdivq_f64(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(vceqq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return !(*this == o); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(vcltq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(vcleq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(vcgtq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(vcgeq_f64(v_, o.v_)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = 4;
        float32x4_t v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(vdupq_n_f32(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(float32x4_t v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(vld1q_f32(p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { vst1q_f32(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return SimdVec(vld1q_f32(std::assume_aligned<16>(p)));
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { vst1q_f32(std::assume_aligned<16>(p), v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            switch (lane) {
                case 0: return vgetq_lane_f32(v_, 0);
                case 1: return vgetq_lane_f32(v_, 1);
                case 2: return vgetq_lane_f32(v_, 2);
                default: return vgetq_lane_f32(v_, 3);
            }
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(vnegq_f32(v_)); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(vaddq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(vsubq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(vmulq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(vdivq_f32(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = vaddq_f32(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = vsubq_f32(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = vmulq_f32(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = vdivq_f32(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(vceqq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return !(*this == o); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(vcltq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(vcleq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(vcgtq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(vcgeq_f32(v_, o.v_)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(vbslq_f64(m.m_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(vbslq_f32(m.m_, a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(vabsq_f64(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(vabsq_f32(a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(vfmaq_f64(c.v_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(vfmaq_f32(c.v_, a.v_, b.v_));
    }

    // c - a * b (single fmls instruction on AArch64 NEON)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fnma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(vfmsq_f64(c.v_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fnma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(vfmsq_f32(c.v_, a.v_, b.v_));
    }

    // a * b - c
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fms(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(vfmaq_f64(vnegq_f64(c.v_), a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fms(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(vfmaq_f32(vnegq_f32(c.v_), a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(vsqrtq_f64(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(vsqrtq_f32(a.v_));
    }

    // Use select-based min/max on NEON so NaN and signed-zero semantics match
    // std::min/std::max (and kcore.hpp OpClamp) instead of FMIN/FMAX NaN propagation.
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return select(b < a, b, a);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return select(b < a, b, a);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return select(a < b, b, a);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return select(a < b, b, a);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        return vaddvq_f64(a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        return vaddvq_f32(a.v_);
    }

    // NEON FMIN/FMAX/FMINV/FMAXV propagate NaN in hardware; signed-zero ties (+0.0 == -0.0)
    // break as -0.0 for min_nan and +0.0 for max_nan (backend-defined for reductions).
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min_nan(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(vminq_f64(a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min_nan(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(vminq_f32(a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max_nan(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(vmaxq_f64(a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max_nan(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(vmaxq_f32(a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_min_nan(const SimdVec<double>& a) noexcept {
        return vgetq_lane_f64(vminq_f64(a.v_, vextq_f64(a.v_, a.v_, 1)), 0);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_min_nan(const SimdVec<float>& a) noexcept {
        return vminvq_f32(a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_max_nan(const SimdVec<double>& a) noexcept {
        return vgetq_lane_f64(vmaxq_f64(a.v_, vextq_f64(a.v_, a.v_, 1)), 0);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_max_nan(const SimdVec<float>& a) noexcept {
        return vmaxvq_f32(a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return vmaxvq_u32(vreinterpretq_u32_u64(m.m_)) != 0;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return vmaxvq_u32(m.m_) != 0;
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        const uint32x2_t narrowed = vmovn_u64(vtstq_u64(m.m_, m.m_));
        const uint64_t bits = vget_lane_u64(vreinterpret_u64_u32(narrowed), 0);
        return bits ? (static_cast<std::size_t>(std::countr_zero(bits)) >> 5) : SimdMask<double>::width;
#else
        constexpr uint32_t kWeights[2] = {1U, 2U};
        const uint32x2_t nz = vmovn_u64(vtstq_u64(m.m_, m.m_));
        const unsigned mask = static_cast<unsigned>(vaddv_u32(vand_u32(nz, vld1_u32(kWeights))));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<double>::width;
#endif
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
        const uint16x4_t narrowed = vmovn_u32(vtstq_u32(m.m_, m.m_));
        const uint64_t bits = vget_lane_u64(vreinterpret_u64_u16(narrowed), 0);
        return bits ? (static_cast<std::size_t>(std::countr_zero(bits)) >> 4) : SimdMask<float>::width;
#else
        constexpr uint32_t kWeights[4] = {1U, 2U, 4U, 8U};
        const uint32x4_t nz = vtstq_u32(m.m_, m.m_);
        const unsigned mask = static_cast<unsigned>(vaddvq_u32(vandq_u32(nz, vld1q_u32(kWeights))));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<float>::width;
#endif
    }

#endif // NEON

} // namespace keisan::simd
