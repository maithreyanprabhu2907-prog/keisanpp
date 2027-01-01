#pragma once

// keisan/simd/backends/scalar.hpp - Portable scalar fallback backend

#include "../traits.hpp"

namespace keisan::simd {

#if !defined(KEISAN_HAS_STD_SIMD) && !(defined(KEISAN_HAS_X86_INTRIN) && (defined(__AVX512F__) || defined(__AVX__) || defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))) && !defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_SVE) && !defined(KEISAN_HAS_RVV)

    template<typename T>
    struct SimdMask {
        static constexpr std::size_t width = 1;
        bool m_{false};
        constexpr SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE constexpr explicit SimdMask(bool b) noexcept : m_(b) {}
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdMask operator!() const noexcept { return SimdMask(!m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdMask operator&&(const SimdMask& o) const noexcept { return SimdMask(m_ && o.m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdMask operator||(const SimdMask& o) const noexcept { return SimdMask(m_ || o.m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool operator[](std::size_t) const noexcept { return m_; }
    };

    template<typename T>
    struct SimdVec {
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
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator-() const noexcept { return SimdVec(-v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(v_ + o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(v_ - o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(v_ * o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(v_ / o.v_); }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator+=(const SimdVec& o) noexcept { v_ += o.v_; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator-=(const SimdVec& o) noexcept { v_ -= o.v_; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator*=(const SimdVec& o) noexcept { v_ *= o.v_; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator/=(const SimdVec& o) noexcept { v_ /= o.v_; return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator==(const SimdVec& o) const noexcept { return mask_type(v_ == o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(v_ != o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator<(const SimdVec& o) const noexcept { return mask_type(v_ < o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(v_ <= o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator>(const SimdVec& o) const noexcept { return mask_type(v_ > o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(v_ >= o.v_); }
    };

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return m.m_ ? a : b;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::is_constant_evaluated()) {
                return SimdVec<T>(std::fabs(a.v_));
            }
            if constexpr (sizeof(T) == sizeof(std::uint64_t) && std::numeric_limits<T>::is_iec559) {
                const auto bits = std::bit_cast<std::uint64_t>(a.v_) & 0x7FFFFFFFFFFFFFFFULL;
                return SimdVec<T>(std::bit_cast<T>(bits));
            } else if constexpr (sizeof(T) == sizeof(std::uint32_t) && std::numeric_limits<T>::is_iec559) {
                const auto bits = std::bit_cast<std::uint32_t>(a.v_) & 0x7FFFFFFFU;
                return SimdVec<T>(std::bit_cast<T>(bits));
            }
        } else if constexpr (std::is_signed_v<T>) {
            using U = std::make_unsigned_t<T>;
            return SimdVec<T>(a.v_ < T{0} ? static_cast<T>(U{0} - static_cast<U>(a.v_)) : a.v_);
        } else if constexpr (std::is_unsigned_v<T>) {
            return a;
        }
        return SimdVec<T>(a.v_ == T{0} ? T{0} : (a.v_ < T{0} ? -a.v_ : a.v_));
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::is_constant_evaluated()) {
                return SimdVec<T>(std::fma(a.v_, b.v_, c.v_));
            }
        }
        return SimdVec<T>(a.v_ * b.v_ + c.v_);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sqrt(const SimdVec<T>& a) noexcept {
        using std::sqrt;
        return SimdVec<T>(sqrt(a.v_));
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return SimdVec<T>(b.v_ < a.v_ ? b.v_ : a.v_);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return SimdVec<T>(a.v_ < b.v_ ? b.v_ : a.v_);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr T reduce_add(const SimdVec<T>& a) noexcept {
        return a.v_;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool any_of(const SimdMask<T>& m) noexcept {
        return m.m_;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        return m.m_ ? 0 : 1;
    }

#endif // scalar

} // namespace keisan::simd
