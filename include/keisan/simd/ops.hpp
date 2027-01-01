#pragma once

// keisan/simd/ops.hpp - Cross-backend SIMD helper ops

#include "traits.hpp"
#include "backends/std_simd.hpp"
#include "backends/avx512.hpp"
#include "backends/avx.hpp"
#include "backends/sse2.hpp"
#include "backends/neon.hpp"
#include "backends/sve.hpp"
#include "backends/rvv.hpp"
#include "backends/scalar.hpp"

namespace keisan::simd {

#if !defined(KEISAN_HAS_NEON) || defined(KEISAN_HAS_STD_SIMD)
    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> fnma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return fma(-a, b, c);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> fms(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return fma(a, b, -c);
    }
#endif

    // Generic min_nan/max_nan fallbacks (non-template float/double overloads in neon.hpp take precedence).
    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> min_nan(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select((b < a) || (b != b), b, a);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> max_nan(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select((b > a) || (b != b), b, a);
    }

    // Generic reduce_min/reduce_max fallbacks (number-preferring for FP, matching minNum/maxNum;
    // non-template float/double overloads in sve.hpp/rvv.hpp take precedence).
    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_min(const SimdVec<T>& a) noexcept {
        T res = a[0];
        for (std::size_t k = 1; k < SimdVec<T>::width; ++k) {
            const T v = a[k];
            if constexpr (std::is_floating_point_v<T>) {
                if (std::isnan(res) || v < res) { res = v; }
            } else {
                if (v < res) { res = v; }
            }
        }
        return res;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_max(const SimdVec<T>& a) noexcept {
        T res = a[0];
        for (std::size_t k = 1; k < SimdVec<T>::width; ++k) {
            const T v = a[k];
            if constexpr (std::is_floating_point_v<T>) {
                if (std::isnan(res) || v > res) { res = v; }
            } else {
                if (v > res) { res = v; }
            }
        }
        return res;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_min_nan(const SimdVec<T>& a) noexcept {
        T res = a[0];
        for (std::size_t k = 1; k < SimdVec<T>::width; ++k) {
            const T v = a[k];
            if constexpr (std::is_floating_point_v<T>) {
                if (std::isnan(v) || v < res) { res = v; }
            } else {
                if (v < res) { res = v; }
            }
        }
        return res;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_max_nan(const SimdVec<T>& a) noexcept {
        T res = a[0];
        for (std::size_t k = 1; k < SimdVec<T>::width; ++k) {
            const T v = a[k];
            if constexpr (std::is_floating_point_v<T>) {
                if (std::isnan(v) || v > res) { res = v; }
            } else {
                if (v > res) { res = v; }
            }
        }
        return res;
    }

} // namespace keisan::simd
