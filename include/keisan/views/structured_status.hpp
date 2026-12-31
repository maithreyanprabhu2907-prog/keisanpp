#pragma once

// keisan/views/structured_status.hpp - Shared status enum and leaf kernels for structured solves

#include "../kcore.hpp"
#include "leaf_checks.hpp"
#include <cmath>
#include <complex>
#include <type_traits>

namespace keisan {

    namespace detail {

        template<typename T>
        inline constexpr bool is_floating_or_complex_v =
            std::is_floating_point_v<std::remove_cvref_t<T>> ||
            (is_complex_v<T> && std::is_floating_point_v<real_of_t<T>>);

        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE bool is_scalar_finite(const T& val) noexcept {
            using CleanT = std::remove_cvref_t<T>;
            if constexpr (is_complex_v<CleanT>) {
                return std::isfinite(val.real()) && std::isfinite(val.imag());
            } else if constexpr (std::is_floating_point_v<CleanT>) {
                return std::isfinite(val);
            } else {
                return true;
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_scalar_zero(const T& val) noexcept {
            using CleanT = std::remove_cvref_t<T>;
            if constexpr (is_complex_v<CleanT>) {
                using R = real_of_t<CleanT>;
                return val.real() == R{0} && val.imag() == R{0};
            } else {
                return val == CleanT{0};
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE StructuredSolveStatus classify_pivot_status(
            const T& pivot
        ) noexcept {
            return classify_pivot_value_status(is_scalar_finite(pivot), is_scalar_zero(pivot));
        }

        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE StructuredSolveStatus classify_rhs_status(
            const T& rhs
        ) noexcept {
            return classify_rhs_value_status(is_scalar_finite(rhs));
        }

    } // namespace detail

} // namespace keisan
