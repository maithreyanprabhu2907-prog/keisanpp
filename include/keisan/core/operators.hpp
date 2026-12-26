#pragma once

// keisan/core/operators.hpp - Unified operators and non-temporal streaming stores

#include "assign.hpp"

namespace keisan {

    // ============================================================================
    // Unified Operators (<<=, +=, -=, *=, /=, +, -, *, /)
    // ============================================================================

    inline namespace ops {
        // Zero-malloc assign (<<=) for containers & views
        template<VectorContainerTarget Lhs, VectorOperand Src>
        inline Lhs& operator<<=(Lhs& dst, const Src& src) {
            detail::assign_zero_malloc(dst, src);
            return dst;
        }

        template<VectorViewTarget Lhs, VectorOperand Src>
        KEISAN_HOST_DEVICE_INLINE Lhs operator<<=(Lhs dst, const Src& src) {
            detail::assign_zero_malloc(dst, src);
            return dst;
        }

        // Unified compound +=
        template<VectorContainerTarget Lhs, VectorOperand Rhs>
        inline Lhs& operator+=(Lhs& lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs, [](auto& a, const auto& b) noexcept { a += b; });
            return lhs;
        }

        template<VectorContainerTarget Lhs, Scalar S>
        inline Lhs& operator+=(Lhs& lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar, [](auto& a, const auto& s) noexcept { a += s; });
            return lhs;
        }

        template<VectorViewTarget Lhs, VectorOperand Rhs>
        KEISAN_HOST_DEVICE_INLINE Lhs operator+=(Lhs lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs, [](auto& a, const auto& b) noexcept { a += b; });
            return lhs;
        }

        template<VectorViewTarget Lhs, Scalar S>
        KEISAN_HOST_DEVICE_INLINE Lhs operator+=(Lhs lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar, [](auto& a, const auto& s) noexcept { a += s; });
            return lhs;
        }

        // Unified compound -=
        template<VectorContainerTarget Lhs, VectorOperand Rhs>
        inline Lhs& operator-=(Lhs& lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs, [](auto& a, const auto& b) noexcept { a -= b; });
            return lhs;
        }

        template<VectorContainerTarget Lhs, Scalar S>
        inline Lhs& operator-=(Lhs& lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar, [](auto& a, const auto& s) noexcept { a -= s; });
            return lhs;
        }

        template<VectorViewTarget Lhs, VectorOperand Rhs>
        KEISAN_HOST_DEVICE_INLINE Lhs operator-=(Lhs lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs, [](auto& a, const auto& b) noexcept { a -= b; });
            return lhs;
        }

        template<VectorViewTarget Lhs, Scalar S>
        KEISAN_HOST_DEVICE_INLINE Lhs operator-=(Lhs lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar, [](auto& a, const auto& s) noexcept { a -= s; });
            return lhs;
        }

        // Unified compound *=
        template<VectorContainerTarget Lhs, VectorOperand Rhs>
        inline Lhs& operator*=(Lhs& lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs, [](auto& a, const auto& b) noexcept { a *= b; });
            return lhs;
        }

        template<VectorContainerTarget Lhs, Scalar S>
        inline Lhs& operator*=(Lhs& lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar, [](auto& a, const auto& s) noexcept { a *= s; });
            return lhs;
        }

        template<VectorViewTarget Lhs, VectorOperand Rhs>
        KEISAN_HOST_DEVICE_INLINE Lhs operator*=(Lhs lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs, [](auto& a, const auto& b) noexcept { a *= b; });
            return lhs;
        }

        template<VectorViewTarget Lhs, Scalar S>
        KEISAN_HOST_DEVICE_INLINE Lhs operator*=(Lhs lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar, [](auto& a, const auto& s) noexcept { a *= s; });
            return lhs;
        }

        // Unified compound /=
        template<VectorContainerTarget Lhs, VectorOperand Rhs>
        inline Lhs& operator/=(Lhs& lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs,
                []<typename A, typename B>(A& a, const B& b) noexcept
                    requires requires(A& x, const B& y) { x /= y; } { a /= b; });
            return lhs;
        }

        template<VectorContainerTarget Lhs, Scalar S>
        inline Lhs& operator/=(Lhs& lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar,
                []<typename A, typename B>(A& a, const B& s) noexcept
                    requires requires(A& x, const B& y) { x /= y; } { a /= s; });
            return lhs;
        }

        template<VectorViewTarget Lhs, VectorOperand Rhs>
        KEISAN_HOST_DEVICE_INLINE Lhs operator/=(Lhs lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs,
                []<typename A, typename B>(A& a, const B& b) noexcept
                    requires requires(A& x, const B& y) { x /= y; } { a /= b; });
            return lhs;
        }

        template<VectorViewTarget Lhs, Scalar S>
        KEISAN_HOST_DEVICE_INLINE Lhs operator/=(Lhs lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar,
                []<typename A, typename B>(A& a, const B& s) noexcept
                    requires requires(A& x, const B& y) { x /= y; } { a /= s; });
            return lhs;
        }

        // Unary arithmetic operators
        template<VectorOperand Arg>
        [[nodiscard]] constexpr auto operator-(const Arg& arg) { return detail::make_unary_expr(detail::OpNeg{}, arg); }

        template<VectorOperand Arg>
        [[nodiscard]] constexpr auto operator+(const Arg& arg) { return detail::make_unary_expr(detail::OpPos{}, arg); }

        template<typename T, std::size_t N>
        auto operator-(std::array<T, N>&&) = delete;

        template<typename T, std::size_t N>
        auto operator+(std::array<T, N>&&) = delete;

        template<typename T, std::size_t N>
        auto operator-(const std::array<T, N>&&) = delete;

        template<typename T, std::size_t N>
        auto operator+(const std::array<T, N>&&) = delete;

        // Binary +
        template<VectorOperand Lhs, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator+(const Lhs& lhs, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpAdd{}, lhs, rhs);
        }

        template<typename Lhs, typename Rhs>
            requires (detail::is_rvalue_std_array_v<Lhs&&> || detail::is_rvalue_std_array_v<Rhs&&>)
        auto operator+(Lhs&&, Rhs&&) = delete;

        template<VectorOperand Lhs, Scalar S>
        [[nodiscard]] constexpr auto operator+(const Lhs& lhs, const S& scalar) {
            return detail::make_bin_expr(detail::OpAdd{}, lhs, scalar);
        }

        template<Scalar S, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator+(const S& scalar, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpAdd{}, scalar, rhs);
        }

        // Binary -
        template<VectorOperand Lhs, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator-(const Lhs& lhs, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpSub{}, lhs, rhs);
        }

        template<typename Lhs, typename Rhs>
            requires (detail::is_rvalue_std_array_v<Lhs&&> || detail::is_rvalue_std_array_v<Rhs&&>)
        auto operator-(Lhs&&, Rhs&&) = delete;

        template<VectorOperand Lhs, Scalar S>
        [[nodiscard]] constexpr auto operator-(const Lhs& lhs, const S& scalar) {
            return detail::make_bin_expr(detail::OpSub{}, lhs, scalar);
        }

        template<Scalar S, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator-(const S& scalar, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpSub{}, scalar, rhs);
        }

        // Binary *
        template<VectorOperand Lhs, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator*(const Lhs& lhs, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpMul{}, lhs, rhs);
        }

        template<typename Lhs, typename Rhs>
            requires (detail::is_rvalue_std_array_v<Lhs&&> || detail::is_rvalue_std_array_v<Rhs&&>)
        auto operator*(Lhs&&, Rhs&&) = delete;

        template<VectorOperand Lhs, Scalar S>
        [[nodiscard]] constexpr auto operator*(const Lhs& lhs, const S& scalar) {
            return detail::make_bin_expr(detail::OpMul{}, lhs, scalar);
        }

        template<Scalar S, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator*(const S& scalar, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpMul{}, scalar, rhs);
        }

        // Binary /
        template<VectorOperand Lhs, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator/(const Lhs& lhs, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpDiv{}, lhs, rhs);
        }

        template<typename Lhs, typename Rhs>
            requires (detail::is_rvalue_std_array_v<Lhs&&> || detail::is_rvalue_std_array_v<Rhs&&>)
        auto operator/(Lhs&&, Rhs&&) = delete;

        template<VectorOperand Lhs, Scalar S>
        [[nodiscard]] constexpr auto operator/(const Lhs& lhs, const S& scalar) {
            return detail::make_bin_expr(detail::OpDiv{}, lhs, scalar);
        }

        template<Scalar S, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator/(const S& scalar, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpDiv{}, scalar, rhs);
        }

        // Rvalue std::vector optimizations (in-place when same-type, OwnedVecLeaf AST when mixed-type)
        template<typename T, typename Alloc> requires detail::is_valid_numeric_v<T>
        [[nodiscard]] inline std::vector<T, Alloc> operator-(std::vector<T, Alloc>&& v) noexcept {
            const std::size_t n = v.size();
            T* KEISAN_RESTRICT p = v.data();
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                std::size_t i = 0;
                if (simd::is_aligned<alignof(V)>(p)) {
                    for (; i + W <= n; i += W) {
                        const V val = V::loada(p + i);
                        (-val).storea(p + i);
                    }
                } else {
                    for (; i + W <= n; i += W) {
                        const V val = V::loadu(p + i);
                        (-val).storeu(p + i);
                    }
                }
                for (; i < n; ++i) { p[i] = -p[i]; }
                return std::move(v);
            }
            KEISAN_PRAGMA_SIMD
            for (std::size_t i = 0; i < n; ++i) { p[i] = -p[i]; }
            return std::move(v);
        }

        template<typename T, typename Alloc> requires detail::is_valid_numeric_v<T>
        [[nodiscard]] inline std::vector<T, Alloc> operator+(std::vector<T, Alloc>&& v) noexcept {
            return std::move(v);
        }

        // Same-type rvalue std::vector in-place recycling
        template<typename T, typename Alloc, VectorOperand Rhs>
            requires detail::is_valid_numeric_v<T> &&
                     std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Rhs&>::value_type>>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator+(std::vector<T, Alloc>&& lhs, const Rhs& rhs) {
            lhs += rhs;
            return std::move(lhs);
        }

        template<VectorOperand Lhs, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> &&
                     std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Lhs&>::value_type>>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator+(const Lhs& lhs, std::vector<T, Alloc>&& rhs) {
            rhs += lhs;
            return std::move(rhs);
        }

        template<typename T, typename Alloc, typename Alloc2> requires detail::is_valid_numeric_v<T>
        [[nodiscard]] inline std::vector<T, Alloc> operator+(std::vector<T, Alloc>&& lhs, std::vector<T, Alloc2>&& rhs) {
            lhs += rhs;
            return std::move(lhs);
        }

        template<typename T, typename Alloc, Scalar S>
            requires detail::is_valid_numeric_v<T> && std::is_same_v<std::common_type_t<T, S>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator+(std::vector<T, Alloc>&& lhs, const S& scalar) noexcept {
            lhs += scalar;
            return std::move(lhs);
        }

        template<Scalar S, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> && std::is_same_v<std::common_type_t<T, S>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator+(const S& scalar, std::vector<T, Alloc>&& rhs) noexcept {
            rhs += scalar;
            return std::move(rhs);
        }

        template<typename T, typename Alloc, VectorOperand Rhs>
            requires detail::is_valid_numeric_v<T> &&
                     std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Rhs&>::value_type>>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator-(std::vector<T, Alloc>&& lhs, const Rhs& rhs) {
            lhs -= rhs;
            return std::move(lhs);
        }

        template<VectorOperand Lhs, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> &&
                     std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Lhs&>::value_type>>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator-(const Lhs& lhs, std::vector<T, Alloc>&& rhs) {
            detail::apply_vec_inplace(rhs, lhs, [](auto& r, const auto& l) noexcept { r = l - r; });
            return std::move(rhs);
        }

        template<typename T, typename Alloc, typename Alloc2> requires detail::is_valid_numeric_v<T>
        [[nodiscard]] inline std::vector<T, Alloc> operator-(std::vector<T, Alloc>&& lhs, std::vector<T, Alloc2>&& rhs) {
            lhs -= rhs;
            return std::move(lhs);
        }

        template<typename T, typename Alloc, Scalar S>
            requires detail::is_valid_numeric_v<T> && std::is_same_v<std::common_type_t<T, S>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator-(std::vector<T, Alloc>&& lhs, const S& scalar) noexcept {
            lhs -= scalar;
            return std::move(lhs);
        }

        template<Scalar S, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> && std::is_same_v<std::common_type_t<T, S>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator-(const S& scalar, std::vector<T, Alloc>&& rhs) noexcept {
            detail::apply_scalar_inplace(rhs, scalar, [](auto& r, const auto& s) noexcept { r = s - r; });
            return std::move(rhs);
        }

        template<typename T, typename Alloc, VectorOperand Rhs>
            requires detail::is_valid_numeric_v<T> &&
                     std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Rhs&>::value_type>>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator*(std::vector<T, Alloc>&& lhs, const Rhs& rhs) {
            lhs *= rhs;
            return std::move(lhs);
        }

        template<VectorOperand Lhs, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> &&
                     std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Lhs&>::value_type>>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator*(const Lhs& lhs, std::vector<T, Alloc>&& rhs) {
            rhs *= lhs;
            return std::move(rhs);
        }

        template<typename T, typename Alloc, typename Alloc2> requires detail::is_valid_numeric_v<T>
        [[nodiscard]] inline std::vector<T, Alloc> operator*(std::vector<T, Alloc>&& lhs, std::vector<T, Alloc2>&& rhs) {
            lhs *= rhs;
            return std::move(lhs);
        }

        template<typename T, typename Alloc, Scalar S>
            requires detail::is_valid_numeric_v<T> && std::is_same_v<std::common_type_t<T, S>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator*(std::vector<T, Alloc>&& lhs, const S& scalar) noexcept {
            lhs *= scalar;
            return std::move(lhs);
        }

        template<Scalar S, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> && std::is_same_v<std::common_type_t<T, S>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator*(const S& scalar, std::vector<T, Alloc>&& rhs) noexcept {
            rhs *= scalar;
            return std::move(rhs);
        }

        template<typename T, typename Alloc, VectorOperand Rhs>
            requires detail::is_valid_numeric_v<T> &&
                     std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Rhs&>::value_type>>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator/(std::vector<T, Alloc>&& lhs, const Rhs& rhs) {
            lhs /= rhs;
            return std::move(lhs);
        }

        template<VectorOperand Lhs, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> &&
                     std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Lhs&>::value_type>>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator/(const Lhs& lhs, std::vector<T, Alloc>&& rhs) {
            detail::apply_vec_inplace(rhs, lhs, [](auto& r, const auto& l) noexcept { r = l / r; });
            return std::move(rhs);
        }

        template<typename T, typename Alloc, typename Alloc2> requires detail::is_valid_numeric_v<T>
        [[nodiscard]] inline std::vector<T, Alloc> operator/(std::vector<T, Alloc>&& lhs, std::vector<T, Alloc2>&& rhs) {
            lhs /= rhs;
            return std::move(lhs);
        }

        template<typename T, typename Alloc, Scalar S>
            requires detail::is_valid_numeric_v<T> && std::is_same_v<std::common_type_t<T, S>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator/(std::vector<T, Alloc>&& lhs, const S& scalar) noexcept {
            lhs /= scalar;
            return std::move(lhs);
        }

        template<Scalar S, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> && std::is_same_v<std::common_type_t<T, S>, T>
        [[nodiscard]] inline std::vector<T, Alloc> operator/(const S& scalar, std::vector<T, Alloc>&& rhs) noexcept {
            detail::apply_scalar_inplace(rhs, scalar, [](auto& r, const auto& s) noexcept { r = s / r; });
            return std::move(rhs);
        }

        // Mixed-type rvalue std::vector overloads: move into OwnedVecLeaf (zero extra malloc, never dangles)
        template<typename T, typename Alloc, VectorOperand Rhs>
            requires detail::is_valid_numeric_v<T> &&
                     (!std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Rhs&>::value_type>>, T>)
        [[nodiscard]] inline auto operator+(std::vector<T, Alloc>&& lhs, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpAdd{}, std::move(lhs), rhs);
        }

        template<VectorOperand Lhs, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> &&
                     (!std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Lhs&>::value_type>>, T>)
        [[nodiscard]] inline auto operator+(const Lhs& lhs, std::vector<T, Alloc>&& rhs) {
            return detail::make_bin_expr(detail::OpAdd{}, lhs, std::move(rhs));
        }

        template<typename T, typename Alloc, VectorOperand Rhs>
            requires detail::is_valid_numeric_v<T> &&
                     (!std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Rhs&>::value_type>>, T>)
        [[nodiscard]] inline auto operator-(std::vector<T, Alloc>&& lhs, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpSub{}, std::move(lhs), rhs);
        }

        template<VectorOperand Lhs, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> &&
                     (!std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Lhs&>::value_type>>, T>)
        [[nodiscard]] inline auto operator-(const Lhs& lhs, std::vector<T, Alloc>&& rhs) {
            return detail::make_bin_expr(detail::OpSub{}, lhs, std::move(rhs));
        }

        template<typename T, typename Alloc, VectorOperand Rhs>
            requires detail::is_valid_numeric_v<T> &&
                     (!std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Rhs&>::value_type>>, T>)
        [[nodiscard]] inline auto operator*(std::vector<T, Alloc>&& lhs, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpMul{}, std::move(lhs), rhs);
        }

        template<VectorOperand Lhs, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> &&
                     (!std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Lhs&>::value_type>>, T>)
        [[nodiscard]] inline auto operator*(const Lhs& lhs, std::vector<T, Alloc>&& rhs) {
            return detail::make_bin_expr(detail::OpMul{}, lhs, std::move(rhs));
        }

        template<typename T, typename Alloc, VectorOperand Rhs>
            requires detail::is_valid_numeric_v<T> &&
                     (!std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Rhs&>::value_type>>, T>)
        [[nodiscard]] inline auto operator/(std::vector<T, Alloc>&& lhs, const Rhs& rhs) {
            return detail::make_bin_expr(detail::OpDiv{}, std::move(lhs), rhs);
        }

        template<VectorOperand Lhs, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> &&
                     (!std::is_same_v<std::common_type_t<T, std::remove_cv_t<typename detail::operand_storage_t<const Lhs&>::value_type>>, T>)
        [[nodiscard]] inline auto operator/(const Lhs& lhs, std::vector<T, Alloc>&& rhs) {
            return detail::make_bin_expr(detail::OpDiv{}, lhs, std::move(rhs));
        }

        // Mixed-type rvalue + rvalue std::vector overloads
        template<typename T1, typename Alloc1, typename T2, typename Alloc2>
            requires detail::is_valid_numeric_v<T1> && detail::is_valid_numeric_v<T2> && (!std::is_same_v<T1, T2>)
        [[nodiscard]] inline auto operator+(std::vector<T1, Alloc1>&& lhs, std::vector<T2, Alloc2>&& rhs) {
            return detail::make_bin_expr(detail::OpAdd{}, std::move(lhs), std::move(rhs));
        }

        template<typename T1, typename Alloc1, typename T2, typename Alloc2>
            requires detail::is_valid_numeric_v<T1> && detail::is_valid_numeric_v<T2> && (!std::is_same_v<T1, T2>)
        [[nodiscard]] inline auto operator-(std::vector<T1, Alloc1>&& lhs, std::vector<T2, Alloc2>&& rhs) {
            return detail::make_bin_expr(detail::OpSub{}, std::move(lhs), std::move(rhs));
        }

        template<typename T1, typename Alloc1, typename T2, typename Alloc2>
            requires detail::is_valid_numeric_v<T1> && detail::is_valid_numeric_v<T2> && (!std::is_same_v<T1, T2>)
        [[nodiscard]] inline auto operator*(std::vector<T1, Alloc1>&& lhs, std::vector<T2, Alloc2>&& rhs) {
            return detail::make_bin_expr(detail::OpMul{}, std::move(lhs), std::move(rhs));
        }

        template<typename T1, typename Alloc1, typename T2, typename Alloc2>
            requires detail::is_valid_numeric_v<T1> && detail::is_valid_numeric_v<T2> && (!std::is_same_v<T1, T2>)
        [[nodiscard]] inline auto operator/(std::vector<T1, Alloc1>&& lhs, std::vector<T2, Alloc2>&& rhs) {
            return detail::make_bin_expr(detail::OpDiv{}, std::move(lhs), std::move(rhs));
        }

        // Mixed-type scalar + rvalue std::vector overloads (e.g. std::complex<double> * std::vector<double>&&)
        template<typename T, typename Alloc, Scalar S>
            requires detail::is_valid_numeric_v<T> && (!std::is_same_v<std::common_type_t<T, S>, T>)
        [[nodiscard]] inline auto operator+(std::vector<T, Alloc>&& lhs, const S& scalar) {
            return detail::make_bin_expr(detail::OpAdd{}, std::move(lhs), scalar);
        }

        template<Scalar S, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> && (!std::is_same_v<std::common_type_t<T, S>, T>)
        [[nodiscard]] inline auto operator+(const S& scalar, std::vector<T, Alloc>&& rhs) {
            return detail::make_bin_expr(detail::OpAdd{}, scalar, std::move(rhs));
        }

        template<typename T, typename Alloc, Scalar S>
            requires detail::is_valid_numeric_v<T> && (!std::is_same_v<std::common_type_t<T, S>, T>)
        [[nodiscard]] inline auto operator-(std::vector<T, Alloc>&& lhs, const S& scalar) {
            return detail::make_bin_expr(detail::OpSub{}, std::move(lhs), scalar);
        }

        template<Scalar S, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> && (!std::is_same_v<std::common_type_t<T, S>, T>)
        [[nodiscard]] inline auto operator-(const S& scalar, std::vector<T, Alloc>&& rhs) {
            return detail::make_bin_expr(detail::OpSub{}, scalar, std::move(rhs));
        }

        template<typename T, typename Alloc, Scalar S>
            requires detail::is_valid_numeric_v<T> && (!std::is_same_v<std::common_type_t<T, S>, T>)
        [[nodiscard]] inline auto operator*(std::vector<T, Alloc>&& lhs, const S& scalar) {
            return detail::make_bin_expr(detail::OpMul{}, std::move(lhs), scalar);
        }

        template<Scalar S, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> && (!std::is_same_v<std::common_type_t<T, S>, T>)
        [[nodiscard]] inline auto operator*(const S& scalar, std::vector<T, Alloc>&& rhs) {
            return detail::make_bin_expr(detail::OpMul{}, scalar, std::move(rhs));
        }

        template<typename T, typename Alloc, Scalar S>
            requires detail::is_valid_numeric_v<T> && (!std::is_same_v<std::common_type_t<T, S>, T>)
        [[nodiscard]] inline auto operator/(std::vector<T, Alloc>&& lhs, const S& scalar) {
            return detail::make_bin_expr(detail::OpDiv{}, std::move(lhs), scalar);
        }

        template<Scalar S, typename T, typename Alloc>
            requires detail::is_valid_numeric_v<T> && (!std::is_same_v<std::common_type_t<T, S>, T>)
        [[nodiscard]] inline auto operator/(const S& scalar, std::vector<T, Alloc>&& rhs) {
            return detail::make_bin_expr(detail::OpDiv{}, scalar, std::move(rhs));
        }
    } // namespace ops

    template<typename T, typename Alloc, VectorOperand Src>
    inline void assign(std::vector<T, Alloc>& dst, const Src& src) {
        detail::assign_zero_malloc(dst, src);
    }

    template<typename T, typename Alloc, VectorOperand Src>
    inline void assign(std::vector<T, Alloc>& dst, const Src& src, WorkspaceArena& arena) {
        detail::assign_zero_malloc(dst, src, arena);
    }

    template<typename T, std::size_t Extent, VectorOperand Src>
        requires (!std::is_const_v<T>)
    KEISAN_HOST_DEVICE_INLINE void assign(std::span<T, Extent> dst, const Src& src) {
        detail::assign_zero_malloc(dst, src);
    }

    template<typename T, std::size_t Extent, VectorOperand Src>
        requires (!std::is_const_v<T>)
    inline void assign(std::span<T, Extent> dst, const Src& src, WorkspaceArena& arena) {
        detail::assign_zero_malloc(dst, src, arena);
    }

    template<typename T, std::size_t N, VectorOperand Src>
    inline void assign(std::array<T, N>& dst, const Src& src, WorkspaceArena& arena) {
        detail::assign_zero_malloc(dst, src, arena);
    }

    template<typename T, VectorOperand Src>
        requires (!std::is_const_v<T>)
    KEISAN_HOST_DEVICE_INLINE void assign(StridedSpan<T> dst, const Src& src) {
        detail::assign_zero_malloc(dst, src);
    }

    template<typename T, VectorOperand Src>
        requires (!std::is_const_v<T>)
    inline void assign(StridedSpan<T> dst, const Src& src, WorkspaceArena& arena) {
        detail::assign_zero_malloc(dst, src, arena);
    }

    // ============================================================================
    // Explicit No-Alias Proxy (keisan::noalias(dst))
    // ============================================================================

    namespace detail {
        template<typename Derived, typename ReturnT>
        struct NoAliasProxyOps {
            template<VectorOperand Src>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator<<=(const Src& src) {
                auto& self = static_cast<Derived&>(*this);
                detail::assign_noalias(self.target(), src);
                return self.result();
            }

            template<VectorOperand Rhs>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator+=(const Rhs& rhs) {
                auto& self = static_cast<Derived&>(*this);
                detail::apply_vec_inplace_noalias(self.target(), rhs, [](auto& a, const auto& b) noexcept { a += b; });
                return self.result();
            }

            template<Scalar S>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator+=(const S& scalar) noexcept {
                auto& self = static_cast<Derived&>(*this);
                detail::apply_scalar_inplace(self.target(), scalar, [](auto& a, const auto& s) noexcept { a += s; });
                return self.result();
            }

            template<VectorOperand Rhs>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator-=(const Rhs& rhs) {
                auto& self = static_cast<Derived&>(*this);
                detail::apply_vec_inplace_noalias(self.target(), rhs, [](auto& a, const auto& b) noexcept { a -= b; });
                return self.result();
            }

            template<Scalar S>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator-=(const S& scalar) noexcept {
                auto& self = static_cast<Derived&>(*this);
                detail::apply_scalar_inplace(self.target(), scalar, [](auto& a, const auto& s) noexcept { a -= s; });
                return self.result();
            }

            template<VectorOperand Rhs>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator*=(const Rhs& rhs) {
                auto& self = static_cast<Derived&>(*this);
                detail::apply_vec_inplace_noalias(self.target(), rhs, [](auto& a, const auto& b) noexcept { a *= b; });
                return self.result();
            }

            template<Scalar S>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator*=(const S& scalar) noexcept {
                auto& self = static_cast<Derived&>(*this);
                detail::apply_scalar_inplace(self.target(), scalar, [](auto& a, const auto& s) noexcept { a *= s; });
                return self.result();
            }

            template<VectorOperand Rhs>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator/=(const Rhs& rhs) {
                auto& self = static_cast<Derived&>(*this);
                detail::apply_vec_inplace_noalias(self.target(), rhs,
                    []<typename A, typename B>(A& a, const B& b) noexcept
                        requires requires(A& x, const B& y) { x /= y; } { a /= b; });
                return self.result();
            }

            template<Scalar S>
            KEISAN_HOST_DEVICE_INLINE ReturnT operator/=(const S& scalar) noexcept {
                auto& self = static_cast<Derived&>(*this);
                detail::apply_scalar_inplace(self.target(), scalar,
                    []<typename A, typename B>(A& a, const B& s) noexcept
                        requires requires(A& x, const B& y) { x /= y; } { a /= s; });
                return self.result();
            }
        };
    } // namespace detail

    namespace detail {
        template<typename T>
        struct is_noalias_view_target : std::false_type {};

        template<typename T>
        inline constexpr bool is_noalias_view_target_v = is_noalias_view_target<std::remove_cvref_t<T>>::value;
    } // namespace detail

    template<typename Dst>
    class NoAliasProxy;

    template<VectorContainerTarget Dst>
    class NoAliasProxy<Dst> : public detail::NoAliasProxyOps<NoAliasProxy<Dst>, Dst&> {
    public:
        using target_type = Dst;
        KEISAN_HOST_DEVICE_INLINE explicit constexpr NoAliasProxy(Dst& dst) noexcept : dst_(&dst) {}
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr Dst& target() const noexcept { return *dst_; }

    private:
        friend struct detail::NoAliasProxyOps<NoAliasProxy<Dst>, Dst&>;
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE Dst& result() const noexcept { return *dst_; }

        Dst* dst_;
    };

    template<VectorViewTarget Dst>
    class NoAliasProxy<Dst> : public detail::NoAliasProxyOps<NoAliasProxy<Dst>, Dst> {
    public:
        using target_type = Dst;
        KEISAN_HOST_DEVICE_INLINE explicit constexpr NoAliasProxy(Dst dst) noexcept : dst_(dst) {}
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr Dst target() const noexcept { return dst_; }

    private:
        friend struct detail::NoAliasProxyOps<NoAliasProxy<Dst>, Dst>;
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE Dst result() const noexcept { return dst_; }

        Dst dst_;
    };

    template<typename Dst>
        requires detail::is_noalias_view_target_v<Dst>
    class NoAliasProxy<Dst> {
    public:
        using target_type = Dst;
        KEISAN_HOST_DEVICE_INLINE explicit constexpr NoAliasProxy(Dst dst) noexcept : dst_(dst) {}
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr Dst target() const noexcept { return dst_; }

    private:
        Dst dst_;
    };

    template<VectorContainerTarget Dst>
        requires (!std::is_const_v<Dst>)
    [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr NoAliasProxy<Dst> noalias(Dst& dst) noexcept {
        return NoAliasProxy<Dst>(dst);
    }

    template<VectorContainerTarget Dst>
    auto noalias(Dst&&) = delete;

    template<VectorContainerTarget Dst>
    auto noalias(const Dst&&) = delete;

    template<VectorViewTarget Dst>
    [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr NoAliasProxy<Dst> noalias(Dst dst) noexcept {
        return NoAliasProxy<Dst>(dst);
    }

    template<typename Dst>
        requires detail::is_noalias_view_target_v<Dst>
    [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr NoAliasProxy<Dst> noalias(Dst dst) noexcept {
        return NoAliasProxy<Dst>(dst);
    }

    // ============================================================================
    // Non-Temporal Streaming Stores
    // ============================================================================

    namespace detail {
        template<bool RestrictDst, typename T, VectorOperand Src>
        inline void assign_stream_ptr(
            std::conditional_t<RestrictDst, T* KEISAN_RESTRICT, T*> p,
            std::size_t n,
            const Src& src) {
            decltype(auto) storage = detail::as_operand_ref(src);
            if constexpr (RestrictDst) {
                detail::assert_expr_no_alias(storage, p, n * sizeof(T));
            }
            using StorageT = std::remove_cvref_t<decltype(storage)>;

#if defined(KEISAN_HAS_X86_INTRIN)
            using SrcPtr = std::conditional_t<RestrictDst, const T* KEISAN_RESTRICT, const T*>;
            if constexpr (std::is_same_v<T, double>) {
                std::size_t i = 0;
#if defined(__AVX512F__)
                while (i < n && (reinterpret_cast<std::uintptr_t>(p + i) & 63) != 0) {
                    p[i] = static_cast<double>(storage[i]);
                    ++i;
                }
                if constexpr (!detail::is_strided_span_v<StorageT> && requires { { storage.data() }; } &&
                              std::is_same_v<std::remove_const_t<typename StorageT::value_type>, double>) {
                    SrcPtr sp = storage.data();
                    for (; i + 8 <= n; i += 8) {
                        _mm512_stream_pd(p + i, _mm512_loadu_pd(sp + i));
                    }
                } else {
                    if constexpr (simd::is_supported_v<double> && simd::width_v<double> == 8) {
                        using V8 = simd::SimdVec<double>;
                        if constexpr (detail::can_eval_simd_v<StorageT, V8>) {
                            alignas(64) double tmp[8];
                            for (; i + 8 <= n; i += 8) {
                                const V8 v = storage.template eval_simd<V8>(i);
                                v.storea(tmp);
                                _mm512_stream_pd(p + i, _mm512_load_pd(tmp));
                            }
                        } else {
                            for (; i + 8 <= n; i += 8) {
                                const __m512d val = _mm512_set_pd(
                                    static_cast<double>(storage[i + 7]),
                                    static_cast<double>(storage[i + 6]),
                                    static_cast<double>(storage[i + 5]),
                                    static_cast<double>(storage[i + 4]),
                                    static_cast<double>(storage[i + 3]),
                                    static_cast<double>(storage[i + 2]),
                                    static_cast<double>(storage[i + 1]),
                                    static_cast<double>(storage[i])
                                );
                                _mm512_stream_pd(p + i, val);
                            }
                        }
                    } else {
                        for (; i + 8 <= n; i += 8) {
                            const __m512d val = _mm512_set_pd(
                                static_cast<double>(storage[i + 7]),
                                static_cast<double>(storage[i + 6]),
                                static_cast<double>(storage[i + 5]),
                                static_cast<double>(storage[i + 4]),
                                static_cast<double>(storage[i + 3]),
                                static_cast<double>(storage[i + 2]),
                                static_cast<double>(storage[i + 1]),
                                static_cast<double>(storage[i])
                            );
                            _mm512_stream_pd(p + i, val);
                        }
                    }
                }
                for (; i < n; ++i) { p[i] = static_cast<double>(storage[i]); }
                _mm_sfence();
#elif defined(__AVX__)
                while (i < n && (reinterpret_cast<std::uintptr_t>(p + i) & 31) != 0) {
                    p[i] = static_cast<double>(storage[i]);
                    ++i;
                }
                if constexpr (!detail::is_strided_span_v<StorageT> && requires { { storage.data() }; } &&
                              std::is_same_v<std::remove_const_t<typename StorageT::value_type>, double>) {
                    SrcPtr sp = storage.data();
                    for (; i + 4 <= n; i += 4) {
                        _mm256_stream_pd(p + i, _mm256_loadu_pd(sp + i));
                    }
                } else {
                    if constexpr (simd::is_supported_v<double> && simd::width_v<double> == 4) {
                        using V4 = simd::SimdVec<double>;
                        if constexpr (detail::can_eval_simd_v<StorageT, V4>) {
                            double tmp[4];
                            for (; i + 4 <= n; i += 4) {
                                const V4 v = storage.template eval_simd<V4>(i);
                                v.storeu(tmp);
                                _mm256_stream_pd(p + i, _mm256_loadu_pd(tmp));
                            }
                        } else {
                            for (; i + 4 <= n; i += 4) {
                                __m256d val = _mm256_setr_pd(
                                    static_cast<double>(storage[i]),
                                    static_cast<double>(storage[i + 1]),
                                    static_cast<double>(storage[i + 2]),
                                    static_cast<double>(storage[i + 3])
                                );
                                _mm256_stream_pd(p + i, val);
                            }
                        }
                    } else {
                        for (; i + 4 <= n; i += 4) {
                            __m256d val = _mm256_setr_pd(
                                static_cast<double>(storage[i]),
                                static_cast<double>(storage[i + 1]),
                                static_cast<double>(storage[i + 2]),
                                static_cast<double>(storage[i + 3])
                            );
                            _mm256_stream_pd(p + i, val);
                        }
                    }
                }
                for (; i < n; ++i) { p[i] = static_cast<double>(storage[i]); }
                _mm_sfence();
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
                while (i < n && (reinterpret_cast<std::uintptr_t>(p + i) & 15) != 0) {
                    p[i] = static_cast<double>(storage[i]);
                    ++i;
                }
                if constexpr (!detail::is_strided_span_v<StorageT> && requires { { storage.data() }; } &&
                              std::is_same_v<std::remove_const_t<typename StorageT::value_type>, double>) {
                    SrcPtr sp = storage.data();
                    for (; i + 2 <= n; i += 2) {
                        _mm_stream_pd(p + i, _mm_loadu_pd(sp + i));
                    }
                } else {
                    for (; i + 2 <= n; i += 2) {
                        __m128d val = _mm_setr_pd(
                            static_cast<double>(storage[i]),
                            static_cast<double>(storage[i + 1])
                        );
                        _mm_stream_pd(p + i, val);
                    }
                }
                for (; i < n; ++i) { p[i] = static_cast<double>(storage[i]); }
                _mm_sfence();
#else
                KEISAN_PRAGMA_SIMD
                for (std::size_t j = 0; j < n; ++j) { p[j] = static_cast<double>(storage[j]); }
#endif
            } else if constexpr (std::is_same_v<T, float>) {
                std::size_t i = 0;
#if defined(__AVX512F__)
                while (i < n && (reinterpret_cast<std::uintptr_t>(p + i) & 63) != 0) {
                    p[i] = static_cast<float>(storage[i]);
                    ++i;
                }
                if constexpr (!detail::is_strided_span_v<StorageT> && requires { { storage.data() }; } &&
                              std::is_same_v<std::remove_const_t<typename StorageT::value_type>, float>) {
                    SrcPtr sp = storage.data();
                    for (; i + 16 <= n; i += 16) {
                        _mm512_stream_ps(p + i, _mm512_loadu_ps(sp + i));
                    }
                } else {
                    if constexpr (simd::is_supported_v<float> && simd::width_v<float> == 16) {
                        using V16 = simd::SimdVec<float>;
                        if constexpr (detail::can_eval_simd_v<StorageT, V16>) {
                            alignas(64) float tmp[16];
                            for (; i + 16 <= n; i += 16) {
                                const V16 v = storage.template eval_simd<V16>(i);
                                v.storea(tmp);
                                _mm512_stream_ps(p + i, _mm512_load_ps(tmp));
                            }
                        } else {
                            for (; i + 16 <= n; i += 16) {
                                const __m512 val = _mm512_set_ps(
                                    static_cast<float>(storage[i + 15]),
                                    static_cast<float>(storage[i + 14]),
                                    static_cast<float>(storage[i + 13]),
                                    static_cast<float>(storage[i + 12]),
                                    static_cast<float>(storage[i + 11]),
                                    static_cast<float>(storage[i + 10]),
                                    static_cast<float>(storage[i + 9]),
                                    static_cast<float>(storage[i + 8]),
                                    static_cast<float>(storage[i + 7]),
                                    static_cast<float>(storage[i + 6]),
                                    static_cast<float>(storage[i + 5]),
                                    static_cast<float>(storage[i + 4]),
                                    static_cast<float>(storage[i + 3]),
                                    static_cast<float>(storage[i + 2]),
                                    static_cast<float>(storage[i + 1]),
                                    static_cast<float>(storage[i])
                                );
                                _mm512_stream_ps(p + i, val);
                            }
                        }
                    } else {
                        for (; i + 16 <= n; i += 16) {
                            const __m512 val = _mm512_set_ps(
                                static_cast<float>(storage[i + 15]),
                                static_cast<float>(storage[i + 14]),
                                static_cast<float>(storage[i + 13]),
                                static_cast<float>(storage[i + 12]),
                                static_cast<float>(storage[i + 11]),
                                static_cast<float>(storage[i + 10]),
                                static_cast<float>(storage[i + 9]),
                                static_cast<float>(storage[i + 8]),
                                static_cast<float>(storage[i + 7]),
                                static_cast<float>(storage[i + 6]),
                                static_cast<float>(storage[i + 5]),
                                static_cast<float>(storage[i + 4]),
                                static_cast<float>(storage[i + 3]),
                                static_cast<float>(storage[i + 2]),
                                static_cast<float>(storage[i + 1]),
                                static_cast<float>(storage[i])
                            );
                            _mm512_stream_ps(p + i, val);
                        }
                    }
                }
                for (; i < n; ++i) { p[i] = static_cast<float>(storage[i]); }
                _mm_sfence();
#elif defined(__AVX__)
                while (i < n && (reinterpret_cast<std::uintptr_t>(p + i) & 31) != 0) {
                    p[i] = static_cast<float>(storage[i]);
                    ++i;
                }
                if constexpr (!detail::is_strided_span_v<StorageT> && requires { { storage.data() }; } &&
                              std::is_same_v<std::remove_const_t<typename StorageT::value_type>, float>) {
                    SrcPtr sp = storage.data();
                    for (; i + 8 <= n; i += 8) {
                        _mm256_stream_ps(p + i, _mm256_loadu_ps(sp + i));
                    }
                } else {
                    if constexpr (simd::is_supported_v<float> && simd::width_v<float> == 8) {
                        using V8 = simd::SimdVec<float>;
                        if constexpr (detail::can_eval_simd_v<StorageT, V8>) {
                            float tmp[8];
                            for (; i + 8 <= n; i += 8) {
                                const V8 v = storage.template eval_simd<V8>(i);
                                v.storeu(tmp);
                                _mm256_stream_ps(p + i, _mm256_loadu_ps(tmp));
                            }
                        } else {
                            for (; i + 8 <= n; i += 8) {
                                __m256 val = _mm256_setr_ps(
                                    static_cast<float>(storage[i]),
                                    static_cast<float>(storage[i + 1]),
                                    static_cast<float>(storage[i + 2]),
                                    static_cast<float>(storage[i + 3]),
                                    static_cast<float>(storage[i + 4]),
                                    static_cast<float>(storage[i + 5]),
                                    static_cast<float>(storage[i + 6]),
                                    static_cast<float>(storage[i + 7])
                                );
                                _mm256_stream_ps(p + i, val);
                            }
                        }
                    } else {
                        for (; i + 8 <= n; i += 8) {
                            __m256 val = _mm256_setr_ps(
                                static_cast<float>(storage[i]),
                                static_cast<float>(storage[i + 1]),
                                static_cast<float>(storage[i + 2]),
                                static_cast<float>(storage[i + 3]),
                                static_cast<float>(storage[i + 4]),
                                static_cast<float>(storage[i + 5]),
                                static_cast<float>(storage[i + 6]),
                                static_cast<float>(storage[i + 7])
                            );
                            _mm256_stream_ps(p + i, val);
                        }
                    }
                }
                for (; i < n; ++i) { p[i] = static_cast<float>(storage[i]); }
                _mm_sfence();
#elif defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
                while (i < n && (reinterpret_cast<std::uintptr_t>(p + i) & 15) != 0) {
                    p[i] = static_cast<float>(storage[i]);
                    ++i;
                }
                if constexpr (!detail::is_strided_span_v<StorageT> && requires { { storage.data() }; } &&
                              std::is_same_v<std::remove_const_t<typename StorageT::value_type>, float>) {
                    SrcPtr sp = storage.data();
                    for (; i + 4 <= n; i += 4) {
                        _mm_stream_ps(p + i, _mm_loadu_ps(sp + i));
                    }
                } else {
                    for (; i + 4 <= n; i += 4) {
                        __m128 val = _mm_setr_ps(
                            static_cast<float>(storage[i]),
                            static_cast<float>(storage[i + 1]),
                            static_cast<float>(storage[i + 2]),
                            static_cast<float>(storage[i + 3])
                        );
                        _mm_stream_ps(p + i, val);
                    }
                }
                for (; i < n; ++i) { p[i] = static_cast<float>(storage[i]); }
                _mm_sfence();
#else
                KEISAN_PRAGMA_SIMD
                for (std::size_t j = 0; j < n; ++j) { p[j] = static_cast<float>(storage[j]); }
#endif
            } else
#endif
            {
                if constexpr (simd::is_supported_v<T>) {
                    using V = simd::SimdVec<T>;
                    if constexpr (detail::can_eval_simd_v<StorageT, V>) {
                        detail::dispatch_assign_simd<std::dynamic_extent, true>(p, n, storage);
                        return;
                    }
                }
                KEISAN_PRAGMA_SIMD
                for (std::size_t i = 0; i < n; ++i) {
                    p[i] = static_cast<T>(storage[i]);
                }
            }
        }
    } // namespace detail

    template<typename T, typename Alloc, VectorOperand Src>
    inline void assign_stream(std::vector<T, Alloc>& dst, const Src& src) {
        const std::size_t n = src.size();
        if (dst.capacity() < n) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error,
                                  "keisan: destination capacity < source size in assign_stream");
            return;
        }
        if (n == 0) {
            dst.resize(0);
            return;
        }
        decltype(auto) storage = detail::as_operand_ref(src);
        detail::OverlapKind overlap = detail::OverlapKind::None;
        if (!dst.empty()) {
            const char* dst_begin = reinterpret_cast<const char*>(dst.data());
            const char* dst_end = dst_begin + (dst.size() > n ? dst.size() : n) * sizeof(T);
            overlap = detail::classify_overlap(storage, dst_begin, dst_end, sizeof(T));
            if (overlap == detail::OverlapKind::Partial) {
                assign(dst, src);
                return;
            }
        }
        const T* old_ptr = dst.data();
        dst.resize(n);
        if (dst.data() != old_ptr) {
            overlap = detail::OverlapKind::None;
        }
        if (overlap == detail::OverlapKind::None) {
            detail::assign_stream_ptr<true, T>(dst.data(), n, src);
        } else {
            detail::assign_stream_ptr<false, T>(dst.data(), n, src);
        }
    }

    template<typename T, std::size_t Extent, VectorOperand Src>
        requires (!std::is_const_v<T>)
    inline void assign_stream(std::span<T, Extent> dst, const Src& src) {
        const std::size_t n = src.size();
        KEISAN_CHECK_SIZE_EQ(dst.size(), n, "keisan: span size mismatch in assign_stream");
        if (n == 0) return;
        decltype(auto) storage = detail::as_operand_ref(src);
        const char* dst_begin = reinterpret_cast<const char*>(dst.data());
        const char* dst_end = dst_begin + n * sizeof(T);
        const detail::OverlapKind overlap = detail::classify_overlap(storage, dst_begin, dst_end, sizeof(T));
        if (overlap == detail::OverlapKind::Partial) {
            assign(dst, src);
            return;
        }
        if (overlap == detail::OverlapKind::None) {
            detail::assign_stream_ptr<true, T>(dst.data(), n, src);
        } else {
            detail::assign_stream_ptr<false, T>(dst.data(), n, src);
        }
    }

} // namespace keisan
