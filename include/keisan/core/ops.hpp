#pragma once

// keisan/core/ops.hpp - Type traits, concepts, and scalar/SIMD functor ops

#include "../ksimd.hpp"
#include "../simd/complex.hpp"
#include "../kmem.hpp"
#include <array>
#include <cassert>
#include <cmath>
#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace keisan {

    namespace detail {
        template<typename T>
        struct is_std_vector : std::false_type {};

        template<typename T, typename Alloc>
        struct is_std_vector<std::vector<T, Alloc>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_std_vector_v = is_std_vector<std::remove_cvref_t<T>>::value;

        template<typename T>
        struct is_std_span : std::false_type {};

        template<typename T, std::size_t Extent>
        struct is_std_span<std::span<T, Extent>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_std_span_v = is_std_span<std::remove_cvref_t<T>>::value;

        template<typename T>
        struct is_std_array : std::false_type {};

        template<typename T, std::size_t N>
        struct is_std_array<std::array<T, N>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_std_array_v = is_std_array<std::remove_cvref_t<T>>::value;

        template<typename T>
        struct is_strided_span : std::false_type {};

        template<typename T>
        struct is_strided_span<StridedSpan<T>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_strided_span_v = is_strided_span<std::remove_cvref_t<T>>::value;

        template<typename T>
        inline constexpr bool is_contiguous_vector_v = is_std_vector_v<T> || is_std_span_v<T> || is_std_array_v<T>;

        template<typename T>
        struct is_complex_val : std::false_type {};

        template<typename T>
        struct is_complex_val<std::complex<T>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_complex_v = is_complex_val<std::remove_cvref_t<T>>::value;

        template<typename T>
        struct real_of {
            using type = std::remove_cvref_t<T>;
        };

        template<typename T>
        struct real_of<std::complex<T>> {
            using type = std::remove_cvref_t<T>;
        };

        template<typename T>
        using real_of_t = typename real_of<T>::type;

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE constexpr auto mag2(const T& v) noexcept {
            if constexpr (is_complex_v<T>) {
                const auto re = v.real();
                const auto im = v.imag();
                return re * re + im * im;
            } else {
                return v * v;
            }
        }

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE constexpr auto conj_helper(const T& v) {
            if constexpr (is_complex_v<T>) {
                return std::conj(v);
            } else {
                return v;
            }
        }

        template<typename T>
        struct is_valid_numeric : std::bool_constant<
            (std::is_arithmetic_v<std::remove_cvref_t<T>> || is_complex_v<T>) &&
            !std::is_same_v<std::remove_cvref_t<T>, bool>
        > {};

        template<typename T>
        inline constexpr bool is_valid_numeric_v = is_valid_numeric<T>::value;

        struct ExprBase {};

        template<typename T>
        inline constexpr bool is_vec_expr_v = std::is_base_of_v<ExprBase, std::remove_cvref_t<T>>;

        template<typename T>
        struct is_mutable_target : std::false_type {};

        template<typename T, typename Alloc>
        struct is_mutable_target<std::vector<T, Alloc>> : std::bool_constant<is_valid_numeric_v<T> && !std::is_const_v<T>> {};

        template<typename T, std::size_t N>
        struct is_mutable_target<std::array<T, N>> : std::bool_constant<is_valid_numeric_v<T> && !std::is_const_v<T>> {};

        template<typename T, std::size_t Extent>
        struct is_mutable_target<std::span<T, Extent>> : std::bool_constant<is_valid_numeric_v<T> && !std::is_const_v<T>> {};

        template<typename T>
        struct is_mutable_target<StridedSpan<T>> : std::bool_constant<is_valid_numeric_v<T> && !std::is_const_v<T>> {};

        template<typename T>
        inline constexpr bool is_mutable_target_v = is_mutable_target<std::remove_cvref_t<T>>::value;
    } // namespace detail

    template<typename T>
    using real_of = detail::real_of<T>;

    template<typename T>
    using real_of_t = typename detail::real_of<T>::type;

    template<typename T>
    concept Scalar = detail::is_valid_numeric_v<T>;

    template<typename T>
    concept NumericVector = (detail::is_contiguous_vector_v<T> || detail::is_strided_span_v<T>) &&
                            Scalar<typename std::remove_cvref_t<T>::value_type>;

    template<typename T>
    concept VectorExpression = detail::is_vec_expr_v<T>;

    template<typename T>
    concept VectorOperand = NumericVector<T> || VectorExpression<T>;

    template<typename T>
    concept VectorContainerTarget = (detail::is_std_vector_v<T> || detail::is_std_array_v<T>) &&
                                    detail::is_mutable_target_v<T>;

    template<typename T>
    concept VectorViewTarget = (detail::is_std_span_v<T> || detail::is_strided_span_v<T>) &&
                               detail::is_mutable_target_v<T>;

    // SYCL Compatibility Concept (verifies TriviallyCopyable for device kernel capture)
    template<typename T>
    concept SyclCompatible = std::is_trivially_copyable_v<std::remove_cvref_t<T>>;

    template<typename T>
    inline constexpr bool is_sycl_compatible_v = SyclCompatible<T>;

    template<typename T, VectorOperand Src>
    KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t count, const Src& src);

    template<typename T, VectorOperand Src>
    KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t count, const Src& src, std::span<T> scratch);

    namespace detail {
        // Arithmetic Functors
        struct OpAdd {
            template<typename L, typename R>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const L &l, const R &r) const noexcept { return l + r; }
        };

        struct OpSub {
            template<typename L, typename R>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const L &l, const R &r) const noexcept { return l - r; }
        };

        struct OpMul {
            template<typename L, typename R>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const L &l, const R &r) const noexcept { return l * r; }
        };

        struct OpDiv {
            template<typename L, typename R>
                requires requires(const L& l, const R& r) { l / r; }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const L &l, const R &r) const noexcept { return l / r; }
        };

        struct OpNeg {
            template<typename T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const T &x) const noexcept { return -x; }
        };

        struct OpPos {
            template<typename T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const T &x) const noexcept { return +x; }
        };

        struct OpConj {
            template<typename T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const T &x) const noexcept {
                if constexpr (is_complex_v<T> || Scalar<T>) {
                    return conj_helper(x);
                } else if constexpr (requires { typename T::value_type; } && is_complex_v<typename T::value_type>) {
                    using simd::conj;
                    return conj(x);
                } else {
                    return x;
                }
            }
        };

        struct OpAbs {
            template<typename T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const T &x) const noexcept {
                if constexpr (is_complex_v<T>) {
                    using std::abs;
                    return abs(x);
                } else if constexpr (std::is_floating_point_v<T>) {
                    if (!std::is_constant_evaluated()) {
                        return std::fabs(x);
                    }
                    if constexpr (sizeof(T) == sizeof(std::uint64_t) && std::numeric_limits<T>::is_iec559) {
                        return std::bit_cast<T>(std::bit_cast<std::uint64_t>(x) & 0x7FFFFFFFFFFFFFFFULL);
                    } else if constexpr (sizeof(T) == sizeof(std::uint32_t) && std::numeric_limits<T>::is_iec559) {
                        return std::bit_cast<T>(std::bit_cast<std::uint32_t>(x) & 0x7FFFFFFFU);
                    } else {
                        return x == static_cast<T>(0)
                            ? static_cast<T>(0)
                            : (x < static_cast<T>(0) ? -x : x);
                    }
                } else if constexpr (std::is_signed_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    return x < static_cast<T>(0)
                        ? static_cast<T>(U{0} - static_cast<U>(x))
                        : x;
                } else if constexpr (std::is_unsigned_v<T>) {
                    return x;
                } else {
                    using simd::abs;
                    using std::abs;
                    return abs(x);
                }
            }
        };

        struct OpFma {
            template<typename A, typename B, typename C>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const A &a, const B &b, const C &c) const noexcept {
                if constexpr (Scalar<A> && Scalar<B> && Scalar<C>) {
                    using R = std::common_type_t<A, B, C>;
                    if constexpr (std::is_floating_point_v<R>) {
                        if (std::is_constant_evaluated()) {
                            // C++20 lacks portable constexpr std::fma (__cpp_lib_constexpr_cmath
                            // is absent here and Clang rejects constexpr std::fma through C++26),
                            // so unfused evaluation applies only during constant evaluation.
                            return static_cast<R>(a) * static_cast<R>(b) + static_cast<R>(c);
                        } else {
                            return std::fma(static_cast<R>(a), static_cast<R>(b), static_cast<R>(c));
                        }
                    } else {
                        return static_cast<R>(a) * static_cast<R>(b) + static_cast<R>(c);
                    }
                } else {
                    using simd::fma;
                    return fma(a, b, c);
                }
            }
        };

        struct OpMin {
            template<Scalar L, Scalar R>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const L &l, const R &r) const noexcept {
                return l < r ? l : r;
            }
        };

        struct OpMax {
            template<Scalar L, Scalar R>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const L &l, const R &r) const noexcept {
                return l > r ? l : r;
            }
        };

        struct OpClamp {
            template<Scalar V, Scalar Lo, Scalar Hi>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto operator()(const V &v, const Lo &lo, const Hi &hi) const noexcept {
                return v < lo ? lo : (v > hi ? hi : v);
            }
        };

        struct OpSqrt {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::sqrt(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using simd::sqrt;
                using std::sqrt;
                return sqrt(x);
            }
        };

        struct OpExp {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::exp(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::exp;
                    return exp(x);
                } else {
                    return simd::exp(x);
                }
            }
        };

        struct OpExp2 {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::exp2(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::exp2;
                    return exp2(x);
                } else {
                    return simd::exp2(x);
                }
            }
        };

        struct OpLog {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::log(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::log;
                    return log(x);
                } else {
                    return simd::log(x);
                }
            }
        };

        struct OpLog2 {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::log2(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::log2;
                    return log2(x);
                } else {
                    return simd::log2(x);
                }
            }
        };

        struct OpSin {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::sin(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::sin;
                    return sin(x);
                } else {
                    return simd::sin(x);
                }
            }
        };

        struct OpCos {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::cos(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::cos;
                    return cos(x);
                } else {
                    return simd::cos(x);
                }
            }
        };

        struct OpSincos {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::sincos(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::sin;
                    using std::cos;
                    const auto s = sin(x);
                    const auto c = cos(x);
                    return std::pair<decltype(s), decltype(c)>{s, c};
                } else {
                    return simd::sincos(x);
                }
            }
        };

        struct OpPow {
            template<typename B, typename E>
                requires (Scalar<B> && Scalar<E>) ||
                         (!Scalar<B> && !Scalar<E> && requires(const B& b, const E& e) { simd::pow(b, e); })
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const B &base, const E &exp) const noexcept {
                if constexpr (Scalar<B> && Scalar<E>) {
                    using std::pow;
                    return pow(base, exp);
                } else {
                    return simd::pow(base, exp);
                }
            }
        };

        struct OpTan {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::tan(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::tan;
                    return tan(x);
                } else {
                    return simd::tan(x);
                }
            }
        };

        struct OpAsin {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::asin(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::asin;
                    return asin(x);
                } else {
                    return simd::asin(x);
                }
            }
        };

        struct OpAcos {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::acos(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::acos;
                    return acos(x);
                } else {
                    return simd::acos(x);
                }
            }
        };

        struct OpAtan {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::atan(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::atan;
                    return atan(x);
                } else {
                    return simd::atan(x);
                }
            }
        };

        struct OpAtan2 {
            template<typename Y, typename X>
                requires (Scalar<Y> && Scalar<X>) ||
                         (!Scalar<Y> && !Scalar<X> && requires(const Y& y, const X& x) { simd::atan2(y, x); })
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const Y &y, const X &x) const noexcept {
                if constexpr (Scalar<Y> && Scalar<X>) {
                    using std::atan2;
                    return atan2(y, x);
                } else {
                    return simd::atan2(y, x);
                }
            }
        };

        struct OpSinh {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::sinh(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::sinh;
                    return sinh(x);
                } else {
                    return simd::sinh(x);
                }
            }
        };

        struct OpCosh {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::cosh(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::cosh;
                    return cosh(x);
                } else {
                    return simd::cosh(x);
                }
            }
        };

        struct OpTanh {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::tanh(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::tanh;
                    return tanh(x);
                } else {
                    return simd::tanh(x);
                }
            }
        };

        struct OpExpm1 {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::expm1(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::expm1;
                    return expm1(x);
                } else {
                    return simd::expm1(x);
                }
            }
        };

        struct OpLog1p {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::log1p(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::log1p;
                    return log1p(x);
                } else {
                    return simd::log1p(x);
                }
            }
        };

        struct OpCopysign {
            template<typename Mag, typename Sgn>
                requires (Scalar<Mag> && Scalar<Sgn>) ||
                         (!Scalar<Mag> && !Scalar<Sgn> && requires(const Mag& m, const Sgn& s) { simd::copysign(m, s); })
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const Mag &mag, const Sgn &sgn) const noexcept {
                if constexpr (Scalar<Mag> && Scalar<Sgn>) {
                    using std::copysign;
                    return copysign(mag, sgn);
                } else {
                    return simd::copysign(mag, sgn);
                }
            }
        };

        struct OpErf {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::erf(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::erf;
                    return erf(x);
                } else {
                    return simd::erf(x);
                }
            }
        };

        struct OpErfc {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::erfc(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::erfc;
                    return erfc(x);
                } else {
                    return simd::erfc(x);
                }
            }
        };

        struct OpLgamma {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::lgamma(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::lgamma;
                    return lgamma(x);
                } else {
                    return simd::lgamma(x);
                }
            }
        };

        struct OpTgamma {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::tgamma(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
#if !defined(__SYCL_DEVICE_ONLY__)
                    using ValT = std::remove_cvref_t<T>;
                    if constexpr ((std::is_same_v<ValT, float> || std::is_same_v<ValT, double>) &&
                                  simd::is_supported_v<ValT>) {
                        using V = simd::SimdVec<ValT>;
                        alignas(64) ValT lanes[V::width]{};
                        simd::tgamma(V(x)).storeu(lanes);
                        return lanes[0];
                    }
#endif
                    using std::tgamma;
                    return tgamma(x);
                } else {
                    return simd::tgamma(x);
                }
            }
        };

        struct OpReal {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::real(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::real;
                    return real(x);
                } else {
                    return simd::real(x);
                }
            }
        };

        struct OpImag {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::imag(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::imag;
                    return imag(x);
                } else {
                    return simd::imag(x);
                }
            }
        };

        struct OpArg {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::arg(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::arg;
                    return arg(x);
                } else {
                    return simd::arg(x);
                }
            }
        };

        struct OpNorm {
            template<typename T>
                requires Scalar<T> || requires(const T& y) { simd::norm(y); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                if constexpr (Scalar<T>) {
                    using std::norm;
                    return norm(x);
                } else {
                    return simd::norm(x);
                }
            }
        };

        template<typename T>
        struct static_extent_of : std::integral_constant<std::size_t, std::dynamic_extent> {};

        template<typename U, std::size_t Extent>
        struct static_extent_of<std::span<U, Extent>> : std::integral_constant<std::size_t, Extent> {};

        template<typename U, std::size_t N>
        struct static_extent_of<std::array<U, N>> : std::integral_constant<std::size_t, N> {};

        template<typename T>
        requires requires { T::static_extent; }
        struct static_extent_of<T> : std::integral_constant<std::size_t, T::static_extent> {};

        template<typename T>
        inline constexpr std::size_t static_extent_v = static_extent_of<std::remove_cvref_t<T>>::value;

    } // namespace detail

} // namespace keisan
