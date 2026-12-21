#pragma once

/*
 * keisan/kcore.hpp
 *
 * Core expression-template AST, TriviallyCopyable VecRef, OwnedVecLeaf for
 * rvalue std::vector safety, shared overlap-scratch helper, fused assign /
 * assign_stream, unified compound operators, and element-wise math functions.
 */

#include "ksimd.hpp"
#include "kmem.hpp"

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
    [[nodiscard]] KEISAN_FORCE_INLINE std::complex<T> reduce_add(const SimdVec<std::complex<T>>& a) noexcept {
        return std::complex<T>(reduce_add(a.re_), reduce_add(a.im_));
    }

} // namespace keisan::simd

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
            template<Scalar T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using std::exp;
                return exp(x);
            }
        };

        struct OpLog {
            template<Scalar T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using std::log;
                return log(x);
            }
        };

        struct OpSin {
            template<Scalar T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using std::sin;
                return sin(x);
            }
        };

        struct OpCos {
            template<Scalar T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using std::cos;
                return cos(x);
            }
        };

        struct OpPow {
            template<Scalar B, Scalar E>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const B &base, const E &exp) const noexcept {
                using std::pow;
                return pow(base, exp);
            }
        };

        struct OpTan {
            template<Scalar T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using std::tan;
                return tan(x);
            }
        };

        struct OpAtan2 {
            template<Scalar Y, Scalar X>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const Y &y, const X &x) const noexcept {
                using std::atan2;
                return atan2(y, x);
            }
        };

        struct OpTanh {
            template<Scalar T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using std::tanh;
                return tanh(x);
            }
        };

        struct OpExpm1 {
            template<Scalar T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using std::expm1;
                return expm1(x);
            }
        };

        struct OpLog1p {
            template<Scalar T>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const T &x) const noexcept {
                using std::log1p;
                return log1p(x);
            }
        };

        struct OpCopysign {
            template<Scalar Mag, Scalar Sgn>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE auto operator()(const Mag &mag, const Sgn &sgn) const noexcept {
                using std::copysign;
                return copysign(mag, sgn);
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

        // TriviallyCopyable View of lvalue vector/span/array operands for expression evaluation
        template<NumericVector Vec>
        struct VecRef {
            using value_type = typename std::remove_cvref_t<Vec>::value_type;
            static constexpr std::size_t static_extent = static_extent_v<Vec>;
            const value_type* ptr_ = nullptr;
            std::size_t size_ = 0;

            constexpr VecRef() noexcept = default;
            constexpr VecRef(const VecRef&) noexcept = default;
            constexpr VecRef(VecRef&&) noexcept = default;
            constexpr VecRef& operator=(const VecRef&) noexcept = default;
            constexpr VecRef& operator=(VecRef&&) noexcept = default;
            ~VecRef() = default;

            KEISAN_HOST_DEVICE_INLINE explicit constexpr VecRef(const Vec &v) noexcept
                : ptr_(v.data()), size_(v.size()) {}

            KEISAN_HOST_DEVICE_INLINE constexpr VecRef(const value_type* ptr, std::size_t count) noexcept
                : ptr_(ptr), size_(count) {}

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t size() const noexcept { return size_; }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type operator[](std::size_t i) const noexcept { return ptr_[i]; }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr const value_type* data() const noexcept { return ptr_; }

            template<std::size_t Align>
            [[nodiscard]] KEISAN_FORCE_INLINE bool is_aligned() const noexcept {
                return simd::is_aligned<Align>(ptr_);
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd(std::size_t i) const noexcept {
                return V::loadu(ptr_ + i);
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_aligned(std::size_t i) const noexcept {
                return V::loada(ptr_ + i);
            }
        };

        // Owning Expression Leaf for rvalue std::vector operands (moves buffer, zero extra malloc)
        template<typename Vec>
        struct OwnedVecLeaf : ExprBase {
            using value_type = typename std::remove_cvref_t<Vec>::value_type;
            static constexpr std::size_t static_extent = std::dynamic_extent;
            std::remove_cvref_t<Vec> vec_;

            OwnedVecLeaf() = default;
            explicit OwnedVecLeaf(std::remove_cvref_t<Vec>&& v) noexcept : vec_(std::move(v)) {}
            OwnedVecLeaf(const OwnedVecLeaf&) = default;
            OwnedVecLeaf(OwnedVecLeaf&&) noexcept = default;
            OwnedVecLeaf& operator=(const OwnedVecLeaf&) = default;
            OwnedVecLeaf& operator=(OwnedVecLeaf&&) noexcept = default;
            ~OwnedVecLeaf() = default;

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE std::size_t size() const noexcept { return vec_.size(); }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE value_type operator[](std::size_t i) const noexcept { return vec_[i]; }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE const value_type* data() const noexcept { return vec_.data(); }

            template<std::size_t Align>
            [[nodiscard]] KEISAN_FORCE_INLINE bool is_aligned() const noexcept {
                return simd::is_aligned<Align>(vec_.data());
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd(std::size_t i) const noexcept {
                return V::loadu(vec_.data() + i);
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_aligned(std::size_t i) const noexcept {
                return V::loada(vec_.data() + i);
            }
        };

        template<typename T>
        inline constexpr bool is_rvalue_std_vector_v = !std::is_lvalue_reference_v<T> && is_std_vector_v<T>;

        template<typename T>
        inline constexpr bool is_rvalue_std_array_v = !std::is_lvalue_reference_v<T> && is_std_array_v<T>;

        template<typename T>
        inline constexpr bool is_rvalue_raw_container_v = is_rvalue_std_vector_v<T> || is_rvalue_std_array_v<T>;

        template<Scalar S>
        struct ScalarVal {
            using value_type = S;
            static constexpr std::size_t static_extent = std::dynamic_extent;
            S val;

            constexpr ScalarVal() noexcept : val(0) {}
            constexpr ScalarVal(const ScalarVal&) noexcept = default;
            constexpr ScalarVal(ScalarVal&&) noexcept = default;
            constexpr ScalarVal& operator=(const ScalarVal&) noexcept = default;
            constexpr ScalarVal& operator=(ScalarVal&&) noexcept = default;
            ~ScalarVal() = default;

            KEISAN_HOST_DEVICE_INLINE explicit constexpr ScalarVal(S s) noexcept : val(s) {}

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr S operator[](std::size_t) const noexcept { return val; }

            template<std::size_t Align>
            [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool is_aligned() const noexcept {
                return true;
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd(std::size_t) const noexcept {
                return V(static_cast<typename V::value_type>(val));
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_aligned(std::size_t) const noexcept {
                return V(static_cast<typename V::value_type>(val));
            }
        };

        template<typename T>
        struct OperandStorage;

        template<NumericVector Vec>
        struct OperandStorage<Vec> {
            using type = std::conditional_t<
                is_rvalue_std_vector_v<Vec>,
                OwnedVecLeaf<std::remove_cvref_t<Vec>>,
                std::conditional_t<
                    is_strided_span_v<Vec>,
                    std::remove_cvref_t<Vec>,
                    VecRef<std::remove_cvref_t<Vec>>
                >
            >;
        };

        template<Scalar S>
        struct OperandStorage<S> {
            using type = ScalarVal<std::remove_cvref_t<S>>;
        };

        template<VectorExpression Expr>
        struct OperandStorage<Expr> {
            using type = std::remove_cvref_t<Expr>;
        };

        template<typename T>
        using operand_storage_t = typename OperandStorage<T>::type;

        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto make_operand(T&& x)
            noexcept(std::is_nothrow_constructible_v<operand_storage_t<T>, T&&>) {
            return operand_storage_t<T>(std::forward<T>(x));
        }

        // Returns a const reference to existing VectorExpression nodes without copying OwnedVecLeaf,
        // or constructs a lightweight TriviallyCopyable leaf for NumericVector / Scalar.
        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr decltype(auto) as_operand_ref(const T& x) noexcept {
            if constexpr (VectorExpression<T>) {
                return x;
            } else {
                return operand_storage_t<const T&>(x);
            }
        }

        template<typename T>
        inline constexpr bool is_scalar_val_v = false;
        template<typename S>
        inline constexpr bool is_scalar_val_v<ScalarVal<S>> = true;

        template<typename Op, typename Lhs, typename Rhs>
        struct BinExpr;

        template<typename T>
        inline constexpr bool is_mul_expr_v = false;
        template<typename L, typename R>
        inline constexpr bool is_mul_expr_v<BinExpr<OpMul, L, R>> = true;

        // Binary Expression (TriviallyCopyable when Lhs and Rhs are TriviallyCopyable)
        template<typename Op, typename Lhs, typename Rhs>
        struct BinExpr : ExprBase {
            using value_type = std::remove_cvref_t<decltype(std::declval<Op>()(
                std::declval<typename Lhs::value_type>(),
                std::declval<typename Rhs::value_type>()
            ))>;
            static constexpr std::size_t static_extent =
                (static_extent_v<Lhs> != std::dynamic_extent) ? static_extent_v<Lhs> : static_extent_v<Rhs>;

            Op op;
            Lhs lhs;
            Rhs rhs;

            KEISAN_HOST_DEVICE_INLINE constexpr BinExpr(Op o, Lhs l, Rhs r)
                : op(o), lhs(std::move(l)), rhs(std::move(r)) {
                if constexpr (!is_scalar_val_v<Lhs> && !is_scalar_val_v<Rhs>) {
                    if (lhs.size() != rhs.size()) [[unlikely]] {
                        KEISAN_THROW_OR_ABORT(std::invalid_argument,
                                              "keisan: vector size mismatch in binary expression");
                    }
                }
            }

            constexpr BinExpr(const BinExpr&) = default;
            constexpr BinExpr(BinExpr&&) noexcept = default;
            constexpr BinExpr& operator=(const BinExpr&) = default;
            constexpr BinExpr& operator=(BinExpr&&) noexcept = default;
            ~BinExpr() = default;

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t size() const noexcept {
                if constexpr (is_scalar_val_v<Lhs>) { return rhs.size(); } else { return lhs.size(); }
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type operator[](std::size_t i) const noexcept {
                return static_cast<value_type>(op(lhs[i], rhs[i]));
            }

            template<std::size_t Align>
            [[nodiscard]] KEISAN_FORCE_INLINE bool is_aligned() const noexcept {
                return lhs.template is_aligned<Align>() && rhs.template is_aligned<Align>();
            }

            template<bool Aligned, typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_impl(std::size_t i) const noexcept {
                if constexpr (requires(const V& x) { simd::fma(x, x, x); simd::fnma(x, x, x); simd::fms(x, x, x); }) {
                    if constexpr (std::is_same_v<Op, OpAdd> && is_mul_expr_v<Lhs>) {
                        const V ma = [&]() {
                            if constexpr (Aligned) { return lhs.lhs.template eval_simd_aligned<V>(i); }
                            else { return lhs.lhs.template eval_simd<V>(i); }
                        }();
                        const V mb = [&]() {
                            if constexpr (Aligned) { return lhs.rhs.template eval_simd_aligned<V>(i); }
                            else { return lhs.rhs.template eval_simd<V>(i); }
                        }();
                        const V r = [&]() {
                            if constexpr (Aligned) { return rhs.template eval_simd_aligned<V>(i); }
                            else { return rhs.template eval_simd<V>(i); }
                        }();
                        return simd::fma(ma, mb, r);
                    } else if constexpr (std::is_same_v<Op, OpAdd> && is_mul_expr_v<Rhs>) {
                        const V l = [&]() {
                            if constexpr (Aligned) { return lhs.template eval_simd_aligned<V>(i); }
                            else { return lhs.template eval_simd<V>(i); }
                        }();
                        const V ma = [&]() {
                            if constexpr (Aligned) { return rhs.lhs.template eval_simd_aligned<V>(i); }
                            else { return rhs.lhs.template eval_simd<V>(i); }
                        }();
                        const V mb = [&]() {
                            if constexpr (Aligned) { return rhs.rhs.template eval_simd_aligned<V>(i); }
                            else { return rhs.rhs.template eval_simd<V>(i); }
                        }();
                        return simd::fma(ma, mb, l);
                    } else if constexpr (std::is_same_v<Op, OpSub> && is_mul_expr_v<Rhs>) {
                        const V l = [&]() {
                            if constexpr (Aligned) { return lhs.template eval_simd_aligned<V>(i); }
                            else { return lhs.template eval_simd<V>(i); }
                        }();
                        const V ma = [&]() {
                            if constexpr (Aligned) { return rhs.lhs.template eval_simd_aligned<V>(i); }
                            else { return rhs.lhs.template eval_simd<V>(i); }
                        }();
                        const V mb = [&]() {
                            if constexpr (Aligned) { return rhs.rhs.template eval_simd_aligned<V>(i); }
                            else { return rhs.rhs.template eval_simd<V>(i); }
                        }();
                        return simd::fnma(ma, mb, l);
                    } else if constexpr (std::is_same_v<Op, OpSub> && is_mul_expr_v<Lhs>) {
                        const V ma = [&]() {
                            if constexpr (Aligned) { return lhs.lhs.template eval_simd_aligned<V>(i); }
                            else { return lhs.lhs.template eval_simd<V>(i); }
                        }();
                        const V mb = [&]() {
                            if constexpr (Aligned) { return lhs.rhs.template eval_simd_aligned<V>(i); }
                            else { return lhs.rhs.template eval_simd<V>(i); }
                        }();
                        const V r = [&]() {
                            if constexpr (Aligned) { return rhs.template eval_simd_aligned<V>(i); }
                            else { return rhs.template eval_simd<V>(i); }
                        }();
                        return simd::fms(ma, mb, r);
                    }
                }
                const V l = [&]() {
                    if constexpr (Aligned) { return lhs.template eval_simd_aligned<V>(i); }
                    else { return lhs.template eval_simd<V>(i); }
                }();
                const V r = [&]() {
                    if constexpr (Aligned) { return rhs.template eval_simd_aligned<V>(i); }
                    else { return rhs.template eval_simd<V>(i); }
                }();
                if constexpr (std::is_same_v<Op, OpMin>) {
                    return simd::select(l < r, l, r);
                } else if constexpr (std::is_same_v<Op, OpMax>) {
                    return simd::select(l > r, l, r);
                } else {
                    return op(l, r);
                }
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd(std::size_t i) const noexcept {
                return eval_simd_impl<false, V>(i);
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_aligned(std::size_t i) const noexcept {
                return eval_simd_impl<true, V>(i);
            }

            template<typename Alloc = std::allocator<value_type>>
            [[nodiscard]] std::vector<value_type, Alloc> eval(const Alloc &alloc = Alloc{}) const {
                std::vector<value_type, Alloc> result(size(), alloc);
                assign_into(result.data(), result.size(), *this);
                return result;
            }

            explicit operator std::vector<value_type>() const { return eval(); }
        };

        // Unary Expression (TriviallyCopyable when Operand is TriviallyCopyable)
        template<typename Op, typename Operand>
        struct UnaryExpr : ExprBase {
            using value_type = std::remove_cvref_t<decltype(std::declval<Op>()(std::declval<typename Operand::value_type>()))>;
            static constexpr std::size_t static_extent = static_extent_v<Operand>;

            Op op;
            Operand operand;

            KEISAN_HOST_DEVICE_INLINE constexpr UnaryExpr(Op o, Operand arg)
                : op(o), operand(std::move(arg)) {}

            constexpr UnaryExpr(const UnaryExpr&) = default;
            constexpr UnaryExpr(UnaryExpr&&) noexcept = default;
            constexpr UnaryExpr& operator=(const UnaryExpr&) = default;
            constexpr UnaryExpr& operator=(UnaryExpr&&) noexcept = default;
            ~UnaryExpr() = default;

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t size() const noexcept { return operand.size(); }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type operator[](std::size_t i) const noexcept {
                return static_cast<value_type>(op(operand[i]));
            }

            template<std::size_t Align>
            [[nodiscard]] KEISAN_FORCE_INLINE bool is_aligned() const noexcept {
                return operand.template is_aligned<Align>();
            }

            template<bool Aligned, typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_impl(std::size_t i) const noexcept {
                const V v = [&]() {
                    if constexpr (Aligned) { return operand.template eval_simd_aligned<V>(i); }
                    else { return operand.template eval_simd<V>(i); }
                }();
                if constexpr (std::is_same_v<Op, OpAbs>) {
                    return simd::abs(v);
                } else {
                    return op(v);
                }
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd(std::size_t i) const noexcept {
                return eval_simd_impl<false, V>(i);
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_aligned(std::size_t i) const noexcept {
                return eval_simd_impl<true, V>(i);
            }

            template<typename Alloc = std::allocator<value_type>>
            [[nodiscard]] std::vector<value_type, Alloc> eval(const Alloc &alloc = Alloc{}) const {
                std::vector<value_type, Alloc> result(size(), alloc);
                assign_into(result.data(), result.size(), *this);
                return result;
            }

            explicit operator std::vector<value_type>() const { return eval(); }
        };

        // Ternary Expression (TriviallyCopyable for FMA, etc.)
        template<typename Op, typename A, typename B, typename C>
        struct TernaryExpr : ExprBase {
            using value_type = std::remove_cvref_t<decltype(std::declval<Op>()(
                std::declval<typename A::value_type>(),
                std::declval<typename B::value_type>(),
                std::declval<typename C::value_type>()
            ))>;
            static constexpr std::size_t static_extent =
                (static_extent_v<A> != std::dynamic_extent) ? static_extent_v<A> :
                (static_extent_v<B> != std::dynamic_extent) ? static_extent_v<B> :
                static_extent_v<C>;

            Op op;
            A a;
            B b;
            C c;

            KEISAN_HOST_DEVICE_INLINE constexpr TernaryExpr(Op o, A arg_a, B arg_b, C arg_c)
                : op(o), a(std::move(arg_a)), b(std::move(arg_b)), c(std::move(arg_c)) {
                std::size_t expected_size = 0;
                bool has_size = false;
                auto check_size = [&](const auto &operand) {
                    using OpType = std::remove_cvref_t<decltype(operand)>;
                    if constexpr (!is_scalar_val_v<OpType>) {
                        if (!has_size) {
                            expected_size = operand.size();
                            has_size = true;
                        } else if (operand.size() != expected_size) {
                            KEISAN_THROW_OR_ABORT(std::invalid_argument,
                                                  "keisan: vector size mismatch in ternary expression");
                        }
                    }
                };
                check_size(a);
                check_size(b);
                check_size(c);
            }

            constexpr TernaryExpr(const TernaryExpr&) = default;
            constexpr TernaryExpr(TernaryExpr&&) noexcept = default;
            constexpr TernaryExpr& operator=(const TernaryExpr&) = default;
            constexpr TernaryExpr& operator=(TernaryExpr&&) noexcept = default;
            ~TernaryExpr() = default;

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t size() const noexcept {
                if constexpr (!is_scalar_val_v<A>) { return a.size(); }
                else if constexpr (!is_scalar_val_v<B>) { return b.size(); }
                else { return c.size(); }
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type operator[](std::size_t i) const noexcept {
                return static_cast<value_type>(op(a[i], b[i], c[i]));
            }

            template<std::size_t Align>
            [[nodiscard]] KEISAN_FORCE_INLINE bool is_aligned() const noexcept {
                return a.template is_aligned<Align>() &&
                       b.template is_aligned<Align>() &&
                       c.template is_aligned<Align>();
            }

            template<bool Aligned, typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_impl(std::size_t i) const noexcept {
                const V va = [&]() {
                    if constexpr (Aligned) { return a.template eval_simd_aligned<V>(i); }
                    else { return a.template eval_simd<V>(i); }
                }();
                const V vb = [&]() {
                    if constexpr (Aligned) { return b.template eval_simd_aligned<V>(i); }
                    else { return b.template eval_simd<V>(i); }
                }();
                const V vc = [&]() {
                    if constexpr (Aligned) { return c.template eval_simd_aligned<V>(i); }
                    else { return c.template eval_simd<V>(i); }
                }();
                if constexpr (std::is_same_v<Op, OpClamp>) {
#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
                    return simd::min(simd::max(va, vb), vc);
#else
                    return simd::select(va < vb, vb, simd::select(va > vc, vc, va));
#endif
                } else if constexpr (std::is_same_v<Op, OpFma>) {
                    return simd::fma(va, vb, vc);
                } else {
                    return op(va, vb, vc);
                }
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd(std::size_t i) const noexcept {
                return eval_simd_impl<false, V>(i);
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_aligned(std::size_t i) const noexcept {
                return eval_simd_impl<true, V>(i);
            }

            template<typename Alloc = std::allocator<value_type>>
            [[nodiscard]] std::vector<value_type, Alloc> eval(const Alloc &alloc = Alloc{}) const {
                std::vector<value_type, Alloc> result(size(), alloc);
                assign_into(result.data(), result.size(), *this);
                return result;
            }

            explicit operator std::vector<value_type>() const { return eval(); }
        };

        template<typename Op, typename L, typename R>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto make_bin_expr(Op op, L&& l, R&& r) {
            return BinExpr<Op, operand_storage_t<L>, operand_storage_t<R>>(
                op, make_operand(std::forward<L>(l)), make_operand(std::forward<R>(r)));
        }

        template<typename Op, typename Arg>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto make_unary_expr(Op op, Arg&& arg) {
            return UnaryExpr<Op, operand_storage_t<Arg>>(op, make_operand(std::forward<Arg>(arg)));
        }

        template<typename Op, typename A, typename B, typename C>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto make_ternary_expr(Op op, A&& a, B&& b, C&& c) {
            return TernaryExpr<Op, operand_storage_t<A>, operand_storage_t<B>, operand_storage_t<C>>(
                op, make_operand(std::forward<A>(a)), make_operand(std::forward<B>(b)), make_operand(std::forward<C>(c)));
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool addr_ranges_overlap(
            std::uintptr_t a_beg, std::uintptr_t a_end,
            std::uintptr_t b_beg, std::uintptr_t b_end) noexcept {
            return a_beg < b_end && b_beg < a_end;
        }

        KEISAN_HOST_DEVICE_INLINE bool memory_ranges_overlap(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) noexcept {
            if (!a || !b || a_bytes == 0 || b_bytes == 0) return false;
            const auto a_beg = reinterpret_cast<std::uintptr_t>(a);
            const auto b_beg = reinterpret_cast<std::uintptr_t>(b);
            constexpr auto kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
            const auto a_len = static_cast<std::uintptr_t>(a_bytes);
            const auto b_len = static_cast<std::uintptr_t>(b_bytes);
            const auto a_end = (a_len > kMaxAddr - a_beg) ? kMaxAddr : a_beg + a_len;
            const auto b_end = (b_len > kMaxAddr - b_beg) ? kMaxAddr : b_beg + b_len;
            return addr_ranges_overlap(a_beg, a_end, b_beg, b_end);
        }

        [[nodiscard]] KEISAN_HOST_DEVICE constexpr bool checked_size_add(
            std::size_t a,
            std::size_t b,
            std::size_t& out
        ) noexcept {
            if (a > std::numeric_limits<std::size_t>::max() - b) {
                return false;
            }
            out = a + b;
            return true;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE constexpr bool checked_size_mul(
            std::size_t a,
            std::size_t b,
            std::size_t& out
        ) noexcept {
            if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
                return false;
            }
            out = a * b;
            return true;
        }

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
#define KEISAN_ASSERT_NO_ALIAS(ptr1, bytes1, ptr2, bytes2) \
    do { \
        const void* keisan_alias_p1_ = static_cast<const void*>(ptr1); \
        const void* keisan_alias_p2_ = static_cast<const void*>(ptr2); \
        const std::size_t keisan_alias_b1_ = static_cast<std::size_t>(bytes1); \
        const std::size_t keisan_alias_b2_ = static_cast<std::size_t>(bytes2); \
        if (keisan_alias_p1_ && keisan_alias_p2_ && keisan_alias_b1_ > 0 && keisan_alias_b2_ > 0) { \
            assert(!::keisan::detail::memory_ranges_overlap( \
                keisan_alias_p1_, keisan_alias_b1_, keisan_alias_p2_, keisan_alias_b2_) && \
                "keisan: memory ranges must not alias"); \
        } \
    } while (false)
#else
#define KEISAN_ASSERT_NO_ALIAS(ptr1, bytes1, ptr2, bytes2) \
    do { (void)(ptr1); (void)(bytes1); (void)(ptr2); (void)(bytes2); } while (false)
#endif

        [[nodiscard]] KEISAN_HOST_DEVICE constexpr bool checked_tensor_elements(
            std::size_t nx,
            std::size_t ny,
            std::size_t nz,
            std::size_t& out_total
        ) noexcept {
            if (nx == 0 || ny == 0 || nz == 0) {
                out_total = 0;
                return true;
            }
            if (nx > std::numeric_limits<std::size_t>::max() / ny ||
                (nx * ny) > std::numeric_limits<std::size_t>::max() / nz) [[unlikely]] {
                return false;
            }
            out_total = nx * ny * nz;
            return true;
        }

        enum class OverlapKind : std::uint8_t { None, Exact, Partial };

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr OverlapKind combine_overlap(OverlapKind a, OverlapKind b) noexcept {
            if (a == OverlapKind::Partial || b == OverlapKind::Partial) return OverlapKind::Partial;
            if (a == OverlapKind::Exact || b == OverlapKind::Exact) return OverlapKind::Exact;
            return OverlapKind::None;
        }

        template<typename S>
        KEISAN_HOST_DEVICE_INLINE constexpr OverlapKind classify_overlap(const ScalarVal<S>&, const char*, const char*, std::size_t, std::size_t = 1) noexcept {
            return OverlapKind::None;
        }

        template<typename Vec>
        KEISAN_HOST_DEVICE_INLINE OverlapKind classify_overlap(const VecRef<Vec>& ref, const char* dst_begin, const char* dst_end, std::size_t dst_elem_size, std::size_t dst_stride = 1) noexcept {
            using SrcT = std::remove_cv_t<typename VecRef<Vec>::value_type>;
            if (!ref.data() || ref.size() == 0 || !dst_begin || !dst_end) return OverlapKind::None;
            const auto p_begin = reinterpret_cast<std::uintptr_t>(ref.data());
            const auto p_end = p_begin + static_cast<std::uintptr_t>(ref.size() * sizeof(SrcT));
            const auto d_begin = reinterpret_cast<std::uintptr_t>(dst_begin);
            const auto d_end = reinterpret_cast<std::uintptr_t>(dst_end);
            if (!addr_ranges_overlap(p_begin, p_end, d_begin, d_end)) return OverlapKind::None;
            if (p_begin == d_begin && dst_stride == 1 && sizeof(SrcT) == dst_elem_size) {
                return OverlapKind::Exact;
            }
            return OverlapKind::Partial;
        }

        template<typename Vec>
        KEISAN_HOST_DEVICE_INLINE OverlapKind classify_overlap(const OwnedVecLeaf<Vec>&, const char*, const char*, std::size_t, std::size_t = 1) noexcept {
            return OverlapKind::None;
        }

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE OverlapKind classify_overlap(const StridedSpan<T>& ref, const char* dst_begin, const char* dst_end, std::size_t dst_elem_size, std::size_t dst_stride = 1) noexcept {
            using SrcT = std::remove_cv_t<T>;
            if (!ref.data() || ref.size() == 0 || !dst_begin || !dst_end) return OverlapKind::None;
            const auto p_begin = reinterpret_cast<std::uintptr_t>(ref.data());
            const std::size_t span_elems = (ref.stride() == 0) ? 1 : ((ref.size() - 1) * ref.stride() + 1);
            const auto p_end = p_begin + static_cast<std::uintptr_t>(span_elems * sizeof(SrcT));
            const auto d_begin = reinterpret_cast<std::uintptr_t>(dst_begin);
            const auto d_end = reinterpret_cast<std::uintptr_t>(dst_end);
            if (!addr_ranges_overlap(p_begin, p_end, d_begin, d_end)) return OverlapKind::None;
            if (p_begin == d_begin && ref.stride() == dst_stride && sizeof(SrcT) == dst_elem_size) {
                return OverlapKind::Exact;
            }
            return OverlapKind::Partial;
        }

        template<typename Op, typename L, typename R>
        KEISAN_HOST_DEVICE_INLINE OverlapKind classify_overlap(const BinExpr<Op, L, R>& expr, const char* dst_begin, const char* dst_end, std::size_t dst_elem_size, std::size_t dst_stride = 1) noexcept {
            const OverlapKind lk = classify_overlap(expr.lhs, dst_begin, dst_end, dst_elem_size, dst_stride);
            if (lk == OverlapKind::Partial) return OverlapKind::Partial;
            return combine_overlap(lk, classify_overlap(expr.rhs, dst_begin, dst_end, dst_elem_size, dst_stride));
        }

        template<typename Op, typename Arg>
        KEISAN_HOST_DEVICE_INLINE OverlapKind classify_overlap(const UnaryExpr<Op, Arg>& expr, const char* dst_begin, const char* dst_end, std::size_t dst_elem_size, std::size_t dst_stride = 1) noexcept {
            return classify_overlap(expr.operand, dst_begin, dst_end, dst_elem_size, dst_stride);
        }

        template<typename Op, typename A, typename B, typename C>
        KEISAN_HOST_DEVICE_INLINE OverlapKind classify_overlap(const TernaryExpr<Op, A, B, C>& expr, const char* dst_begin, const char* dst_end, std::size_t dst_elem_size, std::size_t dst_stride = 1) noexcept {
            const OverlapKind ak = classify_overlap(expr.a, dst_begin, dst_end, dst_elem_size, dst_stride);
            if (ak == OverlapKind::Partial) return OverlapKind::Partial;
            const OverlapKind bk = combine_overlap(ak, classify_overlap(expr.b, dst_begin, dst_end, dst_elem_size, dst_stride));
            if (bk == OverlapKind::Partial) return OverlapKind::Partial;
            return combine_overlap(bk, classify_overlap(expr.c, dst_begin, dst_end, dst_elem_size, dst_stride));
        }

        template<typename Expr>
        KEISAN_HOST_DEVICE_INLINE bool has_partial_overlap(const Expr& expr, const char* dst_begin, const char* dst_end, std::size_t dst_elem_size, std::size_t dst_stride = 1) noexcept {
            return classify_overlap(expr, dst_begin, dst_end, dst_elem_size, dst_stride) == OverlapKind::Partial;
        }

        template<typename S>
        KEISAN_HOST_DEVICE_INLINE constexpr void assert_expr_no_alias(const ScalarVal<S>&, const void*, std::size_t) noexcept {}

        template<typename Vec>
        KEISAN_HOST_DEVICE_INLINE void assert_expr_no_alias(const VecRef<Vec>& ref, const void* dst, std::size_t dst_bytes) noexcept {
            using SrcT = std::remove_cv_t<typename VecRef<Vec>::value_type>;
            KEISAN_ASSERT_NO_ALIAS(dst, dst_bytes, ref.data(), ref.size() * sizeof(SrcT));
        }

        template<typename Vec>
        KEISAN_HOST_DEVICE_INLINE void assert_expr_no_alias(const OwnedVecLeaf<Vec>&, const void*, std::size_t) noexcept {}

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE void assert_expr_no_alias(const StridedSpan<T>& ref, const void* dst, std::size_t dst_bytes) noexcept {
            using SrcT = std::remove_cv_t<T>;
            const std::size_t span_elems = (ref.size() == 0) ? 0 : ((ref.stride() == 0) ? 1 : ((ref.size() - 1) * ref.stride() + 1));
            KEISAN_ASSERT_NO_ALIAS(dst, dst_bytes, ref.data(), span_elems * sizeof(SrcT));
        }

        template<typename Op, typename L, typename R>
        KEISAN_HOST_DEVICE_INLINE void assert_expr_no_alias(const BinExpr<Op, L, R>& expr, const void* dst, std::size_t dst_bytes) noexcept {
            assert_expr_no_alias(expr.lhs, dst, dst_bytes);
            assert_expr_no_alias(expr.rhs, dst, dst_bytes);
        }

        template<typename Op, typename Arg>
        KEISAN_HOST_DEVICE_INLINE void assert_expr_no_alias(const UnaryExpr<Op, Arg>& expr, const void* dst, std::size_t dst_bytes) noexcept {
            assert_expr_no_alias(expr.operand, dst, dst_bytes);
        }

        template<typename Op, typename A, typename B, typename C>
        KEISAN_HOST_DEVICE_INLINE void assert_expr_no_alias(const TernaryExpr<Op, A, B, C>& expr, const void* dst, std::size_t dst_bytes) noexcept {
            assert_expr_no_alias(expr.a, dst, dst_bytes);
            assert_expr_no_alias(expr.b, dst, dst_bytes);
            assert_expr_no_alias(expr.c, dst, dst_bytes);
        }

        // Single shared overlap-scratch helper replacing duplicated STACK_BUF_CAP -> scratch -> zero-malloc/heap/device ladders
        template<typename T, std::size_t StackCap = 1024, typename FillFn, typename ConsumeFn>
        KEISAN_HOST_DEVICE_INLINE void with_overlap_scratch(
            std::size_t count,
            std::span<T> scratch,
            const char* err_ctx,
            FillFn&& fill_fn,
            ConsumeFn&& consume_fn
        ) {
#if defined(__SYCL_DEVICE_ONLY__)
            constexpr std::size_t effective_cap = (StackCap < 128) ? StackCap : 128;
#else
            constexpr std::size_t effective_cap = StackCap;
#endif
            if (count <= effective_cap) {
                T local_buf[effective_cap];
                fill_fn(local_buf);
                consume_fn(local_buf);
                return;
            } else if (!scratch.empty()) {
                if (scratch.size() < count) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, err_ctx);
                    return;
                }
                fill_fn(scratch.data());
                consume_fn(scratch.data());
                return;
            }
#if defined(KEISAN_STRICT_ZERO_MALLOC)
            else {
                KEISAN_THROW_BAD_ALLOC(err_ctx);
                return;
            }
#elif !defined(__SYCL_DEVICE_ONLY__)
            else {
                std::vector<T> local_buf(count);
                fill_fn(local_buf.data());
                consume_fn(local_buf.data());
                return;
            }
#else
            else {
                KEISAN_DEVICE_ASSERT(false, err_ctx);
                return;
            }
#endif
        }

        template<typename T, std::size_t StackCap = 1024, typename FillFn, typename ConsumeFn>
        inline void with_overlap_scratch(
            std::size_t count,
            WorkspaceArena& arena,
            const char* /*err_ctx*/,
            FillFn&& fill_fn,
            ConsumeFn&& consume_fn
        ) {
#if defined(__SYCL_DEVICE_ONLY__)
            constexpr std::size_t effective_cap = (StackCap < 128) ? StackCap : 128;
#else
            constexpr std::size_t effective_cap = StackCap;
#endif
            if (count <= effective_cap) {
                T local_buf[effective_cap];
                fill_fn(local_buf);
                consume_fn(local_buf);
                return;
            }
            auto scope = arena.scope();
            std::span<T> buf = arena.allocate<T>(count);
            fill_fn(buf.data());
            consume_fn(buf.data());
        }

        // Compile-time SIMD vectorization eligibility trait
        template<typename Expr, typename V>
        struct can_eval_simd : std::false_type {};

        template<typename Expr, typename V>
        inline constexpr bool can_eval_simd_v =
            simd::is_supported_v<typename V::value_type> &&
            can_eval_simd<std::remove_cvref_t<Expr>, V>::value;

        template<typename Vec, typename V>
        struct can_eval_simd<VecRef<Vec>, V>
            : std::bool_constant<std::is_same_v<std::remove_const_t<typename VecRef<Vec>::value_type>, typename V::value_type>> {};

        template<typename Vec, typename V>
        struct can_eval_simd<OwnedVecLeaf<Vec>, V>
            : std::bool_constant<std::is_same_v<std::remove_const_t<typename OwnedVecLeaf<Vec>::value_type>, typename V::value_type>> {};

        template<typename S, typename V>
        struct can_eval_simd<ScalarVal<S>, V>
            : std::bool_constant<
                (std::is_arithmetic_v<S> && !std::is_same_v<S, bool>) ||
                (is_complex_v<typename V::value_type> && is_complex_v<S>)
            > {};

        template<typename Op, typename V>
        consteval bool unary_op_supports_simd() noexcept {
            if constexpr (std::is_same_v<Op, OpAbs>) {
                return true;
            } else {
                return requires(const Op& o, const V& v) { { o(v) } -> std::convertible_to<V>; };
            }
        }

        template<typename Op, typename V>
        consteval bool bin_op_supports_simd() noexcept {
            if constexpr (std::is_same_v<Op, OpMin> || std::is_same_v<Op, OpMax>) {
                return true;
            } else {
                return requires(const Op& o, const V& l, const V& r) { { o(l, r) } -> std::convertible_to<V>; };
            }
        }

        template<typename Op, typename V>
        consteval bool ternary_op_supports_simd() noexcept {
            if constexpr (std::is_same_v<Op, OpClamp> || std::is_same_v<Op, OpFma>) {
                return true;
            } else {
                return requires(const Op& o, const V& a, const V& b, const V& c) { { o(a, b, c) } -> std::convertible_to<V>; };
            }
        }

        template<typename Op, typename Arg, typename V>
        struct can_eval_simd<UnaryExpr<Op, Arg>, V>
            : std::bool_constant<can_eval_simd<std::remove_cvref_t<Arg>, V>::value && unary_op_supports_simd<Op, V>()> {};

        template<typename Op, typename Lhs, typename Rhs, typename V>
        struct can_eval_simd<BinExpr<Op, Lhs, Rhs>, V>
            : std::bool_constant<can_eval_simd<std::remove_cvref_t<Lhs>, V>::value &&
                                 can_eval_simd<std::remove_cvref_t<Rhs>, V>::value &&
                                 bin_op_supports_simd<Op, V>()> {};

        template<typename Op, typename A, typename B, typename C, typename V>
        struct can_eval_simd<TernaryExpr<Op, A, B, C>, V>
            : std::bool_constant<can_eval_simd<std::remove_cvref_t<A>, V>::value &&
                                 can_eval_simd<std::remove_cvref_t<B>, V>::value &&
                                 can_eval_simd<std::remove_cvref_t<C>, V>::value &&
                                 ternary_op_supports_simd<Op, V>()> {};
        template<std::size_t EffectiveExtent, bool DstAligned, bool SrcAligned, bool RestrictDst = false, typename T, typename StorageT>
        KEISAN_HOST_DEVICE_INLINE void assign_simd_loop(
            std::conditional_t<RestrictDst, T* KEISAN_RESTRICT, T*> dst,
            std::size_t count,
            const StorageT& storage) noexcept {
            if constexpr (RestrictDst) {
                const std::size_t elem_count = (EffectiveExtent != std::dynamic_extent) ? EffectiveExtent : count;
                detail::assert_expr_no_alias(storage, dst, elem_count * sizeof(T));
            }
            using V = simd::SimdVec<T>;
            constexpr std::size_t W = V::width;
            auto eval_vec = [&](std::size_t idx) -> V {
                if constexpr (SrcAligned) { return storage.template eval_simd_aligned<V>(idx); }
                else { return storage.template eval_simd<V>(idx); }
            };
            auto store_vec = [&](std::size_t idx, const V& v) {
                if constexpr (DstAligned) { v.storea(dst + idx); }
                else { v.storeu(dst + idx); }
            };
            if constexpr (EffectiveExtent != std::dynamic_extent) {
                constexpr std::size_t vec4_end = (EffectiveExtent / (4 * W)) * (4 * W);
                constexpr std::size_t vec_end = (EffectiveExtent / W) * W;
                std::size_t i = 0;
                for (; i < vec4_end; i += 4 * W) {
                    const V v0 = eval_vec(i);
                    const V v1 = eval_vec(i + W);
                    const V v2 = eval_vec(i + 2 * W);
                    const V v3 = eval_vec(i + 3 * W);
                    store_vec(i, v0);
                    store_vec(i + W, v1);
                    store_vec(i + 2 * W, v2);
                    store_vec(i + 3 * W, v3);
                }
                for (; i < vec_end; i += W) {
                    store_vec(i, eval_vec(i));
                }
                for (; i < EffectiveExtent; ++i) {
                    dst[i] = static_cast<T>(storage[i]);
                }
            } else {
                std::size_t i = 0;
                for (; i + 4 * W <= count; i += 4 * W) {
                    const V v0 = eval_vec(i);
                    const V v1 = eval_vec(i + W);
                    const V v2 = eval_vec(i + 2 * W);
                    const V v3 = eval_vec(i + 3 * W);
                    store_vec(i, v0);
                    store_vec(i + W, v1);
                    store_vec(i + 2 * W, v2);
                    store_vec(i + 3 * W, v3);
                }
                for (; i + W <= count; i += W) {
                    store_vec(i, eval_vec(i));
                }
                for (; i < count; ++i) {
                    dst[i] = static_cast<T>(storage[i]);
                }
            }
        }

        template<std::size_t EffectiveExtent, bool RestrictDst, typename T, typename StorageT>
        KEISAN_HOST_DEVICE_INLINE void dispatch_assign_simd(T* dst, std::size_t count, const StorageT& storage) noexcept {
            if constexpr (simd::needs_alignment_dispatch) {
                using V = simd::SimdVec<T>;
                const bool dst_aligned = simd::is_aligned<alignof(V)>(dst);
                const bool src_aligned = storage.template is_aligned<alignof(V)>();
                if (dst_aligned && src_aligned) {
                    assign_simd_loop<EffectiveExtent, true, true, RestrictDst, T>(dst, count, storage);
                } else if (dst_aligned) {
                    assign_simd_loop<EffectiveExtent, true, false, RestrictDst, T>(dst, count, storage);
                } else if (src_aligned) {
                    assign_simd_loop<EffectiveExtent, false, true, RestrictDst, T>(dst, count, storage);
                } else {
                    assign_simd_loop<EffectiveExtent, false, false, RestrictDst, T>(dst, count, storage);
                }
            } else {
                assign_simd_loop<EffectiveExtent, false, false, RestrictDst, T>(dst, count, storage);
            }
        }

        template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src, typename Scratch>
        KEISAN_HOST_DEVICE_INLINE void assign_fixed_extent_impl(T* dst, std::size_t count, const Src& src, Scratch&& scratch) {
            KEISAN_CHECK_SIZE_EQ(count, src.size(), "keisan: destination size mismatch in assign_into");
            if (count == 0) return;
            decltype(auto) storage = detail::as_operand_ref(src);
            using StorageT = std::remove_cvref_t<decltype(storage)>;
            constexpr std::size_t EffectiveExtent =
                (StaticExtent != std::dynamic_extent) ? StaticExtent : detail::static_extent_v<StorageT>;
            const char* dst_begin = reinterpret_cast<const char*>(dst);
            const char* dst_end = dst_begin + count * sizeof(T);
            const OverlapKind overlap = detail::classify_overlap(storage, dst_begin, dst_end, sizeof(T));
            if (overlap == OverlapKind::Partial) {
                const std::size_t loop_count =
                    (EffectiveExtent != std::dynamic_extent) ? EffectiveExtent : count;
                detail::with_overlap_scratch<T, 1024>(
                    loop_count, std::forward<Scratch>(scratch),
                    "keisan: assign_into partial overlap scratch/buffer error",
                    [&](T* buf) {
                        for (std::size_t i = 0; i < loop_count; ++i) {
                            buf[i] = static_cast<T>(storage[i]);
                        }
                    },
                    [&](const T* buf) {
                        for (std::size_t i = 0; i < loop_count; ++i) {
                            dst[i] = buf[i];
                        }
                    }
                );
                return;
            }

            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                if constexpr (detail::can_eval_simd_v<StorageT, V>) {
                    if (overlap == OverlapKind::None) {
                        dispatch_assign_simd<EffectiveExtent, true>(dst, count, storage);
                    } else {
                        dispatch_assign_simd<EffectiveExtent, false>(dst, count, storage);
                    }
                    return;
                }
            }

            if constexpr (EffectiveExtent != std::dynamic_extent) {
                KEISAN_PRAGMA_SIMD
                for (std::size_t i = 0; i < EffectiveExtent; ++i) {
                    dst[i] = static_cast<T>(storage[i]);
                }
            } else {
                KEISAN_PRAGMA_SIMD
                for (std::size_t i = 0; i < count; ++i) {
                    dst[i] = static_cast<T>(storage[i]);
                }
            }
        }
    } // namespace detail

    template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src>
    KEISAN_HOST_DEVICE_INLINE void assign_fixed_extent(T* dst, std::size_t count, const Src& src, std::span<T> scratch) {
        detail::assign_fixed_extent_impl<StaticExtent>(dst, count, src, scratch);
    }

    template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src>
    inline void assign_fixed_extent(T* dst, std::size_t count, const Src& src, WorkspaceArena& arena) {
        detail::assign_fixed_extent_impl<StaticExtent>(dst, count, src, arena);
    }

    template<typename T, VectorOperand Src>
    KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t count, const Src& src, WorkspaceArena& arena) {
        assign_fixed_extent<std::dynamic_extent>(dst, count, src, arena);
    }

    template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src>
    KEISAN_HOST_DEVICE_INLINE void assign_fixed_extent(T* dst, std::size_t count, const Src& src) {
        assign_fixed_extent<StaticExtent>(dst, count, src, std::span<T>{});
    }

    template<typename T, VectorOperand Src>
    KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t count, const Src& src) {
        assign_fixed_extent<std::dynamic_extent>(dst, count, src);
    }

    template<typename T, VectorOperand Src>
    KEISAN_HOST_DEVICE_INLINE void assign_into(T* dst, std::size_t count, const Src& src, std::span<T> scratch) {
        assign_fixed_extent<std::dynamic_extent>(dst, count, src, scratch);
    }

    namespace detail {
        template<typename T, Scalar S, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_scalar_inplace_ptr(T* KEISAN_RESTRICT p, std::size_t n, const S& scalar, CompoundFn fn) noexcept {
            const T s = static_cast<T>(scalar);
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                if constexpr (requires(V& va, const V& vb) { fn(va, vb); }) {
                    constexpr std::size_t W = V::width;
                    const V vs(s);
                    std::size_t i = 0;
                    auto run_scalar_simd = [&](auto aligned_tag) {
                        constexpr bool Aligned = decltype(aligned_tag)::value;
                        auto load_p = [&](std::size_t idx) {
                            if constexpr (Aligned) { return V::loada(p + idx); }
                            else { return V::loadu(p + idx); }
                        };
                        auto store_p = [&](std::size_t idx, const V& v) {
                            if constexpr (Aligned) { v.storea(p + idx); }
                            else { v.storeu(p + idx); }
                        };
                        for (; i + 4 * W <= n; i += 4 * W) {
                            V v0 = load_p(i);
                            V v1 = load_p(i + W);
                            V v2 = load_p(i + 2 * W);
                            V v3 = load_p(i + 3 * W);
                            fn(v0, vs);
                            fn(v1, vs);
                            fn(v2, vs);
                            fn(v3, vs);
                            store_p(i, v0);
                            store_p(i + W, v1);
                            store_p(i + 2 * W, v2);
                            store_p(i + 3 * W, v3);
                        }
                        for (; i + W <= n; i += W) {
                            V va = load_p(i);
                            fn(va, vs);
                            store_p(i, va);
                        }
                    };
                    if constexpr (simd::needs_alignment_dispatch) {
                        if (simd::is_aligned<alignof(V)>(p)) {
                            run_scalar_simd(std::true_type{});
                        } else {
                            run_scalar_simd(std::false_type{});
                        }
                    } else {
                        run_scalar_simd(std::false_type{});
                    }
                    for (; i < n; ++i) { fn(p[i], s); }
                    return;
                }
            }
            KEISAN_PRAGMA_SIMD
            for (std::size_t i = 0; i < n; ++i) { fn(p[i], s); }
        }

        template<bool DstAligned, bool SrcAligned, bool RestrictDst = false, typename T, typename StorageT, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_simd_loop(
            std::conditional_t<RestrictDst, T* KEISAN_RESTRICT, T*> p,
            std::size_t n,
            const StorageT& storage,
            CompoundFn fn) noexcept {
            using V = simd::SimdVec<T>;
            constexpr std::size_t W = V::width;
            // Never read past the source view even when size checks are compiled out.
            if (storage.size() < n) { n = storage.size(); }
            auto load_p = [&](std::size_t idx) -> V {
                if constexpr (DstAligned) { return V::loada(p + idx); }
                else { return V::loadu(p + idx); }
            };
            auto eval_s = [&](std::size_t idx) -> V {
                if constexpr (SrcAligned) { return storage.template eval_simd_aligned<V>(idx); }
                else { return storage.template eval_simd<V>(idx); }
            };
            auto store_p = [&](std::size_t idx, const V& v) {
                if constexpr (DstAligned) { v.storea(p + idx); }
                else { v.storeu(p + idx); }
            };
            std::size_t i = 0;
            for (; i + 4 * W <= n; i += 4 * W) {
                V va0 = load_p(i);
                V va1 = load_p(i + W);
                V va2 = load_p(i + 2 * W);
                V va3 = load_p(i + 3 * W);
                const V vb0 = eval_s(i);
                const V vb1 = eval_s(i + W);
                const V vb2 = eval_s(i + 2 * W);
                const V vb3 = eval_s(i + 3 * W);
                fn(va0, vb0);
                fn(va1, vb1);
                fn(va2, vb2);
                fn(va3, vb3);
                store_p(i, va0);
                store_p(i + W, va1);
                store_p(i + 2 * W, va2);
                store_p(i + 3 * W, va3);
            }
            for (; i + W <= n; i += W) {
                V va = load_p(i);
                const V vb = eval_s(i);
                fn(va, vb);
                store_p(i, va);
            }
            for (; i < n; ++i) { fn(p[i], static_cast<T>(storage[i])); }
        }

        template<bool RestrictDst, typename T, typename StorageT, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void dispatch_apply_vec_inplace_simd(T* p, std::size_t n, const StorageT& storage, CompoundFn fn) noexcept {
            if constexpr (simd::needs_alignment_dispatch) {
                using V = simd::SimdVec<T>;
                const bool dst_aligned = simd::is_aligned<alignof(V)>(p);
                const bool src_aligned = storage.template is_aligned<alignof(V)>();
                if (dst_aligned && src_aligned) {
                    apply_vec_inplace_simd_loop<true, true, RestrictDst, T>(p, n, storage, fn);
                } else if (dst_aligned) {
                    apply_vec_inplace_simd_loop<true, false, RestrictDst, T>(p, n, storage, fn);
                } else if (src_aligned) {
                    apply_vec_inplace_simd_loop<false, true, RestrictDst, T>(p, n, storage, fn);
                } else {
                    apply_vec_inplace_simd_loop<false, false, RestrictDst, T>(p, n, storage, fn);
                }
            } else {
                apply_vec_inplace_simd_loop<false, false, RestrictDst, T>(p, n, storage, fn);
            }
        }

        template<typename T, VectorOperand Src, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_ptr(T* p, std::size_t n, const Src& src, CompoundFn fn, std::span<T> scratch) {
            if (n == 0) return;
            decltype(auto) storage = as_operand_ref(src);
            using StorageT = std::remove_cvref_t<decltype(storage)>;
            const char* dst_begin = reinterpret_cast<const char*>(p);
            const char* dst_end = dst_begin + n * sizeof(T);
            const OverlapKind overlap = classify_overlap(storage, dst_begin, dst_end, sizeof(T));
            if (overlap == OverlapKind::Partial) {
                constexpr std::size_t EffectiveExtent = static_extent_v<StorageT>;
                const std::size_t loop_n =
                    (EffectiveExtent != std::dynamic_extent) ? EffectiveExtent : n;
                with_overlap_scratch<T, 1024>(
                    loop_n, scratch,
                    "keisan: apply_vec_inplace_ptr partial overlap scratch/buffer error",
                    [&](T* buf) {
                        for (std::size_t i = 0; i < loop_n; ++i) {
                            buf[i] = static_cast<T>(storage[i]);
                        }
                    },
                    [&](const T* buf) {
                        for (std::size_t i = 0; i < loop_n; ++i) {
                            fn(p[i], buf[i]);
                        }
                    }
                );
                return;
            }
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                if constexpr (can_eval_simd_v<StorageT, V> &&
                              requires(V& va, const V& vb) { fn(va, vb); }) {
                    if (overlap == OverlapKind::None) {
                        dispatch_apply_vec_inplace_simd<true>(p, n, storage, fn);
                    } else {
                        dispatch_apply_vec_inplace_simd<false>(p, n, storage, fn);
                    }
                    return;
                }
            }
            KEISAN_PRAGMA_SIMD
            for (std::size_t i = 0; i < n; ++i) { fn(p[i], static_cast<T>(storage[i])); }
        }

        template<typename T, VectorOperand Src, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_ptr(T* p, std::size_t n, const Src& src, CompoundFn fn) {
            apply_vec_inplace_ptr(p, n, src, fn, std::span<T>{});
        }

        template<typename T, typename Alloc, Scalar S, typename CompoundFn>
        KEISAN_FORCE_INLINE void apply_scalar_inplace(std::vector<T, Alloc>& dst, const S& scalar, CompoundFn fn) noexcept {
            apply_scalar_inplace_ptr(dst.data(), dst.size(), scalar, fn);
        }

        template<typename T, typename Alloc, VectorOperand Src, typename CompoundFn>
        KEISAN_FORCE_INLINE void apply_vec_inplace(std::vector<T, Alloc>& dst, const Src& src, CompoundFn fn) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: vector size mismatch in compound assignment");
            apply_vec_inplace_ptr(dst.data(), dst.size(), src, fn);
        }

        template<typename T, std::size_t Extent, Scalar S, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_scalar_inplace(std::span<T, Extent> dst, const S& scalar, CompoundFn fn) noexcept {
            apply_scalar_inplace_ptr(dst.data(), dst.size(), scalar, fn);
        }

        template<typename T, std::size_t Extent, VectorOperand Src, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace(std::span<T, Extent> dst, const Src& src, CompoundFn fn) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: span size mismatch in compound assignment");
            apply_vec_inplace_ptr(dst.data(), dst.size(), src, fn);
        }

        template<typename T, std::size_t N, Scalar S, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_scalar_inplace(std::array<T, N>& dst, const S& scalar, CompoundFn fn) noexcept {
            apply_scalar_inplace_ptr(dst.data(), N, scalar, fn);
        }

        template<typename T, std::size_t N, VectorOperand Src, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace(std::array<T, N>& dst, const Src& src, CompoundFn fn) {
            KEISAN_CHECK_SIZE_EQ(N, src.size(), "keisan: array size mismatch in compound assignment");
            apply_vec_inplace_ptr(dst.data(), N, src, fn);
        }

        template<typename T, Scalar S, typename CompoundFn>
            requires (!std::is_const_v<T>)
        KEISAN_HOST_DEVICE_INLINE void apply_scalar_inplace(StridedSpan<T> dst, const S& scalar, CompoundFn fn) noexcept {
            const T s = static_cast<T>(scalar);
            const std::size_t n = dst.size();
            for (std::size_t i = 0; i < n; ++i) {
                fn(dst[i], s);
            }
        }

        template<typename T, VectorOperand Src, typename CompoundFn>
            requires (!std::is_const_v<T>)
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace(StridedSpan<T> dst, const Src& src, CompoundFn fn) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: StridedSpan size mismatch in compound assignment");
            const std::size_t n = dst.size();
            if (n == 0) return;
            decltype(auto) storage = as_operand_ref(src);
            const char* dst_begin = reinterpret_cast<const char*>(dst.data());
            const std::size_t span_elems = (dst.stride() == 0) ? 1 : ((n - 1) * dst.stride() + 1);
            const char* dst_end = dst_begin + span_elems * sizeof(T);
            if (has_partial_overlap(storage, dst_begin, dst_end, sizeof(T), dst.stride())) {
                with_overlap_scratch<T, 1024>(
                    n, std::span<T>{},
                    "keisan: StridedSpan compound assignment overlap exceeds stack buffer",
                    [&](T* buf) {
                        for (std::size_t i = 0; i < n; ++i) { buf[i] = static_cast<T>(storage[i]); }
                    },
                    [&](const T* buf) {
                        for (std::size_t i = 0; i < n; ++i) { fn(dst[i], buf[i]); }
                    }
                );
                return;
            }
            for (std::size_t i = 0; i < n; ++i) {
                fn(dst[i], static_cast<T>(storage[i]));
            }
        }

        template<typename T, typename Alloc, VectorOperand Src>
        KEISAN_FORCE_INLINE void assign_zero_malloc(std::vector<T, Alloc>& dst, const Src& src) {
            const std::size_t n = src.size();
            if (dst.capacity() < n) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error,
                                      "keisan: destination capacity < source size (zero-malloc invariant violated)");
                return;
            }
            if (n < dst.size()) {
                assign_into(dst.data(), n, src);
                dst.resize(n);
            } else {
                dst.resize(n);
                assign_into(dst.data(), n, src);
            }
        }

        template<typename T, typename Alloc, VectorOperand Src>
        inline void assign_zero_malloc(std::vector<T, Alloc>& dst, const Src& src, WorkspaceArena& arena) {
            const std::size_t n = src.size();
            if (dst.capacity() < n) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error,
                                      "keisan: destination capacity < source size (zero-malloc invariant violated)");
                return;
            }
            if (n < dst.size()) {
                assign_into(dst.data(), n, src, arena);
                dst.resize(n);
            } else {
                dst.resize(n);
                assign_into(dst.data(), n, src, arena);
            }
        }

        template<typename T, std::size_t Extent, VectorOperand Src>
        KEISAN_HOST_DEVICE_INLINE void assign_zero_malloc(std::span<T, Extent> dst, const Src& src) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: span size mismatch in assignment");
            assign_fixed_extent<Extent>(dst.data(), dst.size(), src);
        }

        template<typename T, std::size_t Extent, VectorOperand Src>
        inline void assign_zero_malloc(std::span<T, Extent> dst, const Src& src, WorkspaceArena& arena) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: span size mismatch in assignment");
            assign_fixed_extent<Extent>(dst.data(), dst.size(), src, arena);
        }

        template<typename T, std::size_t N, VectorOperand Src>
        KEISAN_HOST_DEVICE_INLINE void assign_zero_malloc(std::array<T, N>& dst, const Src& src) {
            KEISAN_CHECK_SIZE_EQ(N, src.size(), "keisan: array size mismatch in assignment");
            assign_fixed_extent<N>(dst.data(), N, src);
        }

        template<typename T, std::size_t N, VectorOperand Src>
        inline void assign_zero_malloc(std::array<T, N>& dst, const Src& src, WorkspaceArena& arena) {
            KEISAN_CHECK_SIZE_EQ(N, src.size(), "keisan: array size mismatch in assignment");
            assign_fixed_extent<N>(dst.data(), N, src, arena);
        }

        template<bool RestrictDst, typename T, typename StorageT>
        KEISAN_HOST_DEVICE_INLINE void assign_strided_direct_impl(
            std::conditional_t<RestrictDst, T* KEISAN_RESTRICT, T*> base,
            std::size_t n, std::size_t stride, const StorageT& storage) {
            if constexpr (RestrictDst) {
                const std::size_t span_elems = (n == 0) ? 0 : ((stride == 0) ? 1 : ((n - 1) * stride + 1));
                detail::assert_expr_no_alias(storage, base, span_elems * sizeof(T));
            }
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                if constexpr (can_eval_simd_v<StorageT, V>) {
                    constexpr std::size_t W = V::width;
                    alignas(alignof(V)) T buf[W];
                    std::size_t i = 0;
                    for (; i + W <= n; i += W) {
                        storage.template eval_simd<V>(i).storea(buf);
                        for (std::size_t k = 0; k < W; ++k) {
                            base[(i + k) * stride] = buf[k];
                        }
                    }
                    for (; i < n; ++i) {
                        base[i * stride] = static_cast<T>(storage[i]);
                    }
                    return;
                }
            }
            std::size_t i = 0;
            for (; i + 4 <= n; i += 4) {
                base[i * stride] = static_cast<T>(storage[i + 0]);
                base[(i + 1) * stride] = static_cast<T>(storage[i + 1]);
                base[(i + 2) * stride] = static_cast<T>(storage[i + 2]);
                base[(i + 3) * stride] = static_cast<T>(storage[i + 3]);
            }
            for (; i < n; ++i) {
                base[i * stride] = static_cast<T>(storage[i]);
            }
        }

        template<typename T, VectorOperand Src, typename Scratch>
            requires (!std::is_const_v<T>)
        KEISAN_HOST_DEVICE_INLINE void assign_strided_impl(StridedSpan<T> dst, const Src& src, Scratch&& scratch) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: StridedSpan size mismatch in assignment");
            const std::size_t n = dst.size();
            if (n == 0) return;
            if (dst.stride() == 1) {
                assign_fixed_extent<std::dynamic_extent>(dst.data(), n, src, std::forward<Scratch>(scratch));
                return;
            }
            decltype(auto) storage = as_operand_ref(src);
            const char* dst_begin = reinterpret_cast<const char*>(dst.data());
            const std::size_t span_elems = (dst.stride() == 0) ? 1 : ((n - 1) * dst.stride() + 1);
            const char* dst_end = dst_begin + span_elems * sizeof(T);
            const OverlapKind overlap = classify_overlap(storage, dst_begin, dst_end, sizeof(T), dst.stride());
            if (overlap == OverlapKind::Partial) {
                with_overlap_scratch<T, 1024>(
                    n, std::forward<Scratch>(scratch),
                    "keisan: StridedSpan assignment overlap exceeds stack buffer",
                    [&](T* buf) {
                        for (std::size_t i = 0; i < n; ++i) { buf[i] = static_cast<T>(storage[i]); }
                    },
                    [&](const T* buf) {
                        T* KEISAN_RESTRICT p = dst.data();
                        const std::size_t s = dst.stride();
                        for (std::size_t i = 0; i < n; ++i) { p[i * s] = buf[i]; }
                    }
                );
                return;
            }
            if (overlap == OverlapKind::None) {
                assign_strided_direct_impl<true, T>(dst.data(), n, dst.stride(), storage);
            } else {
                assign_strided_direct_impl<false, T>(dst.data(), n, dst.stride(), storage);
            }
        }

        template<typename T, VectorOperand Src>
            requires (!std::is_const_v<T>)
        KEISAN_HOST_DEVICE_INLINE void assign_zero_malloc(StridedSpan<T> dst, const Src& src) {
            assign_strided_impl(dst, src, std::span<T>{});
        }

        template<typename T, VectorOperand Src>
            requires (!std::is_const_v<T>)
        inline void assign_zero_malloc(StridedSpan<T> dst, const Src& src, WorkspaceArena& arena) {
            assign_strided_impl(dst, src, arena);
        }
    } // namespace detail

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
            detail::apply_vec_inplace(lhs, rhs, [](auto& a, const auto& b) noexcept { a /= b; });
            return lhs;
        }

        template<VectorContainerTarget Lhs, Scalar S>
        inline Lhs& operator/=(Lhs& lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar, [](auto& a, const auto& s) noexcept { a /= s; });
            return lhs;
        }

        template<VectorViewTarget Lhs, VectorOperand Rhs>
        KEISAN_HOST_DEVICE_INLINE Lhs operator/=(Lhs lhs, const Rhs& rhs) {
            detail::apply_vec_inplace(lhs, rhs, [](auto& a, const auto& b) noexcept { a /= b; });
            return lhs;
        }

        template<VectorViewTarget Lhs, Scalar S>
        KEISAN_HOST_DEVICE_INLINE Lhs operator/=(Lhs lhs, const S& scalar) noexcept {
            detail::apply_scalar_inplace(lhs, scalar, [](auto& a, const auto& s) noexcept { a /= s; });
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

    // ============================================================================
    // Element-wise Math, FMA, Limiters & Scientific Functions
    // ============================================================================

    template<VectorOperand Arg>
    [[nodiscard]] constexpr auto abs(Arg&& arg) {
        return detail::make_unary_expr(detail::OpAbs{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto abs(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] constexpr auto conj(Arg&& arg) {
        return detail::make_unary_expr(detail::OpConj{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto conj(Arg&&) = delete;

    template<typename MulLhs, typename MulRhs, typename Addend>
        requires (VectorOperand<MulLhs> || Scalar<MulLhs>) &&
                 (VectorOperand<MulRhs> || Scalar<MulRhs>) &&
                 (VectorOperand<Addend> || Scalar<Addend>) &&
                 (VectorOperand<MulLhs> || VectorOperand<MulRhs> || VectorOperand<Addend>) &&
                 (!detail::is_rvalue_std_array_v<MulLhs&&> &&
                  !detail::is_rvalue_std_array_v<MulRhs&&> &&
                  !detail::is_rvalue_std_array_v<Addend&&>)
    [[nodiscard]] constexpr auto fma(MulLhs&& factor_a, MulRhs&& factor_b, Addend&& addend) {
        return detail::make_ternary_expr(
            detail::OpFma{},
            std::forward<MulLhs>(factor_a),
            std::forward<MulRhs>(factor_b),
            std::forward<Addend>(addend));
    }

    template<typename MulLhs, typename MulRhs, typename Addend>
        requires (detail::is_rvalue_std_array_v<MulLhs&&> ||
                  detail::is_rvalue_std_array_v<MulRhs&&> ||
                  detail::is_rvalue_std_array_v<Addend&&>)
    auto fma(MulLhs&&, MulRhs&&, Addend&&) = delete;

    template<typename ValExpr, typename MinT, typename MaxT>
        requires VectorOperand<ValExpr> &&
                 (VectorOperand<MinT> || Scalar<MinT>) &&
                 (VectorOperand<MaxT> || Scalar<MaxT>) &&
                 (!detail::is_rvalue_std_array_v<ValExpr&&> &&
                  !detail::is_rvalue_std_array_v<MinT&&> &&
                  !detail::is_rvalue_std_array_v<MaxT&&>)
    [[nodiscard]] constexpr auto clamp(ValExpr&& value, MinT&& min_bound, MaxT&& max_bound) {
        return detail::make_ternary_expr(
            detail::OpClamp{},
            std::forward<ValExpr>(value),
            std::forward<MinT>(min_bound),
            std::forward<MaxT>(max_bound));
    }

    template<typename ValExpr, typename MinT, typename MaxT>
        requires (detail::is_rvalue_std_array_v<ValExpr&&> ||
                  detail::is_rvalue_std_array_v<MinT&&> ||
                  detail::is_rvalue_std_array_v<MaxT&&>)
    auto clamp(ValExpr&&, MinT&&, MaxT&&) = delete;

    template<typename Lhs, typename Rhs>
        requires ((VectorOperand<Lhs> && VectorOperand<Rhs>) ||
                  (VectorOperand<Lhs> && Scalar<Rhs>) ||
                  (Scalar<Lhs> && VectorOperand<Rhs>)) &&
                 (!detail::is_rvalue_std_array_v<Lhs&&> && !detail::is_rvalue_std_array_v<Rhs&&>)
    [[nodiscard]] constexpr auto min(Lhs&& lhs, Rhs&& rhs) {
        return detail::make_bin_expr(detail::OpMin{}, std::forward<Lhs>(lhs), std::forward<Rhs>(rhs));
    }
    template<typename Lhs, typename Rhs>
        requires (detail::is_rvalue_std_array_v<Lhs&&> || detail::is_rvalue_std_array_v<Rhs&&>)
    auto min(Lhs&&, Rhs&&) = delete;

    template<typename Lhs, typename Rhs>
        requires ((VectorOperand<Lhs> && VectorOperand<Rhs>) ||
                  (VectorOperand<Lhs> && Scalar<Rhs>) ||
                  (Scalar<Lhs> && VectorOperand<Rhs>)) &&
                 (!detail::is_rvalue_std_array_v<Lhs&&> && !detail::is_rvalue_std_array_v<Rhs&&>)
    [[nodiscard]] constexpr auto max(Lhs&& lhs, Rhs&& rhs) {
        return detail::make_bin_expr(detail::OpMax{}, std::forward<Lhs>(lhs), std::forward<Rhs>(rhs));
    }
    template<typename Lhs, typename Rhs>
        requires (detail::is_rvalue_std_array_v<Lhs&&> || detail::is_rvalue_std_array_v<Rhs&&>)
    auto max(Lhs&&, Rhs&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto sqrt(Arg&& arg) {
        return detail::make_unary_expr(detail::OpSqrt{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto sqrt(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto exp(Arg&& arg) {
        return detail::make_unary_expr(detail::OpExp{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto exp(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto log(Arg&& arg) {
        return detail::make_unary_expr(detail::OpLog{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto log(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto sin(Arg&& arg) {
        return detail::make_unary_expr(detail::OpSin{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto sin(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto cos(Arg&& arg) {
        return detail::make_unary_expr(detail::OpCos{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto cos(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto tan(Arg&& arg) {
        return detail::make_unary_expr(detail::OpTan{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto tan(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto tanh(Arg&& arg) {
        return detail::make_unary_expr(detail::OpTanh{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto tanh(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto expm1(Arg&& arg) {
        return detail::make_unary_expr(detail::OpExpm1{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto expm1(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto log1p(Arg&& arg) {
        return detail::make_unary_expr(detail::OpLog1p{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto log1p(Arg&&) = delete;

    template<typename Y, typename X>
        requires ((VectorOperand<Y> && VectorOperand<X>) ||
                  (VectorOperand<Y> && Scalar<X>) ||
                  (Scalar<Y> && VectorOperand<X>)) &&
                 (!detail::is_rvalue_std_array_v<Y&&> && !detail::is_rvalue_std_array_v<X&&>)
    [[nodiscard]] inline auto atan2(Y&& y, X&& x) {
        return detail::make_bin_expr(detail::OpAtan2{}, std::forward<Y>(y), std::forward<X>(x));
    }
    template<typename Y, typename X>
        requires (detail::is_rvalue_std_array_v<Y&&> || detail::is_rvalue_std_array_v<X&&>)
    auto atan2(Y&&, X&&) = delete;

    template<typename Mag, typename Sgn>
        requires ((VectorOperand<Mag> && VectorOperand<Sgn>) ||
                  (VectorOperand<Mag> && Scalar<Sgn>) ||
                  (Scalar<Mag> && VectorOperand<Sgn>)) &&
                 (!detail::is_rvalue_std_array_v<Mag&&> && !detail::is_rvalue_std_array_v<Sgn&&>)
    [[nodiscard]] inline auto copysign(Mag&& mag, Sgn&& sgn) {
        return detail::make_bin_expr(detail::OpCopysign{}, std::forward<Mag>(mag), std::forward<Sgn>(sgn));
    }
    template<typename Mag, typename Sgn>
        requires (detail::is_rvalue_std_array_v<Mag&&> || detail::is_rvalue_std_array_v<Sgn&&>)
    auto copysign(Mag&&, Sgn&&) = delete;

    template<typename Base, typename Exp>
        requires ((VectorOperand<Base> && VectorOperand<Exp>) ||
                  (VectorOperand<Base> && Scalar<Exp>) ||
                  (Scalar<Base> && VectorOperand<Exp>)) &&
                 (!detail::is_rvalue_std_array_v<Base&&> && !detail::is_rvalue_std_array_v<Exp&&>)
    [[nodiscard]] inline auto pow(Base&& base, Exp&& exp) {
        return detail::make_bin_expr(detail::OpPow{}, std::forward<Base>(base), std::forward<Exp>(exp));
    }
    template<typename Base, typename Exp>
        requires (detail::is_rvalue_std_array_v<Base&&> || detail::is_rvalue_std_array_v<Exp&&>)
    auto pow(Base&&, Exp&&) = delete;

} // namespace keisan
