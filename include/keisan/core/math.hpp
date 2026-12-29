#pragma once

// keisan/core/math.hpp - Element-wise math, FMA, limiters & scientific functions

#include "operators.hpp"

namespace keisan {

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
    [[nodiscard]] inline auto exp2(Arg&& arg) {
        return detail::make_unary_expr(detail::OpExp2{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto exp2(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto log(Arg&& arg) {
        return detail::make_unary_expr(detail::OpLog{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto log(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto log2(Arg&& arg) {
        return detail::make_unary_expr(detail::OpLog2{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto log2(Arg&&) = delete;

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

    // Fused single-pass sin/cos. Disjoint and exact in-place contiguous calls allocate nothing;
    // StridedSpan targets, partial overlap, or overlapping outputs use with_overlap_scratch<T, 1024>
    // (heap fallback for n > 1024, or bad_alloc/abort under KEISAN_STRICT_ZERO_MALLOC), matching assign().
    template<VectorOperand Arg, typename SinDst, typename CosDst>
        requires (!detail::is_rvalue_std_array_v<Arg&&>) &&
                 ((VectorContainerTarget<SinDst> && std::is_lvalue_reference_v<SinDst&&>) || VectorViewTarget<SinDst>) &&
                 ((VectorContainerTarget<CosDst> && std::is_lvalue_reference_v<CosDst&&>) || VectorViewTarget<CosDst>)
    inline void sincos(Arg&& arg, SinDst&& sin_out, CosDst&& cos_out) {
        const std::size_t n = arg.size();
        KEISAN_CHECK_SIZE_EQ(n, sin_out.size(), "keisan: sin_out size mismatch in sincos");
        KEISAN_CHECK_SIZE_EQ(n, cos_out.size(), "keisan: cos_out size mismatch in sincos");
        if (n == 0) return;

        // Short-circuit statically empty std::array<T, 0> so GCC does not emit -Werror=type-limits
        // on the unreachable scalar loop body.
        constexpr bool kStaticZero = [] {
            using RawArg = std::remove_cvref_t<Arg>;
            if constexpr (requires { std::tuple_size<RawArg>::value; }) {
                return std::tuple_size<RawArg>::value == 0;
            }
            return false;
        }();
        if constexpr (kStaticZero) {
            return;
        } else {

        decltype(auto) storage = detail::as_operand_ref(arg);
        using StorageT = std::remove_cvref_t<decltype(storage)>;
        using SinDstT = std::remove_cvref_t<SinDst>;
        using CosDstT = std::remove_cvref_t<CosDst>;
        using SinT = typename SinDstT::value_type;
        using CosT = typename CosDstT::value_type;
        using ArgT = std::remove_cvref_t<typename StorageT::value_type>;

        if constexpr (detail::is_strided_span_v<SinDstT> || detail::is_strided_span_v<CosDstT>) {
            detail::with_overlap_scratch<SinT, 1024>(
                n, std::span<SinT>{}, "keisan: sincos overlap scratch/buffer error",
                [&](SinT* s_buf) {
                    detail::with_overlap_scratch<CosT, 1024>(
                        n, std::span<CosT>{}, "keisan: sincos overlap scratch/buffer error",
                        [&](CosT* c_buf) {
                            for (std::size_t i = 0; i < n; ++i) {
                                const auto sc = detail::OpSincos{}(storage[i]);
                                s_buf[i] = static_cast<SinT>(sc.first);
                                c_buf[i] = static_cast<CosT>(sc.second);
                            }
                            for (std::size_t i = 0; i < n; ++i) {
                                sin_out[i] = s_buf[i];
                                cos_out[i] = c_buf[i];
                            }
                        },
                        [](CosT*) {}
                    );
                },
                [](SinT*) {}
            );
            return;
        } else {
            SinT* sp = sin_out.data();
            CosT* cp = cos_out.data();
            const char* s_beg = reinterpret_cast<const char*>(sp);
            const char* s_end = s_beg + n * sizeof(SinT);
            const char* c_beg = reinterpret_cast<const char*>(cp);
            const char* c_end = c_beg + n * sizeof(CosT);
            const detail::OverlapKind s_ov = detail::classify_overlap(storage, s_beg, s_end, sizeof(SinT));
            const detail::OverlapKind c_ov = detail::classify_overlap(storage, c_beg, c_end, sizeof(CosT));
            const bool out_overlap = detail::memory_ranges_overlap(sp, n * sizeof(SinT), cp, n * sizeof(CosT));

            if (s_ov == detail::OverlapKind::Partial || c_ov == detail::OverlapKind::Partial || out_overlap) {
                detail::with_overlap_scratch<SinT, 1024>(
                    n, std::span<SinT>{}, "keisan: sincos overlap scratch/buffer error",
                    [&](SinT* s_buf) {
                        detail::with_overlap_scratch<CosT, 1024>(
                            n, std::span<CosT>{}, "keisan: sincos overlap scratch/buffer error",
                            [&](CosT* c_buf) {
                                for (std::size_t i = 0; i < n; ++i) {
                                    const auto sc = detail::OpSincos{}(storage[i]);
                                    s_buf[i] = static_cast<SinT>(sc.first);
                                    c_buf[i] = static_cast<CosT>(sc.second);
                                }
                                for (std::size_t i = 0; i < n; ++i) {
                                    sp[i] = s_buf[i];
                                }
                                for (std::size_t i = 0; i < n; ++i) {
                                    cp[i] = c_buf[i];
                                }
                            },
                            [](CosT*) {}
                        );
                    },
                    [](SinT*) {}
                );
                return;
            }

            if constexpr (std::is_same_v<SinT, CosT> &&
                          std::is_same_v<SinT, ArgT> &&
                          simd::is_supported_v<SinT> &&
                          (std::is_same_v<SinT, float> || std::is_same_v<SinT, double>)) {
                using V = simd::SimdVec<SinT>;
                if constexpr (detail::can_eval_simd_v<StorageT, V>) {
                    constexpr std::size_t W = V::width;
                    std::size_t i = 0;
                    for (; i + W <= n; i += W) {
                        const V x = storage.template eval_simd<V>(i);
                        const auto sc = detail::OpSincos{}(x);
                        sc.sin.storeu(sp + i);
                        sc.cos.storeu(cp + i);
                    }
                    for (; i < n; ++i) {
                        const auto sc = detail::OpSincos{}(storage[i]);
                        sp[i] = sc.first;
                        cp[i] = sc.second;
                    }
                    return;
                }
            }
            for (std::size_t i = 0; i < n; ++i) {
                const auto sc = detail::OpSincos{}(storage[i]);
                sin_out[i] = static_cast<SinT>(sc.first);
                cos_out[i] = static_cast<CosT>(sc.second);
            }
        }
        }
    }

    template<typename Arg, typename SinDst, typename CosDst>
        requires detail::is_rvalue_std_array_v<Arg&&>
    void sincos(Arg&&, SinDst&&, CosDst&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto tan(Arg&& arg) {
        return detail::make_unary_expr(detail::OpTan{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto tan(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto asin(Arg&& arg) {
        return detail::make_unary_expr(detail::OpAsin{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto asin(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto acos(Arg&& arg) {
        return detail::make_unary_expr(detail::OpAcos{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto acos(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto atan(Arg&& arg) {
        return detail::make_unary_expr(detail::OpAtan{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto atan(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto sinh(Arg&& arg) {
        return detail::make_unary_expr(detail::OpSinh{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto sinh(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto cosh(Arg&& arg) {
        return detail::make_unary_expr(detail::OpCosh{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto cosh(Arg&&) = delete;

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

    template<VectorOperand Arg>
    [[nodiscard]] inline auto erf(Arg&& arg) {
        return detail::make_unary_expr(detail::OpErf{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto erf(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto erfc(Arg&& arg) {
        return detail::make_unary_expr(detail::OpErfc{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto erfc(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto lgamma(Arg&& arg) {
        return detail::make_unary_expr(detail::OpLgamma{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto lgamma(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto tgamma(Arg&& arg) {
        return detail::make_unary_expr(detail::OpTgamma{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto tgamma(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto real(Arg&& arg) {
        return detail::make_unary_expr(detail::OpReal{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto real(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto imag(Arg&& arg) {
        return detail::make_unary_expr(detail::OpImag{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto imag(Arg&&) = delete;

    template<VectorOperand Arg>
    [[nodiscard]] inline auto arg(Arg&& arg) {
        return detail::make_unary_expr(detail::OpArg{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto arg(Arg&&) = delete;

    // Element-wise squared magnitude (std::norm semantics). Named mag2 to avoid
    // colliding with the existing L2 vector norm reduction keisan::norm(expr).
    template<VectorOperand Arg>
    [[nodiscard]] inline auto mag2(Arg&& arg) {
        return detail::make_unary_expr(detail::OpNorm{}, std::forward<Arg>(arg));
    }
    template<typename Arg> requires detail::is_rvalue_std_array_v<Arg&&>
    auto mag2(Arg&&) = delete;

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
