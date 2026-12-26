#pragma once

// keisan/reduce/public_api.hpp - ReductionPolicy, sum, dot, dot_conj, norms, min/max

#include "kernels.hpp"

namespace keisan {

    enum class ReductionPolicy {
        FAST,
        REPRODUCIBLE,
        COMPENSATED
    };

    namespace detail {
        constexpr ReduceExecMode exec_mode_for(ReductionPolicy policy, bool parallel) noexcept {
            if (parallel) {
                if (policy == ReductionPolicy::REPRODUCIBLE) return ReduceExecMode::PARALLEL_REPRODUCIBLE;
                if (policy == ReductionPolicy::COMPENSATED) return ReduceExecMode::PARALLEL_COMPENSATED;
                return ReduceExecMode::PARALLEL;
            }
            if (policy == ReductionPolicy::REPRODUCIBLE) return ReduceExecMode::REPRODUCIBLE;
            if (policy == ReductionPolicy::COMPENSATED) return ReduceExecMode::COMPENSATED;
            return ReduceExecMode::FAST;
        }

        template<typename AccT, typename DefaultT>
        using select_acc_t = std::conditional_t<std::is_void_v<AccT>, DefaultT, AccT>;
    } // namespace detail

    // sum_reproducible: Blocked tree reduction guaranteeing bit-identical results across thread counts and bounded FP32 error
    template<VectorOperand OperandT>
    [[nodiscard]] constexpr auto sum_reproducible(const OperandT& expr) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using value_type = std::remove_const_t<typename OpT::value_type>;
        return detail::reduce_engine<value_type, detail::ReduceAdd<value_type>>(
            op.size(),
            detail::SumTransform<OpT, value_type>{op},
            detail::ReduceExecMode::REPRODUCIBLE);
    }

    // sum_deterministic: bit-identical strictly sequential reduction for regression tests
    template<VectorOperand OperandT>
    [[nodiscard]] constexpr auto sum_deterministic(const OperandT& expr) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using value_type = std::remove_const_t<typename std::remove_cvref_t<decltype(op)>::value_type>;
        const std::size_t n = op.size();
        value_type total{0};
        for (std::size_t i = 0; i < n; ++i) {
            total = total + static_cast<value_type>(op[i]);
        }
        return total;
    }

    // dot_reproducible: Blocked tree inner product guaranteeing bit-identical results across thread counts and bounded FP32 error
    template<VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] constexpr auto dot_reproducible(const Lhs& lhs, const Rhs& rhs) {
        KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot_reproducible");
        decltype(auto) lhs_op = detail::as_operand_ref(lhs);
        decltype(auto) rhs_op = detail::as_operand_ref(rhs);
        using LhsOpT = std::remove_cvref_t<decltype(lhs_op)>;
        using RhsOpT = std::remove_cvref_t<decltype(rhs_op)>;
        using ResType = std::common_type_t<
            std::remove_const_t<typename LhsOpT::value_type>,
            std::remove_const_t<typename RhsOpT::value_type>
        >;
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            lhs.size(),
            detail::DotTransform<LhsOpT, RhsOpT, ResType, false>{lhs_op, rhs_op},
            detail::ReduceExecMode::REPRODUCIBLE);
    }

    // dot_deterministic: bit-identical strictly sequential inner product for regression tests
    template<VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] constexpr auto dot_deterministic(const Lhs& lhs, const Rhs& rhs) {
        KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot_deterministic");
        decltype(auto) lhs_op = detail::as_operand_ref(lhs);
        decltype(auto) rhs_op = detail::as_operand_ref(rhs);
        using ResType = std::common_type_t<
            typename std::remove_cvref_t<decltype(lhs_op)>::value_type,
            typename std::remove_cvref_t<decltype(rhs_op)>::value_type
        >;
        const std::size_t n = lhs.size();
        ResType total{0};
        for (std::size_t i = 0; i < n; ++i) {
            total = total + static_cast<ResType>(lhs_op[i]) * static_cast<ResType>(rhs_op[i]);
        }
        return total;
    }

    // sum: reduction with portable SIMD, dual-accumulator dependency breaking, and optional AccT
    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] constexpr auto sum(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using DefaultT = std::remove_const_t<typename OpT::value_type>;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        if constexpr (detail::is_strided_span_v<OpT>) {
            if (!std::is_constant_evaluated()) {
                if (op.stride() == 1) {
                    return sum<AccT>(std::span<const DefaultT>(op.data(), op.size()), policy);
                }
#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
                if (policy == ReductionPolicy::FAST && std::is_same_v<ResType, DefaultT> &&
                    (std::is_same_v<DefaultT, float> || std::is_same_v<DefaultT, double>)) {
                    const std::size_t n = op.size();
                    const std::size_t s = op.stride();
                    const DefaultT* KEISAN_RESTRICT p = op.data();
                    if (s == 2 || s == 3 || s == 4) {
                        auto run_strided = [&]<std::size_t Stride>() {
                            using V = simd::SimdVec<DefaultT>;
                            constexpr std::size_t W = V::width;
                            auto load_k = [](const DefaultT* ptr) noexcept {
                                if constexpr (std::is_same_v<DefaultT, float>) {
                                    if constexpr (Stride == 2) return V(vld2q_f32(ptr).val[0]);
                                    else if constexpr (Stride == 3) return V(vld3q_f32(ptr).val[0]);
                                    else return V(vld4q_f32(ptr).val[0]);
                                } else {
                                    if constexpr (Stride == 2) return V(vld2q_f64(ptr).val[0]);
                                    else if constexpr (Stride == 3) return V(vld3q_f64(ptr).val[0]);
                                    else return V(vld4q_f64(ptr).val[0]);
                                }
                            };
                            V acc0(DefaultT{0}), acc1(DefaultT{0});
                            std::size_t i = 0;
                            for (; i + 2 * W < n; i += 2 * W) {
                                acc0 += load_k(p + i * Stride);
                                acc1 += load_k(p + (i + W) * Stride);
                            }
                            DefaultT total = simd::reduce_add(acc0 + acc1);
                            for (; i < n; ++i) {
                                total += p[i * Stride];
                            }
                            return total;
                        };
                        if (s == 2) return run_strided.template operator()<2>();
                        if (s == 3) return run_strided.template operator()<3>();
                        return run_strided.template operator()<4>();
                    }
                }
#endif
            }
        }
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            op.size(),
            detail::SumTransform<OpT, ResType>{op},
            detail::exec_mode_for(policy, false));
    }

    // sum_compensated: Neumaier-compensated summation with optional explicit accumulator type
    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] constexpr auto sum_compensated(const OperandT& expr) {
        return sum<AccT>(expr, ReductionPolicy::COMPENSATED);
    }

    // dot: dot product with portable SIMD, dual-accumulator dependency breaking, and optional AccT
    template<typename AccT = void, VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] constexpr auto dot(const Lhs& lhs, const Rhs& rhs, ReductionPolicy policy = ReductionPolicy::FAST) {
        KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot product");
        decltype(auto) lhs_op = detail::as_operand_ref(lhs);
        decltype(auto) rhs_op = detail::as_operand_ref(rhs);
        using LhsOpT = std::remove_cvref_t<decltype(lhs_op)>;
        using RhsOpT = std::remove_cvref_t<decltype(rhs_op)>;
        using DefaultT = std::common_type_t<
            std::remove_const_t<typename LhsOpT::value_type>,
            std::remove_const_t<typename RhsOpT::value_type>
        >;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        if constexpr (detail::is_strided_span_v<LhsOpT>) {
            if (!std::is_constant_evaluated() && lhs_op.stride() == 1) {
                using LhsVal = std::remove_const_t<typename LhsOpT::value_type>;
                return dot<AccT>(std::span<const LhsVal>(lhs_op.data(), lhs_op.size()), rhs, policy);
            }
        }
        if constexpr (detail::is_strided_span_v<RhsOpT>) {
            if (!std::is_constant_evaluated() && rhs_op.stride() == 1) {
                using RhsVal = std::remove_const_t<typename RhsOpT::value_type>;
                return dot<AccT>(lhs, std::span<const RhsVal>(rhs_op.data(), rhs_op.size()), policy);
            }
        }
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            lhs.size(),
            detail::DotTransform<LhsOpT, RhsOpT, ResType, false>{lhs_op, rhs_op},
            detail::exec_mode_for(policy, false));
    }

    // dot_compensated: Neumaier-compensated inner product with optional explicit accumulator type
    template<typename AccT = void, VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] constexpr auto dot_compensated(const Lhs& lhs, const Rhs& rhs) {
        return dot<AccT>(lhs, rhs, ReductionPolicy::COMPENSATED);
    }

    // norm_l2_squared: squared L2 norm (single-pass, zero redundant evaluation, optional AccT)
    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] constexpr auto norm_l2_squared(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using Val = std::remove_const_t<typename OpT::value_type>;
        using RealVal = typename real_of<Val>::type;
        using DefaultT = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            op.size(),
            detail::Mag2Transform<OpT, Val, ResType>{op},
            detail::exec_mode_for(policy, false));
    }

    // norm_l2: Euclidean L2 norm (scaled to avoid overflow/underflow, optional AccT)
    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] inline auto norm_l2(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        decltype(auto) op_ref = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op_ref)>;
        using Val = std::remove_const_t<typename OpT::value_type>;
        using RealVal = typename real_of<Val>::type;
        using DefaultT = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        const std::size_t n = op_ref.size();
        if (n == 0) { return ResType{0}; }
        const detail::MaxAbsCompTransform<OpT, Val, ResType> max_abs_fn{op_ref};
        ResType scale{0};
        for (std::size_t i = 0; i < n; ++i) {
            scale = detail::ReduceMaxNan<ResType>::combine(scale, max_abs_fn.eval(i));
        }
        if (scale == ResType{0} || !std::isfinite(scale)) {
            return scale;
        }
        const ResType inv_scale = ResType{1} / scale;
        const bool use_div = !std::isfinite(inv_scale);
        const ResType sum_sq = detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            n,
            detail::ScaledMag2Transform<OpT, Val, ResType>{op_ref, scale, inv_scale, use_div},
            detail::exec_mode_for(policy, false));
        return scale * std::sqrt(sum_sq);
    }

    // norm: alias for norm_l2
    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] inline auto norm(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        return norm_l2<AccT>(expr, policy);
    }

    // dot_conj: conjugate inner product for complex vectors (std::conj on lhs, optional AccT)
    template<typename AccT = void, VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] constexpr auto dot_conj(const Lhs& lhs, const Rhs& rhs, ReductionPolicy policy = ReductionPolicy::FAST) {
        KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot_conj");
        decltype(auto) lhs_op = detail::as_operand_ref(lhs);
        decltype(auto) rhs_op = detail::as_operand_ref(rhs);
        using LhsOpT = std::remove_cvref_t<decltype(lhs_op)>;
        using RhsOpT = std::remove_cvref_t<decltype(rhs_op)>;
        using DefaultT = std::common_type_t<
            std::remove_const_t<typename LhsOpT::value_type>,
            std::remove_const_t<typename RhsOpT::value_type>
        >;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            lhs.size(),
            detail::DotTransform<LhsOpT, RhsOpT, ResType, true>{lhs_op, rhs_op},
            detail::exec_mode_for(policy, false));
    }

    // dot_conj_compensated: Neumaier-compensated conjugate inner product
    template<typename AccT = void, VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] constexpr auto dot_conj_compensated(const Lhs& lhs, const Rhs& rhs) {
        return dot_conj<AccT>(lhs, rhs, ReductionPolicy::COMPENSATED);
    }

    inline namespace ops {
        // Inner product / conjugate dot product operator: u | v
        template<VectorOperand Lhs, VectorOperand Rhs>
        [[nodiscard]] constexpr auto operator|(const Lhs& lhs, const Rhs& rhs) {
            return dot_conj(lhs, rhs);
        }
    }

    // ============================================================================
    // CFL & Norm Reductions (reduce_min, reduce_max, norm_inf, norm_l1)
    // ============================================================================

    template<VectorOperand OperandT>
    [[nodiscard]] constexpr auto reduce_min(const OperandT& expr) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using value_type = std::remove_const_t<typename OpT::value_type>;
        const std::size_t n = op.size();
        if (n == 0) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: reduce_min called on empty operand");
        }
        if constexpr (simd::is_supported_v<value_type>) {
            using V = simd::SimdVec<value_type>;
            if constexpr (detail::can_eval_simd_v<OpT, V>) {
                if (!std::is_constant_evaluated()) {
                    constexpr std::size_t W = V::width;
                    const value_type first = static_cast<value_type>(op[0]);
                    auto run_simd = [&](auto aligned_tag) {
                        constexpr bool Aligned = decltype(aligned_tag)::value;
                        V vmin0(first);
                        V vmin1(first);
                        V vmin2(first);
                        V vmin3(first);
                        std::size_t i = 0;
                        auto load_v = [&](std::size_t idx) {
                            if constexpr (Aligned) { return op.template eval_simd_aligned<V>(idx); }
                            else { return op.template eval_simd<V>(idx); }
                        };
                        for (; i + 4 * W <= n; i += 4 * W) {
                            vmin0 = simd::min_nan(vmin0, load_v(i));
                            vmin1 = simd::min_nan(vmin1, load_v(i + W));
                            vmin2 = simd::min_nan(vmin2, load_v(i + 2 * W));
                            vmin3 = simd::min_nan(vmin3, load_v(i + 3 * W));
                        }
                        for (; i + W <= n; i += W) {
                            vmin0 = simd::min_nan(vmin0, load_v(i));
                        }
                        const V vmin = simd::min_nan(simd::min_nan(vmin0, vmin1), simd::min_nan(vmin2, vmin3));
                        value_type res = simd::reduce_min_nan(vmin);
                        for (; i < n; ++i) {
                            const value_type v = static_cast<value_type>(op[i]);
                            if constexpr (std::is_floating_point_v<value_type>) {
                                if (std::isnan(v) || v < res) { res = v; }
                            } else {
                                if (v < res) { res = v; }
                            }
                        }
                        return res;
                    };
                    if (op.template is_aligned<alignof(V)>()) {
                        return run_simd(std::true_type{});
                    }
                    return run_simd(std::false_type{});
                }
            }
        }
        value_type res = static_cast<value_type>(op[0]);
        for (std::size_t i = 1; i < n; ++i) {
            value_type val = static_cast<value_type>(op[i]);
            if constexpr (std::is_floating_point_v<value_type>) {
                bool is_nan = false;
                if (std::is_constant_evaluated()) { is_nan = (val != val); }
                else { is_nan = std::isnan(val); }
                if (is_nan || val < res) { res = val; }
            } else {
                if (val < res) { res = val; }
            }
        }
        return res;
    }

    template<VectorOperand OperandT>
    [[nodiscard]] constexpr auto reduce_max(const OperandT& expr) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using value_type = std::remove_const_t<typename OpT::value_type>;
        const std::size_t n = op.size();
        if (n == 0) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: reduce_max called on empty operand");
        }
        if constexpr (simd::is_supported_v<value_type>) {
            using V = simd::SimdVec<value_type>;
            if constexpr (detail::can_eval_simd_v<OpT, V>) {
                if (!std::is_constant_evaluated()) {
                    constexpr std::size_t W = V::width;
                    const value_type first = static_cast<value_type>(op[0]);
                    auto run_simd = [&](auto aligned_tag) {
                        constexpr bool Aligned = decltype(aligned_tag)::value;
                        V vmax0(first);
                        V vmax1(first);
                        V vmax2(first);
                        V vmax3(first);
                        std::size_t i = 0;
                        auto load_v = [&](std::size_t idx) {
                            if constexpr (Aligned) { return op.template eval_simd_aligned<V>(idx); }
                            else { return op.template eval_simd<V>(idx); }
                        };
                        for (; i + 4 * W <= n; i += 4 * W) {
                            vmax0 = simd::max_nan(vmax0, load_v(i));
                            vmax1 = simd::max_nan(vmax1, load_v(i + W));
                            vmax2 = simd::max_nan(vmax2, load_v(i + 2 * W));
                            vmax3 = simd::max_nan(vmax3, load_v(i + 3 * W));
                        }
                        for (; i + W <= n; i += W) {
                            vmax0 = simd::max_nan(vmax0, load_v(i));
                        }
                        const V vmax = simd::max_nan(simd::max_nan(vmax0, vmax1), simd::max_nan(vmax2, vmax3));
                        value_type res = simd::reduce_max_nan(vmax);
                        for (; i < n; ++i) {
                            const value_type v = static_cast<value_type>(op[i]);
                            if constexpr (std::is_floating_point_v<value_type>) {
                                if (std::isnan(v) || v > res) { res = v; }
                            } else {
                                if (v > res) { res = v; }
                            }
                        }
                        return res;
                    };
                    if (op.template is_aligned<alignof(V)>()) {
                        return run_simd(std::true_type{});
                    }
                    return run_simd(std::false_type{});
                }
            }
        }
        value_type res = static_cast<value_type>(op[0]);
        for (std::size_t i = 1; i < n; ++i) {
            value_type val = static_cast<value_type>(op[i]);
            if constexpr (std::is_floating_point_v<value_type>) {
                bool is_nan = false;
                if (std::is_constant_evaluated()) { is_nan = (val != val); }
                else { is_nan = std::isnan(val); }
                if (is_nan || val > res) { res = val; }
            } else {
                if (val > res) { res = val; }
            }
        }
        return res;
    }

    template<VectorOperand OperandT>
    [[nodiscard]] inline auto norm_inf(const OperandT& expr) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using Val = std::remove_const_t<typename OpT::value_type>;
        using RealVal = typename real_of<Val>::type;
        using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        return detail::reduce_engine<ResType, detail::ReduceMaxNan<ResType>>(
            op.size(),
            detail::AbsTransform<OpT, Val, ResType>{op},
            detail::ReduceExecMode::FAST);
    }

    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] inline auto norm_l1(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using Val = std::remove_const_t<typename OpT::value_type>;
        using RealVal = typename real_of<Val>::type;
        using DefaultT = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            op.size(),
            detail::AbsTransform<OpT, Val, ResType>{op},
            detail::exec_mode_for(policy, false));
    }

} // namespace keisan
