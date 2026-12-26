#pragma once

// keisan/reduce/parallel.hpp - Explicit OpenMP-parallel reduction helpers

#include "public_api.hpp"

namespace keisan {

    // ============================================================================
    // Explicit Parallel Helpers (OpenMP-guarded)
    // ============================================================================

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
    namespace detail {
        template<bool RestrictDst, typename T, typename Storage>
        KEISAN_NOINLINE inline void assign_par_omp_impl(
            std::conditional_t<RestrictDst, T* KEISAN_RESTRICT, T*> p,
            std::size_t n,
            const Storage& storage) {
            if constexpr (RestrictDst) {
                detail::assert_expr_no_alias(storage, p, n * sizeof(T));
            }
            #pragma omp parallel
            {
                const int tid = omp_get_thread_num();
                const int nthreads = omp_get_num_threads();
                const std::size_t chunk = (n + static_cast<std::size_t>(nthreads) - 1) / static_cast<std::size_t>(nthreads);
                const std::size_t start = static_cast<std::size_t>(tid) * chunk;
                const std::size_t end = (start + chunk < n) ? (start + chunk) : n;
                if (start < end) {
                    std::size_t i = start;
                    if constexpr (simd::is_supported_v<T>) {
                        using V = simd::SimdVec<T>;
                        if constexpr (detail::can_eval_simd_v<Storage, V>) {
                            constexpr std::size_t W = V::width;
                            auto run_assign = [&](auto dst_tag, auto src_tag) {
                                constexpr bool DstAligned = decltype(dst_tag)::value;
                                constexpr bool SrcAligned = decltype(src_tag)::value;
                                auto eval_v = [&](std::size_t idx) {
                                    if constexpr (SrcAligned) { return storage.template eval_simd_aligned<V>(idx); }
                                    else { return storage.template eval_simd<V>(idx); }
                                };
                                auto store_v = [&](std::size_t idx, const V& v) {
                                    if constexpr (DstAligned) { v.storea(p + idx); }
                                    else { v.storeu(p + idx); }
                                };
                                for (; i + 4 * W <= end; i += 4 * W) {
                                    const V v0 = eval_v(i);
                                    const V v1 = eval_v(i + W);
                                    const V v2 = eval_v(i + 2 * W);
                                    const V v3 = eval_v(i + 3 * W);
                                    store_v(i, v0);
                                    store_v(i + W, v1);
                                    store_v(i + 2 * W, v2);
                                    store_v(i + 3 * W, v3);
                                }
                                for (; i + W <= end; i += W) {
                                    store_v(i, eval_v(i));
                                }
                            };
                            if constexpr (simd::needs_alignment_dispatch) {
                                const bool dst_aligned = simd::is_aligned<alignof(V)>(p + start);
                                const bool src_aligned = (start % W == 0) && storage.template is_aligned<alignof(V)>();
                                if (dst_aligned && src_aligned) {
                                    run_assign(std::true_type{}, std::true_type{});
                                } else if (dst_aligned) {
                                    run_assign(std::true_type{}, std::false_type{});
                                } else if (src_aligned) {
                                    run_assign(std::false_type{}, std::true_type{});
                                } else {
                                    run_assign(std::false_type{}, std::false_type{});
                                }
                            } else {
                                run_assign(std::false_type{}, std::false_type{});
                            }
                        }
                    }
                    for (; i < end; ++i) {
                        p[i] = static_cast<T>(storage[i]);
                    }
                }
            }
        }

    } // namespace detail
#endif

    template<typename T, typename Alloc, VectorOperand Src>
    inline void assign_parallel(std::vector<T, Alloc>& dst, const Src& src) {
        const std::size_t n = src.size();
#if defined(KEISAN_STRICT_ZERO_MALLOC)
        if (dst.capacity() < n) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error,
                                  "keisan: destination capacity < source size in assign_parallel");
            return;
        }
#endif
        if (n == 0) {
            dst.resize(0);
            return;
        }
        decltype(auto) storage = detail::as_operand_ref(src);
        detail::OverlapKind overlap = detail::OverlapKind::None;
        if (!dst.empty()) {
            const char* dst_begin = reinterpret_cast<const char*>(dst.data());
            const char* dst_end = dst_begin + dst.size() * sizeof(T);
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
        if (n < 131072) {
            assign(dst, src);
            return;
        }

        T* p = dst.data();

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        if (n <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
            if (overlap == detail::OverlapKind::None) {
                detail::assign_par_omp_impl<true, T>(p, n, storage);
            } else {
                detail::assign_par_omp_impl<false, T>(p, n, storage);
            }
            return;
        }
#endif
        assign_into(p, n, src);
    }

    template<typename T, std::size_t Extent, VectorOperand Src>
        requires (!std::is_const_v<T>)
    inline void assign_parallel(std::span<T, Extent> dst, const Src& src) {
        const std::size_t n = src.size();
        KEISAN_CHECK_SIZE_EQ(dst.size(), n, "keisan: span size mismatch in assign_parallel");
        if (n == 0) return;
        decltype(auto) storage = detail::as_operand_ref(src);
        const char* dst_begin = reinterpret_cast<const char*>(dst.data());
        const char* dst_end = dst_begin + n * sizeof(T);
        const detail::OverlapKind overlap = detail::classify_overlap(storage, dst_begin, dst_end, sizeof(T));
        if (overlap == detail::OverlapKind::Partial) {
            assign(dst, src);
            return;
        }
        if (n < 131072) {
            assign(dst, src);
            return;
        }

        T* p = dst.data();

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        if (n <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
            if (overlap == detail::OverlapKind::None) {
                detail::assign_par_omp_impl<true, T>(p, n, storage);
            } else {
                detail::assign_par_omp_impl<false, T>(p, n, storage);
            }
            return;
        }
#endif
        assign_into(p, n, src);
    }

    template<typename AccT = void, VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] inline auto dot_parallel(const Lhs& lhs, const Rhs& rhs, ReductionPolicy policy = ReductionPolicy::FAST) {
        KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot_parallel");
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
            if (lhs_op.stride() == 1) {
                using LhsVal = std::remove_const_t<typename LhsOpT::value_type>;
                return dot_parallel<AccT>(std::span<const LhsVal>(lhs_op.data(), lhs_op.size()), rhs, policy);
            }
        }
        if constexpr (detail::is_strided_span_v<RhsOpT>) {
            if (rhs_op.stride() == 1) {
                using RhsVal = std::remove_const_t<typename RhsOpT::value_type>;
                return dot_parallel<AccT>(lhs, std::span<const RhsVal>(rhs_op.data(), rhs_op.size()), policy);
            }
        }
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            lhs.size(),
            detail::DotTransform<LhsOpT, RhsOpT, ResType, false>{lhs_op, rhs_op},
            detail::exec_mode_for(policy, true));
    }

    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] inline auto sum_parallel(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using DefaultT = std::remove_const_t<typename OpT::value_type>;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            op.size(),
            detail::SumTransform<OpT, ResType>{op},
            detail::exec_mode_for(policy, true));
    }

    template<VectorOperand OperandT>
    [[nodiscard]] inline auto norm_inf_parallel(const OperandT& expr) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using Val = std::remove_const_t<typename OpT::value_type>;
        using RealVal = typename real_of<Val>::type;
        using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        return detail::reduce_engine<ResType, detail::ReduceMaxNan<ResType>>(
            op.size(),
            detail::AbsTransform<OpT, Val, ResType>{op},
            detail::ReduceExecMode::PARALLEL);
    }

    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] inline auto norm_l2_parallel(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        const std::size_t n = expr.size();
        if (n < 131072) {
            return norm_l2<AccT>(expr, policy);
        }
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using Val = std::remove_const_t<typename OpT::value_type>;
        using RealVal = typename real_of<Val>::type;
        using DefaultT = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        const ResType scale = detail::reduce_engine<ResType, detail::ReduceMaxNan<ResType>>(
            n,
            detail::MaxAbsCompTransform<OpT, Val, ResType>{op},
            detail::ReduceExecMode::PARALLEL);
        if (scale == ResType{0} || !std::isfinite(scale)) {
            return scale;
        }
        const ResType inv_scale = ResType{1} / scale;
        const bool use_div = !std::isfinite(inv_scale);
        const ResType sum_sq = detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            n,
            detail::ScaledMag2Transform<OpT, Val, ResType>{op, scale, inv_scale, use_div},
            detail::exec_mode_for(policy, true));
        return scale * std::sqrt(sum_sq);
    }

    template<typename AccT = void, VectorOperand OperandT>
    [[nodiscard]] inline auto norm_l1_parallel(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using Val = std::remove_const_t<typename OpT::value_type>;
        using RealVal = typename real_of<Val>::type;
        using DefaultT = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        using ResType = detail::select_acc_t<AccT, DefaultT>;
        return detail::reduce_engine<ResType, detail::ReduceAdd<ResType>>(
            op.size(),
            detail::AbsTransform<OpT, Val, ResType>{op},
            detail::exec_mode_for(policy, true));
    }

} // namespace keisan
