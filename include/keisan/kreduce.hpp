#pragma once

/*
 * keisan/kreduce.hpp
 *
 * Reductions (sum, dot, dot_conj, norm_l2, norm_l2_squared, norm_l1, norm_inf,
 * reduce_min, reduce_max), ReductionPolicy (FAST vs REPRODUCIBLE), operator|,
 * and OpenMP-parallel reductions/assignments.
 */

#include "kcore.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace keisan {

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "no-associative-math")
#elif defined(__clang__)
#pragma float_control(precise, on, push)
#endif

    namespace detail {
        enum class ReduceExecMode {
            FAST,
            REPRODUCIBLE,
            COMPENSATED,
            PARALLEL,
            PARALLEL_REPRODUCIBLE,
            PARALLEL_COMPENSATED
        };

        template<typename ResType>
        struct ReduceAdd {
            static constexpr ResType identity() noexcept { return ResType{0}; }
            static constexpr ResType combine(ResType a, ResType b) noexcept { return a + b; }
            template<typename V>
            static V combine_simd(V a, V b) noexcept { return a + b; }
            template<typename V>
            static ResType finish_simd(V a, V b) noexcept { return simd::reduce_add(a + b); }
        };

        template<typename ResType>
        struct ReduceMaxNan {
            static constexpr ResType identity() noexcept { return ResType{0}; }
            static constexpr ResType combine(ResType a, ResType b) noexcept {
                if constexpr (std::is_floating_point_v<ResType>) {
                    return (std::isnan(b) || b > a) ? b : a;
                } else {
                    return (b > a) ? b : a;
                }
            }
            template<typename V>
            static V combine_simd(V a, V b) noexcept {
                return simd::max_nan(a, b);
            }
            template<typename V>
            static ResType finish_simd(V a, V b) noexcept {
                return simd::reduce_max_nan(simd::max_nan(a, b));
            }
        };

        template<typename ResType, typename Val, typename T>
        KEISAN_HOST_DEVICE_INLINE ResType abs_as_res(const T& x) noexcept {
            if constexpr (is_complex_v<Val>) {
                if constexpr (std::is_floating_point_v<ResType>) {
                    const auto cx = static_cast<Val>(x);
                    return std::abs(std::complex<ResType>(
                        static_cast<ResType>(cx.real()),
                        static_cast<ResType>(cx.imag())));
                } else {
                    return static_cast<ResType>(std::abs(static_cast<Val>(x)));
                }
            } else {
                return static_cast<ResType>(std::abs(static_cast<ResType>(x)));
            }
        }

        template<typename T, typename... Ops>
        constexpr bool can_all_eval_simd() noexcept {
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                return (can_eval_simd_v<Ops, V> && ...);
            } else {
                return false;
            }
        }

        template<typename OpT, typename ResType>
        struct SumTransform {
            const OpT& op;
            static constexpr bool has_simd = can_all_eval_simd<ResType, OpT>();
            using simd_vec = simd::SimdVec<ResType>;
            constexpr KEISAN_HOST_DEVICE_INLINE ResType eval(std::size_t i) const {
                return static_cast<ResType>(op[i]);
            }
            template<std::size_t Align>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE bool is_aligned() const noexcept {
                if constexpr (has_simd) {
                    return op.template is_aligned<Align>();
                } else {
                    return false;
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd(std::size_t i) const {
                return op.template eval_simd<V>(i);
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd_aligned(std::size_t i) const {
                return op.template eval_simd_aligned<V>(i);
            }
        };

        template<typename LhsOpT, typename RhsOpT, typename ResType, bool ConjLhs>
        struct DotTransform {
            const LhsOpT& lhs;
            const RhsOpT& rhs;
            static constexpr bool has_simd = can_all_eval_simd<ResType, LhsOpT, RhsOpT>();
            using simd_vec = simd::SimdVec<ResType>;
            constexpr KEISAN_HOST_DEVICE_INLINE ResType eval(std::size_t i) const {
                if constexpr (ConjLhs) {
                    return static_cast<ResType>(conj_helper(lhs[i])) * static_cast<ResType>(rhs[i]);
                } else {
                    return static_cast<ResType>(lhs[i]) * static_cast<ResType>(rhs[i]);
                }
            }
            template<std::size_t Align>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE bool is_aligned() const noexcept {
                if constexpr (has_simd) {
                    return lhs.template is_aligned<Align>() && rhs.template is_aligned<Align>();
                } else {
                    return false;
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd(std::size_t i) const {
                if constexpr (ConjLhs) {
                    if constexpr (is_complex_v<ResType>) {
                        return simd::conj_mul(lhs.template eval_simd<V>(i), rhs.template eval_simd<V>(i));
                    } else {
                        return lhs.template eval_simd<V>(i) * rhs.template eval_simd<V>(i);
                    }
                } else {
                    return lhs.template eval_simd<V>(i) * rhs.template eval_simd<V>(i);
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd_aligned(std::size_t i) const {
                if constexpr (ConjLhs) {
                    if constexpr (is_complex_v<ResType>) {
                        return simd::conj_mul(lhs.template eval_simd_aligned<V>(i), rhs.template eval_simd_aligned<V>(i));
                    } else {
                        return lhs.template eval_simd_aligned<V>(i) * rhs.template eval_simd_aligned<V>(i);
                    }
                } else {
                    return lhs.template eval_simd_aligned<V>(i) * rhs.template eval_simd_aligned<V>(i);
                }
            }
        };

        template<typename OpT, typename Val, typename ResType>
        struct AbsTransform {
            const OpT& op;
            static constexpr bool has_simd =
                std::is_same_v<typename real_of<Val>::type, ResType> &&
                std::is_floating_point_v<ResType> &&
                can_all_eval_simd<Val, OpT>();
            using simd_vec = simd::SimdVec<ResType>;
            KEISAN_HOST_DEVICE_INLINE ResType eval(std::size_t i) const {
                return abs_as_res<ResType, Val>(op[i]);
            }
            template<std::size_t Align>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE bool is_aligned() const noexcept {
                if constexpr (has_simd) {
                    return op.template is_aligned<Align>();
                } else {
                    return false;
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    using CV = simd::SimdVec<Val>;
                    return simd::abs(op.template eval_simd<CV>(i));
                } else {
                    return simd::abs(op.template eval_simd<V>(i));
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd_aligned(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    using CV = simd::SimdVec<Val>;
                    return simd::abs(op.template eval_simd_aligned<CV>(i));
                } else {
                    return simd::abs(op.template eval_simd_aligned<V>(i));
                }
            }
        };

        template<typename OpT, typename Val, typename ResType>
        struct MaxAbsCompTransform {
            const OpT& op;
            static constexpr bool has_simd =
                !is_complex_v<Val> &&
                std::is_same_v<typename real_of<Val>::type, ResType> &&
                std::is_floating_point_v<ResType> &&
                can_all_eval_simd<Val, OpT>();
            using simd_vec = simd::SimdVec<ResType>;
            KEISAN_HOST_DEVICE_INLINE ResType eval(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    const auto v = op[i];
                    const ResType ar = static_cast<ResType>(std::abs(v.real()));
                    const ResType ai = static_cast<ResType>(std::abs(v.imag()));
                    return (std::isnan(ar) || ar > ai) ? ar : ai;
                } else {
                    return abs_as_res<ResType, Val>(op[i]);
                }
            }
            template<std::size_t Align>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE bool is_aligned() const noexcept {
                if constexpr (has_simd) {
                    return op.template is_aligned<Align>();
                } else {
                    return false;
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd(std::size_t i) const {
                return simd::abs(op.template eval_simd<V>(i));
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd_aligned(std::size_t i) const {
                return simd::abs(op.template eval_simd_aligned<V>(i));
            }
        };

        template<typename OpT, typename Val, typename ResType>
        struct Mag2Transform {
            const OpT& op;
            static constexpr bool has_simd =
                std::is_same_v<typename real_of<Val>::type, ResType> &&
                can_all_eval_simd<Val, OpT>();
            using simd_vec = simd::SimdVec<ResType>;
            constexpr KEISAN_HOST_DEVICE_INLINE ResType eval(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    const auto v = op[i];
                    const ResType re = static_cast<ResType>(v.real());
                    const ResType im = static_cast<ResType>(v.imag());
                    return re * re + im * im;
                } else {
                    const ResType v = static_cast<ResType>(op[i]);
                    return v * v;
                }
            }
            template<std::size_t Align>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE bool is_aligned() const noexcept {
                if constexpr (has_simd) {
                    return op.template is_aligned<Align>();
                } else {
                    return false;
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    using CV = simd::SimdVec<Val>;
                    return simd::mag2(op.template eval_simd<CV>(i));
                } else {
                    const V v = op.template eval_simd<V>(i);
                    return v * v;
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd_aligned(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    using CV = simd::SimdVec<Val>;
                    return simd::mag2(op.template eval_simd_aligned<CV>(i));
                } else {
                    const V v = op.template eval_simd_aligned<V>(i);
                    return v * v;
                }
            }
        };

        template<typename OpT, typename Val, typename ResType>
        struct ScaledMag2Transform {
            const OpT& op;
            ResType scale;
            ResType inv_scale;
            bool use_div;
            static constexpr bool has_simd =
                std::is_same_v<typename real_of<Val>::type, ResType> &&
                can_all_eval_simd<Val, OpT>();
            using simd_vec = simd::SimdVec<ResType>;
            KEISAN_HOST_DEVICE_INLINE ResType eval(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    const auto v = op[i];
                    const ResType sr = use_div ? (static_cast<ResType>(v.real()) / scale)
                                               : (static_cast<ResType>(v.real()) * inv_scale);
                    const ResType si = use_div ? (static_cast<ResType>(v.imag()) / scale)
                                               : (static_cast<ResType>(v.imag()) * inv_scale);
                    return sr * sr + si * si;
                } else {
                    const ResType v = use_div ? (static_cast<ResType>(op[i]) / scale)
                                              : (static_cast<ResType>(op[i]) * inv_scale);
                    return v * v;
                }
            }
            template<std::size_t Align>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE bool is_aligned() const noexcept {
                if constexpr (has_simd) {
                    return op.template is_aligned<Align>();
                } else {
                    return false;
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    using CV = simd::SimdVec<Val>;
                    const CV cv = op.template eval_simd<CV>(i);
                    const V sr = use_div ? (cv.re_ / V(scale)) : (cv.re_ * V(inv_scale));
                    const V si = use_div ? (cv.im_ / V(scale)) : (cv.im_ * V(inv_scale));
                    return sr * sr + si * si;
                } else {
                    const V v = op.template eval_simd<V>(i);
                    const V sv = use_div ? (v / V(scale)) : (v * V(inv_scale));
                    return sv * sv;
                }
            }
            template<typename V>
            KEISAN_HOST_DEVICE_INLINE V eval_simd_aligned(std::size_t i) const {
                if constexpr (is_complex_v<Val>) {
                    using CV = simd::SimdVec<Val>;
                    const CV cv = op.template eval_simd_aligned<CV>(i);
                    const V sr = use_div ? (cv.re_ / V(scale)) : (cv.re_ * V(inv_scale));
                    const V si = use_div ? (cv.im_ / V(scale)) : (cv.im_ * V(inv_scale));
                    return sr * sr + si * si;
                } else {
                    const V v = op.template eval_simd_aligned<V>(i);
                    const V sv = use_div ? (v / V(scale)) : (v * V(inv_scale));
                    return sv * sv;
                }
            }
        };

        template<typename ResType, typename CombineOp, typename Transform>
        constexpr ResType pairwise_tree_range(const Transform& fn, std::size_t start, std::size_t count) {
            if (count == 0) return CombineOp::identity();
            if (count == 1) return fn.eval(start);
            if (count == 2) return CombineOp::combine(fn.eval(start), fn.eval(start + 1));
            const std::size_t mid = count / 2;
            return CombineOp::combine(
                pairwise_tree_range<ResType, CombineOp>(fn, start, mid),
                pairwise_tree_range<ResType, CombineOp>(fn, start + mid, count - mid));
        }

        template<typename ResType, typename CombineOp, typename BlockFunc>
        constexpr ResType pairwise_tree_blocks_op(BlockFunc&& block_fn, std::size_t b_start, std::size_t b_count) {
            if (b_count == 0) return CombineOp::identity();
            if (b_count == 1) return block_fn(b_start);
            if (b_count == 2) return CombineOp::combine(block_fn(b_start), block_fn(b_start + 1));
            const std::size_t mid = b_count / 2;
            return CombineOp::combine(
                pairwise_tree_blocks_op<ResType, CombineOp>(block_fn, b_start, mid),
                pairwise_tree_blocks_op<ResType, CombineOp>(block_fn, b_start + mid, b_count - mid));
        }

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        // Exact tree-aligned parallel reproducible reduction: splits the exact binary tree
        // at depth <= 7 (<= 128 leaves), evaluates leaves in parallel, and replays the exact
        // same binary-tree parenthesization so results are bit-identical to pairwise_tree_blocks_op
        // for all n (including n > 65536).
        template<typename ValueT, typename CombineOp, typename BlockFunc>
        inline ValueT parallel_reproducible_reduce_op(std::size_t num_blocks, BlockFunc&& block_fn) {
            if (num_blocks == 0) return CombineOp::identity();
            if (num_blocks == 1) return block_fn(0);

            constexpr std::size_t MAX_DEPTH = 7;
            constexpr std::size_t MAX_LEAVES = 128;

            struct SubRange {
                std::size_t start;
                std::size_t count;
            };
            SubRange ranges[MAX_LEAVES];
            std::size_t num_leaves = 0;

            auto collect_leaves = [&](auto& self, std::size_t b_start, std::size_t b_count, std::size_t depth) -> void {
                if (b_count <= 2 || depth >= MAX_DEPTH) {
                    ranges[num_leaves++] = SubRange{b_start, b_count};
                    return;
                }
                const std::size_t mid = b_count / 2;
                self(self, b_start, mid, depth + 1);
                self(self, b_start + mid, b_count - mid, depth + 1);
            };
            collect_leaves(collect_leaves, 0, num_blocks, 0);

            struct alignas(64) PaddedAcc {
                ValueT value = CombineOp::identity();
            };
            alignas(64) PaddedAcc leaf_vals[MAX_LEAVES];

            #pragma omp parallel for schedule(static)
            for (int k = 0; k < static_cast<int>(num_leaves); ++k) {
                leaf_vals[k].value = pairwise_tree_blocks_op<ValueT, CombineOp>(
                    block_fn, ranges[k].start, ranges[k].count);
            }

            std::size_t cursor = 0;
            auto replay_tree = [&](auto& self, std::size_t b_count, std::size_t depth) -> ValueT {
                if (b_count <= 2 || depth >= MAX_DEPTH) {
                    return leaf_vals[cursor++].value;
                }
                const std::size_t mid = b_count / 2;
                return CombineOp::combine(
                    self(self, mid, depth + 1),
                    self(self, b_count - mid, depth + 1));
            };
            return replay_tree(replay_tree, num_blocks, 0);
        }
#endif

        template<bool Parallel, typename ResType, typename CombineOp, typename Transform>
        constexpr ResType reduce_reproducible_impl(std::size_t n, const Transform& fn) {
            if (n == 0) return CombineOp::identity();
            constexpr std::size_t BLOCK_SIZE = 512;
            const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            auto block_fn = [&](std::size_t b) -> ResType {
                const std::size_t start = b * BLOCK_SIZE;
                const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                return pairwise_tree_range<ResType, CombineOp>(fn, start, count);
            };
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (Parallel) {
                return parallel_reproducible_reduce_op<ResType, CombineOp>(num_blocks, block_fn);
            }
#endif
            return pairwise_tree_blocks_op<ResType, CombineOp>(block_fn, 0, num_blocks);
        }

        // Neumaier compensated summation accumulator (zero-malloc, precise-FP guarded)
        template<typename ResType>
        struct NeumaierAcc {
            ResType sum{0};
            ResType comp{0};

            constexpr void add(ResType x) noexcept {
                if constexpr (std::is_floating_point_v<ResType>) {
                    const ResType t = sum + x;
                    bool finite_t = false;
                    if (std::is_constant_evaluated()) {
                        if constexpr (std::numeric_limits<ResType>::has_infinity) {
                            finite_t = (t > -std::numeric_limits<ResType>::infinity()) &&
                                       (t < std::numeric_limits<ResType>::infinity());
                        } else {
                            finite_t = (t == t);
                        }
                    } else {
                        finite_t = std::isfinite(t);
                    }
                    if (finite_t) {
                        const ResType abs_sum = sum < ResType{0} ? -sum : sum;
                        const ResType abs_x = x < ResType{0} ? -x : x;
                        if (abs_sum >= abs_x) {
                            comp += (sum - t) + x;
                        } else {
                            comp += (x - t) + sum;
                        }
                    }
                    sum = t;
                } else if constexpr (is_complex_v<ResType>) {
                    using RealT = typename real_of<ResType>::type;
                    NeumaierAcc<RealT> re_acc{sum.real(), comp.real()};
                    NeumaierAcc<RealT> im_acc{sum.imag(), comp.imag()};
                    re_acc.add(x.real());
                    im_acc.add(x.imag());
                    sum = ResType{re_acc.sum, im_acc.sum};
                    comp = ResType{re_acc.comp, im_acc.comp};
                } else {
                    sum = sum + x;
                }
            }

            constexpr void merge(const NeumaierAcc& other) noexcept {
                add(other.sum);
                add(other.comp);
            }

            [[nodiscard]] constexpr ResType result() const noexcept {
                return sum + comp;
            }
        };

        template<typename ResType, typename Transform>
        constexpr NeumaierAcc<ResType> neumaier_reduce_range(const Transform& fn, std::size_t start, std::size_t end) {
            NeumaierAcc<ResType> acc;
            for (std::size_t i = start; i < end; ++i) {
                acc.add(fn.eval(i));
            }
            return acc;
        }
    } // namespace detail

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma float_control(pop)
#endif

    namespace detail {
        template<typename ResType, typename CombineOp, typename Transform>
        constexpr ResType reduce_fast_range(const Transform& fn, std::size_t start, std::size_t end) {
            if (start >= end) return CombineOp::identity();

            if constexpr (Transform::has_simd) {
                if (!std::is_constant_evaluated()) {
                    using V = typename Transform::simd_vec;
                    constexpr std::size_t W = V::width;
                    auto run_simd = [&](auto aligned_tag) {
                        constexpr bool Aligned = decltype(aligned_tag)::value;
                        V acc0(CombineOp::identity());
                        V acc1(CombineOp::identity());
                        V acc2(CombineOp::identity());
                        V acc3(CombineOp::identity());
                        std::size_t i = start;
                        for (; i + 4 * W <= end; i += 4 * W) {
                            if constexpr (Aligned) {
                                acc0 = CombineOp::combine_simd(acc0, fn.template eval_simd_aligned<V>(i));
                                acc1 = CombineOp::combine_simd(acc1, fn.template eval_simd_aligned<V>(i + W));
                                acc2 = CombineOp::combine_simd(acc2, fn.template eval_simd_aligned<V>(i + 2 * W));
                                acc3 = CombineOp::combine_simd(acc3, fn.template eval_simd_aligned<V>(i + 3 * W));
                            } else {
                                acc0 = CombineOp::combine_simd(acc0, fn.template eval_simd<V>(i));
                                acc1 = CombineOp::combine_simd(acc1, fn.template eval_simd<V>(i + W));
                                acc2 = CombineOp::combine_simd(acc2, fn.template eval_simd<V>(i + 2 * W));
                                acc3 = CombineOp::combine_simd(acc3, fn.template eval_simd<V>(i + 3 * W));
                            }
                        }
                        for (; i + W <= end; i += W) {
                            if constexpr (Aligned) {
                                acc0 = CombineOp::combine_simd(acc0, fn.template eval_simd_aligned<V>(i));
                            } else {
                                acc0 = CombineOp::combine_simd(acc0, fn.template eval_simd<V>(i));
                            }
                        }
                        ResType total = CombineOp::finish_simd(
                            CombineOp::combine_simd(acc0, acc1),
                            CombineOp::combine_simd(acc2, acc3));
                        for (; i < end; ++i) {
                            total = CombineOp::combine(total, fn.eval(i));
                        }
                        return total;
                    };
                    const bool aligned = (start % W == 0) && fn.template is_aligned<alignof(V)>();
                    if (aligned) {
                        return run_simd(std::true_type{});
                    }
                    return run_simd(std::false_type{});
                }
            }

            ResType a0 = CombineOp::identity(), a1 = CombineOp::identity(),
                    a2 = CombineOp::identity(), a3 = CombineOp::identity(),
                    a4 = CombineOp::identity(), a5 = CombineOp::identity(),
                    a6 = CombineOp::identity(), a7 = CombineOp::identity();
            std::size_t i = start;
            for (; i + 8 <= end; i += 8) {
                a0 = CombineOp::combine(a0, fn.eval(i + 0));
                a1 = CombineOp::combine(a1, fn.eval(i + 1));
                a2 = CombineOp::combine(a2, fn.eval(i + 2));
                a3 = CombineOp::combine(a3, fn.eval(i + 3));
                a4 = CombineOp::combine(a4, fn.eval(i + 4));
                a5 = CombineOp::combine(a5, fn.eval(i + 5));
                a6 = CombineOp::combine(a6, fn.eval(i + 6));
                a7 = CombineOp::combine(a7, fn.eval(i + 7));
            }
            for (; i < end; ++i) {
                a0 = CombineOp::combine(a0, fn.eval(i));
            }
            return CombineOp::combine(
                CombineOp::combine(CombineOp::combine(a0, a1), CombineOp::combine(a2, a3)),
                CombineOp::combine(CombineOp::combine(a4, a5), CombineOp::combine(a6, a7)));
        }

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        template<typename ResType, typename CombineOp, typename Transform>
        KEISAN_NOINLINE inline ResType reduce_parallel_omp(std::size_t n, const Transform& fn) {
            constexpr int MAX_OMP_THREADS = 128;
            struct alignas(64) PaddedAcc {
                ResType value = CombineOp::identity();
            };
            alignas(64) PaddedAcc partial_accs[MAX_OMP_THREADS];

            const int max_t = omp_get_max_threads();
            const int target_threads = (max_t < MAX_OMP_THREADS) ? max_t : MAX_OMP_THREADS;
            int actual_threads = 1;
            #pragma omp parallel num_threads(target_threads)
            {
                const int tid = omp_get_thread_num();
                const int nthreads = omp_get_num_threads();
                if (tid == 0) {
                    actual_threads = nthreads;
                }
                if (tid < MAX_OMP_THREADS) {
                    const std::size_t chunk = (n + static_cast<std::size_t>(nthreads) - 1) / static_cast<std::size_t>(nthreads);
                    const std::size_t start = static_cast<std::size_t>(tid) * chunk;
                    const std::size_t end = (start + chunk < n) ? (start + chunk) : n;
                    if (start < end) {
                        partial_accs[tid].value = reduce_fast_range<ResType, CombineOp>(fn, start, end);
                    }
                }
            }

            if (actual_threads > MAX_OMP_THREADS) actual_threads = MAX_OMP_THREADS;
            ResType total = CombineOp::identity();
            for (int t = 0; t < actual_threads; ++t) {
                total = CombineOp::combine(total, partial_accs[t].value);
            }
            return total;
        }
#endif

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        template<typename ResType, typename Transform>
        KEISAN_NOINLINE inline ResType reduce_parallel_compensated_omp(std::size_t n, const Transform& fn) {
            constexpr int MAX_OMP_THREADS = 128;
            struct alignas(64) PaddedAcc {
                NeumaierAcc<ResType> value{};
            };
            alignas(64) PaddedAcc partial_accs[MAX_OMP_THREADS];

            const int max_t = omp_get_max_threads();
            const int target_threads = (max_t < MAX_OMP_THREADS) ? max_t : MAX_OMP_THREADS;
            int actual_threads = 1;
            #pragma omp parallel num_threads(target_threads)
            {
                const int tid = omp_get_thread_num();
                const int nthreads = omp_get_num_threads();
                if (tid == 0) {
                    actual_threads = nthreads;
                }
                if (tid < MAX_OMP_THREADS) {
                    const std::size_t chunk = (n + static_cast<std::size_t>(nthreads) - 1) / static_cast<std::size_t>(nthreads);
                    const std::size_t start = static_cast<std::size_t>(tid) * chunk;
                    const std::size_t end = (start + chunk < n) ? (start + chunk) : n;
                    if (start < end) {
                        partial_accs[tid].value = neumaier_reduce_range<ResType>(fn, start, end);
                    }
                }
            }

            if (actual_threads > MAX_OMP_THREADS) actual_threads = MAX_OMP_THREADS;
            NeumaierAcc<ResType> total;
            for (int t = 0; t < actual_threads; ++t) {
                total.merge(partial_accs[t].value);
            }
            return total.result();
        }
#endif

        template<typename ResType, typename CombineOp, typename Transform>
        [[nodiscard]] constexpr ResType reduce_engine(std::size_t n, const Transform& fn, ReduceExecMode mode) {
            if (n == 0) return CombineOp::identity();
            if (mode == ReduceExecMode::REPRODUCIBLE) {
                return reduce_reproducible_impl<false, ResType, CombineOp>(n, fn);
            }
            if (mode == ReduceExecMode::PARALLEL_REPRODUCIBLE) {
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                if (!std::is_constant_evaluated() && n >= 131072) {
                    return reduce_reproducible_impl<true, ResType, CombineOp>(n, fn);
                }
#endif
                return reduce_reproducible_impl<false, ResType, CombineOp>(n, fn);
            }
            if constexpr (std::is_same_v<CombineOp, ReduceAdd<ResType>>) {
                if (mode == ReduceExecMode::COMPENSATED) {
                    return neumaier_reduce_range<ResType>(fn, 0, n).result();
                }
                if (mode == ReduceExecMode::PARALLEL_COMPENSATED) {
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                    if (!std::is_constant_evaluated() && n >= 131072) {
                        return reduce_parallel_compensated_omp<ResType>(n, fn);
                    }
#endif
                    return neumaier_reduce_range<ResType>(fn, 0, n).result();
                }
            }
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            if (!std::is_constant_evaluated() && mode == ReduceExecMode::PARALLEL && n >= 131072) {
                return reduce_parallel_omp<ResType, CombineOp>(n, fn);
            }
#endif
            return reduce_fast_range<ResType, CombineOp>(fn, 0, n);
        }
    } // namespace detail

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
#if defined(KEISAN_HAS_NEON)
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
        if constexpr (detail::is_complex_v<Val>) {
            ResType scale{0};
            for (std::size_t i = 0; i < n; ++i) {
                const auto v = op_ref[i];
                const ResType ar = static_cast<ResType>(std::abs(static_cast<ResType>(v.real())));
                const ResType ai = static_cast<ResType>(std::abs(static_cast<ResType>(v.imag())));
                const ResType m = (std::isnan(ar) || ar > ai) ? ar : ai;
                if (std::isnan(m) || m > scale) { scale = m; }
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
        } else {
            ResType scale{0};
            for (std::size_t i = 0; i < n; ++i) {
                const ResType av = static_cast<ResType>(std::abs(static_cast<ResType>(op_ref[i])));
                if (std::isnan(av) || av > scale) { scale = av; }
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
