#pragma once

// keisan/reduce/kernels.hpp - Reduction engines, Neumaier compensated & tree kernels

#include "../kcore.hpp"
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
#elif defined(__clang__) || defined(_MSC_VER)
#pragma float_control(precise, on, push)
#endif

    namespace detail {
        template<typename T, bool NeedsPad = (sizeof(T) % 64 != 0)>
        struct alignas(64) CacheLinePadded {
            T value{};
            unsigned char pad[64 - (sizeof(T) % 64)]{};
        };

        template<typename T>
        struct alignas(64) CacheLinePadded<T, false> {
            T value{};
        };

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
                if constexpr (std::is_unsigned_v<ResType>) {
                    if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
                        if (x < T{0}) {
                            using U = std::make_unsigned_t<T>;
                            return static_cast<ResType>(static_cast<U>(U{0} - static_cast<U>(x)));
                        }
                    } else if constexpr (std::is_floating_point_v<T>) {
                        return static_cast<ResType>(std::abs(x));
                    }
                    return static_cast<ResType>(x);
                } else {
                    return static_cast<ResType>(std::abs(static_cast<ResType>(x)));
                }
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
                    using RealVal = typename real_of<Val>::type;
                    const ResType ar = abs_as_res<ResType, RealVal>(v.real());
                    const ResType ai = abs_as_res<ResType, RealVal>(v.imag());
                    return ReduceMaxNan<ResType>::combine(ar, ai);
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

            CacheLinePadded<ValueT> leaf_vals[MAX_LEAVES]{};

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
#elif defined(__clang__) || defined(_MSC_VER)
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
            CacheLinePadded<ResType> partial_accs[MAX_OMP_THREADS]{};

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
                    } else {
                        partial_accs[tid].value = CombineOp::identity();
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
            CacheLinePadded<NeumaierAcc<ResType>> partial_accs[MAX_OMP_THREADS]{};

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

} // namespace keisan
