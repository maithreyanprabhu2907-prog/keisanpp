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
#elif defined(_MSC_VER)
#pragma float_control(precise, on, push)
#pragma fp_contract(off)
#endif

    namespace detail {
        template<typename ValueT, typename Accessor>
        constexpr ValueT pairwise_tree_sum(Accessor&& acc, std::size_t start, std::size_t count) {
            if (count == 0) return ValueT{0};
            if (count == 1) return static_cast<ValueT>(acc(start));
            if (count == 2) return static_cast<ValueT>(acc(start)) + static_cast<ValueT>(acc(start + 1));
            const std::size_t mid = count / 2;
            return pairwise_tree_sum<ValueT>(acc, start, mid) +
                   pairwise_tree_sum<ValueT>(acc, start + mid, count - mid);
        }

        template<typename ValueT, typename BlockFunc>
        constexpr ValueT pairwise_tree_blocks(BlockFunc&& block_fn, std::size_t b_start, std::size_t b_count) {
            if (b_count == 0) return ValueT{0};
            if (b_count == 1) return block_fn(b_start);
            if (b_count == 2) return block_fn(b_start) + block_fn(b_start + 1);
            const std::size_t mid = b_count / 2;
            return pairwise_tree_blocks<ValueT>(block_fn, b_start, mid) +
                   pairwise_tree_blocks<ValueT>(block_fn, b_start + mid, b_count - mid);
        }
    } // namespace detail

    enum class ReductionPolicy {
        FAST,
        REPRODUCIBLE
    };

    // sum_reproducible: Blocked tree reduction guaranteeing bit-identical results across thread counts and bounded FP32 error
    template<VectorOperand OperandT>
    [[nodiscard]] constexpr auto sum_reproducible(const OperandT& expr) {
        decltype(auto) op = detail::as_operand_ref(expr);
        using value_type = std::remove_const_t<typename std::remove_cvref_t<decltype(op)>::value_type>;
        const std::size_t n = op.size();
        if (n == 0) return value_type{0};

        constexpr std::size_t BLOCK_SIZE = 512;
        const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

        auto block_fn = [&](std::size_t b) -> value_type {
            const std::size_t start = b * BLOCK_SIZE;
            const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
            return detail::pairwise_tree_sum<value_type>([&](std::size_t idx) {
                return op[idx];
            }, start, count);
        };

        return detail::pairwise_tree_blocks<value_type>(block_fn, 0, num_blocks);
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
        using ResType = std::common_type_t<
            typename std::remove_cvref_t<decltype(lhs_op)>::value_type,
            typename std::remove_cvref_t<decltype(rhs_op)>::value_type
        >;
        const std::size_t n = lhs.size();
        if (n == 0) return ResType{0};

        constexpr std::size_t BLOCK_SIZE = 512;
        const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;

        auto block_fn = [&](std::size_t b) -> ResType {
            const std::size_t start = b * BLOCK_SIZE;
            const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
            return detail::pairwise_tree_sum<ResType>([&](std::size_t idx) {
                return static_cast<ResType>(lhs_op[idx]) * static_cast<ResType>(rhs_op[idx]);
            }, start, count);
        };

        return detail::pairwise_tree_blocks<ResType>(block_fn, 0, num_blocks);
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

    namespace detail {
        template<typename ResType, typename Val, typename T>
        KEISAN_HOST_DEVICE_INLINE ResType abs_as_res(const T& x) noexcept {
            if constexpr (is_complex_v<Val>) {
                return static_cast<ResType>(std::abs(static_cast<Val>(x)));
            } else {
                return static_cast<ResType>(std::abs(static_cast<ResType>(x)));
            }
        }

        template<VectorOperand OperandT>
        [[nodiscard]] constexpr auto norm_l2_squared_reproducible(const OperandT& expr) {
            decltype(auto) op = as_operand_ref(expr);
            using Val = typename std::remove_cvref_t<decltype(op)>::value_type;
            using RealVal = typename real_of<Val>::type;
            using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
            const std::size_t n = op.size();
            if (n == 0) return ResType{0};

            constexpr std::size_t BLOCK_SIZE = 512;
            const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            auto block_fn = [&](std::size_t b) -> ResType {
                const std::size_t start = b * BLOCK_SIZE;
                const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                return pairwise_tree_sum<ResType>([&](std::size_t idx) {
                    return static_cast<ResType>(mag2(op[idx]));
                }, start, count);
            };
            return pairwise_tree_blocks<ResType>(block_fn, 0, num_blocks);
        }

        template<VectorOperand OperandT>
        [[nodiscard]] inline auto norm_l1_reproducible(const OperandT& expr) {
            decltype(auto) op = as_operand_ref(expr);
            using Val = std::remove_const_t<typename std::remove_cvref_t<decltype(op)>::value_type>;
            using RealVal = typename real_of<Val>::type;
            using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
            const std::size_t n = op.size();
            if (n == 0) return ResType{0};

            constexpr std::size_t BLOCK_SIZE = 512;
            const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            auto block_fn = [&](std::size_t b) -> ResType {
                const std::size_t start = b * BLOCK_SIZE;
                const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                return pairwise_tree_sum<ResType>([&](std::size_t idx) {
                    return abs_as_res<ResType, Val>(op[idx]);
                }, start, count);
            };
            return pairwise_tree_blocks<ResType>(block_fn, 0, num_blocks);
        }

        template<VectorOperand Lhs, VectorOperand Rhs>
        [[nodiscard]] constexpr auto dot_conj_reproducible(const Lhs& lhs, const Rhs& rhs) {
            KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot_conj");
            decltype(auto) lhs_op = as_operand_ref(lhs);
            decltype(auto) rhs_op = as_operand_ref(rhs);
            using ResType = std::common_type_t<
                typename std::remove_cvref_t<decltype(lhs_op)>::value_type,
                typename std::remove_cvref_t<decltype(rhs_op)>::value_type
            >;
            const std::size_t n = lhs.size();
            if (n == 0) return ResType{0};

            constexpr std::size_t BLOCK_SIZE = 512;
            const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            auto block_fn = [&](std::size_t b) -> ResType {
                const std::size_t start = b * BLOCK_SIZE;
                const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                return pairwise_tree_sum<ResType>([&](std::size_t idx) {
                    return static_cast<ResType>(conj_helper(lhs_op[idx])) * static_cast<ResType>(rhs_op[idx]);
                }, start, count);
            };
            return pairwise_tree_blocks<ResType>(block_fn, 0, num_blocks);
        }

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        // Exact tree-aligned parallel reproducible reduction: splits the exact binary tree
        // at depth <= 7 (<= 128 leaves), evaluates leaves in parallel, and replays the exact
        // same binary-tree parenthesization so results are bit-identical to pairwise_tree_blocks
        // for all n (including n > 65536).
        template<typename ValueT, typename BlockFunc>
        inline ValueT parallel_reproducible_reduce(std::size_t num_blocks, BlockFunc&& block_fn) {
            if (num_blocks == 0) return ValueT{0};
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
                ValueT value{0};
            };
            alignas(64) PaddedAcc leaf_vals[MAX_LEAVES];

            #pragma omp parallel for schedule(static)
            for (int k = 0; k < static_cast<int>(num_leaves); ++k) {
                leaf_vals[k].value = pairwise_tree_blocks<ValueT>(block_fn, ranges[k].start, ranges[k].count);
            }

            std::size_t cursor = 0;
            auto replay_tree = [&](auto& self, std::size_t b_count, std::size_t depth) -> ValueT {
                if (b_count <= 2 || depth >= MAX_DEPTH) {
                    return leaf_vals[cursor++].value;
                }
                const std::size_t mid = b_count / 2;
                return self(self, mid, depth + 1) + self(self, b_count - mid, depth + 1);
            };
            return replay_tree(replay_tree, num_blocks, 0);
        }
#endif
    } // namespace detail

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma float_control(pop)
#elif defined(_MSC_VER)
#pragma fp_contract(on)
#pragma float_control(pop)
#endif

    // sum: reduction with portable SIMD and dual-accumulator dependency breaking
    template<VectorOperand OperandT>
    [[nodiscard]] constexpr auto sum(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            return sum_reproducible(expr);
        }
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using value_type = std::remove_const_t<typename OpT::value_type>;
        const std::size_t n = op.size();
        if (n == 0) { return value_type{0}; }

        if constexpr (simd::is_supported_v<value_type>) {
            using V = simd::SimdVec<value_type>;
            if constexpr (detail::can_eval_simd_v<OpT, V>) {
                if (!std::is_constant_evaluated()) {
                    constexpr std::size_t W = V::width;
                    V acc0(value_type{0});
                    V acc1(value_type{0});
                    std::size_t i = 0;
                    for (; i + 2 * W <= n; i += 2 * W) {
                        acc0 += op.template eval_simd<V>(i);
                        acc1 += op.template eval_simd<V>(i + W);
                    }
                    for (; i + W <= n; i += W) {
                        acc0 += op.template eval_simd<V>(i);
                    }
                    value_type total = simd::reduce_add(acc0 + acc1);
                    for (; i < n; ++i) {
                        total += static_cast<value_type>(op[i]);
                    }
                    return total;
                }
            }
        }

        value_type a0{0}, a1{0}, a2{0}, a3{0}, a4{0}, a5{0}, a6{0}, a7{0};
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            a0 += static_cast<value_type>(op[i + 0]);
            a1 += static_cast<value_type>(op[i + 1]);
            a2 += static_cast<value_type>(op[i + 2]);
            a3 += static_cast<value_type>(op[i + 3]);
            a4 += static_cast<value_type>(op[i + 4]);
            a5 += static_cast<value_type>(op[i + 5]);
            a6 += static_cast<value_type>(op[i + 6]);
            a7 += static_cast<value_type>(op[i + 7]);
        }
        for (; i < n; ++i) {
            a0 += static_cast<value_type>(op[i]);
        }
        return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    }

    // dot: dot product with portable SIMD and dual-accumulator dependency breaking
    template<VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] constexpr auto dot(const Lhs& lhs, const Rhs& rhs, ReductionPolicy policy = ReductionPolicy::FAST) {
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            return dot_reproducible(lhs, rhs);
        }
        KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot product");
        decltype(auto) lhs_op = detail::as_operand_ref(lhs);
        decltype(auto) rhs_op = detail::as_operand_ref(rhs);
        using LhsOpT = std::remove_cvref_t<decltype(lhs_op)>;
        using RhsOpT = std::remove_cvref_t<decltype(rhs_op)>;
        using LhsVal = std::remove_const_t<typename LhsOpT::value_type>;
        using RhsVal = std::remove_const_t<typename RhsOpT::value_type>;
        using ResType = std::common_type_t<LhsVal, RhsVal>;
        const std::size_t n = lhs.size();
        if (n == 0) { return ResType{0}; }

        if constexpr (simd::is_supported_v<ResType>) {
            using V = simd::SimdVec<ResType>;
            if constexpr (detail::can_eval_simd_v<LhsOpT, V> &&
                          detail::can_eval_simd_v<RhsOpT, V>) {
                if (!std::is_constant_evaluated()) {
                    constexpr std::size_t W = V::width;
                    V acc0(ResType{0});
                    V acc1(ResType{0});
                    std::size_t i = 0;
                    for (; i + 2 * W <= n; i += 2 * W) {
                        acc0 += lhs_op.template eval_simd<V>(i) * rhs_op.template eval_simd<V>(i);
                        acc1 += lhs_op.template eval_simd<V>(i + W) * rhs_op.template eval_simd<V>(i + W);
                    }
                    for (; i + W <= n; i += W) {
                        acc0 += lhs_op.template eval_simd<V>(i) * rhs_op.template eval_simd<V>(i);
                    }
                    ResType total = simd::reduce_add(acc0 + acc1);
                    for (; i < n; ++i) {
                        total += static_cast<ResType>(lhs_op[i]) * static_cast<ResType>(rhs_op[i]);
                    }
                    return total;
                }
            }
        }

        ResType a0{0}, a1{0}, a2{0}, a3{0}, a4{0}, a5{0}, a6{0}, a7{0};
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            a0 += static_cast<ResType>(lhs_op[i + 0]) * static_cast<ResType>(rhs_op[i + 0]);
            a1 += static_cast<ResType>(lhs_op[i + 1]) * static_cast<ResType>(rhs_op[i + 1]);
            a2 += static_cast<ResType>(lhs_op[i + 2]) * static_cast<ResType>(rhs_op[i + 2]);
            a3 += static_cast<ResType>(lhs_op[i + 3]) * static_cast<ResType>(rhs_op[i + 3]);
            a4 += static_cast<ResType>(lhs_op[i + 4]) * static_cast<ResType>(rhs_op[i + 4]);
            a5 += static_cast<ResType>(lhs_op[i + 5]) * static_cast<ResType>(rhs_op[i + 5]);
            a6 += static_cast<ResType>(lhs_op[i + 6]) * static_cast<ResType>(rhs_op[i + 6]);
            a7 += static_cast<ResType>(lhs_op[i + 7]) * static_cast<ResType>(rhs_op[i + 7]);
        }
        for (; i < n; ++i) {
            a0 += static_cast<ResType>(lhs_op[i]) * static_cast<ResType>(rhs_op[i]);
        }
        return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    }

    // norm_l2_squared: squared L2 norm (single-pass, zero redundant evaluation)
    template<VectorOperand OperandT>
    [[nodiscard]] constexpr auto norm_l2_squared(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            return detail::norm_l2_squared_reproducible(expr);
        }
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using Val = typename OpT::value_type;
        using RealVal = typename real_of<Val>::type;
        using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        const std::size_t n = op.size();
        if (n == 0) { return ResType{0}; }

        if constexpr (!detail::is_complex_v<Val> && simd::is_supported_v<ResType>) {
            using V = simd::SimdVec<ResType>;
            if constexpr (detail::can_eval_simd_v<OpT, V>) {
                if (!std::is_constant_evaluated()) {
                    constexpr std::size_t W = V::width;
                    V acc0(ResType{0});
                    V acc1(ResType{0});
                    std::size_t i = 0;
                    for (; i + 2 * W <= n; i += 2 * W) {
                        const V v0 = op.template eval_simd<V>(i);
                        const V v1 = op.template eval_simd<V>(i + W);
                        acc0 += v0 * v0;
                        acc1 += v1 * v1;
                    }
                    for (; i + W <= n; i += W) {
                        const V v0 = op.template eval_simd<V>(i);
                        acc0 += v0 * v0;
                    }
                    ResType total = simd::reduce_add(acc0 + acc1);
                    for (; i < n; ++i) {
                        total += static_cast<ResType>(detail::mag2(op[i]));
                    }
                    return total;
                }
            }
        }

        ResType a0{0}, a1{0}, a2{0}, a3{0}, a4{0}, a5{0}, a6{0}, a7{0};
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            a0 += static_cast<ResType>(detail::mag2(op[i + 0]));
            a1 += static_cast<ResType>(detail::mag2(op[i + 1]));
            a2 += static_cast<ResType>(detail::mag2(op[i + 2]));
            a3 += static_cast<ResType>(detail::mag2(op[i + 3]));
            a4 += static_cast<ResType>(detail::mag2(op[i + 4]));
            a5 += static_cast<ResType>(detail::mag2(op[i + 5]));
            a6 += static_cast<ResType>(detail::mag2(op[i + 6]));
            a7 += static_cast<ResType>(detail::mag2(op[i + 7]));
        }
        for (; i < n; ++i) {
            a0 += static_cast<ResType>(detail::mag2(op[i]));
        }
        return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    }

    // norm_l2: Euclidean L2 norm (scaled to avoid overflow/underflow)
    template<VectorOperand OperandT>
    [[nodiscard]] inline auto norm_l2(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        decltype(auto) op_ref = detail::as_operand_ref(expr);
        using Val = std::remove_const_t<typename std::remove_cvref_t<decltype(op_ref)>::value_type>;
        using RealVal = typename real_of<Val>::type;
        using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        const std::size_t n = op_ref.size();
        if (n == 0) { return ResType{0}; }
        if constexpr (detail::is_complex_v<Val>) {
            ResType scale{0};
            for (std::size_t i = 0; i < n; ++i) {
                const auto v = op_ref[i];
                const ResType ar = static_cast<ResType>(std::abs(v.real()));
                const ResType ai = static_cast<ResType>(std::abs(v.imag()));
                const ResType m = ar > ai ? ar : ai;
                if (std::isnan(m) || m > scale) { scale = m; }
            }
            if (scale == ResType{0} || !std::isfinite(scale)) {
                return scale;
            }
            const ResType inv_scale = ResType{1} / scale;
            const bool use_div = !std::isfinite(inv_scale);
            if (policy == ReductionPolicy::REPRODUCIBLE) {
                constexpr std::size_t BLOCK_SIZE = 512;
                const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
                auto block_fn = [&](std::size_t b) -> ResType {
                    const std::size_t start = b * BLOCK_SIZE;
                    const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                    return detail::pairwise_tree_sum<ResType>([&](std::size_t idx) {
                        const auto v = op_ref[idx];
                        const ResType sr = use_div ? (static_cast<ResType>(v.real()) / scale) : (static_cast<ResType>(v.real()) * inv_scale);
                        const ResType si = use_div ? (static_cast<ResType>(v.imag()) / scale) : (static_cast<ResType>(v.imag()) * inv_scale);
                        return sr * sr + si * si;
                    }, start, count);
                };
                return scale * std::sqrt(detail::pairwise_tree_blocks<ResType>(block_fn, 0, num_blocks));
            }
            ResType sum_sq{0};
            for (std::size_t i = 0; i < n; ++i) {
                const auto v = op_ref[i];
                const ResType sr = use_div ? (static_cast<ResType>(v.real()) / scale) : (static_cast<ResType>(v.real()) * inv_scale);
                const ResType si = use_div ? (static_cast<ResType>(v.imag()) / scale) : (static_cast<ResType>(v.imag()) * inv_scale);
                sum_sq += sr * sr + si * si;
            }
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
            if (!std::isfinite(inv_scale)) {
                return scale * std::sqrt(static_cast<ResType>(norm_l2_squared(expr / scale, policy)));
            }
            return scale * std::sqrt(static_cast<ResType>(norm_l2_squared(expr * inv_scale, policy)));
        }
    }

    // norm: alias for norm_l2
    template<VectorOperand OperandT>
    [[nodiscard]] inline auto norm(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        return norm_l2(expr, policy);
    }

    // dot_conj: conjugate inner product for complex vectors (std::conj on lhs)
    template<VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] constexpr auto dot_conj(const Lhs& lhs, const Rhs& rhs, ReductionPolicy policy = ReductionPolicy::FAST) {
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            return detail::dot_conj_reproducible(lhs, rhs);
        }
        KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot_conj");
        decltype(auto) lhs_op = detail::as_operand_ref(lhs);
        decltype(auto) rhs_op = detail::as_operand_ref(rhs);
        using LhsOpT = std::remove_cvref_t<decltype(lhs_op)>;
        using RhsOpT = std::remove_cvref_t<decltype(rhs_op)>;
        using LhsVal = std::remove_const_t<typename LhsOpT::value_type>;
        using RhsVal = std::remove_const_t<typename RhsOpT::value_type>;
        using ResType = std::common_type_t<LhsVal, RhsVal>;
        const std::size_t n = lhs.size();
        if (n == 0) { return ResType{0}; }

        if constexpr (simd::is_supported_v<ResType>) {
            using V = simd::SimdVec<ResType>;
            if constexpr (detail::can_eval_simd_v<LhsOpT, V> &&
                          detail::can_eval_simd_v<RhsOpT, V>) {
                if (!std::is_constant_evaluated()) {
                    constexpr std::size_t W = V::width;
                    V acc0(ResType{0});
                    V acc1(ResType{0});
                    std::size_t i = 0;
                    for (; i + 2 * W <= n; i += 2 * W) {
                        acc0 += lhs_op.template eval_simd<V>(i) * rhs_op.template eval_simd<V>(i);
                        acc1 += lhs_op.template eval_simd<V>(i + W) * rhs_op.template eval_simd<V>(i + W);
                    }
                    for (; i + W <= n; i += W) {
                        acc0 += lhs_op.template eval_simd<V>(i) * rhs_op.template eval_simd<V>(i);
                    }
                    ResType total = simd::reduce_add(acc0 + acc1);
                    for (; i < n; ++i) {
                        total += static_cast<ResType>(detail::conj_helper(lhs_op[i])) * static_cast<ResType>(rhs_op[i]);
                    }
                    return total;
                }
            }
        }

        ResType a0{0}, a1{0}, a2{0}, a3{0}, a4{0}, a5{0}, a6{0}, a7{0};
        std::size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            a0 += static_cast<ResType>(detail::conj_helper(lhs_op[i + 0])) * static_cast<ResType>(rhs_op[i + 0]);
            a1 += static_cast<ResType>(detail::conj_helper(lhs_op[i + 1])) * static_cast<ResType>(rhs_op[i + 1]);
            a2 += static_cast<ResType>(detail::conj_helper(lhs_op[i + 2])) * static_cast<ResType>(rhs_op[i + 2]);
            a3 += static_cast<ResType>(detail::conj_helper(lhs_op[i + 3])) * static_cast<ResType>(rhs_op[i + 3]);
            a4 += static_cast<ResType>(detail::conj_helper(lhs_op[i + 4])) * static_cast<ResType>(rhs_op[i + 4]);
            a5 += static_cast<ResType>(detail::conj_helper(lhs_op[i + 5])) * static_cast<ResType>(rhs_op[i + 5]);
            a6 += static_cast<ResType>(detail::conj_helper(lhs_op[i + 6])) * static_cast<ResType>(rhs_op[i + 6]);
            a7 += static_cast<ResType>(detail::conj_helper(lhs_op[i + 7])) * static_cast<ResType>(rhs_op[i + 7]);
        }
        for (; i < n; ++i) {
            a0 += static_cast<ResType>(detail::conj_helper(lhs_op[i])) * static_cast<ResType>(rhs_op[i]);
        }
        return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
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
                    V vmin0(first);
                    V vmin1(first);
                    std::size_t i = 0;
                    for (; i + 2 * W <= n; i += 2 * W) {
                        const V v0 = op.template eval_simd<V>(i);
                        vmin0 = simd::select((v0 < vmin0) || (v0 != v0), v0, vmin0);
                        const V v1 = op.template eval_simd<V>(i + W);
                        vmin1 = simd::select((v1 < vmin1) || (v1 != v1), v1, vmin1);
                    }
                    for (; i + W <= n; i += W) {
                        const V v0 = op.template eval_simd<V>(i);
                        vmin0 = simd::select((v0 < vmin0) || (v0 != v0), v0, vmin0);
                    }
                    vmin0 = simd::select((vmin1 < vmin0) || (vmin1 != vmin1), vmin1, vmin0);
                    value_type res = first;
                    for (std::size_t k = 0; k < W; ++k) {
                        const value_type v = vmin0[k];
                        if (std::isnan(v) || v < res) { res = v; }
                    }
                    for (; i < n; ++i) {
                        const value_type v = static_cast<value_type>(op[i]);
                        if (std::isnan(v) || v < res) { res = v; }
                    }
                    return res;
                }
            }
        }
        value_type res = static_cast<value_type>(op[0]);
        for (std::size_t i = 1; i < n; ++i) {
            value_type val = static_cast<value_type>(op[i]);
            if constexpr (std::is_floating_point_v<value_type>) {
                if (std::isnan(val) || val < res) { res = val; }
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
                    V vmax0(first);
                    V vmax1(first);
                    std::size_t i = 0;
                    for (; i + 2 * W <= n; i += 2 * W) {
                        const V v0 = op.template eval_simd<V>(i);
                        vmax0 = simd::select((v0 > vmax0) || (v0 != v0), v0, vmax0);
                        const V v1 = op.template eval_simd<V>(i + W);
                        vmax1 = simd::select((v1 > vmax1) || (v1 != v1), v1, vmax1);
                    }
                    for (; i + W <= n; i += W) {
                        const V v0 = op.template eval_simd<V>(i);
                        vmax0 = simd::select((v0 > vmax0) || (v0 != v0), v0, vmax0);
                    }
                    vmax0 = simd::select((vmax1 > vmax0) || (vmax1 != vmax1), vmax1, vmax0);
                    value_type res = first;
                    for (std::size_t k = 0; k < W; ++k) {
                        const value_type v = vmax0[k];
                        if (std::isnan(v) || v > res) { res = v; }
                    }
                    for (; i < n; ++i) {
                        const value_type v = static_cast<value_type>(op[i]);
                        if (std::isnan(v) || v > res) { res = v; }
                    }
                    return res;
                }
            }
        }
        value_type res = static_cast<value_type>(op[0]);
        for (std::size_t i = 1; i < n; ++i) {
            value_type val = static_cast<value_type>(op[i]);
            if constexpr (std::is_floating_point_v<value_type>) {
                if (std::isnan(val) || val > res) { res = val; }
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
        const std::size_t n = op.size();
        if (n == 0) { return ResType{0}; }
        if constexpr (!detail::is_complex_v<Val> && std::is_floating_point_v<Val> && simd::is_supported_v<Val>) {
            using V = simd::SimdVec<Val>;
            if constexpr (detail::can_eval_simd_v<OpT, V>) {
                constexpr std::size_t W = V::width;
                V vmax0(Val{0});
                V vmax1(Val{0});
                std::size_t i = 0;
                for (; i + 2 * W <= n; i += 2 * W) {
                    const V a0 = simd::abs(op.template eval_simd<V>(i));
                    vmax0 = simd::select((a0 > vmax0) || (a0 != a0), a0, vmax0);
                    const V a1 = simd::abs(op.template eval_simd<V>(i + W));
                    vmax1 = simd::select((a1 > vmax1) || (a1 != a1), a1, vmax1);
                }
                for (; i + W <= n; i += W) {
                    const V a0 = simd::abs(op.template eval_simd<V>(i));
                    vmax0 = simd::select((a0 > vmax0) || (a0 != a0), a0, vmax0);
                }
                vmax0 = simd::select((vmax1 > vmax0) || (vmax1 != vmax1), vmax1, vmax0);
                Val res{0};
                for (std::size_t k = 0; k < W; ++k) {
                    const Val v = vmax0[k];
                    if (std::isnan(v) || v > res) { res = v; }
                }
                for (; i < n; ++i) {
                    const Val v = std::abs(static_cast<Val>(op[i]));
                    if (std::isnan(v) || v > res) { res = v; }
                }
                return res;
            }
        }
        ResType res{0};
        for (std::size_t i = 0; i < n; ++i) {
            const ResType val = detail::abs_as_res<ResType, Val>(op[i]);
            if (std::isnan(val) || val > res) { res = val; }
        }
        return res;
    }

    template<VectorOperand OperandT>
    [[nodiscard]] inline auto norm_l1(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            return detail::norm_l1_reproducible(expr);
        }
        decltype(auto) op = detail::as_operand_ref(expr);
        using OpT = std::remove_cvref_t<decltype(op)>;
        using Val = std::remove_const_t<typename OpT::value_type>;
        using RealVal = typename real_of<Val>::type;
        using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        const std::size_t n = op.size();
        if (n == 0) { return ResType{0}; }
        if constexpr (!detail::is_complex_v<Val> && std::is_floating_point_v<Val> && simd::is_supported_v<Val>) {
            using V = simd::SimdVec<Val>;
            if constexpr (detail::can_eval_simd_v<OpT, V>) {
                constexpr std::size_t W = V::width;
                V acc0(Val{0});
                V acc1(Val{0});
                std::size_t i = 0;
                for (; i + 2 * W <= n; i += 2 * W) {
                    acc0 += simd::abs(op.template eval_simd<V>(i));
                    acc1 += simd::abs(op.template eval_simd<V>(i + W));
                }
                for (; i + W <= n; i += W) {
                    acc0 += simd::abs(op.template eval_simd<V>(i));
                }
                Val total = simd::reduce_add(acc0 + acc1);
                for (; i < n; ++i) {
                    total += std::abs(static_cast<Val>(op[i]));
                }
                return total;
            }
        }
        ResType total{0};
        for (std::size_t i = 0; i < n; ++i) {
            total += detail::abs_as_res<ResType, Val>(op[i]);
        }
        return total;
    }

    // ============================================================================
    // Explicit Parallel Helpers (OpenMP-guarded)
    // ============================================================================

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
    namespace detail {
        template<typename T, typename Storage>
        KEISAN_NOINLINE inline void assign_par_omp_impl(T* KEISAN_RESTRICT p, std::size_t n, const Storage& storage) {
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
                            for (; i + W <= end; i += W) {
                                const V v = storage.template eval_simd<V>(i);
                                v.storeu(p + i);
                            }
                        }
                    }
                    for (; i < end; ++i) {
                        p[i] = static_cast<T>(storage[i]);
                    }
                }
            }
        }

        template<typename ResType, typename LhsOp, typename RhsOp>
        KEISAN_NOINLINE inline ResType dot_par_omp_impl(std::size_t n, const LhsOp& lhs_op, const RhsOp& rhs_op) {
            constexpr int MAX_OMP_THREADS = 128;
            struct alignas(64) PaddedAcc {
                ResType value{0};
            };
            alignas(64) PaddedAcc partial_sums[MAX_OMP_THREADS];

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
                        std::size_t i = start;
                        bool simd_done = false;
                        if constexpr (simd::is_supported_v<ResType>) {
                            using V = simd::SimdVec<ResType>;
                            if constexpr (detail::can_eval_simd_v<LhsOp, V> &&
                                          detail::can_eval_simd_v<RhsOp, V>) {
                                constexpr std::size_t W = V::width;
                                V acc0(ResType{0});
                                V acc1(ResType{0});
                                for (; i + 2 * W <= end; i += 2 * W) {
                                    acc0 += lhs_op.template eval_simd<V>(i) * rhs_op.template eval_simd<V>(i);
                                    acc1 += lhs_op.template eval_simd<V>(i + W) * rhs_op.template eval_simd<V>(i + W);
                                }
                                for (; i + W <= end; i += W) {
                                    acc0 += lhs_op.template eval_simd<V>(i) * rhs_op.template eval_simd<V>(i);
                                }
                                ResType local_sum = simd::reduce_add(acc0 + acc1);
                                for (; i < end; ++i) {
                                    local_sum += static_cast<ResType>(lhs_op[i]) * static_cast<ResType>(rhs_op[i]);
                                }
                                partial_sums[tid].value = local_sum;
                                simd_done = true;
                            }
                        }
                        if (!simd_done) {
                            ResType local_acc0{0}, local_acc1{0}, local_acc2{0}, local_acc3{0};
                            for (; i + 4 <= end; i += 4) {
                                local_acc0 += static_cast<ResType>(lhs_op[i + 0]) * static_cast<ResType>(rhs_op[i + 0]);
                                local_acc1 += static_cast<ResType>(lhs_op[i + 1]) * static_cast<ResType>(rhs_op[i + 1]);
                                local_acc2 += static_cast<ResType>(lhs_op[i + 2]) * static_cast<ResType>(rhs_op[i + 2]);
                                local_acc3 += static_cast<ResType>(lhs_op[i + 3]) * static_cast<ResType>(rhs_op[i + 3]);
                            }
                            ResType local_sum = (local_acc0 + local_acc1) + (local_acc2 + local_acc3);
                            for (; i < end; ++i) {
                                local_sum += static_cast<ResType>(lhs_op[i]) * static_cast<ResType>(rhs_op[i]);
                            }
                            partial_sums[tid].value = local_sum;
                        }
                    }
                }
            }

            if (actual_threads > MAX_OMP_THREADS) actual_threads = MAX_OMP_THREADS;
            ResType total{0};
            for (int t = 0; t < actual_threads; ++t) {
                total += partial_sums[t].value;
            }
            return total;
        }

        template<typename ValueT, typename OpStorage>
        KEISAN_NOINLINE inline ValueT sum_par_omp_impl(std::size_t n, const OpStorage& op) {
            constexpr int MAX_OMP_THREADS = 128;
            struct alignas(64) PaddedAcc {
                ValueT value{0};
            };
            alignas(64) PaddedAcc partial_sums[MAX_OMP_THREADS];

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
                        std::size_t i = start;
                        bool simd_done = false;
                        if constexpr (simd::is_supported_v<ValueT>) {
                            using V = simd::SimdVec<ValueT>;
                            if constexpr (detail::can_eval_simd_v<OpStorage, V>) {
                                constexpr std::size_t W = V::width;
                                V acc0(ValueT{0});
                                V acc1(ValueT{0});
                                for (; i + 2 * W <= end; i += 2 * W) {
                                    acc0 += op.template eval_simd<V>(i);
                                    acc1 += op.template eval_simd<V>(i + W);
                                }
                                for (; i + W <= end; i += W) {
                                    acc0 += op.template eval_simd<V>(i);
                                }
                                ValueT local_sum = simd::reduce_add(acc0 + acc1);
                                for (; i < end; ++i) {
                                    local_sum += static_cast<ValueT>(op[i]);
                                }
                                partial_sums[tid].value = local_sum;
                                simd_done = true;
                            }
                        }
                        if (!simd_done) {
                            ValueT local_acc0{0}, local_acc1{0}, local_acc2{0}, local_acc3{0};
                            for (; i + 4 <= end; i += 4) {
                                local_acc0 += static_cast<ValueT>(op[i + 0]);
                                local_acc1 += static_cast<ValueT>(op[i + 1]);
                                local_acc2 += static_cast<ValueT>(op[i + 2]);
                                local_acc3 += static_cast<ValueT>(op[i + 3]);
                            }
                            ValueT local_sum = (local_acc0 + local_acc1) + (local_acc2 + local_acc3);
                            for (; i < end; ++i) {
                                local_sum += static_cast<ValueT>(op[i]);
                            }
                            partial_sums[tid].value = local_sum;
                        }
                    }
                }
            }

            if (actual_threads > MAX_OMP_THREADS) actual_threads = MAX_OMP_THREADS;
            ValueT total{0};
            for (int t = 0; t < actual_threads; ++t) {
                total += partial_sums[t].value;
            }
            return total;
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
        const char* dst_begin = reinterpret_cast<const char*>(dst.data());
        const char* dst_end = dst_begin + (dst.size() > n ? dst.size() : n) * sizeof(T);
        if (detail::has_partial_overlap(storage, dst_begin, dst_end, sizeof(T))) {
            assign(dst, src);
            return;
        }
        dst.resize(n);
        if (n < 131072) {
            assign(dst, src);
            return;
        }

        T* KEISAN_RESTRICT p = dst.data();

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        if (n <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
            detail::assign_par_omp_impl(p, n, storage);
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
        if (detail::has_partial_overlap(storage, dst_begin, dst_end, sizeof(T))) {
            assign(dst, src);
            return;
        }
        if (n < 131072) {
            assign(dst, src);
            return;
        }

        T* KEISAN_RESTRICT p = dst.data();

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        if (n <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
            detail::assign_par_omp_impl(p, n, storage);
            return;
        }
#endif
        assign_into(p, n, src);
    }

    template<VectorOperand Lhs, VectorOperand Rhs>
    [[nodiscard]] inline auto dot_parallel(const Lhs& lhs, const Rhs& rhs, ReductionPolicy policy = ReductionPolicy::FAST) {
        KEISAN_CHECK_SIZE_EQ(lhs.size(), rhs.size(), "keisan: vector size mismatch in dot_parallel");
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        const std::size_t n = lhs.size();
        if (n < 131072) {
            return dot(lhs, rhs, policy);
        }
        decltype(auto) lhs_op = detail::as_operand_ref(lhs);
        decltype(auto) rhs_op = detail::as_operand_ref(rhs);
        using LhsVal = std::remove_const_t<typename std::remove_cvref_t<decltype(lhs_op)>::value_type>;
        using RhsVal = std::remove_const_t<typename std::remove_cvref_t<decltype(rhs_op)>::value_type>;
        using ResType = std::common_type_t<LhsVal, RhsVal>;
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            constexpr std::size_t BLOCK_SIZE = 512;
            const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            auto block_fn = [&](std::size_t b) -> ResType {
                const std::size_t start = b * BLOCK_SIZE;
                const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                return detail::pairwise_tree_sum<ResType>([&](std::size_t idx) {
                    return static_cast<ResType>(lhs_op[idx]) * static_cast<ResType>(rhs_op[idx]);
                }, start, count);
            };
            return detail::parallel_reproducible_reduce<ResType>(num_blocks, block_fn);
        }
        return detail::dot_par_omp_impl<ResType>(n, lhs_op, rhs_op);
#else
        return dot(lhs, rhs, policy);
#endif
    }

    template<VectorOperand OperandT>
    [[nodiscard]] inline auto sum_parallel(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        const std::size_t n = expr.size();
        if (n < 131072) {
            return sum(expr, policy);
        }
        decltype(auto) op = detail::as_operand_ref(expr);
        using value_type = std::remove_const_t<typename std::remove_cvref_t<decltype(op)>::value_type>;
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            constexpr std::size_t BLOCK_SIZE = 512;
            const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            auto block_fn = [&](std::size_t b) -> value_type {
                const std::size_t start = b * BLOCK_SIZE;
                const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                return detail::pairwise_tree_sum<value_type>([&](std::size_t idx) {
                    return op[idx];
                }, start, count);
            };
            return detail::parallel_reproducible_reduce<value_type>(num_blocks, block_fn);
        }
        return detail::sum_par_omp_impl<value_type>(n, op);
#else
        return sum(expr, policy);
#endif
    }

    template<VectorOperand OperandT>
    [[nodiscard]] inline auto norm_inf_parallel(const OperandT& expr) {
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        const std::size_t n = expr.size();
        if (n < 131072) {
            return norm_inf(expr);
        }
        decltype(auto) op = detail::as_operand_ref(expr);
        using Val = std::remove_const_t<typename std::remove_cvref_t<decltype(op)>::value_type>;
        using RealVal = typename real_of<Val>::type;
        using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        ResType global_max{0};
        #pragma omp parallel
        {
            ResType local_max{0};
            #pragma omp for schedule(static) nowait
            for (std::ptrdiff_t i_s = 0; i_s < static_cast<std::ptrdiff_t>(n); ++i_s) {
                const ResType val = detail::abs_as_res<ResType, Val>(op[static_cast<std::size_t>(i_s)]);
                if (std::isnan(val) || val > local_max) {
                    local_max = val;
                }
            }
            #pragma omp critical
            {
                if (std::isnan(local_max) || local_max > global_max) {
                    global_max = local_max;
                }
            }
        }
        return global_max;
#else
        return norm_inf(expr);
#endif
    }

    template<VectorOperand OperandT>
    [[nodiscard]] inline auto norm_l2_parallel(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        const std::size_t n = expr.size();
        if (n < 131072) {
            return norm_l2(expr, policy);
        }
        decltype(auto) op = detail::as_operand_ref(expr);
        using Val = std::remove_const_t<typename std::remove_cvref_t<decltype(op)>::value_type>;
        using RealVal = typename real_of<Val>::type;
        using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        const ResType scale = norm_inf_parallel(expr);
        if (scale == ResType{0} || !std::isfinite(scale)) {
            return scale;
        }
        const ResType inv_scale = ResType{1} / scale;
        const bool use_div = !std::isfinite(inv_scale);
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            constexpr std::size_t BLOCK_SIZE = 512;
            const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            auto block_fn = [&](std::size_t b) -> ResType {
                const std::size_t start = b * BLOCK_SIZE;
                const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                return detail::pairwise_tree_sum<ResType>([&](std::size_t idx) {
                    if constexpr (detail::is_complex_v<Val>) {
                        const Val v = static_cast<Val>(op[idx]);
                        const ResType re = use_div ? (static_cast<ResType>(v.real()) / scale) : (static_cast<ResType>(v.real()) * inv_scale);
                        const ResType im = use_div ? (static_cast<ResType>(v.imag()) / scale) : (static_cast<ResType>(v.imag()) * inv_scale);
                        return re * re + im * im;
                    } else {
                        const ResType v = use_div ? (static_cast<ResType>(op[idx]) / scale) : (static_cast<ResType>(op[idx]) * inv_scale);
                        return v * v;
                    }
                }, start, count);
            };
            return scale * std::sqrt(detail::parallel_reproducible_reduce<ResType>(num_blocks, block_fn));
        }
        ResType sum_sq{0};
        #pragma omp parallel
        {
            ResType local_sq{0};
            #pragma omp for schedule(static) nowait
            for (std::ptrdiff_t i_s = 0; i_s < static_cast<std::ptrdiff_t>(n); ++i_s) {
                const std::size_t i = static_cast<std::size_t>(i_s);
                if constexpr (detail::is_complex_v<Val>) {
                    const Val v = static_cast<Val>(op[i]);
                    const ResType re = use_div ? (static_cast<ResType>(v.real()) / scale) : (static_cast<ResType>(v.real()) * inv_scale);
                    const ResType im = use_div ? (static_cast<ResType>(v.imag()) / scale) : (static_cast<ResType>(v.imag()) * inv_scale);
                    local_sq += re * re + im * im;
                } else {
                    const ResType v = use_div ? (static_cast<ResType>(op[i]) / scale) : (static_cast<ResType>(op[i]) * inv_scale);
                    local_sq += v * v;
                }
            }
            #pragma omp atomic
            sum_sq += local_sq;
        }
        return scale * std::sqrt(sum_sq);
#else
        return norm_l2(expr, policy);
#endif
    }

    template<VectorOperand OperandT>
    [[nodiscard]] inline auto norm_l1_parallel(const OperandT& expr, ReductionPolicy policy = ReductionPolicy::FAST) {
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        const std::size_t n = expr.size();
        if (n < 131072) {
            return norm_l1(expr, policy);
        }
        decltype(auto) op = detail::as_operand_ref(expr);
        using Val = std::remove_const_t<typename std::remove_cvref_t<decltype(op)>::value_type>;
        using RealVal = typename real_of<Val>::type;
        using ResType = std::conditional_t<std::is_floating_point_v<RealVal>, RealVal, double>;
        if (policy == ReductionPolicy::REPRODUCIBLE) {
            constexpr std::size_t BLOCK_SIZE = 512;
            const std::size_t num_blocks = (n + BLOCK_SIZE - 1) / BLOCK_SIZE;
            auto block_fn = [&](std::size_t b) -> ResType {
                const std::size_t start = b * BLOCK_SIZE;
                const std::size_t count = (start + BLOCK_SIZE < n) ? BLOCK_SIZE : (n - start);
                return detail::pairwise_tree_sum<ResType>([&](std::size_t idx) {
                    return detail::abs_as_res<ResType, Val>(op[idx]);
                }, start, count);
            };
            return detail::parallel_reproducible_reduce<ResType>(num_blocks, block_fn);
        }
        ResType total{0};
        #pragma omp parallel
        {
            ResType local_sum{0};
            #pragma omp for schedule(static) nowait
            for (std::ptrdiff_t i_s = 0; i_s < static_cast<std::ptrdiff_t>(n); ++i_s) {
                local_sum += detail::abs_as_res<ResType, Val>(op[static_cast<std::size_t>(i_s)]);
            }
            #pragma omp atomic
            total += local_sum;
        }
        return total;
#else
        return norm_l1(expr, policy);
#endif
    }

} // namespace keisan
