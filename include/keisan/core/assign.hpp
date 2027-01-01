#pragma once

// keisan/core/assign.hpp - Shared overlap scratch helper and fused assign kernels

#include "aliasing.hpp"

#include <cstring>
#if !defined(__SYCL_DEVICE_ONLY__) && !defined(KEISAN_NO_EXCEPTIONS)
#include <charconv>
#endif

namespace keisan {

    namespace detail {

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

        template<typename T, typename S>
        consteval bool scalar_compound_uses_lane_type() noexcept {
            if constexpr (std::is_same_v<T, S>) {
                return true;
            } else if constexpr (std::is_arithmetic_v<T> && std::is_arithmetic_v<S>) {
                return std::is_same_v<std::common_type_t<T, S>, T>;
            } else {
                return false;
            }
        }

        template<typename S, typename V>
        struct can_eval_simd<ScalarVal<S>, V>
            : std::bool_constant<
                (std::is_arithmetic_v<S> && !std::is_same_v<S, bool> &&
                 (scalar_compound_uses_lane_type<typename V::value_type, S>() ||
                  is_complex_v<typename V::value_type>)) ||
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
                constexpr std::size_t vec_end = (EffectiveExtent / W) * W;
                std::size_t i = 0;
                for (; i < vec_end; i += W) {
                    store_vec(i, eval_vec(i));
                }
                for (; i < EffectiveExtent; ++i) {
                    dst[i] = static_cast<T>(storage[i]);
                }
            } else {
                std::size_t i = 0;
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

        template<typename StorageT>
        struct is_vec_ref : std::false_type {};

        template<typename Vec>
        struct is_vec_ref<VecRef<Vec>> : std::true_type {};

        template<typename StorageT>
        inline constexpr bool is_vec_ref_v = is_vec_ref<std::remove_cvref_t<StorageT>>::value;

        template<typename StorageT, typename T>
        inline constexpr bool is_same_type_trivially_copyable_vec_ref_v = []() consteval {
            if constexpr (is_vec_ref_v<StorageT> && std::is_trivially_copyable_v<T>) {
                return std::is_same_v<std::remove_cv_t<typename std::remove_cvref_t<StorageT>::value_type>, T>;
            } else {
                return false;
            }
        }();

        template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src, typename Scratch>
        KEISAN_HOST_DEVICE_INLINE void assign_fixed_extent_impl(T* dst, std::size_t count, const Src& src, Scratch&& scratch) {
            KEISAN_CHECK_SIZE_EQ(count, src.size(), "keisan: destination size mismatch in assign_into");
            if (count == 0) return;
            decltype(auto) storage = detail::as_operand_ref(src);
            using StorageT = std::remove_cvref_t<decltype(storage)>;
            constexpr std::size_t EffectiveExtent =
                (StaticExtent != std::dynamic_extent) ? StaticExtent : detail::static_extent_v<StorageT>;
#if !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (is_same_type_trivially_copyable_vec_ref_v<StorageT, T>) {
                (void)scratch;
                const std::size_t copy_count =
                    (EffectiveExtent != std::dynamic_extent) ? EffectiveExtent : count;
                if (dst != storage.data()) {
                    std::memmove(dst, storage.data(), copy_count * sizeof(T));
                }
                return;
            } else
#endif
            {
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
            if constexpr (!scalar_compound_uses_lane_type<T, S>()) {
                // Native compound assignment computes in the common type before converting back.
                KEISAN_PRAGMA_SIMD
                for (std::size_t i = 0; i < n; ++i) { fn(p[i], scalar); }
                return;
            } else {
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
        }

        template<bool DstAligned, bool SrcAligned, bool RestrictDst = false, typename T, typename StorageT, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_simd_loop(
            std::conditional_t<RestrictDst, T* KEISAN_RESTRICT, T*> p,
            std::size_t n,
            const StorageT& storage,
            CompoundFn fn) noexcept {
            using V = simd::SimdVec<T>;
            constexpr std::size_t W = V::width;
            constexpr std::size_t Unroll = evaluator_traits<StorageT>::unroll_hint;
            // Never read past the source view even when size checks are compiled out.
            if (storage.size() < n) { n = storage.size(); }
            if constexpr (RestrictDst) {
                detail::assert_expr_no_alias(storage, p, n * sizeof(T));
            }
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
            if constexpr (Unroll >= 4) {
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
            } else if constexpr (Unroll >= 2) {
                for (; i + 2 * W <= n; i += 2 * W) {
                    V va0 = load_p(i);
                    V va1 = load_p(i + W);
                    const V vb0 = eval_s(i);
                    const V vb1 = eval_s(i + W);
                    fn(va0, vb0);
                    fn(va1, vb1);
                    store_p(i, va0);
                    store_p(i + W, va1);
                }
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
            const std::size_t n = dst.size();
            for (std::size_t i = 0; i < n; ++i) {
                fn(dst[i], scalar);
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

        KEISAN_NOINLINE inline void throw_capacity_error(
            const char* ctx,
            std::size_t capacity,
            std::size_t required
        ) {
#if !defined(__SYCL_DEVICE_ONLY__) && !defined(KEISAN_NO_EXCEPTIONS)
            char buf[192];
            char* cur = buf;
            char* const end = buf + sizeof(buf) - 1;
            auto append_str = [&](const char* s) noexcept {
                while (s != nullptr && *s != '\0' && cur < end) {
                    *cur++ = *s++;
                }
            };
            auto append_size = [&](std::size_t v) noexcept {
                auto [ptr, ec] = std::to_chars(cur, end, v);
                if (ec == std::errc{}) {
                    cur = ptr;
                }
            };
            append_str("keisan: ");
            append_str(ctx);
            append_str(": destination capacity ");
            append_size(capacity);
            append_str(" < source size ");
            append_size(required);
            append_str("; call dst.reserve(");
            append_size(required);
            append_str(") first");
            *cur = '\0';
            throw std::length_error(buf);
#else
            (void)ctx;
            (void)capacity;
            (void)required;
            KEISAN_THROW_OR_ABORT(
                std::length_error,
                "keisan: destination capacity < source size; call dst.reserve(n) first"
            );
#endif
        }

        template<typename T, typename Alloc, VectorOperand Src>
        KEISAN_FORCE_INLINE void assign_zero_malloc(std::vector<T, Alloc>& dst, const Src& src) {
            const std::size_t n = src.size();
            if (dst.capacity() < n) [[unlikely]] {
                detail::throw_capacity_error("assign", dst.capacity(), n);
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
                detail::throw_capacity_error("assign(arena)", dst.capacity(), n);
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
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
                std::size_t span_bytes = 0;
                const bool ok = detail::strided_span_byte_size_checked(n, stride, sizeof(T), span_bytes);
                KEISAN_ASSERT_MSG(ok, "keisan: StridedSpan byte size overflow");
                detail::assert_expr_no_alias(storage, base, span_bytes);
#endif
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

        // ============================================================================
        // Explicit noalias fast paths (skip runtime overlap classification;
        // debug-only disjointness assertion via KEISAN_ASSERT_NO_ALIAS).
        // ============================================================================

        template<std::size_t StaticExtent = std::dynamic_extent, typename T, VectorOperand Src>
        KEISAN_HOST_DEVICE_INLINE void assign_fixed_extent_noalias_impl(T* dst, std::size_t count, const Src& src) {
            KEISAN_CHECK_SIZE_EQ(count, src.size(), "keisan: destination size mismatch in noalias assign");
            if (count == 0) return;
            decltype(auto) storage = detail::as_operand_ref(src);
            using StorageT = std::remove_cvref_t<decltype(storage)>;
            constexpr std::size_t EffectiveExtent =
                (StaticExtent != std::dynamic_extent) ? StaticExtent : detail::static_extent_v<StorageT>;
            const std::size_t loop_count =
                (EffectiveExtent != std::dynamic_extent) ? EffectiveExtent : count;
#if !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (is_same_type_trivially_copyable_vec_ref_v<StorageT, T>) {
                detail::assert_expr_no_alias(storage, dst, loop_count * sizeof(T));
                std::memcpy(dst, storage.data(), loop_count * sizeof(T));
                return;
            } else
#endif
            {
                if constexpr (simd::is_supported_v<T>) {
                    using V = simd::SimdVec<T>;
                    if constexpr (detail::can_eval_simd_v<StorageT, V>) {
                        dispatch_assign_simd<EffectiveExtent, true>(dst, count, storage);
                        return;
                    }
                }
                detail::assert_expr_no_alias(storage, dst, loop_count * sizeof(T));
                T* KEISAN_RESTRICT dst_r = dst;
                if constexpr (EffectiveExtent != std::dynamic_extent) {
                    KEISAN_PRAGMA_SIMD
                    for (std::size_t i = 0; i < EffectiveExtent; ++i) {
                        dst_r[i] = static_cast<T>(storage[i]);
                    }
                } else {
                    KEISAN_PRAGMA_SIMD
                    for (std::size_t i = 0; i < count; ++i) {
                        dst_r[i] = static_cast<T>(storage[i]);
                    }
                }
            }
        }

        template<typename T, typename Alloc, VectorOperand Src>
        KEISAN_FORCE_INLINE void assign_noalias(std::vector<T, Alloc>& dst, const Src& src) {
            const std::size_t n = src.size();
            if (dst.capacity() < n) [[unlikely]] {
                detail::throw_capacity_error("noalias assign", dst.capacity(), n);
                return;
            }
            if (n < dst.size()) {
                assign_fixed_extent_noalias_impl<std::dynamic_extent>(dst.data(), n, src);
                dst.resize(n);
            } else {
                dst.resize(n);
                assign_fixed_extent_noalias_impl<std::dynamic_extent>(dst.data(), n, src);
            }
        }

        template<typename T, std::size_t Extent, VectorOperand Src>
        KEISAN_HOST_DEVICE_INLINE void assign_noalias(std::span<T, Extent> dst, const Src& src) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: span size mismatch in noalias assignment");
            assign_fixed_extent_noalias_impl<Extent>(dst.data(), dst.size(), src);
        }

        template<typename T, std::size_t N, VectorOperand Src>
        KEISAN_HOST_DEVICE_INLINE void assign_noalias(std::array<T, N>& dst, const Src& src) {
            KEISAN_CHECK_SIZE_EQ(N, src.size(), "keisan: array size mismatch in noalias assignment");
            assign_fixed_extent_noalias_impl<N>(dst.data(), N, src);
        }

        template<typename T, VectorOperand Src>
            requires (!std::is_const_v<T>)
        KEISAN_HOST_DEVICE_INLINE void assign_noalias(StridedSpan<T> dst, const Src& src) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: StridedSpan size mismatch in noalias assignment");
            const std::size_t n = dst.size();
            if (n == 0) return;
            if (dst.stride() == 1) {
                assign_fixed_extent_noalias_impl<std::dynamic_extent>(dst.data(), n, src);
                return;
            }
            decltype(auto) storage = as_operand_ref(src);
            assign_strided_direct_impl<true, T>(dst.data(), n, dst.stride(), storage);
        }

        template<typename T, typename StorageT, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_ptr_noalias_storage(
            T* p,
            std::size_t n,
            const StorageT& storage,
            CompoundFn fn
        ) noexcept {
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                if constexpr (can_eval_simd_v<StorageT, V> &&
                              requires(V& va, const V& vb) { fn(va, vb); }) {
                    dispatch_apply_vec_inplace_simd<true>(p, n, storage, fn);
                    return;
                }
            }
            detail::assert_expr_no_alias(storage, p, n * sizeof(T));
            T* KEISAN_RESTRICT p_r = p;
            KEISAN_PRAGMA_SIMD
            for (std::size_t i = 0; i < n; ++i) {
                fn(p_r[i], static_cast<T>(storage[i]));
            }
        }

        template<typename T, VectorOperand Src, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_ptr_noalias(
            T* p,
            std::size_t n,
            const Src& src,
            CompoundFn fn
        ) noexcept {
            if (n == 0) return;
            decltype(auto) storage = as_operand_ref(src);
            apply_vec_inplace_ptr_noalias_storage(p, n, storage, fn);
        }

        template<typename T, typename Alloc, VectorOperand Src, typename CompoundFn>
        KEISAN_FORCE_INLINE void apply_vec_inplace_noalias(std::vector<T, Alloc>& dst, const Src& src, CompoundFn fn) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: vector size mismatch in noalias compound assignment");
            apply_vec_inplace_ptr_noalias(dst.data(), dst.size(), src, fn);
        }

        template<typename T, std::size_t Extent, VectorOperand Src, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_noalias(std::span<T, Extent> dst, const Src& src, CompoundFn fn) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: span size mismatch in noalias compound assignment");
            apply_vec_inplace_ptr_noalias(dst.data(), dst.size(), src, fn);
        }

        template<typename T, std::size_t N, VectorOperand Src, typename CompoundFn>
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_noalias(std::array<T, N>& dst, const Src& src, CompoundFn fn) {
            KEISAN_CHECK_SIZE_EQ(N, src.size(), "keisan: array size mismatch in noalias compound assignment");
            apply_vec_inplace_ptr_noalias(dst.data(), N, src, fn);
        }

        template<typename T, VectorOperand Src, typename CompoundFn>
            requires (!std::is_const_v<T>)
        KEISAN_HOST_DEVICE_INLINE void apply_vec_inplace_noalias(StridedSpan<T> dst, const Src& src, CompoundFn fn) {
            KEISAN_CHECK_SIZE_EQ(dst.size(), src.size(), "keisan: StridedSpan size mismatch in noalias compound assignment");
            const std::size_t n = dst.size();
            if (n == 0) return;
            decltype(auto) storage = as_operand_ref(src);
            if (dst.stride() == 1) {
                apply_vec_inplace_ptr_noalias_storage(dst.data(), n, storage, fn);
                return;
            }
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t span_bytes = 0;
            const bool ok = detail::strided_span_byte_size_checked(n, dst.stride(), sizeof(T), span_bytes);
            KEISAN_ASSERT_MSG(ok, "keisan: StridedSpan byte size overflow");
            detail::assert_expr_no_alias(storage, dst.data(), span_bytes);
#endif
            T* KEISAN_RESTRICT p = dst.data();
            const std::size_t s = dst.stride();
            for (std::size_t i = 0; i < n; ++i) {
                fn(p[i * s], static_cast<T>(storage[i]));
            }
        }

    } // namespace detail

} // namespace keisan
