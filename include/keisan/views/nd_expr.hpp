#pragma once

// keisan/views/nd_expr.hpp
// TriviallyCopyable / SYCL-compatible lazy N-D expression AST, NumPy-rule broadcasting,
// evaluator traits, alias-safe and noalias destination assignment for TensorViewND<T, Rank>,
// and direct (non-lazy) strided assignment for DynTensorView<T>.

#include "tensor_view_nd.hpp"
#include "../kcore.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace keisan {

    namespace detail {

        struct NDExprBase {};

        template<typename T>
        struct is_tensor_view_nd : std::false_type {};

        template<typename T, std::size_t Rank>
        struct is_tensor_view_nd<TensorViewND<T, Rank>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_tensor_view_nd_v = is_tensor_view_nd<std::remove_cvref_t<T>>::value;

        template<typename T>
        inline constexpr bool is_nd_expr_v = std::is_base_of_v<NDExprBase, std::remove_cvref_t<T>>;

        // Forward declarations
        template<typename T, std::size_t Rank>
        struct NDViewRef;

        template<Scalar S>
        struct NDScalarVal;

        template<typename Op, typename Arg>
        struct NDUnaryExpr;

        template<typename Op, typename Lhs, typename Rhs>
        struct NDBinExpr;

        template<typename Op, typename A, typename B, typename C>
        struct NDTernaryExpr;

        template<typename T>
        inline constexpr bool is_nd_scalar_v = false;

        template<typename S>
        inline constexpr bool is_nd_scalar_v<NDScalarVal<S>> = true;

        template<typename T>
        inline constexpr bool is_nd_view_ref_v = false;

        template<typename T, std::size_t Rank>
        inline constexpr bool is_nd_view_ref_v<NDViewRef<T, Rank>> = true;

        template<typename T>
        struct nd_rank_of : std::integral_constant<std::size_t, 0> {};

        template<typename T, std::size_t Rank>
        struct nd_rank_of<TensorViewND<T, Rank>> : std::integral_constant<std::size_t, Rank> {};

        template<typename T>
            requires requires { T::rank_v; }
        struct nd_rank_of<T> : std::integral_constant<std::size_t, T::rank_v> {};

        template<typename T>
        inline constexpr std::size_t nd_rank_v = nd_rank_of<std::remove_cvref_t<T>>::value;

        [[nodiscard]] constexpr std::size_t max_nd_rank2(std::size_t a, std::size_t b) noexcept {
            return (a > b) ? a : b;
        }

        [[nodiscard]] constexpr std::size_t max_nd_rank3(std::size_t a, std::size_t b, std::size_t c) noexcept {
            return max_nd_rank2(max_nd_rank2(a, b), c);
        }

        // Shared SIMD functor dispatch helpers (reusing core/ops.hpp functors)
        template<typename Op, typename V>
        [[nodiscard]] KEISAN_FORCE_INLINE V nd_apply_unary_simd(const Op& op, const V& v) noexcept {
            if constexpr (std::is_same_v<Op, OpAbs>) {
                return simd::abs(v);
            } else {
                return op(v);
            }
        }

        template<typename Op, typename V>
        [[nodiscard]] KEISAN_FORCE_INLINE V nd_apply_bin_simd(const Op& op, const V& l, const V& r) noexcept {
            if constexpr (std::is_same_v<Op, OpMin>) {
                return simd::select(l < r, l, r);
            } else if constexpr (std::is_same_v<Op, OpMax>) {
                return simd::select(l > r, l, r);
            } else {
                return op(l, r);
            }
        }

        template<typename Op, typename V>
        [[nodiscard]] KEISAN_FORCE_INLINE V nd_apply_ternary_simd(
            const Op& op, const V& a, const V& b, const V& c
        ) noexcept {
            if constexpr (std::is_same_v<Op, OpClamp>) {
#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
                return simd::min(simd::max(a, b), c);
#else
                return simd::select(a < b, b, simd::select(a > c, c, a));
#endif
            } else if constexpr (std::is_same_v<Op, OpFma>) {
                return simd::fma(a, b, c);
            } else {
                return op(a, b, c);
            }
        }

        // Broadcast shape computation helper for binary N-D expressions
        template<std::size_t RankA, std::size_t RankB, std::size_t OutRank>
        [[nodiscard]] constexpr bool compute_binary_nd_shape(
            const std::array<std::size_t, RankA>& shape_a,
            const std::array<std::size_t, RankB>& shape_b,
            std::array<std::size_t, OutRank>& out_shape,
            std::size_t& out_numel
        ) noexcept {
            return compute_nd_common_broadcast_shape_checked(
                std::span<const std::size_t>(shape_a),
                std::span<const std::size_t>(shape_b),
                std::span<std::size_t>(out_shape),
                out_numel
            ) == ViewCheckStatus::ok;
        }

        template<typename Op, typename Lhs, typename Rhs>
        constexpr ViewCheckStatus compute_nd_bin_shape_checked(
            const Lhs& lhs,
            const Rhs& rhs,
            std::array<std::size_t, max_nd_rank2(Lhs::rank_v, Rhs::rank_v)>& out_shape,
            std::size_t& out_numel
        ) noexcept {
            if constexpr (is_nd_scalar_v<Lhs>) {
                out_shape = rhs.shape();
                out_numel = rhs.size();
                return ViewCheckStatus::ok;
            } else if constexpr (is_nd_scalar_v<Rhs>) {
                out_shape = lhs.shape();
                out_numel = lhs.size();
                return ViewCheckStatus::ok;
            } else {
                return compute_nd_common_broadcast_shape_checked(
                    std::span<const std::size_t>(lhs.shape()),
                    std::span<const std::size_t>(rhs.shape()),
                    std::span<std::size_t>(out_shape),
                    out_numel
                );
            }
        }

        template<typename A, typename B, typename C, std::size_t OutRank>
        constexpr ViewCheckStatus compute_nd_ternary_shape_checked(
            const A& a,
            const B& b,
            const C& c,
            std::array<std::size_t, OutRank>& out_shape,
            std::size_t& out_numel
        ) noexcept {
            constexpr bool sa = is_nd_scalar_v<A>;
            constexpr bool sb = is_nd_scalar_v<B>;
            constexpr bool sc = is_nd_scalar_v<C>;
            if constexpr (!sa && sb && sc) {
                out_shape = a.shape();
                out_numel = a.size();
                return ViewCheckStatus::ok;
            } else if constexpr (sa && !sb && sc) {
                out_shape = b.shape();
                out_numel = b.size();
                return ViewCheckStatus::ok;
            } else if constexpr (sa && sb && !sc) {
                out_shape = c.shape();
                out_numel = c.size();
                return ViewCheckStatus::ok;
            } else if constexpr (!sa && !sb && sc) {
                return compute_nd_common_broadcast_shape_checked(
                    std::span<const std::size_t>(a.shape()),
                    std::span<const std::size_t>(b.shape()),
                    std::span<std::size_t>(out_shape),
                    out_numel
                );
            } else if constexpr (!sa && sb && !sc) {
                return compute_nd_common_broadcast_shape_checked(
                    std::span<const std::size_t>(a.shape()),
                    std::span<const std::size_t>(c.shape()),
                    std::span<std::size_t>(out_shape),
                    out_numel
                );
            } else if constexpr (sa && !sb && !sc) {
                return compute_nd_common_broadcast_shape_checked(
                    std::span<const std::size_t>(b.shape()),
                    std::span<const std::size_t>(c.shape()),
                    std::span<std::size_t>(out_shape),
                    out_numel
                );
            } else {
                constexpr std::size_t AB = max_nd_rank2(A::rank_v, B::rank_v);
                std::array<std::size_t, AB> tmp_ab{};
                std::size_t tmp_n = 0;
                const ViewCheckStatus st1 = compute_nd_common_broadcast_shape_checked(
                    std::span<const std::size_t>(a.shape()),
                    std::span<const std::size_t>(b.shape()),
                    std::span<std::size_t>(tmp_ab),
                    tmp_n
                );
                if (st1 != ViewCheckStatus::ok) {
                    return st1;
                }
                return compute_nd_common_broadcast_shape_checked(
                    std::span<const std::size_t>(tmp_ab),
                    std::span<const std::size_t>(c.shape()),
                    std::span<std::size_t>(out_shape),
                    out_numel
                );
            }
        }

        // TriviallyCopyable non-owning leaf wrapping TensorViewND<T, Rank> (stores const T*).
        // Strides on extent-1 axes are canonicalized to 0 so broadcast indexing is branchless.
        template<typename T, std::size_t Rank>
        struct NDViewRef : NDExprBase {
            using value_type = std::remove_cv_t<T>;
            static constexpr std::size_t rank_v = Rank;

            const value_type* data_ = nullptr;
            std::array<std::size_t, Rank> shape_{};
            std::array<std::ptrdiff_t, Rank> strides_{};
            std::size_t numel_ = 0;

            constexpr NDViewRef() noexcept = default;
            constexpr NDViewRef(const NDViewRef&) noexcept = default;
            constexpr NDViewRef(NDViewRef&&) noexcept = default;
            constexpr NDViewRef& operator=(const NDViewRef&) noexcept = default;
            constexpr NDViewRef& operator=(NDViewRef&&) noexcept = default;
            ~NDViewRef() = default;

            template<typename U>
                requires (std::is_same_v<std::remove_cv_t<U>, value_type>)
            KEISAN_HOST_DEVICE_INLINE explicit constexpr NDViewRef(const TensorViewND<U, Rank>& view) noexcept
                : data_(view.data()), shape_(view.shape()), numel_(view.size()) {
                for (std::size_t d = 0; d < Rank; ++d) {
                    strides_[d] = (shape_[d] == 1) ? std::ptrdiff_t{0} : view.stride(d);
                }
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr const value_type* data() const noexcept { return data_; }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr const std::array<std::size_t, Rank>& shape() const noexcept { return shape_; }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr const std::array<std::ptrdiff_t, Rank>& strides() const noexcept { return strides_; }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t size() const noexcept { return numel_; }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t extent(std::size_t axis) const noexcept { return shape_[axis]; }

            template<std::size_t OutRank>
                requires (OutRank >= Rank)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_contiguous_for(
                const std::array<std::size_t, OutRank>& target_shape
            ) const noexcept {
                if constexpr (Rank != OutRank) {
                    return false;
                } else {
                    return shape_ == target_shape &&
                           check_nd_row_major_contiguous(
                               std::span<const std::size_t>(shape_),
                               std::span<const std::ptrdiff_t>(strides_)
                           ) == ViewCheckStatus::ok;
                }
            }

            template<std::size_t OutRank>
                requires (OutRank >= Rank)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool has_simd_inner_for(
                const std::array<std::size_t, OutRank>& target_shape
            ) const noexcept {
                if constexpr (Rank == 0) {
                    return true;
                } else {
                    static_assert(OutRank >= 1);
                    constexpr std::size_t last = Rank - 1;
                    return (shape_[last] == 1) ||
                           (strides_[last] == 1 && shape_[last] == target_shape[OutRank - 1]);
                }
            }

            template<std::size_t OutRank>
                requires (OutRank >= Rank)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type eval_at(
                const std::array<std::size_t, OutRank>& idx
            ) const noexcept {
                constexpr std::size_t lead = OutRank - Rank;
                std::size_t off = 0;
                for (std::size_t d = 0; d < Rank; ++d) {
                    off += idx[lead + d] * static_cast<std::size_t>(strides_[d]);
                }
                return data_[static_cast<std::ptrdiff_t>(off)];
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type at(
                const std::array<std::size_t, Rank>& idx
            ) const noexcept {
                return eval_at<Rank>(idx);
            }

            template<typename... Indices>
                requires (sizeof...(Indices) == Rank && (std::is_convertible_v<Indices, std::size_t> && ...))
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type operator()(Indices... indices) const noexcept {
                return eval_at<Rank>(std::array<std::size_t, Rank>{static_cast<std::size_t>(indices)...});
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_flat(std::size_t flat_idx) const noexcept {
                return V::loadu(data_ + flat_idx);
            }

            template<typename V, std::size_t OutRank>
                requires (OutRank >= Rank)
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_row_simd_at(
                const std::array<std::size_t, OutRank>& outer_idx,
                std::size_t inner_j
            ) const noexcept {
                if constexpr (Rank == 0) {
                    return V(static_cast<typename V::value_type>(data_[0]));
                } else {
                    constexpr std::size_t lead = OutRank - Rank;
                    std::size_t off = 0;
                    for (std::size_t d = 0; d + 1 < Rank; ++d) {
                        off += outer_idx[lead + d] * static_cast<std::size_t>(strides_[d]);
                    }
                    const value_type* row_ptr = data_ + static_cast<std::ptrdiff_t>(off);
                    if (shape_[Rank - 1] == 1) {
                        return V(static_cast<typename V::value_type>(row_ptr[0]));
                    }
                    return V::loadu(row_ptr + inner_j);
                }
            }
        };

        template<Scalar S>
        struct NDScalarVal : NDExprBase {
            using value_type = std::remove_cvref_t<S>;
            static constexpr std::size_t rank_v = 0;

            value_type val{};

            constexpr NDScalarVal() noexcept = default;
            constexpr NDScalarVal(const NDScalarVal&) noexcept = default;
            constexpr NDScalarVal(NDScalarVal&&) noexcept = default;
            constexpr NDScalarVal& operator=(const NDScalarVal&) noexcept = default;
            constexpr NDScalarVal& operator=(NDScalarVal&&) noexcept = default;
            ~NDScalarVal() = default;

            KEISAN_HOST_DEVICE_INLINE explicit constexpr NDScalarVal(value_type s) noexcept : val(s) {}

            template<std::size_t OutRank>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_contiguous_for(
                const std::array<std::size_t, OutRank>&
            ) const noexcept {
                return true;
            }

            template<std::size_t OutRank>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool has_simd_inner_for(
                const std::array<std::size_t, OutRank>&
            ) const noexcept {
                return true;
            }

            template<std::size_t OutRank>
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type eval_at(
                const std::array<std::size_t, OutRank>&
            ) const noexcept {
                return val;
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_flat(std::size_t) const noexcept {
                return V(static_cast<typename V::value_type>(val));
            }

            template<typename V, std::size_t OutRank>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_row_simd_at(
                const std::array<std::size_t, OutRank>&,
                std::size_t
            ) const noexcept {
                return V(static_cast<typename V::value_type>(val));
            }
        };

        template<typename T>
        struct NDOperandStorage;

        template<typename T, std::size_t Rank>
        struct NDOperandStorage<TensorViewND<T, Rank>> {
            using type = NDViewRef<std::remove_const_t<T>, Rank>;
        };

        template<Scalar S>
        struct NDOperandStorage<S> {
            using type = NDScalarVal<std::remove_cvref_t<S>>;
        };

        template<typename Expr>
            requires is_nd_expr_v<Expr>
        struct NDOperandStorage<Expr> {
            using type = std::remove_cvref_t<Expr>;
        };

        template<typename T>
        using nd_operand_storage_t = typename NDOperandStorage<std::remove_cvref_t<T>>::type;

        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto make_nd_operand(const T& x) noexcept {
            if constexpr (is_tensor_view_nd_v<T>) {
                return nd_operand_storage_t<T>(x);
            } else if constexpr (Scalar<T>) {
                return NDScalarVal<std::remove_cvref_t<T>>(x);
            } else {
                return x;
            }
        }

        // Unary N-D Expression (TriviallyCopyable when Op and Arg are TriviallyCopyable)
        template<typename Op, typename Arg>
        struct NDUnaryExpr : NDExprBase {
            using value_type = std::remove_cvref_t<decltype(std::declval<Op>()(
                std::declval<typename Arg::value_type>()
            ))>;
            static constexpr std::size_t rank_v = Arg::rank_v;

            Op op;
            Arg operand;

            KEISAN_HOST_DEVICE_INLINE constexpr NDUnaryExpr(Op o, Arg arg) noexcept
                : op(o), operand(std::move(arg)) {}

            constexpr NDUnaryExpr(const NDUnaryExpr&) = default;
            constexpr NDUnaryExpr(NDUnaryExpr&&) noexcept = default;
            constexpr NDUnaryExpr& operator=(const NDUnaryExpr&) = default;
            constexpr NDUnaryExpr& operator=(NDUnaryExpr&&) noexcept = default;
            ~NDUnaryExpr() = default;

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr const std::array<std::size_t, rank_v>& shape() const noexcept {
                return operand.shape();
            }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t size() const noexcept {
                return operand.size();
            }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t extent(std::size_t axis) const noexcept {
                return operand.extent(axis);
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_contiguous_for(
                const std::array<std::size_t, OutRank>& target_shape
            ) const noexcept {
                return operand.template is_contiguous_for<OutRank>(target_shape);
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_contiguous() const noexcept {
                return is_contiguous_for<rank_v>(shape());
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool has_simd_inner_for(
                const std::array<std::size_t, OutRank>& target_shape
            ) const noexcept {
                return operand.template has_simd_inner_for<OutRank>(target_shape);
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type eval_at(
                const std::array<std::size_t, OutRank>& idx
            ) const noexcept {
                return static_cast<value_type>(op(operand.template eval_at<OutRank>(idx)));
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type at(
                const std::array<std::size_t, rank_v>& idx
            ) const noexcept {
                return eval_at<rank_v>(idx);
            }

            template<typename... Indices>
                requires (sizeof...(Indices) == rank_v && (std::is_convertible_v<Indices, std::size_t> && ...))
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type operator()(Indices... indices) const noexcept {
                return eval_at<rank_v>(std::array<std::size_t, rank_v>{static_cast<std::size_t>(indices)...});
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_flat(std::size_t flat_idx) const noexcept {
                return nd_apply_unary_simd(op, operand.template eval_simd_flat<V>(flat_idx));
            }

            template<typename V, std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_row_simd_at(
                const std::array<std::size_t, OutRank>& outer_idx,
                std::size_t inner_j
            ) const noexcept {
                return nd_apply_unary_simd(op, operand.template eval_row_simd_at<V, OutRank>(outer_idx, inner_j));
            }
        };

        // Binary N-D Expression with automatic NumPy broadcasting (TriviallyCopyable)
        template<typename Op, typename Lhs, typename Rhs>
        struct NDBinExpr : NDExprBase {
            using value_type = std::remove_cvref_t<decltype(std::declval<Op>()(
                std::declval<typename Lhs::value_type>(),
                std::declval<typename Rhs::value_type>()
            ))>;
            static constexpr std::size_t rank_v = max_nd_rank2(Lhs::rank_v, Rhs::rank_v);

            Op op;
            Lhs lhs;
            Rhs rhs;
            std::array<std::size_t, rank_v> shape_{};
            std::size_t numel_ = 0;

            KEISAN_HOST_DEVICE_INLINE constexpr NDBinExpr(Op o, Lhs l, Rhs r)
                : op(o), lhs(std::move(l)), rhs(std::move(r)) {
                const ViewCheckStatus st = compute_nd_bin_shape_checked<Op>(lhs, rhs, shape_, numel_);
                if (st != ViewCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
                    report_nd_view_error(st, "keisan: N-D binary expression broadcast shape mismatch or overflow");
#endif
                    shape_ = {};
                    numel_ = 0;
                }
            }

            constexpr NDBinExpr(const NDBinExpr&) = default;
            constexpr NDBinExpr(NDBinExpr&&) noexcept = default;
            constexpr NDBinExpr& operator=(const NDBinExpr&) = default;
            constexpr NDBinExpr& operator=(NDBinExpr&&) noexcept = default;
            ~NDBinExpr() = default;

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr const std::array<std::size_t, rank_v>& shape() const noexcept {
                return shape_;
            }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t size() const noexcept {
                return numel_;
            }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t extent(std::size_t axis) const noexcept {
                return shape_[axis];
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_contiguous_for(
                const std::array<std::size_t, OutRank>& target_shape
            ) const noexcept {
                return lhs.template is_contiguous_for<OutRank>(target_shape) &&
                       rhs.template is_contiguous_for<OutRank>(target_shape);
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_contiguous() const noexcept {
                return is_contiguous_for<rank_v>(shape_);
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool has_simd_inner_for(
                const std::array<std::size_t, OutRank>& target_shape
            ) const noexcept {
                return lhs.template has_simd_inner_for<OutRank>(target_shape) &&
                       rhs.template has_simd_inner_for<OutRank>(target_shape);
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type eval_at(
                const std::array<std::size_t, OutRank>& idx
            ) const noexcept {
                return static_cast<value_type>(
                    op(lhs.template eval_at<OutRank>(idx), rhs.template eval_at<OutRank>(idx))
                );
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type at(
                const std::array<std::size_t, rank_v>& idx
            ) const noexcept {
                return eval_at<rank_v>(idx);
            }

            template<typename... Indices>
                requires (sizeof...(Indices) == rank_v && (std::is_convertible_v<Indices, std::size_t> && ...))
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type operator()(Indices... indices) const noexcept {
                return eval_at<rank_v>(std::array<std::size_t, rank_v>{static_cast<std::size_t>(indices)...});
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_flat(std::size_t flat_idx) const noexcept {
                return nd_apply_bin_simd(
                    op,
                    lhs.template eval_simd_flat<V>(flat_idx),
                    rhs.template eval_simd_flat<V>(flat_idx)
                );
            }

            template<typename V, std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_row_simd_at(
                const std::array<std::size_t, OutRank>& outer_idx,
                std::size_t inner_j
            ) const noexcept {
                return nd_apply_bin_simd(
                    op,
                    lhs.template eval_row_simd_at<V, OutRank>(outer_idx, inner_j),
                    rhs.template eval_row_simd_at<V, OutRank>(outer_idx, inner_j)
                );
            }
        };

        // Ternary N-D Expression with automatic NumPy broadcasting (TriviallyCopyable)
        template<typename Op, typename A, typename B, typename C>
        struct NDTernaryExpr : NDExprBase {
            using value_type = std::remove_cvref_t<decltype(std::declval<Op>()(
                std::declval<typename A::value_type>(),
                std::declval<typename B::value_type>(),
                std::declval<typename C::value_type>()
            ))>;
            static constexpr std::size_t rank_v = max_nd_rank3(A::rank_v, B::rank_v, C::rank_v);

            Op op;
            A a;
            B b;
            C c;
            std::array<std::size_t, rank_v> shape_{};
            std::size_t numel_ = 0;

            KEISAN_HOST_DEVICE_INLINE constexpr NDTernaryExpr(Op o, A arg_a, B arg_b, C arg_c)
                : op(o), a(std::move(arg_a)), b(std::move(arg_b)), c(std::move(arg_c)) {
                const ViewCheckStatus st = compute_nd_ternary_shape_checked(a, b, c, shape_, numel_);
                if (st != ViewCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
                    report_nd_view_error(st, "keisan: N-D ternary expression broadcast shape mismatch or overflow");
#endif
                    shape_ = {};
                    numel_ = 0;
                }
            }

            constexpr NDTernaryExpr(const NDTernaryExpr&) = default;
            constexpr NDTernaryExpr(NDTernaryExpr&&) noexcept = default;
            constexpr NDTernaryExpr& operator=(const NDTernaryExpr&) = default;
            constexpr NDTernaryExpr& operator=(NDTernaryExpr&&) noexcept = default;
            ~NDTernaryExpr() = default;

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr const std::array<std::size_t, rank_v>& shape() const noexcept {
                return shape_;
            }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t size() const noexcept {
                return numel_;
            }
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr std::size_t extent(std::size_t axis) const noexcept {
                return shape_[axis];
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_contiguous_for(
                const std::array<std::size_t, OutRank>& target_shape
            ) const noexcept {
                return a.template is_contiguous_for<OutRank>(target_shape) &&
                       b.template is_contiguous_for<OutRank>(target_shape) &&
                       c.template is_contiguous_for<OutRank>(target_shape);
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool is_contiguous() const noexcept {
                return is_contiguous_for<rank_v>(shape_);
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool has_simd_inner_for(
                const std::array<std::size_t, OutRank>& target_shape
            ) const noexcept {
                return a.template has_simd_inner_for<OutRank>(target_shape) &&
                       b.template has_simd_inner_for<OutRank>(target_shape) &&
                       c.template has_simd_inner_for<OutRank>(target_shape);
            }

            template<std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type eval_at(
                const std::array<std::size_t, OutRank>& idx
            ) const noexcept {
                return static_cast<value_type>(op(
                    a.template eval_at<OutRank>(idx),
                    b.template eval_at<OutRank>(idx),
                    c.template eval_at<OutRank>(idx)
                ));
            }

            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type at(
                const std::array<std::size_t, rank_v>& idx
            ) const noexcept {
                return eval_at<rank_v>(idx);
            }

            template<typename... Indices>
                requires (sizeof...(Indices) == rank_v && (std::is_convertible_v<Indices, std::size_t> && ...))
            [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr value_type operator()(Indices... indices) const noexcept {
                return eval_at<rank_v>(std::array<std::size_t, rank_v>{static_cast<std::size_t>(indices)...});
            }

            template<typename V>
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_simd_flat(std::size_t flat_idx) const noexcept {
                return nd_apply_ternary_simd(
                    op,
                    a.template eval_simd_flat<V>(flat_idx),
                    b.template eval_simd_flat<V>(flat_idx),
                    c.template eval_simd_flat<V>(flat_idx)
                );
            }

            template<typename V, std::size_t OutRank>
                requires (OutRank >= rank_v)
            [[nodiscard]] KEISAN_FORCE_INLINE V eval_row_simd_at(
                const std::array<std::size_t, OutRank>& outer_idx,
                std::size_t inner_j
            ) const noexcept {
                return nd_apply_ternary_simd(
                    op,
                    a.template eval_row_simd_at<V, OutRank>(outer_idx, inner_j),
                    b.template eval_row_simd_at<V, OutRank>(outer_idx, inner_j),
                    c.template eval_row_simd_at<V, OutRank>(outer_idx, inner_j)
                );
            }
        };

        // Compile-time SIMD vectorization eligibility for N-D AST nodes
        template<typename Expr, typename V>
        struct can_eval_nd_simd : std::false_type {};

        template<typename Expr, typename V>
        inline constexpr bool can_eval_nd_simd_v =
            simd::is_supported_v<typename V::value_type> &&
            can_eval_nd_simd<std::remove_cvref_t<Expr>, V>::value;

        template<typename T, std::size_t Rank, typename V>
        struct can_eval_nd_simd<NDViewRef<T, Rank>, V>
            : std::bool_constant<std::is_same_v<std::remove_cv_t<T>, typename V::value_type>> {};

        template<typename S, typename V>
        struct can_eval_nd_simd<NDScalarVal<S>, V>
            : std::bool_constant<
                (std::is_arithmetic_v<S> && !std::is_same_v<S, bool>) ||
                (is_complex_v<typename V::value_type> && is_complex_v<S>)
            > {};

        template<typename Op, typename Arg, typename V>
        struct can_eval_nd_simd<NDUnaryExpr<Op, Arg>, V>
            : std::bool_constant<can_eval_nd_simd<std::remove_cvref_t<Arg>, V>::value && unary_op_supports_simd<Op, V>()> {};

        template<typename Op, typename Lhs, typename Rhs, typename V>
        struct can_eval_nd_simd<NDBinExpr<Op, Lhs, Rhs>, V>
            : std::bool_constant<
                can_eval_nd_simd<std::remove_cvref_t<Lhs>, V>::value &&
                can_eval_nd_simd<std::remove_cvref_t<Rhs>, V>::value &&
                bin_op_supports_simd<Op, V>()
            > {};

        template<typename Op, typename A, typename B, typename C, typename V>
        struct can_eval_nd_simd<NDTernaryExpr<Op, A, B, C>, V>
            : std::bool_constant<
                can_eval_nd_simd<std::remove_cvref_t<A>, V>::value &&
                can_eval_nd_simd<std::remove_cvref_t<B>, V>::value &&
                can_eval_nd_simd<std::remove_cvref_t<C>, V>::value &&
                ternary_op_supports_simd<Op, V>()
            > {};

        // Evaluator traits specializations for N-D views & AST nodes
        template<typename T, std::size_t Rank>
        struct eval_traits_impl<TensorViewND<T, Rank>> {
            static constexpr std::size_t rank_v = Rank;
            static constexpr bool is_contiguous = false;
            static constexpr bool has_unit_inner_stride = false;
            static constexpr std::size_t alignment = alignof(std::remove_cv_t<T>);
            static constexpr std::size_t cost_hint = 2;
            static constexpr std::size_t unroll_hint = 1;
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<TensorViewND<T, Rank>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<TensorViewND<T, Rank>>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        template<typename T, std::size_t Rank>
        struct eval_traits_impl<NDViewRef<T, Rank>> : eval_traits_impl<TensorViewND<T, Rank>> {};

        template<Scalar S>
        struct eval_traits_impl<NDScalarVal<S>> {
            static constexpr std::size_t rank_v = 0;
            static constexpr bool is_contiguous = true;
            static constexpr bool has_unit_inner_stride = true;
            static constexpr std::size_t alignment = 0;
            static constexpr std::size_t cost_hint = 0;
            static constexpr std::size_t unroll_hint = 4;
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<NDScalarVal<S>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<NDScalarVal<S>>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        template<typename Op, typename Arg>
        struct eval_traits_impl<NDUnaryExpr<Op, Arg>> {
            using AT = eval_traits_impl<std::remove_cvref_t<Arg>>;
            static constexpr std::size_t rank_v = NDUnaryExpr<Op, Arg>::rank_v;
            static constexpr bool is_contiguous = AT::is_contiguous;
            static constexpr bool has_unit_inner_stride = AT::has_unit_inner_stride;
            static constexpr std::size_t alignment = AT::alignment;
            static constexpr std::size_t cost_hint = AT::cost_hint + unary_op_cost_hint<Op>();
            static constexpr std::size_t unroll_hint = compute_eval_unroll(is_contiguous, has_unit_inner_stride, cost_hint);
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<NDUnaryExpr<Op, Arg>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<NDUnaryExpr<Op, Arg>>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        template<typename Op, typename Lhs, typename Rhs>
        struct eval_traits_impl<NDBinExpr<Op, Lhs, Rhs>> {
            using LT = eval_traits_impl<std::remove_cvref_t<Lhs>>;
            using RT = eval_traits_impl<std::remove_cvref_t<Rhs>>;
            static constexpr std::size_t rank_v = NDBinExpr<Op, Lhs, Rhs>::rank_v;
            static constexpr bool is_contiguous = LT::is_contiguous && RT::is_contiguous;
            static constexpr bool has_unit_inner_stride = LT::has_unit_inner_stride && RT::has_unit_inner_stride;
            static constexpr std::size_t alignment = combine_eval_alignment(LT::alignment, RT::alignment);
            static constexpr std::size_t cost_hint = LT::cost_hint + RT::cost_hint + bin_op_cost_hint<Op>();
            static constexpr std::size_t unroll_hint = compute_eval_unroll(is_contiguous, has_unit_inner_stride, cost_hint);
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<NDBinExpr<Op, Lhs, Rhs>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<NDBinExpr<Op, Lhs, Rhs>>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        template<typename Op, typename A, typename B, typename C>
        struct eval_traits_impl<NDTernaryExpr<Op, A, B, C>> {
            using AT = eval_traits_impl<std::remove_cvref_t<A>>;
            using BT = eval_traits_impl<std::remove_cvref_t<B>>;
            using CT = eval_traits_impl<std::remove_cvref_t<C>>;
            static constexpr std::size_t rank_v = NDTernaryExpr<Op, A, B, C>::rank_v;
            static constexpr bool is_contiguous = AT::is_contiguous && BT::is_contiguous && CT::is_contiguous;
            static constexpr bool has_unit_inner_stride =
                AT::has_unit_inner_stride && BT::has_unit_inner_stride && CT::has_unit_inner_stride;
            static constexpr std::size_t alignment =
                combine_eval_alignment(combine_eval_alignment(AT::alignment, BT::alignment), CT::alignment);
            static constexpr std::size_t cost_hint =
                AT::cost_hint + BT::cost_hint + CT::cost_hint + ternary_op_cost_hint<Op>();
            static constexpr std::size_t unroll_hint = compute_eval_unroll(is_contiguous, has_unit_inner_stride, cost_hint);
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<NDTernaryExpr<Op, A, B, C>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<NDTernaryExpr<Op, A, B, C>>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        // AST factory helpers
        template<typename Op, typename Arg>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto make_nd_unary_expr(Op op, const Arg& arg) {
            return NDUnaryExpr<Op, nd_operand_storage_t<Arg>>(op, make_nd_operand(arg));
        }

        template<typename Op, typename L, typename R>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto make_nd_bin_expr(Op op, const L& l, const R& r) {
            return NDBinExpr<Op, nd_operand_storage_t<L>, nd_operand_storage_t<R>>(
                op, make_nd_operand(l), make_nd_operand(r)
            );
        }

        template<typename Op, typename A, typename B, typename C>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr auto make_nd_ternary_expr(
            Op op, const A& a, const B& b, const C& c
        ) {
            return NDTernaryExpr<Op, nd_operand_storage_t<A>, nd_operand_storage_t<B>, nd_operand_storage_t<C>>(
                op, make_nd_operand(a), make_nd_operand(b), make_nd_operand(c)
            );
        }

        // ====================================================================
        // N-D Overlap Classification & Debug Alias Assertions
        // ====================================================================

        template<typename S, typename DstT, std::size_t DstRank>
        KEISAN_HOST_DEVICE_INLINE constexpr OverlapKind nd_classify_overlap(
            const NDScalarVal<S>&,
            const NDAliasRange&,
            const TensorViewND<DstT, DstRank>&,
            bool
        ) noexcept {
            return OverlapKind::None;
        }

        template<typename SrcT, std::size_t SrcRank, typename DstT, std::size_t DstRank>
        KEISAN_HOST_DEVICE_INLINE OverlapKind nd_classify_overlap(
            const NDViewRef<SrcT, SrcRank>& src,
            const NDAliasRange& dst_range,
            const TensorViewND<DstT, DstRank>& dst,
            bool dst_has_zero_multi
        ) noexcept {
            NDAliasRange src_range{};
            const ViewCheckStatus st = compute_nd_alias_range_checked(
                reinterpret_cast<std::uintptr_t>(src.data_),
                std::span<const std::size_t>(src.shape_),
                std::span<const std::ptrdiff_t>(src.strides_),
                sizeof(std::remove_cv_t<SrcT>),
                src_range
            );
            if (st != ViewCheckStatus::ok) {
                return OverlapKind::Partial;
            }
            const AliasPreconditionStatus dj = check_disjoint_range(
                dst_range.begin, dst_range.bytes, src_range.begin, src_range.bytes
            );
            if (dj == AliasPreconditionStatus::ok) {
                return OverlapKind::None;
            }
            if (dj == AliasPreconditionStatus::overflow) {
                return OverlapKind::Partial;
            }
            if constexpr (SrcRank == DstRank) {
                if (!dst_has_zero_multi &&
                    !has_nd_zero_stride_on_multi_extent(
                        std::span<const std::size_t>(src.shape_),
                        std::span<const std::ptrdiff_t>(src.strides_)
                    ) &&
                    static_cast<const void*>(src.data_) == static_cast<const void*>(dst.data()) &&
                    sizeof(std::remove_cv_t<SrcT>) == sizeof(std::remove_cv_t<DstT>) &&
                    src.shape_ == dst.shape() &&
                    src.strides_ == dst.strides()) {
                    return OverlapKind::Exact;
                }
            }
            return OverlapKind::Partial;
        }

        template<typename Op, typename Arg, typename DstT, std::size_t DstRank>
        KEISAN_HOST_DEVICE_INLINE OverlapKind nd_classify_overlap(
            const NDUnaryExpr<Op, Arg>& expr,
            const NDAliasRange& dst_range,
            const TensorViewND<DstT, DstRank>& dst,
            bool dst_has_zero_multi
        ) noexcept {
            return nd_classify_overlap(expr.operand, dst_range, dst, dst_has_zero_multi);
        }

        template<typename Op, typename L, typename R, typename DstT, std::size_t DstRank>
        KEISAN_HOST_DEVICE_INLINE OverlapKind nd_classify_overlap(
            const NDBinExpr<Op, L, R>& expr,
            const NDAliasRange& dst_range,
            const TensorViewND<DstT, DstRank>& dst,
            bool dst_has_zero_multi
        ) noexcept {
            const OverlapKind lk = nd_classify_overlap(expr.lhs, dst_range, dst, dst_has_zero_multi);
            if (lk == OverlapKind::Partial) return OverlapKind::Partial;
            return combine_overlap(lk, nd_classify_overlap(expr.rhs, dst_range, dst, dst_has_zero_multi));
        }

        template<typename Op, typename A, typename B, typename C, typename DstT, std::size_t DstRank>
        KEISAN_HOST_DEVICE_INLINE OverlapKind nd_classify_overlap(
            const NDTernaryExpr<Op, A, B, C>& expr,
            const NDAliasRange& dst_range,
            const TensorViewND<DstT, DstRank>& dst,
            bool dst_has_zero_multi
        ) noexcept {
            const OverlapKind ak = nd_classify_overlap(expr.a, dst_range, dst, dst_has_zero_multi);
            if (ak == OverlapKind::Partial) return OverlapKind::Partial;
            const OverlapKind bk = combine_overlap(ak, nd_classify_overlap(expr.b, dst_range, dst, dst_has_zero_multi));
            if (bk == OverlapKind::Partial) return OverlapKind::Partial;
            return combine_overlap(bk, nd_classify_overlap(expr.c, dst_range, dst, dst_has_zero_multi));
        }

        template<typename S>
        KEISAN_HOST_DEVICE_INLINE constexpr void nd_assert_expr_no_alias(
            const NDScalarVal<S>&, const NDAliasRange&
        ) noexcept {}

        template<typename SrcT, std::size_t SrcRank>
        KEISAN_HOST_DEVICE_INLINE void nd_assert_expr_no_alias(
            const NDViewRef<SrcT, SrcRank>& src, const NDAliasRange& dst_range
        ) noexcept {
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            NDAliasRange src_range{};
            const ViewCheckStatus st = compute_nd_alias_range_checked(
                reinterpret_cast<std::uintptr_t>(src.data_),
                std::span<const std::size_t>(src.shape_),
                std::span<const std::ptrdiff_t>(src.strides_),
                sizeof(std::remove_cv_t<SrcT>),
                src_range
            );
            KEISAN_ASSERT_MSG(st == ViewCheckStatus::ok, "keisan: NDViewRef alias byte range overflow");
            KEISAN_ASSERT_NO_ALIAS(
                reinterpret_cast<const void*>(dst_range.begin), dst_range.bytes,
                reinterpret_cast<const void*>(src_range.begin), src_range.bytes
            );
#else
            (void)src;
            (void)dst_range;
#endif
        }

        template<typename Op, typename Arg>
        KEISAN_HOST_DEVICE_INLINE void nd_assert_expr_no_alias(
            const NDUnaryExpr<Op, Arg>& expr, const NDAliasRange& dst_range
        ) noexcept {
            nd_assert_expr_no_alias(expr.operand, dst_range);
        }

        template<typename Op, typename L, typename R>
        KEISAN_HOST_DEVICE_INLINE void nd_assert_expr_no_alias(
            const NDBinExpr<Op, L, R>& expr, const NDAliasRange& dst_range
        ) noexcept {
            nd_assert_expr_no_alias(expr.lhs, dst_range);
            nd_assert_expr_no_alias(expr.rhs, dst_range);
        }

        template<typename Op, typename A, typename B, typename C>
        KEISAN_HOST_DEVICE_INLINE void nd_assert_expr_no_alias(
            const NDTernaryExpr<Op, A, B, C>& expr, const NDAliasRange& dst_range
        ) noexcept {
            nd_assert_expr_no_alias(expr.a, dst_range);
            nd_assert_expr_no_alias(expr.b, dst_range);
            nd_assert_expr_no_alias(expr.c, dst_range);
        }

        // ====================================================================
        // N-D Evaluation Loops (flat SIMD, inner-axis SIMD, arbitrary scalar)
        // ====================================================================

        template<bool RestrictDst, typename T, std::size_t Rank, typename StorageT>
#if defined(__GNUC__) && !defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
        // Keep the full-tensor flat SIMD loop out-of-line on GCC so it does not clone
        // unreachable unrolled branches into small fixed-size callers (-Warray-bounds).
        KEISAN_NOINLINE
#endif
        KEISAN_HOST_DEVICE inline void assign_nd_flat_simd_loop(
            std::conditional_t<RestrictDst, T* KEISAN_RESTRICT, T*> dst,
            std::size_t count,
            const std::array<std::size_t, Rank>& shape,
            const StorageT& storage
        ) noexcept {
            using V = simd::SimdVec<T>;
            constexpr std::size_t W = V::width;
            // Runtime contiguity is already verified by assign_nd_direct_impl; keep
            // eval_traits_impl<TensorViewND>::is_contiguous = false (may be strided)
            // and derive the unroll factor from cost_hint so 4x/2x unrolling is reachable.
            constexpr std::size_t Unroll = compute_eval_unroll(true, true, evaluator_traits<StorageT>::cost_hint);
            std::size_t i = 0;
            if constexpr (Unroll >= 4) {
                for (; i + 4 * W <= count; i += 4 * W) {
                    const V v0 = storage.template eval_simd_flat<V>(i);
                    const V v1 = storage.template eval_simd_flat<V>(i + W);
                    const V v2 = storage.template eval_simd_flat<V>(i + 2 * W);
                    const V v3 = storage.template eval_simd_flat<V>(i + 3 * W);
                    v0.storeu(dst + i);
                    v1.storeu(dst + i + W);
                    v2.storeu(dst + i + 2 * W);
                    v3.storeu(dst + i + 3 * W);
                }
            } else if constexpr (Unroll >= 2) {
                for (; i + 2 * W <= count; i += 2 * W) {
                    const V v0 = storage.template eval_simd_flat<V>(i);
                    const V v1 = storage.template eval_simd_flat<V>(i + W);
                    v0.storeu(dst + i);
                    v1.storeu(dst + i + W);
                }
            }
            for (; i + W <= count; i += W) {
                storage.template eval_simd_flat<V>(i).storeu(dst + i);
            }
            if constexpr (Rank >= 1) {
                for (; i < count; ++i) {
                    std::array<std::size_t, Rank> idx{};
                    std::size_t rem = i;
                    for (std::size_t ri = Rank; ri > 0; --ri) {
                        const std::size_t d = ri - 1;
                        idx[d] = rem % shape[d];
                        rem /= shape[d];
                    }
                    dst[i] = static_cast<T>(storage.template eval_at<Rank>(idx));
                }
            } else {
                (void)shape;
            }
        }

        template<bool RestrictDst, typename T, std::size_t Rank, typename StorageT>
        KEISAN_HOST_DEVICE inline void assign_nd_inner_simd_loop(
            std::conditional_t<RestrictDst, T* KEISAN_RESTRICT, T*> dst_row,
            std::size_t inner_len,
            const std::array<std::size_t, Rank>& outer_idx,
            const StorageT& storage
        ) noexcept {
            using V = simd::SimdVec<T>;
            constexpr std::size_t W = V::width;
            std::size_t j = 0;
            for (; j + W <= inner_len; j += W) {
                storage.template eval_row_simd_at<V, Rank>(outer_idx, j).storeu(dst_row + j);
            }
            if constexpr (Rank >= 1) {
                std::array<std::size_t, Rank> idx = outer_idx;
                for (; j < inner_len; ++j) {
                    idx[Rank - 1] = j;
                    dst_row[j] = static_cast<T>(storage.template eval_at<Rank>(idx));
                }
            }
        }

        template<std::size_t Rank, typename Fn>
        KEISAN_HOST_DEVICE_INLINE void for_each_nd_index(
            const std::array<std::size_t, Rank>& shape,
            Fn&& fn
        ) noexcept {
            if constexpr (Rank == 0) {
                fn(std::array<std::size_t, 0>{});
            } else {
                for (std::size_t ext : shape) {
                    if (ext == 0) return;
                }
                std::array<std::size_t, Rank> idx{};
                for (;;) {
                    fn(idx);
                    std::size_t axis = Rank;
                    while (axis > 0) {
                        --axis;
                        ++idx[axis];
                        if (idx[axis] < shape[axis]) {
                            break;
                        }
                        idx[axis] = 0;
                        if (axis == 0) {
                            return;
                        }
                    }
                }
            }
        }

        template<bool RestrictDst, typename T, std::size_t Rank, typename StorageT>
        KEISAN_HOST_DEVICE_INLINE void assign_nd_direct_impl(
            const TensorViewND<T, Rank>& dst,
            const StorageT& storage
        ) noexcept {
            const std::size_t total = dst.size();
            if (total == 0) return;
            const auto& dst_shape = dst.shape();

            if constexpr (Rank == 0) {
                dst.data()[0] = static_cast<T>(storage.template eval_at<0>(std::array<std::size_t, 0>{}));
                return;
            } else {
                if constexpr (simd::is_supported_v<T>) {
                    using V = simd::SimdVec<T>;
                    if constexpr (can_eval_nd_simd_v<StorageT, V>) {
                        constexpr std::size_t W = V::width;
                        if (dst.is_contiguous() && storage.template is_contiguous_for<Rank>(dst_shape) && total >= W) {
                            assign_nd_flat_simd_loop<RestrictDst, T, Rank>(dst.data(), total, dst_shape, storage);
                            return;
                        }
                        if (dst.stride(Rank - 1) == 1 && storage.template has_simd_inner_for<Rank>(dst_shape)) {
                            const std::size_t inner_len = dst_shape[Rank - 1];
                            if constexpr (Rank == 1) {
                                std::array<std::size_t, 1> outer_idx{0};
                                assign_nd_inner_simd_loop<RestrictDst, T, 1>(dst.data(), inner_len, outer_idx, storage);
                            } else {
                                std::array<std::size_t, Rank> outer_idx{};
                                for (;;) {
                                    std::size_t dst_off = 0;
                                    for (std::size_t d = 0; d + 1 < Rank; ++d) {
                                        dst_off += outer_idx[d] * static_cast<std::size_t>(dst.stride(d));
                                    }
                                    T* dst_row = dst.data() + static_cast<std::ptrdiff_t>(dst_off);
                                    assign_nd_inner_simd_loop<RestrictDst, T, Rank>(dst_row, inner_len, outer_idx, storage);
                                    std::size_t axis = Rank - 1;
                                    while (axis > 0) {
                                        --axis;
                                        ++outer_idx[axis];
                                        if (outer_idx[axis] < dst_shape[axis]) {
                                            break;
                                        }
                                        outer_idx[axis] = 0;
                                        if (axis == 0) {
                                            return;
                                        }
                                    }
                                }
                            }
                            return;
                        }
                    }
                }

                // General arbitrary-stride / negative-stride / broadcast scalar loop
                const auto& dst_strides = dst.strides();
                T* const dst_data = dst.data();
                for_each_nd_index<Rank>(dst_shape, [&](const std::array<std::size_t, Rank>& idx) {
                    const std::ptrdiff_t off = compute_nd_linear_offset<Rank>(idx, dst_strides);
                    dst_data[off] = static_cast<T>(storage.template eval_at<Rank>(idx));
                });
            }
        }

        template<typename T, std::size_t Rank, typename Src, typename Scratch>
            requires (!std::is_const_v<T> && is_valid_numeric_v<T>)
        KEISAN_HOST_DEVICE_INLINE void assign_nd_impl(
            TensorViewND<T, Rank> dst,
            const Src& src,
            Scratch&& scratch
        ) {
            const auto storage = make_nd_operand(src);
            const ViewCheckStatus bc_st = check_nd_broadcast_shape(
                std::span<const std::size_t>(storage.shape()),
                std::span<const std::size_t>(dst.shape())
            );
            if (bc_st != ViewCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
                report_nd_view_error(bc_st, "keisan: TensorViewND assignment shape mismatch");
#endif
                return;
            }
            const std::size_t total = dst.size();
            if (total == 0) return;

            NDAliasRange dst_range{};
            const ViewCheckStatus dr_st = dst.alias_range(dst_range);
            const bool dst_zero_multi = has_nd_zero_stride_on_multi_extent(
                std::span<const std::size_t>(dst.shape()),
                std::span<const std::ptrdiff_t>(dst.strides())
            );
            const OverlapKind overlap = (dr_st == ViewCheckStatus::ok)
                ? nd_classify_overlap(storage, dst_range, dst, dst_zero_multi)
                : OverlapKind::Partial;

            if (overlap == OverlapKind::Partial) {
                const auto& dst_shape = dst.shape();
                const auto& dst_strides = dst.strides();
                T* const dst_data = dst.data();
                with_overlap_scratch<T, 1024>(
                    total, std::forward<Scratch>(scratch),
                    "keisan: TensorViewND partial overlap scratch/buffer error",
                    [&](T* buf) {
                        std::size_t flat = 0;
                        for_each_nd_index<Rank>(dst_shape, [&](const std::array<std::size_t, Rank>& idx) {
                            buf[flat++] = static_cast<T>(storage.template eval_at<Rank>(idx));
                        });
                    },
                    [&](const T* buf) {
                        std::size_t flat = 0;
                        for_each_nd_index<Rank>(dst_shape, [&](const std::array<std::size_t, Rank>& idx) {
                            dst_data[compute_nd_linear_offset<Rank>(idx, dst_strides)] = buf[flat++];
                        });
                    }
                );
                return;
            }

            if (overlap == OverlapKind::None) {
                assign_nd_direct_impl<true, T, Rank>(dst, storage);
            } else {
                assign_nd_direct_impl<false, T, Rank>(dst, storage);
            }
        }

        template<typename T, std::size_t Rank, typename Src>
            requires (!std::is_const_v<T> && is_valid_numeric_v<T>)
        KEISAN_HOST_DEVICE_INLINE void assign_nd_noalias_impl(
            TensorViewND<T, Rank> dst,
            const Src& src
        ) {
            const auto storage = make_nd_operand(src);
            const ViewCheckStatus bc_st = check_nd_broadcast_shape(
                std::span<const std::size_t>(storage.shape()),
                std::span<const std::size_t>(dst.shape())
            );
            if (bc_st != ViewCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
                report_nd_view_error(bc_st, "keisan: TensorViewND noalias assignment shape mismatch");
#endif
                return;
            }
            if (dst.size() == 0) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            NDAliasRange dst_range{};
            const ViewCheckStatus dr_st = dst.alias_range(dst_range);
            KEISAN_ASSERT_MSG(dr_st == ViewCheckStatus::ok, "keisan: TensorViewND destination alias byte range overflow");
            nd_assert_expr_no_alias(storage, dst_range);
#endif
            assign_nd_direct_impl<true, T, Rank>(dst, storage);
        }

        // ====================================================================
        // Direct (non-lazy) strided assignment for DynTensorView<T>
        // ====================================================================

        template<typename DstT, typename SrcT, typename Fn>
        KEISAN_HOST_DEVICE_INLINE void for_each_dyn_pair(
            std::span<const std::size_t> dst_shape,
            std::span<const std::ptrdiff_t> dst_strides,
            std::span<const std::size_t> src_shape,
            std::span<const std::ptrdiff_t> src_strides,
            DstT* dst_data,
            const SrcT* src_data,
            std::size_t total,
            Fn&& fn
        ) noexcept {
            const std::size_t dst_rank = dst_shape.size();
            const std::size_t src_rank = src_shape.size();
            const std::size_t lead = dst_rank - src_rank;
            if (dst_rank == 0) {
                fn(std::size_t{0}, dst_data[0], src_data[0]);
                return;
            }
            constexpr std::size_t kMaxStackRank = 16;
            if (dst_rank <= kMaxStackRank) {
                std::array<std::size_t, kMaxStackRank> idx{};
                for (std::size_t flat = 0; flat < total; ++flat) {
                    std::size_t dst_off = 0;
                    for (std::size_t d = 0; d < dst_rank; ++d) {
                        dst_off += idx[d] * static_cast<std::size_t>(dst_strides[d]);
                    }
                    std::size_t src_off = 0;
                    for (std::size_t d = 0; d < src_rank; ++d) {
                        if (src_shape[d] != 1) {
                            src_off += idx[lead + d] * static_cast<std::size_t>(src_strides[d]);
                        }
                    }
                    fn(flat,
                       dst_data[static_cast<std::ptrdiff_t>(dst_off)],
                       src_data[static_cast<std::ptrdiff_t>(src_off)]);
                    std::size_t axis = dst_rank;
                    while (axis > 0) {
                        --axis;
                        ++idx[axis];
                        if (idx[axis] < dst_shape[axis]) {
                            break;
                        }
                        idx[axis] = 0;
                    }
                }
            } else {
                for (std::size_t flat = 0; flat < total; ++flat) {
                    std::size_t rem = flat;
                    std::size_t dst_off = 0;
                    std::size_t src_off = 0;
                    for (std::size_t ri = dst_rank; ri > 0; --ri) {
                        const std::size_t d = ri - 1;
                        const std::size_t coord = rem % dst_shape[d];
                        rem /= dst_shape[d];
                        dst_off += coord * static_cast<std::size_t>(dst_strides[d]);
                        if (d >= lead) {
                            const std::size_t sd = d - lead;
                            if (src_shape[sd] != 1) {
                                src_off += coord * static_cast<std::size_t>(src_strides[sd]);
                            }
                        }
                    }
                    fn(flat,
                       dst_data[static_cast<std::ptrdiff_t>(dst_off)],
                       src_data[static_cast<std::ptrdiff_t>(src_off)]);
                }
            }
        }

#if !defined(__SYCL_DEVICE_ONLY__)
        template<typename T, typename U>
        KEISAN_NOINLINE inline void assign_dyn_contiguous_memmove(
            T* dst_ptr, const U* src_ptr, std::size_t total
        ) noexcept {
            std::memmove(dst_ptr, src_ptr, total * sizeof(T));
        }
#endif

        template<typename T, typename U, typename Scratch>
            requires (!std::is_const_v<T> && is_valid_numeric_v<T> && is_valid_numeric_v<std::remove_cv_t<U>>)
        KEISAN_HOST_DEVICE_INLINE void assign_dyn_impl(
            DynTensorView<T> dst,
            DynTensorView<U> src,
            Scratch&& scratch
        ) {
            const ViewCheckStatus bc_st = check_nd_broadcast_shape(src.shape(), dst.shape());
            if (bc_st != ViewCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
                report_nd_view_error(bc_st, "keisan: DynTensorView assignment shape mismatch");
#endif
                return;
            }
            const std::size_t total = dst.size();
            if (total == 0) return;

            const bool same_shape = (src.rank() == dst.rank()) &&
                [&]() noexcept {
                    for (std::size_t d = 0; d < dst.rank(); ++d) {
                        if (src.shape()[d] != dst.shape()[d]) return false;
                    }
                    return true;
                }();

#if !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (std::is_same_v<T, std::remove_cv_t<U>> && std::is_trivially_copyable_v<T>) {
                if (same_shape && dst.is_contiguous() && src.is_contiguous()) {
                    if (dst.data() != src.data()) {
                        assign_dyn_contiguous_memmove(dst.data(), src.data(), total);
                    }
                    return;
                }
            }
#endif

            NDAliasRange dst_range{};
            NDAliasRange src_range{};
            const bool ranges_ok = (dst.alias_range(dst_range) == ViewCheckStatus::ok) &&
                                   (src.alias_range(src_range) == ViewCheckStatus::ok);
            OverlapKind overlap = OverlapKind::Partial;
            if (ranges_ok) {
                const AliasPreconditionStatus dj = check_disjoint_range(
                    dst_range.begin, dst_range.bytes, src_range.begin, src_range.bytes
                );
                if (dj == AliasPreconditionStatus::ok) {
                    overlap = OverlapKind::None;
                } else if (dj == AliasPreconditionStatus::overlap) {
                    const bool same_strides = same_shape &&
                        [&]() noexcept {
                            for (std::size_t d = 0; d < dst.rank(); ++d) {
                                if (src.strides()[d] != dst.strides()[d]) return false;
                            }
                            return true;
                        }();
                    if (same_strides &&
                        static_cast<const void*>(src.data()) == static_cast<const void*>(dst.data()) &&
                        sizeof(std::remove_cv_t<U>) == sizeof(T) &&
                        !has_nd_zero_stride_on_multi_extent(dst.shape(), dst.strides())) {
                        overlap = OverlapKind::Exact;
                    }
                }
            }

            if (overlap == OverlapKind::Partial) {
                with_overlap_scratch<T, 1024>(
                    total, std::forward<Scratch>(scratch),
                    "keisan: DynTensorView partial overlap scratch/buffer error",
                    [&](T* buf) {
                        for_each_dyn_pair(
                            dst.shape(), dst.strides(), src.shape(), src.strides(),
                            dst.data(), src.data(), total,
                            [&](std::size_t flat, T&, const U& sv) noexcept {
                                buf[flat] = static_cast<T>(sv);
                            }
                        );
                    },
                    [&](const T* buf) {
                        for_each_dyn_pair(
                            dst.shape(), dst.strides(), src.shape(), src.strides(),
                            dst.data(), src.data(), total,
                            [&](std::size_t flat, T& dv, const U&) noexcept {
                                dv = buf[flat];
                            }
                        );
                    }
                );
                return;
            }

            for_each_dyn_pair(
                dst.shape(), dst.strides(), src.shape(), src.strides(),
                dst.data(), src.data(), total,
                [](std::size_t, T& dv, const U& sv) noexcept {
                    dv = static_cast<T>(sv);
                }
            );
        }

    } // namespace detail

    template<typename T>
    concept NDExpression = detail::is_nd_expr_v<T>;

    template<typename T>
    concept NDOperand = detail::is_tensor_view_nd_v<T> || detail::is_nd_expr_v<T>;

    // ========================================================================
    // Destination Assignment (keisan::assign, <<=, and keisan::noalias)
    // ========================================================================

    template<typename T, std::size_t Rank, NDOperand Src>
        requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> && detail::nd_rank_v<Src> <= Rank)
    KEISAN_HOST_DEVICE_INLINE void assign(TensorViewND<T, Rank> dst, const Src& src) {
        detail::assign_nd_impl(dst, src, std::span<T>{});
    }

    template<typename T, std::size_t Rank, NDOperand Src>
        requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> && detail::nd_rank_v<Src> <= Rank)
    KEISAN_HOST_DEVICE_INLINE void assign(TensorViewND<T, Rank> dst, const Src& src, std::span<T> scratch) {
        detail::assign_nd_impl(dst, src, scratch);
    }

    template<typename T, std::size_t Rank, NDOperand Src>
        requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> && detail::nd_rank_v<Src> <= Rank)
    inline void assign(TensorViewND<T, Rank> dst, const Src& src, WorkspaceArena& arena) {
        detail::assign_nd_impl(dst, src, arena);
    }

    template<typename T, typename U>
        requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> && detail::is_valid_numeric_v<std::remove_cv_t<U>>)
    KEISAN_HOST_DEVICE_INLINE void assign(DynTensorView<T> dst, DynTensorView<U> src) {
        detail::assign_dyn_impl(dst, src, std::span<T>{});
    }

    template<typename T, typename U>
        requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> && detail::is_valid_numeric_v<std::remove_cv_t<U>>)
    KEISAN_HOST_DEVICE_INLINE void assign(DynTensorView<T> dst, DynTensorView<U> src, std::span<T> scratch) {
        detail::assign_dyn_impl(dst, src, scratch);
    }

    template<typename T, typename U>
        requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> && detail::is_valid_numeric_v<std::remove_cv_t<U>>)
    inline void assign(DynTensorView<T> dst, DynTensorView<U> src, WorkspaceArena& arena) {
        detail::assign_dyn_impl(dst, src, arena);
    }

    // Reuses #66's unified NoAliasProxy<Dst> (enabled via detail::is_noalias_view_target<TensorViewND<T, Rank>>
    // in views/tensor_view_nd.hpp).

    // ========================================================================
    // Lazy N-D Operators (in keisan::ops)
    // ========================================================================

    inline namespace ops {

        template<typename T, std::size_t Rank, NDOperand Src>
            requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> && detail::nd_rank_v<Src> <= Rank)
        KEISAN_HOST_DEVICE_INLINE TensorViewND<T, Rank> operator<<=(
            NoAliasProxy<TensorViewND<T, Rank>> dst, const Src& src
        ) {
            detail::assign_nd_noalias_impl(dst.target(), src);
            return dst.target();
        }

        template<typename T, std::size_t Rank, NDOperand Src>
            requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> && detail::nd_rank_v<Src> <= Rank)
        KEISAN_HOST_DEVICE_INLINE TensorViewND<T, Rank> operator<<=(
            TensorViewND<T, Rank> dst, const Src& src
        ) {
            detail::assign_nd_impl(dst, src, std::span<T>{});
            return dst;
        }

        template<typename T, typename U>
            requires (!std::is_const_v<T> && detail::is_valid_numeric_v<T> &&
                      detail::is_valid_numeric_v<std::remove_cv_t<U>>)
        KEISAN_HOST_DEVICE_INLINE DynTensorView<T> operator<<=(
            DynTensorView<T> dst, DynTensorView<U> src
        ) {
            detail::assign_dyn_impl(dst, src, std::span<T>{});
            return dst;
        }

        template<NDOperand Arg>
        [[nodiscard]] constexpr auto operator-(const Arg& arg) {
            return detail::make_nd_unary_expr(detail::OpNeg{}, arg);
        }

        template<NDOperand Arg>
        [[nodiscard]] constexpr auto operator+(const Arg& arg) {
            return detail::make_nd_unary_expr(detail::OpPos{}, arg);
        }

        template<NDOperand Lhs, NDOperand Rhs>
        [[nodiscard]] constexpr auto operator+(const Lhs& lhs, const Rhs& rhs) {
            return detail::make_nd_bin_expr(detail::OpAdd{}, lhs, rhs);
        }
        template<NDOperand Lhs, Scalar S>
        [[nodiscard]] constexpr auto operator+(const Lhs& lhs, const S& scalar) {
            return detail::make_nd_bin_expr(detail::OpAdd{}, lhs, scalar);
        }
        template<Scalar S, NDOperand Rhs>
        [[nodiscard]] constexpr auto operator+(const S& scalar, const Rhs& rhs) {
            return detail::make_nd_bin_expr(detail::OpAdd{}, scalar, rhs);
        }

        template<NDOperand Lhs, NDOperand Rhs>
        [[nodiscard]] constexpr auto operator-(const Lhs& lhs, const Rhs& rhs) {
            return detail::make_nd_bin_expr(detail::OpSub{}, lhs, rhs);
        }
        template<NDOperand Lhs, Scalar S>
        [[nodiscard]] constexpr auto operator-(const Lhs& lhs, const S& scalar) {
            return detail::make_nd_bin_expr(detail::OpSub{}, lhs, scalar);
        }
        template<Scalar S, NDOperand Rhs>
        [[nodiscard]] constexpr auto operator-(const S& scalar, const Rhs& rhs) {
            return detail::make_nd_bin_expr(detail::OpSub{}, scalar, rhs);
        }

        template<NDOperand Lhs, NDOperand Rhs>
        [[nodiscard]] constexpr auto operator*(const Lhs& lhs, const Rhs& rhs) {
            return detail::make_nd_bin_expr(detail::OpMul{}, lhs, rhs);
        }
        template<NDOperand Lhs, Scalar S>
        [[nodiscard]] constexpr auto operator*(const Lhs& lhs, const S& scalar) {
            return detail::make_nd_bin_expr(detail::OpMul{}, lhs, scalar);
        }
        template<Scalar S, NDOperand Rhs>
        [[nodiscard]] constexpr auto operator*(const S& scalar, const Rhs& rhs) {
            return detail::make_nd_bin_expr(detail::OpMul{}, scalar, rhs);
        }

        template<NDOperand Lhs, NDOperand Rhs>
        [[nodiscard]] constexpr auto operator/(const Lhs& lhs, const Rhs& rhs) {
            return detail::make_nd_bin_expr(detail::OpDiv{}, lhs, rhs);
        }
        template<NDOperand Lhs, Scalar S>
        [[nodiscard]] constexpr auto operator/(const Lhs& lhs, const S& scalar) {
            return detail::make_nd_bin_expr(detail::OpDiv{}, lhs, scalar);
        }
        template<Scalar S, NDOperand Rhs>
        [[nodiscard]] constexpr auto operator/(const S& scalar, const Rhs& rhs) {
            return detail::make_nd_bin_expr(detail::OpDiv{}, scalar, rhs);
        }

    } // namespace ops

    // ========================================================================
    // Lazy N-D Elementwise Math, FMA & Limiter Functions (reusing core/ops.hpp)
    // ========================================================================

    template<NDOperand Arg>
    [[nodiscard]] constexpr auto abs(const Arg& arg) {
        return detail::make_nd_unary_expr(detail::OpAbs{}, arg);
    }

    template<NDOperand Arg>
    [[nodiscard]] constexpr auto conj(const Arg& arg) {
        return detail::make_nd_unary_expr(detail::OpConj{}, arg);
    }

    template<typename MulLhs, typename MulRhs, typename Addend>
        requires (NDOperand<MulLhs> || Scalar<MulLhs>) &&
                 (NDOperand<MulRhs> || Scalar<MulRhs>) &&
                 (NDOperand<Addend> || Scalar<Addend>) &&
                 (NDOperand<MulLhs> || NDOperand<MulRhs> || NDOperand<Addend>)
    [[nodiscard]] constexpr auto fma(const MulLhs& factor_a, const MulRhs& factor_b, const Addend& addend) {
        return detail::make_nd_ternary_expr(detail::OpFma{}, factor_a, factor_b, addend);
    }

    template<typename ValExpr, typename MinT, typename MaxT>
        requires NDOperand<ValExpr> &&
                 (NDOperand<MinT> || Scalar<MinT>) &&
                 (NDOperand<MaxT> || Scalar<MaxT>)
    [[nodiscard]] constexpr auto clamp(const ValExpr& value, const MinT& min_bound, const MaxT& max_bound) {
        return detail::make_nd_ternary_expr(detail::OpClamp{}, value, min_bound, max_bound);
    }

    template<typename Lhs, typename Rhs>
        requires ((NDOperand<Lhs> && NDOperand<Rhs>) ||
                  (NDOperand<Lhs> && Scalar<Rhs>) ||
                  (Scalar<Lhs> && NDOperand<Rhs>))
    [[nodiscard]] constexpr auto min(const Lhs& lhs, const Rhs& rhs) {
        return detail::make_nd_bin_expr(detail::OpMin{}, lhs, rhs);
    }

    template<typename Lhs, typename Rhs>
        requires ((NDOperand<Lhs> && NDOperand<Rhs>) ||
                  (NDOperand<Lhs> && Scalar<Rhs>) ||
                  (Scalar<Lhs> && NDOperand<Rhs>))
    [[nodiscard]] constexpr auto max(const Lhs& lhs, const Rhs& rhs) {
        return detail::make_nd_bin_expr(detail::OpMax{}, lhs, rhs);
    }

    template<NDOperand Arg> [[nodiscard]] inline auto sqrt(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpSqrt{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto exp(const Arg& arg)    { return detail::make_nd_unary_expr(detail::OpExp{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto exp2(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpExp2{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto log(const Arg& arg)    { return detail::make_nd_unary_expr(detail::OpLog{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto log2(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpLog2{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto sin(const Arg& arg)    { return detail::make_nd_unary_expr(detail::OpSin{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto cos(const Arg& arg)    { return detail::make_nd_unary_expr(detail::OpCos{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto tan(const Arg& arg)    { return detail::make_nd_unary_expr(detail::OpTan{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto asin(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpAsin{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto acos(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpAcos{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto atan(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpAtan{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto sinh(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpSinh{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto cosh(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpCosh{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto tanh(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpTanh{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto expm1(const Arg& arg)  { return detail::make_nd_unary_expr(detail::OpExpm1{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto log1p(const Arg& arg)  { return detail::make_nd_unary_expr(detail::OpLog1p{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto erf(const Arg& arg)    { return detail::make_nd_unary_expr(detail::OpErf{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto erfc(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpErfc{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto lgamma(const Arg& arg) { return detail::make_nd_unary_expr(detail::OpLgamma{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto tgamma(const Arg& arg) { return detail::make_nd_unary_expr(detail::OpTgamma{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto real(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpReal{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto imag(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpImag{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto arg(const Arg& arg)    { return detail::make_nd_unary_expr(detail::OpArg{}, arg); }
    template<NDOperand Arg> [[nodiscard]] inline auto mag2(const Arg& arg)   { return detail::make_nd_unary_expr(detail::OpNorm{}, arg); }

    template<typename Y, typename X>
        requires ((NDOperand<Y> && NDOperand<X>) ||
                  (NDOperand<Y> && Scalar<X>) ||
                  (Scalar<Y> && NDOperand<X>))
    [[nodiscard]] inline auto atan2(const Y& y, const X& x) {
        return detail::make_nd_bin_expr(detail::OpAtan2{}, y, x);
    }

    template<typename Mag, typename Sgn>
        requires ((NDOperand<Mag> && NDOperand<Sgn>) ||
                  (NDOperand<Mag> && Scalar<Sgn>) ||
                  (Scalar<Mag> && NDOperand<Sgn>))
    [[nodiscard]] inline auto copysign(const Mag& mag, const Sgn& sgn) {
        return detail::make_nd_bin_expr(detail::OpCopysign{}, mag, sgn);
    }

    template<typename Base, typename Exp>
        requires ((NDOperand<Base> && NDOperand<Exp>) ||
                  (NDOperand<Base> && Scalar<Exp>) ||
                  (Scalar<Base> && NDOperand<Exp>))
    [[nodiscard]] inline auto pow(const Base& base, const Exp& exp) {
        return detail::make_nd_bin_expr(detail::OpPow{}, base, exp);
    }

} // namespace keisan
