#pragma once

// keisan/core/ast.hpp - TriviallyCopyable expression AST nodes

#include "ops.hpp"

namespace keisan::detail {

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

        // ============================================================================
        // Lightweight Compile-Time Evaluator Traits (zero runtime state / SYCL-safe)
        // ============================================================================

        template<typename T>
        struct container_alignment_hint : std::integral_constant<std::size_t, 0> {};

        template<typename T, typename Alloc>
        struct container_alignment_hint<std::vector<T, Alloc>>
            : std::integral_constant<std::size_t, alignof(T)> {};

        template<typename T, std::size_t Align>
        struct container_alignment_hint<std::vector<T, aligned_allocator<T, Align>>>
            : std::integral_constant<std::size_t, (Align > alignof(T)) ? Align : alignof(T)> {};

        template<typename T, std::size_t N>
        struct container_alignment_hint<std::array<T, N>>
            : std::integral_constant<std::size_t, alignof(T)> {};

        template<typename T, std::size_t Extent>
        struct container_alignment_hint<std::span<T, Extent>>
            : std::integral_constant<std::size_t, alignof(T)> {};

        template<typename T>
        struct container_alignment_hint<StridedSpan<T>>
            : std::integral_constant<std::size_t, alignof(T)> {};

        [[nodiscard]] constexpr std::size_t combine_eval_alignment(std::size_t a, std::size_t b) noexcept {
            if (a == 0) return b;
            if (b == 0) return a;
            return (a < b) ? a : b;
        }

        // Heuristic unroll factor from AST cost hint (sum of leaf + op weights):
        // - non-contiguous / strided: 1x (avoid redundant unrolling on gather-like access)
        // - light expressions (cost <= 4): 4x to hide load/ALU latency
        // - moderate expressions (5 <= cost <= 8): 2x to balance ILP vs register pressure
        // - heavy expressions (cost > 8): 1x to avoid register spills
        [[nodiscard]] constexpr std::size_t compute_eval_unroll(
            bool contiguous,
            bool unit_inner_stride,
            std::size_t cost
        ) noexcept {
            if (!contiguous || !unit_inner_stride) return 1;
            if (cost <= 4) return 4;
            if (cost <= 8) return 2;
            return 1;
        }

        template<typename Op>
        constexpr std::size_t unary_op_cost_hint() noexcept {
            if constexpr (std::is_same_v<Op, OpNeg> || std::is_same_v<Op, OpPos> ||
                          std::is_same_v<Op, OpConj> || std::is_same_v<Op, OpAbs>) {
                return 1;
            } else {
                return 4;
            }
        }

        template<typename Op>
        constexpr std::size_t bin_op_cost_hint() noexcept {
            if constexpr (std::is_same_v<Op, OpAdd> || std::is_same_v<Op, OpSub> ||
                          std::is_same_v<Op, OpMul> || std::is_same_v<Op, OpMin> ||
                          std::is_same_v<Op, OpMax>) {
                return 1;
            } else if constexpr (std::is_same_v<Op, OpDiv>) {
                return 4;
            } else {
                return 2;
            }
        }

        template<typename Op>
        constexpr std::size_t ternary_op_cost_hint() noexcept {
            if constexpr (std::is_same_v<Op, OpFma>) {
                return 1;
            } else if constexpr (std::is_same_v<Op, OpClamp>) {
                return 2;
            } else {
                return 3;
            }
        }

        template<typename T>
        struct eval_traits_impl {
            static constexpr bool is_contiguous = false;
            static constexpr bool has_unit_inner_stride = false;
            static constexpr std::size_t alignment = 0;
            static constexpr std::size_t cost_hint = 1;
            static constexpr std::size_t unroll_hint = 1;
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<T>;
            static constexpr bool is_sycl_compatible = SyclCompatible<T>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        template<typename S>
        struct eval_traits_impl<ScalarVal<S>> {
            static constexpr bool is_contiguous = true;
            static constexpr bool has_unit_inner_stride = true;
            static constexpr std::size_t alignment = 0;
            static constexpr std::size_t cost_hint = 0;
            static constexpr std::size_t unroll_hint = 4;
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<ScalarVal<S>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<ScalarVal<S>>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        template<typename Vec>
        struct eval_traits_impl<VecRef<Vec>> {
            using CleanVec = std::remove_cvref_t<Vec>;
            static constexpr bool is_contiguous = is_contiguous_vector_v<CleanVec>;
            static constexpr bool has_unit_inner_stride = is_contiguous;
            static constexpr std::size_t alignment = container_alignment_hint<CleanVec>::value;
            static constexpr std::size_t cost_hint = is_contiguous ? 1 : 4;
            static constexpr std::size_t unroll_hint = compute_eval_unroll(is_contiguous, has_unit_inner_stride, cost_hint);
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<VecRef<Vec>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<VecRef<Vec>>;
            static constexpr std::size_t static_extent = static_extent_v<CleanVec>;
        };

        template<typename Vec>
        struct eval_traits_impl<OwnedVecLeaf<Vec>> {
            using CleanVec = std::remove_cvref_t<Vec>;
            static constexpr bool is_contiguous = is_contiguous_vector_v<CleanVec>;
            static constexpr bool has_unit_inner_stride = is_contiguous;
            static constexpr std::size_t alignment = container_alignment_hint<CleanVec>::value;
            static constexpr std::size_t cost_hint = is_contiguous ? 1 : 4;
            static constexpr std::size_t unroll_hint = compute_eval_unroll(is_contiguous, has_unit_inner_stride, cost_hint);
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<OwnedVecLeaf<Vec>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<OwnedVecLeaf<Vec>>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        template<typename T>
        struct eval_traits_impl<StridedSpan<T>> {
            static constexpr bool is_contiguous = false;
            static constexpr bool has_unit_inner_stride = false;
            static constexpr std::size_t alignment = alignof(T);
            static constexpr std::size_t cost_hint = 4;
            static constexpr std::size_t unroll_hint = 1;
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<StridedSpan<T>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<StridedSpan<T>>;
            static constexpr std::size_t static_extent = std::dynamic_extent;
        };

        template<typename Op, typename Arg>
        struct eval_traits_impl<UnaryExpr<Op, Arg>> {
            using AT = eval_traits_impl<std::remove_cvref_t<Arg>>;
            static constexpr bool is_contiguous = AT::is_contiguous;
            static constexpr bool has_unit_inner_stride = AT::has_unit_inner_stride;
            static constexpr std::size_t alignment = AT::alignment;
            static constexpr std::size_t cost_hint = AT::cost_hint + unary_op_cost_hint<Op>();
            static constexpr std::size_t unroll_hint = compute_eval_unroll(is_contiguous, has_unit_inner_stride, cost_hint);
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<UnaryExpr<Op, Arg>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<UnaryExpr<Op, Arg>>;
            static constexpr std::size_t static_extent = UnaryExpr<Op, Arg>::static_extent;
        };

        template<typename Op, typename Lhs, typename Rhs>
        struct eval_traits_impl<BinExpr<Op, Lhs, Rhs>> {
            using LT = eval_traits_impl<std::remove_cvref_t<Lhs>>;
            using RT = eval_traits_impl<std::remove_cvref_t<Rhs>>;
            static constexpr bool is_contiguous = LT::is_contiguous && RT::is_contiguous;
            static constexpr bool has_unit_inner_stride = LT::has_unit_inner_stride && RT::has_unit_inner_stride;
            static constexpr std::size_t alignment = combine_eval_alignment(LT::alignment, RT::alignment);
            static constexpr std::size_t cost_hint = LT::cost_hint + RT::cost_hint + bin_op_cost_hint<Op>();
            static constexpr std::size_t unroll_hint = compute_eval_unroll(is_contiguous, has_unit_inner_stride, cost_hint);
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<BinExpr<Op, Lhs, Rhs>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<BinExpr<Op, Lhs, Rhs>>;
            static constexpr std::size_t static_extent = BinExpr<Op, Lhs, Rhs>::static_extent;
        };

        template<typename Op, typename A, typename B, typename C>
        struct eval_traits_impl<TernaryExpr<Op, A, B, C>> {
            using AT = eval_traits_impl<std::remove_cvref_t<A>>;
            using BT = eval_traits_impl<std::remove_cvref_t<B>>;
            using CT = eval_traits_impl<std::remove_cvref_t<C>>;
            static constexpr bool is_contiguous = AT::is_contiguous && BT::is_contiguous && CT::is_contiguous;
            static constexpr bool has_unit_inner_stride =
                AT::has_unit_inner_stride && BT::has_unit_inner_stride && CT::has_unit_inner_stride;
            static constexpr std::size_t alignment =
                combine_eval_alignment(combine_eval_alignment(AT::alignment, BT::alignment), CT::alignment);
            static constexpr std::size_t cost_hint =
                AT::cost_hint + BT::cost_hint + CT::cost_hint + ternary_op_cost_hint<Op>();
            static constexpr std::size_t unroll_hint = compute_eval_unroll(is_contiguous, has_unit_inner_stride, cost_hint);
            static constexpr bool is_trivially_copyable = std::is_trivially_copyable_v<TernaryExpr<Op, A, B, C>>;
            static constexpr bool is_sycl_compatible = SyclCompatible<TernaryExpr<Op, A, B, C>>;
            static constexpr std::size_t static_extent = TernaryExpr<Op, A, B, C>::static_extent;
        };

        // Raw contiguous containers/views and scalars forward to their AST leaf traits.
        template<typename T, typename Alloc>
        struct eval_traits_impl<std::vector<T, Alloc>>
            : eval_traits_impl<VecRef<std::vector<T, Alloc>>> {};

        template<typename T, std::size_t N>
        struct eval_traits_impl<std::array<T, N>>
            : eval_traits_impl<VecRef<std::array<T, N>>> {};

        template<typename T, std::size_t Extent>
        struct eval_traits_impl<std::span<T, Extent>>
            : eval_traits_impl<VecRef<std::span<T, Extent>>> {};

        template<Scalar S>
        struct eval_traits_impl<S>
            : eval_traits_impl<ScalarVal<S>> {};

} // namespace keisan::detail

namespace keisan {

    template<typename Expr>
    struct evaluator_traits : detail::eval_traits_impl<std::remove_cvref_t<Expr>> {};

} // namespace keisan
