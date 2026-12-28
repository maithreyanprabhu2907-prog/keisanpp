#pragma once

// keisan/core/aliasing.hpp - Runtime overlap classification and debug alias checks

#include "ast.hpp"

namespace keisan::detail {

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
#define KEISAN_ASSERT_NO_ALIAS(ptr1, bytes1, ptr2, bytes2) \
    do { \
        const void* keisan_alias_p1_ = static_cast<const void*>(ptr1); \
        const void* keisan_alias_p2_ = static_cast<const void*>(ptr2); \
        const std::size_t keisan_alias_b1_ = static_cast<std::size_t>(bytes1); \
        const std::size_t keisan_alias_b2_ = static_cast<std::size_t>(bytes2); \
        const auto keisan_alias_status_ = ::keisan::detail::check_disjoint_range( \
            reinterpret_cast<std::uintptr_t>(keisan_alias_p1_), keisan_alias_b1_, \
            reinterpret_cast<std::uintptr_t>(keisan_alias_p2_), keisan_alias_b2_); \
        assert(keisan_alias_status_ == ::keisan::detail::AliasPreconditionStatus::ok && \
            "keisan: memory ranges must not alias or overflow"); \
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

        enum class AliasPreconditionStatus : std::uint8_t { ok = 0, overlap, overflow };

        enum class ViewSpanStatus : std::uint8_t { ok = 0, overflow, negative_stride };

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr AliasPreconditionStatus check_disjoint_range(
            std::uintptr_t a_beg,
            std::size_t a_bytes,
            std::uintptr_t b_beg,
            std::size_t b_bytes
        ) noexcept {
            if (a_beg == 0 || b_beg == 0 || a_bytes == 0 || b_bytes == 0) {
                return AliasPreconditionStatus::ok;
            }
            constexpr auto kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
            const auto a_len = static_cast<std::uintptr_t>(a_bytes);
            const auto b_len = static_cast<std::uintptr_t>(b_bytes);
            if (a_len > kMaxAddr - a_beg || b_len > kMaxAddr - b_beg) {
                return AliasPreconditionStatus::overflow;
            }
            const auto a_end = a_beg + a_len;
            const auto b_end = b_beg + b_len;
            if (addr_ranges_overlap(a_beg, a_end, b_beg, b_end)) {
                return AliasPreconditionStatus::overlap;
            }
            return AliasPreconditionStatus::ok;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr AliasPreconditionStatus check_view_disjoint(
            std::uintptr_t a_beg,
            std::size_t a_bytes,
            ViewSpanStatus a_status,
            std::uintptr_t b_beg,
            std::size_t b_bytes,
            ViewSpanStatus b_status
        ) noexcept {
            if (a_beg == 0 || b_beg == 0) {
                return AliasPreconditionStatus::ok;
            }
            if ((a_status == ViewSpanStatus::ok && a_bytes == 0) ||
                (b_status == ViewSpanStatus::ok && b_bytes == 0)) {
                return AliasPreconditionStatus::ok;
            }
            if (a_status == ViewSpanStatus::overflow || b_status == ViewSpanStatus::overflow) {
                return AliasPreconditionStatus::overflow;
            }
            if (a_status == ViewSpanStatus::negative_stride || b_status == ViewSpanStatus::negative_stride) {
                return AliasPreconditionStatus::overlap;
            }
            return check_disjoint_range(a_beg, a_bytes, b_beg, b_bytes);
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr ViewSpanStatus view_byte_span_2d_checked(
            std::size_t rows,
            std::size_t cols,
            std::size_t row_stride,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (rows == 0 || cols == 0 || elem_size == 0) {
                out_bytes = 0;
                return ViewSpanStatus::ok;
            }
            std::size_t row_off = 0;
            if (rows > 1) {
                if (row_stride == 0 || !checked_size_mul(rows - 1, row_stride, row_off)) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::overflow;
                }
            }
            std::size_t span_elems = 0;
            if (!checked_size_add(row_off, cols, span_elems) ||
                !checked_size_mul(span_elems, elem_size, out_bytes)) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewSpanStatus::overflow;
            }
            return ViewSpanStatus::ok;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr ViewSpanStatus view_byte_span_3d_checked(
            std::size_t nx,
            std::size_t ny,
            std::size_t nz,
            std::size_t stride_y,
            std::size_t stride_z,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (nx == 0 || ny == 0 || nz == 0 || elem_size == 0) {
                out_bytes = 0;
                return ViewSpanStatus::ok;
            }
            std::size_t y_off = 0;
            std::size_t z_off = 0;
            if (ny > 1) {
                if (stride_y == 0 || !checked_size_mul(ny - 1, stride_y, y_off)) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::overflow;
                }
            }
            if (nz > 1) {
                if (stride_z == 0 || !checked_size_mul(nz - 1, stride_z, z_off)) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::overflow;
                }
            }
            std::size_t yz_off = 0;
            std::size_t span_elems = 0;
            if (!checked_size_add(y_off, z_off, yz_off) ||
                !checked_size_add(yz_off, nx, span_elems) ||
                !checked_size_mul(span_elems, elem_size, out_bytes)) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewSpanStatus::overflow;
            }
            return ViewSpanStatus::ok;
        }

        // Compute flat forward byte span covering a non-negative-stride N-D view.
        // Active axes with negative strides conservatively report ViewSpanStatus::negative_stride
        // and out_bytes = SIZE_MAX so runtime overlap checks fail safe.
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr ViewSpanStatus view_byte_span_nd_checked(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (shape.size() != strides.size()) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewSpanStatus::overflow;
            }
            if (elem_size == 0) {
                out_bytes = 0;
                return ViewSpanStatus::ok;
            }
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] == 0) {
                    out_bytes = 0;
                    return ViewSpanStatus::ok;
                }
            }
            std::size_t max_off = 0;
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] <= 1 || strides[d] == 0) {
                    continue;
                }
                if (strides[d] < 0) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::negative_stride;
                }
                std::size_t term = 0;
                if (!checked_size_mul(shape[d] - 1, static_cast<std::size_t>(strides[d]), term) ||
                    !checked_size_add(max_off, term, max_off)) {
                    out_bytes = std::numeric_limits<std::size_t>::max();
                    return ViewSpanStatus::overflow;
                }
            }
            std::size_t elems = 0;
            if (!checked_size_add(max_off, 1, elems) ||
                !checked_size_mul(elems, elem_size, out_bytes)) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewSpanStatus::overflow;
            }
            return ViewSpanStatus::ok;
        }

        // Compute exact bounding byte range [out_begin, out_begin + out_bytes) for an N-D view,
        // supporting negative strides without signed integer overflow UB.
        // Note: intentionally distinct from views/checks.hpp::compute_nd_alias_range_checked, which enforces
        // ptrdiff_t offset-range & null_pointer checks for view construction vs size_t/uintptr_t alias-safety here.
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr AliasPreconditionStatus view_signed_byte_range_nd_checked(
            std::uintptr_t base_addr,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::size_t elem_size,
            std::uintptr_t& out_begin,
            std::size_t& out_bytes
        ) noexcept {
            if (shape.size() != strides.size()) {
                return AliasPreconditionStatus::overflow;
            }
            if (elem_size == 0 || base_addr == 0) {
                out_begin = 0;
                out_bytes = 0;
                return AliasPreconditionStatus::ok;
            }
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] == 0) {
                    out_begin = 0;
                    out_bytes = 0;
                    return AliasPreconditionStatus::ok;
                }
            }
            std::size_t pos_sum = 0;
            std::size_t neg_sum = 0;
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] <= 1 || strides[d] == 0) {
                    continue;
                }
                std::size_t term = 0;
                if (strides[d] > 0) {
                    const std::size_t abs_s = static_cast<std::size_t>(strides[d]);
                    if (!checked_size_mul(shape[d] - 1, abs_s, term) ||
                        !checked_size_add(pos_sum, term, pos_sum)) {
                        return AliasPreconditionStatus::overflow;
                    }
                } else {
                    const std::size_t abs_s = std::size_t{0} - static_cast<std::size_t>(strides[d]);
                    if (!checked_size_mul(shape[d] - 1, abs_s, term) ||
                        !checked_size_add(neg_sum, term, neg_sum)) {
                        return AliasPreconditionStatus::overflow;
                    }
                }
            }
            std::size_t neg_bytes = 0;
            std::size_t span_elems = 0;
            std::size_t total_elems = 0;
            std::size_t total_bytes = 0;
            if (!checked_size_mul(neg_sum, elem_size, neg_bytes) ||
                !checked_size_add(neg_sum, pos_sum, span_elems) ||
                !checked_size_add(span_elems, 1, total_elems) ||
                !checked_size_mul(total_elems, elem_size, total_bytes)) {
                return AliasPreconditionStatus::overflow;
            }
            constexpr auto kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
            const auto neg_addr = static_cast<std::uintptr_t>(neg_bytes);
            if (neg_addr > base_addr) {
                return AliasPreconditionStatus::overflow;
            }
            const auto lo = base_addr - neg_addr;
            const auto len = static_cast<std::uintptr_t>(total_bytes);
            if (len > kMaxAddr - lo) {
                return AliasPreconditionStatus::overflow;
            }
            out_begin = lo;
            out_bytes = total_bytes;
            return AliasPreconditionStatus::ok;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE AliasPreconditionStatus check_nd_views_disjoint(
            const void* a_ptr,
            std::span<const std::size_t> a_shape,
            std::span<const std::ptrdiff_t> a_strides,
            std::size_t a_elem_size,
            const void* b_ptr,
            std::span<const std::size_t> b_shape,
            std::span<const std::ptrdiff_t> b_strides,
            std::size_t b_elem_size
        ) noexcept {
            std::uintptr_t a_beg = 0;
            std::size_t a_bytes = 0;
            const auto a_st = view_signed_byte_range_nd_checked(
                reinterpret_cast<std::uintptr_t>(a_ptr), a_shape, a_strides, a_elem_size, a_beg, a_bytes);
            if (a_st != AliasPreconditionStatus::ok) {
                return a_st;
            }
            std::uintptr_t b_beg = 0;
            std::size_t b_bytes = 0;
            const auto b_st = view_signed_byte_range_nd_checked(
                reinterpret_cast<std::uintptr_t>(b_ptr), b_shape, b_strides, b_elem_size, b_beg, b_bytes);
            if (b_st != AliasPreconditionStatus::ok) {
                return b_st;
            }
            return check_disjoint_range(a_beg, a_bytes, b_beg, b_bytes);
        }

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
#define KEISAN_ASSERT_ND_NO_ALIAS(ptr1, shape1, strides1, esz1, ptr2, shape2, strides2, esz2) \
    do { \
        const auto keisan_nd_alias_status_ = ::keisan::detail::check_nd_views_disjoint( \
            static_cast<const void*>(ptr1), shape1, strides1, static_cast<std::size_t>(esz1), \
            static_cast<const void*>(ptr2), shape2, strides2, static_cast<std::size_t>(esz2)); \
        assert(keisan_nd_alias_status_ == ::keisan::detail::AliasPreconditionStatus::ok && \
            "keisan: N-D view memory ranges must not alias or overflow"); \
    } while (false)
#else
#define KEISAN_ASSERT_ND_NO_ALIAS(ptr1, shape1, strides1, esz1, ptr2, shape2, strides2, esz2) \
    do { (void)(ptr1); (void)(shape1); (void)(strides1); (void)(esz1); \
         (void)(ptr2); (void)(shape2); (void)(strides2); (void)(esz2); } while (false)
#endif

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool strided_span_byte_size_checked(
            std::size_t size,
            std::size_t stride,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (size == 0 || elem_size == 0) {
                out_bytes = 0;
                return true;
            }
            if (stride == 0) {
                out_bytes = elem_size;
                return true;
            }
            std::size_t span_off = 0;
            std::size_t span_elems = 0;
            if (!checked_size_mul(size - 1, stride, span_off) ||
                !checked_size_add(span_off, 1, span_elems) ||
                !checked_size_mul(span_elems, elem_size, out_bytes)) {
                return false;
            }
            return true;
        }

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
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            using SrcT = std::remove_cv_t<typename VecRef<Vec>::value_type>;
            std::size_t src_bytes = 0;
            const bool ok = checked_size_mul(ref.size(), sizeof(SrcT), src_bytes);
            assert(ok && "keisan: VecRef byte size overflow");
            KEISAN_ASSERT_NO_ALIAS(dst, dst_bytes, ref.data(), src_bytes);
#else
            (void)ref; (void)dst; (void)dst_bytes;
#endif
        }

        template<typename Vec>
        KEISAN_HOST_DEVICE_INLINE void assert_expr_no_alias(const OwnedVecLeaf<Vec>&, const void*, std::size_t) noexcept {}

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE void assert_expr_no_alias(const StridedSpan<T>& ref, const void* dst, std::size_t dst_bytes) noexcept {
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            using SrcT = std::remove_cv_t<T>;
            std::size_t span_bytes = 0;
            const bool ok = strided_span_byte_size_checked(ref.size(), ref.stride(), sizeof(SrcT), span_bytes);
            assert(ok && "keisan: StridedSpan byte size overflow");
            KEISAN_ASSERT_NO_ALIAS(dst, dst_bytes, ref.data(), span_bytes);
#else
            (void)ref; (void)dst; (void)dst_bytes;
#endif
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

} // namespace keisan::detail
