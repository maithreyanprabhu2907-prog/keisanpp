// Alive2 LLVM-IR equivalence target comparing checked SIMD assign/compound loops
// (RestrictDst = false) vs explicit noalias SIMD assign/compound loops (RestrictDst = true)
// on proven-disjoint stack buffers.
#include <cstddef>
#include <span>

#include "keisan/kcore.hpp"

// --- <4 x double> fixed-extent assign: dst <<= a + b (lane 0 & lane 3) ---
extern "C" double src_assign_add_d4_lane0(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double dst[4] = {};
    const std::span<const double, 4> sa(a, 4);
    const std::span<const double, 4> sb(b, 4);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_simd_loop<4, false, false, false, double>(dst, 4, expr);
    return dst[0];
}

extern "C" double tgt_assign_add_d4_lane0(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double dst[4] = {};
    const std::span<const double, 4> sa(a, 4);
    const std::span<const double, 4> sb(b, 4);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_simd_loop<4, false, false, true, double>(dst, 4, expr);
    return dst[0];
}

extern "C" double src_assign_add_d4_lane3(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double dst[4] = {};
    const std::span<const double, 4> sa(a, 4);
    const std::span<const double, 4> sb(b, 4);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_simd_loop<4, false, false, false, double>(dst, 4, expr);
    return dst[3];
}

extern "C" double tgt_assign_add_d4_lane3(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double dst[4] = {};
    const std::span<const double, 4> sa(a, 4);
    const std::span<const double, 4> sb(b, 4);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_simd_loop<4, false, false, true, double>(dst, 4, expr);
    return dst[3];
}

// --- <4 x double> fixed-extent assign: dst <<= a - b (lane 2) ---
extern "C" double src_assign_sub_d4_lane2(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    using namespace keisan::ops;
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double dst[4] = {};
    const std::span<const double, 4> sa(a, 4);
    const std::span<const double, 4> sb(b, 4);
    const auto expr = sa - sb;
    keisan::detail::assign_simd_loop<4, false, false, false, double>(dst, 4, expr);
    return dst[2];
}

extern "C" double tgt_assign_sub_d4_lane2(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    using namespace keisan::ops;
    const double a[4] = {a0, a1, a2, a3};
    const double b[4] = {b0, b1, b2, b3};
    double dst[4] = {};
    const std::span<const double, 4> sa(a, 4);
    const std::span<const double, 4> sb(b, 4);
    const auto expr = sa - sb;
    keisan::detail::assign_simd_loop<4, false, false, true, double>(dst, 4, expr);
    return dst[2];
}

// --- <4 x int64_t> fused 2-op AST assign: dst <<= (a + b) * c (lane 2) ---
extern "C" std::int64_t src_assign_fused_i64_lane2(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t b0, std::int64_t b1, std::int64_t b2, std::int64_t b3,
    std::int64_t c0, std::int64_t c1, std::int64_t c2, std::int64_t c3
) noexcept {
    using namespace keisan::ops;
    const std::int64_t a[4] = {a0, a1, a2, a3};
    const std::int64_t b[4] = {b0, b1, b2, b3};
    const std::int64_t c[4] = {c0, c1, c2, c3};
    std::int64_t dst[4] = {};
    const std::span<const std::int64_t, 4> sa(a, 4);
    const std::span<const std::int64_t, 4> sb(b, 4);
    const std::span<const std::int64_t, 4> sc(c, 4);
    const auto expr = (sa + sb) * sc;
    keisan::detail::assign_simd_loop<4, false, false, false, std::int64_t>(dst, 4, expr);
    return dst[2];
}

extern "C" std::int64_t tgt_assign_fused_i64_lane2(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t b0, std::int64_t b1, std::int64_t b2, std::int64_t b3,
    std::int64_t c0, std::int64_t c1, std::int64_t c2, std::int64_t c3
) noexcept {
    using namespace keisan::ops;
    const std::int64_t a[4] = {a0, a1, a2, a3};
    const std::int64_t b[4] = {b0, b1, b2, b3};
    const std::int64_t c[4] = {c0, c1, c2, c3};
    std::int64_t dst[4] = {};
    const std::span<const std::int64_t, 4> sa(a, 4);
    const std::span<const std::int64_t, 4> sb(b, 4);
    const std::span<const std::int64_t, 4> sc(c, 4);
    const auto expr = (sa + sb) * sc;
    keisan::detail::assign_simd_loop<4, false, false, true, std::int64_t>(dst, 4, expr);
    return dst[2];
}

// --- <8 x float> fixed-extent assign: dst <<= a + b (lane 5) ---
extern "C" float src_assign_add_f8_lane5(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const float b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    float dst[8] = {};
    const std::span<const float, 8> sa(a, 8);
    const std::span<const float, 8> sb(b, 8);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_simd_loop<8, false, false, false, float>(dst, 8, expr);
    return dst[5];
}

extern "C" float tgt_assign_add_f8_lane5(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7,
    float b0, float b1, float b2, float b3, float b4, float b5, float b6, float b7
) noexcept {
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const float b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    float dst[8] = {};
    const std::span<const float, 8> sa(a, 8);
    const std::span<const float, 8> sb(b, 8);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_simd_loop<8, false, false, true, float>(dst, 8, expr);
    return dst[5];
}

// --- <4 x double> compound += on proven-disjoint inputs (lane 1) ---
extern "C" double src_compound_add_d4_lane1(
    double d0, double d1, double d2, double d3,
    double a0, double a1, double a2, double a3
) noexcept {
    double dst[4] = {d0, d1, d2, d3};
    const double a[4] = {a0, a1, a2, a3};
    const std::span<const double, 4> sa(a, 4);
    const auto storage = keisan::detail::as_operand_ref(sa);
    keisan::detail::apply_vec_inplace_simd_loop<false, false, false, double>(
        dst, 4, storage, [](auto& x, const auto& y) noexcept { x += y; });
    return dst[1];
}

extern "C" double tgt_compound_add_d4_lane1(
    double d0, double d1, double d2, double d3,
    double a0, double a1, double a2, double a3
) noexcept {
    double dst[4] = {d0, d1, d2, d3};
    const double a[4] = {a0, a1, a2, a3};
    const std::span<const double, 4> sa(a, 4);
    const auto storage = keisan::detail::as_operand_ref(sa);
    keisan::detail::apply_vec_inplace_simd_loop<false, false, true, double>(
        dst, 4, storage, [](auto& x, const auto& y) noexcept { x += y; });
    return dst[1];
}

// --- <8 x float> compound *= on proven-disjoint inputs (lane 6) ---
extern "C" float src_compound_mul_f8_lane6(
    float d0, float d1, float d2, float d3, float d4, float d5, float d6, float d7,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7
) noexcept {
    float dst[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const std::span<const float, 8> sa(a, 8);
    const auto storage = keisan::detail::as_operand_ref(sa);
    keisan::detail::apply_vec_inplace_simd_loop<false, false, false, float>(
        dst, 8, storage, [](auto& x, const auto& y) noexcept { x *= y; });
    return dst[6];
}

extern "C" float tgt_compound_mul_f8_lane6(
    float d0, float d1, float d2, float d3, float d4, float d5, float d6, float d7,
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7
) noexcept {
    float dst[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const float a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const std::span<const float, 8> sa(a, 8);
    const auto storage = keisan::detail::as_operand_ref(sa);
    keisan::detail::apply_vec_inplace_simd_loop<false, false, true, float>(
        dst, 8, storage, [](auto& x, const auto& y) noexcept { x *= y; });
    return dst[6];
}

// --- Tail-handling fixed-extent assign (5 doubles = 1 AVX2 vec + 1 scalar tail, lane 4) ---
extern "C" double src_assign_tail_d5_lane4(
    double a0, double a1, double a2, double a3, double a4,
    double b0, double b1, double b2, double b3, double b4
) noexcept {
    const double a[5] = {a0, a1, a2, a3, a4};
    const double b[5] = {b0, b1, b2, b3, b4};
    double dst[5] = {};
    const std::span<const double, 5> sa(a, 5);
    const std::span<const double, 5> sb(b, 5);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_simd_loop<5, false, false, false, double>(dst, 5, expr);
    return dst[4];
}

extern "C" double tgt_assign_tail_d5_lane4(
    double a0, double a1, double a2, double a3, double a4,
    double b0, double b1, double b2, double b3, double b4
) noexcept {
    const double a[5] = {a0, a1, a2, a3, a4};
    const double b[5] = {b0, b1, b2, b3, b4};
    double dst[5] = {};
    const std::span<const double, 5> sa(a, 5);
    const std::span<const double, 5> sb(b, 5);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_simd_loop<5, false, false, true, double>(dst, 5, expr);
    return dst[4];
}

// --- Unroll=4 path (4 * W = 16 int64_t elements under AVX2, W=4) ---
extern "C" std::int64_t src_compound_unroll4_i64_lane15(
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3,
    std::int64_t d4, std::int64_t d5, std::int64_t d6, std::int64_t d7,
    std::int64_t d8, std::int64_t d9, std::int64_t d10, std::int64_t d11,
    std::int64_t d12, std::int64_t d13, std::int64_t d14, std::int64_t d15,
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6, std::int64_t a7,
    std::int64_t a8, std::int64_t a9, std::int64_t a10, std::int64_t a11,
    std::int64_t a12, std::int64_t a13, std::int64_t a14, std::int64_t a15
) noexcept {
    std::int64_t dst[16] = {
        d0, d1, d2, d3, d4, d5, d6, d7,
        d8, d9, d10, d11, d12, d13, d14, d15
    };
    const std::int64_t a[16] = {
        a0, a1, a2, a3, a4, a5, a6, a7,
        a8, a9, a10, a11, a12, a13, a14, a15
    };
    const std::span<const std::int64_t, 16> sa(a, 16);
    const auto storage = keisan::detail::as_operand_ref(sa);
    static_assert(keisan::evaluator_traits<decltype(storage)>::unroll_hint >= 4);
    keisan::detail::apply_vec_inplace_simd_loop<false, false, false, std::int64_t>(
        dst, 16, storage, [](auto& x, const auto& y) noexcept { x += y; });
    return dst[15];
}

extern "C" std::int64_t tgt_compound_unroll4_i64_lane15(
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3,
    std::int64_t d4, std::int64_t d5, std::int64_t d6, std::int64_t d7,
    std::int64_t d8, std::int64_t d9, std::int64_t d10, std::int64_t d11,
    std::int64_t d12, std::int64_t d13, std::int64_t d14, std::int64_t d15,
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6, std::int64_t a7,
    std::int64_t a8, std::int64_t a9, std::int64_t a10, std::int64_t a11,
    std::int64_t a12, std::int64_t a13, std::int64_t a14, std::int64_t a15
) noexcept {
    std::int64_t dst[16] = {
        d0, d1, d2, d3, d4, d5, d6, d7,
        d8, d9, d10, d11, d12, d13, d14, d15
    };
    const std::int64_t a[16] = {
        a0, a1, a2, a3, a4, a5, a6, a7,
        a8, a9, a10, a11, a12, a13, a14, a15
    };
    const std::span<const std::int64_t, 16> sa(a, 16);
    const auto storage = keisan::detail::as_operand_ref(sa);
    static_assert(keisan::evaluator_traits<decltype(storage)>::unroll_hint >= 4);
    keisan::detail::apply_vec_inplace_simd_loop<false, false, true, std::int64_t>(
        dst, 16, storage, [](auto& x, const auto& y) noexcept { x += y; });
    return dst[15];
}

// --- Unroll=2 path (2 * W = 8 int64_t elements under AVX2, W=4; cost=6) ---
extern "C" std::int64_t src_compound_unroll2_i64_lane7(
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3,
    std::int64_t d4, std::int64_t d5, std::int64_t d6, std::int64_t d7,
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6, std::int64_t a7,
    std::int64_t b0, std::int64_t b1, std::int64_t b2, std::int64_t b3,
    std::int64_t b4, std::int64_t b5, std::int64_t b6, std::int64_t b7,
    std::int64_t c0, std::int64_t c1, std::int64_t c2, std::int64_t c3,
    std::int64_t c4, std::int64_t c5, std::int64_t c6, std::int64_t c7
) noexcept {
    using namespace keisan::ops;
    std::int64_t dst[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const std::int64_t a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const std::int64_t b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const std::int64_t c[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
    const std::span<const std::int64_t, 8> sa(a, 8);
    const std::span<const std::int64_t, 8> sb(b, 8);
    const std::span<const std::int64_t, 8> sc(c, 8);
    const auto expr = (sa + sb) * (sc + std::int64_t{1});
    static_assert(keisan::evaluator_traits<decltype(expr)>::unroll_hint == 2);
    keisan::detail::apply_vec_inplace_simd_loop<false, false, false, std::int64_t>(
        dst, 8, expr, [](auto& x, const auto& y) noexcept { x += y; });
    return dst[7];
}

extern "C" std::int64_t tgt_compound_unroll2_i64_lane7(
    std::int64_t d0, std::int64_t d1, std::int64_t d2, std::int64_t d3,
    std::int64_t d4, std::int64_t d5, std::int64_t d6, std::int64_t d7,
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6, std::int64_t a7,
    std::int64_t b0, std::int64_t b1, std::int64_t b2, std::int64_t b3,
    std::int64_t b4, std::int64_t b5, std::int64_t b6, std::int64_t b7,
    std::int64_t c0, std::int64_t c1, std::int64_t c2, std::int64_t c3,
    std::int64_t c4, std::int64_t c5, std::int64_t c6, std::int64_t c7
) noexcept {
    using namespace keisan::ops;
    std::int64_t dst[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    const std::int64_t a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const std::int64_t b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    const std::int64_t c[8] = {c0, c1, c2, c3, c4, c5, c6, c7};
    const std::span<const std::int64_t, 8> sa(a, 8);
    const std::span<const std::int64_t, 8> sb(b, 8);
    const std::span<const std::int64_t, 8> sc(c, 8);
    const auto expr = (sa + sb) * (sc + std::int64_t{1});
    static_assert(keisan::evaluator_traits<decltype(expr)>::unroll_hint == 2);
    keisan::detail::apply_vec_inplace_simd_loop<false, false, true, std::int64_t>(
        dst, 8, expr, [](auto& x, const auto& y) noexcept { x += y; });
    return dst[7];
}

// --- assign_fixed_extent_impl vs assign_fixed_extent_noalias_impl on disjoint buffers ---
extern "C" double src_assign_fixed_impl_d4_lane2(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    alignas(32) const double a[4] = {a0, a1, a2, a3};
    alignas(32) const double b[4] = {b0, b1, b2, b3};
    alignas(32) double dst[4] = {};
    const std::span<const double, 4> sa(a, 4);
    const std::span<const double, 4> sb(b, 4);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_fixed_extent_impl<4>(dst, 4, expr, std::span<double>{});
    return dst[2];
}

extern "C" double tgt_assign_fixed_impl_d4_lane2(
    double a0, double a1, double a2, double a3,
    double b0, double b1, double b2, double b3
) noexcept {
    alignas(32) const double a[4] = {a0, a1, a2, a3};
    alignas(32) const double b[4] = {b0, b1, b2, b3};
    alignas(32) double dst[4] = {};
    const std::span<const double, 4> sa(a, 4);
    const std::span<const double, 4> sb(b, 4);
    const auto expr = keisan::ops::operator+(sa, sb);
    keisan::detail::assign_fixed_extent_noalias_impl<4>(dst, 4, expr);
    return dst[2];
}
