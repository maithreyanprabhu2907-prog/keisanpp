#include <gtest/gtest.h>

#include <keisan/kcore.hpp>
#include <keisan/kmem.hpp>

#include "support/zero_malloc.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using namespace keisan::ops;

TEST(EvaluatorTraitsTest, LeafAndCompositeTraits) {
    using VecD = std::vector<double>;
    using AlignedVecD = keisan::aligned_vector<double>;
    using ArrD = std::array<double, 8>;
    using SpanD = std::span<double, 8>;
    using DynSpanD = std::span<double>;
    using StridedD = keisan::StridedSpan<double>;

    using VecRefD = keisan::detail::VecRef<VecD>;
    using AlignedRefD = keisan::detail::VecRef<AlignedVecD>;
    using OwnedD = keisan::detail::OwnedVecLeaf<VecD>;
    using OwnedAlignedD = keisan::detail::OwnedVecLeaf<AlignedVecD>;
    using ScalarD = keisan::detail::ScalarVal<double>;

    // Scalar leaf
    static_assert(keisan::evaluator_traits<ScalarD>::is_contiguous);
    static_assert(keisan::evaluator_traits<ScalarD>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<ScalarD>::alignment == 0);
    static_assert(keisan::evaluator_traits<ScalarD>::cost_hint == 0);
    static_assert(keisan::evaluator_traits<ScalarD>::unroll_hint == 4);
    static_assert(keisan::evaluator_traits<ScalarD>::is_trivially_copyable);
    static_assert(keisan::evaluator_traits<ScalarD>::is_sycl_compatible);
    static_assert(keisan::evaluator_traits<ScalarD>::static_extent == std::dynamic_extent);

    // Contiguous VecRef leaves
    static_assert(keisan::evaluator_traits<VecRefD>::is_contiguous);
    static_assert(keisan::evaluator_traits<VecRefD>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<VecRefD>::alignment == alignof(double));
    static_assert(keisan::evaluator_traits<VecRefD>::cost_hint == 1);
    static_assert(keisan::evaluator_traits<VecRefD>::unroll_hint == 4);
    static_assert(keisan::evaluator_traits<VecRefD>::is_trivially_copyable);
    static_assert(keisan::evaluator_traits<VecRefD>::is_sycl_compatible);

    // Aligned vector leaf reports 64-byte alignment hint
    static_assert(keisan::evaluator_traits<AlignedRefD>::is_contiguous);
    static_assert(keisan::evaluator_traits<AlignedRefD>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<AlignedRefD>::alignment == 64);
    static_assert(keisan::evaluator_traits<AlignedRefD>::is_trivially_copyable);
    static_assert(keisan::evaluator_traits<AlignedRefD>::is_sycl_compatible);

    // Fixed-extent leaves preserve static_extent
    static_assert(keisan::evaluator_traits<keisan::detail::VecRef<ArrD>>::static_extent == 8);
    static_assert(keisan::evaluator_traits<keisan::detail::VecRef<SpanD>>::static_extent == 8);
    static_assert(keisan::evaluator_traits<keisan::detail::VecRef<DynSpanD>>::static_extent == std::dynamic_extent);

    // OwnedVecLeaf is contiguous/unit-stride, NOT trivially copyable / SYCL-compatible
    static_assert(keisan::evaluator_traits<OwnedD>::is_contiguous);
    static_assert(keisan::evaluator_traits<OwnedD>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<OwnedD>::alignment == alignof(double));
    static_assert(!keisan::evaluator_traits<OwnedD>::is_trivially_copyable);
    static_assert(!keisan::evaluator_traits<OwnedD>::is_sycl_compatible);
    static_assert(keisan::evaluator_traits<OwnedAlignedD>::alignment == 64);

    // StridedSpan is non-contiguous, non-unit inner stride, trivially copyable / SYCL-compatible
    static_assert(!keisan::evaluator_traits<StridedD>::is_contiguous);
    static_assert(!keisan::evaluator_traits<StridedD>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<StridedD>::alignment == alignof(double));
    static_assert(keisan::evaluator_traits<StridedD>::unroll_hint == 1);
    static_assert(keisan::evaluator_traits<StridedD>::cost_hint >= 4);
    static_assert(keisan::evaluator_traits<StridedD>::is_trivially_copyable);
    static_assert(keisan::evaluator_traits<StridedD>::is_sycl_compatible);

    // Raw container/view/scalar forwarding
    static_assert(keisan::evaluator_traits<VecD>::is_contiguous);
    static_assert(keisan::evaluator_traits<AlignedVecD>::alignment == 64);
    static_assert(keisan::evaluator_traits<ArrD>::static_extent == 8);
    static_assert(keisan::evaluator_traits<SpanD>::static_extent == 8);
    static_assert(keisan::evaluator_traits<double>::cost_hint == 0);

    // Composite AST nodes
    VecD a(8, 1.0), b(8, 2.0), c(8, 3.0);
    AlignedVecD al(8, 4.0);
    std::vector<double> raw_s(16, 5.0);
    StridedD ss(raw_s.data(), 8, 2);

    auto neg_a = -a;
    using NegAT = decltype(neg_a);
    static_assert(keisan::evaluator_traits<NegAT>::is_contiguous);
    static_assert(keisan::evaluator_traits<NegAT>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<NegAT>::cost_hint == 2);
    static_assert(keisan::evaluator_traits<NegAT>::unroll_hint == 4);
    static_assert(std::is_trivially_copyable_v<NegAT>);

    auto add_al_scalar = al + 2.0;
    using AddAlScalarT = decltype(add_al_scalar);
    static_assert(keisan::evaluator_traits<AddAlScalarT>::is_contiguous);
    static_assert(keisan::evaluator_traits<AddAlScalarT>::alignment == 64);
    static_assert(keisan::evaluator_traits<AddAlScalarT>::cost_hint == 2);
    static_assert(std::is_trivially_copyable_v<AddAlScalarT>);

    auto add_al_vec = al + a;
    using AddAlVecT = decltype(add_al_vec);
    static_assert(keisan::evaluator_traits<AddAlVecT>::alignment == alignof(double));
    static_assert(keisan::evaluator_traits<AddAlVecT>::cost_hint == 3);
    static_assert(keisan::evaluator_traits<AddAlVecT>::unroll_hint == 4);

    auto div_expr = a / b + c / a - b / c;
    using DivExprT = decltype(div_expr);
    static_assert(keisan::evaluator_traits<DivExprT>::is_contiguous);
    static_assert(keisan::evaluator_traits<DivExprT>::cost_hint > 8);
    static_assert(keisan::evaluator_traits<DivExprT>::unroll_hint == 1);

    auto mod_expr = (a + b) * (c + 1.0);
    using ModExprT = decltype(mod_expr);
    static_assert(keisan::evaluator_traits<ModExprT>::cost_hint > 4);
    static_assert(keisan::evaluator_traits<ModExprT>::cost_hint <= 8);
    static_assert(keisan::evaluator_traits<ModExprT>::unroll_hint == 2);

    auto strided_mix = a + ss;
    using StridedMixT = decltype(strided_mix);
    static_assert(!keisan::evaluator_traits<StridedMixT>::is_contiguous);
    static_assert(!keisan::evaluator_traits<StridedMixT>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<StridedMixT>::unroll_hint == 1);
    static_assert(std::is_trivially_copyable_v<StridedMixT>);

    auto fma_expr = keisan::fma(a, b, c);
    using FmaExprT = decltype(fma_expr);
    static_assert(keisan::evaluator_traits<FmaExprT>::is_contiguous);
    static_assert(keisan::evaluator_traits<FmaExprT>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<FmaExprT>::cost_hint == 4);
    static_assert(keisan::evaluator_traits<FmaExprT>::unroll_hint == 4);
    static_assert(std::is_trivially_copyable_v<FmaExprT>);

    auto fma_strided = keisan::fma(a, ss, c);
    using FmaStridedT = decltype(fma_strided);
    static_assert(!keisan::evaluator_traits<FmaStridedT>::is_contiguous);
    static_assert(!keisan::evaluator_traits<FmaStridedT>::has_unit_inner_stride);
    static_assert(keisan::evaluator_traits<FmaStridedT>::unroll_hint == 1);
    static_assert(std::is_trivially_copyable_v<FmaStridedT>);

    // Composite containing OwnedVecLeaf is not trivially copyable
    std::vector<float> rf(8, 1.0f);
    auto owned_mix = std::move(rf) + a;
    using OwnedMixT = decltype(owned_mix);
    static_assert(keisan::evaluator_traits<OwnedMixT>::is_contiguous);
    static_assert(!keisan::evaluator_traits<OwnedMixT>::is_trivially_copyable);
    static_assert(!keisan::evaluator_traits<OwnedMixT>::is_sycl_compatible);

    // Runtime check matches expected values
    EXPECT_DOUBLE_EQ(fma_expr[0], 5.0);
    EXPECT_DOUBLE_EQ(strided_mix[0], 6.0);
}

TEST(NoAliasTest, SupportsAllTargetsAndFiveOperators) {
    constexpr std::size_t n = 17;
    std::vector<double> a(n), b(n), c(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = static_cast<double>(i + 1);
        b[i] = static_cast<double>(2 * i + 3);
        c[i] = static_cast<double>(i + 2);
    }

    // 1. std::vector (also works without using keisan::ops)
    {
        std::vector<double> dst;
        dst.reserve(n);
        static_assert(std::is_trivially_copyable_v<decltype(keisan::noalias(dst))>);
        keisan::noalias(dst) <<= a + b * 2.0;
        ASSERT_EQ(dst.size(), n);
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_DOUBLE_EQ(dst[i], a[i] + b[i] * 2.0);
        }
        keisan::noalias(dst) += c;
        keisan::noalias(dst) -= 1.5;
        keisan::noalias(dst) *= b;
        keisan::noalias(dst) /= c;
        for (std::size_t i = 0; i < n; ++i) {
            const double exp = ((a[i] + b[i] * 2.0) + c[i] - 1.5) * b[i] / c[i];
            EXPECT_NEAR(dst[i], exp, 1e-12);
        }
        // Scalar compound ops
        keisan::noalias(dst) += 2.0;
        keisan::noalias(dst) *= 0.5;
        keisan::noalias(dst) -= 0.25;
        keisan::noalias(dst) /= 2.0;
        for (std::size_t i = 0; i < n; ++i) {
            const double base = ((a[i] + b[i] * 2.0) + c[i] - 1.5) * b[i] / c[i];
            EXPECT_NEAR(dst[i], ((base + 2.0) * 0.5 - 0.25) / 2.0, 1e-12);
        }
        // Direct same-type VecRef copy path
        keisan::noalias(dst) <<= a;
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_DOUBLE_EQ(dst[i], a[i]);
        }
    }

    // 2. std::array
    {
        std::array<double, 8> xa{1, 2, 3, 4, 5, 6, 7, 8};
        std::array<double, 8> xb{2, 2, 2, 2, 4, 4, 4, 4};
        std::array<double, 8> dst{};
        static_assert(std::is_trivially_copyable_v<decltype(keisan::noalias(dst))>);
        keisan::noalias(dst) <<= xa * 3.0;
        keisan::noalias(dst) += xb;
        keisan::noalias(dst) -= xa;
        keisan::noalias(dst) *= xb;
        keisan::noalias(dst) /= xb;
        for (std::size_t i = 0; i < 8; ++i) {
            EXPECT_NEAR(dst[i], 2.0 * xa[i] + xb[i], 1e-12);
        }
        // Direct same-type VecRef copy on std::array
        keisan::noalias(dst) <<= xa;
        for (std::size_t i = 0; i < 8; ++i) {
            EXPECT_DOUBLE_EQ(dst[i], xa[i]);
        }
    }

    // 3. std::span (dynamic and static extent)
    {
        std::vector<double> buf(n, 0.0);
        std::span<double> sp(buf);
        static_assert(std::is_trivially_copyable_v<decltype(keisan::noalias(sp))>);
        keisan::noalias(sp) <<= a + b;
        keisan::noalias(sp) += a;
        keisan::noalias(sp) -= b;
        keisan::noalias(sp) *= c;
        keisan::noalias(sp) /= c;
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(sp[i], 2.0 * a[i], 1e-12);
        }

        std::array<double, 8> sbuf{};
        std::array<double, 8> ssrc{1, 3, 5, 7, 9, 11, 13, 15};
        std::span<double, 8> st_sp(sbuf);
        keisan::noalias(st_sp) <<= ssrc;
        keisan::noalias(st_sp) += 1.0;
        for (std::size_t i = 0; i < 8; ++i) {
            EXPECT_DOUBLE_EQ(sbuf[i], ssrc[i] + 1.0);
        }
    }

    // 4. StridedSpan (both stride > 1 and stride == 1)
    {
        std::vector<double> raw(n * 2, -99.0);
        keisan::StridedSpan<double> ss(raw.data(), n, 2);
        static_assert(std::is_trivially_copyable_v<decltype(keisan::noalias(ss))>);
        keisan::noalias(ss) <<= a + b;
        keisan::noalias(ss) += c;
        keisan::noalias(ss) -= a;
        keisan::noalias(ss) *= 2.0;
        keisan::noalias(ss) /= c;
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(ss[i], ((b[i] + c[i]) * 2.0) / c[i], 1e-12);
            EXPECT_DOUBLE_EQ(raw[2 * i + 1], -99.0);
        }

        // StridedSpan with stride == 1 hits contiguous fast path
        std::vector<double> unit_raw(n, 0.0);
        keisan::StridedSpan<double> unit_ss(unit_raw.data(), n, 1);
        keisan::noalias(unit_ss) <<= a * 2.0;
        keisan::noalias(unit_ss) += b;
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_DOUBLE_EQ(unit_ss[i], 2.0 * a[i] + b[i]);
        }
    }
}

template<typename T>
inline constexpr bool can_noalias_v = requires { keisan::noalias(std::declval<T>()); };

TEST(NoAliasTest, RejectsConstAndRvalueTargetsAtCompileTime) {
    static_assert(!can_noalias_v<const std::vector<double>&>);
    static_assert(!can_noalias_v<std::vector<double>&&>);
    static_assert(!can_noalias_v<const std::array<double, 4>&>);
    static_assert(!can_noalias_v<std::array<double, 4>&&>);
    static_assert(!can_noalias_v<std::span<const double>>);
    static_assert(!can_noalias_v<keisan::StridedSpan<const double>>);
    static_assert(can_noalias_v<std::vector<double>&>);
    static_assert(can_noalias_v<std::array<double, 4>&>);
    static_assert(can_noalias_v<std::span<double>>);
    static_assert(can_noalias_v<keisan::StridedSpan<double>>);
    SUCCEED();
}

TEST(NoAliasTest, EnforcesZeroAllocationAndCapacityInvariant) {
    constexpr std::size_t n = 1280; // > 1024 stack buffer threshold
    std::vector<double> a(n, 2.0), b(n, 3.0), dst;
    dst.reserve(n);

    {
        ZeroMallocGuard guard("noalias_1d_ops");
        keisan::noalias(dst) <<= a + b * 4.0;
        keisan::noalias(dst) += a;
        keisan::noalias(dst) -= 1.0;
        keisan::noalias(dst) *= b;
        keisan::noalias(dst) /= 3.0;
    }
    EXPECT_DOUBLE_EQ(dst[0], 15.0);
    EXPECT_DOUBLE_EQ(dst[n - 1], 15.0);

#if !defined(KEISAN_NO_EXCEPTIONS)
    std::vector<double> tiny;
    tiny.reserve(4);
    EXPECT_THROW((keisan::noalias(tiny) <<= a), std::length_error);
#endif
}

TEST(NoAliasTest, NonNoAliasExactAndPartialOverlapUnchanged) {
#if defined(KEISAN_STRICT_ZERO_MALLOC)
    constexpr std::size_t n = 256; // fits stack buffer without heap fallback
#else
    constexpr std::size_t n = 1280; // exercises > 1024 overlap scratch path too
#endif
    std::vector<double> v(n), ref(n);
    for (std::size_t i = 0; i < n; ++i) {
        v[i] = static_cast<double>(i + 1);
        ref[i] = static_cast<double>(i + 1);
    }

    // Exact overlap
    v <<= v * 2.0 + 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        ref[i] = ref[i] * 2.0 + 1.0;
        EXPECT_DOUBLE_EQ(v[i], ref[i]);
    }

    // Exact overlap compound +=
    v += v;
    for (std::size_t i = 0; i < n; ++i) {
        ref[i] += ref[i];
        EXPECT_DOUBLE_EQ(v[i], ref[i]);
    }

    // Partial forward overlap on assign (<<=)
    std::span<double> full(v);
    std::span<double> dst_fwd = full.subspan(1, n - 1);
    std::span<const double> src_fwd = full.subspan(0, n - 1);
    dst_fwd <<= src_fwd * 0.5 + 3.0;
    for (std::size_t i = n - 1; i >= 1; --i) {
        ref[i] = ref[i - 1] * 0.5 + 3.0;
    }
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_DOUBLE_EQ(v[i], ref[i]);
    }

    // Partial backward overlap on compound (+=)
    std::span<double> dst_bwd = full.subspan(0, n - 1);
    std::span<const double> src_bwd = full.subspan(1, n - 1);
    dst_bwd += src_bwd;
    for (std::size_t i = 0; i < n - 1; ++i) {
        ref[i] += ref[i + 1];
    }
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_DOUBLE_EQ(v[i], ref[i]);
    }

    // Same-type VecRef overlapping assign (memmove path)
    std::span<double> mv_dst = full.subspan(2, n - 2);
    std::span<const double> mv_src = full.subspan(0, n - 2);
    mv_dst <<= mv_src;
    for (std::size_t i = n - 1; i >= 2; --i) {
        ref[i] = ref[i - 2];
    }
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_DOUBLE_EQ(v[i], ref[i]);
    }

#if defined(KEISAN_STRICT_ZERO_MALLOC) && !defined(KEISAN_NO_EXCEPTIONS)
    // Large partial overlap without scratch throws bad_alloc under strict zero-malloc
    std::vector<double> big(1280, 1.0);
    std::span<double> bfull(big);
    EXPECT_THROW((bfull.subspan(1, 1279) <<= bfull.subspan(0, 1279) * 2.0), std::bad_alloc);
#endif
}

} // namespace
