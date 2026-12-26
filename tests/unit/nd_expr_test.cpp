#include <gtest/gtest.h>

#include <keisan/views.hpp>

#include "support/zero_malloc.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

template<typename T>
inline constexpr bool can_noalias_nd_v = requires { keisan::noalias(std::declval<T>()); };

template<typename Dst, typename Src>
inline constexpr bool can_assign_nd_v = requires { std::declval<Dst>() <<= std::declval<Src>(); };

TEST(NDBroadcastLeafTest, ShapeCompatibilityAndCommonShape) {
    // Same shape
    const std::array<std::size_t, 2> s23{2, 3};
    EXPECT_EQ(
        keisan::detail::check_nd_broadcast_shape(s23, s23),
        keisan::detail::ViewCheckStatus::ok
    );

    // Size-1 expansion and prepended dimensions
    const std::array<std::size_t, 1> s3{3};
    const std::array<std::size_t, 2> s13{1, 3};
    const std::array<std::size_t, 2> s21{2, 1};
    const std::array<std::size_t, 3> s423{4, 2, 3};

    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s3, s23), keisan::detail::ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s13, s23), keisan::detail::ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s21, s23), keisan::detail::ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s3, s423), keisan::detail::ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s21, s423), keisan::detail::ViewCheckStatus::ok);

    // Size-0 NumPy broadcast rule: (1,) -> (0,) ok, (0,) -> (3,) mismatch
    const std::array<std::size_t, 1> s1{1};
    const std::array<std::size_t, 1> s0{0};
    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s1, s0), keisan::detail::ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s0, s3), keisan::detail::ViewCheckStatus::shape_mismatch);

    // Rank reduction rejected
    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s423, s23), keisan::detail::ViewCheckStatus::rank_mismatch);

    // Incompatible extents rejected
    const std::array<std::size_t, 2> s24{2, 4};
    EXPECT_EQ(keisan::detail::check_nd_broadcast_shape(s23, s24), keisan::detail::ViewCheckStatus::shape_mismatch);

    // Common broadcast shape
    std::array<std::size_t, 3> common{};
    std::size_t numel = 0;
    ASSERT_EQ(
        keisan::detail::compute_nd_common_broadcast_shape_checked(s21, s423, common, numel),
        keisan::detail::ViewCheckStatus::ok
    );
    EXPECT_EQ(common, (std::array<std::size_t, 3>{4, 2, 3}));
    EXPECT_EQ(numel, 24u);

    // Common broadcast shape overflow detection
    constexpr std::size_t kBig = (std::numeric_limits<std::size_t>::max() / 2) + 2;
    const std::array<std::size_t, 2> sa{kBig, 1};
    const std::array<std::size_t, 2> sb{1, 2};
    std::array<std::size_t, 2> out_ov{};
    std::size_t ov_numel = 0;
    EXPECT_EQ(
        keisan::detail::compute_nd_common_broadcast_shape_checked(sa, sb, out_ov, ov_numel),
        keisan::detail::ViewCheckStatus::overflow
    );
}

TEST(NDBroadcastLeafTest, ZeroStrideAndNegativeStridePreservation) {
    const std::array<std::size_t, 2> src_shape{3, 1};
    const std::array<std::ptrdiff_t, 2> src_strides{-2, 99};
    const std::array<std::size_t, 3> dst_shape{4, 3, 5};
    std::array<std::ptrdiff_t, 3> out_strides{};
    std::size_t out_numel = 0;

    ASSERT_EQ(
        keisan::detail::compute_nd_broadcast_strides_checked(
            src_shape, src_strides, dst_shape, out_strides, out_numel
        ),
        keisan::detail::ViewCheckStatus::ok
    );
    EXPECT_EQ(out_strides, (std::array<std::ptrdiff_t, 3>{0, -2, 0}));
    EXPECT_EQ(out_numel, 60u);

    // Overflowing dst shape rejected
    constexpr std::size_t kBig = (std::numeric_limits<std::size_t>::max() / 2) + 2;
    const std::array<std::size_t, 2> small_src{1, 2};
    const std::array<std::ptrdiff_t, 2> small_st{1, 1};
    const std::array<std::size_t, 2> big_dst{kBig, 2};
    std::array<std::ptrdiff_t, 2> ov_st{};
    std::size_t ov_n = 0;
    EXPECT_EQ(
        keisan::detail::compute_nd_broadcast_strides_checked(small_src, small_st, big_dst, ov_st, ov_n),
        keisan::detail::ViewCheckStatus::overflow
    );
}

TEST(NDBroadcastViewTest, BroadcastToZeroMallocAndNegativeStride) {
    std::array<double, 3> row{10.0, 20.0, 30.0};
    keisan::TensorViewND<double, 1> v(row.data(), {3});
    auto v_rev = v.reverse(0); // {30, 20, 10}, stride -1

    auto b = keisan::broadcast_to(v_rev, std::array<std::size_t, 3>{2, 4, 3});
    static_assert(std::is_const_v<typename decltype(b)::element_type>);
    static_assert(keisan::SyclCompatible<decltype(b)>);
    EXPECT_EQ(b.shape(), (std::array<std::size_t, 3>{2, 4, 3}));
    EXPECT_EQ(b.strides(), (std::array<std::ptrdiff_t, 3>{0, 0, -1}));
    EXPECT_EQ(b.size(), 24u);

    for (std::size_t k = 0; k < 2; ++k) {
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_DOUBLE_EQ(b(k, i, 0), 30.0);
            EXPECT_DOUBLE_EQ(b(k, i, 1), 20.0);
            EXPECT_DOUBLE_EQ(b(k, i, 2), 10.0);
        }
    }

    // Member broadcast_to matches free function
    auto bm = v.broadcast_to(std::array<std::size_t, 2>{2, 3});
    EXPECT_EQ(bm.strides(), (std::array<std::ptrdiff_t, 2>{0, 1}));
    EXPECT_DOUBLE_EQ(bm(1, 2), 30.0);

    // Zero heap allocations verified
    {
        ZeroMallocGuard guard("broadcast_to");
        auto b_zero = v.broadcast_to(std::array<std::size_t, 4>{2, 1, 5, 3});
        EXPECT_DOUBLE_EQ(b_zero(1, 0, 4, 1), 20.0);
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    // Mismatch throws
    EXPECT_THROW((void)v.broadcast_to(std::array<std::size_t, 2>{2, 4}), std::invalid_argument);
    // Overflow throws
    constexpr std::size_t kBig = (std::numeric_limits<std::size_t>::max() / 2) + 2;
    EXPECT_THROW((void)v.broadcast_to(std::array<std::size_t, 2>{kBig, 3}), std::length_error);
#endif

    // DynTensorView::broadcast_to
    std::array<std::size_t, 1> dsh{3};
    std::array<std::ptrdiff_t, 1> dst{1};
    keisan::DynTensorView<double> dv(row.data(), dsh, dst);
    std::array<std::size_t, 2> target_sh{2, 3};
    std::array<std::ptrdiff_t, 2> out_st{};
    auto db = dv.broadcast_to(target_sh, out_st);
    EXPECT_EQ(db.shape()[0], 2u);
    EXPECT_EQ(db.shape()[1], 3u);
    EXPECT_EQ(db.strides()[0], 0);
    EXPECT_EQ(db.strides()[1], 1);
    EXPECT_DOUBLE_EQ(db(std::array<std::size_t, 2>{1, 2}), 30.0);
}

TEST(NDExprTest, LazyAstSyclCompatibleAndEvaluatorTraits) {
    using namespace keisan::ops;
    std::array<double, 12> a_buf{};
    std::array<double, 4> b_buf{};
    std::array<double, 3> c_buf{};
    keisan::TensorViewND<double, 2> a(a_buf.data(), {3, 4});
    keisan::TensorViewND<const double, 2> b(b_buf.data(), {1, 4});
    keisan::TensorViewND<double, 2> c(c_buf.data(), {3, 1});

    auto u_expr = keisan::sin(a);
    auto b_expr = a * 2.0 + b;
    auto t_expr = keisan::fma(a, b, c);
    auto nested = (a + b) - keisan::clamp(c, -1.0, 1.0);

    static_assert(keisan::SyclCompatible<decltype(u_expr)>);
    static_assert(keisan::SyclCompatible<decltype(b_expr)>);
    static_assert(keisan::SyclCompatible<decltype(t_expr)>);
    static_assert(keisan::SyclCompatible<decltype(nested)>);
    static_assert(std::is_trivially_copyable_v<decltype(u_expr)>);
    static_assert(std::is_trivially_copyable_v<decltype(b_expr)>);
    static_assert(std::is_trivially_copyable_v<decltype(t_expr)>);
    static_assert(std::is_trivially_copyable_v<decltype(nested)>);

    static_assert(keisan::evaluator_traits<decltype(u_expr)>::is_sycl_compatible);
    static_assert(keisan::evaluator_traits<decltype(b_expr)>::is_sycl_compatible);
    static_assert(keisan::evaluator_traits<decltype(t_expr)>::is_sycl_compatible);
    static_assert(keisan::evaluator_traits<decltype(b_expr)>::cost_hint > 0);
    static_assert(keisan::evaluator_traits<decltype(b_expr)>::unroll_hint >= 1);
    static_assert(keisan::evaluator_traits<decltype(b_expr)>::rank_v == 2);

    // Reject writing to const views, noalias on const views, and rank reduction at compile time
    static_assert(!can_noalias_nd_v<keisan::TensorViewND<const double, 2>>);
    static_assert(can_noalias_nd_v<keisan::TensorViewND<double, 2>>);
    static_assert(!can_assign_nd_v<keisan::TensorViewND<const double, 2>, keisan::TensorViewND<double, 2>>);
    static_assert(!can_assign_nd_v<keisan::TensorViewND<double, 2>, keisan::TensorViewND<const double, 3>>);
    static_assert(can_assign_nd_v<keisan::TensorViewND<double, 3>, keisan::TensorViewND<const double, 2>>);

    EXPECT_EQ(b_expr.shape(), (std::array<std::size_t, 2>{3, 4}));
    EXPECT_EQ(t_expr.shape(), (std::array<std::size_t, 2>{3, 4}));
    EXPECT_EQ(nested.shape(), (std::array<std::size_t, 2>{3, 4}));
}

TEST(NDExprTest, BroadcastingBinaryTernaryMathAndZeroMalloc) {
    using namespace keisan::ops;
    constexpr std::size_t B = 2, R = 3, C = 5;
    std::array<double, B * R * C> a_buf{}, dst_buf{};
    std::array<double, C> bias_buf{1.0, 2.0, 3.0, 4.0, 5.0};
    std::array<double, R> row_scale_buf{10.0, 20.0, 30.0};

    for (std::size_t i = 0; i < a_buf.size(); ++i) {
        a_buf[i] = static_cast<double>(i + 1) * 0.1;
    }

    keisan::TensorViewND<const double, 3> a(a_buf.data(), {B, R, C});
    keisan::TensorViewND<const double, 1> bias(bias_buf.data(), {C});
    keisan::TensorViewND<const double, 2> row_scale(row_scale_buf.data(), {R, 1});
    keisan::TensorViewND<double, 3> dst(dst_buf.data(), {B, R, C});

    {
        ZeroMallocGuard guard("nd_expr_broadcast_fma");
        dst <<= keisan::fma(a, row_scale, bias);
    }

    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t r = 0; r < R; ++r) {
            for (std::size_t c = 0; c < C; ++c) {
                const double expected = std::fma(a(b, r, c), row_scale(r, 0), bias(c));
                EXPECT_DOUBLE_EQ(dst(b, r, c), expected);
            }
        }
    }

    // noalias(dst) <<= unary math + binary broadcast
    std::array<double, B * R * C> out_math_buf{};
    keisan::TensorViewND<double, 3> out_math(out_math_buf.data(), {B, R, C});
    {
        ZeroMallocGuard guard("nd_expr_noalias_math");
        keisan::noalias(out_math) <<= keisan::exp(a) + keisan::sin(bias) - keisan::abs(-row_scale * 0.01);
    }
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t r = 0; r < R; ++r) {
            for (std::size_t c = 0; c < C; ++c) {
                const double expected = std::exp(a(b, r, c)) + std::sin(bias(c)) - std::abs(-row_scale(r, 0) * 0.01);
                EXPECT_NEAR(out_math(b, r, c), expected, 1e-12);
            }
        }
    }

    // clamp, min, max, sqrt, log, pow
    std::array<double, C> lo_buf{0.0, 0.5, 1.0, 1.5, 2.0};
    keisan::TensorViewND<const double, 1> lo(lo_buf.data(), {C});
    keisan::noalias(out_math) <<= keisan::clamp(keisan::sqrt(keisan::max(a, 0.25)) + keisan::min(bias, 3.0), lo, 4.0);
    for (std::size_t b = 0; b < B; ++b) {
        for (std::size_t r = 0; r < R; ++r) {
            for (std::size_t c = 0; c < C; ++c) {
                const double inner = std::sqrt(std::max(a(b, r, c), 0.25)) + std::min(bias(c), 3.0);
                const double expected = std::clamp(inner, lo(c), 4.0);
                EXPECT_NEAR(out_math(b, r, c), expected, 1e-12);
            }
        }
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    std::array<double, 2> bad_buf{1.0, 2.0};
    keisan::TensorViewND<const double, 1> bad(bad_buf.data(), {2});
    EXPECT_THROW((void)(a + bad), std::invalid_argument);
    std::array<double, B * R * (C + 1)> bad_shape_buf{};
    keisan::TensorViewND<const double, 3> bad_shape(bad_shape_buf.data(), {B, R, C + 1});
    EXPECT_THROW((dst <<= bad_shape), std::invalid_argument);
#endif
}

TEST(NDExprTest, ContiguousSimdStridedNegativeStrideAndRank0) {
    using namespace keisan::ops;
    // Large contiguous fast path (exceeds AVX2/AVX-512 widths with tail)
    constexpr std::size_t R = 7, C = 19;
    std::vector<double> a_buf(R * C), b_buf(R * C), c_buf(R * C), dst_buf(R * C);
    for (std::size_t i = 0; i < R * C; ++i) {
        a_buf[i] = static_cast<double>(i) * 0.25 - 5.0;
        b_buf[i] = static_cast<double>((i * 7) % 13) - 6.0;
        c_buf[i] = 1.5 + static_cast<double>(i % 5);
    }
    keisan::TensorViewND<const double, 2> a(a_buf.data(), {R, C});
    keisan::TensorViewND<const double, 2> b(b_buf.data(), {R, C});
    keisan::TensorViewND<const double, 2> c(c_buf.data(), {R, C});
    keisan::TensorViewND<double, 2> dst(dst_buf.data(), {R, C});

    {
        ZeroMallocGuard guard("nd_expr_contig_simd");
        keisan::noalias(dst) <<= (a + b) * c - a / c;
    }
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t col = 0; col < C; ++col) {
            const double expected = (a(r, col) + b(r, col)) * c(r, col) - a(r, col) / c(r, col);
            EXPECT_NEAR(dst(r, col), expected, 1e-12);
        }
    }

    // Negative-stride reversed source and destination
    std::vector<double> rev_dst_buf(R * C, 0.0);
    keisan::TensorViewND<double, 2> rev_dst(rev_dst_buf.data(), {R, C});
    auto dst_r = rev_dst.reverse(1).reverse(0);
    auto a_r = a.reverse(1);
    auto b_t = b.reverse(0);
    keisan::noalias(dst_r) <<= a_r * 2.0 + b_t;
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t col = 0; col < C; ++col) {
            EXPECT_DOUBLE_EQ(dst_r(r, col), a_r(r, col) * 2.0 + b_t(r, col));
        }
    }

    // Broadcast-on-assign (smaller rank expr into larger rank dst)
    std::array<double, C> row_buf{};
    for (std::size_t col = 0; col < C; ++col) row_buf[col] = static_cast<double>(col + 1);
    keisan::TensorViewND<const double, 1> row_v(row_buf.data(), {C});
    dst <<= row_v * 3.0;
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t col = 0; col < C; ++col) {
            EXPECT_DOUBLE_EQ(dst(r, col), static_cast<double>(col + 1) * 3.0);
        }
    }

    // Rank 0 scalar tensor
    double s_a = 3.0, s_b = 4.0, s_out = 0.0;
    keisan::TensorViewND<const double, 0> v0a(&s_a, {});
    keisan::TensorViewND<const double, 0> v0b(&s_b, {});
    keisan::TensorViewND<double, 0> v0out(&s_out, {});
    v0out <<= v0a * v0b + 2.0;
    EXPECT_DOUBLE_EQ(s_out, 14.0);
}

TEST(NDExprTest, OverlapSafetyScratchArenaAndStrictZeroMalloc) {
    using namespace keisan::ops;
    // Exact overlap in-place
    std::array<double, 12> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<double>(i + 1);
    keisan::TensorViewND<double, 2> v(buf.data(), {3, 4});
    v <<= v * 2.0 + 1.0;
    for (std::size_t i = 0; i < buf.size(); ++i) {
        EXPECT_DOUBLE_EQ(buf[i], static_cast<double>(i + 1) * 2.0 + 1.0);
    }

    // Partial overlap: reverse in-place
    std::array<double, 12> expected_rev{};
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            expected_rev[r * 4 + c] = v(2 - r, 3 - c);
        }
    }
    v <<= v.reverse(0).reverse(1);
    for (std::size_t i = 0; i < 12; ++i) {
        EXPECT_DOUBLE_EQ(buf[i], expected_rev[i]);
    }

    // Partial overlap: square transpose in-place
    std::array<double, 16> sq_buf{};
    std::array<double, 16> sq_ref{};
    for (std::size_t i = 0; i < 16; ++i) {
        sq_buf[i] = static_cast<double>(i);
        sq_ref[i] = static_cast<double>(i);
    }
    keisan::TensorViewND<double, 2> sq(sq_buf.data(), {4, 4});
    sq <<= sq.transpose();
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            EXPECT_DOUBLE_EQ(sq(r, c), sq_ref[c * 4 + r]);
        }
    }

    // Large (> 1024) partial overlap with caller scratch & WorkspaceArena (zero malloc)
    constexpr std::size_t M = 32, N = 40; // 1280 > 1024
    std::vector<double> big(M * N), big_ref(M * N);
    for (std::size_t i = 0; i < M * N; ++i) {
        big[i] = static_cast<double>(i);
        big_ref[i] = static_cast<double>(i);
    }
    keisan::TensorViewND<double, 2> big_v(big.data(), {M, N});
    std::vector<double> scratch(M * N);
    {
        ZeroMallocGuard guard("nd_overlap_scratch");
        keisan::assign(big_v, big_v.reverse(0).reverse(1), std::span<double>(scratch));
    }
    for (std::size_t i = 0; i < M * N; ++i) {
        EXPECT_DOUBLE_EQ(big[i], big_ref[M * N - 1 - i]);
    }

    // WorkspaceArena overload
    keisan::WorkspaceArena arena(M * N * sizeof(double) + 128);
    {
        ZeroMallocGuard guard("nd_overlap_arena");
        keisan::assign(big_v, big_v.reverse(0).reverse(1), arena);
    }
    for (std::size_t i = 0; i < M * N; ++i) {
        EXPECT_DOUBLE_EQ(big[i], big_ref[i]);
    }

#if !defined(KEISAN_NO_EXCEPTIONS)
    // Insufficient scratch fails cleanly
    std::vector<double> tiny_scratch(8);
    EXPECT_THROW(
        keisan::assign(big_v, big_v.reverse(0), std::span<double>(tiny_scratch)),
        std::invalid_argument
    );
#endif
#if defined(KEISAN_STRICT_ZERO_MALLOC) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW(keisan::assign(big_v, big_v.reverse(0)), std::bad_alloc);
#endif
}

TEST(DynTensorViewAssignTest, DirectStridedNegativeStrideBroadcastAndOverlap) {
    using namespace keisan::ops;
    constexpr std::size_t R = 3, C = 4;
    std::array<double, R * C> src_buf{}, dst_buf{};
    for (std::size_t i = 0; i < R * C; ++i) src_buf[i] = static_cast<double>(i + 1);

    std::array<std::size_t, 2> sh{R, C};
    std::array<std::ptrdiff_t, 2> st{static_cast<std::ptrdiff_t>(C), 1};
    keisan::DynTensorView<double> d_src(src_buf.data(), sh, st);
    keisan::DynTensorView<double> d_dst(dst_buf.data(), sh, st);

    // Contiguous direct assign
    {
        ZeroMallocGuard guard("dyn_assign_contig");
        d_dst <<= d_src;
    }
    EXPECT_EQ(dst_buf, src_buf);

    // Negative stride assign (reversed copy)
    std::array<std::size_t, 2> r1sh{}, r2sh{};
    std::array<std::ptrdiff_t, 2> r1st{}, r2st{};
    auto d_rev = d_src.reverse(0, r1sh, r1st).reverse(1, r2sh, r2st);
    keisan::assign(d_dst, d_rev);
    for (std::size_t i = 0; i < R * C; ++i) {
        EXPECT_DOUBLE_EQ(dst_buf[i], src_buf[R * C - 1 - i]);
    }

    // In-place overlapping transpose on square DynTensorView
    std::array<double, 16> sq_buf{}, sq_ref{};
    for (std::size_t i = 0; i < 16; ++i) {
        sq_buf[i] = static_cast<double>(i);
        sq_ref[i] = static_cast<double>(i);
    }
    std::array<std::size_t, 2> sq_sh{4, 4}, tr_sh{};
    std::array<std::ptrdiff_t, 2> sq_st{4, 1}, tr_st{};
    keisan::DynTensorView<double> d_sq(sq_buf.data(), sq_sh, sq_st);
    auto d_tr = d_sq.transpose(tr_sh, tr_st);
    keisan::assign(d_sq, d_tr);
    for (std::size_t r = 0; r < 4; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            EXPECT_DOUBLE_EQ(sq_buf[r * 4 + c], sq_ref[c * 4 + r]);
        }
    }

    // Broadcast assign (1D -> 2D)
    std::array<double, C> row{100.0, 200.0, 300.0, 400.0};
    std::array<std::size_t, 1> row_sh{C};
    std::array<std::ptrdiff_t, 1> row_st{1};
    keisan::DynTensorView<const double> d_row(row.data(), row_sh, row_st);
    keisan::assign(d_dst, d_row);
    for (std::size_t r = 0; r < R; ++r) {
        for (std::size_t c = 0; c < C; ++c) {
            EXPECT_DOUBLE_EQ(dst_buf[r * C + c], row[c]);
        }
    }

    // Large (> 1024) partial overlap with caller scratch & WorkspaceArena
    constexpr std::size_t M = 32, N = 40;
    std::vector<double> big(M * N), big_ref(M * N);
    for (std::size_t i = 0; i < M * N; ++i) {
        big[i] = static_cast<double>(i);
        big_ref[i] = static_cast<double>(i);
    }
    std::array<std::size_t, 2> bsh{M, N}, br1sh{}, br2sh{};
    std::array<std::ptrdiff_t, 2> bst{static_cast<std::ptrdiff_t>(N), 1}, br1st{}, br2st{};
    keisan::DynTensorView<double> d_big(big.data(), bsh, bst);
    auto d_big_rev = d_big.reverse(0, br1sh, br1st).reverse(1, br2sh, br2st);
    std::vector<double> scratch(M * N);
    {
        ZeroMallocGuard guard("dyn_overlap_scratch");
        keisan::assign(d_big, d_big_rev, std::span<double>(scratch));
    }
    for (std::size_t i = 0; i < M * N; ++i) {
        EXPECT_DOUBLE_EQ(big[i], big_ref[M * N - 1 - i]);
    }
    keisan::WorkspaceArena arena(M * N * sizeof(double) + 128);
    {
        ZeroMallocGuard guard("dyn_overlap_arena");
        keisan::assign(d_big, d_big_rev, arena);
    }
    for (std::size_t i = 0; i < M * N; ++i) {
        EXPECT_DOUBLE_EQ(big[i], big_ref[i]);
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    std::array<std::size_t, 2> bad_sh{3, 5};
    std::array<std::ptrdiff_t, 2> bad_st{5, 1};
    std::array<double, 15> bad_buf{};
    keisan::DynTensorView<const double> d_bad(bad_buf.data(), bad_sh, bad_st);
    EXPECT_THROW(keisan::assign(d_dst, d_bad), std::invalid_argument);
#endif
}

} // namespace
