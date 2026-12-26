#include <gtest/gtest.h>

#include <keisan/kcore.hpp>
#include <keisan/kmem.hpp>
#include <keisan/views.hpp>

#include "support/zero_malloc.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

template<typename T>
inline constexpr bool can_noalias_v = requires { keisan::noalias(std::declval<T>()); };

TEST(ViewsNoAliasLeafTest, ViewByteSpan2DAnd3DAndNDAndNegativeStrideFallback) {
    using keisan::detail::ViewSpanStatus;
    using keisan::detail::view_byte_span_2d_checked;
    using keisan::detail::view_byte_span_3d_checked;
    using keisan::detail::view_byte_span_nd_checked;

    std::size_t bytes = 0;

    // 2D normal / padded / empty / overflow / zero-stride
    EXPECT_EQ(view_byte_span_2d_checked(0, 5, 5, sizeof(double), bytes), ViewSpanStatus::ok);
    EXPECT_EQ(bytes, 0u);
    EXPECT_EQ(view_byte_span_2d_checked(3, 4, 6, sizeof(double), bytes), ViewSpanStatus::ok);
    EXPECT_EQ(bytes, (2u * 6u + 4u) * sizeof(double));
    EXPECT_EQ(view_byte_span_2d_checked(1, 4, 0, sizeof(double), bytes), ViewSpanStatus::ok);
    EXPECT_EQ(bytes, 4u * sizeof(double));
    EXPECT_EQ(view_byte_span_2d_checked(2, 4, 0, sizeof(double), bytes), ViewSpanStatus::overflow);
    EXPECT_EQ(bytes, std::numeric_limits<std::size_t>::max());
    EXPECT_EQ(view_byte_span_2d_checked(
                  std::numeric_limits<std::size_t>::max(), 2, 2, sizeof(double), bytes),
              ViewSpanStatus::overflow);

    // 3D normal / padded / empty / overflow
    EXPECT_EQ(view_byte_span_3d_checked(3, 0, 2, 3, 0, sizeof(double), bytes), ViewSpanStatus::ok);
    EXPECT_EQ(bytes, 0u);
    EXPECT_EQ(view_byte_span_3d_checked(2, 3, 4, 5, 20, sizeof(double), bytes), ViewSpanStatus::ok);
    EXPECT_EQ(bytes, (3u * 20u + 2u * 5u + 2u) * sizeof(double));
    EXPECT_EQ(view_byte_span_3d_checked(2, 2, 2, 0, 4, sizeof(double), bytes), ViewSpanStatus::overflow);
    EXPECT_EQ(view_byte_span_3d_checked(2, 2, 2, 2, 0, sizeof(double), bytes), ViewSpanStatus::overflow);

    // N-D positive / empty / rank mismatch / overflow / negative-stride conservative fallback
    const std::array<std::size_t, 3> shape_ok{2, 3, 4};
    const std::array<std::ptrdiff_t, 3> strides_ok{12, 4, 1};
    EXPECT_EQ(view_byte_span_nd_checked(shape_ok, strides_ok, sizeof(double), bytes), ViewSpanStatus::ok);
    EXPECT_EQ(bytes, 24u * sizeof(double));

    const std::array<std::size_t, 3> shape_empty{2, 0, 4};
    const std::array<std::ptrdiff_t, 3> strides_neg{-12, 4, 1};
    EXPECT_EQ(view_byte_span_nd_checked(shape_empty, strides_neg, sizeof(double), bytes), ViewSpanStatus::ok);
    EXPECT_EQ(bytes, 0u);

    EXPECT_EQ(view_byte_span_nd_checked(shape_ok, strides_neg, sizeof(double), bytes),
              ViewSpanStatus::negative_stride);
    EXPECT_EQ(bytes, std::numeric_limits<std::size_t>::max());

    // Length-1 axis with negative stride is inactive and safe
    const std::array<std::size_t, 2> shape_one{1, 4};
    const std::array<std::ptrdiff_t, 2> strides_one{-8, 1};
    EXPECT_EQ(view_byte_span_nd_checked(shape_one, strides_one, sizeof(double), bytes), ViewSpanStatus::ok);
    EXPECT_EQ(bytes, 4u * sizeof(double));

    const std::array<std::ptrdiff_t, 2> strides_bad_rank{4, 1};
    EXPECT_EQ(view_byte_span_nd_checked(shape_ok, strides_bad_rank, sizeof(double), bytes),
              ViewSpanStatus::overflow);
}

TEST(ViewsNoAliasLeafTest, SignedRangeAndConservativeDisjointChecks) {
    using keisan::detail::AliasPreconditionStatus;
    using keisan::detail::ViewSpanStatus;
    using keisan::detail::check_nd_views_disjoint;
    using keisan::detail::check_view_disjoint;
    using keisan::detail::view_signed_byte_range_nd_checked;

    // Conservative fallback when forward span reports negative_stride
    EXPECT_EQ(check_view_disjoint(0x1000, std::numeric_limits<std::size_t>::max(), ViewSpanStatus::negative_stride,
                                  0x2000, 64, ViewSpanStatus::ok),
              AliasPreconditionStatus::overlap);
    // Empty view never overlaps even with negative_stride peer
    EXPECT_EQ(check_view_disjoint(0x1000, 0, ViewSpanStatus::ok,
                                  0x2000, std::numeric_limits<std::size_t>::max(), ViewSpanStatus::negative_stride),
              AliasPreconditionStatus::ok);
    // Overflow propagates as overflow
    EXPECT_EQ(check_view_disjoint(0x1000, std::numeric_limits<std::size_t>::max(), ViewSpanStatus::overflow,
                                  0x2000, 64, ViewSpanStatus::ok),
              AliasPreconditionStatus::overflow);

    // Exact signed bounding range for reversed negative-stride views
    std::array<double, 16> buf{};
    const std::array<std::size_t, 1> shape{4};
    const std::array<std::ptrdiff_t, 1> rev{-1};
    const std::array<std::ptrdiff_t, 1> fwd{1};

    std::uintptr_t lo = 0;
    std::size_t span_bytes = 0;
    const auto base = reinterpret_cast<std::uintptr_t>(buf.data() + 3);
    EXPECT_EQ(view_signed_byte_range_nd_checked(base, shape, rev, sizeof(double), lo, span_bytes),
              AliasPreconditionStatus::ok);
    EXPECT_EQ(lo, reinterpret_cast<std::uintptr_t>(buf.data()));
    EXPECT_EQ(span_bytes, 4u * sizeof(double));

    // Disjoint reversed vs forward view in same allocation
    EXPECT_EQ(check_nd_views_disjoint(
                  buf.data() + 3, shape, rev, sizeof(double),
                  buf.data() + 4, shape, fwd, sizeof(double)),
              AliasPreconditionStatus::ok);

    // Overlapping reversed vs forward view
    EXPECT_EQ(check_nd_views_disjoint(
                  buf.data() + 3, shape, rev, sizeof(double),
                  buf.data() + 2, shape, fwd, sizeof(double)),
              AliasPreconditionStatus::overlap);

    // Address underflow on negative stride
    EXPECT_EQ(view_signed_byte_range_nd_checked(std::uintptr_t{8}, shape, rev, sizeof(double), lo, span_bytes),
              AliasPreconditionStatus::overflow);
}

TEST(ViewsNoAliasProxyTest, AcceptsMutableViewsAndRejectsConstViews) {
    static_assert(can_noalias_v<keisan::MatrixView<double>>);
    static_assert(can_noalias_v<keisan::MatrixView<double, 2, 3>>);
    static_assert(!can_noalias_v<keisan::MatrixView<const double>>);
    static_assert(!can_noalias_v<keisan::MatrixView<const double, 2, 3>>);

    static_assert(can_noalias_v<keisan::TensorView3D<double>>);
    static_assert(can_noalias_v<keisan::TensorView3D<double, 2, 2, 2>>);
    static_assert(!can_noalias_v<keisan::TensorView3D<const double>>);

    static_assert(can_noalias_v<keisan::TensorViewND<double, 3>>);
    static_assert(!can_noalias_v<keisan::TensorViewND<const double, 3>>);

    static_assert(can_noalias_v<keisan::DynTensorView<double>>);
    static_assert(!can_noalias_v<keisan::DynTensorView<const double>>);

    static_assert(can_noalias_v<std::span<keisan::TensorView3D<double>>>);
    static_assert(!can_noalias_v<std::span<const keisan::TensorView3D<double>>>);
    static_assert(!can_noalias_v<std::span<keisan::TensorView3D<const double>>>);

    static_assert(std::is_trivially_copyable_v<keisan::NoAliasProxy<keisan::MatrixView<double>>>);
    static_assert(std::is_trivially_copyable_v<keisan::NoAliasProxy<keisan::TensorView3D<double>>>);
    static_assert(std::is_trivially_copyable_v<keisan::NoAliasProxy<keisan::TensorViewND<double, 3>>>);
    static_assert(std::is_trivially_copyable_v<keisan::NoAliasProxy<keisan::DynTensorView<double>>>);
    static_assert(std::is_trivially_copyable_v<keisan::NoAliasProxy<std::span<keisan::TensorView3D<double>>>>);
    SUCCEED();
}

TEST(ViewsNoAliasOpsTest, MatvecAndTransposedAcceptNoAliasTargets) {
    // 3x4 row-major matrix embedded in a padded 3x6 buffer (strided)
    std::array<double, 18> mat_buf{
        1, 2, 3, 4, -99, -99,
        5, 6, 7, 8, -99, -99,
        9, 10, 11, 12, -99, -99
    };
    keisan::MatrixView<const double> A(mat_buf.data(), 3, 4, 6);
    std::array<double, 4> x{1, -1, 2, 0.5};
    std::array<double, 3> y_ref{7.0, 17.0, 27.0};

    std::array<double, 3> y_arr{};
    keisan::matvec(A, std::span<const double>(x), keisan::noalias(y_arr));
    for (std::size_t r = 0; r < 3; ++r) {
        EXPECT_DOUBLE_EQ(y_arr[r], y_ref[r]);
    }

    std::vector<double> y_vec(3, 0.0);
    {
        ZeroMallocGuard guard("matvec_noalias_vec");
        keisan::matvec(A, std::span<const double>(x), keisan::noalias(y_vec));
    }
    for (std::size_t r = 0; r < 3; ++r) {
        EXPECT_DOUBLE_EQ(y_vec[r], y_ref[r]);
    }

    std::array<double, 3> y_span_buf{};
    std::span<double> y_sp(y_span_buf);
    keisan::matvec(A, std::span<const double>(x), keisan::noalias(y_sp));
    for (std::size_t r = 0; r < 3; ++r) {
        EXPECT_DOUBLE_EQ(y_sp[r], y_ref[r]);
    }

    // Transposed: A^T * xt
    std::array<double, 3> xt{1.0, 2.0, -1.0};
    std::array<double, 4> yt_ref{2.0, 4.0, 6.0, 8.0};
    std::array<double, 4> yt_arr{};
    keisan::matvec_transposed(A, std::span<const double>(xt), keisan::noalias(yt_arr));
    for (std::size_t c = 0; c < 4; ++c) {
        EXPECT_DOUBLE_EQ(yt_arr[c], yt_ref[c]);
    }
    std::vector<double> yt_vec(4, 0.0);
    keisan::matvec_transposed(A, std::span<const double>(xt), keisan::noalias(yt_vec));
    for (std::size_t c = 0; c < 4; ++c) {
        EXPECT_DOUBLE_EQ(yt_vec[c], yt_ref[c]);
    }
}

TEST(ViewsNoAliasOpsTest, GemmAcceptsNoAliasMatrixViewAndAllScratchModes) {
    // A = [1 2 3; 4 5 6] (2x3), B = [7 8; 9 10; 11 12] (3x2)
    // A*B = [58 64; 139 154]
    std::array<double, 6> a_buf{1, 2, 3, 4, 5, 6};
    std::array<double, 6> b_buf{7, 8, 9, 10, 11, 12};
    keisan::MatrixView<const double> A(a_buf.data(), 2, 3);
    keisan::MatrixView<const double> B(b_buf.data(), 3, 2);

    std::array<double, 8> c_buf{};
    std::ranges::fill(c_buf, -5.0);
    keisan::MatrixView<double> C(c_buf.data(), 2, 2, 4);

    // Convenience overload
    keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans, 2.0, A, B, 0.0, keisan::noalias(C));
    EXPECT_DOUBLE_EQ(C(0, 0), 116.0);
    EXPECT_DOUBLE_EQ(C(0, 1), 128.0);
    EXPECT_DOUBLE_EQ(C(1, 0), 278.0);
    EXPECT_DOUBLE_EQ(C(1, 1), 308.0);
    EXPECT_DOUBLE_EQ(c_buf[2], -5.0);

    // Explicit scratch overload with beta != 0
    const std::size_t need = keisan::gemm_scratch_size<double>(2, 2, 3);
    std::vector<double> scratch(need, 0.0);
    {
        ZeroMallocGuard guard("gemm_noalias_scratch");
        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     1.0, A, B, 0.5, keisan::noalias(C), std::span<double>(scratch));
    }
    EXPECT_DOUBLE_EQ(C(0, 0), 116.0);
    EXPECT_DOUBLE_EQ(C(0, 1), 128.0);
    EXPECT_DOUBLE_EQ(C(1, 0), 278.0);
    EXPECT_DOUBLE_EQ(C(1, 1), 308.0);

    // Arena overload
    keisan::WorkspaceArena arena(4096);
    keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                 1.0, A, B, 0.0, keisan::noalias(C), arena);
    EXPECT_DOUBLE_EQ(C(0, 0), 58.0);
    EXPECT_DOUBLE_EQ(C(0, 1), 64.0);
    EXPECT_DOUBLE_EQ(C(1, 0), 139.0);
    EXPECT_DOUBLE_EQ(C(1, 1), 154.0);
}

TEST(ViewsNoAliasOpsTest, ContractAxisAndBatchedAcceptNoAlias) {
    // 2x2x2 input tensor, identity-ish 2x2 operator [2 0; 1 3]
    std::array<double, 4> op_buf{2, 0, 1, 3};
    keisan::MatrixView<const double> op(op_buf.data(), 2, 2);

    std::array<double, 8> in0{1, 2, 3, 4, 5, 6, 7, 8};
    std::array<double, 8> in1{2, 1, 4, 3, 6, 5, 8, 7};
    std::array<double, 8> out0{};
    std::array<double, 8> out1{};
    std::array<double, 8> ref0{};
    std::array<double, 8> ref1{};

    keisan::TensorView3D<const double> in_v0(in0.data(), 2, 2, 2);
    keisan::TensorView3D<const double> in_v1(in1.data(), 2, 2, 2);
    keisan::TensorView3D<double> out_v0(out0.data(), 2, 2, 2);
    keisan::TensorView3D<double> out_v1(out1.data(), 2, 2, 2);
    keisan::TensorView3D<double> ref_v0(ref0.data(), 2, 2, 2);
    keisan::TensorView3D<double> ref_v1(ref1.data(), 2, 2, 2);

    keisan::contract_axis<keisan::Axis::X>(op, in_v0, ref_v0);
    keisan::contract_axis<keisan::Axis::X>(op, in_v0, keisan::noalias(out_v0));
    EXPECT_EQ(out0, ref0);

    keisan::contract_axis<keisan::Axis::Y>(op, in_v0, ref_v0);
    keisan::contract_axis<keisan::Axis::Y>(op, in_v0, keisan::noalias(out_v0));
    EXPECT_EQ(out0, ref0);

    keisan::contract_axis<keisan::Axis::Z>(op, in_v0, ref_v0);
    keisan::contract_axis<keisan::Axis::Z>(op, in_v0, keisan::noalias(out_v0));
    EXPECT_EQ(out0, ref0);

    // Batched view overload
    std::array<keisan::TensorView3D<const double>, 2> in_batch{in_v0, in_v1};
    std::array<keisan::TensorView3D<double>, 2> out_batch{out_v0, out_v1};
    std::array<keisan::TensorView3D<double>, 2> ref_batch{ref_v0, ref_v1};
    keisan::contract_axis_batched<keisan::Axis::X>(
        op, std::span<const keisan::TensorView3D<const double>>(in_batch),
        std::span<keisan::TensorView3D<double>>(ref_batch));
    keisan::contract_axis_batched<keisan::Axis::X>(
        op, std::span<const keisan::TensorView3D<const double>>(in_batch),
        keisan::noalias(std::span<keisan::TensorView3D<double>>(out_batch)));
    EXPECT_EQ(out0, ref0);
    EXPECT_EQ(out1, ref1);

    // Batched flat-buffer overload
    std::array<double, 16> flat_in{};
    std::copy(in0.begin(), in0.end(), flat_in.begin());
    std::copy(in1.begin(), in1.end(), flat_in.begin() + 8);
    std::array<double, 16> flat_out{};
    keisan::contract_axis_batched<keisan::Axis::X>(
        op, std::span<const double>(flat_in), keisan::noalias(std::span<double>(flat_out)), 2, 2, 2, 2);
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_DOUBLE_EQ(flat_out[i], ref0[i]);
        EXPECT_DOUBLE_EQ(flat_out[8 + i], ref1[i]);
    }
}

TEST(ViewsNoAliasOpsTest, ContractNdAcceptsNoAliasAndDisjointNegativeStride) {
    // 2x3 * 3x2 via TensorViewND and DynTensorView
    std::array<double, 6> a_buf{1, 2, 3, 4, 5, 6};
    std::array<double, 6> b_buf{7, 8, 9, 10, 11, 12};
    std::array<double, 4> c_buf{};
    std::array<double, 4> c_ref{58, 64, 139, 154};

    keisan::TensorViewND<const double, 2> A(a_buf.data(), {2, 3});
    keisan::TensorViewND<const double, 2> B(b_buf.data(), {3, 2});
    keisan::TensorViewND<double, 2> C(c_buf.data(), {2, 2});

    const std::array<std::size_t, 1> axes_a{1};
    const std::array<std::size_t, 1> axes_b{0};

    // Convenience overload
    keisan::contract_nd(A, B, keisan::noalias(C), axes_a, axes_b);
    EXPECT_EQ(c_buf, c_ref);

    // Explicit empty scratch hits direct noalias path (zero malloc)
    std::ranges::fill(c_buf, 0.0);
    {
        ZeroMallocGuard guard("contract_nd_noalias_direct");
        keisan::contract_nd(A, B, keisan::noalias(C), axes_a, axes_b, 1.0, 0.0, std::span<double>{});
    }
    EXPECT_EQ(c_buf, c_ref);

    // Explicit arena overload
    keisan::WorkspaceArena arena(16384);
    keisan::contract_nd(A, B, keisan::noalias(C), axes_a, axes_b, arena, 1.0, 1.0);
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(c_buf[i], 2.0 * c_ref[i]);
    }

    // Disjoint negative-stride reversed A view must succeed under noalias (no false abort!)
    std::array<double, 12> combined{6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0};
    const std::array<std::size_t, 2> rev_shape{2, 3};
    const std::array<std::ptrdiff_t, 2> rev_strides{-3, -1};
    keisan::TensorViewND<const double, 2> A_rev(combined.data() + 5, rev_shape, rev_strides);
    keisan::TensorViewND<double, 2> C_sep(combined.data() + 6, {2, 2});
    keisan::contract_nd(A_rev, B, keisan::noalias(C_sep), axes_a, axes_b, 1.0, 0.0, std::span<double>{});
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(combined[6 + i], c_ref[i]);
    }

    // DynTensorView noalias direct & scratch paths
    const std::array<std::size_t, 2> dyn_a_sh{2, 3};
    const std::array<std::ptrdiff_t, 2> dyn_a_st{3, 1};
    const std::array<std::size_t, 2> dyn_b_sh{3, 2};
    const std::array<std::ptrdiff_t, 2> dyn_b_st{2, 1};
    const std::array<std::size_t, 2> dyn_c_sh{2, 2};
    const std::array<std::ptrdiff_t, 2> dyn_c_st{2, 1};
    keisan::DynTensorView<const double> dA(a_buf.data(), dyn_a_sh, dyn_a_st);
    keisan::DynTensorView<const double> dB(b_buf.data(), dyn_b_sh, dyn_b_st);
    std::array<double, 4> dc_buf{};
    keisan::DynTensorView<double> dC(dc_buf.data(), dyn_c_sh, dyn_c_st);
    keisan::contract_nd(dA, dB, keisan::noalias(dC), axes_a, axes_b);
    EXPECT_EQ(dc_buf, c_ref);

    // Non-noalias aliased call remains bit-accurate with scratch (C aliases A)
    std::array<double, 6> alias_buf{1, 2, 3, 4, 5, 6};
    keisan::TensorViewND<const double, 2> A_alias(alias_buf.data(), {2, 3});
    keisan::TensorViewND<double, 2> C_alias(alias_buf.data(), {2, 2});
    const std::size_t need = keisan::contract_nd_scratch_size<double>(
        std::span<const std::size_t>(dyn_a_sh),
        std::span<const std::size_t>(dyn_b_sh),
        std::span<const std::size_t>(axes_a),
        std::span<const std::size_t>(axes_b));
    std::vector<double> nd_scratch(need, 0.0);
    keisan::contract_nd(A_alias, B, C_alias, axes_a, axes_b, 1.0, 0.0, std::span<double>(nd_scratch));
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(alias_buf[i], c_ref[i]);
    }
}

TEST(ViewsNoAliasOpsTest, NonNoAliasStrictZeroMallocFailsCleanlyWithoutScratch) {
#if defined(KEISAN_STRICT_ZERO_MALLOC) && !defined(KEISAN_NO_EXCEPTIONS)
    // matvec: large aliased buffer (> 128 stack cap) without scratch throws bad_alloc
    constexpr std::size_t n = 160;
    std::vector<double> mat(n * n, 1.0);
    std::vector<double> vec(n, 1.0);
    keisan::MatrixView<const double> A(mat.data(), n, n);
    EXPECT_THROW(
        keisan::matvec(A, std::span<const double>(vec), std::span<double>(vec)),
        std::bad_alloc);

    // gemm: large aliased C (> 1024 stack cap) throws bad_alloc under strict zero-malloc
    constexpr std::size_t m = 36;
    std::vector<double> gA(m * m, 1.0);
    std::vector<double> gB(m * m, 1.0);
    keisan::MatrixView<const double> mvA(gA.data(), m, m);
    keisan::MatrixView<const double> mvB(gB.data(), m, m);
    keisan::MatrixView<double> mvC(gA.data(), m, m);
    const std::size_t gneed = keisan::gemm_scratch_size<double>(m, m, m);
    std::vector<double> gscratch(gneed, 0.0);
    EXPECT_THROW(
        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     1.0, mvA, mvB, 0.0, mvC, std::span<double>(gscratch)),
        std::bad_alloc);

    // contract_nd: aliased direct path without sufficient scratch throws invalid_argument
    std::array<double, 6> a_buf{1, 2, 3, 4, 5, 6};
    std::array<double, 6> b_buf{7, 8, 9, 10, 11, 12};
    keisan::TensorViewND<const double, 2> tA(a_buf.data(), {2, 3});
    keisan::TensorViewND<const double, 2> tB(b_buf.data(), {3, 2});
    keisan::TensorViewND<double, 2> tC(a_buf.data(), {2, 2});
    EXPECT_THROW(
        keisan::contract_nd(tA, tB, tC, std::array<std::size_t, 1>{1},
                            std::array<std::size_t, 1>{0}, 1.0, 0.0, std::span<double>{}),
        std::invalid_argument);
#else
    // Arena capacity exceeded always fails cleanly without allocating
    keisan::WorkspaceArena tiny_arena(8);
#if !defined(KEISAN_NO_EXCEPTIONS)
    constexpr std::size_t n = 160;
    std::vector<double> mat(n * n, 1.0);
    std::vector<double> vec(n, 1.0);
    keisan::MatrixView<const double> A(mat.data(), n, n);
    EXPECT_THROW(
        keisan::matvec(A, std::span<const double>(vec), std::span<double>(vec), tiny_arena),
        std::length_error);

    std::vector<double> gA(16 * 16, 1.0);
    std::vector<double> gB(16 * 16, 1.0);
    std::vector<double> gC(16 * 16, 0.0);
    keisan::MatrixView<const double> mvA(gA.data(), 16, 16);
    keisan::MatrixView<const double> mvB(gB.data(), 16, 16);
    keisan::MatrixView<double> mvC(gC.data(), 16, 16);
    EXPECT_THROW(
        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     1.0, mvA, mvB, 0.0, mvC, tiny_arena),
        std::length_error);

    std::array<double, 6> a_buf{1, 2, 3, 4, 5, 6};
    std::array<double, 6> b_buf{7, 8, 9, 10, 11, 12};
    std::array<double, 4> c_buf{};
    keisan::TensorViewND<const double, 2> tA(a_buf.data(), {2, 3});
    keisan::TensorViewND<const double, 2> tB(b_buf.data(), {3, 2});
    keisan::TensorViewND<double, 2> tC(c_buf.data(), {2, 2});
    EXPECT_THROW(
        keisan::contract_nd(tA, tB, tC, std::array<std::size_t, 1>{1},
                            std::array<std::size_t, 1>{0}, tiny_arena),
        std::length_error);
#else
    SUCCEED();
#endif
#endif
}

} // namespace
