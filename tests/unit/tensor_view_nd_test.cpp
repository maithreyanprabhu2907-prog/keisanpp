#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

#include "keisan/views.hpp"

#include "../support/zero_malloc.hpp"

namespace {

using keisan::detail::ViewCheckStatus;

TEST(TensorViewNDLeafChecksTest, RankMatch) {
    EXPECT_EQ(keisan::detail::check_nd_rank_match(0, 0), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_rank_match(3, 3), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_rank_match(2, 3), ViewCheckStatus::rank_mismatch);
    EXPECT_EQ(keisan::detail::check_nd_rank_match(4, 1), ViewCheckStatus::rank_mismatch);
}

TEST(TensorViewNDLeafChecksTest, ShapeNumelAndOverflow) {
    std::size_t numel = 999;

    // Empty rank-0 scalar has numel == 1
    const std::array<std::size_t, 0> scalar_shape{};
    EXPECT_EQ(keisan::detail::check_nd_shape(scalar_shape, numel), ViewCheckStatus::ok);
    EXPECT_EQ(numel, 1u);

    // Normal shape
    const std::array<std::size_t, 3> normal{2, 3, 4};
    EXPECT_EQ(keisan::detail::check_nd_shape(normal, numel), ViewCheckStatus::ok);
    EXPECT_EQ(numel, 24u);

    // Zero extent yields numel == 0
    const std::array<std::size_t, 3> with_zero{2, 0, 5};
    EXPECT_EQ(keisan::detail::check_nd_shape(with_zero, numel), ViewCheckStatus::ok);
    EXPECT_EQ(numel, 0u);

    // Overflow detected before wrap
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    const std::array<std::size_t, 2> overflow2{kMaxSz, 2};
    EXPECT_EQ(keisan::detail::check_nd_shape(overflow2, numel), ViewCheckStatus::overflow);

    const std::array<std::size_t, 3> overflow_before_zero{kMaxSz, 2, 0};
    EXPECT_EQ(keisan::detail::check_nd_shape(overflow_before_zero, numel), ViewCheckStatus::overflow);
}

TEST(TensorViewNDLeafChecksTest, DataPointerInvariant) {
    int value = 42;
    EXPECT_EQ(keisan::detail::check_nd_data_pointer(nullptr, 0), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_data_pointer(&value, 0), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_data_pointer(&value, 1), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_data_pointer(nullptr, 1), ViewCheckStatus::null_pointer);
    EXPECT_EQ(keisan::detail::check_nd_data_pointer(nullptr, 16), ViewCheckStatus::null_pointer);
}

TEST(TensorViewNDLeafChecksTest, ContiguousStridesAndNoSaturationOnOverflow) {
    constexpr auto kMaxDiff = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

    // Normal 3D row-major contiguous strides
    std::array<std::ptrdiff_t, 3> strides3{};
    std::size_t numel = 0;
    EXPECT_EQ(
        keisan::detail::compute_nd_contiguous_strides_checked(
            std::array<std::size_t, 3>{2, 3, 4}, strides3, numel
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(numel, 24u);
    EXPECT_EQ(strides3, (std::array<std::ptrdiff_t, 3>{12, 4, 1}));

    // Rank-0 contiguous
    std::array<std::ptrdiff_t, 0> strides0{};
    EXPECT_EQ(
        keisan::detail::compute_nd_contiguous_strides_checked(
            std::array<std::size_t, 0>{}, strides0, numel
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(numel, 1u);

    // Regression: old implementation saturated intermediate stride to PTRDIFF_MAX and returned true.
    std::array<std::ptrdiff_t, 3> bad_strides{};
    EXPECT_EQ(
        keisan::detail::compute_nd_contiguous_strides_checked(
            std::array<std::size_t, 3>{0, 2, kMaxDiff}, bad_strides, numel
        ),
        ViewCheckStatus::overflow
    );

    EXPECT_EQ(
        keisan::detail::compute_nd_contiguous_strides_checked(
            std::array<std::size_t, 3>{2, 0, kMaxDiff}, bad_strides, numel
        ),
        ViewCheckStatus::overflow
    );

    // Total fits in size_t (2 * PTRDIFF_MAX = SIZE_MAX - 1) but max offset exceeds PTRDIFF_MAX.
    std::array<std::ptrdiff_t, 2> bad_strides2{};
    EXPECT_EQ(
        keisan::detail::compute_nd_contiguous_strides_checked(
            std::array<std::size_t, 2>{kMaxDiff, 2}, bad_strides2, numel
        ),
        ViewCheckStatus::overflow
    );

    // Valid 1D outermost extent {PTRDIFF_MAX + 1}: max reachable offset is PTRDIFF_MAX, stride is {1}.
    std::array<std::ptrdiff_t, 1> max_valid_strides1{};
    EXPECT_EQ(
        keisan::detail::compute_nd_contiguous_strides_checked(
            std::array<std::size_t, 1>{kMaxDiff + 1}, max_valid_strides1, numel
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(numel, kMaxDiff + 1);
    EXPECT_EQ(max_valid_strides1, (std::array<std::ptrdiff_t, 1>{1}));

    // {PTRDIFF_MAX + 2} exceeds max reachable offset PTRDIFF_MAX.
    EXPECT_EQ(
        keisan::detail::compute_nd_contiguous_strides_checked(
            std::array<std::size_t, 1>{kMaxDiff + 2}, max_valid_strides1, numel
        ),
        ViewCheckStatus::overflow
    );
}

TEST(TensorViewNDLeafChecksTest, StridesValidationPositiveNegativeAndOverflow) {
    constexpr std::ptrdiff_t kMaxDiff = std::numeric_limits<std::ptrdiff_t>::max();
    constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();

    // Valid positive and negative strides
    EXPECT_EQ(
        keisan::detail::check_nd_strides(
            std::array<std::size_t, 3>{2, 3, 4},
            std::array<std::ptrdiff_t, 3>{12, -4, 1}
        ),
        ViewCheckStatus::ok
    );

    // Rank mismatch
    EXPECT_EQ(
        keisan::detail::check_nd_strides(
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 3>{6, 3, 1}
        ),
        ViewCheckStatus::rank_mismatch
    );

    // Empty view ignores stride magnitudes
    EXPECT_EQ(
        keisan::detail::check_nd_strides(
            std::array<std::size_t, 2>{0, 2},
            std::array<std::ptrdiff_t, 2>{kMaxDiff, kMinDiff}
        ),
        ViewCheckStatus::ok
    );

    // Single-element axis ignores PTRDIFF_MIN stride (index is always 0)
    EXPECT_EQ(
        keisan::detail::check_nd_strides(
            std::array<std::size_t, 1>{1},
            std::array<std::ptrdiff_t, 1>{kMinDiff}
        ),
        ViewCheckStatus::ok
    );

    // Two-element axis with PTRDIFF_MAX + PTRDIFF_MAX overflows ptrdiff_t
    EXPECT_EQ(
        keisan::detail::check_nd_strides(
            std::array<std::size_t, 2>{2, 2},
            std::array<std::ptrdiff_t, 2>{kMaxDiff, 1}
        ),
        ViewCheckStatus::overflow
    );

    // Negative stride overflow without UB on PTRDIFF_MIN
    EXPECT_EQ(
        keisan::detail::check_nd_strides(
            std::array<std::size_t, 2>{2, 2},
            std::array<std::ptrdiff_t, 2>{kMinDiff, -1}
        ),
        ViewCheckStatus::overflow
    );
    EXPECT_EQ(
        keisan::detail::check_nd_strides(
            std::array<std::size_t, 1>{3},
            std::array<std::ptrdiff_t, 1>{kMinDiff}
        ),
        ViewCheckStatus::overflow
    );
    // Exact PTRDIFF_MIN reachable via single negative step (extent 2 -> indices 0, 1)
    EXPECT_EQ(
        keisan::detail::check_nd_strides(
            std::array<std::size_t, 1>{2},
            std::array<std::ptrdiff_t, 1>{kMinDiff}
        ),
        ViewCheckStatus::ok
    );
}

TEST(TensorViewNDLeafChecksTest, LinearOffsetCheckedAndFast) {
    constexpr std::ptrdiff_t kMaxDiff = std::numeric_limits<std::ptrdiff_t>::max();
    constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();

    std::ptrdiff_t off = 0;
    EXPECT_EQ(
        keisan::detail::compute_nd_linear_offset_checked(
            std::array<std::size_t, 3>{1, 2, 3},
            std::array<std::ptrdiff_t, 3>{12, 4, 1},
            off
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(off, 23);

    // Fast helper matches exact literal
    EXPECT_EQ(
        keisan::detail::compute_nd_linear_offset<3>(
            std::array<std::size_t, 3>{1, 2, 3},
            std::array<std::ptrdiff_t, 3>{12, 4, 1}
        ),
        23
    );

    // Negative stride exact value
    EXPECT_EQ(
        keisan::detail::compute_nd_linear_offset_checked(
            std::array<std::size_t, 2>{2, 1},
            std::array<std::ptrdiff_t, 2>{-5, 2},
            off
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(off, -8);

    // Exact PTRDIFF_MIN
    EXPECT_EQ(
        keisan::detail::compute_nd_linear_offset_checked(
            std::array<std::size_t, 1>{1},
            std::array<std::ptrdiff_t, 1>{kMinDiff},
            off
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(off, kMinDiff);

    // Overflow checks
    EXPECT_EQ(
        keisan::detail::compute_nd_linear_offset_checked(
            std::array<std::size_t, 2>{1, 1},
            std::array<std::ptrdiff_t, 2>{kMaxDiff, 1},
            off
        ),
        ViewCheckStatus::overflow
    );
    EXPECT_EQ(
        keisan::detail::compute_nd_linear_offset_checked(
            std::array<std::size_t, 1>{2},
            std::array<std::ptrdiff_t, 1>{kMinDiff},
            off
        ),
        ViewCheckStatus::overflow
    );
    EXPECT_EQ(
        keisan::detail::compute_nd_linear_offset_checked(
            std::array<std::size_t, 1>{0},
            std::array<std::ptrdiff_t, 2>{1, 2},
            off
        ),
        ViewCheckStatus::rank_mismatch
    );
}

// ============================================================================
// Compile-time type checks for explicit converting constructors & const safety
// ============================================================================

static_assert(std::is_constructible_v<keisan::TensorViewND<double, 2>, const keisan::MatrixView<double>&>);
static_assert(!std::is_convertible_v<const keisan::MatrixView<double>&, keisan::TensorViewND<double, 2>>);
static_assert(std::is_constructible_v<keisan::TensorViewND<const double, 2>, const keisan::MatrixView<double>&>);
static_assert(!std::is_convertible_v<const keisan::MatrixView<double>&, keisan::TensorViewND<const double, 2>>);
static_assert(!std::is_constructible_v<keisan::TensorViewND<double, 2>, const keisan::MatrixView<const double>&>);
static_assert(std::is_constructible_v<keisan::TensorViewND<const double, 2>, const keisan::MatrixView<const double, 2, 3>&>);
static_assert(!std::is_constructible_v<keisan::TensorViewND<double, 3>, const keisan::MatrixView<double>&>);

static_assert(std::is_constructible_v<keisan::TensorViewND<double, 3>, const keisan::TensorView3D<double>&>);
static_assert(!std::is_convertible_v<const keisan::TensorView3D<double>&, keisan::TensorViewND<double, 3>>);
static_assert(std::is_constructible_v<keisan::TensorViewND<const double, 3>, const keisan::TensorView3D<double>&>);
static_assert(!std::is_convertible_v<const keisan::TensorView3D<double>&, keisan::TensorViewND<const double, 3>>);
static_assert(!std::is_constructible_v<keisan::TensorViewND<double, 3>, const keisan::TensorView3D<const double>&>);
static_assert(std::is_constructible_v<keisan::TensorViewND<const double, 3>, const keisan::TensorView3D<const double, 2, 3, 4>&>);
static_assert(!std::is_constructible_v<keisan::TensorViewND<double, 2>, const keisan::TensorView3D<double>&>);

TEST(TensorViewNDConversionTest, MatrixViewDynamicStaticAndPadded) {
    // 3x4 logical matrix embedded in row_stride=6 buffer
    std::vector<double> buf(3 * 6, -1.0);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            buf[r * 6 + c] = static_cast<double>(r * 10 + c + 1);
        }
    }

    keisan::MatrixView<double> mv(buf.data(), 3, 4, 6);
    keisan::MatrixView<const double> cmv = mv;

    {
        ZeroMallocGuard guard("matrix_view_as_nd");
        auto nd_from_method = mv.view_as_nd();
        keisan::TensorViewND<double, 2> nd_from_ctor(mv);
        keisan::TensorViewND<const double, 2> cnd_from_mut(mv);
        auto cnd_from_const = cmv.view_as_nd();

        static_assert(std::is_same_v<decltype(nd_from_method), keisan::TensorViewND<double, 2>>);
        static_assert(std::is_same_v<decltype(cnd_from_const), keisan::TensorViewND<const double, 2>>);

        EXPECT_EQ(nd_from_method.data(), mv.data());
        EXPECT_EQ(nd_from_method.shape(), (std::array<std::size_t, 2>{3, 4}));
        EXPECT_EQ(nd_from_method.strides(), (std::array<std::ptrdiff_t, 2>{6, 1}));
        EXPECT_EQ(nd_from_method.size(), 12u);

        EXPECT_EQ(nd_from_ctor.shape(), (std::array<std::size_t, 2>{3, 4}));
        EXPECT_EQ(nd_from_ctor.strides(), (std::array<std::ptrdiff_t, 2>{6, 1}));
        EXPECT_EQ(cnd_from_mut.data(), mv.data());
        EXPECT_EQ(cnd_from_const.data(), cmv.data());

        for (std::size_t r = 0; r < 3; ++r) {
            for (std::size_t c = 0; c < 4; ++c) {
                EXPECT_DOUBLE_EQ(nd_from_method(r, c), mv(r, c));
                EXPECT_DOUBLE_EQ(nd_from_ctor(r, c), mv(r, c));
                EXPECT_DOUBLE_EQ(cnd_from_mut(r, c), cmv(r, c));
                EXPECT_DOUBLE_EQ(cnd_from_const(r, c), cmv(r, c));
            }
        }
        nd_from_method(1, 2) = 999.0;
        EXPECT_DOUBLE_EQ(mv(1, 2), 999.0);
    }

    // Static MatrixView<T, 2, 3>
    std::array<double, 6> sbuf{1, 2, 3, 4, 5, 6};
    keisan::MatrixView<double, 2, 3> smv(sbuf.data());
    auto snd = smv.view_as_nd();
    EXPECT_EQ(snd.shape(), (std::array<std::size_t, 2>{2, 3}));
    EXPECT_EQ(snd.strides(), (std::array<std::ptrdiff_t, 2>{3, 1}));
    EXPECT_DOUBLE_EQ(snd(1, 2), 6.0);

    // Empty MatrixView
    keisan::MatrixView<double> emv(nullptr, 0, 4);
    auto end = emv.view_as_nd();
    EXPECT_EQ(end.data(), nullptr);
    EXPECT_EQ(end.shape(), (std::array<std::size_t, 2>{0, 4}));
    EXPECT_EQ(end.size(), 0u);
}

TEST(TensorViewNDConversionTest, TensorView3DDynamicStaticAndPadded) {
    // Logical (nx=2, ny=3, nz=4) with padded stride_y=3, stride_z=12
    constexpr std::size_t nx = 2, ny = 3, nz = 4;
    constexpr std::size_t stride_y = 3, stride_z = 12;
    std::vector<double> buf(nz * stride_z, -1.0);
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                buf[x + y * stride_y + z * stride_z] = static_cast<double>(z * 100 + y * 10 + x + 1);
            }
        }
    }

    keisan::TensorView3D<double> tv(buf.data(), nx, ny, nz, stride_y, stride_z);
    keisan::TensorView3D<const double> ctv = tv;

    {
        ZeroMallocGuard guard("tensor3d_view_as_nd");
        auto nd_from_method = tv.view_as_nd();
        keisan::TensorViewND<double, 3> nd_from_ctor(tv);
        keisan::TensorViewND<const double, 3> cnd_from_mut(tv);
        auto cnd_from_const = ctv.view_as_nd();

        static_assert(std::is_same_v<decltype(nd_from_method), keisan::TensorViewND<double, 3>>);
        static_assert(std::is_same_v<decltype(cnd_from_const), keisan::TensorViewND<const double, 3>>);

        // ADR 0003: extents (nx, ny, nz), strides (1, stride_y, stride_z) so nd(x,y,z) == tv(x,y,z)
        EXPECT_EQ(nd_from_method.data(), tv.data());
        EXPECT_EQ(nd_from_method.shape(), (std::array<std::size_t, 3>{nx, ny, nz}));
        EXPECT_EQ(nd_from_method.strides(), (std::array<std::ptrdiff_t, 3>{1, static_cast<std::ptrdiff_t>(stride_y), static_cast<std::ptrdiff_t>(stride_z)}));
        EXPECT_EQ(nd_from_method.size(), nx * ny * nz);

        EXPECT_EQ(nd_from_ctor.shape(), (std::array<std::size_t, 3>{nx, ny, nz}));
        EXPECT_EQ(nd_from_ctor.strides(), nd_from_method.strides());
        EXPECT_EQ(cnd_from_mut.data(), tv.data());
        EXPECT_EQ(cnd_from_const.data(), ctv.data());

        for (std::size_t z = 0; z < nz; ++z) {
            for (std::size_t y = 0; y < ny; ++y) {
                for (std::size_t x = 0; x < nx; ++x) {
                    EXPECT_DOUBLE_EQ(nd_from_method(x, y, z), tv(x, y, z));
                    EXPECT_DOUBLE_EQ(nd_from_ctor(x, y, z), tv(x, y, z));
                    EXPECT_DOUBLE_EQ(cnd_from_mut(x, y, z), ctv(x, y, z));
                    EXPECT_DOUBLE_EQ(cnd_from_const(x, y, z), ctv(x, y, z));
                }
            }
        }
        nd_from_method(1, 2, 3) = 777.0;
        EXPECT_DOUBLE_EQ(tv(1, 2, 3), 777.0);
    }

    // Static TensorView3D<T, 2, 2, 2>
    std::array<double, 8> sbuf{0, 1, 2, 3, 4, 5, 6, 7};
    keisan::TensorView3D<double, 2, 2, 2> stv(sbuf.data());
    auto snd = stv.view_as_nd();
    EXPECT_EQ(snd.shape(), (std::array<std::size_t, 3>{2, 2, 2}));
    EXPECT_EQ(snd.strides(), (std::array<std::ptrdiff_t, 3>{1, 2, 4}));
    EXPECT_DOUBLE_EQ(snd(1, 0, 1), stv(1, 0, 1));

    // Empty TensorView3D
    keisan::TensorView3D<double> etv(nullptr, 2, 0, 3);
    auto end = etv.view_as_nd();
    EXPECT_EQ(end.data(), nullptr);
    EXPECT_EQ(end.shape(), (std::array<std::size_t, 3>{2, 0, 3}));
    EXPECT_EQ(end.size(), 0u);
}

TEST(TensorViewNDConversionTest, NoOverloadAmbiguityWithExistingOps) {
    std::vector<double> a_buf{1, 2, 3, 4, 5, 6};
    std::vector<double> x_buf{1, 1, 1};
    std::vector<double> y_buf(2, 0.0);
    keisan::MatrixView<const double> A(a_buf.data(), 2, 3);
    keisan::matvec(A, std::span<const double>(x_buf), std::span<double>(y_buf));
    EXPECT_DOUBLE_EQ(y_buf[0], 6.0);
    EXPECT_DOUBLE_EQ(y_buf[1], 15.0);

    std::vector<double> t_buf(8, 1.0);
    std::vector<double> out_buf(8, 0.0);
    std::vector<double> op_buf{1, 0, 0, 1};
    keisan::TensorView3D<const double> t_in(t_buf.data(), 2, 2, 2);
    keisan::TensorView3D<double> t_out(out_buf.data(), 2, 2, 2);
    keisan::MatrixView<const double> op(op_buf.data(), 2, 2);
    keisan::contract_axis<keisan::Axis::X>(op, t_in, t_out);
    EXPECT_DOUBLE_EQ(t_out(1, 1, 1), 1.0);

    // contract_nd with explicit view_as_nd()
    std::vector<double> b_buf{1, 0, 0, 1, 1, 1};
    std::vector<double> c_buf(4, 0.0);
    keisan::MatrixView<const double> B(b_buf.data(), 3, 2);
    keisan::MatrixView<double> C(c_buf.data(), 2, 2);
    keisan::contract_nd(
        A.view_as_nd(), B.view_as_nd(), C.view_as_nd(),
        std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0}
    );
    EXPECT_DOUBLE_EQ(C(0, 0), 4.0);
    EXPECT_DOUBLE_EQ(C(0, 1), 5.0);
    EXPECT_DOUBLE_EQ(C(1, 0), 10.0);
    EXPECT_DOUBLE_EQ(C(1, 1), 11.0);

    // gemm remains unambiguous
    std::vector<double> g_buf(4, 0.0);
    keisan::MatrixView<double> G(g_buf.data(), 2, 2);
    keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans, 1.0, A, B, 0.0, G);
    EXPECT_DOUBLE_EQ(G(0, 0), 4.0);
    EXPECT_DOUBLE_EQ(G(1, 1), 11.0);
}

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
TEST(TensorViewNDValidationTest, RejectsOverflowNullPtrAndRankMismatch) {
    constexpr auto kMaxDiff = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    constexpr std::ptrdiff_t kMaxS = std::numeric_limits<std::ptrdiff_t>::max();
    double dummy = 1.0;

    // Shape overflow
    EXPECT_THROW(
        (keisan::TensorViewND<double, 2>(&dummy, {kMaxDiff, 4})),
        std::length_error
    );
    // Regression: contiguous stride overflow (old code saturated and succeeded!)
    EXPECT_THROW(
        (keisan::TensorViewND<double, 3>(nullptr, {0, 2, kMaxDiff})),
        std::length_error
    );
    // Stride span overflow (numel fits, offset exceeds PTRDIFF_MAX)
    EXPECT_THROW(
        (keisan::TensorViewND<double, 2>(&dummy, {2, 2}, {kMaxS, 1})),
        std::length_error
    );
    // Non-empty null pointer
    EXPECT_THROW(
        (keisan::TensorViewND<double, 2>(nullptr, {2, 2})),
        std::invalid_argument
    );
    EXPECT_THROW(
        (keisan::TensorViewND<double, 2>(nullptr, {2, 2}, {2, 1})),
        std::invalid_argument
    );
    // Empty null pointer is valid
    EXPECT_NO_THROW((keisan::TensorViewND<double, 2>(nullptr, {0, 2})));
    EXPECT_NO_THROW((keisan::TensorViewND<double, 2>(nullptr, {0, 2}, {2, 1})));

    // DynTensorView checks
    const std::array<std::size_t, 2> shape2{2, 2};
    const std::array<std::ptrdiff_t, 3> strides3{4, 2, 1};
    const std::array<std::ptrdiff_t, 2> bad_strides2{kMaxS, 1};
    const std::array<std::ptrdiff_t, 2> good_strides2{2, 1};

    EXPECT_THROW(keisan::DynTensorView<double>(&dummy, shape2, strides3), std::invalid_argument);
    EXPECT_THROW(keisan::DynTensorView<double>(&dummy, shape2, bad_strides2), std::length_error);
    EXPECT_THROW(keisan::DynTensorView<double>(nullptr, shape2, good_strides2), std::invalid_argument);
    EXPECT_NO_THROW(keisan::DynTensorView<double>(nullptr, std::array<std::size_t, 2>{0, 2}, good_strides2));

    // Release-safe stride narrowing guard on view_as_nd() / converting ctors (stride > PTRDIFF_MAX).
    keisan::MatrixView<double> wide_mv(&dummy, 2, 1, kMaxDiff + 1);
    EXPECT_THROW((void)wide_mv.view_as_nd(), std::length_error);
    EXPECT_THROW((keisan::TensorViewND<double, 2>(wide_mv)), std::length_error);

    keisan::TensorView3D<double> wide_tv(&dummy, 1, 1, 1, kMaxDiff + 1, kMaxDiff + 1);
    EXPECT_THROW((void)wide_tv.view_as_nd(), std::length_error);
    EXPECT_THROW((keisan::TensorViewND<double, 3>(wide_tv)), std::length_error);
}
#endif

TEST(TensorViewNDValidationTest, NegativeStridesAndDynView) {
    std::array<double, 6> buf{10, 20, 30, 40, 50, 60};
    // Reverse along both axes starting from last element
    keisan::TensorViewND<double, 2> rev(buf.data() + 5, {2, 3}, {-3, -1});
    EXPECT_DOUBLE_EQ(rev(0, 0), 60.0);
    EXPECT_DOUBLE_EQ(rev(0, 2), 40.0);
    EXPECT_DOUBLE_EQ(rev(1, 0), 30.0);
    EXPECT_DOUBLE_EQ(rev(1, 2), 10.0);

    const std::array<std::size_t, 2> sh{2, 3};
    const std::array<std::ptrdiff_t, 2> st{-3, -1};
    keisan::DynTensorView<double> drev(buf.data() + 5, sh, st);
    keisan::DynTensorView<const double> cdrev = drev;
    EXPECT_EQ(cdrev.rank(), 2u);
    EXPECT_EQ(cdrev.size(), 6u);
    EXPECT_EQ(cdrev.data(), buf.data() + 5);
}

} // namespace
