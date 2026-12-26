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

// ============================================================================
// Cycle 1: Pure leaf validation kernels for N-D view transforms
// ============================================================================

TEST(TensorViewNDLeafOpsTest, AxisAndPermutationValidation) {
    EXPECT_EQ(keisan::detail::check_nd_axis(0, 3), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_axis(2, 3), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_axis(3, 3), ViewCheckStatus::invalid_axis);
    EXPECT_EQ(keisan::detail::check_nd_axis(0, 0), ViewCheckStatus::invalid_axis);

    EXPECT_EQ(
        keisan::detail::check_nd_permutation(std::array<std::size_t, 3>{2, 0, 1}, 3),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(
        keisan::detail::check_nd_permutation(std::array<std::size_t, 0>{}, 0),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(
        keisan::detail::check_nd_permutation(std::array<std::size_t, 2>{0, 1}, 3),
        ViewCheckStatus::rank_mismatch
    );
    EXPECT_EQ(
        keisan::detail::check_nd_permutation(std::array<std::size_t, 3>{0, 1, 1}, 3),
        ViewCheckStatus::invalid_permutation
    );
    EXPECT_EQ(
        keisan::detail::check_nd_permutation(std::array<std::size_t, 3>{0, 3, 1}, 3),
        ViewCheckStatus::invalid_permutation
    );
}

TEST(TensorViewNDLeafOpsTest, SliceAndReverseAxisValidation) {
    constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
    std::size_t count = 0;
    std::ptrdiff_t ptr_off = 0;
    std::ptrdiff_t new_stride = 0;

    // Normal slice [1, 5) step 2 on extent 6, stride 3 -> elements at 1, 3 -> count 2, off 3, stride 6
    EXPECT_EQ(
        keisan::detail::check_nd_slice_axis(6, 1, 5, 2, 3, count, ptr_off, new_stride),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(count, 2u);
    EXPECT_EQ(ptr_off, 3);
    EXPECT_EQ(new_stride, 6);

    // Empty slice at end [6, 6) never shifts pointer
    EXPECT_EQ(
        keisan::detail::check_nd_slice_axis(6, 6, 6, 1, -4, count, ptr_off, new_stride),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(count, 0u);
    EXPECT_EQ(ptr_off, 0);
    EXPECT_EQ(new_stride, -4);

    // Invalid step / bounds / overflow
    EXPECT_EQ(
        keisan::detail::check_nd_slice_axis(6, 0, 3, 0, 1, count, ptr_off, new_stride),
        ViewCheckStatus::invalid_stride
    );
    EXPECT_EQ(
        keisan::detail::check_nd_slice_axis(6, 4, 2, 1, 1, count, ptr_off, new_stride),
        ViewCheckStatus::out_of_range
    );
    EXPECT_EQ(
        keisan::detail::check_nd_slice_axis(6, 0, 7, 1, 1, count, ptr_off, new_stride),
        ViewCheckStatus::out_of_range
    );
    EXPECT_EQ(
        keisan::detail::check_nd_slice_axis(5, 0, 5, 2, kMinDiff, count, ptr_off, new_stride),
        ViewCheckStatus::overflow
    );

    // Reverse normal positive and negative strides
    EXPECT_EQ(
        keisan::detail::check_nd_reverse_axis(4, 3, ptr_off, new_stride),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(ptr_off, 9);
    EXPECT_EQ(new_stride, -3);

    EXPECT_EQ(
        keisan::detail::check_nd_reverse_axis(4, -3, ptr_off, new_stride),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(ptr_off, -9);
    EXPECT_EQ(new_stride, 3);

    // Reverse single-element axis with PTRDIFF_MIN stays safe (no negation)
    EXPECT_EQ(
        keisan::detail::check_nd_reverse_axis(1, kMinDiff, ptr_off, new_stride),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(ptr_off, 0);
    EXPECT_EQ(new_stride, kMinDiff);

    // Reverse extent 2 with PTRDIFF_MIN overflows negation
    EXPECT_EQ(
        keisan::detail::check_nd_reverse_axis(2, kMinDiff, ptr_off, new_stride),
        ViewCheckStatus::overflow
    );
}

TEST(TensorViewNDLeafOpsTest, OffsetRangeAndConservativeAliasByteSpan) {
    constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
    constexpr std::ptrdiff_t kMaxDiff = std::numeric_limits<std::ptrdiff_t>::max();

    keisan::NDOffsetRange range{};
    EXPECT_EQ(
        keisan::detail::compute_nd_offset_range_checked(
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{-4, 2},
            range
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(range.min_offset, -4);
    EXPECT_EQ(range.max_offset, 4);

    // Exact PTRDIFF_MIN reachable
    EXPECT_EQ(
        keisan::detail::compute_nd_offset_range_checked(
            std::array<std::size_t, 1>{2},
            std::array<std::ptrdiff_t, 1>{kMinDiff},
            range
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(range.min_offset, kMinDiff);
    EXPECT_EQ(range.max_offset, 0);

    // Overflow positive & negative
    EXPECT_EQ(
        keisan::detail::compute_nd_offset_range_checked(
            std::array<std::size_t, 2>{2, 2},
            std::array<std::ptrdiff_t, 2>{kMaxDiff, 1},
            range
        ),
        ViewCheckStatus::overflow
    );

    // Byte span for {2, 3} with strides {-4, 2} of double (8 bytes):
    // element span [-4, 4] -> 9 elems = 72 bytes, min_byte_offset = -32
    keisan::NDByteSpan bspan{};
    EXPECT_EQ(
        keisan::detail::compute_nd_byte_span_checked(
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{-4, 2},
            sizeof(double),
            bspan
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(bspan.min_byte_offset, -32);
    EXPECT_EQ(bspan.span_bytes, 72u);

    // Empty view -> zero span
    EXPECT_EQ(
        keisan::detail::compute_nd_byte_span_checked(
            std::array<std::size_t, 2>{2, 0},
            std::array<std::ptrdiff_t, 2>{kMaxDiff, kMinDiff},
            sizeof(double),
            bspan
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(bspan.min_byte_offset, 0);
    EXPECT_EQ(bspan.span_bytes, 0u);

    // PTRDIFF_MIN scaled by sizeof(double) overflows byte span
    EXPECT_EQ(
        keisan::detail::compute_nd_byte_span_checked(
            std::array<std::size_t, 1>{2},
            std::array<std::ptrdiff_t, 1>{kMinDiff},
            sizeof(double),
            bspan
        ),
        ViewCheckStatus::overflow
    );

    // Alias address range underflow / overflow checks
    keisan::NDAliasRange arange{};
    EXPECT_EQ(
        keisan::detail::compute_nd_alias_range_checked(
            std::uintptr_t{16},
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{-4, 2},
            sizeof(double),
            arange
        ),
        ViewCheckStatus::overflow
    );
    EXPECT_EQ(
        keisan::detail::compute_nd_alias_range_checked(
            std::uintptr_t{0x1000},
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{-4, 2},
            sizeof(double),
            arange
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(arange.begin, std::uintptr_t{0x1000 - 32});
    EXPECT_EQ(arange.bytes, 72u);
}

TEST(TensorViewNDLeafOpsTest, ContiguityReshapeSqueezeUnsqueeze) {
    // Row-major contiguous (size-1 axis stride ignored)
    EXPECT_EQ(
        keisan::detail::check_nd_row_major_contiguous(
            std::array<std::size_t, 3>{2, 1, 3},
            std::array<std::ptrdiff_t, 3>{3, 99, 1}
        ),
        ViewCheckStatus::ok
    );
    // Negative stride is not contiguous
    EXPECT_EQ(
        keisan::detail::check_nd_row_major_contiguous(
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{-3, 1}
        ),
        ViewCheckStatus::not_contiguous
    );
    // Transposed layout is not contiguous
    EXPECT_EQ(
        keisan::detail::check_nd_row_major_contiguous(
            std::array<std::size_t, 2>{3, 2},
            std::array<std::ptrdiff_t, 2>{1, 3}
        ),
        ViewCheckStatus::not_contiguous
    );

    // Reshape checks
    std::size_t numel = 0;
    EXPECT_EQ(
        keisan::detail::check_nd_reshape(
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{3, 1},
            std::array<std::size_t, 3>{3, 1, 2},
            numel
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(numel, 6u);
    EXPECT_EQ(
        keisan::detail::check_nd_reshape(
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{3, 1},
            std::array<std::size_t, 1>{7},
            numel
        ),
        ViewCheckStatus::shape_mismatch
    );
    EXPECT_EQ(
        keisan::detail::check_nd_reshape(
            std::array<std::size_t, 2>{3, 2},
            std::array<std::ptrdiff_t, 2>{1, 3},
            std::array<std::size_t, 1>{6},
            numel
        ),
        ViewCheckStatus::not_contiguous
    );

    // Squeeze / unsqueeze checks
    EXPECT_EQ(
        keisan::detail::check_nd_squeeze_axis(std::array<std::size_t, 3>{2, 1, 4}, 1),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(
        keisan::detail::check_nd_squeeze_axis(std::array<std::size_t, 3>{2, 1, 4}, 0),
        ViewCheckStatus::shape_mismatch
    );
    EXPECT_EQ(
        keisan::detail::check_nd_squeeze_axis(std::array<std::size_t, 3>{2, 1, 4}, 3),
        ViewCheckStatus::invalid_axis
    );
    EXPECT_EQ(keisan::detail::check_nd_unsqueeze_axis(2, 0), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_unsqueeze_axis(2, 2), ViewCheckStatus::ok);
    EXPECT_EQ(keisan::detail::check_nd_unsqueeze_axis(2, 3), ViewCheckStatus::invalid_axis);
}

TEST(TensorViewNDLeafOpsTest, MdspanConversionLeafChecks) {
    constexpr std::ptrdiff_t kMaxDiff = std::numeric_limits<std::ptrdiff_t>::max();
    std::size_t out_ext = 0;
    std::ptrdiff_t out_st = 0;

    EXPECT_EQ(keisan::detail::check_mdspan_extent_to_size(std::int64_t{5}, out_ext), ViewCheckStatus::ok);
    EXPECT_EQ(out_ext, 5u);
    EXPECT_EQ(keisan::detail::check_mdspan_extent_to_size(std::int64_t{-1}, out_ext), ViewCheckStatus::out_of_range);

    EXPECT_EQ(keisan::detail::check_mdspan_stride_to_ptrdiff(std::size_t{42}, out_st), ViewCheckStatus::ok);
    EXPECT_EQ(out_st, 42);
    EXPECT_EQ(
        keisan::detail::check_mdspan_stride_to_ptrdiff(static_cast<std::size_t>(kMaxDiff) + 1, out_st),
        ViewCheckStatus::overflow
    );

    std::array<std::size_t, 2> md_strides{};
    EXPECT_EQ(
        keisan::detail::check_nd_strides_to_mdspan(
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{3, 1},
            md_strides
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(md_strides, (std::array<std::size_t, 2>{3, 1}));

    EXPECT_EQ(
        keisan::detail::check_nd_strides_to_mdspan(
            std::array<std::size_t, 2>{2, 3},
            std::array<std::ptrdiff_t, 2>{-3, 1},
            md_strides
        ),
        ViewCheckStatus::invalid_stride
    );
    // Size-1 axis with negative stride normalizes safely to 0
    EXPECT_EQ(
        keisan::detail::check_nd_strides_to_mdspan(
            std::array<std::size_t, 2>{1, 3},
            std::array<std::ptrdiff_t, 2>{-3, 1},
            md_strides
        ),
        ViewCheckStatus::ok
    );
    EXPECT_EQ(md_strides, (std::array<std::size_t, 2>{0, 1}));
}

// ============================================================================
// Cycle 2: TensorViewND & DynTensorView strided ops, alias span, and mdspan interop
// ============================================================================

static_assert(std::is_trivially_copyable_v<keisan::TensorViewND<double, 0>>);
static_assert(std::is_trivially_copyable_v<keisan::TensorViewND<double, 1>>);
static_assert(std::is_trivially_copyable_v<keisan::TensorViewND<double, 2>>);
static_assert(std::is_trivially_copyable_v<keisan::TensorViewND<const double, 3>>);
static_assert(std::is_trivially_copyable_v<keisan::TensorViewND<float, 4>>);

TEST(TensorViewNDOpsTest, StaticRankSliceReversePermuteTransposeReshapeSqueezeUnsqueeze) {
    // 2 x 3 x 4 tensor filled with sequential values 0..23
    std::array<double, 24> data{};
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<double>(i);
    }

    keisan::TensorViewND<double, 3> base(data.data(), {2, 3, 4});
    EXPECT_TRUE(base.is_contiguous());
    EXPECT_FALSE(base.empty());

    {
        ZeroMallocGuard guard("nd_static_ops_zero_malloc");

        // Slice axis 1 to [1, 3), axis 2 to [0, 4, step=2) -> shape {2, 2, 2}
        auto s = base.slice(1, 1, 3).slice(2, 0, 4, 2);
        static_assert(std::is_trivially_copyable_v<decltype(s)>);
        EXPECT_EQ(s.shape(), (std::array<std::size_t, 3>{2, 2, 2}));
        EXPECT_EQ(s.strides(), (std::array<std::ptrdiff_t, 3>{12, 4, 2}));
        EXPECT_FALSE(s.is_contiguous());
        EXPECT_DOUBLE_EQ(s(0, 0, 0), base(0, 1, 0));
        EXPECT_DOUBLE_EQ(s(0, 1, 1), base(0, 2, 2));
        EXPECT_DOUBLE_EQ(s(1, 1, 1), base(1, 2, 2));

        // Empty slice at end boundary never advances past buffer
        auto empty_s = base.slice(2, 4, 4);
        EXPECT_TRUE(empty_s.empty());
        EXPECT_EQ(empty_s.size(), 0u);
        EXPECT_EQ(empty_s.shape(), (std::array<std::size_t, 3>{2, 3, 0}));
        EXPECT_EQ(empty_s.data(), base.data());

        // Reverse along axis 1 and axis 2; double reverse restores original
        auto rev = base.reverse(1).reverse(2);
        static_assert(std::is_trivially_copyable_v<decltype(rev)>);
        EXPECT_FALSE(rev.is_contiguous());
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                for (std::size_t k = 0; k < 4; ++k) {
                    EXPECT_DOUBLE_EQ(rev(i, j, k), base(i, 2 - j, 3 - k));
                }
            }
        }
        auto unrev = rev.reverse(1).reverse(2);
        EXPECT_EQ(unrev.data(), base.data());
        EXPECT_EQ(unrev.strides(), base.strides());
        EXPECT_TRUE(unrev.is_contiguous());

        // Permute (2, 0, 1) -> shape {4, 2, 3}
        auto p = base.permute({2, 0, 1});
        EXPECT_EQ(p.shape(), (std::array<std::size_t, 3>{4, 2, 3}));
        EXPECT_FALSE(p.is_contiguous());
        for (std::size_t i = 0; i < 2; ++i) {
            for (std::size_t j = 0; j < 3; ++j) {
                for (std::size_t k = 0; k < 4; ++k) {
                    EXPECT_DOUBLE_EQ(p(k, i, j), base(i, j, k));
                }
            }
        }

        // Transpose(0, 2) swaps outer and inner axes; transpose() reverses all axes
        auto t02 = base.transpose(0, 2);
        EXPECT_EQ(t02.shape(), (std::array<std::size_t, 3>{4, 3, 2}));
        EXPECT_DOUBLE_EQ(t02(3, 2, 1), base(1, 2, 3));
        auto tall = base.transpose();
        EXPECT_EQ(tall.shape(), (std::array<std::size_t, 3>{4, 3, 2}));
        EXPECT_DOUBLE_EQ(tall(3, 2, 1), base(1, 2, 3));
        auto t2d = base.reshape<2>({4, 6}).transpose();
        EXPECT_EQ(t2d.shape(), (std::array<std::size_t, 2>{6, 4}));
        EXPECT_DOUBLE_EQ(t2d(5, 2), base.reshape<2>({4, 6})(2, 5));

        // Reshape contiguous 3D -> 2D -> 1D -> 4D with size-1 axis
        auto r2 = base.reshape<2>({6, 4});
        EXPECT_TRUE(r2.is_contiguous());
        EXPECT_EQ(r2.shape(), (std::array<std::size_t, 2>{6, 4}));
        EXPECT_DOUBLE_EQ(r2(5, 3), 23.0);
        auto r1 = r2.reshape<1>({24});
        EXPECT_DOUBLE_EQ(r1(17), 17.0);

        // Unsqueeze & squeeze round-trip
        auto u = r2.unsqueeze(1);
        static_assert(std::is_trivially_copyable_v<decltype(u)>);
        EXPECT_EQ(u.shape(), (std::array<std::size_t, 3>{6, 1, 4}));
        EXPECT_TRUE(u.is_contiguous());
        EXPECT_DOUBLE_EQ(u(4, 0, 2), r2(4, 2));

        auto sq = u.squeeze(1);
        EXPECT_EQ(sq.shape(), (std::array<std::size_t, 2>{6, 4}));
        EXPECT_DOUBLE_EQ(sq(4, 2), r2(4, 2));

        // Unsqueeze at end (axis == Rank) and start (axis == 0)
        auto u0 = r2.unsqueeze(0);
        auto u_end = r2.unsqueeze(2);
        EXPECT_EQ(u0.shape(), (std::array<std::size_t, 3>{1, 6, 4}));
        EXPECT_EQ(u_end.shape(), (std::array<std::size_t, 3>{6, 4, 1}));

        // Rank-0 scalar view round-trip
        keisan::TensorViewND<double, 0> scalar(data.data() + 7, {});
        EXPECT_DOUBLE_EQ(scalar(), 7.0);
        auto s1 = scalar.unsqueeze(0);
        EXPECT_EQ(s1.shape(), (std::array<std::size_t, 1>{1}));
        EXPECT_DOUBLE_EQ(s1(0), 7.0);
        auto s0 = s1.squeeze(0);
        EXPECT_DOUBLE_EQ(s0(), 7.0);
    }
}

TEST(TensorViewNDOpsTest, NegativeStrideAliasByteSpanDetection) {
    std::array<double, 12> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<double>(i);
    }
    // View covering buf[0..5] reversed along both axes: data points at buf[5]
    keisan::TensorViewND<double, 2> rev_first(buf.data() + 5, {2, 3}, {-3, -1});
    // View covering buf[6..11] contiguous
    keisan::TensorViewND<double, 2> second(buf.data() + 6, {2, 3});
    // View covering buf[4..9] reversed along axis 0
    keisan::TensorViewND<double, 2> overlap_view(buf.data() + 7, {2, 3}, {-3, 1});

    keisan::NDOffsetRange orng{};
    ASSERT_EQ(rev_first.offset_range(orng), ViewCheckStatus::ok);
    EXPECT_EQ(orng.min_offset, -5);
    EXPECT_EQ(orng.max_offset, 0);

    keisan::NDByteSpan bspan{};
    ASSERT_EQ(rev_first.alias_byte_span(bspan), ViewCheckStatus::ok);
    EXPECT_EQ(bspan.min_byte_offset, -5 * static_cast<std::ptrdiff_t>(sizeof(double)));
    EXPECT_EQ(bspan.span_bytes, 6u * sizeof(double));

    keisan::NDAliasRange r1{}, r2{}, r3{};
    ASSERT_EQ(rev_first.alias_range(r1), ViewCheckStatus::ok);
    ASSERT_EQ(second.alias_range(r2), ViewCheckStatus::ok);
    ASSERT_EQ(overlap_view.alias_range(r3), ViewCheckStatus::ok);

    EXPECT_EQ(
        keisan::detail::check_disjoint_range(r1.begin, r1.bytes, r2.begin, r2.bytes),
        keisan::detail::AliasPreconditionStatus::ok
    );
    EXPECT_EQ(
        keisan::detail::check_disjoint_range(r1.begin, r1.bytes, r3.begin, r3.bytes),
        keisan::detail::AliasPreconditionStatus::overlap
    );

    // Chained reverse + slice retains exact conservative bounds
    auto rev_sliced = second.reverse(0).slice(1, 1, 3);
    keisan::NDAliasRange rs{};
    ASSERT_EQ(rev_sliced.alias_range(rs), ViewCheckStatus::ok);
    EXPECT_EQ(
        keisan::detail::check_disjoint_range(r1.begin, r1.bytes, rs.begin, rs.bytes),
        keisan::detail::AliasPreconditionStatus::ok
    );
}

TEST(TensorViewNDOpsTest, DynTensorViewAllOpsZeroMalloc) {
    std::array<double, 24> data{};
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<double>(i);
    }
    std::array<std::size_t, 3> shape{2, 3, 4};
    std::array<std::ptrdiff_t, 3> strides{12, 4, 1};
    keisan::DynTensorView<double> base(data.data(), shape, strides);
    EXPECT_TRUE(base.is_contiguous());
    EXPECT_DOUBLE_EQ(base(std::array<std::size_t, 3>{1, 2, 3}), 23.0);

    std::array<std::size_t, 3> rev_sh{};
    std::array<std::ptrdiff_t, 3> rev_st{};
    std::array<std::size_t, 3> sh_a{};
    std::array<std::ptrdiff_t, 3> st_a{};
    std::array<std::size_t, 3> sh_b{};
    std::array<std::ptrdiff_t, 3> st_b{};
    std::array<std::size_t, 2> sh_2{};
    std::array<std::ptrdiff_t, 2> st_2{};
    std::array<std::size_t, 4> sh_4{};
    std::array<std::ptrdiff_t, 4> st_4{};

    {
        ZeroMallocGuard guard("dyn_nd_ops_zero_malloc");

        auto sliced = base.slice(1, 1, 3, sh_a, st_a);
        EXPECT_EQ(sliced.rank(), 3u);
        EXPECT_EQ(sliced.size(), 16u);
        EXPECT_DOUBLE_EQ(sliced(std::array<std::size_t, 3>{1, 1, 2}), 22.0);

        auto empty_sl = base.slice(0, 2, 2, sh_b, st_b);
        EXPECT_TRUE(empty_sl.empty());
        EXPECT_EQ(empty_sl.data(), base.data());

        auto rev = base.reverse(2, rev_sh, rev_st);
        EXPECT_FALSE(rev.is_contiguous());
        EXPECT_DOUBLE_EQ(rev(std::array<std::size_t, 3>{0, 1, 0}), 7.0);
        EXPECT_DOUBLE_EQ(rev(std::array<std::size_t, 3>{0, 1, 3}), 4.0);

        auto perm = base.permute(std::array<std::size_t, 3>{2, 0, 1}, sh_a, st_a);
        EXPECT_DOUBLE_EQ(perm(std::array<std::size_t, 3>{3, 1, 2}), 23.0);

        auto tr = base.transpose(0, 2, sh_b, st_b);
        EXPECT_DOUBLE_EQ(tr(std::array<std::size_t, 3>{3, 2, 1}), 23.0);

        auto tr_all = base.transpose(sh_b, st_b);
        EXPECT_DOUBLE_EQ(tr_all(std::array<std::size_t, 3>{3, 2, 1}), 23.0);

        std::array<std::size_t, 2> rshape{6, 4};
        auto reshaped = base.reshape(rshape, st_2);
        EXPECT_EQ(reshaped.rank(), 2u);
        EXPECT_TRUE(reshaped.is_contiguous());
        EXPECT_DOUBLE_EQ(reshaped(std::array<std::size_t, 2>{5, 3}), 23.0);

        auto unsq = base.unsqueeze(2, sh_4, st_4);
        EXPECT_EQ(unsq.rank(), 4u);
        EXPECT_DOUBLE_EQ(unsq(std::array<std::size_t, 4>{1, 2, 0, 3}), 23.0);

        auto sq = unsq.squeeze(2, sh_a, st_a);
        EXPECT_EQ(sq.rank(), 3u);
        EXPECT_DOUBLE_EQ(sq(std::array<std::size_t, 3>{1, 2, 3}), 23.0);

        // Dyn alias range matches reversed view
        keisan::NDAliasRange ra{};
        ASSERT_EQ(rev.alias_range(ra), ViewCheckStatus::ok);
        EXPECT_EQ(ra.begin, reinterpret_cast<std::uintptr_t>(data.data()));
        EXPECT_EQ(ra.bytes, 24u * sizeof(double));
        (void)sh_2;
    }
}

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
TEST(TensorViewNDOpsTest, RejectsInvalidTransformsAndOverflow) {
    std::array<double, 12> buf{};
    keisan::TensorViewND<double, 2> mat(buf.data(), {3, 4});

    // slice errors
    EXPECT_THROW((void)mat.slice(2, 0, 1), std::invalid_argument);
    EXPECT_THROW((void)mat.slice(0, 2, 1), std::out_of_range);
    EXPECT_THROW((void)mat.slice(1, 0, 5), std::out_of_range);
    EXPECT_THROW((void)mat.slice(1, 0, 2, 0), std::invalid_argument);

    // reverse errors
    EXPECT_THROW((void)mat.reverse(2), std::invalid_argument);
    constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
    keisan::TensorViewND<double, 1> min_stride(buf.data(), {2}, {kMinDiff});
    EXPECT_THROW((void)min_stride.reverse(0), std::length_error);

    // permute / transpose errors
    EXPECT_THROW((void)mat.permute({0, 0}), std::invalid_argument);
    EXPECT_THROW((void)mat.permute({0, 2}), std::invalid_argument);
    EXPECT_THROW((void)mat.transpose(0, 2), std::invalid_argument);

    // reshape errors: non-contiguous & mismatched numel & overflow
    auto tr = mat.transpose();
    EXPECT_THROW((void)tr.reshape<1>({12}), std::logic_error);
    EXPECT_THROW((void)mat.reshape<1>({11}), std::invalid_argument);
    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)mat.reshape<2>({kMaxSz, 2}), std::length_error);

    // squeeze / unsqueeze errors
    EXPECT_THROW((void)mat.squeeze(0), std::invalid_argument);
    EXPECT_THROW((void)mat.squeeze(2), std::invalid_argument);
    EXPECT_THROW((void)mat.unsqueeze(3), std::invalid_argument);

    // DynTensorView errors (output span too small, invalid axis, non-contiguous reshape)
    std::array<std::size_t, 2> sh{3, 4};
    std::array<std::ptrdiff_t, 2> st{4, 1};
    keisan::DynTensorView<double> dmat(buf.data(), sh, st);
    std::array<std::size_t, 1> small_sh{};
    std::array<std::ptrdiff_t, 1> small_st{};
    EXPECT_THROW((void)dmat.slice(0, 0, 2, small_sh, small_st), std::invalid_argument);
    EXPECT_THROW((void)dmat.reverse(0, small_sh, small_st), std::invalid_argument);
    EXPECT_THROW((void)dmat.permute(std::array<std::size_t, 2>{1, 0}, small_sh, small_st), std::invalid_argument);
    std::array<std::size_t, 2> sh2{};
    std::array<std::ptrdiff_t, 2> st2{};
    auto dtr = dmat.transpose(sh2, st2);
    EXPECT_THROW((void)dtr.reshape(std::array<std::size_t, 1>{12}, small_st), std::logic_error);
}
#endif

#if defined(KEISAN_HAS_STD_MDSPAN)
TEST(TensorViewNDOpsTest, MdspanBidirectionalInteropAllLayouts) {
    std::array<double, 24> data{};
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<double>(i + 1);
    }

    // 1. layout_right (row-major)
    std::mdspan<double, std::extents<std::size_t, 2, 3, 4>, std::layout_right> mr(data.data());
    keisan::TensorViewND<double, 3> vr(mr);
    static_assert(std::is_trivially_copyable_v<decltype(vr)>);
    EXPECT_EQ(vr.shape(), (std::array<std::size_t, 3>{2, 3, 4}));
    EXPECT_EQ(vr.strides(), (std::array<std::ptrdiff_t, 3>{12, 4, 1}));
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t k = 0; k < 4; ++k) {
                EXPECT_DOUBLE_EQ(vr(i, j, k), (mr[i, j, k]));
            }
        }
    }
    auto mr_rt = vr.to_mdspan();
    EXPECT_DOUBLE_EQ((mr_rt[1, 2, 3]), (mr[1, 2, 3]));

    // 2. layout_left (column-major)
    std::mdspan<double, std::dextents<std::size_t, 2>, std::layout_left> ml(data.data(), 3, 4);
    keisan::TensorViewND<const double, 2> vl(ml);
    EXPECT_EQ(vl.shape(), (std::array<std::size_t, 2>{3, 4}));
    EXPECT_EQ(vl.strides(), (std::array<std::ptrdiff_t, 2>{1, 3}));
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            EXPECT_DOUBLE_EQ(vl(r, c), (ml[r, c]));
        }
    }
    auto ml_rt = vl.to_mdspan();
    EXPECT_DOUBLE_EQ((ml_rt[2, 1]), (ml[2, 1]));

    // 3. layout_stride with non-unit inner stride!
    using ext2_t = std::dextents<std::size_t, 2>;
    std::layout_stride::mapping<ext2_t> strided_map(ext2_t(2, 3), std::array<std::size_t, 2>{9, 2});
    std::mdspan<double, ext2_t, std::layout_stride> ms(data.data(), strided_map);
    auto vs = keisan::TensorViewND<double, 2>::from_mdspan(ms);
    EXPECT_EQ(vs.shape(), (std::array<std::size_t, 2>{2, 3}));
    EXPECT_EQ(vs.strides(), (std::array<std::ptrdiff_t, 2>{9, 2}));
    EXPECT_FALSE(vs.is_contiguous());
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_DOUBLE_EQ(vs(r, c), (ms[r, c]));
        }
    }
    auto ms_rt = vs.to_mdspan();
    EXPECT_EQ(ms_rt.stride(0), 9u);
    EXPECT_EQ(ms_rt.stride(1), 2u);
    EXPECT_DOUBLE_EQ((ms_rt[1, 2]), (ms[1, 2]));

    // 4. DynTensorView from_mdspan & to_mdspan
    std::array<std::size_t, 2> dsh{};
    std::array<std::ptrdiff_t, 2> dst{};
    auto dv = keisan::DynTensorView<double>::from_mdspan(ms, dsh, dst);
    EXPECT_EQ(dv.rank(), 2u);
    EXPECT_DOUBLE_EQ(dv(std::array<std::size_t, 2>{1, 2}), (ms[1, 2]));
    auto dmd_rt = dv.to_mdspan<2>();
    EXPECT_DOUBLE_EQ((dmd_rt[1, 2]), (ms[1, 2]));

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    // Negative-stride view cannot convert to std::mdspan
    auto rev = vr.reverse(0);
    EXPECT_THROW((void)rev.to_mdspan(), std::invalid_argument);
    // Overflowing stride from mdspan rejected
    constexpr auto kMaxDiff = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    std::layout_stride::mapping<ext2_t> bad_map(ext2_t(2, 2), std::array<std::size_t, 2>{kMaxDiff, 1});
    std::mdspan<double, ext2_t, std::layout_stride> bad_ms(data.data(), bad_map);
    EXPECT_THROW((keisan::TensorViewND<double, 2>(bad_ms)), std::length_error);
    std::layout_stride::mapping<ext2_t> huge_map(ext2_t(1, 2), std::array<std::size_t, 2>{kMaxDiff + 1, 1});
    std::mdspan<double, ext2_t, std::layout_stride> huge_ms(data.data(), huge_map);
    EXPECT_THROW((keisan::TensorViewND<double, 2>(huge_ms)), std::length_error);
#endif
}
#endif

} // namespace
