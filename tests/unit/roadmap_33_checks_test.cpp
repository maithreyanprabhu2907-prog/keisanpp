#include <gtest/gtest.h>
#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/gemm/checks.hpp>
#include <keisan/matrix_free/checks.hpp>
#include <keisan/gemm.hpp>
#include <keisan/matrix_free.hpp>
#include <keisan/views.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

using keisan::detail::GemmCheckStatus;
using keisan::detail::GemmPanelLayout;
using keisan::detail::check_gemm_matrix_args;
using keisan::detail::check_gemm_scratch_capacity;
using keisan::detail::compute_gemm_panel_layout_checked;
using keisan::detail::gemm_round_down_mult;
using keisan::detail::gemm_round_up_mult_checked;
using keisan::detail::packed_panel_offset_a;
using keisan::detail::packed_panel_offset_a_checked;
using keisan::detail::packed_panel_offset_b;
using keisan::detail::packed_panel_offset_b_checked;

using keisan::matrix_free::detail::CentrosymmetryMode;
using keisan::matrix_free::detail::MatrixFreeCheckStatus;
using keisan::matrix_free::detail::check_boundary_face_index_bounds;
using keisan::matrix_free::detail::check_cell_connectivity_bounds;
using keisan::matrix_free::detail::check_cell_index_bounds;
using keisan::matrix_free::detail::check_centrosymmetric_1d;
using keisan::matrix_free::detail::check_coloring_output_bounds;
using keisan::matrix_free::detail::check_dof_index_bounds;
using keisan::matrix_free::detail::check_face_index_bounds;
using keisan::matrix_free::detail::check_loop_scratch_capacity;
using keisan::matrix_free::detail::compute_cell_incidence_checked;
using keisan::matrix_free::detail::compute_coloring_arena_bytes_checked;
using keisan::matrix_free::detail::compute_coloring_scratch_elems_checked;
using keisan::matrix_free::detail::compute_interior_face_incidence_checked;
using keisan::matrix_free::detail::compute_loop_scratch_elems_checked;

// ---------------------------------------------------------------------------
// GEMM leaf kernel tests
// ---------------------------------------------------------------------------

TEST(GemmChecksTest, RoundUpAndDownMultiplesAndOverflow) {
    KEISAN_CONTRACT("gemm.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    std::size_t out = 0;

    EXPECT_TRUE(gemm_round_up_mult_checked(0, 8, out));
    EXPECT_EQ(out, 0u);
    EXPECT_TRUE(gemm_round_up_mult_checked(1, 8, out));
    EXPECT_EQ(out, 8u);
    EXPECT_TRUE(gemm_round_up_mult_checked(8, 8, out));
    EXPECT_EQ(out, 8u);
    EXPECT_TRUE(gemm_round_up_mult_checked(9, 4, out));
    EXPECT_EQ(out, 12u);
    EXPECT_TRUE(gemm_round_up_mult_checked(17, 1, out));
    EXPECT_EQ(out, 17u);
    EXPECT_TRUE(gemm_round_up_mult_checked(17, 0, out));
    EXPECT_EQ(out, 17u);

    // Near SIZE_MAX where rounding up to 8 must report overflow rather than wrapping or returning value.
    EXPECT_FALSE(gemm_round_up_mult_checked(kMax, 8, out));
    EXPECT_FALSE(gemm_round_up_mult_checked(kMax - 1, 8, out));

    EXPECT_EQ(gemm_round_down_mult(0, 8), 0u);
    EXPECT_EQ(gemm_round_down_mult(7, 8), 0u);
    EXPECT_EQ(gemm_round_down_mult(15, 8), 8u);
    EXPECT_EQ(gemm_round_down_mult(16, 8), 16u);
    EXPECT_EQ(gemm_round_down_mult(17, 0), 17u);
}

TEST(GemmChecksTest, PanelLayoutNormalizesZeroesAndComputesExactSizes) {
    KEISAN_CONTRACT("gemm.checks");
    GemmPanelLayout layout{};
    // m=10, n=13, k=7, mr=4, nr=8, mc=96, kc=256, nc=1024 -> mc=10 (pad 12), nc=13 (pad 16), kc=7
    // pack_a = 12 * 7 = 84, pack_b = 7 * 16 = 112, total = 196
    EXPECT_EQ(
        compute_gemm_panel_layout_checked(10, 13, 7, 4, 8, 96, 256, 1024, layout),
        GemmCheckStatus::ok
    );
    EXPECT_EQ(layout.mr, 4u);
    EXPECT_EQ(layout.nr, 8u);
    EXPECT_EQ(layout.mc, 10u);
    EXPECT_EQ(layout.kc, 7u);
    EXPECT_EQ(layout.nc, 13u);
    EXPECT_EQ(layout.mc_pad, 12u);
    EXPECT_EQ(layout.nc_pad, 16u);
    EXPECT_EQ(layout.pack_a_elems, 84u);
    EXPECT_EQ(layout.pack_b_elems, 112u);
    EXPECT_EQ(layout.total_elems, 196u);

    // Zero mr/nr/mc/kc/nc normalize to 1/1/m/k/n.
    EXPECT_EQ(
        compute_gemm_panel_layout_checked(5, 6, 3, 0, 0, 0, 0, 0, layout),
        GemmCheckStatus::ok
    );
    EXPECT_EQ(layout.mr, 1u);
    EXPECT_EQ(layout.nr, 1u);
    EXPECT_EQ(layout.mc_pad, 5u);
    EXPECT_EQ(layout.nc_pad, 6u);
    EXPECT_EQ(layout.kc, 3u);
    EXPECT_EQ(layout.total_elems, 5u * 3u + 3u * 6u);

    // Empty dimensions produce zero scratch.
    EXPECT_EQ(
        compute_gemm_panel_layout_checked(0, 10, 10, 4, 8, 96, 256, 1024, layout),
        GemmCheckStatus::ok
    );
    EXPECT_EQ(layout.total_elems, 0u);
}

TEST(GemmChecksTest, PanelLayoutDetectsOverflow) {
    KEISAN_CONTRACT("gemm.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    GemmPanelLayout layout{};

    EXPECT_EQ(
        compute_gemm_panel_layout_checked(kMax, 16, 16, 8, 8, kMax, 16, 16, layout),
        GemmCheckStatus::overflow
    );
    EXPECT_EQ(
        compute_gemm_panel_layout_checked(std::size_t{1} << 40, std::size_t{1} << 40, std::size_t{1} << 25, 4, 8,
                                          std::size_t{1} << 40, std::size_t{1} << 25, std::size_t{1} << 40, layout),
        GemmCheckStatus::overflow
    );
    EXPECT_EQ(
        compute_gemm_panel_layout_checked(1, (std::size_t{1} << 32), (std::size_t{1} << 32), 1, 1, 1, (std::size_t{1} << 32), (std::size_t{1} << 32), layout),
        GemmCheckStatus::overflow
    );
}

TEST(GemmChecksTest, MatrixArgsAndScratchCapacity) {
    KEISAN_CONTRACT("gemm.checks");
    const double dummy = 1.0;
    EXPECT_EQ(check_gemm_matrix_args(false, false, 0, 5, 3, nullptr, 0, nullptr, 0, nullptr, 0),
              GemmCheckStatus::ok);
    EXPECT_EQ(check_gemm_matrix_args(false, false, 2, 5, 3, &dummy, 3, &dummy, 5, nullptr, 5),
              GemmCheckStatus::null_pointer);
    EXPECT_EQ(check_gemm_matrix_args(false, false, 2, 5, 3, &dummy, 3, &dummy, 5, &dummy, 4),
              GemmCheckStatus::invalid_leading_dim);
    EXPECT_EQ(check_gemm_matrix_args(false, false, 2, 5, 0, nullptr, 0, nullptr, 0, &dummy, 5),
              GemmCheckStatus::ok);
    EXPECT_EQ(check_gemm_matrix_args(false, false, 2, 5, 3, nullptr, 3, &dummy, 5, &dummy, 5),
              GemmCheckStatus::null_pointer);
    EXPECT_EQ(check_gemm_matrix_args(false, false, 2, 5, 3, &dummy, 2, &dummy, 5, &dummy, 5),
              GemmCheckStatus::invalid_leading_dim);
    EXPECT_EQ(check_gemm_matrix_args(true, false, 2, 5, 3, &dummy, 1, &dummy, 5, &dummy, 5),
              GemmCheckStatus::invalid_leading_dim);
    EXPECT_EQ(check_gemm_matrix_args(false, true, 2, 5, 3, &dummy, 3, &dummy, 2, &dummy, 5),
              GemmCheckStatus::invalid_leading_dim);
    EXPECT_EQ(check_gemm_matrix_args(true, true, 2, 5, 3, &dummy, 2, &dummy, 3, &dummy, 5),
              GemmCheckStatus::ok);

    EXPECT_EQ(check_gemm_scratch_capacity(196, 196), GemmCheckStatus::ok);
    EXPECT_EQ(check_gemm_scratch_capacity(195, 196), GemmCheckStatus::buffer_too_small);
}

TEST(GemmChecksTest, PackedPanelOffsetsMatchLayoutAndCheckOverflow) {
    KEISAN_CONTRACT("gemm.checks");
    // panel_i = 4, kc = 7, k = 3, r = 2, mr = 4 -> 4*7 + 3*4 + 2 = 28 + 12 + 2 = 42
    EXPECT_EQ(packed_panel_offset_a(4, 7, 3, 2, 4), 42u);
    std::size_t off = 0;
    EXPECT_EQ(packed_panel_offset_a_checked(4, 7, 3, 2, 4, 12, off), GemmCheckStatus::ok);
    EXPECT_EQ(off, 42u);

    // panel_j = 8, kc = 7, k = 5, c = 6, nr = 8 -> 8*7 + 5*8 + 6 = 56 + 40 + 6 = 102
    EXPECT_EQ(packed_panel_offset_b(8, 7, 5, 6, 8), 102u);
    EXPECT_EQ(packed_panel_offset_b_checked(8, 7, 5, 6, 8, 16, off), GemmCheckStatus::ok);
    EXPECT_EQ(off, 102u);

    // Out-of-bounds micro-index / panel offset overflow.
    EXPECT_EQ(packed_panel_offset_a_checked(0, 7, 7, 0, 4, 12, off), GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(packed_panel_offset_a_checked(0, 7, 0, 4, 4, 12, off), GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(packed_panel_offset_a_checked(12, 7, 0, 0, 4, 12, off), GemmCheckStatus::invalid_dimension);
    constexpr std::size_t kMaxMult4 = std::numeric_limits<std::size_t>::max() - 3;
    EXPECT_EQ(packed_panel_offset_a_checked(kMaxMult4 - 4, 2, 0, 0, 4, kMaxMult4, off),
              GemmCheckStatus::overflow);
    EXPECT_EQ(packed_panel_offset_b_checked(0, 7, 0, 8, 8, 16, off), GemmCheckStatus::invalid_dimension);
    // Reject non-multiple padded extents that would otherwise yield offsets >= mc_pad * kc / nc_pad * kc.
    EXPECT_EQ(packed_panel_offset_a_checked(4, 2, 1, 3, 4, 6, off), GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(packed_panel_offset_a_checked(8, 1, 0, 3, 4, 10, off), GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(packed_panel_offset_b_checked(8, 2, 1, 7, 8, 12, off), GemmCheckStatus::invalid_dimension);
}

TEST(GemmChecksTest, PublicGemmScratchSizeAndMultiplyAgree) {
    KEISAN_CONTRACT("gemm.checks");
    const std::size_t sz = keisan::gemm_scratch_size<double>(10, 13, 7);
    GemmPanelLayout layout{};
    const auto p = keisan::default_gemm_block_params<double>();
    EXPECT_EQ(compute_gemm_panel_layout_checked(10, 13, 7, p.mr, p.nr, p.mc, p.kc, p.nc, layout),
              GemmCheckStatus::ok);
    EXPECT_EQ(sz, layout.total_elems);

    // Smoke test public gemm using the computed scratch.
    std::vector<double> A(2 * 3, 1.0);
    std::vector<double> B(3 * 4, 2.0);
    std::vector<double> C(2 * 4, 0.0);
    std::vector<double> scratch(keisan::gemm_scratch_size<double>(2, 4, 3));
    keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                 2, 4, 3, 1.0, A.data(), 3, B.data(), 4, 0.0, C.data(), 4,
                 std::span<double>(scratch));
    for (double v : C) {
        EXPECT_DOUBLE_EQ(v, 6.0);
    }
}

// ---------------------------------------------------------------------------
// matrix_free leaf kernel tests
// ---------------------------------------------------------------------------

TEST(MatrixFreeChecksTest, ColoringBoundsAndScratchOverflow) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    EXPECT_EQ(check_coloring_output_bounds(0, 0, 0), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_coloring_output_bounds(4, 4, 5), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_coloring_output_bounds(4, 3, 5), MatrixFreeCheckStatus::size_too_small);
    EXPECT_EQ(check_coloring_output_bounds(4, 4, 4), MatrixFreeCheckStatus::size_too_small);
    EXPECT_EQ(check_coloring_output_bounds(kMax, kMax, kMax), MatrixFreeCheckStatus::overflow);

    // (num_dofs + 1) + num_dofs + 2 * num_entities + total_incidence
    // num_entities=3, num_dofs=5, incidence=12 -> 6 + 5 + 6 + 12 = 29
    std::size_t elems = 0;
    EXPECT_EQ(compute_coloring_scratch_elems_checked(3, 5, 12, elems), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(elems, 29u);

    std::size_t bytes = 0;
    EXPECT_EQ(compute_coloring_arena_bytes_checked(3, 5, 12, 1024, bytes), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(bytes, 29u * sizeof(std::size_t) + 1024u);

    EXPECT_EQ(compute_coloring_scratch_elems_checked(kMax, 1, 0, elems), MatrixFreeCheckStatus::overflow);
    EXPECT_EQ(compute_coloring_scratch_elems_checked(1, kMax, 0, elems), MatrixFreeCheckStatus::overflow);
    EXPECT_EQ(compute_coloring_arena_bytes_checked(1, 1, 1, kMax, bytes), MatrixFreeCheckStatus::overflow);
}

TEST(MatrixFreeChecksTest, IncidenceAndIndexBounds) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    std::size_t inc = 0;
    EXPECT_EQ(compute_cell_incidence_checked(10, 8, inc), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(inc, 80u);
    EXPECT_EQ(compute_cell_incidence_checked(kMax, 2, inc), MatrixFreeCheckStatus::overflow);

    EXPECT_EQ(compute_interior_face_incidence_checked(10, 8, inc), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(inc, 160u);
    EXPECT_EQ(compute_interior_face_incidence_checked(kMax / 2 + 1, 1, inc), MatrixFreeCheckStatus::overflow);

    EXPECT_EQ(check_cell_connectivity_bounds(3, 4, 12), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_cell_connectivity_bounds(3, 4, 11), MatrixFreeCheckStatus::size_too_small);
    EXPECT_EQ(check_cell_connectivity_bounds(kMax, 2, 100), MatrixFreeCheckStatus::overflow);

    EXPECT_EQ(check_cell_index_bounds(2, 3), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_cell_index_bounds(3, 3), MatrixFreeCheckStatus::out_of_range);
    EXPECT_EQ(check_dof_index_bounds(9, 10), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_dof_index_bounds(10, 10), MatrixFreeCheckStatus::out_of_range);

    EXPECT_EQ(check_face_index_bounds(0, 2, 3, 1, 3, 4), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_face_index_bounds(3, 2, 3, 1, 3, 4), MatrixFreeCheckStatus::out_of_range);
    EXPECT_EQ(check_face_index_bounds(0, 2, 3, 4, 3, 4), MatrixFreeCheckStatus::out_of_range);
    EXPECT_EQ(check_face_index_bounds(0, 2, 3, 99, 99, 0), MatrixFreeCheckStatus::ok);

    EXPECT_EQ(check_boundary_face_index_bounds(1, 3, 2, 4), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_boundary_face_index_bounds(3, 3, 2, 4), MatrixFreeCheckStatus::out_of_range);
    EXPECT_EQ(check_boundary_face_index_bounds(1, 3, 4, 4), MatrixFreeCheckStatus::out_of_range);
}

TEST(MatrixFreeChecksTest, LoopScratchOverflowAndCapacity) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    std::size_t elems = 0;
    EXPECT_EQ(compute_loop_scratch_elems_checked(2, 8, 4, 3, elems), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(elems, 2u * 8u * 4u * 3u);
    EXPECT_EQ(compute_loop_scratch_elems_checked(2, 8, 4, 0, elems), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(elems, 2u * 8u * 4u);
    EXPECT_EQ(compute_loop_scratch_elems_checked(2, 8, 0, 1, elems), MatrixFreeCheckStatus::invalid_dimension);
    EXPECT_EQ(compute_loop_scratch_elems_checked(4, kMax, 2, 1, elems), MatrixFreeCheckStatus::overflow);

    std::size_t slot = 0;
    EXPECT_EQ(check_loop_scratch_capacity(192, 2, 8, 4, 3, slot), MatrixFreeCheckStatus::ok);
    EXPECT_EQ(slot, 64u);
    EXPECT_EQ(check_loop_scratch_capacity(191, 2, 8, 4, 3, slot), MatrixFreeCheckStatus::size_too_small);
    // On overflow, out_slot_elems must remain 0 (no partial mutation).
    slot = 123;
    EXPECT_EQ(check_loop_scratch_capacity(kMax, 2, kMax / 4, 2, 4, slot), MatrixFreeCheckStatus::overflow);
    EXPECT_EQ(slot, 0u);
}

TEST(MatrixFreeChecksTest, CentrosymmetrySymmetricAndSkewModes) {
    KEISAN_CONTRACT("matrix_free.checks");
    // 3x3 symmetric centrosymmetric mass/interp matrix: D[i,j] == D[2-i, 2-j]
    const std::array<double, 9> sym3{
        1.0, 2.0, 3.0,
        4.0, 5.0, 4.0,
        3.0, 2.0, 1.0
    };
    EXPECT_EQ(check_centrosymmetric_1d(sym3.data(), 3, 3, 3, CentrosymmetryMode::symmetric, 1e-12),
              MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_centrosymmetric_1d(sym3.data(), 3, 3, 3, CentrosymmetryMode::skew_symmetric, 1e-12),
              MatrixFreeCheckStatus::not_centrosymmetric);

    // 3x3 skew-symmetric centrosymmetric GLL derivative matrix: D[i,j] == -D[2-i, 2-j]
    const std::array<double, 9> skew3{
        -1.5,  2.0, -0.5,
        -0.5,  0.0,  0.5,
         0.5, -2.0,  1.5
    };
    EXPECT_EQ(check_centrosymmetric_1d(skew3.data(), 3, 3, 3, CentrosymmetryMode::skew_symmetric, 1e-12),
              MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_centrosymmetric_1d(skew3.data(), 3, 3, 3, CentrosymmetryMode::symmetric, 1e-12),
              MatrixFreeCheckStatus::not_centrosymmetric);

    // Non-zero center entry violates skew-symmetry for odd x odd matrix.
    std::array<double, 9> bad_center = skew3;
    bad_center[4] = 1e-3;
    EXPECT_EQ(check_centrosymmetric_1d(bad_center.data(), 3, 3, 3, CentrosymmetryMode::skew_symmetric, 1e-12),
              MatrixFreeCheckStatus::not_centrosymmetric);

    // 2x4 rectangular centrosymmetric matrix with ld=5 (padded row stride).
    const std::array<double, 10> rect_sym{
        1.0, 2.0, 3.0, 4.0, 999.0,
        4.0, 3.0, 2.0, 1.0, -999.0
    };
    EXPECT_EQ(check_centrosymmetric_1d(rect_sym.data(), 2, 4, 5, CentrosymmetryMode::symmetric, 1e-12),
              MatrixFreeCheckStatus::ok);

    // Tolerance check.
    std::array<double, 4> near_sym{1.0, 2.0, 2.0, 1.0 + 1e-6};
    EXPECT_EQ(check_centrosymmetric_1d(near_sym.data(), 2, 2, 2, CentrosymmetryMode::symmetric, 1e-5),
              MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_centrosymmetric_1d(near_sym.data(), 2, 2, 2, CentrosymmetryMode::symmetric, 1e-7),
              MatrixFreeCheckStatus::not_centrosymmetric);

    // Non-finite values rejected.
    std::array<double, 4> with_nan{1.0, 2.0, std::numeric_limits<double>::quiet_NaN(), 1.0};
    EXPECT_EQ(check_centrosymmetric_1d(with_nan.data(), 2, 2, 2, CentrosymmetryMode::symmetric, 1e-12),
              MatrixFreeCheckStatus::not_centrosymmetric);
    std::array<double, 4> with_inf{std::numeric_limits<double>::infinity(), 0.0, 0.0,
                                   std::numeric_limits<double>::infinity()};
    EXPECT_EQ(check_centrosymmetric_1d(with_inf.data(), 2, 2, 2, CentrosymmetryMode::symmetric, 1e-12),
              MatrixFreeCheckStatus::not_centrosymmetric);

    // Empty, null, invalid ld, negative/NaN tol, overflow.
    EXPECT_EQ(check_centrosymmetric_1d<double>(nullptr, 0, 3, 3, CentrosymmetryMode::symmetric, 0.0),
              MatrixFreeCheckStatus::ok);
    EXPECT_EQ(check_centrosymmetric_1d<double>(nullptr, 2, 2, 2, CentrosymmetryMode::symmetric, 0.0),
              MatrixFreeCheckStatus::null_pointer);
    EXPECT_EQ(check_centrosymmetric_1d(sym3.data(), 3, 3, 2, CentrosymmetryMode::symmetric, 1e-12),
              MatrixFreeCheckStatus::invalid_dimension);
    EXPECT_EQ(check_centrosymmetric_1d(sym3.data(), 3, 3, 3, CentrosymmetryMode::symmetric, -1.0),
              MatrixFreeCheckStatus::invalid_dimension);
    EXPECT_EQ(check_centrosymmetric_1d(sym3.data(), 3, 3, 3, CentrosymmetryMode::symmetric,
                                       std::numeric_limits<double>::quiet_NaN()),
              MatrixFreeCheckStatus::invalid_dimension);
    EXPECT_EQ(check_centrosymmetric_1d(sym3.data(), 4, 2, std::numeric_limits<std::size_t>::max(),
                                       CentrosymmetryMode::symmetric, 1e-12),
              MatrixFreeCheckStatus::overflow);
}

// ---------------------------------------------------------------------------
// Issue #74: ISA-tuned GEMM micro-kernels, alignment, tail bounds, fast path
// ---------------------------------------------------------------------------

TEST(GemmChecksTest, AlignmentTailBoundsAndSmallThresholdHelpers) {
    KEISAN_CONTRACT("gemm.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    EXPECT_TRUE(keisan::detail::gemm_is_power_of_two(1));
    EXPECT_TRUE(keisan::detail::gemm_is_power_of_two(16));
    EXPECT_TRUE(keisan::detail::gemm_is_power_of_two(32));
    EXPECT_TRUE(keisan::detail::gemm_is_power_of_two(64));
    EXPECT_FALSE(keisan::detail::gemm_is_power_of_two(0));
    EXPECT_FALSE(keisan::detail::gemm_is_power_of_two(6));
    EXPECT_FALSE(keisan::detail::gemm_is_power_of_two(48));

    EXPECT_TRUE(keisan::detail::gemm_micro_panel_is_aligned(0x1000, 64, 64));
    EXPECT_TRUE(keisan::detail::gemm_micro_panel_is_aligned(0x1020, 32, 32));
    EXPECT_FALSE(keisan::detail::gemm_micro_panel_is_aligned(0x1008, 64, 64));
    EXPECT_FALSE(keisan::detail::gemm_micro_panel_is_aligned(0x1000, 48, 64));
    EXPECT_FALSE(keisan::detail::gemm_micro_panel_is_aligned(0x1000, 64, 0));
    EXPECT_FALSE(keisan::detail::gemm_micro_panel_is_aligned(0x1000, 64, 12));

    // Align panels with slack vs exact size vs unaligned base vs overflow.
    std::size_t a_off = 0;
    std::size_t b_off = 0;
    EXPECT_EQ(
        keisan::detail::gemm_align_panel_offsets_checked(0x1008, 8, 10, 16, 64, 64, a_off, b_off),
        GemmCheckStatus::ok
    );
    EXPECT_EQ((0x1008 + a_off * 8) % 64, 0u);
    EXPECT_EQ((0x1008 + b_off * 8) % 64, 0u);
    EXPECT_GE(b_off - a_off, 10u);
    EXPECT_LE(b_off + 16, 64u);

    // Exact buffer without slack falls back cleanly to (0, pack_a_elems).
    EXPECT_EQ(
        keisan::detail::gemm_align_panel_offsets_checked(0x1008, 8, 10, 16, 26, 64, a_off, b_off),
        GemmCheckStatus::ok
    );
    EXPECT_EQ(a_off, 0u);
    EXPECT_EQ(b_off, 10u);

    EXPECT_EQ(
        keisan::detail::gemm_align_panel_offsets_checked(0x1000, 8, 10, 16, 25, 64, a_off, b_off),
        GemmCheckStatus::buffer_too_small
    );
    EXPECT_EQ(
        keisan::detail::gemm_align_panel_offsets_checked(0x1000, 8, kMax, 1, kMax, 64, a_off, b_off),
        GemmCheckStatus::overflow
    );
    EXPECT_EQ(
        keisan::detail::gemm_align_panel_offsets_checked(0x1000, 0, 4, 4, 16, 64, a_off, b_off),
        GemmCheckStatus::invalid_dimension
    );

    // Tail-tile valid bounds checks (including non-power-of-two MR=6).
    std::size_t vm = 0;
    std::size_t vn = 0;
    EXPECT_EQ(keisan::detail::gemm_tail_tile_valid_bounds_checked(0, 0, 6, 8, 10, 13, vm, vn),
              GemmCheckStatus::ok);
    EXPECT_EQ(vm, 6u);
    EXPECT_EQ(vn, 8u);
    EXPECT_EQ(keisan::detail::gemm_tail_tile_valid_bounds_checked(6, 8, 6, 8, 10, 13, vm, vn),
              GemmCheckStatus::ok);
    EXPECT_EQ(vm, 4u);
    EXPECT_EQ(vn, 5u);
    EXPECT_EQ(keisan::detail::gemm_tail_tile_valid_bounds_checked(10, 0, 6, 8, 10, 13, vm, vn),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_tail_tile_valid_bounds_checked(0, 13, 6, 8, 10, 13, vm, vn),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_tail_tile_valid_bounds_checked(0, 0, 0, 8, 10, 13, vm, vn),
              GemmCheckStatus::invalid_dimension);

    // Small-GEMM threshold and overflow checks.
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(0, 4, 4));
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(4, 0, 4));
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(4, 4, 0));
    EXPECT_TRUE(keisan::detail::gemm_should_use_small_fast_path(1, 1, 1));
    EXPECT_TRUE(keisan::detail::gemm_should_use_small_fast_path(12, 12, 12));
    EXPECT_TRUE(keisan::detail::gemm_should_use_small_fast_path(1, 64, 32));
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(16, 16, 16));
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(1, 65, 1));
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(17, 23, 19));
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(kMax, kMax, kMax));
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(32, 32, 32, 64, 4096));
    EXPECT_FALSE(keisan::detail::gemm_should_use_small_fast_path(kMax, kMax, 1, kMax, kMax));
}

template<typename T>
void verify_micro_kernel_vs_scalar(std::uint64_t seed) {
    constexpr std::size_t MR = keisan::detail::gemm_default_mr<T>();
    constexpr std::size_t NR = keisan::detail::gemm_default_nr<T>();
    constexpr std::size_t W = keisan::simd::SimdVec<T>::width;
    static_assert(NR % W == 0, "default NR must be a multiple of SIMD width");

    const auto params = keisan::default_gemm_block_params<T>();
    EXPECT_EQ(params.mr, MR);
    EXPECT_EQ(params.nr, NR);
    EXPECT_EQ(params.mc % MR, 0u);
    EXPECT_EQ(params.nc % NR, 0u);

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.5, 1.5);

    const std::array<std::size_t, 9> k_vals = {0, 1, 2, 3, 4, 5, 7, 13, 21};
    const std::array<std::size_t, 3> m_vals = {1, std::max<std::size_t>(1, MR - 1), MR};
    const std::array<std::size_t, 3> n_vals = {1, std::max<std::size_t>(1, NR - 1), NR};
    const T tol = std::is_same_v<T, float> ? static_cast<T>(1e-4) : static_cast<T>(1e-11);
    const T sentinel = static_cast<T>(9876.5);

    for (std::size_t kc : k_vals) {
        keisan::aligned_vector<T> pa(std::max<std::size_t>(1, kc) * MR);
        // Over-allocate B with +1 offset to exercise unaligned (loadu) path as well.
        keisan::aligned_vector<T> pb_aligned(std::max<std::size_t>(1, kc) * NR + 16);
        for (std::size_t i = 0; i < kc * MR; ++i) {
            pa[i] = static_cast<T>(dist(rng));
        }
        for (std::size_t i = 0; i < kc * NR; ++i) {
            pb_aligned[i] = static_cast<T>(dist(rng));
        }
        std::vector<T> pb_unaligned(std::max<std::size_t>(1, kc) * NR + 1);
        for (std::size_t i = 0; i < kc * NR; ++i) {
            pb_unaligned[i + 1] = pb_aligned[i];
        }

        for (std::size_t vm : m_vals) {
            for (std::size_t vn : n_vals) {
                const std::size_t ldc = NR + 3;
                const std::size_t c_size = (MR + 2) * ldc;
                std::vector<T> c_ref(c_size, sentinel);
                std::vector<T> c_al(c_size, sentinel);
                std::vector<T> c_un(c_size, sentinel);

                for (T alpha : {T{0}, static_cast<T>(1.25)}) {
                    for (T beta : {T{0}, T{1}, static_cast<T>(-0.75)}) {
                        std::fill(c_ref.begin(), c_ref.end(), sentinel);
                        std::fill(c_al.begin(), c_al.end(), sentinel);
                        std::fill(c_un.begin(), c_un.end(), sentinel);

                        for (std::size_t i = 0; i < vm; ++i) {
                            for (std::size_t j = 0; j < vn; ++j) {
                                const T v = (beta == T{0})
                                    ? std::numeric_limits<T>::quiet_NaN()
                                    : static_cast<T>(dist(rng));
                                c_ref[i * ldc + j] = v;
                                c_al[i * ldc + j] = v;
                                c_un[i * ldc + j] = v;
                            }
                        }

                        keisan::detail::gemm_micro_kernel_scalar(
                            MR, NR, kc, alpha, pa.data(), pb_aligned.data(), beta,
                            c_ref.data(), ldc, vm, vn
                        );
                        keisan::detail::dispatch_gemm_micro_kernel(
                            MR, NR, kc, alpha, pa.data(), pb_aligned.data(), beta,
                            c_al.data(), ldc, vm, vn
                        );
                        keisan::detail::dispatch_gemm_micro_kernel(
                            MR, NR, kc, alpha, pa.data(), pb_unaligned.data() + 1, beta,
                            c_un.data(), ldc, vm, vn
                        );

                        for (std::size_t i = 0; i < MR + 2; ++i) {
                            for (std::size_t j = 0; j < ldc; ++j) {
                                if (i < vm && j < vn) {
                                    ASSERT_TRUE(std::isfinite(c_al[i * ldc + j]));
                                    ASSERT_TRUE(std::isfinite(c_un[i * ldc + j]));
                                    EXPECT_NEAR(c_al[i * ldc + j], c_ref[i * ldc + j], tol);
                                    EXPECT_NEAR(c_un[i * ldc + j], c_ref[i * ldc + j], tol);
                                } else {
                                    EXPECT_EQ(c_al[i * ldc + j], sentinel);
                                    EXPECT_EQ(c_un[i * ldc + j], sentinel);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(GemmChecksTest, MicroKernelAlignedUnalignedTailAndKUnroll) {
    KEISAN_CONTRACT("gemm.checks");
    verify_micro_kernel_vs_scalar<double>(0x74756E656464ULL);
    verify_micro_kernel_vs_scalar<float>(0x74756E656466ULL);
}

TEST(GemmChecksTest, SmallFastPathZeroMallocAliasingAndUnalignedScratch) {
    KEISAN_CONTRACT("gemm.checks");
    std::mt19937_64 rng(0x736D616C6CULL);
    std::uniform_real_distribution<double> dist(-1.5, 1.5);

    struct Shape { std::size_t m, n, k; };
    const std::array<Shape, 5> small_shapes = {
        Shape{1, 1, 1}, {5, 7, 9}, {6, 16, 13}, {12, 12, 12}, {8, 16, 15}
    };
    const std::array<keisan::Transpose, 2> ops = {
        keisan::Transpose::NoTrans,
        keisan::Transpose::Trans
    };

    // Compare pack-free small fast path directly against packed blocked kernel across all 4 transpose combos.
    for (const auto& s : small_shapes) {
        ASSERT_TRUE(keisan::detail::gemm_should_use_small_fast_path(s.m, s.n, s.k));
        for (auto op_a : ops) {
            for (auto op_b : ops) {
                const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? s.m : s.k;
                const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? s.k : s.m;
                const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? s.k : s.n;
                const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? s.n : s.k;
                const std::size_t lda = a_cols + 2;
                const std::size_t ldb = b_cols + 3;
                const std::size_t ldc = s.n + 4;

                std::vector<double> A(a_rows * lda, 0.0);
                std::vector<double> B(b_rows * ldb, 0.0);
                std::vector<double> C_fast(s.m * ldc, 0.0);
                std::vector<double> C_blk(s.m * ldc, 0.0);
                for (auto& v : A) v = dist(rng);
                for (auto& v : B) v = dist(rng);
                for (std::size_t i = 0; i < C_fast.size(); ++i) {
                    const double v = dist(rng);
                    C_fast[i] = v;
                    C_blk[i] = v;
                }

                const auto params = keisan::default_gemm_block_params<double>();
                keisan::aligned_vector<double> scratch(keisan::gemm_scratch_size<double>(s.m, s.n, s.k, params));
                keisan::detail::gemm_blocked_noalias(
                    op_a, op_b, s.m, s.n, s.k, 1.5, A.data(), lda, B.data(), ldb,
                    -0.25, C_blk.data(), ldc,
                    scratch.data(),
                    scratch.data() + keisan::detail::round_up_mult(s.m, params.mr) * s.k,
                    params
                );

                // Convenience overload bypasses panel allocation & arena completely.
                {
                    ZeroMallocGuard guard("small_gemm_fast_path");
                    keisan::gemm(op_a, op_b, s.m, s.n, s.k, 1.5, A.data(), lda, B.data(), ldb,
                                 -0.25, C_fast.data(), ldc);
                }

                for (std::size_t i = 0; i < s.m; ++i) {
                    for (std::size_t j = 0; j < s.n; ++j) {
                        EXPECT_NEAR(C_fast[i * ldc + j], C_blk[i * ldc + j], 1e-12);
                    }
                }
            }
        }
    }

    // Small GEMM must leave WorkspaceArena untouched (capacity 0 still succeeds).
    {
        keisan::WorkspaceArena empty_arena(0);
        std::array<double, 12> A{};
        std::array<double, 12> B{};
        std::array<double, 9> C{};
        A.fill(1.0);
        B.fill(2.0);
        C.fill(std::numeric_limits<double>::quiet_NaN());
        ZeroMallocGuard guard("small_gemm_empty_arena");
        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     3, 3, 4, 1.0, A.data(), 4, B.data(), 3, 0.0, C.data(), 3, empty_arena);
        for (double v : C) {
            EXPECT_DOUBLE_EQ(v, 8.0);
        }
    }

    // Aliasing on small GEMM fast path (C == A, in-place square multiply) with ZeroMallocGuard.
    {
        constexpr std::size_t N = 9;
        std::vector<double> A(N * N);
        std::vector<double> C_ref(N * N, 0.0);
        for (auto& v : A) v = dist(rng);
        for (std::size_t i = 0; i < N; ++i) {
            for (std::size_t j = 0; j < N; ++j) {
                double acc = 0.0;
                for (std::size_t p = 0; p < N; ++p) {
                    acc += A[i * N + p] * A[p * N + j];
                }
                C_ref[i * N + j] = 2.0 * acc - 0.5 * A[i * N + j];
            }
        }
        {
            ZeroMallocGuard guard("small_gemm_aliased");
            keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                         N, N, N, 2.0, A.data(), N, A.data(), N, -0.5, A.data(), N);
        }
        for (std::size_t i = 0; i < N * N; ++i) {
            EXPECT_NEAR(A[i], C_ref[i], 1e-12);
        }
    }

    // Larger packed GEMM with intentionally unaligned exact-size scratch (offset +1).
    {
        constexpr std::size_t M = 21, N = 25, K = 19;
        const auto params = keisan::default_gemm_block_params<float>();
        const std::size_t need = keisan::gemm_scratch_size<float>(M, N, K, params);
        std::vector<float> scratch_raw(need + 1, 0.0f);
        std::vector<float> A(M * K, 1.25f);
        std::vector<float> B(K * N, -0.5f);
        std::vector<float> C(M * N, std::numeric_limits<float>::quiet_NaN());
        {
            ZeroMallocGuard guard("packed_gemm_unaligned_scratch");
            keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                         M, N, K, 2.0f, A.data(), K, B.data(), N, 0.0f, C.data(), N,
                         std::span<float>(scratch_raw.data() + 1, need), params);
        }
        const float expected = 2.0f * static_cast<float>(K) * 1.25f * -0.5f;
        for (float v : C) {
            EXPECT_FLOAT_EQ(v, expected);
        }
    }
}

// ---------------------------------------------------------------------------
// Issue #77: Transpose::ConjTrans & planar real-SIMD std::complex GEMM
// ---------------------------------------------------------------------------

template<typename Real>
void expect_complex_elem_near(
    std::complex<Real> actual,
    std::complex<Real> expected,
    Real tol
) {
    ASSERT_TRUE(std::isfinite(actual.real()) && std::isfinite(actual.imag()));
    ASSERT_TRUE(std::isfinite(expected.real()) && std::isfinite(expected.imag()));
    EXPECT_NEAR(actual.real(), expected.real(), tol);
    EXPECT_NEAR(actual.imag(), expected.imag(), tol);
}

template<typename Real>
void expect_complex_elem_eq(
    std::complex<Real> actual,
    std::complex<Real> expected
) {
    if constexpr (std::is_same_v<Real, float>) {
        EXPECT_FLOAT_EQ(actual.real(), expected.real());
        EXPECT_FLOAT_EQ(actual.imag(), expected.imag());
    } else {
        EXPECT_DOUBLE_EQ(actual.real(), expected.real());
        EXPECT_DOUBLE_EQ(actual.imag(), expected.imag());
    }
}

TEST(GemmChecksTest, PlanarPanelLayoutAndSplitOffsetChecks) {
    KEISAN_CONTRACT("gemm.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    keisan::detail::GemmPlanarPanelLayout planar{};

    EXPECT_EQ(keisan::detail::compute_gemm_planar_panel_layout_checked(0, planar),
              GemmCheckStatus::ok);
    EXPECT_EQ(planar.panel_elems, 0u);
    EXPECT_EQ(planar.total_real_elems, 0u);

    EXPECT_EQ(keisan::detail::compute_gemm_planar_panel_layout_checked(84, planar),
              GemmCheckStatus::ok);
    EXPECT_EQ(planar.panel_elems, 84u);
    EXPECT_EQ(planar.total_real_elems, 168u);

    EXPECT_EQ(keisan::detail::compute_gemm_planar_panel_layout_checked(kMax / 2 + 1, planar),
              GemmCheckStatus::overflow);
    EXPECT_EQ(keisan::detail::compute_gemm_planar_panel_layout_checked(kMax, planar),
              GemmCheckStatus::overflow);

    // panel_start=4, kc=7, k_idx=3, lane_idx=2, tile=4, padded_extent=12
    // base = 2 * 4 * 7 = 56, plane_stride = 4 * 7 = 28, inner = 3 * 4 + 2 = 14
    // re_off = 70, im_off = 98, total_real = 2 * 12 * 7 = 168
    std::size_t re_off = 0;
    std::size_t im_off = 0;
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  4, 7, 3, 2, 4, 12, re_off, im_off),
              GemmCheckStatus::ok);
    EXPECT_EQ(re_off, 70u);
    EXPECT_EQ(im_off, 98u);
    EXPECT_EQ(re_off, keisan::detail::gemm_planar_panel_re_offset(4, 7, 3, 2, 4));
    EXPECT_EQ(im_off, keisan::detail::gemm_planar_panel_im_offset(4, 7, 3, 2, 4));

    // Non-power-of-two tile=6.
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  6, 5, 4, 5, 6, 12, re_off, im_off),
              GemmCheckStatus::ok);
    EXPECT_EQ(re_off, 2u * 6u * 5u + 4u * 6u + 5u);
    EXPECT_EQ(im_off, re_off + 6u * 5u);
    EXPECT_LT(im_off, 2u * 12u * 5u);

    // Invalid bounds & misalignment & overflow.
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  0, 7, 7, 0, 4, 12, re_off, im_off),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  0, 7, 0, 4, 4, 12, re_off, im_off),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  12, 7, 0, 0, 4, 12, re_off, im_off),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  2, 7, 0, 0, 4, 12, re_off, im_off),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  4, 7, 0, 0, 4, 10, re_off, im_off),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  0, 7, 0, 0, 0, 12, re_off, im_off),
              GemmCheckStatus::invalid_dimension);
    constexpr std::size_t kMaxMult4 = kMax - 3;
    EXPECT_EQ(keisan::detail::gemm_planar_panel_split_offsets_checked(
                  kMaxMult4 - 4, 2, 0, 0, 4, kMaxMult4, re_off, im_off),
              GemmCheckStatus::overflow);
}

TEST(GemmChecksTest, ComplexDefaultBlockParamsScratchAndPlanarPacking) {
    KEISAN_CONTRACT("gemm.checks");
    auto check_type = []<typename Real>() {
        using C = std::complex<Real>;
        const auto p = keisan::default_gemm_block_params<C>();
        constexpr std::size_t W = keisan::simd::SimdVec<Real>::width;
        EXPECT_GE(p.mr, 1u);
        EXPECT_GE(p.nr, 1u);
        EXPECT_EQ(p.nr % W, 0u);
        EXPECT_EQ(p.mc % p.mr, 0u);
        EXPECT_EQ(p.nc % p.nr, 0u);

        GemmPanelLayout layout{};
        EXPECT_EQ(compute_gemm_panel_layout_checked(
                      37, 41, 29, p.mr, p.nr, p.mc, p.kc, p.nc, layout),
                  GemmCheckStatus::ok);
        EXPECT_EQ(keisan::gemm_scratch_size<C>(37, 41, 29, p), layout.total_elems);
    };
    check_type.template operator()<float>();
    check_type.template operator()<double>();

    // Verify planar packing conjugation and tail zero-padding for A and B.
    const std::size_t mr = 4;
    const std::size_t nr = 4;
    const std::size_t rows_a = 3;
    const std::size_t cols = 2;
    const std::size_t cols_b = 3;
    const std::vector<std::complex<double>> src_a = {
        {1.0, 2.0}, {3.0, -4.0}, {5.0, 6.0},
        {7.0, -8.0}, {9.0, 10.0}, {11.0, -12.0}
    };
    std::vector<double> packed_a(2 * mr * cols, 999.0);
    // ConjTrans on A (stored as cols x rows_a = 2 x 3)
    keisan::detail::pack_panel_a_complex_planar(
        keisan::Transpose::ConjTrans, src_a.data(), rows_a, rows_a, cols, mr, packed_a.data()
    );
    for (std::size_t k = 0; k < cols; ++k) {
        for (std::size_t r = 0; r < mr; ++r) {
            const std::size_t re_i = keisan::detail::gemm_planar_panel_re_offset(0, cols, k, r, mr);
            const std::size_t im_i = keisan::detail::gemm_planar_panel_im_offset(0, cols, k, r, mr);
            if (r < rows_a) {
                const auto v = src_a[k * rows_a + r];
                EXPECT_DOUBLE_EQ(packed_a[re_i], v.real());
                EXPECT_DOUBLE_EQ(packed_a[im_i], -v.imag());
            } else {
                EXPECT_DOUBLE_EQ(packed_a[re_i], 0.0);
                EXPECT_DOUBLE_EQ(packed_a[im_i], 0.0);
            }
        }
    }

    // ConjTrans on B (stored as cols_b x cols = 3 x 2)
    std::vector<double> packed_b(2 * nr * cols, 999.0);
    keisan::detail::pack_panel_b_complex_planar(
        keisan::Transpose::ConjTrans, src_a.data(), cols, cols, cols_b, nr, packed_b.data()
    );
    for (std::size_t k = 0; k < cols; ++k) {
        for (std::size_t c = 0; c < nr; ++c) {
            const std::size_t re_i = keisan::detail::gemm_planar_panel_re_offset(0, cols, k, c, nr);
            const std::size_t im_i = keisan::detail::gemm_planar_panel_im_offset(0, cols, k, c, nr);
            if (c < cols_b) {
                const auto v = src_a[c * cols + k];
                EXPECT_DOUBLE_EQ(packed_b[re_i], v.real());
                EXPECT_DOUBLE_EQ(packed_b[im_i], -v.imag());
            } else {
                EXPECT_DOUBLE_EQ(packed_b[re_i], 0.0);
                EXPECT_DOUBLE_EQ(packed_b[im_i], 0.0);
            }
        }
    }
}

template<typename Real>
void verify_complex_micro_kernel_vs_scalar(std::uint64_t seed) {
    using C = std::complex<Real>;
    constexpr std::size_t MR = keisan::detail::gemm_default_mr<C>();
    constexpr std::size_t NR = keisan::detail::gemm_default_nr<C>();
    constexpr std::size_t W = keisan::simd::SimdVec<Real>::width;
    static_assert(NR % W == 0, "default complex NR must be a multiple of real SIMD width");

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.25, 1.25);

    const std::array<std::size_t, 9> k_vals = {0, 1, 2, 3, 4, 5, 7, 13, 21};
    const std::array<std::size_t, 3> m_vals = {1, std::max<std::size_t>(1, MR - 1), MR};
    const std::array<std::size_t, 3> n_vals = {1, std::max<std::size_t>(1, NR - 1), NR};
    const Real tol = std::is_same_v<Real, float> ? static_cast<Real>(1e-4) : static_cast<Real>(1e-11);
    const C sentinel(static_cast<Real>(9876.5), static_cast<Real>(-4321.25));
    const Real qnan = std::numeric_limits<Real>::quiet_NaN();

    const std::array<C, 3> alphas = {
        C{Real{0}, Real{0}},
        C{Real{1}, Real{0}},
        C{static_cast<Real>(1.25), static_cast<Real>(-0.75)}
    };
    const std::array<C, 3> betas = {
        C{Real{0}, Real{0}},
        C{Real{1}, Real{0}},
        C{static_cast<Real>(-0.5), static_cast<Real>(0.25)}
    };

    for (std::size_t kc : k_vals) {
        const std::size_t a_sz = std::max<std::size_t>(1, kc) * MR;
        const std::size_t b_sz = std::max<std::size_t>(1, kc) * NR;
        keisan::aligned_vector<Real> a_re(a_sz), a_im(a_sz);
        keisan::aligned_vector<Real> b_re(b_sz + 16), b_im(b_sz + 16);
        std::vector<Real> b_re_u(b_sz + 1), b_im_u(b_sz + 1);
        std::vector<C> a_inter(a_sz), b_inter(b_sz);

        for (std::size_t idx = 0; idx < kc * MR; ++idx) {
            const Real r = static_cast<Real>(dist(rng));
            const Real im = static_cast<Real>(dist(rng));
            a_re[idx] = r;
            a_im[idx] = im;
            a_inter[idx] = C(r, im);
        }
        for (std::size_t idx = 0; idx < kc * NR; ++idx) {
            const Real r = static_cast<Real>(dist(rng));
            const Real im = static_cast<Real>(dist(rng));
            b_re[idx] = r;
            b_im[idx] = im;
            b_re_u[idx + 1] = r;
            b_im_u[idx + 1] = im;
            b_inter[idx] = C(r, im);
        }

        for (std::size_t vm : m_vals) {
            for (std::size_t vn : n_vals) {
                const std::size_t ldc = NR + 3;
                const std::size_t c_size = (MR + 2) * ldc;
                std::vector<C> c_ref(c_size, sentinel);
                std::vector<C> c_ps(c_size, sentinel);
                std::vector<C> c_al(c_size, sentinel);
                std::vector<C> c_un(c_size, sentinel);

                for (const C& alpha : alphas) {
                    for (const C& beta : betas) {
                        std::fill(c_ref.begin(), c_ref.end(), sentinel);
                        std::fill(c_ps.begin(), c_ps.end(), sentinel);
                        std::fill(c_al.begin(), c_al.end(), sentinel);
                        std::fill(c_un.begin(), c_un.end(), sentinel);

                        for (std::size_t i = 0; i < vm; ++i) {
                            for (std::size_t j = 0; j < vn; ++j) {
                                const C v = (beta == C{Real{0}, Real{0}})
                                    ? C(qnan, qnan)
                                    : C(static_cast<Real>(dist(rng)), static_cast<Real>(dist(rng)));
                                c_ref[i * ldc + j] = v;
                                c_ps[i * ldc + j] = v;
                                c_al[i * ldc + j] = v;
                                c_un[i * ldc + j] = v;
                            }
                        }

                        keisan::detail::gemm_micro_kernel_scalar(
                            MR, NR, kc, alpha, a_inter.data(), b_inter.data(), beta,
                            c_ref.data(), ldc, vm, vn
                        );
                        keisan::detail::gemm_micro_kernel_complex_planar_scalar(
                            MR, NR, kc, alpha, a_re.data(), a_im.data(),
                            b_re.data(), b_im.data(), beta, c_ps.data(), ldc, vm, vn
                        );
                        keisan::detail::dispatch_gemm_micro_kernel_complex_planar(
                            MR, NR, kc, alpha, a_re.data(), a_im.data(),
                            b_re.data(), b_im.data(), beta, c_al.data(), ldc, vm, vn
                        );
                        keisan::detail::dispatch_gemm_micro_kernel_complex_planar(
                            MR, NR, kc, alpha, a_re.data(), a_im.data(),
                            b_re_u.data() + 1, b_im_u.data() + 1, beta, c_un.data(), ldc, vm, vn
                        );

                        for (std::size_t i = 0; i < MR + 2; ++i) {
                            for (std::size_t j = 0; j < ldc; ++j) {
                                const std::size_t idx = i * ldc + j;
                                if (i < vm && j < vn) {
                                    expect_complex_elem_near(c_ps[idx], c_ref[idx], tol);
                                    expect_complex_elem_near(c_al[idx], c_ref[idx], tol);
                                    expect_complex_elem_near(c_un[idx], c_ref[idx], tol);
                                } else {
                                    expect_complex_elem_eq(c_ps[idx], sentinel);
                                    expect_complex_elem_eq(c_al[idx], sentinel);
                                    expect_complex_elem_eq(c_un[idx], sentinel);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

TEST(GemmChecksTest, ComplexPlanarMicroKernelAlignedUnalignedTailAndKUnroll) {
    KEISAN_CONTRACT("gemm.checks");
    verify_complex_micro_kernel_vs_scalar<double>(0x637A706C616E6172ULL);
    verify_complex_micro_kernel_vs_scalar<float>(0x6366706C616E6172ULL);
}

TEST(GemmChecksTest, ComplexAndRealConjTransAll9CombosZeroMallocAliasing) {
    KEISAN_CONTRACT("gemm.checks");
    std::mt19937_64 rng(0x636F6E6A7472ULL);
    std::uniform_real_distribution<double> dist(-1.25, 1.25);

    const std::array<keisan::Transpose, 3> ops = {
        keisan::Transpose::NoTrans,
        keisan::Transpose::Trans,
        keisan::Transpose::ConjTrans
    };

    auto run_complex_ref = [](
        keisan::Transpose op_a, keisan::Transpose op_b,
        std::size_t m, std::size_t n, std::size_t k,
        std::complex<double> alpha,
        const std::vector<std::complex<double>>& A, std::size_t lda,
        const std::vector<std::complex<double>>& B, std::size_t ldb,
        std::complex<double> beta,
        const std::vector<std::complex<double>>& C0, std::size_t ldc
    ) {
        std::vector<std::complex<double>> out(m * n);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                std::complex<double> acc{0.0, 0.0};
                for (std::size_t p = 0; p < k; ++p) {
                    const auto a_val = (op_a == keisan::Transpose::NoTrans)
                        ? A[i * lda + p]
                        : ((op_a == keisan::Transpose::ConjTrans)
                               ? std::conj(A[p * lda + i])
                               : A[p * lda + i]);
                    const auto b_val = (op_b == keisan::Transpose::NoTrans)
                        ? B[p * ldb + j]
                        : ((op_b == keisan::Transpose::ConjTrans)
                               ? std::conj(B[j * ldb + p])
                               : B[j * ldb + p]);
                    acc += a_val * b_val;
                }
                out[i * n + j] = (beta == std::complex<double>{0.0, 0.0})
                    ? (alpha * acc)
                    : (alpha * acc + beta * C0[i * ldc + j]);
            }
        }
        return out;
    };

    // 1. All 9 transpose combinations on small and packed paths, unaligned exact scratch, arena, and noalias.
    struct Shape { std::size_t m, n, k; };
    const std::array<Shape, 2> shapes = { Shape{5, 7, 9}, Shape{17, 23, 19} };
    const std::complex<double> alpha(1.25, -0.5);
    const std::complex<double> beta(-0.25, 0.75);
    const auto params = keisan::default_gemm_block_params<std::complex<double>>();

    for (const auto& s : shapes) {
        for (auto op_a : ops) {
            for (auto op_b : ops) {
                const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? s.m : s.k;
                const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? s.k : s.m;
                const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? s.k : s.n;
                const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? s.n : s.k;
                const std::size_t lda = a_cols + 2;
                const std::size_t ldb = b_cols + 3;
                const std::size_t ldc = s.n + 4;

                std::vector<std::complex<double>> A(a_rows * lda, std::complex<double>{0.0, 0.0});
                std::vector<std::complex<double>> B(b_rows * ldb, std::complex<double>{0.0, 0.0});
                std::vector<std::complex<double>> C0(s.m * ldc, std::complex<double>{0.0, 0.0});
                for (auto& v : A) v = {dist(rng), dist(rng)};
                for (auto& v : B) v = {dist(rng), dist(rng)};
                for (auto& v : C0) v = {dist(rng), dist(rng)};

                const auto expected = run_complex_ref(
                    op_a, op_b, s.m, s.n, s.k, alpha, A, lda, B, ldb, beta, C0, ldc
                );

                // Exact-size unaligned scratch (+1 offset) with ZeroMallocGuard.
                std::vector<std::complex<double>> C1 = C0;
                const std::size_t need = keisan::gemm_scratch_size<std::complex<double>>(s.m, s.n, s.k, params);
                std::vector<std::complex<double>> scratch_raw(need + 1);
                {
                    ZeroMallocGuard guard("complex_gemm_unaligned_scratch");
                    keisan::gemm(op_a, op_b, s.m, s.n, s.k, alpha, A.data(), lda, B.data(), ldb,
                                 beta, C1.data(), ldc,
                                 std::span<std::complex<double>>(scratch_raw.data() + 1, need), params);
                }

                // MatrixView + noalias + WorkspaceArena with ZeroMallocGuard.
                std::vector<std::complex<double>> C2 = C0;
                keisan::WorkspaceArena arena((need + 64) * sizeof(std::complex<double>));
                keisan::MatrixView<const std::complex<double>> vA(A.data(), a_rows, a_cols, lda);
                keisan::MatrixView<const std::complex<double>> vB(B.data(), b_rows, b_cols, ldb);
                keisan::MatrixView<std::complex<double>> vC2(C2.data(), s.m, s.n, ldc);
                {
                    ZeroMallocGuard guard("complex_gemm_noalias_arena");
                    keisan::gemm(op_a, op_b, alpha, vA, vB, beta, keisan::noalias(vC2), arena, params);
                }

                for (std::size_t i = 0; i < s.m; ++i) {
                    for (std::size_t j = 0; j < s.n; ++j) {
                        expect_complex_elem_near(C1[i * ldc + j], expected[i * s.n + j], 1e-11);
                        expect_complex_elem_near(C2[i * ldc + j], expected[i * s.n + j], 1e-11);
                    }
                }
            }
        }
    }

    // 2. Aliased in-place square complex GEMM (C == A, C == B, C == A == B) with ZeroMallocGuard.
    for (std::size_t n : {std::size_t{8}, std::size_t{18}}) {
        std::vector<std::complex<double>> A0(n * n, std::complex<double>{0.0, 0.0});
        std::vector<std::complex<double>> B0(n * n, std::complex<double>{0.0, 0.0});
        for (auto& v : A0) v = {dist(rng), dist(rng)};
        for (auto& v : B0) v = {dist(rng), dist(rng)};

        const std::size_t need = keisan::gemm_scratch_size<std::complex<double>>(n, n, n, params);
        keisan::aligned_vector<std::complex<double>> scratch(need);

        // C == A with ConjTrans * Trans
        {
            const auto exp_a = run_complex_ref(
                keisan::Transpose::ConjTrans, keisan::Transpose::Trans,
                n, n, n, alpha, A0, n, B0, n, beta, A0, n
            );
            std::vector<std::complex<double>> A(A0.begin(), A0.end());
            ZeroMallocGuard guard("complex_gemm_alias_ca");
            keisan::gemm(keisan::Transpose::ConjTrans, keisan::Transpose::Trans,
                         n, n, n, alpha, A.data(), n, B0.data(), n, beta, A.data(), n,
                         std::span<std::complex<double>>(scratch), params);
            for (std::size_t idx = 0; idx < n * n; ++idx) {
                expect_complex_elem_near(A[idx], exp_a[idx], 1e-11);
            }
        }
        // C == A == B with ConjTrans * NoTrans
        {
            const auto exp_ab = run_complex_ref(
                keisan::Transpose::ConjTrans, keisan::Transpose::NoTrans,
                n, n, n, alpha, A0, n, A0, n, beta, A0, n
            );
            std::vector<std::complex<double>> A(A0.begin(), A0.end());
            ZeroMallocGuard guard("complex_gemm_alias_cab");
            keisan::gemm(keisan::Transpose::ConjTrans, keisan::Transpose::NoTrans,
                         n, n, n, alpha, A.data(), n, A.data(), n, beta, A.data(), n,
                         std::span<std::complex<double>>(scratch), params);
            for (std::size_t idx = 0; idx < n * n; ++idx) {
                expect_complex_elem_near(A[idx], exp_ab[idx], 1e-11);
            }
        }
    }

    // 3. Custom non-default block params exercising scalar planar fallback.
    {
        constexpr std::size_t M = 17, N = 19, K = 15;
        const keisan::GemmBlockParams custom{2, 3, 8, 7, 9};
        std::vector<std::complex<double>> A(K * M, std::complex<double>{0.0, 0.0});
        std::vector<std::complex<double>> B(N * K, std::complex<double>{0.0, 0.0});
        std::vector<std::complex<double>> C0(M * N, std::complex<double>{0.0, 0.0});
        for (auto& v : A) v = {dist(rng), dist(rng)};
        for (auto& v : B) v = {dist(rng), dist(rng)};
        for (auto& v : C0) v = {dist(rng), dist(rng)};
        const auto exp_custom = run_complex_ref(
            keisan::Transpose::ConjTrans, keisan::Transpose::ConjTrans,
            M, N, K, alpha, A, M, B, K, beta, C0, N
        );
        std::vector<std::complex<double>> C = C0;
        std::vector<std::complex<double>> scratch(
            keisan::gemm_scratch_size<std::complex<double>>(M, N, K, custom)
        );
        keisan::gemm(keisan::Transpose::ConjTrans, keisan::Transpose::ConjTrans,
                     M, N, K, alpha, A.data(), M, B.data(), K, beta, C.data(), N,
                     std::span<std::complex<double>>(scratch), custom);
        for (std::size_t idx = 0; idx < M * N; ++idx) {
            expect_complex_elem_near(C[idx], exp_custom[idx], 1e-11);
        }
    }

    // 4. Generic non-planar complex path (std::complex<long double>) with ConjTrans.
    {
        using CLD = std::complex<long double>;
        constexpr std::size_t M = 17, N = 16, K = 10;
        std::vector<CLD> A(K * M, CLD{1.0L, 2.0L});
        std::vector<CLD> B(N * K, CLD{3.0L, -1.0L});
        std::vector<CLD> C(M * N, CLD{0.0L, 0.0L});
        const keisan::GemmBlockParams p_ld{2, 2, 8, 5, 8};
        std::vector<CLD> scratch(keisan::gemm_scratch_size<CLD>(M, N, K, p_ld));
        keisan::gemm(keisan::Transpose::ConjTrans, keisan::Transpose::ConjTrans,
                     M, N, K, CLD{1.0L, 0.0L}, A.data(), M, B.data(), K,
                     CLD{0.0L, 0.0L}, C.data(), N, std::span<CLD>(scratch), p_ld);
        // conj(1 + 2i) * conj(3 - i) = (1 - 2i) * (3 + i) = (3 + 2) + (1 - 6)i = 5 - 5i
        const CLD expected = static_cast<long double>(K) * CLD{5.0L, -5.0L};
        for (const auto& v : C) {
            EXPECT_NEAR(static_cast<double>(v.real()), static_cast<double>(expected.real()), 1e-12);
            EXPECT_NEAR(static_cast<double>(v.imag()), static_cast<double>(expected.imag()), 1e-12);
        }
    }

    // 5. Real float/double ConjTrans is bit-identical to Trans across all 9 combinations.
    auto check_real_conj_eq_trans = [&]<typename Real>() {
        constexpr std::size_t M = 19, N = 21, K = 17;
        const auto p_r = keisan::default_gemm_block_params<Real>();
        const std::size_t need_r = keisan::gemm_scratch_size<Real>(M, N, K, p_r);
        std::vector<Real> scratch_r(need_r);
        for (auto op_a : ops) {
            for (auto op_b : ops) {
                if (op_a != keisan::Transpose::ConjTrans && op_b != keisan::Transpose::ConjTrans) {
                    continue;
                }
                const auto tr_a = (op_a == keisan::Transpose::ConjTrans) ? keisan::Transpose::Trans : op_a;
                const auto tr_b = (op_b == keisan::Transpose::ConjTrans) ? keisan::Transpose::Trans : op_b;
                const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? M : K;
                const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? K : M;
                const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? K : N;
                const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? N : K;
                std::vector<Real> A(a_rows * a_cols), B(b_rows * b_cols), C_tr(M * N), C_ct(M * N);
                for (auto& v : A) v = static_cast<Real>(dist(rng));
                for (auto& v : B) v = static_cast<Real>(dist(rng));
                for (std::size_t idx = 0; idx < M * N; ++idx) {
                    const Real v = static_cast<Real>(dist(rng));
                    C_tr[idx] = v;
                    C_ct[idx] = v;
                }
                keisan::gemm(tr_a, tr_b, M, N, K, static_cast<Real>(1.5),
                             A.data(), a_cols, B.data(), b_cols,
                             static_cast<Real>(-0.5), C_tr.data(), N,
                             std::span<Real>(scratch_r), p_r);
                keisan::gemm(op_a, op_b, M, N, K, static_cast<Real>(1.5),
                             A.data(), a_cols, B.data(), b_cols,
                             static_cast<Real>(-0.5), C_ct.data(), N,
                             std::span<Real>(scratch_r), p_r);
                for (std::size_t idx = 0; idx < M * N; ++idx) {
                    if constexpr (std::is_same_v<Real, float>) {
                        EXPECT_FLOAT_EQ(C_ct[idx], C_tr[idx]);
                    } else {
                        EXPECT_DOUBLE_EQ(C_ct[idx], C_tr[idx]);
                    }
                }
            }
        }
    };
    check_real_conj_eq_trans.template operator()<double>();
    check_real_conj_eq_trans.template operator()<float>();
}

// ---------------------------------------------------------------------------
// Issue #78: OpenMP parallel GEMM with caller-sized per-thread scratch
// ---------------------------------------------------------------------------

TEST(GemmChecksTest, ParallelScratchLayoutAndTileGridChecks) {
    KEISAN_CONTRACT("gemm.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();

    // Per-thread scratch layout sizing and overflow checks.
    keisan::detail::GemmThreadScratchLayout tl{};
    EXPECT_EQ(
        keisan::detail::compute_gemm_thread_scratch_layout_checked(
            10, 13, 7, 4, 8, 96, 256, 1024, 0, tl
        ),
        GemmCheckStatus::ok
    );
    EXPECT_EQ(tl.max_threads, 1u);
    EXPECT_EQ(tl.per_thread_elems, 196u);
    EXPECT_EQ(tl.total_elems, 196u);

    for (std::size_t threads : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
        EXPECT_EQ(
            keisan::detail::compute_gemm_thread_scratch_layout_checked(
                10, 13, 7, 4, 8, 96, 256, 1024, threads, tl
            ),
            GemmCheckStatus::ok
        );
        EXPECT_EQ(tl.max_threads, threads);
        EXPECT_EQ(tl.per_thread_elems, 196u);
        EXPECT_EQ(tl.total_elems, threads * 196u);
    }

    // Overflow when multiplying per-thread elems by max_threads.
    EXPECT_EQ(
        keisan::detail::compute_gemm_thread_scratch_layout_checked(
            10, 13, 7, 4, 8, 96, 256, 1024, kMax, tl
        ),
        GemmCheckStatus::overflow
    );
    EXPECT_EQ(tl.total_elems, 0u);

    // Public gemm_scratch_size 5-arg overload matches single-thread when max_threads == 1.
    const auto params = keisan::default_gemm_block_params<double>();
    const std::size_t single_sz = keisan::gemm_scratch_size<double>(128, 128, 64, params);
    EXPECT_EQ(keisan::gemm_scratch_size<double>(128, 128, 64, params, 1), single_sz);
    EXPECT_EQ(keisan::gemm_scratch_size<double>(128, 128, 64, params, 4), 4u * single_sz);
    EXPECT_GE(keisan::gemm_scratch_size<double>(128, 128, 64, params, 0), single_sz);

    // Per-thread scratch slot offsets are pairwise disjoint and bounds-checked.
    std::size_t off = 0;
    std::size_t prev_end = 0;
    for (std::size_t tid = 0; tid < 8; ++tid) {
        EXPECT_EQ(keisan::detail::gemm_thread_scratch_offset_checked(tid, 8, 196, 8 * 196, off),
                  GemmCheckStatus::ok);
        EXPECT_EQ(off, prev_end);
        prev_end = off + 196;
    }
    EXPECT_EQ(prev_end, 8u * 196u);
    EXPECT_EQ(keisan::detail::gemm_thread_scratch_offset_checked(8, 8, 196, 8 * 196, off),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_thread_scratch_offset_checked(0, 0, 196, 196, off),
              GemmCheckStatus::invalid_dimension);
    EXPECT_EQ(keisan::detail::gemm_thread_scratch_offset_checked(1, 4, 196, 300, off),
              GemmCheckStatus::buffer_too_small);
    EXPECT_EQ(keisan::detail::gemm_thread_scratch_offset_checked(2, 4, kMax / 2 + 1, kMax, off),
              GemmCheckStatus::overflow);

    // Tile grid invariants across regular and skewed shapes & thread counts.
    struct GridCase { std::size_t m, n, k, mr, nr, mc, kc, nc, threads; };
    const std::array<GridCase, 6> cases = {
        GridCase{128, 128, 64, 6, 8, 96, 64, 128, 1},
        GridCase{128, 128, 64, 6, 8, 96, 64, 128, 4},
        GridCase{128, 128, 64, 6, 8, 96, 64, 128, 8},
        GridCase{1, 4096, 32, 6, 8, 96, 64, 1024, 8},
        GridCase{4096, 1, 32, 6, 8, 96, 64, 1024, 8},
        GridCase{37, 41, 29, 4, 8, 10, 16, 13, 4},
    };
    for (const auto& c : cases) {
        keisan::detail::GemmParallelTileGrid grid{};
        ASSERT_EQ(
            keisan::detail::compute_gemm_parallel_tile_grid_checked(
                c.m, c.n, c.k, c.mr, c.nr, c.mc, c.kc, c.nc, c.threads, grid
            ),
            GemmCheckStatus::ok
        );
        EXPECT_LE(grid.tile_m, std::min(c.m, c.mc));
        EXPECT_LE(grid.tile_n, std::min(c.n, c.nc));
        EXPECT_GE(grid.num_tiles, 1u);

        std::vector<keisan::detail::GemmPanelTile> tiles(grid.num_tiles);
        std::size_t area_sum = 0;
        for (std::size_t ti = 0; ti < grid.num_tiles; ++ti) {
            ASSERT_EQ(keisan::detail::gemm_panel_tile_from_index_checked(grid, ti, tiles[ti]),
                      GemmCheckStatus::ok);
            EXPECT_GE(tiles[ti].mb, 1u);
            EXPECT_GE(tiles[ti].nb, 1u);
            EXPECT_LE(tiles[ti].ic + tiles[ti].mb, c.m);
            EXPECT_LE(tiles[ti].jc + tiles[ti].nb, c.n);
            EXPECT_FALSE(keisan::detail::gemm_panel_tiles_disjoint(tiles[ti], tiles[ti]));
            area_sum += tiles[ti].mb * tiles[ti].nb;
        }
        // Pairwise disjointness + exact area coverage imply exact partition of C.
        for (std::size_t i = 0; i < tiles.size(); ++i) {
            for (std::size_t j = i + 1; j < tiles.size(); ++j) {
                EXPECT_TRUE(keisan::detail::gemm_panel_tiles_disjoint(tiles[i], tiles[j]));
            }
        }
        EXPECT_EQ(area_sum, c.m * c.n);
    }

    // Static thread range partition covers [0, num_tiles) exactly with balance <= 1.
    for (std::size_t t : {std::size_t{1}, std::size_t{2}, std::size_t{3},
                          std::size_t{4}, std::size_t{7}, std::size_t{8}}) {
        for (std::size_t nt : {std::size_t{0}, std::size_t{1}, std::size_t{2},
                               std::size_t{3}, std::size_t{7}, std::size_t{13}, std::size_t{16}}) {
            std::size_t cursor = 0;
            std::size_t min_cnt = kMax;
            std::size_t max_cnt = 0;
            for (std::size_t tid = 0; tid < t; ++tid) {
                std::size_t b = 0, e = 0;
                ASSERT_EQ(keisan::detail::gemm_thread_tile_range_checked(nt, t, tid, b, e),
                          GemmCheckStatus::ok);
                EXPECT_EQ(b, cursor);
                EXPECT_LE(b, e);
                const std::size_t cnt = e - b;
                min_cnt = std::min(min_cnt, cnt);
                max_cnt = std::max(max_cnt, cnt);
                cursor = e;
            }
            EXPECT_EQ(cursor, nt);
            EXPECT_LE(max_cnt - min_cnt, 1u);
        }
    }

    // Parallel threshold predicate checks.
    EXPECT_FALSE(keisan::detail::gemm_should_use_parallel(0, 64, 64, 4, 4));
    EXPECT_FALSE(keisan::detail::gemm_should_use_parallel(64, 64, 32, 1, 4));
    EXPECT_FALSE(keisan::detail::gemm_should_use_parallel(64, 64, 32, 4, 1));
    EXPECT_FALSE(keisan::detail::gemm_should_use_parallel(5, 7, 9, 4, 4));
    EXPECT_FALSE(keisan::detail::gemm_should_use_parallel(24, 24, 24, 4, 4));
    EXPECT_TRUE(keisan::detail::gemm_should_use_parallel(64, 64, 32, 4, 4));
    EXPECT_TRUE(keisan::detail::gemm_should_use_parallel(kMax, kMax, kMax, 4, 4));
}

TEST(GemmChecksTest, ParallelGemmRealAndComplexZeroMallocOverloadsAndFallback) {
    KEISAN_CONTRACT("gemm.checks");
    std::mt19937_64 rng(0x70617267656D6DULL);
    std::uniform_real_distribution<double> dist(-1.25, 1.25);

    const std::array<std::size_t, 5> thread_counts = {0, 1, 2, 4, 8};

    // 1. Real double across raw scratch (unaligned +1), WorkspaceArena, MatrixView, NoAliasProxy.
    {
        constexpr std::size_t M = 73, N = 67, K = 31; // mnk = 151,621 >= kGemmParallelMinOps
        const std::size_t lda = K + 2, ldb = N + 3, ldc = N + 4;
        const keisan::GemmBlockParams params{
            keisan::detail::gemm_default_mr<double>(),
            keisan::detail::gemm_default_nr<double>(),
            24, 16, 24
        };
        std::vector<double> A(M * lda, 0.0);
        std::vector<double> B(K * ldb, 0.0);
        std::vector<double> C0(M * ldc, 777.5);
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t p = 0; p < K; ++p) A[i * lda + p] = dist(rng);
        }
        for (std::size_t p = 0; p < K; ++p) {
            for (std::size_t j = 0; j < N; ++j) B[p * ldb + j] = dist(rng);
        }
        for (std::size_t i = 0; i < M; ++i) {
            for (std::size_t j = 0; j < N; ++j) C0[i * ldc + j] = dist(rng);
        }

        // Single-thread reference.
        std::vector<double> C_ref = C0;
        std::vector<double> ref_scratch(keisan::gemm_scratch_size<double>(M, N, K, params));
        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     M, N, K, 1.5, A.data(), lda, B.data(), ldb, -0.25, C_ref.data(), ldc,
                     std::span<double>(ref_scratch), params);

        keisan::MatrixView<const double> vA(A.data(), M, K, lda);
        keisan::MatrixView<const double> vB(B.data(), K, N, ldb);

        // Warm up the OpenMP thread pool for both 8 threads and runtime default (0)
        // before ZeroMallocGuard so lazy runtime worker creation is not charged to keisan::gemm.
        for (std::size_t warm_t : {std::size_t{8}, std::size_t{0}}) {
            const std::size_t warm_need = keisan::gemm_scratch_size<double>(M, N, K, params, warm_t);
            std::vector<double> warm_scratch(warm_need, 0.0);
            std::vector<double> C_warm = C0;
            keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                         M, N, K, 1.5, A.data(), lda, B.data(), ldb, -0.25, C_warm.data(), ldc,
                         std::span<double>(warm_scratch), params, warm_t);
        }

        for (std::size_t t : thread_counts) {
            const std::size_t need = keisan::gemm_scratch_size<double>(M, N, K, params, t);
            std::vector<double> raw_scratch(need + 1, 0.0);
            keisan::WorkspaceArena arena((need + 64) * sizeof(double));

            std::vector<double> C_raw = C0;
            std::vector<double> C_arena = C0;
            std::vector<double> C_view = C0;
            std::vector<double> C_noalias = C0;
            std::vector<double> C_noalias_arena = C0;

            keisan::MatrixView<double> vC_view(C_view.data(), M, N, ldc);
            keisan::MatrixView<double> vC_na(C_noalias.data(), M, N, ldc);
            keisan::MatrixView<double> vC_na_ar(C_noalias_arena.data(), M, N, ldc);

            {
                ZeroMallocGuard guard("parallel_gemm_double_raw");
                keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                             M, N, K, 1.5, A.data(), lda, B.data(), ldb, -0.25, C_raw.data(), ldc,
                             std::span<double>(raw_scratch.data() + 1, need), params, t);
            }
            {
                ZeroMallocGuard guard("parallel_gemm_double_arena");
                keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                             M, N, K, 1.5, A.data(), lda, B.data(), ldb, -0.25, C_arena.data(), ldc,
                             arena, params, t);
            }
            {
                ZeroMallocGuard guard("parallel_gemm_double_view");
                keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                             1.5, vA, vB, -0.25, vC_view,
                             std::span<double>(raw_scratch.data() + 1, need), params, t);
            }
            {
                ZeroMallocGuard guard("parallel_gemm_double_noalias");
                keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                             1.5, vA, vB, -0.25, keisan::noalias(vC_na),
                             std::span<double>(raw_scratch.data() + 1, need), params, t);
            }
            {
                ZeroMallocGuard guard("parallel_gemm_double_noalias_arena");
                keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                             1.5, vA, vB, -0.25, keisan::noalias(vC_na_ar),
                             arena, params, t);
            }

            for (std::size_t i = 0; i < M; ++i) {
                for (std::size_t j = 0; j < N; ++j) {
                    const std::size_t idx = i * ldc + j;
                    EXPECT_NEAR(C_raw[idx], C_ref[idx], 1e-11);
                    EXPECT_NEAR(C_arena[idx], C_ref[idx], 1e-11);
                    EXPECT_NEAR(C_view[idx], C_ref[idx], 1e-11);
                    EXPECT_NEAR(C_noalias[idx], C_ref[idx], 1e-11);
                    EXPECT_NEAR(C_noalias_arena[idx], C_ref[idx], 1e-11);
                }
                for (std::size_t j = N; j < ldc; ++j) {
                    const std::size_t idx = i * ldc + j;
                    EXPECT_DOUBLE_EQ(C_raw[idx], 777.5);
                    EXPECT_DOUBLE_EQ(C_noalias[idx], 777.5);
                }
            }
        }

        // Undersized scratch rejection when checks & exceptions are enabled.
#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
        const std::size_t need4 = keisan::gemm_scratch_size<double>(M, N, K, params, 4);
        std::vector<double> tiny_scratch(need4 - 1, 0.0);
        std::vector<double> C_err = C0;
        EXPECT_THROW(
            keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                         M, N, K, 1.0, A.data(), lda, B.data(), ldb, 0.0, C_err.data(), ldc,
                         std::span<double>(tiny_scratch), params, 4),
            std::invalid_argument
        );
#endif
    }

    // 2. Complex planar std::complex<double> with ConjTrans across thread counts {1, 2, 4, 8}.
    {
        using C = std::complex<double>;
        constexpr std::size_t M = 65, N = 53, K = 29; // mnk = 99,905 >= kGemmParallelMinOps
        const keisan::GemmBlockParams params{
            keisan::detail::gemm_default_mr<C>(),
            keisan::detail::gemm_default_nr<C>(),
            24, 16, 24
        };
        const C alpha(1.25, -0.5);
        const C beta(-0.5, 0.75);
        std::vector<C> A(K * M);
        std::vector<C> B(N * K);
        std::vector<C> C0(M * N);
        for (auto& v : A) v = {dist(rng), dist(rng)};
        for (auto& v : B) v = {dist(rng), dist(rng)};
        for (auto& v : C0) v = {dist(rng), dist(rng)};

        std::vector<C> C_ref = C0;
        std::vector<C> ref_scratch(keisan::gemm_scratch_size<C>(M, N, K, params));
        keisan::gemm(keisan::Transpose::ConjTrans, keisan::Transpose::Trans,
                     M, N, K, alpha, A.data(), M, B.data(), K, beta, C_ref.data(), N,
                     std::span<C>(ref_scratch), params);

        for (std::size_t t : {std::size_t{1}, std::size_t{2}, std::size_t{4}, std::size_t{8}}) {
            const std::size_t need = keisan::gemm_scratch_size<C>(M, N, K, params, t);
            std::vector<C> scratch(need);
            std::vector<C> C_par = C0;
            {
                ZeroMallocGuard guard("parallel_gemm_complex_planar");
                keisan::gemm(keisan::Transpose::ConjTrans, keisan::Transpose::Trans,
                             M, N, K, alpha, A.data(), M, B.data(), K, beta, C_par.data(), N,
                             std::span<C>(scratch), params, t);
            }
            for (std::size_t idx = 0; idx < M * N; ++idx) {
                expect_complex_elem_near(C_par[idx], C_ref[idx], 1e-11);
            }
        }
    }

    // 3. Aliased fallback (C == A) stays race-free and exact.
#if !defined(KEISAN_STRICT_ZERO_MALLOC)
    {
        constexpr std::size_t N = 48; // mnk = 110,592 >= kGemmParallelMinOps
        const auto params = keisan::default_gemm_block_params<double>();
        std::vector<double> A0(N * N);
        for (auto& v : A0) v = dist(rng);
        std::vector<double> A_ref = A0;
        std::vector<double> A_par = A0;
        std::vector<double> ref_scratch(keisan::gemm_scratch_size<double>(N, N, N, params));
        std::vector<double> par_scratch(keisan::gemm_scratch_size<double>(N, N, N, params, 4));
        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     N, N, N, 1.25, A_ref.data(), N, A_ref.data(), N, -0.5, A_ref.data(), N,
                     std::span<double>(ref_scratch), params);
        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     N, N, N, 1.25, A_par.data(), N, A_par.data(), N, -0.5, A_par.data(), N,
                     std::span<double>(par_scratch), params, 4);
        for (std::size_t idx = 0; idx < N * N; ++idx) {
            EXPECT_NEAR(A_par[idx], A_ref[idx], 1e-11);
        }
    }
#endif

    // 4. Below-threshold, small, and empty/zero-alpha fallbacks with ZeroMallocGuard.
    {
        const auto params = keisan::default_gemm_block_params<double>();
        std::vector<double> A(24 * 24, 1.0);
        std::vector<double> B(24 * 24, 2.0);
        std::vector<double> C(24 * 24, 3.0);
        std::vector<double> scratch(keisan::gemm_scratch_size<double>(24, 24, 24, params, 4));
        ZeroMallocGuard guard("parallel_gemm_fallbacks");
        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     24, 24, 24, 1.0, A.data(), 24, B.data(), 24, 1.0, C.data(), 24,
                     std::span<double>(scratch), params, 4);
        for (double v : C) EXPECT_DOUBLE_EQ(v, 51.0);

        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     24, 24, 24, 0.0, A.data(), 24, B.data(), 24, 0.5, C.data(), 24,
                     std::span<double>(scratch), params, 4);
        for (double v : C) EXPECT_DOUBLE_EQ(v, 25.5);

        keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                     0, 24, 24, 1.0,
                     static_cast<const double*>(nullptr), 0,
                     static_cast<const double*>(nullptr), 0,
                     1.0, static_cast<double*>(nullptr), 0,
                     std::span<double>(), params, 4);
    }
}

} // namespace
