#include <gtest/gtest.h>
#include "support/contract.hpp"

#include <keisan/gemm/checks.hpp>
#include <keisan/matrix_free/checks.hpp>
#include <keisan/gemm.hpp>
#include <keisan/matrix_free.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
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

} // namespace
