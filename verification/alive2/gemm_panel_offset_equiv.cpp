// Alive2 LLVM-IR equivalence target for GEMM packed-panel offset arithmetic
// (packed_panel_offset_a / packed_panel_offset_b) vs flat scalar micro-panel
// indexing reference, plus gemm_round_down_mult and micro-lane remainder.
//
// Full 64-bit unsigned arithmetic is checked via clean algebraic decomposition:
//   (1) gemm_round_down_mult(x, M) == (x / M) * M  (for M in {4, 6, 8, 16} and generic M)
//   (2) x - gemm_round_down_mult(x, M) == x % M    (for M in {4, 8, 16})
//   (3) packed_panel_offset_{a,b}(gemm_round_down_mult(idx, M), kc, k, lane, M)
//       == (idx / M) * (M * kc) + k * M + lane     (for M in {4, 8, 16})
//   (4) packed_panel_offset_{a,b}(panel_idx * tile, kc, k, lane, tile)
//       == panel_idx * (tile * kc) + k * tile + lane (generic runtime tile, incl. non-pow2 like 6)
#include <cstddef>
#include "keisan/gemm/checks.hpp"

// 1. gemm_round_down_mult vs exact floor-division multiple (64-bit unsigned).
extern "C" std::size_t src_round_down_mr4(std::size_t row) noexcept {
    return (row / 4) * 4;
}
extern "C" std::size_t tgt_round_down_mr4(std::size_t row) noexcept {
    return keisan::detail::gemm_round_down_mult(row, 4);
}

extern "C" std::size_t src_round_down_mr6(std::size_t row) noexcept {
    return (row / 6) * 6;
}
extern "C" std::size_t tgt_round_down_mr6(std::size_t row) noexcept {
    return keisan::detail::gemm_round_down_mult(row, 6);
}

extern "C" std::size_t src_round_down_nr8(std::size_t col) noexcept {
    return (col / 8) * 8;
}
extern "C" std::size_t tgt_round_down_nr8(std::size_t col) noexcept {
    return keisan::detail::gemm_round_down_mult(col, 8);
}

extern "C" std::size_t src_round_down_nr16(std::size_t col) noexcept {
    return (col / 16) * 16;
}
extern "C" std::size_t tgt_round_down_nr16(std::size_t col) noexcept {
    return keisan::detail::gemm_round_down_mult(col, 16);
}

extern "C" std::size_t src_round_down_generic(std::size_t val, std::size_t mult) noexcept {
    return (mult <= 1) ? val : ((val / mult) * mult);
}
extern "C" std::size_t tgt_round_down_generic(std::size_t val, std::size_t mult) noexcept {
    return keisan::detail::gemm_round_down_mult(val, mult);
}

// 2. Micro-lane remainder identity (64-bit unsigned).
extern "C" std::size_t src_lane_rem_mr4(std::size_t row) noexcept {
    return row % 4;
}
extern "C" std::size_t tgt_lane_rem_mr4(std::size_t row) noexcept {
    return row - keisan::detail::gemm_round_down_mult(row, 4);
}

extern "C" std::size_t src_lane_rem_nr8(std::size_t col) noexcept {
    return col % 8;
}
extern "C" std::size_t tgt_lane_rem_nr8(std::size_t col) noexcept {
    return col - keisan::detail::gemm_round_down_mult(col, 8);
}

extern "C" std::size_t src_lane_rem_nr16(std::size_t col) noexcept {
    return col % 16;
}
extern "C" std::size_t tgt_lane_rem_nr16(std::size_t col) noexcept {
    return col - keisan::detail::gemm_round_down_mult(col, 16);
}

// 3. Packed panel offset from aligned panel base (64-bit unsigned).
extern "C" std::size_t src_pack_a_offset_mr4_panel_base(
    std::size_t panel_i, std::size_t kc, std::size_t k_idx, std::size_t r_idx
) noexcept {
    return (panel_i / 4) * (4 * kc) + k_idx * 4 + r_idx;
}
extern "C" std::size_t tgt_pack_a_offset_mr4_panel_base(
    std::size_t panel_i, std::size_t kc, std::size_t k_idx, std::size_t r_idx
) noexcept {
    const std::size_t aligned = keisan::detail::gemm_round_down_mult(panel_i, 4);
    return keisan::detail::packed_panel_offset_a(aligned, kc, k_idx, r_idx, 4);
}

extern "C" std::size_t src_pack_b_offset_nr8_panel_base(
    std::size_t panel_j, std::size_t kc, std::size_t k_idx, std::size_t c_idx
) noexcept {
    return (panel_j / 8) * (8 * kc) + k_idx * 8 + c_idx;
}
extern "C" std::size_t tgt_pack_b_offset_nr8_panel_base(
    std::size_t panel_j, std::size_t kc, std::size_t k_idx, std::size_t c_idx
) noexcept {
    const std::size_t aligned = keisan::detail::gemm_round_down_mult(panel_j, 8);
    return keisan::detail::packed_panel_offset_b(aligned, kc, k_idx, c_idx, 8);
}

extern "C" std::size_t src_pack_b_offset_nr16_panel_base(
    std::size_t panel_j, std::size_t kc, std::size_t k_idx, std::size_t c_idx
) noexcept {
    return (panel_j / 16) * (16 * kc) + k_idx * 16 + c_idx;
}
extern "C" std::size_t tgt_pack_b_offset_nr16_panel_base(
    std::size_t panel_j, std::size_t kc, std::size_t k_idx, std::size_t c_idx
) noexcept {
    const std::size_t aligned = keisan::detail::gemm_round_down_mult(panel_j, 16);
    return keisan::detail::packed_panel_offset_b(aligned, kc, k_idx, c_idx, 16);
}

// 4. Generic tile packed panel offset (64-bit unsigned, covers non-pow2 tiles like MR=6).
extern "C" std::size_t src_pack_a_offset_mr6_tiled(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t r_idx
) noexcept {
    return panel_idx * (6 * kc) + k_idx * 6 + r_idx;
}
extern "C" std::size_t tgt_pack_a_offset_mr6_tiled(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t r_idx
) noexcept {
    return keisan::detail::packed_panel_offset_a(panel_idx * 6, kc, k_idx, r_idx, 6);
}

extern "C" std::size_t src_pack_panel_a_generic(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return panel_idx * (tile * kc) + k_idx * tile + lane;
}
extern "C" std::size_t tgt_pack_panel_a_generic(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return keisan::detail::packed_panel_offset_a(panel_idx * tile, kc, k_idx, lane, tile);
}

extern "C" std::size_t src_pack_panel_b_generic(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return panel_idx * (tile * kc) + k_idx * tile + lane;
}
extern "C" std::size_t tgt_pack_panel_b_generic(
    std::size_t panel_idx, std::size_t kc, std::size_t k_idx, std::size_t lane, std::size_t tile
) noexcept {
    return keisan::detail::packed_panel_offset_b(panel_idx * tile, kc, k_idx, lane, tile);
}
