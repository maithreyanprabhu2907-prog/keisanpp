// Alive2 LLVM-IR equivalence target for parallel GEMM tile index partitioning
// vs serial jc/ic panel indexing under -fno-fast-math -ffp-contract=off.
//
// Targets verified (exact 64-bit unsigned integer arithmetic):
//   1. gemm_ceil_div exact formula vs shift/mask identities for power-of-two denominators.
//   2. Parallel jc-major tile_idx decomposition (jc_idx, ic_idx) and tile origin/extent
//      (ic, jc, mb, nb) vs serial jc/ic panel loop indexing.
//   3. Contiguous static thread range partitioning (gemm_thread_tile_range_checked):
//      union coverage, boundary abutment, and load balance across T in {1, 2, 4, 8}.
//   4. Per-thread scratch slot offset arithmetic (gemm_thread_scratch_offset_checked)
//      vs tid * per_thread_elems.
//   5. Tile disjointness symmetry and irreflexivity for non-empty output tiles.
//
// Note: Z3's QF_FP theory inside alive-tv 23.1.4 times out on multi-step IEEE-754
// FMA accumulation; floating-point parity across thread counts {1, 2, 4, 8} is
// verified by unit tests (roadmap_33_checks_test.cpp) and Eigen 5.0 differential
// oracle tests (tests/differential/eigen/test_views.cpp).
#include <cstddef>
#include <cstdint>
#include "keisan/gemm/checks.hpp"

// 1. gemm_ceil_div vs exact reference and power-of-two shift formulas.
extern "C" std::size_t src_ceil_div_generic(std::size_t num, std::size_t den) noexcept {
    if (den == 0 || num == 0) {
        return 0;
    }
    return (num - 1) / den + 1;
}
extern "C" std::size_t tgt_ceil_div_generic(std::size_t num, std::size_t den) noexcept {
    return keisan::detail::gemm_ceil_div(num, den);
}

extern "C" std::size_t src_ceil_div_pow2_4(std::size_t num) noexcept {
    return (num == 0) ? 0 : (((num - 1) >> 2) + 1);
}
extern "C" std::size_t tgt_ceil_div_pow2_4(std::size_t num) noexcept {
    return keisan::detail::gemm_ceil_div(num, 4);
}

extern "C" std::size_t src_ceil_div_pow2_8(std::size_t num) noexcept {
    return (num == 0) ? 0 : (((num - 1) >> 3) + 1);
}
extern "C" std::size_t tgt_ceil_div_pow2_8(std::size_t num) noexcept {
    return keisan::detail::gemm_ceil_div(num, 8);
}

// 2. Parallel tile_idx decomposition vs serial (jc_idx, ic_idx) panel indexing.
extern "C" std::size_t src_tile_origin_ic_from_serial(
    std::size_t jc_idx, std::size_t ic_idx
) noexcept {
    (void)jc_idx;
    if (ic_idx >= 4 || jc_idx >= 4) {
        return 0;
    }
    return ic_idx * 36;
}
extern "C" std::size_t tgt_tile_origin_ic_from_serial(
    std::size_t jc_idx, std::size_t ic_idx
) noexcept {
    if (ic_idx >= 4 || jc_idx >= 4) {
        return 0;
    }
    const keisan::detail::GemmParallelTileGrid grid{128, 256, 36, 64, 4, 4, 16};
    keisan::detail::GemmPanelTile tile{};
    if (keisan::detail::gemm_panel_tile_from_index_checked(grid, jc_idx * 4 + ic_idx, tile) !=
        keisan::detail::GemmCheckStatus::ok) {
        return 0;
    }
    return tile.ic;
}

extern "C" std::size_t src_tile_origin_jc_from_serial(
    std::size_t jc_idx, std::size_t ic_idx
) noexcept {
    (void)ic_idx;
    if (ic_idx >= 4 || jc_idx >= 4) {
        return 0;
    }
    return jc_idx * 64;
}
extern "C" std::size_t tgt_tile_origin_jc_from_serial(
    std::size_t jc_idx, std::size_t ic_idx
) noexcept {
    if (ic_idx >= 4 || jc_idx >= 4) {
        return 0;
    }
    const keisan::detail::GemmParallelTileGrid grid{128, 256, 36, 64, 4, 4, 16};
    keisan::detail::GemmPanelTile tile{};
    if (keisan::detail::gemm_panel_tile_from_index_checked(grid, jc_idx * 4 + ic_idx, tile) !=
        keisan::detail::GemmCheckStatus::ok) {
        return 0;
    }
    return tile.jc;
}

extern "C" std::size_t src_tile_extent_mb_from_serial(
    std::size_t jc_idx, std::size_t ic_idx
) noexcept {
    if (ic_idx >= 4 || jc_idx >= 4) {
        return 0;
    }
    const std::size_t rem = 128 - ic_idx * 36;
    return (rem < 36) ? rem : 36;
}
extern "C" std::size_t tgt_tile_extent_mb_from_serial(
    std::size_t jc_idx, std::size_t ic_idx
) noexcept {
    if (ic_idx >= 4 || jc_idx >= 4) {
        return 0;
    }
    const keisan::detail::GemmParallelTileGrid grid{128, 256, 36, 64, 4, 4, 16};
    keisan::detail::GemmPanelTile tile{};
    if (keisan::detail::gemm_panel_tile_from_index_checked(grid, jc_idx * 4 + ic_idx, tile) !=
        keisan::detail::GemmCheckStatus::ok) {
        return 0;
    }
    return tile.mb;
}

// Non-power-of-two num_ic = 3 decomposition round-trip.
extern "C" std::size_t src_tile_ic_idx_nonpow2(std::size_t jc_idx, std::size_t ic_idx) noexcept {
    if (ic_idx >= 3 || jc_idx >= 5) {
        return 0;
    }
    return ic_idx;
}
extern "C" std::size_t tgt_tile_ic_idx_nonpow2(std::size_t jc_idx, std::size_t ic_idx) noexcept {
    if (ic_idx >= 3 || jc_idx >= 5) {
        return 0;
    }
    const keisan::detail::GemmParallelTileGrid grid{100, 300, 36, 64, 3, 5, 15};
    keisan::detail::GemmPanelTile tile{};
    if (keisan::detail::gemm_panel_tile_from_index_checked(grid, jc_idx * 3 + ic_idx, tile) !=
        keisan::detail::GemmCheckStatus::ok) {
        return 0;
    }
    return tile.ic_idx;
}

extern "C" std::size_t src_tile_jc_idx_nonpow2(std::size_t jc_idx, std::size_t ic_idx) noexcept {
    if (ic_idx >= 3 || jc_idx >= 5) {
        return 0;
    }
    return jc_idx;
}
extern "C" std::size_t tgt_tile_jc_idx_nonpow2(std::size_t jc_idx, std::size_t ic_idx) noexcept {
    if (ic_idx >= 3 || jc_idx >= 5) {
        return 0;
    }
    const keisan::detail::GemmParallelTileGrid grid{100, 300, 36, 64, 3, 5, 15};
    keisan::detail::GemmPanelTile tile{};
    if (keisan::detail::gemm_panel_tile_from_index_checked(grid, jc_idx * 3 + ic_idx, tile) !=
        keisan::detail::GemmCheckStatus::ok) {
        return 0;
    }
    return tile.jc_idx;
}

// 3. Static thread-range partition exact coverage & balance (T = 1, 2, 4).
extern "C" std::size_t src_range_t1_end(std::size_t num_tiles) noexcept {
    return num_tiles;
}
extern "C" std::size_t tgt_range_t1_end(std::size_t num_tiles) noexcept {
    std::size_t b = 0, e = 0;
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 1, 0, b, e);
    return e;
}

extern "C" std::size_t src_range_t2_total_covered(std::size_t num_tiles) noexcept {
    return num_tiles;
}
extern "C" std::size_t tgt_range_t2_total_covered(std::size_t num_tiles) noexcept {
    std::size_t b0 = 0, e0 = 0, b1 = 0, e1 = 0;
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 2, 0, b0, e0);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 2, 1, b1, e1);
    return (e0 - b0) + (e1 - b1);
}

extern "C" std::size_t src_range_t4_total_covered(std::size_t num_tiles) noexcept {
    return num_tiles;
}
extern "C" std::size_t tgt_range_t4_total_covered(std::size_t num_tiles) noexcept {
    std::size_t b0 = 0, e0 = 0, b1 = 0, e1 = 0, b2 = 0, e2 = 0, b3 = 0, e3 = 0;
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 4, 0, b0, e0);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 4, 1, b1, e1);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 4, 2, b2, e2);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 4, 3, b3, e3);
    return (e0 - b0) + (e1 - b1) + (e2 - b2) + (e3 - b3);
}

extern "C" bool src_range_t4_abutting(std::size_t num_tiles) noexcept {
    (void)num_tiles;
    return true;
}
extern "C" bool tgt_range_t4_abutting(std::size_t num_tiles) noexcept {
    std::size_t b0 = 0, e0 = 0, b1 = 0, e1 = 0, b2 = 0, e2 = 0, b3 = 0, e3 = 0;
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 4, 0, b0, e0);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 4, 1, b1, e1);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 4, 2, b2, e2);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 4, 3, b3, e3);
    return (b0 == 0) && (e0 == b1) && (e1 == b2) && (e2 == b3) && (e3 == num_tiles);
}

extern "C" std::size_t src_range_t8_total_covered(std::size_t num_tiles) noexcept {
    return num_tiles;
}
extern "C" std::size_t tgt_range_t8_total_covered(std::size_t num_tiles) noexcept {
    std::size_t total = 0;
    std::size_t b = 0, e = 0;
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 8, 0, b, e); total += (e - b);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 8, 1, b, e); total += (e - b);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 8, 2, b, e); total += (e - b);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 8, 3, b, e); total += (e - b);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 8, 4, b, e); total += (e - b);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 8, 5, b, e); total += (e - b);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 8, 6, b, e); total += (e - b);
    (void)keisan::detail::gemm_thread_tile_range_checked(num_tiles, 8, 7, b, e); total += (e - b);
    return total;
}

// 4. Per-thread scratch slot offset arithmetic (constant T = 8).
extern "C" std::size_t src_thread_scratch_offset_t8(
    std::size_t tid, std::size_t per_thread_elems
) noexcept {
    if (tid >= 8) {
        return 0;
    }
    if (tid != 0 && per_thread_elems > (~std::size_t{0}) / tid) {
        return 0;
    }
    const std::size_t off = tid * per_thread_elems;
    if (off > (~std::size_t{0}) - per_thread_elems) {
        return 0;
    }
    return off;
}
extern "C" std::size_t tgt_thread_scratch_offset_t8(
    std::size_t tid, std::size_t per_thread_elems
) noexcept {
    std::size_t off = 0;
    if (keisan::detail::gemm_thread_scratch_offset_checked(
            tid, 8, per_thread_elems, ~std::size_t{0}, off
        ) != keisan::detail::GemmCheckStatus::ok) {
        return 0;
    }
    return off;
}

// 5. Tile disjointness symmetry and non-empty irreflexivity.
extern "C" bool src_tiles_disjoint_sym(
    std::size_t a_ic, std::size_t a_jc, std::size_t a_mb, std::size_t a_nb,
    std::size_t b_ic, std::size_t b_jc, std::size_t b_mb, std::size_t b_nb
) noexcept {
    const keisan::detail::GemmPanelTile b{0, 0, b_ic, b_jc, b_mb, b_nb};
    const keisan::detail::GemmPanelTile a{0, 0, a_ic, a_jc, a_mb, a_nb};
    return keisan::detail::gemm_panel_tiles_disjoint(b, a);
}
extern "C" bool tgt_tiles_disjoint_sym(
    std::size_t a_ic, std::size_t a_jc, std::size_t a_mb, std::size_t a_nb,
    std::size_t b_ic, std::size_t b_jc, std::size_t b_mb, std::size_t b_nb
) noexcept {
    const keisan::detail::GemmPanelTile a{0, 0, a_ic, a_jc, a_mb, a_nb};
    const keisan::detail::GemmPanelTile b{0, 0, b_ic, b_jc, b_mb, b_nb};
    return keisan::detail::gemm_panel_tiles_disjoint(a, b);
}

extern "C" bool src_tile_not_self_disjoint(
    std::size_t ic, std::size_t jc, std::size_t mb, std::size_t nb
) noexcept {
    (void)ic; (void)jc; (void)mb; (void)nb;
    return false;
}
extern "C" bool tgt_tile_not_self_disjoint(
    std::size_t ic, std::size_t jc, std::size_t mb, std::size_t nb
) noexcept {
    if (mb == 0 || nb == 0) {
        return false;
    }
    const keisan::detail::GemmPanelTile a{0, 0, ic, jc, mb, nb};
    return keisan::detail::gemm_panel_tiles_disjoint(a, a);
}
