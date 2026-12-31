#pragma once

// keisan/gemm/checks.hpp
// Pure, noexcept, zero-allocation leaf validation and panel-geometry kernels
// for cache-blocked GEMM (ADR 0001 / ADR 0004 seam).
// Intentionally independent of ksimd.hpp, OpenMP, and exception wrappers so
// Clang 14 SeaHorn and Alive2 can verify these functions directly.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace keisan::detail {

    inline constexpr std::size_t kGemmPanelAlignment = 64;
    inline constexpr std::size_t kGemmSmallMaxDim = 64;
    inline constexpr std::size_t kGemmSmallMaxOps = 2048;
    inline constexpr std::size_t kGemmParallelMinOps = 65536;

    enum class GemmCheckStatus : std::uint8_t {
        ok = 0,
        invalid_dimension,
        invalid_leading_dim,
        null_pointer,
        overflow,
        buffer_too_small
    };

    struct GemmPanelLayout {
        std::size_t mr = 0;
        std::size_t nr = 0;
        std::size_t mc = 0;
        std::size_t kc = 0;
        std::size_t nc = 0;
        std::size_t mc_pad = 0;
        std::size_t nc_pad = 0;
        std::size_t pack_a_elems = 0;
        std::size_t pack_b_elems = 0;
        std::size_t total_elems = 0;
    };

    [[nodiscard]] constexpr bool gemm_checked_mul(
        std::size_t a,
        std::size_t b,
        std::size_t& out
    ) noexcept {
        if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
            return false;
        }
        out = a * b;
        return true;
    }

    [[nodiscard]] constexpr bool gemm_checked_add(
        std::size_t a,
        std::size_t b,
        std::size_t& out
    ) noexcept {
        if (a > std::numeric_limits<std::size_t>::max() - b) {
            return false;
        }
        out = a + b;
        return true;
    }

    [[nodiscard]] constexpr bool gemm_round_up_mult_checked(
        std::size_t value,
        std::size_t mult,
        std::size_t& out
    ) noexcept {
        if (mult <= 1) {
            out = value;
            return true;
        }
        const std::size_t rem = value % mult;
        if (rem == 0) {
            out = value;
            return true;
        }
        const std::size_t add = mult - rem;
        return gemm_checked_add(value, add, out);
    }

    [[nodiscard]] constexpr std::size_t gemm_round_down_mult(
        std::size_t value,
        std::size_t mult
    ) noexcept {
        if (mult <= 1) {
            return value;
        }
        return (value / mult) * mult;
    }

    [[nodiscard]] constexpr GemmCheckStatus compute_gemm_panel_layout_checked(
        std::size_t m,
        std::size_t n,
        std::size_t k,
        std::size_t mr_in,
        std::size_t nr_in,
        std::size_t mc_in,
        std::size_t kc_in,
        std::size_t nc_in,
        GemmPanelLayout& out
    ) noexcept {
        out = GemmPanelLayout{};
        if (m == 0 || n == 0 || k == 0) {
            return GemmCheckStatus::ok;
        }

        const std::size_t mr = (mr_in == 0) ? 1 : mr_in;
        const std::size_t nr = (nr_in == 0) ? 1 : nr_in;
        const std::size_t mc = std::min(m, (mc_in == 0) ? m : mc_in);
        const std::size_t kc = std::min(k, (kc_in == 0) ? k : kc_in);
        const std::size_t nc = std::min(n, (nc_in == 0) ? n : nc_in);

        std::size_t mc_pad = 0;
        std::size_t nc_pad = 0;
        std::size_t pack_a = 0;
        std::size_t pack_b = 0;
        std::size_t total = 0;

        if (!gemm_round_up_mult_checked(mc, mr, mc_pad) ||
            !gemm_round_up_mult_checked(nc, nr, nc_pad) ||
            !gemm_checked_mul(mc_pad, kc, pack_a) ||
            !gemm_checked_mul(kc, nc_pad, pack_b) ||
            !gemm_checked_add(pack_a, pack_b, total)) {
            return GemmCheckStatus::overflow;
        }

        out.mr = mr;
        out.nr = nr;
        out.mc = mc;
        out.kc = kc;
        out.nc = nc;
        out.mc_pad = mc_pad;
        out.nc_pad = nc_pad;
        out.pack_a_elems = pack_a;
        out.pack_b_elems = pack_b;
        out.total_elems = total;
        return GemmCheckStatus::ok;
    }

    [[nodiscard]] constexpr GemmCheckStatus check_gemm_matrix_args(
        bool op_a_trans,
        bool op_b_trans,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        const void* A,
        std::size_t lda,
        const void* B,
        std::size_t ldb,
        const void* C,
        std::size_t ldc
    ) noexcept {
        if (m == 0 || n == 0) {
            return GemmCheckStatus::ok;
        }
        if (C == nullptr) {
            return GemmCheckStatus::null_pointer;
        }
        if (ldc < n) {
            return GemmCheckStatus::invalid_leading_dim;
        }
        if (k == 0) {
            return GemmCheckStatus::ok;
        }
        if (A == nullptr || B == nullptr) {
            return GemmCheckStatus::null_pointer;
        }
        const std::size_t min_lda = op_a_trans ? m : k;
        const std::size_t min_ldb = op_b_trans ? k : n;
        if (lda < min_lda || ldb < min_ldb) {
            return GemmCheckStatus::invalid_leading_dim;
        }
        return GemmCheckStatus::ok;
    }

    [[nodiscard]] constexpr GemmCheckStatus check_gemm_scratch_capacity(
        std::size_t available_elems,
        std::size_t required_elems
    ) noexcept {
        return (available_elems < required_elems)
            ? GemmCheckStatus::buffer_too_small
            : GemmCheckStatus::ok;
    }

    [[nodiscard]] constexpr GemmCheckStatus packed_panel_offset_checked(
        std::size_t panel_start,
        std::size_t kc,
        std::size_t k_idx,
        std::size_t lane_idx,
        std::size_t tile,
        std::size_t padded_extent,
        std::size_t& out_offset
    ) noexcept {
        out_offset = 0;
        if (tile == 0 || k_idx >= kc || lane_idx >= tile ||
            panel_start >= padded_extent ||
            (padded_extent % tile) != 0 || (panel_start % tile) != 0) {
            return GemmCheckStatus::invalid_dimension;
        }
        std::size_t base = 0;
        std::size_t k_off = 0;
        std::size_t sum = 0;
        if (!gemm_checked_mul(panel_start, kc, base) ||
            !gemm_checked_mul(k_idx, tile, k_off) ||
            !gemm_checked_add(base, k_off, sum) ||
            !gemm_checked_add(sum, lane_idx, out_offset)) {
            return GemmCheckStatus::overflow;
        }
        return GemmCheckStatus::ok;
    }

    // Offset within a packed A buffer for micro-panel starting at row panel_i
    // (a multiple of mr), column k_idx within the KC slice, and lane r_idx in [0, mr).
    [[nodiscard]] constexpr std::size_t packed_panel_offset_a(
        std::size_t panel_i,
        std::size_t kc,
        std::size_t k_idx,
        std::size_t r_idx,
        std::size_t mr
    ) noexcept {
        return panel_i * kc + k_idx * mr + r_idx;
    }

    [[nodiscard]] constexpr GemmCheckStatus packed_panel_offset_a_checked(
        std::size_t panel_i,
        std::size_t kc,
        std::size_t k_idx,
        std::size_t r_idx,
        std::size_t mr,
        std::size_t mc_pad,
        std::size_t& out_offset
    ) noexcept {
        return packed_panel_offset_checked(panel_i, kc, k_idx, r_idx, mr, mc_pad, out_offset);
    }

    // Offset within a packed B buffer for micro-panel starting at col panel_j
    // (a multiple of nr), row k_idx within the KC slice, and lane c_idx in [0, nr).
    [[nodiscard]] constexpr std::size_t packed_panel_offset_b(
        std::size_t panel_j,
        std::size_t kc,
        std::size_t k_idx,
        std::size_t c_idx,
        std::size_t nr
    ) noexcept {
        return panel_j * kc + k_idx * nr + c_idx;
    }

    [[nodiscard]] constexpr GemmCheckStatus packed_panel_offset_b_checked(
        std::size_t panel_j,
        std::size_t kc,
        std::size_t k_idx,
        std::size_t c_idx,
        std::size_t nr,
        std::size_t nc_pad,
        std::size_t& out_offset
    ) noexcept {
        return packed_panel_offset_checked(panel_j, kc, k_idx, c_idx, nr, nc_pad, out_offset);
    }

    [[nodiscard]] constexpr bool gemm_is_power_of_two(std::size_t value) noexcept {
        return value != 0 && (value & (value - 1)) == 0;
    }

    [[nodiscard]] inline bool gemm_is_ptr_aligned(
        const void* ptr,
        std::size_t align_bytes
    ) noexcept {
        if (ptr == nullptr || !gemm_is_power_of_two(align_bytes)) {
            return false;
        }
        return (reinterpret_cast<std::uintptr_t>(ptr) & (align_bytes - 1)) == 0;
    }

    // Pure integer micro-panel alignment predicate: base address and per-k row stride
    // are both multiples of power-of-two align_bytes.
    [[nodiscard]] constexpr bool gemm_micro_panel_is_aligned(
        std::size_t base_addr,
        std::size_t panel_row_bytes,
        std::size_t align_bytes
    ) noexcept {
        if (!gemm_is_power_of_two(align_bytes)) {
            return false;
        }
        const std::size_t mask = align_bytes - 1;
        return (base_addr & mask) == 0 && (panel_row_bytes & mask) == 0;
    }

    // Checked placement of packed A and B panels within an available scratch buffer of
    // avail_elems elements. Aligns both A and B starts to align_bytes whenever slack allows;
    // falls back to packed back-to-back placement (0, pack_a_elems) when scratch is exact.
    [[nodiscard]] constexpr GemmCheckStatus gemm_align_panel_offsets_checked(
        std::size_t base_addr,
        std::size_t elem_size,
        std::size_t pack_a_elems,
        std::size_t pack_b_elems,
        std::size_t avail_elems,
        std::size_t align_bytes,
        std::size_t& out_a_off,
        std::size_t& out_b_off
    ) noexcept {
        out_a_off = 0;
        out_b_off = 0;
        if (elem_size == 0) {
            return GemmCheckStatus::invalid_dimension;
        }
        std::size_t total_min = 0;
        if (!gemm_checked_add(pack_a_elems, pack_b_elems, total_min)) {
            return GemmCheckStatus::overflow;
        }
        if (avail_elems < total_min) {
            return GemmCheckStatus::buffer_too_small;
        }
        if (gemm_is_power_of_two(align_bytes) &&
            align_bytes > elem_size &&
            (align_bytes % elem_size) == 0 &&
            (base_addr % elem_size) == 0) {
            const std::size_t mask = align_bytes - 1;
            const std::size_t rem_bytes = base_addr & mask;
            const std::size_t head_bytes = (rem_bytes == 0) ? 0 : (align_bytes - rem_bytes);
            const std::size_t head_pad = head_bytes / elem_size;
            const std::size_t align_elems = align_bytes / elem_size;
            std::size_t pack_a_aligned = 0;
            std::size_t b_off = 0;
            std::size_t aligned_total = 0;
            if (gemm_round_up_mult_checked(pack_a_elems, align_elems, pack_a_aligned) &&
                gemm_checked_add(head_pad, pack_a_aligned, b_off) &&
                gemm_checked_add(b_off, pack_b_elems, aligned_total) &&
                aligned_total <= avail_elems) {
                out_a_off = head_pad;
                out_b_off = b_off;
                return GemmCheckStatus::ok;
            }
        }
        out_a_off = 0;
        out_b_off = pack_a_elems;
        return GemmCheckStatus::ok;
    }

    // Checked valid tile extents for an MR x NR micro-tile anchored at (start_i, start_j)
    // within an (m x n) output matrix C. Guarantees 1 <= valid_m <= mr, 1 <= valid_n <= nr,
    // start_i + valid_m <= m, and start_j + valid_n <= n.
    [[nodiscard]] constexpr GemmCheckStatus gemm_tail_tile_valid_bounds_checked(
        std::size_t start_i,
        std::size_t start_j,
        std::size_t mr,
        std::size_t nr,
        std::size_t m,
        std::size_t n,
        std::size_t& out_valid_m,
        std::size_t& out_valid_n
    ) noexcept {
        out_valid_m = 0;
        out_valid_n = 0;
        if (mr == 0 || nr == 0 || start_i >= m || start_j >= n) {
            return GemmCheckStatus::invalid_dimension;
        }
        out_valid_m = std::min(mr, m - start_i);
        out_valid_n = std::min(nr, n - start_j);
        return GemmCheckStatus::ok;
    }

    // Overflow-checked threshold predicate for the pack-free small-GEMM fast path.
    [[nodiscard]] constexpr bool gemm_should_use_small_fast_path(
        std::size_t m,
        std::size_t n,
        std::size_t k,
        std::size_t max_dim = kGemmSmallMaxDim,
        std::size_t max_ops = kGemmSmallMaxOps
    ) noexcept {
        if (m == 0 || n == 0 || k == 0) {
            return false;
        }
        if (m > max_dim || n > max_dim || k > max_dim) {
            return false;
        }
        std::size_t mn = 0;
        std::size_t mnk = 0;
        if (!gemm_checked_mul(m, n, mn) || !gemm_checked_mul(mn, k, mnk)) {
            return false;
        }
        return mnk <= max_ops;
    }

    struct GemmPlanarPanelLayout {
        std::size_t panel_elems = 0;      // complex elements in this panel
        std::size_t total_real_elems = 0; // 2 * panel_elems (exact byte match)
    };

    // Checked split real/imag (planar) sizing for a packed panel buffer of
    // panel_elems complex elements (== 2 * panel_elems real scalars).
    // Guarantees zero extra byte overhead compared to interleaved storage.
    [[nodiscard]] constexpr GemmCheckStatus compute_gemm_planar_panel_layout_checked(
        std::size_t panel_elems,
        GemmPlanarPanelLayout& out
    ) noexcept {
        out = GemmPlanarPanelLayout{};
        std::size_t total_real = 0;
        if (!gemm_checked_mul(panel_elems, 2, total_real)) {
            return GemmCheckStatus::overflow;
        }
        out.panel_elems = panel_elems;
        out.total_real_elems = total_real;
        return GemmCheckStatus::ok;
    }

    // Per-micro-panel split real/imag offset within a planar packed buffer:
    // panel p starts at 2 * panel_start * kc (in Real scalars), with the real
    // plane covering [0, tile * kc) and the imag plane covering [tile * kc, 2 * tile * kc).
    [[nodiscard]] constexpr std::size_t gemm_planar_panel_re_offset(
        std::size_t panel_start,
        std::size_t kc,
        std::size_t k_idx,
        std::size_t lane_idx,
        std::size_t tile
    ) noexcept {
        return 2 * panel_start * kc + k_idx * tile + lane_idx;
    }

    [[nodiscard]] constexpr std::size_t gemm_planar_panel_im_offset(
        std::size_t panel_start,
        std::size_t kc,
        std::size_t k_idx,
        std::size_t lane_idx,
        std::size_t tile
    ) noexcept {
        return 2 * panel_start * kc + tile * kc + k_idx * tile + lane_idx;
    }

    // Checked per-micro-panel split real/imag offsets inside a planar panel buffer.
    // Guarantees both offsets stay strictly within [0, 2 * padded_extent * kc) and
    // within disjoint real/imag halves of the active micro-panel.
    [[nodiscard]] constexpr GemmCheckStatus gemm_planar_panel_split_offsets_checked(
        std::size_t panel_start,
        std::size_t kc,
        std::size_t k_idx,
        std::size_t lane_idx,
        std::size_t tile,
        std::size_t padded_extent,
        std::size_t& out_re_off,
        std::size_t& out_im_off
    ) noexcept {
        out_re_off = 0;
        out_im_off = 0;
        if (tile == 0 || k_idx >= kc || lane_idx >= tile ||
            panel_start >= padded_extent ||
            (padded_extent % tile) != 0 || (panel_start % tile) != 0) {
            return GemmCheckStatus::invalid_dimension;
        }
        std::size_t total_complex = 0;
        std::size_t total_real = 0;
        std::size_t panel_base_half = 0;
        std::size_t panel_base = 0;
        std::size_t plane_stride = 0;
        std::size_t k_off = 0;
        std::size_t inner = 0;
        std::size_t re_off = 0;
        std::size_t im_off = 0;
        if (!gemm_checked_mul(padded_extent, kc, total_complex) ||
            !gemm_checked_mul(total_complex, 2, total_real) ||
            !gemm_checked_mul(panel_start, kc, panel_base_half) ||
            !gemm_checked_mul(panel_base_half, 2, panel_base) ||
            !gemm_checked_mul(tile, kc, plane_stride) ||
            !gemm_checked_mul(k_idx, tile, k_off) ||
            !gemm_checked_add(k_off, lane_idx, inner) ||
            !gemm_checked_add(panel_base, inner, re_off) ||
            !gemm_checked_add(re_off, plane_stride, im_off)) {
            return GemmCheckStatus::overflow;
        }
        if (inner >= plane_stride || im_off >= total_real) {
            return GemmCheckStatus::buffer_too_small;
        }
        out_re_off = re_off;
        out_im_off = im_off;
        return GemmCheckStatus::ok;
    }

    // -----------------------------------------------------------------------
    // Issue #78: Parallel GEMM per-thread scratch & disjoint tile partitioning
    // -----------------------------------------------------------------------

    [[nodiscard]] constexpr std::size_t gemm_ceil_div(
        std::size_t num,
        std::size_t den
    ) noexcept {
        if (den == 0 || num == 0) {
            return 0;
        }
        return (num - 1) / den + 1;
    }

    struct GemmThreadScratchLayout {
        GemmPanelLayout panel{};
        std::size_t max_threads = 1;
        std::size_t per_thread_elems = 0;
        std::size_t total_elems = 0;
    };

    // Overflow-checked per-thread scratch sizing for parallel GEMM.
    // max_threads == 0 normalizes to 1 in this pure leaf kernel (OpenMP wrappers
    // resolve max_threads == 0 via omp_get_max_threads() before calling).
    [[nodiscard]] constexpr GemmCheckStatus compute_gemm_thread_scratch_layout_checked(
        std::size_t m,
        std::size_t n,
        std::size_t k,
        std::size_t mr_in,
        std::size_t nr_in,
        std::size_t mc_in,
        std::size_t kc_in,
        std::size_t nc_in,
        std::size_t max_threads,
        GemmThreadScratchLayout& out
    ) noexcept {
        out = GemmThreadScratchLayout{};
        const std::size_t threads = (max_threads == 0) ? 1 : max_threads;
        GemmPanelLayout panel{};
        const GemmCheckStatus st = compute_gemm_panel_layout_checked(
            m, n, k, mr_in, nr_in, mc_in, kc_in, nc_in, panel
        );
        if (st != GemmCheckStatus::ok) {
            return st;
        }
        out.panel = panel;
        out.max_threads = threads;
        if (panel.total_elems == 0) {
            return GemmCheckStatus::ok;
        }
        std::size_t total = 0;
        if (!gemm_checked_mul(threads, panel.total_elems, total)) {
            out = GemmThreadScratchLayout{};
            return GemmCheckStatus::overflow;
        }
        out.per_thread_elems = panel.total_elems;
        out.total_elems = total;
        return GemmCheckStatus::ok;
    }

    // Checked base offset for thread tid's private scratch slot [offset, offset + per_thread_elems).
    // Guarantees tid < max_threads and zero overflow / out-of-bounds access.
    [[nodiscard]] constexpr GemmCheckStatus gemm_thread_scratch_offset_checked(
        std::size_t tid,
        std::size_t max_threads,
        std::size_t per_thread_elems,
        std::size_t total_elems,
        std::size_t& out_offset
    ) noexcept {
        out_offset = 0;
        if (max_threads == 0 || tid >= max_threads) {
            return GemmCheckStatus::invalid_dimension;
        }
        std::size_t offset = 0;
        std::size_t end = 0;
        if (!gemm_checked_mul(tid, per_thread_elems, offset) ||
            !gemm_checked_add(offset, per_thread_elems, end)) {
            return GemmCheckStatus::overflow;
        }
        if (end > total_elems) {
            return GemmCheckStatus::buffer_too_small;
        }
        out_offset = offset;
        return GemmCheckStatus::ok;
    }

    struct GemmParallelTileGrid {
        std::size_t m = 0;
        std::size_t n = 0;
        std::size_t tile_m = 0;
        std::size_t tile_n = 0;
        std::size_t num_ic = 0;
        std::size_t num_jc = 0;
        std::size_t num_tiles = 0;
    };

    struct GemmPanelTile {
        std::size_t jc_idx = 0;
        std::size_t ic_idx = 0;
        std::size_t ic = 0;
        std::size_t jc = 0;
        std::size_t mb = 0;
        std::size_t nb = 0;
    };

    // Computes a deterministic 2D grid of disjoint (jc, ic) output panel tiles.
    // Every tile satisfies mb <= mc and nb <= nc so packing fits within a single
    // thread's panel scratch slot without reallocation or cross-thread sharing.
    // When max_threads > 1 and the default macro-panel grid has fewer tiles than
    // threads, tiles are refined along ic first (cache-line friendly for row-major C)
    // and then along jc (for skewed wide-N matrices) on MR / NR boundaries.
    [[nodiscard]] constexpr GemmCheckStatus compute_gemm_parallel_tile_grid_checked(
        std::size_t m,
        std::size_t n,
        std::size_t k,
        std::size_t mr_in,
        std::size_t nr_in,
        std::size_t mc_in,
        std::size_t kc_in,
        std::size_t nc_in,
        std::size_t max_threads,
        GemmParallelTileGrid& out
    ) noexcept {
        out = GemmParallelTileGrid{};
        GemmPanelLayout layout{};
        const GemmCheckStatus st = compute_gemm_panel_layout_checked(
            m, n, k, mr_in, nr_in, mc_in, kc_in, nc_in, layout
        );
        if (st != GemmCheckStatus::ok) {
            return st;
        }
        if (m == 0 || n == 0 || k == 0) {
            return GemmCheckStatus::ok;
        }

        const std::size_t want_threads = (max_threads <= 1) ? 1 : max_threads;
        std::size_t tile_m = layout.mc;
        std::size_t tile_n = layout.nc;
        std::size_t num_ic = gemm_ceil_div(m, tile_m);
        std::size_t num_jc = gemm_ceil_div(n, tile_n);

        if (want_threads > 1 && num_ic < gemm_ceil_div(want_threads, num_jc)) {
            const std::size_t need_ic = gemm_ceil_div(want_threads, num_jc);
            const std::size_t max_ic_strips = gemm_ceil_div(m, layout.mr);
            const std::size_t target_ic = std::min(need_ic, max_ic_strips);
            if (target_ic > num_ic) {
                const std::size_t raw_strips = gemm_ceil_div(max_ic_strips, target_ic);
                std::size_t cand_m = 0;
                if (gemm_checked_mul(raw_strips, layout.mr, cand_m)) {
                    tile_m = std::min(layout.mc, std::max(layout.mr, cand_m));
                    num_ic = gemm_ceil_div(m, tile_m);
                }
            }
        }

        if (want_threads > 1 && num_jc < gemm_ceil_div(want_threads, num_ic)) {
            const std::size_t need_jc = gemm_ceil_div(want_threads, num_ic);
            const std::size_t max_jc_strips = gemm_ceil_div(n, layout.nr);
            const std::size_t target_jc = std::min(need_jc, max_jc_strips);
            if (target_jc > num_jc) {
                const std::size_t raw_strips = gemm_ceil_div(max_jc_strips, target_jc);
                std::size_t cand_n = 0;
                if (gemm_checked_mul(raw_strips, layout.nr, cand_n)) {
                    tile_n = std::min(layout.nc, std::max(layout.nr, cand_n));
                    num_jc = gemm_ceil_div(n, tile_n);
                }
            }
        }

        std::size_t num_tiles = 0;
        if (!gemm_checked_mul(num_ic, num_jc, num_tiles)) {
            return GemmCheckStatus::overflow;
        }

        out.m = m;
        out.n = n;
        out.tile_m = tile_m;
        out.tile_n = tile_n;
        out.num_ic = num_ic;
        out.num_jc = num_jc;
        out.num_tiles = num_tiles;
        return GemmCheckStatus::ok;
    }

    // Maps linear tile index in [0, grid.num_tiles) in jc-major order
    // (tile_idx = jc_idx * num_ic + ic_idx) to output rectangle [ic, ic+mb) x [jc, jc+nb).
    [[nodiscard]] constexpr GemmCheckStatus gemm_panel_tile_from_index_checked(
        const GemmParallelTileGrid& grid,
        std::size_t tile_idx,
        GemmPanelTile& out
    ) noexcept {
        out = GemmPanelTile{};
        if (grid.tile_m == 0 || grid.tile_n == 0 ||
            grid.num_ic == 0 || grid.num_jc == 0 ||
            tile_idx >= grid.num_tiles) {
            return GemmCheckStatus::invalid_dimension;
        }
        const std::size_t jc_idx = tile_idx / grid.num_ic;
        const std::size_t ic_idx = tile_idx % grid.num_ic;
        std::size_t ic = 0;
        std::size_t jc = 0;
        if (!gemm_checked_mul(ic_idx, grid.tile_m, ic) ||
            !gemm_checked_mul(jc_idx, grid.tile_n, jc) ||
            ic >= grid.m || jc >= grid.n) {
            return GemmCheckStatus::overflow;
        }
        out.jc_idx = jc_idx;
        out.ic_idx = ic_idx;
        out.ic = ic;
        out.jc = jc;
        out.mb = std::min(grid.tile_m, grid.m - ic);
        out.nb = std::min(grid.tile_n, grid.n - jc);
        return GemmCheckStatus::ok;
    }

    // Pure disjointness predicate for two output matrix tiles (overflow-free).
    [[nodiscard]] constexpr bool gemm_panel_tiles_disjoint(
        const GemmPanelTile& a,
        const GemmPanelTile& b
    ) noexcept {
        const bool m_disjoint =
            (a.ic <= b.ic && a.mb <= b.ic - a.ic) ||
            (b.ic <= a.ic && b.mb <= a.ic - b.ic);
        const bool n_disjoint =
            (a.jc <= b.jc && a.nb <= b.jc - a.jc) ||
            (b.jc <= a.jc && b.nb <= a.jc - b.jc);
        return m_disjoint || n_disjoint;
    }

    // Deterministic contiguous partition of [0, num_tiles) across num_threads workers.
    // Guarantees pairwise disjoint ranges whose union equals [0, num_tiles).
    [[nodiscard]] constexpr GemmCheckStatus gemm_thread_tile_range_checked(
        std::size_t num_tiles,
        std::size_t num_threads,
        std::size_t tid,
        std::size_t& out_begin,
        std::size_t& out_end
    ) noexcept {
        out_begin = 0;
        out_end = 0;
        if (num_threads == 0 || tid >= num_threads) {
            return GemmCheckStatus::invalid_dimension;
        }
        const std::size_t base = num_tiles / num_threads;
        const std::size_t rem = num_tiles % num_threads;
        const std::size_t extra_before = std::min(tid, rem);
        const std::size_t count = base + ((tid < rem) ? 1 : 0);
        std::size_t begin = 0;
        std::size_t end = 0;
        if (!gemm_checked_mul(tid, base, begin) ||
            !gemm_checked_add(begin, extra_before, begin) ||
            !gemm_checked_add(begin, count, end)) {
            return GemmCheckStatus::overflow;
        }
        out_begin = begin;
        out_end = end;
        return GemmCheckStatus::ok;
    }

    // Overflow-checked threshold predicate for OpenMP parallel GEMM execution.
    [[nodiscard]] constexpr bool gemm_should_use_parallel(
        std::size_t m,
        std::size_t n,
        std::size_t k,
        std::size_t num_threads,
        std::size_t num_tiles,
        std::size_t min_ops = kGemmParallelMinOps
    ) noexcept {
        if (m == 0 || n == 0 || k == 0 || num_threads <= 1 || num_tiles <= 1) {
            return false;
        }
        if (gemm_should_use_small_fast_path(m, n, k)) {
            return false;
        }
        std::size_t mn = 0;
        std::size_t mnk = 0;
        if (!gemm_checked_mul(m, n, mn) || !gemm_checked_mul(mn, k, mnk)) {
            return true;
        }
        return mnk >= min_ops;
    }

} // namespace keisan::detail
