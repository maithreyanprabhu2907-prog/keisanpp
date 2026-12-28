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

} // namespace keisan::detail
