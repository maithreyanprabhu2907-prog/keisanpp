#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/gemm/checks.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
bool nd_bool(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t sel =
#if defined(KEISAN_GEMM_CHECKS_CASE)
        KEISAN_GEMM_CHECKS_CASE;
#else
        0;
#endif

    if (sel == 0) {
        // 1. Checked round-up multiple invariants (<= 1, pow2 4/8, non-pow2 6)
        //    and matrix argument validation invariants.
        const std::size_t val = nd_size_t();
        const std::size_t mult = nd_bool()
            ? (nd_bool() ? 0 : 1)
            : (nd_bool() ? (nd_bool() ? 4 : 8) : 6);
        std::size_t rounded = 0;
        if (keisan::detail::gemm_round_up_mult_checked(val, mult, rounded)) {
            sassert(rounded >= val);
            if (mult <= 1) {
                sassert(rounded == val);
            } else {
                sassert((rounded % mult) == 0);
                sassert((rounded - val) < mult);
            }
        }

        const std::size_t m = nd_size_t();
        const std::size_t n = nd_size_t();
        const std::size_t k = nd_size_t();
        const bool op_a_t = nd_bool();
        const bool op_b_t = nd_bool();
        const std::size_t lda = nd_size_t();
        const std::size_t ldb = nd_size_t();
        const std::size_t ldc = nd_size_t();
        const void* pA = nd_bool() ? reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x1000)) : nullptr;
        const void* pB = nd_bool() ? reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x2000)) : nullptr;
        const void* pC = nd_bool() ? reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x3000)) : nullptr;
        if (keisan::detail::check_gemm_matrix_args(
                op_a_t, op_b_t, m, n, k, pA, lda, pB, ldb, pC, ldc
            ) == keisan::detail::GemmCheckStatus::ok) {
            if (m > 0 && n > 0) {
                sassert(pC != nullptr);
                sassert(ldc >= n);
                if (k > 0) {
                    sassert(pA != nullptr);
                    sassert(pB != nullptr);
                    sassert(lda >= (op_a_t ? m : k));
                    sassert(ldb >= (op_b_t ? k : n));
                }
            }
        }
    } else if (sel == 1) {
        // 2. GEMM panel layout and scratch-size overflow invariants.
        const std::size_t m = nd_size_t();
        const std::size_t n = nd_size_t();
        const std::size_t k = nd_size_t();
        const std::size_t mr_in = nd_bool() ? 4 : 0;
        const std::size_t nr_in = nd_bool() ? 8 : 0;
        const std::size_t mc_in = 96;
        const std::size_t kc_in = 256;
        const std::size_t nc_in = 1024;
        keisan::detail::GemmPanelLayout layout{};
        if (keisan::detail::compute_gemm_panel_layout_checked(
                m, n, k, mr_in, nr_in, mc_in, kc_in, nc_in, layout
            ) == keisan::detail::GemmCheckStatus::ok) {
            if (m == 0 || n == 0 || k == 0) {
                sassert(layout.total_elems == 0);
            } else {
                sassert(layout.mr >= 1);
                sassert(layout.nr >= 1);
                sassert(layout.mc >= 1 && layout.mc <= m);
                sassert(layout.kc >= 1 && layout.kc <= k);
                sassert(layout.nc >= 1 && layout.nc <= n);
                sassert(layout.mc_pad >= layout.mc);
                sassert(layout.nc_pad >= layout.nc);
                sassert((layout.mc_pad - layout.mc) < layout.mr);
                sassert((layout.nc_pad - layout.nc) < layout.nr);
                sassert((layout.mc_pad & (layout.mr - 1)) == 0);
                sassert((layout.nc_pad & (layout.nr - 1)) == 0);
                sassert(layout.total_elems == layout.pack_a_elems + layout.pack_b_elems);
                sassert(layout.total_elems >= layout.pack_a_elems);
                sassert(layout.total_elems >= layout.pack_b_elems);
                const std::size_t avail = nd_size_t();
                if (keisan::detail::check_gemm_scratch_capacity(avail, layout.total_elems) ==
                    keisan::detail::GemmCheckStatus::ok) {
                    sassert(avail >= layout.total_elems);
                }
            }
        }
    } else if (sel == 2) {
        // 3. Packed panel offset bounds (A & B).
        const std::size_t mr = nd_bool() ? 4 : 8;
        const std::size_t nr = nd_bool() ? 8 : 16;
        const std::size_t kc = nd_size_t();
        const std::size_t mc_pad = nd_size_t();
        const std::size_t nc_pad = nd_size_t();
        const std::size_t panel_i = nd_size_t();
        const std::size_t panel_j = nd_size_t();
        const std::size_t k_idx = nd_size_t();
        const std::size_t r_idx = nd_size_t();
        const std::size_t c_idx = nd_size_t();
        std::size_t off_a = 0;
        if (keisan::detail::packed_panel_offset_a_checked(
                panel_i, kc, k_idx, r_idx, mr, mc_pad, off_a
            ) == keisan::detail::GemmCheckStatus::ok) {
            sassert(k_idx < kc);
            sassert(r_idx < mr);
            sassert(panel_i < mc_pad);
            sassert((mc_pad & (mr - 1)) == 0);
            sassert((panel_i & (mr - 1)) == 0);
            sassert(panel_i <= mc_pad - mr);
            sassert(off_a == keisan::detail::packed_panel_offset_a(panel_i, kc, k_idx, r_idx, mr));
        }
        std::size_t off_b = 0;
        if (keisan::detail::packed_panel_offset_b_checked(
                panel_j, kc, k_idx, c_idx, nr, nc_pad, off_b
            ) == keisan::detail::GemmCheckStatus::ok) {
            sassert(k_idx < kc);
            sassert(c_idx < nr);
            sassert(panel_j < nc_pad);
            sassert((nc_pad & (nr - 1)) == 0);
            sassert((panel_j & (nr - 1)) == 0);
            sassert(panel_j <= nc_pad - nr);
            sassert(off_b == keisan::detail::packed_panel_offset_b(panel_j, kc, k_idx, c_idx, nr));
        }
    } else if (sel == 3) {
        // 4. Micro-panel alignment and checked aligned panel placement invariants.
        const std::size_t align_bytes = nd_bool() ? 64 : 32;
        const std::size_t elem_size = 8;
        const std::size_t base_addr = nd_size_t();
        const std::size_t panel_bytes = nd_size_t();
        if (keisan::detail::gemm_micro_panel_is_aligned(base_addr, panel_bytes, align_bytes)) {
            sassert(keisan::detail::gemm_is_power_of_two(align_bytes));
            sassert((base_addr & (align_bytes - 1)) == 0);
            sassert((panel_bytes & (align_bytes - 1)) == 0);
        }

        const std::size_t pack_a_elems = nd_size_t();
        const std::size_t pack_b_elems = nd_size_t();
        const std::size_t avail_elems = nd_size_t();
        std::size_t a_off = 0;
        std::size_t b_off = 0;
        if (keisan::detail::gemm_align_panel_offsets_checked(
                base_addr, elem_size, pack_a_elems, pack_b_elems, avail_elems, align_bytes,
                a_off, b_off
            ) == keisan::detail::GemmCheckStatus::ok) {
            sassert(a_off <= b_off);
            sassert(b_off - a_off >= pack_a_elems);
            sassert(b_off <= avail_elems);
            sassert(avail_elems - b_off >= pack_b_elems);
            if (a_off > 0) {
                sassert(((base_addr + a_off * elem_size) & (align_bytes - 1)) == 0);
                sassert(((base_addr + b_off * elem_size) & (align_bytes - 1)) == 0);
            }
        }
    } else if (sel == 4) {
        // 5. Tail-tile valid bounds, small-GEMM threshold/overflow, and non-pow2 MR=6 layout.
        const std::size_t m = nd_size_t();
        const std::size_t n = nd_size_t();
        const std::size_t k = nd_size_t();
        const std::size_t start_i = nd_size_t();
        const std::size_t start_j = nd_size_t();
        const std::size_t mr = nd_bool() ? 6 : 8;
        const std::size_t nr = nd_bool() ? 8 : 16;
        std::size_t valid_m = 0;
        std::size_t valid_n = 0;
        if (keisan::detail::gemm_tail_tile_valid_bounds_checked(
                start_i, start_j, mr, nr, m, n, valid_m, valid_n
            ) == keisan::detail::GemmCheckStatus::ok) {
            sassert(start_i < m && start_j < n);
            sassert(valid_m >= 1 && valid_m <= mr);
            sassert(valid_n >= 1 && valid_n <= nr);
            sassert(valid_m <= m - start_i);
            sassert(valid_n <= n - start_j);
        }

        const std::size_t max_dim = keisan::detail::kGemmSmallMaxDim;
        const std::size_t max_ops = keisan::detail::kGemmSmallMaxOps;
        if (keisan::detail::gemm_should_use_small_fast_path(m, n, k, max_dim, max_ops)) {
            sassert(m >= 1 && m <= max_dim);
            sassert(n >= 1 && n <= max_dim);
            sassert(k >= 1 && k <= max_dim);
            sassert(m * n <= max_ops);
            sassert((m * n) * k <= max_ops);
        }

        keisan::detail::GemmPanelLayout layout6{};
        if (keisan::detail::compute_gemm_panel_layout_checked(
                m, n, k, 6, 8, 108, 144, 904, layout6
            ) == keisan::detail::GemmCheckStatus::ok && m > 0 && n > 0 && k > 0) {
            sassert(layout6.mr == 6 && layout6.nr == 8);
            sassert((layout6.mc_pad % 6) == 0);
            sassert((layout6.nc_pad % 8) == 0);
            sassert(layout6.mc_pad >= layout6.mc && (layout6.mc_pad - layout6.mc) < 6);
            sassert(layout6.nc_pad >= layout6.nc && (layout6.nc_pad - layout6.nc) < 8);
            sassert(layout6.total_elems == layout6.pack_a_elems + layout6.pack_b_elems);
        }
    } else if (sel == 5) {
        // 6. Planar complex panel sizing, split-offset bounds, and overflow leaf checks.
        const std::size_t panel_elems = nd_size_t();
        keisan::detail::GemmPlanarPanelLayout planar{};
        if (keisan::detail::compute_gemm_planar_panel_layout_checked(
                panel_elems, planar
            ) == keisan::detail::GemmCheckStatus::ok) {
            sassert(planar.panel_elems == panel_elems);
            sassert(planar.total_real_elems >= panel_elems);
            sassert(planar.total_real_elems == panel_elems + panel_elems);
            sassert((planar.total_real_elems & 1u) == 0u);
        }

        // Branch A: unconstrained panel_start/padded_extent/k_idx/lane_idx with
        // representative kc values and power-of-two tile (avoids nonlinear 64-bit
        // BVMUL/BVUDIV blowup in BV2 while checking full 64-bit extent overflow).
        const std::size_t tile = nd_bool() ? 4 : 8;
        const std::size_t kc = nd_bool()
            ? (nd_bool() ? 1 : 7)
            : (nd_bool() ? 64 : 256);
        const std::size_t padded_extent = nd_size_t();
        const std::size_t panel_start = nd_size_t();
        const std::size_t k_idx = nd_size_t();
        const std::size_t lane_idx = nd_size_t();
        std::size_t re_off = 0;
        std::size_t im_off = 0;
        if (keisan::detail::gemm_planar_panel_split_offsets_checked(
                panel_start, kc, k_idx, lane_idx, tile, padded_extent, re_off, im_off
            ) == keisan::detail::GemmCheckStatus::ok) {
            sassert(k_idx < kc);
            sassert(lane_idx < tile);
            sassert(panel_start < padded_extent);
            sassert((padded_extent & (tile - 1)) == 0);
            sassert((panel_start & (tile - 1)) == 0);
            sassert(panel_start <= padded_extent - tile);
            sassert(re_off < im_off);
            sassert(im_off - re_off == tile * kc);
            sassert(re_off == keisan::detail::gemm_planar_panel_re_offset(
                panel_start, kc, k_idx, lane_idx, tile
            ));
            sassert(im_off == keisan::detail::gemm_planar_panel_im_offset(
                panel_start, kc, k_idx, lane_idx, tile
            ));
            const std::size_t total_real = 2 * padded_extent * kc;
            sassert(re_off < total_real);
            sassert(im_off < total_real);
        }

        // Branch B: unconstrained 64-bit kc (including overflow near SIZE_MAX)
        // with fixed panel geometry (keeps all multiplications linear in BV2).
        const std::size_t sym_kc = nd_size_t();
        const std::size_t sym_k_idx = nd_size_t();
        const std::size_t sym_lane_idx = nd_size_t();
        std::size_t sym_re_off = 0;
        std::size_t sym_im_off = 0;
        if (keisan::detail::gemm_planar_panel_split_offsets_checked(
                4, sym_kc, sym_k_idx, sym_lane_idx, 4, 16, sym_re_off, sym_im_off
            ) == keisan::detail::GemmCheckStatus::ok) {
            sassert(sym_k_idx < sym_kc);
            sassert(sym_lane_idx < 4);
            sassert(sym_re_off < sym_im_off);
            sassert(sym_im_off - sym_re_off == 4 * sym_kc);
            sassert(sym_re_off < 32 * sym_kc);
            sassert(sym_im_off < 32 * sym_kc);
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
