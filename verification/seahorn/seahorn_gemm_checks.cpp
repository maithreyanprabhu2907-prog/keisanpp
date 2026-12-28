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
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
