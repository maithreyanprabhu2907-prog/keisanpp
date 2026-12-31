#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/tensor/contract_nd_checks.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
std::ptrdiff_t nd_ptrdiff_t(void);
bool nd_bool(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

template<std::size_t InnerExt>
static void check_coalesce_const_inner(
    std::size_t ext_outer,
    std::ptrdiff_t stride_outer,
    std::ptrdiff_t stride_inner
) noexcept {
    const keisan::detail::ContractNdCoalescePair p =
        keisan::detail::cnd_try_coalesce_pair(ext_outer, stride_outer, InnerExt, stride_inner);
    if (p.can_merge) {
        if (ext_outer == 0) {
            sassert(p.merged_extent == 0);
            sassert(p.merged_stride == 0);
        } else if (ext_outer == 1) {
            sassert(p.merged_extent == InnerExt);
            sassert(p.merged_stride == stride_inner);
        } else {
            sassert(p.merged_extent == ext_outer * InnerExt);
            sassert(p.merged_stride == stride_inner);
            sassert(stride_outer == static_cast<std::ptrdiff_t>(InnerExt) * stride_inner);
            // Overflow-safe offset identity check at (i=1, j=InnerExt-1).
            std::ptrdiff_t lhs = 0;
            std::ptrdiff_t rhs = 0;
            if (keisan::detail::cnd_checked_linear_offset_2d(
                    1, InnerExt - 1, stride_outer, stride_inner, lhs
                ) &&
                keisan::detail::cnd_checked_mul_ptrdiff(
                    static_cast<std::ptrdiff_t>(2 * InnerExt - 1), p.merged_stride, rhs
                )) {
                sassert(lhs == rhs);
            }
        }
    }
}

template<std::ptrdiff_t InnerStride>
static void check_coalesce_const_stride(
    std::ptrdiff_t stride_outer,
    std::size_t ext_inner
) noexcept {
    constexpr std::size_t kOuter = 4;
    const keisan::detail::ContractNdCoalescePair p =
        keisan::detail::cnd_try_coalesce_pair(kOuter, stride_outer, ext_inner, InnerStride);
    if (p.can_merge && ext_inner > 1) {
        sassert(p.merged_stride == InnerStride);
        sassert(stride_outer == static_cast<std::ptrdiff_t>(ext_inner) * InnerStride);
        sassert(p.merged_extent == kOuter * ext_inner);
        sassert(p.merged_extent >= ext_inner);
    }
}

template<std::size_t M, std::size_t N, std::size_t K>
static void check_scratch_const_dims(std::size_t gemm_elems) noexcept {
    keisan::detail::ContractNdScratchLayout sl{};
    if (keisan::detail::cnd_compute_scratch_layout_checked(M, N, K, gemm_elems, sl) ==
        keisan::detail::ContractNdCheckStatus::ok) {
        sassert(sl.mk == M * K);
        sassert(sl.kn == K * N);
        sassert(sl.mn == M * N);
        sassert(sl.gemm_elems == gemm_elems);
        sassert(sl.total_elems >= sl.mk);
        sassert(sl.total_elems >= sl.kn);
        sassert(sl.total_elems >= sl.mn);
        sassert(sl.total_elems >= sl.gemm_elems);
        sassert(sl.total_elems == (M * K) + (K * N) + (M * N) + gemm_elems);
    }
}

template<std::ptrdiff_t StrideO, std::ptrdiff_t StrideI>
static void check_offset_2d_const_strides(std::size_t oi, std::size_t ii) noexcept {
    std::ptrdiff_t off = 0;
    if (keisan::detail::cnd_checked_linear_offset_2d(oi, ii, StrideO, StrideI, off)) {
        constexpr std::size_t kMaxOff =
            static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        sassert(oi <= kMaxOff && ii <= kMaxOff);
        sassert(off == static_cast<std::ptrdiff_t>(oi) * StrideO +
                       static_cast<std::ptrdiff_t>(ii) * StrideI);
    }
}

int main() {
    const std::size_t sel =
#if defined(KEISAN_CND_CHECKS_CASE)
        KEISAN_CND_CHECKS_CASE;
#else
        0;
#endif

    if (sel == 0) {
        // 1. Axis-coalescing leaf kernel invariants (linearized: no phi into * or %).
        const std::size_t ext_outer = nd_size_t();
        const std::size_t ext_inner = nd_size_t();
        const std::ptrdiff_t stride_outer = nd_ptrdiff_t();
        const std::ptrdiff_t stride_inner = nd_ptrdiff_t();

        // Degenerate zero/unit axes.
        const auto p_z0 = keisan::detail::cnd_try_coalesce_pair(0, stride_outer, ext_inner, stride_inner);
        sassert(p_z0.can_merge && p_z0.merged_extent == 0 && p_z0.merged_stride == 0);
        const auto p_z1 = keisan::detail::cnd_try_coalesce_pair(ext_outer, stride_outer, 0, stride_inner);
        sassert(p_z1.can_merge && p_z1.merged_extent == 0 && p_z1.merged_stride == 0);
        const auto p_u0 = keisan::detail::cnd_try_coalesce_pair(1, stride_outer, ext_inner, stride_inner);
        sassert(p_u0.can_merge && p_u0.merged_extent == ext_inner &&
                p_u0.merged_stride == (ext_inner == 0 ? 0 : stride_inner));
        const auto p_u1 = keisan::detail::cnd_try_coalesce_pair(ext_outer, stride_outer, 1, stride_inner);
        sassert(p_u1.can_merge && p_u1.merged_extent == ext_outer &&
                p_u1.merged_stride ==
                    (ext_outer == 0 ? 0 : (ext_outer == 1 ? stride_inner : stride_outer)));

        // Constant inner extents (keeps multiplications pure shifts in BV2).
        check_coalesce_const_inner<2>(ext_outer, stride_outer, stride_inner);
        check_coalesce_const_inner<4>(ext_outer, stride_outer, stride_inner);
        check_coalesce_const_inner<8>(ext_outer, stride_outer, stride_inner);

        // Constant inner strides including negative and broadcast (0), with constant outer=4
        // so checked_mul denominator is constant in BV2.
        check_coalesce_const_stride<-1>(stride_outer, ext_inner);
        check_coalesce_const_stride<0>(stride_outer, ext_inner);
        check_coalesce_const_stride<1>(stride_outer, ext_inner);
        check_coalesce_const_stride<2>(stride_outer, ext_inner);

        // Dual-operand coalescing with constant inner extent 4.
        const std::ptrdiff_t sb_outer = nd_ptrdiff_t();
        const std::ptrdiff_t sb_inner = nd_ptrdiff_t();
        const auto pd = keisan::detail::cnd_try_coalesce_pair_dual(
            ext_outer, stride_outer, sb_outer, 4, stride_inner, sb_inner
        );
        if (pd.can_merge && ext_outer > 1) {
            sassert(pd.merged_extent == ext_outer * 4);
            sassert(pd.merged_stride_a == stride_inner);
            sassert(pd.merged_stride_b == sb_inner);
            sassert(stride_outer == 4 * stride_inner);
            sassert(sb_outer == 4 * sb_inner);
        }
    } else if (sel == 1) {
        // 2. Zero-copy GEMM eligibility classification and ConjTrans mapping.
        const std::size_t rows = nd_size_t();
        const std::size_t cols = nd_size_t();
        const std::size_t r_cnt = nd_size_t();
        const std::size_t c_cnt = nd_size_t();
        const std::ptrdiff_t r_stride = nd_ptrdiff_t();
        const std::ptrdiff_t c_stride = nd_ptrdiff_t();
        const bool allow_trans = nd_bool();

        const keisan::detail::ContractNdMatrixLayout lay =
            keisan::detail::cnd_classify_matrix_operand(
                rows, cols, r_cnt, r_stride, c_cnt, c_stride, allow_trans
            );
        if (lay.valid) {
            sassert(rows > 0 && cols > 0);
            sassert(r_cnt <= 1 && c_cnt <= 1);
            if (!lay.is_trans) {
                sassert(cols <= 1 || (c_cnt == 1 && c_stride == 1));
                sassert(rows <= 1 || (r_cnt == 1 && r_stride > 0 &&
                                      static_cast<std::size_t>(r_stride) >= cols));
                sassert(lay.ld >= cols);
            } else {
                sassert(allow_trans);
                sassert(rows <= 1 || (r_cnt == 1 && r_stride == 1));
                sassert(cols <= 1 || (c_cnt == 1 && c_stride > 0 &&
                                      static_cast<std::size_t>(c_stride) >= rows));
                sassert(lay.ld >= rows);
            }
        }

        // ConjTrans mapping never allows ConjNoTrans on zero-copy path.
        const bool is_trans = nd_bool();
        const bool do_conj = nd_bool();
        bool out_tr = false;
        bool out_cj = false;
        const bool ok = keisan::detail::cnd_resolve_op_trans(is_trans, do_conj, out_tr, out_cj);
        if (do_conj && !is_trans) {
            sassert(!ok);
        } else {
            sassert(ok);
            sassert(out_tr == is_trans);
            sassert(out_cj == (is_trans && do_conj));
        }
    } else if (sel == 2) {
        // 3. Scratch layout overflow and checked signed offset arithmetic (linearized).
        const std::size_t gemm_elems = nd_size_t();
        check_scratch_const_dims<1, 1, 1>(gemm_elems);
        check_scratch_const_dims<4, 8, 16>(gemm_elems);
        check_scratch_const_dims<0, 8, 16>(gemm_elems);

        // Unconstrained N with constant M=4, K=8 (all checked_mul first args are constants).
        const std::size_t sym_n = nd_size_t();
        keisan::detail::ContractNdScratchLayout sln{};
        if (keisan::detail::cnd_compute_scratch_layout_checked(4, sym_n, 8, gemm_elems, sln) ==
            keisan::detail::ContractNdCheckStatus::ok) {
            sassert(sln.mk == 32);
            sassert(sln.kn == 8 * sym_n);
            sassert(sln.mn == 4 * sym_n);
            sassert(sln.total_elems >= sln.kn);
            sassert(sln.total_elems >= sln.mn);
            sassert(sln.total_elems >= gemm_elems);
            sassert(sln.total_elems == 32 + sln.kn + sln.mn + gemm_elems);
        }

        // Signed 64-bit overflow-checked addition with unconstrained operands.
        const std::ptrdiff_t sa = nd_ptrdiff_t();
        const std::ptrdiff_t sb = nd_ptrdiff_t();
        std::ptrdiff_t sum = 0;
        if (keisan::detail::cnd_checked_add_ptrdiff(sa, sb, sum)) {
            if (sb > 0) {
                sassert(sum > sa);
            } else if (sb < 0) {
                sassert(sum < sa);
            } else {
                sassert(sum == sa);
            }
        }

        // Checked 2D signed linear offsets with constant strides (includes negative & zero).
        const std::size_t oi = nd_size_t();
        const std::size_t ii = nd_size_t();
        check_offset_2d_const_strides<4, 1>(oi, ii);
        check_offset_2d_const_strides<-4, -1>(oi, ii);
        check_offset_2d_const_strides<0, 2>(oi, ii);
        check_offset_2d_const_strides<8, 0>(oi, ii);

        // Checked signed multiplication with constant factors including -1, 0, 1, 8.
        std::ptrdiff_t prod = 0;
        if (keisan::detail::cnd_checked_mul_ptrdiff(sa, -1, prod)) {
            sassert(sa != std::numeric_limits<std::ptrdiff_t>::min());
            sassert(prod == -sa);
        }
        if (keisan::detail::cnd_checked_mul_ptrdiff(sa, 8, prod)) {
            sassert(prod == sa * 8);
        }
        if (keisan::detail::cnd_checked_mul_ptrdiff(sa, -8, prod)) {
            sassert(prod == sa * -8);
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
