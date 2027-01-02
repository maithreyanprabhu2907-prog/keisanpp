#pragma once

// keisan/tensor/contract_nd_checks.hpp
// Pure, noexcept, zero-allocation leaf validation, axis-coalescing, zero-copy
// GEMM-lowering classification, and overflow-checked offset/scratch kernels for
// N-D tensor contractions (ADR 0001 / ADR 0004 seam).
// Intentionally independent of ksimd.hpp, OpenMP, and exception wrappers so
// Clang 14 SeaHorn and Alive2 can verify these functions directly.

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__GNUC__) || defined(__clang__)
#define KEISAN_CND_ALWAYS_INLINE __attribute__((always_inline)) inline
#elif defined(_MSC_VER)
#define KEISAN_CND_ALWAYS_INLINE __forceinline
#else
#define KEISAN_CND_ALWAYS_INLINE inline
#endif

namespace keisan::detail {

    inline constexpr std::size_t kContractNdMaxStackRank = 32;

    enum class ContractNdCheckStatus : std::uint8_t {
        ok = 0,
        invalid_dimension,
        overflow,
        buffer_too_small,
        not_matricizable
    };

    struct ContractNdAxisGroup {
        std::size_t extent = 1;
        std::ptrdiff_t stride = 0;
    };

    struct ContractNdDualAxisGroup {
        std::size_t extent = 1;
        std::ptrdiff_t stride_a = 0;
        std::ptrdiff_t stride_b = 0;
    };

    struct ContractNdCoalescePair {
        bool can_merge = false;
        std::size_t merged_extent = 0;
        std::ptrdiff_t merged_stride = 0;
    };

    struct ContractNdCoalesceDualPair {
        bool can_merge = false;
        std::size_t merged_extent = 0;
        std::ptrdiff_t merged_stride_a = 0;
        std::ptrdiff_t merged_stride_b = 0;
    };

    // Coalesced 2D matrix view descriptor for zero-copy GEMM lowering:
    //   is_trans == false (NoTrans):
    //     logical(r, c) is at data[r * ld + c]  (col stride == 1, ld >= cols)
    //   is_trans == true (Trans / ConjTrans):
    //     logical(r, c) is at data[c * ld + r]  (row stride == 1, ld >= rows)
    struct ContractNdMatrixLayout {
        bool valid = false;
        bool is_trans = false;
        std::size_t rows = 0;
        std::size_t cols = 0;
        std::size_t ld = 0;
    };

    struct ContractNdScratchLayout {
        std::size_t mk = 0;
        std::size_t kn = 0;
        std::size_t mn = 0;
        std::size_t gemm_elems = 0;
        std::size_t total_elems = 0;
    };

    [[nodiscard]] constexpr bool cnd_checked_mul(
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

    [[nodiscard]] constexpr bool cnd_checked_add(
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

    [[nodiscard]] constexpr bool cnd_checked_mul_ptrdiff(
        std::ptrdiff_t a,
        std::ptrdiff_t b,
        std::ptrdiff_t& out
    ) noexcept {
        constexpr std::ptrdiff_t kMax = std::numeric_limits<std::ptrdiff_t>::max();
        constexpr std::ptrdiff_t kMin = std::numeric_limits<std::ptrdiff_t>::min();
        if (a == 0 || b == 0) {
            out = 0;
            return true;
        }
        if (a == 1) {
            out = b;
            return true;
        }
        if (b == 1) {
            out = a;
            return true;
        }
        if (a == -1) {
            if (b == kMin) {
                return false;
            }
            out = -b;
            return true;
        }
        if (b == -1) {
            if (a == kMin) {
                return false;
            }
            out = -a;
            return true;
        }
        if (a > 0) {
            if (b > 0) {
                if (a > kMax / b) {
                    return false;
                }
            } else {
                if (b < kMin / a) {
                    return false;
                }
            }
        } else {
            if (b > 0) {
                if (a < kMin / b) {
                    return false;
                }
            } else {
                if (a == kMin || b == kMin) {
                    return false;
                }
                if ((-a) > kMax / (-b)) {
                    return false;
                }
            }
        }
        out = a * b;
        return true;
    }

    [[nodiscard]] constexpr bool cnd_checked_add_ptrdiff(
        std::ptrdiff_t a,
        std::ptrdiff_t b,
        std::ptrdiff_t& out
    ) noexcept {
        constexpr std::ptrdiff_t kMax = std::numeric_limits<std::ptrdiff_t>::max();
        constexpr std::ptrdiff_t kMin = std::numeric_limits<std::ptrdiff_t>::min();
        if ((b > 0 && a > kMax - b) || (b < 0 && a < kMin - b)) {
            return false;
        }
        out = a + b;
        return true;
    }

    [[nodiscard]] constexpr std::ptrdiff_t cnd_pack_2d_src_offset(
        std::size_t outer_idx,
        std::size_t inner_idx,
        std::ptrdiff_t outer_stride,
        std::ptrdiff_t inner_stride
    ) noexcept {
        return static_cast<std::ptrdiff_t>(outer_idx) * outer_stride +
               static_cast<std::ptrdiff_t>(inner_idx) * inner_stride;
    }

    [[nodiscard]] constexpr bool cnd_checked_linear_offset_2d(
        std::size_t outer_idx,
        std::size_t inner_idx,
        std::ptrdiff_t outer_stride,
        std::ptrdiff_t inner_stride,
        std::ptrdiff_t& out_offset
    ) noexcept {
        out_offset = 0;
        constexpr std::size_t kMaxOff =
            static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        if (outer_idx > kMaxOff || inner_idx > kMaxOff) {
            return false;
        }
        std::ptrdiff_t term_o = 0;
        std::ptrdiff_t term_i = 0;
        if (!cnd_checked_mul_ptrdiff(static_cast<std::ptrdiff_t>(outer_idx), outer_stride, term_o) ||
            !cnd_checked_mul_ptrdiff(static_cast<std::ptrdiff_t>(inner_idx), inner_stride, term_i) ||
            !cnd_checked_add_ptrdiff(term_o, term_i, out_offset)) {
            return false;
        }
        return true;
    }

    // Determine whether adjacent row-major axes (outer, inner) can be coalesced into
    // a single axis satisfying for all 0 <= i < ext_outer, 0 <= j < ext_inner:
    //   i * stride_outer + j * stride_inner == (i * ext_inner + j) * merged_stride.
    // Supports positive, negative, zero (broadcast), and non-unit inner strides.
    [[nodiscard]] KEISAN_CND_ALWAYS_INLINE constexpr ContractNdCoalescePair cnd_try_coalesce_pair(
        std::size_t ext_outer,
        std::ptrdiff_t stride_outer,
        std::size_t ext_inner,
        std::ptrdiff_t stride_inner
    ) noexcept {
        ContractNdCoalescePair res{};
        if (ext_outer == 0 || ext_inner == 0) {
            res.can_merge = true;
            res.merged_extent = 0;
            res.merged_stride = 0;
            return res;
        }
        if (ext_outer == 1) {
            res.can_merge = true;
            res.merged_extent = ext_inner;
            res.merged_stride = stride_inner;
            return res;
        }
        if (ext_inner == 1) {
            res.can_merge = true;
            res.merged_extent = ext_outer;
            res.merged_stride = stride_outer;
            return res;
        }
        constexpr std::size_t kMaxOff =
            static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        std::size_t merged_ext = 0;
        std::ptrdiff_t expected_outer = 0;
        if (ext_inner > kMaxOff ||
            !cnd_checked_mul(ext_outer, ext_inner, merged_ext) ||
            !cnd_checked_mul_ptrdiff(static_cast<std::ptrdiff_t>(ext_inner), stride_inner, expected_outer)) {
            return res;
        }
        if (stride_outer != expected_outer) {
            return res;
        }
        res.can_merge = true;
        res.merged_extent = merged_ext;
        res.merged_stride = stride_inner;
        return res;
    }

    // Dual-operand pair coalescing: merges adjacent axes iff they coalesce
    // simultaneously in both tensor A and tensor B (or A and C).
    [[nodiscard]] KEISAN_CND_ALWAYS_INLINE constexpr ContractNdCoalesceDualPair cnd_try_coalesce_pair_dual(
        std::size_t ext_outer,
        std::ptrdiff_t stride_a_outer,
        std::ptrdiff_t stride_b_outer,
        std::size_t ext_inner,
        std::ptrdiff_t stride_a_inner,
        std::ptrdiff_t stride_b_inner
    ) noexcept {
        ContractNdCoalesceDualPair res{};
        const ContractNdCoalescePair pa =
            cnd_try_coalesce_pair(ext_outer, stride_a_outer, ext_inner, stride_a_inner);
        if (!pa.can_merge) {
            return res;
        }
        const ContractNdCoalescePair pb =
            cnd_try_coalesce_pair(ext_outer, stride_b_outer, ext_inner, stride_b_inner);
        if (!pb.can_merge) {
            return res;
        }
        res.can_merge = true;
        res.merged_extent = pa.merged_extent;
        res.merged_stride_a = pa.merged_stride;
        res.merged_stride_b = pb.merged_stride;
        return res;
    }

    // Coalesce an ordered list of tensor axes into minimal adjacent groups.
    // Unit axes (extent == 1) are dropped. If any axis has extent == 0,
    // out_count = 1, out_groups[0] = {0, 0}, out_total = 0.
    // If all axes are unit or num_axes == 0, out_count = 0, out_total = 1.
    [[nodiscard]] constexpr ContractNdCheckStatus cnd_coalesce_axes(
        const std::size_t* shape,
        std::size_t rank,
        const std::ptrdiff_t* strides,
        const std::size_t* axes,
        std::size_t num_axes,
        ContractNdAxisGroup* out_groups,
        std::size_t max_groups,
        std::size_t& out_count,
        std::size_t& out_total
    ) noexcept {
        out_count = 0;
        out_total = 1;
        if (num_axes == 0) {
            return ContractNdCheckStatus::ok;
        }
        if (shape == nullptr || strides == nullptr || axes == nullptr) {
            return ContractNdCheckStatus::invalid_dimension;
        }
        bool has_zero = false;
        std::size_t total = 1;
        for (std::size_t i = 0; i < num_axes; ++i) {
            const std::size_t ax = axes[i];
            if (ax >= rank) {
                return ContractNdCheckStatus::invalid_dimension;
            }
            const std::size_t ext = shape[ax];
            if (ext == 0) {
                has_zero = true;
            } else if (!has_zero && !cnd_checked_mul(total, ext, total)) {
                return ContractNdCheckStatus::overflow;
            }
        }
        if (has_zero) {
            if (max_groups == 0 || out_groups == nullptr) {
                return ContractNdCheckStatus::buffer_too_small;
            }
            out_groups[0] = ContractNdAxisGroup{0, 0};
            out_count = 1;
            out_total = 0;
            return ContractNdCheckStatus::ok;
        }

        std::size_t count = 0;
        for (std::size_t i = 0; i < num_axes; ++i) {
            const std::size_t ax = axes[i];
            const std::size_t ext = shape[ax];
            if (ext == 1) {
                continue;
            }
            const std::ptrdiff_t st = strides[ax];
            if (count > 0) {
                const ContractNdCoalescePair merged = cnd_try_coalesce_pair(
                    out_groups[count - 1].extent,
                    out_groups[count - 1].stride,
                    ext,
                    st
                );
                if (merged.can_merge) {
                    out_groups[count - 1].extent = merged.merged_extent;
                    out_groups[count - 1].stride = merged.merged_stride;
                    continue;
                }
            }
            if (count >= max_groups || out_groups == nullptr) {
                return ContractNdCheckStatus::buffer_too_small;
            }
            out_groups[count++] = ContractNdAxisGroup{ext, st};
        }
        out_count = count;
        out_total = total;
        return ContractNdCheckStatus::ok;
    }

    // Coalesce paired axes across two tensors simultaneously (e.g., A and B
    // along contracted axes, or A and C along free axes).
    [[nodiscard]] constexpr ContractNdCheckStatus cnd_coalesce_dual_axes(
        const std::size_t* shape_a,
        std::size_t rank_a,
        const std::ptrdiff_t* strides_a,
        const std::size_t* axes_a,
        std::size_t rank_b,
        const std::ptrdiff_t* strides_b,
        const std::size_t* axes_b,
        std::size_t num_axes,
        ContractNdDualAxisGroup* out_groups,
        std::size_t max_groups,
        std::size_t& out_count,
        std::size_t& out_total
    ) noexcept {
        out_count = 0;
        out_total = 1;
        if (num_axes == 0) {
            return ContractNdCheckStatus::ok;
        }
        if (shape_a == nullptr || strides_a == nullptr || axes_a == nullptr ||
            strides_b == nullptr || axes_b == nullptr) {
            return ContractNdCheckStatus::invalid_dimension;
        }
        bool has_zero = false;
        std::size_t total = 1;
        for (std::size_t i = 0; i < num_axes; ++i) {
            const std::size_t ax_a = axes_a[i];
            const std::size_t ax_b = axes_b[i];
            if (ax_a >= rank_a || ax_b >= rank_b) {
                return ContractNdCheckStatus::invalid_dimension;
            }
            const std::size_t ext = shape_a[ax_a];
            if (ext == 0) {
                has_zero = true;
            } else if (!has_zero && !cnd_checked_mul(total, ext, total)) {
                return ContractNdCheckStatus::overflow;
            }
        }
        if (has_zero) {
            if (max_groups == 0 || out_groups == nullptr) {
                return ContractNdCheckStatus::buffer_too_small;
            }
            out_groups[0] = ContractNdDualAxisGroup{0, 0, 0};
            out_count = 1;
            out_total = 0;
            return ContractNdCheckStatus::ok;
        }

        std::size_t count = 0;
        for (std::size_t i = 0; i < num_axes; ++i) {
            const std::size_t ax_a = axes_a[i];
            const std::size_t ax_b = axes_b[i];
            const std::size_t ext = shape_a[ax_a];
            if (ext == 1) {
                continue;
            }
            const std::ptrdiff_t sa = strides_a[ax_a];
            const std::ptrdiff_t sb = strides_b[ax_b];
            if (count > 0) {
                const ContractNdCoalesceDualPair merged = cnd_try_coalesce_pair_dual(
                    out_groups[count - 1].extent,
                    out_groups[count - 1].stride_a,
                    out_groups[count - 1].stride_b,
                    ext,
                    sa,
                    sb
                );
                if (merged.can_merge) {
                    out_groups[count - 1].extent = merged.merged_extent;
                    out_groups[count - 1].stride_a = merged.merged_stride_a;
                    out_groups[count - 1].stride_b = merged.merged_stride_b;
                    continue;
                }
            }
            if (count >= max_groups || out_groups == nullptr) {
                return ContractNdCheckStatus::buffer_too_small;
            }
            out_groups[count++] = ContractNdDualAxisGroup{ext, sa, sb};
        }
        out_count = count;
        out_total = total;
        return ContractNdCheckStatus::ok;
    }

    // Coalesce all axes [0..rank) of a single tensor in row-major order.
    [[nodiscard]] constexpr ContractNdCheckStatus cnd_coalesce_all_axes(
        const std::size_t* shape,
        const std::ptrdiff_t* strides,
        std::size_t rank,
        ContractNdAxisGroup* out_groups,
        std::size_t max_groups,
        std::size_t& out_count,
        std::size_t& out_total
    ) noexcept {
        out_count = 0;
        out_total = 1;
        if (rank == 0) {
            return ContractNdCheckStatus::ok;
        }
        if (shape == nullptr || strides == nullptr) {
            return ContractNdCheckStatus::invalid_dimension;
        }
        bool has_zero = false;
        std::size_t total = 1;
        for (std::size_t i = 0; i < rank; ++i) {
            const std::size_t ext = shape[i];
            if (ext == 0) {
                has_zero = true;
            } else if (!has_zero && !cnd_checked_mul(total, ext, total)) {
                return ContractNdCheckStatus::overflow;
            }
        }
        if (has_zero) {
            if (max_groups == 0 || out_groups == nullptr) {
                return ContractNdCheckStatus::buffer_too_small;
            }
            out_groups[0] = ContractNdAxisGroup{0, 0};
            out_count = 1;
            out_total = 0;
            return ContractNdCheckStatus::ok;
        }
        std::size_t count = 0;
        for (std::size_t i = 0; i < rank; ++i) {
            const std::size_t ext = shape[i];
            if (ext == 1) {
                continue;
            }
            const std::ptrdiff_t st = strides[i];
            if (count > 0) {
                const ContractNdCoalescePair merged = cnd_try_coalesce_pair(
                    out_groups[count - 1].extent,
                    out_groups[count - 1].stride,
                    ext,
                    st
                );
                if (merged.can_merge) {
                    out_groups[count - 1].extent = merged.merged_extent;
                    out_groups[count - 1].stride = merged.merged_stride;
                    continue;
                }
            }
            if (count >= max_groups || out_groups == nullptr) {
                return ContractNdCheckStatus::buffer_too_small;
            }
            out_groups[count++] = ContractNdAxisGroup{ext, st};
        }
        out_count = count;
        out_total = total;
        return ContractNdCheckStatus::ok;
    }

    // Classify whether a coalesced (row_groups, col_groups) operand is directly
    // passable to row-major Level-3 GEMM with zero pack/unpack copy.
    // Guarantees out.ld satisfies gemm's minimum leading-dimension requirement:
    //   NoTrans: ld >= cols (col stride == 1)
    //   Trans:   ld >= rows (row stride == 1)
    [[nodiscard]] constexpr ContractNdMatrixLayout cnd_classify_matrix_operand(
        std::size_t rows,
        std::size_t cols,
        std::size_t row_group_count,
        std::ptrdiff_t row_stride,
        std::size_t col_group_count,
        std::ptrdiff_t col_stride,
        bool allow_trans
    ) noexcept {
        ContractNdMatrixLayout out{};
        out.rows = rows;
        out.cols = cols;
        if (rows == 0 || cols == 0) {
            return out;
        }
        if (row_group_count > 1 || col_group_count > 1) {
            return out;
        }

        const bool col_unit =
            (cols <= 1) || (col_group_count == 1 && col_stride == 1);
        const bool row_ok =
            (rows <= 1) ||
            (row_group_count == 1 && row_stride > 0 &&
             static_cast<std::size_t>(row_stride) >= cols);
        if (col_unit && row_ok) {
            out.valid = true;
            out.is_trans = false;
            out.ld = (rows > 1) ? static_cast<std::size_t>(row_stride) : cols;
            return out;
        }

        if (allow_trans) {
            const bool row_unit =
                (rows <= 1) || (row_group_count == 1 && row_stride == 1);
            const bool col_ok =
                (cols <= 1) ||
                (col_group_count == 1 && col_stride > 0 &&
                 static_cast<std::size_t>(col_stride) >= rows);
            if (row_unit && col_ok) {
                out.valid = true;
                out.is_trans = true;
                out.ld = (cols > 1) ? static_cast<std::size_t>(col_stride) : rows;
                return out;
            }
        }
        return out;
    }

    // Check whether a matrix layout + conjugation flag maps directly onto
    // BLAS Transpose {NoTrans, Trans, ConjTrans}. Note: ConjNoTrans is not
    // representable in GEMM and returns false so callers fall back to packing
    // with conjugation applied during pack.
    [[nodiscard]] constexpr bool cnd_resolve_op_trans(
        bool is_trans,
        bool do_conj,
        bool& out_is_trans,
        bool& out_is_conj
    ) noexcept {
        if (do_conj && !is_trans) {
            out_is_trans = false;
            out_is_conj = false;
            return false;
        }
        out_is_trans = is_trans;
        out_is_conj = is_trans && do_conj;
        return true;
    }

    // Checked scratch sizing for the packed GEMM fallback path:
    //   mat_a (m * k) + mat_b (k * n) + mat_c (m * n) + gemm_elems.
    [[nodiscard]] constexpr ContractNdCheckStatus cnd_compute_scratch_layout_checked(
        std::size_t m,
        std::size_t n,
        std::size_t k,
        std::size_t gemm_elems,
        ContractNdScratchLayout& out
    ) noexcept {
        out = ContractNdScratchLayout{};
        std::size_t mk = 0;
        std::size_t kn = 0;
        std::size_t mn = 0;
        std::size_t tmp = 0;
        std::size_t total = 0;
        if (!cnd_checked_mul(m, k, mk) ||
            !cnd_checked_mul(k, n, kn) ||
            !cnd_checked_mul(m, n, mn) ||
            !cnd_checked_add(mk, kn, tmp) ||
            !cnd_checked_add(tmp, mn, tmp) ||
            !cnd_checked_add(tmp, gemm_elems, total)) {
            return ContractNdCheckStatus::overflow;
        }
        out.mk = mk;
        out.kn = kn;
        out.mn = mn;
        out.gemm_elems = gemm_elems;
        out.total_elems = total;
        return ContractNdCheckStatus::ok;
    }

} // namespace keisan::detail
