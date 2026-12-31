// Alive2 LLVM-IR equivalence target for contract_nd axis-coalescing, zero-copy
// classification, contiguous inner-axis chunk copy, and flat direct contraction
// kernels vs reference formulas under -fno-fast-math -ffp-contract=off.
//
// Targets verified (exact 64-bit integer / boolean arithmetic):
//   1. Coalesced 2-axis offset identity vs 2-axis reference (positive, negative,
//      and broadcast/zero strides), with explicit no-overflow bounds on stride.
//   2. cnd_try_coalesce_pair with constant inner extent 4 vs closed-form rule.
//   3. cnd_classify_matrix_operand vs explicit NoTrans / Trans reference rules.
//   4. cnd_copy_chunk contiguous (stride +1, len 4) vs direct copy reference.
//   5. cnd_copy_chunk negative-stride (stride -1, len 4) vs reversed copy reference.
//   6. cnd_direct_flat_3loop (2x2x2, wrapping uint64_t) vs nested reference loop.
//   7. cnd_try_coalesce_pair_dual with constant inner extent 4 vs closed-form rule.
//   8. cnd_resolve_op_trans (including rejecting ConjNoTrans) vs reference table.
//
// Known alive-tv 23.1.4 limitations (documented, fail-closed coverage elsewhere):
//   - Default --tgt-unroll=1 rejects backedges from the full 32-rank
//     pack_tensor_to_mat_{mk,kn} and contract_nd_direct_zero_alloc odometer loops
//     (run_all.sh invokes alive-tv without --tgt-unroll). Full multi-axis
//     pack/unpack/direct/rank->32 behavior is verified by keisan_contract_nd_test
//     and keisan_eigen_ktensor_test.
//   - Z3 QF_FP times out on multi-step IEEE-754 FMA accumulation; real and
//     std::complex parity (ConjTrans, planar GEMM, parallel GEMM) is verified
//     by keisan_contract_nd_test and keisan_eigen_ktensor_test.
//   - KEISAN_RESTRICT is neutralized here (matching self_adjoint_view_equiv.cpp
//     and triangular_view_equiv.cpp) because alive-tv 23.1.4 does not support
//     @llvm.experimental.noalias.scope.decl emitted by __restrict__ under -O2.
#define KEISAN_RESTRICT
#include <cstddef>
#include <cstdint>

#include "keisan/tensor/contract_nd.hpp"

// 1. Coalesced 2-axis offset vs reference (positive contiguous, negative, broadcast).
extern "C" std::uint64_t src_coalesce_offset_pos_3x4(
    std::size_t i, std::size_t j, std::ptrdiff_t s
) noexcept {
    constexpr std::ptrdiff_t kMaxS = 1024;
    constexpr std::ptrdiff_t kMinS = -1024;
    if (i >= 3 || j >= 4 || s > kMaxS || s < kMinS) {
        return 0;
    }
    return static_cast<std::uint64_t>(
        static_cast<std::ptrdiff_t>(i) * (4 * s) + static_cast<std::ptrdiff_t>(j) * s
    );
}
extern "C" std::uint64_t tgt_coalesce_offset_pos_3x4(
    std::size_t i, std::size_t j, std::ptrdiff_t s
) noexcept {
    constexpr std::ptrdiff_t kMaxS = 1024;
    constexpr std::ptrdiff_t kMinS = -1024;
    if (i >= 3 || j >= 4 || s > kMaxS || s < kMinS) {
        return 0;
    }
    const auto p = keisan::detail::cnd_try_coalesce_pair(3, 4 * s, 4, s);
    return static_cast<std::uint64_t>(
        static_cast<std::ptrdiff_t>(i * 4 + j) * p.merged_stride
    );
}

extern "C" std::ptrdiff_t src_coalesce_offset_neg_3x4(
    std::size_t i, std::size_t j
) noexcept {
    if (i >= 3 || j >= 4) {
        return 0;
    }
    return static_cast<std::ptrdiff_t>(i) * (-8) + static_cast<std::ptrdiff_t>(j) * (-2);
}
extern "C" std::ptrdiff_t tgt_coalesce_offset_neg_3x4(
    std::size_t i, std::size_t j
) noexcept {
    if (i >= 3 || j >= 4) {
        return 0;
    }
    const auto p = keisan::detail::cnd_try_coalesce_pair(3, -8, 4, -2);
    return static_cast<std::ptrdiff_t>(i * 4 + j) * p.merged_stride;
}

extern "C" std::ptrdiff_t src_coalesce_offset_bcast_3x5(
    std::size_t i, std::size_t j
) noexcept {
    (void)i; (void)j;
    return 0;
}
extern "C" std::ptrdiff_t tgt_coalesce_offset_bcast_3x5(
    std::size_t i, std::size_t j
) noexcept {
    if (i >= 3 || j >= 5) {
        return 0;
    }
    const auto p = keisan::detail::cnd_try_coalesce_pair(3, 0, 5, 0);
    return static_cast<std::ptrdiff_t>(i * 5 + j) * p.merged_stride;
}

// 2. cnd_try_coalesce_pair with constant inner extent 4 vs closed-form rule.
extern "C" bool src_coalesce_pair_inner4(
    std::size_t ext_outer, std::ptrdiff_t stride_outer, std::ptrdiff_t stride_inner
) noexcept {
    if (ext_outer == 0 || ext_outer == 1) {
        return true;
    }
    std::size_t mext = 0;
    std::ptrdiff_t expected = 0;
    if (!keisan::detail::cnd_checked_mul(ext_outer, 4, mext) ||
        !keisan::detail::cnd_checked_mul_ptrdiff(4, stride_inner, expected)) {
        return false;
    }
    return stride_outer == expected;
}
extern "C" bool tgt_coalesce_pair_inner4(
    std::size_t ext_outer, std::ptrdiff_t stride_outer, std::ptrdiff_t stride_inner
) noexcept {
    return keisan::detail::cnd_try_coalesce_pair(ext_outer, stride_outer, 4, stride_inner).can_merge;
}

// 3. cnd_classify_matrix_operand vs explicit reference rules.
extern "C" std::size_t src_classify_operand_code(
    std::size_t rows, std::size_t cols,
    std::ptrdiff_t r_stride, std::ptrdiff_t c_stride
) noexcept {
    if (rows == 0 || cols == 0) {
        return 0;
    }
    const bool col_unit = (cols <= 1) || (c_stride == 1);
    const bool row_ok = (rows <= 1) || (r_stride > 0 && static_cast<std::size_t>(r_stride) >= cols);
    if (col_unit && row_ok) {
        return 1; // NoTrans
    }
    const bool row_unit = (rows <= 1) || (r_stride == 1);
    const bool col_ok = (cols <= 1) || (c_stride > 0 && static_cast<std::size_t>(c_stride) >= rows);
    if (row_unit && col_ok) {
        return 2; // Trans
    }
    return 0; // not matricizable
}
extern "C" std::size_t tgt_classify_operand_code(
    std::size_t rows, std::size_t cols,
    std::ptrdiff_t r_stride, std::ptrdiff_t c_stride
) noexcept {
    const auto lay = keisan::detail::cnd_classify_matrix_operand(
        rows, cols, 1, r_stride, 1, c_stride, true
    );
    if (!lay.valid) {
        return 0;
    }
    return lay.is_trans ? 2 : 1;
}

// 4. cnd_copy_chunk contiguous (stride +1, len 4) vs direct copy reference.
extern "C" std::uint64_t src_copy_chunk_contig_u64(
    std::uint64_t v0, std::uint64_t v1, std::uint64_t v2, std::uint64_t v3
) noexcept {
    return (v0 + 0u) ^ (v1 + 1u) ^ (v2 + 2u) ^ (v3 + 3u);
}
extern "C" std::uint64_t tgt_copy_chunk_contig_u64(
    std::uint64_t v0, std::uint64_t v1, std::uint64_t v2, std::uint64_t v3
) noexcept {
    const std::uint64_t src[4] = {v0, v1, v2, v3};
    std::uint64_t dst[4] = {};
    keisan::detail::cnd_copy_chunk(src, dst, 4, 1, false);
    return (dst[0] + 0u) ^ (dst[1] + 1u) ^ (dst[2] + 2u) ^ (dst[3] + 3u);
}

// 5. cnd_copy_chunk negative-stride (stride -1, len 4) vs reversed copy reference.
extern "C" std::uint64_t src_copy_chunk_neg_stride_u64(
    std::uint64_t v0, std::uint64_t v1, std::uint64_t v2, std::uint64_t v3
) noexcept {
    return (v3 + 0u) ^ (v2 + 1u) ^ (v1 + 2u) ^ (v0 + 3u);
}
extern "C" std::uint64_t tgt_copy_chunk_neg_stride_u64(
    std::uint64_t v0, std::uint64_t v1, std::uint64_t v2, std::uint64_t v3
) noexcept {
    const std::uint64_t src[4] = {v0, v1, v2, v3};
    std::uint64_t dst[4] = {};
    keisan::detail::cnd_copy_chunk(src + 3, dst, 4, -1, false);
    return (dst[0] + 0u) ^ (dst[1] + 1u) ^ (dst[2] + 2u) ^ (dst[3] + 3u);
}

// 6. cnd_direct_flat_3loop (2x2x2, wrapping uint64_t) vs nested reference loop.
extern "C" std::uint64_t src_direct_flat_3loop_2x2x2_u64(
    std::uint64_t a0, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
    std::uint64_t b0, std::uint64_t b1, std::uint64_t b2, std::uint64_t b3
) noexcept {
    const std::uint64_t A[4] = {a0, a1, a2, a3};
    const std::uint64_t B[4] = {b0, b1, b2, b3};
    std::uint64_t C[4] = {};
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            std::uint64_t acc = 0;
            for (std::size_t p = 0; p < 2; ++p) {
                acc += A[i * 2 + p] * B[p * 2 + j];
            }
            C[i * 2 + j] = acc;
        }
    }
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}
extern "C" std::uint64_t tgt_direct_flat_3loop_2x2x2_u64(
    std::uint64_t a0, std::uint64_t a1, std::uint64_t a2, std::uint64_t a3,
    std::uint64_t b0, std::uint64_t b1, std::uint64_t b2, std::uint64_t b3
) noexcept {
    const std::uint64_t A[4] = {a0, a1, a2, a3};
    const std::uint64_t B[4] = {b0, b1, b2, b3};
    std::uint64_t C[4] = {};
    keisan::detail::cnd_direct_flat_3loop(
        A, B, C, 2, 2, 2, 2, 2, 1, 1, 1, 2,
        std::uint64_t{1}, std::uint64_t{0}, true, false, false
    );
    return C[0] ^ C[1] ^ C[2] ^ C[3];
}

// 7. cnd_try_coalesce_pair_dual with constant inner extent 4 vs closed-form rule.
extern "C" bool src_coalesce_pair_dual_inner4(
    std::size_t ext_outer,
    std::ptrdiff_t sa_outer, std::ptrdiff_t sb_outer,
    std::ptrdiff_t sa_inner, std::ptrdiff_t sb_inner
) noexcept {
    if (ext_outer == 0 || ext_outer == 1) {
        return true;
    }
    std::size_t mext = 0;
    std::ptrdiff_t ea = 0;
    std::ptrdiff_t eb = 0;
    if (!keisan::detail::cnd_checked_mul(ext_outer, 4, mext) ||
        !keisan::detail::cnd_checked_mul_ptrdiff(4, sa_inner, ea) ||
        !keisan::detail::cnd_checked_mul_ptrdiff(4, sb_inner, eb)) {
        return false;
    }
    return (sa_outer == ea) && (sb_outer == eb);
}
extern "C" bool tgt_coalesce_pair_dual_inner4(
    std::size_t ext_outer,
    std::ptrdiff_t sa_outer, std::ptrdiff_t sb_outer,
    std::ptrdiff_t sa_inner, std::ptrdiff_t sb_inner
) noexcept {
    return keisan::detail::cnd_try_coalesce_pair_dual(
        ext_outer, sa_outer, sb_outer, 4, sa_inner, sb_inner
    ).can_merge;
}

// 8. cnd_resolve_op_trans (rejects ConjNoTrans) vs closed-form boolean encoding.
extern "C" std::uint8_t src_resolve_op_trans_code(bool is_trans, bool do_conj) noexcept {
    if (do_conj && !is_trans) {
        return 0; // unsupported in zero-copy BLAS (ConjNoTrans)
    }
    if (!is_trans) {
        return 1; // NoTrans
    }
    return do_conj ? 3 : 2; // ConjTrans : Trans
}
extern "C" std::uint8_t tgt_resolve_op_trans_code(bool is_trans, bool do_conj) noexcept {
    bool out_tr = false;
    bool out_cj = false;
    if (!keisan::detail::cnd_resolve_op_trans(is_trans, do_conj, out_tr, out_cj)) {
        return 0;
    }
    if (!out_tr) {
        return 1;
    }
    return out_cj ? 3 : 2;
}
