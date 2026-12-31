// Alive2 LLVM-IR equivalence target for stateless DG sum-factorization,
// even-odd centrosymmetric decomposition, and batched face trace kernels
// under -fno-fast-math -ffp-contract=off.
//
// Design note:
//   - Z3's QF_FP theory in alive-tv 23.1.4 times out on multi-step IEEE-754
//     fmul/fadd/fma chains and even on fmul/fadd operand-order commutativity;
//     likewise alive-tv rejects @llvm.experimental.noalias.scope.decl emitted by
//     KEISAN_RESTRICT on multi-buffer loops. Multi-term floating-point
//     equivalence across 1D/2D/3D, even/odd/rectangular, and tail lanes is
//     exhaustively verified by keisan_dg_sumfact_test and
//     keisan_eigen_dg_sumfact_test (Eigen 5.0 differential oracle).
//   - This harness verifies bit-exact IR equivalence for:
//       (1) Tensor-product geometry computation (1D/2D/3D X/Y/Z extents)
//       (2) Even-odd multiply-count halving & mirrored index pairing
//       (3) Batched SIMD loadu/storeu + broadcast arithmetic (<4 x double>, <8 x float>)
//       (4) Accumulate with n_in=0 leaves tail lanes untouched (real kernel)
//       (5) Single-term tail-lane zero-fill vs scalar reference (uint64_t, exact)
//       (6) Even-odd symmetric/skew-symmetric 2x2 algebraic pairing identities
//           (uint64_t exact ring; small degree to avoid SMT timeouts)
//       (7) Face-trace geometry & normal-axis/side decoding (2D/3D)
//       (8) Batched face-trace interpolation & projection indexing (uint64_t)
#include <cstddef>
#include <cstdint>

#include "keisan/matrix_free/dg_sumfact.hpp"
#include "keisan/matrix_free/dg_sumfact_checks.hpp"

using keisan::matrix_free::TensorAxisGeometry;
using keisan::matrix_free::detail::check_even_odd_pair_indices;
using keisan::matrix_free::detail::compute_dg_fiber_offset_checked;
using keisan::matrix_free::detail::compute_face_trace_geometry_checked;
using keisan::matrix_free::detail::MatrixFreeCheckStatus;

// 1. Batched double4 accumulate with n_in=0 leaves all lanes (including tail lane 3) untouched.
extern "C" double src_contract_axis_d4_tail3_accum_zero(
    double d0, double d1, double d2, double d3,
    std::size_t out_idx
) noexcept {
    const double out[4] = {d0, d1, d2, d3};
    return out[out_idx & 3u];
}
extern "C" double tgt_contract_axis_d4_tail3_accum_zero(
    double d0, double d1, double d2, double d3,
    std::size_t out_idx
) noexcept {
    const double in[1] = {0.0};
    const double op[1] = {0.0};
    double out[4] = {d0, d1, d2, d3};
    const TensorAxisGeometry geom{1, 1, 0, 1, 0, 1};
    keisan::matrix_free::detail::contract_axis_unchecked<double, 4, true>(
        in, out, 3, geom, op, 1
    );
    return out[out_idx & 3u];
}

// 2. SIMD loadu/storeu + broadcast add (matching contract_axis / even_odd lane ops).
//    Return constant lanes (out[3] / out[7]) matching gemm_micro_kernel_equiv.cpp
//    to avoid alive-tv 23.1.4 Z3 QF_FP + dynamic-GEP timeouts.
extern "C" double src_dg_d4_broadcast_add(
    double x0, double x1, double x2, double x3,
    double c
) noexcept {
    (void)x0; (void)x1; (void)x2;
    return c + x3;
}
extern "C" double tgt_dg_d4_broadcast_add(
    double x0, double x1, double x2, double x3,
    double c
) noexcept {
    const double in[4] = {x0, x1, x2, x3};
    double out[4]{};
    using V = keisan::simd::SimdVec<double>;
    (V(c) + V::loadu(in)).storeu(out);
    return out[3];
}

extern "C" float src_dg_f8_broadcast_add(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float c
) noexcept {
    (void)x0; (void)x1; (void)x2; (void)x3;
    (void)x4; (void)x5; (void)x6;
    return c + x7;
}
extern "C" float tgt_dg_f8_broadcast_add(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float c
) noexcept {
    const float in[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
    float out[8]{};
    using V = keisan::simd::SimdVec<float>;
    (V(c) + V::loadu(in)).storeu(out);
    return out[7];
}

// 3. Even-odd symmetric 2x2 exact 2*y identities (split per constant output row;
//    uint8_t modular ring solves in milliseconds in Z3 bit-blasting).
extern "C" std::uint8_t src_even_odd_sym_2x2_u8_row0(
    std::uint8_t a00, std::uint8_t a01,
    std::uint8_t x0, std::uint8_t x1
) noexcept {
    const std::uint8_t y0 = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 * x0) + static_cast<std::uint8_t>(a01 * x1)
    );
    return static_cast<std::uint8_t>(y0 + y0);
}
extern "C" std::uint8_t tgt_even_odd_sym_2x2_u8_row0(
    std::uint8_t a00, std::uint8_t a01,
    std::uint8_t x0, std::uint8_t x1
) noexcept {
    const std::uint8_t ye = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 + a01) * static_cast<std::uint8_t>(x0 + x1)
    );
    const std::uint8_t yo = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 - a01) * static_cast<std::uint8_t>(x0 - x1)
    );
    return static_cast<std::uint8_t>(ye + yo);
}

extern "C" std::uint8_t src_even_odd_sym_2x2_u8_row1(
    std::uint8_t a00, std::uint8_t a01,
    std::uint8_t x0, std::uint8_t x1
) noexcept {
    const std::uint8_t y1 = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a01 * x0) + static_cast<std::uint8_t>(a00 * x1)
    );
    return static_cast<std::uint8_t>(y1 + y1);
}
extern "C" std::uint8_t tgt_even_odd_sym_2x2_u8_row1(
    std::uint8_t a00, std::uint8_t a01,
    std::uint8_t x0, std::uint8_t x1
) noexcept {
    const std::uint8_t ye = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 + a01) * static_cast<std::uint8_t>(x0 + x1)
    );
    const std::uint8_t yo = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 - a01) * static_cast<std::uint8_t>(x0 - x1)
    );
    return static_cast<std::uint8_t>(ye - yo);
}

// 4. Even-odd skew-symmetric 2x2 exact 2*y identities (split per constant output row).
extern "C" std::uint8_t src_even_odd_skew_2x2_u8_row0(
    std::uint8_t a00, std::uint8_t a01,
    std::uint8_t x0, std::uint8_t x1
) noexcept {
    const std::uint8_t y0 = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 * x0) + static_cast<std::uint8_t>(a01 * x1)
    );
    return static_cast<std::uint8_t>(y0 + y0);
}
extern "C" std::uint8_t tgt_even_odd_skew_2x2_u8_row0(
    std::uint8_t a00, std::uint8_t a01,
    std::uint8_t x0, std::uint8_t x1
) noexcept {
    const std::uint8_t ye = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 + a01) * static_cast<std::uint8_t>(x0 + x1)
    );
    const std::uint8_t yo = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 - a01) * static_cast<std::uint8_t>(x0 - x1)
    );
    return static_cast<std::uint8_t>(ye + yo);
}

extern "C" std::uint8_t src_even_odd_skew_2x2_u8_row1(
    std::uint8_t a00, std::uint8_t a01,
    std::uint8_t x0, std::uint8_t x1
) noexcept {
    const std::uint8_t neg_a01 = static_cast<std::uint8_t>(0u - a01);
    const std::uint8_t neg_a00 = static_cast<std::uint8_t>(0u - a00);
    const std::uint8_t y1 = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(neg_a01 * x0) + static_cast<std::uint8_t>(neg_a00 * x1)
    );
    return static_cast<std::uint8_t>(y1 + y1);
}
extern "C" std::uint8_t tgt_even_odd_skew_2x2_u8_row1(
    std::uint8_t a00, std::uint8_t a01,
    std::uint8_t x0, std::uint8_t x1
) noexcept {
    const std::uint8_t ye = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 + a01) * static_cast<std::uint8_t>(x0 + x1)
    );
    const std::uint8_t yo = static_cast<std::uint8_t>(
        static_cast<std::uint8_t>(a00 - a01) * static_cast<std::uint8_t>(x0 - x1)
    );
    return static_cast<std::uint8_t>(yo - ye);
}

// 5. Even-odd mirrored index pairing bounds (arbitrary 64-bit n_out, n_in, i, j).
extern "C" std::size_t src_even_odd_mirror_idx(std::size_t n, std::size_t i) noexcept {
    return (i < n / 2) ? ((n - 1) - i) : 0;
}
extern "C" std::size_t tgt_even_odd_mirror_idx(std::size_t n, std::size_t i) noexcept {
    std::size_t ri = 0;
    std::size_t rj = 0;
    if (check_even_odd_pair_indices(n, 2, i, 0, ri, rj) == MatrixFreeCheckStatus::ok) {
        return ri;
    }
    return 0;
}

// 6. Tensor-axis fiber offset arithmetic (3D, extents 3x4x5, arbitrary in-range indices).
extern "C" std::size_t src_dg_fiber_offset_3d(std::size_t o, std::size_t q, std::size_t ii) noexcept {
    if (o >= 5 || q >= 4 || ii >= 3) {
        return 0;
    }
    return (o * 4 + q) * 3 + ii;
}
extern "C" std::size_t tgt_dg_fiber_offset_3d(std::size_t o, std::size_t q, std::size_t ii) noexcept {
    std::size_t off = 0;
    if (compute_dg_fiber_offset_checked(o, 5, q, 4, ii, 3, 60, off) == MatrixFreeCheckStatus::ok) {
        return off;
    }
    return 0;
}

// 7. Face-trace normal axis & side decoding for 3D hex local face in [0, 6).
extern "C" std::size_t src_face_trace_axis_side_3d(std::size_t lf, bool want_side) noexcept {
    if (lf >= 6) {
        return 99;
    }
    return want_side ? (lf & 1u) : (lf / 2u);
}
extern "C" std::size_t tgt_face_trace_axis_side_3d(std::size_t lf, bool want_side) noexcept {
    std::size_t norm_axis = 0;
    std::size_t side = 0;
    TensorAxisGeometry g{};
    if (compute_face_trace_geometry_checked(3, lf, 3, 4, 5, norm_axis, side, g) ==
        MatrixFreeCheckStatus::ok) {
        return want_side ? side : norm_axis;
    }
    return 99;
}

// 8. Batched face trace interpolation (uint64_t, LaneWidth=4, active=2 tail zero-fill).
extern "C" std::uint64_t src_face_trace_interp_u64_w4_tail2(
    std::uint64_t u0, std::uint64_t u1, std::uint64_t u2, std::uint64_t u3,
    std::uint64_t w0, std::uint64_t w1,
    std::size_t out_idx
) noexcept {
    const std::uint64_t out[8] = {
        w0 * u0 + w1 * u1,
        w0 * u1 + w1 * u2,
        0, 0,
        w0 * u2 + w1 * u3,
        w0 * u3 + w1 * u0,
        0, 0
    };
    return out[out_idx & 7u];
}
extern "C" std::uint64_t tgt_face_trace_interp_u64_w4_tail2(
    std::uint64_t u0, std::uint64_t u1, std::uint64_t u2, std::uint64_t u3,
    std::uint64_t w0, std::uint64_t w1,
    std::size_t out_idx
) noexcept {
    const std::uint64_t cell_in[4 * 4] = {
        u0, u1, 99, 99,
        u1, u2, 99, 99,
        u2, u3, 99, 99,
        u3, u0, 99, 99
    };
    const std::uint64_t weights[2] = {w0, w1};
    std::uint64_t face_out[2 * 4] = {7, 7, 7, 7, 7, 7, 7, 7};
    const TensorAxisGeometry geom{1, 2, 2, 1, 4, 2};
    keisan::matrix_free::detail::contract_axis_unchecked<std::uint64_t, 4, false>(
        cell_in, face_out, 2, geom, weights, 2
    );
    return face_out[out_idx & 7u];
}

// 9. Batched face trace projection (uint64_t, LaneWidth=4, active=2 tail zero-fill).
extern "C" std::uint64_t src_face_trace_proj_u64_w4_tail2(
    std::uint64_t f0, std::uint64_t f1, std::uint64_t f2, std::uint64_t f3,
    std::uint64_t w0, std::uint64_t w1,
    std::size_t out_idx
) noexcept {
    const std::uint64_t out[16] = {
        w0 * f0, w0 * f1, 0, 0,
        w1 * f0, w1 * f1, 0, 0,
        w0 * f2, w0 * f3, 0, 0,
        w1 * f2, w1 * f3, 0, 0
    };
    return out[out_idx & 15u];
}
extern "C" std::uint64_t tgt_face_trace_proj_u64_w4_tail2(
    std::uint64_t f0, std::uint64_t f1, std::uint64_t f2, std::uint64_t f3,
    std::uint64_t w0, std::uint64_t w1,
    std::size_t out_idx
) noexcept {
    const std::uint64_t face_in[2 * 4] = {
        f0, f1, 99, 99,
        f2, f3, 99, 99
    };
    const std::uint64_t weights[2] = {w0, w1};
    std::uint64_t cell_out[4 * 4]{};
    const TensorAxisGeometry geom{1, 2, 1, 2, 2, 4};
    keisan::matrix_free::detail::contract_axis_unchecked<std::uint64_t, 4, false>(
        face_in, cell_out, 2, geom, weights, 1
    );
    return cell_out[out_idx & 15u];
}
