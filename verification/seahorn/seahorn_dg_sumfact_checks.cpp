#include <cstddef>
#include <cstdint>
#include <limits>

#include "keisan/matrix_free/dg_sumfact_checks.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
bool nd_bool(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

namespace {

template<std::size_t Dim, std::size_t Axis>
void verify_tensor_geom_const() {
    using keisan::matrix_free::detail::MatrixFreeCheckStatus;
    using keisan::matrix_free::detail::TensorAxisGeometry;
    const std::size_t nx = nd_size_t();
    const std::size_t ny = nd_size_t();
    const std::size_t nz = nd_size_t();
    const std::size_t n_out = nd_size_t();
    TensorAxisGeometry g{};
    if (keisan::matrix_free::detail::compute_tensor_axis_geometry_checked(
            Dim, Axis, nx, ny, nz, n_out, g
        ) == MatrixFreeCheckStatus::ok) {
        sassert(Dim >= 1 && Dim <= 3);
        sassert(Axis < Dim);
        sassert(g.n_out == n_out);
        if constexpr (Axis == 0) {
            sassert(g.inner == 1);
            sassert(g.n_in == nx);
        } else if constexpr (Axis == 1) {
            sassert(g.inner == nx);
            sassert(g.n_in == ny);
            if constexpr (Dim == 2) {
                sassert(g.outer == 1);
            } else {
                sassert(g.outer == nz);
            }
        } else {
            sassert(g.n_in == nz);
            sassert(g.outer == 1);
        }
        // Check bounded consistency with a small linear slice (avoiding nonlinear 64-bit re-multiply).
        if (g.inner <= 16 && g.n_in <= 16 && g.outer <= 16 && g.n_out <= 16) {
            sassert(g.in_dofs == (g.outer * g.n_in) * g.inner);
            sassert(g.out_dofs == (g.outer * g.n_out) * g.inner);
        }
    }
}

template<std::size_t NOut, std::size_t NIn>
void verify_even_odd_layout_const() {
    using keisan::matrix_free::detail::EvenOddPairLayout;
    using keisan::matrix_free::detail::MatrixFreeCheckStatus;
    EvenOddPairLayout layout{};
    const auto st = keisan::matrix_free::detail::compute_even_odd_pair_layout_checked(
        NOut, NIn, layout
    );
    sassert(st == MatrixFreeCheckStatus::ok);
    if constexpr (NOut == 0 || NIn == 0) {
        sassert(layout.half_out == 0);
        sassert(layout.half_in == 0);
        sassert(!layout.has_mid_out);
        sassert(!layout.has_mid_in);
        sassert(layout.mul_count_per_fiber == 0);
    } else {
        constexpr std::size_t kFull = NOut * NIn;
        constexpr std::size_t kHalf = (kFull / 2) + (kFull & std::size_t{1});
        sassert(layout.half_out == NOut / 2);
        sassert(layout.half_in == NIn / 2);
        sassert(layout.has_mid_out == ((NOut & std::size_t{1}) != 0));
        sassert(layout.has_mid_in == ((NIn & std::size_t{1}) != 0));
        sassert(layout.mul_count_per_fiber == kHalf);
    }
}

} // namespace

int main() {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    using keisan::matrix_free::detail::CentrosymmetryMode;
    using keisan::matrix_free::detail::EvenOddPairLayout;
    using keisan::matrix_free::detail::MatrixFreeCheckStatus;
    using keisan::matrix_free::detail::TensorAxisGeometry;

    const std::size_t sel =
#if defined(KEISAN_DG_SUMFACT_CASE)
        KEISAN_DG_SUMFACT_CASE;
#else
        0;
#endif

    if (sel == 0) {
        // 1. Tensor-product 1D/2D/3D axis geometry and invalid/overflow validation.
        // Compile-time Dim/Axis constants eliminate runtime-phi nonlinear BV2 terms.
        TensorAxisGeometry g{};
        sassert(keisan::matrix_free::detail::compute_tensor_axis_geometry_checked(
                    0, 0, 2, 2, 2, 2, g
                ) == MatrixFreeCheckStatus::invalid_dimension);
        sassert(keisan::matrix_free::detail::compute_tensor_axis_geometry_checked(
                    4, 0, 2, 2, 2, 2, g
                ) == MatrixFreeCheckStatus::invalid_dimension);
        sassert(keisan::matrix_free::detail::compute_tensor_axis_geometry_checked(
                    1, 1, 2, 2, 2, 2, g
                ) == MatrixFreeCheckStatus::invalid_dimension);
        sassert(keisan::matrix_free::detail::compute_tensor_axis_geometry_checked(
                    2, 2, 2, 2, 2, 2, g
                ) == MatrixFreeCheckStatus::invalid_dimension);

        // Full 64-bit symbolic overflow checks (compile-time Dim/Axis, single mul check).
        const std::size_t sym_x = nd_size_t();
        if (sym_x > kMax / 2) {
            sassert(keisan::matrix_free::detail::compute_tensor_axis_geometry_checked(
                        3, 0, 1, sym_x, 2, 1, g
                    ) == MatrixFreeCheckStatus::overflow);
            sassert(keisan::matrix_free::detail::compute_tensor_axis_geometry_checked(
                        3, 2, sym_x, 2, 1, 1, g
                    ) == MatrixFreeCheckStatus::overflow);
        }

        if (nd_bool()) {
            if (nd_bool()) {
                verify_tensor_geom_const<1, 0>();
            } else {
                verify_tensor_geom_const<2, 0>();
            }
        } else if (nd_bool()) {
            verify_tensor_geom_const<2, 1>();
        } else {
            if (nd_bool()) {
                verify_tensor_geom_const<3, 1>();
            } else {
                verify_tensor_geom_const<3, 2>();
            }
        }
    } else if (sel == 1) {
        // 2. Even-odd pairing layout (exact mul halving) + mirrored index bounds.
        verify_even_odd_layout_const<0, 5>();
        verify_even_odd_layout_const<1, 1>();
        verify_even_odd_layout_const<3, 3>();
        verify_even_odd_layout_const<4, 4>();
        verify_even_odd_layout_const<4, 3>();
        verify_even_odd_layout_const<3, 4>();
        verify_even_odd_layout_const<5, 7>();
        verify_even_odd_layout_const<6, 6>();

        // Note: half_in = big / 2; pair_prod = half_in * half_in overflows iff
        // half_in >= 2^32 (i.e. big >= 2^33). Test with a concrete overflowing
        // input (2^33), kMax, and a bounded symbolic >= 2^33 check.
        // Avoid unchecked arithmetic wrap on mf_checked_mul's (a * b) post-guard.
        EvenOddPairLayout layout{};
        sassert(keisan::matrix_free::detail::compute_even_odd_pair_layout_checked(
                    (std::size_t{1} << 33), (std::size_t{1} << 33), layout
                ) == MatrixFreeCheckStatus::overflow);
        sassert(keisan::matrix_free::detail::compute_even_odd_pair_layout_checked(
                    kMax, kMax, layout
                ) == MatrixFreeCheckStatus::overflow);
        const std::size_t big = nd_size_t();
        if (big >= (std::size_t{1} << 33)) {
            sassert(keisan::matrix_free::detail::compute_even_odd_pair_layout_checked(
                        big, big, layout
                    ) == MatrixFreeCheckStatus::overflow);
        }

        const std::size_t n_out = nd_size_t();
        const std::size_t n_in = nd_size_t();
        const std::size_t i = nd_size_t();
        const std::size_t j = nd_size_t();
        std::size_t ri = 0;
        std::size_t rj = 0;
        if (keisan::matrix_free::detail::check_even_odd_pair_indices(
                n_out, n_in, i, j, ri, rj
            ) == MatrixFreeCheckStatus::ok) {
            sassert(n_out >= 2);
            sassert(n_in >= 2);
            sassert(i < n_out / 2);
            sassert(j < n_in / 2);
            sassert(ri == (n_out - 1) - i);
            sassert(rj == (n_in - 1) - j);
            sassert(i < ri && ri < n_out);
            sassert(j < rj && rj < n_in);
        }
    } else if (sel == 2) {
        // 3. Operator dims, batch contract args, fiber offset, and face trace geometry
        //    using linear/constant-extent splits to avoid BV2 nonlinear timeouts.
        const std::size_t n_out = nd_size_t();
        const std::size_t n_in = nd_size_t();
        const std::size_t ld = nd_size_t();
        if (keisan::matrix_free::detail::check_dg_operator_dims(
                n_out, n_in, ld
            ) == MatrixFreeCheckStatus::ok && n_out > 0 && n_in > 0) {
            sassert(ld >= n_in);
        }
        // Concrete overflow check for check_dg_operator_dims.
        sassert(keisan::matrix_free::detail::check_dg_operator_dims(
                    kMax, 2, kMax
                ) == MatrixFreeCheckStatus::overflow);

        const std::size_t lane = 4;
        const std::size_t active = nd_size_t();
        const std::size_t in_cap = nd_size_t();
        const std::size_t out_cap = nd_size_t();
        const std::size_t lf = nd_size_t();
        TensorAxisGeometry g{};
        std::size_t norm_axis = 0;
        std::size_t side = 0;
        if (keisan::matrix_free::detail::compute_face_trace_geometry_checked(
                3, lf, 3, 4, 5, norm_axis, side, g
            ) == MatrixFreeCheckStatus::ok) {
            sassert(lf < 6);
            sassert(norm_axis == lf / 2);
            sassert(side == (lf & std::size_t{1}));
            sassert(g.n_out == 1);
            if (keisan::matrix_free::detail::check_dg_batch_contract_args(
                    g, in_cap, out_cap, lane, active, g.n_in
                ) == MatrixFreeCheckStatus::ok) {
                sassert(active <= lane);
                sassert(in_cap >= g.in_dofs);
                sassert(out_cap >= g.out_dofs);
            }
        }
        // Out-of-range local face rejected for 2D/3D.
        sassert(keisan::matrix_free::detail::compute_face_trace_geometry_checked(
                    2, 4, 3, 3, 1, norm_axis, side, g
                ) == MatrixFreeCheckStatus::out_of_range);
        sassert(keisan::matrix_free::detail::compute_face_trace_geometry_checked(
                    3, 6, 3, 3, 3, norm_axis, side, g
                ) == MatrixFreeCheckStatus::out_of_range);

        // Linearized fiber offset check with constant extents (3, 4, 5) -> total = 60.
        const std::size_t o = nd_size_t();
        const std::size_t q = nd_size_t();
        const std::size_t inner_idx = nd_size_t();
        const std::size_t total_dofs = nd_size_t();
        std::size_t off = 0;
        if (keisan::matrix_free::detail::compute_dg_fiber_offset_checked(
                o, 5, q, 4, inner_idx, 3, total_dofs, off
            ) == MatrixFreeCheckStatus::ok) {
            sassert(o < 5 && q < 4 && inner_idx < 3);
            sassert(off == (o * 4 + q) * 3 + inner_idx);
            sassert(off < total_dofs);
            sassert(off < 60);
        }
    } else if (sel == 3) {
        // 4. Centrosymmetry leaf check validation (null, invalid ld, overflow, and value checks).
        const std::size_t n_out = nd_size_t();
        const std::size_t n_in = nd_size_t();
        const std::size_t ld = nd_size_t();
        const CentrosymmetryMode mode =
            nd_bool() ? CentrosymmetryMode::symmetric : CentrosymmetryMode::skew_symmetric;

        // Null pointer rejected when dims are non-empty.
        if (n_out > 0 && n_in > 0) {
            const MatrixFreeCheckStatus st_null =
                keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                    nullptr, n_out, n_in, ld, mode, 1e-12
                );
            sassert(st_null == MatrixFreeCheckStatus::null_pointer);
        } else {
            const MatrixFreeCheckStatus st_empty =
                keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                    nullptr, n_out, n_in, ld, mode, 1e-12
                );
            sassert(st_empty == MatrixFreeCheckStatus::ok);
        }

        // Invalid leading dimension / negative tolerance rejected.
        const double dummy[1] = {0.0};
        if (n_out > 0 && n_in > 0 && ld < n_in) {
            sassert(keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                        dummy, n_out, n_in, ld, mode, 1e-12
                    ) == MatrixFreeCheckStatus::invalid_dimension);
        }
        sassert(keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                    dummy, 1, 1, 1, mode, -1.0
                ) == MatrixFreeCheckStatus::invalid_dimension);

        // Overflowing stride rejected before any memory access.
        if (n_out >= 2 && n_in >= 1 && ld >= n_in) {
            std::size_t row_off = 0;
            if (!keisan::matrix_free::detail::mf_checked_mul(n_out - 1, ld, row_off)) {
                sassert(keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                            dummy, n_out, n_in, ld, mode, 1e-12
                        ) == MatrixFreeCheckStatus::overflow);
            }
        }

        // Concrete symmetric, skew-symmetric, and asymmetric operator acceptance/rejection.
        const double sym3[9] = {
            1.0, 2.0, 3.0,
            4.0, 5.0, 4.0,
            3.0, 2.0, 1.0
        };
        const double skew3[9] = {
            -1.5,  2.0, -0.5,
            -0.5,  0.0,  0.5,
             0.5, -2.0,  1.5
        };
        const double asym3[9] = {
            1.0, 2.0, 3.0,
            4.0, 5.0, 4.0,
            3.0, 2.0, 9.0
        };
        sassert(keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                    sym3, 3, 3, 3, CentrosymmetryMode::symmetric, 0.0
                ) == MatrixFreeCheckStatus::ok);
        sassert(keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                    sym3, 3, 3, 3, CentrosymmetryMode::skew_symmetric, 0.0
                ) == MatrixFreeCheckStatus::not_centrosymmetric);
        sassert(keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                    skew3, 3, 3, 3, CentrosymmetryMode::skew_symmetric, 0.0
                ) == MatrixFreeCheckStatus::ok);
        sassert(keisan::matrix_free::detail::check_even_odd_centrosymmetry<double>(
                    asym3, 3, 3, 3, CentrosymmetryMode::symmetric, 0.0
                ) == MatrixFreeCheckStatus::not_centrosymmetric);
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
