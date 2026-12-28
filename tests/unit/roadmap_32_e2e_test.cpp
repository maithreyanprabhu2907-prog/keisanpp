#include <gtest/gtest.h>

#include <keisan/keisan.hpp>

#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace {

using namespace keisan::ops;

TEST(Roadmap32E2ETest, StridedBroadcastExprToNoAliasAndContractNDZeroMalloc) {
    KEISAN_CONTRACT(
        "views.nd.strided_ops",
        "views.nd.broadcast_expr",
        "views.noalias.proxy",
        "tensor.contract_nd.reference",
        "roadmap32.e2e.composed"
    );

    // Source 3D tensor A with shape (4, 3, 2): A(i,j,k) = 10*i + 3*j + k + 1
    std::array<double, 24> a_buf{};
    for (std::size_t i = 0; i < 4; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t k = 0; k < 2; ++k) {
                a_buf[(i * 3 + j) * 2 + k] = static_cast<double>(10 * i + 3 * j + k + 1);
            }
        }
    }
    const keisan::TensorViewND<const double, 3> A(a_buf.data(), {4, 3, 2});

    // Slice axis 0 to [1, 3) -> shape (2, 3, 2), reverse axis 0 (negative stride),
    // then permute axes {2, 1, 0} -> shape (2, 3, 2) where view(k, j, i_rev) == A(2 - i_rev, j, k).
    const auto a_strided = A.slice(0, 1, 3).reverse(0).permute({2, 1, 0});
    EXPECT_EQ(a_strided.shape(), (std::array<std::size_t, 3>{2, 3, 2}));
    EXPECT_LT(a_strided.stride(2), 0);

    // 1D bias b (3,) and 2D scale s (2, 3) broadcast to (2, 3, 2) via unsqueeze + lazy expr.
    const std::array<double, 3> b_buf{0.5, -1.0, 2.5};
    const std::array<double, 6> s_buf{2.0, -0.5, 1.5, 3.0, 0.25, -2.0};
    const keisan::TensorViewND<const double, 1> b_view(b_buf.data(), {3});
    const keisan::TensorViewND<const double, 2> s_view(s_buf.data(), {2, 3});
    const auto b_bc = b_view.unsqueeze(1); // shape (3, 1) -> broadcasts across (2, 3, 2)
    const auto s_bc = s_view.unsqueeze(2); // shape (2, 3, 1) -> broadcasts across (2, 3, 2)

    std::array<double, 12> c_noalias{};
    std::array<double, 12> c_checked{};
    keisan::TensorViewND<double, 3> C_na(c_noalias.data(), {2, 3, 2});
    keisan::TensorViewND<double, 3> C_ck(c_checked.data(), {2, 3, 2});

    // Independent scalar reference for C(k, j, i_rev) = A(2 - i_rev, j, k) * s(k, j) + b(j)
    std::array<double, 12> c_ref{};
    for (std::size_t k = 0; k < 2; ++k) {
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t i_rev = 0; i_rev < 2; ++i_rev) {
                const std::size_t i_src = 2 - i_rev;
                const double a_val = static_cast<double>(10 * i_src + 3 * j + k + 1);
                c_ref[(k * 3 + j) * 2 + i_rev] = a_val * s_buf[k * 3 + j] + b_buf[j];
            }
        }
    }

    // Contraction operand W with shape (3, 2): contract C(k, j, i_rev) with W(j, m) -> out(k, i_rev, m)
    const std::array<double, 6> w_buf{1.0, -2.0, 0.5, 3.0, -1.5, 2.0};
    const std::array<std::size_t, 2> w_shape{3, 2};
    const std::array<std::ptrdiff_t, 2> w_strides{2, 1};
    const keisan::DynTensorView<const double> W_dyn(w_buf.data(), w_shape, w_strides);
    std::array<double, 8> out_buf{};
    const std::array<std::size_t, 3> out_shape{2, 2, 2};
    const std::array<std::ptrdiff_t, 3> out_strides{4, 2, 1};
    keisan::DynTensorView<double> Out_dyn(out_buf.data(), out_shape, out_strides);
    std::array<double, 8> out_ref{};
    for (std::size_t k = 0; k < 2; ++k) {
        for (std::size_t i_rev = 0; i_rev < 2; ++i_rev) {
            for (std::size_t m = 0; m < 2; ++m) {
                double acc = 0.0;
                for (std::size_t j = 0; j < 3; ++j) {
                    acc += c_ref[(k * 3 + j) * 2 + i_rev] * w_buf[j * 2 + m];
                }
                out_ref[(k * 2 + i_rev) * 2 + m] = acc;
            }
        }
    }

    // Overlap self-assign workspace on a separate copy
    std::array<double, 12> ov_buf = c_ref;
    keisan::TensorViewND<double, 3> ov_dst(ov_buf.data(), {2, 3, 2});
    const auto ov_src = ov_dst.reverse(0).reverse(2);
    std::array<double, 12> ov_ref{};
    for (std::size_t k = 0; k < 2; ++k) {
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t i_rev = 0; i_rev < 2; ++i_rev) {
                ov_ref[(k * 3 + j) * 2 + i_rev] = c_ref[((1 - k) * 3 + j) * 2 + (1 - i_rev)] + 1.0;
            }
        }
    }

    // DynTensorView direct assign with reversed stride and partial overlap
    std::array<double, 12> dyn_buf = c_ref;
    std::array<double, 12> dyn_dst_buf{};
    const std::array<std::size_t, 3> dyn_shape{2, 3, 2};
    const std::array<std::ptrdiff_t, 3> dyn_strides{6, 2, 1};
    std::array<std::size_t, 3> dyn_rev_shape{};
    std::array<std::ptrdiff_t, 3> dyn_rev_strides{};
    keisan::DynTensorView<double> dyn_src(dyn_buf.data(), dyn_shape, dyn_strides);
    keisan::DynTensorView<double> dyn_rev = dyn_src.reverse(1, dyn_rev_shape, dyn_rev_strides);
    keisan::DynTensorView<double> dyn_dst(dyn_dst_buf.data(), dyn_shape, dyn_strides);
    std::array<double, 12> dyn_ov_buf = c_ref;
    std::array<std::size_t, 3> dyn_ov_rev_shape{};
    std::array<std::ptrdiff_t, 3> dyn_ov_rev_strides{};
    keisan::DynTensorView<double> dyn_ov_dst(dyn_ov_buf.data(), dyn_shape, dyn_strides);
    keisan::DynTensorView<const double> dyn_ov_src = dyn_ov_dst.reverse(1, dyn_ov_rev_shape, dyn_ov_rev_strides);

    // Explicit view_as_nd() interop from MatrixView
    std::array<double, 6> mv_buf{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    const keisan::MatrixView<const double> mv(mv_buf.data(), 2, 3);
    const auto mv_nd = mv.view_as_nd();
    std::array<double, 6> mv_out_buf{};
    keisan::TensorViewND<double, 2> mv_out(mv_out_buf.data(), {2, 3});

    // Execute hot pipeline under strict zero-malloc guard
    {
        ZeroMallocGuard guard("Roadmap32E2E.StridedBroadcastExpr");

        const auto expr = keisan::fma(a_strided, s_bc, b_bc);
        keisan::noalias(C_na) <<= expr;
        keisan::assign(C_ck, expr);

        const keisan::DynTensorView<const double> C_dyn(C_na.data(), dyn_shape, dyn_strides);
        const std::array<std::size_t, 1> axes_a{1};
        const std::array<std::size_t, 1> axes_b{0};
        keisan::contract_nd<double>(C_dyn, W_dyn, keisan::noalias(Out_dyn), axes_a, axes_b);

        // Checked partial-overlap self-assignment via stack scratch
        ov_dst <<= ov_src + 1.0;

        // DynTensorView direct assign (disjoint + partial overlap)
        dyn_dst <<= dyn_rev;
        keisan::assign(dyn_ov_dst, dyn_ov_src);

        // MatrixView -> TensorViewND explicit conversion into lazy N-D noalias assign
        keisan::noalias(mv_out) <<= mv_nd * 2.0 + s_view;
    }

    for (std::size_t i = 0; i < 12; ++i) {
        EXPECT_NEAR(c_noalias[i], c_ref[i], 1e-12);
        EXPECT_NEAR(c_checked[i], c_ref[i], 1e-12);
        EXPECT_NEAR(ov_buf[i], ov_ref[i], 1e-12);
    }
    for (std::size_t i = 0; i < 8; ++i) {
        EXPECT_NEAR(out_buf[i], out_ref[i], 1e-12);
    }
    for (std::size_t k = 0; k < 2; ++k) {
        for (std::size_t j = 0; j < 3; ++j) {
            for (std::size_t i_rev = 0; i_rev < 2; ++i_rev) {
                const double expected_rev = c_ref[(k * 3 + (2 - j)) * 2 + i_rev];
                EXPECT_DOUBLE_EQ(dyn_dst_buf[(k * 3 + j) * 2 + i_rev], expected_rev);
                EXPECT_DOUBLE_EQ(dyn_ov_buf[(k * 3 + j) * 2 + i_rev], expected_rev);
            }
        }
    }
    for (std::size_t i = 0; i < 6; ++i) {
        EXPECT_NEAR(mv_out_buf[i], mv_buf[i] * 2.0 + s_buf[i], 1e-12);
    }
}

TEST(Roadmap32E2ETest, StructuredViewsRealComposedPipelineAndStatuses) {
    KEISAN_CONTRACT(
        "views.diagonal",
        "views.diagonal.solve",
        "views.self_adjoint",
        "views.triangular",
        "views.triangular.matvec",
        "views.triangular.solve",
        "views.triangular.to_dense",
        "views.triangular.product",
        "roadmap32.e2e.composed"
    );

    constexpr std::size_t N = 4;
    const double poison = std::numeric_limits<double>::quiet_NaN();

    // Symmetric matrix S stored in Lower triangle; strictly upper triangle poisoned with NaN.
    // Mathematical S = [[4, 1, -1, 0], [1, 5, 2, -1], [-1, 2, 6, 1], [0, -1, 1, 3]]
    std::array<double, N * N> s_raw{
        4.0,  poison, poison, poison,
        1.0,  5.0,    poison, poison,
        -1.0, 2.0,    6.0,    poison,
        0.0,  -1.0,   1.0,    3.0
    };
    const keisan::MatrixView<const double> s_mat(s_raw.data(), N, N);
    const keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower, false> S(s_mat);

    // Lower triangular matrix L; strictly upper triangle poisoned with NaN.
    std::array<double, N * N> l_raw{
        2.0,  poison, poison, poison,
        -1.0, 4.0,    poison, poison,
        0.5,  1.0,    2.0,    poison,
        1.5,  -0.5,   1.0,    5.0
    };
    const keisan::MatrixView<const double> l_mat(l_raw.data(), N, N);
    const keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower> L(l_mat);

    // UnitUpper triangular U; diagonal AND strictly lower poisoned with NaN.
    std::array<double, N * N> u_raw{
        poison, 1.0,    -2.0,   0.5,
        poison, poison, 3.0,    -1.0,
        poison, poison, poison, 2.0,
        poison, poison, poison, poison
    };
    const keisan::MatrixView<const double> u_mat(u_raw.data(), N, N);
    const keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::UnitUpper> U(u_mat);

    // Diagonal matrix D = diag(2, -4, 5, 0.5)
    const std::array<double, N> d_raw{2.0, -4.0, 5.0, 0.5};
    const keisan::DiagonalView<const double> D(d_raw.data(), N);

    // Input vector x
    const std::array<double, N> x_in{1.0, -2.0, 3.0, -1.0};
    std::array<double, N> sx{};
    std::array<double, N> dsx{};
    std::array<double, N> z{};
    std::array<double, N> y_final{};
    std::array<double, N> check_sx{};

    // Dense round-trips and structured products
    std::array<double, N * N> s_dense_buf{};
    std::array<double, N * N> l_dense_buf{};
    std::array<double, N * N> u_dense_buf{};
    std::array<double, N * N> d_dense_buf{};
    std::array<double, N * N> ds_buf{};
    std::array<double, N * N> s_d_buf{};
    std::array<double, N * N> ls_buf{};
    keisan::MatrixView<double> S_dense(s_dense_buf.data(), N, N);
    keisan::MatrixView<double> L_dense(l_dense_buf.data(), N, N);
    keisan::MatrixView<double> U_dense(u_dense_buf.data(), N, N);
    keisan::MatrixView<double> D_dense(d_dense_buf.data(), N, N);
    keisan::MatrixView<double> DS(ds_buf.data(), N, N);
    keisan::MatrixView<double> SD(s_d_buf.data(), N, N);
    keisan::MatrixView<double> LS(ls_buf.data(), N, N);

    keisan::StructuredSolveStatus st_tri = keisan::StructuredSolveStatus::singular;
    keisan::StructuredSolveStatus st_diag = keisan::StructuredSolveStatus::singular;

    {
        ZeroMallocGuard guard("Roadmap32E2E.StructuredViewsReal");

        // to_dense round-trips (must ignore poisoned entries completely)
        keisan::to_dense(S, keisan::noalias(S_dense));
        keisan::to_dense(L, keisan::noalias(L_dense));
        keisan::to_dense(U, keisan::noalias(U_dense));
        keisan::to_dense(D, keisan::noalias(D_dense));

        // D * S_dense, S_dense * D, and L * S_dense
        keisan::diagonal_left_scale(D, S_dense, keisan::noalias(DS));
        keisan::diagonal_right_scale(S_dense, D, keisan::noalias(SD));
        keisan::triangular_product(L, S_dense, keisan::noalias(LS));

        // Composed pipeline: y_final = D^{-1} * L^{-1} * (S * x)
        keisan::matvec(S, std::span<const double>(x_in), keisan::noalias(sx));
        keisan::matvec(D, std::span<const double>(sx), keisan::noalias(dsx));
        st_tri = keisan::triangular_solve(L, std::span<const double>(sx), keisan::noalias(z));
        st_diag = keisan::diagonal_solve(D, std::span<const double>(z), keisan::noalias(y_final));

        // Verify round-trip: L * (D * y_final) == S * x
        std::array<double, N> dy{};
        keisan::matvec(D, std::span<const double>(y_final), keisan::noalias(dy));
        keisan::matvec(L, std::span<const double>(dy), keisan::noalias(check_sx));
    }

    EXPECT_EQ(st_tri, keisan::StructuredSolveStatus::ok);
    EXPECT_EQ(st_diag, keisan::StructuredSolveStatus::ok);

    // Check independent dense S * x:
    // row0: 4*1 + 1*(-2) + (-1)*3 + 0*(-1) = -1
    // row1: 1*1 + 5*(-2) + 2*3 + (-1)*(-1) = -2
    // row2: (-1)*1 + 2*(-2) + 6*3 + 1*(-1) = 12
    // row3: 0*1 + (-1)*(-2) + 1*3 + 3*(-1) = 2
    const std::array<double, N> sx_ref{-1.0, -2.0, 12.0, 2.0};
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(sx[i], sx_ref[i], 1e-12);
        EXPECT_NEAR(dsx[i], d_raw[i] * sx_ref[i], 1e-12);
        EXPECT_NEAR(check_sx[i], sx_ref[i], 1e-12);
    }

    // Check no NaNs leaked into any dense round-trip or product
    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t c = 0; c < N; ++c) {
            const std::size_t idx = r * N + c;
            EXPECT_TRUE(std::isfinite(s_dense_buf[idx]));
            EXPECT_TRUE(std::isfinite(l_dense_buf[idx]));
            EXPECT_TRUE(std::isfinite(u_dense_buf[idx]));
            EXPECT_TRUE(std::isfinite(d_dense_buf[idx]));
            EXPECT_DOUBLE_EQ(s_dense_buf[idx], s_dense_buf[c * N + r]);
            EXPECT_NEAR(ds_buf[idx], d_raw[r] * s_dense_buf[idx], 1e-12);
            EXPECT_NEAR(s_d_buf[idx], s_dense_buf[idx] * d_raw[c], 1e-12);
            if (r == c) {
                EXPECT_DOUBLE_EQ(u_dense_buf[idx], 1.0);
                EXPECT_DOUBLE_EQ(d_dense_buf[idx], d_raw[r]);
            } else {
                EXPECT_DOUBLE_EQ(d_dense_buf[idx], 0.0);
                if (r > c) {
                    EXPECT_DOUBLE_EQ(u_dense_buf[idx], 0.0);
                }
                if (r < c) {
                    EXPECT_DOUBLE_EQ(l_dense_buf[idx], 0.0);
                }
            }
            double ls_ref = 0.0;
            for (std::size_t k = 0; k < N; ++k) {
                ls_ref += l_dense_buf[r * N + k] * s_dense_buf[k * N + c];
            }
            EXPECT_NEAR(ls_buf[idx], ls_ref, 1e-12);
        }
    }

    // Failing statuses leave output completely untouched
    const std::array<double, N> sentinel{77.0, -88.0, 99.0, -111.0};
    {
        std::array<double, N * N> l_sing_raw = l_raw;
        l_sing_raw[2 * N + 2] = 0.0;
        const keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower> L_sing(
            keisan::MatrixView<const double>(l_sing_raw.data(), N, N)
        );
        std::array<double, N> out = sentinel;
        EXPECT_EQ(
            keisan::triangular_solve(L_sing, std::span<const double>(sx_ref), std::span<double>(out)),
            keisan::StructuredSolveStatus::singular
        );
        EXPECT_EQ(out, sentinel);

        // Non-finite takes precedence over singular
        std::array<double, N * N> l_nf_raw = l_sing_raw;
        l_nf_raw[3 * N + 3] = std::numeric_limits<double>::quiet_NaN();
        const keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower> L_nf(
            keisan::MatrixView<const double>(l_nf_raw.data(), N, N)
        );
        EXPECT_EQ(
            keisan::triangular_solve(L_nf, std::span<const double>(sx_ref), std::span<double>(out)),
            keisan::StructuredSolveStatus::non_finite
        );
        EXPECT_EQ(out, sentinel);
    }
    {
        const std::array<double, N> d_sing_raw{2.0, 0.0, 5.0, 1.0};
        const keisan::DiagonalView<const double> D_sing(d_sing_raw.data(), N);
        std::array<double, N> out = sentinel;
        EXPECT_EQ(
            keisan::diagonal_solve(D_sing, std::span<const double>(sx_ref), std::span<double>(out)),
            keisan::StructuredSolveStatus::singular
        );
        EXPECT_EQ(out, sentinel);

        const std::array<double, N> d_nf_raw{2.0, 0.0, std::numeric_limits<double>::infinity(), 1.0};
        const keisan::DiagonalView<const double> D_nf(d_nf_raw.data(), N);
        EXPECT_EQ(
            keisan::diagonal_solve(D_nf, std::span<const double>(sx_ref), std::span<double>(out)),
            keisan::StructuredSolveStatus::non_finite
        );
        EXPECT_EQ(out, sentinel);
    }
}

TEST(Roadmap32E2ETest, ComplexHermitianStructuredPipelineZeroMalloc) {
    KEISAN_CONTRACT("views.self_adjoint", "views.triangular.solve", "views.diagonal.solve", "roadmap32.e2e.composed");

    using cd = std::complex<double>;
    constexpr std::size_t N = 2;
    const cd poison(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());

    // Hermitian lower view: H = [[3, 1-2i], [1+2i, 5]] (diagonal imag part 9.0 must be projected to 0!)
    std::array<cd, N * N> h_raw{
        cd(3.0, 9.0), poison,
        cd(1.0, 2.0), cd(5.0, -7.0)
    };
    const keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower, true> H(
        keisan::MatrixView<const cd>(h_raw.data(), N, N)
    );

    const std::array<cd, N> x{cd(1.0, 1.0), cd(2.0, -1.0)};
    std::array<cd, N> hx{};
    std::array<cd, N * N> h_dense_buf{};
    keisan::MatrixView<cd> H_dense(h_dense_buf.data(), N, N);

    // Independent H * x:
    // row0: 3*(1+i) + (1-2i)*(2-i) = (3+3i) + (2-i-4i-2) = 3 - 2i
    // row1: (1+2i)*(1+i) + 5*(2-i) = (-1+3i) + (10-5i) = 9 - 2i
    const std::array<cd, N> hx_ref{cd(3.0, -2.0), cd(9.0, -2.0)};

    // Complex lower triangular solve with ConjTrans: L = [[2, poison], [1+i, 4]]
    std::array<cd, N * N> l_raw{
        cd(2.0, 0.0), poison,
        cd(1.0, 1.0), cd(4.0, 0.0)
    };
    const keisan::TriangularView<keisan::MatrixView<const cd>, keisan::TriangularMode::Lower> L(
        keisan::MatrixView<const cd>(l_raw.data(), N, N)
    );
    std::array<cd, N> sol{};
    keisan::StructuredSolveStatus st = keisan::StructuredSolveStatus::singular;

    {
        ZeroMallocGuard guard("Roadmap32E2E.ComplexHermitian");
        keisan::to_dense(H, keisan::noalias(H_dense));
        keisan::matvec(H, std::span<const cd>(x), keisan::noalias(hx));
        st = keisan::triangular_solve<keisan::TriangularOp::ConjTranspose>(
            L, std::span<const cd>(hx), keisan::noalias(sol)
        );
    }

    EXPECT_EQ(st, keisan::StructuredSolveStatus::ok);
    EXPECT_DOUBLE_EQ(h_dense_buf[0].real(), 3.0);
    EXPECT_DOUBLE_EQ(h_dense_buf[0].imag(), 0.0);
    EXPECT_DOUBLE_EQ(h_dense_buf[3].real(), 5.0);
    EXPECT_DOUBLE_EQ(h_dense_buf[3].imag(), 0.0);
    EXPECT_DOUBLE_EQ(h_dense_buf[1].real(), 1.0);
    EXPECT_DOUBLE_EQ(h_dense_buf[1].imag(), -2.0);
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_NEAR(hx[i].real(), hx_ref[i].real(), 1e-12);
        EXPECT_NEAR(hx[i].imag(), hx_ref[i].imag(), 1e-12);
    }

    // Verify L^H * sol == hx_ref: L^H = [[2, 1-i], [0, 4]]
    const cd check0 = cd(2.0, 0.0) * sol[0] + cd(1.0, -1.0) * sol[1];
    const cd check1 = cd(4.0, 0.0) * sol[1];
    EXPECT_NEAR(check0.real(), hx_ref[0].real(), 1e-12);
    EXPECT_NEAR(check0.imag(), hx_ref[0].imag(), 1e-12);
    EXPECT_NEAR(check1.real(), hx_ref[1].real(), 1e-12);
    EXPECT_NEAR(check1.imag(), hx_ref[1].imag(), 1e-12);
}

} // namespace
