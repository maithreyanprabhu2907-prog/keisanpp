#include "support/contract.hpp"
#include "support/tolerance.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/sparse.hpp>

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using keisan::BlockJacobiPreconditioner;
using keisan::CsrMatrix;
using keisan::CsrMatrixView;
using keisan::Ilu0Preconditioner;
using keisan::JacobiPreconditioner;
using keisan::KrylovResult;
using keisan::KrylovStatus;
using keisan::PreconditionerStatus;
using keisan::aligned_vector;
using keisan::bicgstab_preconditioned_scratch_size;
using keisan::bicgstab_scratch_size;
using keisan::bicgstab_solve;
using keisan::cg_preconditioned_scratch_size;
using keisan::cg_scratch_size;
using keisan::cg_solve;
using keisan::gmres_preconditioned_scratch_size;
using keisan::gmres_scratch_size;
using keisan::gmres_solve;
using keisan::spmv;
using ::ZeroMallocGuard;

// 1D Poisson tridiagonal SPD matrix (n x n).
template<typename T>
CsrMatrix<T> make_tridiag_spd(std::size_t n) {
    aligned_vector<std::size_t> rp(n + 1, 0);
    aligned_vector<std::size_t> ci;
    aligned_vector<T> val;
    for (std::size_t r = 0; r < n; ++r) {
        if (r > 0) {
            ci.push_back(r - 1);
            val.push_back(T{-1});
        }
        ci.push_back(r);
        val.push_back(T{4});
        if (r + 1 < n) {
            ci.push_back(r + 1);
            val.push_back(T{-1});
        }
        rp[r + 1] = ci.size();
    }
    return CsrMatrix<T>(n, n, std::move(rp), std::move(ci), std::move(val));
}

template<typename T>
CsrMatrix<T> make_nonsym(std::size_t n) {
    aligned_vector<std::size_t> rp(n + 1, 0);
    aligned_vector<std::size_t> ci;
    aligned_vector<T> val;
    for (std::size_t r = 0; r < n; ++r) {
        if (r > 0) {
            ci.push_back(r - 1);
            val.push_back(T{-0.5});
        }
        ci.push_back(r);
        val.push_back(T{4});
        if (r + 1 < n) {
            ci.push_back(r + 1);
            val.push_back(T{-1.5});
        }
        rp[r + 1] = ci.size();
    }
    return CsrMatrix<T>(n, n, std::move(rp), std::move(ci), std::move(val));
}

template<typename T>
T residual_norm(const CsrMatrix<T>& A, std::span<const T> x, std::span<const T> b) {
    std::vector<T> ax(A.rows(), T{0});
    spmv(A.view(), x, std::span<T>(ax));
    double s = 0.0;
    for (std::size_t i = 0; i < A.rows(); ++i) {
        const double d = static_cast<double>(ax[i] - b[i]);
        s += d * d;
    }
    return static_cast<T>(std::sqrt(s));
}

} // namespace

TEST(SparseContract, CsrConstructionAndViews) {
    KEISAN_CONTRACT("sparse.csr.construction", "sparse.csr.views");

    const std::array<double, 9> dense{
        4.0, -1.0, 0.0,
        -1.0, 4.0, -1.0,
        0.0, -1.0, 4.0
    };
    const auto A = CsrMatrix<double>::from_dense(dense.data(), 3, 3);
    EXPECT_EQ(A.rows(), 3u);
    EXPECT_EQ(A.cols(), 3u);
    EXPECT_EQ(A.nnz(), 7u);

    const auto v = A.view();
    EXPECT_EQ(v.rows(), 3u);
    EXPECT_EQ(v.cols(), 3u);
    EXPECT_EQ(v.nnz(), 7u);

    // Regression (prev BUG-3): signed INT_MIN with positive drop_tol must not hit signed overflow UB.
    const std::array<int, 4> idense{std::numeric_limits<int>::min(), 0, 1, -2};
    const auto iA = CsrMatrix<int>::from_dense(idense.data(), 2, 2, 10);
    EXPECT_EQ(iA.nnz(), 1u);
}

TEST(SparseContract, SpmvReferenceAndOverloads) {
    KEISAN_CONTRACT("sparse.spmv.reference", "sparse.spmv.overloads");

    const auto A = make_tridiag_spd<double>(6);
    const std::array<double, 6> x{1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
    std::array<double, 6> y1{}, y2{};
    // Warm up OpenMP runtime once before zero-malloc measurement.
    spmv(A.view(), std::span<const double>(x), std::span<double>(y1));
    {
        ZeroMallocGuard guard("sparse_spmv");
        spmv(A.view(), std::span<const double>(x), std::span<double>(y1));
        spmv(A, std::span<const double>(x), std::span<double>(y2));
    }
    EXPECT_DOUBLE_EQ(y1[0], 2.0);
    EXPECT_DOUBLE_EQ(y1[1], 4.0);
    EXPECT_DOUBLE_EQ(y1[5], 19.0);
    for (std::size_t i = 0; i < 6; ++i) EXPECT_DOUBLE_EQ(y1[i], y2[i]);
}

TEST(SparseContract, PreconditionerContractsAndStatus) {
    KEISAN_CONTRACT(
        "sparse.preconditioner.jacobi",
        "sparse.preconditioner.block_jacobi",
        "sparse.preconditioner.ilu0",
        "sparse.preconditioner.contracts",
        "sparse.preconditioner.status"
    );

    const auto A = make_tridiag_spd<double>(6);
    std::array<double, 6> in{1, 2, 3, 4, 5, 6}, out{};

    JacobiPreconditioner<double> jac;
    EXPECT_EQ(jac.status(), PreconditionerStatus::uninitialized);
    jac.setup(A);
    EXPECT_EQ(jac.status(), PreconditionerStatus::ok);
    {
        ZeroMallocGuard guard("jacobi_apply");
        jac.apply(std::span<const double>(in), std::span<double>(out));
    }
    for (std::size_t i = 0; i < 6; ++i) EXPECT_DOUBLE_EQ(out[i], in[i] * 0.25);

    BlockJacobiPreconditioner<double> bjac;
    EXPECT_EQ(bjac.status(), PreconditionerStatus::uninitialized);
    bjac.setup(A, 2);
    EXPECT_EQ(bjac.status(), PreconditionerStatus::ok);
    bjac.apply(std::span<const double>(in), std::span<double>(out));
    for (double v : out) EXPECT_TRUE(std::isfinite(v));

    // Singular diagonal triggers PreconditionerStatus::singular and recovers after valid setup.
    const std::array<double, 4> sing_dense{0.0, 0.0, 0.0, 2.0};
    const auto sing = CsrMatrix<double>::from_dense(sing_dense.data(), 2, 2);
    jac.setup(sing);
    EXPECT_EQ(jac.status(), PreconditionerStatus::singular);
    bjac.setup(sing, 2);
    EXPECT_EQ(bjac.status(), PreconditionerStatus::singular);
    jac.setup(A);
    EXPECT_EQ(jac.status(), PreconditionerStatus::ok);

    // Non-finite diagonal triggers PreconditionerStatus::non_finite.
    const std::array<double, 4> nf_dense{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 2.0};
    const auto nf = CsrMatrix<double>::from_dense(nf_dense.data(), 2, 2);
    jac.setup(nf);
    EXPECT_EQ(jac.status(), PreconditionerStatus::non_finite);

    // BlockJacobi subnormal diagonal must not silently yield inf inverse.
    const std::array<double, 4> sub_dense{std::numeric_limits<double>::denorm_min(), 0.0, 0.0, 1.0};
    const auto sub = CsrMatrix<double>::from_dense(sub_dense.data(), 2, 2);
    bjac.setup(sub, 1);
    EXPECT_NE(bjac.status(), PreconditionerStatus::ok);

    // ILU0 lifecycle: uninitialized -> analyze/factorize -> ok -> stale pattern rejection -> recover.
    Ilu0Preconditioner<double> ilu;
    EXPECT_EQ(ilu.status(), PreconditionerStatus::uninitialized);
    ilu.analyze(A);
    ilu.factorize(A);
    EXPECT_EQ(ilu.status(), PreconditionerStatus::ok);
    ilu.apply(std::span<const double>(in), std::span<double>(out));
    for (double v : out) EXPECT_TRUE(std::isfinite(v));

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    const auto B = make_tridiag_spd<double>(4);
    EXPECT_THROW(ilu.factorize(B), std::invalid_argument);

    // Same dimensions and nnz as A, different sparsity pattern (stale pattern).
    auto rp_diff = aligned_vector<std::size_t>(A.row_ptr().begin(), A.row_ptr().end());
    auto ci_diff = aligned_vector<std::size_t>(A.col_idx().begin(), A.col_idx().end());
    auto val_diff = aligned_vector<double>(A.values().begin(), A.values().end());
    ci_diff[1] = 2; // row 0: swap off-diag column 1 -> 2 (still sorted, same nnz).
    const CsrMatrix<double> A_stale(A.rows(), A.cols(), std::move(rp_diff), std::move(ci_diff), std::move(val_diff));
    EXPECT_THROW(ilu.factorize(A_stale), std::invalid_argument);
#endif
    ilu.setup(A);
    EXPECT_EQ(ilu.status(), PreconditionerStatus::ok);
}

TEST(SparseContract, KrylovSolversAccuracyAndOverloads) {
    KEISAN_CONTRACT(
        "sparse.solver.accuracy",
        "sparse.solver.cg_accuracy",
        "sparse.solver.gmres_accuracy",
        "sparse.solver.bicgstab_accuracy",
        "sparse.solver.overloads",
        "sparse.solver.staging",
        "sparse.batched_soa.singularity"
    );

    constexpr std::size_t n = 8;
    const auto A = make_tridiag_spd<double>(n);
    const auto M = make_nonsym<double>(n);
    std::array<double, n> b{1, 2, 3, 4, 5, 6, 7, 8};

    {
        std::array<double, n> x{};
        std::vector<double> scratch(cg_scratch_size(n));
        KrylovResult<double> r{};
        {
            ZeroMallocGuard guard("cg_solve");
            r = cg_solve(A.view(), std::span<const double>(b), std::span<double>(x), std::span<double>(scratch), 1e-10, 100);
        }
        EXPECT_TRUE(r.converged);
        EXPECT_EQ(r.status, KrylovStatus::converged);
        EXPECT_LT(residual_norm(A, std::span<const double>(x), std::span<const double>(b)), 1e-9);

        JacobiPreconditioner<double> jac(A);
        std::vector<double> pscratch(cg_preconditioned_scratch_size(n));
        x.fill(0.0);
        r = cg_solve(A.view(), std::span<const double>(b), std::span<double>(x), std::span<double>(pscratch), jac, 1e-10, 100);
        EXPECT_TRUE(r.converged);
        EXPECT_LT(residual_norm(A, std::span<const double>(x), std::span<const double>(b)), 1e-9);
    }

    {
        std::array<double, n> x{};
        std::vector<double> scratch(gmres_scratch_size(n, 10));
        KrylovResult<double> r{};
        {
            ZeroMallocGuard guard("gmres_solve");
            r = gmres_solve(M.view(), std::span<const double>(b), std::span<double>(x), std::span<double>(scratch), 10, 1e-10, 100);
        }
        EXPECT_TRUE(r.converged);
        EXPECT_EQ(r.status, KrylovStatus::converged);
        EXPECT_LT(residual_norm(M, std::span<const double>(x), std::span<const double>(b)), 1e-9);

        JacobiPreconditioner<double> jac(M);
        std::vector<double> pscratch(gmres_preconditioned_scratch_size(n, 10));
        x.fill(0.0);
        r = gmres_solve(M.view(), std::span<const double>(b), std::span<double>(x), std::span<double>(pscratch), jac, 10, 1e-10, 100);
        EXPECT_TRUE(r.converged);
    }

    {
        std::array<double, n> x{};
        std::vector<double> scratch(bicgstab_scratch_size(n));
        KrylovResult<double> r{};
        {
            ZeroMallocGuard guard("bicgstab_solve");
            r = bicgstab_solve(M.view(), std::span<const double>(b), std::span<double>(x), std::span<double>(scratch), 1e-10, 100);
        }
        EXPECT_TRUE(r.converged);
        EXPECT_EQ(r.status, KrylovStatus::converged);
        EXPECT_LT(residual_norm(M, std::span<const double>(x), std::span<const double>(b)), 1e-9);

        JacobiPreconditioner<double> jac(M);
        std::vector<double> pscratch(bicgstab_preconditioned_scratch_size(n));
        x.fill(0.0);
        r = bicgstab_solve(M.view(), std::span<const double>(b), std::span<double>(x), std::span<double>(pscratch), jac, 1e-10, 100);
        EXPECT_TRUE(r.converged);
    }
}

TEST(SparseContract, RecoveryAndNonFinite) {
    KEISAN_CONTRACT("sparse.solver.recovery", "sparse.solver.non_finite_recovery");

    // Regression (prev BUG-2): zero matrix with non-zero RHS must report
    // breakdown (not converged) and observer must never see a fake 0 residual.
    aligned_vector<std::size_t> rp{0, 0, 0};
    aligned_vector<std::size_t> ci;
    aligned_vector<double> val;
    const CsrMatrix<double> Z(2, 2, std::move(rp), std::move(ci), std::move(val));
    const std::array<double, 2> b{1.0, 2.0};
    std::array<double, 2> x{0.0, 0.0};
    std::vector<double> scratch(gmres_scratch_size(2, 4));
    bool saw_zero_observer_res = false;
    auto observer = [&](std::size_t, double res) {
        if (res == 0.0) saw_zero_observer_res = true;
    };
    const auto zr = gmres_solve(Z.view(), std::span<const double>(b), std::span<double>(x), std::span<double>(scratch), observer, 4, 1e-10, 20);
    EXPECT_FALSE(zr.converged);
    EXPECT_EQ(zr.status, KrylovStatus::breakdown);
    EXPECT_FALSE(saw_zero_observer_res);
    EXPECT_GT(zr.residual_norm, 0.0);

    // Regression (prev BUG-1): subnormal well-conditioned system in GMRES must
    // not overflow 1/beta or 1/h_next to inf and return non_finite.
    const double dm = std::numeric_limits<double>::denorm_min();
    const std::array<double, 4> sub_dense{dm, 0.0, 0.0, dm};
    const auto S = CsrMatrix<double>::from_dense(sub_dense.data(), 2, 2);
    const std::array<double, 2> sb{dm, dm};
    x.fill(0.0);
    const auto sr = gmres_solve(S.view(), std::span<const double>(sb), std::span<double>(x), std::span<double>(scratch), 4, 1e-10, 10);
    EXPECT_NE(sr.status, KrylovStatus::non_finite);
    EXPECT_TRUE(std::isfinite(sr.residual_norm));
    EXPECT_TRUE(std::isfinite(x[0]) && std::isfinite(x[1]));

    // Non-finite RHS produces non_finite status in CG, GMRES, BiCGSTAB.
    const auto A = make_tridiag_spd<double>(3);
    const std::array<double, 3> nfb{1.0, std::numeric_limits<double>::quiet_NaN(), 3.0};
    std::array<double, 3> x3{};
    std::vector<double> cg_sc(cg_scratch_size(3));
    const auto rc = cg_solve(A.view(), std::span<const double>(nfb), std::span<double>(x3), std::span<double>(cg_sc), 1e-10, 10);
    EXPECT_FALSE(rc.converged);
    EXPECT_EQ(rc.status, KrylovStatus::non_finite);

    std::vector<double> bi_sc(bicgstab_scratch_size(3));
    const auto rb = bicgstab_solve(A.view(), std::span<const double>(nfb), std::span<double>(x3), std::span<double>(bi_sc), 1e-10, 10);
    EXPECT_FALSE(rb.converged);
    EXPECT_EQ(rb.status, KrylovStatus::non_finite);

    // Regression (prev BUG-4): complex CG with non-finite entry must report non_finite, not breakdown/converged.
    const auto cA = make_tridiag_spd<std::complex<double>>(2);
    const std::array<std::complex<double>, 2> cb{
        std::complex<double>{std::numeric_limits<double>::quiet_NaN(), 0.0},
        std::complex<double>{1.0, 0.0}
    };
    std::array<std::complex<double>, 2> cx{};
    std::vector<std::complex<double>> csc(cg_scratch_size(2));
    const auto crc = cg_solve(cA.view(), std::span<const std::complex<double>>(cb), std::span<std::complex<double>>(cx), std::span<std::complex<double>>(csc), 1e-10, 10);
    EXPECT_FALSE(crc.converged);
    EXPECT_EQ(crc.status, KrylovStatus::non_finite);
}

TEST(SparseContract, ValidationMetadataIndicesAliasingAndOverflow) {
    KEISAN_CONTRACT(
        "sparse.validation.csr_metadata",
        "sparse.validation.csr_indices",
        "sparse.validation.aliasing",
        "sparse.solver.aliasing",
        "sparse.validation.checked_sizes",
        "sparse.validation.overflow"
    );

    // Regression (prev BUG-5): scratch-size helpers are NOT noexcept and throw on overflow.
    static_assert(!noexcept(cg_scratch_size(std::size_t{1})));
    static_assert(!noexcept(gmres_scratch_size(std::size_t{1}, std::size_t{1})));
    static_assert(!noexcept(bicgstab_scratch_size(std::size_t{1})));

#if !defined(KEISAN_NO_EXCEPTIONS)
    const std::size_t huge = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)cg_scratch_size(huge), std::length_error);
    EXPECT_THROW((void)cg_preconditioned_scratch_size(huge), std::length_error);
    EXPECT_THROW((void)gmres_scratch_size(huge, 4), std::length_error);
    EXPECT_THROW((void)bicgstab_scratch_size(huge), std::length_error);
#endif

    // Leaf validators work identically in all modes.
    const std::array<std::size_t, 3> bad_base{1, 1, 1};
    EXPECT_EQ(keisan::detail::validate_csr_row_ptr_leaf(2, bad_base.data()).status, keisan::detail::CsrStatus::non_zero_base);
    const std::array<std::size_t, 3> bad_mono{0, 2, 1};
    EXPECT_EQ(keisan::detail::validate_csr_row_ptr_leaf(2, bad_mono.data()).status, keisan::detail::CsrStatus::non_monotonic_row_ptr);
    const std::array<std::size_t, 1> bad_col{5};
    EXPECT_EQ(keisan::detail::validate_csr_col_idx_leaf(1, 3, bad_col.data()), keisan::detail::CsrStatus::col_out_of_range);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((CsrMatrixView<double>(2, 2, nullptr, nullptr, nullptr)), std::invalid_argument);
    const auto A = make_tridiag_spd<double>(3);
    std::array<double, 3> xy{1.0, 2.0, 3.0};
    EXPECT_THROW(spmv(A.view(), std::span<const double>(xy), std::span<double>(xy)), std::invalid_argument);

    // Krylov scratch aliasing must throw.
    std::vector<double> big(gmres_scratch_size(3, 4) + 10, 0.0);
    std::span<double> b_alias(big.data(), 3);
    std::span<double> x_alias(big.data() + 3, 3);
    std::span<double> sc_alias(big.data(), cg_scratch_size(3));
    EXPECT_THROW(cg_solve(A.view(), std::span<const double>(b_alias), x_alias, sc_alias, 1e-10, 5), std::invalid_argument);
    EXPECT_THROW(gmres_solve(A.view(), std::span<const double>(b_alias), x_alias, std::span<double>(big.data(), gmres_scratch_size(3, 4)), 4, 1e-10, 5), std::invalid_argument);
    EXPECT_THROW(bicgstab_solve(A.view(), std::span<const double>(b_alias), x_alias, std::span<double>(big.data(), bicgstab_scratch_size(3)), 1e-10, 5), std::invalid_argument);
#endif
}

TEST(SparseContract, CheckedSizeAndNonFinitePreservation) {
    KEISAN_CONTRACT(
        "sparse.validation.checked_sizes",
        "sparse.validation.csr_metadata",
        "sparse.solver.non_finite_recovery"
    );

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((void)keisan::detail::checked_add_size(max_sz, 1, "overflow"), std::length_error);
    EXPECT_THROW((void)keisan::detail::checked_mul_size(max_sz, 2, "overflow"), std::length_error);

    EXPECT_THROW((void)keisan::detail::validate_csr_row_ptr<int>(2, nullptr), std::invalid_argument);
    const int bad_base[3] = {1, 1, 2};
    EXPECT_THROW((void)keisan::detail::validate_csr_row_ptr<int>(2, bad_base), std::invalid_argument);
    const int bad_mono[3] = {0, 2, 1};
    EXPECT_THROW((void)keisan::detail::validate_csr_row_ptr<int>(2, bad_mono), std::invalid_argument);

    EXPECT_THROW(keisan::detail::validate_csr_col_idx<int>(2, 2, nullptr), std::invalid_argument);
    const int bad_col[2] = {0, 2};
    EXPECT_THROW(keisan::detail::validate_csr_col_idx<int>(2, 2, bad_col), std::out_of_range);
#endif

    // Overflow/NaN during Krylov iteration must leave x at its initial finite value.
    const int rp[3] = {0, 1, 2};
    const int ci[2] = {0, 1};
    const double vals[2] = {1e308, 1e308};
    const CsrMatrixView<const double, const int> A(2, 2, rp, ci, vals);
    const double b[2] = {1e200, 1e200};

    double x_cg[2] = {10.0, -10.0};
    std::vector<double> sc_cg(cg_scratch_size(2));
    const auto res_cg = cg_solve(A, std::span<const double>(b, 2), std::span<double>(x_cg, 2), std::span<double>(sc_cg), 1e-8, 5);
    EXPECT_EQ(res_cg.status, KrylovStatus::non_finite);
    EXPECT_DOUBLE_EQ(x_cg[0], 10.0);
    EXPECT_DOUBLE_EQ(x_cg[1], -10.0);

    double x_bi[2] = {10.0, -10.0};
    std::vector<double> sc_bi(bicgstab_scratch_size(2));
    const auto res_bi = bicgstab_solve(A, std::span<const double>(b, 2), std::span<double>(x_bi, 2), std::span<double>(sc_bi), 1e-8, 5);
    EXPECT_EQ(res_bi.status, KrylovStatus::non_finite);
    EXPECT_DOUBLE_EQ(x_bi[0], 10.0);
    EXPECT_DOUBLE_EQ(x_bi[1], -10.0);

    double x_gm[2] = {10.0, -10.0};
    std::vector<double> sc_gm(gmres_scratch_size(2, 2));
    const auto res_gm = gmres_solve(A, std::span<const double>(b, 2), std::span<double>(x_gm, 2), std::span<double>(sc_gm), 2, 1e-8, 5);
    EXPECT_EQ(res_gm.status, KrylovStatus::non_finite);
    EXPECT_DOUBLE_EQ(x_gm[0], 10.0);
    EXPECT_DOUBLE_EQ(x_gm[1], -10.0);
}

TEST(SparseContract, Ilu0StateTransitions) {
    KEISAN_CONTRACT(
        "sparse.preconditioner.ilu0",
        "sparse.preconditioner.status",
        "sparse.solver.recovery"
    );

    const CsrMatrix<double, int> A1(
        3, 3,
        {0, 2, 4, 6},
        {0, 1, 1, 2, 0, 2},
        {4.0, -1.0, 4.0, -1.0, -1.0, 4.0}
    );
    const CsrMatrix<double, int> A2(
        3, 3,
        {0, 2, 4, 6},
        {0, 2, 0, 1, 1, 2},
        {4.0, -1.0, -1.0, 4.0, -1.0, 4.0}
    );

    auto check_invariants = [](const Ilu0Preconditioner<double, int>& p) {
        if (p.is_factorized()) {
            EXPECT_TRUE(p.is_analyzed());
            EXPECT_NE(p.status(), PreconditionerStatus::uninitialized);
        } else {
            EXPECT_EQ(p.status(), PreconditionerStatus::uninitialized);
        }
    };

    Ilu0Preconditioner<double, int> p;
    EXPECT_FALSE(p.is_analyzed());
    EXPECT_FALSE(p.is_factorized());
    check_invariants(p);

    p.analyze(A1);
    EXPECT_TRUE(p.is_analyzed());
    EXPECT_FALSE(p.is_factorized());
    check_invariants(p);

    p.factorize(A1);
    EXPECT_TRUE(p.is_analyzed());
    EXPECT_TRUE(p.is_factorized());
    EXPECT_EQ(p.status(), PreconditionerStatus::ok);
    check_invariants(p);

    std::array<double, 3> in{1.0, 2.0, 3.0};
    std::array<double, 3> out{};
    {
        ZeroMallocGuard guard("ilu0_transitions_apply");
        p.apply(std::span<const double>(in), std::span<double>(out));
    }
    for (double v : out) {
        EXPECT_TRUE(std::isfinite(v));
    }

    // Empty matrix analyze/factorize lifecycle.
    const CsrMatrix<double, int> E(0, 0, {0}, {}, {});
    Ilu0Preconditioner<double, int> pe;
    pe.analyze(E);
    EXPECT_TRUE(pe.is_analyzed());
    EXPECT_FALSE(pe.is_factorized());
    check_invariants(pe);
    pe.factorize(E);
    EXPECT_TRUE(pe.is_analyzed());
    EXPECT_TRUE(pe.is_factorized());
    EXPECT_EQ(pe.status(), PreconditionerStatus::ok);

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    Ilu0Preconditioner<double, int> q_uninit;
    EXPECT_THROW(q_uninit.factorize(A1), std::logic_error);
    EXPECT_FALSE(q_uninit.is_analyzed());
    check_invariants(q_uninit);

    Ilu0Preconditioner<double, int> q_analyzed;
    q_analyzed.analyze(A1);
    EXPECT_THROW(q_analyzed.apply(std::span<const double>(in), std::span<double>(out)), std::logic_error);
    check_invariants(q_analyzed);

    // Failed factorize (pattern mismatch) invalidates factorized state; recovery succeeds.
    q_analyzed.factorize(A1);
    EXPECT_THROW(q_analyzed.factorize(A2), std::invalid_argument);
    EXPECT_TRUE(q_analyzed.is_analyzed());
    EXPECT_FALSE(q_analyzed.is_factorized());
    EXPECT_EQ(q_analyzed.status(), PreconditionerStatus::uninitialized);
    EXPECT_THROW(q_analyzed.apply(std::span<const double>(in), std::span<double>(out)), std::logic_error);
    q_analyzed.factorize(A1);
    EXPECT_TRUE(q_analyzed.is_factorized());
    EXPECT_EQ(q_analyzed.status(), PreconditionerStatus::ok);

    // Failed analyze resets to uninitialized; subsequent valid analyze succeeds.
    Ilu0Preconditioner<double, int> q_rect;
    const CsrMatrix<double, int> rect(2, 3, {0, 1, 2}, {0, 1}, {1.0, 1.0});
    EXPECT_THROW(q_rect.analyze(rect), std::invalid_argument);
    EXPECT_FALSE(q_rect.is_analyzed());
    check_invariants(q_rect);
    q_rect.analyze(A1);
    EXPECT_TRUE(q_rect.is_analyzed());
    EXPECT_FALSE(q_rect.is_factorized());
#endif
}
