#include "fuzz_common.hpp"
#include <keisan/keisan.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <span>
#include <vector>

namespace {
void check_solve_invariants(
    const std::vector<double>& dense,
    std::size_t n,
    const std::span<const double> b,
    const std::span<const double> x,
    const keisan::KrylovResult<double>& res,
    double rtol
) {
    // Every solver starts from a finite x (the fuzzer fills x with 0 before each call),
    // and staging preserves the last committed finite iterate on every failure status.
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(x[i])) fuzz_fail("solver left non-finite x entry");
    }

    if (res.status == keisan::KrylovStatus::converged) {
        if (!res.converged) fuzz_fail("status converged but converged flag false");
        double b_sq = 0.0;
        for (std::size_t i = 0; i < n; ++i) b_sq += b[i] * b[i];
        const double b_norm = std::sqrt(b_sq);

        double r_sq = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double ax = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                ax += dense[i * n + j] * x[j];
            }
            const double d = b[i] - ax;
            r_sq += d * d;
        }
        const double true_res = std::sqrt(r_sq);
        const double tol = rtol * b_norm;
        // 0.1% slack covers summation-order differences between dense reference
        // and keisan's vectorized norm_l2 at n <= 24 (values are in [-10, 10]).
        const double allowed = tol * 1.001 + 1e-12 * (1.0 + b_norm);
        if (!(true_res <= allowed)) fuzz_fail("converged status but recomputed true residual exceeds tolerance");
    } else if (res.converged) {
        fuzz_fail("converged flag true for non-converged status");
    }

    if (!std::isfinite(res.residual_norm)) {
        // Only non_finite may report a non-finite residual norm on this finite input domain.
        if (res.status != keisan::KrylovStatus::non_finite) {
            fuzz_fail("non-finite residual_norm on finite-input status other than non_finite");
        }
    }
}
} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    FuzzedDataProvider fdp(data, size);

    try {
        const std::size_t n = fdp.ConsumeIntegralInRange<std::size_t>(1, 24);
        std::vector<double> dense(n * n, 0.0);
        for (std::size_t r = 0; r < n; ++r) {
            for (std::size_t c = 0; c < n; ++c) {
                if (fdp.remaining_bytes() == 0) break;
                if (r == c || fdp.ConsumeBool()) {
                    dense[r * n + c] = fdp.ConsumeFloatingPointInRange<double>(-10.0, 10.0);
                }
            }
            if (dense[r * n + r] == 0.0 && fdp.ConsumeBool()) {
                dense[r * n + r] = 4.0;
            }
        }

        auto A = keisan::CsrMatrix<double, std::size_t>::from_dense(dense.data(), n, n);
        auto A_view = A.view();

        keisan::aligned_vector<double> b(n, 1.0);
        keisan::aligned_vector<double> x(n, 0.0);
        keisan::aligned_vector<double> y(n, 0.0);
        for (std::size_t i = 0; i < n && fdp.remaining_bytes() > 0; ++i) {
            b[i] = fdp.ConsumeFloatingPointInRange<double>(-10.0, 10.0);
        }

        keisan::spmv(A_view, std::span<const double>(b), std::span<double>(y));
        for (std::size_t i = 0; i < n; ++i) {
            double ref = 0.0;
            for (std::size_t j = 0; j < n; ++j) {
                ref += dense[i * n + j] * b[j];
            }
            const double scale = 1.0 + std::abs(ref);
            if (!(std::abs(y[i] - ref) <= 1e-11 * scale)) {
                fuzz_fail("spmv output disagrees with dense reference");
            }
        }

        const std::size_t max_iters = fdp.ConsumeIntegralInRange<std::size_t>(1, 16);
        const std::size_t restart = fdp.ConsumeIntegralInRange<std::size_t>(1, 8);
        keisan::WorkspaceArena arena(32768);
        const std::span<const double> b_span(b);

        const int precond_kind = fdp.ConsumeIntegralInRange<int>(0, 3);
        if (precond_kind == 0) {
            std::fill(x.begin(), x.end(), 0.0);
            auto r1 = keisan::cg_solve(A_view, std::span<const double>(b), std::span<double>(x), arena, 1e-6, max_iters);
            check_solve_invariants(dense, n, b_span, std::span<const double>(x.data(), n), r1, 1e-6);
        } else if (precond_kind == 1) {
            keisan::JacobiPreconditioner<double, std::size_t> jac(A_view);
            std::fill(x.begin(), x.end(), 0.0);
            auto r2 = keisan::bicgstab_solve(A_view, std::span<const double>(b), std::span<double>(x), arena, jac, 1e-6, max_iters);
            check_solve_invariants(dense, n, b_span, std::span<const double>(x.data(), n), r2, 1e-6);

            keisan::aligned_vector<double> pin(n), pout(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) pin[i] = b[i];
            jac.apply(std::span<const double>(pin), std::span<double>(pout));
            for (std::size_t i = 0; i < n; ++i) {
                const double diag = dense[i * n + i];
                double inv = 1.0;
                if (std::isfinite(diag) && diag != 0.0) {
                    const double cand = 1.0 / diag;
                    if (std::isfinite(cand)) inv = cand;
                }
                const double expected = inv * pin[i];
                const double scale = 1.0 + std::abs(expected);
                if (std::abs(pout[i] - expected) > 1e-11 * scale) {
                    fuzz_fail("Jacobi preconditioner output disagrees with documented diagonal/fallback rule");
                }
            }
        } else if (precond_kind == 2) {
            const std::size_t blk = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
            keisan::BlockJacobiPreconditioner<double, std::size_t> bjac;
            bjac.setup(A_view, blk);
            std::fill(x.begin(), x.end(), 0.0);
            auto r3 = keisan::gmres_solve(A_view, std::span<const double>(b), std::span<double>(x), arena, bjac, restart, 1e-6, max_iters);
            check_solve_invariants(dense, n, b_span, std::span<const double>(x.data(), n), r3, 1e-6);
        } else {
            keisan::Ilu0Preconditioner<double, std::size_t> ilu(A_view);
            std::fill(x.begin(), x.end(), 0.0);
            auto r4 = keisan::gmres_solve(A_view, std::span<const double>(b), std::span<double>(x), arena, ilu, restart, 1e-6, max_iters);
            check_solve_invariants(dense, n, b_span, std::span<const double>(x.data(), n), r4, 1e-6);
        }

        // Occasionally test CsrMatrixView validation on fuzzed index arrays
        if (fdp.ConsumeBool() && fdp.remaining_bytes() >= 4) {
            const std::size_t bad_n = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            std::vector<std::size_t> rp(bad_n + 1);
            for (auto& v : rp) v = fdp.ConsumeIntegralInRange<std::size_t>(0, 8);
            std::vector<std::size_t> ci(8, 0);
            std::vector<double> vals(8, 1.0);
            keisan::CsrMatrixView<double, std::size_t> bad_view(
                bad_n, bad_n, std::span<const std::size_t>(rp), std::span<const std::size_t>(ci), std::span<double>(vals));
            (void)bad_view.nnz();
        }
    } catch (const std::exception&) {
        // Expected validation/singular-pivot exceptions
    }

    return 0;
}
