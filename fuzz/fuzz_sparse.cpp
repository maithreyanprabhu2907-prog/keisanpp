#include "fuzz_common.hpp"
#include <keisan/keisan.hpp>

#include <cstdint>
#include <exception>
#include <span>
#include <vector>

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

        const std::size_t max_iters = fdp.ConsumeIntegralInRange<std::size_t>(1, 16);
        const std::size_t restart = fdp.ConsumeIntegralInRange<std::size_t>(1, 8);
        keisan::WorkspaceArena arena(32768);

        const int precond_kind = fdp.ConsumeIntegralInRange<int>(0, 3);
        if (precond_kind == 0) {
            auto r1 = keisan::cg_solve(A_view, std::span<const double>(b), std::span<double>(x), arena, 1e-6, max_iters);
            (void)r1;
        } else if (precond_kind == 1) {
            keisan::JacobiPreconditioner<double, std::size_t> jac(A_view);
            std::fill(x.begin(), x.end(), 0.0);
            auto r2 = keisan::bicgstab_solve(A_view, std::span<const double>(b), std::span<double>(x), arena, jac, 1e-6, max_iters);
            (void)r2;
        } else if (precond_kind == 2) {
            const std::size_t blk = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
            keisan::BlockJacobiPreconditioner<double, std::size_t> bjac;
            bjac.setup(A_view, blk);
            std::fill(x.begin(), x.end(), 0.0);
            auto r3 = keisan::gmres_solve(A_view, std::span<const double>(b), std::span<double>(x), arena, bjac, restart, 1e-6, max_iters);
            (void)r3;
        } else {
            keisan::Ilu0Preconditioner<double, std::size_t> ilu(A_view);
            std::fill(x.begin(), x.end(), 0.0);
            auto r4 = keisan::gmres_solve(A_view, std::span<const double>(b), std::span<double>(x), arena, ilu, restart, 1e-6, max_iters);
            (void)r4;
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
