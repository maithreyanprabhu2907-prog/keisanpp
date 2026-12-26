#pragma once

// keisan/sparse/krylov/bicgstab.hpp - Zero-malloc BiCGSTAB solver

#include "cg_gmres.hpp"

namespace keisan {

    // ============================================================================
    // Zero-Malloc BiCGSTAB Solver (Unpreconditioned & Right-Preconditioned)
    // ============================================================================

    namespace detail {
        template<bool HasPrecond, bool HasObserver = false, typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn = NoopObserverTag>
        inline KrylovResult<real_of_t<VecT>> bicgstab_solve_impl(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch,
            PrecondFn&& apply_precond,
            ObserverFn&& observer,
            real_of_t<VecT> rtol,
            std::size_t max_iters,
            real_of_t<VecT> atol
        ) {
            using namespace keisan::ops;
            using RealT = real_of_t<VecT>;
            const std::size_t n = A.rows();
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: bicgstab_solve requires a square matrix");
            KEISAN_CHECK_SIZE_EQ(b.size(), n, "keisan: bicgstab_solve b size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), n, "keisan: bicgstab_solve x size mismatch");
            const std::size_t req = HasPrecond
                ? bicgstab_preconditioned_scratch_size(n)
                : bicgstab_scratch_size(n);
            if (scratch.size() < req) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: bicgstab_solve scratch span too small");
            }
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_krylov_aliasing(A, b, x, scratch);
#endif
            if (n == 0) {
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }

            std::span<VecT> r = scratch.subspan(0, n);
            std::span<VecT> r_hat = scratch.subspan(n, n);
            std::span<VecT> p = scratch.subspan(2 * n, n);
            std::span<VecT> v = scratch.subspan(3 * n, n);
            std::span<VecT> s = scratch.subspan(4 * n, n);
            std::span<VecT> t = scratch.subspan(5 * n, n);
            std::span<VecT> z_pre{};
            if constexpr (HasPrecond) {
                z_pre = scratch.subspan(6 * n, n);
            } else {
                (void)apply_precond;
            }

            if constexpr (!HasObserver) {
                (void)observer;
            }

            const RealT b_norm = norm_l2(b);
            if (!std::isfinite(b_norm)) {
                return KrylovResult<RealT>{false, 0, b_norm, false, KrylovStatus::non_finite};
            }
            if (b_norm == RealT{0}) {
                // Validate x = 0 against A * 0 before overwriting the caller output.
                std::fill_n(r.data(), n, VecT{0});
                spmv(A, std::span<const VecT>(r.data(), n), v);
                const RealT zero_candidate_norm = norm_l2(std::span<const VecT>(v.data(), n));
                if (!std::isfinite(zero_candidate_norm)) {
                    return KrylovResult<RealT>{false, 0, zero_candidate_norm, false, KrylovStatus::non_finite};
                }
                std::fill_n(x.data(), n, VecT{0});
                if constexpr (HasObserver) {
                    observer(std::size_t{0}, RealT{0});
                }
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }
            const RealT tol_abs = (atol > RealT{0} ? atol : RealT{0}) + (rtol > RealT{0} ? rtol : RealT{0}) * b_norm;

            // r = b - A * x
            spmv(A, x, v);
            assign_into(r.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(v.data(), n));

            RealT r_norm = norm_l2(r);
            if (!std::isfinite(r_norm)) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::non_finite};
            }
            if constexpr (HasObserver) {
                observer(std::size_t{0}, r_norm);
            }
            if (r_norm <= tol_abs) {
                return KrylovResult<RealT>{true, 0, r_norm, false, KrylovStatus::converged};
            }

            assign_into(r_hat.data(), n, std::span<const VecT>(r.data(), n));
            std::fill_n(p.data(), n, VecT{0});
            std::fill_n(v.data(), n, VecT{0});

            VecT rho_old{1};
            VecT alpha{1};
            VecT omega{1};

            detail::StagnationTracker<RealT> stagnation(r_norm, 16);

            auto is_finite_scalar = [](VecT val) noexcept -> bool {
                if constexpr (detail::is_complex_v<VecT>) {
                    return std::isfinite(std::real(val)) && std::isfinite(std::imag(val));
                } else {
                    return std::isfinite(val);
                }
            };

            auto verify_true_residual_and_restart = [&](std::size_t iter, KrylovResult<RealT>& result) -> bool {
                spmv(A, x, t);
                assign_into(r.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(t.data(), n));
                r_norm = norm_l2(r);
                if (!std::isfinite(r_norm)) {
                    result = KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                    return true;
                }
                if (r_norm <= tol_abs) {
                    result = KrylovResult<RealT>{true, iter, r_norm, false, KrylovStatus::converged};
                    return true;
                }
                // Recurrence residual under-estimated the true residual: restart from it.
                assign_into(r_hat.data(), n, std::span<const VecT>(r.data(), n));
                std::fill_n(p.data(), n, VecT{0});
                std::fill_n(v.data(), n, VecT{0});
                rho_old = VecT{1};
                alpha = VecT{1};
                omega = VecT{1};
                stagnation.reset(r_norm);
                return false;
            };

            for (std::size_t iter = 1; iter <= max_iters; ++iter) {
                const VecT rho = static_cast<VecT>(dot_conj(r_hat, r));
                if (!is_finite_scalar(rho)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }
                if (rho == VecT{0}) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::breakdown};
                }

                const VecT beta = (rho / rho_old) * (alpha / omega);
                if (!is_finite_scalar(beta)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }

                assign_into(
                    p.data(),
                    n,
                    std::span<const VecT>(r.data(), n) + beta * (std::span<const VecT>(p.data(), n) - omega * std::span<const VecT>(v.data(), n))
                );
                if (!detail::all_finite(std::span<const VecT>(p.data(), n))) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(p.data(), n), z_pre);
                    if (!detail::all_finite(std::span<const VecT>(z_pre.data(), n))) {
                        return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                    }
                    spmv(A, z_pre, v);
                } else {
                    spmv(A, p, v);
                }

                const VecT rhat_v = static_cast<VecT>(dot_conj(r_hat, v));
                if (!is_finite_scalar(rhat_v)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }
                if (rhat_v == VecT{0}) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::breakdown};
                }

                alpha = rho / rhat_v;
                if (!is_finite_scalar(alpha)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }

                assign_into(s.data(), n, std::span<const VecT>(r.data(), n) - alpha * std::span<const VecT>(v.data(), n));
                const RealT s_norm = norm_l2(s);
                if (!std::isfinite(s_norm)) {
                    return KrylovResult<RealT>{false, iter, s_norm, false, KrylovStatus::non_finite};
                }

                const std::span<const VecT> p_dir = HasPrecond
                    ? std::span<const VecT>(z_pre.data(), n)
                    : std::span<const VecT>(p.data(), n);
                // Stage half-step candidate in r (r is unused after s = r - alpha * v; keep v = A*p_dir intact for next iter)
                assign_into(r.data(), n, std::span<const VecT>(x.data(), n) + alpha * p_dir);
                if (!detail::all_finite(std::span<const VecT>(r.data(), n))) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }

                if (s_norm <= tol_abs) {
                    assign_into(x.data(), n, std::span<const VecT>(r.data(), n));
                    KrylovResult<RealT> verified{};
                    const bool done = verify_true_residual_and_restart(iter, verified);
                    if (done && verified.status == KrylovStatus::non_finite) {
                        return verified;
                    }
                    if constexpr (HasObserver) {
                        observer(iter, r_norm);
                    }
                    if (done) {
                        return verified;
                    }
                    continue;
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(s.data(), n), z_pre);
                    if (!detail::all_finite(std::span<const VecT>(z_pre.data(), n))) {
                        r_norm = s_norm;
                        return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                    }
                    spmv(A, z_pre, t);
                } else {
                    spmv(A, s, t);
                }

                const RealT tt = std::real(dot_conj(t, t));
                if (!std::isfinite(tt)) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                if (tt == RealT{0}) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                }

                const VecT ts = static_cast<VecT>(dot_conj(t, s));
                if (!is_finite_scalar(ts)) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }

                omega = ts / static_cast<VecT>(tt);
                if (!is_finite_scalar(omega)) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                if (omega == VecT{0}) {
                    r_norm = s_norm;
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                }

                const std::span<const VecT> s_dir = HasPrecond
                    ? std::span<const VecT>(z_pre.data(), n)
                    : std::span<const VecT>(s.data(), n);
                // Stage full-step r_new in t and x_cand in s before committing to x and r (keeping v = A*p_dir intact)
                assign_into(t.data(), n, std::span<const VecT>(s.data(), n) - omega * std::span<const VecT>(t.data(), n));

                r_norm = norm_l2(t);
                if (!std::isfinite(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(s.data(), n, std::span<const VecT>(r.data(), n) + omega * s_dir);
                if (!detail::all_finite(std::span<const VecT>(s.data(), n))) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(x.data(), n, std::span<const VecT>(s.data(), n));
                if (r_norm <= tol_abs) {
                    KrylovResult<RealT> verified{};
                    const bool done = verify_true_residual_and_restart(iter, verified);
                    if (done && verified.status == KrylovStatus::non_finite) {
                        return verified;
                    }
                    if constexpr (HasObserver) {
                        observer(iter, r_norm);
                    }
                    if (done) {
                        return verified;
                    }
                    continue;
                }
                assign_into(r.data(), n, std::span<const VecT>(t.data(), n));
                if constexpr (HasObserver) {
                    observer(iter, r_norm);
                }

                if (stagnation.update(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, true, KrylovStatus::stagnated};
                }
                rho_old = rho;
            }

            return KrylovResult<RealT>{false, max_iters, r_norm, false, KrylovStatus::max_iterations};
        }
    } // namespace detail

    // Zero-malloc BiCGSTAB (requires scratch.size() >= bicgstab_scratch_size(A.rows()))
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::bicgstab_solve_impl<false, false>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, detail::NoopObserverTag{}, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::bicgstab_solve_impl<false, true>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, std::forward<ObserverFn>(observer), rtol, max_iters, atol
        );
    }

    // Zero-malloc Right-Preconditioned BiCGSTAB (requires scratch.size() >= bicgstab_preconditioned_scratch_size(A.rows()))
    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::bicgstab_solve_impl<true, false>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), detail::NoopObserverTag{}, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::bicgstab_solve_impl<true, true>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol
        );
    }

    // WorkspaceArena overloads for BiCGSTAB
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(bicgstab_scratch_size(A.rows()));
        return bicgstab_solve(A, b, x, scratch, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(bicgstab_scratch_size(A.rows()));
        return bicgstab_solve(A, b, x, scratch, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(bicgstab_preconditioned_scratch_size(A.rows()));
        return bicgstab_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(bicgstab_preconditioned_scratch_size(A.rows()));
        return bicgstab_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    // CsrMatrix overloads for BiCGSTAB
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, scratch, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, scratch, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, arena, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, arena, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> bicgstab_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return bicgstab_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

} // namespace keisan
