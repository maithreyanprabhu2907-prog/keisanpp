#pragma once

// keisan/sparse/krylov/cg_gmres.hpp - Zero-malloc CG and restarted GMRES(m) solvers

#include "../preconditioners.hpp"

namespace keisan {

    // ============================================================================
    // Zero-Malloc Krylov Solvers (CG & Restarted GMRES(m))
    // ============================================================================

    enum class KrylovStatus {
        converged,
        max_iterations,
        stagnated,
        breakdown,
        non_finite
    };

    template<typename RealT = double>
    struct KrylovResult {
        bool converged = false;
        std::size_t iterations = 0;
        RealT residual_norm = RealT{0};
        bool stagnated = false;
        KrylovStatus status = KrylovStatus::max_iterations;
    };

    [[nodiscard]] constexpr std::size_t cg_scratch_size(std::size_t n) {
        return detail::checked_mul_size(3, n, "keisan: cg_scratch_size overflow");
    }

    [[nodiscard]] constexpr std::size_t cg_preconditioned_scratch_size(std::size_t n) {
        return detail::checked_mul_size(4, n, "keisan: cg_preconditioned_scratch_size overflow");
    }

    [[nodiscard]] constexpr std::size_t gmres_scratch_size(std::size_t n, std::size_t restart = 30) {
        const std::size_t rp1 = detail::checked_add_size(restart, 1, "keisan: gmres_scratch_size overflow");
        const std::size_t v_size = detail::checked_mul_size(rp1, n, "keisan: gmres_scratch_size overflow");
        const std::size_t h_size = detail::checked_mul_size(rp1, restart, "keisan: gmres_scratch_size overflow");
        const std::size_t aux_base = detail::checked_mul_size(4, restart, "keisan: gmres_scratch_size overflow");
        const std::size_t aux_size = detail::checked_add_size(aux_base, 1, "keisan: gmres_scratch_size overflow");
        return detail::checked_add_size(
            detail::checked_add_size(v_size, h_size, "keisan: gmres_scratch_size overflow"),
            aux_size,
            "keisan: gmres_scratch_size overflow"
        );
    }

    [[nodiscard]] constexpr std::size_t gmres_preconditioned_scratch_size(std::size_t n, std::size_t restart = 30) {
        return detail::checked_add_size(
            gmres_scratch_size(n, restart),
            n,
            "keisan: gmres_preconditioned_scratch_size overflow"
        );
    }

    [[nodiscard]] constexpr std::size_t bicgstab_scratch_size(std::size_t n) {
        return detail::checked_mul_size(6, n, "keisan: bicgstab_scratch_size overflow");
    }

    [[nodiscard]] constexpr std::size_t bicgstab_preconditioned_scratch_size(std::size_t n) {
        return detail::checked_add_size(
            bicgstab_scratch_size(n),
            n,
            "keisan: bicgstab_preconditioned_scratch_size overflow"
        );
    }

    namespace detail {
        struct IdentityPrecondTag {};
        struct NoopObserverTag {};

        template<typename Fn, typename RealT>
        concept KrylovObserver = std::invocable<Fn&, std::size_t, RealT>;

        template<typename T>
        [[nodiscard]] inline bool finite_scalar_value(const T& value) noexcept {
            if constexpr (is_complex_v<T>) {
                return std::isfinite(std::real(value)) && std::isfinite(std::imag(value));
            } else {
                return std::isfinite(value);
            }
        }

        template<typename T>
        [[nodiscard]] inline bool all_finite(std::span<const T> values) noexcept {
            for (const T& value : values) {
                if (!finite_scalar_value(value)) {
                    return false;
                }
            }
            return true;
        }

        template<typename RealT>
        struct StagnationTracker {
            RealT flat_tol;
            std::size_t window;
            RealT best_r_norm;
            RealT prev_r_norm;
            std::size_t flat_iters = 0;
            bool track_best = true;

            explicit StagnationTracker(RealT initial_r_norm, std::size_t stagnation_window = 16, bool use_best = true) noexcept
                : flat_tol(RealT{64} * std::numeric_limits<RealT>::epsilon()),
                  window(stagnation_window),
                  best_r_norm(initial_r_norm),
                  prev_r_norm(initial_r_norm),
                  track_best(use_best) {}

            void reset(RealT r_norm) noexcept {
                best_r_norm = r_norm;
                prev_r_norm = r_norm;
                flat_iters = 0;
            }

            [[nodiscard]] bool update(RealT r_norm) noexcept {
                if (track_best && r_norm < best_r_norm * (RealT{1} - flat_tol)) {
                    best_r_norm = r_norm;
                    flat_iters = 0;
                } else {
                    const RealT ref = track_best ? best_r_norm : prev_r_norm;
                    if (std::abs(r_norm - prev_r_norm) <= flat_tol * (ref > RealT{0} ? ref : RealT{1})) {
                        ++flat_iters;
                        if (flat_iters >= window) {
                            prev_r_norm = r_norm;
                            return true;
                        }
                    } else {
                        flat_iters = 0;
                    }
                }
                prev_r_norm = r_norm;
                return false;
            }
        };

        template<typename T>
        inline void apply_givens_rotation(T h0, T h1, real_of_t<T>& cs, T& sn, T& r_out) noexcept {
            using RealT = real_of_t<T>;
            const RealT abs0 = std::abs(h0);
            const RealT abs1 = std::abs(h1);
            if (abs1 == RealT{0}) {
                cs = RealT{1};
                sn = T{0};
                r_out = h0;
                return;
            }
            if (abs0 == RealT{0}) {
                cs = RealT{0};
                if constexpr (is_complex_v<T>) {
                    sn = std::conj(h1) / abs1;
                } else {
                    sn = (h1 > RealT{0}) ? RealT{1} : RealT{-1};
                }
                r_out = static_cast<T>(abs1);
                return;
            }
            const RealT denom = std::hypot(abs0, abs1);
            cs = abs0 / denom;
            if constexpr (is_complex_v<T>) {
                const T phase = h0 / abs0;
                sn = phase * (std::conj(h1) / denom);
                r_out = phase * denom;
            } else {
                const RealT sign = (h0 > RealT{0}) ? RealT{1} : RealT{-1};
                sn = sign * (h1 / denom);
                r_out = sign * denom;
            }
        }
    } // namespace detail

    namespace detail {
#if !defined(KEISAN_NO_CHECKS)
        template<typename MatT, typename IndexT, typename B_T, typename VecT>
        inline void validate_krylov_aliasing(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch
        ) {
            const std::size_t n = A.rows();
            const std::size_t nnz = validate_csr_row_ptr(n, A.row_ptr());
            validate_csr_col_idx(nnz, A.cols(), A.col_idx());

            const std::size_t b_bytes = checked_mul_size(b.size(), sizeof(B_T), "keisan: Krylov b byte size overflow");
            const std::size_t x_bytes = checked_mul_size(x.size(), sizeof(VecT), "keisan: Krylov x byte size overflow");
            const std::size_t scratch_bytes = checked_mul_size(scratch.size(), sizeof(VecT), "keisan: Krylov scratch byte size overflow");
            const std::size_t rp_count = checked_add_size(n, 1, "keisan: Krylov row_ptr size overflow");
            const std::size_t rp_bytes = (n == 0) ? 0 : checked_mul_size(rp_count, sizeof(IndexT), "keisan: Krylov row_ptr byte size overflow");
            const std::size_t col_bytes = checked_mul_size(nnz, sizeof(IndexT), "keisan: Krylov col_idx byte size overflow");
            const std::size_t val_bytes = checked_mul_size(nnz, sizeof(MatT), "keisan: Krylov values byte size overflow");

            if (memory_ranges_overlap(b.data(), b_bytes, x.data(), x_bytes)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Krylov solver b and x must not alias");
            }
            if (memory_ranges_overlap(scratch.data(), scratch_bytes, b.data(), b_bytes) ||
                memory_ranges_overlap(scratch.data(), scratch_bytes, x.data(), x_bytes) ||
                memory_ranges_overlap(scratch.data(), scratch_bytes, A.row_ptr(), rp_bytes) ||
                memory_ranges_overlap(scratch.data(), scratch_bytes, A.col_idx(), col_bytes) ||
                memory_ranges_overlap(scratch.data(), scratch_bytes, A.values(), val_bytes)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Krylov solver scratch must not alias b, x, or matrix storage");
            }
            if (memory_ranges_overlap(x.data(), x_bytes, A.row_ptr(), rp_bytes) ||
                memory_ranges_overlap(x.data(), x_bytes, A.col_idx(), col_bytes) ||
                memory_ranges_overlap(x.data(), x_bytes, A.values(), val_bytes)) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: Krylov solver x must not alias matrix storage");
            }
        }
#endif

        template<bool HasPrecond, bool HasObserver = false, typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn = NoopObserverTag>
        inline KrylovResult<real_of_t<VecT>> cg_solve_impl(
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
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: cg_solve requires a square matrix");
            KEISAN_CHECK_SIZE_EQ(b.size(), n, "keisan: cg_solve b size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), n, "keisan: cg_solve x size mismatch");
            const std::size_t req = HasPrecond ? cg_preconditioned_scratch_size(n) : cg_scratch_size(n);
            if (scratch.size() < req) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: cg_solve scratch span too small");
            }
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_krylov_aliasing(A, b, x, scratch);
#endif
            if (n == 0) {
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
            }

            std::span<VecT> r = scratch.subspan(0, n);
            std::span<VecT> p = HasPrecond ? scratch.subspan(2 * n, n) : scratch.subspan(n, n);
            std::span<VecT> Ap = HasPrecond ? scratch.subspan(3 * n, n) : scratch.subspan(2 * n, n);
            std::span<VecT> z{};
            if constexpr (HasPrecond) {
                z = scratch.subspan(n, n);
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
                // Candidate x = 0 is exact only when A * 0 is finite; non-finite matrix
                // entries still produce NaN/Inf when multiplied by zero.
                std::fill_n(r.data(), n, VecT{0});
                spmv(A, std::span<const VecT>(r.data(), n), Ap);
                const RealT zero_candidate_norm = norm_l2(std::span<const VecT>(Ap.data(), n));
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

            // True residual r = b - A * x, also used to validate candidate convergence.
            auto recompute_true_residual = [&]() -> RealT {
                spmv(A, x, Ap);
                assign_into(r.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(Ap.data(), n));
                return norm_l2(r);
            };

            RealT r_norm = recompute_true_residual();
            if (!std::isfinite(r_norm)) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::non_finite};
            }
            if constexpr (HasObserver) {
                observer(std::size_t{0}, r_norm);
            }
            if (r_norm <= tol_abs) {
                return KrylovResult<RealT>{true, 0, r_norm, false, KrylovStatus::converged};
            }
            if (max_iters == 0) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::max_iterations};
            }

            auto real_dot_conj_checked = [](const auto& a, const auto& b, RealT& out) noexcept -> bool {
                const auto raw = dot_conj(a, b);
                if (!detail::finite_scalar_value(raw)) {
                    return false;
                }
                out = std::real(raw);
                return true;
            };

            if constexpr (HasPrecond) {
                apply_precond(std::span<const VecT>(r.data(), n), z);
                if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                    return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(p.data(), n, std::span<const VecT>(z.data(), n));
            } else {
                assign_into(p.data(), n, std::span<const VecT>(r.data(), n));
            }
            RealT rz_old = RealT{0};
            if (!(HasPrecond ? real_dot_conj_checked(r, z, rz_old) : real_dot_conj_checked(r, r, rz_old))) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::non_finite};
            }
            if (rz_old <= RealT{0}) {
                return KrylovResult<RealT>{false, 0, r_norm, false, KrylovStatus::breakdown};
            }

            detail::StagnationTracker<RealT> stagnation(r_norm, 16);

            for (std::size_t iter = 1; iter <= max_iters; ++iter) {
                spmv(A, p, Ap);
                RealT pAp = RealT{0};
                if (!real_dot_conj_checked(p, Ap, pAp)) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }
                if (!(pAp > RealT{0})) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::breakdown};
                }

                const VecT alpha = static_cast<VecT>(rz_old / pAp);
                if (!std::isfinite(std::real(alpha)) || !std::isfinite(std::imag(alpha))) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, false, KrylovStatus::non_finite};
                }
                if (alpha == VecT{0}) {
                    return KrylovResult<RealT>{false, iter - 1, r_norm, true, KrylovStatus::stagnated};
                }
                // Stage r_cand in r and x_cand in Ap before committing to x so non_finite never corrupts x
                assign_into(r.data(), n, std::span<const VecT>(r.data(), n) - alpha * std::span<const VecT>(Ap.data(), n));

                r_norm = norm_l2(r);
                if (!std::isfinite(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(Ap.data(), n, std::span<const VecT>(x.data(), n) + alpha * std::span<const VecT>(p.data(), n));
                if (!detail::all_finite(std::span<const VecT>(Ap.data(), n))) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                assign_into(x.data(), n, std::span<const VecT>(Ap.data(), n));
                if constexpr (HasObserver) {
                    observer(iter, r_norm);
                }
                if (r_norm <= tol_abs) {
                    const RealT true_norm = recompute_true_residual();
                    if (!std::isfinite(true_norm)) {
                        return KrylovResult<RealT>{false, iter, true_norm, false, KrylovStatus::non_finite};
                    }
                    if (true_norm <= tol_abs) {
                        return KrylovResult<RealT>{true, iter, true_norm, false, KrylovStatus::converged};
                    }
                    // Recurrence residual under-estimated the true residual: restart from it.
                    r_norm = true_norm;
                    if constexpr (HasPrecond) {
                        apply_precond(std::span<const VecT>(r.data(), n), z);
                        if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                            return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                        }
                        assign_into(p.data(), n, std::span<const VecT>(z.data(), n));
                    } else {
                        assign_into(p.data(), n, std::span<const VecT>(r.data(), n));
                    }
                    if (!(HasPrecond ? real_dot_conj_checked(r, z, rz_old) : real_dot_conj_checked(r, r, rz_old))) {
                        return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                    }
                    if (rz_old <= RealT{0}) {
                        return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                    }
                    stagnation.reset(r_norm);
                    continue;
                }

                if (stagnation.update(r_norm)) {
                    return KrylovResult<RealT>{false, iter, r_norm, true, KrylovStatus::stagnated};
                }

                if constexpr (HasPrecond) {
                    apply_precond(std::span<const VecT>(r.data(), n), z);
                    if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                        return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                    }
                }
                RealT rz_new = RealT{0};
                if (!(HasPrecond ? real_dot_conj_checked(r, z, rz_new) : real_dot_conj_checked(r, r, rz_new))) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                if (rz_old == RealT{0} || rz_new <= RealT{0}) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::breakdown};
                }
                const VecT beta = static_cast<VecT>(rz_new / rz_old);
                if (!detail::finite_scalar_value(beta)) {
                    return KrylovResult<RealT>{false, iter, r_norm, false, KrylovStatus::non_finite};
                }
                const std::span<const VecT> dir = HasPrecond
                    ? std::span<const VecT>(z.data(), n)
                    : std::span<const VecT>(r.data(), n);
                assign_into(p.data(), n, dir + beta * std::span<const VecT>(p.data(), n));
                rz_old = rz_new;
            }

            return KrylovResult<RealT>{false, max_iters, r_norm, false, KrylovStatus::max_iterations};
        }
    } // namespace detail

    // Zero-malloc Conjugate Gradient (requires scratch.size() >= 3 * A.rows())
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::cg_solve_impl<false, false>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, detail::NoopObserverTag{}, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::cg_solve_impl<false, true>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, std::forward<ObserverFn>(observer), rtol, max_iters, atol
        );
    }

    // Zero-malloc Preconditioned Conjugate Gradient (requires scratch.size() >= 4 * A.rows())
    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::cg_solve_impl<true, false>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), detail::NoopObserverTag{}, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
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
        return detail::cg_solve_impl<true, true>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol
        );
    }

    // WorkspaceArena overloads for Conjugate Gradient
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(cg_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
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
        auto scratch = arena.allocate<VecT>(cg_preconditioned_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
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
        auto scratch = arena.allocate<VecT>(cg_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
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
        auto scratch = arena.allocate<VecT>(cg_preconditioned_scratch_size(A.rows()));
        return cg_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, scratch, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, scratch, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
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
        return cg_solve(A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, arena, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, arena, std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return cg_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> cg_solve(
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
        return cg_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), rtol, max_iters, atol);
    }

    namespace detail {

        template<bool HasPrecond, bool HasObserver = false, typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn = NoopObserverTag>
        inline KrylovResult<real_of_t<VecT>> gmres_solve_impl(
            CsrMatrixView<MatT, IndexT> A,
            std::span<B_T> b,
            std::span<VecT> x,
            std::span<VecT> scratch,
            PrecondFn&& apply_precond,
            ObserverFn&& observer,
            std::size_t restart,
            real_of_t<VecT> rtol,
            std::size_t max_iters,
            real_of_t<VecT> atol
        ) {
            using namespace keisan::ops;
            using RealT = real_of_t<VecT>;
            const std::size_t n = A.rows();
            KEISAN_CHECK_SIZE_EQ(A.rows(), A.cols(), "keisan: gmres_solve requires a square matrix");
            KEISAN_CHECK_SIZE_EQ(b.size(), n, "keisan: gmres_solve b size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), n, "keisan: gmres_solve x size mismatch");
            if (restart == 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gmres_solve restart must be >= 1");
            }
            const std::size_t required_scratch = HasPrecond
                ? gmres_preconditioned_scratch_size(n, restart)
                : gmres_scratch_size(n, restart);
            if (scratch.size() < required_scratch) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gmres_solve scratch span too small");
            }
#if !defined(KEISAN_NO_CHECKS)
            detail::validate_krylov_aliasing(A, b, x, scratch);
#endif
            if (n == 0) {
                return KrylovResult<RealT>{true, 0, RealT{0}, false, KrylovStatus::converged};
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
                std::span<VecT> zero_in = scratch.subspan(0, n);
                std::span<VecT> zero_out = scratch.subspan(n, n);
                std::fill_n(zero_in.data(), n, VecT{0});
                spmv(A, std::span<const VecT>(zero_in.data(), n), zero_out);
                const RealT zero_candidate_norm = norm_l2(std::span<const VecT>(zero_out.data(), n));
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

            // Partition scratch buffer:
            // V: (restart + 1) * n
            // H: (restart + 1) * restart  (stored column-major: H(i, j) = H[j * (restart + 1) + i])
            // cs: restart
            // sn: restart
            // g: restart + 1
            // y: restart
            // z (preconditioned only): n
            const std::size_t ldH = restart + 1;
            std::span<VecT> V_all = scratch.subspan(0, (restart + 1) * n);
            std::span<VecT> H = scratch.subspan((restart + 1) * n, ldH * restart);
            std::span<VecT> cs_buf = scratch.subspan((restart + 1) * n + ldH * restart, restart);
            std::span<VecT> sn_buf = scratch.subspan((restart + 1) * n + ldH * restart + restart, restart);
            std::span<VecT> g = scratch.subspan((restart + 1) * n + ldH * restart + 2 * restart, restart + 1);
            std::span<VecT> y = scratch.subspan((restart + 1) * n + ldH * restart + 3 * restart + 1, restart);
            std::span<VecT> z{};
            if constexpr (HasPrecond) {
                z = scratch.subspan(gmres_scratch_size(n, restart), n);
            } else {
                (void)apply_precond;
            }

            auto V_col = [&](std::size_t col) noexcept -> std::span<VecT> {
                return V_all.subspan(col * n, n);
            };
            auto H_at = [&](std::size_t row, std::size_t col) noexcept -> VecT& {
                return H[col * ldH + row];
            };

            RealT beta = RealT{0};
            RealT res_norm = RealT{0};

            // Recompute residual r0 = b - A * x into V_col(0) (use V_col(1) temporarily for A*x)
            auto recompute_residual = [&](std::size_t iters, bool notify_observer, KrylovResult<RealT>& result) -> bool {
                std::span<VecT> v0 = V_col(0);
                std::span<VecT> tmp = V_col(1);
                spmv(A, x, tmp);
                assign_into(v0.data(), n, std::span<const B_T>(b.data(), n) - std::span<const VecT>(tmp.data(), n));

                beta = norm_l2(v0);
                res_norm = beta;
                if (!std::isfinite(beta)) {
                    result = KrylovResult<RealT>{false, iters, res_norm, false, KrylovStatus::non_finite};
                    return true;
                }
                if constexpr (HasObserver) {
                    if (notify_observer) {
                        observer(std::size_t{0}, res_norm);
                    }
                }
                if (res_norm <= tol_abs) {
                    result = KrylovResult<RealT>{true, iters, res_norm, false, KrylovStatus::converged};
                    return true;
                }
                return false;
            };

            KrylovResult<RealT> early_result{};
            if (recompute_residual(0, true, early_result)) {
                return early_result;
            }
            detail::StagnationTracker<RealT> stagnation(res_norm, 10, false);
            if (max_iters == 0) {
                return KrylovResult<RealT>{false, 0, res_norm, false, KrylovStatus::max_iterations};
            }

            auto normalize_col = [&](std::span<VecT> col, RealT norm) {
                const RealT inv = RealT{1} / norm;
                if (std::isfinite(inv)) {
                    assign_into(col.data(), n, static_cast<VecT>(inv) * std::span<const VecT>(col.data(), n));
                } else {
                    assign_into(col.data(), n, std::span<const VecT>(col.data(), n) / static_cast<VecT>(norm));
                }
            };

            std::size_t total_iters = 0;

            while (total_iters < max_iters) {
                std::span<VecT> v0 = V_col(0);
                if (total_iters > 0 && recompute_residual(total_iters, false, early_result)) {
                    return early_result;
                }

                normalize_col(v0, beta);
                std::fill_n(g.data(), g.size(), VecT{0});
                g[0] = static_cast<VecT>(beta);

                std::size_t inner_dim = 0;
                bool cycle_stagnated = false;
                bool cycle_breakdown = false;
                for (std::size_t j = 0; j < restart && total_iters < max_iters; ++j) {
                    std::span<VecT> vj = V_col(j);
                    std::span<VecT> w = V_col(j + 1);
                    if constexpr (HasPrecond) {
                        apply_precond(std::span<const VecT>(vj.data(), n), z);
                        if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                        }
                        spmv(A, z, w);
                    } else {
                        spmv(A, vj, w);
                    }
                    if (!detail::all_finite(std::span<const VecT>(w.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }

                    // Modified Gram-Schmidt
                    for (std::size_t i = 0; i <= j; ++i) {
                        std::span<VecT> vi = V_col(i);
                        const VecT hij = static_cast<VecT>(dot_conj(vi, w));
                        if (!detail::finite_scalar_value(hij)) {
                            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                        }
                        H_at(i, j) = hij;
                        assign_into(w.data(), n, std::span<const VecT>(w.data(), n) - hij * std::span<const VecT>(vi.data(), n));
                    }

                    const RealT h_next = norm_l2(w);
                    if (!std::isfinite(h_next)) {
                        return KrylovResult<RealT>{false, total_iters, h_next, false, KrylovStatus::non_finite};
                    }
                    H_at(j + 1, j) = static_cast<VecT>(h_next);
                    if (h_next > RealT{0}) {
                        normalize_col(w, h_next);
                    }

                    // Apply previous Givens rotations to column j of H
                    for (std::size_t i = 0; i < j; ++i) {
                        const RealT c_i = std::real(cs_buf[i]);
                        const VecT s_i = sn_buf[i];
                        const VecT h_ij = H_at(i, j);
                        const VecT h_i1j = H_at(i + 1, j);
                        if constexpr (detail::is_complex_v<VecT>) {
                            H_at(i, j) = c_i * h_ij + s_i * h_i1j;
                            H_at(i + 1, j) = -std::conj(s_i) * h_ij + c_i * h_i1j;
                        } else {
                            H_at(i, j) = c_i * h_ij + s_i * h_i1j;
                            H_at(i + 1, j) = -s_i * h_ij + c_i * h_i1j;
                        }
                    }

                    // Compute new Givens rotation for (H(j, j), H(j+1, j))
                    RealT c_j = RealT{1};
                    VecT s_j{0};
                    VecT r_diag{0};
                    detail::apply_givens_rotation(H_at(j, j), H_at(j + 1, j), c_j, s_j, r_diag);
                    const RealT abs_r_diag = std::abs(r_diag);
                    if (!std::isfinite(abs_r_diag)) {
                        return KrylovResult<RealT>{false, total_iters, abs_r_diag, false, KrylovStatus::non_finite};
                    }
                    if (abs_r_diag == RealT{0}) {
                        return KrylovResult<RealT>{false, total_iters, beta, false, KrylovStatus::breakdown};
                    }
                    cs_buf[j] = static_cast<VecT>(c_j);
                    sn_buf[j] = s_j;
                    H_at(j, j) = r_diag;
                    H_at(j + 1, j) = VecT{0};

                    // Apply new Givens rotation to g
                    const VecT g_j = g[j];
                    g[j] = c_j * g_j;
                    if constexpr (detail::is_complex_v<VecT>) {
                        g[j + 1] = -std::conj(s_j) * g_j;
                    } else {
                        g[j + 1] = -s_j * g_j;
                    }

                    ++total_iters;
                    inner_dim = j + 1;
                    res_norm = std::abs(g[j + 1]);
                    if (!std::isfinite(res_norm)) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    if constexpr (HasObserver) {
                        observer(total_iters, res_norm);
                    }
                    if (res_norm <= tol_abs) {
                        break;
                    }
                    if (h_next == RealT{0}) {
                        cycle_breakdown = true;
                        break;
                    }
                    if (stagnation.update(res_norm)) {
                        cycle_stagnated = true;
                        break;
                    }
                }

                // Back-substitution for upper triangular H(0:inner_dim, 0:inner_dim) * y = g(0:inner_dim)
                for (std::size_t idx = inner_dim; idx-- > 0;) {
                    VecT sum = g[idx];
                    for (std::size_t k = idx + 1; k < inner_dim; ++k) {
                        sum -= H_at(idx, k) * y[k];
                    }
                    const VecT diag = H_at(idx, idx);
                    if (std::abs(diag) == RealT{0}) {
                        return KrylovResult<RealT>{false, total_iters, beta, false, KrylovStatus::breakdown};
                    }
                    const VecT y_val = sum / diag;
                    if constexpr (detail::is_complex_v<VecT>) {
                        if (!std::isfinite(std::real(y_val)) || !std::isfinite(std::imag(y_val))) {
                            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                        }
                    } else {
                        if (!std::isfinite(y_val)) {
                            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                        }
                    }
                    y[idx] = y_val;
                }

                // Stage candidate x update before committing so non_finite leaves x untouched
                if constexpr (HasPrecond) {
                    std::fill_n(z.data(), n, VecT{0});
                    for (std::size_t j = 0; j < inner_dim; ++j) {
                        assign_into(z.data(), n, std::span<const VecT>(z.data(), n) + y[j] * std::span<const VecT>(V_col(j).data(), n));
                    }
                    if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    std::span<VecT> precond_u = V_col(0);
                    apply_precond(std::span<const VecT>(z.data(), n), precond_u);
                    if (!detail::all_finite(std::span<const VecT>(precond_u.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    assign_into(z.data(), n, std::span<const VecT>(x.data(), n) + std::span<const VecT>(precond_u.data(), n));
                    if (!detail::all_finite(std::span<const VecT>(z.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    assign_into(x.data(), n, std::span<const VecT>(z.data(), n));
                } else {
                    std::span<VecT> x_cand = V_col(inner_dim);
                    assign_into(x_cand.data(), n, std::span<const VecT>(x.data(), n));
                    for (std::size_t j = 0; j < inner_dim; ++j) {
                        assign_into(x_cand.data(), n, std::span<const VecT>(x_cand.data(), n) + y[j] * std::span<const VecT>(V_col(j).data(), n));
                    }
                    if (!detail::all_finite(std::span<const VecT>(x_cand.data(), n))) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::non_finite};
                    }
                    assign_into(x.data(), n, std::span<const VecT>(x_cand.data(), n));
                }

                if (res_norm <= tol_abs) {
                    KrylovResult<RealT> verified{};
                    if (recompute_residual(total_iters, false, verified)) {
                        return verified;
                    }
                    if (total_iters >= max_iters) {
                        return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::max_iterations};
                    }
                    continue;
                }
                if (cycle_breakdown) {
                    return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::breakdown};
                }
                if (cycle_stagnated) {
                    return KrylovResult<RealT>{false, total_iters, res_norm, true, KrylovStatus::stagnated};
                }
            }

            return KrylovResult<RealT>{false, total_iters, res_norm, false, KrylovStatus::max_iterations};
        }
    } // namespace detail

    // Zero-malloc Restarted GMRES(m) (requires scratch.size() >= gmres_scratch_size(A.rows(), restart); b and x must not alias)
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::gmres_solve_impl<false, false>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, detail::NoopObserverTag{}, restart, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::gmres_solve_impl<false, true>(
            A, b, x, scratch, detail::IdentityPrecondTag{}, std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol
        );
    }

    // Zero-malloc Right-Preconditioned Restarted GMRES(m) (requires scratch.size() >= gmres_preconditioned_scratch_size(A.rows(), restart); b and x must not alias)
    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::gmres_solve_impl<true, false>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), detail::NoopObserverTag{}, restart, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return detail::gmres_solve_impl<true, true>(
            A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, scratch, restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, scratch, std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(
            A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), restart, rtol, max_iters, atol
        );
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        std::span<VecT> scratch,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(
            A.view(), b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol
        );
    }

    // WorkspaceArena overloads for Restarted GMRES(m) (b and x must not alias)
    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_preconditioned_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        CsrMatrixView<MatT, IndexT> A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        auto guard = arena.scope();
        auto scratch = arena.allocate<VecT>(gmres_preconditioned_scratch_size(A.rows(), restart));
        return gmres_solve(A, b, x, scratch, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT>
        requires (!std::is_const_v<VecT>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, arena, restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename ObserverFn>
        requires (!std::is_const_v<VecT> && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, arena, std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn>
        requires (!std::is_const_v<VecT> && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), restart, rtol, max_iters, atol);
    }

    template<typename MatT, typename IndexT, typename B_T, typename VecT, typename PrecondFn, typename ObserverFn>
        requires (!std::is_const_v<VecT>
            && std::invocable<PrecondFn&, std::span<const VecT>, std::span<VecT>>
            && detail::KrylovObserver<ObserverFn, real_of_t<VecT>>)
    inline KrylovResult<real_of_t<VecT>> gmres_solve(
        const CsrMatrix<MatT, IndexT>& A,
        std::span<B_T> b,
        std::span<VecT> x,
        WorkspaceArena& arena,
        PrecondFn&& apply_precond,
        ObserverFn&& observer,
        std::size_t restart = 30,
        real_of_t<VecT> rtol = static_cast<real_of_t<VecT>>(1e-8),
        std::size_t max_iters = 1000,
        real_of_t<VecT> atol = static_cast<real_of_t<VecT>>(0)
    ) {
        return gmres_solve(A.view(), b, x, arena, std::forward<PrecondFn>(apply_precond), std::forward<ObserverFn>(observer), restart, rtol, max_iters, atol);
    }

} // namespace keisan
