# Glossary

Canonical domain terminology for `keisanpp` assurance evidence tiers and solver/preconditioner states.

## Assurance Evidence Tiers

### Proved
An unbounded deductive theorem or invariant checked in a formal proof assistant or CHC verifier over a stated mathematical model or lowered IR kernel and explicit preconditions.

### Equivalence-Checked
A bounded or translation-validated IR equivalence check establishing that two implementations (such as a scalar reference kernel and a SIMD-vectorized kernel) produce identical results under stated flags and bounds.

### Round-Off Bounded
An automated worst-case IEEE-754 floating-point error bound computed over a stated input domain, rounding mode, and conditioning assumption.

### Tested
A compiled binary result that passed named unit, differential, sanitizer, or fuzz-replay checks on a pinned platform configuration.

### Uncovered
Any code path, ISA, macro configuration, or property that was skipped, timed out, or lacks verification evidence (fail-closed default).

## Solver & Preconditioner States

### Converged (`converged`)
Solver status indicating the computed residual norm satisfies the caller's tolerance criteria; does not guarantee a bound on solution error without matrix conditioning assumptions.

### Max Iterations (`max_iterations`)
Solver status indicating the iteration budget was exhausted before reaching tolerance; the last completed iterate is retained in the output vector.

### Stagnated (`stagnated`)
Solver status indicating progress stalled before reaching tolerance; the last completed iterate is retained in the output vector.

### Breakdown (`breakdown`)
Solver status indicating a recurrence coefficient or inner GMRES solve broke down before reaching tolerance; the last completed iterate is retained in the output vector.

### Non-Finite (`non_finite`)
Solver status indicating a NaN or infinity was encountered during iteration; candidate updates are staged and validated before committing so the output vector retains the last finite iterate.

### Singular (`singular`)
Factorization or preconditioner status indicating a zero or non-finite pivot or matrix entry; in batched SoA operations, failing lanes leave their output untouched while prior non-singular lanes commit, whereas Jacobi preconditioner setup substitutes `1.0` and block-Jacobi setup substitutes an identity block for singular or non-finite diagonals or blocks.

### Uninitialized (`uninitialized`)
Preconditioner status indicating `setup()`/`analyze()`/`factorize()` has not completed successfully; `apply()` rejects this state with `std::logic_error`.
