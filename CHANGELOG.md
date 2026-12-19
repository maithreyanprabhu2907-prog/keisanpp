# Changelog

All notable changes to `keisan++` are documented here. The project follows semantic versioning for the public headers.

## Unreleased

### Robustness

- Validate CSR sparsity patterns against the analyzed pattern in `Ilu0Preconditioner::factorize()` and `update()`, and expose preconditioner status/diagnostic queries.
- Validate Krylov scratch/input/output aliasing and stage non-finite/failed iterates so `converged` is reported only after true-residual verification.
- Reject non-finite BlockJacobi inverse blocks and unstable pivot reciprocals, falling back to identity with diagnostics.
- Treat only same-type spans as exact in-place preconditioner updates; reject same-size type-punning and partial overlaps.
- Make view constructors consistently checked independent of `NDEBUG` and disable checks cleanly under `KEISAN_NO_CHECKS`.
- Add cheap runtime validation for `StridedSpan` construction/`subspan()` and raw-pointer `SoaBatchView` setup independent of `NDEBUG`; those checked setup paths are no longer `noexcept`, while hot element accessors remain `noexcept` and precondition-only.

### Testing and Assurance

- Add semantic fuzz oracles for sparse solvers/preconditioners and views.
- Add Krylov overload conformance, preconditioner state-transition, and no-checks Debug regression tests.
- Scan Lean sources for `sorry`/`admit`/`axiom` in the assurance script and qualify Lean proofs as model-level only.
- Add installed-package `find_package(keisan)` consumer smoke test and nightly fuzzing workflow.
