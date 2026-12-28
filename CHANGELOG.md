# Changelog

All notable changes to `keisan++` are documented here. The project follows semantic versioning for the public headers.

## Unreleased

### Added (§3.2 Expression Templates, Aliasing, Evaluation & N-D Views)

- Record [ADR 0003](docs/adr/0003-expression-aliasing-nd-views.md) and promote `TensorViewND<T, Rank>` and `DynTensorView<T>` into `include/keisan/views.hpp` (`views/tensor_view_nd.hpp`), breaking the `views/checks.hpp` ↔ `ktensor.hpp` include cycle while re-exporting via `tensor/contract_nd.hpp`, and adding explicit `view_as_nd()` / converting constructors from `MatrixView` and `TensorView3D` with checked stride narrowing (#63).
- Add lightweight compile-time `keisan::evaluator_traits<Expr>` (`is_contiguous`, `has_unit_inner_stride`, `alignment`, `cost_hint`, `unroll_hint`, `is_trivially_copyable`, `is_sycl_compatible`, `static_extent`) preserving `TriviallyCopyable` / SYCL compatibility (#64).
- Add `keisan::noalias(dst)` (`NoAliasProxy<Dst>`) across 1D containers/views (`std::vector`, `std::array`, `std::span`, `StridedSpan` with `<<=`, `+=`, `-=`, `*=`, `/=`), `MatrixView`, `TensorView3D`, `TensorViewND`, `DynTensorView`, `matvec`, `matvec_transposed`, `gemm`, `contract_axis`, `contract_axis_batched`, and `contract_nd`, backed by pure `noexcept` leaf checks (`check_disjoint_range`, `strided_span_byte_size_checked`, `view_byte_span_*_checked`, `view_signed_byte_range_nd_checked`) wired into `KEISAN_ASSERT_NO_ALIAS` / `KEISAN_ASSERT_ND_NO_ALIAS` (#64, #66).
- Add zero-allocation N-D strided view operations (`slice`, negative-stride `reverse`, `permute`/`transpose`, contiguous/overflow-checked `reshape`, `squeeze`/`unsqueeze`) and bidirectional C++23 `std::mdspan` interop (`layout_right`, `layout_left`, `layout_stride`) on both `TensorViewND` and `DynTensorView` (#65).
- Add NumPy-rule lazy N-D broadcasting (`broadcast_to`) and `TriviallyCopyable` unary/binary/ternary expression templates on `TensorViewND<T, Rank>` (`dst <<= expr`, `noalias(dst) <<= expr`, `assign(dst, expr)` with scratch/`WorkspaceArena`), plus direct strided/overlap-safe assignment for `DynTensorView<T>` (#67).
- Add shared `keisan::StructuredSolveStatus` (`ok`, `singular`, `non_finite`, `non_finite` absorbing) and dense-backed non-owning structured matrix views: `DiagonalView` (`matvec`, `diagonal_solve`, `diagonal_left_scale`, `diagonal_right_scale`, `to_dense`; #68), `TriangularView` (`Lower`/`Upper`/`UnitLower`/`UnitUpper`, `None`/`Transpose`/`ConjTranspose`, `matvec`, `triangular_solve`, `triangular_copy`, `triangular_scale`, `triangular_product`, `to_dense`; #69), and `SelfAdjointView` (symmetric and complex Hermitian with real diagonal projection, `matvec`, `self_adjoint_product`, `to_dense`; #70).
- Ignore generated `*.html` reports and untrack local `docs/research/` notes in `.gitignore`.

### Robustness

- Validate `gemm` packing buffer size arithmetic (`checked_size_mul` / `checked_size_add`), fix contiguous stride overflow saturation and outermost `{PTRDIFF_MAX + 1}` handling in `views/checks.hpp`, and guard `report_nd_view_error` / GCC 16 `assign_nd_flat_simd_loop` host cloning under `-Werror`.
- Validate CSR sparsity patterns against the analyzed pattern in `Ilu0Preconditioner::factorize()` and `update()`, and expose preconditioner status/diagnostic queries.
- Validate Krylov scratch/input/output aliasing and stage non-finite/failed iterates so `converged` is reported only after true-residual verification.
- Reject non-finite BlockJacobi inverse blocks and unstable pivot reciprocals, falling back to identity with diagnostics.
- Treat only same-type spans as exact in-place preconditioner updates; reject same-size type-punning and partial overlaps.
- Make view constructors consistently checked independent of `NDEBUG` and disable checks cleanly under `KEISAN_NO_CHECKS`.
- Add cheap runtime validation for `StridedSpan` construction/`subspan()` and raw-pointer `SoaBatchView` setup independent of `NDEBUG`; those checked setup paths are no longer `noexcept`, while hot element accessors remain `noexcept` and precondition-only.

### Testing and Assurance

- Add §3.2 unit, death, Eigen 5.0 differential, SYCL `TriviallyCopyable`, and end-to-end tests (`roadmap_32_e2e_test.cpp`), extend `fuzz_views` (N-D ops, broadcasting, all 4 `TriangularMode` values, real/Hermitian `SelfAdjointView`) and `fuzz_kcore` (`noalias` modes) with deterministic corpus seeds, and register all §3.2 symbols/contracts/coverage in `verification/manifest/` (#71).
- Expand SeaHorn verification to 23 suites (4 unbounded CHC `sea pf` + 19 bounded-safety BMC `sea bpf`, all `unsat` + non-vacuous `sat`) and Alive2 IR equivalence checks to 10 harnesses wired into `verification/scripts/run_all.sh`.
- Fix `check_api_inventory.py` template-argument stripping for out-of-line constructor declarations and deduplicate shared `MatrixView` helpers (`is_matrix_view`, `matrix_view_byte_span`, `copy_contiguous_to_matrix_view`).
- Add semantic fuzz oracles for sparse solvers/preconditioners and views.
- Add Krylov overload conformance, preconditioner state-transition, and no-checks Debug regression tests.
- Scan Lean sources for `sorry`/`admit`/`axiom` in the assurance script and qualify Lean proofs as model-level only.
- Add installed-package `find_package(keisan)` consumer smoke test and nightly fuzzing workflow.
