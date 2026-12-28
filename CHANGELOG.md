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

### Added (Header Modularization, GEMM, Matrix-Free, `contract_nd` & ADR-0002 SIMD Expansion)

- Reorganize headers under dedicated module directories in `include/keisan/` (`config/`, `core/`, `gemm/`, `matrix_free/`, `mem/`, `reduce/`, `simd/`, `sparse/`, `tensor/`, `views/`) while preserving the umbrella `keisan.hpp` and top-level module headers (`be1ccad`).
- Add general Level-3 BLAS cache-blocked `gemm` with L1/L2/L3 cache-panel packing micro-kernels (`include/keisan/gemm.hpp`, `gemm/{pack,micro_kernel,gemm}.hpp`): `Transpose`, `GemmBlockParams`, `default_gemm_block_params`, `gemm_scratch_size`, and scratch / `WorkspaceArena` / convenience overloads with overflow-checked packing buffers and `KEISAN_STRICT_ZERO_MALLOC` fallback.
- Add arbitrary-rank tensor contraction engine `contract_nd` (`include/keisan/tensor/contract_nd.hpp`).
- Add mesh/element-aware `matrix_free` scheduler (`include/keisan/matrix_free.hpp`, `matrix_free/{cell_batch,coloring,scheduler}.hpp`): `MeshCellConnectivity`, `InteriorFaceInfo`, `BoundaryFaceInfo`, `EntityBatchView`, `gather_cell_batch` / `scatter_add_cell_batch`, `gather_face_side_batch` / `scatter_add_face_side_batch`, exact deterministic CSR greedy coloring (`ColorPartition`, `ColorPartitionView`, `color_entities_exact`, `build_cell_coloring`, `build_interior_face_coloring`, `build_boundary_face_coloring`), and conflict-free `cell_loop` / `interior_face_loop` / `boundary_face_loop` / `matrix_free_loop`.
- Record [ADR 0002](docs/adr/0002-simd-scope-expansion.md) and expand `include/keisan/simd/`:
  - Split backends across `backends/{avx512,avx,sse2,neon,std_simd,scalar}.hpp` plus cross-backend helpers in `simd/ops.hpp`.
  - Add SIMD integer support (`int32_t`, `uint32_t`, `int64_t`, `uint64_t`) in `simd/integers.hpp`.
  - Add reduced-precision `float16_t` and `bfloat16_t` storage types, bit-exact conversion helpers, and bulk `f32_to_f16` / `f16_to_f32` / `f32_to_bf16` / `bf16_to_f32` conversions (raw pointer and `std::span`) in `simd/half.hpp`.
  - Expand `SimdVec<std::complex<T>>` in `simd/complex.hpp` with `real`, `imag`, `conj`, `conj_mul`, `mag2`, `norm`, `abs`, `arg`, `fma`, `reduce_add`, and NEON `vld2q`/`vst2q` interleaved loads/stores (with `vld2q`–`vld4q`/`vst2q`–`vst4q` used in `tensor/transpose.hpp` and `reduce/public_api.hpp`).
  - Add lane-wise `<cmath>`-style batch SIMD math (`include/keisan/simd/math/{common,exp_log,hyp,pow,special,trig,trig_reduce}.hpp`): `exp`, `exp2`, `expm1`, `log`, `log2`, `log1p`, `pow`, `sin`, `cos`, `tan`, `sincos`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `erf`, `erfc`, `lgamma`, and `tgamma`, including native AVX-512F and ARM64 NEON fast paths (e.g., `erfcx_f32`, `lgamma_f32`, `all_of`).
- Add 4-way SIMD math benchmark (`benchmarks/simd_math_bench.cpp`) comparing `keisan++` against `xsimd`, `SLEEF`, and `std::*`, with optional CMake integration (`cmake/Xsimd.cmake`, `cmake/Sleef.cmake`, `KEISAN_BUILD_XSIMD_BENCH`, `KEISAN_BUILD_SLEEF_BENCH`) and HTML dashboards (`benchmarks/simd_math_dashboard.py`, `benchmarks/benchmark_dashboard.py`).

### Fixed & Verified (SIMD Math, GCC 16 & Proofs)

- Fix GCC 16 `-Werror=restrict` in `include/keisan/core/assign.hpp` by routing same-type, trivially-copyable `VecRef` copies through `std::memmove` on host (keeping the non-unrolled SIMD loop for expressions and avoiding overlap scratch/warnings).
- Fix GCC 16 `-Werror=dangling-reference` in `tests/unit/arch_overhaul_test.cpp` by binding `ColorPartitionView` locals before range-for iteration.
- Fix `lgamma` `+0.0` root guards (`x == 1`, `x == 2`), `erf_f64` double-double tail compensation, AVX-512F-without-DQ `_kand_mask8` compile issue, and `__AVX2__ && !__AVX512F__` guards.
- Add unit, E2E, and differential verification targets: `keisan_arch_overhaul_test`, `keisan_simd_types_test`, `keisan_simd_math_elementary_test`, `keisan_simd_math_special_test`, `keisan_e2e_test`, 256-bit MPFR math oracles (`keisan_elementary_math_oracle_test`, `keisan_special_math_oracle_test`), coefficient checker `scripts/verify_math_coefficients.py`, and Lean 4 module `verification/lean/KeisanProofs/SimdMathInvariants.lean` (expanding `verification/lean/KeisanProofs/` to 8 modules and 46 theorems).
