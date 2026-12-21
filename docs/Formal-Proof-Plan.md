# Formal Verification and Assurance Plan

**Status:** Implemented and verified across all 5 waves ([ADR 0001](adr/0001-seam-aligned-hybrid-assurance.md), [full-coverage-proof-map.md](wayfinder/full-coverage-proof-map.md), [coverage.yaml](../verification/manifest/coverage.yaml)). Latest fail-closed run (`2026-12-15T16:56:16+05:30`, [`assurance-report.json`](../verification/reports/assurance-report.json)): SeaHorn `Proved` (9/9 `unsat` + non-vacuous `sat`, pinned `@sha256:c5c595f8...`), Lean 4 model proofs `Proved` (zero `sorry`/`admit`/`axiom` declarations; model-level only — see [Verification.md](Verification.md#lean-model-scope)), Alive2 `Equivalence-Checked` (9/9 `ksimd_equiv` + 2/2 `soa_chunk_equiv`), FPTaylor `Round-Off Bounded`, 256-bit MPFR `Round-Off Bounded`, CTest/Macro Matrix/Fuzz `Tested`. Proof-level mutation sanity checks (`verification/scripts/test_proof_mutants.sh`) and pre-push/CI formal gates are active.
**Audience:** `keisanpp` maintainers, scientific-computing adopters, and reviewers of assurance claims.
**Scope:** A practical, license-compatible path toward strong, reproducible assurance for the C++20 implementation without claiming that one theorem prover verifies all of C++, SIMD, compilers, and hardware.

## 1. Executive recommendation

Adopt a **4-layer seam-aligned hybrid assurance architecture** ([ADR 0001](adr/0001-seam-aligned-hybrid-assurance.md)) scoped initially to a concrete **16-week vertical slice** (`WorkspaceArena`, `views` bounds/strides, `validate_csr_*`, `kreduce` `REPRODUCIBLE`/`COMPENSATED`, `ktensor` batched SoA chunk equivalence, and `sparse` Krylov status invariants on `float`/`double`):

1. **Pure Non-Throwing Leaf-Kernel Seam:** Isolate core allocation, bounds/stride, and CSR validation checks into pure, `noexcept`, zero-malloc leaf functions returning explicit status codes/structs, keeping `KEISAN_THROW_OR_ABORT`, `std::span`/`mdspan`, and `#pragma omp parallel for` in thin C++20 public wrappers.
2. **LLVM-IR Verification (Clang 23 / SeaHorn / Alive2):**
   - **SeaHorn (`sea pf`)** on Clang LLVM IR for unbounded integer/pointer safety on loop-free/scalar bounds (`WorkspaceArena`, `views`), and **`sea bpf` + Lean 4** for `validate_csr_*` array loops (deferring `Low*`/`KaRaMeL` C extraction).
   - **Alive2 (`alive-tv`, built from source in CI)** on `<N x T>` LLVM IR to prove scalar-vs-SIMD equivalence (`ktensor` `simd_chunk`, `ksimd`).
   - *(Optional Stage 1 pilot)*: Evaluate **ESBMC (`--goto2lean`)** vs. **CBMC** on a single leaf kernel (`WorkspaceArena::allocate` or `views` bounds) only if needed alongside SeaHorn; avoid maintaining duplicate C++ model-checking infrastructure.
3. **Numerical & Algorithmic Proofs (Lean 4 / FPTaylor / MPFR):**
   - **Lean 4 + mathlib4 (Apache-2.0)** for mathematical specifications, `REPRODUCIBLE` binary-tree parenthesization (`MAX_DEPTH = 7`), and Krylov state-machine invariants.
   - **FPTaylor (MIT)** + **256-bit MPFR (LGPL-3.0+, dev/CI only)** for `FAST`/`COMPENSATED` (`NeumaierAcc`) and `OpFma` worst-case round-off error bounds (splitting `0.5 ulp` hardware FMA vs. unfused `a * b + c` fallback) and differential testing.
4. **Pinned Baseline, Sanitizers & Macro Gate:** Pin **Arch Linux** (immutable container digest), Clang as the primary IR-checked compiler, GCC at the **Tested** tier, `-fno-fast-math -ffp-contract=off` (round-to-nearest-even, no FTZ/DAZ), fail-closed AVX-512F/NEON runtime reporting, ASan/UBSan/LSan, TSan, Eigen comparisons, fuzz replay, and the full 5-macro build/test matrix (`KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_INTRINSICS`, `KEISAN_NO_STD_SIMD`, `KEISAN_NO_EXCEPTIONS`, `KEISAN_NO_CHECKS`).
5. **Release Assurance Report:** Label every API/path using the canonical evidence tiers from [`GLOSSARY.md`](../GLOSSARY.md) (`Proved`, `Equivalence-Checked`, `Round-Off Bounded`, `Tested`, `Uncovered`) and enumerate all assumptions.

This avoids C++20 template/AST/concept front-end fragility in source-level model checkers, keeps 100% of the toolchain compatible with AGPLv3 + commercial dual-licensing, and fits one full-time engineer's 16-week capacity. Compiler codegen (especially GCC), `libm` transcendentals, `std::simd` internals, OpenMP runtime scheduling, and CPU hardware remain in the **Tested** tier or trusted computing base (TCB).

## 2. Current repository foundation

The plan extends—rather than replaces—the verification already present:

- **Public modules (`include/keisan/keisan.hpp`):** `kcore`, `kmem`, `kreduce`, `ktensor`, `views`, `sparse`, and **`ksimd`** (7 modules total; `SimdTraits<T>::is_supported` is `true` for `float` and `double`, while complex and integer types use scalar paths).
- [`Verification.md`](Verification.md) describes an Eigen 5.0.0 comparison suite covering `kcore`, `kmem`, `kreduce`, `ktensor`, `views`, and `sparse`, with documented edge cases and numerical tolerances.
- `tests/` includes GoogleTest contract, unit, property, differential (Eigen/MPFR), death, and optional SYCL tests.
- `tests/fuzz/` contains structure-aware fuzz targets and checked-in replay corpora.
- [`CMakeLists.txt`](../CMakeLists.txt) provides scalar/no-intrinsics, optional AVX2/AVX-512 and SYCL configurations, and `KEISAN_BUILD_MACRO_MATRIX_TESTS` covering all 5 documented macros (`KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_CHECKS`, `KEISAN_NO_INTRINSICS`, `KEISAN_NO_STD_SIMD`, `KEISAN_NO_EXCEPTIONS`).
- [`AGENTS.md`](../AGENTS.md) documents the pre-commit gates (ASan/UBSan/LSan, TSan, fuzz replay, `clang-tidy-diff`, and the macro matrix) and pre-push checks (GCC Release, differential `-O0`/`-O3`/`-O3 no-alias` oracle, Eigen comparison, sanitizers, fuzz replay, and macro builds).

These are strong engineering controls, but they are not formal proofs. The assurance plan makes that distinction explicit.

## 3. Decision-relevant toolchain choices

### 3.1 Lean 4 and mathlib4 (Apache-2.0)

**Role:** Define API semantics, mathematical objects, preconditions/postconditions, invariants, `REPRODUCIBLE` reduction-tree theorems, Krylov state-machine invariants, and `sea bpf` loop-invariant verification.

**Good fit:** Lean models finite indices, vectors, matrices, CSR structures, reduction trees, pivot invariants, and solver state machines, and independently checks proof terms (`bv_decide` uses MIT-licensed CaDiCaL for LRAT proofs).

**Limit:** A Lean theorem proves only the stated model and assumptions; it does not prove that C++ headers implement the model unless bridged by IR verification. Lean's built-in `Float` is opaque in the kernel, so floating-point claims require an explicit IEEE-754 model or FPTaylor/Coq bounds.

**Policy:** Pin Lean and `mathlib4` versions via `lean-toolchain`, `lakefile.lean`, and `lake-manifest.json`. Treat changes to axioms, `sorry`, unsafe code, or proof dependencies as release-blocking.

### 3.2 SeaHorn & Alive2 (LLVM-IR layer)

**Role:** Primary implementation-to-model bridge on lowered Clang 23 LLVM IR over the pure, `noexcept` leaf-kernel seam.

- **SeaHorn (`sea pf` / `sea bpf`):** Proves unbounded integer/pointer memory safety for loop-free/scalar bounds (`WorkspaceArena`, `views`) and bounded/inductive array loops (`validate_csr_*` paired with Lean 4).
- **Alive2 (`alive-tv`, MIT, built from source in CI):** Equivalence-checks `<N x T>` LLVM IR between scalar reference kernels and SIMD-vectorized kernels (`ktensor` `simd_chunk`, `ksimd`).

**Limit:** Requires lowering C++20 wrappers to pure leaf kernels so LLVM IR is free of exceptions, `std::span` ABI noise, and OpenMP runtime calls. Clang is the IR-checked compiler; GCC remains in the **Tested** tier.

### 3.3 ESBMC and CBMC (Optional Stage 1 pilot only)

**Role:** Optional source-level bounded/inductive model checkers evaluated only if a direct C++ source check is needed alongside SeaHorn.

- **ESBMC (Apache-2.0):** Clang C/C++ front end with SMT IEEE-754 support and experimental `--goto2lean`.
- **CBMC (4-clause BSD):** Bounded model checker (`--unwind`); safe for internal dev/CI, though any redistribution of CBMC binaries/artifacts must satisfy its 4-clause BSD advertising clause.

**Feasibility gaps:** Neither mainline ESBMC nor CBMC natively verifies OpenMP (`#pragma omp`) or raw SIMD intrinsics without explicit stubs/lowering, and both struggle with C++20 concepts and heavy STL headers. Do not duplicate SeaHorn/Alive2 infrastructure unless a time-boxed Stage 1 pilot shows clear value.

### 3.4 Floating-point tools

- **FPTaylor (MIT):** Computes automated worst-case IEEE-754 round-off bounds over stated input domains, rounding mode, and conditioning assumptions for `FAST`/`COMPENSATED` (`NeumaierAcc`) and `OpFma`.
- **MPFR (LGPL-3.0+):** 256-bit high-precision dynamic differential test oracle. Must remain strictly in dev/CI test targets and out of commercial non-AGPL runtime distributions.
- **Lean 4 / Coq + Flocq + Gappa:** Keep Lean 4 as the primary proof assistant. Do not introduce Coq/Flocq (LGPL) + Gappa (CeCILL/GPL) unless FPTaylor + Lean 4 cannot discharge a critical numeric obligation.

### 3.5 Other tools, exclusions, and licensing boundaries

- **CompCert & VST (`clightgen`):** **Excluded.** CompCert is distributed under the **INRIA Non-Commercial License** and requires a paid commercial license from AbsInt for commercial use, which conflicts with `keisanpp`'s AGPLv3 + commercial dual-licensing model.
- **Frama-C / ACSL / Frama-Clang (LGPL-2.1):** Targets C / C++11 and lacks C++20 concepts/heavy STL; unsuitable for `keisan++` headers directly.
- **Vale (Apache-2.0) / TLA+ (MIT):** Supplemental only if hand-written assembly or abstract parallel protocols are later introduced.
- **Clang static analysis, `clang-tidy`, sanitizers, and fuzzing:** Essential static/dynamic evidence (**Tested** tier), not deductive proof.

## 4. Assurance claim and proof-status vocabulary

Every public claim must state the artifact, assumptions, and configurations covered, using the canonical evidence tiers from [`GLOSSARY.md`](../GLOSSARY.md):

| Tier | Meaning (per [`GLOSSARY.md`](../GLOSSARY.md)) |
|---|---|
| **`Proved`** | An unbounded deductive theorem or invariant checked in a formal proof assistant (Lean 4) or CHC verifier (SeaHorn) over a stated mathematical model or lowered IR kernel and explicit preconditions. |
| **`Equivalence-Checked`** | A bounded or translation-validated IR equivalence check (Alive2 `alive-tv`) establishing that two implementations (e.g., scalar reference kernel and SIMD-vectorized kernel) produce identical results under stated flags and bounds. |
| **`Round-Off Bounded`** | An automated worst-case IEEE-754 floating-point error bound (FPTaylor) computed over a stated input domain, rounding mode, and conditioning assumption. |
| **`Tested`** | A compiled binary result that passed named unit, differential (Eigen/MPFR), sanitizer, or fuzz-replay checks on a pinned platform configuration. |
| **`Uncovered`** | Any code path, ISA, macro configuration, or property that was skipped, timed out, or lacks verification evidence (fail-closed default). |

Do not collapse these tiers into a single “formally verified” badge. Record human review of specification-to-code mappings and assumptions as audit metadata alongside the tier.

## 5. Specification structure

Create a `verification/` tree that separates models, leaf-kernel harnesses, generated IR/artifacts, manifests, and reports:

```text
verification/
  lakefile.lean
  lean-toolchain
  specs/
  proofs/
  cpp/
    harnesses/
    stubs/
  manifest/
    coverage.yaml
    toolchain.yaml
  scripts/
  reports/
```

Keep generated files separate from hand-maintained specifications. Every public API entry in `manifest/coverage.yaml` should identify:

- Preconditions and postconditions.
- Valid sizes, extents, strides, alignment, aliasing, and lifetime assumptions.
- Numeric type and arithmetic semantics.
- Error/status behavior under each relevant macro.
- Scalar/SIMD/parallel implementation paths.
- The theorem, IR check, round-off bound, and tests that provide evidence.

Assumptions must be explicit. A harness must not `assume` away malformed input that the API claims to reject.

## 6. Obligations by subsystem

### `kmem` and `views`

- Isolate `WorkspaceArena::allocate` (`include/keisan/kmem.hpp`) overflow/capacity/alignment checks and `views` (`include/keisan/views.hpp`) bounds/stride/contiguity/overflow checks into pure `noexcept` leaf kernels verified with SeaHorn (`sea pf`).
- Note that `WorkspaceArena::allocate` enforces overflow/capacity checks even under `KEISAN_NO_CHECKS`, whereas `views` bounds/contiguity checks are gated by `!defined(KEISAN_NO_CHECKS)`.
- State that views borrow storage and require caller lifetime guarantees; the library cannot prove a caller did not construct a view from a dangling pointer.

### `kcore`

- Specify expression evaluation and assignment results, owned versus borrowed leaves, alias/overlap rules, scratch requirements, and no-write-before-validation behavior (`assign_fixed_extent_impl` validates sizes before writes and throws `std::bad_alloc` on partial-overlap fallback under `KEISAN_STRICT_ZERO_MALLOC`).
- Specify domain/error behavior for division and math functions.

### `kreduce`

- Specify empty-input semantics, accumulator types, integer overflow preconditions, and complex conjugation rules.
- Prove in Lean 4 that `REPRODUCIBLE` (`BLOCK_SIZE = 512`, `pairwise_tree_range` + `pairwise_tree_blocks_op` / `parallel_reproducible_reduce_op`, `MAX_DEPTH = 7`, `<= 128` leaves) covers each element exactly once with deterministic binary-tree parenthesization.
- Bound `FAST` (4× SIMD / 8× scalar accumulators) and `COMPENSATED` (`NeumaierAcc`) worst-case round-off error with FPTaylor and validate against 256-bit MPFR; do not infer error bounds from Eigen tolerances.

### `ksimd`

- Cover scalar, SSE2, AVX2/FMA, AVX-512, ARM64 NEON, and `std::simd` (`float` and `double` per `SimdTraits<T>::is_supported`).
- Use Alive2 (`alive-tv`) on Clang `<N x T>` LLVM IR to equivalence-check lane mapping, masked/tail handling, and load/store semantics against scalar reference kernels.
- Fail closed on AVX-512F/NEON runtime reporting when hardware is unavailable; `std::simd` internals remain in the **Tested** tier.

### `ktensor`

- Specify matrix/tensor extents, layout, overflow-safe index formulas, aliasing/scratch rules, gather/scatter, transpose round trips, and contraction behavior.
- Use Alive2 on `simd_chunk` (`ktensor` batched SoA) to equivalence-check SIMD lanes against scalar.
- **Batched SoA failure semantics (`include/keisan/ktensor.hpp`):** Both `try_solve_batched_soa_impl` / `solve_batched_soa_scalar_elem` and `try_lu_factor_batched_soa_impl` / `lu_factor_batched_soa_scalar_elem` use **per-element / per-chunk local staging**. Non-singular elements/lanes commit their outputs (`solution_soa_ptrs` or LU/`piv_stage`), while singular or non-finite elements/lanes leave their output untouched (`if (!chunk_singular[lane])`), and `run_batched_soa_kernel` stops at the first failing chunk/element (returning `BatchSolveResult{false, idx}` with prior non-singular lanes committed).

### `sparse`

- Formalize CSR invariants (`validate_csr_*`: `row_offsets`, terminal `nnz`, sorted/valid column indices) via `sea bpf` + Lean 4.
- Specify `spmv` semantics, `Ilu0Preconditioner::analyze()` (`analyzed_ = false` reset before validation/allocation), and `BlockJacobiPreconditioner::setup()` (identity block substitution on `singular` zero/non-finite pivot or entry, per [`GLOSSARY.md`](../GLOSSARY.md)).
- Formalize Krylov solver (`cg_solve_impl`, `gmres_solve_impl`, `bicgstab_solve_impl`) status transitions (`converged`, `max_iterations`, `stagnated`, `breakdown`, `non_finite`). A `converged` result implies the residual norm satisfies the caller's tolerance, not a solution-error bound without conditioning assumptions.

### OpenMP and concurrency

- Prove the disjoint output partitioning invariant for parallel workers and deterministic `REPRODUCIBLE` reduction ordering.
- OpenMP (`_OPENMP && !__SYCL_DEVICE_ONLY__`) runtime scheduling is outside SeaHorn/ESBMC/CBMC native support and remains in the **Tested** tier via TSan, stress tests, and cross-thread-count bitwise reproducibility checks.

### Macros and error modes

- Cover all 5 documented macros in `CMakeLists.txt` (`KEISAN_BUILD_MACRO_MATRIX_TESTS`): `KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_INTRINSICS`, `KEISAN_NO_STD_SIMD`, `KEISAN_NO_EXCEPTIONS`, and `KEISAN_NO_CHECKS`.
- Document caller preconditions under `KEISAN_NO_CHECKS` (where `KEISAN_CHECK_SIZE_EQ` compiles to `((void)0)`) and abort/trap behavior under `KEISAN_NO_EXCEPTIONS` (`assert(false && (msg)); std::abort()`, or `__builtin_trap()` under `__SYCL_DEVICE_ONLY__`).

## 7. Numerical contract policy

### Core floating-point policy

- **Pinned baseline:** IEEE-754 `float`/`double`, round-to-nearest-even, `-fno-fast-math -ffp-contract=off`, no FTZ/DAZ.
- **FMA / contraction policy (`OpFma`):** `OpFma` (`include/keisan/kcore.hpp`) delegates to `simd::fma`, which uses hardware FMA (`0.5 ulp`) when `__FMA__` / AVX-512 / NEON FMA is active, but **falls back to unfused `a * b + c`** in the scalar fallback (`include/keisan/ksimd.hpp`) and non-`__FMA__` SSE2/AVX2 paths. FPTaylor bounds and numerical specs must split hardware FMA vs. unfused `a * b + c` explicitly.
- **`REPRODUCIBLE` reductions:** Bitwise identical across the pinned GCC/Clang, SIMD, and OpenMP matrix.
- **`FAST` and `COMPENSATED`:** Documented worst-case error bounds (FPTaylor) + 256-bit MPFR differential tests.
- **Transcendentals (`std::<fn>`):** Pinned Linux/`libm` matrix with per-function **Tested** error bounds; cross-`libm` bitwise identity is not claimed.

### Integer policy

- Arithmetic results, dimension calculations, byte counts, and indices must be representable without signed overflow; checkable overflows must be rejected before writes. Define signed/unsigned mixed operations, narrowing, shifts, and `INT_MIN` edge behavior explicitly.

## 8. Solver failure-state policy

Per [`GLOSSARY.md`](../GLOSSARY.md) and `include/keisan/sparse.hpp`:

1. **Validation failure before writes:** Checked builds reject invalid dimensions/inputs before mutating output buffers.
2. **`max_iterations` / `stagnated` / `breakdown`:** The last completed iterate is retained in the output vector `x`.
3. **`non_finite` during an update:** In `cg_solve_impl`, `bicgstab_solve_impl`, and `gmres_solve_impl`, candidate `x` updates are computed and validated (`all_finite`) in caller-provided scratch before being committed, so on `non_finite` the output vector retains the last committed finite iterate (or the caller's initial finite `x` before the first commit). Convergence requires recomputing the true residual; zero-RHS shortcuts still validate `A * 0` and report `non_finite` if it is non-finite.
4. **`singular` (batched SoA / preconditioners):** In batched SoA operations, failing lanes leave their output untouched while prior non-singular lanes commit; in `JacobiPreconditioner` and `BlockJacobiPreconditioner`, singular/non-finite diagonals or blocks fall back to `1.0` / identity and are reported via `status()` and counters. Preconditioner `apply()` rejects uninitialized/failed-setup state with `std::logic_error`.

Do not claim strong rollback guarantees unless $O(n)$ input preservation or scratch-commit semantics are explicitly implemented and tested.

## 9. Proposed 16-week vertical-slice delivery stages

1. **Stage 0 — Claim boundary & macro baseline:** Inventory the vertical-slice APIs, pin the Arch Linux container digest + Clang 23 / GCC / `libm` / OpenMP matrix, close the `KEISAN_NO_STD_SIMD` CMake test gap, and freeze `GLOSSARY.md` + `ADR 0001`.
2. **Stage 1 — Seam extraction & IR pilot:** Extract pure `noexcept` leaf kernels for `WorkspaceArena`, `views`, and `validate_csr_*`; validate SeaHorn (`sea pf` / `sea bpf`) and Alive2 (`alive-tv`) in CI (plus optional ESBMC/CBMC comparison if needed).
3. **Stage 2 — Memory, views, and CSR foundations:** Prove overflow-safe allocation, view bounds/strides, and CSR validation invariants (`Proved`).
4. **Stage 3 — Numeric core and reductions:** Prove `REPRODUCIBLE` tree coverage/order in Lean 4 (`Proved`), compute `FAST`/`COMPENSATED` and `OpFma` (fused vs. unfused) bounds in FPTaylor (`Round-Off Bounded`), and cross-check with 256-bit MPFR (`Tested`).
5. **Stage 4 — SIMD refinements:** Equivalence-check `ktensor` `simd_chunk` and `ksimd` `<N x T>` kernels against scalar references with Alive2 (`Equivalence-Checked`) and run hardware runtime tests.
6. **Stage 5 — Krylov invariants & release assurance:** Prove Krylov state-machine invariants in Lean 4 (`Proved`), run TSan/ASan/UBSan/fuzz-replay/Eigen suites (`Tested`), generate `manifest/coverage.yaml` failing closed to `Uncovered`, and require independent review before customer-facing claims.

## 10. CI and release gate

The release pipeline must:

1. Build Lean 4 proofs with zero `sorry`, unreviewed axioms, or unsafe code.
2. Run SeaHorn (`sea pf` / `sea bpf`) and Alive2 (`alive-tv`) on the pinned Clang 23 LLVM-IR leaf-kernel targets.
3. Run FPTaylor bound checks and 256-bit MPFR differential tests.
4. Build and run all pinned C++ configurations, including all 5 macro-matrix families (`KEISAN_BUILD_MACRO_MATRIX_TESTS=ON`), CTest, Eigen comparisons, property/edge tests, fuzz replay, ASan/UBSan/LSan, and TSan.
5. Run hardware tests for every claimed SIMD backend or mark it `Uncovered` / not runtime-tested.
6. Emit a machine-readable assurance report mapping every API/path to its [`GLOSSARY.md`](../GLOSSARY.md) tier, failing closed to `Uncovered` on any skipped, timed-out, or unsupported check.

## 11. Customer-facing claims

Avoid “bulletproof,” “bug-free,” or “the entire C++ library is formally verified.” A defensible report states:

- Which mathematical and IR properties are **`Proved`** (Lean 4 / SeaHorn) and under what preconditions.
- Which SIMD-vs-scalar kernels are **`Equivalence-Checked`** (Alive2) and under what compiler flags.
- Which floating-point kernels are **`Round-Off Bounded`** (FPTaylor) and under what input domains and FMA assumptions.
- Which configurations, macros, compilers, and hardware backends are **`Tested`**.
- What remains **`Uncovered`** (caller lifetime violations, `libm` internals, `std::simd` internals, OpenMP runtime scheduling, GCC codegen, hardware faults).

## 12. References

- Architecture decision: [`adr/0001-seam-aligned-hybrid-assurance.md`](adr/0001-seam-aligned-hybrid-assurance.md)
- Canonical terminology: [`../GLOSSARY.md`](../GLOSSARY.md)
- Codebase & toolchain audit: [`research/formal-verification-plan-review.md`](research/formal-verification-plan-review.md)
- Repository verification baseline: [`Verification.md`](Verification.md)
- SIMD and macro documentation: [`ksimd.md`](ksimd.md)
- Build and macro matrix: [`../CMakeLists.txt`](../CMakeLists.txt)
- Current assurance gates: [`../AGENTS.md`](../AGENTS.md)
- Lean 4 + mathlib4: [leanprover-community/mathlib4](https://github.com/leanprover-community/mathlib4)
- SeaHorn: [seahorn/seahorn](https://github.com/seahorn/seahorn)
- Alive2: [AliveToolkit/alive2](https://github.com/AliveToolkit/alive2#readme)
- FPTaylor: [soarlab/FPTaylor](https://github.com/soarlab/FPTaylor)
- ESBMC & CBMC: [esbmc/esbmc](https://github.com/esbmc/esbmc#readme), [diffblue/cbmc](https://github.com/diffblue/cbmc#readme)
