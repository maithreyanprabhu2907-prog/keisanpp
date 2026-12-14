# Formal Verification & Assurance Plan Review (`new-reports1.md` & `new-reports2.md`)

**Status:** Independent verification & toolchain research review  
**Targets Reviewed:** `new-reports1.md` (Assurance Scoping Interview + diff of `docs/Formal-Proof-Plan.md`) and `new-reports2.md` (Formal Verification and Assurance Plan)  
**Repository Baseline:** `keisanpp` (`include/keisan/*.hpp`, `CMakeLists.txt`, `docs/ksimd.md`, `docs/Setup.md`)

---

## 1. Executive Summary

Both `new-reports1.md` and `new-reports2.md` present a realistic, well-structured **layered assurance pipeline** (Lean 4 + mathlib4 for mathematical models, ESBMC `--goto2lean` vs. CBMC pilot for C++ source checking, MPFR/Eigen differential testing, and sanitizers/fuzzing), and both appropriately warn against overclaiming end-to-end compiler/hardware verification.

However, cross-checking the documents against the `keisanpp` codebase and primary external toolchain documentation reveals **five material issues** that must be corrected or resolved before executing Stage 0–1:

1. **Refuted Batched SoA Solver & LU Behavior (`new-reports1.md:44`)**: Contrary to the user-reported observation, `try_solve_batched_soa_impl` does **not** factor the entire batch before writing `x`, and `try_lu_factor_batched_soa_impl` does **not** leave partial LU/pivot writes for failing elements. Both kernels stage per-element/per-chunk and write outputs for non-singular elements while skipping singular ones.
2. **Module & Macro Coverage Omissions**: `new-reports1.md:17` omits `ksimd` from the public module list (`include/keisan/keisan.hpp:32-38`). Additionally, `KEISAN_NO_STD_SIMD` (`include/keisan/ksimd.hpp:25`, `docs/ksimd.md:8`) has **zero test targets** in `CMakeLists.txt`, `tests/`, or `.githooks/`.
3. **Document Sync**: `new-reports1.md:69-257` contains a diff for `docs/Formal-Proof-Plan.md` (identical in content to `new-reports2.md`), but `docs/Formal-Proof-Plan.md` does not yet exist in `docs/`.
4. **Toolchain Feasibility & Missing License Warning**: Neither mainline ESBMC nor CBMC natively verifies OpenMP (`#pragma omp`) or raw SIMD intrinsics without stubs/lowering. Furthermore, `new-reports2.md:74-75` omits a critical licensing warning: **CompCert** (and VST workflows using `clightgen`) is under the **INRIA Non-Commercial License** and requires a paid commercial license from AbsInt, conflicting with a commercial dual-license pipeline unless strictly excluded.
5. **Scope vs. Capacity Mismatch**: One full-time engineer for several months (`new-reports1.md:8,50`) cannot cover the full combinatorial matrix (7 modules × all types × 6 SIMD/OpenMP backends × GCC/Clang × macros × bitwise reproducibility). Stage 0 must narrow the initial assurance release to a concrete vertical slice.

---

## 2. Codebase Audit: Verified Claims, Refuted Observations & Gaps

### 2.1 Modules, Scalar Types, Backends & Macro Matrix

| Area | Plan / Scoping Claim | Codebase Verification |
| :--- | :--- | :--- |
| **Public modules** | `new-reports1.md:17` lists 6 modules (`kcore`, `kmem`, `kreduce`, `ktensor`, `views`, `sparse`). | **Gap:** `include/keisan/keisan.hpp:32-38` exports **7** modules, including `ksimd.hpp` (which `new-reports2.md:141-144` covers in Section 6.4). |
| **Scalar types** | `new-reports1.md:18` includes floating-point, complex, and integer types. | **Verified with nuance:** `SimdTraits<T>::is_supported` in `include/keisan/ksimd.hpp` is `true` only for `float` and `double`; complex and integer types use scalar paths. |
| **SIMD backends** | Scalar, SSE2, AVX2/FMA, AVX-512, ARM64 NEON, optional `std::simd` (`new-reports1.md:19`). | **Verified:** `include/keisan/ksimd.hpp:178-1417` implements `std::simd` (`KEISAN_HAS_STD_SIMD`, `:178-337`), AVX-512 (`__AVX512F__`, `:338-568`), AVX2/AVX+FMA (`__AVX__` + `__FMA__`, `:569-814`), SSE2 (`:815-1053`), ARM64 NEON (`KEISAN_HAS_NEON`, `:1054-1324`), and scalar fallback (`:1325-1417`). |
| **OpenMP & SYCL** | OpenMP in scope; SYCL deferred (`new-reports1.md:19-20`). | **Verified:** OpenMP (`_OPENMP && !__SYCL_DEVICE_ONLY__`) is used in `kreduce.hpp:378,596,634,1169` (`n >= 131072` thresholds at `:680,692,700,1274,1308,1386`), `ktensor.hpp:1006,1028,2853,2908`, and `sparse.hpp` (`spmv`). SYCL traps/attributes are in `ksimd.hpp:58-80,117-121` and `CMakeLists.txt:181-231`. |
| **Macro matrix** | `KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_INTRINSICS`, `KEISAN_NO_STD_SIMD`, `KEISAN_NO_EXCEPTIONS`, `KEISAN_NO_CHECKS` (`new-reports2.md:159`). | **Gap:** `CMakeLists.txt:141-179` builds 13 matrix targets + 5 default tests (18 targets), covering 4 of the 5 macros. **`KEISAN_NO_STD_SIMD`** (`ksimd.hpp:25`, `docs/ksimd.md:8`, `docs/Setup.md:12`) has **no test targets** in `CMakeLists.txt`, `tests/`, or `.githooks/`. |

### 2.2 Pre-Write Validation & Error Behavior

- **`KEISAN_THROW_OR_ABORT` & `KEISAN_CHECK_SIZE_EQ`** (`include/keisan/ksimd.hpp:117-141`): **Verified.** Throws `exc_type(msg)` by default, calls `assert(false && (msg)); std::abort()` under `KEISAN_NO_EXCEPTIONS`, and calls `KEISAN_SYCL_TRAP()` (`__builtin_trap()`) under `__SYCL_DEVICE_ONLY__`. `KEISAN_CHECK_SIZE_EQ` compiles to `((void)0)` under `KEISAN_NO_CHECKS`.
- **Module-level checks**: **Verified.** `WorkspaceArena::allocate` (`include/keisan/kmem.hpp:240-261`) checks overflow/capacity before advancing `offset_` (active even under `KEISAN_NO_CHECKS`). View bounds/contiguity/overflow checks (`include/keisan/views.hpp:88,129,169,231,249,318,376,428,517,538`) are gated by `!defined(KEISAN_NO_CHECKS)`. `assign_fixed_extent_impl` (`include/keisan/kcore.hpp:1294-1307,1497`) validates sizes before writes and throws `std::bad_alloc` on partial-overlap fallback under `KEISAN_STRICT_ZERO_MALLOC`.

### 2.3 User-Reported Observations (`new-reports1.md:41-44`)

1. **`Ilu0Preconditioner::analyze()` (`include/keisan/sparse.hpp:793-794`) — Verified:** Resets `analyzed_ = false;` before validation or allocation, setting `analyzed_ = true;` only upon completion.
2. **`BlockJacobiPreconditioner::setup()` (`include/keisan/sparse.hpp:572-676`) — Verified:** Substitutes `set_identity(inv_blk)` (`:672-674`) when `singular` is triggered by non-finite entries (`:632`) or zero/non-finite pivots (`:647`).
3. **Krylov Solvers (`cg_solve_impl`, `gmres_solve_impl`, `bicgstab_solve_impl`) — Verified with nuance:**
   - `cg_solve_impl` (`include/keisan/sparse.hpp:1291-1345`): Checks `pAp` (`:1294`) and `alpha` (`:1302`) before `assign_into(x.data(), ...)` (`:1308`), then checks `r_norm` finiteness (`:1312`) **after** writing `x` (`beta` at `:1336` is also unchecked).
   - `bicgstab_solve_impl` (`include/keisan/sparse.hpp:2306-2361`): Writes `x` twice per iteration (`:2309` and `:2355`) before checking `r_norm` finiteness (`:2359`).
   - `gmres_solve_impl` (`include/keisan/sparse.hpp:1835-1865`): Checks `h_next` (`:1770`) and `res_norm` (`:1815`) before updating `x` (`:1848-1860`), but back-substitution `y[idx] = sum / diag` (`:1844`) and `apply_precond` (`:1854`) are not checked finite before mutating `x` (only caught on the next restart's `recompute_residual` at `:1740`).
   - All three retain the final completed iterate on `max_iterations` or `stagnated`.
4. **Batched SoA Solve & LU Factorization (`new-reports1.md:44`) — REFUTED / IMPRECISE:**
   - `new-reports1.md:44` states: *"Batched SoA solve reportedly factors the full batch before writing solution `x`; singularity/non-finite factorization failure leaves solution `x` untouched. In contrast, failed LU factorization can leave partial LU/pivot writes in its workspace."*
   - **Actual behavior in `include/keisan/ktensor.hpp`:**
     - `try_solve_batched_soa_impl` (`:1330-1346`) and `solve_batched_soa_scalar_elem` (`:1108-1149`) do **not** factor the entire batch before writing `x`. Non-singular batch elements/SIMD lanes write `solution_soa_ptrs` immediately, while singular/non-finite elements/lanes are skipped (`if (!chunk_singular[lane])`), and `run_batched_soa_kernel` stops at the first failing chunk/element. Thus, if element 0 is valid and element 1 is singular, element 0 **is** written to `x` before returning `{false, 1}`.
     - Conversely, `try_lu_factor_batched_soa_impl` (`:1574-1610`) and `lu_factor_batched_soa_scalar_elem` (`:1228-1242`) use the **exact same** per-element/per-chunk staging: `a` and `piv_stage` are staged locally and **not** written for singular/non-finite elements/lanes (`if (!chunk_singular[lane])` / `if (elem_singular) return`), while non-singular elements write their LU/pivots.

### 2.4 Reduction Modes & Transcendentals

- **Reductions (`include/keisan/kreduce.hpp:32-38,356-594,708-724`) — Verified:** `REPRODUCIBLE` uses `BLOCK_SIZE = 512` `pairwise_tree_range` + `pairwise_tree_blocks_op` / `parallel_reproducible_reduce_op` (`MAX_DEPTH = 7`, `<= 128` leaves, deterministic binary-tree parenthesization). `COMPENSATED` uses `NeumaierAcc` (`:454-503`), and `FAST` uses 4× SIMD / 8× scalar accumulators (`:522-594`).
- **Transcendentals & FMA (`include/keisan/kcore.hpp:450-588`) — Verified with FMA caveat:** `OpSqrt` uses `simd::sqrt` / `std::sqrt` (`:492-500`); `exp`, `log`, `sin`, `cos`, `pow`, `tan`, `atan2`, `tanh`, `expm1`, `log1p`, `copysign` delegate to `std::<fn>` (`:502-588`). Note that `OpFma` (`:450-469`) delegates to `simd::fma`, which falls back to `a * b + c` (unfused) in `ksimd.hpp:1382-1384` (scalar fallback) and non-`__FMA__` SSE2/AVX2 paths—a critical detail for `new-reports2.md:168` (FMA contraction policy).

---

## 3. External Toolchain Verification & Licensing Analysis

### 3.1 Primary Assurance Stack

| Tool | Primary Source & License | Plan Accuracy | Key Feasibility & Licensing Notes |
| :--- | :--- | :--- | :--- |
| **ESBMC** | [esbmc/esbmc](https://github.com/esbmc/esbmc) (**Apache-2.0**) | **Accurate.** Clang C/C++ front end (up to C++20/partial C++23), IEEE-754 via SMT (Z3, Bitwuzla/Boolector) or `--fp2bv`, and experimental `--goto2lean` (`bv_decide` for loop-free, invariants for loops, rejecting unsupported fragments). | **Gaps:** Mainline ESBMC targets `pthreads`/CUDA concurrency and has **no native OpenMP (`#pragma omp`) support** (requires lowering or sequentialized harnesses). Raw SIMD intrinsics and complex STL headers require explicit operational models/stubs. **License:** Apache-2.0, compatible with AGPLv3 + commercial dual-licensing as a dev/CI tool. |
| **CBMC** | [diffblue/cbmc](https://github.com/diffblue/cbmc) (**4-clause BSD**: [LICENSE](https://github.com/diffblue/cbmc/blob/develop/LICENSE)) | **Accurate.** Bounded model checker (`--unwind`, `--unwind-set`); verifies bounds/overflow/assertions up to bound unless complete or inductive. | **Gaps:** Modern C++20 (`std::span`, concepts, heavy STL), OpenMP, and SIMD intrinsics hit parsing/abstraction barriers. **License:** 4-clause BSD contains an advertising clause; safe for internal dev/CI, but any redistribution of CBMC binaries/artifacts must satisfy the clause. |
| **Lean 4 + mathlib4** | [leanprover/lean4](https://github.com/leanprover/lean4), [mathlib4](https://github.com/leanprover-community/mathlib4), [lean-lang.org](https://lean-lang.org) (**Apache-2.0**) | **Accurate.** Built-in `Float` is 64-bit IEEE-754 at runtime but **opaque** in Lean's kernel, so formal FP proofs require an explicit FP model. `bv_decide` uses **CaDiCaL** (MIT) to generate LRAT proofs checked by Lean's kernel. | Pinning via `lean-toolchain` + Lake (`lakefile.*`, `lake-manifest.json`) is standard. Apache-2.0 (+ MIT) is fully compatible with AGPLv3 + commercial dual-licensing. |

### 3.2 Secondary & Supplemental Tools (`new-reports2.md` Sections 3.4–3.5)

- **Coq/Rocq + Flocq + Gappa** ([rocq-prover.org](https://rocq-prover.org/) LGPL-2.1; [Flocq](https://flocq.gitlabpages.inria.fr/) LGPL-3.0+; [Gappa](https://gappa.gitlabpages.inria.fr/) CeCILL/GPL): Technically accurate as a mature FP stack, with the multi-assistant maintenance cost correctly noted in `new-reports2.md:66-70`. Compatible as dev/CI tools.
- **MPFR** ([mpfr.org](https://www.mpfr.org/) **LGPL-3.0+**): Accurate as a dynamic differential test oracle (`new-reports2.md:68`). Must remain strictly in dev/test targets and out of commercial non-AGPL runtime distributions unless LGPL compliance is maintained.
- **Frama-C / ACSL / Frama-Clang** ([frama-c.com](https://frama-c.com/) **LGPL-2.1**): Accurate; `Frama-Clang` targets C++11 and lacks C++20 concepts/heavy STL, confirming it is unsuitable for `keisan++` headers directly.
- **VST & CompCert** ([vst.cs.princeton.edu](https://vst.cs.princeton.edu/) BSD-2-Clause; [compcert.org](https://compcert.org/) / [AbsInt/CompCert](https://github.com/AbsInt/CompCert)): **Missing license warning in `new-reports2.md:74-75`.** CompCert uses the **INRIA Non-Commercial License** and requires a paid commercial license from AbsInt for commercial use (impacting CompCert and VST workflows relying on `clightgen`). This should be explicitly flagged given the planned AGPLv3 + commercial dual-licensing model (`new-reports1.md:49`).
- **Alive2, Vale, TLA+** ([alive2](https://github.com/AliveToolkit/alive2) MIT; [vale](https://github.com/project-everest/vale) Apache-2.0; [tlaplus](https://github.com/tlaplus/tlaplus) MIT): Roles in `new-reports2.md:76-80` are accurate and permissively licensed.

---

## 4. Discrepancies, Open Decisions & Feasibility Risks

1. **Scoping Interview vs. Proof Plan Sync**:
   - `new-reports1.md:69-257` embeds a diff of `docs/Formal-Proof-Plan.md` matching `new-reports2.md`, but `docs/Formal-Proof-Plan.md` is not yet committed in `docs/`.
   - `new-reports1.md:17` omits `ksimd`, whereas `new-reports2.md:141-144` includes it.
2. **Unresolved Decisions Blocking Stage 0 (`new-reports1.md:51-59`)**:
   - **Krylov `non_finite` policy:** Caller-ignores-`x` vs. staging scratch to preserve the last finite iterate (`new-reports2.md:187-200`).
   - **Batched SoA failure policy:** Clarify in customer-facing specs that non-singular elements *are* written before the first singular element/chunk returns `BatchSolveResult{false, idx}`.
   - **Exact release matrix, size limits, ULP/error bounds, integer corner cases, independent review, commercial tool policy, and claim wording.**
3. **Capacity & Engineering Feasibility**:
   - Assigning **1 engineer full-time for several months** (`new-reports1.md:8,50`) is sufficient for **Stage 0 (boundary/contract), Stage 1 (ESBMC vs. CBMC pilot), and a narrow Stage 2–3 vertical slice** (e.g., `WorkspaceArena`, `views` bounds, and `kreduce::REPRODUCIBLE` tree invariants on scalar + AVX2).
   - It is **not** sufficient for full formal coverage of 7 modules × all scalar types × 6 SIMD/OpenMP backends × GCC/Clang × 5 macros.
4. **Independent Review Gap**:
   - `new-reports1.md:48` states no independent review is planned, while `new-reports2.md:244` requires independent review before broad customer-facing claims. This governance gap should be resolved before Stage 6.

---

## 5. Recommended Next Actions

1. **Correct `new-reports1.md` / Scoping Baseline**: Add `ksimd` to the module list and update the batched SoA solve/LU observation to reflect actual per-element/per-chunk staging in `include/keisan/ktensor.hpp:1108-1610`.
2. **Close the `KEISAN_NO_STD_SIMD` Test Gap**: Add `KEISAN_NO_STD_SIMD` targets to `CMakeLists.txt:141-179` (`KEISAN_BUILD_MACRO_MATRIX_TESTS`).
3. **Update `docs/Formal-Proof-Plan.md` (from `new-reports2.md`)**: Add the CompCert INRIA Non-Commercial License warning in Section 3.5, note ESBMC/CBMC's lack of native OpenMP/SIMD-intrinsic support in Sections 3.2–3.3 and 6.7, and note `OpFma`'s unfused fallback in Section 7.
4. **Execute Stage 1 Pilot**: Run a time-boxed ESBMC (`--goto2lean`) vs. CBMC comparison on `WorkspaceArena::allocate` (`include/keisan/kmem.hpp:240-261`) or `views.hpp` bounds checking before committing to the full pipeline.
