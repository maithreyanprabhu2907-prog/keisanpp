# Independent Study: Practical & Stronger Formal Proof Methods for `keisanpp`

**Status:** Independent architectural & toolchain study  
**Target Codebase:** `keisanpp` (header-only C++20/26, zero-allocation `KEISAN_STRICT_ZERO_MALLOC`, SIMD intrinsics, OpenMP, AGPLv3 + commercial dual-licensing)  
**Baseline Compared Against:** `new-reports2.md` (`docs/Formal-Proof-Plan.md`: `ESBMC --goto2lean` + `CBMC` + separate manual Lean 4 models)  
**Capacity Constraint:** 1 full-time engineer for several months (`new-reports1.md:8,50`)

---

## 1. Why the Current `Formal-Proof-Plan.md` Approach Hits a Structural Wall

The baseline plan in `new-reports2.md` relies on **source-level C++ model checking** (`ESBMC --goto2lean` and `CBMC`) paired with **separate, manually maintained Lean 4 models**. Audited against `include/keisan/*.hpp` and primary tool documentation, that approach faces four structural bottlenecks:

1. **C++20 Template & Preprocessor Friction**:
   - `include/keisan/kcore.hpp` uses deep template-recursive expression ASTs (`BinExpr`, `UnaryExpr`, `TernaryExpr`, `OwnedVecLeaf`) fused with `SimdVec` dispatch and `classify_overlap` (`:1180-1236, 1330-1540`).
   - `include/keisan/views.hpp` mixes `std::span` / `std::mdspan` (`KEISAN_HAS_STD_MDSPAN`) with stride/bounds math.
   - Both ESBMC's Clang front end and CBMC's C++ front end struggle with heavy C++20 concepts, `std::span`, and template-expression trees, requiring brittle stubs that widen the Trusted Computing Base (TCB).
2. **Zero Native SIMD Intrinsics & OpenMP Support**:
   - `include/keisan/ksimd.hpp:178-1417` branches across 6 backends (`std::simd`, AVX-512, AVX2/AVX+FMA, SSE2, NEON, scalar). Neither ESBMC nor CBMC natively verifies raw `__m256d`/`__m512d`/`float64x2_t` intrinsics.
   - Mainline ESBMC targets `pthreads`/CUDA concurrency and has **no native OpenMP (`#pragma omp`) support**; CBMC likewise lacks native OpenMP verification.
3. **The Source-to-Model Gap & Experimental `--goto2lean`**:
   - Proving a theorem in a hand-written Lean 4 model does not prove the C++ headers implement that model. Meanwhile, ESBMC's `--goto2lean` is explicitly an experimental prototype whose generated Lean theorems still trust the Clang front end, GOTO lowering, and stubbed STL headers.
4. **Duplicated Logic Across Scalar & SIMD Paths**:
   - `include/keisan/ktensor.hpp` duplicates partial-pivoting LU and solve logic across SIMD (`simd_chunk` in `try_solve_batched_soa_impl` `:1246-1357`, `try_lu_factor_batched_soa_impl` `:1490-1621`) and scalar (`solve_batched_soa_scalar_elem` `:1049-1150`, `lu_factor_batched_soa_scalar_elem` `:1153-1243`), wrapped in OpenMP `run_batched_soa_kernel` (`:990-1046`). Source-level model checking must verify each variant separately.

---

## 2. Audit of `keisanpp` Architectural Seams & Minimal TCB Boundary

Because internal refactoring is explicitly permitted while preserving the public C++20 API (`new-reports1.md:23`), `keisanpp` can dramatically shrink its proof surface by exploiting **seams that already exist** in `include/keisan/*.hpp`:

### 2.1 Already-Clean Seams (No SIMD, No OpenMP, Minimal Templates)
- **`kmem::WorkspaceArena` (`include/keisan/kmem.hpp:240-261`)**: Pure bump-pointer alignment and overflow logic.
- **`views` Layout & Bounds (`include/keisan/views.hpp:57-560`)**: Pure stride/bounds/subview arithmetic, already separated from `matvec`/`contract_axis` wrappers (`:590-1294`).
- **`kreduce` `REPRODUCIBLE` & `COMPENSATED` (`include/keisan/kreduce.hpp:356-512`)**: `pairwise_tree_range`, `pairwise_tree_blocks_op`, `reduce_reproducible_impl`, and `NeumaierAcc` contain **zero SIMD intrinsics**. OpenMP (`parallel_reproducible_reduce_op`, `:384-431`) only partitions the top `MAX_DEPTH = 7` (`<= 128`) leaves and replays the exact same binary-tree parenthesization.
- **`sparse` CSR Validation & Krylov State Machines (`include/keisan/sparse.hpp`)**:
  - `checked_add_size`, `checked_mul_size`, `validate_csr_row_ptr`, `validate_csr_col_idx`, `validate_csr_structure` (`:33-90`) are small, pure integer functions.
  - `cg_solve_impl` (`:1207-1345`), `gmres_solve_impl` (`:1618-1874`), `bicgstab_solve_impl` (`:2170-2375`), `Ilu0Preconditioner` (`:771-1060`), and `BlockJacobiPreconditioner` (`:550-720`) are expressed in terms of `spmv`, `norm_l2`, `dot_conj`, and `assign_into`, with **no raw SIMD intrinsics or OpenMP pragmas inside the solver loops**.

### 2.2 Tightly Coupled Bottlenecks to Isolate
- `ksimd.hpp` (`SimdVec`/`SimdMask`, `:178-1417`), `kcore.hpp` AST + `classify_overlap` (`:1180-1236, 1330-1540`), and `ktensor.hpp` batched SoA SIMD/OpenMP kernels (`:990-1621`).

### 2.3 Minimal Trusted Computing Base (TCB) Boundary
Keep the public C++20 headers as **thin, inline wrappers** responsible only for:
1. `std::span` / `std::mdspan` / expression-AST ergonomics,
2. `KEISAN_THROW_OR_ABORT` / `KEISAN_NO_EXCEPTIONS` / `KEISAN_NO_CHECKS` policy dispatch, and
3. OpenMP `#pragma omp parallel for` outer scheduling over provably disjoint index slices.

Push all core index arithmetic, CSR/bounds validation, `WorkspaceArena`, `REPRODUCIBLE` reduction trees, and Krylov state transitions into **pure, non-throwing, zero-malloc leaf kernels** returning explicit status structs (like `BatchSolveResult` / `KrylovResult`). This eliminates exceptions, heap allocation, AST recursion, and OpenMP from the formal proof TCB.

---

## 3. Evaluation of Alternative Formal Proof Paradigms

### 3.1 LLVM-IR & Binary-Level Equivalence / Verification
Verifying compiled **LLVM IR** (via Clang) eliminates the C++20 template, concept, and macro-preprocessor front-end gap entirely:

| Tool | Primary Source & License | Strengths for `keisanpp` | Limitations & 1-Engineer Feasibility |
| :--- | :--- | :--- | :--- |
| **SeaHorn** | [seahorn/seahorn](https://github.com/seahorn/seahorn) (Modified BSD-3-Clause) | Compiles C++20 to LLVM IR → Constrained Horn Clauses (Z3/Spacer). Proves **unbounded** integer overflow, bounds, and memory-safety invariants on lowered IR (no `--unwind` bound). | Weak on IEEE-754 floating-point, SIMD vectors, and OpenMP. **High ROI** for proving `WorkspaceArena`, `views` stride math, and CSR validation kernels. |
| **Alive2** | [AliveToolkit/alive2](https://github.com/AliveToolkit/alive2) (MIT) | Translation validation on LLVM IR; supports `<N x T>` vector types and IEEE-754 / fast-math flags. Ideal for proving **scalar reference IR ≡ SIMD-vectorized IR** (e.g., `ktensor` batched SoA scalar vs. `simd_chunk`). | Bounded/timeout-prone on complex FP loops; supplemental equivalence checker rather than full API prover. |
| **SAW** | [GaloisInc/saw-script](https://github.com/GaloisInc/saw-script) (BSD-3-Clause) | Symbolic simulation of LLVM bitcode (`crucible-llvm`) or x86-64 machine code (including SIMD) against Lean/Coq/Cryptol specs. | `crucible-llvm` FP has documented caveats (no FP exception/rounding-mode modeling; `copysign` NaN sign quirk). High SAWScript/Cryptol ramp; reserve for small critical SIMD kernels only. |

### 3.2 Verified Code Extraction (Write Once, Prove Once, Extract Zero-Malloc C)
- **F\* + KaRaMeL (Low\*)** ([FStarLang/karamel](https://github.com/FStarLang/karamel), [hacl-star/hacl-star](https://github.com/hacl-star/hacl-star) — Apache-2.0 / MIT):
  - Write pure, zero-malloc kernels in Low\*, prove memory safety and functional correctness once, and extract readable C11 (even with SIMD intrinsics, as proven in HACL\*). Zero source-to-model gap and ideal MIT/Apache-2.0 licensing for AGPLv3 + commercial dual-licensing.
  - *Tradeoff:* Steep F\* proof-engineering ramp for 1 engineer; best reserved for isolated critical kernels (e.g., `WorkspaceArena`, CSR validator, `REPRODUCIBLE` tree) wrapped by `keisanpp` C++20 headers.
- **Dafny / Lean 4 Extraction / Rust (`Verus`, `Kani`, `Aeneas`)**:
  - **Dafny** ([dafny-lang/dafny](https://github.com/dafny-lang/dafny), MIT) C++ backend is experimental/limited; **Lean 4** C extraction relies on a refcounting heap runtime (incompatible with `KEISAN_STRICT_ZERO_MALLOC`).
  - **Rust `no_std` + C ABI** via **Verus** ([verus-lang/verus](https://github.com/verus-lang/verus), MIT) or **Kani** ([model-checking/kani](https://github.com/model-checking/kani), Apache-2.0/MIT) is strong for memory/integer safety (`Aeneas` lacks SIMD/FP), but introducing a Rust toolchain + static library ABI breaks `keisanpp`'s pure header-only C++20 ergonomics.

### 3.3 Domain-Specific Numerical & Linear Algebra Stacks
- **LAProof** ([PrincetonUniversity/LAProof](https://github.com/PrincetonUniversity/LAProof) — BSD-style, Coq/Rocq + MathComp + Flocq + VST):
  - Provides machine-checked IEEE-754 backward/mixed error bounds for BLAS and **CSR SpMV**—directly matching `keisanpp`'s `kreduce`, `ktensor`, and `sparse` domain.
  - *Critical Licensing & C++ Catch:* Linking LAProof/VST proofs to C via `clightgen` depends on **CompCert** ([AbsInt/CompCert](https://github.com/AbsInt/CompCert)), which uses the **INRIA Non-Commercial License** and requires a paid AbsInt commercial license. Furthermore, VST/CompCert is C-only.
- **FPTaylor** ([soarlab/FPTaylor](https://github.com/soarlab/FPTaylor) — **MIT**) & **Gappa** (CeCILL/GPL):
  - **FPTaylor** automatically computes rigorous symbolic/global-optimization round-off error bounds for short FP expressions (`FAST` and `COMPENSATED` / `NeumaierAcc` kernels) with MIT licensing and minimal manual proof effort—far higher 1-engineer ROI than manual Flocq proofs.

---

## 4. Recommended Hybrid Architecture vs. `Formal-Proof-Plan.md`

Instead of forcing C++20 templates, SIMD intrinsics, and OpenMP through `ESBMC --goto2lean` + `CBMC`, adopt a **seam-aligned 4-layer hybrid architecture** that matches each tool to what it actually proves best:

| Dimension | `Formal-Proof-Plan.md` (`new-reports2.md`) | Recommended Hybrid Architecture |
| :--- | :--- | :--- |
| **C++20 / Template Handling** | ESBMC Clang front end + CBMC (fragile on `std::span`, concepts, ASTs; requires stubs). | **SeaHorn (LLVM IR)** on refactored pure leaf kernels—bypasses C++20 template/macro syntax completely. |
| **SIMD Equivalence** | Manual per-backend harnesses in ESBMC/CBMC (unverified raw intrinsics). | **Alive2 / SAW** proving `<N x T>` LLVM-IR equivalence between scalar reference kernels and SIMD paths (`ksimd` / `ktensor`). |
| **Algorithmic & Tree Proofs** | Manual Lean 4 models disconnected from C++ + experimental `--goto2lean`. | **Lean 4 + mathlib4** for `REPRODUCIBLE` binary-tree parenthesization (`MAX_DEPTH=7`) & Krylov residual/state-machine theorems; optional **Low\*/KaRaMeL** extraction for zero-malloc CSR/arena kernels to eliminate the source-to-model gap. |
| **FP Error Bounds (`FAST` / `COMPENSATED`)** | Manual IEEE-754 formalization in Lean 4 or secondary Coq/Flocq. | **FPTaylor (MIT)** for automated rigorous round-off bounds + **MPFR (LGPL-3.0+)** dev/CI differential oracle. |
| **OpenMP Concurrency** | Unverified by ESBMC/CBMC; manual review + TSan. | **Thin OpenMP outer shell** calling disjoint-slice pure kernels + **Clang TSan with LLVM `libomp` Archer/OMPT** (fixing `ci.yml:64`). |
| **Commercial Licensing Risk** | Mentions CompCert/VST without flagging INRIA Non-Commercial License. | **100% AGPLv3 + commercial-compatible** (Apache-2.0, MIT, BSD-3-Clause; MPFR strictly in dev/CI). |
| **1-Engineer Feasibility** | Over-scoped across 7 modules × all backends. | High ROI: **SeaHorn + Alive2 + FPTaylor + Lean 4** on isolated leaf kernels delivers real, unbounded proofs within months. |

---

## 5. Scope Analysis of Formal Proofs

To avoid overclaiming and keep a 1-engineer, 16-week assurance effort tractable, every module, scalar type, backend, compiler, and configuration macro must be assigned an explicit **evidence tier** rather than a blanket "formally verified" label.

### 5.1 Per-Module & Property Proof Scope Matrix

| Module | Proved (Unbounded / Deductive) via SeaHorn / Lean 4 | Equivalence-Checked via Alive2 / SAW | Round-Off Bounded via FPTaylor | Tested Only / Out of Proof Scope |
| :--- | :--- | :--- | :--- | :--- |
| **`kmem`** | `WorkspaceArena::allocate` (`include/keisan/kmem.hpp:240-261`): overflow, 64B alignment, capacity preservation, no-write-on-fail. | — | — | `aligned_allocator` OS/malloc behavior; caller lifetime of borrowed `StridedSpan` (`:164-170`) buffers. |
| **`views`** | `MatrixView` & `TensorView3D` (`include/keisan/views.hpp:57-560`): stride/bounds/subview index math, no out-of-bounds offset. | — | — | `std::mdspan` interop (`KEISAN_HAS_STD_MDSPAN`); caller dangling-pointer/lifetime preconditions. |
| **`kcore`** | `assign_fixed_extent_impl` (`include/keisan/kcore.hpp:1294-1307, 1497`) index/overlap bounds; `memory_ranges_overlap` (`:1112-1120`) soundness. | `SimdVec` vs. scalar expression evaluation (`OpAdd`, `OpMul`, etc.) on fixed-length IR slices. | Short element-wise polynomial/arithmetic kernels. | `std::<fn>` transcendentals (`exp`, `log`, `sin`, `cos`, `pow`, `tan`, `atan2`, `tanh`, `expm1`, `log1p`, `copysign` at `:502-588`); `OpFma` (`:450-469`) unfused fallback (`a * b + c`) on scalar/non-FMA SSE2/AVX2 (`ksimd.hpp:1382-1384`). |
| **`kreduce`** | `pairwise_tree_range`, `pairwise_tree_blocks_op`, `parallel_reproducible_reduce_op` (`include/keisan/kreduce.hpp:356-431`): Lean 4 proof of exact binary-tree parenthesization (`MAX_DEPTH = 7`, `<= 128` leaves) & single-visit coverage. | `FAST` SIMD vs. scalar accumulation equivalence (modulo associativity) or lane-reduction structural checks. | `FAST` (4× SIMD / 8× scalar) & `COMPENSATED` (`NeumaierAcc`, `:454-503`) round-off error bounds under stated conditioning/size limits. | OpenMP runtime thread scheduling (`#pragma omp parallel for` at `:414`); hardware floating-point exception/FTZ state. |
| **`ksimd`** | Lane-index / mask-width invariants (`SimdTraits` in `include/keisan/ksimd.hpp:178-1417`). | `<N x T>` LLVM-IR equivalence between scalar fallback (`:1325-1417`) and SSE2/AVX2/AVX-512/NEON (`:338-1324`) for core arithmetic/load/store ops. | — | `std::simd` (`KEISAN_HAS_STD_SIMD`, `:178-337`) standard-library implementation; hardware ISA microarchitecture. |
| **`ktensor`** | Batched SoA bounds/index safety and per-element/per-lane staging (`try_solve_batched_soa_impl` `:1246-1357`, `try_lu_factor_batched_soa_impl` `:1490-1621`—proving singular lanes do not write outputs). | Scalar reference (`solve_batched_soa_scalar_elem` `:1049-1150`) vs. `simd_chunk` LLVM-IR equivalence. | Fixed-size small-$N$ (`N in [1, 32]`) LU/solve error sensitivity (with explicit pivoting/conditioning assumptions). | OpenMP `run_batched_soa_kernel` (`:990-1046`) runtime scheduling; `matvec`/`contract_axis` full-matrix conditioning guarantees. |
| **`sparse`** | `checked_add_size`, `checked_mul_size`, `validate_csr_*` (`include/keisan/sparse.hpp:33-90`); `Ilu0Preconditioner::analyze` (`:793-794`) state reset; `BlockJacobiPreconditioner::setup` (`:672-674`) identity fallback; Krylov (`cg_solve_impl` `:1207-1345`, `gmres_solve_impl` `:1618-1874`, `bicgstab_solve_impl` `:2170-2375`) status/residual state-machine invariants. | `spmv` scalar vs. SIMD IR equivalence (where applicable). | `spmv` dot-product round-off bounds (FPTaylor / MPFR). | Convergence rate / solution error without matrix conditioning; Krylov `non_finite` rollback (open policy decision in `new-reports1.md:45`). |

### 5.2 Type, Backend, Compiler & Macro Scope

- **Scalar Types**:
  - `float` and `double` are the only types with `SimdTraits<T>::is_supported == true` (`include/keisan/ksimd.hpp`), so **Alive2/SAW SIMD equivalence** and **FPTaylor** apply primarily to `float`/`double`.
  - Complex (`std::complex<float/double>`) and integer types execute on scalar paths and fall under **SeaHorn** (integer overflow/bounds) and **differential testing**.
- **Backends (6 CPU/SIMD + OpenMP; SYCL Deferred)**:
  - Scalar fallback, SSE2, AVX2/FMA, AVX-512, and ARM64 NEON are covered via Clang LLVM-IR equivalence (Alive2/SAW) + hardware/QEMU differential tests (`qemu-x86_64 -cpu Skylake-Server`).
  - `std::simd` (`KEISAN_HAS_STD_SIMD`) depends on C++26 `<experimental/simd>`/`<simd>` library internals and is **Tested Only** (via differential comparison against scalar/AVX2).
  - OpenMP (`_OPENMP`) is **not** modeled by SeaHorn/Alive2; correctness relies on proving disjoint index partitioning of the inner sequential kernels + **Clang TSan with LLVM `libomp` Archer/OMPT**.
  - **SYCL** (`__SYCL_DEVICE_ONLY__`, `KEISAN_SYCL_TRAP()` at `ksimd.hpp:118`) is **explicitly deferred** (`new-reports1.md:20`).
- **Compilers (GCC vs. Clang)**:
  - SeaHorn, Alive2, and SAW operate on **Clang-emitted LLVM IR**. Therefore, deductive IR proofs directly cover the **Clang** front-end lowering. **GCC** builds remain in the trust boundary and are covered by differential testing (`-O0` vs. `-O3` vs. `-O3 -fno-strict-aliasing`), Eigen3/MPFR oracles, and sanitizers.
- **Configuration Macros (5 Macros)**:
  - `KEISAN_STRICT_ZERO_MALLOC`, `KEISAN_NO_EXCEPTIONS` (`abort`/`trap` in `ksimd.hpp:122-125`), and `KEISAN_NO_INTRINSICS` are in the **SeaHorn / Lean 4 proof scope** (non-throwing leaf kernels naturally satisfy `KEISAN_STRICT_ZERO_MALLOC` and `KEISAN_NO_EXCEPTIONS`).
  - `KEISAN_NO_CHECKS` compiles out `KEISAN_CHECK_SIZE_EQ` (`ksimd.hpp:132-133`) and view checks (`views.hpp:88,...`); proofs for `KEISAN_NO_CHECKS` are **conditional on caller preconditions** and must never be claimed as rejecting invalid inputs at runtime.
  - `KEISAN_NO_STD_SIMD` (`ksimd.hpp:25`) must be added to `CMakeLists.txt:141-179` (`KEISAN_BUILD_MACRO_MATRIX_TESTS`) before claiming macro-matrix completeness.

### 5.3 Explicit Trust Boundary (TCB) & Staging Boundary

- **Inside the Proof TCB (Assumed / Not Deductively Proved)**:
  - Clang C++20 front end & LLVM target backend (x86-64/ARM64 codegen), C++ standard library (`libstdc++`/`libc++`), `glibc`/`libm` transcendentals, OpenMP runtime (`libomp`/`libgomp`), CPU hardware/microcode, and caller-supplied pointer lifetimes.
- **Initial 16-Week Scope (1 Engineer)**:
  - **In scope:** `WorkspaceArena`, `views` bounds/strides, `validate_csr_*`, `kreduce::REPRODUCIBLE` tree + `FAST`/`COMPENSATED` FPTaylor bounds, `ktensor` SoA scalar-vs-SIMD chunk equivalence, and `sparse` Krylov status state machines.
  - **Deferred beyond Week 16:** Full `kcore` expression-AST inductive proofs, `std::simd` library internals, `matvec`/`contract_axis` full-tensor FP error bounds, and SYCL device kernels.

---

## 6. Staged Roadmap (1-Engineer Realistic Execution)

1. **Stage 0 — Seam Refactoring & Contract Lock (Weeks 1–3)**:
   - Isolate `WorkspaceArena::allocate`, `views` bounds/stride math, `validate_csr_*`, and `REPRODUCIBLE` tree logic into pure, non-throwing leaf functions behind the existing C++20 API.
   - Resolve the 8 open decisions in `new-reports1.md:51-59` (especially Krylov `non_finite` output policy and batched SoA partial-write semantics) and add `KEISAN_NO_STD_SIMD` to `CMakeLists.txt:141-179`.
2. **Stage 1 — Unbounded Memory/Index Safety via SeaHorn + Alive2 (Weeks 4–7)**:
   - Run **SeaHorn** on Clang-compiled LLVM IR of `WorkspaceArena`, `views` index/stride checks, and `validate_csr_*` to obtain *unbounded* overflow and bounds proofs.
   - Run **Alive2** on scalar vs. AVX2/AVX-512 LLVM IR for fixed-length `ktensor` batched SoA chunks.
3. **Stage 2 — Numerical & Reproducibility Assurance via FPTaylor + Lean 4 (Weeks 8–12)**:
   - Use **FPTaylor** to generate machine-checked round-off bounds for `FAST` and `COMPENSATED` (`NeumaierAcc`) reductions.
   - Prove in **Lean 4** that `parallel_reproducible_reduce_op` (`MAX_DEPTH = 7`) produces the exact same parenthesization as `pairwise_tree_blocks_op`, and formalize Krylov termination/status invariants.
   - *(Optional)* Evaluate **Low\*/KaRaMeL** extraction for `validate_csr_*` / `WorkspaceArena` if zero source-to-model gap is required by a customer.
4. **Stage 3 — Hardware/Concurrency Gate & Independent Review (Weeks 13–16)**:
   - Enable Clang TSan + `libomp` Archer/OMPT for OpenMP paths, wire Eigen3 + MPFR oracles into CI, and engage an external reviewer before publishing customer-facing claims.
