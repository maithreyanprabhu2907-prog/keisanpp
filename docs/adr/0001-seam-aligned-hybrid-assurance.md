# ADR 0001: Seam-Aligned Hybrid Assurance Architecture

**Status:** Accepted  
**Date:** 2026-12-14  
**Context:** [formal-assurance-map.md](../wayfinder/formal-assurance-map.md) | [better-formal-proof-methods.md](../research/better-formal-proof-methods.md) | [ADR 0005](0005-esbmc-bitwuzla-bounded-verification.md) (proposed ESBMC+Bitwuzla BMC complement for pure leaf kernels)

## Decision

Adopt a **4-layer seam-aligned hybrid assurance architecture** for `keisanpp`'s initial 16-week vertical slice (`WorkspaceArena`, `views` bounds/strides, `validate_csr_*`, `kreduce` `REPRODUCIBLE`/`COMPENSATED`, `ktensor` batched SoA chunk equivalence, and `sparse` Krylov status invariants on `float`/`double`):

1. **Pure Non-Throwing Leaf-Kernel Seam:** Isolate core allocation, bounds/stride, and CSR validation checks into pure, `noexcept`, zero-malloc leaf functions returning explicit status codes/structs, keeping `KEISAN_THROW_OR_ABORT`, `std::span`/`mdspan`, and `#pragma omp parallel for` in thin C++20 public wrappers.
2. **LLVM-IR Verification (Clang 23 / SeaHorn / Alive2):**
   - Use **SeaHorn (`sea pf`)** on Clang LLVM IR for unbounded integer/pointer safety on loop-free/scalar bounds (`WorkspaceArena`, `views`), and **`sea bpf` + Lean 4** for `validate_csr_*` array loops (deferring `Low*`/`KaRaMeL` C extraction).
   - Use **Alive2 (`alive-tv`, built from source in CI)** on `<N x T>` LLVM IR to prove scalar-vs-SIMD equivalence (`ktensor` `simd_chunk`, `ksimd`).
3. **Numerical & Algorithmic Proofs (FPTaylor / Lean 4 / MPFR):**
   - Use **FPTaylor (MIT)** + **256-bit MPFR (LGPL-3.0+, dev/CI only)** for `FAST`/`COMPENSATED` (`NeumaierAcc`) and `OpFma` error bounds (splitting `0.5 ulp` FMA vs. unfused `a * b + c` fallback).
   - Use **Lean 4 + mathlib4 (Apache-2.0)** for `REPRODUCIBLE` binary-tree parenthesization (`MAX_DEPTH = 7`) and Krylov state-machine invariants.
4. **Pinned Baseline & Macro Gate:** Pin **Arch Linux** (immutable container digest), Clang as the primary IR-checked compiler, GCC at the **Tested** tier, `-fno-fast-math -ffp-contract=off` (round-to-nearest-even, no FTZ/DAZ), fail-closed AVX-512F/NEON runtime reporting, and add `KEISAN_NO_STD_SIMD` to `CMakeLists.txt` (`KEISAN_BUILD_MACRO_MATRIX_TESTS`).

## Consequences

- **Positive:** Bypasses C++20 template/AST/concept front-end fragility in ESBMC/CBMC, keeps 100% of the toolchain compatible with AGPLv3 + commercial dual-licensing (excluding CompCert / VST `clightgen`), and fits 1 engineer's 16-week capacity.
- **Negative / Trade-offs:** GCC builds, `libm` transcendentals, `std::simd` internals, and OpenMP runtime scheduling remain in the **Tested** tier / TCB rather than deductively proved; `alive-tv` requires a CI source build of LLVM + Alive2.
