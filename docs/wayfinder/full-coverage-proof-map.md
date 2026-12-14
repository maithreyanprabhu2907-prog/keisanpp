# Wayfinder Map: Full-Coverage Formal Proofs for Every `keisanpp` Function

**Mode:** Local Markdown Wayfinder (no GitHub issues/labels)  
**Created:** 2026-12-14  
**Updated:** 2026-12-14 (All Tickets Resolved — Execution Ready)

## Destination

A decision-complete, 5-wave **Full-Coverage Formal-Proof Specification & Seam-Aligned Hybrid Assurance Architecture** covering **every exported public function** across all 7 CPU headers (`kcore`, `kmem`, `ksimd`, `kreduce`, `ktensor`, `views`, `sparse`)—proving memory safety (conditional on valid, live caller buffers) and machine-checked mathematical/IEEE-754 accuracy with zero source-to-model gap on Clang LLVM IR, 100% header-only C++20 ergonomics, and 100% AGPLv3 + commercial dual-licensing compatibility.

## Architectural Decision: Why SeaHorn + Lean 4 + Alive2 + FPTaylor over `Low*`/KaRaMeL

- **Pragmatic Choice:** Extending [ADR 0001](file:///home/void_zlr/Dev/keisanpp/docs/adr/0001-seam-aligned-hybrid-assurance.md), `keisanpp` executes directly on **pure, `noexcept`, zero-malloc C++20 leaf kernels** behind thin `KEISAN_THROW_OR_ABORT` public wrappers, verified by **SeaHorn** (Clang LLVM-IR unbounded bounds/overflow), **Alive2** (`<N x T>` scalar-vs-SIMD IR equivalence), **FPTaylor** (IEEE-754 round-off bounds), and **Lean 4 + mathlib4** (tree/AST/Krylov/disjoint-partition proofs).
- **Why `Low*`/KaRaMeL is Deferred:** Live `podman` SeaHorn verification already proved `WorkspaceArena::allocate` (`unsat`, `0.102s`) and checked `validate_csr_structure` (`sea bpf`, `unsat`, `0.168s`) directly on Clang LLVM IR. Authoring all 7 headers in `F*`/`Low*` + `KaRaMeL` C11 extraction would break header-only `constexpr`/`KEISAN_HOST_DEVICE` C++20 ergonomics, introduce a dual-language build, and exceed 1-engineer capacity. `Low*`/KaRaMeL remains optional only for isolated C-ABI kernels if a future customer explicitly mandates C11 extraction.
- **Licensing:** `SeaHorn` (Modified BSD-3), `Alive2` (MIT), `FPTaylor` (MIT), `Lean 4` + `mathlib4` (Apache-2.0), and dev/CI-only `MPFR` (LGPL-3.0+) are 100% compatible with AGPLv3 + commercial dual-licensing. CompCert / VST (`clightgen`) remain excluded (INRIA Non-Commercial License).

## Decisions so far

- [Stage 1 `Low*` / KaRaMeL Toolchain Pilot](full-coverage-tickets/01-lowstar-toolchain-pilot.md): **Superseded by direct execution** — live SeaHorn LLVM-IR proofs succeed directly on C++20 leaf kernels; `Low*`/KaRaMeL deferred to preserve header-only C++20 ergonomics and 1-engineer velocity.
- [Lock `libm`, `OpFma`, `std::simd`, and `std::mdspan` Axiom Boundaries](full-coverage-tickets/02-libm-and-std-simd-axioms.md): **Resolved** — `libm` transcendentals axiomatized on pinned Arch Linux (**Tested**/TCB); `OpFma` split into `0.5 ulp` (FMA-capable) vs `u(|ab|+|ab+c|)+O(u^2)` (unfused fallback); `std::simd` **Tested** + `KEISAN_NO_STD_SIMD` added to macro matrix; `std::mdspan` validated at wrapper boundary.
- [Choose `kcore` Expression-AST Verification Strategy](full-coverage-tickets/03-kcore-ast-verification-model.md): **Resolved** — Strategy (A): Lean 4 inductive AST/overlap proof + SeaHorn (`memory_ranges_overlap` / `assign_fixed_extent_impl`) + Alive2 on instantiated `<N x T>` IR slices.
- [Lock OpenMP Disjoint-Partition Wrapper Contract](full-coverage-tickets/04-openmp-disjoint-partition-contract.md): **Resolved** — Thin `#pragma omp parallel for` outer shell calling `noexcept` sequential slice kernels; disjoint-partition invariant proved in Lean 4; runtime gated by Clang TSan + `libomp` Archer/OMPT.
- [Lock Wave 1–3 Leaf-Kernel Boundaries (`kmem`, `views`, `kreduce`, `ksimd`, `kcore`)](full-coverage-tickets/05-wave1-3-kernel-boundaries.md): **Resolved** — Pure `noexcept` status-returning leaf kernels (`ArenaAllocPlan`, `ViewStatus`) for Wave 1 (`kmem`, `views`, `kreduce`), Alive2 `<N x T>` equivalence for Wave 2 (`ksimd`), and Lean 4 + SeaHorn + Alive2 for Wave 3 (`kcore` ASTs).
- [Lock Wave 4–5 Leaf-Kernel + FP Specs (`ktensor`, `sparse`)](full-coverage-tickets/06-wave4-5-ktensor-sparse-specs.md): **Resolved** — Wave 4 (`ktensor`) per-lane `Singular` no-write contract + Alive2 `simd_chunk` equivalence + FPTaylor small-$N$ LU bounds; Wave 5 (`sparse`) `CsrStatus` leaf validators (`sea bpf` + Lean 4) + Alive2/FPTaylor `spmv` + Lean 4 Krylov/preconditioner state machines.

## Tickets

### Frontier (Unblocked & Unclaimed)
_(None — all 6 architectural tickets resolved; Wave 1 execution handed off to `@seam-author`.)_

### Resolved
- [01-lowstar-toolchain-pilot.md](full-coverage-tickets/01-lowstar-toolchain-pilot.md) *(Superseded by direct execution)*
- [02-libm-and-std-simd-axioms.md](full-coverage-tickets/02-libm-and-std-simd-axioms.md)
- [03-kcore-ast-verification-model.md](full-coverage-tickets/03-kcore-ast-verification-model.md)
- [04-openmp-disjoint-partition-contract.md](full-coverage-tickets/04-openmp-disjoint-partition-contract.md)
- [05-wave1-3-kernel-boundaries.md](full-coverage-tickets/05-wave1-3-kernel-boundaries.md)
- [06-wave4-5-ktensor-sparse-specs.md](full-coverage-tickets/06-wave4-5-ktensor-sparse-specs.md)

## Out of scope

- SYCL device kernels (`__SYCL_DEVICE_ONLY__`).
- Proving third-party `glibc`/`libm`, `libstdc++`/`libc++`, `libomp`/`libgomp`, Clang/GCC codegen, CPU silicon, or caller-supplied dangling pointers.
- CompCert / VST `clightgen` workflows (excluded due to INRIA Non-Commercial License).
