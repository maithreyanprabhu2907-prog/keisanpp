# Wayfinder Map: `keisanpp` Formal Assurance Specification & Architecture

**Mode:** Local Markdown Wayfinder (no GitHub issues/labels)  
**Created:** 2026-12-14

## Destination

A locked, decision-complete **Stage 0–1 Assurance Specification & Hybrid Architecture** for `keisanpp` (targeting the 16-week core vertical slice: `WorkspaceArena`, `views` bounds/strides, `validate_csr_*`, `kreduce` `REPRODUCIBLE`/`COMPENSATED`, `ktensor` batched SoA chunk equivalence, and `sparse` Krylov status invariants on `float`/`double`), ready for execution tickets without further architectural ambiguity.

## Notes

- **Primary Architecture:** Seam-Aligned Hybrid Stack (**SeaHorn** on Clang LLVM IR + **Alive2/SAW** for `<N x T>` SIMD equivalence + **FPTaylor** for FP round-off + **Lean 4** for tree/state-machine proofs), as analyzed in [better-formal-proof-methods.md](file:///home/void_zlr/Dev/keisanpp/docs/research/better-formal-proof-methods.md).
- **Capacity Constraint:** 1 full-time engineer for ~16 weeks.
- **Licensing Constraint:** `keisanpp` is moving to AGPLv3 + commercial dual-licensing; keep CompCert/VST `clightgen` (INRIA Non-Commercial) out of the commercial pipeline and keep LGPL tools (MPFR) strictly in dev/CI.
- **Skills to consult per ticket:** `grilling` and `domain-modeling` (update root `GLOSSARY.md` inline as terms are resolved; offer ADRs only when hard-to-reverse trade-offs are locked).

## Decisions so far

<!-- One line per resolved ticket: - [<title>](tickets/<file>.md): <one-line gist> -->

- [Pin Linux, Compiler, libm, and CPU Release Matrix](tickets/01-pin-release-matrix.md): Arch Linux (pinned digest), Clang IR-checked + GCC tested, scalar/SSE2/AVX2+FMA runtime-required (AVX-512/NEON fail-closed), `-fno-fast-math -ffp-contract=off` round-to-nearest-even.
- [Decide Krylov `non_finite` Output State Policy](tickets/02-krylov-non-finite-policy.md): Stage candidate `x` updates in caller-provided scratch so the last finite iterate is preserved on `non_finite` (Option B, superseding the earlier Option A decision).
- [Lock Batched SoA Partial-Write Failure Contract](tickets/03-batched-soa-failure-contract.md): Document actual per-element/per-lane staging—singular lanes untouched, prior non-singular elements committed.
- [Crystallize Evidence-Tier & Solver-State Glossary](tickets/04-evidence-tier-glossary.md): Locked 5 evidence tiers and 5 solver/preconditioner states in root `GLOSSARY.md`.
- [Stage 1 Pilot: SeaHorn & Alive2 on Core Seams](tickets/05-seahorn-alive2-pilot.md): `sea pf` proved `WorkspaceArena::allocate` (`unsat`, `0.102s`), `sea bpf --bound=8` checked `validate_csr_structure` (`0.168s`; unbounded `sea pf` timed out `>3m23s`), `simd_chunk` lowers to pure `<4 x double>` IR (Alive2 requires source build—no prebuilt container).
- [Define FPTaylor & MPFR Target Bounds for `FAST` / `COMPENSATED`](tickets/06-fptaylor-reduction-bounds.md): Locked `gamma_d * sum |x_i|` (`FAST`), `(2u + O((N+P)u^2)) * sum |x_i|` (`NeumaierAcc`), split `OpFma` bounds (`0.5 ulp` FMA vs. `u(|ab|+|ab+c|)` unfused), and 256-bit MPFR oracle.
- [Lock Leaf-Kernel Seam Refactor & `KEISAN_NO_STD_SIMD` Gate](tickets/07-seam-refactor-boundary.md): Isolate `noexcept` status-returning leaf kernels (`sea pf` for loop-free bounds, `sea bpf` + Lean 4 for CSR loops), add `KEISAN_NO_STD_SIMD` to CMake matrix, and lock architecture in `docs/adr/0001-seam-aligned-hybrid-assurance.md`.

## Tickets

### Frontier (Unblocked & Unclaimed)
_(None — all charted tickets are resolved and the Destination is reached.)_

### Resolved
- [Stage 1 Pilot: SeaHorn & Alive2 on Core Seams](tickets/05-seahorn-alive2-pilot.md) (`wayfinder:prototype`) — Closed.
- [Define FPTaylor & MPFR Target Bounds for `FAST` / `COMPENSATED`](tickets/06-fptaylor-reduction-bounds.md) (`wayfinder:research`) — Closed.
- [Lock Leaf-Kernel Seam Refactor & `KEISAN_NO_STD_SIMD` Gate](tickets/07-seam-refactor-boundary.md) (`wayfinder:grilling`) — Closed.

## Not yet specified

- **Exact per-API size/nnz/batch maxima:** Depends on Stage 1 SeaHorn/Alive2/FPTaylor solver scaling from ticket `05`.
- **Integer corner-case matrix:** Mixed signedness, narrowing, and `INT_MIN` rules for `kcore`/`views`/`sparse` index types beyond `size_t` overflow checks.
- **Independent reviewer & release-report format:** Who performs the external formal-methods/C++ review and exact machine-readable `manifest/coverage.yaml` schema.
- **Optional `Low*` / `KaRaMeL` extraction:** Whether any customer requires zero source-to-model gap C extraction for `WorkspaceArena` or `validate_csr_*`.

## Out of scope

- Full 7-module × all-types × 6-backend × GCC/Clang combinatorial formal proof in the initial release (exceeds 1-engineer 16-week capacity).
- `kcore` expression-AST inductive proofs, `std::simd` library internals, `std::mdspan` interop, `matvec`/`contract_axis` full-tensor FP error bounds, and SYCL device kernels (deferred beyond the initial vertical slice).
- `std::<fn>` libm transcendental formal proofs and OpenMP runtime (`libomp`/`libgomp`) verification (covered by pinned libm differential tests and Clang TSan Archer/OMPT).
- CompCert / VST `clightgen` workflows (excluded due to INRIA Non-Commercial License).
