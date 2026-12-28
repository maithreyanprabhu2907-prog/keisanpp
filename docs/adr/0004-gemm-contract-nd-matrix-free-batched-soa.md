# ADR 0004: Dense Matrix/Tensor Kernels, Cache Blocking, Matrix-Free Execution, and Runtime-`N` Batched SoA

**Status:** Accepted  
**Date:** 2026-12-28  
**Context:** [peer-libraries-comparison.md](../research/peer-libraries-comparison.md) (§3.3) | Issue #72 | [ADR 0001](0001-seam-aligned-hybrid-assurance.md) | [ADR 0002](0002-simd-scope-expansion.md) | [ADR 0003](0003-expression-aliasing-nd-views.md)

## Decisions

1. **ISA-Tuned Real GEMM Micro-Kernels & Small-GEMM Fast Path**
   - Upgrade real `float`/`double` GEMM micro-kernels with ISA-aware `MR × NR` register tiling (AVX2, AVX-512, NEON, SSE2, scalar), K-loop unrolling, and aligned packed-panel loads (`loada`) with explicit panel alignment guarantees.
   - Add a pack-free fast path for tiny `M/N/K` problems while preserving exact `alpha`/`beta`, tail-tile bounds safety, aliasing semantics, and `KEISAN_STRICT_ZERO_MALLOC`.

2. **OpenMP Parallel GEMM with Caller-Sized Per-Thread Scratch**
   - Add OpenMP parallel `jc`/`ic` panel execution to `gemm` using deterministic thread partitions and caller-sized per-thread scratch via `gemm_scratch_size<T>(m, n, k, params, max_threads)` and `WorkspaceArena` overloads.
   - Strictly zero hidden heap allocations, zero locks, and zero atomics. Single-thread `gemm` and `gemm_scratch_size` signatures remain unchanged, with clean serial fallback when OpenMP is disabled, `max_threads <= 1`, or problem size is below the parallel threshold.

3. **Planar Split-Real/Imag `std::complex` GEMM & `Transpose::ConjTrans`**
   - Extend `Transpose` to `{NoTrans, Trans, ConjTrans}` across GEMM packing, validation, aliasing byte-span checks, and `MatrixView` overloads (`ConjTrans` behaves identically to `Trans` for real scalar types).
   - Pack `std::complex<T>` panels into split real/imag (planar) buffers within the existing `gemm_scratch_size<std::complex<T>>` byte budget (zero extra allocation), execute pure real-SIMD FMA micro-kernels in the inner `kc` loop with conjugation applied during packing, and re-interleave once on store to `C`.

4. **`contract_nd` Fast Paths & Deduplication**
   - Coalesce adjacent contiguous free/contracted axes and replace per-element `%`/`/` odometer loops with contiguous inner-axis pack/unpack loops.
   - Lower contiguous matricizable contractions directly onto `gemm` with zero pack/unpack copy when disjoint (exploiting `NoTrans`/`Trans`/`ConjTrans` and preserving full aliasing checks and `noalias`).
   - Route large contractions through parallel GEMM lowering via caller scratch / `WorkspaceArena`, and remove the duplicate rank `> 32` packing branch.

5. **Hardened `matrix_free` Coloring/Batch/Scheduler & Colored Parallel `scatter_add`**
   - Validate incidence, scratch, entity/DoF/face bounds, and capacity overflow across `coloring`, `cell_batch`, and `scheduler` via pure `noexcept` leaf checks.
   - Add `color_entities_exact_scratch_size(...)` and a non-throwing zero-malloc coloring path using caller scratch / `WorkspaceArena`.
   - Eliminate silent empty-arena returns in `matrix_free_loop` (explicit error/status aligned with `KEISAN_NO_CHECKS` / `KEISAN_STRICT_ZERO_MALLOC`).
   - Add a conflict-free, atomic-free OpenMP parallel overload to `keisan::scatter_add` accepting a `ColorPartitionView` (serial fallback without OpenMP).

6. **`WorkStream`-Style Deterministic Splitter–Worker–Copier Scheduler**
   - Add a zero-malloc, TBB-free, OpenMP-backed `workstream_loop` scheduler (with `workstream_loop_scratch_size(...)`) over caller-sized scratch ring slots for non-colored or reduction-style matrix-free passes.
   - OpenMP workers execute element kernels in parallel across the active ring window; a deterministic in-order serial copier commits slot outputs strictly in batch order (zero atomics, zero mutexes, bit-identical across thread counts).

7. **Stateless DG Sum-Factorization Helpers on `EntityBatchView`**
   - Add composable, stateless, zero-allocation, SIMD-across-elements 1D/2D/3D tensor-product `contract_axis` helpers over `EntityBatchView<T, LaneWidth>` (deal.II `step-67` style). Callers own mesh geometry, Jacobians, and PDE physics.
   - Add explicit `even_odd_contract_axis` accepting a symmetric / skew-symmetric mode flag and validated by a pure `noexcept` centrosymmetry check (halving multiply count for centrosymmetric 1D operators).
   - Add batched face trace interpolation and projection helpers integrating with `interior_face_loop` and `boundary_face_loop`.

8. **Runtime-`N` Batched SoA LU Factorization & Linear Solvers**
   - Add runtime-`N` overloads (`try_solve_batched_soa`, `try_lu_factor_batched_soa`, `try_lu_solve_batched_soa`, plus throwing wrappers and explicit scratch-size helpers) backed by caller scratch / `WorkspaceArena` with no ceiling on `N` and zero hidden heap allocation.
   - Keep the existing unrolled compile-time `N <= 32` fast path untouched and preserve exact per-lane *Singular* and *Non-Finite* semantics per [GLOSSARY.md](../../GLOSSARY.md) (failing lanes leave output untouched while valid lanes commit, reporting the smallest failing batch index).

9. **Pure `noexcept`, Zero-Malloc Leaf Validation Seam**
   - Extract §3.3 validation and index-geometry helpers into pure, self-contained, `noexcept`, zero-malloc headers (no `ksimd.hpp`, OpenMP, or exception dependencies so Clang 14 SeaHorn and Alive2 verify them directly):
     - `include/keisan/gemm/checks.hpp`: panel/block geometry, checked round-up and scratch overflow, matrix argument validation, scratch capacity, and packed-panel offset arithmetic.
     - `include/keisan/matrix_free/checks.hpp`: coloring output/scratch/incidence overflow, cell connectivity and cell/DoF/face index bounds, loop scratch overflow/capacity, and 1D centrosymmetry validation (symmetric and skew-symmetric modes).

10. **Explicitly Deferred / Out of Scope**
    - External BLAS / LAPACK bridges (intentional non-goal per peer comparison §4A).
    - Intel TBB or lock-based work-stealing runtimes.
    - Mesh topology generation, geometry/Jacobian storage, and PDE physics ownership inside `keisanpp`.

## Delivery Order

1. **#73 (this ADR & prefactor):** Record ADR 0004, extract `gemm/checks.hpp` and `matrix_free/checks.hpp`, wire existing callers with zero behavioral regression, add SeaHorn and Alive2 harnesses.
2. **#74:** ISA-tuned real `MR × NR` GEMM micro-kernels, K-unrolling, aligned loads, and small-GEMM fast path.
3. **#75:** Hardened `matrix_free` coloring/batch/scheduler, `color_entities_exact_scratch_size`, and colored parallel `scatter_add`.
4. **#76:** Runtime-`N` `batched_soa` LU factorization and linear solvers.
5. **#77:** `Transpose::ConjTrans` and planar real-SIMD `std::complex` GEMM micro-kernels.
6. **#78:** OpenMP parallel GEMM with caller-sized per-thread scratch.
7. **#79:** `WorkStream`-style deterministic splitter–worker–copier scheduler.
8. **#80:** Stateless DG sum-factorization, `even_odd_contract_axis`, and face trace helpers on `EntityBatchView`.
9. **#81:** `contract_nd` fast paths: zero-copy GEMM lowering, axis coalescing, contiguous packing, and rank `> 32` deduplication.
10. **#82:** §3.3 benchmarks vs Eigen 5.0, end-to-end integration tests, fuzz replay extensions, verification manifests, and doc updates.

## Consequences & Alignment with ADR 0001 / ADR 0003

- **Direct alignment with ADR 0001 layer 1:** Pure `noexcept`, zero-malloc leaf kernels separate validation and index arithmetic from C++20 `KEISAN_THROW_OR_ABORT`, `std::span`, `WorkspaceArena`, and OpenMP wrappers.
- **Direct alignment with ADR 0003:** Preserves `keisan::noalias(dst)`, checked overlap classification, zero-allocation hot paths, and `KEISAN_STRICT_ZERO_MALLOC` semantics across `gemm` and `contract_nd`.
- **Verification impact:**
  - Unbounded CHC invariants (`sea pf`, `Proved` tier per [GLOSSARY.md](../../GLOSSARY.md)) remain intact for `kmem`, `views`, `kcore`, and `kcore_overlap`.
  - §3.3 GEMM geometry/overflow/offset and `matrix_free` coloring/bounds/loop-scratch leaf kernels are checked with SeaHorn bounded-safety BMC (`sea bpf --with-arith-overflow=true --bmc=opsem --bound=6`) including non-vacuity `sat` checks; bounded BMC is distinct from unbounded CHC `Proved` evidence. (`check_centrosymmetric_1d` and `compute_{cell,interior_face}_incidence_checked` are unit-tested in #73 and receive dedicated SeaHorn harnesses when wired into #80 and #75.)
  - Packed-panel offset arithmetic and subsequent SIMD/fast-path kernels are checked with Alive2 (`alive-tv`, `Equivalence-Checked` tier) under `-fno-fast-math -ffp-contract=off`.
  - Unit tests, Eigen 5.0 differential oracles, `KEISAN_STRICT_ZERO_MALLOC`, ASan+UBSan+LSan, Clang TSan, and the full 18-target macro matrix remain required (`Tested` tier) with zero warning or analyzer suppressions.
- **Licensing & dependencies:** 100% header-only, zero external dependencies, compatible with AGPLv3 + commercial dual-licensing.
