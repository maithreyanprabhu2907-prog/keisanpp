# ADR 0005: Native ESBMC + Bitwuzla Bounded Verification for Leaf Kernels

**Status:** Proposed (28/28 §3.3 leaf checks verified; pending CI/hook wiring and views decoupling)  
**Date:** 2027-01-01  
**Context:** [ADR 0001](0001-seam-aligned-hybrid-assurance.md) | [ADR 0004](0004-gemm-contract-nd-matrix-free-batched-soa.md)

## Problem

Under [ADR 0004](0004-gemm-contract-nd-matrix-free-batched-soa.md), `keisanpp` expanded its formal bounded-safety suite to 51 SeaHorn cases (4 unbounded CHC `sea pf` proofs + 47 bounded-safety `sea bpf` BMC checks), run inside a pinned Clang 14 SeaHorn container image via Podman/Docker. For nonlinear 64-bit bit-vector (BV) arithmetic checks—common in checked GEMM panel/tile geometry, matrix-free scratch layout, DG sum-factorization, `contract_nd` stride coalescing, and runtime-`N` batched SoA layout—`sea bpf --bmc=opsem` using Z3 inside container startup loops incurs high wall-clock cost.

## Decision

Introduce **native ESBMC v9.0.2 + Bitwuzla** as the bounded model checking (BMC) backend for pure C++20 leaf-kernel verification harnesses, while preserving **SeaHorn `sea pf`** for unbounded CHC proofs:

1. **Pure C++20 ESBMC Shim (`verification/esbmc/esbmc_shim.cpp`):**
   - Maps `__VERIFIER_error` (plain `void __VERIFIER_error(void)` matching ESBMC's built-in `esbmc_intrinsics.h` declaration without `[[noreturn]]` or trailing GCC attribute syntax, implemented via `__ESBMC_assert(false, "__VERIFIER_error")` followed by `__builtin_unreachable()`), `__VERIFIER_assume`, and all `nd_*` nondeterministic input symbols declared across `verification/seahorn/*.cpp` to ESBMC built-ins (`__ESBMC_assert`, `__ESBMC_assume`, `nondet_*`).
   - Supports `-DKEISAN_ESBMC_ND_BOOL_INT` for harnesses declaring `int nd_bool(void)` (`seahorn_diagonal_view.cpp`, `seahorn_triangular_view.cpp`) versus the default `bool nd_bool(void)` used by the §3.3 leaf harnesses.

2. **Native Bounded Runner (`verification/scripts/run_esbmc.sh`):**
   - Runs ESBMC+Bitwuzla natively (no Docker/Podman overhead) via `KEISAN_ESBMC_BIN` (auto-detecting `esbmc` in `$PATH`, failing closed with exit code `2` if absent).
   - Uses `--bitwuzla --std c++20 --no-unwinding-assertions --unwind <N> --quiet -DKEISAN_NO_EXCEPTIONS -I<repo>/include`.
   - Enforces **dual verification** on every case with per-invocation `timeout "${KEISAN_ESBMC_TIMEOUT:-90}"`:
     - **Safety pass:** exit status `0` **and** `VERIFICATION SUCCESSFUL`.
     - **Non-vacuity pass (`-DKEISAN_VACUITY_CHECK`):** non-zero exit status excluding timeout codes (`124`/`137`) **and** `VERIFICATION FAILED`.
   - Runs with bounded concurrency (`KEISAN_ESBMC_JOBS`, default `min(nproc, 4)`), signal trapping, per-case logs in `verification/reports/esbmc_<name>.log`, optional `KEISAN_ESBMC_CASE_FILTER` regex filtering, and a summary table reporting per-case and total wall-clock timings.

3. **Initial Case Split & Zero Duplicate Work (`KEISAN_SEAHORN_MODE`):**
   - `run_esbmc.sh` registers the **28 §3.3 pure leaf checks** (`--unwind 6`, matching SeaHorn `--bound=6`): `gemm_checks_*` (8), `matrix_free_checks_*` (5), `batched_soa_runtime_*` (4), `workstream_checks_*` (4), `dg_sumfact_checks_*` (4), `contract_nd_checks_*` (3).
   - The **4 sparse/ktensor BMC checks** (`sparse`, `sparse_spmv`, `ktensor_bounds`, `ktensor_lu`) remain in `run_seahorn.sh` (`non-esbmc` mode) because they transitively include `kcore.hpp` -> `mem/allocator.hpp` (3-arg aligned nothrow `::operator new`) and `core/assign.hpp` (`std::bool_constant`), which fail to parse under ESBMC v9.0.2's built-in `/esbmc-vfs/cpp` library.
   - `verification/scripts/run_seahorn.sh` adds `KEISAN_SEAHORN_MODE` (`all` default for full backwards compatibility, `pf` for unbounded CHC only, `non-esbmc` for the 23-case complement of `run_esbmc.sh`), plus an optional per-case `KEISAN_SEAHORN_TIMEOUT` safety guard (default `300s`; `0` disables).
   - **SeaHorn `sea pf`** remains the sole owner of the 4 unbounded CHC proofs (`kmem`, `views`, `kcore`, `kcore_overlap`) in the `Proved` tier per [GLOSSARY.md](../../GLOSSARY.md).

4. **Planned View-Header Decoupling (`include/keisan/views/leaf_checks.hpp`):**
   - The remaining 15 view/noalias BMC cases (`views_nd*`, `nd_broadcast`, `views_noalias_*`, `noalias`, `self_adjoint_view`, `diagonal_view`, `triangular_view`, `views_bv`) transitively include heavy `libstdc++` headers via `include/keisan/views/checks.hpp` / `kcore.hpp`.
   - Those 15 cases remain in `run_seahorn.sh` (`non-esbmc` mode) with zero coverage loss until `include/keisan/views/leaf_checks.hpp` (pure, self-contained, zero-malloc) lands and those harnesses are verified under ESBMC+Bitwuzla.

5. **Deferred CI / Hook Wiring:**
   - `.github/workflows/ci.yml` and `.githooks/pre-push` are intentionally unchanged until `run_esbmc.sh` completes an end-to-end measured run verifying pass/fail parity and timings.

## Measured Results (28-Case §3.3 Suite)

Measured natively with ESBMC v9.0.2 + Bitwuzla (`jobs=4`, `timeout=90s`, `--unwind 6`, safety + non-vacuity): **28/28 passed in `25.104s` total wall time** (`1.361s`–`7.773s` per case combined).

| Case Group | Count | Safe Range (s) | Vacuity Range (s) | Total Range (s) |
|---|---:|---:|---:|---:|
| `gemm_checks_*` | 8 | 0.973–6.795 | 0.898–1.184 | 1.871–7.773 |
| `matrix_free_checks_*` | 5 | 0.829–2.124 | 0.851–0.888 | 1.681–3.009 |
| `batched_soa_runtime_*` | 4 | 0.674–2.090 | 0.672–0.819 | 1.361–2.909 |
| `workstream_checks_*` | 4 | 1.043–5.718 | 0.871–0.953 | 1.914–6.651 |
| `dg_sumfact_checks_*` | 4 | 1.091–2.812 | 0.976–4.328 | 2.139–5.675 |
| `contract_nd_checks_*` | 3 | 0.718–5.175 | 0.729–0.845 | 1.446–6.019 |

## Rationale

- **Solver speedup on nonlinear 64-bit BV arithmetic:** Pilot probes motivated adopting Bitwuzla via native ESBMC v9.0.2, delivering roughly **10x–119x speedup** on nonlinear 64-bit bit-vector checks compared to SeaHorn `sea bpf --bmc=opsem` (Z3) inside container invocations, now confirmed by the **25.104s** end-to-end 28-case measured run above.
- **No loss of assurance tier clarity:** Bounded model checking (`--no-unwinding-assertions --unwind <N>`) provides bounded-safety evidence only; unbounded invariants remain backed by SeaHorn `sea pf` CHC proofs and Lean 4 deductive proofs.
- **No warning or toolchain compromises:** Native C++20 shim avoids GCC extension attributes and keeps CI/local hooks fail-closed with explicit exit codes.

## Consequences

- **Positive:** Eliminates container startup overhead for pure leaf BV checks, drastically shortens local and CI feedback loops, and keeps full SeaHorn `sea pf` + `non-esbmc` coverage available with zero duplication.
- **Negative / Trade-offs:** Introduces a second bounded-verification runner (`run_esbmc.sh`) whose case list must stay synchronized with `is_esbmc_covered_case()` in `run_seahorn.sh`; CI integration requires either installing/caching native ESBMC+Bitwuzla or gating gracefully with exit `2`.
