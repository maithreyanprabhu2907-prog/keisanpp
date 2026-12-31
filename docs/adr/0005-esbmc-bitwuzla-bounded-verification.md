# ADR 0005: Native ESBMC + Bitwuzla Bounded Verification for Leaf Kernels

**Status:** Accepted (40 ESBMC + 11 SeaHorn split wired in CI and pre-push)  
**Date:** 2027-01-01  
**Context:** [ADR 0001](0001-seam-aligned-hybrid-assurance.md) | [ADR 0004](0004-gemm-contract-nd-matrix-free-batched-soa.md)

## Problem

Under [ADR 0004](0004-gemm-contract-nd-matrix-free-batched-soa.md), `keisanpp` expanded its formal bounded-safety suite to 51 SeaHorn cases (4 unbounded CHC `sea pf` proofs + 47 bounded-safety `sea bpf` BMC checks), run inside a pinned Clang 14 SeaHorn container image via Podman/Docker. For nonlinear 64-bit bit-vector (BV) arithmetic checks—common in checked GEMM panel/tile geometry, matrix-free scratch layout, DG sum-factorization, `contract_nd` stride coalescing, runtime-`N` batched SoA layout, and ND/structured view validation—`sea bpf --bmc=opsem` using Z3 inside container startup loops incurs high wall-clock cost.

## Decision

Adopt **native ESBMC v9.0.2 + Bitwuzla** as the bounded model checking (BMC) backend for pure C++20 leaf-kernel verification harnesses, while preserving **SeaHorn `sea pf`** for unbounded CHC proofs and retaining solver-faster / `kcore.hpp`-dependent `sea bpf` cases in SeaHorn:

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

3. **Pure View Leaf Decoupling (`include/keisan/core/overlap_checks.hpp`, `include/keisan/views/leaf_checks.hpp`):**
   - Pure `noexcept`, zero-allocation leaf validation, stride/extent/offset/overlap, broadcast, and structured-view index/status kernels were extracted from `core/aliasing.hpp` and `views/checks.hpp` into minimal-header leaf headers (`<cstddef>`, `<cstdint>`, `<limits>`, `<type_traits>`), with existing headers re-including them for full backwards compatibility.
   - `views/{self_adjoint_view,diagonal_view,triangular_view}.hpp` include `../config/platform.hpp` before `leaf_checks.hpp` so `KEISAN_LEAF_HOST_DEVICE` expands properly to `SYCL_EXTERNAL` even if included first in a SYCL translation unit.

4. **Accepted 40 ESBMC + 11 SeaHorn Case Split (Zero Overlap, Zero Gaps):**
   - `verification/scripts/run_esbmc.sh` owns **40 bounded-safety cases**:
     - **28 §3.3 pure leaf checks** (`--unwind 6`, matching SeaHorn `--bound=6`): `gemm_checks_*` (8), `matrix_free_checks_*` (5), `batched_soa_runtime_*` (4), `workstream_checks_*` (4), `dg_sumfact_checks_*` (4), `contract_nd_checks_*` (3).
     - **12 decoupled `views_*` leaf checks** (`--unwind 10`): `views_nd`, `views_nd_ops`, `views_nd_offset`, `nd_broadcast`, `views_noalias_2d`, `views_noalias_3d`, `views_noalias_nd`, `views_noalias_disjoint`, `views_noalias_signed`, `self_adjoint_view`, `diagonal_view` (`-DKEISAN_ESBMC_ND_BOOL_INT`), `triangular_view` (`-DKEISAN_ESBMC_ND_BOOL_INT`).
   - `verification/scripts/run_seahorn.sh` (`KEISAN_SEAHORN_MODE=non-esbmc`) owns the exact **11-case complement** (while keeping `KEISAN_SEAHORN_MODE=all` as the default for full 51-case backwards compatibility, `pf` for unbounded CHC only, and `KEISAN_SEAHORN_TIMEOUT` defaulting to `300s`; `0` disables):
     - **4 unbounded CHC `sea pf` proofs** (`Proved` tier per [GLOSSARY.md](../../GLOSSARY.md)): `views`, `kcore`, `kcore_overlap`, `kmem`.
     - **2 decoupled view BMC checks intentionally kept in SeaHorn for speed**: `views_bv` (timed out at `90.015s` in Bitwuzla solving 23 VCCs / 171 assignments; `6.7s` in SeaHorn) and `views_noalias_reversed` (`79.423s` safe in Bitwuzla; `4.4s` in SeaHorn).
     - **5 `kcore.hpp`-dependent BMC checks**: `noalias` (tests `classify_overlap(VecRef)` agreement in `kcore.hpp`), plus `sparse`, `sparse_spmv`, `ktensor_bounds`, and `ktensor_lu` (transitively include `kcore.hpp` -> `mem/allocator.hpp`'s 3-arg aligned nothrow `::operator new` and `core/assign.hpp`'s `std::bool_constant`, which fail to parse under ESBMC v9.0.2's built-in `/esbmc-vfs/cpp` library).

5. **CI and Local Pre-Push Wiring:**
   - `.github/workflows/ci.yml` (`formal-assurance` job) downloads, caches (via `actions/cache@v4`), and SHA-256 verifies pinned ESBMC `v9.0.2` (`esbmc-linux.zip`, SHA-256 `2bbee873a85f4ba41b769365a1832fe37c1ae3f0d35351c6f004f282e7d1d8a3`), runs `run_esbmc.sh` (40/40), and runs `run_seahorn.sh` with `KEISAN_SEAHORN_MODE=non-esbmc` (11/11).
   - `.githooks/pre-push` auto-detects `esbmc` (via `KEISAN_ESBMC_BIN` or `$PATH`): when available, it runs `run_esbmc.sh` (40/40) followed by `KEISAN_SEAHORN_MODE=non-esbmc` on `run_all.sh` (11/11 SeaHorn + Lean 4 + Alive2 + FPTaylor + MPFR); when absent, it falls back cleanly to `KEISAN_SEAHORN_MODE=all` (51/51 SeaHorn) so zero environments lose coverage.

## Measured Results

### 28 §3.3 Pure Leaf Checks (`--unwind 6`)

Measured natively with ESBMC v9.0.2 + Bitwuzla (`jobs=4`, `timeout=90s`, safety + non-vacuity): **28/28 passed in `25.104s` total wall time** (`1.361s`–`7.773s` per case combined; re-run `24.985s`).

| Case Group | Count | Safe Range (s) | Vacuity Range (s) | Total Range (s) |
|---|---:|---:|---:|---:|
| `gemm_checks_*` | 8 | 0.973–6.795 | 0.898–1.184 | 1.871–7.773 |
| `matrix_free_checks_*` | 5 | 0.829–2.124 | 0.851–0.888 | 1.681–3.009 |
| `batched_soa_runtime_*` | 4 | 0.674–2.090 | 0.672–0.819 | 1.361–2.909 |
| `workstream_checks_*` | 4 | 1.043–5.718 | 0.871–0.953 | 1.914–6.651 |
| `dg_sumfact_checks_*` | 4 | 1.091–2.812 | 0.976–4.328 | 2.139–5.675 |
| `contract_nd_checks_*` | 3 | 0.718–5.175 | 0.729–0.845 | 1.446–6.019 |

### 14 Decoupled View/Noalias Cases (`--unwind 10`, 12 Promoted + 2 Kept in SeaHorn)

Measured natively with ESBMC v9.0.2 + Bitwuzla (`timeout=90s`, safety + non-vacuity; `-DKEISAN_ESBMC_ND_BOOL_INT` for `diagonal_view` and `triangular_view`): all 14 parsed with zero errors; **12 promoted to `run_esbmc.sh`**, **2 intentionally kept in SeaHorn `non-esbmc`**.

| Case | Backend | ESBMC Safe (s) | ESBMC Vac (s) | Note |
|---|---|---:|---:|---|
| `views_nd` | ESBMC | 1.125 | 1.109 | Promoted |
| `views_nd_ops` | ESBMC | 7.825 | 0.917 | Promoted |
| `views_nd_offset` | ESBMC | 4.574 | 0.773 | Promoted |
| `nd_broadcast` | ESBMC | 0.710 | 0.720 | Promoted |
| `views_noalias_2d`..`views_noalias_signed` (cases 0–4) | ESBMC | 0.628–1.324 | 0.636–0.668 | Promoted (5 cases) |
| `self_adjoint_view` | ESBMC | 0.983 | 0.712 | Promoted |
| `diagonal_view` | ESBMC | 0.842 | 0.775 | Promoted (`-DKEISAN_ESBMC_ND_BOOL_INT`) |
| `triangular_view` | ESBMC | 0.726 | 0.735 | Promoted (`-DKEISAN_ESBMC_ND_BOOL_INT`) |
| `views_bv` | SeaHorn (`non-esbmc`) | timeout (90.015) | 0.761 | Kept in SeaHorn (`6.7s`) |
| `views_noalias_reversed` (case 5) | SeaHorn (`non-esbmc`) | 79.423 | 1.925 | Kept in SeaHorn (`4.4s`) |

## Rationale

- **Solver speedup on nonlinear 64-bit BV arithmetic:** Native ESBMC v9.0.2 + Bitwuzla delivers roughly **10x–119x speedup** on nonlinear 64-bit bit-vector checks compared to SeaHorn `sea bpf --bmc=opsem` (Z3) inside container invocations, while retaining SeaHorn for the two cases where Z3/SeaHorn is dramatically faster (`views_bv`, `views_noalias_reversed`).
- **No loss of assurance tier clarity:** Bounded model checking (`--no-unwinding-assertions --unwind <N>`) provides bounded-safety evidence only; unbounded invariants remain backed by SeaHorn `sea pf` CHC proofs and Lean 4 deductive proofs.
- **No warning or toolchain compromises:** Native C++20 shim avoids GCC extension attributes, CI pins the ESBMC archive by SHA-256, and local hooks fail closed with explicit exit codes (or fall back cleanly to 51/51 SeaHorn when ESBMC is absent).

## Consequences

- **Positive:** Eliminates container startup overhead for 40/51 bounded BV checks, drastically shortens local and CI feedback loops, and keeps full SeaHorn `sea pf` + `non-esbmc` coverage available with zero duplication and zero gaps.
- **Negative / Trade-offs:** Introduces a second bounded-verification runner (`run_esbmc.sh`) whose 40-case list must stay synchronized with `is_esbmc_covered_case()` in `run_seahorn.sh`; CI caches and verifies the pinned ESBMC v9.0.2 archive.
