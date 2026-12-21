# Phase 0 Baseline

Reference commit: `1776b86` (`chore: land robustness and production cleanup baseline`).
Final matrix re-run executed from a clean detached worktree at `bf43735` (`chore: record Phase 0 baseline and fix matrix build failures`), after all Phase 0 source fixes were committed.
Captured: 2026-12-17/18 (UTC).

## CI matrix timings

| Job | Result | Wall seconds | Notes |
|---|---|---:|---|
| `gcc_release_avx2` | PASS | 128.00 | |
| `gcc_debug_asan_ubsan` | PASS | 313.00 | |
| `clang_release_avx2` | PASS | 69.00 | |
| `gcc_stable_cpp20_release` | PASS | 117.00 | |
| `clang_stable_cpp20_release` | PASS | 62.00 | |
| `clang_tsan` | PASS | 55.00 | |
| `package_consumer` | PASS | 2.00 | |
| `macro_matrix` | PASS | 285.00 | Full 18-target macro mix. |
| `differential_oracle` | PASS | 49.00 | |
| `simd_vs_scalar` | PASS | 93.00 | AVX-512F execution skipped: `qemu-x86_64` absent and host has no AVX-512F. |
| `eigen_compare` | PASS | 170.00 | |
| `fuzz_replay` | PASS | 6.00 | |
| `tysan` | PASS | 85.00 | |
| `coverage` | PASS | 35.00 | 80% line / 60% branch thresholds pass. |
| `assurance_ctest` | PASS | 119.00 | |
| `lean` | PASS | 18.00 | |

Source-level fixes made during Phase 0 (no warning/analyzer suppression):
- Default-initialized `std::vector` allocations in `tests/audit_math.cpp` and `tests/edge_cases_test.cpp`, and renamed a shadowing `jac` to `jac_issue42` in `tests/edge_cases_test.cpp`, resolving GCC 16 C++26 `-Wmaybe-uninitialized`.
- Marked `keisan_test_detail::free_aligned_impl` `[[gnu::noinline]]` in `tests/test_harness.hpp`, resolving the sanitizer `mismatched-new-delete` false positive.
- Guarded SIMD source length against `storage.size()` in `apply_vec_inplace_simd_loop` (`include/keisan/kcore.hpp`) so `KEISAN_NO_CHECKS` builds do not read past the source view.

## Coverage

Generated from the `coverage` job (`llvm-cov` JSON, thresholds 80% lines / 60% branches).

| Scope | Lines | Branches | Functions | Regions |
|---|---:|---:|---:|---:|
| **Total** | **86.97%** (7116/8182) | **66.72%** (2269/3401) | **97.83%** (768/785) | **79.30%** (5106/6439) |
| `include/keisan/kcore.hpp` | 89.69% | 74.23% | 98.07% | 88.16% |
| `include/keisan/kmem.hpp` | 98.25% | 58.57% | 100.00% | 75.00% |
| `include/keisan/kreduce.hpp` | 84.73% | 73.02% | 98.82% | 84.34% |
| `include/keisan/ksimd.hpp` | 92.92% | 76.00% | 92.22% | 89.47% |
| `include/keisan/ktensor.hpp` | 91.86% | 69.05% | 100.00% | 79.48% |
| `include/keisan/sparse.hpp` | 82.82% | 63.58% | 99.29% | 77.54% |
| `include/keisan/views.hpp` | 78.02% | 60.46% | 95.16% | 71.47% |

## Toolchains and available checks

- OS: Arch Linux (rolling)
- Clang: 23.1.4
- GCC: 16.2.1
- CMake: 4.4.5
- Ninja: 1.13.2
- MPFR: 4.2.2
- Eigen headers: `/usr/include/eigen3/Eigen/Core` present
- Lean / lake: present (`~/.elan/bin`)
- Alive2 (`alive-tv`), `scan-build`, `clang-tidy`: present

Skipped / not runnable on this host:
- AVX-512F execution: host lacks AVX-512F and `qemu-x86_64` is absent.
- `libc++` / MSan verification: linking with `-lc++` fails (`cannot find -lc++`).
- FPTaylor CLI: `fptaylor` is absent.

## Assurance report state

From `verification/reports/assurance-report.json` (`generated_at: 2026-12-15T17:13:27+05:30`, `fail_closed: true`):

| Gate | State |
|---|---|
| `seahorn_llvm_ir` | Proved |
| `lean4_deductive` | Proved |
| `mpfr_256bit_oracle` | Round-Off Bounded |
| `ctest_macro_matrix_and_fuzz` | Tested |
| `fptaylor_cli` | Round-Off Bounded |
| `alive2_cli` | Equivalence-Checked |

## API inventory baseline

`verification/baseline/api-inventory.yaml` is a provisional Phase 0 inventory generated from `include/keisan/*.hpp` at `1776b86` for reconciliation into `verification/manifest/api.yaml` in Phase 1:

- 8 public headers
- 3 public namespaces (`keisan`, `keisan::ops`, `keisan::simd`)
- 18 public macros
- 136 symbols / 348 declarations
- Not yet triaged into `tested` / `precondition_only` / `excluded_unsupported` / `known_gap`.

## Legacy migration tracking

`verification/manifest/migration-status.yaml` lists every legacy test file and case (12 files, 130 cases, all `pending`, each with owner and provisional target contract IDs):

| File | Cases |
|---|---:|
| `tests/coverage_boost_test.cpp` | 4 |
| `tests/audit_math.cpp` | 6 |
| `tests/property_test.cpp` | 6 |
| `tests/mpfr_oracle_test.cpp` | 4 |
| `tests/vector_math_test.cpp` | 22 |
| `tests/edge_cases_test.cpp` | 43 |
| `tests/sycl_test.cpp` | 3 |
| `tools/test_kcore.cpp` | 7 |
| `tools/test_kreduce.cpp` | 6 |
| `tools/test_ktensor.cpp` | 9 |
| `tools/test_views.cpp` | 5 |
| `tools/test_sparse.cpp` | 15 |
