# Phase 0 Baseline

Reference commit: `1776b86` (`chore: land robustness and production cleanup baseline`).
Matrix re-runs after the Phase 0 source fixes were made against `e0770f8` plus the working-tree fixes committed with this report.
Captured: 2026-12-17/18 (UTC).

## CI matrix timings

| Job | Result | Wall seconds | Notes |
|---|---|---:|---|
| `gcc_release_avx2` | PASS | 128.00 | Re-run after source fixes; initial run failed (126.98s) on GCC 16 C++26 `-Wmaybe-uninitialized`. |
| `gcc_debug_asan_ubsan` | PASS | 317.00 | Re-run after source fixes; initial run failed (304.03s) on ASan/UBSan `mismatched-new-delete` in the test allocation harness. |
| `clang_release_avx2` | PASS | 72.00 | |
| `gcc_stable_cpp20_release` | PASS | 120.36 | |
| `clang_stable_cpp20_release` | PASS | 65.64 | |
| `clang_tsan` | PASS | 57.00 | |
| `package_consumer` | PASS | 2.64 | |
| `macro_matrix` | PASS | 273.00 | Re-run after source fixes; initial run failed (279.90s). Sub-jobs: `mm_strict` 94s, `mm_noexc` 92s, `mm_nosimd` 34s, `mm_nochecks` 53s. |
| `differential_oracle` | PASS | 47.75 | |
| `simd_vs_scalar` | PASS | 92.53 | AVX-512F execution skipped: `qemu-x86_64` absent and host has no AVX-512F. |
| `eigen_compare` | PASS | 164.18 | |
| `fuzz_replay` | PASS | 6.08 | |
| `tysan` | PASS | 63.59 | |
| `coverage` | PASS | 35.71 | 80% line / 60% branch thresholds pass. |
| `assurance_ctest` | PASS | 85.41 | |
| `lean` | PASS | 12.25 | |

Source-level fixes made during Phase 0 (no warning/analyzer suppression):
- Default-initialized `std::vector` allocations in `tests/audit_math.cpp` and `tests/edge_cases_test.cpp`, and renamed a shadowing `jac` to `jac_issue42` in `tests/edge_cases_test.cpp`, resolving GCC 16 C++26 `-Wmaybe-uninitialized`.
- Marked `keisan_test_detail::free_aligned_impl` `[[gnu::noinline]]` in `tests/test_harness.hpp`, resolving the sanitizer `mismatched-new-delete` false positive.
- Guarded SIMD source length against `storage.size()` in `apply_vec_inplace_simd_loop` (`include/keisan/kcore.hpp`) so `KEISAN_NO_CHECKS` builds do not read past the source view.

## Coverage

Generated from the `coverage` job (`llvm-cov` JSON, thresholds 80% lines / 60% branches).

| Scope | Lines | Branches | Functions | Regions |
|---|---:|---:|---:|---:|
| **Total** | **86.82%** (7009/8073) | **66.73%** (2264/3393) | **97.95%** (764/780) | **79.13%** (5078/6417) |
| `include/keisan/kcore.hpp` | 89.68% | 74.38% | 98.07% | 88.25% |
| `include/keisan/kmem.hpp` | 98.25% | 58.57% | 100.00% | 75.00% |
| `include/keisan/kreduce.hpp` | 84.76% | 73.10% | 98.82% | 84.40% |
| `include/keisan/ksimd.hpp` | 94.55% | 70.83% | 92.05% | 89.58% |
| `include/keisan/ktensor.hpp` | 91.66% | 69.54% | 100.00% | 79.57% |
| `include/keisan/sparse.hpp` | 82.82% | 63.58% | 99.29% | 77.54% |
| `include/keisan/views.hpp` | 77.19% | 59.81% | 96.72% | 70.30% |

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
