# `keisanpp` Technical Audit Report — v2

**Perspective:** Strict Technical Advisor / Numerical & PDE Solver Engineer  
**Scope:** [`include/keisan/keisan.hpp`](include/keisan/keisan.hpp) (umbrella), [`kcore.hpp`](include/keisan/kcore.hpp), [`kmem.hpp`](include/keisan/kmem.hpp), [`ksimd.hpp`](include/keisan/ksimd.hpp), [`kreduce.hpp`](include/keisan/kreduce.hpp), [`ktensor.hpp`](include/keisan/ktensor.hpp), [`views.hpp`](include/keisan/views.hpp), [`sparse.hpp`](include/keisan/sparse.hpp), [`CMakeLists.txt`](CMakeLists.txt), [`cmake/keisanConfig.cmake.in`](cmake/keisanConfig.cmake.in), [`.github/workflows/ci.yml`](.github/workflows/ci.yml), `examples/*`, `tests/*`, `benchmarks/*`, and `docs/*`  
**Verification Basis:** Directly observed source lines, CTest/CMake runs, and CI/test/benchmark definitions.

---

## Resolution & Verification Status

| Audit Item | Resolution | Verification Basis |
|---|---|---|
| **1.1 C++20 SIMD Fallback** | Added portable SIMD backend trait (`keisan::simd::SimdVec<T>` / `SimdMask<T>`) in `include/keisan/ksimd.hpp` supporting C++20 x86 AVX/AVX2/SSE2 & ARM64 NEON intrinsics alongside C++26 `std::simd`, plus `KEISAN_NO_STD_SIMD` and `KEISAN_NO_INTRINSICS` scalar fallback. Added `KEISAN_ENABLE_AVX2` option in `CMakeLists.txt`. | C++20 & C++26 `ctest` 4/4 passed; scalar fallback (`-DKEISAN_NO_STD_SIMD -DKEISAN_NO_INTRINSICS -fopenmp`) passed 6/6 across C++20 & C++26. |
| **1.2 Mixed-Type `std::vector&&` Dangling `VecRef` & Duplicated Scratch Ladders** | Wired `OwnedVecLeaf` into `OperandStorage` / `make_operand` in `include/keisan/kcore.hpp`, fixed mixed-type `std::vector&&` operators, unified compound assignments via concepts, and extracted shared `detail::with_overlap_scratch`. | Added mixed-type `std::vector<float>&& + std::vector<double>` AST test in `tests/edge_cases_test.cpp`; verified under `ZeroMallocGuard` and CTest. |
| **1.3 Reproducibility, Sparse & SYCL** | Aligned `parallel_reproducible_reduce` in `include/keisan/kreduce.hpp` so `sum_parallel(x, ReductionPolicy::REPRODUCIBLE)` is bit-identical to `sum_reproducible(x)` for all `n`. Added `JacobiPreconditioner` and right-preconditioned `gmres_solve` (`gmres_preconditioned_scratch_size`) in `include/keisan/sparse.hpp`. Guarded `<immintrin.h>` against `__SYCL_DEVICE_ONLY__`, removed `std::snprintf` from `KEISAN_HOST_DEVICE` batched solvers, and updated `docs/ktensor.md`, `docs/Cheatsheet.md`, `docs/kreduce.md`, `docs/Home.md`, and `README.md`. | Verified bit-identity for `n = 262144` (`> 65536`) across 1, 2, and 4 OpenMP threads in `tests/edge_cases_test.cpp`; verified `JacobiPreconditioner` + preconditioned `gmres_solve` under `ZeroMallocGuard`. |
| **2. QA, CI & Benchmark Blind Spots** | Added `n = 262144` (`>= 131072`) tests for all `*_parallel` functions in `tests/edge_cases_test.cpp`. Converted `ZeroMallocGuard` in `tests/edge_cases_test.cpp` & `tests/vector_math_test.cpp` to `std::atomic` and hooked C++17 aligned `operator new`/`new[]`/`delete*`. Updated `approx_eq` to combined `atol + rtol * max(|a|, |b|)`. Hardened `benchmarks/regression_bench.cpp` `--quick` mode with `UNSTABLE_FAIL_COUNT` and `FLOOR_FAIL_COUNT`. Added C++20, scalar-fallback, TSan, `-fno-exceptions`, and `windows-msvc` jobs in `.github/workflows/ci.yml`. | `ctest --output-on-failure` 4/4 passed in C++20 Release & C++26; 5/5 examples exited 0; `regression_bench --quick` exited 0 (`IMPOSSIBLE_COUNT=0`, `UNSTABLE_FAIL_COUNT=0`, `FLOOR_FAIL_COUNT=0`); `vector_math_test` & `audit_math` passed under `-std=c++20 -O2 -fno-exceptions -DKEISAN_NO_EXCEPTIONS`. |
| **3. Modular Split** | Split `include/keisan/keisan.hpp` into `kcore.hpp`, `kmem.hpp`, `ksimd.hpp`, `kreduce.hpp`, `ktensor.hpp`, plus `views.hpp` & `sparse.hpp`, with `keisan.hpp` as umbrella. | `cmake --install` installed all 8 headers + `keisanConfig.cmake`; external `find_package(keisan REQUIRED COMPONENTS OpenMP)` consumer compiled and ran (`consumer sum=62`). |

---

## Executive Summary & Delta Since v1

Since v1, `keisanpp` has addressed several major gaps:
- **CMake default lowered to C++20** (`CMakeLists.txt:15-19,35`), unblocking C++20 codebases.
- **Views & Sparse Solvers added**: `MatrixView`, `TensorView3D` (`views.hpp`), and `CsrMatrix`, `spmv`, `cg_solve` (with `PrecondFn`), and restarted `gmres_solve` (`sparse.hpp:33-779`).
- **Batched dense solvers hardened**: `try_solve_batched_soa<N>` / `lu_factor_batched_soa<N>` now support `N <= 32` (`keisan.hpp:3817,4099,4361`), partial pivoting, row equilibration, `NaN`/`Inf` checks, and non-throwing `BatchSolveResult` (`:3606`).
- **Naming & reduction improvements**: `REPRODUCIBLE`, `*_parallel`, `norm_l2`, and `reduce_min`/`reduce_max` are in place.

However, from a **strict solver-engineering standpoint**, core blockers remain—most notably **silent scalar fallback under the default C++20 build**, **untested OpenMP parallel paths**, **a remaining mixed-type rvalue dangling-pointer bug**, **opt-in-only zero-malloc enforcement**, and **a 6,057-line header monolith**.

- **Zero-Doc Intuitiveness & Ease-of-Use Score:** **`5.5 / 10`** (`kcore`/`kmem`: ~8/10; `ktensor`/zero-malloc guarantees: ~4.5/10).

---

## 1. Remaining Dealbreakers (Non-Bleeding-Edge)

### 1.1 C++20 Default vs. Dead `std::simd` Acceleration
- **Issue**: `CMakeLists.txt:15-19,35` builds with `cxx_std_20`, under which `KEISAN_HAS_STD_SIMD` (`keisan.hpp:39-44`) is **disabled** on C++20/23 toolchains (or any compiler without `<simd>`).
- **Impact**:
  - Expression loops (`assign_into` `:1128-1138`, `sum` `:2321-2336`) fall back to `KEISAN_PRAGMA_SIMD` / 8x scalar unrolls.
  - `try_solve_batched_soa` and `try_lu_factor_batched_soa` (`:3827-3977`, `:4109`) **drop completely to scalar per-element loops (`simd_end = 0`)**.
  - There are no portable SIMD intrinsics outside x86 `assign_stream`.
  - `CMakeLists.txt:107-113` only applies `-mavx2 -mfma` / `/arch:AVX2` to benchmark targets—not `keisan::keisan`, tests, or examples.

### 1.2 Memory, Lifetime & Zero-Malloc Gaps
- **Mixed-type rvalue `std::vector` dangling-pointer bug**:
  - `OwnedVecLeaf` (`keisan.hpp:616-640`) is dead code (never selected by `OperandStorage` `:676-699` or `make_operand` `:702-704`).
  - `std::vector&&` overloads (`:1759-1979`) eagerly evaluate in-place and return `std::vector` by value, breaking fusion on `(a.eval() + b) + c`. Worse, if `common_type_t<T, Rhs::value_type> != T` (e.g., `vector<float>&& + vector<double>`), the `requires` clause fails (`:1787`) and falls back to `operator+(const Lhs&, const Rhs&)` (`:1679`), binding the temporary `vector` to `const&` and storing a **dangling `VecRef` pointer** (`:595-596`).
- **Silent heap allocations without `-DKEISAN_STRICT_ZERO_MALLOC`**:
  - **7 hot paths silently heap-allocate `std::vector`** on aliasing/overlap `> STACK_BUF_CAP` (1024 host / 128 SYCL): `assign_into` (`:1082`), `apply_vec_inplace_ptr` (`:1226`), `matvec_static` (`:3162`), `matvec_transposed_static` (`:3223`), `gather` (`:3496,3565`), `contract_axis_rectangular` (`:4832`), and `contract_axis_batched` (`:5054`).
  - `assign_parallel(std::vector&)` (`:5418`) calls `dst.resize(n)` without checking capacity unless `KEISAN_STRICT_ZERO_MALLOC` is set (`:5400-5406`).
  - Expression nodes still expose `.eval()` / `operator std::vector` (`:764-770,809-815,895-901`).

### 1.3 Reproducibility, Sparse & SYCL Overstatements
- **Reproducibility mismatch**: `docs/kreduce.md:22` claims `REPRODUCIBLE` is bit-identical on *"every CPU and thread count"*, but `sum_parallel(x, REPRODUCIBLE)` (`keisan.hpp:5504-5515`) is **not bit-identical to `sum_reproducible(x)`** (`:2130-2148`) for `n > 65536` (`num_blocks > 128`) because `parallel_reproducible_reduce` (`:5366-5393`) groups blocks into 128 fixed subtrees first, altering the reduction tree. Cross-CPU FMA contraction and transcendentals (`sin`, `exp`) are also not bit-identical.
- **Sparse solver gaps**: `sparse.hpp:604-779` provides no built-in preconditioners (Jacobi/ILU) and **no preconditioned `gmres_solve` overload**; Krylov solvers (`cg_solve`, `gmres_solve`) are host-only.
- **SYCL/device gaps**: `<immintrin.h>` (`keisan.hpp:55`) is not guarded by `!defined(__SYCL_DEVICE_ONLY__)`; `sum`, `dot`, `norm_*`, `WorkspaceArena`, `cg_solve`, `gmres_solve`, and `assign_parallel` are host-only; `lu_factor_batched_soa` (`:4305,4318`) is marked `KEISAN_HOST_DEVICE` yet calls `std::snprintf` in its error path.
- **Doc mismatch**: `docs/ktensor.md:14,97` still states `N <= 16` and `docs/Cheatsheet.md:60` states `N >= 1`, whereas `keisan.hpp:3817,4099,4361` enforces `static_assert(N <= 32)` (allowing `N == 0`).

---

## 2. QA, CI & Benchmark Blind Spots

| Area | What CI/Tests Cover | Critical Blind Spot (False Confidence) |
|---|---|---|
| **OpenMP `*_parallel`** | `edge_cases_test.cpp` tests `test_openmp_determinism` and `test_assign_par_paths`. | **Never executed in parallel**: Every `*_parallel` function falls back to serial for `n < 131072` (`keisan.hpp:5419,5469,5735,5770,5832`), while tests use `n = 100003` (`edge_cases_test.cpp:721`), `20000` (`:851`), and `64` (`:1895`). `#pragma omp parallel` loops and thread-count reproducibility are **untested by CTest**. |
| **`ZeroMallocGuard`** | Hooks `::operator new` / `::operator new[]` (`edge_cases_test.cpp:39-96`, `vector_math_test.cpp:30-85`). | **Misses aligned heap allocations**: `detail::aligned_alloc_helper` (`keisan.hpp:304-322`) calls `posix_memalign` / `_aligned_malloc`, bypassing `::operator new` completely (as does C++17 aligned `operator new`). Uses non-atomic globals. |
| **Build & Flag Matrix** | `ci.yml` tests `g++-16` & `clang++` with `-DCMAKE_CXX_STANDARD=26` + ASan/UBSan + `edge-cases-matrix`. | **No C++20 CI job** despite `cxx_std_20` default; `KEISAN_NO_INTRINSICS` does not disable `KEISAN_HAS_STD_SIMD` (scalar fallback untested); zero Windows/MSVC, ARM64 (NEON/SVE), SYCL, or TSan jobs; `edge-cases-matrix` GCC `KEISAN_NO_EXCEPTIONS` (`ci.yml:141`) omits `-fno-exceptions` and skips `vector_math_test` / `audit_math`. |
| **Benchmarks & Tolerances** | `regression_bench --quick` runs in CI (`ci.yml:116-118`) with anti-hoisting guards. | `--quick` only fails on `g_impossible > 0` (`> 10x` ceiling or `matvec` diff `> 1e-10`), not on `UNSTABLE` variance or throughput regressions. `approx_eq` in tests uses pure absolute error (`1e-3`/`1e-2` even for `double` at `edge_cases_test.cpp:270-282`). |

---

## 3. Architectural Verdict: Keep / Redesign / Cut

`keisan.hpp` (6,057 lines; 7,437 lines total with `views.hpp` + `sparse.hpp`) duplicates the `STACK_BUF_CAP -> scratch -> KEISAN_STRICT_ZERO_MALLOC / std::vector / KEISAN_DEVICE_ASSERT` fallback ladder **6+ times** (`:1047-1097`, `:1191-1241`, `:1351-1427`, `:2979-3019`, `:3065-3104`, `:3465-3518`).

| Module | Verdict | Cost / Benefit Rationale |
|---|---|---|
| **`kcore`** | **Redesign** | **Keep** `TriviallyCopyable` ASTs and `assign_zero_malloc` overlap checks. **Fix** the mixed-type `std::vector&&` dangling-`VecRef` bug (`:1679`, `:1787`), remove or wire dead `OwnedVecLeaf` (`:616-640`), unify `+=/-=/*=//=` via concepts, and extract one shared overlap-scratch helper. |
| **`kmem`** | **Keep** | `aligned_allocator`, `WorkspaceArena`, and `StridedSpan` are clean and solid. Split into `kmem.hpp` and deduplicate `StridedSpan`'s overlap ladder. |
| **`ksimd`** | **Redesign** | C++26 `<simd>` is inactive under default `cxx_std_20` builds. Isolate SIMD behind a thin backend trait in `ksimd.hpp` (supporting Highway/xsimd/native intrinsics alongside `<simd>`) rather than scattering `#if defined(KEISAN_HAS_STD_SIMD)` across 15+ kernels. |
| **`kreduce`** | **Keep** | `FAST` vs. `REPRODUCIBLE` and NaN-safe `reduce_min`/`reduce_max` are high-value. Split into `kreduce.hpp`, align `sum_parallel(REPRODUCIBLE)` with `sum_reproducible`, move CFL helpers to an optional header, and reconsider `operator|` (`:2593-2596`). |
| **`ktensor`** | **Cut (from core)** | ~2,000 lines of specialized DG/SoA kernels (`matvec*`, `try_solve_batched_soa`, `contract_axis*`) inflate compile times for vector-only users. Move to an opt-in `keisan/tensor.hpp` alongside `views.hpp` and `sparse.hpp`. |

---

## 4. Prioritized Action Plan

1. **Fix correctness & UB first**:
   - Fix the mixed-type `std::vector&&` dangling `VecRef` fallback in `kcore`.
   - Remove `std::snprintf` from `KEISAN_HOST_DEVICE` `lu_factor_batched_soa` and guard `<immintrin.h>` against `__SYCL_DEVICE_ONLY__`.
   - Align `sum_parallel(REPRODUCIBLE)` and `sum_reproducible` (or document the exact `n > 65536` tree difference).
2. **Close the CI & test blind spots**:
   - Add tests with `n >= 131072` for all `*_parallel` functions + a TSan CI job.
   - Add a `cxx_std_20` CI job, a `KEISAN_NO_STD_SIMD` guard/job, and Windows/MSVC coverage.
   - Extend `ZeroMallocGuard` to catch `posix_memalign`/`_aligned_malloc` and aligned `operator new`.
3. **Modularize & restore C++20 SIMD**:
   - Split `keisan.hpp` into `kcore.hpp`, `kmem.hpp`, `ksimd.hpp`, `kreduce.hpp`, and opt-in `ktensor.hpp`.
   - Add a portable SIMD backend in `ksimd.hpp` so C++20 users get vectorized expression and batched-solver execution.
