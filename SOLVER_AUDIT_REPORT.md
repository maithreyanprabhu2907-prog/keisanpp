# `keisanpp` Technical Audit & Ergonomics Report

**Perspective:** Numerical / PDE / Scientific Solver Engineer  
**Scope:** [`include/keisan/keisan.hpp`](include/keisan/keisan.hpp), [`include/keisan/views.hpp`](include/keisan/views.hpp), [`include/keisan/sparse.hpp`](include/keisan/sparse.hpp), [`CMakeLists.txt`](CMakeLists.txt), [`cmake/keisanConfig.cmake.in`](cmake/keisanConfig.cmake.in), `examples/*`, `tests/*`, `benchmarks/*`, `docs/*`, and `README.md`  
**Verification Status:** **ALL AUDIT ITEMS RESOLVED & VERIFIED** (original audit findings preserved below for historical reference).

---

## Resolution & Verification Status

| Audit Area | Resolution Summary | Key Files / Symbols | Verification |
|---|---|---|---|
| **1.1 AST Lifetime & Zero-Malloc** | Added `detail::OwnedVecLeaf<Vec>`, deleted raw rvalue container overloads, made `operator std::vector<value_type>() const` `explicit`, added `std::span<T> scratch` overloads (`assign_into`, `apply_vec_inplace_ptr`, `gather`, `matvec*`, `contract_axis_rectangular`) for `n > 1024` / `rows > 128` under `KEISAN_STRICT_ZERO_MALLOC` | `include/keisan/keisan.hpp`, `tests/edge_cases_test.cpp` | Verified with `KEISAN_STRICT_ZERO_MALLOC` + `ZeroMallocGuard` |
| **1.2 `std::complex`, Math & Reproducibility** | Fixed `norm_inf` / `norm_l1` via `real_of<Val>::type` + `std::abs`, fixed `u \| v` to call `dot_conj`, added `ReductionPolicy::REPRODUCIBLE` to `norm_l2`, `norm_l2_squared`, `norm_l1`, `dot_conj`, `sum_parallel`, `dot_parallel`; added `tan`, `tanh`, `expm1`, `log1p`, `atan2`, `copysign`; added row-scaled pivot tolerance, non-mutating failure, `failed_batch_index`, and `try_solve_batched_soa` / `try_lu_factor_batched_soa` / `BatchSolveResult` | `include/keisan/keisan.hpp`, `tests/edge_cases_test.cpp` | Verified in `edge_cases_test` & `no_intrinsics_test` (4/4 `ctest`) |
| **1.3 Views, Sparse, `N > 4` SIMD, `StridedSpan`, OpenMP** | Created `views.hpp` (`MatrixView`, `TensorView3D`, optional `std::mdspan`) and `sparse.hpp` (`CsrMatrix`, `CsrMatrixView`, `spmv`, `cg_solve`, `gmres_solve`, `KrylovResult`); generalized `solve_batched_soa<N>` / `lu_*_batched_soa<N>` SIMD up to `N <= 32`; added `StridedSpan` LHS operators (`<<=`, `+=`, `-=`, `*=`, `/=`), `begin`/`end`, `subspan`; added OpenMP to `matvec`, `contract_axis_batched`, batched solvers, and `norm_l2_parallel` / `norm_inf_parallel` / `norm_l1_parallel` | `include/keisan/views.hpp`, `include/keisan/sparse.hpp`, `include/keisan/keisan.hpp`, `tests/edge_cases_test.cpp` | Verified for `N = 5, 6, 8, 12`, poorly-scaled & singular cases, `MatrixView`, `TensorView3D`, `cg_solve`, `gmres_solve`, OpenMP |
| **1.4 Toolchain, Build & Verification** | Lowered C++ baseline to **C++20** (`cxx_std_20`), propagated OpenMP in `cmake/keisanConfig.cmake.in`, enabled `find_package(OpenMP)` for examples, replaced `/fp:fast`/`-Ofast` on `benchmark` & `regression_bench` with `/fp:precise`/`-O3`, removed `_ITERATOR_DEBUG_LEVEL 0` and silent benchmark clamping, added RK4 $O(\Delta t^4)$ convergence & 4-pt Gauss-Legendre 3D quadrature tests | `CMakeLists.txt`, `cmake/keisanConfig.cmake.in`, `benchmarks/*.cpp`, `tests/*.cpp` | C++20 Release (28/28 targets, 4/4 `ctest`, 5/5 examples), C++26 (18/18 targets, 4/4 `ctest`), `cmake --install` + OpenMP consumer |
| **2 & 3 Ergonomics, Renames & Docs** | Applied all Section 3.1–3.4 renames (`KEISAN_HOST_DEVICE_INLINE`, `VectorExpression`, `SyclCompatible`, `assign_into`, `ReductionPolicy::REPRODUCIBLE`, `*_parallel`, `norm_l2*`, `dot_conj`, `matvec*_static`, `*_batched_soa`, `contract_axis_rectangular`, `reduce_min`/`reduce_max`), fixed `scatter_add(dst, src, indices, count)` order, added `std::span`/`StridedSpan` overloads, documented all macros, updated `examples/*`, `docs/*`, `docs/architecture.svg`, `README.md` | `include/keisan/keisan.hpp`, `examples/*`, `docs/*`, `README.md` | `git grep` confirmed 0 `_ITERATOR_DEBUG_LEVEL` and 0 stale pre-rename API symbols |

---

## Executive Summary

`keisanpp` is promising as a **lightweight fused-vector and small-block DG kernel helper** if you strictly control object lifetimes, stay within `N <= 4` batched systems, and target a C++26 toolchain. However, for production scientific/PDE solver work, several non-bleeding-edge gaps—specifically **dangling-pointer AST traps, broken `std::complex` support, silent `malloc` vs. `bad_alloc` cliffs at `n > 1024`, a `N <= 4` SIMD limit on batched linear solvers, and a forced C++26 requirement**—make it difficult to adopt without hardening.

- **Zero-Doc Intuitiveness & Ease-of-Use Score:** **`5.5 / 10`** overall
  - Basic vector expressions & memory arena (`kcore` / `kmem`): **`~8 / 10`**
  - Tensor/batched kernels & zero-malloc guarantees (`ktensor`): **`~4.5 / 10`**

---

## 1. Solver Engineer Dealbreakers (Non-Bleeding-Edge)

### 1.1 Memory, Lifetime & Zero-Malloc Hazards

1. **Dangling-pointer AST traps in expression templates**
   - `VecRef` (`include/keisan/keisan.hpp:522-553`) stores a raw `const value_type* ptr_`. Passing any temporary container to `fma` (`:1614`), `min`/`max` (`:4488`, `:4503`), `clamp` (`:4475`), `sqrt`..`pow` (`:4522-4559`), `std::array` rvalues, or mixed-precision `std::vector` rvalues (where `common_type_t != T`, bypassing `:1460-1594`) produces an expression holding a dangling pointer.
   - Chaining rvalue expressions such as `(std::move(a) + b) * c` eagerly evaluates `std::move(a) + b` into a temporary `std::vector` (`:1463`), which `* c` (`:1402`) wraps in `VecRef`—causing a use-after-free if stored or chained.
2. **Silent heap allocations despite zero-malloc branding**
   - `BinExpr`, `UnaryExpr`, and `TernaryExpr` expose non-explicit `operator std::vector<value_type>() const` (`:674`, `:719`, `:805`), so `std::vector<double> r = a + b;` silently heap-allocates even when `KEISAN_STRICT_ZERO_MALLOC` is defined.
   - Under `KEISAN_STRICT_ZERO_MALLOC`, aliased calls to `eval_into_extent` (`:959`), `apply_vec_inplace_ptr` (`:1080`), `gather` (`:2779`), and `contract_axis_rect` (`:3694`) throw `bad_alloc`/abort once `n > 1024` (or `rows > 128` in `matvec` at `:2472`). Without `KEISAN_STRICT_ZERO_MALLOC`, they silently `malloc`. For 3D high-order DG ($p \ge 10$, $11^3 = 1331$), in-place `contract_axis` hits this limit immediately.
   - `assign_par` (`:4211`) calls `dst.resize(n)` without checking `dst.capacity() < n` unless `KEISAN_STRICT_ZERO_MALLOC` is defined, and OpenMP requires manual pre-warming before `ZeroMallocGuard` (`tests/edge_cases_test.cpp:1364-1371`).

### 1.2 Broken `std::complex` Support & Numerical Gaps

1. **Compile failures and silent math bugs on `std::complex<T>`**
   - `norm_inf` (`:4377`, `:4419`) and `norm_l1` (`:4429`, `:4462`) compute `ResType = std::conditional_t<std::is_floating_point_v<Val>, Val, double>` and then `static_cast<ResType>(op[i])`, which **fails to compile** for `std::complex<T>` (unlike `norm_sq`/`norm`, which use `real_of<Val>::type` at `:1950`, `:2007`).
   - `u | v` (`:2112`) calls `dot()` (unconjugated) instead of `dotc()` (`:2050`)—a silent mathematical bug for complex inner products.
   - `std::complex` receives zero `std::simd` acceleration across the header.
2. **Incomplete reproducibility & math coverage**
   - `ReductionPolicy::REPRO` is only supported on `sum` and `dot`—not `norm`, `norm_sq`, `norm_l1`, `dotc`, `sum_par`, or `dot_par`.
   - Common solver math functions (`tan`, `atan2`, `tanh`, `expm1`, `log1p`, `copysign`) are missing.
   - Singularity checks in `solve_nxn_batched` / `lu_factor_nxn_batched` use unscaled `max_abs * rel_eps` (`:2921-2922`, `:2999-3000`), which can false-positive on poorly scaled coupled systems, mutates output, and throws without reporting which batch element failed.

### 1.3 Missing Solver Fundamentals

1. **No sparse linear algebra or matrix/tensor view abstraction**: No CSR/BSR storage, SpMV, or Krylov solvers (CG/GMRES); no `MatrixView` or `mdspan` support (despite requiring C++26)—callers pass raw pointers and manual `(nx, ny, nz)` dimensions everywhere.
2. **Batched linear solver SIMD cliff at $N = 4$**: `solve_nxn_batched<N>`, `lu_factor_nxn_batched<N>`, and `lu_solve_nxn_batched<N>` (`:2881`, `:3091`, `:3291`) only SIMD-vectorize for **`N <= 4`** (`:2897`, `:3107`, `:3307`). Real 3D Euler ($N=5$), Navier-Stokes ($N=6..7$), MHD ($N=8..9$), and reacting flows ($N \le 16$) fall back to scalar.
3. **`StridedSpan` is second-class**: `StridedSpan` (`:2625`) cannot be used as an LHS target (`<<=`, `+=`, `-=`, `*=`, `/=` only accept `vector`/`span`/`array` at `:1195-1359`) and lacks `begin`/`end`/`subspan`.
4. **Limited OpenMP parallelization**: Only `assign_par`, `dot_par`, and `sum_par` are parallelized (each spawning a fresh `#pragma omp parallel` region, capped at `MAX_OMP_THREADS = 128` at `:4041`, `:4116`). `matvec`, `contract_axis_batched`, `solve_nxn_batched`, `norm`, `norm_inf`, and `norm_l1` have no OpenMP support.

### 1.4 Build, Toolchain & Verification Red Flags

1. **Forced C++26 (`CMakeLists.txt:15,33`)**: `target_compile_features(keisan INTERFACE cxx_std_26)` locks out C++17/20 production solvers and most HPC/GPU toolchains (`nvcc`, `hipcc`, older cluster compilers). Without `KEISAN_HAS_STD_SIMD`, compute degrades to scalar loops + compiler pragmas.
2. **Incomplete CMake OpenMP propagation**: `cmake/keisanConfig.cmake.in:1-4` has no `find_dependency(OpenMP)`, and `CMakeLists.txt:69,100,178-193` only calls `find_package(OpenMP)` when tests or benchmarks are enabled—building examples alone silently drops OpenMP from `05_repro_openmp`.
3. **MSVC Debug ABI workaround**: Tests and benchmarks force `#define _ITERATOR_DEBUG_LEVEL 0` under `_DEBUG` (`tests/edge_cases_test.cpp:5-7`, `tests/vector_math_test.cpp:5-7`, `benchmarks/benchmark.cpp:5-7`, `benchmarks/opt_compare.cpp:1-3`), incompatible with standard MSVC Debug builds.
4. **Benchmark & test verification gaps**:
   - Benchmarks compile with `/fp:fast` / `-Ofast` (`CMakeLists.txt:118,124,139,168,172`), disabling IEEE-754 guarantees.
   - `benchmarks/opt_compare.cpp:57-82` and `benchmarks/benchmark.cpp:118-150` silently clamp reported bandwidth (`55.0` or `1200.0` GB/s), GFLOPS (`500.0`), and speedup (`1000.0`), masking timer/hoisting bugs or modern DDR5/HBM numbers.
   - No PDE/ODE convergence or quadrature-exactness tests (`examples/02_zero_malloc_rk.cpp` runs 3 constant steps); batched solvers are only tested up to `N=6` (`tests/edge_cases_test.cpp:579-588,1282-1286`), with only one 4x4 Hilbert residual check at `1e-8` (`tests/audit_math.cpp:347-375`).

---

## 2. Zero-Doc Intuitiveness & Ergonomics Analysis (`5.5 / 10`)

### What Forces Developers Back to the Docs
1. **ADL trap (`keisan::ops`)**: Because `std::vector` lives in `std`, `a + b` or `a <<= b` won't compile without `using namespace keisan;` or `using namespace keisan::ops;` (`include/keisan/keisan.hpp:1192`).
2. **Inconsistent assignment idioms**:
   - `keisan::assign(out, expr)` (`:1598`), `assign_stream` (`:2122`), and `assign_par` (`:4191`) only accept `std::vector`, forcing `eval_into(k1.data(), n, expr)` (`examples/02_zero_malloc_rk.cpp:19`) for `std::span`—even though `u += 0.1 * tmp` works on `std::span`, and `operator<<=` (`:1195-1212`) works on `vector`, `span`, and `array` (yet `<<=` is unused in `examples/` and omitted from `docs/Cheatsheet.md`).
3. **Asymmetric `std::span` & type overloads**:
   - `lu_factor_nxn_batched` (`:3268`) and `lu_solve_nxn_batched` (`:3412`) have `std::span` overloads, while `solve_nxn_batched` (`:2881`), `matvec*` (`:2457-2618`), and `transpose_*` (`:3434-3459`) do not.
   - `contract_axis` `std::span` overload (`:3769`) accepts distinct `InT`/`OutT` but forwards to the pointer overload (`:3755`), which requires identical `T`.
4. **Swapped argument order (`gather` vs. `scatter_add`)**: `gather(dst, src, indices, count)` (`:2763`, `:2812`) puts `indices` 3rd; `scatter_add(dst, indices, src, count)` (`:2864`, `:2871`) puts `indices` 2nd.
5. **Opaque tensor & batched layouts**:
   - `contract_axis<Axis::X, N>(D, in, out, nx, ny, nz)` (`examples/03_sum_factorization.cpp:11-13`) uses `0` as a runtime-size sentinel while still requiring `nx, ny, nz` runtime args, and neither `x`-fastest/`z`-slowest order nor `D` row-major layout is evident from the signature.
   - `contract_axis_batched` (`:3796`) uses `[batch][z][y][x]` AoS-of-grids, whereas `solve_nxn_batched` (`examples/04_batched_imex.cpp:10-28`) requires manually building $N^2 + 2N$ SoA raw-pointer arrays, and `lu_factor_nxn_batched` stores `1/U[r][r]` on the diagonal (`:3088`).
6. **Hidden thresholds & undocumented macros**:
   - `*_par` functions silently run serially for `n < 131072` (`:4212`, `:4233`, `:4249`).
   - `KEISAN_NO_INTRINSICS`, `KEISAN_NO_EXCEPTIONS`, and `KEISAN_NO_CHECKS` are omitted from the top TL;DR of `keisan.hpp` (`:4-18`), forcing a lookup in `docs/Cheatsheet.md:76-79`.
   - `min_val`/`max_val` throw on empty inputs (`:4269`, `:4324`), whereas `sum`/`norm*` return `0`.

---

## 3. Verified User-Friendly Rename Recommendations

### 3.1 Public Functions, Types, Concepts & Macros (`include/keisan/keisan.hpp`)

| Current Name | Line(s) | Suggested Rename | Rationale |
|---|---|---|---|
| `KEISAN_HD_INLINE`, `KEISAN_D_INLINE` | `:103-104` | `KEISAN_HOST_DEVICE_INLINE`, `KEISAN_DEVICE_INLINE` | Cryptic macro abbreviations |
| `VecExpression`, `sycl_compatible` | `:273`, `:280` | `VectorExpression`, `SyclCompatible` | Inconsistent abbreviation (`NumericVector`, `VectorOperand`) and casing (`snake_case` vs `PascalCase`) |
| `eval_into_extent`, `eval_into` | `:930-931`, `:1024-1025` | `assign_fixed_extent` / `assign_into` (or `assign` overloads) | Inconsistent with `assign` (`:1597`), `assign_stream`, `assign_par` |
| `ReductionPolicy::REPRO`, `sum_repro`, `dot_repro` | `:1736-1739`, `:1743`, `:1778` | `ReductionPolicy::REPRODUCIBLE`, `sum_reproducible`, `dot_reproducible` | Clipped slang abbreviation |
| `assign_par`, `dot_par`, `sum_par` | `:4191`, `:4229`, `:4246` | `assign_parallel`, `dot_parallel`, `sum_parallel` | Abbreviated `_par` suffix (vs `_deterministic`, `_stream`) |
| `norm`, `norm_sq` | `:2005`, `:1947` | `norm_l2` (keep `norm` as alias), `norm_l2_squared` / `norm_squared` | `norm` omits `l2` unlike `norm_l1` / `norm_inf` |
| `dotc` | `:2050` | `dot_conj` / `conjugate_dot` | BLAS-style single-letter `c` suffix is opaque to non-BLAS users |
| `matvec_fixed`, `matvec_transposed_fixed` | `:2537`, `:2579` | `matvec_static`, `matvec_transposed_static` | `_fixed` doesn't convey compile-time dimensions |
| `solve_nxn_batched`, `solve_4x4_batched`, `lu_factor_nxn_batched`, `lu_solve_nxn_batched` | `:2881`, `:3078`, `:3091`, `:3291` | `solve_batched_soa`, `solve_4x4_batched_soa`, `lu_factor_batched_soa`, `lu_solve_batched_soa` | `nxn` is redundant with `<N>` and omits the required SoA pointer-table layout |
| `contract_axis_rect` | `:3633`, `:3720` | `contract_axis_rectangular` | Abbreviated `_rect` suffix |
| `min_val`, `max_val` | `:4264`, `:4319` | `reduce_min` / `min_element_value`, `reduce_max` / `max_element_value` | Easy to confuse with element-wise `min`/`max` (`:4488`, `:4503`) |

### 3.2 Public Template Parameters (`include/keisan/keisan.hpp`)

- **`Op` on reduction functions** (`sum_repro` `:1742`, `sum_deterministic` `:1764`, `sum` `:1831`, `norm_sq` `:1946`, `norm` `:2004`, `sum_par` `:4245`, `min_val` `:4263`, `max_val` `:4318`, `norm_inf` `:4373`, `norm_l1` `:4425`) → `OperandT` / `VecOrExpr` (`Op` internally means Operator/Functor at `:616`, `:678`, `:723`).
- **`A, B, C` in `fma`** (`:1613-1702`) → `MulLhs, MulRhs, Addend`.
- **`V, Lo, Hi` in `clamp`** (`:4471`) → `ValExpr, MinT, MaxT`.
- **`AxisParam`, `N`, `DExt`, `InExt`, `OutExt` in `contract_axis*`** (`:3632`, `:3719`, `:3754`, `:3768`, `:3795`, `:3912`, `:3956`, `:3971`) → `AxisDir`, `AxisDim`, `MatrixExtent`, `InExtent`, `OutExtent`.
- **`AExt, LuExt, PivExt, BExt, XExt, PivT` in `lu_*_nxn_batched`** (`:3090`, `:3262-3263`, `:3290`, `:3404-3405`) → `MatrixExtent`, `LuExtent`, `PivotExtent`, `RhsExtent`, `SolutionExtent`, `PivotIndexT`.
- **`U, A2` in `aligned_allocator`** (`:328`, `:335`, `:355`, `:360`) → `OtherT`, `OtherAlignment`.

### 3.3 Public Function & Method Parameters (`include/keisan/keisan.hpp`)

- `eval_into_extent` / `eval_into` (`dst, n, src` `:931`, `:1025`) → `dst, count, src`.
- `aligned_allocator::allocate(n)` / `deallocate(p, n)` (`:338`, `:351`) → `count`, `ptr, count`.
- `StridedSpan::operator[](i)` (`:2647`) → `index`.
- `op_in` / `op` / `lhs_in` / `rhs_in` in reductions (`:1778`, `:1805`, `:1886`, `:2005`, `:2050`, `:4229`) → `vec` / `expr`, `lhs, rhs`.
- `a, b, c` in `fma` (`:1614-1692`) → `factor_a, factor_b, addend`.
- `v, lo, hi` in `clamp` (`:4475`) → `value, min_bound, max_bound`.
- `A, x, y, rows, cols` in `matvec*` (`:2458`, `:2497`, `:2537`, `:2579`) → `matrix, input_vec, output_vec, matrix_rows, matrix_cols`.
- `A_soa, b_soa, x_soa, lu_soa, piv_soa, num_elements` in batched solvers (`:2881-2886`, `:3078-3083`, `:3091-3096`, `:3268-3273`, `:3291-3297`, `:3412-3418`) → `matrix_soa_ptrs`, `rhs_soa_ptrs`, `solution_soa_ptrs`, `lu_factors_soa_ptrs`, `pivot_indices_soa_ptrs`, `batch_size`.
- `aos, soa` in `transpose_aos_to_soa` / `transpose_soa_to_aos` (`:3434-3439`, `:3448-3453`) → `src_aos, dst_soa` and `src_soa, dst_aos`.
- `D, in, out, out_dim, nx, ny, nz, batch_count` in `contract_axis*` (`:3633-3641`, `:3720-3728`, `:3755-3762`, `:3769-3776`, `:3796-3805`, `:3913-3922`, `:3957-3965`, `:3972-3980`) → `op_matrix, in_tensor, out_tensor, out_axis_dim, dim_x, dim_y, dim_z, batch_size`.

### 3.4 User-Facing Examples (`examples/*`)

- `examples/01_fused_expressions.cpp:7`: `a, b, c, out` → `scale_vec, weight_vec, offset_vec, result`.
- `examples/02_zero_malloc_rk.cpp:8-9,16-17`: `n, u, rhs, k1, tmp` → `num_dofs, state, rhs_eval, rk_stage1, stage_state`.
- `examples/03_sum_factorization.cpp:6-8`: `N, D, in, tmp, out, i` → `num_nodes_1d, diff_matrix, input_field, scratch_field, output_field, row`.
- `examples/04_batched_imex.cpp:7-8,10-13,15-16,21-22`: `N, E, A, b, x, Ap, bp, xp, i, e, r` → `system_size, num_elements, matrices_soa, rhs_soa, solutions_soa, matrix_ptrs, rhs_ptrs, solution_ptrs, entry_idx, elem_idx, row`.
- `examples/05_repro_openmp.cpp:6`: `x, y` → `vec_a, vec_b` (or `lhs, rhs`).
