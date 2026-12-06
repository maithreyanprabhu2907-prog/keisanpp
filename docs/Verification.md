> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · **Verification**

# Verification Suite

The `tools/` directory contains a standalone verification suite (`keisan_eigen_compare`) that cross-checks `keisan++` against **Eigen 3.4.0** across `kcore`, `kmem`, `kreduce`, `ktensor`, `views`, and `sparse`.

---

## Architecture & Independence

- **Isolated from the main build:** `tools/` is listed in [`.gitignore`](../.gitignore) and is completely independent of the root `CMakeLists.txt` and `tests/`. It defines its own [`tools/CMakeLists.txt`](../tools/CMakeLists.txt) (`project(keisan_eigen_tools VERSION 1.0.0 ...)`), requiring CMake ≥ 3.21 and C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`).
- **Direct header consumption:** Creates an `INTERFACE` target `keisan_headers` pointing directly at `../include` (`${CMAKE_CURRENT_SOURCE_DIR}/../include`).
- **Eigen 3.4.0 discovery:** Searches for a system installation via `find_package(Eigen3 3.4 QUIET NO_MODULE)` (falling back to `find_package(Eigen3 QUIET)`). If not found, it fetches **Eigen 3.4.0** automatically via `FetchContent` from `https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz` (with `EIGEN_BUILD_DOC`, `EIGEN_BUILD_TESTING`, `EIGEN_BUILD_PKGCONFIG`, and `BUILD_TESTING` forced `OFF`, and `CMAKE_POLICY_VERSION_MINIMUM` set to `3.5` if undefined for CMake 4.x compatibility).
- **Optional OpenMP:** Links `OpenMP::OpenMP_CXX` when `find_package(OpenMP QUIET)` succeeds, exercising `keisan++` parallel paths.
- **Zero-dependency test runner:** [`tools/common.hpp`](../tools/common.hpp) provides a self-contained registration and assertion framework (`KEISAN_TEST`, `KEISAN_FAIL`, `KEISAN_REQUIRE`, `KEISAN_REQUIRE_MSG`, `TestRegistry`, `TestRegistrar`, `TestFailure`, `run_all_tests`), invoked by [`tools/main.cpp`](../tools/main.cpp).
- **Test sources (`KEISAN_COMPARE_SOURCES`):**
  - [`tools/test_core_reduce.cpp`](../tools/test_core_reduce.cpp) — 9 tests
  - [`tools/test_tensor_views.cpp`](../tools/test_tensor_views.cpp) — 10 tests
  - [`tools/test_sparse.cpp`](../tools/test_sparse.cpp) — 12 tests

---

## Building and Running

Configure and build from the repository root:

```bash
cmake -S tools -B tools/build -DCMAKE_BUILD_TYPE=Release
cmake --build tools/build -j
```

Run all 31 tests directly or via CTest (`add_test(NAME keisan_eigen_compare COMMAND keisan_eigen_compare)`):

```bash
./tools/build/keisan_eigen_compare
ctest --test-dir tools/build --output-on-failure
```

List registered test names (`--list` or `-l`):

```bash
./tools/build/keisan_eigen_compare --list
```

Filter tests by one or more case-sensitive substrings (OR-matched via `std::string_view::find`):

```bash
./tools/build/keisan_eigen_compare sparse_cg
./tools/build/keisan_eigen_compare matvec tensor
```

---

## Verification Infrastructure (`tools/common.hpp`)

All helpers live in `namespace keisan_tools` inside [`tools/common.hpp`](../tools/common.hpp).

### Deterministic RNG (`keisan_tools::Rng`)

`Rng` wraps `std::mt19937_64` with `default_seed = 0x4B454953414E5050ULL` and `reseed(std::uint64_t)`.

| Method | Purpose |
|---|---|
| `uniform<T>(lo, hi)` | Uniform floating-point (`[0, 1]` default) or integral value |
| `normal<T>(mean, stddev)` | Normal distribution for floating-point `T` |
| `index(bound)` | Uniform `std::size_t` in `[0, bound - 1]` (or `0` if `bound == 0`) |
| `bernoulli(p)` | Bernoulli trial with probability `p` (default `0.5`) |
| `fill_uniform` / `fill_normal` | Fill a `std::span<T>` in-place |
| `make_vector<T>(n, lo, hi)` | Generate `std::vector<T>` |
| `make_aligned_vector<T>(n, lo, hi)` | Generate `keisan::aligned_vector<T>` |
| `make_row_major_matrix<T>(rows, cols, lo, hi)` | Generate `RowMajorMatrix<T>` |
| `make_spd_matrix<T>(n, diag_boost)` | Generate symmetric positive-definite $A^T A + (\text{diag\_boost} + 0.1 n)I$ |

### Eigen ↔ `keisanpp` Conversions

`RowMajorMatrix<T>` aliases `Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>`.

| Helper | Direction |
|---|---|
| `to_eigen_vec` | `std::span<T>`, `std::vector<T>`, or `keisan::aligned_vector<T>` → `Eigen::Matrix<T, Dynamic, 1>` |
| `to_std_vec` / `to_aligned_vec` | `Eigen::MatrixBase<Derived>` → `std::vector` / `keisan::aligned_vector` |
| `to_eigen_mat` | `keisan::MatrixView<T, Rows, Cols>` or `std::span<T>` (with optional `row_stride`) → `RowMajorMatrix` |
| `copy_to_keisan` | `Eigen::MatrixBase<Derived>` → `keisan::MatrixView<T, Rows, Cols>` (checks dimensions) |
| `to_eigen_sparse` | `keisan::CsrMatrixView<T, IndexT>` or `keisan::CsrMatrix<T, IndexT>` → compressed row-major `Eigen::SparseMatrix<T, Eigen::RowMajor, int>` |
| `to_keisan_csr<IndexT>` | `Eigen::SparseMatrix<T, Eigen::RowMajor, StorageIndex>` → `keisan::CsrMatrix<T, IndexT>` |

### `Tolerance` Thresholds

`Tolerance{abs, rel}` controls elementwise floating-point comparison in `detail::check_element`:

- **Non-finite guard:** Any `NaN` or `Inf` in `actual` or `expected` fails immediately with `abs_err = rel_err = inf`.
- **Exact mode (`Tolerance::exact()` = `{0.0, 0.0}`):** Requires `actual == expected` (also used for all integral/non-floating types).
- **Approximate mode:** Computes `abs_err = |a - b|`, `scale = max(|a|, |b|)`, `rel_err = (scale > 0.0) ? (abs_err / scale) : abs_err`, and passes iff `abs_err <= tol.abs + tol.rel * scale`.
- **`Tolerance::for_type<T>()`:** Returns `{1e-5, 1e-5}` for `float`, `{1e-12, 1e-12}` for `double`, and `{0.0, 0.0}` otherwise.

### Comparison & Diagnostics

- **`ErrorStats`:** Tracks `max_abs`, `max_rel`, `max_abs_idx`, `max_rel_idx`, `count`, and `mismatches`.
- **`compare_scalars` / `compare_exact_scalars`:** Compares two scalars; on failure throws `TestFailure` with `actual`, `expected`, `abs_err`, `rel_err`, and tolerance bounds.
- **`compare_vectors` / `compare_exact_vectors`:** Accepts `std::span<const T>`, `std::vector<T>`, `keisan::aligned_vector<T>`, and `Eigen::MatrixBase<Derived>` as `expected`. Reports size mismatches or `<mismatches>/<count>` failures, first failing index (`actual` vs `expected`), `max_abs` (with index), and `max_rel` (with index).
- **`compare_matrices`:** Compares `keisan::MatrixView<const T, Rows, Cols>` (or non-const `MatrixView`) against `Eigen::MatrixBase<Derived>`, reporting dimension mismatches or first `(r, c)` failure along with `max_abs` and `max_rel`.

---

## Verified APIs & Test Matrix (31 Tests)

### 1. `test_core_reduce.cpp` (9 Tests)

| Test Name | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `core_reduce_arithmetic_and_expr_float_double` | `keisan::ops` (`+`, `-`, `*`, `/`, unary `+`/`-`, `<<=`, `.eval()`, rvalue `std::vector` recycling), `keisan::assign` (incl. `WorkspaceArena`), `keisan::assign_stream` (`vector` & `span`), `keisan::assign_parallel`, `keisan::abs` | `Eigen::Array<T, Dynamic, 1>` elementwise arithmetic & `.abs()` | `float`, `double`; `n ∈ {0, 1, 3, 7, 16, 33, 127, 1025}`; `Tolerance::for_type<T>()`; divisors kept away from `0` |
| `core_reduce_compound_and_views_float_double` | `std::vector` & `std::span` compound ops (`+=`, `-=`, `*=`, `/=`, `<<=`), `keisan::StridedSpan<T>` (stride `3`), `std::array<double, 7>` compound ops | `Eigen::Array<T, Dynamic, 1>` & `Eigen::Array<double, 7, 1>` compound ops | `float`, `double`; `n ∈ {0, 1, 5, 8, 17, 65, 300}`; non-SIMD-multiple static `std::array<double, 7>`; `Tolerance::for_type<T>()` |
| `core_reduce_overlap_aliasing` | Self-overlapping `v <<= v * 2 + 1`, forward-overlapping `dst[1..] <<= src[0..] * 1.5 - 0.25`, backward-overlapping `dst[0..] += src[1..]` via `std::span` | `Eigen::Array<T, Dynamic, 1>` (`.head()`, `.tail()`) | `float`, `double`; `n ∈ {2, 7, 33, 1024, 1500}`; `Tolerance::for_type<T>()` |
| `core_reduce_math_and_limiters` | `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `tanh`, `expm1`, `log1p`, `pow` (vec-vec, vec-scalar, scalar-vec), `atan2`, `copysign`, `fma` (3 overloads), `min`, `max`, `clamp` (scalar & vector bounds) | `Eigen::Array` (`.abs()`, `.sqrt()`, `.exp()`, `.log()`, `.sin()`, `.cos()`, `.tan()`, `.tanh()`, `Eigen::pow`, `.min()`, `.max()`), plus `.unaryExpr`/`.binaryExpr` with `std::expm1`, `std::log1p`, `std::atan2`, `std::copysign` | `float`, `double`; `n ∈ {0, 1, 7, 16, 33, 257}`; `Tolerance::for_type<T>()` (`1e-5` float, `1e-12` double); positive inputs for `sqrt`/`log`/`pow` |
| `core_reduce_reductions_small_and_medium` | `sum` (`FAST`, `REPRODUCIBLE`, `COMPENSATED`), `sum_reproducible`, `sum_deterministic`, `sum_compensated`, `sum_parallel`, `sum(expr)`, `dot` (all 3 policies), `dot_reproducible`, `dot_deterministic`, `dot_compensated`, `dot_parallel`, `u \| v`, `norm_l2_squared`, `norm_l2`, `norm`, `norm_l2_parallel`, `norm_l1`, `norm_l1_parallel`, `norm_inf`, `norm_inf_parallel`, `reduce_min`, `reduce_max` | `Eigen::Matrix<T, Dynamic, 1>` (`.sum()`, `.dot()`, `.squaredNorm()`, `.norm()`, `.lpNorm<1>()`, `.lpNorm<Eigen::Infinity>()`, `.minCoeff()`, `.maxCoeff()`) | `float`, `double`; `n ∈ {0, 1, 3, 7, 15, 16, 33, 1025}`; scaled tol `1e-5 * max(1, sqrt(n))` (`float`) / `1e-12 * max(1, sqrt(n))` (`double`); `norm_inf`, `reduce_min`, `reduce_max` use `Tolerance::for_type<T>()` (`reduce_min`/`reduce_max` for `n > 0`) |
| `core_reduce_reductions_large_parallel_threshold` | Same reduction suite + `run_arithmetic_and_expr_tests` | Same as above | `n = 131073` (> `131072` OpenMP threshold and non-SIMD-multiple); reductions on `float` & `double`, arithmetic/expr on `double` |
| `core_reduce_complex_float_double` | Complex `+`, `*`, `conj`, `abs`, `sum`, `sum_compensated`, `dot` (unconjugated), `dot_conj`, `dot_conj_compensated`, `u \| v`, `norm_l2`, `norm_l2_squared`, `norm_l1`, `norm_inf` | `Eigen::Matrix<std::complex<T>, Dynamic, 1>` (`.conjugate()`, `.cwiseAbs()`, `.sum()`, `.dot()` conjugated, `(eu.transpose() * ev)(0, 0)` unconjugated, `.norm()`, `.squaredNorm()`, `.cwiseAbs().sum()`, `.cwiseAbs().maxCoeff()`) | `std::complex<float>`, `std::complex<double>`; `n ∈ {0, 1, 7, 16, 33, 257}`; `vec_tol = Tolerance::for_type<T>()`, scaled `red_tol` for reductions |
| `core_reduce_compensated_and_mixed_acc` | `keisan::sum_compensated`, `keisan::sum<double>(float_vec)`, `keisan::dot<double>(float_vec, float_vec)` | `Eigen::VectorXd` (`.sum()`, `.squaredNorm()`) | `n = 400` ill-conditioned cancellation `[1e8f, 1.0f, -1e8f, 2.0f, ...]`; tols `{1e-4, 1e-4}` (`sum_compensated`), `{1e-12, 1e-12}` (`sum<double>`), `{1e-6, 1e-12}` (`dot<double>`) |
| `core_reduce_norm_l2_extreme_scales` | `keisan::norm_l2` | `Eigen::VectorXd::stableNorm()` / `Eigen::VectorXf::stableNorm()` | Overflow (`1e200` `double`, `1e25f` `float`) & underflow (`1e-200` `double`); tols `for_type<double>()`, `{1e-212, 1e-12}`, `{1e20, 1e-5}` |

### 2. `test_tensor_views.cpp` (10 Tests)

| Test Name | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `matvec_dynamic_float_and_double` | `keisan::matvec` & `keisan::matvec_transposed` (raw pointers, `std::span`, `keisan::MatrixView`, aliased in-place `y == x`) | `A_eigen * x_eigen` and `A_eigen.transpose() * xt_eigen` | `float`, `double`; shapes `{1,1}`, `{3,5}`, `{7,11}`, `{16,16}`, `{19,9}`, `{65,67}`; `Tolerance::for_type<T>()` |
| `matvec_static_small_and_simd_sizes` | `keisan::matvec_static<R, C>`, `keisan::matvec_transposed_static<R, C>`, `keisan::matvec` & `matvec_transposed` with static `MatrixView<const T, R, C>` | `A_eigen * x_eigen` and `A_eigen.transpose() * xt_eigen` | `float`, `double`; `(R, C) ∈ {(3,3), (4,7), (5,8), (11,13), (12,15)}` covering `≤ 8` unrolled & `> 8` SIMD paths; `Tolerance::for_type<T>()` |
| `matvec_strided_subview_and_arena` | `MatrixView::subview`, `MatrixView::is_contiguous()`, `keisan::matvec` & `keisan::matvec_transposed` with `WorkspaceArena` | `A_full.block(r0, c0, sr, sc)` multiply & transposed multiply | `double`; `5×7` non-contiguous subview inside `10×13` matrix; `Tolerance::for_type<double>()` |
| `broadcast_gather_scatter_float_and_double` | `keisan::broadcast_multiply`, `keisan::gather` (span & aliased in-place), `keisan::scatter_add` | `to_eigen_vec(vec) * factor`; manual Eigen vector indexing/accumulation | `float`, `double`; `n ∈ {19, 65}`, `m = n + 7`; `Tolerance::exact()` for `gather`, `Tolerance::for_type<T>()` for `broadcast_multiply` & `scatter_add` |
| `aos_soa_transpose_float_and_double` | `keisan::transpose_aos_to_soa`, `keisan::transpose_soa_to_aos` | `aos_mat.transpose()` and roundtrip to `aos_mat` (`RowMajorMatrix<T>`) | `float` (`17×5`), `double` (`17×5`, `64×9`); `Tolerance::exact()` |
| `batched_soa_solvers_all_regime_sizes` | `keisan::SoaBatchView`, `keisan::try_solve_batched_soa`, `keisan::SoaLuWorkspace::required_bytes`, `keisan::try_lu_factor_batched_soa`, `keisan::lu_solve_batched_soa` | `eigen_mats[b].partialPivLu().solve(eigen_rhs[b])` on strictly diagonally dominant matrices | `float`, `double`; `N ∈ {1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32}`; batch sizes `5..19` and `270` (> 256 OpenMP threshold); tols `{5e-4, 5e-4}` (`float`), `{1e-11, 1e-11}` (`double`) |
| `batched_soa_singularity_detection` | `keisan::try_solve_batched_soa` (`res.ok`, `res.failed_batch_index`), `keisan::solve_batched_soa` | `eigen_mats[b].partialPivLu().solve(eigen_rhs[b])` for non-singular elements | `double`; `N = 4`, `B = 11`; singular batch element `b = 5` (zeroed col 2) stays `-999.0` (`Tolerance::exact()`); non-singular elements match Eigen (`{1e-11, 1e-11}`); `solve_batched_soa` throws `std::runtime_error` |
| `tensor_contractions_all_axes_float_and_double` | `keisan::contract_axis_rectangular<Axis>`, `keisan::contract_axis<Axis>` (`TensorView3D` + `MatrixView`, square, and square aliased in-place) across `Axis::X`, `Axis::Y`, `Axis::Z` | `eigen_contract_reference` (`ColMajor` / `RowMajor` `Eigen::Map` matrix products) | `float`, `double`; rectangular & square shapes across X, Y, Z; `Tolerance::for_type<T>()` |
| `tensor_contractions_batched_and_strided_subview` | `keisan::contract_axis_batched<Axis::Y, out_ny, ny>`, `keisan::contract_axis_batched<Axis::Y>` (view/span overload), `TensorView3D::subview` (`!is_contiguous()`) with `contract_axis<Axis::Y>` | `eigen_contract_reference<double>(Axis::Y, ...)` per batch element and on packed subview | `double`; `batch = 5`, `5×6×4` → `5×7×4` inside `8×9×6` tensor; `Tolerance::for_type<double>()` (`Tolerance::exact()` comparing batched overloads) |
| `views_indexing_slicing_and_mdspan` | `MatrixView` (`operator()`, `row()`, `col()`, `to_mdspan()`, `mdspan` ctor), `TensorView3D` (`operator()`, `slice_z()`, `pencil_x()`, `pencil_y()`, `pencil_z()`, `to_mdspan()`, `mdspan` ctor) | `RowMajorMatrix<double>` elementwise & `TensorView3D` roundtrip | `double`; `4×5` matrix, `3×4×5` tensor; `Tolerance::exact()`; `mdspan` guarded by `#if defined(KEISAN_HAS_STD_MDSPAN)` |

### 3. `test_sparse.cpp` (12 Tests)

Every sparse category is instantiated for both `double` (with `std::size_t` or both `std::size_t` and `std::uint32_t`) and `float` (with `std::uint32_t` or both).

| Test Names | Verified `keisan::` APIs | Eigen Reference | Types, Systems & Edge Cases |
|---|---|---|---|
| `sparse_csr_construction_and_views_double`, `sparse_csr_construction_and_views_float` | `keisan::CsrMatrix::from_dense` (exact & `drop_tol`), `keisan::CsrMatrixView` (mutable, `const_view()`, span getters & ctor), `keisan::spmv`, empty matrix | `dense.sparseView()` & `dense.sparseView(1, drop_tol)` + `Eigen::SparseMatrix * x` | `double` & `float`, `IndexT ∈ {std::size_t, std::uint32_t}`; `17×23` with zeros & `1e-4` entries (`drop_tol = 1e-3`), plus empty `CsrMatrix`; `Tolerance::for_type<T>()` |
| `sparse_spmv_vs_eigen_double`, `sparse_spmv_vs_eigen_float` | `keisan::spmv` | `Eigen::SparseMatrix<T, RowMajor, int> * x_eigen` | `double` & `float`, `IndexT ∈ {std::size_t, std::uint32_t}`; shapes `{1,1}`, `{7,13}`, `{37,19}`, `{64,64}`, `{1200,1100}` (OpenMP path: `rows >= 1024 \|\| nnz >= 4096`); `Tolerance::for_type<T>()` (`{1e-4, 1e-4}` for large `float`) |
| `sparse_preconditioners_double`, `sparse_preconditioners_float` | `keisan::JacobiPreconditioner` (`apply`, `operator()`), `keisan::BlockJacobiPreconditioner` (`bs ∈ {1, 3, 4}`), `keisan::Ilu0Preconditioner` (`apply`, `operator()`, `update`) | Jacobi: `x[i] / A(i,i)` (with `0`-diag fallback to `1.0`); BlockJacobi: per-block `partialPivLu().solve()`; ILU(0): `Eigen::SparseLU` (exact on tridiagonal) | `double` (`std::size_t`) & `float` (`std::uint32_t`); `5×9` nonsym conv-diff with zeroed `(7,7)`, `8`-block diag-dominant, `32×32` tridiagonal; `Tolerance::for_type<T>()` |
| `sparse_cg_vs_eigen_double`, `sparse_cg_vs_eigen_float` | `keisan::cg_scratch_size`, `keisan::cg_solve` (unpreconditioned scratch span, Jacobi + `WorkspaceArena` + observer, BlockJacobi + `WorkspaceArena`), `KrylovStatus::converged` | `Eigen::ConjugateGradient` (`IdentityPreconditioner`) & `Eigen::SimplicialLDLT` | `double` (`std::size_t`) & `float` (`std::uint32_t`); `16×16` 2D SPD Laplacian (`n = 256`); `rtol = 1e-10` (`double`) / `1e-5f` (`float`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS returns `iterations == 0` & exact zero vector |
| `sparse_gmres_vs_eigen_double`, `sparse_gmres_vs_eigen_float` | `keisan::gmres_scratch_size`, `keisan::gmres_solve` (unpreconditioned `GMRES(15)` forcing restarts, right-preconditioned `GMRES(20)` with `Ilu0Preconditioner` + `WorkspaceArena` + observer, Jacobi) | `Eigen::SparseLU` (`solve_with_eigen_lu`) + direct `A_eigen * x - b_eigen` residual check | `double` (`std::size_t`) & `float` (`std::uint32_t`); `10×10` 2D nonsymmetric conv-diff (`n = 100`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS edge case (`Tolerance::exact()`) |
| `sparse_bicgstab_vs_eigen_double`, `sparse_bicgstab_vs_eigen_float` | `keisan::bicgstab_scratch_size`, `keisan::bicgstab_solve` (unpreconditioned scratch span, right-preconditioned `Ilu0Preconditioner` + `WorkspaceArena` + observer, Jacobi) | `Eigen::BiCGSTAB` (`IdentityPreconditioner`) & `Eigen::SparseLU` | `double` (`std::size_t`) & `float` (`std::uint32_t`); `12×12` 2D nonsymmetric conv-diff (`n = 144`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS edge case (`Tolerance::exact()`) |
