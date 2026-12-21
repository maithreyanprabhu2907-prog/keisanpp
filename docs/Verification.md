> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · **Verification**

# Verification Suite

The `tests/differential/eigen/` directory contains the GoogleTest verification suite (`keisan_eigen_*_test`) that cross-checks `keisan++` against **Eigen 5.0.0** across `kcore`, `kmem`, `kreduce`, `ktensor`, `views`, and `sparse`. The retired standalone `tools/` runner was removed in Phase 4 after parity verification in `verification/manifest/migration-status.yaml`.

---

## Deterministic Test Gates

GoogleTest is dev-only (`KEISAN_BUILD_TESTS=ON`). Targets added with
`keisan_add_gtest` are labelled by gate tier (`fast`, `full`, `nightly`,
`death`), write JSON reports to `${CMAKE_BINARY_DIR}/gtest-json/<target>.json`,
and map tests to manifest contracts with `KEISAN_CONTRACT("id")`.

Manifest validation and contract linkage:

```bash
python3 verification/scripts/validate_contracts.py
python3 verification/scripts/check_api_inventory.py
python3 verification/scripts/check_contract_linkage.py --gate full build/gtest-json/*.json
```

- **Fast PR gate:** manifest checks, Clang Release AVX2 `ctest -L fast`, contract
  linkage (`--gate fast`), bounded Clang Debug ASan/UBSan/LSan fast subset, and
  the installed-package consumer.
- **Full deterministic gate:** `ctest -L full`, linkage (`--gate full`), plus
  the GCC/Clang Debug/Release matrix, macro matrix, sanitizers, differential
  oracles, coverage ratchet, and legacy suites retained in `ci.yml`.
- **Nightly:** `.github/workflows/nightly.yml` runs full/nightly linkage, AVX-512F
  under QEMU, native Linux ARM64/NEON, and the nightly libFuzzer workflow.
- **Release gate:** tag-triggered `.github/workflows/release.yml` runs
  `validate_contracts.py --release` (active `known_gap` blocks release), strict
  linkage (`--gate release`, no legacy fallback), and formal assurance.

Contract linkage requires every referenced ID to exist in `contracts.yaml`,
every test to carry an ID unless listed in `infrastructure_tests`, and every
contract at or below the selected gate tier to have an executed (passing)
GoogleTest. Until Phase 4 migration completes, contracts with a `pending`
legacy case remain legacy-covered for `fast`/`full`/`nightly`; the `release`
gate always requires migrated GoogleTest coverage.

---

## Architecture & Independence

- **Isolated from the main build:** `tools/` is tracked in the repository (with `tools/build/` ignored in [`.gitignore`](../.gitignore)) and is completely independent of the root `CMakeLists.txt` and `tests/`. It defines its own [`tools/CMakeLists.txt`](../tools/CMakeLists.txt) (`project(keisan_eigen_tools VERSION 1.0.0 ...)`), requiring CMake ≥ 3.21 and C++20 (`CMAKE_CXX_STANDARD 20`, `CMAKE_CXX_EXTENSIONS OFF`).
- **Direct header consumption:** Creates an `INTERFACE` target `keisan_headers` pointing directly at `../include` (`${CMAKE_CURRENT_SOURCE_DIR}/../include`).
- **Eigen 5.0.0 discovery:** Searches for a system installation via `find_package(Eigen3 5.0 QUIET NO_MODULE)`. If not found, it fetches **Eigen 5.0.0** automatically via `FetchContent` from `https://gitlab.com/libeigen/eigen/-/archive/5.0.0/eigen-5.0.0.tar.gz` (with `EIGEN_BUILD_DOC`, `EIGEN_BUILD_TESTING`, `EIGEN_BUILD_PKGCONFIG`, and `BUILD_TESTING` forced `OFF`).
- **Optional OpenMP:** Links `OpenMP::OpenMP_CXX` when `find_package(OpenMP QUIET)` succeeds, exercising `keisan++` parallel paths.
- **Zero-dependency test runner:** [`tools/common.hpp`](../tools/common.hpp) provides a self-contained registration and assertion framework (`KEISAN_TEST`, `KEISAN_FAIL`, `KEISAN_REQUIRE`, `KEISAN_REQUIRE_MSG`, `TestRegistry`, `TestRegistrar`, `TestFailure`, `run_all_tests`), invoked by [`tools/main.cpp`](../tools/main.cpp).
- **Per-header test sources (`KEISAN_COMPARE_SOURCES`):**
  - [`tools/test_kcore.cpp`](../tools/test_kcore.cpp) — 7 tests
  - [`tools/test_kreduce.cpp`](../tools/test_kreduce.cpp) — 6 tests
  - [`tools/test_ktensor.cpp`](../tools/test_ktensor.cpp) — 9 tests
  - [`tools/test_views.cpp`](../tools/test_views.cpp) — 5 tests
  - [`tools/test_sparse.cpp`](../tools/test_sparse.cpp) — 15 tests

---

## Building and Running

Configure and build from the repository root:

```bash
cmake -S tools -B tools/build -DCMAKE_BUILD_TYPE=Release
cmake --build tools/build -j
```

Run all 42 tests directly or via CTest (`add_test(NAME keisan_eigen_compare COMMAND keisan_eigen_compare)`):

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
./tools/build/keisan_eigen_compare ktensor_ views_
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

## Verified APIs & Test Matrix (42 Tests)

### 1. `test_kcore.cpp` (7 Tests)

| Test Name | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `kcore_arithmetic_and_expr_float_double` | `keisan::ops` (`+`, `-`, `*`, `/`, unary `+`/`-`, `<<=`, `.eval()`, rvalue `std::vector` recycling), `keisan::assign` (`aligned_vector`, `vector`+`WorkspaceArena`, `span`, `span`+`WorkspaceArena`), `keisan::assign_into` (raw ptr, ptr+scratch `span`, ptr+`WorkspaceArena`), `keisan::assign_stream` (`vector` & `span`), `keisan::assign_parallel` (`vector` & `span`), `keisan::abs` | `Eigen::Array<T, Dynamic, 1>` elementwise arithmetic & `.abs()` | `float`, `double`; `n ∈ {0, 1, 3, 7, 16, 33, 127, 1025}`, plus `n = 131073` (> `131072` OpenMP threshold) for `double`; `Tolerance::for_type<T>()`; divisors kept away from `0` |
| `kcore_compound_and_views_float_double` | `std::vector` & `std::span` compound ops (`+=`, `-=`, `*=`, `/=`, `<<=`), `keisan::StridedSpan<T>` (stride `3`: `<<=`, compound ops, `assign` with `WorkspaceArena`, `.subspan()` in expressions), `std::array<double, 7>` compound ops, `keisan::assign(array, expr, arena)`, `keisan::assign_fixed_extent<7>` | `Eigen::Array<T, Dynamic, 1>` (`.segment()`) & `Eigen::Array<double, 7, 1>` | `float`, `double`; `n ∈ {0, 1, 5, 8, 17, 65, 300}`; non-SIMD-multiple static `std::array<double, 7>`; `Tolerance::for_type<T>()` |
| `kcore_mixed_containers_and_mixed_types` | Combined expression over `std::span`, `keisan::aligned_vector`, `std::array`, and `keisan::StridedSpan`; mixed-type rvalue `std::vector<float>` (`OwnedVecLeaf`) +/`-`/`*` `std::vector<double>` | `Eigen::ArrayXd` (with `.cast<double>()` for `float` inputs) | `n = 23`; `float` & `double`; `Tolerance::for_type<double>()` (`mixed`), `Tolerance::for_type<float>()` (mixed-type) |
| `kcore_overlap_aliasing` | Self-overlapping `v <<= v * 2 + 1`, forward-overlapping `dst[1..] <<= src[0..] * 1.5 - 0.25`, `keisan::assign_into` with explicit scratch `span` and `WorkspaceArena` on forward overlap, backward-overlapping `dst[0..] += src[1..]` via `std::span` | `Eigen::Array<T, Dynamic, 1>` (`.head()`, `.tail()`) | `float`, `double`; `n ∈ {2, 7, 33, 1024, 1500}`; `Tolerance::for_type<T>()` |
| `kcore_math_and_limiters` | `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `tanh`, `expm1`, `log1p`, `pow` (vec-vec, vec-scalar, scalar-vec), `atan2`, `copysign`, `fma` (3 overloads), `min`, `max`, `clamp` (scalar & vector bounds) | `Eigen::Array` (`.abs()`, `.sqrt()`, `.exp()`, `.log()`, `.sin()`, `.cos()`, `.tan()`, `.tanh()`, `Eigen::pow`, `.min()`, `.max()`), plus `.unaryExpr`/`.binaryExpr` with `std::expm1`, `std::log1p`, `std::atan2`, `std::copysign` | `float`, `double`; `n ∈ {0, 1, 7, 16, 33, 257}`; `Tolerance::for_type<T>()` (`1e-5` float, `1e-12` double); positive inputs for `sqrt`/`log`/`pow` |
| `kcore_complex_arithmetic_conj_abs` | Complex `+`, `*`, `keisan::conj`, `keisan::abs` | `Eigen::Matrix<std::complex<T>, Dynamic, 1>` (`.conjugate()`, `.cwiseAbs()`) | `std::complex<float>`, `std::complex<double>`; `n ∈ {0, 1, 7, 16, 33, 129}`; `Tolerance::for_type<T>()` |
| `kcore_workspace_arena_and_aligned_alloc` | `keisan::WorkspaceArena` (`capacity()`, `allocated_bytes()`, nested `scope()`, `allocate<T>()` 64-byte alignment), `keisan::aligned_vector<double>` 64-byte alignment | Direct alignment & byte-offset invariant checks | `8192`-byte arena, `double` (`17`), `float` (`33`), `aligned_vector` (`65`) |

### 2. `test_kreduce.cpp` (6 Tests)

| Test Name | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `kreduce_small_and_medium` | `sum` (`FAST`, `REPRODUCIBLE`, `COMPENSATED`), `sum_reproducible`, `sum_deterministic`, `sum_compensated`, `sum_parallel` (all 3 policies), `sum(expr)`, `dot` (all 3 policies), `dot_reproducible`, `dot_deterministic`, `dot_compensated`, `dot_parallel` (all 3 policies), `u \| v`, `dot_conj` (real), `norm_l2_squared` (all 3 policies), `norm_l2` (all 3 policies), `norm`, `norm_l2_parallel` (`FAST`, `REPRODUCIBLE`), `norm_l1` (all 3 policies), `norm_l1_parallel` (`FAST`, `REPRODUCIBLE`), `norm_inf`, `norm_inf_parallel`, `reduce_min`, `reduce_max` (vectors & exprs); bit-identical checks across `REPRODUCIBLE` variants | `Eigen::Matrix<T, Dynamic, 1>` (`.sum()`, `.dot()`, `.squaredNorm()`, `.norm()`, `.lpNorm<1>()`, `.lpNorm<Eigen::Infinity>()`, `.minCoeff()`, `.maxCoeff()`) | `float`, `double`; `n ∈ {0, 1, 3, 7, 15, 16, 33, 1025}`; scaled tol `1e-5 * max(1, sqrt(n))` (`float`) / `1e-12 * max(1, sqrt(n))` (`double`); `norm_inf`, `reduce_min`, `reduce_max` use `Tolerance::for_type<T>()` (`reduce_min`/`reduce_max` for `n > 0`) |
| `kreduce_large_parallel_threshold` | Same full reduction suite as `kreduce_small_and_medium` | Same as above | `n = 131073` (> `131072` OpenMP threshold and non-SIMD-multiple); `float` & `double` |
| `kreduce_complex_float_double` | Complex `sum`, `sum_reproducible`, `sum_compensated`, `dot` & `dot_reproducible` (unconjugated), `dot_conj` (default & `REPRODUCIBLE`), `dot_conj_compensated`, `u \| v`, `norm_l2`, `norm_l2_squared`, `norm_l1`, `norm_inf` | `Eigen::Matrix<std::complex<T>, Dynamic, 1>` (`.sum()`, `.dot()` conjugated, `(eu.transpose() * ev)(0, 0)` unconjugated, `.norm()`, `.squaredNorm()`, `.cwiseAbs().sum()`, `.cwiseAbs().maxCoeff()`) | `std::complex<float>`, `std::complex<double>`; `n ∈ {0, 1, 7, 16, 33, 257}`; `vec_tol = Tolerance::for_type<T>()`, scaled `red_tol` for reductions |
| `kreduce_strided_span_and_containers` | `StridedSpan<double>` (`sum`, `sum_reproducible`, `sum_compensated`, `dot`, `\|`, `norm_l2`, `norm_l2_squared`, `norm_l1`, `norm_inf`, `reduce_min`, `reduce_max`), `aligned_vector` (`sum`, `norm_l2`), `std::array<double, 7>` (`sum`, `norm`, `reduce_min`, `reduce_max`) | `Eigen::VectorXd` (`.sum()`, `.dot()`, `.norm()`, `.squaredNorm()`, `.lpNorm<1>()`, `.lpNorm<Eigen::Infinity>()`, `.minCoeff()`, `.maxCoeff()`) | `double`; `n = 37` with `stride = 3`, `std::array<double, 7>`; `Tolerance::for_type<double>()` |
| `kreduce_compensated_and_mixed_acc` | `sum_compensated`, explicit `AccT = double` on `float` vectors (`sum<double>`, `sum_compensated<double>`, `dot<double>`, `dot_compensated<double>`, `norm_l2<double>`, `norm<double>`, `norm_l2_squared<double>`, `norm_l1<double>`, `norm_l2_parallel<double>`, `norm_l1_parallel<double>`), mixed-type `dot`/`dot_reproducible`/`dot_deterministic`/`dot_compensated`/`dot_parallel` on `(float_vec, double_vec)` | `Eigen::VectorXd` (`.sum()`, `.dot()`, `.norm()`, `.squaredNorm()`, `.lpNorm<1>()`) | `n = 400` ill-conditioned cancellation `[1e8f, 1.0f, -1e8f, 2.0f, ...]`; tol `{1e-4, 1e-4}` (`sum_compensated`), `{1e-12, 1e-12}` (`double`-accumulated & mixed-type) |
| `kreduce_norm_l2_extreme_scales` | `keisan::norm_l2` | `Eigen::VectorXd::stableNorm()` / `Eigen::VectorXf::stableNorm()` | Overflow (`1e200` `double`, `1e25f` `float`) & underflow (`1e-200` `double`); tols `for_type<double>()`, `{1e-212, 1e-12}`, `{1e20, 1e-5}` |

### 3. `test_ktensor.cpp` (9 Tests)

| Test Name | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `ktensor_matvec_dynamic_float_and_double` | `keisan::matvec` & `keisan::matvec_transposed` (raw pointers, raw+scratch `span`, dynamic `span`, aliased in-place `y == x` with scratch), zero-dimension no-op | `A_eigen * x_eigen` and `A_eigen.transpose() * xt_eigen` | `float`, `double`; shapes `{1,1}`, `{3,5}`, `{7,11}`, `{16,16}`, `{19,9}`, `{65,67}`, `{140,70}`; `0×5` & `5×0` no-op; `Tolerance::for_type<T>()` |
| `ktensor_matvec_static_and_mixed_types` | `keisan::matvec_static<R, C>` (ptr, static `span`, aliased), `keisan::matvec_transposed_static<R, C>` (ptr, static `span`), `matvec`/`matvec_transposed` dynamic `span` dispatch, mixed `float` matrix × `double` vector `matvec` | `A_eigen * x_eigen`, `A_eigen.transpose() * xt_eigen`, `A_f.cast<double>() * x_d` | `float`, `double`; `(R, C) ∈ {(3,3), (4,7), (5,8), (11,13), (12,15)}` covering `≤ 8` unrolled & `> 8` SIMD paths; mixed `6×9`; `Tolerance::for_type<T>()` |
| `ktensor_broadcast_gather_scatter_float_and_double` | `keisan::broadcast_multiply`, `keisan::gather` (`span` & aliased in-place), `keisan::scatter_add` (`span` & aliased in-place) | `to_eigen_vec(vec) * factor`; manual Eigen vector indexing/accumulation | `float`, `double`; `n ∈ {19, 65}`, `m = n + 7`; `Tolerance::exact()` for `gather`, `Tolerance::for_type<T>()` for `broadcast_multiply` & `scatter_add` |
| `ktensor_aos_soa_transpose_float_and_double` | `keisan::transpose_aos_to_soa`, `keisan::transpose_soa_to_aos`, mixed-type `transpose_aos_to_soa` (`float` → `double`) | `aos_mat.transpose()`, `aos_f.cast<double>().transpose()`, and roundtrip to `aos_mat` | `float` (`17×5`), `double` (`17×5`, `64×9`), mixed `float→double` (`11×4`); `Tolerance::exact()` |
| `ktensor_batched_soa_solvers_all_regime_sizes` | `keisan::SoaBatchView`, `keisan::try_solve_batched_soa`, `keisan::SoaLuWorkspace::required_bytes`, `keisan::try_lu_factor_batched_soa`, `keisan::lu_solve_batched_soa` | `eigen_mats[b].partialPivLu().solve(eigen_rhs[b])` on strictly diagonally dominant matrices | `float`, `double`; `N ∈ {1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32}`; batch sizes `5..19` and `270` (> 256 OpenMP threshold); tols `{5e-4, 5e-4}` (`float`), `{1e-11, 1e-11}` (`double`) |
| `ktensor_batched_soa_ptr_span_and_strided_overloads` | `keisan::solve_batched_soa` (span-of-pointers), `keisan::lu_factor_batched_soa` & `keisan::lu_solve_batched_soa` (raw pointer-of-pointers with `std::uint16_t` pivots), strided `SoaBatchView` (`stride = 16 > B`) + strided `SoaLuWorkspace<N, double, uint16_t>` | `eigen_mats[b].partialPivLu().solve(eigen_rhs[b])` | `double`; `N = 5`, `B = 11`, `stride = 16`; `Tolerance{1e-11, 1e-11}` |
| `ktensor_batched_soa_singularity_detection` | `keisan::try_solve_batched_soa` & `keisan::try_lu_factor_batched_soa` (`res.ok`, `res.failed_batch_index`), throwing `keisan::solve_batched_soa` & `keisan::lu_factor_batched_soa` | `eigen_mats[b].partialPivLu().solve(eigen_rhs[b])` for non-singular elements | `double`; `N = 4`, `B = 11`; singular batch element `b = 5` (zeroed col 2) stays `-999.0` (`Tolerance::exact()`); non-singular elements match Eigen (`{1e-11, 1e-11}`); throwing overloads raise `std::runtime_error` |
| `ktensor_contract_axis_all_axes_float_and_double` | `keisan::contract_axis_rectangular<Axis>` (ptr & `span`), `keisan::contract_axis<Axis>` (square ptr, `span`, and aliased in-place) across `Axis::X`, `Axis::Y`, `Axis::Z` | `eigen_contract_reference` (`ColMajor` / `RowMajor` `Eigen::Map` matrix products) | `float`, `double`; rectangular & square shapes across X, Y, Z; `Tolerance::for_type<T>()` |
| `ktensor_contract_axis_batched_all_axes` | `keisan::contract_axis_batched<Axis>` (rectangular `span`, square `span`, and square aliased in-place ptr) across `Axis::X`, `Axis::Y`, `Axis::Z` | `eigen_contract_reference<T>(AxisDir, ...)` per batch element | `float`, `double`; batches `5..7` and `70` (OpenMP path: `batch >= 64 && total_out >= 4096`); `Tolerance::for_type<T>()` (`Tolerance::exact()` between rectangular & square) |

### 4. `test_views.cpp` (5 Tests)

| Test Name | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `views_matrix_view_methods_and_conversions` | `MatrixView` static-extent `span` ctor, static→dynamic & const conversion, `rows()`, `cols()`, `size()`, `empty()`, `is_contiguous()`, `span()`, `operator()`, `row()`, `col()`, `subview()`, `row_stride()`, `to_mdspan()`, `mdspan` ctor | `RowMajorMatrix<double>` elementwise | `double`; `4×5` static & `2×3` non-contiguous subview; `std::logic_error` on non-contiguous `span()`; `std::out_of_range` on OOB `subview()`; `Tolerance::exact()`; `mdspan` guarded by `#if defined(KEISAN_HAS_STD_MDSPAN)` |
| `views_tensor_view_3d_methods_and_conversions` | `TensorView3D` static-extent `span` ctor, static→dynamic conversion, `nx()`, `ny()`, `nz()`, `size()`, `empty()`, `is_contiguous()`, `span()`, `slice_z()`, `pencil_x()`, `pencil_y()`, `pencil_z()`, `subview()`, `to_mdspan()`, `mdspan` ctor | `TensorView3D` indexing & roundtrip | `double`; `3×4×5` static & `2×2×3` non-contiguous subview; `std::logic_error` on non-contiguous `span()`; `std::out_of_range` on OOB `subview()`; `Tolerance::exact()`; `mdspan` guarded by `#if defined(KEISAN_HAS_STD_MDSPAN)` |
| `views_matvec_strided_aliased_and_static` | `MatrixView` `matvec` & `matvec_transposed`: strided subview + `WorkspaceArena`, strided subview aliased in-place + scratch `span`, static `MatrixView<const double, R, C>` with static `std::span`s | `A_full.block(r0, c0, sr, sc)` multiply & transposed multiply | `float`, `double`; `5×7` non-contiguous subview inside `10×13`, static `4×6`; `Tolerance::for_type<T>()` |
| `views_contract_axis_strided_all_axes` | `keisan::contract_axis<Axis>` (`MatrixView` + non-contiguous `TensorView3D::subview` + `WorkspaceArena`) across `Axis::X`, `Axis::Y`, `Axis::Z`; aliased in-place `TensorView3D` contraction | `eigen_contract_reference` on packed `TensorView3D` | `float`, `double`; `5×6×4` → `7` subview inside `8×9×7` / `10×10×9`; square aliased `4×4×4` (`double`); `Tolerance::for_type<T>()` |
| `views_contract_axis_batched_all_axes_and_cross_alias` | `keisan::contract_axis_batched<Axis>` (flat-buffer `span` & `span<TensorView3D>` + `WorkspaceArena`) across `Axis::X`, `Axis::Y`, `Axis::Z`; cross-batch aliasing (`out_views[0]` aliases `in_views[1]` and vice versa with scratch `span`) | `eigen_contract_reference<double>` per batch element | `double`; `batch = 4`, `5×6×4` → `7`; cross-aliased `4×4×4` along `Axis::Y`; `Tolerance::for_type<double>()` (`Tolerance::exact()` between flat-buffer & view-span overloads) |

### 5. `test_sparse.cpp` (15 Tests)

Sparse categories are instantiated for both `double` (with `std::size_t` or both `std::size_t` and `std::uint32_t`) and `float` (with `std::uint32_t` or both).

| Test Names | Verified `keisan::` APIs | Eigen Reference | Types, Systems & Edge Cases |
|---|---|---|---|
| `sparse_csr_construction_and_views_double`, `sparse_csr_construction_and_views_float` | `keisan::CsrMatrix::from_dense` (exact & `drop_tol`), `keisan::CsrMatrixView` (mutable, `const_view()`, span getters & ctor), `keisan::spmv`, empty matrix | `dense.sparseView()` & `dense.sparseView(1, drop_tol)` + `Eigen::SparseMatrix * x` | `double` & `float`, `IndexT ∈ {std::size_t, std::uint32_t}`; `17×23` with zeros & `1e-4` entries (`drop_tol = 1e-3`), plus empty `CsrMatrix`; `Tolerance::for_type<T>()` |
| `sparse_spmv_vs_eigen_double`, `sparse_spmv_vs_eigen_float` | `keisan::spmv` | `Eigen::SparseMatrix<T, RowMajor, int> * x_eigen` | `double` & `float`, `IndexT ∈ {std::size_t, std::uint32_t}`; shapes `{1,1}`, `{7,13}`, `{37,19}`, `{64,64}`, `{1200,1100}` (OpenMP path: `rows >= 1024 \|\| nnz >= 4096`); `Tolerance::for_type<T>()` (`{1e-4, 1e-4}` for large `float`) |
| `sparse_preconditioners_double`, `sparse_preconditioners_float` | `keisan::JacobiPreconditioner` (`apply`, `operator()`), `keisan::BlockJacobiPreconditioner` (`bs ∈ {1, 3, 4}`), `keisan::Ilu0Preconditioner` (`apply`, `operator()`, `update`) | Jacobi: `x[i] / A(i,i)` (with `0`-diag fallback to `1.0`); BlockJacobi: per-block `partialPivLu().solve()`; ILU(0): `Eigen::SparseLU` (exact on tridiagonal) | `double` (`std::size_t`) & `float` (`std::uint32_t`); `5×9` nonsym conv-diff with zeroed `(7,7)`, `8`-block diag-dominant, `32×32` tridiagonal; `Tolerance::for_type<T>()` |
| `sparse_cg_vs_eigen_double`, `sparse_cg_vs_eigen_float` | `keisan::cg_scratch_size`, `keisan::cg_solve` (unpreconditioned scratch span, Jacobi + `WorkspaceArena` + observer, BlockJacobi + `WorkspaceArena`), `KrylovStatus::converged` | `Eigen::ConjugateGradient` (`IdentityPreconditioner`) & `Eigen::SimplicialLDLT` | `double` (`std::size_t`) & `float` (`std::uint32_t`); `16×16` 2D SPD Laplacian (`n = 256`); `rtol = 1e-10` (`double`) / `1e-5f` (`float`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS returns `iterations == 0` & exact zero vector |
| `sparse_gmres_vs_eigen_double`, `sparse_gmres_vs_eigen_float` | `keisan::gmres_scratch_size`, `keisan::gmres_solve` (unpreconditioned `GMRES(15)` forcing restarts, right-preconditioned `GMRES(20)` with `Ilu0Preconditioner` + `WorkspaceArena` + observer, Jacobi) | `Eigen::SparseLU` (`solve_with_eigen_lu`) + direct `A_eigen * x - b_eigen` residual check | `double` (`std::size_t`) & `float` (`std::uint32_t`); `10×10` 2D nonsymmetric conv-diff (`n = 100`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS edge case (`Tolerance::exact()`) |
| `sparse_bicgstab_vs_eigen_double`, `sparse_bicgstab_vs_eigen_float` | `keisan::bicgstab_scratch_size`, `keisan::bicgstab_solve` (unpreconditioned scratch span, right-preconditioned `Ilu0Preconditioner` + `WorkspaceArena` + observer, Jacobi) | `Eigen::BiCGSTAB` (`IdentityPreconditioner`) & `Eigen::SparseLU` | `double` (`std::size_t`) & `float` (`std::uint32_t`); `12×12` 2D nonsymmetric conv-diff (`n = 144`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS edge case (`Tolerance::exact()`) |
| `sparse_csr_edge_cases_and_spmv_overloads` | `CsrMatrix::from_dense` (`0×0`, `0×5`, `5×0` empty), raw-ptr `CsrMatrixView` ctor, implicit `CsrMatrix` → `CsrMatrixView` conversion, mutable `values()`, mixed `float`-matrix × `double`-vector `spmv`, `std::complex<double>` `spmv` | `Eigen::SparseMatrix * x` (with `.cast<double>()` for mixed, real/imag split for `complex<double>`) | `double` (`std::size_t`), `float` (`std::uint32_t`), `std::complex<double>`; `11×7` with even rows all-zero (`y` untouched on `5×0`); `Tolerance::for_type<T>()` / `{1e-12, 1e-12}` |
| `sparse_preconditioner_edge_cases` | `JacobiPreconditioner` default ctor, `setup()` (`CsrMatrix` & `CsrMatrixView`), `inv_diagonal()`, `inv_diagonal_span()`; `BlockJacobiPreconditioner` default ctor, `setup()`, `bs = 2`, `bs = n`, singular block fallback, `inv_blocks()`, `inv_blocks_span()`; `Ilu0Preconditioner` `analyze()`, `factorize()`, `update(CsrMatrixView)`, `lu_values()`, `lu_values_span()` on general non-tridiagonal sparse matrices | `1 / A(i,i)`, `Eigen::SparseLU` (for `bs = n`), independent reference ILU(0) on CSR pattern + `Eigen::SparseLU` on GMRES solve | `double` (`std::size_t`), `float` (`std::uint32_t`); `5×5` 2D nonsym conv-diff with fill-in; `4×4` singular block `[0..1]`; `Tolerance::for_type<T>()` / `solver_tol<T>()` |
| `sparse_all_solver_overloads_and_edges` | All 16 overloads each of `cg_solve`, `gmres_solve`, and `bicgstab_solve` (`CsrMatrix`/`CsrMatrixView` × `scratch`/`WorkspaceArena` × unpreconditioned/`JacobiPreconditioner` × no-observer/observer), `cg_preconditioned_scratch_size`, `gmres_preconditioned_scratch_size`, `bicgstab_preconditioned_scratch_size`, `KrylovStatus::max_iterations` | `Eigen::SparseLU` (`solve_with_eigen_lu`) | `double` (`std::size_t`), `float` (`std::uint32_t`); `6×6` SPD & nonsym grids (`n = 36`); `n = 0`, `n = 1` (`1×1`), `restart = 1`, `max_iters = 1` returning `KrylovStatus::max_iterations`; `solver_tol<T>()` |

---

## Formal Assurance Suite (`verification/`)

In addition to the Eigen 5.0.0 differential suite in `tests/differential/eigen/`, `verification/` implements the 5-wave Seam-Aligned Hybrid Assurance suite ([Formal-Proof-Plan.md](Formal-Proof-Plan.md), [ADR 0001](adr/0001-seam-aligned-hybrid-assurance.md), [coverage.yaml](../verification/manifest/coverage.yaml)):

```bash
bash verification/scripts/run_all.sh
bash verification/scripts/test_proof_mutants.sh   # negative/mutation sanity checks
```

- **SeaHorn (LLVM IR, Podman/Docker, pinned `@sha256:c5c595f8...`):** 9 suites (`kmem`, `views`, `views_bv`, `sparse`, `kcore`, `kcore_overlap`, `ktensor_bounds`, `ktensor_lu`, `sparse_spmv`) — all `unsat` + non-vacuous (`sat` under `KEISAN_VACUITY_CHECK`, `Proved`).
- **Lean 4 (`verification/lean/`):** 7 modules (`OverflowAndCsr`, `ReductionTree`, `SolverStates`, `KCoreAst`, `KSimdRefinement`, `KTensorOps`, `SparseKrylov`), 24 model-level theorems, zero `sorry`/`admit`/`axiom` declarations in source (`Proved` for the stated Lean models — see [Lean Model Scope](#lean-model-scope)).
- **Alive2 (`verification/alive2/`):** `ksimd_equiv.cpp` (9/9 `<4 x double>` and `<8 x float>` ops) and `soa_chunk_equiv.cpp` (2/2 SoA singular-lane preservation & `first_true_lane` min-failed-index) (`Equivalence-Checked`).
- **FPTaylor (`verification/fptaylor/`) + 256-bit MPFR (`tests/differential/mpfr/mpfr_oracle_test.cpp`):** Worst-case IEEE-754 round-off bounds for `OpFma`, `NeumaierAcc`, and `fast_reduce_4` (`Round-Off Bounded`).
- **CTest Macro Matrix & Fuzz Replay:** `Tested`.

Machine-readable gate summary: [`verification/reports/assurance-report.json`](../verification/reports/assurance-report.json).

### Lean Model Scope

The Lean 4 theorems in `verification/lean/KeisanProofs/` prove properties of Lean definitions that mirror selected C++ invariants (overflow/CSR predicates, reduction-tree structure, SIMD lane indices, and solver/preconditioner status models). They do **not** prove that the C++20 headers refine those definitions.

In particular, `SolverStates.lean` proves statements about small Lean models (`ilu0AnalyzeState`, `blockJacobiOut`, `krylovContract`) by `rfl` — for example `ilu0_failed_reanalysis_never_stale`, `block_jacobi_singular_is_identity`, and `krylov_converged_implies_finite_and_tol`. These establish consistency of the model, not correctness of `include/keisan/sparse.hpp`.

Implementation evidence for the C++ headers comes from the SeaHorn IR suites, Alive2 IR equivalence checks, FPTaylor/MPFR round-off bounds, Eigen/MPFR differential tests, sanitizers, fuzz replay, and the macro matrix. Do not cite Lean model theorems alone as proof that a C++ implementation satisfies a property.
