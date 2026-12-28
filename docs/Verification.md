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

- **Differential suite location:** `tests/differential/eigen/` holds five GoogleTest sources (`test_kcore.cpp`, `test_kreduce.cpp`, `test_ktensor.cpp`, `test_views.cpp`, `test_sparse.cpp`) sharing `common.hpp`.
- **Build wiring:** `keisan_add_gtest` builds each target against `keisan::keisan`, `GTest::gtest_main`, `keisan_test_support`, and `support_eigen`; targets are labelled `full`.
- **Direct header consumption:** Tests include the public headers via the `keisan::keisan` interface target.
- **Eigen 5.0.0 discovery:** `cmake/Eigen.cmake` locates Eigen 5.0 or fetches Eigen 5.0.0; `-DKEISAN_BUILD_EIGEN_TESTS=ON` enables the `support_eigen` target and the five `keisan_eigen_*_test` targets.
- **Optional OpenMP:** Linked when `find_package(OpenMP)` succeeds, exercising parallel paths above the OpenMP thresholds.
- **MPFR oracles:** `tests/differential/mpfr/` provides `keisan_mpfr_oracle_gtest` (`mpfr_oracle_test.cpp`) plus `keisan_elementary_math_oracle_test` (`elementary_math_oracle_test.cpp`) and `keisan_special_math_oracle_test` (`special_math_oracle_test.cpp`) under `-DKEISAN_BUILD_MPFR_TESTS=ON`, cross-checking 256-bit rounded results, algebraic identities, seam sweeps, and cross-path fallback parity against `double`/`float`.
- **Coefficient verification:** [`scripts/verify_math_coefficients.py`](../scripts/verify_math_coefficients.py) verifies polynomial and rational coefficient arrays in `include/keisan/simd/math/*.hpp` directly against 256-bit `libmpfr.so` via `ctypes`.
- **Architecture & SIMD math unit/E2E suites:** `keisan_arch_overhaul_test` (`gemm`, `contract_nd`, `matrix_free`), `keisan_simd_types_test` (integer lanes, `float16_t`/`bfloat16_t`, complex SIMD, interleaved paths), `keisan_simd_math_elementary_test`, `keisan_simd_math_special_test`, and `keisan_e2e_test`.
- **Test support:** `tests/support/` provides shared RNG, tolerance, Eigen conversion, contract, death-test, and zero-allocation helpers.

---

## Building and Running

Configure and build from the repository root:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DKEISAN_BUILD_TESTS=ON -DKEISAN_BUILD_EIGEN_TESTS=ON
cmake --build build -j
```

Run the differential suite through CTest (`add_test` is registered per target):

```bash
ctest --test-dir build -R '^keisan_eigen_' --output-on-failure
```

Run one target or filter GoogleTest cases directly:

```bash
./build/tests/keisan_eigen_kcore_test
./build/tests/keisan_eigen_sparse_test --gtest_filter='*SpmvVsEigen*'
./build/tests/keisan_eigen_kreduce_test --gtest_list_tests
```

---

## Verification Infrastructure (`tests/support/`)

Helpers live in `namespace keisan_test` under `tests/support/`; differential-only helpers live in `namespace keisan_diff` in [`tests/differential/eigen/common.hpp`](../tests/differential/eigen/common.hpp).

### Deterministic RNG (`keisan_test::Rng`)

`Rng` wraps `std::mt19937_64` with `seed = 0x5EED1234CAFEBEEFULL` and exposes `reseed(std::uint64_t)`.

| Method | Purpose |
|---|---|
| `uniform<T>(lo, hi)` | Uniform floating-point `[0, 1]` or integral value |
| `normal<T>(mean, stddev)` | Normal distribution for floating-point `T` |
| `index(bound)` | Uniform `std::size_t` in `[0, bound - 1]` (or `0` if `bound == 0`) |
| `bernoulli(p)` | Bernoulli trial with probability `p` (default `0.5`) |
| `fill_uniform` / `fill_normal` | Fill a `std::span<T>` in-place |
| `make_vector<T>(n, lo, hi)` | Generate `std::vector<T>` |
| `make_aligned_vector<T>(n, lo, hi)` | Generate `keisan::aligned_vector<T>` |
| `finite` / `denormal` / `edge_value` | Finite, denormal, and NaN/Inf/denormal/zero edge values |
| `fill_denormal` / `fill_mixed_edge` | Fill a span with denormals or mixed edge values |
| `injection_index(n, mode)` | First, last, or random index for fault injection |

`fixed_seed_sequence` derives per-case seeds from a master seed.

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

`Tolerance{abs, rel}` controls elementwise floating-point comparison in `detail::element_matches`:

- **Non-finite guard:** Any `NaN` or `Inf` in `actual` or `expected` fails immediately with `abs_err = rel_err = inf`.
- **Exact mode (`Tolerance::exact()` = `{0.0, 0.0}`):** Requires `actual == expected` (also used for all integral/non-floating types).
- **Approximate mode:** Computes `abs_err = |a - b|`, `scale = max(|a|, |b|)`, `rel_err = (scale > 0.0) ? (abs_err / scale) : abs_err`, and passes iff `abs_err <= tol.abs + tol.rel * scale`.
- **`Tolerance::for_type<T>()`:** Returns `{1e-5, 1e-5}` for `float`, `{1e-12, 1e-12}` for `double`, and `{0.0, 0.0}` otherwise.

### Comparison & Diagnostics

- **`ErrorStats`:** Tracks `max_abs`, `max_rel`, `max_abs_idx`, `max_rel_idx`, `count`, `mismatches`, and `first_mismatch`; `ok()` reports zero mismatches.
- **`compare_scalars`:** Returns `ErrorStats`; records the absolute/relative error even on a passing floating-point comparison.
- **`compare_vectors` / `compare_exact_vectors`:** Accepts `std::span<const T>`, `std::vector<T>`, `keisan::aligned_vector<T>`, and `Eigen::MatrixBase<Derived>` as `expected`. Size mismatches report `mismatches = 1` and infinite errors; otherwise counts failing elements and records the first failing index plus `max_abs`/`max_rel` and their indices.
- **GoogleTest assertions:** Differential tests call `EXPECT_TRUE(stats.ok())` and stream the reported errors on failure.

---

## Verified APIs & Test Matrix (42 Tests)

GoogleTest names are `EigenKcoreTest.<Case>`, `EigenKreduceTest.<Case>`, `EigenKtensorTest.<Case>`, `EigenViewsTest.<Case>`, and `EigenSparseTest.<Case>` (one case per row below, named in snake_case).

### 1. `tests/differential/eigen/test_kcore.cpp` (7 Tests)

| Test Case | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `arithmetic_and_expr_float_double` | `keisan::ops` (`+`, `-`, `*`, `/`, unary `+`/`-`, `<<=`, `.eval()`, rvalue `std::vector` recycling), `keisan::assign` (`aligned_vector`, `vector`+`WorkspaceArena`, `span`, `span`+`WorkspaceArena`), `keisan::assign_into` (raw ptr, ptr+scratch `span`, ptr+`WorkspaceArena`), `keisan::assign_stream` (`vector` & `span`), `keisan::assign_parallel` (`vector` & `span`), `keisan::abs` | `Eigen::Array<T, Dynamic, 1>` elementwise arithmetic & `.abs()` | `float`, `double`; `n ∈ {0, 1, 3, 7, 16, 33, 127, 1025}`, plus `n = 131073` (> `131072` OpenMP threshold) for `double`; `Tolerance::for_type<T>()`; divisors kept away from `0` |
| `compound_and_views_float_double` | `std::vector` & `std::span` compound ops (`+=`, `-=`, `*=`, `/=`, `<<=`), `keisan::StridedSpan<T>` (stride `3`: `<<=`, compound ops, `assign` with `WorkspaceArena`, `.subspan()` in expressions), `std::array<double, 7>` compound ops, `keisan::assign(array, expr, arena)`, `keisan::assign_fixed_extent<7>` | `Eigen::Array<T, Dynamic, 1>` (`.segment()`) & `Eigen::Array<double, 7, 1>` | `float`, `double`; `n ∈ {0, 1, 5, 8, 17, 65, 300}`; non-SIMD-multiple static `std::array<double, 7>`; `Tolerance::for_type<T>()` |
| `mixed_containers_and_mixed_types` | Combined expression over `std::span`, `keisan::aligned_vector`, `std::array`, and `keisan::StridedSpan`; mixed-type rvalue `std::vector<float>` +/`-`/`*` `std::vector<double>` | `Eigen::ArrayXd` (with `.cast<double>()` for `float` inputs) | `n = 23`; `float` & `double`; `Tolerance::for_type<double>()` (`mixed`), `Tolerance::for_type<float>()` (mixed-type) |
| `overlap_aliasing` | Self-overlapping `v <<= v * 2 + 1`, forward-overlapping `dst[1..] <<= src[0..] * 1.5 - 0.25`, `keisan::assign_into` with explicit scratch `span` and `WorkspaceArena` on forward overlap, backward-overlapping `dst[0..] += src[1..]` via `std::span` | `Eigen::Array<T, Dynamic, 1>` (`.head()`, `.tail()`) | `float`, `double`; `n ∈ {2, 7, 33, 1024, 1500}`; `Tolerance::for_type<T>()` |
| `math_and_limiters` | `abs`, `sqrt`, `exp`, `log`, `sin`, `cos`, `tan`, `tanh`, `expm1`, `log1p`, `pow` (vec-vec, vec-scalar, scalar-vec), `atan2`, `copysign`, `fma` (3 overloads), `min`, `max`, `clamp` (scalar & vector bounds) | `Eigen::Array` (`.abs()`, `.sqrt()`, `.exp()`, `.log()`, `.sin()`, `.cos()`, `.tan()`, `.tanh()`, `Eigen::pow`, `.min()`, `.max()`), plus `.unaryExpr`/`.binaryExpr` with `std::expm1`, `std::log1p`, `std::atan2`, `std::copysign` | `float`, `double`; `n ∈ {0, 1, 7, 16, 33, 257}`; `Tolerance::for_type<T>()` (`1e-5` float, `1e-12` double); positive inputs for `sqrt`/`log`/`pow` |
| `complex_arithmetic_conj_abs` | Complex `+`, `*`, `keisan::conj`, `keisan::abs` | `Eigen::Matrix<std::complex<T>, Dynamic, 1>` (`.conjugate()`, `.cwiseAbs()`) | `std::complex<float>`, `std::complex<double>`; `n ∈ {0, 1, 7, 16, 33, 129}`; `Tolerance::for_type<T>()` |
| `workspace_arena_and_aligned_alloc` | `keisan::WorkspaceArena` (`capacity()`, `allocated_bytes()`, nested `scope()`, `allocate<T>()` 64-byte alignment), `keisan::aligned_vector<double>` 64-byte alignment | Direct alignment & byte-offset invariant checks | `8192`-byte arena, `double` (`17`), `float` (`33`), `aligned_vector` (`65`) |

### 2. `tests/differential/eigen/test_kreduce.cpp` (6 Tests)

| Test Case | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `small_and_medium` | `sum` (`FAST`, `REPRODUCIBLE`, `COMPENSATED`), `sum_reproducible`, `sum_deterministic`, `sum_compensated`, `sum_parallel` (all 3 policies), `sum(expr)`, `dot` (all 3 policies), `dot_reproducible`, `dot_deterministic`, `dot_compensated`, `dot_parallel` (all 3 policies), `u \| v`, `dot_conj` (real), `norm_l2_squared` (all 3 policies), `norm_l2` (all 3 policies), `norm`, `norm_l2_parallel` (`FAST`, `REPRODUCIBLE`), `norm_l1` (all 3 policies), `norm_l1_parallel` (`FAST`, `REPRODUCIBLE`), `norm_inf`, `norm_inf_parallel`, `reduce_min`, `reduce_max` (vectors & exprs); bit-identical checks across `REPRODUCIBLE` variants | `Eigen::Matrix<T, Dynamic, 1>` (`.sum()`, `.dot()`, `.squaredNorm()`, `.norm()`, `.lpNorm<1>()`, `.lpNorm<Eigen::Infinity>()`, `.minCoeff()`, `.maxCoeff()`) | `float`, `double`; `n ∈ {0, 1, 3, 7, 15, 16, 33, 1025}`; scaled tol `1e-5 * max(1, sqrt(n))` (`float`) / `1e-12 * max(1, sqrt(n))` (`double`); `norm_inf`, `reduce_min`, `reduce_max` use `Tolerance::for_type<T>()` (`reduce_min`/`reduce_max` for `n > 0`) |
| `large_parallel_threshold` | Same full reduction suite as `small_and_medium` | Same as above | `n = 131073` (> `131072` OpenMP threshold and non-SIMD-multiple); `float` & `double` |
| `complex_float_double` | Complex `sum`, `sum_reproducible`, `sum_compensated`, `dot` & `dot_reproducible` (unconjugated), `dot_conj` (default & `REPRODUCIBLE`), `dot_conj_compensated`, `u \| v`, `norm_l2`, `norm_l2_squared`, `norm_l1`, `norm_inf` | `Eigen::Matrix<std::complex<T>, Dynamic, 1>` (`.sum()`, `.dot()` conjugated, `(eu.transpose() * ev)(0, 0)` unconjugated, `.norm()`, `.squaredNorm()`, `.cwiseAbs().sum()`, `.cwiseAbs().maxCoeff()`) | `std::complex<float>`, `std::complex<double>`; `n ∈ {0, 1, 7, 16, 33, 257}`; `vec_tol = Tolerance::for_type<T>()`, scaled `red_tol` for reductions |
| `strided_span_and_containers` | `StridedSpan<double>` (`sum`, `sum_reproducible`, `sum_compensated`, `dot`, `\|`, `norm_l2`, `norm_l2_squared`, `norm_l1`, `norm_inf`, `reduce_min`, `reduce_max`), `aligned_vector` (`sum`, `norm_l2`), `std::array<double, 7>` (`sum`, `norm`, `reduce_min`, `reduce_max`) | `Eigen::VectorXd` (`.sum()`, `.dot()`, `.norm()`, `.squaredNorm()`, `.lpNorm<1>()`, `.lpNorm<Eigen::Infinity>()`, `.minCoeff()`, `.maxCoeff()`) | `double`; `n = 37` with `stride = 3`, `std::array<double, 7>`; `Tolerance::for_type<double>()` |
| `compensated_and_mixed_acc` | `sum_compensated`, explicit `AccT = double` on `float` vectors (`sum<double>`, `sum_compensated<double>`, `dot<double>`, `dot_compensated<double>`, `norm_l2<double>`, `norm<double>`, `norm_l2_squared<double>`, `norm_l1<double>`, `norm_l2_parallel<double>`, `norm_l1_parallel<double>`), mixed-type `dot`/`dot_reproducible`/`dot_deterministic`/`dot_compensated`/`dot_parallel` on `(float_vec, double_vec)` | `Eigen::VectorXd` (`.sum()`, `.dot()`, `.norm()`, `.squaredNorm()`, `.lpNorm<1>()`) | `n = 400` ill-conditioned cancellation `[1e8f, 1.0f, -1e8f, 2.0f, ...]`; tol `{1e-4, 1e-4}` (`sum_compensated`), `{1e-12, 1e-12}` (`double`-accumulated & mixed-type) |
| `norm_l2_extreme_scales` | `keisan::norm_l2` | `Eigen::VectorXd::stableNorm()` / `Eigen::VectorXf::stableNorm()` | Overflow (`1e200` `double`, `1e25f` `float`) & underflow (`1e-200` `double`); tols `for_type<double>()`, `{1e-212, 1e-12}`, `{1e20, 1e-5}` |

### 3. `tests/differential/eigen/test_ktensor.cpp` (9 Tests)

| Test Case | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `matvec_dynamic_float_and_double` | `keisan::matvec` & `keisan::matvec_transposed` (raw pointers, raw+scratch `span`, dynamic `span`, aliased in-place `y == x` with scratch), zero-dimension no-op | `A_eigen * x_eigen` and `A_eigen.transpose() * x_eigen` | `float`, `double`; shapes `{1,1}`, `{3,5}`, `{7,11}`, `{16,16}`, `{19,9}`, `{65,67}`, `{140,70}`; `0×5` & `5×0` no-op; `Tolerance::for_type<T>()` |
| `matvec_static_and_mixed_types` | `keisan::matvec_static<R, C>` (ptr, static `span`, aliased), `keisan::matvec_transposed_static<R, C>` (ptr, static `span`), `matvec`/`matvec_transposed` dynamic `span` dispatch, mixed `float` matrix × `double` vector `matvec` | `A_eigen * x_eigen`, `A_eigen.transpose() * x_eigen`, `A_f.cast<double>() * x_d` | `float`, `double`; `(R, C) ∈ {(3,3), (4,7), (5,8), (11,13), (12,15)}` covering `≤ 8` unrolled & `> 8` SIMD paths; mixed `6×9`; `Tolerance::for_type<T>()` |
| `broadcast_gather_scatter_float_and_double` | `keisan::broadcast_multiply`, `keisan::gather` (`span` & aliased in-place), `keisan::scatter_add` (`span` & aliased in-place) | `to_eigen_vec(vec) * factor`; manual Eigen vector indexing/accumulation | `float`, `double`; `n ∈ {19, 65}`, `m = n + 7`; `Tolerance::exact()` for `gather`, `Tolerance::for_type<T>()` for `broadcast_multiply` & `scatter_add` |
| `aos_soa_transpose_float_and_double` | `keisan::transpose_aos_to_soa`, `keisan::transpose_soa_to_aos`, mixed-type `transpose_aos_to_soa` (`float` → `double`) | `aos_mat.transpose()`, `aos_f.cast<double>().transpose()`, and roundtrip to `aos_mat` | `float` (`17×5`), `double` (`17×5`, `64×9`), mixed `float→double` (`11×4`); `Tolerance::exact()` |
| `batched_soa_solvers_all_regime_sizes` | `keisan::SoaBatchView`, `keisan::try_solve_batched_soa`, `keisan::SoaLuWorkspace::required_bytes`, `keisan::try_lu_factor_batched_soa`, `keisan::lu_solve_batched_soa` | `eigen_mats[b].partialPivLu().solve(eigen_rhs[b])` on strictly diagonally dominant matrices | `float`, `double`; `N ∈ {1, 2, 3, 4, 5, 6, 7, 8, 16, 24, 32}`; batch sizes `5..19` and `270` (> 256 OpenMP threshold); tols `{5e-4, 5e-4}` (`float`), `{1e-11, 1e-11}` (`double`) |
| `batched_soa_ptr_span_and_strided_overloads` | `keisan::solve_batched_soa` (span-of-pointers), `keisan::lu_factor_batched_soa` & `keisan::lu_solve_batched_soa` (raw pointer-of-pointers with `std::uint16_t` pivots), strided `SoaBatchView` (`stride = 16 > B`) + strided `SoaLuWorkspace<N, double, uint16_t>` | `eigen_mats[b].partialPivLu().solve(eigen_rhs[b])` | `double`; `N = 5`, `B = 11`, `stride = 16`; `Tolerance{1e-11, 1e-11}` |
| `batched_soa_singularity_detection` | `keisan::try_solve_batched_soa` & `keisan::try_lu_factor_batched_soa` (`res.ok`, `res.failed_batch_index`), throwing `keisan::solve_batched_soa` & `keisan::lu_factor_batched_soa` | `eigen_mats[b].partialPivLu().solve(eigen_rhs[b])` for non-singular elements | `double`; `N = 4`, `B = 11`; singular batch element `b = 5` (zeroed col 2) stays `-999.0` (`Tolerance::exact()`); non-singular elements match Eigen (`{1e-11, 1e-11}`); throwing overloads raise `std::runtime_error` |
| `contract_axis_all_axes_float_and_double` | `keisan::contract_axis_rectangular<Axis>` (ptr & `span`), `keisan::contract_axis<Axis>` (square ptr, `span`, and aliased in-place) across `Axis::X`, `Axis::Y`, `Axis::Z` | `eigen_contract_reference` (`ColMajor` / `RowMajor` `Eigen::Map` matrix products) | `float`, `double`; rectangular & square shapes across X, Y, Z; `Tolerance::for_type<T>()` |
| `contract_axis_batched_all_axes` | `keisan::contract_axis_batched<Axis>` (rectangular `span`, square `span`, and square aliased in-place ptr) across `Axis::X`, `Axis::Y`, `Axis::Z` | `eigen_contract_reference<T>(AxisDir, ...)` per batch element | `float`, `double`; batches `5..7` and `70` (OpenMP path: `batch >= 64 && total_out >= 4096`); `Tolerance::for_type<T>()` (`Tolerance::exact()` between rectangular & square) |

### 4. `tests/differential/eigen/test_views.cpp` (5 Tests)

| Test Case | Verified `keisan::` APIs | Eigen Reference | Types, Sizes & Edge Cases |
|---|---|---|---|
| `matrix_view_methods_and_conversions` | `MatrixView` static-extent `span` ctor, static→dynamic & const conversion, `rows()`, `cols()`, `size()`, `empty()`, `is_contiguous()`, `span()`, `operator()`, `row()`, `col()`, `subview()`, `row_stride()`, `to_mdspan()`, `mdspan` ctor | `RowMajorMatrix<double>` elementwise | `double`; `4×5` static & `2×3` non-contiguous subview; `std::logic_error` on non-contiguous `span()`; `std::out_of_range` on OOB `subview()`; `Tolerance::exact()`; `mdspan` guarded by `#if defined(KEISAN_HAS_STD_MDSPAN)` |
| `tensor_view_3d_methods_and_conversions` | `TensorView3D` static-extent `span` ctor, static→dynamic conversion, `nx()`, `ny()`, `nz()`, `size()`, `empty()`, `is_contiguous()`, `span()`, `slice_z()`, `pencil_x()`, `pencil_y()`, `pencil_z()`, `subview()`, `to_mdspan()`, `mdspan` ctor | `TensorView3D` indexing & roundtrip | `double`; `3×4×5` static & `2×2×3` non-contiguous subview; `std::logic_error` on non-contiguous `span()`; `std::out_of_range` on OOB `subview()`; `Tolerance::exact()`; `mdspan` guarded by `#if defined(KEISAN_HAS_STD_MDSPAN)` |
| `matvec_strided_aliased_and_static` | `MatrixView` `matvec` & `matvec_transposed`: strided subview + `WorkspaceArena`, strided subview aliased in-place + scratch `span`, static `MatrixView<const double, R, C>` with static `std::span`s | `A_full.block(r0, c0, sr, sc)` multiply & transposed multiply | `float`, `double`; `5×7` non-contiguous subview inside `10×13`, static `4×6`; `Tolerance::for_type<T>()` |
| `contract_axis_strided_all_axes` | `keisan::contract_axis<Axis>` (`MatrixView` + non-contiguous `TensorView3D::subview` + `WorkspaceArena`) across `Axis::X`, `Axis::Y`, `Axis::Z`; aliased in-place `TensorView3D` contraction | `eigen_contract_reference` on packed `TensorView3D` | `float`, `double`; `5×6×4` → `7` subview inside `8×9×7` / `10×10×9`; square aliased `4×4×4` (`double`); `Tolerance::for_type<T>()` |
| `contract_axis_batched_all_axes_and_cross_alias` | `keisan::contract_axis_batched<Axis>` (flat-buffer `span` & `span<TensorView3D>` + `WorkspaceArena`) across `Axis::X`, `Axis::Y`, `Axis::Z`; cross-batch aliasing (`out_views[0]` aliases `in_views[1]` and vice versa with scratch `span`) | `eigen_contract_reference<double>` per batch element | `double`; `batch = 4`, `5×6×4` → `7`; cross-aliased `4×4×4` along `Axis::Y`; `Tolerance::for_type<double>()` (`Tolerance::exact()` between flat-buffer & view-span overloads) |

### 5. `tests/differential/eigen/test_sparse.cpp` (15 Tests)

Sparse categories are instantiated for both `double` (with `std::size_t` or both `std::size_t` and `std::uint32_t`) and `float` (with `std::uint32_t` or both).

| Test Cases | Verified `keisan::` APIs | Eigen Reference | Types, Systems & Edge Cases |
|---|---|---|---|
| `csr_construction_and_views_double`, `csr_construction_and_views_float` | `keisan::CsrMatrix::from_dense` (exact & `drop_tol`), `keisan::CsrMatrixView` (mutable, `const_view()`, span getters & ctor), `keisan::spmv`, empty matrix | `dense.sparseView()` & `dense.sparseView(1, drop_tol)` + `Eigen::SparseMatrix * x` | `double` & `float`, `IndexT ∈ {std::size_t, std::uint32_t}`; `17×23` with zeros & `1e-4` entries (`drop_tol = 1e-3`), plus empty `CsrMatrix`; `Tolerance::for_type<T>()` |
| `spmv_vs_eigen_double`, `spmv_vs_eigen_float` | `keisan::spmv` | `Eigen::SparseMatrix<T, RowMajor, int> * x_eigen` | `double` & `float`, `IndexT ∈ {std::size_t, std::uint32_t}`; shapes `{1,1}`, `{7,13}`, `{37,19}`, `{64,64}`, `{1200,1100}` (OpenMP path: `rows >= 1024 \|\| nnz >= 4096`); `Tolerance::for_type<T>()` (`{1e-4, 1e-4}` for large `float`) |
| `preconditioners_double`, `preconditioners_float` | `keisan::JacobiPreconditioner` (`apply`, `operator()`), `keisan::BlockJacobiPreconditioner` (`bs ∈ {1, 3, 4}`), `keisan::Ilu0Preconditioner` (`apply`, `operator()`, `update`) | Jacobi: `x[i] / A(i,i)` (with `0`-diag fallback to `1.0`); BlockJacobi: per-block `partialPivLu().solve()`; ILU(0): `Eigen::SparseLU` (exact on tridiagonal) | `double` (`std::size_t`) & `float` (`std::uint32_t`); `5×9` nonsym conv-diff with zeroed `(7,7)`, `8`-block diag-dominant, `32×32` tridiagonal; `Tolerance::for_type<T>()` |
| `cg_vs_eigen_double`, `cg_vs_eigen_float` | `keisan::cg_scratch_size`, `keisan::cg_solve` (unpreconditioned scratch span, Jacobi + `WorkspaceArena` + observer, BlockJacobi + `WorkspaceArena`), `KrylovStatus::converged` | `Eigen::ConjugateGradient` (`IdentityPreconditioner`) & `Eigen::SimplicialLDLT` | `double` (`std::size_t`) & `float` (`std::uint32_t`); `16×16` 2D SPD Laplacian (`n = 256`); `rtol = 1e-10` (`double`) / `1e-5f` (`float`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS returns `iterations == 0` & exact zero vector |
| `gmres_vs_eigen_double`, `gmres_vs_eigen_float` | `keisan::gmres_scratch_size`, `keisan::gmres_solve` (unpreconditioned `GMRES(15)` forcing restarts, right-preconditioned `GMRES(20)` with `Ilu0Preconditioner` + `WorkspaceArena` + observer, Jacobi) | `Eigen::SparseLU` (`solve_with_eigen_lu`) + direct `A_eigen * x - b_eigen` residual check | `double` (`std::size_t`) & `float` (`std::uint32_t`); `10×10` 2D nonsymmetric conv-diff (`n = 100`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS edge case (`Tolerance::exact()`) |
| `bicgstab_vs_eigen_double`, `bicgstab_vs_eigen_float` | `keisan::bicgstab_scratch_size`, `keisan::bicgstab_solve` (unpreconditioned scratch span, right-preconditioned `Ilu0Preconditioner` + `WorkspaceArena` + observer, Jacobi) | `Eigen::BiCGSTAB` (`IdentityPreconditioner`) & `Eigen::SparseLU` | `double` (`std::size_t`) & `float` (`std::uint32_t`); `12×12` 2D nonsymmetric conv-diff (`n = 144`); `solver_tol` `{1e-7, 1e-7}` / `{1e-3, 1e-3}`; zero RHS edge case (`Tolerance::exact()`) |
| `csr_edge_cases_and_spmv_overloads` | `CsrMatrix::from_dense` (`0×0`, `0×5`, `5×0` empty), raw-ptr `CsrMatrixView` ctor, implicit `CsrMatrix` → `CsrMatrixView` conversion, mutable `values()`, mixed `float`-matrix × `double`-vector `spmv`, `std::complex<double>` `spmv` | `Eigen::SparseMatrix * x` (with `.cast<double>()` for mixed, real/imag split for `complex<double>`) | `double` (`std::size_t`), `float` (`std::uint32_t`), `std::complex<double>`; `11×7` with even rows all-zero (`y` untouched on `5×0`); `Tolerance::for_type<T>()` / `{1e-12, 1e-12}` |
| `preconditioner_edge_cases` | `JacobiPreconditioner` default ctor, `setup()` (`CsrMatrix` & `CsrMatrixView`), `inv_diagonal()`, `inv_diagonal_span()`; `BlockJacobiPreconditioner` default ctor, `setup()`, `bs = 2`, `bs = n`, singular block fallback, `inv_blocks()`, `inv_blocks_span()`; `Ilu0Preconditioner` `analyze()`, `factorize()`, `update(CsrMatrixView)`, `lu_values()`, `lu_values_span()` on general non-tridiagonal sparse matrices | `1 / A(i,i)`, `Eigen::SparseLU` (for `bs = n`), independent reference ILU(0) on CSR pattern + `Eigen::SparseLU` on GMRES solve | `double` (`std::size_t`), `float` (`std::uint32_t`); `5×5` 2D nonsym conv-diff with fill-in; `4×4` singular block `[0..1]`; `Tolerance::for_type<T>()` / `solver_tol<T>()` |
| `all_solver_overloads_and_edges` | All 16 overloads each of `cg_solve`, `gmres_solve`, and `bicgstab_solve` (`CsrMatrix`/`CsrMatrixView` × `scratch`/`WorkspaceArena` × unpreconditioned/`JacobiPreconditioner` × no-observer/observer), `cg_preconditioned_scratch_size`, `gmres_preconditioned_scratch_size`, `bicgstab_preconditioned_scratch_size`, `KrylovStatus::max_iterations` | `Eigen::SparseLU` (`solve_with_eigen_lu`) | `double` (`std::size_t`), `float` (`std::uint32_t`); `6×6` SPD & nonsym grids (`n = 36`); `n = 0`, `n = 1` (`1×1`), `restart = 1`, `max_iters = 1` returning `KrylovStatus::max_iterations`; `solver_tol<T>()` |

---

## Formal Assurance Suite (`verification/`)

In addition to the Eigen 5.0.0 differential suite in `tests/differential/eigen/`, `verification/` implements the 5-wave Seam-Aligned Hybrid Assurance suite ([ADR 0001](adr/0001-seam-aligned-hybrid-assurance.md), [coverage.yaml](../verification/manifest/coverage.yaml)):

```bash
bash verification/scripts/run_all.sh
bash verification/scripts/test_proof_mutants.sh   # negative/mutation sanity checks
```

- **SeaHorn (LLVM IR, Podman/Docker, pinned `@sha256:c5c595f8...`; override with `KEISAN_SEAHORN_IMAGE`):** 23 suites — 4 unbounded CHC `sea pf` suites (`kmem`, `views`, `kcore`, `kcore_overlap`; `Proved`) and 19 bounded-safety BMC `sea bpf` suites (`views_bv`, `views_nd`, `views_nd_offset`, `views_nd_ops`, `nd_broadcast`, `views_noalias_{2d,3d,nd,disjoint,signed,reversed}`, `self_adjoint_view`, `diagonal_view`, `triangular_view`, `sparse`, `noalias`, `ktensor_bounds`, `ktensor_lu`, `sparse_spmv`; `Tested` bounded-safety BMC per [GLOSSARY.md](../GLOSSARY.md)). All 23 report `unsat` + non-vacuous (`sat` under `KEISAN_VACUITY_CHECK`).
- **Lean 4 (`verification/lean/`):** 8 modules (`OverflowAndCsr`, `ReductionTree`, `SolverStates`, `KCoreAst`, `KSimdRefinement`, `KTensorOps`, `SparseKrylov`, `SimdMathInvariants`), 46 model-level theorems (including 16 in `SimdMathInvariants.lean`), zero `sorry`/`admit`/`axiom` declarations in source (`Proved` for the stated Lean models — see [Lean Model Scope](#lean-model-scope)).
- **Alive2 (`verification/alive2/`, `Equivalence-Checked`):** 10 harnesses run by `run_all.sh` (`ksimd_equiv`, `soa_chunk_equiv`, `nd_offset_equiv`, `nd_strided_offset_equiv`, `nd_broadcast_equiv`, `noalias_assign_equiv`, `views_noalias_equiv`, `self_adjoint_view_equiv`, `diagonal_view_equiv`, `triangular_view_equiv`) — all passing with `0 incorrect`, `0 failed-to-prove`, and `0 Alive2 errors`.
- **FPTaylor (`verification/fptaylor/`) + 256-bit MPFR (`tests/differential/mpfr/mpfr_oracle_test.cpp`):** Worst-case IEEE-754 round-off bounds for `OpFma`, `NeumaierAcc`, and `fast_reduce_4` (`Round-Off Bounded`).
- **CTest Macro Matrix, E2E & Fuzz Replay (`Tested`):** Full 18-target macro matrix, `keisan_roadmap_32_e2e_test`, 22+ debug-abort death tests, and extended `fuzz_views` / `fuzz_kcore` deterministic corpus replay (covering N-D ops, negative strides, broadcasting, `noalias`, all 4 `TriangularMode` values, and real/Hermitian `SelfAdjointView`).

Machine-readable gate summary: [`verification/reports/assurance-report.json`](../verification/reports/assurance-report.json).

### Lean Model Scope

The Lean 4 theorems in `verification/lean/KeisanProofs/` prove properties of Lean definitions that mirror selected C++ invariants (overflow/CSR predicates, reduction-tree structure, SIMD lane indices, and solver/preconditioner status models). They do **not** prove that the C++20 headers refine those definitions.

In particular, `SolverStates.lean` proves statements about small Lean models (`ilu0AnalyzeState`, `blockJacobiOut`, `krylovContract`) by `rfl` — for example `ilu0_failed_reanalysis_never_stale`, `block_jacobi_singular_is_identity`, and `krylov_converged_implies_finite_and_tol`. These establish consistency of the model, not correctness of `include/keisan/sparse.hpp`.

Implementation evidence for the C++ headers comes from the SeaHorn IR suites, Alive2 IR equivalence checks, FPTaylor/MPFR round-off bounds, Eigen/MPFR differential tests, sanitizers, fuzz replay, and the macro matrix. Do not cite Lean model theorems alone as proof that a C++ implementation satisfies a property.
