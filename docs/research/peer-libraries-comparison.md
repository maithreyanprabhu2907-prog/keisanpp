# Peer C++ Scientific Computing Libraries Comparison: What They Do Better Than `keisanpp`

**Date:** 2026-12-22  
**Status:** Research note (updated 2026-12-28 with §3.2 roadmap status from issues #63–#71).  
**Peers Compared:** **Eigen (5.0+)**, **Google Highway**, **xsimd**, **xtensor** (plus targeted mentions of **Blaze**, **Kokkos**, and **PETSc** where they illustrate a uniquely important design pattern).  
**Companion Note:** For onboarding, documentation coherence, diagnostics, and CI ergonomics, see [`docs/research/user-and-maintainer-friendliness.md`](user-and-maintainer-friendliness.md). This report focuses on **technical capabilities, kernel design, numerics, architecture, and ecosystem**.

---

## 1. Executive Summary

`keisanpp` is a ~14.6k-line (pre-§3.2 baseline) header-only C++20 library (with optional C++23 `std::mdspan` and C++26 `<simd>`) tailored to zero-allocation hot loops, Discontinuous Galerkin (DG) sum-factorization, batched small-`N` solvers, reproducible reductions, and formal assurance (`README.md:12-16`, `include/keisan/keisan.hpp:4-26`, `docs/Verification.md:191-214`). On those narrow axes — especially formal assurance depth (SeaHorn, Lean 4, Alive2, FPTaylor, MPFR, Eigen differential oracle) and explicit zero-allocation contracts — it exceeds typical peer libraries.

Across the **broader scientific computing design space**, however, mature peer libraries outperform `keisanpp` in six major technical areas:

1. **SIMD Abstraction, Vector Math & Dispatch** (`ksimd.hpp` vs. **Google Highway** & **xsimd**): `keisanpp` only vectorizes `float`/`double` (plus stack-buffer-deinterleaved `std::complex` on x86) for basic arithmetic, `abs`, `fma`, `sqrt`, `min`/`max`, and reductions — all transcendental ops (`exp`, `log`, `sin`, `cos`, `tan`, `tanh`, `pow`, `atan2`, `expm1`, `log1p`, `copysign`) drop back to scalar (`include/keisan/kcore.hpp:510-596`). It lacks runtime CPU dispatch, integer SIMD, and scalable ISA support (Arm SVE/SVE2, RISC-V RVV), WASM, or PowerPC VSX.
2. **Expression Templates, Aliasing & N-D Views** (`kcore.hpp` / `views.hpp` vs. **Eigen**, **xtensor**, **Blaze**): *(Updated 2026-12-28 — §3.2 #63–#71 shipped)* `keisanpp` now provides lightweight compile-time evaluator traits on its `TriviallyCopyable` `eval_simd` AST, explicit `keisan::noalias(dst)` across 1D/views/`matvec`/`gemm`/`contract_axis`/`contract_nd`, canonical arbitrary-rank `TensorViewND<T, Rank>` and `DynTensorView<T>` with strided ops (`slice`, negative-stride `reverse`, `permute`/`transpose`, `reshape`, `squeeze`/`unsqueeze`, bidirectional C++23 `std::mdspan` interop), lazy N-D broadcasting (`broadcast_to` + N-D AST expressions), and dense-backed structured views (`DiagonalView`, `TriangularView`, `SelfAdjointView` symmetric/Hermitian with explicit `StructuredSolveStatus::ok/singular/non_finite`). Remaining intentionally deferred items: Blaze-style row-padding containers, stack-allocated `FixedTensor`, Python/NumPy adaptor, and external BLAS/LAPACK bridges.
3. **Dense Matrix/Tensor Kernels, Cache Blocking & Matrix-Free Execution** (`gemm/`, `tensor/`, `matrix_free/` vs. **Eigen**, **deal.II**): `keisanpp` now includes modular L1/L2/L3 cache-panel packing micro-kernels (`gemm/pack.hpp`, `gemm/micro_kernel.hpp`), general Level-3 BLAS GEMM (`gemm/gemm.hpp`), arbitrary-rank tensor contractions (`tensor/contract_nd.hpp`), and a mesh/element-aware cell-batching + face-integral matrix-free scheduler with exact greedy graph coloring (`matrix_free/`), in addition to `matvec*`, 3D `contract_axis*`, and SoA batched solves for `N ∈ [1, 32]`.
4. **Sparse Formats, Preconditioners & Solvers** (`sparse.hpp` vs. **Eigen**, **deal.II**, **PETSc**): `keisanpp` supports only CSR (`CsrMatrix` / `CsrMatrixView`), scalar row-wise OpenMP `spmv` (no SIMD vectorization or transposed `SpMV`), three preconditioners (Jacobi, BlockJacobi, ILU(0)), and three Krylov solvers (CG, GMRES, BiCGSTAB) (`include/keisan/sparse.hpp:212-1456`). It lacks CSC/BSR/ELL/COO formats, sparse-sparse products, fill-reducing orderings (AMD/COLAMD/METIS), direct sparse solvers (`SparseLU`, `SparseQR`, `SimplicialLLT`/`LDLT`, SuiteSparse wrappers), Chebyshev polynomial smoothers, multigrid (GMG/AMG/p-MG), composable linear operators, and MPI distribution.
5. **Reductions, Reproducibility & Numerics** (`kreduce.hpp` vs. **Eigen**, **Highway**): `keisanpp`'s `NeumaierAcc` compensated path is purely scalar (`include/keisan/kreduce.hpp:517-524`), its `norm_l2` runs a **scalar, single-threaded first pass** to find `scale` (`include/keisan/kreduce.hpp:933-945`), and its OpenMP parallel reductions hard-cap threads at `MAX_OMP_THREADS = 128` (`include/keisan/kreduce.hpp:612,650`).
6. **Modularity, GPU Portability, Compile-Time Ergonomics & Ecosystem**: Four monolithic headers exceed 1.5k–3.2k lines (`kcore.hpp`: 3,128; `ktensor.hpp`: 3,240; `sparse.hpp`: 3,285; `views.hpp`: 1,599; `ksimd.hpp`: 1,573), SYCL is annotation/test-level portability rather than a true multi-backend execution/memory space layer like **Kokkos** or `Portable::MatrixFree`, platform support is Linux-only (`docs/Setup.md:45`), and distribution is CMake-only (no vcpkg, Conan, Spack, conda-forge, or Bazel packages).

The highest-leverage improvements **that preserve `keisanpp`'s header-only, zero-allocation, minimal-dependency, formally-verified philosophy** are:
- **P0:** Vectorized SIMD transcendental math (`exp`/`log`/`sin`/`cos`/`tanh`) and x86 shuffle-based `std::complex` load/store; fixing the scalar/single-threaded first pass in `norm_l2`; adding a matrix-free `PreconditionChebyshev` smoother; enriching/preserving diagnostics under `KEISAN_NO_EXCEPTIONS` and `KEISAN_THROW_BAD_ALLOC`.
- **P1:** Splitting monolithic headers into granular internal headers; SIMD-vectorized Neumaier/compensated reductions and lifting the 128-thread cap; adding transposed `spmv` (`y = A^T x`) and `LinearOperator`-style matrix-free Krylov overloads; adding optional BLAS-style cache-blocked small/medium GEMM and zero-copy `std::mdspan` / dynamic-extent improvements.
- **P2:** Optional opt-in multi-target dispatch module (Highway/xsimd-inspired), SVE/RVV backend or `std::simd` maturation tracking, graph coloring helper for parallel `scatter_add` / DG assembly, external packaging (vcpkg/Conan/Spack), and broader platform CI.

---

## 2. Method, Scope & Source Discipline

- **`keisanpp` evidence:** Direct static inspection of the working tree on 2026-12-22 (`include/keisan/*.hpp`, `CMakeLists.txt`, `README.md`, `docs/Benchmarks.md`, `docs/Setup.md`, `docs/Verification.md`, `docs/research/user-and-maintainer-friendliness.md`, `tests/sycl_test.cpp`). Existing uncommitted working-tree edits were left untouched and are not modified by this report.
- **External evidence:** Primary-source documentation, repositories, headers, and release notes retrieved via web search on 2026-12-22 (listed in Section 10). Any internal constant or detail not directly verified from a primary source is omitted or explicitly noted.
- **Header line counts in current repo:**
  - `include/keisan/keisan.hpp`: 44 lines
  - `include/keisan/kmem.hpp`: 361 lines
  - `include/keisan/kreduce.hpp`: 1,417 lines
  - `include/keisan/ksimd.hpp`: 1,573 lines
  - `include/keisan/views.hpp`: 1,599 lines
  - `include/keisan/kcore.hpp`: 3,128 lines
  - `include/keisan/ktensor.hpp`: 3,240 lines
  - `include/keisan/sparse.hpp`: 3,285 lines
  - **Total:** 14,647 lines

---

## 3. Dimension-by-Dimension Technical Comparison

### 3.1 SIMD Abstraction, Transcendental Math & Dynamic Dispatch

#### What `keisanpp` does today
- `include/keisan/ksimd.hpp:165-177,190-1490` implements a compile-time-selected `SimdVec<T>`/`SimdMask<T>` abstraction with backends ordered: C++26 `std::simd` (`KEISAN_HAS_STD_SIMD`) → AVX-512F → AVX (with optional `__FMA__`) → SSE2 → AArch64 NEON → scalar fallback.
- Only `float` and `double` are specialized in `ksimd.hpp` (`ksimd.hpp:190-191, 412-422, 643-653, 895-905, 1143-1153`), plus `std::complex<float|double>` in `include/keisan/kcore.hpp:31-40`.
- Operations exposed on `SimdVec<T>`: `+ - * /`, comparisons, `select`, `abs`, `fma`, `fnma`, `fms`, `sqrt`, `min`/`max`, `min_nan`/`max_nan`, `reduce_add`, `reduce_min_nan`/`reduce_max_nan`, `any_of`, `first_true_lane` (`ksimd.hpp:239-409, 1517-1571`).
- **Transcendentals drop out of SIMD:** `OpExp`, `OpLog`, `OpSin`, `OpCos`, `OpPow`, `OpTan`, `OpAtan2`, `OpTanh`, `OpExpm1`, `OpLog1p`, `OpCopysign` are all constrained to `Scalar` (`include/keisan/kcore.hpp:510-596`), so `unary_op_supports_simd` / `bin_op_supports_simd` (`kcore.hpp:1408-1424`) evaluate to `false` and the **entire enclosing expression AST** falls back to scalar.
- **x86 complex loads/stores deinterleave via stack arrays:** Only NEON uses `vld2q`/`vst2q`; x86 SSE2/AVX/AVX-512 copies interleaved `re/im` pairs through stack buffers element-by-element (`include/keisan/kcore.hpp:56-95`), and `loada`/`storea` delegate to `loadu`/`storeu` (`kcore.hpp:98-104`).
- **No AVX2-specific backend:** `ksimd.hpp:641` branches on `defined(__AVX__)`, with no dedicated AVX2 gather/permute/integer path.
- **`std::simd` wrapper gaps:** When `std::simd::vec<T>` lacks ADL `abs`/`fma`/`sqrt`, `ksimd.hpp:279-366` spills lanes to a 64-byte-aligned stack buffer to invoke intrinsics or `std::*` scalar functions.
- **`first_true_lane` scalar loop:** On NEON and `std::simd`, `first_true_lane` loops lane-by-lane (`ksimd.hpp:403-408, 1383-1393`) instead of using bitmask/count-trailing-zeros instructions (used only on x86 at `ksimd.hpp:631-639, 882-890`).
- **No runtime CPU dispatch:** ISA selection is strictly compile-time (`CMakeLists.txt:71-125`).
- **Narrow ISA matrix:** Release-gated platforms are Linux x86_64 (AVX2/AVX-512F) and Linux ARM64/NEON (`docs/Setup.md:45`). No SVE/SVE2, RVV, WASM SIMD128, or PowerPC VSX.

#### What **Google Highway** & **xsimd** do better

| Capability | **Google Highway** | **xsimd** | `keisanpp` |
|---|---|---|---|
| **Runtime multi-target dispatch** | `hwy/foreach_target.h` re-includes a TU per ISA into unique `HWY_NAMESPACE`s and dispatches via `HWY_DYNAMIC_DISPATCH` (optional upfront `hwy::GetChosenTarget().Update(...)`) | `xsimd::dispatch<xsimd::arch_list<...>>(functor)` selects the best compiled architecture tag `A` at runtime | Compile-time `#if/#elif` only (`ksimd.hpp:188-1400`) |
| **Scalable / non-x86 ISAs** | Length-agnostic `ScalableTag<T>` supporting Arm **SVE/SVE2**, RISC-V **RVV**, **PowerPC VSX**, **WASM SIMD128**, SSE4/AVX2/AVX-512, NEON, EMU128/scalar | Tag-dispatched `batch<T, A>` covering SSE2–SSE4.2, AVX/AVX2/FMA3/FMA4, AVX-512 (`f`/`bw`/`dq`/`vl`), NEON/NEON64, **SVE**, **RVV**, **WASM**, **PowerPC VSX** | SSE2, AVX(+FMA), AVX-512F, NEON, scalar, optional C++26 `std::simd` |
| **Vectorized transcendentals** | `hwy/contrib/math/math-inl.h` implements portable SIMD `exp`, `log`, `sin`, `cos`, `atan2`, etc. (e.g., Estrin polynomial evaluation) across all targets | Full `<cmath>`-style batch math: `exp`/`exp2`/`exp10`/`expm1`, `log`/`log2`/`log10`/`log1p`, `pow`/`cbrt`/`rsqrt`/`hypot`, `sin`/`cos`/`sincos`/`tan`/`asin`/`acos`/`atan`/`atan2`, hyperbolics, `erf`/`erfc`/`tgamma`/`lgamma`, rounding | `sqrt` and `abs` only; all other transcendentals force the whole expression scalar (`kcore.hpp:510-596, 1408-1436`) |
| **Complex SIMD & data types** | Strong integer, float, and reduced-precision (`float16`, `bfloat16`) ops (e.g., in `hwy/contrib/dot`) | `xsimd::batch<std::complex<T>, A>` with `real`, `imag`, `abs`, `arg`, `conj`, `norm`, `is_batch_complex`, and architecture-aware interleaved/paired loads & stores | `float`/`double` + `std::complex<float|double>` with scalar stack-buffer deinterleave on x86 (`kcore.hpp:64-95`); no integer or FP16/BF16 SIMD |
| **SIMD algorithms** | `hwy/contrib/algo/` (length-agnostic transform/find helpers) and `hwy/contrib/dot/dot-inl.h` | Generic architecture-parameterized batch API used by `xtensor` (`XTENSOR_USE_XSIMD`) | Basic 1D fused assign and reduction loops |

**Why it matters:** In scientific codes (e.g., DG Riemann solvers, EoS evaluations, Boltzmann/Arrhenius chemistry, turbulence wall functions), a single `exp()` or `pow()` inside a fused expression currently **disables SIMD for every `+`, `*`, and `fma` in that same expression**.

**Sources:**
- Highway: `https://github.com/google/highway`, `https://github.com/google/highway/blob/master/g3doc/quick_reference.md`, `https://github.com/google/highway/blob/master/hwy/foreach_target.h`, `https://github.com/google/highway/blob/master/hwy/contrib/math/math-inl.h`, `https://github.com/google/highway/blob/master/hwy/contrib/dot/dot-inl.h`
- xsimd: `https://xsimd.readthedocs.io/en/latest/`, `https://github.com/xtensor-stack/xsimd`

---

### 3.2 Expression Templates, Aliasing, Evaluation & N-D Views

#### What `keisanpp` does today *(updated 2026-12-28 — §3.2 issues #63–#71 shipped)*
- **Lightweight evaluator traits & `eval_simd` AST (`include/keisan/core/ast.hpp`, `core/operators.hpp`, `core/assign.hpp`):** Retains the `TriviallyCopyable`, SYCL-capturable, zero-allocation 1D expression AST (`VecRef`, `OwnedVecLeaf`, `ScalarVal`, `UnaryExpr`, `BinExpr`, `TernaryExpr`) extended with `keisan::evaluator_traits` (contiguity, unit inner stride, alignment/unroll/cost hints) rather than an Eigen-style `CoreEvaluators` layer (per [ADR 0003](../adr/0003-expression-aliasing-nd-views.md)).
- **Explicit aliasing control (`include/keisan/core/aliasing.hpp`, `gemm/gemm.hpp`, `tensor/contract_nd.hpp`, `views/`):** Retains safe runtime overlap classification (`None` / `Exact` / `Partial`) and stack/arena scratch-backed partial-overlap evaluation as the default (heap fallback only when `KEISAN_STRICT_ZERO_MALLOC` is not defined). Adds opt-in `keisan::noalias(dst)` (`NoAliasProxy<Dst>`) skipping runtime overlap classification while preserving shape/capacity validation and asserting disjointness via `KEISAN_ASSERT_NO_ALIAS` / `KEISAN_ASSERT_ND_NO_ALIAS` in checked debug builds (zero overhead under `KEISAN_NO_CHECKS` / `NDEBUG`). Unified surface covers 1D containers/spans/`StridedSpan`, `MatrixView`, `TensorView3D`, `TensorViewND`, `DynTensorView`, `matvec`, `gemm`, `contract_axis`, and `contract_nd` (#64, #66).
- **Canonical arbitrary-rank N-D views & strided ops (`include/keisan/views/tensor_view_nd.hpp`, `views/checks.hpp`):** Promoted `TensorViewND<T, Rank>` and `DynTensorView<T>` into `include/keisan/views.hpp` (breaking the `views/checks.hpp` ↔ `ktensor.hpp` cycle, re-exported via `tensor/contract_nd.hpp`), keeping `MatrixView` and `TensorView3D` as unit-stride fast paths with explicit `view_as_nd()` / converting constructors (#63). Shipped zero-allocation `slice`, negative-stride `reverse`, `permute`/`transpose`, `reshape`, `squeeze`/`unsqueeze`, and bidirectional C++23 `std::mdspan` interop (#65).
- **Lazy N-D broadcasting & expressions (`include/keisan/views/nd_expr.hpp`):** Compile-time-rank `TensorViewND<T, Rank>` supports lazy NumPy-style broadcasting (`broadcast_to`), `NDExpression` / `NDOperand` concepts, arithmetic/elementwise/FMA/limiter operators, checked/overlap-safe assignment, and `keisan::noalias(dst)` direct assignment while keeping AST nodes `TriviallyCopyable` and zero-allocation. Runtime-rank `DynTensorView<T>` supports strided operations and direct assignment with overlap scratch safety (#67).
- **Dense-backed structured matrix views (`include/keisan/views/{structured_status,diagonal_view,triangular_view,self_adjoint_view}.hpp`):** Non-owning `DiagonalView` (`matvec`, `diagonal_solve`, `diagonal_left_scale`, `diagonal_right_scale`, `to_dense`; #68), `TriangularView` (`Lower`/`Upper`/`UnitLower`/`UnitUpper`, `None`/`Trans`/`ConjTrans`, `matvec`, `triangular_solve`, `triangular_copy`, `triangular_scale`, `triangular_product`, `to_dense`; #69), and `SelfAdjointView` (symmetric and complex Hermitian, `matvec`, `self_adjoint_product`, `to_dense`; #70). Structured solves return `StructuredSolveStatus` (`ok` / `singular` / `non_finite`, with `non_finite` taking precedence) and leave output untouched on failing pivots.
- **Intentionally deferred / out of scope (per ADR 0003):**
  - Blaze-style row-padding / layout-padding containers.
  - Stack-allocated fixed-shape owning N-D container (`FixedTensor` / `xtensor_fixed`).
  - Python / NumPy adaptor (`nanobind` / `pybind11` bridge).
  - External BLAS / LAPACK bridge (intentional non-goal per §4A).

#### What **Eigen**, **xtensor**, and **Blaze** do better
- **Eigen (5.0+):**
  - **Packetized evaluator pipeline** (`Eigen/src/Core/CoreEvaluators.h`): Uniformly evaluates dense, mapped, strided, block, slice, and sparse expressions with explicit cost/alignment/vectorization traits and compile-time unrolling strategies.
  - **Explicit aliasing control:** Safe temporary insertion by default for matrix products (`A = A * A`) paired with opt-in `.noalias()` (e.g., `C.noalias() += A * B;`) and `.eval()` to eliminate temporaries cleanly (`TopicLazyEvaluation`, `TopicWritingEfficientProductExpression`).
  - **Structured matrix views:** `TriangularView`, `SelfAdjointView`, and `DiagonalMatrix` carry mathematical structure through the expression engine so solvers and products skip redundant work and storage.
  - **Mixed static/dynamic storage:** Fixed-size, dynamic-size, and mixed-size (`Matrix<double, Dynamic, 4>`) matrices share one API, plus rich block/segment/slice/reshape views.
- **xtensor:**
  - **Arbitrary-rank N-D lazy broadcasting:** `xt::broadcast` expands shapes lazily along size-1 dimensions using NumPy rules with zero intermediate allocations.
  - **General strided views & adaptors:** `xt::xstrided_view` (`<xtensor/views/xstrided_view.hpp>`) generalizes arbitrary-rank slicing, negative strides, and transpositions; `xt::adapt` (`<xtensor/containers/xadapt.hpp>`) wraps raw pointers/`std::vector` with zero copying into full N-D expressions.
  - **Stack-allocated fixed shapes:** `xtensor_fixed` (`<xtensor/containers/xfixed.hpp>`) gives compile-time shapes and stack storage without heap allocation.
  - **Ecosystem interop:** `xtensor-python` wraps NumPy arrays in-place via `pybind11` (`pyarray`, `pytensor`); `xtensor-blas` exposes NumPy-equivalent `xt::linalg` routines (`dot`, `norm`, `inverse`, `solve`, `eig`, `qr`, `svd`, `det`) over `cxxblas`/`cxxlapack`.
  - **Composable SIMD:** `XTENSOR_USE_XSIMD` (`xtensor::use_xsimd`) accelerates universal functions and user-defined lambdas via `xsimd`.
- **Blaze (targeted pattern):**
  - **Smart Expression Templates + layout padding:** Blaze embeds alignment, padding, and temporary-reuse traits directly in expression types (`blaze/config/Alignment.h`, `blaze/config/Padding.h`). Unlike `keisanpp` (which aligns the base allocation to 64 B in `aligned_vector`, `kmem.hpp:97`, and dispatches on runtime alignment), Blaze also pads matrix rows/hybrid containers to avoid cache-line conflicts and enable unconditional aligned SIMD loads/stores.

**Sources:**
- Eigen: `https://libeigen.gitlab.io/eigen/docs/`, `https://gitlab.com/libeigen/eigen` (`Eigen/src/Core/CoreEvaluators.h`, topics `TopicLazyEvaluation`, `TopicWritingEfficientProductExpression`)
- xtensor: `https://github.com/xtensor-stack/xtensor`, `https://github.com/xtensor-stack/xtensor-python`, `https://github.com/xtensor-stack/xtensor-blas`, `https://xtensor.readthedocs.io/en/latest/`
- Blaze: `https://bitbucket.org/blaze-lib/blaze` (`blaze/config/Alignment.h`, `blaze/config/Padding.h`)

---

### 3.3 Dense Matrix/Tensor Kernels, Cache Blocking & Matrix-Free Execution

#### What `keisanpp` does today
- `include/keisan/ktensor.hpp` focuses on:
  - `matvec` / `matvec_transposed` / `matvec_static` / `matvec_transposed_static` (row-blocked in groups of 8, OpenMP above `2^18` elems, column-blocked by `BC = 1024` in large transposed `matvec`, `ktensor.hpp:122-345`).
  - 3D sum-factorization `contract_axis<Axis::X|Y|Z>` and `contract_axis_batched` (`ktensor.hpp:2505-3240`).
  - Batched SoA linear solvers & LU factorization restricted to **`1 <= N <= 32`** (`ktensor.hpp:972`), using OpenMP when `batch_size >= 256` (`ktensor.hpp:1152`).
  - `gather` / `scatter_add` and AoS↔SoA transpositions.
- **Feature status (updated 2026-12-22):**
  - General Level-3 BLAS GEMM (matrix-matrix product): **yes, supported** (`include/keisan/gemm.hpp`, `include/keisan/gemm/gemm.hpp`, `MatrixView` overloads in `include/keisan/views/view_ops.hpp`).
  - L1/L2/L3 cache-panel packing micro-kernels: **yes, supported** (`include/keisan/gemm/pack.hpp`, `include/keisan/gemm/micro_kernel.hpp`).
  - Arbitrary-rank tensor contraction engine: **yes, supported** (`include/keisan/tensor/contract_nd.hpp`: `TensorViewND`, `DynTensorView`, `contract_nd`).
  - Mesh/element-aware cell-batching and face-integral matrix-free scheduler: **yes, supported** (`include/keisan/matrix_free.hpp`, `include/keisan/matrix_free/{coloring,cell_batch,scheduler}.hpp`).
- Note that in `docs/Benchmarks.md:49-53`, `MATVEC_NP64` achieves 48.29 GFLOPS (89% of measured 54.19 GFLOPS peak) and `MATVEC_FIXED_NP20` achieves 33.36 GFLOPS (62% of peak) on Ryzen 5 5500 (`-O3 -mavx2 -mfma`), which is strong for small/medium GEMV; the four gaps above are now implemented and verified in `tests/unit/arch_overhaul_test.cpp`.

#### What **Eigen** & **deal.II** do better
- **Eigen (5.0+):**
  - **GEBP cache-blocked GEMM** (`Eigen/src/Core/products/GeneralBlockPanelKernel.h`): Packs left/right matrix panels into L1/L2/L3-sized contiguous buffers and drives architecture-tuned register micro-kernels across x86, ARM, Power, etc. This delivers BLAS-class throughput on dense matrix-matrix products with zero external BLAS dependencies.
  - **Arbitrary-rank tensor contractions:** `unsupported/Eigen/CXX11/Tensor` generalizes expression templates and contractions to arbitrary rank (used widely in ML/scientific runtimes such as TensorFlow).
- **deal.II:**
  - **Cell-batched SIMD matrix-free sum-factorization:** `MatrixFree<dim, Number, VectorizedArrayType>` groups multiple mesh cells into batches matching `VectorizedArray<Number, width>` SIMD lanes so **every** 1D sum-factorization step, Jacobian pull-back, quadrature-point kernel, and face integral runs full-width without cross-lane reductions or gather/scatter waste inside the element (`step-37`, `step-48`, `step-67`).
  - **Memory-bandwidth & task scheduling:** `MatrixFree::cell_loop()` and `WorkStream` (splitter–worker–copier pattern) hide memory latency, manage thread-local scratch buffers, and pair with `GraphColoring::make_graph_coloring` to prevent write races when scattering back to shared DoFs in parallel — whereas `keisanpp`'s `scatter_add` (`ktensor.hpp:797-880`) is serial/single-threaded with no coloring helper.
  - **Even-odd decomposition / specialized DG evaluations:** `FEEvaluation` (e.g., `step-67`) integrates cell-wise inverse mass matrices and tensor-product operations on the fly to stay compute-bound rather than memory-bandwidth-bound.

**Sources:**
- Eigen: `https://gitlab.com/libeigen/eigen` (`Eigen/src/Core/products/GeneralBlockPanelKernel.h`, `unsupported/Eigen/CXX11/Tensor`)
- deal.II: `https://www.dealii.org/current/doxygen/deal.II/step_37.html`, `https://www.dealii.org/current/doxygen/deal.II/step_48.html`, `https://www.dealii.org/current/doxygen/deal.II/step_67.html`, `https://www.dealii.org/current/doxygen/deal.II/namespaceGraphColoring.html`

---

### 3.4 Sparse Formats, Preconditioners & Solvers

#### What `keisanpp` does today
- `include/keisan/sparse.hpp` implements:
  - **Single format:** Row-major CSR only (`CsrMatrixView`, `CsrMatrix`, `sparse.hpp:212-450`). No CSC, BSR/block-CSR, ELL/SELL, COO/triplet builder, or slack-space dynamic insertion.
  - **`spmv`:** Pure scalar inner loop over row entries (`sparse.hpp:518-539`), OpenMP-parallelized when `rows >= 1024 || nnz >= 4096`. No SIMD vectorization, no load-balanced merge-path/non-zero-split parallelization for power-law rows, and no transposed `spmv` (`A^T x`).
  - **Three preconditioners:** `JacobiPreconditioner`, `BlockJacobiPreconditioner` (fixed uniform `block_size` dividing `n`, `sparse.hpp:798`), and `Ilu0Preconditioner` (`sparse.hpp:565-1435`).
  - **Three Krylov solvers:** `cg_solve`, restarted `gmres_solve`, and `bicgstab_solve` (`sparse.hpp:1437-3285`), tightly coupled to `CsrMatrixView` / `CsrMatrix` overloads (16 overloads each noted in `docs/Verification.md:187`).
  - **No** sparse-sparse products, no fill-reducing orderings, no direct sparse solvers, no polynomial smoothers, no multigrid, no block/composite matrix abstraction, and no distributed/MPI support.

#### What **Eigen**, **deal.II**, and **PETSc** do better

| Feature | **Eigen (5.0+)** | **deal.II** | **PETSc** | `keisanpp` |
|---|---|---|---|---|
| **Storage formats** | `SparseMatrix` (`ColMajor` & `RowMajor`) with slack space for dynamic insertion + `makeCompressed()` + `Triplet` assembly | `SparseMatrix`, `BlockSparseMatrix`, `PETScWrappers`/`TrilinosWrappers` MPI block matrices, matrix-free operators | AIJ/BAIJ/SBAIJ/SELL/HIP/CUDA matrices | CSR only (`CsrMatrix`/`CsrMatrixView`) |
| **Sparse algebra** | Sparse-sparse products (`C = A * B`), `TriangularView`, `SelfAdjointView`, `DiagonalMatrix` | `LinearOperator` / `BlockLinearOperator` algebra (`A = B + C * D`, Schur complements) | Composable `Mat` shells & products | `spmv` only (no `spmv_t`, no SpGEMM) |
| **Orderings** | `AMDOrdering`, `COLAMDOrdering`, `MetisOrdering` (AMD hash overflow fixed in Eigen 5.0) | `GraphColoring`, Cuthill-McKee DoF renumbering | Nested dissection, RCM, ParMETIS, PT-Scotch | None |
| **Direct sparse solvers** | Built-in `SparseLU` (supernodes re-enabled in 5.0, `determinant`/`signDeterminant`), `SparseQR`, `SimplicialLLT`/`LDLT`; external `CholmodSupport`, `UmfPackSupport` | Wrappers for UMFPACK, MUMPS, SuperLU_DIST, etc. | Built-in LU/Cholesky + MUMPS/SuperLU/PARDISO/CHOLMOD | None |
| **Iterative / multigrid & smoothers** | `ConjugateGradient`, `BiCGSTAB`, `DiagonalPreconditioner`, `IncompleteLUT`, `IncompleteCholesky` | **`PreconditionChebyshev`** (pure matrix-free polynomial smoother), **`MGTransferMatrixFree`** (GMG), hybrid **p-multigrid** (`step-75`), AMG via Trilinos/PETSc | Full composable runtime-selectable `KSP` + `PC` (AMG, GAMG, ASM, fieldsplit, Chebyshev) | CG, GMRES, BiCGSTAB; Jacobi, uniform BlockJacobi, ILU(0) |
| **Parallelism** | OpenMP on select ops | Thread-local `WorkStream` + `GraphColoring` + MPI distributed vectors/matrices | MPI + GPU backends (CUDA/HIP/Kokkos/SYCL) | OpenMP row-static `spmv` only (`sparse.hpp:518`) |

**Key takeaway for `keisanpp`:** `PreconditionChebyshev` and a lightweight concept-based `LinearOperator` (callable `apply(x, y)` instead of requiring `CsrMatrixView`) require **zero extra storage and zero heap allocations** — they are a natural fit for `keisanpp`'s DG matrix-free focus (`ktensor::contract_axis`).

**Sources:**
- Eigen: `https://libeigen.gitlab.io/eigen/docs/` (`TutorialSparse`, `SparseLU`, `SimplicialLDLT`, `CholmodSupport`, `UmfPackSupport`, `AMDOrdering`, `COLAMDOrdering`, `MetisOrdering`), Eigen 5.0 release notes (`https://gitlab.com/libeigen/eigen`)
- deal.II: `https://www.dealii.org/current/doxygen/deal.II/classPreconditionChebyshev.html`, `https://www.dealii.org/current/doxygen/deal.II/step_75.html`, `https://www.dealii.org/current/doxygen/deal.II/namespaceGraphColoring.html`, `LinearOperator` / `BlockSparseMatrix` docs (`dealii.org`)
- PETSc: `https://petsc.org/`

---

### 3.5 Reductions, Reproducibility & Numerics

#### What `keisanpp` does well (credit where due)
- Explicit `ReductionPolicy` (`FAST`, `REPRODUCIBLE` bit-identical pairwise tree, `COMPENSATED` Neumaier), explicit accumulator type template parameter `AccT` (e.g., `sum<double>` over `float`), mixed-type dots, conjugate `dot_conj`, `NaN`-propagating `min_nan`/`max_nan`, `#pragma GCC optimize("no-fast-math", "no-associative-math")` / `#pragma float_control(precise, on, push)` protection (`include/keisan/kreduce.hpp:24-28, 35-68, 465-516, 721-740`), and FPTaylor/MPFR verification (`docs/Verification.md:201`).

#### Where peers do better
1. **Scalar, single-threaded first pass in `norm_l2`:** `keisan::norm_l2` scans the array with a plain scalar loop (`for (std::size_t i = 0; i < n; ++i)`) to compute `scale`, then runs the SIMD `reduce_engine` second pass (`include/keisan/kreduce.hpp:933-945`). By contrast, Eigen's `stableNorm()` stays vectorized (and Eigen also provides `blueNorm()` — Blue's single-pass scaled algorithm — specifically for cases where vectorization is disabled or single-pass streaming is faster than two passes). Note: `keisan::norm_l2_parallel` *does* parallelize the first pass above `n >= 131072` (`kreduce.hpp:1375-1391`), so the gap affects the default `norm_l2` and small/medium arrays.
2. **Scalar compensated summation:** `neumaier_reduce_range` loops element-by-element without SIMD lane accumulators (`include/keisan/kreduce.hpp:517-524`), limiting throughput relative to vectorized multi-accumulator dot/sum kernels (and `DOT_REPRO` already runs at ~12.66 GB/s vs. 39.74 GB/s for 1-thread `DOT_GBPS` in `docs/Benchmarks.md:47-48`).
3. **Hard-coded `MAX_OMP_THREADS = 128`:** Both `reduce_parallel_omp` and `reduce_parallel_compensated_omp` clamp `target_threads` to a stack array of 128 cache-line-padded accumulators (`include/keisan/kreduce.hpp:612-638, 650-676`). On modern 192–256+ thread server CPUs (e.g., dual-socket EPYC), cores above 128 go unused in parallel reductions.
4. **Precision/type breadth:** `kreduce.hpp` / `ksimd.hpp` lack `float16` / `bfloat16` / widened integer dot products (`hwy/contrib/dot` provides hardware-accelerated reduced-precision dot products on AVX-512/NEON/SVE/RVV).

**Sources:**
- Eigen `stableNorm` / `blueNorm`: `https://libeigen.gitlab.io/eigen/docs/`
- Highway `hwy/contrib/dot`: `https://github.com/google/highway/blob/master/hwy/contrib/dot/dot-inl.h`

---

### 3.6 API Ergonomics, Compile Time, Diagnostics, Memory, GPU Portability & Ecosystem

| Dimension | Peer strength (primary source) | `keisanpp` current state |
|---|---|---|
| **Header modularity & compile time** | Eigen splits into focused module headers (`<Eigen/Core>`, `<Eigen/Sparse>`, `<Eigen/OrderingMethods>`, etc.); xtensor uses fine-grained headers (`<xtensor/views/xstrided_view.hpp>`, `<xtensor/containers/xfixed.hpp>`, `<xtensor/containers/xadapt.hpp>`); Highway splits core + `contrib/math`, `contrib/dot`, `contrib/algo`. | Monolithic module headers: `sparse.hpp` (3,285 lines), `ktensor.hpp` (3,240 lines), `kcore.hpp` (3,128 lines), `views.hpp` (1,599 lines), `ksimd.hpp` (1,573 lines). Including `views.hpp` pulls in `kcore.hpp`, `kmem.hpp`, and `ktensor.hpp` (`views.hpp:16-18`). |
| **Diagnostics & error customization** | Eigen exposes a redefinable `eigen_assert(x)` hook plus compile-time static assertions for fixed-size mismatches. | Under `KEISAN_NO_EXCEPTIONS`, `KEISAN_THROW_OR_ABORT` and `KEISAN_THROW_BAD_ALLOC` rely on `assert` (compiled out under `NDEBUG`), silently losing the message before `std::abort()` (`include/keisan/ksimd.hpp:132-135`). `KEISAN_THROW_BAD_ALLOC(msg)` discards `msg` even in exception mode (`ksimd.hpp:138`). |
| **GPU / accelerator portability** | **Kokkos** provides full execution spaces, memory spaces, `Kokkos::View`, and device-portable parallel dispatch across CUDA/HIP/SYCL/OpenMP/Threads. **deal.II** builds `Portable::MatrixFree` directly on Kokkos (`step-64`) for MPI+GPU execution. | `keisanpp` uses headerless `KEISAN_HOST_DEVICE` / `SYCL_EXTERNAL` annotations (`ksimd.hpp:69-94`) and scalar device fallback (`ksimd.hpp:29-30`), tested in `tests/sycl_test.cpp` (256 lines). There is no device memory/view abstraction, no kernel launch abstraction, and no CUDA/HIP backend. |
| **Standards interop (`std::mdspan`, `std::simd`)** | `std::mdspan` (C++23, P0009) originated from Kokkos; `std::simd` (C++26, P1928) standardizes portable data-parallel types. | `keisanpp` already has optional `std::mdspan` interop for 2D/3D views (`views.hpp:348-393, 658`) and C++26 `std::simd` (`ksimd.hpp:32-44`), though `MatrixView` rejects non-unit column stride from `mdspan` (`views.hpp:374`) and `std::simd` wrappers spill to stack on missing ADL ops (`ksimd.hpp:279-366`). |
| **Platform & compiler matrix** | Eigen, Highway, xsimd, xtensor, and Kokkos all test and support Linux, macOS (AppleClang), and Windows (MSVC) across multiple architectures. | Explicitly Linux-only; macOS/AppleClang and Windows/MSVC are unsupported and unverified (`docs/Setup.md:45`). |
| **Packaging & distribution** | Eigen: vcpkg, Conan, Spack, conda-forge, CMake. xsimd: conda-forge, Spack, Conan, vcpkg, CMake. xtensor: conda-forge, Spack, CMake. Highway: vcpkg, Bazel, CMake (plus versioned GitHub Releases). | CMake `FetchContent` / `add_subdirectory` / `find_package(keisan)` only (`CMakeLists.txt:265-335`, `docs/Setup.md:5-34`). Not published in vcpkg, ConanCenter, Spack, conda-forge, or Bazel Central Registry. `docs/Setup.md:12` also uses unpinned `GIT_TAG master`, and `CMakeLists.txt:7` remains at `VERSION 1.0.0` (see companion note). |
| **Benchmarking methodology** | *(Context note)* Mature peers compare against reference BLAS/LAPACK/peer baselines and track hardware counters/roofline. | `regression_bench` has strong sanity checks (`MUTATION=OK`, `IMPOSSIBLE_COUNT=0`, `FLOOR_FAIL_COUNT=0`, spread, CSV history + HTML dashboard in `docs/Benchmarks.md:18-41`), though it does not yet include peer head-to-head baselines (e.g., Eigen / OpenBLAS) in the automated dashboard. |
| **Docs & contributor tooling** | Detailed in companion note (`docs/research/user-and-maintainer-friendliness.md`). | Strong verification stack (`verification/`), but uneven module docs and missing `CONTRIBUTING.md`/templates. |

**Sources:**
- Eigen: `https://libeigen.gitlab.io/eigen/docs/`, `https://spack.io`
- Kokkos: `https://github.com/kokkos/kokkos`, `https://kokkos.github.io/kokkos-core-wiki/`
- deal.II GPU: `https://www.dealii.org/current/doxygen/deal.II/step_64.html`, `https://www.dealii.org/current/doxygen/deal.II/namespacePortable.html`
- Packaging: `https://vcpkg.io` (`highway`, `xsimd`), `https://conan.io` (`xsimd`), `https://spack.io` (`eigen`, `xsimd`, `xtensor`), `https://xsimd.readthedocs.io/en/latest/`, `https://xtensor.readthedocs.io/en/latest/`
- C++ standards: `std::simd` (P1928, C++26) and `std::mdspan` (P0009, C++23)

---

## 4. Intentional Scope Trade-Offs vs. Genuine Actionable Gaps

Not every difference above is a flaw. Comparing against massive multi-decade frameworks like PETSc, deal.II, or Eigen requires separating **deliberate design identity** from **real missed opportunities**.

### A. Intentional Scope Trade-Offs (Do NOT copy blindly)
| Peer Feature | Why `keisanpp` Intentionally Differs |
|---|---|
| External BLAS/LAPACK/SuiteSparse/METIS dependencies (`xtensor-blas`, Eigen `CholmodSupport`, PETSc) | `keisanpp` is intentionally zero-external-dependency, header-only, and suitable for embedded/HPC embedding without link-time dependency sprawl. |
| Full MPI-distributed meshes, matrices, and AMG hierarchies (deal.II, PETSc) | Out of scope for a single-node vector/tensor/DG kernel library; MPI orchestration belongs in the caller or a higher-level solver framework. |
| Heavyweight runtime-selected solver/preconditioner registries (PETSc `KSP`/`PC`) | Conflicts with `keisanpp`'s zero-allocation, compile-time monomorphized hot loops and formal-verification tractability. |
| Dynamic slack-space sparse insertion (`Eigen::SparseMatrix` pre-compression) | `keisanpp` keeps `CsrMatrix` immutable/compact for predictable cache behavior and formal CSR-invariant proofs (`SparseKrylov`, SeaHorn `sparse`). |
| Full Kokkos-style multi-backend GPU runtime (`CUDA`/`HIP`/`SYCL` execution+memory spaces) | Turning `keisanpp` into Kokkos would explode code size, build complexity, and verification surface; thin `KEISAN_HOST_DEVICE` compatibility is a defensible boundary unless GPU execution becomes a first-class goal. |
| Mandatory runtime multi-target dispatch across all kernels (Highway `foreach_target.h`) | Multi-target TU re-inclusion complicates header-only integration, ODR, macro-matrix testing, and formal IR proofs (SeaHorn/Alive2). If added, it must be **opt-in** and narrow. |

### B. Genuine Actionable Gaps (Adoptable *Without* Sacrificing Philosophy)
1. **SIMD transcendentals (`exp`, `log`, `sin`, `cos`, `tanh`, etc.):** Zero deps, zero alloc, header-only, and keeps fused DG/physics expressions fully vectorized instead of collapsing to scalar.
2. **x86 SIMD deinterleave/interleave for `std::complex`:** Pure register-shuffle replacement for the stack-buffer scalar loop in `kcore.hpp:64-95`.
3. **Vectorized `norm_l2` first pass, vectorized `NeumaierAcc`, and lifting `MAX_OMP_THREADS = 128`:** Preserves exact semantics and zero-alloc guarantees while removing real performance/scalability bottlenecks.
4. **Matrix-free `PreconditionChebyshev` + concept-based `LinearOperator` Krylov overloads:** Zero-alloc, zero-dep, directly multiplies the value of `ktensor::contract_axis` and DG workflows.
5. **Transposed `spmv` (`A^T x`) and basic SIMD/unrolled CSR `spmv`:** Small, self-contained additions that unlock normal equations, adjoints, and better sparse throughput.
6. **Parallel graph coloring helper (lightweight greedy coloring):** Small standalone utility enabling race-free parallel `scatter_add` / DG assembly without TBB.
7. **Header modularization & diagnostic preservation:** Splitting 3k-line headers into smaller internal files and fixing message loss under `KEISAN_NO_EXCEPTIONS` / `KEISAN_THROW_BAD_ALLOC` improves compile time and debuggability with zero runtime cost.
8. **Optional dense small/medium GEMM micro-kernel & N-D view/extent polish:** Cache-blocked micro-kernel for `matmat` fills an obvious gap between `matvec` and `contract_axis`, without pulling in BLAS.
9. **Packaging & reproducible releases:** Publishing to vcpkg/Conan/Spack and fixing `PROJECT_VERSION` drift (see companion note) removes adoption friction at near-zero code cost.
10. **Optional peer baseline benchmarks:** Adding Eigen 5.0 comparisons to benchmark scripts (already fetched for `KEISAN_BUILD_EIGEN_TESTS` in `cmake/Eigen.cmake`) prevents blind spots.

---

## 5. Prioritized Adoption Roadmap (P0 / P1 / P2)

Every item below preserves `keisanpp`'s header-only, zero-external-dependency, zero-allocation hot-loop contract and can be covered by the existing Eigen/MPFR differential oracle and formal assurance gates.

### P0 — High Leverage, Low/Medium Effort, Zero Philosophy Drift

| # | Improvement | Peer Inspiration | Effort | Trade-offs & Verification |
|---|---|---|---|---|
| **P0-1** | **SIMD transcendental math kernels** for `float`/`double` (`exp`, `log`, `sin`, `cos`, `tanh`, `expm1`, `log1p`) in `ksimd.hpp` (or new `ksimd_math.hpp`), opting in via `unary_op_supports_simd` in `kcore.hpp`. | Highway `hwy/contrib/math/math-inl.h`, xsimd math batch | Medium | Polynomial/range-reduction accuracy must be validated against 256-bit MPFR & Eigen oracle (explicit ULP bound documented). Keeps fused physics loops vectorized. |
| **P0-2** | **x86 register-shuffle `loadu`/`storeu` for `SimdVec<std::complex<T>>`** (SSE2/AVX/AVX-512) replacing stack-buffer loops in `kcore.hpp:64-95`, plus intrinsic `first_true_lane` on NEON. | xsimd complex batch | Low | Verify via Alive2 + Eigen complex tests; eliminates store-to-load forwarding stalls on complex expressions. |
| **P0-3** | **Fix `norm_l2` scalar first pass** by reusing `detail::reduce_engine<ResType, detail::ReduceMaxNan<ResType>>` (single-threaded path) instead of the raw scalar loop (`kreduce.hpp:933-945`). | Eigen `stableNorm()` | Low | Zero API change; immediate SIMD speedup for default `norm_l2` while keeping exact overflow/underflow scaling. Re-run `norm_l2_extreme_scales`. |
| **P0-4** | **Preserve fatal diagnostic messages** under `KEISAN_NO_EXCEPTIONS` (emit message via non-allocating path before `std::abort()`) and stop discarding `msg` in `KEISAN_THROW_BAD_ALLOC` (`ksimd.hpp:132-138`); add customizable hook macro analogous to `eigen_assert`. | Eigen `eigen_assert` | Low | Must stay strictly allocation-free under `KEISAN_STRICT_ZERO_MALLOC` (also tracked in `docs/research/user-and-maintainer-friendliness.md` P1-1). |

### P1 — Architectural Depth & Performance Parity

| # | Improvement | Peer Inspiration | Effort | Trade-offs & Verification |
|---|---|---|---|---|
| **P1-1** | **Concept-based `LinearOperator` + matrix-free `PreconditionChebyshev` smoother** in `sparse.hpp`, letting `cg_solve`/`gmres_solve`/`bicgstab_solve` accept any callable `(x, y)` operator (e.g., `contract_axis` DG operators) with zero CSR storage. | deal.II `LinearOperator` & `PreconditionChebyshev` | Medium | Additive overloads (keep existing `CsrMatrixView` APIs). Requires documenting eigenvalue-estimate inputs and reusing `WorkspaceArena`/scratch spans. |
| **P1-2** | **Vectorized `NeumaierAcc` + lift `MAX_OMP_THREADS = 128`** in `kreduce.hpp:517-524, 612, 650` (lane-wise SIMD Neumaier with tree merge + dynamic/caller-scratch fallback or larger chunked reduction for >128 threads). | Eigen / Highway `contrib/dot` | Medium | Must re-run FPTaylor/MPFR round-off bounds and verify `REPRODUCIBLE` bit-identity invariants; avoid heap allocation under `KEISAN_STRICT_ZERO_MALLOC`. |
| **P1-3** | **Split monolithic headers** (`kcore.hpp`, `ktensor.hpp`, `sparse.hpp`) into focused internal sub-headers under `include/keisan/detail/` while keeping existing public `#include` entry points unchanged. | Eigen / xtensor / Highway header layout | Medium | Improves incremental compile times, code reviewability, and selective inclusion (e.g., `views.hpp` not dragging all of `ktensor.hpp`). Verify `check_api_inventory.py` and macro matrix. |
| **P1-4** | **Transposed CSR `spmv_transposed` (`y = A^T x`) and `CsrMatrix` CSC view/helper** (plus optional basic SIMD/unrolled row reduction for wide rows). | Eigen `SparseMatrix` (`RowMajor`+`ColMajor`) | Low–Med | Transposed CSR `spmv` is tiny and avoids storing a duplicate matrix (note: parallel `A^T x` needs coloring or thread-private buffers). Verify against Eigen `A.transpose() * x`. |
| **P1-5** | **Lightweight greedy graph coloring utility** for conflict-free parallel `scatter_add` / DG element assembly. | deal.II `GraphColoring` | Medium | Deterministic coloring enables race-free OpenMP `scatter_add` with zero atomics. Verify with Clang TSan + zero-malloc guard. |
| **P1-6** | **Cache-blocked dense `gemm` (`matmat`) micro-kernel** and **explicit `noalias` wrapper** — *(updated 2026-12-28: both shipped in `gemm/` and §3.2 #64/#66)*. | Eigen `GEBP` & `.noalias()` | High | Done for single-node zero-dep GEMM and unified `keisan::noalias(dst)`. |

### P2 — Portability, Ecosystem & Long-Term Strategic Options

| # | Improvement | Peer Inspiration | Effort | Trade-offs & Verification |
|---|---|---|---|---|
| **P2-1** | **Opt-in runtime CPU dispatch layer** (single translation unit or opt-in macro wrapping key hot kernels like `spmv`, `matvec`, `contract_axis`, `dot`). | Highway `HWY_DYNAMIC_DISPATCH`, xsimd `xsimd::dispatch` | High | Keep opt-in so default header-only/formal-verification path stays simple; high binary-portability win for redistributable wheels/binaries. |
| **P2-2** | **Integer SIMD + scalable ISA backends (Arm SVE / RISC-V RVV)** or track GCC/LLVM C++26 `std::simd` maturity for SVE/RVV while eliminating stack-buffer fallbacks in `ksimd.hpp:279-366`. | Highway `ScalableTag`, xsimd SVE/RVV | High | Requires QEMU/hardware CI runners (like existing AVX-512F QEMU nightly). |
| **P2-3** | **Non-unit-stride general N-D view interop** — *(updated 2026-12-28: shipped in §3.2 #63/#65 via `TensorViewND<T, Rank>` / `DynTensorView<T>`, strided ops, and bidirectional C++23 `std::mdspan` interop; `MatrixView` retains unit-stride fast path)*. | xtensor `xstrided_view`, `std::mdspan` | Medium | Done; `FixedTensor` and row-padding containers remain intentionally deferred per ADR 0003. |
| **P2-4** | **Optional peer benchmark comparison mode** (head-to-head Eigen 5.0 timings alongside `regression_bench`, guarded by `-DKEISAN_BUILD_EIGEN_TESTS=ON` or a dedicated flag). | Standard HPC benchmarking practice | Low | Already have `cmake/Eigen.cmake`; exposes real relative gaps immediately without adding runtime dependencies. |
| **P2-5** | **Package manager distribution & platform CI expansion** (vcpkg port, Conan recipe, Spack package, versioned GitHub Releases matching `CMakeLists.txt:7`; evaluate macOS/ARM64 AppleClang & Windows/MSVC CI). | Eigen, Highway, xsimd, xtensor | Medium | Major ecosystem adoption boost; macOS/MSVC require fixing platform-specific `#if` paths and maintaining CI runners. |

---

## 6. Summary Decision Matrix

```text
Keep `keisanpp`'s strengths:
  - Header-only, zero external deps, zero-malloc hot loops
  - Explicit allocation / aliasing / non-finite / singular contracts
  - Seam-aligned formal assurance (SeaHorn, Lean 4, Alive2, FPTaylor, MPFR, Eigen oracle)

Borrow directly from peers:
  - From Highway : contrib/math polynomial transcendentals, dot optimizations, opt-in dispatch
  - From xsimd   : register-shuffle complex SIMD, full math surface, packaging breadth
  - From Eigen   : vectorized stableNorm, customizable assert hook, .noalias(), GEBP GEMM, spmv_t
  - From xtensor : fine-grained headers, arbitrary-rank strided views, adaptors
  - From deal.II : PreconditionChebyshev, LinearOperator concept, graph-colored parallel scatter
```

---

## 7. Sources & Citations

### `keisanpp` Repository Evidence (inspected 2026-12-22)
- `README.md:12-16, 53-89`
- `CMakeLists.txt:7, 71-125, 265-335`
- `include/keisan/keisan.hpp:1-44`
- `include/keisan/ksimd.hpp:29-44, 69-94, 132-138, 165-191, 239-409, 631-653, 882-905, 1143-1153, 1383-1393, 1517-1571`
- `include/keisan/kmem.hpp:97`
- `include/keisan/kcore.hpp:31-104, 365, 510-596, 616-1070, 1198, 1311-1370, 1408-1436, 1544, 1756`
- `include/keisan/kreduce.hpp:24-28, 35-68, 465-524, 612-676, 721-740, 933-945, 1375-1391`
- `include/keisan/ktensor.hpp:122-345, 797-880, 972, 1152, 2505-3240`
- `include/keisan/views.hpp:10-18, 348-393, 658`
- `include/keisan/sparse.hpp:212-450, 518-539, 565-1456`
- `tests/sycl_test.cpp` (256 lines)
- `docs/Benchmarks.md:18-53`
- `docs/Setup.md:5-45`
- `docs/Verification.md:187, 191-214`
- `docs/research/user-and-maintainer-friendliness.md`

### Primary-Source Peer Library References (accessed 2026-12-22)
- **Eigen (5.0+):**
  - Documentation index: https://libeigen.gitlab.io/eigen/docs/ (covering `TopicLazyEvaluation`, `TopicWritingEfficientProductExpression`, `TutorialSparse`, `SparseLU`, `SimplicialLDLT`, `CholmodSupport`, `UmfPackSupport`, `AMDOrdering`, `COLAMDOrdering`, `MetisOrdering`, `TriangularView`, `SelfAdjointView`, `DiagonalMatrix`, `stableNorm`, `blueNorm`, `eigen_assert`)
  - Source repository & 5.0 release notes: https://gitlab.com/libeigen/eigen (`Eigen/src/Core/CoreEvaluators.h`, `Eigen/src/Core/products/GeneralBlockPanelKernel.h`, `unsupported/Eigen/CXX11/Tensor`)
- **Google Highway:**
  - Repository: https://github.com/google/highway
  - Quick reference: https://github.com/google/highway/blob/master/g3doc/quick_reference.md
  - Multi-target dispatch: https://github.com/google/highway/blob/master/hwy/foreach_target.h
  - Vector math: https://github.com/google/highway/blob/master/hwy/contrib/math/math-inl.h
  - Dot products: https://github.com/google/highway/blob/master/hwy/contrib/dot/dot-inl.h
  - Releases: https://github.com/google/highway/releases
- **xsimd:**
  - Official docs: https://xsimd.readthedocs.io/en/latest/ (architecture dispatch `xsimd::dispatch`, complex batches `batch<std::complex<T>, A>`, math functions, supported ISAs, installation)
  - Source repository: https://github.com/xtensor-stack/xsimd
- **xtensor ecosystem:**
  - `xtensor`: https://github.com/xtensor-stack/xtensor
  - Documentation: https://xtensor.readthedocs.io/en/latest/ (`xstrided_view`, `xadapt`, `xtensor_fixed`, `broadcast`, `XTENSOR_USE_XSIMD`)
  - `xtensor-python`: https://github.com/xtensor-stack/xtensor-python
  - `xtensor-blas`: https://github.com/xtensor-stack/xtensor-blas
- **deal.II:**
  - Tutorial `step-37` (matrix-free GMG): https://www.dealii.org/current/doxygen/deal.II/step_37.html
  - Tutorial `step-48` (matrix-free explicit): https://www.dealii.org/current/doxygen/deal.II/step_48.html
  - Tutorial `step-64` (Kokkos/GPU `Portable::MatrixFree`): https://www.dealii.org/current/doxygen/deal.II/step_64.html
  - Tutorial `step-67` (high-order matrix-free DG): https://www.dealii.org/current/doxygen/deal.II/step_67.html
  - Tutorial `step-75` (hybrid p-multigrid): https://www.dealii.org/current/doxygen/deal.II/step_75.html
  - `PreconditionChebyshev`: https://www.dealii.org/current/doxygen/deal.II/classPreconditionChebyshev.html
  - `Portable::MatrixFree` namespace: https://www.dealii.org/current/doxygen/deal.II/namespacePortable.html
  - `GraphColoring` namespace: https://www.dealii.org/current/doxygen/deal.II/namespaceGraphColoring.html
- **Targeted Peers & Packaging:**
  - Blaze: https://bitbucket.org/blaze-lib/blaze (`blaze/config/Alignment.h`, `blaze/config/Padding.h`)
  - Kokkos: https://github.com/kokkos/kokkos and https://kokkos.github.io/kokkos-core-wiki/
  - PETSc: https://petsc.org/
  - Packaging registries referenced: https://vcpkg.io (`highway`, `xsimd`), https://conan.io (`xsimd`), https://spack.io (`eigen`, `xsimd`, `xtensor`)
