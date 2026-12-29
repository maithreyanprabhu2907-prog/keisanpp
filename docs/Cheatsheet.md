> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · **Cheatsheet** · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🧱 gemm](gemm.md) · [🧩 matrix_free](matrix_free.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# `keisan++` Cheatsheet

> Every public function and type in one place. Click any name to see examples.

---

## 🟦 [`kcore`](kcore.md) — Vector Math & Assignment

| Name | Usage | What it does |
|---|---|---|
| [`assign`](kcore.md#assign) | `assign(dst, expr)` | Compute `expr` into `dst` in one loop (no expression temps; arena for overlap scratch) |
| [`assign_into`](kcore.md#assign_into) | `assign_into(ptr, n, expr)` | Compute `expr` into a raw pointer (SYCL GPU safe; runtime only) |
| [`assign_stream`](kcore.md#assign_stream) | `assign_stream(dst, expr)` | Write huge arrays straight to RAM (skips CPU cache) |
| [`assign_parallel`](kcore.md#assign_parallel) | `assign_parallel(dst, expr)` | Multi-threaded `assign` using OpenMP |
| [`noalias`](kcore.md#noalias--evaluator_traits) | `noalias(dst) <<= expr` | Disjoint-destination proxy (skips overlap detection; debug-asserts disjointness) |
| [`evaluator_traits`](kcore.md#noalias--evaluator_traits) | `evaluator_traits<Expr>` | Compile-time contiguity, stride, alignment, cost, and unroll hints |
| [`<<=`, `+=`, `-=`, `*=`, `/=`](kcore.md#compound-assignment) | `dst <<= expr`, `dst += expr` | Assign or update a vector, span, `StridedSpan`, or array in place |
| [`+`, `-`, `*`, `/`](kcore.md#arithmetic-operators) | `a + b * c` | Combine vectors and numbers without creating temps |
| [`fma`](kcore.md#fma) | `fma(a, b, c)` | Compute `a * b + c` in one step |
| [`clamp`](kcore.md#clamp) | `clamp(v, lo, hi)` | Clamp every element between `lo` and `hi` |
| [`abs`, `sqrt`, `sin`, `cos`, `tan`, `tanh`, `exp`, `expm1`, `log`, `log1p`, `pow`, `atan2`, `copysign`](kcore.md#elementwise-math) | `sqrt(v)`, `atan2(y, x)` | Elementwise math functions |

---

## 🟩 [`kmem`](kmem.md) — Memory & Views

| Name | Usage | What it does |
|---|---|---|
| [`aligned_allocator`](kmem.md#aligned_allocator--aligned_vector) | `aligned_allocator<T, 64>` | 64-byte aligned C++ allocator |
| [`aligned_vector`](kmem.md#aligned_allocator--aligned_vector) | `aligned_vector<double>` | `std::vector` aligned to 64 bytes for fast SIMD |
| [`StridedSpan`](kmem.md#stridedspan) | `StridedSpan(ptr, n, stride)` | View every `stride`-th element without copying (supports `<<=`, `+=`, `begin`/`end`, `subspan`) |
| [`MatrixView`](views.md#types) | `MatrixView<double>(ptr, rows, cols)` | Non-owning row-major 2D view (`row`, `col`, `subview`, optional `std::mdspan`) |
| [`TensorView3D`](views.md#types) | `TensorView3D<double>(ptr, nx, ny, nz)` | Non-owning 3D x-fastest/z-slowest tensor view |
| [`WorkspaceArena`](kmem.md#workspacearena) | `WorkspaceArena(bytes)` | Fast scratchpad memory; `allocate<T>(n)` and `reset()` |

---

## 🟨 [`kreduce`](kreduce.md) — Sums, Dots & Norms

| Name | Usage | What it does |
|---|---|---|
| [`ReductionPolicy`](kreduce.md#reductionpolicy) | `FAST` / `REPRODUCIBLE` | Choose max speed or bit-identical floating-point order |
| [`sum`](kreduce.md#sum) | `sum(expr, policy)` | Sum all elements (`sum_reproducible`, `sum_parallel`, `sum_deterministic`) |
| [`dot` / `dot_conj`](kreduce.md#dot) | `dot(a, b, policy)` / `dot_conj(a, b)` | Dot product and conjugate dot product (preferred over `u \| v`: `\|` conjugates its left operand and has lower precedence than `+ - * /`) |
| [`norm_l2` / `norm_l2_squared`](kreduce.md#norms) | `norm_l2(expr)` / `norm_l2_squared(expr)` | Euclidean length ($\|x\|_2$) and squared length (`norm` alias kept) |
| [`norm_l1` / `norm_inf`](kreduce.md#norms) | `norm_l1(expr)` / `norm_inf(expr)` | Sum of `|x|` and max `|x|` (`NaN`-safe) |
| [`reduce_min` / `reduce_max`](kreduce.md#reduce_min--reduce_max) | `reduce_min(expr)` / `reduce_max(expr)` | Smallest / largest element |

---

## 🟧 [`ktensor`](ktensor.md) — Matrices, Tensors & Batched Solvers

| Name | Usage | What it does |
|---|---|---|
| [`matvec` / `matvec_transposed`](ktensor.md#matvec--matvec_transposed) | `matvec(A, x, y, rows, cols)` | Multiply matrix `A` (or `A^T`) by vector `x` |
| [`matvec_static` / `matvec_transposed_static`](ktensor.md#matvec_static--matvec_transposed_static) | `matvec_static<R, C>(A, x, y)` | Same, with size known at compile time for extra speed |
| [`contract_axis`](ktensor.md#contract_axis) | `contract_axis<Axis, N>(D, in, out, nx, ny, nz)` | 3D grid contraction along X, Y, or Z |
| [`contract_axis_rectangular`](ktensor.md#contract_axis_rectangular) | `contract_axis_rectangular<Axis, Out, In>(...)` | Rectangular 3D grid contraction (e.g. $4 \to 6$ points) |
| [`contract_axis_batched`](ktensor.md#contract_axis_batched) | `contract_axis_batched<Axis, ...>(..., batch)` | Run 3D contraction across `batch` elements |
| [`solve_batched_soa` / `try_solve_batched_soa`](ktensor.md#solve_batched_soa) | `solve_batched_soa<N>(A, b, x, count)` | Solve `count` small $N\times N$ linear systems at once (`1 <= N <= 32`, SIMD across batch) |
| [`lu_factor_batched_soa` / `try_lu_factor_batched_soa`](ktensor.md#lu_factor_batched_soa--lu_solve_batched_soa) | `lu_factor_batched_soa<N>(A, lu, piv, count)` | Factor `count` $N\times N$ matrices once for reuse (`BatchSolveResult` on `try_*`) |
| [`lu_solve_batched_soa`](ktensor.md#lu_factor_batched_soa--lu_solve_batched_soa) | `lu_solve_batched_soa<N>(lu, piv, b, x, count)` | Solve using pre-factored `lu` and `piv` |
| [`CsrMatrix` / `CsrMatrixView` / `spmv`](sparse.md#csr-storage--spmv) | `spmv(A_csr, x, y)` | CSR sparse matrix-vector multiply with explicit scratch/alias contracts (OpenMP-enabled) |
| [`JacobiPreconditioner` / `BlockJacobiPreconditioner` / `Ilu0Preconditioner`](sparse.md#preconditioners) | `JacobiPreconditioner(A_csr)` | Preconditioners with zero-allocation `apply`; setup allocates persistent state and exposes `status()` / failure counters |
| [`cg_solve` / `gmres_solve` / `bicgstab_solve`](sparse.md#scoped-allocation-krylov-solvers) | `cg_solve(A, b, x, ...)` | Krylov solvers using caller scratch or `WorkspaceArena`, returning `KrylovResult` with `KrylovStatus` |
| [`gather` / `scatter_add`](ktensor.md#gather--scatter_add) | `gather(dst, src, idx)` / `scatter_add(dst, src, idx)` | Copy from / add into indexed positions (`dst, src, indices, count`) |
| [`broadcast_multiply`](ktensor.md#broadcast_multiply) | `broadcast_multiply(data, n, factor)` | Multiply every element in place by `factor` |
| [`transpose_aos_to_soa` / `transpose_soa_to_aos`](ktensor.md#transpose_aos_to_soa--transpose_soa_to_aos) | `transpose_*(src, dst, elems, comps)` | Switch between interleaved (`[e][c]`) and grouped (`[c][e]`) data |

---

## 👁️ [`views`](views.md) — Non-Owning Views

| Name | Usage | What it does |
|---|---|---|
| [`MatrixView`](views.md#types) | `MatrixView<T>(ptr, rows, cols)` | Row-major 2D view with optional static extents, `view_as_nd()`, and `std::mdspan` interop |
| [`TensorView3D`](views.md#types) | `TensorView3D<T>(ptr, nx, ny, nz)` | X-fastest, Z-slowest 3D view with `view_as_nd()` |
| [`TensorViewND` / `DynTensorView`](views.md#types) | `TensorViewND<T, R>(...)` | Canonical arbitrary-rank views with `slice`, `reverse`, `permute`, `transpose`, `reshape`, `squeeze`, `unsqueeze`, and `std::mdspan` interop |
| [`broadcast_to` / lazy N-D exprs](views.md#strided-n-d-view-ops--lazy-broadcasting-viewstensor_view_ndhpp-viewsnd_exprhpp) | `broadcast_to(v, shape)` / `dst <<= a + b` | NumPy-rule lazy broadcasting AST over `TensorViewND` (`TriviallyCopyable`, zero alloc) |
| [`DiagonalView`](views.md#structured-matrix-views) | `DiagonalView<T>(span)` | Non-owning diagonal view: `matvec`, `diagonal_solve`, `diagonal_left_scale`, `diagonal_right_scale`, `to_dense` |
| [`TriangularView`](views.md#structured-matrix-views) | `TriangularView<M, Mode>(mat)` | Non-owning triangular view (`Lower`/`Upper`/`UnitLower`/`UnitUpper`): `matvec`, `triangular_solve`, copy/scale, `triangular_product`, `to_dense` |
| [`SelfAdjointView`](views.md#structured-matrix-views) | `SelfAdjointView<M, UpLo, Herm>(mat)` | Non-owning symmetric/Hermitian view: `matvec`, `self_adjoint_product`, `to_dense` |
| [`StructuredSolveStatus`](views.md#types) | `ok` / `singular` / `non_finite` | Explicit status returned by `diagonal_solve` and `triangular_solve` (output untouched on failure) |
| [`matvec` / `gemm` / `contract_axis` / `contract_nd`](views.md#operations) | `matvec(view, x, noalias(y))` | View overloads supporting strided subviews, scratch/arena, and `keisan::noalias(dst)` |

---

## 🧱 [`gemm`](gemm.md) — Cache-Blocked Level-3 BLAS GEMM

| Name | Usage | What it does |
|---|---|---|
| [`gemm`](gemm.md#api) | `gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc [, scratch \| arena, params])` | Cache-blocked GEBP GEMM with L1/L2/L3 panel packing and SIMD micro-kernels |
| [`GemmBlockParams` / `Transpose`](gemm.md#api) | `default_gemm_block_params<T>()` | Block geometry (`mr`, `nr`, `mc`, `kc`, `nc`) and `Transpose::{NoTrans, Trans}` |
| [`gemm_scratch_size`](gemm.md#api) | `gemm_scratch_size<T>(m, n, k, params)` | Computes exact packed-panel scratch elements needed for zero-alloc GEMM |

---

## 🧩 [`matrix_free`](matrix_free.md) — Mesh Cell/Face Scheduler

| Name | Usage | What it does |
|---|---|---|
| [`MeshCellConnectivity` / `InteriorFaceInfo` / `BoundaryFaceInfo`](matrix_free.md#types) | `mesh.dofs_of(cell)` | Cell-to-DoF and face connectivity descriptors |
| [`ColorPartition` / `ColorPartitionView`](matrix_free.md#coloring) | `build_cell_coloring(mesh, num_dofs)` | Exact conflict-free deterministic greedy coloring (`build_interior_face_coloring`, `build_boundary_face_coloring`, `color_entities_exact`) |
| [`EntityBatchView` / `gather_*_batch` / `scatter_add_*_batch`](matrix_free.md#cell--face-batching) | `gather_cell_batch(...)` | SoA cell and face-side batch gather / scatter-add helpers |
| [`cell_loop` / `interior_face_loop` / `boundary_face_loop` / `matrix_free_loop`](matrix_free.md#loops) | `matrix_free_loop(...)` | Conflict-free parallel cell and face-integral execution over color partitions |

---

## 🟪 [`ksimd`](ksimd.md) — Concepts, Types, Batch Math & Macros

| Name | Kind | What it does |
|---|---|---|
| [`SimdVec` integer lanes](ksimd.md#simd-integers-half-precision--complex) | Types | `int32_t`, `uint32_t`, `int64_t`, `uint64_t` (`simd/integers.hpp`) |
| [`float16_t` / `bfloat16_t`](ksimd.md#simd-integers-half-precision--complex) | Types / Functions | Storage types and `f32_to_f16`, `f16_to_f32`, `f32_to_bf16`, `bf16_to_f32` (`simd/half.hpp`) |
| [`SimdVec<std::complex<T>>`](ksimd.md#simd-integers-half-precision--complex) | Type / Helpers | `real`, `imag`, `conj`, `conj_mul`, `mag2`, `norm`, `abs`, `arg`, `fma`, `reduce_add` (`simd/complex.hpp`) |
| [Batch SIMD math](ksimd.md#batch-simd-math) | Functions | `exp`, `exp2`, `expm1`, `log`, `log2`, `log1p`, `pow`, `sin`, `cos`, `tan`, `sincos`, `asin`, `acos`, `atan`, `atan2`, `sinh`, `cosh`, `tanh`, `erf`, `erfc`, `lgamma`, `tgamma` |
| [`Scalar`](ksimd.md#concepts) | Concept | `float`, `double`, integers, or `std::complex` |
| [`NumericVector`](ksimd.md#concepts) | Concept | `vector`, `aligned_vector`, `span`, `array`, or `StridedSpan` |
| [`VectorExpression` / `VectorOperand`](ksimd.md#concepts) | Concepts | Math expressions and valid vector inputs |
| [`SyclCompatible` / `is_sycl_compatible_v`](ksimd.md#syclcompatible--real_of_t) | Concept / Trait | True if safe to pass into a SYCL GPU kernel |
| [`real_of_t`](ksimd.md#syclcompatible--real_of_t) | Type Trait | Gets `double` from `std::complex<double>` |
| [`KEISAN_NO_INTRINSICS`](ksimd.md#compile-time-macros) | Macro | Turn off SIMD; use plain portable loops |
| [`KEISAN_STRICT_ZERO_MALLOC`](ksimd.md#compile-time-macros) | Macro | Error instead of allocating if a buffer is too small |
| [`KEISAN_NO_EXCEPTIONS`](ksimd.md#compile-time-macros) | Macro | Abort instead of throwing exceptions |
| [`KEISAN_NO_CHECKS`](ksimd.md#compile-time-macros) | Macro | Disable documented precondition checks regardless of build type |
