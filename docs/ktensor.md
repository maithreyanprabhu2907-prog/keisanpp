> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · **🟧 ktensor** · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# 🟧 `ktensor` — Matrices, Tensors & Batched Solvers

Dense matrix-vector products, 3D grid contractions, batched small-system solvers, and index transforms.

| Name | What it does |
|---|---|
| [`matvec` / `matvec_transposed`](#matvec--matvec_transposed) | Dynamic-size matrix-vector multiply |
| [`matvec_static` / `matvec_transposed_static`](#matvec_static--matvec_transposed_static) | Compile-time-size matrix-vector multiply |
| [`contract_axis`](#contract_axis) | Square 3D contraction along X, Y, or Z |
| [`contract_axis_rectangular`](#contract_axis_rectangular) | Rectangular 3D contraction |
| [`contract_axis_batched`](#contract_axis_batched) | 3D contraction across a batch |
| [`contract_nd`](#contract_nd) | Arbitrary-rank N-D tensor contraction (uses promoted `TensorViewND`/`DynTensorView`) |
| [`solve_batched_soa`](#solve_batched_soa) | Solve many small systems at once |
| [`lu_factor_batched_soa` / `lu_solve_batched_soa`](#lu_factor_batched_soa--lu_solve_batched_soa) | Factor once, solve many |
| [`gather` / `scatter_add`](#gather--scatter_add) | Indexed copy and accumulation |
| [`broadcast_multiply`](#broadcast_multiply) | In-place scalar multiply |
| [`transpose_aos_to_soa` / `transpose_soa_to_aos`](#transpose_aos_to_soa--transpose_soa_to_aos) | Switch between interleaved and grouped layout |

---

## `matvec` / `matvec_transposed`

`matvec(matrix, x, y, rows, cols)` computes `y = A * x`; `matvec_transposed` computes `y = A^T * x`. Both accept raw pointers, `std::span`, or a scratch `std::span`/`WorkspaceArena` for the aliased in-place case (`y == x`). Zero-dimension shapes are no-ops.

## `matvec_static` / `matvec_transposed_static`

`matvec_static<Rows, Cols>(A, x, y)` and `matvec_transposed_static<Rows, Cols>(A, x, y)` take the matrix shape as template parameters so the loop is fully unrolled or SIMD-shaped at compile time.

## `contract_axis`

`contract_axis<Axis, Out>(D, in, out, nx, ny, nz)` applies the small matrix `D` along one axis of an `nx * ny * nz` grid. `Axis::X`, `Axis::Y`, and `Axis::Z` are supported, including the aliased in-place case with scratch.

## `contract_axis_rectangular`

`contract_axis_rectangular<Axis, Out, In>(D, in, out, nx, ny, nz)` is the rectangular form, for example `4 -> 6` points along the contracted axis.

## `contract_axis_batched`

`contract_axis_batched<Axis, ...>(D, in, out, nx, ny, nz, batch)` runs the contraction over `batch` tensors. Both flat-buffer and `std::span<TensorView3D>` overloads exist.

## `contract_nd`

`contract_nd(A, axes_A, B, axes_B, C [, scratch | arena] [, opts])` contracts arbitrary-rank `TensorViewND` and `DynTensorView` views (canonically defined in [`include/keisan/views/tensor_view_nd.hpp`](../include/keisan/views/tensor_view_nd.hpp) and re-exported by `contract_nd.hpp`). Features zero-copy GEMM lowering for disjoint matricizable operands, axis coalescing, contiguous inner-axis packing, `ContractNdOptions{max_threads, conj_a, conj_b}` for complex conjugation and OpenMP parallel GEMM lowering, and `keisan::noalias(C)`.

## `solve_batched_soa`

`solve_batched_soa<N>(A, b, x, count)` solves `count` systems of size `N x N` with SIMD across the batch (`1 <= N <= 32`). For arbitrary runtime `N`, use `SoaDynamicBatchView<T>`, `SoaDynamicLuWorkspace<T, PivotIndexT>`, `batched_soa_{solve,lu_factor,lu_solve}_scratch_size<T>(n)`, and the runtime-`N` `try_solve_batched_soa` / `try_lu_factor_batched_soa` / `try_lu_solve_batched_soa` overloads (no `N <= 32` ceiling). The `try_` forms return `BatchSolveResult{ok, failed_batch_index}` instead of throwing on a singular or non-finite element and leave failed lanes untouched.

## `lu_factor_batched_soa` / `lu_solve_batched_soa`

`lu_factor_batched_soa<N>(A, lu, piv, count)` factors the batch once; `lu_solve_batched_soa<N>(lu, piv, b, x, count)` reuses the factors for multiple right-hand sides. `SoaLuWorkspace<N, T, PivotIndexT>::required_bytes` sizes the workspace, and the `try_` factor form reports the failing batch index.

## `gather` / `scatter_add`

`gather(dst, src, indices, count)` copies indexed elements; `scatter_add(dst, src, indices, count)` adds into indexed positions. Span overloads accept an optional scratch buffer for the aliased in-place case, and a conflict-free atomic-free OpenMP parallel overload accepts a `matrix_free::ColorPartitionView`.

## `broadcast_multiply`

`broadcast_multiply(data, count, factor)` multiplies every element in place by a scalar.

## `transpose_aos_to_soa` / `transpose_soa_to_aos`

`transpose_aos_to_soa(src, dst, elems, comps)` converts interleaved `[e][c]` data to grouped `[c][e]`; `transpose_soa_to_aos` reverses it. Mixed input/output scalar types are supported.

---

## Validation and Preconditions

`SoaBatchView(T*, batch_size)` and `SoaBatchView(T*, batch_size, component_stride)` validate setup when `KEISAN_NO_CHECKS` is not defined: they throw `std::invalid_argument` if `data == nullptr` when `batch_size > 0 && Components > 0`, or if `component_stride < batch_size` when `batch_size > 0` (or abort under `KEISAN_NO_EXCEPTIONS`). These checks do not depend on `NDEBUG`. Defining `KEISAN_NO_CHECKS` disables them. The checked constructors are not `noexcept`; `operator[]` and `component()` remain `noexcept` precondition-only accessors (`comp < Components` is a debug-only `assert`).

`SoaBatchView(std::span<T>)` is checked under the same rule: it throws `std::invalid_argument` on a too-small span and `std::length_error` on overflow, regardless of `NDEBUG`.

## Pointer-Free Batched SoA (`SoaBatchView` & `SoaLuWorkspace`)

Avoid building `N*N` / `N` raw-pointer tables by passing `SoaBatchView<T, Components>` and `SoaLuWorkspace<N, T, PivotIndexT>` directly:

```cpp
keisan::SoaBatchView<const double, N * N> A_view(std::span<const double>(A_buf), batch_size);
keisan::SoaBatchView<const double, N> b_view(std::span<const double>(b_buf), batch_size);
keisan::SoaBatchView<double, N> x_view(std::span<double>(x_buf), batch_size);
keisan::solve_batched_soa<N>(A_view, b_view, x_view);
```
