> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · **🟧 ktensor** · [🟪 ksimd](ksimd.md) · [Benchmarks](Benchmarks.md)

# 🟧 `ktensor` — Matrices, Tensors & Batched Solvers

Small matrix-vector products, 3D grid contractions, batched $N \times N$ linear solvers, and gather/scatter helpers.

| Name | What it does |
|---|---|
| [`matvec` / `matvec_transposed`](#matvec--matvec_transposed) | Multiply matrix `A` (or `A^T`) by vector `x` |
| [`matvec_static` / `matvec_transposed_static`](#matvec_static--matvec_transposed_static) | Same, with size known at compile time |
| [`contract_axis`](#contract_axis) | 3D grid contraction along X, Y, or Z |
| [`contract_axis_rectangular`](#contract_axis_rectangular) | Rectangular 3D grid contraction (e.g. $4 \to 6$ points) |
| [`contract_axis_batched`](#contract_axis_batched) | Run 3D contraction across `batch_count` elements |
| [`solve_batched_soa`](#solve_batched_soa) | Solve `count` small $N\times N$ systems at once (`1 <= N <= 32`) |
| [`lu_factor_batched_soa` / `lu_solve_batched_soa`](#lu_factor_batched_soa--lu_solve_batched_soa) | Factor $N\times N$ matrices once, solve many right-hand sides |
| [`gather` / `scatter_add`](#gather--scatter_add) | Copy from / add into indexed positions |
| [`broadcast_multiply`](#broadcast_multiply) | Multiply every element in place by a scalar |
| [`transpose_aos_to_soa` / `transpose_soa_to_aos`](#transpose_aos_to_soa--transpose_soa_to_aos) | Switch between `[elem][comp]` and `[comp][elem]` layouts |

---

## `matvec` / `matvec_transposed`
```cpp
matvec(A, x, y, rows, cols);            // y = A * x
matvec_transposed(A, x, y, rows, cols); // y = A^T * x
```
Row-major matrix-vector multiply. Safe even if `y` overlaps `x` or `A`.

```cpp
keisan::matvec(D.data(), u.data(), du.data(), Np, Np);
```

---

## `matvec_static` / `matvec_transposed_static`
```cpp
matvec_static<Rows, Cols>(A, x, y);
matvec_transposed_static<Rows, Cols>(A, x, y);
```
Same as `matvec`, but the compiler knows `Rows` and `Cols` at compile time and can unroll the loops.

```cpp
keisan::matvec_static<20, 20>(D.data(), u.data(), du.data());
```

---

## `contract_axis`
```cpp
contract_axis<Axis::X | Y | Z, N = 0>(D, in, out, nx, ny, nz); // ptr or span
```
Applies a 1D matrix `D` along one axis (`X`, `Y`, or `Z`) of a 3D `(nx, ny, nz)` grid. Turning a 3D operator into three 1D steps drops cost from $O(N^6)$ to $O(N^4)$.

```cpp
keisan::contract_axis<keisan::Axis::X, N>(D.data(), in.data(), out.data(), N, N, N);
keisan::contract_axis<keisan::Axis::Y, N>(D.data(), out.data(), tmp.data(), N, N, N);
keisan::contract_axis<keisan::Axis::Z, N>(D.data(), tmp.data(), out.data(), N, N, N);
```

<details>
<summary>Notes</summary>

- `Axis::Y` and `Axis::Z` run unit-stride SIMD loops along the innermost axis.
- Pass compile-time `N` (optional) for extra unrolling.

</details>

---

## `contract_axis_rectangular`
```cpp
contract_axis_rectangular<Axis, OutDim = 0, InDim = 0>(D, in, out, out_dim, nx, ny, nz = 1);
```
Same as `contract_axis`, but `D` is rectangular (`out_dim × in_dim`) — useful for projecting from $N$ nodes to $Q$ quadrature points.

```cpp
keisan::contract_axis_rectangular<keisan::Axis::X, 6, 4>(P.data(), u.data(), uq.data(), 6, 4, 4, 4);
```

---

## `contract_axis_batched`
```cpp
contract_axis_batched<Axis, N = 0>(D, in, out, nx, ny, nz, batch_count);
// Also supports rectangular (8-arg) and std::span overloads
```
Runs `contract_axis` across `batch_count` elements in one call. Supports in-place square contraction (`in == out`).

```cpp
keisan::contract_axis_batched<keisan::Axis::Y, 4>(D, in, out, 4, 4, 4, num_elements);
```

---

## `solve_batched_soa`
```cpp
solve_batched_soa<N>(A_soa, b_soa, x_soa, num_elements); // 1 <= N <= 32
solve_batched_soa<4>(A_soa, b_soa, x_soa, num_elements);
```
Solves `num_elements` independent $N \times N$ linear systems at once. Data is grouped by entry (`A_soa[r*N + c][e]`), so SIMD lanes solve multiple elements in parallel.

```cpp
keisan::solve_batched_soa<3>(Ap.data(), bp.data(), xp.data(), num_elements);
```

<details>
<summary>Notes</summary>

- Supports in-place `x_soa == b_soa`.
- Uses partial pivoting and throws on singular or `NaN` matrices after the loop.

</details>

---

## `lu_factor_batched_soa` / `lu_solve_batched_soa`
```cpp
lu_factor_batched_soa<N>(A_soa, lu_soa, piv_soa, num_elements);
lu_solve_batched_soa<N>(lu_soa, piv_soa, b_soa, x_soa, num_elements);
```
Splits factorization and solve into two steps so you can factor once and solve multiple right-hand sides.

```cpp
keisan::lu_factor_batched_soa<4>(Ap, lup, pivp, num_elements);
keisan::lu_solve_batched_soa<4>(lup, pivp, bp1, xp1, num_elements);
keisan::lu_solve_batched_soa<4>(lup, pivp, bp2, xp2, num_elements);
```

<details>
<summary>Notes</summary>

- `N >= 1 && N <= 32` with SIMD vectorization across the batch dimension (and OpenMP parallelization across batch chunks).
- Supports in-place `lu_soa == A_soa` and `x_soa == b_soa`, row-equilibrated pivot checks, and non-throwing `try_solve_batched_soa` / `try_lu_factor_batched_soa` returning `BatchSolveResult`.

</details>

---

## `gather` / `scatter_add`
```cpp
gather(dst, src, indices, count);       // dst[i] = src[indices[i]]
scatter_add(dst, src, indices, count);  // dst[indices[i]] += src[i]
// Also accepts std::span overloads (plus optional scratch std::span)
```
Copy from or accumulate into indexed positions (e.g. volume-to-face flux maps).

```cpp
keisan::gather(face_u, vol_u, face_map, num_face_nodes);
keisan::scatter_add(rhs, flux, face_map, num_face_nodes);
```

---

## Sparse CSR & Krylov (`sparse.hpp`)
`include/keisan/keisan.hpp` includes `sparse.hpp`, providing zero-malloc CSR sparse linear algebra:
- `CsrMatrixView<T, IndexT>` (non-owning) and `CsrMatrix<T, IndexT>` (64-byte aligned owning container, `from_dense`).
- `spmv(A_csr, x, y)` — OpenMP-accelerated zero-malloc sparse matrix-vector multiply.
- `JacobiPreconditioner<T, IndexT>` — diagonal Jacobi preconditioner with zero-malloc `apply(in, out)`.
- `cg_solve(A_csr, b, x, ...)` and `gmres_solve(A_csr, b, x, scratch, restart, tol, max_iters)` (including preconditioned `PrecondFn` overloads) returning `KrylovResult`.

---

## `broadcast_multiply`
```cpp
broadcast_multiply(data, count, factor); // or std::span
```
Multiplies every element in place by `factor`.

```cpp
keisan::broadcast_multiply(elem_data, elem_size, inv_jacobian);
```

---

## `transpose_aos_to_soa` / `transpose_soa_to_aos`
```cpp
transpose_aos_to_soa(src_aos, dst_soa, num_elements, num_components);
transpose_soa_to_aos(src_soa, dst_aos, num_elements, num_components);
```
Converts between interleaved `[elem][comp]` and grouped `[comp][elem]` layouts for `solve_batched_soa`.

```cpp
keisan::transpose_aos_to_soa(aos.data(), soa.data(), num_elements, 4);
```
