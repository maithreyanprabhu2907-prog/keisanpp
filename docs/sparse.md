> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · **🕸️ sparse** · [Benchmarks](Benchmarks.md)

# `sparse.hpp` — CSR Matrices, Preconditioners & Krylov Solvers

[`include/keisan/sparse.hpp`](../include/keisan/sparse.hpp) provides zero-allocation Compressed Sparse Row (CSR) matrices, OpenMP-accelerated `spmv`, preconditioners, and zero-malloc Krylov solvers (`cg_solve`, `gmres_solve`, `bicgstab_solve`).

---

## CSR Storage & `spmv`

| Type / Function | What it does |
|---|---|
| `CsrMatrixView<T, IndexT = std::size_t>` | Non-owning, `TriviallyCopyable` CSR view (`rows`, `cols`, `nnz`, `row_ptr`, `col_idx`, `values`). |
| `CsrMatrix<T, IndexT = std::size_t>` | Owning CSR container with `from_dense(...)` and `.view()`. |
| `spmv(A, x, y)` | Zero-malloc CSR matrix-vector product `y = A * x` (OpenMP-parallelized when `_OPENMP` is defined). |

---

## Preconditioners

| Type | What it does |
|---|---|
| `JacobiPreconditioner<T, IndexT>` | Diagonal preconditioner (`1 / A_ii`, falling back to `1.0` on zero diagonals); zero-malloc `apply(in, out)`. |
| `BlockJacobiPreconditioner<T, IndexT>` | Inverts dense `block_size x block_size` diagonal blocks via partial-pivoting Gauss-Jordan in `setup`; zero-malloc `apply(in, out)`. |
| `Ilu0Preconditioner<T, IndexT>` | Separates symbolic `analyze(A)` (sparsity pattern) from zero-malloc numeric `factorize(A)` / `update(A)` and forward/backward `apply(in, out)`. |

---

## Zero-Malloc Krylov Solvers

All three solvers support unpreconditioned and right-preconditioned overloads, `std::span` scratch or `WorkspaceArena&` (automatically scoped), combined `rtol`/`atol` stopping (`tol_abs = atol + rtol * ||b||`), breakdown/stagnation detection (`KrylovResult` with `KrylovStatus`), and optional zero-allocation `observer(iter, res_norm)` callbacks.

| Solver | Scratch Size Helper | Best For |
|---|---|---|
| `cg_solve` | `cg_scratch_size(n)` (`3*n`) / `cg_preconditioned_scratch_size(n)` (`4*n`) | Symmetric positive-definite (or Hermitian) systems |
| `gmres_solve` | `gmres_scratch_size(n, restart)` / `gmres_preconditioned_scratch_size(n, restart)` | General non-symmetric systems (restarted GMRES(m)) |
| `bicgstab_solve` | `bicgstab_scratch_size(n)` (`6*n`) / `bicgstab_preconditioned_scratch_size(n)` (`7*n`) | Non-symmetric systems with fixed small memory footprint |

```cpp
#include <keisan/keisan.hpp>

keisan::WorkspaceArena arena(64 * 1024);
keisan::Ilu0Preconditioner<double> ilu(csr);
auto res = keisan::bicgstab_solve(csr, std::span<const double>(b), std::span<double>(x), arena, ilu, 1e-10, 500);
```
