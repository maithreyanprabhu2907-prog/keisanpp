> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · **🕸️ sparse** · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# `sparse.hpp` — CSR Matrices, Preconditioners & Krylov Solvers

[`include/keisan/sparse.hpp`](../include/keisan/sparse.hpp) provides Compressed Sparse Row (CSR) matrices, OpenMP-accelerated `spmv`, preconditioners, and Krylov solvers (`cg_solve`, `gmres_solve`, `bicgstab_solve`) with explicit allocation scopes:

- `spmv`, preconditioner `apply`, and solvers using a caller-provided `scratch` span or `WorkspaceArena&` perform no hidden heap allocation. Solvers require the documented scratch size; the `WorkspaceArena&` overloads allocate a scoped slice from the caller's arena and throw if it is exhausted.
- Preconditioner construction / `setup()` / `analyze()` / `factorize()` allocate their persistent state storage (`aligned_vector`). `BlockJacobiPreconditioner::setup()` uses a 256-element stack work buffer and falls back to a temporary heap work vector for larger blocks unless `KEISAN_STRICT_ZERO_MALLOC` is defined, where it throws `std::bad_alloc` (or aborts under `KEISAN_NO_EXCEPTIONS`).
- `KEISAN_STRICT_ZERO_MALLOC` rejects internal fallback allocations; it does not turn persistent owning storage into stack storage.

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
| `JacobiPreconditioner<T, IndexT>` | Diagonal preconditioner (`1 / A_ii`, falling back to `1.0` on zero/non-finite/overflowing reciprocals); zero-allocation `apply(in, out)`; exposes `status()`, `singular_diagonals()`, and `non_finite_diagonals()` queries. |
| `BlockJacobiPreconditioner<T, IndexT>` | Inverts dense `block_size x block_size` diagonal blocks via partial-pivoting Gauss-Jordan in `setup` (falling back to identity for singular/non-finite blocks); zero-allocation `apply(in, out)`; exposes `singular_blocks()`, `non_finite_blocks()`, and `status()`. |
| `Ilu0Preconditioner<T, IndexT>` | Separates symbolic `analyze(A)` (sparsity pattern) from zero-allocation numeric `factorize(A)` / `update(A)` and forward/backward `apply(in, out)`; exposes `status()`, `singular_diagonals()`, and `non_finite_entries()`. |

Preconditioner `apply()` requires successful setup (`status() != uninitialized`) and throws `std::logic_error` otherwise.

---

## Scoped Allocation Krylov Solvers

All three solvers support unpreconditioned and right-preconditioned overloads, `std::span` scratch or `WorkspaceArena&` (automatically scoped, throwing if arena capacity is exhausted), combined `rtol`/`atol` stopping (`tol_abs = atol + rtol * ||b||`), breakdown/stagnation/non-finite detection (`KrylovResult` with `KrylovStatus`), and optional zero-allocation `observer(iter, res_norm)` callbacks. A `converged` result is reported only after recomputing the true residual at convergence. On `max_iterations`, `stagnated`, or `breakdown`, `x` retains the last completed iterate; on `non_finite`, it retains the last committed finite iterate.

| Solver | Scratch Size Helper | Best For |
|---|---|---|
| `cg_solve` | `cg_scratch_size(n)` (`3*n`) / `cg_preconditioned_scratch_size(n)` (`4*n`) | Symmetric positive-definite (or Hermitian) systems |
| `gmres_solve` | `gmres_scratch_size(n, restart)` / `gmres_preconditioned_scratch_size(n, restart)` | General non-symmetric systems (restarted GMRES(m)) |
| `bicgstab_solve` | `bicgstab_scratch_size(n)` (`6*n`) / `bicgstab_preconditioned_scratch_size(n)` (`7*n`) | Non-symmetric systems with fixed small memory footprint |

All scratch-size helpers are `constexpr` and validate `std::size_t` overflow, throwing `std::length_error` (or aborting under `KEISAN_NO_EXCEPTIONS`) rather than returning a wrapped size; they are not `noexcept`.

```cpp
#include <keisan/keisan.hpp>

keisan::WorkspaceArena arena(64 * 1024);
keisan::Ilu0Preconditioner<double> ilu(csr);
auto res = keisan::bicgstab_solve(csr, std::span<const double>(b), std::span<double>(x), arena, ilu, 1e-10, 500);
```
