> **Wiki:** **Home** · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [Benchmarks](Benchmarks.md)

# `keisan++` (`keisan`) Wiki

**Fast, zero-allocation C++20 vector, small-matrix, and sparse math** in modular header-only form: umbrella [`include/keisan/keisan.hpp`](../include/keisan/keisan.hpp) includes [`kcore.hpp`](../include/keisan/kcore.hpp), [`kmem.hpp`](../include/keisan/kmem.hpp), [`ksimd.hpp`](../include/keisan/ksimd.hpp), [`kreduce.hpp`](../include/keisan/kreduce.hpp), [`ktensor.hpp`](../include/keisan/ktensor.hpp), [`views.hpp`](../include/keisan/views.hpp), and [`sparse.hpp`](../include/keisan/sparse.hpp).

Write normal math like `out = a + 0.5 * b`. It runs in one SIMD loop, never allocates memory behind your back, and works with OpenMP and SYCL.

![keisan++ Architecture](architecture.svg)

---

## Modules

| Module | What it does | Page |
|---|---|---|
| 🟦 **`kcore`** | Vector math (`+`, `-`, `*`, `/`, `fma`, `clamp`, `sin`, `sqrt`) and fast assignment | [kcore.md](kcore.md) |
| 🟩 **`kmem`** | 64-byte aligned vectors, `StridedSpan`, `MatrixView`, `TensorView3D`, and `WorkspaceArena` | [kmem.md](kmem.md) |
| 🟨 **`kreduce`** | Fast or bit-identical `sum`, `dot`, `dot_conj`, `norm_l2`, `reduce_min`, `reduce_max` | [kreduce.md](kreduce.md) |
| 🟧 **`ktensor`** | Small matrix-vector, 3D tensor contractions, batched $N\times N$ solvers, CSR `spmv`, CG/GMRES | [ktensor.md](ktensor.md) |
| 🟪 **`ksimd`** | C++20 concepts and build macros (`KEISAN_*`) | [ksimd.md](ksimd.md) |

---

## How it works (in 15 seconds)

1. **Write the math:** `a + 0.5 * b` doesn't run a loop or allocate a temp vector yet.
2. **Run it once:** `keisan::assign(out, a + 0.5 * b)` evaluates the whole formula in one fast pass.
3. **Reuse memory:** Use `aligned_vector` or `WorkspaceArena` so your hot loops never call `malloc`.

---

## Other Pages

- **[Setup](Setup.md)** — Add `keisan++` to CMake (`FetchContent`, `add_subdirectory`, `find_package`).
- **[Cheatsheet](Cheatsheet.md)** — 1-page lookup table of every function.
- **[Examples](Examples.md)** — Curated copy-pasteable recipes (and [runnable programs](../examples/)).
- **[Benchmarks](Benchmarks.md)** — Speed numbers and how to run `regression_bench`.
