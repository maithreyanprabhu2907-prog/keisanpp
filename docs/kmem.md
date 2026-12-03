> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · **🟩 kmem** · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [Benchmarks](Benchmarks.md)

# 🟩 `kmem` — Memory & Views

Aligned vectors, strided views, and a fast scratchpad arena so inner loops never call `malloc`.

| Name | What it does |
|---|---|
| [`aligned_allocator` / `aligned_vector`](#aligned_allocator--aligned_vector) | 64-byte aligned `std::vector` for fast SIMD & streaming |
| [`StridedSpan`](#stridedspan) | View every `stride`-th element without copying |
| [`WorkspaceArena`](#workspacearena) | Pre-allocated scratchpad memory (`allocate` + `reset`) |

---

## `aligned_allocator` / `aligned_vector`
```cpp
template<typename T>
using aligned_vector = std::vector<T, aligned_allocator<T, 64>>;
```
A `std::vector` whose memory starts on a 64-byte boundary. Keeps SIMD loads fast and is required for `assign_stream`.

```cpp
keisan::aligned_vector<double> u(4096, 1.0);
```

---

## `StridedSpan`
```cpp
StridedSpan(T* ptr, std::size_t size, std::size_t stride)
```
Non-owning view where `span[i]` reads `ptr[i * stride]`. Use it to slice one field out of interleaved data without copying.

```cpp
// Grab just the Y values from [x0, y0, z0, x1, y1, z1, ...]
keisan::StridedSpan<double> y(xyz.data() + 1, num_points, 3);
double total_y = keisan::sum(y);
```

<details>
<summary>Notes</summary>

- Works everywhere a normal vector works (`+`, `-`, `*`, `sum`, `dot`, etc.) and supports LHS operators (`<<=`, `+=`, `-=`, `*=`, `/=`), `begin()`/`end()`, and `subspan()`.
- Trivially copyable, so it can be passed straight into SYCL GPU kernels.

</details>

---

## `MatrixView` & `TensorView3D` (`views.hpp`)
Included automatically by `<keisan/keisan.hpp>`:
- `MatrixView<T>(ptr, rows, cols [, row_stride])`: Non-owning row-major 2D view with `row(r)`, `col(c)` (`StridedSpan`), `subview(...)`, and optional C++23 `std::mdspan` interop (`to_mdspan()`). Works with `matvec` and `matvec_transposed`.
- `TensorView3D<T>(ptr, nx, ny, nz [, stride_y, stride_z])`: Non-owning 3D view using `x`-fastest, `z`-slowest layout (`data[x + y * stride_y + z * stride_z]`). Works with `contract_axis` and `contract_axis_batched`.

---

## `WorkspaceArena`
```cpp
WorkspaceArena(std::size_t capacity_bytes);
std::span<T> allocate<T>(std::size_t count);
void reset() noexcept;
```
Allocates one big 64-byte aligned block up front. Inside your loop, `allocate<T>(n)` gives you a `std::span<T>` in $O(1)$, and `reset()` rewinds it for the next step.

```cpp
keisan::WorkspaceArena arena(64 * 1024); // allocate once

for (int step = 0; step < 100; ++step) {
    arena.reset(); // instant rewind, zero malloc/free
    auto k1  = arena.allocate<double>(n);
    auto tmp = arena.allocate<double>(n);
    keisan::assign_into(k1.data(), n, rhs * 2.0);
    keisan::assign_into(tmp.data(), n, u + 0.5 * k1);
    u += 0.1 * tmp;
}
```

<details>
<summary>Notes</summary>

- Throws `std::length_error` if you ask for more bytes than `capacity_bytes` (or aborts under `KEISAN_NO_EXCEPTIONS`).

</details>
