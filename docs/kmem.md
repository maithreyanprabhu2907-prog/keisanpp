> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · **🟩 kmem** · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# 🟩 `kmem` — Aligned Memory, Strided Views & Arena

Owned storage with 64-byte alignment, a non-owning strided view, and a bump allocator for caller-provided scratch.

| Name | What it does |
|---|---|
| [`aligned_allocator` / `aligned_vector`](#aligned_allocator--aligned_vector) | Cache-line-aligned `std::vector` |
| [`StridedSpan`](#stridedspan) | Non-owning view over every `stride`-th element |
| [`WorkspaceArena`](#workspacearena) | Zero-malloc bump allocator with scoped checkpoints |

`MatrixView` and `TensorView3D` live in [`views.hpp`](views.md#types).

---

## `aligned_allocator` / `aligned_vector`

`aligned_allocator<T, Alignment = 64>` is a standard allocator whose `Alignment` must be a power of two and at least `alignof(T)`. `aligned_vector<T>` is `std::vector<T, aligned_allocator<T, 64>>`.

```cpp
keisan::aligned_vector<double> u(1024, 1.0);
keisan::aligned_vector<float> v(512);
```

Allocation-size overflow throws `std::bad_array_new_length` (or aborts under `KEISAN_NO_EXCEPTIONS`).

---

## `StridedSpan`

`StridedSpan` is a non-owning strided view. When `KEISAN_NO_CHECKS` is not defined, its `(ptr, size, stride)` constructor validates setup and throws `std::invalid_argument` when `size > 0` and `ptr == nullptr` or `stride == 0`, and `std::length_error` when `size > std::numeric_limits<std::size_t>::max() / stride` (or aborts under `KEISAN_NO_EXCEPTIONS`). `subspan(offset, count)` validates `offset <= size()` and `count <= size() - offset` (with `std::dynamic_extent` meaning the remainder) and throws `std::out_of_range` otherwise. These checks do not depend on `NDEBUG`; defining `KEISAN_NO_CHECKS` disables them.

The default constructor, copy/move operations, and hot-path `operator[]`/iterator accessors remain `noexcept`. `operator[]` remains precondition-only (`index < size()`, debug-only `assert`); the checked constructor and `subspan()` are not `noexcept`.

```cpp
keisan::StridedSpan<double> every_third(ptr, n, 3);
every_third <<= keisan::sin(every_third); // sin is in keisan; <<= is found via ADL on StridedSpan
```

---

## `WorkspaceArena`

`WorkspaceArena` is a 64-byte-aligned bump allocator. `allocate<T>(n)` returns a `std::span<T>` from the caller-provided capacity; `reset()` releases everything, and `scope()` restores the offset when the scope exits. It only accepts trivially destructible types aligned to at most 64 bytes.

```cpp
keisan::WorkspaceArena arena(64 * 1024);
auto scratch = arena.allocate<double>(n);
```

A size overflow or exhausted capacity throws `std::length_error` (or aborts under `KEISAN_NO_EXCEPTIONS`). `capacity()` and `allocated_bytes()` report the current state.

### Scoped Arena Checkpoints (`WorkspaceArena::Scope`)

Use `arena.scope()` inside solver or kernel calls so temporary allocations are automatically rolled back when the scope exits:

```cpp
{
    auto scope = arena.scope();
    auto scratch = arena.allocate<double>(n);
    keisan::assign(out, a + b, arena);
} // arena.allocated_bytes() is restored here
```
