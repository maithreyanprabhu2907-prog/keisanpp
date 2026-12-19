
---

## `StridedSpan` Validation and Preconditions

`StridedSpan` is a non-owning strided view. When `KEISAN_NO_CHECKS` is not defined, its `(ptr, size, stride)` constructor validates setup and throws `std::invalid_argument` when `size > 0` and `ptr == nullptr` or `stride == 0`, and `std::length_error` when `size > std::numeric_limits<std::size_t>::max() / stride` (or aborts under `KEISAN_NO_EXCEPTIONS`). `subspan(offset, count)` validates `offset <= size()` and `count <= size() - offset` (with `std::dynamic_extent` meaning the remainder) and throws `std::out_of_range` otherwise. These checks do not depend on `NDEBUG`; defining `KEISAN_NO_CHECKS` disables them.

The default constructor, copy/move operations, and hot-path `operator[]`/iterator accessors remain `noexcept`. `operator[]` remains precondition-only (`index < size()`, debug-only `assert`); the checked constructor and `subspan()` are not `noexcept`.

## Scoped Arena Checkpoints (`WorkspaceArena::Scope`)

Use `arena.scope()` inside solver or kernel calls so temporary allocations are automatically rolled back when the scope exits:

```cpp
{
    auto scope = arena.scope();
    auto scratch = arena.allocate<double>(n);
    keisan::assign(out, a + b, arena);
} // arena.allocated_bytes() is restored here
```
