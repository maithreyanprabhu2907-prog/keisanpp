
---

## `StridedSpan` Preconditions

`StridedSpan` is a non-owning, `noexcept` strided view. Its constructor, `subspan()`, and `operator[]` are precondition-only: `stride > 0` when `size > 0`, `offset <= size()`, `count <= size() - offset`, and `index < size()`. Bounds are debug-only `assert`s that disappear under `NDEBUG`; violating a precondition is undefined behavior. `KEISAN_NO_CHECKS` does not add validation here because none exists in the API.

## Scoped Arena Checkpoints (`WorkspaceArena::Scope`)

Use `arena.scope()` inside solver or kernel calls so temporary allocations are automatically rolled back when the scope exits:

```cpp
{
    auto scope = arena.scope();
    auto scratch = arena.allocate<double>(n);
    keisan::assign(out, a + b, arena);
} // arena.allocated_bytes() is restored here
```
