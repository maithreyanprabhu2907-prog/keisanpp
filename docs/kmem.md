
---

## Scoped Arena Checkpoints (`WorkspaceArena::Scope`)

Use `arena.scope()` inside solver or kernel calls so temporary allocations are automatically rolled back when the scope exits:

```cpp
{
    auto scope = arena.scope();
    auto scratch = arena.allocate<double>(n);
    keisan::assign(out, a + b, arena);
} // arena.allocated_bytes() is restored here
```
