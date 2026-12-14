# Lock Wave 1–3 Leaf-Kernel Boundaries (`kmem`, `views`, `kreduce`, `ksimd`, `kcore`)

**Status:** Resolved (Closed)  
**Label:** `wayfinder:grilling`  
**Part of:** [full-coverage-proof-map.md](../full-coverage-proof-map.md)  
**Blocked by:** [01-lowstar-toolchain-pilot.md](01-lowstar-toolchain-pilot.md) (Superseded), [02-libm-and-std-simd-axioms.md](02-libm-and-std-simd-axioms.md) (Resolved), [03-kcore-ast-verification-model.md](03-kcore-ast-verification-model.md) (Resolved)  
**Assignee:** `architect`

## Resolution

All Wave 1–3 kernels use **pure, `noexcept`, zero-malloc C++20 leaf functions** behind thin `KEISAN_THROW_OR_ABORT` public wrappers (preserving 100% of the public API and all 5 configuration macros).

### Wave 1 (`kmem`, `views`, `kreduce`)
- **`kmem.hpp` (`WorkspaceArena::allocate`):** Isolate alignment, overflow, and capacity checks into `detail::plan_arena_allocate(std::size_t offset, std::size_t capacity, std::size_t count, std::size_t elem_size, std::size_t alignment) noexcept -> ArenaAllocPlan` (`ArenaStatus::{ok, overflow, capacity_exceeded}`, `aligned_offset`, `next_offset`). Verified via **SeaHorn (`sea pf`)**.
- **`views.hpp` (`MatrixView`, `TensorView3D`):** Isolate span-size/overflow checks, `subview` range checks, `mdspan` stride checks, and `is_contiguous` into pure `noexcept` leaf functions returning `ViewStatus` (`ok`, `overflow`, `size_too_small`, `out_of_range`, `invalid_stride`, `not_contiguous`). Verified via **SeaHorn (`sea pf`)**.
- **`kreduce.hpp` (`FAST`, `COMPENSATED`, `REPRODUCIBLE`):** Keep `pairwise_tree_range`, `pairwise_tree_blocks_op`, and `NeumaierAcc` pure; prove `MAX_DEPTH = 7` tree equivalence in **Lean 4** and `FAST`/`COMPENSATED` error bounds in **FPTaylor**.

### Wave 2 (`ksimd`, `kcore` ops)
- **`ksimd.hpp` / `kcore.hpp` ops:** Prove `<N x T>` LLVM-IR equivalence between scalar fallback and SSE2/AVX2/AVX-512/NEON via **Alive2 (`alive-tv`)** for `float`/`double`. `std::simd` (`KEISAN_HAS_STD_SIMD`) remains **Tested**.

### Wave 3 (`kcore` ASTs)
- **`kcore.hpp` ASTs:** Prove `classify_overlap` / AST evaluation inductively in **Lean 4**, prove `memory_ranges_overlap` / `assign_fixed_extent_impl` bounds in **SeaHorn**, and equivalence-check instantiated `<N x T>` IR slices in **Alive2**.
