# Choose `kcore` Expression-AST Verification Strategy

**Status:** Resolved (Closed)  
**Label:** `wayfinder:grilling`  
**Part of:** [full-coverage-proof-map.md](../full-coverage-proof-map.md)  
**Blocked by:** None  
**Assignee:** `architect`

## Resolution

**Selected Strategy (A): Lean 4 inductive AST & overlap proof + SeaHorn/Alive2 on concrete instantiated kernels.**

- **Decision:** Preserve `include/keisan/kcore.hpp`'s C++20 expression-template AST (`BinExpr`, `UnaryExpr`, `TernaryExpr`, `OwnedVecLeaf`) and `SimdVec` dispatch without flattening into `Low*` primitives.
- **Verification Split:**
  1. **Lean 4:** Prove structural soundness of `classify_overlap` / `memory_ranges_overlap` (`include/keisan/kcore.hpp:1112-1120, 1180-1236`) and AST evaluation semantics inductively.
  2. **SeaHorn (`sea pf`):** Prove index/offset safety and overlap-check soundness on `memory_ranges_overlap` and `assign_fixed_extent_impl` (`include/keisan/kcore.hpp:1294-1307, 1497`).
  3. **Alive2 (`alive-tv`):** Prove `<N x T>` LLVM-IR equivalence between scalar and `SimdVec` evaluation for core arithmetic/load/store ops on concrete instantiated slices.
- **Timeline:** Full inductive `kcore` AST mechanization is scheduled for Wave 3 (post-Week-16 extension), while `memory_ranges_overlap` / `assign_fixed_extent_impl` bounds are in scope for earlier waves.
