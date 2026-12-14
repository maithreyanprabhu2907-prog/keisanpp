# Lock Leaf-Kernel Seam Refactor & `KEISAN_NO_STD_SIMD` Gate

**Label:** `wayfinder:grilling` (HITL)  
**Part of:** [formal-assurance-map.md](../formal-assurance-map.md)  
**Blocked by:** None (resolved `02`, `03`, `05`)  
**Status:** Closed  
**Assignee:** Resolved

## Question

Based on the Stage 1 pilot (`05`) and solver contracts (`02`, `03`), lock the exact pure, non-throwing leaf-kernel function signatures to extract behind the public C++20 headers (preserving `KEISAN_STRICT_ZERO_MALLOC` and `KEISAN_NO_EXCEPTIONS`), and decide how `KEISAN_NO_STD_SIMD` is added to `CMakeLists.txt` (`KEISAN_BUILD_MACRO_MATRIX_TESTS`).

## Resolution

- **Leaf-Kernel Seam:** Refactor core validation/allocation kernels (`WorkspaceArena::allocate`, `views` bounds/stride checks, `validate_csr_*`) into pure, `noexcept`, zero-malloc leaf functions returning explicit status codes/structs, with public C++20 wrappers calling `KEISAN_THROW_OR_ABORT` on failure (eliminating Itanium EH and `@__assert_fail` stubs from SeaHorn IR).
- **SeaHorn Strategy:** Use `sea pf` (unbounded) for loop-free/scalar bounds (`WorkspaceArena`, `views` stride/bounds) and `sea bpf` (bounded C++ IR) + Lean 4 (unbounded model) for `validate_csr_*` array loops; defer `Low*`/`KaRaMeL` extraction unless a customer explicitly requires zero source-to-model gap.
- **Macro Matrix & ADR:** Require `KEISAN_NO_STD_SIMD` targets in `CMakeLists.txt` (`KEISAN_BUILD_MACRO_MATRIX_TESTS`) and record the architecture in `docs/adr/0001-seam-aligned-hybrid-assurance.md`.
