# Stage 1 `Low*` / KaRaMeL Toolchain Pilot

**Status:** Superseded by Direct Execution (Closed)  
**Label:** `wayfinder:prototype`  
**Part of:** [full-coverage-proof-map.md](../full-coverage-proof-map.md)  
**Blocked by:** None  
**Assignee:** `architect`

## Resolution

**Superseded by direct execution of the SeaHorn + Lean 4 + Alive2 + FPTaylor hybrid architecture** ([ADR 0001](../../adr/0001-seam-aligned-hybrid-assurance.md)).

- **Rationale:** Live `podman` verification (`docker.io/seahorn/seahorn-llvm14:nightly`) already demonstrated `sea pf` proving `WorkspaceArena::allocate` (`unsat`, `0.102s`) and `sea bpf --bound=8` checking `validate_csr_structure` (`unsat`, `0.168s`) directly on Clang-emitted LLVM IR from `keisanpp`'s C++20 headers.
- Requiring `F*` + `KaRaMeL` (`Low*`) C11 extraction for all 7 headers would introduce a dual-language build, forfeit `constexpr` / `KEISAN_HOST_DEVICE` header-only C++20 ergonomics, and exceed 1-engineer capacity.
- **Decision:** Execute directly on pure, `noexcept`, zero-malloc C++20 leaf kernels behind `KEISAN_THROW_OR_ABORT` wrappers (zero source-to-model gap on Clang LLVM IR). `Low*`/`KaRaMeL` remains deferred/optional for isolated C-ABI extraction only if explicitly required later.
