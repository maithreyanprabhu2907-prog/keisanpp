# Stage 1 Pilot: SeaHorn & Alive2 on Core Seams

**Label:** `wayfinder:prototype` (AFK/HITL)  
**Part of:** [formal-assurance-map.md](../formal-assurance-map.md)  
**Blocked by:** None (unblocked by [01-pin-release-matrix.md](01-pin-release-matrix.md))  
**Status:** Resolved (SeaHorn live `podman` pilot complete; Alive2 container availability & Clang `<4 x double>` IR status recorded)

## Question

Using the pinned Clang toolchain from ticket `01`, run a time-boxed prototype of:
1. **SeaHorn** on `WorkspaceArena::allocate` (`include/keisan/kmem.hpp:240-261`) and `validate_csr_*` (`include/keisan/sparse.hpp:33-90`), and
2. **Alive2** on `solve_batched_soa_scalar_elem` vs. `simd_chunk` (`include/keisan/ktensor.hpp:1049-1357`).

Record solver runtime, required stubs/assumptions, loop-invariant friction, and whether any `Low*`/ESBMC fallback is needed.

## Clang 23.1.4 LLVM-IR Prototype Findings

Harness compiled with `clang++ 23.1.4` (`-std=c++20 -O1 -emit-llvm -S -fno-fast-math -ffp-contract=off -Iinclude`), comparing default exceptions (`pilot_exc.ll`, 949 lines) vs. `-DKEISAN_NO_EXCEPTIONS -fno-exceptions -mavx2 -mfma` (`pilot_noexc_avx2.ll`, 805 lines):

1. **`KEISAN_THROW_OR_ABORT` & Exception Machinery:**
   - Default exceptions (`pilot_exc.ll`) emit full Itanium ABI EH (`@__gxx_personality_v0`, `__cxa_allocate_exception`, `__cxa_throw`, `landingpad`, `resume`), which would require `libstdc++` EH stubs in SeaHorn.
   - `-DKEISAN_NO_EXCEPTIONS -fno-exceptions` (`pilot_noexc_avx2.ll`) makes all functions `nounwind` with zero EH; `KEISAN_THROW_OR_ABORT` lowers to `tail call void @__assert_fail(...)` + `unreachable`. Refactoring core leaf kernels to return status codes (for ticket `07`) eliminates even `@__assert_fail` stubs.
2. **`WorkspaceArena::allocate<double>` (`pilot_noexc_avx2.ll:41-94`):**
   - **Loop-free** pure integer/pointer IR (`icmp`, `shl nuw`, `add`, `and -64`, `sub nuw`, `select`, `store`, `gep`, `ret { ptr, i64 }`). Directly suitable for SeaHorn once `@__assert_fail` is mapped to `verifier.error` or replaced by status returns.
3. **`validate_csr_structure` (`pilot_noexc_avx2.ll:106-181`):**
   - Clean integer IR with two counted loops (`validate_csr_row_ptr` `:127-144`, `validate_csr_col_idx` `:163-174`) and zero FP/SIMD/heap ops—directly suitable for SeaHorn CHC/Spacer.
4. **`solve_batched_soa_scalar_elem` vs. `simd_chunk` (`N=2, batch=4`):**
   - `simd_chunk` lowers `_mm256_loadu_pd`/`_mm256_storeu_pd` and arithmetic to **pure `<4 x double>` LLVM vector IR** (`load/store <4 x double>`, `llvm.fabs.v4f64`, `fcmp ugt/ogt <4 x double>`, `select <4 x i1>`, `fmul/fsub <4 x double>`) with **zero opaque `llvm.x86.*` intrinsics**, making it directly compatible with Alive2 (`alive-tv`) equivalence against a 4× scalar reference.

## Live SeaHorn `podman` Pilot (`docker.io/seahorn/seahorn-llvm14:nightly`) & Alive2 Status

Executed via `podman` using container `clang++-14 -std=c++20 -O1 -emit-llvm -c -DKEISAN_NO_EXCEPTIONS -fno-exceptions -I/work/include`:

1. **Compiler & Header Compatibility:** `clang++-14` (Ubuntu 14.0.0) compiled `include/keisan/kmem.hpp` and `include/keisan/sparse.hpp` cleanly in ~0.87–1.00s.
2. **Required Stubs:**
   - Map `__assert_fail(const char*, const char*, unsigned int, const char*) noexcept` to `__VERIFIER_error()`.
   - `WorkspaceArena(cap)` calls `::operator new(size_t, std::align_val_t, const std::nothrow_t&)`, which SeaHorn treats as unconstrained (spurious `sat` in `0.115s`) unless a custom `operator new` stub backed by an `alignas(64)` array is provided.
3. **`WorkspaceArena::allocate<double>` (loop-free):**
   - `sea pf /tmp/seahorn_arena_noalign.bc` → **`unsat` in 0.102s** (verifies `sp.size() == count`, `sp.data() != nullptr`, `allocated_bytes() <= cap`, `allocated_bytes() >= count * sizeof(double)`, and `KEISAN_THROW_OR_ABORT` unreachable).
   - *Alignment friction:* Adding `sassert((reinterpret_cast<std::uintptr_t>(sp.data()) & 63ULL) == 0ULL)` returns spurious **`sat` in 0.109s** because SeaHorn's default `--horn-sem-lvl=mem` does not track bit-level `alignas(64)` constraints on symbolic base pointers.
4. **`validate_csr_structure` (2 counted loops):**
   - `sea pf /tmp/seahorn_csr.bc` (unbounded CHC/Spacer): **timed out (>3m23s)** synthesizing quantified array invariants over `row_ptr[0..rows]` and `col_idx[0..nnz-1]`.
   - `sea bpf --bound=8 /tmp/seahorn_csr.bc` (bounded): **`unsat` in 0.168s**.
   - *Takeaway for Ticket `07` / Stage 1:* Unbounded array-loop invariants on `validate_csr_*` exceed default Spacer CHC synthesis; use `sea bpf` for bounded checks or Lean 4 / `Low*` if unbounded CSR array invariants are required.
5. **Alive2 Container Availability & IR Readiness:**
   - **No official prebuilt Alive2 container image** exists on Docker Hub or GHCR (`AliveToolkit/alive2` only provides a source `Dockerfile`). Running `alive-tv` on `solve_batched_soa_scalar_elem` vs. `simd_chunk` (`<4 x double>` IR confirmed clean in `pilot_noexc_avx2.ll`) requires a local/Docker source build of LLVM + Alive2 in CI.
