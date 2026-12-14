# Lock OpenMP Disjoint-Partition Wrapper Contract

**Status:** Resolved (Closed)  
**Label:** `wayfinder:grilling`  
**Part of:** [full-coverage-proof-map.md](../full-coverage-proof-map.md)  
**Blocked by:** None  
**Assignee:** `architect`

## Resolution

**Decision:** Keep `#pragma omp parallel for` strictly as a **thin C++20 outer loop** invoking sequential, `noexcept`, zero-malloc leaf kernels over **provably disjoint index/memory slices**.

- **Formal Proof Obligation (Lean 4):** Prove the disjoint-partition invariant (`tid1 != tid2 => write_range(tid1) ∩ write_range(tid2) == ∅`) for:
  1. `parallel_reproducible_reduce_op` (`include/keisan/kreduce.hpp:384-431`): `MAX_DEPTH = 7` (`<= 128` leaves) `ranges[k]` partitioning and `alignas(64) PaddedAcc leaf_vals[MAX_LEAVES]` disjoint slot writes.
  2. `run_batched_soa_kernel` (`include/keisan/ktensor.hpp:990-1046`): disjoint batch-element / SIMD-chunk lane writes.
  3. `sparse` SpMV (`include/keisan/sparse.hpp`): disjoint row-wise output writes `y[r]`.
- **Runtime Gate:** Gate OpenMP thread safety on **Clang TSan with LLVM `libomp` Archer/OMPT**; OpenMP runtime (`libomp`/`libgomp`) internals remain in the TCB / **Tested** tier.
