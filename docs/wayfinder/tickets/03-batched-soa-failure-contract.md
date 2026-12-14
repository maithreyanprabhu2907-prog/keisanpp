# Lock Batched SoA Partial-Write Failure Contract

**Label:** `wayfinder:grilling` (HITL)  
**Part of:** [formal-assurance-map.md](../formal-assurance-map.md)  
**Blocked by:** None  
**Status:** Closed  
**Assignee:** Resolved

## Question

`include/keisan/ktensor.hpp` (`try_solve_batched_soa_impl` and `try_lu_factor_batched_soa_impl`) actually writes non-singular batch elements/lanes to `solution_soa_ptrs` / LU outputs while skipping singular ones (`formal-verification-plan-review.md` Section 2.3). Should the specification document this actual per-element/per-lane staging behavior, or must `try_solve_batched_soa_impl` be refactored to factor the entire batch before writing `x`?

## Resolution

- Document and verify the actual per-element/per-lane staging behavior in `include/keisan/ktensor.hpp`: non-singular elements/lanes prior to the failing chunk write their outputs, while singular/non-finite elements/lanes and elements after the failing chunk remain untouched (`BatchSolveResult{false, fail_idx}`).
- No batch-atomic `O(batch * N^2)` buffering refactor is required.
