# Decide Krylov `non_finite` Output State Policy

**Label:** `wayfinder:grilling` (HITL)  
**Part of:** [formal-assurance-map.md](../formal-assurance-map.md)  
**Blocked by:** None  
**Status:** Closed  
**Assignee:** Resolved

## Question

In `include/keisan/sparse.hpp` (`cg_solve_impl`, `gmres_solve_impl`, `bicgstab_solve_impl`), `x` can be mutated with non-finite values before `non_finite` status is detected (`new-reports1.md:43,45`). Should the contract:
- **(A)** Document that callers must inspect `res.status` before reading `x` and `x` may be invalid on `non_finite`, **or**
- **(B)** Require staging candidate updates in caller-provided scratch so the last finite iterate is preserved on `non_finite`?

## Resolution

- **Option (A) selected:** Document current behavior—on `non_finite` status, `x` is unspecified and may contain non-finite values; callers must inspect `res.status` before consuming `x`.
- `max_iterations` and `stagnated` continue to retain the last completed iterate. No `O(n)` staging rollback is added in the initial 16-week release.
