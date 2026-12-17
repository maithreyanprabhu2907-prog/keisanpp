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

- **Option (B) selected (superseding the earlier Option A decision):** Candidate `x` updates are staged in caller-provided scratch and validated before commit, so on `non_finite` status the output vector retains the last committed finite iterate (or the caller's initial finite `x` when no iterate has been committed).
- Convergence is reported only after recomputing the true residual; zero-RHS shortcuts validate `A * 0` first so non-finite matrix entries still report `non_finite` without overwriting `x`.
- `max_iterations`, `stagnated`, and `breakdown` continue to retain the last completed iterate.
