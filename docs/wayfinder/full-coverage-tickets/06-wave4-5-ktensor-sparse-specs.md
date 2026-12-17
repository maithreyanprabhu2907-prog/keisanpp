# Lock Wave 4–5 Leaf-Kernel + FP Specs (`ktensor`, `sparse`)

**Status:** Resolved (Closed)  
**Label:** `wayfinder:grilling`  
**Part of:** [full-coverage-proof-map.md](../full-coverage-proof-map.md)  
**Blocked by:** [01-lowstar-toolchain-pilot.md](01-lowstar-toolchain-pilot.md) (Superseded), [04-openmp-disjoint-partition-contract.md](04-openmp-disjoint-partition-contract.md) (Resolved)  
**Assignee:** `architect`

## Resolution

### Wave 4 (`ktensor`)
- **Memory & Lane Semantics:** `matvec`, `contract_axis`, `transpose_*`, and batched SoA (`try_solve_batched_soa_impl`, `try_lu_factor_batched_soa_impl`) use pure `noexcept` leaf kernels returning explicit `BatchSolveResult` / `Singular` status. Singular lanes leave their output untouched while prior non-singular lanes commit (`GLOSSARY.md`).
- **Equivalence & FP Bounds:** **Alive2 (`alive-tv`)** proves scalar (`solve_batched_soa_scalar_elem`, `lu_factor_batched_soa_scalar_elem`) ≡ `simd_chunk` `<N x T>` LLVM IR. **FPTaylor** computes small-$N$ (`N in [1, 32]`) LU/solve error sensitivity under stated pivoting/conditioning assumptions.

### Wave 5 (`sparse`)
- **CSR Validation (`sparse.hpp:33-90`):** Refactor `checked_add_size`, `checked_mul_size`, `validate_csr_row_ptr`, `validate_csr_col_idx`, and `validate_csr_structure` into pure `noexcept` leaf functions returning explicit `CsrStatus` (`ok`, `overflow`, `null_row_ptr`, `non_zero_base`, `non_monotonic_row_ptr`, `null_col_idx`, `col_out_of_range`) + `nnz`, verified via **SeaHorn (`sea bpf`) + Lean 4**.
- **SpMV & Preconditioners:** `spmv` scalar vs. SIMD IR equivalence via **Alive2**, dot-product round-off via **FPTaylor**; `Ilu0Preconditioner::analyze` state reset and `BlockJacobiPreconditioner::setup` identity-block fallback proved in **Lean 4**.
- **Krylov Solvers (`cg_solve_impl`, `gmres_solve_impl`, `bicgstab_solve_impl`):** Prove status/residual state-machine invariants (`converged`, `max_iterations`, `stagnated`, `breakdown`, `non_finite` preserving the last committed finite iterate per `GLOSSARY.md`) in **Lean 4**.
