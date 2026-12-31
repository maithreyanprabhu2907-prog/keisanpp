> **Wiki:** [Home](Home.md) · [Setup](Setup.md) · [Cheatsheet](Cheatsheet.md) · [Examples](Examples.md) · [🟦 kcore](kcore.md) · [🟩 kmem](kmem.md) · [🟨 kreduce](kreduce.md) · [🟧 ktensor](ktensor.md) · [🧱 gemm](gemm.md) · **🧩 matrix_free** · [🟪 ksimd](ksimd.md) · [👁️ views](views.md) · [🕸️ sparse](sparse.md) · [Benchmarks](Benchmarks.md) · [Verification](Verification.md)

# 🧩 `matrix_free` — Cell-Batching, Coloring & Face-Integral Scheduler

[`include/keisan/matrix_free.hpp`](../include/keisan/matrix_free.hpp) (backed by `include/keisan/matrix_free/{cell_batch,coloring,scheduler}.hpp`) provides conflict-free parallel execution over mesh cells, interior faces, and boundary faces without atomics or data races.

---

## Types

| Type | Purpose |
|---|---|
| `MeshCellConnectivity` | Cell-to-DoF connectivity descriptor (`num_cells`, `dofs_per_cell`, `dofs_of(cell)`) |
| `InteriorFaceInfo` | Interior face descriptor (`cell_minus`, `cell_plus`, local face IDs, orientation) |
| `BoundaryFaceInfo` | Boundary face descriptor (`cell_minus`, local face ID, boundary tag) |
| `EntityBatchView` | Non-owning SoA view over a batch of gathered entity vectors |
| `ColorPartition` / `ColorPartitionView` | Owning (`aligned_vector`-backed) and non-owning CSR color partitions (`num_colors()`, `color_entities(c)`) |

> **Lifetime note:** When iterating `partition.view().color_entities(col)` in a range-for loop, bind `const auto v = partition.view();` to a local first to avoid GCC 16 `-Wdangling-reference` diagnostics on temporary views.

---

## Coloring

Uses CSR DoF→entity incidence for $O(\sum \text{degrees})$ exact deterministic greedy graph coloring: no two entities in the same color share any global DoF.

- `color_entities_exact(num_entities, num_dofs, entity_dofs, out_ordered_ids, out_color_offsets, arena)` — zero-allocation builder using caller `WorkspaceArena` and output spans.
- `build_cell_coloring(mesh, num_dofs)` — owning cell partition builder.
- `build_interior_face_coloring(mesh, faces, num_dofs)` — owning interior-face partition builder (conflicts on `{cell_minus, cell_plus}` DoF overlap).
- `build_boundary_face_coloring(mesh, bfaces, num_dofs)` — owning boundary-face partition builder.

---

## Cell / Face Batching

- `gather_cell_batch` / `scatter_add_cell_batch` — gather/scatter-add DoF values for batches of mesh cells.
- `gather_face_side_batch` / `scatter_add_face_side_batch` — gather/scatter-add face-side DoF values across interior/boundary face batches.

---

## Loops

- `cell_loop` — executes a cell operator over batched, conflict-free color partitions.
- `interior_face_loop` — executes an interior-face integral operator over colored interior faces.
- `boundary_face_loop` — executes a boundary-face integral operator over colored boundary faces.
- `matrix_free_loop` / `try_matrix_free_loop` — orchestrates cell, interior-face, and boundary-face sweeps in one entry point (`matrix_free_loop_scratch_size`).
- `workstream_loop` / `try_workstream_loop` — deterministic WorkStream splitter–worker–copier ring-buffer scheduler (`workstream_default_ring_slots`, `workstream_loop_scratch_size`, `workstream_loop_arena_bytes`).

---

## Stateless DG Sum-Factorization & Face Trace Helpers

[`include/keisan/matrix_free/dg_sumfact.hpp`](../include/keisan/matrix_free/dg_sumfact.hpp) provides stateless tensor-product operators directly over `EntityBatchView`:

- `DgTensorExtents`, `TensorAxis`, `CentrosymmetryMode`, `even_odd_mul_count`
- `contract_axis` / `try_contract_axis` (plus `*_1d`, `*_2d`, `*_3d`)
- `even_odd_contract_axis` / `try_even_odd_contract_axis` (plus `*_1d`, `*_2d`, `*_3d`) for symmetric/skew-symmetric centrosymmetric operators
- `interpolate_cell_to_face_trace` / `project_face_trace_to_cell` and `try_*` (plus `*_1d`, `*_2d`)

Non-throwing `try_color_entities_exact`, `try_build_{cell,interior_face,boundary_face}_coloring`, `color_entities_exact_scratch_size`, and `color_entities_exact_arena_bytes` return `MatrixFreeStatus` for zero-malloc checked setups.
