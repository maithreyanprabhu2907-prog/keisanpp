#pragma once

/*
 * TL;DR (keisan++):
 *   Header-only C++20 vector and Discontinuous Galerkin (DG) math library with
 *   zero-allocation hot loops, powered by portable SIMD (C++26 std::simd or C++20
 *   AVX/SSE2/NEON intrinsics), OpenMP, and SYCL-compatible expression templates.
 *
 * Author: Maithreyan (maithreyanprabu2907-prog)
 *
 * Architecture & Modules:
 *   - ksimd   : Portable SIMD backend trait (C++26 std::simd, C++20 AVX/SSE2/NEON, scalar fallback)
 *               and headerless SYCL device compatibility (KEISAN_HOST_DEVICE).
 *   - kmem    : 64B-aligned aligned_allocator / aligned_vector, StridedSpan, WorkspaceArena.
 *   - kcore   : TriviallyCopyable expression AST, OwnedVecLeaf, fused assign / assign_stream,
 *               unified compound operators, and element-wise math / limiters. Hot loops use
 *               preallocated storage; partial-overlap scratch uses a stack buffer up to 1024
 *               elements, then caller scratch/arena, then a host heap fallback (or bad_alloc
 *               under KEISAN_STRICT_ZERO_MALLOC).
 *   - kreduce : Portable SIMD sum/dot/norms (FAST) & bit-identical pairwise tree reductions
 *               (REPRODUCIBLE), plus OpenMP-parallel helpers.
 *   - gemm        : L1/L2/L3 cache-panel packing micro-kernels and general Level-3 BLAS GEMM
 *                   (C = alpha * op(A) * op(B) + beta * C).
 *   - ktensor     : matvec[_static], 3D sum-factorization contract_axis, arbitrary-rank
 *                   tensor contraction engine (contract_nd), vectorized SoA batched solvers
 *                   & LU factorization (N in [1, 32]), gather / scatter_add, transpositions.
 *   - views       : MatrixView<T>, TensorView3D<T>, and optional C++23 std::mdspan interop.
 *   - matrix_free : Mesh/element-aware cell-batching, deterministic conflict-free graph coloring,
 *                   and parallel face-integral matrix-free scheduler.
 *   - sparse      : CsrMatrixView, CsrMatrix, spmv, and Krylov solvers (CG, GMRES, BiCGSTAB)
 *                   that require caller-provided scratch spans or WorkspaceArena storage.
 *
 * Configuration Macros (define before including keisan.hpp):
 *   - KEISAN_STRICT_ZERO_MALLOC : Disables all internal heap fallbacks (throws bad_alloc / aborts on overflow).
 *                                 Own persistent state allocations in setup/analyze remain explicit and may throw bad_alloc.
 *   - KEISAN_NO_INTRINSICS      : Disables SIMD intrinsics and std::simd (uses portable scalar fallback).
 *   - KEISAN_NO_STD_SIMD        : Disables C++26 std::simd (uses C++20 intrinsics or scalar fallback).
 *   - KEISAN_NO_EXCEPTIONS      : Emits diagnostics via non-allocating host stderr write
 *                                 (even under NDEBUG) and calls std::abort().
 *   - KEISAN_NO_CHECKS          : Disables runtime validation (size/stride/overflow/CSR/aliasing checks)
 *                                 in public entry points; callers must satisfy documented preconditions.
 *   - KEISAN_ASSERT(expr)       : Optional user-redefinable assertion hook (analogous to eigen_assert).
 *   - KEISAN_ASSERT_MSG(e, msg) : Optional user-redefinable assertion hook receiving diagnostic text.
 */

#include "kcore.hpp"
#include "kmem.hpp"
#include "ksimd.hpp"
#include "kreduce.hpp"
#include "gemm.hpp"
#include "ktensor.hpp"
#include "views.hpp"
#include "matrix_free.hpp"
#include "sparse.hpp"
