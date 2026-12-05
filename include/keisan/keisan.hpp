#pragma once

/*
 * TL;DR (keisan++):
 *   Header-only, zero-allocation C++20 vector and Discontinuous Galerkin (DG) math library
 *   powered by portable SIMD (C++26 std::simd or C++20 AVX/SSE2/NEON intrinsics), OpenMP,
 *   and SYCL-compatible expression templates.
 *
 * Author: Maithreyan (maithreyanprabu2907-prog)
 *
 * Architecture & Modules:
 *   - ksimd   : Portable SIMD backend trait (C++26 std::simd, C++20 AVX/SSE2/NEON, scalar fallback)
 *               and headerless SYCL device compatibility (KEISAN_HOST_DEVICE).
 *   - kmem    : 64B-aligned aligned_allocator / aligned_vector, StridedSpan, WorkspaceArena.
 *   - kcore   : TriviallyCopyable expression AST, OwnedVecLeaf, fused assign / assign_stream,
 *               unified compound operators, and element-wise math / limiters.
 *   - kreduce : Portable SIMD sum/dot/norms (FAST) & bit-identical pairwise tree reductions
 *               (REPRODUCIBLE), plus OpenMP-parallel helpers.
 *   - ktensor : matvec[_static], 3D sum-factorization contract_axis, vectorized SoA batched
 *               solvers & LU factorization (N in [1, 32]), gather / scatter_add, transpositions.
 *   - views   : MatrixView<T>, TensorView3D<T>, and optional C++23 std::mdspan interop.
 *   - sparse  : CsrMatrixView, CsrMatrix, spmv, and zero-malloc Krylov solvers (CG & GMRES).
 *
 * Configuration Macros (define before including keisan.hpp):
 *   - KEISAN_STRICT_ZERO_MALLOC : Disables all internal heap fallbacks (throws bad_alloc / aborts on overflow).
 *   - KEISAN_NO_INTRINSICS      : Disables SIMD intrinsics and std::simd (uses portable scalar fallback).
 *   - KEISAN_NO_STD_SIMD        : Disables C++26 std::simd (uses C++20 intrinsics or scalar fallback).
 *   - KEISAN_NO_EXCEPTIONS      : Replaces exception throws with assert + std::abort().
 *   - KEISAN_NO_CHECKS          : Disables runtime size-mismatch checks (KEISAN_CHECK_SIZE_EQ).
 */

#include "kcore.hpp"
#include "kmem.hpp"
#include "ksimd.hpp"
#include "kreduce.hpp"
#include "ktensor.hpp"
#include "views.hpp"
#include "sparse.hpp"
