#pragma once

/*
 * keisan/gemm.hpp
 *
 * Public umbrella for L1/L2/L3 cache-panel packing micro-kernels and
 * general cache-blocked Level-3 BLAS GEMM (C = alpha * op(A) * op(B) + beta * C).
 */

#include "gemm/checks.hpp"
#include "gemm/pack.hpp"
#include "gemm/micro_kernel.hpp"
#include "gemm/gemm.hpp"
