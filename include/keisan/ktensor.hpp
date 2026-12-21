#pragma once

/*
 * keisan/ktensor.hpp
 *
 * Dense matrix-vector operations (matvec*), gather/scatter_add, broadcast_multiply,
 * vectorized SoA batched linear solvers & LU factorization (N in [1, 32]),
 * AoS <-> SoA transpositions, and 3D sum-factorization tensor contractions.
 */

#include "kcore.hpp"
#include "kmem.hpp"
#include "ksimd.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace keisan {

    // ============================================================================
    // Dense Matrix-Vector Operations
    // ============================================================================

    namespace detail {
        template<std::size_t StaticRows = 0, std::size_t StaticCols = 0, typename MatT, typename VecInT, typename VecOutT>
        KEISAN_HOST_DEVICE inline void matvec_noalias(
            const MatT* KEISAN_RESTRICT A,
            const VecInT* KEISAN_RESTRICT x,
            VecOutT* KEISAN_RESTRICT y,
            [[maybe_unused]] std::size_t rows_arg,
            [[maybe_unused]] std::size_t cols_arg,
            std::size_t row_stride_arg = 0
        ) {
            const std::size_t rows = (StaticRows > 0) ? StaticRows : rows_arg;
            const std::size_t cols = (StaticCols > 0) ? StaticCols : cols_arg;
            const std::size_t row_stride = (row_stride_arg > 0) ? row_stride_arg : cols;
            const std::size_t a_bytes = (rows > 0 && cols > 0) ? (((rows - 1) * row_stride + cols) * sizeof(MatT)) : 0;
            KEISAN_ASSERT_NO_ALIAS(y, rows * sizeof(VecOutT), A, a_bytes);
            KEISAN_ASSERT_NO_ALIAS(y, rows * sizeof(VecOutT), x, cols * sizeof(VecInT));
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(rows >= 64 && rows * cols >= 4096)
            for (std::ptrdiff_t r_s = 0; r_s < static_cast<std::ptrdiff_t>(rows); ++r_s) {
                const std::size_t r = static_cast<std::size_t>(r_s);
#else
            for (std::size_t r = 0; r < rows; ++r) {
#endif
                const MatT* KEISAN_RESTRICT row = A + r * row_stride;
                if constexpr (StaticCols > 0 && StaticCols <= 8) {
                    VecOutT sum{0};
                    [&]<std::size_t... C>(std::index_sequence<C...>) {
                        ((sum = sum + static_cast<VecOutT>(row[C]) * static_cast<VecOutT>(x[C])), ...);
                    }(std::make_index_sequence<StaticCols>{});
                    y[r] = sum;
                    continue;
                }
                if constexpr (std::is_same_v<MatT, VecOutT> && std::is_same_v<VecInT, VecOutT> &&
                              simd::is_supported_v<VecOutT>) {
                    using V = simd::SimdVec<VecOutT>;
                    constexpr std::size_t W = V::width;
                    V acc0(VecOutT{0});
                    V acc1(VecOutT{0});
                    std::size_t c = 0;
                    for (; c + 2 * W <= cols; c += 2 * W) {
                        acc0 += V::loadu(row + c) * V::loadu(x + c);
                        acc1 += V::loadu(row + c + W) * V::loadu(x + c + W);
                    }
                    for (; c + W <= cols; c += W) {
                        acc0 += V::loadu(row + c) * V::loadu(x + c);
                    }
                    VecOutT sum = simd::reduce_add(acc0 + acc1);
                    for (; c < cols; ++c) {
                        sum += row[c] * x[c];
                    }
                    y[r] = sum;
                    continue;
                }
                std::size_t c = 0;
                VecOutT acc0{0}, acc1{0}, acc2{0}, acc3{0};
                for (; c + 4 <= cols; c += 4) {
                    acc0 = acc0 + static_cast<VecOutT>(row[c + 0]) * static_cast<VecOutT>(x[c + 0]);
                    acc1 = acc1 + static_cast<VecOutT>(row[c + 1]) * static_cast<VecOutT>(x[c + 1]);
                    acc2 = acc2 + static_cast<VecOutT>(row[c + 2]) * static_cast<VecOutT>(x[c + 2]);
                    acc3 = acc3 + static_cast<VecOutT>(row[c + 3]) * static_cast<VecOutT>(x[c + 3]);
                }
                VecOutT sum = (acc0 + acc1) + (acc2 + acc3);
                for (; c < cols; ++c) {
                    sum = sum + static_cast<VecOutT>(row[c]) * static_cast<VecOutT>(x[c]);
                }
                y[r] = sum;
            }
        }

        template<std::size_t StaticRows = 0, std::size_t StaticCols = 0, typename MatT, typename VecInT, typename VecOutT>
        KEISAN_HOST_DEVICE inline void matvec_transposed_noalias(
            const MatT* KEISAN_RESTRICT A,
            const VecInT* KEISAN_RESTRICT x,
            VecOutT* KEISAN_RESTRICT y,
            [[maybe_unused]] std::size_t rows_arg,
            [[maybe_unused]] std::size_t cols_arg,
            std::size_t row_stride_arg = 0
        ) {
            const std::size_t rows = (StaticRows > 0) ? StaticRows : rows_arg;
            const std::size_t cols = (StaticCols > 0) ? StaticCols : cols_arg;
            const std::size_t row_stride = (row_stride_arg > 0) ? row_stride_arg : cols;
            const std::size_t a_bytes = (rows > 0 && cols > 0) ? (((rows - 1) * row_stride + cols) * sizeof(MatT)) : 0;
            KEISAN_ASSERT_NO_ALIAS(y, cols * sizeof(VecOutT), A, a_bytes);
            KEISAN_ASSERT_NO_ALIAS(y, cols * sizeof(VecOutT), x, rows * sizeof(VecInT));
            for (std::size_t c = 0; c < cols; ++c) {
                y[c] = VecOutT{0};
            }
            if constexpr (std::is_same_v<MatT, VecOutT> && simd::is_supported_v<VecOutT>) {
                using V = simd::SimdVec<VecOutT>;
                constexpr std::size_t W = V::width;
                if (rows <= 64) {
                    std::size_t c = 0;
                    for (; c + 4 * W <= cols; c += 4 * W) {
                        V y0(VecOutT{0}), y1(VecOutT{0}), y2(VecOutT{0}), y3(VecOutT{0});
                        std::size_t r = 0;
                        for (; r + 4 <= rows; r += 4) {
                            const V x0(static_cast<VecOutT>(x[r + 0]));
                            const V x1(static_cast<VecOutT>(x[r + 1]));
                            const V x2(static_cast<VecOutT>(x[r + 2]));
                            const V x3(static_cast<VecOutT>(x[r + 3]));
                            const MatT* r0 = A + (r + 0) * row_stride + c;
                            const MatT* r1 = A + (r + 1) * row_stride + c;
                            const MatT* r2 = A + (r + 2) * row_stride + c;
                            const MatT* r3 = A + (r + 3) * row_stride + c;
                            y0 = simd::fma(V::loadu(r0 + 0 * W), x0, y0);
                            y1 = simd::fma(V::loadu(r0 + 1 * W), x0, y1);
                            y2 = simd::fma(V::loadu(r0 + 2 * W), x0, y2);
                            y3 = simd::fma(V::loadu(r0 + 3 * W), x0, y3);
                            y0 = simd::fma(V::loadu(r1 + 0 * W), x1, y0);
                            y1 = simd::fma(V::loadu(r1 + 1 * W), x1, y1);
                            y2 = simd::fma(V::loadu(r1 + 2 * W), x1, y2);
                            y3 = simd::fma(V::loadu(r1 + 3 * W), x1, y3);
                            y0 = simd::fma(V::loadu(r2 + 0 * W), x2, y0);
                            y1 = simd::fma(V::loadu(r2 + 1 * W), x2, y1);
                            y2 = simd::fma(V::loadu(r2 + 2 * W), x2, y2);
                            y3 = simd::fma(V::loadu(r2 + 3 * W), x2, y3);
                            y0 = simd::fma(V::loadu(r3 + 0 * W), x3, y0);
                            y1 = simd::fma(V::loadu(r3 + 1 * W), x3, y1);
                            y2 = simd::fma(V::loadu(r3 + 2 * W), x3, y2);
                            y3 = simd::fma(V::loadu(r3 + 3 * W), x3, y3);
                        }
                        for (; r < rows; ++r) {
                            const V xr(static_cast<VecOutT>(x[r]));
                            const MatT* rr = A + r * row_stride + c;
                            y0 = simd::fma(V::loadu(rr + 0 * W), xr, y0);
                            y1 = simd::fma(V::loadu(rr + 1 * W), xr, y1);
                            y2 = simd::fma(V::loadu(rr + 2 * W), xr, y2);
                            y3 = simd::fma(V::loadu(rr + 3 * W), xr, y3);
                        }
                        y0.storeu(y + c + 0 * W);
                        y1.storeu(y + c + 1 * W);
                        y2.storeu(y + c + 2 * W);
                        y3.storeu(y + c + 3 * W);
                    }
                    for (; c + W <= cols; c += W) {
                        V yv(VecOutT{0});
                        for (std::size_t r = 0; r < rows; ++r) {
                            const V xr(static_cast<VecOutT>(x[r]));
                            yv = simd::fma(V::loadu(A + r * row_stride + c), xr, yv);
                        }
                        yv.storeu(y + c);
                    }
                    for (; c < cols; ++c) {
                        VecOutT sum{0};
                        for (std::size_t r = 0; r < rows; ++r) {
                            sum += A[r * row_stride + c] * static_cast<VecOutT>(x[r]);
                        }
                        y[c] = sum;
                    }
                } else {
                    constexpr std::size_t BC = 1024;
                    for (std::size_t c0 = 0; c0 < cols; c0 += BC) {
                        const std::size_t c1 = (c0 + BC < cols) ? (c0 + BC) : cols;
                        std::size_t r = 0;
                        for (; r + 4 <= rows; r += 4) {
                            const V x0(static_cast<VecOutT>(x[r + 0]));
                            const V x1(static_cast<VecOutT>(x[r + 1]));
                            const V x2(static_cast<VecOutT>(x[r + 2]));
                            const V x3(static_cast<VecOutT>(x[r + 3]));
                            const MatT* r0 = A + (r + 0) * row_stride;
                            const MatT* r1 = A + (r + 1) * row_stride;
                            const MatT* r2 = A + (r + 2) * row_stride;
                            const MatT* r3 = A + (r + 3) * row_stride;
                            std::size_t c = c0;
                            for (; c + 2 * W <= c1; c += 2 * W) {
                                V y0 = V::loadu(y + c);
                                V y1 = V::loadu(y + c + W);
                                y0 = simd::fma(V::loadu(r0 + c), x0, y0);
                                y1 = simd::fma(V::loadu(r0 + c + W), x0, y1);
                                y0 = simd::fma(V::loadu(r1 + c), x1, y0);
                                y1 = simd::fma(V::loadu(r1 + c + W), x1, y1);
                                y0 = simd::fma(V::loadu(r2 + c), x2, y0);
                                y1 = simd::fma(V::loadu(r2 + c + W), x2, y1);
                                y0 = simd::fma(V::loadu(r3 + c), x3, y0);
                                y1 = simd::fma(V::loadu(r3 + c + W), x3, y1);
                                y0.storeu(y + c);
                                y1.storeu(y + c + W);
                            }
                            for (; c + W <= c1; c += W) {
                                V y0 = V::loadu(y + c);
                                y0 = simd::fma(V::loadu(r0 + c), x0, y0);
                                y0 = simd::fma(V::loadu(r1 + c), x1, y0);
                                y0 = simd::fma(V::loadu(r2 + c), x2, y0);
                                y0 = simd::fma(V::loadu(r3 + c), x3, y0);
                                y0.storeu(y + c);
                            }
                            for (; c < c1; ++c) {
                                y[c] += r0[c] * static_cast<VecOutT>(x[r + 0])
                                      + r1[c] * static_cast<VecOutT>(x[r + 1])
                                      + r2[c] * static_cast<VecOutT>(x[r + 2])
                                      + r3[c] * static_cast<VecOutT>(x[r + 3]);
                            }
                        }
                        for (; r < rows; ++r) {
                            const V xr(static_cast<VecOutT>(x[r]));
                            const MatT* rr = A + r * row_stride;
                            std::size_t c = c0;
                            for (; c + W <= c1; c += W) {
                                V y0 = simd::fma(V::loadu(rr + c), xr, V::loadu(y + c));
                                y0.storeu(y + c);
                            }
                            for (; c < c1; ++c) {
                                y[c] += rr[c] * static_cast<VecOutT>(x[r]);
                            }
                        }
                    }
                }
                return;
            }
            for (std::size_t r = 0; r < rows; ++r) {
                const MatT* KEISAN_RESTRICT row = A + r * row_stride;
                const auto xr = static_cast<VecOutT>(x[r]);
                KEISAN_PRAGMA_SIMD
                for (std::size_t c = 0; c < cols; ++c) {
                    y[c] = y[c] + static_cast<VecOutT>(row[c]) * xr;
                }
            }
        }
    } // namespace detail

    template<typename MatT, typename VecInT, typename VecOutT>
    KEISAN_HOST_DEVICE inline void matvec(
        const MatT* matrix,
        const VecInT* input_vec,
        VecOutT* output_vec,
        std::size_t matrix_rows,
        std::size_t matrix_cols,
        std::span<VecOutT> scratch
    ) {
        if (matrix_rows == 0 || matrix_cols == 0) return;
        const bool aliased = detail::memory_ranges_overlap(input_vec, matrix_cols * sizeof(VecInT), output_vec, matrix_rows * sizeof(VecOutT)) ||
                             detail::memory_ranges_overlap(matrix, matrix_rows * matrix_cols * sizeof(MatT), output_vec, matrix_rows * sizeof(VecOutT));
        if (aliased) {
            detail::with_overlap_scratch<VecOutT, 128>(
                matrix_rows, scratch,
                "keisan: matvec aliasing scratch/buffer error",
                [&](VecOutT* buf) {
                    detail::matvec_noalias(matrix, input_vec, buf, matrix_rows, matrix_cols);
                },
                [&](const VecOutT* buf) {
                    for (std::size_t r = 0; r < matrix_rows; ++r) {
                        output_vec[r] = buf[r];
                    }
                }
            );
            return;
        }
        detail::matvec_noalias(matrix, input_vec, output_vec, matrix_rows, matrix_cols);
    }

    template<typename MatT, typename VecInT, typename VecOutT>
    KEISAN_HOST_DEVICE inline void matvec(
        const MatT* matrix,
        const VecInT* input_vec,
        VecOutT* output_vec,
        std::size_t matrix_rows,
        std::size_t matrix_cols
    ) {
        matvec(matrix, input_vec, output_vec, matrix_rows, matrix_cols, std::span<VecOutT>{});
    }

    template<std::size_t Rows, std::size_t Cols, typename MatT, typename VecInT, typename VecOutT>
    KEISAN_HOST_DEVICE inline void matvec_static(const MatT* matrix, const VecInT* input_vec, VecOutT* output_vec);

    template<std::size_t Rows, std::size_t Cols, typename MatT, typename VecInT, typename VecOutT>
    KEISAN_HOST_DEVICE inline void matvec_transposed_static(const MatT* matrix, const VecInT* input_vec, VecOutT* output_vec);

    template<typename MatT, typename VecInT, typename VecOutT, std::size_t MatExt, std::size_t InExt, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec(
        std::span<MatT, MatExt> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        std::size_t matrix_rows,
        std::size_t matrix_cols,
        std::span<VecOutT> scratch = {}
    ) {
        if (matrix_rows == 0 || matrix_cols == 0) return;
        if (matrix_rows > std::numeric_limits<std::size_t>::max() / matrix_cols) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: matvec dimensions overflow");
            return;
        }
        if (matrix.size() < matrix_rows * matrix_cols || input_vec.size() < matrix_cols || output_vec.size() < matrix_rows) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: matvec span size too small");
            return;
        }
        if constexpr (InExt != std::dynamic_extent && OutExt != std::dynamic_extent) {
            if (matrix_rows == OutExt && matrix_cols == InExt && scratch.empty()) {
                if (matrix.size() < OutExt * InExt) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: matvec span size too small");
                    return;
                }
                matvec_static<OutExt, InExt>(matrix.data(), input_vec.data(), output_vec.data());
                return;
            }
        }
        matvec(matrix.data(), input_vec.data(), output_vec.data(), matrix_rows, matrix_cols, scratch);
    }

    template<typename MatT, typename VecInT, typename VecOutT>
    KEISAN_HOST_DEVICE inline void matvec_transposed(
        const MatT* matrix,
        const VecInT* input_vec,
        VecOutT* output_vec,
        std::size_t matrix_rows,
        std::size_t matrix_cols,
        std::span<VecOutT> scratch
    ) {
        if (matrix_rows == 0 || matrix_cols == 0) return;
        const bool aliased = detail::memory_ranges_overlap(input_vec, matrix_rows * sizeof(VecInT), output_vec, matrix_cols * sizeof(VecOutT)) ||
                             detail::memory_ranges_overlap(matrix, matrix_rows * matrix_cols * sizeof(MatT), output_vec, matrix_cols * sizeof(VecOutT));
        if (aliased) {
            detail::with_overlap_scratch<VecOutT, 128>(
                matrix_cols, scratch,
                "keisan: matvec_transposed aliasing scratch/buffer error",
                [&](VecOutT* buf) {
                    detail::matvec_transposed_noalias(matrix, input_vec, buf, matrix_rows, matrix_cols);
                },
                [&](const VecOutT* buf) {
                    for (std::size_t c = 0; c < matrix_cols; ++c) {
                        output_vec[c] = buf[c];
                    }
                }
            );
            return;
        }
        detail::matvec_transposed_noalias(matrix, input_vec, output_vec, matrix_rows, matrix_cols);
    }

    template<typename MatT, typename VecInT, typename VecOutT>
    KEISAN_HOST_DEVICE inline void matvec_transposed(
        const MatT* matrix,
        const VecInT* input_vec,
        VecOutT* output_vec,
        std::size_t matrix_rows,
        std::size_t matrix_cols
    ) {
        matvec_transposed(matrix, input_vec, output_vec, matrix_rows, matrix_cols, std::span<VecOutT>{});
    }

    template<typename MatT, typename VecInT, typename VecOutT, std::size_t MatExt, std::size_t InExt, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec_transposed(
        std::span<MatT, MatExt> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        std::size_t matrix_rows,
        std::size_t matrix_cols,
        std::span<VecOutT> scratch = {}
    ) {
        if (matrix_rows == 0 || matrix_cols == 0) return;
        if (matrix_rows > std::numeric_limits<std::size_t>::max() / matrix_cols) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: matvec_transposed dimensions overflow");
            return;
        }
        if (matrix.size() < matrix_rows * matrix_cols || input_vec.size() < matrix_rows || output_vec.size() < matrix_cols) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: matvec_transposed span size too small");
            return;
        }
        if constexpr (InExt != std::dynamic_extent && OutExt != std::dynamic_extent) {
            if (matrix_rows == InExt && matrix_cols == OutExt && scratch.empty()) {
                if (matrix.size() < InExt * OutExt) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: matvec_transposed span size too small");
                    return;
                }
                matvec_transposed_static<InExt, OutExt>(matrix.data(), input_vec.data(), output_vec.data());
                return;
            }
        }
        matvec_transposed(matrix.data(), input_vec.data(), output_vec.data(), matrix_rows, matrix_cols, scratch);
    }

    // Compile-time static Rows x Cols small-matrix vector multiplication
    template<std::size_t Rows, std::size_t Cols, typename MatT, typename VecInT, typename VecOutT>
    KEISAN_HOST_DEVICE inline void matvec_static(const MatT* matrix, const VecInT* input_vec, VecOutT* output_vec) {
        if constexpr (Rows == 0 || Cols == 0) {
            return;
        } else {
            const bool aliased = detail::memory_ranges_overlap(input_vec, Cols * sizeof(VecInT), output_vec, Rows * sizeof(VecOutT)) ||
                                 detail::memory_ranges_overlap(matrix, Rows * Cols * sizeof(MatT), output_vec, Rows * sizeof(VecOutT));
            if (aliased) {
                detail::with_overlap_scratch<VecOutT, 128>(
                    Rows, std::span<VecOutT>{},
                    "keisan: matvec_static aliasing exceeds stack buffer capacity",
                    [&](VecOutT* buf) {
                        detail::matvec_noalias<Rows, Cols>(matrix, input_vec, buf, Rows, Cols);
                    },
                    [&](const VecOutT* buf) {
                        for (std::size_t r = 0; r < Rows; ++r) {
                            output_vec[r] = buf[r];
                        }
                    }
                );
                return;
            }
            detail::matvec_noalias<Rows, Cols>(matrix, input_vec, output_vec, Rows, Cols);
        }
    }

    template<std::size_t Rows, std::size_t Cols, typename MatT, typename VecInT, typename VecOutT,
             std::size_t MatExt, std::size_t InExt, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec_static(
        std::span<MatT, MatExt> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec
    ) {
        if constexpr (Rows == 0 || Cols == 0) {
            return;
        } else {
            if (matrix.size() < Rows * Cols || input_vec.size() < Cols || output_vec.size() < Rows) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: matvec_static span size too small");
                return;
            }
            matvec_static<Rows, Cols>(matrix.data(), input_vec.data(), output_vec.data());
        }
    }

    template<std::size_t Rows, std::size_t Cols, typename MatT, typename VecInT, typename VecOutT>
    KEISAN_HOST_DEVICE inline void matvec_transposed_static(const MatT* matrix, const VecInT* input_vec, VecOutT* output_vec) {
        if constexpr (Rows == 0 || Cols == 0) {
            return;
        } else {
            const bool aliased = detail::memory_ranges_overlap(input_vec, Rows * sizeof(VecInT), output_vec, Cols * sizeof(VecOutT)) ||
                                 detail::memory_ranges_overlap(matrix, Rows * Cols * sizeof(MatT), output_vec, Cols * sizeof(VecOutT));
            if (aliased) {
                detail::with_overlap_scratch<VecOutT, 128>(
                    Cols, std::span<VecOutT>{},
                    "keisan: matvec_transposed_static aliasing exceeds stack buffer capacity",
                    [&](VecOutT* buf) {
                        detail::matvec_transposed_noalias<Rows, Cols>(matrix, input_vec, buf, Rows, Cols);
                    },
                    [&](const VecOutT* buf) {
                        for (std::size_t c = 0; c < Cols; ++c) {
                            output_vec[c] = buf[c];
                        }
                    }
                );
                return;
            }
            detail::matvec_transposed_noalias<Rows, Cols>(matrix, input_vec, output_vec, Rows, Cols);
        }
    }

    template<std::size_t Rows, std::size_t Cols, typename MatT, typename VecInT, typename VecOutT,
             std::size_t MatExt, std::size_t InExt, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec_transposed_static(
        std::span<MatT, MatExt> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec
    ) {
        if constexpr (Rows == 0 || Cols == 0) {
            return;
        } else {
            if (matrix.size() < Rows * Cols || input_vec.size() < Rows || output_vec.size() < Cols) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: matvec_transposed_static span size too small");
                return;
            }
            matvec_transposed_static<Rows, Cols>(matrix.data(), input_vec.data(), output_vec.data());
        }
    }

    // ============================================================================
    // Broadcast Multiply, Gather & Scatter-Add
    // ============================================================================

    template<typename T, typename ScalarT>
    KEISAN_HOST_DEVICE inline void broadcast_multiply(T* data, std::size_t count, ScalarT factor) {
        using CommonT = std::common_type_t<T, ScalarT>;
        if constexpr (simd::is_supported_v<T> && std::is_same_v<CommonT, T>) {
            using V = simd::SimdVec<T>;
            constexpr std::size_t W = V::width;
            const T f = static_cast<T>(factor);
            const V vf(f);
            std::size_t i = 0;
            for (; i + W <= count; i += W) {
                const V v = V::loadu(data + i);
                (v * vf).storeu(data + i);
            }
            for (; i < count; ++i) {
                data[i] = data[i] * f;
            }
            return;
        }
        const auto f = static_cast<CommonT>(factor);
        KEISAN_PRAGMA_SIMD
        for (std::size_t i = 0; i < count; ++i) {
            data[i] = static_cast<T>(static_cast<CommonT>(data[i]) * f);
        }
    }

    template<typename T, std::size_t Extent, typename ScalarT>
    KEISAN_HOST_DEVICE inline void broadcast_multiply(std::span<T, Extent> span_data, ScalarT factor) {
        broadcast_multiply(span_data.data(), span_data.size(), factor);
    }

    namespace detail {
        struct RawIndexByteRanges {
            std::size_t indexed_bytes = 0;
            std::size_t linear_bytes = 0;
            std::size_t index_bytes = 0;
            bool indexed_overflow = false;
            bool linear_overflow = false;
            bool index_overflow = false;
        };

        template<typename T, typename IndexT>
        KEISAN_HOST_DEVICE inline bool compute_raw_index_byte_ranges(
            const IndexT* indices,
            std::size_t count,
            const char* neg_msg,
            RawIndexByteRanges& out
        ) {
            std::size_t max_idx = 0;
            for (std::size_t i = 0; i < count; ++i) {
#if !defined(KEISAN_NO_CHECKS)
                if constexpr (std::is_signed_v<IndexT>) {
                    if (indices[i] < 0) [[unlikely]] {
                        KEISAN_THROW_OR_ABORT(std::out_of_range, neg_msg);
                        return false;
                    }
                }
#else
                (void)neg_msg;
#endif
                const std::size_t idx = static_cast<std::size_t>(indices[i]);
                if (idx > max_idx) max_idx = idx;
            }
            constexpr std::size_t max_size = std::numeric_limits<std::size_t>::max();
            out.indexed_overflow = (max_idx >= max_size / sizeof(T));
            out.linear_overflow = (count > max_size / sizeof(T));
            out.index_overflow = (count > max_size / sizeof(IndexT));
            out.indexed_bytes = out.indexed_overflow ? 0 : (max_idx + 1) * sizeof(T);
            out.linear_bytes = out.linear_overflow ? 0 : count * sizeof(T);
            out.index_bytes = out.index_overflow ? 0 : count * sizeof(IndexT);
            return true;
        }
    } // namespace detail

    template<typename T, typename IndexT>
    KEISAN_HOST_DEVICE inline void gather(T* dst, const T* src, const IndexT* indices, std::size_t count, std::span<T> scratch) {
        if (count == 0) return;
        detail::RawIndexByteRanges ranges;
        if (!detail::compute_raw_index_byte_ranges<T>(
                indices, count, "keisan: negative index in gather", ranges)) {
            return;
        }
        const bool src_overlaps = ranges.linear_overflow || ranges.indexed_overflow ||
            detail::memory_ranges_overlap(dst, ranges.linear_bytes, src, ranges.indexed_bytes);
        const bool idx_overlaps = ranges.linear_overflow || ranges.index_overflow ||
            detail::memory_ranges_overlap(dst, ranges.linear_bytes, indices, ranges.index_bytes);
        if (src_overlaps || idx_overlaps) {
            detail::with_overlap_scratch<T, 1024>(
                count, scratch,
                "keisan: gather aliasing scratch/buffer error",
                [&](T* buf) {
                    for (std::size_t i = 0; i < count; ++i) {
                        buf[i] = src[indices[i]];
                    }
                },
                [&](const T* buf) {
                    for (std::size_t i = 0; i < count; ++i) {
                        dst[i] = buf[i];
                    }
                }
            );
            return;
        }
        T* KEISAN_RESTRICT d = dst;
        const T* KEISAN_RESTRICT s = src;
        const IndexT* KEISAN_RESTRICT idx = indices;
        KEISAN_ASSERT_NO_ALIAS(d, ranges.linear_bytes, s, ranges.indexed_bytes);
        KEISAN_ASSERT_NO_ALIAS(d, ranges.linear_bytes, idx, ranges.index_bytes);
        KEISAN_PRAGMA_SIMD
        for (std::size_t i = 0; i < count; ++i) {
            d[i] = s[idx[i]];
        }
    }

    template<typename T, typename IndexT>
    KEISAN_HOST_DEVICE inline void gather(T* dst, const T* src, const IndexT* indices, std::size_t count) {
        gather(dst, src, indices, count, std::span<T>{});
    }

    namespace detail {
        template<typename IndexT>
        KEISAN_HOST_DEVICE inline bool validate_index_bounds(
            const IndexT* indices,
            std::size_t count,
            std::size_t target_size,
            const char* neg_msg,
            const char* oob_msg
        ) {
#if !defined(KEISAN_NO_CHECKS)
            for (std::size_t i = 0; i < count; ++i) {
                if constexpr (std::is_signed_v<IndexT>) {
                    if (indices[i] < 0) [[unlikely]] {
                        KEISAN_THROW_OR_ABORT(std::out_of_range, neg_msg);
                        return false;
                    }
                }
                if (static_cast<std::size_t>(indices[i]) >= target_size) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::out_of_range, oob_msg);
                    return false;
                }
            }
#else
            (void)indices;
            (void)count;
            (void)target_size;
            (void)neg_msg;
            (void)oob_msg;
#endif
            return true;
        }
    } // namespace detail

    template<typename T, std::size_t DstExt, typename SrcT, std::size_t SrcExt, typename IndexT, std::size_t IdxExt>
    KEISAN_HOST_DEVICE inline void gather(std::span<T, DstExt> dst, std::span<SrcT, SrcExt> src, std::span<IndexT, IdxExt> indices, std::span<T> scratch = {}) {
        static_assert(std::is_convertible_v<SrcT, T>, "keisan: source element type must be convertible to destination type in gather");
        KEISAN_CHECK_SIZE_EQ(dst.size(), indices.size(), "keisan: size mismatch in gather");
        const std::size_t count = indices.size();
        if (count == 0) return;
        if (!detail::validate_index_bounds(
                indices.data(), count, src.size(),
                "keisan: negative index in gather",
                "keisan: index out of range in gather")) {
            return;
        }
        const bool aliased = detail::memory_ranges_overlap(dst.data(), dst.size_bytes(), src.data(), src.size_bytes()) ||
                             detail::memory_ranges_overlap(dst.data(), dst.size_bytes(), indices.data(), indices.size_bytes());
        if (aliased) {
            detail::with_overlap_scratch<T, 1024>(
                count, scratch,
                "keisan: gather aliasing scratch/buffer error",
                [&](T* buf) {
                    for (std::size_t i = 0; i < count; ++i) {
                        buf[i] = static_cast<T>(src[indices[i]]);
                    }
                },
                [&](const T* buf) {
                    for (std::size_t i = 0; i < count; ++i) {
                        dst[i] = buf[i];
                    }
                }
            );
            return;
        }
        T* KEISAN_RESTRICT d = dst.data();
        const SrcT* KEISAN_RESTRICT s = src.data();
        const IndexT* KEISAN_RESTRICT idx = indices.data();
        KEISAN_ASSERT_NO_ALIAS(d, dst.size_bytes(), s, src.size_bytes());
        KEISAN_ASSERT_NO_ALIAS(d, dst.size_bytes(), idx, indices.size_bytes());
        KEISAN_PRAGMA_SIMD
        for (std::size_t i = 0; i < count; ++i) {
            d[i] = static_cast<T>(s[idx[i]]);
        }
    }

    namespace detail {
        template<typename T, typename SrcT, typename IndexT>
        KEISAN_HOST_DEVICE inline void scatter_add_impl(
            T* dst,
            const SrcT* src,
            const IndexT* indices,
            std::size_t count,
            bool src_overlaps,
            bool idx_overlaps,
            std::span<T> scratch,
            std::size_t dst_bytes = 0
        ) {
            if (!src_overlaps && dst_bytes > 0) {
                KEISAN_ASSERT_NO_ALIAS(dst, dst_bytes, src, count * sizeof(SrcT));
            }
            if (!idx_overlaps && dst_bytes > 0) {
                KEISAN_ASSERT_NO_ALIAS(dst, dst_bytes, indices, count * sizeof(IndexT));
            }
            auto run_scatter = [&](const IndexT* idx_ptr) {
                if (src_overlaps) {
                    detail::with_overlap_scratch<T, 1024>(
                        count, scratch, "scatter_add",
                        [&](T* tmp) {
                            for (std::size_t i = 0; i < count; ++i) tmp[i] = static_cast<T>(src[i]);
                        },
                        [&](const T* tmp) {
                            for (std::size_t i = 0; i < count; ++i) dst[idx_ptr[i]] += tmp[i];
                        }
                    );
                } else {
                    const SrcT* KEISAN_RESTRICT s = src;
                    for (std::size_t i = 0; i < count; ++i) dst[idx_ptr[i]] += static_cast<T>(s[i]);
                }
            };

            if (idx_overlaps) {
                detail::with_overlap_scratch<IndexT, 1024>(
                    count, std::span<IndexT>{}, "scatter_add",
                    [&](IndexT* idx_tmp) {
                        for (std::size_t i = 0; i < count; ++i) idx_tmp[i] = indices[i];
                    },
                    run_scatter
                );
            } else {
                run_scatter(indices);
            }
        }
    } // namespace detail

    template<typename T, typename IndexT>
    KEISAN_HOST_DEVICE inline void scatter_add(
        T* dst, const T* src, const IndexT* indices, std::size_t count,
        std::span<T> scratch = {}
    ) {
        if (count == 0) return;
        detail::RawIndexByteRanges ranges;
        if (!detail::compute_raw_index_byte_ranges<T>(
                indices, count, "keisan: negative index in scatter_add", ranges)) {
            return;
        }
        const bool src_overlaps = ranges.indexed_overflow || ranges.linear_overflow ||
            detail::memory_ranges_overlap(dst, ranges.indexed_bytes, src, ranges.linear_bytes);
        const bool idx_overlaps = ranges.indexed_overflow || ranges.index_overflow ||
            detail::memory_ranges_overlap(dst, ranges.indexed_bytes, indices, ranges.index_bytes);
        detail::scatter_add_impl(dst, src, indices, count, src_overlaps, idx_overlaps, scratch, ranges.indexed_bytes);
    }

    template<typename T, std::size_t DstExt, typename SrcT, std::size_t SrcExt, typename IndexT, std::size_t IdxExt>
    KEISAN_HOST_DEVICE inline void scatter_add(
        std::span<T, DstExt> dst, std::span<SrcT, SrcExt> src, std::span<IndexT, IdxExt> indices,
        std::span<T> scratch = {}
    ) {
        static_assert(std::is_convertible_v<SrcT, T>, "keisan: source element type must be convertible to destination type in scatter_add");
        KEISAN_CHECK_SIZE_EQ(indices.size(), src.size(), "keisan: size mismatch in scatter_add");
        const std::size_t count = src.size();
        if (count == 0) return;
        if (!detail::validate_index_bounds(
                indices.data(), count, dst.size(),
                "keisan: negative index in scatter_add",
                "keisan: index out of range in scatter_add")) {
            return;
        }
        const std::size_t dst_bytes = dst.size() * sizeof(T);
        const bool src_overlaps = detail::memory_ranges_overlap(dst.data(), dst_bytes, src.data(), count * sizeof(SrcT));
        const bool idx_overlaps = detail::memory_ranges_overlap(dst.data(), dst_bytes, indices.data(), count * sizeof(IndexT));
        detail::scatter_add_impl(dst.data(), src.data(), indices.data(), count, src_overlaps, idx_overlaps, scratch, dst_bytes);
    }

    // ============================================================================
    // Batched SoA Linear Solvers & LU Factorization (N in [1, 32])
    // ============================================================================

    struct BatchSolveResult {
        bool ok = true;
        std::size_t failed_batch_index = 0;

        [[nodiscard]] constexpr explicit operator bool() const noexcept {
            return ok;
        }
    };

    template<typename T, std::size_t Components>
    class SoaBatchView {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        static constexpr std::size_t num_components = Components;

        constexpr SoaBatchView() noexcept = default;

        constexpr SoaBatchView(T* data, std::size_t batch_size)
            : data_(data), batch_size_(batch_size), stride_(batch_size) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && Components > 0 && data == nullptr) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView null data pointer");
                return;
            }
#endif
        }

        constexpr SoaBatchView(T* data, std::size_t batch_size, std::size_t component_stride)
            : data_(data), batch_size_(batch_size), stride_(component_stride) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && Components > 0 && data == nullptr) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView null data pointer");
                return;
            }
            if (batch_size > 0 && component_stride < batch_size) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView component_stride must be >= batch_size");
                return;
            }
#endif
        }

        constexpr SoaBatchView(std::span<T> buffer, std::size_t batch_size)
            : data_(buffer.data()), batch_size_(batch_size), stride_(batch_size) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && Components > 0) {
                if (batch_size > std::numeric_limits<std::size_t>::max() / Components) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaBatchView batch_size overflow");
                    return;
                }
                if (buffer.size() < Components * batch_size) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView buffer smaller than Components * batch_size");
                    return;
                }
            }
#endif
        }

        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr SoaBatchView(const SoaBatchView<U, Components>& other) noexcept
            : data_(other.data()), batch_size_(other.batch_size()), stride_(other.component_stride()) {}

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::size_t batch_size() const noexcept { return batch_size_; }
        [[nodiscard]] constexpr std::size_t component_stride() const noexcept { return stride_; }

        [[nodiscard]] constexpr T* operator[](std::size_t comp) const noexcept {
            assert(comp < Components && "keisan: SoaBatchView component index out of bounds");
            return data_ + comp * stride_;
        }

        [[nodiscard]] constexpr std::span<T> component(std::size_t comp) const noexcept {
            return std::span<T>((*this)[comp], batch_size_);
        }

    private:
        T* data_ = nullptr;
        std::size_t batch_size_ = 0;
        std::size_t stride_ = 0;
    };

    // Non-owning / arena-backed LU workspace deriving SoA strides and offsets from contiguous buffers.
    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    class SoaLuWorkspace {
        static_assert(N >= 1 && N <= 32, "keisan: SoaLuWorkspace<N> requires 1 <= N <= 32");

    public:
        using value_type = T;
        using pivot_index_type = PivotIndexT;
        static constexpr std::size_t matrix_dim = N;
        static constexpr std::size_t lu_components = N * N;
        static constexpr std::size_t pivot_components = (N > 1 ? N - 1 : 0);

        [[nodiscard]] static constexpr std::size_t required_lu_elements(std::size_t batch_size) noexcept {
            return lu_components * batch_size;
        }

        [[nodiscard]] static constexpr std::size_t required_pivot_elements(std::size_t batch_size) noexcept {
            return pivot_components * batch_size;
        }

        [[nodiscard]] static constexpr std::size_t required_bytes(std::size_t batch_size) {
            if (batch_size > std::numeric_limits<std::size_t>::max() / lu_components) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes LU element count overflow");
            }
            const std::size_t lu_elems = lu_components * batch_size;
            if (lu_elems > std::numeric_limits<std::size_t>::max() / sizeof(T)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes LU byte size overflow");
            }
            const std::size_t lu_bytes = lu_elems * sizeof(T);
            if constexpr (pivot_components == 0) {
                return lu_bytes;
            } else {
                constexpr std::size_t piv_align = alignof(PivotIndexT);
                constexpr std::size_t worst_pad = (piv_align > alignof(T)) ? (piv_align - alignof(T)) : 0;
                if (lu_bytes > std::numeric_limits<std::size_t>::max() - worst_pad) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes alignment padding overflow");
                }
                const std::size_t piv_offset_bound = lu_bytes + worst_pad;
                if (batch_size > std::numeric_limits<std::size_t>::max() / pivot_components) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes pivot element count overflow");
                }
                const std::size_t piv_elems = pivot_components * batch_size;
                if (piv_elems > std::numeric_limits<std::size_t>::max() / sizeof(PivotIndexT)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes pivot byte size overflow");
                }
                const std::size_t piv_bytes = piv_elems * sizeof(PivotIndexT);
                if (piv_offset_bound > std::numeric_limits<std::size_t>::max() - piv_bytes) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes total byte size overflow");
                }
                return piv_offset_bound + piv_bytes;
            }
        }

        constexpr SoaLuWorkspace() noexcept = default;

        constexpr SoaLuWorkspace(
            T* lu_data,
            PivotIndexT* pivot_data,
            std::size_t batch_size
        ) noexcept
            : lu_factors_(lu_data, batch_size),
              pivot_indices_(pivot_data, batch_size) {}

        constexpr SoaLuWorkspace(
            T* lu_data,
            PivotIndexT* pivot_data,
            std::size_t batch_size,
            std::size_t lu_component_stride,
            std::size_t pivot_component_stride
        ) noexcept
            : lu_factors_(lu_data, batch_size, lu_component_stride),
              pivot_indices_(pivot_data, batch_size, pivot_component_stride) {}

        constexpr SoaLuWorkspace(
            std::span<T> lu_buffer,
            std::span<PivotIndexT> pivot_buffer,
            std::size_t batch_size
        )
            : lu_factors_(lu_buffer, batch_size),
              pivot_indices_(pivot_buffer, batch_size) {}

        constexpr SoaLuWorkspace(
            SoaBatchView<T, lu_components> lu_factors,
            SoaBatchView<PivotIndexT, pivot_components> pivot_indices
        )
            : lu_factors_(lu_factors),
              pivot_indices_(pivot_indices) {
            if constexpr (pivot_components > 0) {
                KEISAN_CHECK_SIZE_EQ(lu_factors_.batch_size(), pivot_indices_.batch_size(),
                                     "keisan: SoaLuWorkspace batch size mismatch");
            }
        }

        KEISAN_HOST_DEVICE inline SoaLuWorkspace(
            std::span<std::byte> arena,
            std::size_t batch_size
        ) {
            if (batch_size == 0) {
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            const std::size_t needed = required_bytes(batch_size);
            if (arena.size() < needed) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaLuWorkspace arena buffer too small");
            }
            if (reinterpret_cast<std::uintptr_t>(arena.data()) % alignof(T) != 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaLuWorkspace arena buffer misaligned for T");
            }
#endif
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
            T* lu_ptr = std::start_lifetime_as_array<T>(
                static_cast<void*>(arena.data()), required_lu_elements(batch_size));
#else
            T* lu_ptr = ::new (static_cast<void*>(arena.data())) T[required_lu_elements(batch_size)];
#endif
            PivotIndexT* piv_ptr = nullptr;
            if constexpr (pivot_components > 0) {
                const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(arena.data());
                const std::size_t lu_bytes = required_lu_elements(batch_size) * sizeof(T);
                constexpr std::size_t piv_align = alignof(PivotIndexT);
                const std::uintptr_t piv_addr = (base_addr + lu_bytes + piv_align - 1) & ~(piv_align - 1);
                const std::size_t piv_offset = static_cast<std::size_t>(piv_addr - base_addr);
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
                piv_ptr = std::start_lifetime_as_array<PivotIndexT>(
                    static_cast<void*>(arena.data() + piv_offset), required_pivot_elements(batch_size));
#else
                piv_ptr = ::new (static_cast<void*>(arena.data() + piv_offset))
                    PivotIndexT[required_pivot_elements(batch_size)];
#endif
            }
            lu_factors_ = SoaBatchView<T, lu_components>(lu_ptr, batch_size);
            pivot_indices_ = SoaBatchView<PivotIndexT, pivot_components>(piv_ptr, batch_size);
        }

        [[nodiscard]] constexpr std::size_t batch_size() const noexcept {
            return lu_factors_.batch_size();
        }

        [[nodiscard]] constexpr SoaBatchView<T, lu_components> lu_factors() noexcept {
            return lu_factors_;
        }

        [[nodiscard]] constexpr SoaBatchView<const T, lu_components> lu_factors() const noexcept {
            return lu_factors_;
        }

        [[nodiscard]] constexpr SoaBatchView<PivotIndexT, pivot_components> pivot_indices() noexcept {
            return pivot_indices_;
        }

        [[nodiscard]] constexpr SoaBatchView<const PivotIndexT, pivot_components> pivot_indices() const noexcept {
            return pivot_indices_;
        }

    private:
        SoaBatchView<T, lu_components> lu_factors_{};
        SoaBatchView<PivotIndexT, pivot_components> pivot_indices_{};
    };

    namespace detail {
        template<typename T, typename SimdChunkFn, typename ScalarElemFn>
        KEISAN_HOST_DEVICE inline BatchSolveResult run_batched_soa_kernel(
            std::size_t batch_size,
            SimdChunkFn&& simd_chunk_fn,
            ScalarElemFn&& scalar_elem_fn
        ) {
            if (batch_size == 0) return BatchSolveResult{true, 0};

            bool any_failed = false;
            std::size_t min_failed_idx = batch_size;
            auto record_fail = [&](std::size_t idx) noexcept {
                if (!any_failed || idx < min_failed_idx) {
                    any_failed = true;
                    min_failed_idx = idx;
                }
            };

            std::size_t simd_end = 0;
            if constexpr (simd::is_supported_v<T>) {
                constexpr std::size_t W = simd::SimdVec<T>::width;
                const std::size_t num_chunks = batch_size / W;
                simd_end = num_chunks * W;
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                #pragma omp parallel for schedule(static) if(batch_size >= 256)
                for (std::ptrdiff_t chunk_s = 0; chunk_s < static_cast<std::ptrdiff_t>(num_chunks); ++chunk_s) {
                    const BatchSolveResult res = simd_chunk_fn(static_cast<std::size_t>(chunk_s) * W);
                    if (!res.ok) {
                        #pragma omp critical
                        record_fail(res.failed_batch_index);
                    }
                }
#else
                for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
                    const BatchSolveResult res = simd_chunk_fn(chunk_idx * W);
                    if (!res.ok) {
                        record_fail(res.failed_batch_index);
                    }
                }
#endif
            } else {
                (void)simd_chunk_fn;
            }

            const std::size_t tail_count = batch_size - simd_end;
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(tail_count >= 256)
            for (std::ptrdiff_t offset_s = 0; offset_s < static_cast<std::ptrdiff_t>(tail_count); ++offset_s) {
                const BatchSolveResult res = scalar_elem_fn(simd_end + static_cast<std::size_t>(offset_s));
                if (!res.ok) {
                    #pragma omp critical
                    record_fail(res.failed_batch_index);
                }
            }
#else
            (void)tail_count;
            for (std::size_t e = simd_end; e < batch_size; ++e) {
                const BatchSolveResult res = scalar_elem_fn(e);
                if (!res.ok) {
                    record_fail(res.failed_batch_index);
                }
            }
#endif
            return any_failed ? BatchSolveResult{false, min_failed_idx} : BatchSolveResult{true, 0};
        }

        template<std::size_t N, typename T, typename MatAcc, typename RhsAcc, typename SolAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult solve_batched_soa_scalar_elem(
            const MatAcc& matrix_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t e
        ) noexcept {
            T a[N][N];
            T rhs[N];
            T row_scale[N];
            bool nonfinite_mat = false;
            for (std::size_t r = 0; r < N; ++r) {
                T rmax{0};
                for (std::size_t c = 0; c < N; ++c) {
                    const T val = matrix_soa_ptrs[r * N + c][e];
                    a[r][c] = val;
                    const T aval = std::abs(val);
                    if (!std::isfinite(aval)) {
                        nonfinite_mat = true;
                    } else if (aval > rmax) {
                        rmax = aval;
                    }
                }
                row_scale[r] = rmax;
                rhs[r] = rhs_soa_ptrs[r][e];
            }
            if (nonfinite_mat) {
                return BatchSolveResult{false, e};
            }
            constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};
            bool inv_overflow[N]{};

            for (std::size_t i = 0; i < N; ++i) {
                std::size_t pivot_row = i;
                T best_abs = std::abs(a[i][i]);
                bool best_nan = !std::isfinite(best_abs);
                for (std::size_t k = i + 1; k < N; ++k) {
                    const T cand_abs = std::abs(a[k][i]);
                    if (std::isfinite(cand_abs) && (best_nan || cand_abs > best_abs)) {
                        best_abs = cand_abs;
                        best_nan = false;
                        pivot_row = k;
                    }
                }
                if (pivot_row != i) {
                    for (std::size_t c = i; c < N; ++c) {
                        const T tmp = a[i][c];
                        a[i][c] = a[pivot_row][c];
                        a[pivot_row][c] = tmp;
                    }
                    const T tmp_b = rhs[i];
                    rhs[i] = rhs[pivot_row];
                    rhs[pivot_row] = tmp_b;
                    const T tmp_s = row_scale[i];
                    row_scale[i] = row_scale[pivot_row];
                    row_scale[pivot_row] = tmp_s;
                }

                const T diag = a[i][i];
                const T sing_tol = row_scale[i] * rel_eps;
                const bool is_sing = !std::isfinite(diag) || !(row_scale[i] > T{0}) || !(std::abs(diag) > sing_tol);
                if (is_sing) {
                    return BatchSolveResult{false, e};
                }
                const T inv_diag = T{1} / diag;
                const bool use_div = !std::isfinite(inv_diag);
                inv_overflow[i] = use_div;
                a[i][i] = use_div ? diag : inv_diag;

                for (std::size_t k = i + 1; k < N; ++k) {
                    const T factor = use_div ? (a[k][i] / diag) : (a[k][i] * inv_diag);
                    for (std::size_t c = i + 1; c < N; ++c) {
                        a[k][c] -= factor * a[i][c];
                    }
                    rhs[k] -= factor * rhs[i];
                }
            }

            if constexpr (N >= 6) {
                for (std::size_t idx = N; idx > 0; --idx) {
                    const std::size_t r = idx - 1;
                    T acc = rhs[r];
                    for (std::size_t c = r + 1; c < N; ++c) {
                        acc -= a[r][c] * rhs[c];
                    }
                    rhs[r] = inv_overflow[r] ? (acc / a[r][r]) : (acc * a[r][r]);
                }
                for (std::size_t r = 0; r < N; ++r) {
                    solution_soa_ptrs[r][e] = rhs[r];
                }
            } else {
                T sol[N];
                for (std::size_t idx = N; idx > 0; --idx) {
                    const std::size_t r = idx - 1;
                    T acc = rhs[r];
                    for (std::size_t c = r + 1; c < N; ++c) {
                        acc -= a[r][c] * sol[c];
                    }
                    sol[r] = inv_overflow[r] ? (acc / a[r][r]) : (acc * a[r][r]);
                }
                for (std::size_t r = 0; r < N; ++r) {
                    solution_soa_ptrs[r][e] = sol[r];
                }
            }
            return BatchSolveResult{true, 0};
        }

        template<std::size_t N, typename T, typename PivotIndexT, typename MatAcc, typename LuAcc, typename PivAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult lu_factor_batched_soa_scalar_elem(
            const MatAcc& matrix_soa_ptrs,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            std::size_t e
        ) noexcept {
            T a[N][N];
            T row_scale[N];
            bool nonfinite_mat = false;
            for (std::size_t r = 0; r < N; ++r) {
                T rmax{0};
                for (std::size_t c = 0; c < N; ++c) {
                    const T val = matrix_soa_ptrs[r * N + c][e];
                    a[r][c] = val;
                    const T aval = std::abs(val);
                    if (!std::isfinite(aval)) {
                        nonfinite_mat = true;
                    } else if (aval > rmax) {
                        rmax = aval;
                    }
                }
                row_scale[r] = rmax;
            }
            if (nonfinite_mat) {
                return BatchSolveResult{false, e};
            }
            constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};
            bool elem_singular = false;
            PivotIndexT piv_stage[N > 1 ? N - 1 : 1]{};

            for (std::size_t i = 0; i < N; ++i) {
                std::size_t pivot_row = i;
                T best_abs = std::abs(a[i][i]);
                bool best_nan = !std::isfinite(best_abs);
                for (std::size_t k = i + 1; k < N; ++k) {
                    const T cand_abs = std::abs(a[k][i]);
                    if (std::isfinite(cand_abs) && (best_nan || cand_abs > best_abs)) {
                        best_abs = cand_abs;
                        best_nan = false;
                        pivot_row = k;
                    }
                }
                if (i + 1 < N) {
                    piv_stage[i] = static_cast<PivotIndexT>(pivot_row);
                }
                if (pivot_row != i) {
                    for (std::size_t c = 0; c < N; ++c) {
                        const T tmp = a[i][c];
                        a[i][c] = a[pivot_row][c];
                        a[pivot_row][c] = tmp;
                    }
                    const T tmp_s = row_scale[i];
                    row_scale[i] = row_scale[pivot_row];
                    row_scale[pivot_row] = tmp_s;
                }

                const T diag = a[i][i];
                const T sing_tol = row_scale[i] * rel_eps;
                bool is_sing = !std::isfinite(diag) || !(row_scale[i] > T{0}) || !(std::abs(diag) > sing_tol);
                const T safe_diag = is_sing ? T{1} : diag;
                T inv_diag = T{1} / safe_diag;
                if (!std::isfinite(inv_diag)) {
                    is_sing = true;
                    inv_diag = T{1};
                }
                if (is_sing) {
                    elem_singular = true;
                }
                a[i][i] = inv_diag;

                for (std::size_t k = i + 1; k < N; ++k) {
                    const T factor = a[k][i] * inv_diag;
                    a[k][i] = factor;
                    for (std::size_t c = i + 1; c < N; ++c) {
                        a[k][c] -= factor * a[i][c];
                    }
                }
            }

            if (elem_singular) {
                return BatchSolveResult{false, e};
            }

            for (std::size_t r = 0; r < N; ++r) {
                for (std::size_t c = 0; c < N; ++c) {
                    lu_factors_soa_ptrs[r * N + c][e] = a[r][c];
                }
            }
            if constexpr (N > 1) {
                for (std::size_t i = 0; i + 1 < N; ++i) {
                    pivot_indices_soa_ptrs[i][e] = piv_stage[i];
                }
            }
            return BatchSolveResult{true, 0};
        }

        template<std::size_t N, typename T, typename MatAcc, typename RhsAcc, typename SolAcc>
        [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa_impl(
            const MatAcc& matrix_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t batch_size
        ) {
            static_assert(N >= 1 && N <= 32, "keisan: solve_batched_soa<N> requires 1 <= N <= 32");
            auto simd_chunk = [&](std::size_t e) -> BatchSolveResult {
                if constexpr (simd::is_supported_v<T>) {
                    using V = simd::SimdVec<T>;
                    using M = typename V::mask_type;
                    constexpr std::size_t W = V::width;
                    const V max_finite(std::numeric_limits<T>::max());
                    constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};

                    V a[N][N];
                    V rhs[N];
                    V row_scale[N];
                    M nonfinite_mat(false);
                    for (std::size_t r = 0; r < N; ++r) {
                        V rmax(T{0});
                        for (std::size_t c = 0; c < N; ++c) {
                            const V val = V::loadu(matrix_soa_ptrs[r * N + c] + e);
                            a[r][c] = val;
                            const V aval = simd::abs(val);
                            nonfinite_mat = nonfinite_mat || !(aval <= max_finite);
                            rmax = simd::select(aval > rmax, aval, rmax);
                        }
                        row_scale[r] = rmax;
                        rhs[r] = V::loadu(rhs_soa_ptrs[r] + e);
                    }

                    M chunk_singular = nonfinite_mat;
                    M inv_overflow[N]{};
                    for (std::size_t i = 0; i < N; ++i) {
                        V abs_i = simd::abs(a[i][i]);
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V abs_k = simd::abs(a[k][i]);
                            const M i_nan = (abs_i != abs_i);
                            const M k_ok = (abs_k == abs_k);
                            const M do_swap = (abs_k > abs_i) || (i_nan && k_ok);
                            abs_i = simd::select(do_swap, abs_k, abs_i);
                            for (std::size_t c = i; c < N; ++c) {
                                const V ai = a[i][c];
                                const V ak = a[k][c];
                                a[i][c] = simd::select(do_swap, ak, ai);
                                a[k][c] = simd::select(do_swap, ai, ak);
                            }
                            const V bi = rhs[i];
                            const V bk = rhs[k];
                            rhs[i] = simd::select(do_swap, bk, bi);
                            rhs[k] = simd::select(do_swap, bi, bk);
                            const V si = row_scale[i];
                            const V sk = row_scale[k];
                            row_scale[i] = simd::select(do_swap, sk, si);
                            row_scale[k] = simd::select(do_swap, si, sk);
                        }

                        const V diag = a[i][i];
                        const V sing_tol = row_scale[i] * V(rel_eps);
                        const M is_sing = nonfinite_mat || !(row_scale[i] > V(T{0})) || !(abs_i > sing_tol) || !(abs_i <= max_finite);
                        chunk_singular = chunk_singular || is_sing;
                        const V safe_diag = simd::select(is_sing, V(T{1}), diag);
                        const V inv_diag = V(T{1}) / safe_diag;
                        const M inv_ovf = !(simd::abs(inv_diag) <= max_finite);
                        inv_overflow[i] = inv_ovf;
                        a[i][i] = simd::select(inv_ovf, safe_diag, inv_diag);

                        const bool any_inv_ovf = simd::any_of(inv_ovf);
                        const V safe_inv = any_inv_ovf ? simd::select(inv_ovf, V(T{0}), inv_diag) : inv_diag;
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V factor = any_inv_ovf
                                ? simd::select(inv_ovf, a[k][i] / safe_diag, a[k][i] * safe_inv)
                                : (a[k][i] * inv_diag);
                            for (std::size_t c = i + 1; c < N; ++c) {
                                a[k][c] -= factor * a[i][c];
                            }
                            rhs[k] -= factor * rhs[i];
                        }
                    }

                    V sol[N];
                    for (std::size_t idx = N; idx > 0; --idx) {
                        const std::size_t r = idx - 1;
                        V acc = rhs[r];
                        for (std::size_t c = r + 1; c < N; ++c) {
                            acc -= a[r][c] * sol[c];
                        }
                        if (simd::any_of(inv_overflow[r])) [[unlikely]] {
                            const V safe_inv = simd::select(inv_overflow[r], V(T{0}), a[r][r]);
                            sol[r] = simd::select(inv_overflow[r], acc / a[r][r], acc * safe_inv);
                        } else {
                            sol[r] = acc * a[r][r];
                        }
                    }

                    if (!simd::any_of(chunk_singular)) [[likely]] {
                        for (std::size_t r = 0; r < N; ++r) {
                            sol[r].storeu(solution_soa_ptrs[r] + e);
                        }
                        return BatchSolveResult{true, 0};
                    }
                    const std::size_t first_lane = simd::first_true_lane(chunk_singular);
                    for (std::size_t r = 0; r < N; ++r) {
                        T sol_tmp[W];
                        sol[r].storeu(sol_tmp);
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            if (!chunk_singular[lane]) {
                                solution_soa_ptrs[r][e + lane] = sol_tmp[lane];
                            }
                        }
                    }
                    return BatchSolveResult{false, e + first_lane};
                } else {
                    (void)e;
                    return BatchSolveResult{true, 0};
                }
            };
            auto scalar_elem = [&](std::size_t e) -> BatchSolveResult {
                return detail::solve_batched_soa_scalar_elem<N, T>(
                    matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, e);
            };
            return detail::run_batched_soa_kernel<T>(batch_size, simd_chunk, scalar_elem);
        }
    } // namespace detail

    // Non-throwing batched NxN linear system solver (row-equilibrated singularity check,
    // does not mutate solution_soa_ptrs for singular batch elements).
    template<std::size_t N, typename T>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa(
        const T* const* matrix_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size
    ) {
        return detail::try_solve_batched_soa_impl<N, T>(matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, batch_size);
    }

    template<std::size_t N, typename T>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaBatchView<std::type_identity_t<const T>, N> rhs,
        SoaBatchView<T, N> solutions
    ) {
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), rhs.batch_size(), "keisan: try_solve_batched_soa batch size mismatch");
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), solutions.batch_size(), "keisan: try_solve_batched_soa batch size mismatch");
        return detail::try_solve_batched_soa_impl<N, T>(matrices, rhs, solutions, matrices.batch_size());
    }

    template<std::size_t N, typename MatrixPtr, typename RhsPtr, typename SolutionPtr,
             std::size_t MatrixExtent, std::size_t RhsExtent, std::size_t SolutionExtent>
        requires (std::is_pointer_v<MatrixPtr> &&
                  std::is_pointer_v<RhsPtr> &&
                  std::is_pointer_v<SolutionPtr> &&
                  std::is_convertible_v<MatrixPtr, const std::remove_pointer_t<SolutionPtr>*> &&
                  std::is_convertible_v<RhsPtr, const std::remove_pointer_t<SolutionPtr>*>)
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa(
        std::span<MatrixPtr, MatrixExtent> matrix_soa_ptrs,
        std::span<RhsPtr, RhsExtent> rhs_soa_ptrs,
        std::span<SolutionPtr, SolutionExtent> solution_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: try_solve_batched_soa<N> requires 1 <= N <= 32");
        if (matrix_soa_ptrs.size() < N * N || rhs_soa_ptrs.size() < N || solution_soa_ptrs.size() < N) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_solve_batched_soa span size too small");
            return BatchSolveResult{false, 0};
        }
        using T = std::remove_pointer_t<SolutionPtr>;
        return try_solve_batched_soa<N, T>(matrix_soa_ptrs.data(), rhs_soa_ptrs.data(), solution_soa_ptrs.data(), batch_size);
    }

    namespace detail {
        KEISAN_HOST_DEVICE inline void format_batch_singular_msg(
            char (&buf)[96],
            const char* prefix,
            std::size_t idx
        ) noexcept {
            std::size_t pos = 0;
            while (prefix[pos] != '\0' && pos < 70) {
                buf[pos] = prefix[pos];
                ++pos;
            }
            char digits[24];
            std::size_t d = 0;
            if (idx == 0) {
                digits[d++] = '0';
            } else {
                while (idx > 0 && d < 24) {
                    digits[d++] = static_cast<char>('0' + (idx % 10));
                    idx /= 10;
                }
            }
            while (d > 0 && pos < 95) {
                buf[pos++] = digits[--d];
            }
            buf[pos] = '\0';
        }
    } // namespace detail

    template<std::size_t N, typename T>
    KEISAN_HOST_DEVICE inline void solve_batched_soa(
        const T* const* matrix_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: solve_batched_soa<N> requires 1 <= N <= 32");
        const BatchSolveResult res = try_solve_batched_soa<N, T>(
            matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, batch_size);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in solve_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<std::size_t N, typename MatrixPtr, typename RhsPtr, typename SolutionPtr,
             std::size_t MatrixExtent, std::size_t RhsExtent, std::size_t SolutionExtent>
        requires (std::is_pointer_v<MatrixPtr> &&
                  std::is_pointer_v<RhsPtr> &&
                  std::is_pointer_v<SolutionPtr> &&
                  std::is_convertible_v<MatrixPtr, const std::remove_pointer_t<SolutionPtr>*> &&
                  std::is_convertible_v<RhsPtr, const std::remove_pointer_t<SolutionPtr>*>)
    KEISAN_HOST_DEVICE inline void solve_batched_soa(
        std::span<MatrixPtr, MatrixExtent> matrix_soa_ptrs,
        std::span<RhsPtr, RhsExtent> rhs_soa_ptrs,
        std::span<SolutionPtr, SolutionExtent> solution_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: solve_batched_soa<N> requires 1 <= N <= 32");
        if (matrix_soa_ptrs.size() < N * N || rhs_soa_ptrs.size() < N || solution_soa_ptrs.size() < N) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: solve_batched_soa span size too small");
            return;
        }
        using T = std::remove_pointer_t<SolutionPtr>;
        solve_batched_soa<N, T>(matrix_soa_ptrs.data(), rhs_soa_ptrs.data(), solution_soa_ptrs.data(), batch_size);
    }

    template<std::size_t N, typename T>
    KEISAN_HOST_DEVICE inline void solve_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaBatchView<std::type_identity_t<const T>, N> rhs,
        SoaBatchView<T, N> solutions
    ) {
        const BatchSolveResult res = try_solve_batched_soa<N, T>(matrices, rhs, solutions);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in solve_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    namespace detail {
        template<std::size_t N, typename T, typename PivotIndexT, typename MatAcc, typename LuAcc, typename PivAcc>
        [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa_impl(
            const MatAcc& matrix_soa_ptrs,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            std::size_t batch_size
        ) {
            static_assert(N >= 1 && N <= 32, "keisan: lu_factor_batched_soa<N> requires 1 <= N <= 32");
            auto simd_chunk = [&](std::size_t e) -> BatchSolveResult {
                if constexpr (simd::is_supported_v<T>) {
                    using V = simd::SimdVec<T>;
                    using M = typename V::mask_type;
                    constexpr std::size_t W = V::width;
                    const V max_finite(std::numeric_limits<T>::max());
                    constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};

                    V a[N][N];
                    V row_scale[N];
                    M nonfinite_mat(false);
                    for (std::size_t r = 0; r < N; ++r) {
                        V rmax(T{0});
                        for (std::size_t c = 0; c < N; ++c) {
                            const V val = V::loadu(matrix_soa_ptrs[r * N + c] + e);
                            a[r][c] = val;
                            const V aval = simd::abs(val);
                            nonfinite_mat = nonfinite_mat || !(aval <= max_finite);
                            rmax = simd::select(aval > rmax, aval, rmax);
                        }
                        row_scale[r] = rmax;
                    }

                    M chunk_singular = nonfinite_mat;
                    PivotIndexT piv_stage[N > 1 ? N - 1 : 1][W]{};
                    for (std::size_t i = 0; i < N; ++i) {
                        V abs_i = simd::abs(a[i][i]);
                        V piv_v(static_cast<T>(i));
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V abs_k = simd::abs(a[k][i]);
                            const M i_nan = (abs_i != abs_i);
                            const M k_ok = (abs_k == abs_k);
                            const M is_better = (abs_k > abs_i) || (i_nan && k_ok);
                            abs_i = simd::select(is_better, abs_k, abs_i);
                            piv_v = simd::select(is_better, V(static_cast<T>(k)), piv_v);
                        }
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const M do_swap = (piv_v == V(static_cast<T>(k)));
                            for (std::size_t c = 0; c < N; ++c) {
                                const V ai = a[i][c];
                                const V ak = a[k][c];
                                a[i][c] = simd::select(do_swap, ak, ai);
                                a[k][c] = simd::select(do_swap, ai, ak);
                            }
                            const V si = row_scale[i];
                            const V sk = row_scale[k];
                            row_scale[i] = simd::select(do_swap, sk, si);
                            row_scale[k] = simd::select(do_swap, si, sk);
                        }

                        if constexpr (N > 1) {
                            if (i + 1 < N) {
                                T piv_tmp[W];
                                piv_v.storeu(piv_tmp);
                                for (std::size_t lane = 0; lane < W; ++lane) {
                                    piv_stage[i][lane] = static_cast<PivotIndexT>(piv_tmp[lane]);
                                }
                            }
                        }

                        const V diag = a[i][i];
                        const V sing_tol = row_scale[i] * V(rel_eps);
                        const M is_sing_base = nonfinite_mat || !(row_scale[i] > V(T{0})) || !(abs_i > sing_tol) || !(abs_i <= max_finite);
                        const V safe_diag = simd::select(is_sing_base, V(T{1}), diag);
                        const V raw_inv_diag = V(T{1}) / safe_diag;
                        const M inv_ovf = !(simd::abs(raw_inv_diag) <= max_finite);
                        const M is_sing = is_sing_base || inv_ovf;
                        chunk_singular = chunk_singular || is_sing;
                        const V inv_diag = simd::select(inv_ovf, V(T{1}), raw_inv_diag);
                        a[i][i] = inv_diag;

                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V factor = a[k][i] * inv_diag;
                            a[k][i] = factor;
                            for (std::size_t c = i + 1; c < N; ++c) {
                                a[k][c] -= factor * a[i][c];
                            }
                        }
                    }

                    if (!simd::any_of(chunk_singular)) [[likely]] {
                        for (std::size_t r = 0; r < N; ++r) {
                            for (std::size_t c = 0; c < N; ++c) {
                                a[r][c].storeu(lu_factors_soa_ptrs[r * N + c] + e);
                            }
                        }
                        if constexpr (N > 1) {
                            for (std::size_t i = 0; i + 1 < N; ++i) {
                                for (std::size_t lane = 0; lane < W; ++lane) {
                                    pivot_indices_soa_ptrs[i][e + lane] = piv_stage[i][lane];
                                }
                            }
                        }
                        return BatchSolveResult{true, 0};
                    }
                    const std::size_t first_lane = simd::first_true_lane(chunk_singular);
                    for (std::size_t r = 0; r < N; ++r) {
                        for (std::size_t c = 0; c < N; ++c) {
                            T tmp[W];
                            a[r][c].storeu(tmp);
                            for (std::size_t lane = 0; lane < W; ++lane) {
                                if (!chunk_singular[lane]) {
                                    lu_factors_soa_ptrs[r * N + c][e + lane] = tmp[lane];
                                }
                            }
                        }
                    }
                    if constexpr (N > 1) {
                        for (std::size_t i = 0; i + 1 < N; ++i) {
                            for (std::size_t lane = 0; lane < W; ++lane) {
                                if (!chunk_singular[lane]) {
                                    pivot_indices_soa_ptrs[i][e + lane] = piv_stage[i][lane];
                                }
                            }
                        }
                    }
                    return BatchSolveResult{false, e + first_lane};
                } else {
                    (void)e;
                    return BatchSolveResult{true, 0};
                }
            };
            auto scalar_elem = [&](std::size_t e) -> BatchSolveResult {
                return detail::lu_factor_batched_soa_scalar_elem<N, T, PivotIndexT>(
                    matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, e);
            };
            return detail::run_batched_soa_kernel<T>(batch_size, simd_chunk, scalar_elem);
        }
    } // namespace detail

    // Non-throwing batched LU factorization in SoA layout: P A = L U.
    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        const T* const* matrix_soa_ptrs,
        T* const* lu_factors_soa_ptrs,
        PivotIndexT* const* pivot_indices_soa_ptrs,
        std::size_t batch_size
    ) {
        return detail::try_lu_factor_batched_soa_impl<N, T, PivotIndexT>(
            matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, batch_size);
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaBatchView<T, N * N> lu_factors,
        SoaBatchView<PivotIndexT, (N > 1 ? N - 1 : 0)> pivot_indices
    ) {
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), lu_factors.batch_size(), "keisan: try_lu_factor_batched_soa batch size mismatch");
        if constexpr (N > 1) {
            KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), pivot_indices.batch_size(), "keisan: try_lu_factor_batched_soa pivot batch size mismatch");
        }
        return detail::try_lu_factor_batched_soa_impl<N, T, PivotIndexT>(
            matrices, lu_factors, pivot_indices, matrices.batch_size());
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaLuWorkspace<N, T, PivotIndexT>& workspace
    ) {
        return try_lu_factor_batched_soa<N, T, PivotIndexT>(
            matrices, workspace.lu_factors(), workspace.pivot_indices());
    }

    template<std::size_t N, typename MatrixPtr, typename LuPtr, typename PivotPtr,
             std::size_t MatrixExtent, std::size_t LuExtent, std::size_t PivotExtent>
        requires (std::is_pointer_v<MatrixPtr> &&
                  std::is_pointer_v<LuPtr> &&
                  std::is_pointer_v<PivotPtr> &&
                  std::is_convertible_v<MatrixPtr, const std::remove_pointer_t<LuPtr>*>)
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        std::span<MatrixPtr, MatrixExtent> matrix_soa_ptrs,
        std::span<LuPtr, LuExtent> lu_factors_soa_ptrs,
        std::span<PivotPtr, PivotExtent> pivot_indices_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: try_lu_factor_batched_soa<N> requires 1 <= N <= 32");
        constexpr std::size_t req_piv = (N > 1) ? (N - 1) : 0;
        if (matrix_soa_ptrs.size() < N * N || lu_factors_soa_ptrs.size() < N * N || pivot_indices_soa_ptrs.size() < req_piv) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_lu_factor_batched_soa span size too small");
            return BatchSolveResult{false, 0};
        }
        using T = std::remove_pointer_t<LuPtr>;
        using PivotIndexT = std::remove_pointer_t<PivotPtr>;
        return try_lu_factor_batched_soa<N, T, PivotIndexT>(matrix_soa_ptrs.data(), lu_factors_soa_ptrs.data(), pivot_indices_soa_ptrs.data(), batch_size);
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        const T* const* matrix_soa_ptrs,
        T* const* lu_factors_soa_ptrs,
        PivotIndexT* const* pivot_indices_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: lu_factor_batched_soa<N> requires 1 <= N <= 32");
        const BatchSolveResult res = try_lu_factor_batched_soa<N, T, PivotIndexT>(
            matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, batch_size);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in lu_factor_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<std::size_t N, typename MatrixPtr, typename LuPtr, typename PivotPtr,
             std::size_t MatrixExtent, std::size_t LuExtent, std::size_t PivotExtent>
        requires (std::is_pointer_v<MatrixPtr> &&
                  std::is_pointer_v<LuPtr> &&
                  std::is_pointer_v<PivotPtr> &&
                  std::is_convertible_v<MatrixPtr, const std::remove_pointer_t<LuPtr>*>)
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        std::span<MatrixPtr, MatrixExtent> matrix_soa_ptrs,
        std::span<LuPtr, LuExtent> lu_factors_soa_ptrs,
        std::span<PivotPtr, PivotExtent> pivot_indices_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: lu_factor_batched_soa<N> requires 1 <= N <= 32");
        constexpr std::size_t req_piv = (N > 1) ? (N - 1) : 0;
        if (matrix_soa_ptrs.size() < N * N || lu_factors_soa_ptrs.size() < N * N || pivot_indices_soa_ptrs.size() < req_piv) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: lu_factor_batched_soa span size too small");
            return;
        }
        using T = std::remove_pointer_t<LuPtr>;
        using PivotIndexT = std::remove_pointer_t<PivotPtr>;
        lu_factor_batched_soa<N, T, PivotIndexT>(matrix_soa_ptrs.data(), lu_factors_soa_ptrs.data(), pivot_indices_soa_ptrs.data(), batch_size);
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaBatchView<T, N * N> lu_factors,
        SoaBatchView<PivotIndexT, (N > 1 ? N - 1 : 0)> pivot_indices
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: lu_factor_batched_soa<N> requires 1 <= N <= 32");
        const BatchSolveResult res = try_lu_factor_batched_soa<N, T, PivotIndexT>(
            matrices, lu_factors, pivot_indices);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in lu_factor_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaLuWorkspace<N, T, PivotIndexT>& workspace
    ) {
        lu_factor_batched_soa<N, T, PivotIndexT>(
            matrices, workspace.lu_factors(), workspace.pivot_indices());
    }

    namespace detail {
        template<std::size_t N, typename T, typename PivotIndexT,
                 typename LuAcc, typename PivAcc, typename RhsAcc, typename SolAcc>
        KEISAN_HOST_DEVICE inline void lu_solve_batched_soa_impl(
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t batch_size
        ) {
            static_assert(N >= 1 && N <= 32, "keisan: lu_solve_batched_soa<N> requires 1 <= N <= 32");
            if (batch_size == 0) return;

            std::size_t simd_end = 0;

            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                using M = typename V::mask_type;
                constexpr std::size_t W = V::width;
                const std::size_t num_chunks = batch_size / W;
                simd_end = num_chunks * W;

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                #pragma omp parallel for schedule(static) if(batch_size >= 256)
                for (std::ptrdiff_t chunk_s = 0; chunk_s < static_cast<std::ptrdiff_t>(num_chunks); ++chunk_s) {
                    const std::size_t e = static_cast<std::size_t>(chunk_s) * W;
#else
                for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
                    const std::size_t e = chunk_idx * W;
#endif
                    V rhs[N];
                    for (std::size_t r = 0; r < N; ++r) {
                        rhs[r] = V::loadu(rhs_soa_ptrs[r] + e);
                    }

                    for (std::size_t i = 0; i + 1 < N; ++i) {
                        T piv_tmp[W];
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            const std::size_t p = static_cast<std::size_t>(pivot_indices_soa_ptrs[i][e + lane]);
                            KEISAN_DEVICE_ASSERT(p >= i && p < N, "keisan: invalid pivot index in lu_solve_batched_soa");
                            piv_tmp[lane] = static_cast<T>(p);
                        }
                        const V piv_v = V::loadu(piv_tmp);
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const M do_swap = (piv_v == V(static_cast<T>(k)));
                            const V bi = rhs[i];
                            const V bk = rhs[k];
                            rhs[i] = simd::select(do_swap, bk, bi);
                            rhs[k] = simd::select(do_swap, bi, bk);
                        }
                    }

                    for (std::size_t i = 0; i < N; ++i) {
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V factor = V::loadu(lu_factors_soa_ptrs[k * N + i] + e);
                            rhs[k] -= factor * rhs[i];
                        }
                    }

                    V sol[N];
                    for (std::size_t idx = N; idx > 0; --idx) {
                        const std::size_t r = idx - 1;
                        V acc = rhs[r];
                        for (std::size_t c = r + 1; c < N; ++c) {
                            const V u_rc = V::loadu(lu_factors_soa_ptrs[r * N + c] + e);
                            acc -= u_rc * sol[c];
                        }
                        const V inv_diag = V::loadu(lu_factors_soa_ptrs[r * N + r] + e);
                        sol[r] = acc * inv_diag;
                    }

                    for (std::size_t r = 0; r < N; ++r) {
                        sol[r].storeu(solution_soa_ptrs[r] + e);
                    }
                }
            }

            const std::size_t tail_count = batch_size - simd_end;
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(tail_count >= 256)
            for (std::ptrdiff_t offset_s = 0; offset_s < static_cast<std::ptrdiff_t>(tail_count); ++offset_s) {
                const std::size_t e = simd_end + static_cast<std::size_t>(offset_s);
#else
            (void)tail_count;
            for (std::size_t e = simd_end; e < batch_size; ++e) {
#endif
                T rhs[N];
                for (std::size_t r = 0; r < N; ++r) {
                    rhs[r] = rhs_soa_ptrs[r][e];
                }

                for (std::size_t i = 0; i + 1 < N; ++i) {
                    const std::size_t p = static_cast<std::size_t>(pivot_indices_soa_ptrs[i][e]);
                    KEISAN_DEVICE_ASSERT(p >= i && p < N, "keisan: invalid pivot index in lu_solve_batched_soa");
                    if (p != i) {
                        const T tmp = rhs[i];
                        rhs[i] = rhs[p];
                        rhs[p] = tmp;
                    }
                }

                for (std::size_t i = 0; i < N; ++i) {
                    for (std::size_t k = i + 1; k < N; ++k) {
                        rhs[k] -= lu_factors_soa_ptrs[k * N + i][e] * rhs[i];
                    }
                }

                T sol[N];
                for (std::size_t idx = N; idx > 0; --idx) {
                    const std::size_t r = idx - 1;
                    T acc = rhs[r];
                    for (std::size_t c = r + 1; c < N; ++c) {
                        acc -= lu_factors_soa_ptrs[r * N + c][e] * sol[c];
                    }
                    sol[r] = acc * lu_factors_soa_ptrs[r * N + r][e];
                }

                for (std::size_t r = 0; r < N; ++r) {
                    solution_soa_ptrs[r][e] = sol[r];
                }
            }
        }
    } // namespace detail

    // Solve batched NxN linear systems using pre-factored SoA LU factors and pivot indices.
    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        const T* const* lu_factors_soa_ptrs,
        const PivotIndexT* const* pivot_indices_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size
    ) {
        detail::lu_solve_batched_soa_impl<N, T, PivotIndexT>(
            lu_factors_soa_ptrs, pivot_indices_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, batch_size);
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> lu_factors,
        SoaBatchView<PivotIndexT, (N > 1 ? N - 1 : 0)> pivot_indices,
        SoaBatchView<std::type_identity_t<const T>, N> rhs,
        SoaBatchView<T, N> solutions
    ) {
        KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), rhs.batch_size(), "keisan: lu_solve_batched_soa batch size mismatch");
        KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), solutions.batch_size(), "keisan: lu_solve_batched_soa batch size mismatch");
        if constexpr (N > 1) {
            KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), pivot_indices.batch_size(), "keisan: lu_solve_batched_soa pivot batch size mismatch");
        }
        detail::lu_solve_batched_soa_impl<N, T, std::remove_const_t<PivotIndexT>>(
            lu_factors, pivot_indices, rhs, solutions, lu_factors.batch_size());
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        const SoaLuWorkspace<N, T, PivotIndexT>& workspace,
        SoaBatchView<std::type_identity_t<const T>, N> rhs,
        SoaBatchView<T, N> solutions
    ) {
        lu_solve_batched_soa<N, T, const PivotIndexT>(
            workspace.lu_factors(), workspace.pivot_indices(), rhs, solutions);
    }

    template<std::size_t N, typename LuPtr, typename PivotPtr, typename RhsPtr, typename SolutionPtr,
             std::size_t LuExtent, std::size_t PivotExtent, std::size_t RhsExtent, std::size_t SolutionExtent>
        requires (std::is_pointer_v<LuPtr> &&
                  std::is_pointer_v<PivotPtr> &&
                  std::is_pointer_v<RhsPtr> &&
                  std::is_pointer_v<SolutionPtr> &&
                  std::is_convertible_v<LuPtr, const std::remove_pointer_t<SolutionPtr>*> &&
                  std::is_convertible_v<RhsPtr, const std::remove_pointer_t<SolutionPtr>*>)
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        std::span<LuPtr, LuExtent> lu_factors_soa_ptrs,
        std::span<PivotPtr, PivotExtent> pivot_indices_soa_ptrs,
        std::span<RhsPtr, RhsExtent> rhs_soa_ptrs,
        std::span<SolutionPtr, SolutionExtent> solution_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: lu_solve_batched_soa<N> requires 1 <= N <= 32");
        constexpr std::size_t req_piv = (N > 1) ? (N - 1) : 0;
        if (lu_factors_soa_ptrs.size() < N * N || pivot_indices_soa_ptrs.size() < req_piv || rhs_soa_ptrs.size() < N || solution_soa_ptrs.size() < N) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: lu_solve_batched_soa span size too small");
            return;
        }
        using T = std::remove_pointer_t<SolutionPtr>;
        using PivotIndexT = std::remove_const_t<std::remove_pointer_t<PivotPtr>>;
        lu_solve_batched_soa<N, T, PivotIndexT>(lu_factors_soa_ptrs.data(), pivot_indices_soa_ptrs.data(), rhs_soa_ptrs.data(), solution_soa_ptrs.data(), batch_size);
    }

    // ============================================================================
    // AoS <-> SoA Transpositions
    // ============================================================================

    namespace detail {
        template<typename T>
        KEISAN_HOST_DEVICE inline void transpose_aos_to_soa_noalias(
            const T* src_aos,
            T* dst_soa,
            std::size_t num_tuples,
            std::size_t tuple_size
        ) {
            if (tuple_size == 1) {
                for (std::size_t i = 0; i < num_tuples; ++i) {
                    dst_soa[i] = src_aos[i];
                }
                return;
            }
#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
                constexpr std::size_t W = std::is_same_v<T, float> ? 4 : 2;
                if (tuple_size == 2) {
                    std::size_t i = 0;
                    for (; i + W <= num_tuples; i += W) {
                        if constexpr (std::is_same_v<T, float>) {
                            const float32x4x2_t v = vld2q_f32(src_aos + i * 2);
                            vst1q_f32(dst_soa + i, v.val[0]);
                            vst1q_f32(dst_soa + num_tuples + i, v.val[1]);
                        } else {
                            const float64x2x2_t v = vld2q_f64(src_aos + i * 2);
                            vst1q_f64(dst_soa + i, v.val[0]);
                            vst1q_f64(dst_soa + num_tuples + i, v.val[1]);
                        }
                    }
                    for (; i < num_tuples; ++i) {
                        dst_soa[i] = src_aos[i * 2 + 0];
                        dst_soa[num_tuples + i] = src_aos[i * 2 + 1];
                    }
                    return;
                }
                if (tuple_size == 3) {
                    std::size_t i = 0;
                    for (; i + W <= num_tuples; i += W) {
                        if constexpr (std::is_same_v<T, float>) {
                            const float32x4x3_t v = vld3q_f32(src_aos + i * 3);
                            vst1q_f32(dst_soa + 0 * num_tuples + i, v.val[0]);
                            vst1q_f32(dst_soa + 1 * num_tuples + i, v.val[1]);
                            vst1q_f32(dst_soa + 2 * num_tuples + i, v.val[2]);
                        } else {
                            const float64x2x3_t v = vld3q_f64(src_aos + i * 3);
                            vst1q_f64(dst_soa + 0 * num_tuples + i, v.val[0]);
                            vst1q_f64(dst_soa + 1 * num_tuples + i, v.val[1]);
                            vst1q_f64(dst_soa + 2 * num_tuples + i, v.val[2]);
                        }
                    }
                    for (; i < num_tuples; ++i) {
                        dst_soa[0 * num_tuples + i] = src_aos[i * 3 + 0];
                        dst_soa[1 * num_tuples + i] = src_aos[i * 3 + 1];
                        dst_soa[2 * num_tuples + i] = src_aos[i * 3 + 2];
                    }
                    return;
                }
                if (tuple_size == 4) {
                    std::size_t i = 0;
                    for (; i + W <= num_tuples; i += W) {
                        if constexpr (std::is_same_v<T, float>) {
                            const float32x4x4_t v = vld4q_f32(src_aos + i * 4);
                            vst1q_f32(dst_soa + 0 * num_tuples + i, v.val[0]);
                            vst1q_f32(dst_soa + 1 * num_tuples + i, v.val[1]);
                            vst1q_f32(dst_soa + 2 * num_tuples + i, v.val[2]);
                            vst1q_f32(dst_soa + 3 * num_tuples + i, v.val[3]);
                        } else {
                            const float64x2x4_t v = vld4q_f64(src_aos + i * 4);
                            vst1q_f64(dst_soa + 0 * num_tuples + i, v.val[0]);
                            vst1q_f64(dst_soa + 1 * num_tuples + i, v.val[1]);
                            vst1q_f64(dst_soa + 2 * num_tuples + i, v.val[2]);
                            vst1q_f64(dst_soa + 3 * num_tuples + i, v.val[3]);
                        }
                    }
                    for (; i < num_tuples; ++i) {
                        dst_soa[0 * num_tuples + i] = src_aos[i * 4 + 0];
                        dst_soa[1 * num_tuples + i] = src_aos[i * 4 + 1];
                        dst_soa[2 * num_tuples + i] = src_aos[i * 4 + 2];
                        dst_soa[3 * num_tuples + i] = src_aos[i * 4 + 3];
                    }
                    return;
                }
            }
#endif
            constexpr std::size_t BI = 64;
            constexpr std::size_t BV = 8;
            for (std::size_t i0 = 0; i0 < num_tuples; i0 += BI) {
                const std::size_t i1 = (i0 + BI < num_tuples) ? (i0 + BI) : num_tuples;
                for (std::size_t v0 = 0; v0 < tuple_size; v0 += BV) {
                    const std::size_t v1 = (v0 + BV < tuple_size) ? (v0 + BV) : tuple_size;
                    for (std::size_t i = i0; i < i1; ++i) {
                        const T* src_row = src_aos + i * tuple_size;
                        for (std::size_t v = v0; v < v1; ++v) {
                            dst_soa[v * num_tuples + i] = src_row[v];
                        }
                    }
                }
            }
        }

        KEISAN_HOST_DEVICE inline bool validate_transpose_span(
            std::size_t src_size,
            std::size_t dst_size,
            std::size_t num_tuples,
            std::size_t tuple_size,
            std::size_t& total_out,
            const char* dim_overflow_msg,
            const char* span_small_msg
        ) {
            if (num_tuples == 0 || tuple_size == 0) return false;
            if (num_tuples > std::numeric_limits<std::size_t>::max() / tuple_size) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, dim_overflow_msg);
                return false;
            }
            total_out = num_tuples * tuple_size;
            if (src_size < total_out || dst_size < total_out) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, span_small_msg);
                return false;
            }
            return true;
        }

        template<typename SrcT, typename DstT, typename KernelFn>
        KEISAN_HOST_DEVICE inline void transpose_mixed_fallback(
            const SrcT* src,
            DstT* dst,
            std::size_t total,
            std::span<DstT> scratch,
            const char* alias_err_msg,
            KernelFn&& kernel
        ) {
            if (detail::memory_ranges_overlap(src, total * sizeof(SrcT), dst, total * sizeof(DstT))) {
                detail::with_overlap_scratch<DstT, 1024>(
                    total, scratch,
                    alias_err_msg,
                    [&](DstT* buf) { kernel(buf); },
                    [&](const DstT* buf) {
                        for (std::size_t i = 0; i < total; ++i) {
                            dst[i] = buf[i];
                        }
                    }
                );
                return;
            }
            kernel(dst);
        }
    } // namespace detail

    template<typename T>
    KEISAN_HOST_DEVICE inline void transpose_aos_to_soa(
        const T* src_aos,
        T* dst_soa,
        std::size_t num_tuples,
        std::size_t tuple_size,
        std::span<T> scratch = {}
    ) {
        if (num_tuples == 0 || tuple_size == 0) return;
        if (num_tuples > std::numeric_limits<std::size_t>::max() / tuple_size) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: transpose_aos_to_soa dimensions overflow");
            return;
        }
        const std::size_t total = num_tuples * tuple_size;
        if (total > std::numeric_limits<std::size_t>::max() / sizeof(T)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: transpose_aos_to_soa byte size overflow");
            return;
        }
        if (detail::memory_ranges_overlap(src_aos, total * sizeof(T), dst_soa, total * sizeof(T))) {
            detail::with_overlap_scratch<T, 1024>(
                total, scratch,
                "keisan: transpose_aos_to_soa aliasing scratch/buffer error",
                [&](T* buf) {
                    detail::transpose_aos_to_soa_noalias(src_aos, buf, num_tuples, tuple_size);
                },
                [&](const T* buf) {
                    for (std::size_t i = 0; i < total; ++i) {
                        dst_soa[i] = buf[i];
                    }
                }
            );
            return;
        }
        detail::transpose_aos_to_soa_noalias(src_aos, dst_soa, num_tuples, tuple_size);
    }

    template<typename SrcT, typename DstT, std::size_t SrcExt, std::size_t DstExt>
        requires (!std::is_const_v<DstT> && std::is_convertible_v<SrcT, DstT>)
    KEISAN_HOST_DEVICE inline void transpose_aos_to_soa(
        std::span<SrcT, SrcExt> src_aos,
        std::span<DstT, DstExt> dst_soa,
        std::size_t num_tuples,
        std::size_t tuple_size,
        std::span<DstT> scratch = {}
    ) {
        std::size_t total = 0;
        if (!detail::validate_transpose_span(
                src_aos.size(), dst_soa.size(), num_tuples, tuple_size, total,
                "keisan: transpose_aos_to_soa dimensions overflow",
                "keisan: transpose_aos_to_soa span size too small")) {
            return;
        }
        if constexpr (std::is_same_v<std::remove_const_t<SrcT>, DstT>) {
            transpose_aos_to_soa<DstT>(src_aos.data(), dst_soa.data(), num_tuples, tuple_size, scratch);
        } else {
            detail::transpose_mixed_fallback<SrcT, DstT>(
                src_aos.data(), dst_soa.data(), total, scratch,
                "keisan: transpose_aos_to_soa aliasing scratch/buffer error",
                [&](DstT* out) {
                    for (std::size_t i = 0; i < num_tuples; ++i) {
                        for (std::size_t v = 0; v < tuple_size; ++v) {
                            out[v * num_tuples + i] = static_cast<DstT>(src_aos[i * tuple_size + v]);
                        }
                    }
                }
            );
        }
    }

    namespace detail {
        template<typename T>
        KEISAN_HOST_DEVICE inline void transpose_soa_to_aos_noalias(
            const T* src_soa,
            T* dst_aos,
            std::size_t num_tuples,
            std::size_t tuple_size
        ) {
            if (tuple_size == 1) {
                for (std::size_t i = 0; i < num_tuples; ++i) {
                    dst_aos[i] = src_soa[i];
                }
                return;
            }
#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
                constexpr std::size_t W = std::is_same_v<T, float> ? 4 : 2;
                if (tuple_size == 2) {
                    std::size_t i = 0;
                    for (; i + W <= num_tuples; i += W) {
                        if constexpr (std::is_same_v<T, float>) {
                            float32x4x2_t v;
                            v.val[0] = vld1q_f32(src_soa + i);
                            v.val[1] = vld1q_f32(src_soa + num_tuples + i);
                            vst2q_f32(dst_aos + i * 2, v);
                        } else {
                            float64x2x2_t v;
                            v.val[0] = vld1q_f64(src_soa + i);
                            v.val[1] = vld1q_f64(src_soa + num_tuples + i);
                            vst2q_f64(dst_aos + i * 2, v);
                        }
                    }
                    for (; i < num_tuples; ++i) {
                        dst_aos[i * 2 + 0] = src_soa[i];
                        dst_aos[i * 2 + 1] = src_soa[num_tuples + i];
                    }
                    return;
                }
                if (tuple_size == 3) {
                    std::size_t i = 0;
                    for (; i + W <= num_tuples; i += W) {
                        if constexpr (std::is_same_v<T, float>) {
                            float32x4x3_t v;
                            v.val[0] = vld1q_f32(src_soa + 0 * num_tuples + i);
                            v.val[1] = vld1q_f32(src_soa + 1 * num_tuples + i);
                            v.val[2] = vld1q_f32(src_soa + 2 * num_tuples + i);
                            vst3q_f32(dst_aos + i * 3, v);
                        } else {
                            float64x2x3_t v;
                            v.val[0] = vld1q_f64(src_soa + 0 * num_tuples + i);
                            v.val[1] = vld1q_f64(src_soa + 1 * num_tuples + i);
                            v.val[2] = vld1q_f64(src_soa + 2 * num_tuples + i);
                            vst3q_f64(dst_aos + i * 3, v);
                        }
                    }
                    for (; i < num_tuples; ++i) {
                        dst_aos[i * 3 + 0] = src_soa[0 * num_tuples + i];
                        dst_aos[i * 3 + 1] = src_soa[1 * num_tuples + i];
                        dst_aos[i * 3 + 2] = src_soa[2 * num_tuples + i];
                    }
                    return;
                }
                if (tuple_size == 4) {
                    std::size_t i = 0;
                    for (; i + W <= num_tuples; i += W) {
                        if constexpr (std::is_same_v<T, float>) {
                            float32x4x4_t v;
                            v.val[0] = vld1q_f32(src_soa + 0 * num_tuples + i);
                            v.val[1] = vld1q_f32(src_soa + 1 * num_tuples + i);
                            v.val[2] = vld1q_f32(src_soa + 2 * num_tuples + i);
                            v.val[3] = vld1q_f32(src_soa + 3 * num_tuples + i);
                            vst4q_f32(dst_aos + i * 4, v);
                        } else {
                            float64x2x4_t v;
                            v.val[0] = vld1q_f64(src_soa + 0 * num_tuples + i);
                            v.val[1] = vld1q_f64(src_soa + 1 * num_tuples + i);
                            v.val[2] = vld1q_f64(src_soa + 2 * num_tuples + i);
                            v.val[3] = vld1q_f64(src_soa + 3 * num_tuples + i);
                            vst4q_f64(dst_aos + i * 4, v);
                        }
                    }
                    for (; i < num_tuples; ++i) {
                        dst_aos[i * 4 + 0] = src_soa[0 * num_tuples + i];
                        dst_aos[i * 4 + 1] = src_soa[1 * num_tuples + i];
                        dst_aos[i * 4 + 2] = src_soa[2 * num_tuples + i];
                        dst_aos[i * 4 + 3] = src_soa[3 * num_tuples + i];
                    }
                    return;
                }
            }
#endif
            constexpr std::size_t BI = 64;
            constexpr std::size_t BV = 8;
            for (std::size_t i0 = 0; i0 < num_tuples; i0 += BI) {
                const std::size_t i1 = (i0 + BI < num_tuples) ? (i0 + BI) : num_tuples;
                for (std::size_t v0 = 0; v0 < tuple_size; v0 += BV) {
                    const std::size_t v1 = (v0 + BV < tuple_size) ? (v0 + BV) : tuple_size;
                    for (std::size_t i = i0; i < i1; ++i) {
                        T* dst_row = dst_aos + i * tuple_size;
                        for (std::size_t v = v0; v < v1; ++v) {
                            dst_row[v] = src_soa[v * num_tuples + i];
                        }
                    }
                }
            }
        }
    } // namespace detail

    template<typename T>
    KEISAN_HOST_DEVICE inline void transpose_soa_to_aos(
        const T* src_soa,
        T* dst_aos,
        std::size_t num_tuples,
        std::size_t tuple_size,
        std::span<T> scratch = {}
    ) {
        if (num_tuples == 0 || tuple_size == 0) return;
        if (num_tuples > std::numeric_limits<std::size_t>::max() / tuple_size) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: transpose_soa_to_aos dimensions overflow");
            return;
        }
        const std::size_t total = num_tuples * tuple_size;
        if (total > std::numeric_limits<std::size_t>::max() / sizeof(T)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: transpose_soa_to_aos byte size overflow");
            return;
        }
        if (detail::memory_ranges_overlap(src_soa, total * sizeof(T), dst_aos, total * sizeof(T))) {
            detail::with_overlap_scratch<T, 1024>(
                total, scratch,
                "keisan: transpose_soa_to_aos aliasing scratch/buffer error",
                [&](T* buf) {
                    detail::transpose_soa_to_aos_noalias(src_soa, buf, num_tuples, tuple_size);
                },
                [&](const T* buf) {
                    for (std::size_t i = 0; i < total; ++i) {
                        dst_aos[i] = buf[i];
                    }
                }
            );
            return;
        }
        detail::transpose_soa_to_aos_noalias(src_soa, dst_aos, num_tuples, tuple_size);
    }

    template<typename SrcT, typename DstT, std::size_t SrcExt, std::size_t DstExt>
        requires (!std::is_const_v<DstT> && std::is_convertible_v<SrcT, DstT>)
    KEISAN_HOST_DEVICE inline void transpose_soa_to_aos(
        std::span<SrcT, SrcExt> src_soa,
        std::span<DstT, DstExt> dst_aos,
        std::size_t num_tuples,
        std::size_t tuple_size,
        std::span<DstT> scratch = {}
    ) {
        std::size_t total = 0;
        if (!detail::validate_transpose_span(
                src_soa.size(), dst_aos.size(), num_tuples, tuple_size, total,
                "keisan: transpose_soa_to_aos dimensions overflow",
                "keisan: transpose_soa_to_aos span size too small")) {
            return;
        }
        if constexpr (std::is_same_v<std::remove_const_t<SrcT>, DstT>) {
            transpose_soa_to_aos<DstT>(src_soa.data(), dst_aos.data(), num_tuples, tuple_size, scratch);
        } else {
            detail::transpose_mixed_fallback<SrcT, DstT>(
                src_soa.data(), dst_aos.data(), total, scratch,
                "keisan: transpose_soa_to_aos aliasing scratch/buffer error",
                [&](DstT* out) {
                    for (std::size_t i = 0; i < num_tuples; ++i) {
                        for (std::size_t v = 0; v < tuple_size; ++v) {
                            out[i * tuple_size + v] = static_cast<DstT>(src_soa[v * num_tuples + i]);
                        }
                    }
                }
            );
        }
    }

    // ============================================================================
    // Sum-Factorization / Tensor Contractions
    // ============================================================================

    enum class Axis : std::size_t {
        X = 0,
        Y = 1,
        Z = 2
    };

    namespace detail {
        template<std::size_t StaticLen = 0, typename OutT, typename InT>
        KEISAN_HOST_DEVICE KEISAN_FORCE_INLINE void scale_slice(
            OutT* KEISAN_RESTRICT dst,
            const InT* KEISAN_RESTRICT src,
            OutT alpha,
            [[maybe_unused]] std::size_t len_arg
        ) noexcept {
            const std::size_t len = (StaticLen > 0) ? StaticLen : len_arg;
            KEISAN_ASSERT_NO_ALIAS(dst, len * sizeof(OutT), src, len * sizeof(InT));
            if constexpr (StaticLen > 0 && StaticLen <= 8) {
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    ((dst[I] = alpha * static_cast<OutT>(src[I])), ...);
                }(std::make_index_sequence<StaticLen>{});
                return;
            }
            if constexpr (std::is_same_v<InT, OutT> && simd::is_supported_v<OutT>) {
                using V = simd::SimdVec<OutT>;
                constexpr std::size_t W = V::width;
                const V va(alpha);
                std::size_t idx = 0;
                for (; idx + W <= len; idx += W) {
                    (va * V::loadu(src + idx)).storeu(dst + idx);
                }
                for (; idx < len; ++idx) {
                    dst[idx] = alpha * src[idx];
                }
                return;
            }
            KEISAN_PRAGMA_SIMD
            for (std::size_t idx = 0; idx < len; ++idx) {
                dst[idx] = alpha * static_cast<OutT>(src[idx]);
            }
        }

        template<std::size_t StaticLen = 0, typename OutT, typename InT>
        KEISAN_HOST_DEVICE KEISAN_FORCE_INLINE void axpy_slice(
            OutT* KEISAN_RESTRICT dst,
            const InT* KEISAN_RESTRICT src,
            OutT alpha,
            [[maybe_unused]] std::size_t len_arg
        ) noexcept {
            const std::size_t len = (StaticLen > 0) ? StaticLen : len_arg;
            KEISAN_ASSERT_NO_ALIAS(dst, len * sizeof(OutT), src, len * sizeof(InT));
            if constexpr (StaticLen > 0 && StaticLen <= 8) {
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    ((dst[I] += alpha * static_cast<OutT>(src[I])), ...);
                }(std::make_index_sequence<StaticLen>{});
                return;
            }
            if constexpr (std::is_same_v<InT, OutT> && simd::is_supported_v<OutT>) {
                using V = simd::SimdVec<OutT>;
                constexpr std::size_t W = V::width;
                const V va(alpha);
                std::size_t idx = 0;
                for (; idx + W <= len; idx += W) {
                    const V vd = V::loadu(dst + idx);
                    const V vs = V::loadu(src + idx);
                    (vd + va * vs).storeu(dst + idx);
                }
                for (; idx < len; ++idx) {
                    dst[idx] += alpha * src[idx];
                }
                return;
            }
            KEISAN_PRAGMA_SIMD
            for (std::size_t idx = 0; idx < len; ++idx) {
                dst[idx] += alpha * static_cast<OutT>(src[idx]);
            }
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 std::size_t StaticNx = 0, std::size_t StaticNy = 0, std::size_t StaticNz = 0,
                 typename MatT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE inline void contract_axis_rect_noalias(
            const MatT* KEISAN_RESTRICT op_matrix,
            const InT* KEISAN_RESTRICT in_tensor,
            OutT* KEISAN_RESTRICT out_tensor,
            [[maybe_unused]] std::size_t out_axis_dim,
            [[maybe_unused]] std::size_t dim_x,
            [[maybe_unused]] std::size_t dim_y,
            [[maybe_unused]] std::size_t dim_z
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            const std::size_t nx = (StaticNx > 0) ? StaticNx : dim_x;
            const std::size_t ny = (StaticNy > 0) ? StaticNy : dim_y;
            const std::size_t nz = (StaticNz > 0) ? StaticNz : dim_z;
            {
                const std::size_t in_dim_chk = (InDim > 0) ? InDim : (axis_idx == 0 ? nx : (axis_idx == 1 ? ny : nz));
                const std::size_t od_chk = (OutDim > 0) ? OutDim : out_axis_dim;
                const std::size_t in_elems = (axis_idx == 0) ? (in_dim_chk * ny * nz)
                                            : (axis_idx == 1) ? (nx * in_dim_chk * nz)
                                                              : (nx * ny * in_dim_chk);
                const std::size_t out_elems = (axis_idx == 0) ? (od_chk * ny * nz)
                                             : (axis_idx == 1) ? (nx * od_chk * nz)
                                                               : (nx * ny * od_chk);
                KEISAN_ASSERT_NO_ALIAS(out_tensor, out_elems * sizeof(OutT), op_matrix, od_chk * in_dim_chk * sizeof(MatT));
                KEISAN_ASSERT_NO_ALIAS(out_tensor, out_elems * sizeof(OutT), in_tensor, in_elems * sizeof(InT));
            }
            if constexpr (axis_idx == 0) {
                const std::size_t n_pencils = ny * nz;
                constexpr std::size_t static_in_dim = (InDim > 0) ? InDim : StaticNx;
                const std::size_t in_dim = (static_in_dim > 0) ? static_in_dim : nx;
                const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
                for (std::size_t p = 0; p < n_pencils; ++p) {
                    const InT* KEISAN_RESTRICT in_ptr = in_tensor + p * in_dim;
                    OutT* KEISAN_RESTRICT out_ptr = out_tensor + p * od;
                    for (std::size_t i = 0; i < od; ++i) {
                        const MatT* KEISAN_RESTRICT row = op_matrix + i * in_dim;
                        if constexpr (static_in_dim > 0 && static_in_dim <= 8) {
                            OutT sum{0};
                            [&]<std::size_t... J>(std::index_sequence<J...>) {
                                ((sum += static_cast<OutT>(row[J]) * static_cast<OutT>(in_ptr[J])), ...);
                            }(std::make_index_sequence<static_in_dim>{});
                            out_ptr[i] = sum;
                            continue;
                        }
                        if constexpr (std::is_same_v<MatT, OutT> && std::is_same_v<InT, OutT> &&
                                      simd::is_supported_v<OutT>) {
                            using V = simd::SimdVec<OutT>;
                            constexpr std::size_t W = V::width;
                            V vacc(OutT{0});
                            std::size_t j = 0;
                            for (; j + W <= in_dim; j += W) {
                                vacc += V::loadu(row + j) * V::loadu(in_ptr + j);
                            }
                            OutT sum = simd::reduce_add(vacc);
                            for (; j < in_dim; ++j) {
                                sum += row[j] * in_ptr[j];
                            }
                            out_ptr[i] = sum;
                            continue;
                        }
                        OutT acc0{0}, acc1{0}, acc2{0}, acc3{0};
                        std::size_t j = 0;
                        for (; j + 4 <= in_dim; j += 4) {
                            acc0 += static_cast<OutT>(row[j + 0]) * static_cast<OutT>(in_ptr[j + 0]);
                            acc1 += static_cast<OutT>(row[j + 1]) * static_cast<OutT>(in_ptr[j + 1]);
                            acc2 += static_cast<OutT>(row[j + 2]) * static_cast<OutT>(in_ptr[j + 2]);
                            acc3 += static_cast<OutT>(row[j + 3]) * static_cast<OutT>(in_ptr[j + 3]);
                        }
                        OutT sum = (acc0 + acc1) + (acc2 + acc3);
                        for (; j < in_dim; ++j) {
                            sum += static_cast<OutT>(row[j]) * static_cast<OutT>(in_ptr[j]);
                        }
                        out_ptr[i] = sum;
                    }
                }
            } else if constexpr (axis_idx == 1) {
                constexpr std::size_t static_in_dim = (InDim > 0) ? InDim : StaticNy;
                const std::size_t in_dim = (static_in_dim > 0) ? static_in_dim : ny;
                const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
                for (std::size_t k = 0; k < nz; ++k) {
                    const InT* KEISAN_RESTRICT in_k = in_tensor + k * (nx * in_dim);
                    OutT* KEISAN_RESTRICT out_k = out_tensor + k * (nx * od);
                    for (std::size_t j = 0; j < od; ++j) {
                        OutT* KEISAN_RESTRICT out_row = out_k + j * nx;
                        const MatT* KEISAN_RESTRICT row = op_matrix + j * in_dim;
                        scale_slice<StaticNx>(out_row, in_k, static_cast<OutT>(row[0]), nx);
                        for (std::size_t q = 1; q < in_dim; ++q) {
                            axpy_slice<StaticNx>(out_row, in_k + q * nx, static_cast<OutT>(row[q]), nx);
                        }
                    }
                }
            } else if constexpr (axis_idx == 2) {
                constexpr std::size_t static_nxy = (StaticNx > 0 && StaticNy > 0) ? (StaticNx * StaticNy) : 0;
                const std::size_t nxy = (static_nxy > 0) ? static_nxy : (nx * ny);
                constexpr std::size_t static_in_dim = (InDim > 0) ? InDim : StaticNz;
                const std::size_t in_dim = (static_in_dim > 0) ? static_in_dim : nz;
                const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
                for (std::size_t k = 0; k < od; ++k) {
                    OutT* KEISAN_RESTRICT out_plane = out_tensor + k * nxy;
                    const MatT* KEISAN_RESTRICT row = op_matrix + k * in_dim;
                    scale_slice<static_nxy>(out_plane, in_tensor, static_cast<OutT>(row[0]), nxy);
                    for (std::size_t r = 1; r < in_dim; ++r) {
                        axpy_slice<static_nxy>(out_plane, in_tensor + r * nxy, static_cast<OutT>(row[r]), nxy);
                    }
                }
            }
        }

        template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE inline void contract_axis_noalias(
            const MatT* KEISAN_RESTRICT op_matrix,
            const InT* KEISAN_RESTRICT in_tensor,
            OutT* KEISAN_RESTRICT out_tensor,
            std::size_t dim_x,
            std::size_t dim_y,
            std::size_t dim_z
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
            contract_axis_rect_noalias<AxisDir, AxisDim, AxisDim>(op_matrix, in_tensor, out_tensor, dim, dim_x, dim_y, dim_z);
        }
        template<auto AxisDir, std::size_t OutDim, std::size_t InDim>
        KEISAN_HOST_DEVICE inline void validate_contract_static_dims(
            [[maybe_unused]] std::size_t out_axis_dim,
            [[maybe_unused]] std::size_t dim_x,
            [[maybe_unused]] std::size_t dim_y,
            [[maybe_unused]] std::size_t dim_z,
            const char* out_msg,
            const char* in_x_msg,
            const char* in_y_msg,
            const char* in_z_msg
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            static_assert(axis_idx <= 2, "keisan: contract_axis Axis must be 0 (X), 1 (Y), or 2 (Z)");
            if constexpr (OutDim > 0) {
                KEISAN_DEVICE_ASSERT(out_axis_dim == OutDim, out_msg);
            }
            if constexpr (axis_idx == 0 && InDim > 0) {
                KEISAN_DEVICE_ASSERT(dim_x == InDim, in_x_msg);
            }
            if constexpr (axis_idx == 1 && InDim > 0) {
                KEISAN_DEVICE_ASSERT(dim_y == InDim, in_y_msg);
            }
            if constexpr (axis_idx == 2 && InDim > 0) {
                KEISAN_DEVICE_ASSERT(dim_z == InDim, in_z_msg);
            }
            (void)out_msg;
            (void)in_x_msg;
            (void)in_y_msg;
            (void)in_z_msg;
        }
    } // namespace detail

    // Rectangular 3D tensor contraction along AxisDir: op_matrix is (out_axis_dim x in_dim) row-major.
    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis_rectangular(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::span<OutT> scratch
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        detail::validate_contract_static_dims<AxisDir, OutDim, InDim>(
            out_axis_dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_rectangular",
            "keisan: dim_x must match InDim for Axis 0 contraction",
            "keisan: dim_y must match InDim for Axis 1 contraction",
            "keisan: dim_z must match InDim for Axis 2 contraction");

        if (dim_x == 0 || dim_y == 0 || dim_z == 0 || out_axis_dim == 0) return;

        KEISAN_DEVICE_ASSERT(op_matrix != nullptr, "keisan: null matrix pointer in contract_axis_rectangular");
        KEISAN_DEVICE_ASSERT(in_tensor != nullptr, "keisan: null input pointer in contract_axis_rectangular");
        KEISAN_DEVICE_ASSERT(out_tensor != nullptr, "keisan: null output pointer in contract_axis_rectangular");

        const std::size_t out_nx = (axis_idx == 0) ? out_axis_dim : dim_x;
        const std::size_t out_ny = (axis_idx == 1) ? out_axis_dim : dim_y;
        const std::size_t out_nz = (axis_idx == 2) ? out_axis_dim : dim_z;

        std::size_t in_total = 0;
        std::size_t out_total = 0;
        if (!detail::checked_tensor_elements(dim_x, dim_y, dim_z, in_total) ||
            !detail::checked_tensor_elements(out_nx, out_ny, out_nz, out_total)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular dimensions overflow");
            return;
        }
        if (in_total > std::numeric_limits<std::size_t>::max() / sizeof(InT) ||
            out_total > std::numeric_limits<std::size_t>::max() / sizeof(OutT)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular byte size overflow");
            return;
        }

        const std::size_t in_axis_dim = (axis_idx == 0) ? dim_x : ((axis_idx == 1) ? dim_y : dim_z);
        const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
        if (in_axis_dim > 0 && od > std::numeric_limits<std::size_t>::max() / in_axis_dim) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular operator dimensions overflow");
            return;
        }
        const std::size_t op_elems = od * in_axis_dim;
        if (op_elems > std::numeric_limits<std::size_t>::max() / sizeof(MatT)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular operator byte size overflow");
            return;
        }
        const bool aliased =
            detail::memory_ranges_overlap(in_tensor, in_total * sizeof(InT), out_tensor, out_total * sizeof(OutT)) ||
            detail::memory_ranges_overlap(op_matrix, op_elems * sizeof(MatT), out_tensor, out_total * sizeof(OutT));
        if (aliased) {
            detail::with_overlap_scratch<OutT, 1024>(
                out_total, scratch,
                "keisan: contract_axis_rectangular aliasing scratch/buffer error",
                [&](OutT* buf) {
                    detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, buf, out_axis_dim, dim_x, dim_y, dim_z);
                },
                [&](const OutT* buf) {
                    for (std::size_t idx = 0; idx < out_total; ++idx) {
                        if constexpr (!std::is_same_v<InT, OutT> && std::is_trivially_destructible_v<OutT>) {
                            ::new (static_cast<void*>(out_tensor + idx)) OutT(buf[idx]);
                        } else {
                            out_tensor[idx] = buf[idx];
                        }
                    }
                }
            );
            return;
        }

        detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor, out_axis_dim, dim_x, dim_y, dim_z);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis_rectangular(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z = 1
    ) {
        contract_axis_rectangular<AxisDir, OutDim, InDim>(
            op_matrix, in_tensor, out_tensor, out_axis_dim, dim_x, dim_y, dim_z, std::span<OutT>{});
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT,
             std::size_t MatrixExtent, std::size_t InExtent, std::size_t OutExtent>
    KEISAN_HOST_DEVICE inline void contract_axis_rectangular(
        std::span<MatT, MatrixExtent> op_matrix,
        std::span<InT, InExtent> in_tensor,
        std::span<OutT, OutExtent> out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z = 1,
        std::span<OutT> scratch = {}
    ) {
        detail::validate_contract_static_dims<AxisDir, OutDim, InDim>(
            out_axis_dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_rectangular",
            "keisan: dim_x must match InDim for Axis 0 contraction",
            "keisan: dim_y must match InDim for Axis 1 contraction",
            "keisan: dim_z must match InDim for Axis 2 contraction");
        if (dim_x == 0 || dim_y == 0 || dim_z == 0 || out_axis_dim == 0) return;
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t in_dim = (InDim > 0) ? InDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
        const std::size_t out_nx = (axis_idx == 0) ? od : dim_x;
        const std::size_t out_ny = (axis_idx == 1) ? od : dim_y;
        const std::size_t out_nz = (axis_idx == 2) ? od : dim_z;

        std::size_t in_total = 0;
        std::size_t out_total = 0;
        if (!detail::checked_tensor_elements(dim_x, dim_y, dim_z, in_total) ||
            !detail::checked_tensor_elements(out_nx, out_ny, out_nz, out_total) ||
            od > std::numeric_limits<std::size_t>::max() / in_dim) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular span dimensions overflow");
            return;
        }
        if (op_matrix.size() < od * in_dim || in_tensor.size() < in_total || out_tensor.size() < out_total) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_rectangular span size too small");
            return;
        }
        contract_axis_rectangular<AxisDir, OutDim, InDim>(
            op_matrix.data(), in_tensor.data(), out_tensor.data(), out_axis_dim, dim_x, dim_y, dim_z, scratch);
    }

    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        [[maybe_unused]] std::size_t dim_x,
        [[maybe_unused]] std::size_t dim_y,
        [[maybe_unused]] std::size_t dim_z = 1
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        contract_axis_rectangular<AxisDir, AxisDim, AxisDim>(op_matrix, in_tensor, out_tensor, dim, dim_x, dim_y, dim_z);
    }

    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT,
             std::size_t MatrixExtent, std::size_t InExtent, std::size_t OutExtent>
    KEISAN_HOST_DEVICE inline void contract_axis(
        std::span<MatT, MatrixExtent> op_matrix,
        std::span<InT, InExtent> in_tensor,
        std::span<OutT, OutExtent> out_tensor,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z = 1,
        std::span<OutT> scratch = {}
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        detail::validate_contract_static_dims<AxisDir, AxisDim, AxisDim>(
            dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_rectangular",
            "keisan: dim_x must match InDim for Axis 0 contraction",
            "keisan: dim_y must match InDim for Axis 1 contraction",
            "keisan: dim_z must match InDim for Axis 2 contraction");
        if (dim_x == 0 || dim_y == 0 || dim_z == 0) return;
        if (dim_x > std::numeric_limits<std::size_t>::max() / dim_y ||
            (dim_x * dim_y) > std::numeric_limits<std::size_t>::max() / dim_z ||
            dim > std::numeric_limits<std::size_t>::max() / dim) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis span dimensions overflow");
            return;
        }
        const std::size_t total = dim_x * dim_y * dim_z;
        if (op_matrix.size() < dim * dim || in_tensor.size() < total || out_tensor.size() < total) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis span size too small");
            return;
        }
        contract_axis_rectangular<AxisDir, AxisDim, AxisDim>(
            op_matrix.data(), in_tensor.data(), out_tensor.data(), dim, dim_x, dim_y, dim_z, scratch);
    }

    namespace detail {
        struct BatchedContractMeta {
            std::size_t in_elem = 0;
            std::size_t out_elem = 0;
            std::size_t total_in = 0;
            std::size_t total_out = 0;
            std::size_t op_elems = 0;
            bool op_aliased = false;
            bool aliased = false;
            bool in_place_stack = false;
        };

        template<auto AxisDir, std::size_t OutDim, std::size_t InDim, typename MatT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE inline bool compute_batched_contract_dims(
            std::size_t out_axis_dim,
            std::size_t dim_x,
            std::size_t dim_y,
            std::size_t dim_z,
            std::size_t batch_size,
            BatchedContractMeta& meta,
            const char* dim_overflow_msg,
            const char* batch_overflow_msg
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
            const std::size_t in_dim = (InDim > 0) ? InDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
            const std::size_t out_nx = (axis_idx == 0) ? od : dim_x;
            const std::size_t out_ny = (axis_idx == 1) ? od : dim_y;
            const std::size_t out_nz = (axis_idx == 2) ? od : dim_z;

            if (!detail::checked_tensor_elements(dim_x, dim_y, dim_z, meta.in_elem) ||
                !detail::checked_tensor_elements(out_nx, out_ny, out_nz, meta.out_elem) ||
                od > std::numeric_limits<std::size_t>::max() / in_dim) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, dim_overflow_msg);
                return false;
            }
            if (batch_size > std::numeric_limits<std::size_t>::max() / meta.in_elem ||
                batch_size > std::numeric_limits<std::size_t>::max() / meta.out_elem) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, batch_overflow_msg);
                return false;
            }
            meta.total_in = batch_size * meta.in_elem;
            meta.total_out = batch_size * meta.out_elem;
            meta.op_elems = od * in_dim;
            if (meta.total_in > std::numeric_limits<std::size_t>::max() / sizeof(InT) ||
                meta.total_out > std::numeric_limits<std::size_t>::max() / sizeof(OutT) ||
                meta.op_elems > std::numeric_limits<std::size_t>::max() / sizeof(MatT)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched byte size overflow");
                return false;
            }
            return true;
        }

        template<auto AxisDir, std::size_t OutDim, std::size_t InDim, std::size_t StackCap = 1024,
                 typename MatT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE inline bool compute_batched_contract_meta(
            const MatT* op_matrix,
            const InT* in_tensor,
            const OutT* out_tensor,
            std::size_t out_axis_dim,
            std::size_t dim_x,
            std::size_t dim_y,
            std::size_t dim_z,
            std::size_t batch_size,
            BatchedContractMeta& meta
        ) {
            if (!compute_batched_contract_dims<AxisDir, OutDim, InDim, MatT, InT, OutT>(
                    out_axis_dim, dim_x, dim_y, dim_z, batch_size, meta,
                    "keisan: contract_axis_batched dimensions overflow",
                    "keisan: contract_axis_batched batch size overflow")) {
                return false;
            }
            meta.op_aliased = detail::memory_ranges_overlap(
                op_matrix, meta.op_elems * sizeof(MatT), out_tensor, meta.total_out * sizeof(OutT));
            meta.aliased = detail::memory_ranges_overlap(
                in_tensor, meta.total_in * sizeof(InT), out_tensor, meta.total_out * sizeof(OutT)) || meta.op_aliased;
            meta.in_place_stack = !meta.op_aliased &&
                static_cast<const void*>(in_tensor) == static_cast<const void*>(out_tensor) &&
                sizeof(OutT) <= sizeof(InT) &&
                meta.in_elem == meta.out_elem && meta.out_elem <= StackCap;
            return true;
        }
    } // namespace detail

    // Batched rectangular 3D tensor contraction across batch_size elements.
    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        std::span<OutT> scratch = {}
    ) {
        detail::validate_contract_static_dims<AxisDir, OutDim, InDim>(
            out_axis_dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_batched",
            "keisan: dim_x must match InDim for Axis 0 batched contraction",
            "keisan: dim_y must match InDim for Axis 1 batched contraction",
            "keisan: dim_z must match InDim for Axis 2 batched contraction");

        if (batch_size == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0 || out_axis_dim == 0) return;

        KEISAN_DEVICE_ASSERT(op_matrix != nullptr, "keisan: null matrix pointer in contract_axis_batched");
        KEISAN_DEVICE_ASSERT(in_tensor != nullptr, "keisan: null input pointer in contract_axis_batched");
        KEISAN_DEVICE_ASSERT(out_tensor != nullptr, "keisan: null output pointer in contract_axis_batched");

        constexpr std::size_t STACK_TOTAL_CAP = 1024;
        detail::BatchedContractMeta meta;
        if (!detail::compute_batched_contract_meta<AxisDir, OutDim, InDim, STACK_TOTAL_CAP>(
                op_matrix, in_tensor, out_tensor, out_axis_dim, dim_x, dim_y, dim_z, batch_size, meta)) {
            return;
        }
        const std::size_t in_elem = meta.in_elem;
        const std::size_t out_elem = meta.out_elem;
        const std::size_t total_out = meta.total_out;

        if (meta.aliased) {
            if (meta.in_place_stack) {
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                #pragma omp parallel for schedule(static) if(sizeof(OutT) == sizeof(InT) && batch_size >= 64 && total_out >= 4096)
                for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(batch_size); ++b_s) {
                    const std::size_t b = static_cast<std::size_t>(b_s);
                    OutT local_buf[STACK_TOTAL_CAP];
                    const InT* in_b = in_tensor + b * in_elem;
                    OutT* out_b = out_tensor + b * out_elem;
                    detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(op_matrix, in_b, local_buf, out_axis_dim, dim_x, dim_y, dim_z);
                    for (std::size_t idx = 0; idx < out_elem; ++idx) {
                        if constexpr (!std::is_same_v<InT, OutT> && std::is_trivially_destructible_v<OutT>) {
                            ::new (static_cast<void*>(out_b + idx)) OutT(local_buf[idx]);
                        } else {
                            out_b[idx] = local_buf[idx];
                        }
                    }
                }
#else
                OutT local_buf[STACK_TOTAL_CAP];
                for (std::size_t b = 0; b < batch_size; ++b) {
                    const InT* in_b = in_tensor + b * in_elem;
                    OutT* out_b = out_tensor + b * out_elem;
                    detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(op_matrix, in_b, local_buf, out_axis_dim, dim_x, dim_y, dim_z);
                    for (std::size_t idx = 0; idx < out_elem; ++idx) {
                        if constexpr (!std::is_same_v<InT, OutT> && std::is_trivially_destructible_v<OutT>) {
                            ::new (static_cast<void*>(out_b + idx)) OutT(local_buf[idx]);
                        } else {
                            out_b[idx] = local_buf[idx];
                        }
                    }
                }
#endif
                return;
            }
            detail::with_overlap_scratch<OutT, STACK_TOTAL_CAP>(
                total_out, scratch,
                "keisan: contract_axis_batched aliased buffer exceeds stack capacity",
                [&](OutT* buf) {
                    for (std::size_t b = 0; b < batch_size; ++b) {
                        detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(
                            op_matrix, in_tensor + b * in_elem, buf + b * out_elem, out_axis_dim, dim_x, dim_y, dim_z);
                    }
                },
                [&](const OutT* buf) {
                    for (std::size_t idx = 0; idx < total_out; ++idx) {
                        if constexpr (!std::is_same_v<InT, OutT> && std::is_trivially_destructible_v<OutT>) {
                            ::new (static_cast<void*>(out_tensor + idx)) OutT(buf[idx]);
                        } else {
                            out_tensor[idx] = buf[idx];
                        }
                    }
                }
            );
            return;
        }

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        #pragma omp parallel for schedule(static) if(batch_size >= 64 && total_out >= 4096)
        for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(batch_size); ++b_s) {
            const std::size_t b = static_cast<std::size_t>(b_s);
            detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(
                op_matrix, in_tensor + b * in_elem, out_tensor + b * out_elem, out_axis_dim, dim_x, dim_y, dim_z);
        }
#else
        for (std::size_t b = 0; b < batch_size; ++b) {
            detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(
                op_matrix, in_tensor + b * in_elem, out_tensor + b * out_elem, out_axis_dim, dim_x, dim_y, dim_z);
        }
#endif
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT,
             std::size_t MatrixExtent, std::size_t InExtent, std::size_t OutExtent>
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        std::span<MatT, MatrixExtent> op_matrix,
        std::span<InT, InExtent> in_tensor,
        std::span<OutT, OutExtent> out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        std::span<OutT> scratch = {}
    ) {
        detail::validate_contract_static_dims<AxisDir, OutDim, InDim>(
            out_axis_dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_batched",
            "keisan: dim_x must match InDim for Axis 0 batched contraction",
            "keisan: dim_y must match InDim for Axis 1 batched contraction",
            "keisan: dim_z must match InDim for Axis 2 batched contraction");
        if (batch_size == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0 || out_axis_dim == 0) return;
        detail::BatchedContractMeta meta;
        if (!detail::compute_batched_contract_dims<AxisDir, OutDim, InDim, MatT, InT, OutT>(
                out_axis_dim, dim_x, dim_y, dim_z, batch_size, meta,
                "keisan: contract_axis_batched span dimensions overflow",
                "keisan: contract_axis_batched span batch overflow")) {
            return;
        }
        if (op_matrix.size() < meta.op_elems || in_tensor.size() < meta.total_in || out_tensor.size() < meta.total_out) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_batched span size too small");
            return;
        }
        contract_axis_batched<AxisDir, OutDim, InDim>(
            op_matrix.data(), in_tensor.data(), out_tensor.data(), out_axis_dim, dim_x, dim_y, dim_z, batch_size, scratch);
    }

    // Batched square 3D tensor contraction across batch_size elements.
    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        std::span<OutT> scratch = {}
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        contract_axis_batched<AxisDir, AxisDim, AxisDim>(op_matrix, in_tensor, out_tensor, dim, dim_x, dim_y, dim_z, batch_size, scratch);
    }

    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT>
    inline void contract_axis_batched(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        WorkspaceArena& arena
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        detail::validate_contract_static_dims<AxisDir, AxisDim, AxisDim>(
            dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_batched",
            "keisan: dim_x must match InDim for Axis 0 batched contraction",
            "keisan: dim_y must match InDim for Axis 1 batched contraction",
            "keisan: dim_z must match InDim for Axis 2 batched contraction");
        if (batch_size == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0) return;
        constexpr std::size_t STACK_TOTAL_CAP = 1024;
        detail::BatchedContractMeta meta;
        if (!detail::compute_batched_contract_meta<AxisDir, AxisDim, AxisDim, STACK_TOTAL_CAP>(
                op_matrix, in_tensor, out_tensor, dim, dim_x, dim_y, dim_z, batch_size, meta)) {
            return;
        }
        if (meta.aliased && !meta.in_place_stack && meta.total_out > STACK_TOTAL_CAP) {
            auto scope = arena.scope();
            auto scratch = arena.allocate<OutT>(meta.total_out);
            contract_axis_batched<AxisDir, AxisDim>(op_matrix, in_tensor, out_tensor, dim_x, dim_y, dim_z, batch_size, scratch);
            return;
        }
        contract_axis_batched<AxisDir, AxisDim>(op_matrix, in_tensor, out_tensor, dim_x, dim_y, dim_z, batch_size, std::span<OutT>{});
    }

    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT,
             std::size_t MatrixExtent, std::size_t InExtent, std::size_t OutExtent>
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        std::span<MatT, MatrixExtent> op_matrix,
        std::span<InT, InExtent> in_tensor,
        std::span<OutT, OutExtent> out_tensor,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        std::span<OutT> scratch = {}
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        detail::validate_contract_static_dims<AxisDir, AxisDim, AxisDim>(
            dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_batched",
            "keisan: dim_x must match InDim for Axis 0 batched contraction",
            "keisan: dim_y must match InDim for Axis 1 batched contraction",
            "keisan: dim_z must match InDim for Axis 2 batched contraction");
        if (batch_size == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0) return;
        detail::BatchedContractMeta meta;
        if (!detail::compute_batched_contract_dims<AxisDir, AxisDim, AxisDim, MatT, InT, OutT>(
                dim, dim_x, dim_y, dim_z, batch_size, meta,
                "keisan: contract_axis_batched span dimensions overflow",
                "keisan: contract_axis_batched span batch overflow")) {
            return;
        }
        if (op_matrix.size() < meta.op_elems || in_tensor.size() < meta.total_in || out_tensor.size() < meta.total_out) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_batched span size too small");
            return;
        }
        contract_axis_batched<AxisDir, AxisDim>(op_matrix.data(), in_tensor.data(), out_tensor.data(), dim_x, dim_y, dim_z, batch_size, scratch);
    }

} // namespace keisan
