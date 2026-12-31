#pragma once

// keisan/tensor/matvec.hpp - Dense matvec, matvec_static, and transposed matvec

#include "../kcore.hpp"
#include "../kmem.hpp"
#include "../ksimd.hpp"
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
        template<std::size_t StaticCols = 0, typename MatT, typename VecInT, typename VecOutT>
        KEISAN_HOST_DEVICE inline VecOutT matvec_row_noalias(
            const MatT* KEISAN_RESTRICT row,
            const VecInT* KEISAN_RESTRICT x,
            std::size_t cols
        ) {
            if constexpr (StaticCols > 0 && StaticCols <= 8) {
                VecOutT sum{0};
                [&]<std::size_t... C>(std::index_sequence<C...>) {
                    ((sum = sum + static_cast<VecOutT>(row[C]) * static_cast<VecOutT>(x[C])), ...);
                }(std::make_index_sequence<StaticCols>{});
                return sum;
            }
            if constexpr (std::is_same_v<MatT, VecOutT> && std::is_same_v<VecInT, VecOutT> &&
                          simd::is_supported_v<VecOutT>) {
                using V = simd::SimdVec<VecOutT>;
                constexpr std::size_t W = V::width;
                V acc0(VecOutT{0});
                V acc1(VecOutT{0});
                const std::size_t vec2_end = cols - (cols % (2 * W));
                const std::size_t vec_end = cols - (cols % W);
                std::size_t c = 0;
                for (; c < vec2_end; c += 2 * W) {
                    acc0 += V::loadu(row + c) * V::loadu(x + c);
                    acc1 += V::loadu(row + c + W) * V::loadu(x + c + W);
                }
                for (; c < vec_end; c += W) {
                    acc0 += V::loadu(row + c) * V::loadu(x + c);
                }
                VecOutT sum = simd::reduce_add(acc0 + acc1);
                for (; c < cols; ++c) {
                    sum += row[c] * x[c];
                }
                return sum;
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
            return sum;
        }

        template<std::size_t Rows, std::size_t StaticCols = 0, typename MatT, typename VecInT, typename VecOutT>
        KEISAN_HOST_DEVICE inline void matvec_rows_noalias(
            const MatT* KEISAN_RESTRICT A,
            const VecInT* KEISAN_RESTRICT x,
            VecOutT* KEISAN_RESTRICT y,
            std::size_t r_begin,
            std::size_t cols,
            std::size_t row_stride
        ) {
            using V = simd::SimdVec<VecOutT>;
            constexpr std::size_t W = V::width;
            const MatT* KEISAN_RESTRICT rows[Rows];
            V acc[Rows];
            for (std::size_t i = 0; i < Rows; ++i) {
                rows[i] = A + (r_begin + i) * row_stride;
                acc[i] = V(VecOutT{0});
            }
            std::size_t c = 0;
            for (; c + W <= cols; c += W) {
                const V xv = V::loadu(x + c);
                for (std::size_t i = 0; i < Rows; ++i) {
                    acc[i] = simd::fma(V::loadu(rows[i] + c), xv, acc[i]);
                }
            }
            VecOutT sums[Rows];
            for (std::size_t i = 0; i < Rows; ++i) {
                sums[i] = simd::reduce_add(acc[i]);
            }
            for (; c < cols; ++c) {
                const VecOutT xv = static_cast<VecOutT>(x[c]);
                for (std::size_t i = 0; i < Rows; ++i) {
                    sums[i] += static_cast<VecOutT>(rows[i][c]) * xv;
                }
            }
            for (std::size_t i = 0; i < Rows; ++i) {
                y[r_begin + i] = sums[i];
            }
        }

        template<std::size_t StaticCols = 0, typename MatT, typename VecInT, typename VecOutT>
        KEISAN_HOST_DEVICE inline void matvec_row_block_noalias(
            const MatT* KEISAN_RESTRICT A,
            const VecInT* KEISAN_RESTRICT x,
            VecOutT* KEISAN_RESTRICT y,
            std::size_t r_begin,
            std::size_t r_end,
            std::size_t cols,
            std::size_t row_stride
        ) {
            if constexpr (!(StaticCols > 0 && StaticCols <= 8) &&
                          std::is_same_v<MatT, VecOutT> && std::is_same_v<VecInT, VecOutT> &&
                          simd::is_supported_v<VecOutT>) {
                if (r_end - r_begin == 8) {
                    matvec_rows_noalias<8, StaticCols>(A, x, y, r_begin, cols, row_stride);
                    return;
                }
                if (r_end - r_begin == 4) {
                    matvec_rows_noalias<4, StaticCols>(A, x, y, r_begin, cols, row_stride);
                    return;
                }
            }
            for (std::size_t r = r_begin; r < r_end; ++r) {
                y[r] = matvec_row_noalias<StaticCols, MatT, VecInT, VecOutT>(
                    A + r * row_stride, x, cols);
            }
        }

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        template<std::size_t StaticCols = 0, typename MatT, typename VecInT, typename VecOutT>
        inline void matvec_parallel_noalias(
            const MatT* KEISAN_RESTRICT A,
            const VecInT* KEISAN_RESTRICT x,
            VecOutT* KEISAN_RESTRICT y,
            std::size_t rows,
            std::size_t cols,
            std::size_t row_stride
        ) {
            const std::size_t num_blocks = (rows + 7) / 8;
            #pragma omp parallel for schedule(static)
            for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(num_blocks); ++b_s) {
                const std::size_t r_begin = static_cast<std::size_t>(b_s) * 8;
                const std::size_t r_end = (r_begin + 8 < rows) ? (r_begin + 8) : rows;
                matvec_row_block_noalias<StaticCols>(A, x, y, r_begin, r_end, cols, row_stride);
            }
        }
#endif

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
            if (rows == 0 || cols == 0) {
                return;
            }
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            constexpr std::size_t kParallelElems = 1u << 18;
            const bool use_parallel = rows >= 128 && cols >= 1 &&
                ((cols >= kParallelElems) || (rows >= (kParallelElems + cols - 1) / cols));
            if (use_parallel) {
                matvec_parallel_noalias<StaticCols>(A, x, y, rows, cols, row_stride);
                return;
            }
#endif
            const std::size_t num_blocks = (rows + 7) / 8;
            for (std::size_t b = 0; b < num_blocks; ++b) {
                const std::size_t r_begin = b * 8;
                const std::size_t r_end = (r_begin + 8 < rows) ? (r_begin + 8) : rows;
                matvec_row_block_noalias<StaticCols>(A, x, y, r_begin, r_end, cols, row_stride);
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
        const bool aliased = (static_cast<const void*>(input_vec) == static_cast<const void*>(output_vec)) ||
                             (static_cast<const void*>(matrix) == static_cast<const void*>(output_vec)) ||
                             detail::memory_ranges_overlap(input_vec, matrix_cols * sizeof(VecInT), output_vec, matrix_rows * sizeof(VecOutT)) ||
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
        const bool aliased = (static_cast<const void*>(input_vec) == static_cast<const void*>(output_vec)) ||
                             (static_cast<const void*>(matrix) == static_cast<const void*>(output_vec)) ||
                             detail::memory_ranges_overlap(input_vec, matrix_rows * sizeof(VecInT), output_vec, matrix_cols * sizeof(VecOutT)) ||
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

} // namespace keisan
