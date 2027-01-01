#pragma once

// keisan/gemm/gemm.hpp
// General cache-blocked Level-3 BLAS GEMM:
//   C = alpha * op(A) * op(B) + beta * C
// using L1/L2/L3 panel packing and register-tiled MR x NR micro-kernels.

#include "micro_kernel.hpp"
#include "../kcore.hpp"
#include "../kmem.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace keisan {

    namespace detail {

        [[nodiscard]] inline bool gemm_ranges_overlap(
            const void* a, std::size_t a_bytes,
            const void* b, std::size_t b_bytes
        ) noexcept {
            if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) {
                return false;
            }
            const auto pa = reinterpret_cast<std::uintptr_t>(a);
            const auto pb = reinterpret_cast<std::uintptr_t>(b);
            if (pa <= pb) {
                return (pb - pa) < a_bytes;
            }
            return (pa - pb) < b_bytes;
        }

        struct GemmAlignedPanelDeleter {
            std::size_t align = kGemmPanelAlignment;
            void operator()(void* ptr) const noexcept {
                if (ptr != nullptr) {
                    ::operator delete(ptr, std::align_val_t{align});
                }
            }
        };

        template<typename T>
        inline void gemm_small_store_elem(
            T* c_ptr,
            T alpha,
            T acc,
            T beta
        ) noexcept {
            if (beta == T{0}) {
                *c_ptr = alpha * acc;
            } else {
                *c_ptr = alpha * acc + beta * (*c_ptr);
            }
        }

        // Pack-free small-GEMM fast path preserving exact alpha/beta semantics,
        // zero out-of-bounds reads/writes, and zero read of C when beta == 0.
        template<typename T>
        inline void gemm_small_noalias(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* KEISAN_RESTRICT C,
            std::size_t ldc
        ) noexcept {
            if (m == 0 || n == 0) {
                return;
            }
            if (k == 0 || alpha == T{0}) {
                gemm_scale_tile_zero_alpha(m, n, beta, C, ldc);
                return;
            }

            if constexpr (simd::is_supported_v<T> &&
                          (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                const V alpha_v(alpha);
                const V beta_v(beta);

                if (op_b == Transpose::NoTrans) {
                    const std::size_t n_main = gemm_round_down_mult(n, W);
                    const std::size_t k_main = k - (k % kGemmMicroKernelKUnroll);
                    for (std::size_t i = 0; i < m; ++i) {
                        T* c_row = C + i * ldc;
                        for (std::size_t j = 0; j < n_main; j += W) {
                            V acc(T{0});
                            std::size_t p = 0;
                            if (op_a == Transpose::NoTrans) {
                                const T* a_row = A + i * lda;
                                for (; p < k_main; p += kGemmMicroKernelKUnroll) {
                                    acc = simd::fma(V(a_row[p + 0]), V::loadu(B + (p + 0) * ldb + j), acc);
                                    acc = simd::fma(V(a_row[p + 1]), V::loadu(B + (p + 1) * ldb + j), acc);
                                    acc = simd::fma(V(a_row[p + 2]), V::loadu(B + (p + 2) * ldb + j), acc);
                                    acc = simd::fma(V(a_row[p + 3]), V::loadu(B + (p + 3) * ldb + j), acc);
                                }
                                for (; p < k; ++p) {
                                    acc = simd::fma(V(a_row[p]), V::loadu(B + p * ldb + j), acc);
                                }
                            } else {
                                for (; p < k_main; p += kGemmMicroKernelKUnroll) {
                                    acc = simd::fma(V(A[(p + 0) * lda + i]), V::loadu(B + (p + 0) * ldb + j), acc);
                                    acc = simd::fma(V(A[(p + 1) * lda + i]), V::loadu(B + (p + 1) * ldb + j), acc);
                                    acc = simd::fma(V(A[(p + 2) * lda + i]), V::loadu(B + (p + 2) * ldb + j), acc);
                                    acc = simd::fma(V(A[(p + 3) * lda + i]), V::loadu(B + (p + 3) * ldb + j), acc);
                                }
                                for (; p < k; ++p) {
                                    acc = simd::fma(V(A[p * lda + i]), V::loadu(B + p * ldb + j), acc);
                                }
                            }
                            if (beta == T{0}) {
                                (alpha_v * acc).storeu(c_row + j);
                            } else {
                                (alpha_v * acc + beta_v * V::loadu(c_row + j)).storeu(c_row + j);
                            }
                        }
                        for (std::size_t j = n_main; j < n; ++j) {
                            T acc{0};
                            if (op_a == Transpose::NoTrans) {
                                const T* a_row = A + i * lda;
                                for (std::size_t p = 0; p < k; ++p) {
                                    acc = gemm_fma_scalar(a_row[p], B[p * ldb + j], acc);
                                }
                            } else {
                                for (std::size_t p = 0; p < k; ++p) {
                                    acc = gemm_fma_scalar(A[p * lda + i], B[p * ldb + j], acc);
                                }
                            }
                            gemm_small_store_elem(c_row + j, alpha, acc, beta);
                        }
                    }
                    return;
                }

                if (op_a == Transpose::NoTrans) {
                    // op_a == NoTrans, op_b == Trans: contiguous SIMD dot product along k.
                    const std::size_t k_main = gemm_round_down_mult(k, W);
                    for (std::size_t i = 0; i < m; ++i) {
                        const T* a_row = A + i * lda;
                        T* c_row = C + i * ldc;
                        for (std::size_t j = 0; j < n; ++j) {
                            const T* b_row = B + j * ldb;
                            V acc_v(T{0});
                            std::size_t p = 0;
                            for (; p < k_main; p += W) {
                                acc_v = simd::fma(V::loadu(a_row + p), V::loadu(b_row + p), acc_v);
                            }
                            T acc = simd::reduce_add(acc_v);
                            for (; p < k; ++p) {
                                acc = gemm_fma_scalar(a_row[p], b_row[p], acc);
                            }
                            gemm_small_store_elem(c_row + j, alpha, acc, beta);
                        }
                    }
                    return;
                }
            }

            const bool conj_a = (op_a == Transpose::ConjTrans);
            const bool conj_b = (op_b == Transpose::ConjTrans);
            if (op_a == Transpose::NoTrans) {
                if (op_b == Transpose::NoTrans) {
                    for (std::size_t i = 0; i < m; ++i) {
                        const T* a_row = A + i * lda;
                        T* c_row = C + i * ldc;
                        for (std::size_t j = 0; j < n; ++j) {
                            T acc{0};
                            for (std::size_t p = 0; p < k; ++p) {
                                acc = acc + a_row[p] * B[p * ldb + j];
                            }
                            gemm_small_store_elem(c_row + j, alpha, acc, beta);
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < m; ++i) {
                        const T* a_row = A + i * lda;
                        T* c_row = C + i * ldc;
                        for (std::size_t j = 0; j < n; ++j) {
                            const T* b_row = B + j * ldb;
                            T acc{0};
                            for (std::size_t p = 0; p < k; ++p) {
                                acc = acc + a_row[p] * gemm_maybe_conj(b_row[p], conj_b);
                            }
                            gemm_small_store_elem(c_row + j, alpha, acc, beta);
                        }
                    }
                }
            } else {
                if (op_b == Transpose::NoTrans) {
                    for (std::size_t i = 0; i < m; ++i) {
                        T* c_row = C + i * ldc;
                        for (std::size_t j = 0; j < n; ++j) {
                            T acc{0};
                            for (std::size_t p = 0; p < k; ++p) {
                                acc = acc + gemm_maybe_conj(A[p * lda + i], conj_a) * B[p * ldb + j];
                            }
                            gemm_small_store_elem(c_row + j, alpha, acc, beta);
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < m; ++i) {
                        T* c_row = C + i * ldc;
                        for (std::size_t j = 0; j < n; ++j) {
                            const T* b_row = B + j * ldb;
                            T acc{0};
                            for (std::size_t p = 0; p < k; ++p) {
                                acc = acc + gemm_maybe_conj(A[p * lda + i], conj_a) *
                                      gemm_maybe_conj(b_row[p], conj_b);
                            }
                            gemm_small_store_elem(c_row + j, alpha, acc, beta);
                        }
                    }
                }
            }
        }

        template<typename T>
        inline void gemm_blocked_noalias(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* KEISAN_RESTRICT C,
            std::size_t ldc,
            T* pack_a_buf,
            T* pack_b_buf,
            const GemmBlockParams& params
        ) noexcept {
            if (m == 0 || n == 0) {
                return;
            }
            if (k == 0 || alpha == T{0}) {
                gemm_scale_tile_zero_alpha(m, n, beta, C, ldc);
                return;
            }

            const std::size_t mr = params.mr == 0 ? 1 : params.mr;
            const std::size_t nr = params.nr == 0 ? 1 : params.nr;
            const std::size_t mc_blk = params.mc == 0 ? m : std::max(params.mc, mr);
            const std::size_t kc_blk = params.kc == 0 ? k : params.kc;
            const std::size_t nc_blk = params.nc == 0 ? n : std::max(params.nc, nr);

            for (std::size_t jc = 0; jc < n; jc += nc_blk) {
                const std::size_t nb = std::min(nc_blk, n - jc);
                for (std::size_t pc = 0; pc < k; pc += kc_blk) {
                    const std::size_t kb = std::min(kc_blk, k - pc);
                    const T beta_step = (pc == 0) ? beta : T{1};

                    const T* b_tile = (op_b == Transpose::NoTrans)
                        ? (B + pc * ldb + jc)
                        : (B + jc * ldb + pc);

                    if constexpr (is_gemm_planar_complex_v<T>) {
                        using Real = gemm_complex_real_t<T>;
                        Real* pack_a_real = reinterpret_cast<Real*>(pack_a_buf);
                        Real* pack_b_real = reinterpret_cast<Real*>(pack_b_buf);
                        pack_panel_b_complex_planar(op_b, b_tile, ldb, kb, nb, nr, pack_b_real);

                        for (std::size_t ic = 0; ic < m; ic += mc_blk) {
                            const std::size_t mb = std::min(mc_blk, m - ic);
                            const T* a_tile = (op_a == Transpose::NoTrans)
                                ? (A + ic * lda + pc)
                                : (A + pc * lda + ic);
                            pack_panel_a_complex_planar(op_a, a_tile, lda, mb, kb, mr, pack_a_real);

                            for (std::size_t jr = 0; jr < nb; jr += nr) {
                                const std::size_t valid_n = std::min(nr, nb - jr);
                                const Real* b_re = pack_b_real + 2 * jr * kb;
                                const Real* b_im = b_re + nr * kb;
                                for (std::size_t ir = 0; ir < mb; ir += mr) {
                                    const std::size_t valid_m = std::min(mr, mb - ir);
                                    const Real* a_re = pack_a_real + 2 * ir * kb;
                                    const Real* a_im = a_re + mr * kb;
                                    dispatch_gemm_micro_kernel_complex_planar(
                                        mr, nr, kb,
                                        alpha, a_re, a_im, b_re, b_im,
                                        beta_step,
                                        C + (ic + ir) * ldc + (jc + jr), ldc,
                                        valid_m, valid_n
                                    );
                                }
                            }
                        }
                    } else {
                        pack_panel_b(op_b, b_tile, ldb, kb, nb, nr, pack_b_buf);

                        for (std::size_t ic = 0; ic < m; ic += mc_blk) {
                            const std::size_t mb = std::min(mc_blk, m - ic);
                            const T* a_tile = (op_a == Transpose::NoTrans)
                                ? (A + ic * lda + pc)
                                : (A + pc * lda + ic);
                            pack_panel_a(op_a, a_tile, lda, mb, kb, mr, pack_a_buf);

                            for (std::size_t jr = 0; jr < nb; jr += nr) {
                                const std::size_t valid_n = std::min(nr, nb - jr);
                                const T* b_micro = pack_b_buf + jr * kb;
                                for (std::size_t ir = 0; ir < mb; ir += mr) {
                                    const std::size_t valid_m = std::min(mr, mb - ir);
                                    const T* a_micro = pack_a_buf + ir * kb;
                                    dispatch_gemm_micro_kernel(
                                        mr, nr, kb,
                                        alpha, a_micro, b_micro,
                                        beta_step,
                                        C + (ic + ir) * ldc + (jc + jr), ldc,
                                        valid_m, valid_n
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        template<typename T>
        inline void gemm_noalias_exec(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* KEISAN_RESTRICT C,
            std::size_t ldc,
            T* pack_a_buf,
            T* pack_b_buf,
            const GemmBlockParams& params,
            bool use_small
        ) noexcept {
            if (use_small) {
                gemm_small_noalias(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc
                );
                return;
            }
            gemm_blocked_noalias(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                pack_a_buf, pack_b_buf, params
            );
        }

        template<typename T>
        inline void gemm_validate(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            const T* C,
            std::size_t ldc
        ) {
#if !defined(KEISAN_NO_CHECKS)
            const GemmCheckStatus st = check_gemm_matrix_args(
                op_a != Transpose::NoTrans,
                op_b != Transpose::NoTrans,
                m, n, k, A, lda, B, ldb, C, ldc
            );
            if (st != GemmCheckStatus::ok) {
                if (st == GemmCheckStatus::null_pointer) {
                    const char* msg = (C == nullptr)
                        ? "keisan: gemm null output pointer C"
                        : "keisan: gemm null input pointer A or B";
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, msg);
                } else if (ldc < n) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm ldc must be >= n");
                } else {
                    const std::size_t min_lda = (op_a == Transpose::NoTrans) ? k : m;
                    const char* msg = (lda < min_lda)
                        ? "keisan: gemm lda smaller than required inner stride"
                        : "keisan: gemm ldb smaller than required inner stride";
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, msg);
                }
                return;
            }
#else
            (void)op_a; (void)op_b; (void)m; (void)n; (void)k;
            (void)A; (void)lda; (void)B; (void)ldb; (void)C; (void)ldc;
#endif
        }

        template<typename T>
        [[nodiscard]] inline std::size_t gemm_matrix_span_bytes(
            std::size_t rows, std::size_t cols, std::size_t ld
        ) noexcept {
            std::size_t bytes = 0;
            const auto st = view_byte_span_2d_checked(rows, cols, ld, sizeof(T), bytes);
            return (st == ViewSpanStatus::ok) ? bytes : std::numeric_limits<std::size_t>::max();
        }

        template<typename T>
        inline void gemm_noalias_with_panels(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* C,
            std::size_t ldc,
            T* pack_a_buf,
            T* pack_b_buf,
            const GemmBlockParams& params
        ) noexcept {
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            const std::size_t a_rows = (op_a == Transpose::NoTrans) ? m : k;
            const std::size_t a_cols = (op_a == Transpose::NoTrans) ? k : m;
            const std::size_t b_rows = (op_b == Transpose::NoTrans) ? k : n;
            const std::size_t b_cols = (op_b == Transpose::NoTrans) ? n : k;
            std::size_t a_bytes = 0;
            std::size_t b_bytes = 0;
            std::size_t c_bytes = 0;
            const bool a_ok = view_byte_span_2d_checked(a_rows, a_cols, lda, sizeof(T), a_bytes) == ViewSpanStatus::ok;
            const bool b_ok = view_byte_span_2d_checked(b_rows, b_cols, ldb, sizeof(T), b_bytes) == ViewSpanStatus::ok;
            const bool c_ok = view_byte_span_2d_checked(m, n, ldc, sizeof(T), c_bytes) == ViewSpanStatus::ok;
            KEISAN_ASSERT_MSG(a_ok && b_ok && c_ok, "keisan: gemm byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(C, c_bytes, A, a_bytes);
            KEISAN_ASSERT_NO_ALIAS(C, c_bytes, B, b_bytes);
#endif
            const bool use_small = gemm_should_use_small_fast_path(m, n, k);
            gemm_noalias_exec(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                pack_a_buf, pack_b_buf, params, use_small
            );
        }

        template<typename T>
        inline void gemm_dispatch_with_panels(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* C,
            std::size_t ldc,
            T* pack_a_buf,
            T* pack_b_buf,
            const GemmBlockParams& params
        ) {
            const std::size_t a_rows = (op_a == Transpose::NoTrans) ? m : k;
            const std::size_t a_cols = (op_a == Transpose::NoTrans) ? k : m;
            const std::size_t b_rows = (op_b == Transpose::NoTrans) ? k : n;
            const std::size_t b_cols = (op_b == Transpose::NoTrans) ? n : k;
            std::size_t a_bytes = 0;
            std::size_t b_bytes = 0;
            std::size_t c_bytes = 0;
            const ViewSpanStatus a_st = view_byte_span_2d_checked(a_rows, a_cols, lda, sizeof(T), a_bytes);
            const ViewSpanStatus b_st = view_byte_span_2d_checked(b_rows, b_cols, ldb, sizeof(T), b_bytes);
            const ViewSpanStatus c_st = view_byte_span_2d_checked(m, n, ldc, sizeof(T), c_bytes);

            const bool use_small = gemm_should_use_small_fast_path(m, n, k);
            const bool aliases =
                check_view_disjoint(reinterpret_cast<std::uintptr_t>(C), c_bytes, c_st,
                                    reinterpret_cast<std::uintptr_t>(A), a_bytes, a_st) != AliasPreconditionStatus::ok ||
                check_view_disjoint(reinterpret_cast<std::uintptr_t>(C), c_bytes, c_st,
                                    reinterpret_cast<std::uintptr_t>(B), b_bytes, b_st) != AliasPreconditionStatus::ok;

            if (!aliases) {
                gemm_noalias_exec(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                    pack_a_buf, pack_b_buf, params, use_small
                );
                return;
            }

            // Aliasing path: compute into a temporary dense buffer, then copy back to C.
            std::size_t mn = 0;
            if (mul_overflows(m, n, mn)) {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: gemm aliasing temp buffer overflow");
                return;
            }
            constexpr std::size_t STACK_TMP_CAP = 1024;
            if (mn <= STACK_TMP_CAP) {
                alignas(64) T tmp[STACK_TMP_CAP];
                if (beta != T{0}) {
                    for (std::size_t i = 0; i < m; ++i) {
                        for (std::size_t j = 0; j < n; ++j) {
                            tmp[i * n + j] = C[i * ldc + j];
                        }
                    }
                }
                gemm_noalias_exec(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, tmp, n,
                    pack_a_buf, pack_b_buf, params, use_small
                );
                for (std::size_t i = 0; i < m; ++i) {
                    for (std::size_t j = 0; j < n; ++j) {
                        C[i * ldc + j] = tmp[i * n + j];
                    }
                }
                return;
            }
#if defined(KEISAN_STRICT_ZERO_MALLOC)
            KEISAN_THROW_BAD_ALLOC("keisan: gemm aliasing fallback disabled under KEISAN_STRICT_ZERO_MALLOC");
            return;
#else
            std::unique_ptr<T[]> tmp(new (std::nothrow) T[mn]);
            if (!tmp) {
                KEISAN_THROW_BAD_ALLOC("keisan: gemm aliasing temp allocation failed");
                return;
            }
            if (beta != T{0}) {
                for (std::size_t i = 0; i < m; ++i) {
                    for (std::size_t j = 0; j < n; ++j) {
                        tmp[i * n + j] = C[i * ldc + j];
                    }
                }
            }
            gemm_noalias_exec(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, tmp.get(), n,
                pack_a_buf, pack_b_buf, params, use_small
            );
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                    C[i * ldc + j] = tmp[i * n + j];
                }
            }
#endif
        }

        template<typename T>
        inline void gemm_parallel_noalias_exec(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* KEISAN_RESTRICT C,
            std::size_t ldc,
            T* scratch_ptr,
            std::size_t scratch_size,
            std::size_t per_thread_elems,
            std::size_t panel_a_elems,
            std::size_t panel_b_elems,
            const GemmBlockParams& eff,
            const GemmParallelTileGrid& grid,
            std::size_t run_threads
        ) noexcept {
            if (m == 0 || n == 0) {
                return;
            }
            if (k == 0 || alpha == T{0}) {
                gemm_scale_tile_zero_alpha(m, n, beta, C, ldc);
                return;
            }
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel num_threads(static_cast<int>(run_threads))
            {
                const std::size_t active_threads =
                    static_cast<std::size_t>(std::max(1, omp_get_num_threads()));
                const std::size_t tid = static_cast<std::size_t>(omp_get_thread_num());
                std::size_t slot_off = 0;
                std::size_t tile_begin = 0;
                std::size_t tile_end = 0;
                if (gemm_thread_scratch_offset_checked(
                        tid, run_threads, per_thread_elems, scratch_size, slot_off
                    ) == GemmCheckStatus::ok &&
                    gemm_thread_tile_range_checked(
                        grid.num_tiles, active_threads, tid, tile_begin, tile_end
                    ) == GemmCheckStatus::ok &&
                    tile_begin < tile_end) {
                    T* thread_buf = scratch_ptr + slot_off;
                    std::size_t a_off = 0;
                    std::size_t b_off = panel_a_elems;
                    if (gemm_align_panel_offsets_checked(
                            static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(thread_buf)),
                            sizeof(T),
                            panel_a_elems,
                            panel_b_elems,
                            per_thread_elems,
                            kGemmPanelAlignment,
                            a_off,
                            b_off
                        ) != GemmCheckStatus::ok) {
                        a_off = 0;
                        b_off = panel_a_elems;
                    }
                    T* pack_a = thread_buf + a_off;
                    T* pack_b = thread_buf + b_off;
                    for (std::size_t tile_idx = tile_begin; tile_idx < tile_end; ++tile_idx) {
                        GemmPanelTile tile{};
                        if (gemm_panel_tile_from_index_checked(grid, tile_idx, tile) !=
                            GemmCheckStatus::ok) {
                            break;
                        }
                        const T* A_sub = (op_a == Transpose::NoTrans)
                            ? (A + tile.ic * lda)
                            : (A + tile.ic);
                        const T* B_sub = (op_b == Transpose::NoTrans)
                            ? (B + tile.jc)
                            : (B + tile.jc * ldb);
                        T* C_sub = C + tile.ic * ldc + tile.jc;
                        const GemmBlockParams tile_params{
                            eff.mr, eff.nr, tile.mb, eff.kc, tile.nb
                        };
                        gemm_blocked_noalias(
                            op_a, op_b, tile.mb, tile.nb, k,
                            alpha, A_sub, lda, B_sub, ldb,
                            beta, C_sub, ldc,
                            pack_a, pack_b, tile_params
                        );
                    }
                }
            }
#else
            (void)scratch_size; (void)per_thread_elems; (void)panel_b_elems;
            (void)grid; (void)run_threads;
            gemm_blocked_noalias(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                scratch_ptr, scratch_ptr + panel_a_elems, eff
            );
#endif
        }

        template<typename T>
        inline void gemm_noalias_with_panels_parallel(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* C,
            std::size_t ldc,
            std::span<T> scratch,
            const GemmThreadScratchLayout& tlayout,
            std::size_t req_threads
        ) noexcept {
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            const std::size_t a_rows = (op_a == Transpose::NoTrans) ? m : k;
            const std::size_t a_cols = (op_a == Transpose::NoTrans) ? k : m;
            const std::size_t b_rows = (op_b == Transpose::NoTrans) ? k : n;
            const std::size_t b_cols = (op_b == Transpose::NoTrans) ? n : k;
            std::size_t a_bytes = 0;
            std::size_t b_bytes = 0;
            std::size_t c_bytes = 0;
            const bool a_ok = view_byte_span_2d_checked(a_rows, a_cols, lda, sizeof(T), a_bytes) == ViewSpanStatus::ok;
            const bool b_ok = view_byte_span_2d_checked(b_rows, b_cols, ldb, sizeof(T), b_bytes) == ViewSpanStatus::ok;
            const bool c_ok = view_byte_span_2d_checked(m, n, ldc, sizeof(T), c_bytes) == ViewSpanStatus::ok;
            KEISAN_ASSERT_MSG(a_ok && b_ok && c_ok, "keisan: gemm byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(C, c_bytes, A, a_bytes);
            KEISAN_ASSERT_NO_ALIAS(C, c_bytes, B, b_bytes);
#endif
            const GemmBlockParams eff{
                tlayout.panel.mr, tlayout.panel.nr,
                tlayout.panel.mc, tlayout.panel.kc, tlayout.panel.nc
            };
            if (gemm_should_use_small_fast_path(m, n, k)) {
                gemm_small_noalias(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc
                );
                return;
            }
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            GemmParallelTileGrid grid{};
            const bool grid_ok = compute_gemm_parallel_tile_grid_checked(
                m, n, k, eff.mr, eff.nr, eff.mc, eff.kc, eff.nc, req_threads, grid
            ) == GemmCheckStatus::ok;
            constexpr std::size_t kMaxOmpThreads =
                static_cast<std::size_t>(std::numeric_limits<int>::max());
            const std::size_t run_threads =
                std::min(std::min(req_threads, grid.num_tiles), kMaxOmpThreads);
            if (grid_ok && gemm_should_use_parallel(m, n, k, run_threads, grid.num_tiles)) {
                gemm_parallel_noalias_exec(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                    scratch.data(), scratch.size(), tlayout.per_thread_elems,
                    tlayout.panel.pack_a_elems, tlayout.panel.pack_b_elems,
                    eff, grid, run_threads
                );
                return;
            }
#else
            (void)req_threads;
#endif
            std::size_t a_off = 0;
            std::size_t b_off = tlayout.panel.pack_a_elems;
            if (scratch.data() != nullptr) {
                if (gemm_align_panel_offsets_checked(
                        static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(scratch.data())),
                        sizeof(T),
                        tlayout.panel.pack_a_elems,
                        tlayout.panel.pack_b_elems,
                        tlayout.per_thread_elems,
                        kGemmPanelAlignment,
                        a_off,
                        b_off
                    ) != GemmCheckStatus::ok) {
                    a_off = 0;
                    b_off = tlayout.panel.pack_a_elems;
                }
            }
            gemm_blocked_noalias(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                scratch.data() + a_off, scratch.data() + b_off, eff
            );
        }

        template<typename T>
        inline void gemm_dispatch_with_panels_parallel(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* C,
            std::size_t ldc,
            std::span<T> scratch,
            const GemmThreadScratchLayout& tlayout,
            std::size_t req_threads
        ) {
            const GemmBlockParams eff{
                tlayout.panel.mr, tlayout.panel.nr,
                tlayout.panel.mc, tlayout.panel.kc, tlayout.panel.nc
            };
            const bool use_small = gemm_should_use_small_fast_path(m, n, k);
            if (use_small) {
                gemm_dispatch_with_panels(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                    static_cast<T*>(nullptr), static_cast<T*>(nullptr), eff
                );
                return;
            }
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            const std::size_t a_rows = (op_a == Transpose::NoTrans) ? m : k;
            const std::size_t a_cols = (op_a == Transpose::NoTrans) ? k : m;
            const std::size_t b_rows = (op_b == Transpose::NoTrans) ? k : n;
            const std::size_t b_cols = (op_b == Transpose::NoTrans) ? n : k;
            std::size_t a_bytes = 0;
            std::size_t b_bytes = 0;
            std::size_t c_bytes = 0;
            const ViewSpanStatus a_st = view_byte_span_2d_checked(a_rows, a_cols, lda, sizeof(T), a_bytes);
            const ViewSpanStatus b_st = view_byte_span_2d_checked(b_rows, b_cols, ldb, sizeof(T), b_bytes);
            const ViewSpanStatus c_st = view_byte_span_2d_checked(m, n, ldc, sizeof(T), c_bytes);
            const bool aliases =
                check_view_disjoint(reinterpret_cast<std::uintptr_t>(C), c_bytes, c_st,
                                    reinterpret_cast<std::uintptr_t>(A), a_bytes, a_st) != AliasPreconditionStatus::ok ||
                check_view_disjoint(reinterpret_cast<std::uintptr_t>(C), c_bytes, c_st,
                                    reinterpret_cast<std::uintptr_t>(B), b_bytes, b_st) != AliasPreconditionStatus::ok;
            if (!aliases) {
                GemmParallelTileGrid grid{};
                const bool grid_ok = compute_gemm_parallel_tile_grid_checked(
                    m, n, k, eff.mr, eff.nr, eff.mc, eff.kc, eff.nc, req_threads, grid
                ) == GemmCheckStatus::ok;
                constexpr std::size_t kMaxOmpThreads =
                    static_cast<std::size_t>(std::numeric_limits<int>::max());
                const std::size_t run_threads =
                    std::min(std::min(req_threads, grid.num_tiles), kMaxOmpThreads);
                if (grid_ok && gemm_should_use_parallel(m, n, k, run_threads, grid.num_tiles)) {
                    gemm_parallel_noalias_exec(
                        op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                        scratch.data(), scratch.size(), tlayout.per_thread_elems,
                        tlayout.panel.pack_a_elems, tlayout.panel.pack_b_elems,
                        eff, grid, run_threads
                    );
                    return;
                }
            }
#else
            (void)req_threads;
#endif
            std::size_t a_off = 0;
            std::size_t b_off = tlayout.panel.pack_a_elems;
            if (scratch.data() != nullptr) {
                if (gemm_align_panel_offsets_checked(
                        static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(scratch.data())),
                        sizeof(T),
                        tlayout.panel.pack_a_elems,
                        tlayout.panel.pack_b_elems,
                        tlayout.per_thread_elems,
                        kGemmPanelAlignment,
                        a_off,
                        b_off
                    ) != GemmCheckStatus::ok) {
                    a_off = 0;
                    b_off = tlayout.panel.pack_a_elems;
                }
            }
            gemm_dispatch_with_panels(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                scratch.data() + a_off, scratch.data() + b_off, eff
            );
        }

        template<typename T>
        [[nodiscard]] constexpr std::size_t gemm_aligned_panel_need(
            std::size_t pack_a_elems,
            std::size_t pack_b_elems,
            std::size_t& out_a_aligned
        ) noexcept {
            out_a_aligned = pack_a_elems;
            if constexpr (sizeof(T) > 0 && kGemmPanelAlignment > sizeof(T) &&
                          (kGemmPanelAlignment % sizeof(T)) == 0) {
                constexpr std::size_t align_elems = kGemmPanelAlignment / sizeof(T);
                std::size_t a_al = 0;
                std::size_t total = 0;
                if (gemm_round_up_mult_checked(pack_a_elems, align_elems, a_al) &&
                    gemm_checked_add(a_al, pack_b_elems, total)) {
                    out_a_aligned = a_al;
                    return total;
                }
            }
            std::size_t total = 0;
            return gemm_checked_add(pack_a_elems, pack_b_elems, total) ? total : 0;
        }

    } // namespace detail

    // Zero-allocation Level-3 BLAS GEMM using caller-provided scratch span.
    // scratch.size() must be >= gemm_scratch_size<T>(m, n, k, params).
    template<typename T>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        T alpha,
        const T* A,
        std::size_t lda,
        const T* B,
        std::size_t ldb,
        T beta,
        T* C,
        std::size_t ldc,
        std::span<T> scratch,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        detail::gemm_validate(op_a, op_b, m, n, k, A, lda, B, ldb, C, ldc);
        if (m == 0 || n == 0) {
            return;
        }
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C, ldc);
            return;
        }

        detail::GemmPanelLayout layout{};
        if (detail::compute_gemm_panel_layout_checked(
                m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc, layout
            ) != detail::GemmCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::overflow_error, "keisan: gemm scratch panel size overflow");
#endif
            return;
        }
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_gemm_scratch_capacity(scratch.size(), layout.total_elems) !=
            detail::GemmCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm scratch span too small");
            return;
        }
#endif
        GemmBlockParams eff = params;
        eff.mr = layout.mr;
        eff.nr = layout.nr;
        eff.mc = layout.mc;
        eff.kc = layout.kc;
        eff.nc = layout.nc;

        if (detail::gemm_should_use_small_fast_path(m, n, k)) {
            detail::gemm_dispatch_with_panels(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                static_cast<T*>(nullptr), static_cast<T*>(nullptr), eff
            );
            return;
        }

        std::size_t a_off = 0;
        std::size_t b_off = layout.pack_a_elems;
        if (scratch.data() != nullptr) {
            const auto st = detail::gemm_align_panel_offsets_checked(
                static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(scratch.data())),
                sizeof(T),
                layout.pack_a_elems,
                layout.pack_b_elems,
                scratch.size(),
                detail::kGemmPanelAlignment,
                a_off,
                b_off
            );
            if (st != detail::GemmCheckStatus::ok) {
                a_off = 0;
                b_off = layout.pack_a_elems;
            }
        }
        detail::gemm_dispatch_with_panels(
            op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
            scratch.data() + a_off, scratch.data() + b_off, eff
        );
    }

    // Zero-allocation Level-3 BLAS GEMM backed by WorkspaceArena (scoped restore).
    template<typename T>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        T alpha,
        const T* A,
        std::size_t lda,
        const T* B,
        std::size_t ldb,
        T beta,
        T* C,
        std::size_t ldc,
        WorkspaceArena& arena,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        detail::gemm_validate(op_a, op_b, m, n, k, A, lda, B, ldb, C, ldc);
        if (m == 0 || n == 0) {
            return;
        }
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C, ldc);
            return;
        }
        if (detail::gemm_should_use_small_fast_path(m, n, k)) {
            detail::gemm_dispatch_with_panels(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                static_cast<T*>(nullptr), static_cast<T*>(nullptr), params
            );
            return;
        }
        const std::size_t need = gemm_scratch_size<T>(m, n, k, params);
        auto scope = arena.scope();
        std::span<T> scratch = arena.allocate<T>(need);
        if (scratch.size() < need) {
            return;
        }
        gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, scratch, params);
    }

    // Convenience Level-3 BLAS GEMM: bypasses panel packing for tiny matrices,
    // uses a 64B-aligned stack panel buffer when small, otherwise allocates a
    // 64B-aligned temporary panel buffer (throws bad_alloc under KEISAN_STRICT_ZERO_MALLOC).
    template<typename T>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        T alpha,
        const T* A,
        std::size_t lda,
        const T* B,
        std::size_t ldb,
        T beta,
        T* C,
        std::size_t ldc,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        detail::gemm_validate(op_a, op_b, m, n, k, A, lda, B, ldb, C, ldc);
        if (m == 0 || n == 0) {
            return;
        }
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C, ldc);
            return;
        }
        if (detail::gemm_should_use_small_fast_path(m, n, k)) {
            detail::gemm_dispatch_with_panels(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                static_cast<T*>(nullptr), static_cast<T*>(nullptr), params
            );
            return;
        }
        constexpr std::size_t STACK_PANEL_CAP = 8192;
        detail::GemmPanelLayout layout{};
        if (detail::compute_gemm_panel_layout_checked(
                m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc, layout
            ) != detail::GemmCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: gemm scratch size overflow");
#endif
            return;
        }
        std::size_t a_aligned = 0;
        const std::size_t aligned_need =
            detail::gemm_aligned_panel_need<T>(layout.pack_a_elems, layout.pack_b_elems, a_aligned);
        if (aligned_need != 0 && aligned_need <= STACK_PANEL_CAP) {
            alignas(64) T stack_buf[STACK_PANEL_CAP];
            gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                 std::span<T>(stack_buf, aligned_need), params);
            return;
        }
        if (layout.total_elems <= STACK_PANEL_CAP) {
            alignas(64) T stack_buf[STACK_PANEL_CAP];
            gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                 std::span<T>(stack_buf, layout.total_elems), params);
            return;
        }
#if defined(KEISAN_STRICT_ZERO_MALLOC)
        // Fall back to tiny cache blocks that fit completely inside the 64B-aligned stack buffer.
        const std::size_t mr = params.mr == 0 ? 1 : params.mr;
        const std::size_t nr = params.nr == 0 ? 1 : params.nr;
        const std::size_t fit_kc = std::min<std::size_t>(k, 64);
        const std::size_t fit_mc = detail::round_down_mult(std::min<std::size_t>(m, 32), mr);
        const std::size_t fit_nc = detail::round_down_mult(std::min<std::size_t>(n, 32), nr);
        GemmBlockParams small{
            mr, nr,
            fit_mc == 0 ? mr : fit_mc,
            fit_kc == 0 ? 1 : fit_kc,
            fit_nc == 0 ? nr : fit_nc
        };
        detail::GemmPanelLayout small_layout{};
        if (detail::compute_gemm_panel_layout_checked(
                m, n, k, small.mr, small.nr, small.mc, small.kc, small.nc, small_layout
            ) == detail::GemmCheckStatus::ok) {
            std::size_t small_a_al = 0;
            const std::size_t small_al_need = detail::gemm_aligned_panel_need<T>(
                small_layout.pack_a_elems, small_layout.pack_b_elems, small_a_al
            );
            const std::size_t use_sz =
                (small_al_need != 0 && small_al_need <= STACK_PANEL_CAP)
                    ? small_al_need
                    : small_layout.total_elems;
            if (use_sz <= STACK_PANEL_CAP) {
                alignas(64) T stack_buf[STACK_PANEL_CAP];
                gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                     std::span<T>(stack_buf, use_sz), small);
                return;
            }
        }
        KEISAN_THROW_BAD_ALLOC("keisan: gemm panel buffer exceeds stack limit under KEISAN_STRICT_ZERO_MALLOC");
#else
        const std::size_t alloc_elems = (aligned_need != 0) ? aligned_need : layout.total_elems;
        if constexpr (std::is_trivially_default_constructible_v<T> &&
                      std::is_trivially_destructible_v<T> &&
                      alignof(T) <= detail::kGemmPanelAlignment) {
            std::size_t alloc_bytes = 0;
            if (detail::gemm_checked_mul(alloc_elems, sizeof(T), alloc_bytes)) {
                void* raw = ::operator new(
                    alloc_bytes, std::align_val_t{detail::kGemmPanelAlignment}, std::nothrow
                );
                if (raw != nullptr) {
                    std::unique_ptr<void, detail::GemmAlignedPanelDeleter> guard(
                        raw, detail::GemmAlignedPanelDeleter{detail::kGemmPanelAlignment}
                    );
                    T* typed = ::new (raw) T[alloc_elems];
                    gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                         std::span<T>(typed, alloc_elems), params);
                    return;
                }
            }
            KEISAN_THROW_BAD_ALLOC("keisan: gemm panel buffer allocation failed");
            return;
        } else {
            std::unique_ptr<T[]> heap_buf(new (std::nothrow) T[layout.total_elems]);
            if (!heap_buf) {
                KEISAN_THROW_BAD_ALLOC("keisan: gemm panel buffer allocation failed");
                return;
            }
            gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                 std::span<T>(heap_buf.get(), layout.total_elems), params);
        }
#endif
    }

    // Zero-allocation OpenMP parallel Level-3 BLAS GEMM using caller-provided
    // per-thread scratch span. scratch.size() must be >=
    // gemm_scratch_size<T>(m, n, k, params, max_threads).
    // Falls back cleanly to serial execution when OpenMP is disabled,
    // max_threads == 1, problem size is below threshold, or C aliases A/B.
    template<typename T>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        T alpha,
        const T* A,
        std::size_t lda,
        const T* B,
        std::size_t ldb,
        T beta,
        T* C,
        std::size_t ldc,
        std::span<T> scratch,
        const GemmBlockParams& params,
        std::size_t max_threads
    ) {
        detail::gemm_validate(op_a, op_b, m, n, k, A, lda, B, ldb, C, ldc);
        if (m == 0 || n == 0) {
            return;
        }
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C, ldc);
            return;
        }
        const std::size_t req_threads = detail::gemm_resolve_max_threads(max_threads);
        detail::GemmThreadScratchLayout tlayout{};
        if (detail::compute_gemm_thread_scratch_layout_checked(
                m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc,
                req_threads, tlayout
            ) != detail::GemmCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::overflow_error, "keisan: gemm parallel scratch size overflow");
#endif
            return;
        }
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_gemm_scratch_capacity(scratch.size(), tlayout.total_elems) !=
            detail::GemmCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm parallel scratch span too small");
            return;
        }
#endif
        detail::gemm_dispatch_with_panels_parallel(
            op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
            scratch, tlayout, req_threads
        );
    }

    // Zero-allocation OpenMP parallel Level-3 BLAS GEMM backed by WorkspaceArena
    // (scoped restore). Falls back cleanly to single-thread GEMM when OpenMP is
    // disabled, max_threads == 1, or problem size is below the parallel threshold.
    template<typename T>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        T alpha,
        const T* A,
        std::size_t lda,
        const T* B,
        std::size_t ldb,
        T beta,
        T* C,
        std::size_t ldc,
        WorkspaceArena& arena,
        const GemmBlockParams& params,
        std::size_t max_threads
    ) {
        detail::gemm_validate(op_a, op_b, m, n, k, A, lda, B, ldb, C, ldc);
        if (m == 0 || n == 0) {
            return;
        }
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C, ldc);
            return;
        }
        if (detail::gemm_should_use_small_fast_path(m, n, k)) {
            detail::gemm_dispatch_with_panels(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                static_cast<T*>(nullptr), static_cast<T*>(nullptr), params
            );
            return;
        }
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        const std::size_t req_threads = detail::gemm_resolve_max_threads(max_threads);
        if (req_threads <= 1) {
            gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, arena, params);
            return;
        }
        detail::GemmParallelTileGrid grid{};
        const bool grid_ok = detail::compute_gemm_parallel_tile_grid_checked(
            m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc, req_threads, grid
        ) == detail::GemmCheckStatus::ok;
        constexpr std::size_t kMaxOmpThreads =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        const std::size_t run_threads =
            std::min(std::min(req_threads, grid.num_tiles), kMaxOmpThreads);
        if (!grid_ok || !detail::gemm_should_use_parallel(m, n, k, run_threads, grid.num_tiles)) {
            gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, arena, params);
            return;
        }
        const std::size_t need = gemm_scratch_size<T>(m, n, k, params, run_threads);
        auto scope = arena.scope();
        std::span<T> scratch = arena.allocate<T>(need);
        if (scratch.size() < need) {
            return;
        }
        gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, scratch, params, run_threads);
#else
        (void)max_threads;
        gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, arena, params);
#endif
    }

} // namespace keisan
