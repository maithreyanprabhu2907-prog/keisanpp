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
            if (m == 0 || n == 0) {
                return;
            }
            if (C == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm null output pointer C");
                return;
            }
            if (ldc < n) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm ldc must be >= n");
                return;
            }
            if (k == 0) {
                return;
            }
            if (A == nullptr || B == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm null input pointer A or B");
                return;
            }
            const std::size_t min_lda = (op_a == Transpose::NoTrans) ? k : m;
            const std::size_t min_ldb = (op_b == Transpose::NoTrans) ? n : k;
            if (lda < min_lda) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm lda smaller than required inner stride");
                return;
            }
            if (ldb < min_ldb) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm ldb smaller than required inner stride");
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
            assert(a_ok && b_ok && c_ok && "keisan: gemm byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(C, c_bytes, A, a_bytes);
            KEISAN_ASSERT_NO_ALIAS(C, c_bytes, B, b_bytes);
#endif
            gemm_blocked_noalias(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                pack_a_buf, pack_b_buf, params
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

            const bool aliases =
                check_view_disjoint(reinterpret_cast<std::uintptr_t>(C), c_bytes, c_st,
                                    reinterpret_cast<std::uintptr_t>(A), a_bytes, a_st) != AliasPreconditionStatus::ok ||
                check_view_disjoint(reinterpret_cast<std::uintptr_t>(C), c_bytes, c_st,
                                    reinterpret_cast<std::uintptr_t>(B), b_bytes, b_st) != AliasPreconditionStatus::ok;

            if (!aliases) {
                gemm_blocked_noalias(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                    pack_a_buf, pack_b_buf, params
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
                gemm_blocked_noalias(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, tmp, n,
                    pack_a_buf, pack_b_buf, params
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
            gemm_blocked_noalias(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, tmp.get(), n,
                pack_a_buf, pack_b_buf, params
            );
            for (std::size_t i = 0; i < m; ++i) {
                for (std::size_t j = 0; j < n; ++j) {
                    C[i * ldc + j] = tmp[i * n + j];
                }
            }
#endif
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

        const std::size_t mr = params.mr == 0 ? 1 : params.mr;
        const std::size_t nr = params.nr == 0 ? 1 : params.nr;
        const std::size_t mc = std::min(m, params.mc == 0 ? m : params.mc);
        const std::size_t kc = std::min(k, params.kc == 0 ? k : params.kc);
        const std::size_t nc = std::min(n, params.nc == 0 ? n : params.nc);
        const std::size_t mc_pad = detail::round_up_mult(mc, mr);
        const std::size_t nc_pad = detail::round_up_mult(nc, nr);
        std::size_t pack_a_sz = 0;
        std::size_t pack_b_sz = 0;
        std::size_t need = 0;
        if (!detail::checked_size_mul(mc_pad, kc, pack_a_sz) ||
            !detail::checked_size_mul(kc, nc_pad, pack_b_sz) ||
            !detail::checked_size_add(pack_a_sz, pack_b_sz, need) ||
            (mc_pad % mr != 0) || (nc_pad % nr != 0)) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::overflow_error, "keisan: gemm scratch panel size overflow");
#endif
            return;
        }
#if !defined(KEISAN_NO_CHECKS)
        if (scratch.size() < need) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm scratch span too small");
            return;
        }
#else
        (void)need;
#endif
        GemmBlockParams eff = params;
        eff.mr = mr;
        eff.nr = nr;
        eff.mc = mc;
        eff.kc = kc;
        eff.nc = nc;
        detail::gemm_dispatch_with_panels(
            op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
            scratch.data(), scratch.data() + pack_a_sz, eff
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
        const std::size_t need = gemm_scratch_size<T>(m, n, k, params);
        auto scope = arena.scope();
        std::span<T> scratch = arena.allocate<T>(need);
        if (scratch.size() < need) {
            return;
        }
        gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, scratch, params);
    }

    // Convenience Level-3 BLAS GEMM: uses a stack panel buffer when small, otherwise
    // allocates temporary panel buffers (throws bad_alloc under KEISAN_STRICT_ZERO_MALLOC).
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
        constexpr std::size_t STACK_PANEL_CAP = 8192;
        const std::size_t need = gemm_scratch_size<T>(m, n, k, params);
        if (need <= STACK_PANEL_CAP) {
            alignas(64) T stack_buf[STACK_PANEL_CAP];
            gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                 std::span<T>(stack_buf, need), params);
            return;
        }
#if defined(KEISAN_STRICT_ZERO_MALLOC)
        // Fall back to tiny cache blocks that fit completely inside the stack buffer.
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
        const std::size_t small_need = gemm_scratch_size<T>(m, n, k, small);
        if (small_need <= STACK_PANEL_CAP) {
            alignas(64) T stack_buf[STACK_PANEL_CAP];
            gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                 std::span<T>(stack_buf, small_need), small);
            return;
        }
        KEISAN_THROW_BAD_ALLOC("keisan: gemm panel buffer exceeds stack limit under KEISAN_STRICT_ZERO_MALLOC");
#else
        std::unique_ptr<T[]> heap_buf(new (std::nothrow) T[need]);
        if (!heap_buf) {
            KEISAN_THROW_BAD_ALLOC("keisan: gemm panel buffer allocation failed");
            return;
        }
        gemm(op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
             std::span<T>(heap_buf.get(), need), params);
#endif
    }

} // namespace keisan
