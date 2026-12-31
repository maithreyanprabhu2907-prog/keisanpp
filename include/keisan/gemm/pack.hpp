#pragma once

// keisan/gemm/pack.hpp
// L1/L2/L3 cache-panel block geometry and contiguous micro-panel packing
// routines for cache-blocked Level-3 BLAS GEMM (GEBP-style).

#include "checks.hpp"
#include "../ksimd.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace keisan {

    enum class Transpose : std::uint8_t {
        NoTrans = 0,
        Trans = 1
    };

    // L1/L2/L3 cache-blocking geometry for GEMM micro-kernels.
    // Default budgets target typical modern CPUs:
    //   - L1 ~ 32 KiB (holds MR x KC active micro-panel slice)
    //   - L2 ~ 256 KiB (holds MC x KC packed A panel)
    //   - L3 ~ 2 MiB (holds KC x NC packed B panel)
    struct GemmBlockParams {
        std::size_t mr = 4;
        std::size_t nr = 8;
        std::size_t mc = 96;
        std::size_t kc = 256;
        std::size_t nc = 1024;
    };

    namespace detail {

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::size_t round_up_mult(
            std::size_t value, std::size_t mult
        ) noexcept {
            std::size_t out = 0;
            return gemm_round_up_mult_checked(value, mult, out) ? out : value;
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::size_t round_down_mult(
            std::size_t value, std::size_t mult
        ) noexcept {
            return gemm_round_down_mult(value, mult);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool mul_overflows(
            std::size_t a, std::size_t b, std::size_t& out
        ) noexcept {
            return !gemm_checked_mul(a, b, out);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool add_overflows(
            std::size_t a, std::size_t b, std::size_t& out
        ) noexcept {
            return !gemm_checked_add(a, b, out);
        }

        template<typename T>
        [[nodiscard]] constexpr std::size_t gemm_default_mr() noexcept {
            if constexpr (simd::is_supported_v<T> &&
                          (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
                // 32 ZMM registers: 8 x 2 = 16 accumulators, leaving 16 registers free.
                return 8;
#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
                // 16 YMM registers: 6 x 2 = 12 accumulators + 2 B + 1 A broadcast = 15/16.
                return 6;
#elif defined(KEISAN_HAS_NEON)
                // 32 NEON V registers: 6 x 4 = 24 accumulators + 4 B + 1 A broadcast = 29/32.
                return 6;
#elif defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#if defined(__x86_64__) || defined(_M_X64)
                // 16 XMM registers (no FMA): 4 x 2 = 8 accumulators + 2 B + 1 A + tmp = 12/16.
                return 4;
#else
                // 8 XMM registers (32-bit x86): keep accumulators <= 4 to prevent spilling.
                return 2;
#endif
#else
                return 4;
#endif
            } else {
                return 4;
            }
        }

        template<typename T>
        [[nodiscard]] constexpr std::size_t gemm_default_nr() noexcept {
            if constexpr (simd::is_supported_v<T> &&
                          (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
                constexpr std::size_t W = simd::SimdVec<T>::width;
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
                // double: 8 x 16 (W=8, NV=2), float: 8 x 32 (W=16, NV=2).
                return 2 * W;
#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
                // double: 6 x 8 (W=4, NV=2), float: 6 x 16 (W=8, NV=2).
                return 2 * W;
#elif defined(KEISAN_HAS_NEON)
                // double: 6 x 8 (W=2, NV=4), float: 6 x 16 (W=4, NV=4).
                return 4 * W;
#elif defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
#if defined(__x86_64__) || defined(_M_X64)
                // double: 4 x 4 (W=2, NV=2), float: 4 x 8 (W=4, NV=2).
                return 2 * W;
#else
                // 32-bit x86 SSE2: double 2 x 4 (NV=2), float 2 x 4 (NV=1).
                return (W >= 4) ? W : (2 * W);
#endif
#else
                // Generic SIMD fallback (e.g. non-x86/non-NEON std::simd).
                return (W >= 8) ? W : (2 * W);
#endif
            } else {
                return 4;
            }
        }

        template<typename T>
        [[nodiscard]] constexpr GemmBlockParams default_gemm_block_params_for(
            std::size_t l1_bytes = 32 * 1024,
            std::size_t l2_bytes = 256 * 1024,
            std::size_t l3_bytes = 2 * 1024 * 1024
        ) noexcept {
            constexpr std::size_t mr = gemm_default_mr<T>();
            constexpr std::size_t nr = gemm_default_nr<T>();
            constexpr std::size_t elem_sz = sizeof(T) > 0 ? sizeof(T) : 1;

            // Reserve half of L2 for the packed A panel (MC * KC) and half of L3 for B (KC * NC).
            // KC fits comfortably with MR rows + NR cols inside L1.
            std::size_t kc = (l1_bytes / 2) / ((mr + nr) * elem_sz);
            kc = std::clamp<std::size_t>(kc, 32, 256);
            kc = round_down_mult(kc, 8);
            if (kc == 0) kc = 8;

            std::size_t mc = (l2_bytes / 2) / (kc * elem_sz);
            mc = std::clamp<std::size_t>(mc, mr, 256);
            mc = round_down_mult(mc, mr);
            if (mc == 0) mc = mr;

            std::size_t nc = (l3_bytes / 2) / (kc * elem_sz);
            nc = std::clamp<std::size_t>(nc, nr, 2048);
            nc = round_down_mult(nc, nr);
            if (nc == 0) nc = nr;

            return GemmBlockParams{mr, nr, mc, kc, nc};
        }

        // Pack a (rows x cols) tile of op(A) into contiguous MR-row micro-panels.
        // Layout: panel p covers rows [p*MR, (p+1)*MR); within panel p, offset is k * MR + r.
        // Tail rows r >= rows are zero-padded so micro-kernels never read uninitialized data.
        template<typename T>
        inline void pack_panel_a(
            Transpose op_a,
            const T* A,
            std::size_t lda,
            std::size_t rows,
            std::size_t cols,
            std::size_t mr,
            T* KEISAN_RESTRICT out_pack
        ) noexcept {
            for (std::size_t i = 0; i < rows; i += mr) {
                const std::size_t ib = std::min(mr, rows - i);
                T* panel = out_pack + i * cols;
                if (op_a == Transpose::NoTrans) {
                    for (std::size_t k = 0; k < cols; ++k) {
                        std::size_t r = 0;
                        for (; r < ib; ++r) {
                            panel[k * mr + r] = A[(i + r) * lda + k];
                        }
                        for (; r < mr; ++r) {
                            panel[k * mr + r] = T{0};
                        }
                    }
                } else {
                    for (std::size_t k = 0; k < cols; ++k) {
                        const T* a_row = A + k * lda + i;
                        std::size_t r = 0;
                        for (; r < ib; ++r) {
                            panel[k * mr + r] = a_row[r];
                        }
                        for (; r < mr; ++r) {
                            panel[k * mr + r] = T{0};
                        }
                    }
                }
            }
        }

        // Pack a (rows x cols) tile of op(B) into contiguous NR-col micro-panels.
        // Layout: panel p covers cols [p*NR, (p+1)*NR); within panel p, offset is k * NR + c.
        // Contiguous along c enables full-width aligned SIMD loads inside the micro-kernel.
        // Tail cols c >= cols are zero-padded.
        template<typename T>
        inline void pack_panel_b(
            Transpose op_b,
            const T* B,
            std::size_t ldb,
            std::size_t rows,
            std::size_t cols,
            std::size_t nr,
            T* KEISAN_RESTRICT out_pack
        ) noexcept {
            for (std::size_t j = 0; j < cols; j += nr) {
                const std::size_t jb = std::min(nr, cols - j);
                T* panel = out_pack + j * rows;
                if (op_b == Transpose::NoTrans) {
                    for (std::size_t k = 0; k < rows; ++k) {
                        const T* b_row = B + k * ldb + j;
                        std::size_t c = 0;
                        for (; c < jb; ++c) {
                            panel[k * nr + c] = b_row[c];
                        }
                        for (; c < nr; ++c) {
                            panel[k * nr + c] = T{0};
                        }
                    }
                } else {
                    for (std::size_t k = 0; k < rows; ++k) {
                        std::size_t c = 0;
                        for (; c < jb; ++c) {
                            panel[k * nr + c] = B[(j + c) * ldb + k];
                        }
                        for (; c < nr; ++c) {
                            panel[k * nr + c] = T{0};
                        }
                    }
                }
            }
        }

    } // namespace detail

    // Recommended default L1/L2/L3 cache-panel block parameters for scalar type T.
    template<typename T>
    [[nodiscard]] constexpr GemmBlockParams default_gemm_block_params() noexcept {
        return detail::default_gemm_block_params_for<T>();
    }

    // Returns the number of T elements required in caller scratch for packed A + B panels.
    // Throws/aborts on overflow when checks are enabled.
    template<typename T>
    [[nodiscard]] inline std::size_t gemm_scratch_size(
        std::size_t m,
        std::size_t n,
        std::size_t k,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        detail::GemmPanelLayout layout{};
        if (detail::compute_gemm_panel_layout_checked(
                m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc, layout
            ) != detail::GemmCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: gemm scratch size overflow");
#endif
            return 0;
        }
        return layout.total_elems;
    }

} // namespace keisan
