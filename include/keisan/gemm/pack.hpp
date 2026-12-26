#pragma once

// keisan/gemm/pack.hpp
// L1/L2/L3 cache-panel block geometry and contiguous micro-panel packing
// routines for cache-blocked Level-3 BLAS GEMM (GEBP-style).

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
            if (mult <= 1) {
                return value;
            }
            const std::size_t rem = value % mult;
            if (rem == 0) {
                return value;
            }
            const std::size_t add = mult - rem;
            if (value > std::numeric_limits<std::size_t>::max() - add) {
                return value;
            }
            return value + add;
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::size_t round_down_mult(
            std::size_t value, std::size_t mult
        ) noexcept {
            if (mult <= 1) {
                return value;
            }
            return (value / mult) * mult;
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool mul_overflows(
            std::size_t a, std::size_t b, std::size_t& out
        ) noexcept {
            if (a == 0 || b == 0) {
                out = 0;
                return false;
            }
            if (a > std::numeric_limits<std::size_t>::max() / b) {
                return true;
            }
            out = a * b;
            return false;
        }

        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool add_overflows(
            std::size_t a, std::size_t b, std::size_t& out
        ) noexcept {
            if (a > std::numeric_limits<std::size_t>::max() - b) {
                return true;
            }
            out = a + b;
            return false;
        }

        template<typename T>
        [[nodiscard]] constexpr std::size_t gemm_default_mr() noexcept {
            return 4;
        }

        template<typename T>
        [[nodiscard]] constexpr std::size_t gemm_default_nr() noexcept {
            if constexpr (simd::is_supported_v<T>) {
                constexpr std::size_t W = simd::SimdVec<T>::width;
                // Keep MR * (NR / W) <= 8 vector accumulators to avoid register spilling.
                return (W >= 8) ? W : (2 * W);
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
        if (m == 0 || n == 0 || k == 0) {
            return 0;
        }
        const std::size_t mr = params.mr == 0 ? 1 : params.mr;
        const std::size_t nr = params.nr == 0 ? 1 : params.nr;
        const std::size_t mc = std::min(m, params.mc == 0 ? m : params.mc);
        const std::size_t kc = std::min(k, params.kc == 0 ? k : params.kc);
        const std::size_t nc = std::min(n, params.nc == 0 ? n : params.nc);
        const std::size_t mc_pad = detail::round_up_mult(mc, mr);
        const std::size_t nc_pad = detail::round_up_mult(nc, nr);

        std::size_t pack_a = 0;
        std::size_t pack_b = 0;
        std::size_t total = 0;
        if (detail::mul_overflows(mc_pad, kc, pack_a) ||
            detail::mul_overflows(kc, nc_pad, pack_b) ||
            detail::add_overflows(pack_a, pack_b, total)) {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: gemm scratch size overflow");
#endif
            return 0;
        }
        return total;
    }

} // namespace keisan
