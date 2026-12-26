#pragma once

// keisan/gemm/micro_kernel.hpp
// Register-tiled MR x NR GEBP micro-kernels for Level-3 BLAS GEMM.

#include "pack.hpp"

#include <cstddef>
#include <type_traits>

namespace keisan::detail {

    template<typename T>
    inline void gemm_scale_tile_zero_alpha(
        std::size_t valid_m,
        std::size_t valid_n,
        T beta,
        T* KEISAN_RESTRICT C,
        std::size_t ldc
    ) noexcept {
        if (beta == T{0}) {
            for (std::size_t i = 0; i < valid_m; ++i) {
                T* row = C + i * ldc;
                for (std::size_t j = 0; j < valid_n; ++j) {
                    row[j] = T{0};
                }
            }
        } else if (beta != T{1}) {
            for (std::size_t i = 0; i < valid_m; ++i) {
                T* row = C + i * ldc;
                for (std::size_t j = 0; j < valid_n; ++j) {
                    row[j] = beta * row[j];
                }
            }
        }
    }

    // Generic scalar fallback MR x NR micro-kernel (handles any MR, NR, and scalar type T).
    template<typename T>
    inline void gemm_micro_kernel_scalar(
        std::size_t mr,
        std::size_t nr,
        std::size_t kc,
        T alpha,
        const T* KEISAN_RESTRICT packed_a,
        const T* KEISAN_RESTRICT packed_b,
        T beta,
        T* KEISAN_RESTRICT C,
        std::size_t ldc,
        std::size_t valid_m,
        std::size_t valid_n
    ) noexcept {
        if (alpha == T{0}) {
            gemm_scale_tile_zero_alpha(valid_m, valid_n, beta, C, ldc);
            return;
        }
        for (std::size_t i = 0; i < valid_m; ++i) {
            T* c_row = C + i * ldc;
            for (std::size_t j = 0; j < valid_n; ++j) {
                T acc{0};
                for (std::size_t k = 0; k < kc; ++k) {
                    acc = acc + packed_a[k * mr + i] * packed_b[k * nr + j];
                }
                if (beta == T{0}) {
                    c_row[j] = alpha * acc;
                } else {
                    c_row[j] = alpha * acc + beta * c_row[j];
                }
            }
        }
    }

    // SIMD register-tiled MR x NR micro-kernel (MR rows x NV SIMD vectors across NR cols).
    template<typename T, std::size_t MR, std::size_t NR>
        requires (simd::is_supported_v<T> && (NR % simd::SimdVec<T>::width == 0))
    inline void gemm_micro_kernel_simd(
        std::size_t kc,
        T alpha,
        const T* KEISAN_RESTRICT packed_a,
        const T* KEISAN_RESTRICT packed_b,
        T beta,
        T* KEISAN_RESTRICT C,
        std::size_t ldc,
        std::size_t valid_m,
        std::size_t valid_n
    ) noexcept {
        using V = simd::SimdVec<T>;
        constexpr std::size_t W = V::width;
        constexpr std::size_t NV = NR / W;

        if (alpha == T{0}) {
            gemm_scale_tile_zero_alpha(valid_m, valid_n, beta, C, ldc);
            return;
        }

        V acc[MR][NV];
        for (std::size_t i = 0; i < MR; ++i) {
            for (std::size_t v = 0; v < NV; ++v) {
                acc[i][v] = V(T{0});
            }
        }

        for (std::size_t k = 0; k < kc; ++k) {
            const T* a_k = packed_a + k * MR;
            const T* b_k = packed_b + k * NR;
            V bv[NV];
            for (std::size_t v = 0; v < NV; ++v) {
                bv[v] = V::loadu(b_k + v * W);
            }
            for (std::size_t i = 0; i < MR; ++i) {
                const V av(a_k[i]);
                for (std::size_t v = 0; v < NV; ++v) {
                    acc[i][v] = simd::fma(av, bv[v], acc[i][v]);
                }
            }
        }

        const V alpha_v(alpha);
        if (valid_m == MR && valid_n == NR) {
            if (beta == T{0}) {
                for (std::size_t i = 0; i < MR; ++i) {
                    T* c_row = C + i * ldc;
                    for (std::size_t v = 0; v < NV; ++v) {
                        (alpha_v * acc[i][v]).storeu(c_row + v * W);
                    }
                }
            } else {
                const V beta_v(beta);
                for (std::size_t i = 0; i < MR; ++i) {
                    T* c_row = C + i * ldc;
                    for (std::size_t v = 0; v < NV; ++v) {
                        const V c_old = V::loadu(c_row + v * W);
                        simd::fma(alpha_v, acc[i][v], beta_v * c_old).storeu(c_row + v * W);
                    }
                }
            }
        } else {
            // Edge tile: spill accumulators to an aligned stack micro-tile to guarantee
            // zero out-of-bounds reads or writes on C.
            alignas(64) T tile[MR * NR];
            for (std::size_t i = 0; i < MR; ++i) {
                for (std::size_t v = 0; v < NV; ++v) {
                    acc[i][v].storeu(tile + i * NR + v * W);
                }
            }
            if (beta == T{0}) {
                for (std::size_t i = 0; i < valid_m; ++i) {
                    T* c_row = C + i * ldc;
                    for (std::size_t j = 0; j < valid_n; ++j) {
                        c_row[j] = alpha * tile[i * NR + j];
                    }
                }
            } else {
                for (std::size_t i = 0; i < valid_m; ++i) {
                    T* c_row = C + i * ldc;
                    for (std::size_t j = 0; j < valid_n; ++j) {
                        c_row[j] = alpha * tile[i * NR + j] + beta * c_row[j];
                    }
                }
            }
        }
    }

    template<typename T>
    inline void dispatch_gemm_micro_kernel(
        std::size_t mr,
        std::size_t nr,
        std::size_t kc,
        T alpha,
        const T* KEISAN_RESTRICT packed_a,
        const T* KEISAN_RESTRICT packed_b,
        T beta,
        T* KEISAN_RESTRICT C,
        std::size_t ldc,
        std::size_t valid_m,
        std::size_t valid_n
    ) noexcept {
        if constexpr (simd::is_supported_v<T> && (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
            constexpr std::size_t def_mr = gemm_default_mr<T>();
            constexpr std::size_t def_nr = gemm_default_nr<T>();
            if (mr == def_mr && nr == def_nr) {
                gemm_micro_kernel_simd<T, def_mr, def_nr>(
                    kc, alpha, packed_a, packed_b, beta, C, ldc, valid_m, valid_n
                );
                return;
            }
        }
        gemm_micro_kernel_scalar(
            mr, nr, kc, alpha, packed_a, packed_b, beta, C, ldc, valid_m, valid_n
        );
    }

} // namespace keisan::detail
