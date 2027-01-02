#pragma once

// keisan/gemm/micro_kernel.hpp
// ISA-tuned register-tiled MR x NR GEBP micro-kernels for Level-3 BLAS GEMM
// with K-loop unrolling and aligned packed-panel loads.

#include "pack.hpp"
#include "../simd/complex.hpp"

#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

namespace keisan::detail {

    inline constexpr std::size_t kGemmMicroKernelKUnroll = 4;

    template<typename T>
    [[nodiscard]] constexpr std::size_t gemm_simd_align_bytes() noexcept {
        if constexpr (is_gemm_planar_complex_v<T>) {
            return gemm_simd_align_bytes<gemm_complex_real_t<T>>();
        } else if constexpr (simd::is_supported_v<T> &&
                             (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
#if defined(KEISAN_HAS_STD_SIMD)
            return alignof(typename simd::SimdVec<T>::raw_type);
#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            return 64;
#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)
            return 32;
#elif (defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))) || defined(KEISAN_HAS_NEON) || defined(KEISAN_HAS_SVE) || defined(KEISAN_HAS_RVV)
            return 16;
#else
            return alignof(T);
#endif
        } else {
            return alignof(T);
        }
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE T gemm_fma_scalar(T a, T b, T c) noexcept {
        if constexpr (simd::is_supported_v<T> &&
                      (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
#if defined(KEISAN_HAS_STD_SIMD) || defined(__FMA__) || defined(__AVX512F__) || (defined(_MSC_VER) && defined(__AVX2__)) || defined(KEISAN_HAS_NEON) || defined(KEISAN_HAS_SVE) || defined(KEISAN_HAS_RVV)
            return std::fma(a, b, c);
#else
            return a * b + c;
#endif
        } else {
            return a * b + c;
        }
    }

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
        if (valid_m == 0 || valid_n == 0) {
            return;
        }
        if (alpha == T{0} || kc == 0) {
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

    // SIMD register-tiled MR x NR micro-kernel (MR rows x NV SIMD vectors across NR cols)
    // with K-loop unrolling (factor 4, preserving sequential k accumulation order per lane)
    // and compile-time-selected aligned packed-B loads (loada when AlignedB is true).
    template<typename T, std::size_t MR, std::size_t NR, bool AlignedB = false>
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
        constexpr std::size_t align_bytes = gemm_simd_align_bytes<T>();
        constexpr bool can_store_tile_aligned =
            (align_bytes > 0) && (align_bytes <= 64) &&
            gemm_is_power_of_two(align_bytes) &&
            (((W * sizeof(T)) & (align_bytes - 1)) == 0) &&
            (((NR * sizeof(T)) & (align_bytes - 1)) == 0);

        if (valid_m == 0 || valid_n == 0) {
            return;
        }
        if (alpha == T{0} || kc == 0) {
            gemm_scale_tile_zero_alpha(valid_m, valid_n, beta, C, ldc);
            return;
        }

        V acc[MR][NV];
        for (std::size_t i = 0; i < MR; ++i) {
            for (std::size_t v = 0; v < NV; ++v) {
                acc[i][v] = V(T{0});
            }
        }

        auto k_step = [&acc](const T* a_k, const T* b_k) noexcept {
            constexpr std::size_t lw = V::width;
            constexpr std::size_t lnv = NR / lw;
            V bv[lnv];
            for (std::size_t v = 0; v < lnv; ++v) {
                if constexpr (AlignedB) {
                    bv[v] = V::loada(b_k + v * lw);
                } else {
                    bv[v] = V::loadu(b_k + v * lw);
                }
            }
            for (std::size_t i = 0; i < MR; ++i) {
                const V av(a_k[i]);
                for (std::size_t v = 0; v < lnv; ++v) {
                    acc[i][v] = simd::fma(av, bv[v], acc[i][v]);
                }
            }
        };

        const std::size_t k_main = kc - (kc % kGemmMicroKernelKUnroll);
        std::size_t k = 0;
        for (; k < k_main; k += kGemmMicroKernelKUnroll) {
            const T* a_ptr = packed_a + k * MR;
            const T* b_ptr = packed_b + k * NR;
            k_step(a_ptr + 0 * MR, b_ptr + 0 * NR);
            k_step(a_ptr + 1 * MR, b_ptr + 1 * NR);
            k_step(a_ptr + 2 * MR, b_ptr + 2 * NR);
            k_step(a_ptr + 3 * MR, b_ptr + 3 * NR);
        }
        for (; k < kc; ++k) {
            k_step(packed_a + k * MR, packed_b + k * NR);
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
                        (alpha_v * acc[i][v] + beta_v * c_old).storeu(c_row + v * W);
                    }
                }
            }
        } else {
            // Edge tile: spill accumulators to a 64B-aligned stack micro-tile to guarantee
            // zero out-of-bounds reads or writes on C.
            alignas(64) T tile[MR * NR];
            for (std::size_t i = 0; i < MR; ++i) {
                for (std::size_t v = 0; v < NV; ++v) {
                    if constexpr (can_store_tile_aligned) {
                        acc[i][v].storea(tile + i * NR + v * W);
                    } else {
                        acc[i][v].storeu(tile + i * NR + v * W);
                    }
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
        if constexpr (simd::is_supported_v<T> &&
                      (std::is_same_v<T, float> || std::is_same_v<T, double>)) {
            constexpr std::size_t def_mr = gemm_default_mr<T>();
            constexpr std::size_t def_nr = gemm_default_nr<T>();
            constexpr std::size_t W = simd::SimdVec<T>::width;
            if constexpr (def_nr % W == 0) {
                if (mr == def_mr && nr == def_nr) {
                    constexpr std::size_t align_bytes = gemm_simd_align_bytes<T>();
                    constexpr bool panel_stride_aligned =
                        gemm_is_power_of_two(align_bytes) &&
                        (((W * sizeof(T)) & (align_bytes - 1)) == 0) &&
                        (((def_nr * sizeof(T)) & (align_bytes - 1)) == 0);
                    if constexpr (panel_stride_aligned && align_bytes > alignof(T)) {
                        if (gemm_is_ptr_aligned(packed_b, align_bytes)) {
                            gemm_micro_kernel_simd<T, def_mr, def_nr, true>(
                                kc, alpha, packed_a, packed_b, beta, C, ldc, valid_m, valid_n
                            );
                            return;
                        }
                    }
                    gemm_micro_kernel_simd<T, def_mr, def_nr, false>(
                        kc, alpha, packed_a, packed_b, beta, C, ldc, valid_m, valid_n
                    );
                    return;
                }
            }
        }
        gemm_micro_kernel_scalar(
            mr, nr, kc, alpha, packed_a, packed_b, beta, C, ldc, valid_m, valid_n
        );
    }

    // Scalar fallback micro-kernel for split real/imag (planar) complex panels
    // (handles arbitrary caller-supplied MR/NR).
    template<typename Real>
    inline void gemm_micro_kernel_complex_planar_scalar(
        std::size_t mr,
        std::size_t nr,
        std::size_t kc,
        std::complex<Real> alpha,
        const Real* KEISAN_RESTRICT a_re,
        const Real* KEISAN_RESTRICT a_im,
        const Real* KEISAN_RESTRICT b_re,
        const Real* KEISAN_RESTRICT b_im,
        std::complex<Real> beta,
        std::complex<Real>* KEISAN_RESTRICT C,
        std::size_t ldc,
        std::size_t valid_m,
        std::size_t valid_n
    ) noexcept {
        using Complex = std::complex<Real>;
        if (valid_m == 0 || valid_n == 0) {
            return;
        }
        if (alpha == Complex{0} || kc == 0) {
            gemm_scale_tile_zero_alpha(valid_m, valid_n, beta, C, ldc);
            return;
        }
        const bool alpha_is_one = (alpha == Complex{1});
        const bool beta_is_zero = (beta == Complex{0});
        const bool beta_is_one = (beta == Complex{1});
        for (std::size_t i = 0; i < valid_m; ++i) {
            Complex* c_row = C + i * ldc;
            for (std::size_t j = 0; j < valid_n; ++j) {
                Real acc_r{0};
                Real acc_i{0};
                for (std::size_t k = 0; k < kc; ++k) {
                    const Real ar = a_re[k * mr + i];
                    const Real ai = a_im[k * mr + i];
                    const Real br = b_re[k * nr + j];
                    const Real bi = b_im[k * nr + j];
                    acc_r = gemm_fma_scalar(ar, br, acc_r);
                    acc_i = gemm_fma_scalar(ar, bi, acc_i);
                    acc_r = gemm_fma_scalar(-ai, bi, acc_r);
                    acc_i = gemm_fma_scalar(ai, br, acc_i);
                }
                const Complex acc(acc_r, acc_i);
                const Complex prod = alpha_is_one ? acc : (alpha * acc);
                if (beta_is_zero) {
                    c_row[j] = prod;
                } else if (beta_is_one) {
                    c_row[j] = prod + c_row[j];
                } else {
                    c_row[j] = prod + beta * c_row[j];
                }
            }
        }
    }

    // Pure real-SIMD FMA micro-kernel for split real/imag (planar) std::complex panels.
    // Eliminates all horizontal complex shuffles from the inner kc loop and re-interleaves
    // once when writing back to C.
    template<typename Real, std::size_t MR, std::size_t NR, bool AlignedB = false>
        requires (simd::is_supported_v<Real> &&
                  (std::is_same_v<Real, float> || std::is_same_v<Real, double>) &&
                  (NR % simd::SimdVec<Real>::width == 0))
    KEISAN_FORCE_INLINE void gemm_micro_kernel_complex_planar_simd(
        std::size_t kc,
        std::complex<Real> alpha,
        const Real* KEISAN_RESTRICT a_re,
        const Real* KEISAN_RESTRICT a_im,
        const Real* KEISAN_RESTRICT b_re,
        const Real* KEISAN_RESTRICT b_im,
        std::complex<Real> beta,
        std::complex<Real>* KEISAN_RESTRICT C,
        std::size_t ldc,
        std::size_t valid_m,
        std::size_t valid_n
    ) noexcept {
        using Complex = std::complex<Real>;
        using V = simd::SimdVec<Real>;
        using VC = simd::SimdVec<Complex>;
        constexpr std::size_t W = V::width;
        constexpr std::size_t NV = NR / W;
        constexpr std::size_t align_bytes = gemm_simd_align_bytes<Real>();
        constexpr bool can_store_tile_aligned =
            (align_bytes > 0) && (align_bytes <= 64) &&
            gemm_is_power_of_two(align_bytes) &&
            (((W * sizeof(Real)) & (align_bytes - 1)) == 0) &&
            (((NR * sizeof(Real)) & (align_bytes - 1)) == 0);

        if (valid_m == 0 || valid_n == 0) {
            return;
        }
        if (alpha == Complex{0} || kc == 0) {
            gemm_scale_tile_zero_alpha(valid_m, valid_n, beta, C, ldc);
            return;
        }

        V acc_re[MR][NV];
        V acc_im[MR][NV];
        for (std::size_t i = 0; i < MR; ++i) {
            for (std::size_t v = 0; v < NV; ++v) {
                acc_re[i][v] = V(Real{0});
                acc_im[i][v] = V(Real{0});
            }
        }

        auto k_step = [&acc_re, &acc_im](
            const Real* ar_k, const Real* ai_k,
            const Real* br_k, const Real* bi_k
        ) noexcept {
            constexpr std::size_t lw = V::width;
            constexpr std::size_t lnv = NR / lw;
            V br[lnv];
            V bi[lnv];
            for (std::size_t v = 0; v < lnv; ++v) {
                if constexpr (AlignedB) {
                    br[v] = V::loada(br_k + v * lw);
                    bi[v] = V::loada(bi_k + v * lw);
                } else {
                    br[v] = V::loadu(br_k + v * lw);
                    bi[v] = V::loadu(bi_k + v * lw);
                }
            }
            for (std::size_t i = 0; i < MR; ++i) {
                const V av_re(ar_k[i]);
                const V av_im(ai_k[i]);
                const V neg_av_im(-ai_k[i]);
                for (std::size_t v = 0; v < lnv; ++v) {
                    acc_re[i][v] = simd::fma(av_re, br[v], acc_re[i][v]);
                    acc_im[i][v] = simd::fma(av_re, bi[v], acc_im[i][v]);
                    acc_re[i][v] = simd::fma(neg_av_im, bi[v], acc_re[i][v]);
                    acc_im[i][v] = simd::fma(av_im, br[v], acc_im[i][v]);
                }
            }
        };

        const std::size_t k_main = kc - (kc % kGemmMicroKernelKUnroll);
        std::size_t k = 0;
        for (; k < k_main; k += kGemmMicroKernelKUnroll) {
            const Real* ar_ptr = a_re + k * MR;
            const Real* ai_ptr = a_im + k * MR;
            const Real* br_ptr = b_re + k * NR;
            const Real* bi_ptr = b_im + k * NR;
            k_step(ar_ptr + 0 * MR, ai_ptr + 0 * MR, br_ptr + 0 * NR, bi_ptr + 0 * NR);
            k_step(ar_ptr + 1 * MR, ai_ptr + 1 * MR, br_ptr + 1 * NR, bi_ptr + 1 * NR);
            k_step(ar_ptr + 2 * MR, ai_ptr + 2 * MR, br_ptr + 2 * NR, bi_ptr + 2 * NR);
            k_step(ar_ptr + 3 * MR, ai_ptr + 3 * MR, br_ptr + 3 * NR, bi_ptr + 3 * NR);
        }
        for (; k < kc; ++k) {
            k_step(a_re + k * MR, a_im + k * MR, b_re + k * NR, b_im + k * NR);
        }

        const bool alpha_is_one = (alpha == Complex{1});
        const bool beta_is_zero = (beta == Complex{0});
        const bool beta_is_one = (beta == Complex{1});

        if (valid_m == MR && valid_n == NR) {
            const V alpha_re_v(alpha.real());
            const V alpha_im_v(alpha.imag());
            const V beta_re_v(beta.real());
            const V beta_im_v(beta.imag());
            for (std::size_t i = 0; i < MR; ++i) {
                Complex* c_row = C + i * ldc;
                for (std::size_t v = 0; v < NV; ++v) {
                    const V prod_re = alpha_is_one
                        ? acc_re[i][v]
                        : (alpha_re_v * acc_re[i][v] - alpha_im_v * acc_im[i][v]);
                    const V prod_im = alpha_is_one
                        ? acc_im[i][v]
                        : (alpha_re_v * acc_im[i][v] + alpha_im_v * acc_re[i][v]);
                    if (beta_is_zero) {
                        VC(prod_re, prod_im).storeu(c_row + v * W);
                    } else if (beta_is_one) {
                        const VC c_old = VC::loadu(c_row + v * W);
                        VC(prod_re + c_old.re_, prod_im + c_old.im_).storeu(c_row + v * W);
                    } else {
                        const VC c_old = VC::loadu(c_row + v * W);
                        const V out_re = prod_re + (beta_re_v * c_old.re_ - beta_im_v * c_old.im_);
                        const V out_im = prod_im + (beta_re_v * c_old.im_ + beta_im_v * c_old.re_);
                        VC(out_re, out_im).storeu(c_row + v * W);
                    }
                }
            }
        } else {
            alignas(64) Real tile_re[MR * NR];
            alignas(64) Real tile_im[MR * NR];
            for (std::size_t i = 0; i < MR; ++i) {
                for (std::size_t v = 0; v < NV; ++v) {
                    if constexpr (can_store_tile_aligned) {
                        acc_re[i][v].storea(tile_re + i * NR + v * W);
                        acc_im[i][v].storea(tile_im + i * NR + v * W);
                    } else {
                        acc_re[i][v].storeu(tile_re + i * NR + v * W);
                        acc_im[i][v].storeu(tile_im + i * NR + v * W);
                    }
                }
            }
            for (std::size_t i = 0; i < valid_m; ++i) {
                Complex* c_row = C + i * ldc;
                for (std::size_t j = 0; j < valid_n; ++j) {
                    const Complex acc(tile_re[i * NR + j], tile_im[i * NR + j]);
                    const Complex prod = alpha_is_one ? acc : (alpha * acc);
                    if (beta_is_zero) {
                        c_row[j] = prod;
                    } else if (beta_is_one) {
                        c_row[j] = prod + c_row[j];
                    } else {
                        c_row[j] = prod + beta * c_row[j];
                    }
                }
            }
        }
    }

    template<typename Real>
    inline void dispatch_gemm_micro_kernel_complex_planar(
        std::size_t mr,
        std::size_t nr,
        std::size_t kc,
        std::complex<Real> alpha,
        const Real* KEISAN_RESTRICT a_re,
        const Real* KEISAN_RESTRICT a_im,
        const Real* KEISAN_RESTRICT b_re,
        const Real* KEISAN_RESTRICT b_im,
        std::complex<Real> beta,
        std::complex<Real>* KEISAN_RESTRICT C,
        std::size_t ldc,
        std::size_t valid_m,
        std::size_t valid_n
    ) noexcept {
        using Complex = std::complex<Real>;
        if constexpr (simd::is_supported_v<Real> &&
                      (std::is_same_v<Real, float> || std::is_same_v<Real, double>)) {
            constexpr std::size_t def_mr = gemm_default_mr<Complex>();
            constexpr std::size_t def_nr = gemm_default_nr<Complex>();
            constexpr std::size_t W = simd::SimdVec<Real>::width;
            if constexpr (def_nr % W == 0) {
                if (mr == def_mr && nr == def_nr) {
                    constexpr std::size_t align_bytes = gemm_simd_align_bytes<Real>();
                    constexpr bool panel_stride_aligned =
                        gemm_is_power_of_two(align_bytes) &&
                        (((W * sizeof(Real)) & (align_bytes - 1)) == 0) &&
                        (((def_nr * sizeof(Real)) & (align_bytes - 1)) == 0);
                    if constexpr (panel_stride_aligned && align_bytes > alignof(Real)) {
                        if (gemm_is_ptr_aligned(b_re, align_bytes) &&
                            gemm_is_ptr_aligned(b_im, align_bytes)) {
                            gemm_micro_kernel_complex_planar_simd<Real, def_mr, def_nr, true>(
                                kc, alpha, a_re, a_im, b_re, b_im, beta, C, ldc, valid_m, valid_n
                            );
                            return;
                        }
                    }
                    gemm_micro_kernel_complex_planar_simd<Real, def_mr, def_nr, false>(
                        kc, alpha, a_re, a_im, b_re, b_im, beta, C, ldc, valid_m, valid_n
                    );
                    return;
                }
            }
        }
        gemm_micro_kernel_complex_planar_scalar(
            mr, nr, kc, alpha, a_re, a_im, b_re, b_im, beta, C, ldc, valid_m, valid_n
        );
    }

} // namespace keisan::detail
