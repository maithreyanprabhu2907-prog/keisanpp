#pragma once

// src/dispatch/dispatch_kernels_impl.hpp
// Single-source per-ISA kernel instantiations for runtime CPU dispatch.
// All helpers and kernel bodies live in an anonymous namespace (internal
// linkage) so compiling this header into multiple per-ISA translation units
// causes zero ODR conflicts, zero COMDAT merging across ISA tiers, and zero
// risk of SIGILL even under -O0 or LTO.

#include "dispatch_table.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(KEISAN_DISPATCH_ISA_AVX512) || defined(KEISAN_DISPATCH_ISA_AVX2) || defined(KEISAN_DISPATCH_ISA_SSE2)
#include <immintrin.h>
#elif defined(KEISAN_DISPATCH_ISA_NEON)
#include <arm_neon.h>
#endif

#if defined(KEISAN_DISPATCH_ISA_AVX512)
#define KEISAN_DISPATCH_TIER_ENUM ::keisan::dispatch::IsaTier::avx512
#define KEISAN_DISPATCH_GET_TABLE get_table_avx512
#elif defined(KEISAN_DISPATCH_ISA_AVX2)
#define KEISAN_DISPATCH_TIER_ENUM ::keisan::dispatch::IsaTier::avx2
#define KEISAN_DISPATCH_GET_TABLE get_table_avx2
#elif defined(KEISAN_DISPATCH_ISA_SSE2)
#define KEISAN_DISPATCH_TIER_ENUM ::keisan::dispatch::IsaTier::sse2
#define KEISAN_DISPATCH_GET_TABLE get_table_sse2
#elif defined(KEISAN_DISPATCH_ISA_NEON)
#define KEISAN_DISPATCH_TIER_ENUM ::keisan::dispatch::IsaTier::neon
#define KEISAN_DISPATCH_GET_TABLE get_table_neon
#elif defined(KEISAN_DISPATCH_ISA_SCALAR)
#define KEISAN_DISPATCH_TIER_ENUM ::keisan::dispatch::IsaTier::scalar
#define KEISAN_DISPATCH_GET_TABLE get_table_scalar
#else
#error "Exactly one KEISAN_DISPATCH_ISA_* macro must be defined"
#endif

namespace {

    template<typename T>
    struct VecOps;

#if defined(KEISAN_DISPATCH_ISA_AVX512)

    template<>
    struct VecOps<double> {
        static constexpr std::size_t width = 8;
        using reg = __m512d;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return _mm512_setzero_pd(); }
        static KEISAN_FORCE_INLINE reg splat(double s) noexcept { return _mm512_set1_pd(s); }
        static KEISAN_FORCE_INLINE reg loadu(const double* p) noexcept { return _mm512_loadu_pd(p); }
        static KEISAN_FORCE_INLINE void storeu(double* p, reg v) noexcept { _mm512_storeu_pd(p, v); }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return _mm512_add_pd(a, b); }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return _mm512_mul_pd(a, b); }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept { return _mm512_fmadd_pd(a, b, c); }
        static KEISAN_FORCE_INLINE double reduce_add(reg a) noexcept { return _mm512_reduce_add_pd(a); }
    };

    template<>
    struct VecOps<float> {
        static constexpr std::size_t width = 16;
        using reg = __m512;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return _mm512_setzero_ps(); }
        static KEISAN_FORCE_INLINE reg splat(float s) noexcept { return _mm512_set1_ps(s); }
        static KEISAN_FORCE_INLINE reg loadu(const float* p) noexcept { return _mm512_loadu_ps(p); }
        static KEISAN_FORCE_INLINE void storeu(float* p, reg v) noexcept { _mm512_storeu_ps(p, v); }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return _mm512_add_ps(a, b); }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return _mm512_mul_ps(a, b); }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept { return _mm512_fmadd_ps(a, b, c); }
        static KEISAN_FORCE_INLINE float reduce_add(reg a) noexcept { return _mm512_reduce_add_ps(a); }
    };

#elif defined(KEISAN_DISPATCH_ISA_AVX2)

    template<>
    struct VecOps<double> {
        static constexpr std::size_t width = 4;
        using reg = __m256d;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return _mm256_setzero_pd(); }
        static KEISAN_FORCE_INLINE reg splat(double s) noexcept { return _mm256_set1_pd(s); }
        static KEISAN_FORCE_INLINE reg loadu(const double* p) noexcept { return _mm256_loadu_pd(p); }
        static KEISAN_FORCE_INLINE void storeu(double* p, reg v) noexcept { _mm256_storeu_pd(p, v); }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return _mm256_add_pd(a, b); }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return _mm256_mul_pd(a, b); }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept { return _mm256_fmadd_pd(a, b, c); }
        static KEISAN_FORCE_INLINE double reduce_add(reg a) noexcept {
            const __m128d lo = _mm256_castpd256_pd128(a);
            const __m128d hi = _mm256_extractf128_pd(a, 1);
            const __m128d sum2 = _mm_add_pd(lo, hi);
            const __m128d shuf = _mm_unpackhi_pd(sum2, sum2);
            return _mm_cvtsd_f64(_mm_add_sd(sum2, shuf));
        }
    };

    template<>
    struct VecOps<float> {
        static constexpr std::size_t width = 8;
        using reg = __m256;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return _mm256_setzero_ps(); }
        static KEISAN_FORCE_INLINE reg splat(float s) noexcept { return _mm256_set1_ps(s); }
        static KEISAN_FORCE_INLINE reg loadu(const float* p) noexcept { return _mm256_loadu_ps(p); }
        static KEISAN_FORCE_INLINE void storeu(float* p, reg v) noexcept { _mm256_storeu_ps(p, v); }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return _mm256_add_ps(a, b); }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return _mm256_mul_ps(a, b); }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept { return _mm256_fmadd_ps(a, b, c); }
        static KEISAN_FORCE_INLINE float reduce_add(reg a) noexcept {
            const __m128 lo = _mm256_castps256_ps128(a);
            const __m128 hi = _mm256_extractf128_ps(a, 1);
            const __m128 sum4 = _mm_add_ps(lo, hi);
            const __m128 shuf1 = _mm_movehdup_ps(sum4);
            const __m128 sum2 = _mm_add_ps(sum4, shuf1);
            const __m128 shuf2 = _mm_movehl_ps(sum2, sum2);
            return _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
        }
    };

#elif defined(KEISAN_DISPATCH_ISA_SSE2)

    template<>
    struct VecOps<double> {
        static constexpr std::size_t width = 2;
        using reg = __m128d;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return _mm_setzero_pd(); }
        static KEISAN_FORCE_INLINE reg splat(double s) noexcept { return _mm_set1_pd(s); }
        static KEISAN_FORCE_INLINE reg loadu(const double* p) noexcept { return _mm_loadu_pd(p); }
        static KEISAN_FORCE_INLINE void storeu(double* p, reg v) noexcept { _mm_storeu_pd(p, v); }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return _mm_add_pd(a, b); }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return _mm_mul_pd(a, b); }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept {
            return _mm_add_pd(_mm_mul_pd(a, b), c);
        }
        static KEISAN_FORCE_INLINE double reduce_add(reg a) noexcept {
            const __m128d shuf = _mm_unpackhi_pd(a, a);
            return _mm_cvtsd_f64(_mm_add_sd(a, shuf));
        }
    };

    template<>
    struct VecOps<float> {
        static constexpr std::size_t width = 4;
        using reg = __m128;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return _mm_setzero_ps(); }
        static KEISAN_FORCE_INLINE reg splat(float s) noexcept { return _mm_set1_ps(s); }
        static KEISAN_FORCE_INLINE reg loadu(const float* p) noexcept { return _mm_loadu_ps(p); }
        static KEISAN_FORCE_INLINE void storeu(float* p, reg v) noexcept { _mm_storeu_ps(p, v); }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return _mm_add_ps(a, b); }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return _mm_mul_ps(a, b); }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept {
            return _mm_add_ps(_mm_mul_ps(a, b), c);
        }
        static KEISAN_FORCE_INLINE float reduce_add(reg a) noexcept {
            const __m128 shuf1 = _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1));
            const __m128 sum2 = _mm_add_ps(a, shuf1);
            const __m128 shuf2 = _mm_movehl_ps(sum2, sum2);
            return _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
        }
    };

#elif defined(KEISAN_DISPATCH_ISA_NEON)

    template<>
    struct VecOps<double> {
        static constexpr std::size_t width = 2;
        using reg = float64x2_t;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return vdupq_n_f64(0.0); }
        static KEISAN_FORCE_INLINE reg splat(double s) noexcept { return vdupq_n_f64(s); }
        static KEISAN_FORCE_INLINE reg loadu(const double* p) noexcept { return vld1q_f64(p); }
        static KEISAN_FORCE_INLINE void storeu(double* p, reg v) noexcept { vst1q_f64(p, v); }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return vaddq_f64(a, b); }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return vmulq_f64(a, b); }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept { return vfmaq_f64(c, a, b); }
        static KEISAN_FORCE_INLINE double reduce_add(reg a) noexcept { return vaddvq_f64(a); }
    };

    template<>
    struct VecOps<float> {
        static constexpr std::size_t width = 4;
        using reg = float32x4_t;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return vdupq_n_f32(0.0f); }
        static KEISAN_FORCE_INLINE reg splat(float s) noexcept { return vdupq_n_f32(s); }
        static KEISAN_FORCE_INLINE reg loadu(const float* p) noexcept { return vld1q_f32(p); }
        static KEISAN_FORCE_INLINE void storeu(float* p, reg v) noexcept { vst1q_f32(p, v); }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return vaddq_f32(a, b); }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return vmulq_f32(a, b); }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept { return vfmaq_f32(c, a, b); }
        static KEISAN_FORCE_INLINE float reduce_add(reg a) noexcept { return vaddvq_f32(a); }
    };

#else // KEISAN_DISPATCH_ISA_SCALAR

    template<typename T>
    struct VecOps {
        static constexpr std::size_t width = 1;
        using reg = T;
        static KEISAN_FORCE_INLINE reg zero() noexcept { return T{0}; }
        static KEISAN_FORCE_INLINE reg splat(T s) noexcept { return s; }
        static KEISAN_FORCE_INLINE reg loadu(const T* p) noexcept { return *p; }
        static KEISAN_FORCE_INLINE void storeu(T* p, reg v) noexcept { *p = v; }
        static KEISAN_FORCE_INLINE reg add(reg a, reg b) noexcept { return a + b; }
        static KEISAN_FORCE_INLINE reg mul(reg a, reg b) noexcept { return a * b; }
        static KEISAN_FORCE_INLINE reg fmadd(reg a, reg b, reg c) noexcept { return std::fma(a, b, c); }
        static KEISAN_FORCE_INLINE T reduce_add(reg a) noexcept { return a; }
    };

#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "no-associative-math")
#elif defined(__clang__)
#pragma float_control(precise, on, push)
#endif

    template<typename T>
    T dot_impl(const T* a, const T* b, std::size_t n) noexcept {
        if (n == 0) {
            return T{0};
        }
        using Ops = VecOps<T>;
        constexpr std::size_t W = Ops::width;
        if constexpr (W > 1) {
            typename Ops::reg acc0 = Ops::zero();
            typename Ops::reg acc1 = Ops::zero();
            typename Ops::reg acc2 = Ops::zero();
            typename Ops::reg acc3 = Ops::zero();
            std::size_t i = 0;
            for (; i + 4 * W <= n; i += 4 * W) {
                acc0 = Ops::add(acc0, Ops::mul(Ops::loadu(a + i), Ops::loadu(b + i)));
                acc1 = Ops::add(acc1, Ops::mul(Ops::loadu(a + i + W), Ops::loadu(b + i + W)));
                acc2 = Ops::add(acc2, Ops::mul(Ops::loadu(a + i + 2 * W), Ops::loadu(b + i + 2 * W)));
                acc3 = Ops::add(acc3, Ops::mul(Ops::loadu(a + i + 3 * W), Ops::loadu(b + i + 3 * W)));
            }
            for (; i + W <= n; i += W) {
                acc0 = Ops::add(acc0, Ops::mul(Ops::loadu(a + i), Ops::loadu(b + i)));
            }
            T total = Ops::reduce_add(Ops::add(Ops::add(acc0, acc1), Ops::add(acc2, acc3)));
            for (; i < n; ++i) {
                total = total + a[i] * b[i];
            }
            return total;
        } else {
            T a0{0}, a1{0}, a2{0}, a3{0}, a4{0}, a5{0}, a6{0}, a7{0};
            std::size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                a0 = a0 + a[i + 0] * b[i + 0];
                a1 = a1 + a[i + 1] * b[i + 1];
                a2 = a2 + a[i + 2] * b[i + 2];
                a3 = a3 + a[i + 3] * b[i + 3];
                a4 = a4 + a[i + 4] * b[i + 4];
                a5 = a5 + a[i + 5] * b[i + 5];
                a6 = a6 + a[i + 6] * b[i + 6];
                a7 = a7 + a[i + 7] * b[i + 7];
            }
            for (; i < n; ++i) {
                a0 = a0 + a[i] * b[i];
            }
            return ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
        }
    }

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#elif defined(__clang__)
#pragma float_control(pop)
#endif

    template<typename T>
    KEISAN_FORCE_INLINE T matvec_row_impl(
        const T* KEISAN_RESTRICT row,
        const T* KEISAN_RESTRICT x,
        std::size_t cols
    ) noexcept {
        using Ops = VecOps<T>;
        constexpr std::size_t W = Ops::width;
        if constexpr (W > 1) {
            typename Ops::reg acc0 = Ops::zero();
            typename Ops::reg acc1 = Ops::zero();
            const std::size_t vec2_end = cols - (cols % (2 * W));
            const std::size_t vec_end = cols - (cols % W);
            std::size_t c = 0;
            for (; c < vec2_end; c += 2 * W) {
                acc0 = Ops::add(acc0, Ops::mul(Ops::loadu(row + c), Ops::loadu(x + c)));
                acc1 = Ops::add(acc1, Ops::mul(Ops::loadu(row + c + W), Ops::loadu(x + c + W)));
            }
            for (; c < vec_end; c += W) {
                acc0 = Ops::add(acc0, Ops::mul(Ops::loadu(row + c), Ops::loadu(x + c)));
            }
            T sum = Ops::reduce_add(Ops::add(acc0, acc1));
            for (; c < cols; ++c) {
                sum = sum + row[c] * x[c];
            }
            return sum;
        } else {
            T a0{0}, a1{0}, a2{0}, a3{0};
            std::size_t c = 0;
            for (; c + 4 <= cols; c += 4) {
                a0 = a0 + row[c + 0] * x[c + 0];
                a1 = a1 + row[c + 1] * x[c + 1];
                a2 = a2 + row[c + 2] * x[c + 2];
                a3 = a3 + row[c + 3] * x[c + 3];
            }
            T sum = (a0 + a1) + (a2 + a3);
            for (; c < cols; ++c) {
                sum = sum + row[c] * x[c];
            }
            return sum;
        }
    }

    template<std::size_t Rows, typename T>
    KEISAN_FORCE_INLINE void matvec_rows_impl(
        const T* KEISAN_RESTRICT matrix,
        const T* KEISAN_RESTRICT x,
        T* KEISAN_RESTRICT y,
        std::size_t r_begin,
        std::size_t cols
    ) noexcept {
        using Ops = VecOps<T>;
        constexpr std::size_t W = Ops::width;
        const T* KEISAN_RESTRICT row_ptrs[Rows];
        typename Ops::reg acc[Rows];
        for (std::size_t i = 0; i < Rows; ++i) {
            row_ptrs[i] = matrix + (r_begin + i) * cols;
            acc[i] = Ops::zero();
        }
        std::size_t c = 0;
        for (; c + W <= cols; c += W) {
            const typename Ops::reg xv = Ops::loadu(x + c);
            for (std::size_t i = 0; i < Rows; ++i) {
                acc[i] = Ops::fmadd(Ops::loadu(row_ptrs[i] + c), xv, acc[i]);
            }
        }
        T sums[Rows];
        for (std::size_t i = 0; i < Rows; ++i) {
            sums[i] = Ops::reduce_add(acc[i]);
        }
        for (; c < cols; ++c) {
            const T xv = x[c];
            for (std::size_t i = 0; i < Rows; ++i) {
                sums[i] = sums[i] + row_ptrs[i][c] * xv;
            }
        }
        for (std::size_t i = 0; i < Rows; ++i) {
            y[r_begin + i] = sums[i];
        }
    }

    template<typename T>
    void matvec_impl(
        const T* KEISAN_RESTRICT matrix,
        const T* KEISAN_RESTRICT x,
        T* KEISAN_RESTRICT y,
        std::size_t rows,
        std::size_t cols
    ) noexcept {
        if (rows == 0 || cols == 0) {
            return;
        }
        using Ops = VecOps<T>;
        constexpr std::size_t W = Ops::width;
        std::size_t r = 0;
        if constexpr (W > 1) {
            for (; r + 8 <= rows; r += 8) {
                matvec_rows_impl<8>(matrix, x, y, r, cols);
            }
            for (; r + 4 <= rows; r += 4) {
                matvec_rows_impl<4>(matrix, x, y, r, cols);
            }
        }
        for (; r < rows; ++r) {
            y[r] = matvec_row_impl(matrix + r * cols, x, cols);
        }
    }

    template<typename T, typename IndexT>
    void spmv_impl(
        std::size_t rows,
        std::size_t /*cols*/,
        const IndexT* KEISAN_RESTRICT row_ptr,
        const IndexT* KEISAN_RESTRICT col_idx,
        const T* KEISAN_RESTRICT values,
        const T* KEISAN_RESTRICT x,
        T* KEISAN_RESTRICT y
    ) noexcept {
        if (rows == 0 || row_ptr == nullptr || y == nullptr) {
            return;
        }
        using Ops = VecOps<T>;
        constexpr std::size_t W = Ops::width;
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t row_start = static_cast<std::size_t>(row_ptr[r]);
            const std::size_t row_end = static_cast<std::size_t>(row_ptr[r + 1]);
            std::size_t k = row_start;
            if constexpr (W > 1) {
                if (k + W <= row_end) {
                    typename Ops::reg acc = Ops::zero();
                    alignas(64) T x_buf[W];
                    for (; k + W <= row_end; k += W) {
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            x_buf[lane] = x[static_cast<std::size_t>(col_idx[k + lane])];
                        }
                        acc = Ops::fmadd(Ops::loadu(values + k), Ops::loadu(x_buf), acc);
                    }
                    T sum = Ops::reduce_add(acc);
                    for (; k < row_end; ++k) {
                        sum += values[k] * x[static_cast<std::size_t>(col_idx[k])];
                    }
                    y[r] = sum;
                    continue;
                }
            }
            T sum{0};
            for (; k < row_end; ++k) {
                sum += values[k] * x[static_cast<std::size_t>(col_idx[k])];
            }
            y[r] = sum;
        }
    }

    template<typename T, bool Accumulate>
    void contract_axis_mode_impl(
        const T* KEISAN_RESTRICT in_data,
        T* KEISAN_RESTRICT out_data,
        std::size_t lane_width,
        std::size_t eff_active,
        std::size_t inner,
        std::size_t outer,
        std::size_t n_in,
        std::size_t n_out,
        const T* KEISAN_RESTRICT op,
        std::size_t ld
    ) noexcept {
        using Ops = VecOps<T>;
        constexpr std::size_t W = Ops::width;
        const std::size_t in_fiber_stride = n_in * inner;
        const std::size_t out_fiber_stride = n_out * inner;

        for (std::size_t o = 0; o < outer; ++o) {
            const std::size_t in_base_o = o * in_fiber_stride;
            const std::size_t out_base_o = o * out_fiber_stride;
            for (std::size_t ii = 0; ii < inner; ++ii) {
                const std::size_t in_base = in_base_o + ii;
                const std::size_t out_base = out_base_o + ii;
                for (std::size_t r = 0; r < n_out; ++r) {
                    const T* op_row = op + r * ld;
                    T* out_row = out_data + (out_base + r * inner) * lane_width;
                    std::size_t l = 0;
                    if constexpr (W > 1) {
                        const std::size_t full_end = (eff_active / W) * W;
                        for (; l < full_end; l += W) {
                            typename Ops::reg acc = Accumulate
                                ? Ops::fmadd(
                                      Ops::splat(op_row[0]),
                                      Ops::loadu(in_data + in_base * lane_width + l),
                                      Ops::loadu(out_row + l)
                                  )
                                : Ops::mul(
                                      Ops::splat(op_row[0]),
                                      Ops::loadu(in_data + in_base * lane_width + l)
                                  );
                            for (std::size_t q = 1; q < n_in; ++q) {
                                const T* in_row = in_data + (in_base + q * inner) * lane_width;
                                acc = Ops::fmadd(
                                    Ops::splat(op_row[q]),
                                    Ops::loadu(in_row + l),
                                    acc
                                );
                            }
                            Ops::storeu(out_row + l, acc);
                        }
                    }
                    for (; l < eff_active; ++l) {
                        T acc = Accumulate
                            ? std::fma(op_row[0], in_data[in_base * lane_width + l], out_row[l])
                            : (op_row[0] * in_data[in_base * lane_width + l]);
                        for (std::size_t q = 1; q < n_in; ++q) {
                            acc = std::fma(
                                op_row[q],
                                in_data[(in_base + q * inner) * lane_width + l],
                                acc
                            );
                        }
                        out_row[l] = acc;
                    }
                    if constexpr (!Accumulate) {
                        for (; l < lane_width; ++l) {
                            out_row[l] = T{0};
                        }
                    }
                }
            }
        }
    }

    template<typename T>
    void contract_axis_impl(
        const T* in_data,
        T* out_data,
        std::size_t lane_width,
        std::size_t active_lanes,
        std::size_t inner,
        std::size_t outer,
        std::size_t n_in,
        std::size_t n_out,
        const T* op,
        std::size_t ld,
        bool accumulate
    ) noexcept {
        if (lane_width == 0 || outer == 0 || inner == 0 || n_out == 0) {
            return;
        }
        const std::size_t eff_active = (active_lanes < lane_width) ? active_lanes : lane_width;
        if (eff_active == 0 || n_in == 0) {
            if (!accumulate) {
                const std::size_t out_dofs = outer * n_out * inner;
                for (std::size_t d = 0; d < out_dofs; ++d) {
                    T* row = out_data + d * lane_width;
                    for (std::size_t l = 0; l < lane_width; ++l) {
                        row[l] = T{0};
                    }
                }
            }
            return;
        }
        if (accumulate) {
            contract_axis_mode_impl<T, true>(
                in_data, out_data, lane_width, eff_active,
                inner, outer, n_in, n_out, op, ld
            );
        } else {
            contract_axis_mode_impl<T, false>(
                in_data, out_data, lane_width, eff_active,
                inner, outer, n_in, n_out, op, ld
            );
        }
    }

    const ::keisan::dispatch::detail::KernelTable kTable = {
        KEISAN_DISPATCH_TIER_ENUM,
        &dot_impl<double>,
        &dot_impl<float>,
        &matvec_impl<double>,
        &matvec_impl<float>,
        &spmv_impl<double, std::size_t>,
        &spmv_impl<float, std::size_t>,
        &spmv_impl<double, std::uint32_t>,
        &spmv_impl<float, std::uint32_t>,
        &contract_axis_impl<double>,
        &contract_axis_impl<float>
    };

} // namespace

namespace keisan::dispatch::detail {

    const KernelTable* KEISAN_DISPATCH_GET_TABLE() noexcept {
        return &kTable;
    }

} // namespace keisan::dispatch::detail

#undef KEISAN_DISPATCH_GET_TABLE
#undef KEISAN_DISPATCH_TIER_ENUM
