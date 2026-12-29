#pragma once

// keisan/tensor/transpose.hpp - AoS <-> SoA transpositions

#include "batched_soa.hpp"

namespace keisan {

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
        KEISAN_HOST_DEVICE KEISAN_NOINLINE inline void transpose_mixed_fallback(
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

} // namespace keisan
