#pragma once

// keisan/tensor/gather_scatter.hpp - Broadcast multiply, gather, and scatter_add

#include "matvec.hpp"

namespace keisan {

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

} // namespace keisan
