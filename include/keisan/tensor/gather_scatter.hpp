#pragma once

// keisan/tensor/gather_scatter.hpp - Broadcast multiply, gather, and scatter_add

#include "matvec.hpp"
#include "../matrix_free/coloring.hpp"

#include <algorithm>
#include <limits>

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
#include <omp.h>
#endif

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

    namespace detail {

        KEISAN_NOINLINE inline void scatter_copy_size_t_cold(
            std::size_t* dst, const std::size_t* src, std::size_t count
        ) noexcept {
            for (std::size_t i = 0; i < count; ++i) {
                dst[i] = src[i];
            }
        }

        template<typename T, typename SrcT, typename IndexT>
        inline void scatter_add_colored_unchecked(
            T* KEISAN_RESTRICT dst,
            const SrcT* KEISAN_RESTRICT src,
            const IndexT* KEISAN_RESTRICT indices,
            const matrix_free::ColorPartitionView& colors,
            std::size_t max_threads
        ) noexcept {
            const std::size_t num_colors = colors.num_colors();
            for (std::size_t c = 0; c < num_colors; ++c) {
                const std::span<const std::size_t> ids = colors.color_entities(c);
                const std::size_t n = ids.size();
                if (n == 0) {
                    continue;
                }
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                constexpr std::size_t kMaxInt = static_cast<std::size_t>(std::numeric_limits<int>::max());
                const std::size_t avail = (max_threads == 0)
                    ? static_cast<std::size_t>(std::max(1, omp_get_max_threads()))
                    : max_threads;
                const std::size_t run_threads = std::min(std::min(avail, n), kMaxInt);
                if (run_threads > 1) {
                    #pragma omp parallel for schedule(static) num_threads(static_cast<int>(run_threads))
                    for (std::ptrdiff_t k_s = 0; k_s < static_cast<std::ptrdiff_t>(n); ++k_s) {
                        const std::size_t k = static_cast<std::size_t>(k_s);
                        const std::size_t e = ids[k];
                        dst[indices[e]] += static_cast<T>(src[e]);
                    }
                } else {
                    for (std::size_t k = 0; k < n; ++k) {
                        const std::size_t e = ids[k];
                        dst[indices[e]] += static_cast<T>(src[e]);
                    }
                }
#else
                (void)max_threads;
                for (std::size_t k = 0; k < n; ++k) {
                    const std::size_t e = ids[k];
                    dst[indices[e]] += static_cast<T>(src[e]);
                }
#endif
            }
        }

        template<typename T, typename IndexT>
        [[nodiscard]] inline matrix_free::detail::MatrixFreeCheckStatus validate_colored_scatter_add(
            std::size_t count,
            std::size_t dst_size,
            const IndexT* indices,
            const matrix_free::ColorPartitionView& colors
        ) noexcept {
            const auto part_st = matrix_free::detail::check_color_partition_valid(
                colors.color_offsets.data(),
                colors.color_offsets.size(),
                colors.ordered_ids.size()
            );
            if (part_st != matrix_free::detail::MatrixFreeCheckStatus::ok) {
                return part_st;
            }
            const std::size_t num_colors = colors.num_colors();
            for (std::size_t c = 0; c < num_colors; ++c) {
                const std::span<const std::size_t> ids = colors.color_entities(c);
                if (ids.empty()) {
                    continue;
                }
                if (ids.data() == nullptr) {
                    return matrix_free::detail::MatrixFreeCheckStatus::null_pointer;
                }
                for (std::size_t k = 0; k < ids.size(); ++k) {
                    const std::size_t e = ids[k];
                    if (matrix_free::detail::check_dof_index_bounds(e, count) !=
                        matrix_free::detail::MatrixFreeCheckStatus::ok) {
                        return matrix_free::detail::MatrixFreeCheckStatus::out_of_range;
                    }
                    if constexpr (std::is_signed_v<IndexT>) {
                        if (indices[e] < 0) {
                            return matrix_free::detail::MatrixFreeCheckStatus::out_of_range;
                        }
                    }
                    if (static_cast<std::size_t>(indices[e]) >= dst_size) {
                        return matrix_free::detail::MatrixFreeCheckStatus::out_of_range;
                    }
                }
            }
            return matrix_free::detail::MatrixFreeCheckStatus::ok;
        }

    } // namespace detail

    // Conflict-free, atomic-free OpenMP parallel scatter_add over a ColorPartitionView.
    // Precondition: within each color c, distinct entries e1 != e2 in colors.color_entities(c)
    // satisfy indices[e1] != indices[e2]. Colors are executed strictly sequentially with an
    // implicit barrier between colors, so writes are deterministic and race-free across threads.
    // Falls back to serial execution when OpenMP is disabled or max_threads == 1.
    // max_threads == 0 uses omp_get_max_threads().
    template<typename T, std::size_t DstExt, typename SrcT, std::size_t SrcExt, typename IndexT, std::size_t IdxExt>
    inline void scatter_add(
        std::span<T, DstExt> dst,
        std::span<SrcT, SrcExt> src,
        std::span<IndexT, IdxExt> indices,
        const matrix_free::ColorPartitionView& colors,
        std::size_t max_threads = 0,
        std::span<T> scratch = {}
    ) {
        static_assert(std::is_convertible_v<SrcT, T>,
                      "keisan: source element type must be convertible to destination type in scatter_add");
        KEISAN_CHECK_SIZE_EQ(indices.size(), src.size(), "keisan: size mismatch in colored scatter_add");
        const std::size_t count = src.size();
        if (count == 0) {
            if (!colors.ordered_ids.empty()) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: colored scatter_add color partition entity out of range");
#endif
            }
            return;
        }
#if !defined(KEISAN_NO_CHECKS)
        if (!detail::validate_index_bounds(
                indices.data(), count, dst.size(),
                "keisan: negative index in colored scatter_add",
                "keisan: index out of range in colored scatter_add")) {
            return;
        }
        const auto val_st = detail::validate_colored_scatter_add<T>(
            count, dst.size(), indices.data(), colors
        );
        if (val_st != matrix_free::detail::MatrixFreeCheckStatus::ok) {
            matrix_free::detail::throw_matrix_free_status(
                val_st, "keisan: colored scatter_add invalid ColorPartitionView"
            );
            return;
        }
#endif
        if (colors.num_colors() == 0) {
            return;
        }
        std::size_t dst_bytes = 0;
        std::size_t src_bytes = 0;
        std::size_t idx_bytes = 0;
        std::size_t off_bytes = 0;
        std::size_t ord_bytes = 0;
        const bool bytes_ok =
            matrix_free::detail::mf_checked_mul(dst.size(), sizeof(T), dst_bytes) &&
            matrix_free::detail::mf_checked_mul(count, sizeof(SrcT), src_bytes) &&
            matrix_free::detail::mf_checked_mul(count, sizeof(IndexT), idx_bytes) &&
            matrix_free::detail::mf_checked_mul(colors.color_offsets.size(), sizeof(std::size_t), off_bytes) &&
            matrix_free::detail::mf_checked_mul(colors.ordered_ids.size(), sizeof(std::size_t), ord_bytes);
        const bool src_overlaps = !bytes_ok ||
            detail::memory_ranges_overlap(dst.data(), dst_bytes, src.data(), src_bytes);
        const bool idx_overlaps = !bytes_ok ||
            detail::memory_ranges_overlap(dst.data(), dst_bytes, indices.data(), idx_bytes);
        const bool meta_overlaps = !bytes_ok ||
            detail::memory_ranges_overlap(dst.data(), dst_bytes, colors.color_offsets.data(), off_bytes) ||
            detail::memory_ranges_overlap(dst.data(), dst_bytes, colors.ordered_ids.data(), ord_bytes);

        if (src_overlaps || idx_overlaps || meta_overlaps) {
            auto run_with_meta = [&](const matrix_free::ColorPartitionView& safe_colors) {
                auto run_with_idx = [&](const IndexT* idx_ptr) {
                    if (src_overlaps) {
                        detail::with_overlap_scratch<T, 1024>(
                            count, scratch, "keisan: colored scatter_add aliasing scratch error",
                            [&](T* tmp) {
                                for (std::size_t i = 0; i < count; ++i) {
                                    tmp[i] = static_cast<T>(src[i]);
                                }
                            },
                            [&](const T* tmp) {
                                detail::scatter_add_colored_unchecked(dst.data(), tmp, idx_ptr, safe_colors, max_threads);
                            }
                        );
                    } else {
                        detail::scatter_add_colored_unchecked(dst.data(), src.data(), idx_ptr, safe_colors, max_threads);
                    }
                };
                if (idx_overlaps) {
                    using MutIndexT = std::remove_const_t<IndexT>;
                    detail::with_overlap_scratch<MutIndexT, 1024>(
                        count, std::span<MutIndexT>{}, "keisan: colored scatter_add aliasing index scratch error",
                        [&](MutIndexT* idx_tmp) {
                            for (std::size_t i = 0; i < count; ++i) {
                                idx_tmp[i] = indices[i];
                            }
                        },
                        run_with_idx
                    );
                } else {
                    run_with_idx(indices.data());
                }
            };

            if (meta_overlaps) {
                const std::size_t n_off = colors.color_offsets.size();
                const std::size_t n_ord = colors.ordered_ids.size();
                detail::with_overlap_scratch<std::size_t, 1024>(
                    n_off, std::span<std::size_t>{}, "keisan: colored scatter_add metadata scratch error",
                    [&](std::size_t* off_tmp) {
                        detail::scatter_copy_size_t_cold(off_tmp, colors.color_offsets.data(), n_off);
                    },
                    [&](const std::size_t* off_tmp) {
                        detail::with_overlap_scratch<std::size_t, 1024>(
                            n_ord, std::span<std::size_t>{}, "keisan: colored scatter_add metadata scratch error",
                            [&](std::size_t* ord_tmp) {
                                detail::scatter_copy_size_t_cold(ord_tmp, colors.ordered_ids.data(), n_ord);
                            },
                            [&](const std::size_t* ord_tmp) {
                                const matrix_free::ColorPartitionView safe_colors{
                                    std::span<const std::size_t>(off_tmp, n_off),
                                    std::span<const std::size_t>(ord_tmp, n_ord)
                                };
                                run_with_meta(safe_colors);
                            }
                        );
                    }
                );
            } else {
                run_with_meta(colors);
            }
            return;
        }

        KEISAN_ASSERT_NO_ALIAS(dst.data(), dst_bytes, src.data(), src_bytes);
        KEISAN_ASSERT_NO_ALIAS(dst.data(), dst_bytes, indices.data(), idx_bytes);
        KEISAN_ASSERT_NO_ALIAS(dst.data(), dst_bytes, colors.color_offsets.data(), off_bytes);
        KEISAN_ASSERT_NO_ALIAS(dst.data(), dst_bytes, colors.ordered_ids.data(), ord_bytes);
        detail::scatter_add_colored_unchecked(dst.data(), src.data(), indices.data(), colors, max_threads);
    }

} // namespace keisan
