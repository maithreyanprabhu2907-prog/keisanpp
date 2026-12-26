#pragma once

// keisan/tensor/contract_3d.hpp - 3D sum-factorization tensor contractions

#include "transpose.hpp"

namespace keisan {

    // ============================================================================
    // Sum-Factorization / Tensor Contractions
    // ============================================================================

    enum class Axis : std::size_t {
        X = 0,
        Y = 1,
        Z = 2
    };

    namespace detail {
        template<std::size_t StaticLen = 0, typename OutT, typename InT>
        KEISAN_HOST_DEVICE KEISAN_FORCE_INLINE void scale_slice(
            OutT* KEISAN_RESTRICT dst,
            const InT* KEISAN_RESTRICT src,
            OutT alpha,
            [[maybe_unused]] std::size_t len_arg
        ) noexcept {
            const std::size_t len = (StaticLen > 0) ? StaticLen : len_arg;
            KEISAN_ASSERT_NO_ALIAS(dst, len * sizeof(OutT), src, len * sizeof(InT));
            if constexpr (StaticLen > 0 && StaticLen <= 8) {
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    ((dst[I] = alpha * static_cast<OutT>(src[I])), ...);
                }(std::make_index_sequence<StaticLen>{});
                return;
            }
            if constexpr (std::is_same_v<InT, OutT> && simd::is_supported_v<OutT>) {
                using V = simd::SimdVec<OutT>;
                constexpr std::size_t W = V::width;
                const V va(alpha);
                std::size_t idx = 0;
                for (; idx + W <= len; idx += W) {
                    (va * V::loadu(src + idx)).storeu(dst + idx);
                }
                for (; idx < len; ++idx) {
                    dst[idx] = alpha * src[idx];
                }
                return;
            }
            KEISAN_PRAGMA_SIMD
            for (std::size_t idx = 0; idx < len; ++idx) {
                dst[idx] = alpha * static_cast<OutT>(src[idx]);
            }
        }

        template<std::size_t StaticLen = 0, typename OutT, typename InT>
        KEISAN_HOST_DEVICE KEISAN_FORCE_INLINE void axpy_slice(
            OutT* KEISAN_RESTRICT dst,
            const InT* KEISAN_RESTRICT src,
            OutT alpha,
            [[maybe_unused]] std::size_t len_arg
        ) noexcept {
            const std::size_t len = (StaticLen > 0) ? StaticLen : len_arg;
            KEISAN_ASSERT_NO_ALIAS(dst, len * sizeof(OutT), src, len * sizeof(InT));
            if constexpr (StaticLen > 0 && StaticLen <= 8) {
                [&]<std::size_t... I>(std::index_sequence<I...>) {
                    ((dst[I] += alpha * static_cast<OutT>(src[I])), ...);
                }(std::make_index_sequence<StaticLen>{});
                return;
            }
            if constexpr (std::is_same_v<InT, OutT> && simd::is_supported_v<OutT>) {
                using V = simd::SimdVec<OutT>;
                constexpr std::size_t W = V::width;
                const V va(alpha);
                std::size_t idx = 0;
                for (; idx + W <= len; idx += W) {
                    const V vd = V::loadu(dst + idx);
                    const V vs = V::loadu(src + idx);
                    (vd + va * vs).storeu(dst + idx);
                }
                for (; idx < len; ++idx) {
                    dst[idx] += alpha * src[idx];
                }
                return;
            }
            KEISAN_PRAGMA_SIMD
            for (std::size_t idx = 0; idx < len; ++idx) {
                dst[idx] += alpha * static_cast<OutT>(src[idx]);
            }
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 std::size_t StaticNx = 0, std::size_t StaticNy = 0, std::size_t StaticNz = 0,
                 typename MatT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE inline void contract_axis_rect_noalias(
            const MatT* KEISAN_RESTRICT op_matrix,
            const InT* KEISAN_RESTRICT in_tensor,
            OutT* KEISAN_RESTRICT out_tensor,
            [[maybe_unused]] std::size_t out_axis_dim,
            [[maybe_unused]] std::size_t dim_x,
            [[maybe_unused]] std::size_t dim_y,
            [[maybe_unused]] std::size_t dim_z
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            const std::size_t nx = (StaticNx > 0) ? StaticNx : dim_x;
            const std::size_t ny = (StaticNy > 0) ? StaticNy : dim_y;
            const std::size_t nz = (StaticNz > 0) ? StaticNz : dim_z;
            {
                const std::size_t in_dim_chk = (InDim > 0) ? InDim : (axis_idx == 0 ? nx : (axis_idx == 1 ? ny : nz));
                const std::size_t od_chk = (OutDim > 0) ? OutDim : out_axis_dim;
                const std::size_t in_elems = (axis_idx == 0) ? (in_dim_chk * ny * nz)
                                            : (axis_idx == 1) ? (nx * in_dim_chk * nz)
                                                              : (nx * ny * in_dim_chk);
                const std::size_t out_elems = (axis_idx == 0) ? (od_chk * ny * nz)
                                             : (axis_idx == 1) ? (nx * od_chk * nz)
                                                               : (nx * ny * od_chk);
                KEISAN_ASSERT_NO_ALIAS(out_tensor, out_elems * sizeof(OutT), op_matrix, od_chk * in_dim_chk * sizeof(MatT));
                KEISAN_ASSERT_NO_ALIAS(out_tensor, out_elems * sizeof(OutT), in_tensor, in_elems * sizeof(InT));
            }
            if constexpr (axis_idx == 0) {
                const std::size_t n_pencils = ny * nz;
                constexpr std::size_t static_in_dim = (InDim > 0) ? InDim : StaticNx;
                const std::size_t in_dim = (static_in_dim > 0) ? static_in_dim : nx;
                const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
                for (std::size_t p = 0; p < n_pencils; ++p) {
                    const InT* KEISAN_RESTRICT in_ptr = in_tensor + p * in_dim;
                    OutT* KEISAN_RESTRICT out_ptr = out_tensor + p * od;
                    for (std::size_t i = 0; i < od; ++i) {
                        const MatT* KEISAN_RESTRICT row = op_matrix + i * in_dim;
                        if constexpr (static_in_dim > 0 && static_in_dim <= 8) {
                            OutT sum{0};
                            [&]<std::size_t... J>(std::index_sequence<J...>) {
                                ((sum += static_cast<OutT>(row[J]) * static_cast<OutT>(in_ptr[J])), ...);
                            }(std::make_index_sequence<static_in_dim>{});
                            out_ptr[i] = sum;
                            continue;
                        }
                        if constexpr (std::is_same_v<MatT, OutT> && std::is_same_v<InT, OutT> &&
                                      simd::is_supported_v<OutT>) {
                            using V = simd::SimdVec<OutT>;
                            constexpr std::size_t W = V::width;
                            V vacc(OutT{0});
                            std::size_t j = 0;
                            for (; j + W <= in_dim; j += W) {
                                vacc += V::loadu(row + j) * V::loadu(in_ptr + j);
                            }
                            OutT sum = simd::reduce_add(vacc);
                            for (; j < in_dim; ++j) {
                                sum += row[j] * in_ptr[j];
                            }
                            out_ptr[i] = sum;
                            continue;
                        }
                        OutT acc0{0}, acc1{0}, acc2{0}, acc3{0};
                        std::size_t j = 0;
                        for (; j + 4 <= in_dim; j += 4) {
                            acc0 += static_cast<OutT>(row[j + 0]) * static_cast<OutT>(in_ptr[j + 0]);
                            acc1 += static_cast<OutT>(row[j + 1]) * static_cast<OutT>(in_ptr[j + 1]);
                            acc2 += static_cast<OutT>(row[j + 2]) * static_cast<OutT>(in_ptr[j + 2]);
                            acc3 += static_cast<OutT>(row[j + 3]) * static_cast<OutT>(in_ptr[j + 3]);
                        }
                        OutT sum = (acc0 + acc1) + (acc2 + acc3);
                        for (; j < in_dim; ++j) {
                            sum += static_cast<OutT>(row[j]) * static_cast<OutT>(in_ptr[j]);
                        }
                        out_ptr[i] = sum;
                    }
                }
            } else if constexpr (axis_idx == 1) {
                constexpr std::size_t static_in_dim = (InDim > 0) ? InDim : StaticNy;
                const std::size_t in_dim = (static_in_dim > 0) ? static_in_dim : ny;
                const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
                for (std::size_t k = 0; k < nz; ++k) {
                    const InT* KEISAN_RESTRICT in_k = in_tensor + k * (nx * in_dim);
                    OutT* KEISAN_RESTRICT out_k = out_tensor + k * (nx * od);
                    for (std::size_t j = 0; j < od; ++j) {
                        OutT* KEISAN_RESTRICT out_row = out_k + j * nx;
                        const MatT* KEISAN_RESTRICT row = op_matrix + j * in_dim;
                        scale_slice<StaticNx>(out_row, in_k, static_cast<OutT>(row[0]), nx);
                        for (std::size_t q = 1; q < in_dim; ++q) {
                            axpy_slice<StaticNx>(out_row, in_k + q * nx, static_cast<OutT>(row[q]), nx);
                        }
                    }
                }
            } else if constexpr (axis_idx == 2) {
                constexpr std::size_t static_nxy = (StaticNx > 0 && StaticNy > 0) ? (StaticNx * StaticNy) : 0;
                const std::size_t nxy = (static_nxy > 0) ? static_nxy : (nx * ny);
                constexpr std::size_t static_in_dim = (InDim > 0) ? InDim : StaticNz;
                const std::size_t in_dim = (static_in_dim > 0) ? static_in_dim : nz;
                const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
                for (std::size_t k = 0; k < od; ++k) {
                    OutT* KEISAN_RESTRICT out_plane = out_tensor + k * nxy;
                    const MatT* KEISAN_RESTRICT row = op_matrix + k * in_dim;
                    scale_slice<static_nxy>(out_plane, in_tensor, static_cast<OutT>(row[0]), nxy);
                    for (std::size_t r = 1; r < in_dim; ++r) {
                        axpy_slice<static_nxy>(out_plane, in_tensor + r * nxy, static_cast<OutT>(row[r]), nxy);
                    }
                }
            }
        }

        template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE inline void contract_axis_noalias(
            const MatT* KEISAN_RESTRICT op_matrix,
            const InT* KEISAN_RESTRICT in_tensor,
            OutT* KEISAN_RESTRICT out_tensor,
            std::size_t dim_x,
            std::size_t dim_y,
            std::size_t dim_z
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
            contract_axis_rect_noalias<AxisDir, AxisDim, AxisDim>(op_matrix, in_tensor, out_tensor, dim, dim_x, dim_y, dim_z);
        }
        template<auto AxisDir, std::size_t OutDim, std::size_t InDim>
        KEISAN_HOST_DEVICE inline void validate_contract_static_dims(
            [[maybe_unused]] std::size_t out_axis_dim,
            [[maybe_unused]] std::size_t dim_x,
            [[maybe_unused]] std::size_t dim_y,
            [[maybe_unused]] std::size_t dim_z,
            const char* out_msg,
            const char* in_x_msg,
            const char* in_y_msg,
            const char* in_z_msg
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            static_assert(axis_idx <= 2, "keisan: contract_axis Axis must be 0 (X), 1 (Y), or 2 (Z)");
            if constexpr (OutDim > 0) {
                KEISAN_DEVICE_ASSERT(out_axis_dim == OutDim, out_msg);
            }
            if constexpr (axis_idx == 0 && InDim > 0) {
                KEISAN_DEVICE_ASSERT(dim_x == InDim, in_x_msg);
            }
            if constexpr (axis_idx == 1 && InDim > 0) {
                KEISAN_DEVICE_ASSERT(dim_y == InDim, in_y_msg);
            }
            if constexpr (axis_idx == 2 && InDim > 0) {
                KEISAN_DEVICE_ASSERT(dim_z == InDim, in_z_msg);
            }
            (void)out_msg;
            (void)in_x_msg;
            (void)in_y_msg;
            (void)in_z_msg;
        }
    } // namespace detail

    // Rectangular 3D tensor contraction along AxisDir: op_matrix is (out_axis_dim x in_dim) row-major.
    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis_rectangular(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::span<OutT> scratch
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        detail::validate_contract_static_dims<AxisDir, OutDim, InDim>(
            out_axis_dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_rectangular",
            "keisan: dim_x must match InDim for Axis 0 contraction",
            "keisan: dim_y must match InDim for Axis 1 contraction",
            "keisan: dim_z must match InDim for Axis 2 contraction");

        if (dim_x == 0 || dim_y == 0 || dim_z == 0 || out_axis_dim == 0) return;

        KEISAN_DEVICE_ASSERT(op_matrix != nullptr, "keisan: null matrix pointer in contract_axis_rectangular");
        KEISAN_DEVICE_ASSERT(in_tensor != nullptr, "keisan: null input pointer in contract_axis_rectangular");
        KEISAN_DEVICE_ASSERT(out_tensor != nullptr, "keisan: null output pointer in contract_axis_rectangular");

        const std::size_t out_nx = (axis_idx == 0) ? out_axis_dim : dim_x;
        const std::size_t out_ny = (axis_idx == 1) ? out_axis_dim : dim_y;
        const std::size_t out_nz = (axis_idx == 2) ? out_axis_dim : dim_z;

        std::size_t in_total = 0;
        std::size_t out_total = 0;
        if (!detail::checked_tensor_elements(dim_x, dim_y, dim_z, in_total) ||
            !detail::checked_tensor_elements(out_nx, out_ny, out_nz, out_total)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular dimensions overflow");
            return;
        }
        if (in_total > std::numeric_limits<std::size_t>::max() / sizeof(InT) ||
            out_total > std::numeric_limits<std::size_t>::max() / sizeof(OutT)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular byte size overflow");
            return;
        }

        const std::size_t in_axis_dim = (axis_idx == 0) ? dim_x : ((axis_idx == 1) ? dim_y : dim_z);
        const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
        if (in_axis_dim > 0 && od > std::numeric_limits<std::size_t>::max() / in_axis_dim) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular operator dimensions overflow");
            return;
        }
        const std::size_t op_elems = od * in_axis_dim;
        if (op_elems > std::numeric_limits<std::size_t>::max() / sizeof(MatT)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular operator byte size overflow");
            return;
        }
        const bool aliased =
            detail::memory_ranges_overlap(in_tensor, in_total * sizeof(InT), out_tensor, out_total * sizeof(OutT)) ||
            detail::memory_ranges_overlap(op_matrix, op_elems * sizeof(MatT), out_tensor, out_total * sizeof(OutT));
        if (aliased) {
            detail::with_overlap_scratch<OutT, 1024>(
                out_total, scratch,
                "keisan: contract_axis_rectangular aliasing scratch/buffer error",
                [&](OutT* buf) {
                    detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, buf, out_axis_dim, dim_x, dim_y, dim_z);
                },
                [&](const OutT* buf) {
                    for (std::size_t idx = 0; idx < out_total; ++idx) {
                        if constexpr (!std::is_same_v<InT, OutT> && std::is_trivially_destructible_v<OutT>) {
                            ::new (static_cast<void*>(out_tensor + idx)) OutT(buf[idx]);
                        } else {
                            out_tensor[idx] = buf[idx];
                        }
                    }
                }
            );
            return;
        }

        detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor, out_axis_dim, dim_x, dim_y, dim_z);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis_rectangular(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z = 1
    ) {
        contract_axis_rectangular<AxisDir, OutDim, InDim>(
            op_matrix, in_tensor, out_tensor, out_axis_dim, dim_x, dim_y, dim_z, std::span<OutT>{});
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT,
             std::size_t MatrixExtent, std::size_t InExtent, std::size_t OutExtent>
    KEISAN_HOST_DEVICE inline void contract_axis_rectangular(
        std::span<MatT, MatrixExtent> op_matrix,
        std::span<InT, InExtent> in_tensor,
        std::span<OutT, OutExtent> out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z = 1,
        std::span<OutT> scratch = {}
    ) {
        detail::validate_contract_static_dims<AxisDir, OutDim, InDim>(
            out_axis_dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_rectangular",
            "keisan: dim_x must match InDim for Axis 0 contraction",
            "keisan: dim_y must match InDim for Axis 1 contraction",
            "keisan: dim_z must match InDim for Axis 2 contraction");
        if (dim_x == 0 || dim_y == 0 || dim_z == 0 || out_axis_dim == 0) return;
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t in_dim = (InDim > 0) ? InDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
        const std::size_t out_nx = (axis_idx == 0) ? od : dim_x;
        const std::size_t out_ny = (axis_idx == 1) ? od : dim_y;
        const std::size_t out_nz = (axis_idx == 2) ? od : dim_z;

        std::size_t in_total = 0;
        std::size_t out_total = 0;
        if (!detail::checked_tensor_elements(dim_x, dim_y, dim_z, in_total) ||
            !detail::checked_tensor_elements(out_nx, out_ny, out_nz, out_total) ||
            od > std::numeric_limits<std::size_t>::max() / in_dim) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_rectangular span dimensions overflow");
            return;
        }
        if (op_matrix.size() < od * in_dim || in_tensor.size() < in_total || out_tensor.size() < out_total) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_rectangular span size too small");
            return;
        }
        contract_axis_rectangular<AxisDir, OutDim, InDim>(
            op_matrix.data(), in_tensor.data(), out_tensor.data(), out_axis_dim, dim_x, dim_y, dim_z, scratch);
    }

    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        [[maybe_unused]] std::size_t dim_x,
        [[maybe_unused]] std::size_t dim_y,
        [[maybe_unused]] std::size_t dim_z = 1
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        contract_axis_rectangular<AxisDir, AxisDim, AxisDim>(op_matrix, in_tensor, out_tensor, dim, dim_x, dim_y, dim_z);
    }

    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT,
             std::size_t MatrixExtent, std::size_t InExtent, std::size_t OutExtent>
    KEISAN_HOST_DEVICE inline void contract_axis(
        std::span<MatT, MatrixExtent> op_matrix,
        std::span<InT, InExtent> in_tensor,
        std::span<OutT, OutExtent> out_tensor,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z = 1,
        std::span<OutT> scratch = {}
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        detail::validate_contract_static_dims<AxisDir, AxisDim, AxisDim>(
            dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_rectangular",
            "keisan: dim_x must match InDim for Axis 0 contraction",
            "keisan: dim_y must match InDim for Axis 1 contraction",
            "keisan: dim_z must match InDim for Axis 2 contraction");
        if (dim_x == 0 || dim_y == 0 || dim_z == 0) return;
        if (dim_x > std::numeric_limits<std::size_t>::max() / dim_y ||
            (dim_x * dim_y) > std::numeric_limits<std::size_t>::max() / dim_z ||
            dim > std::numeric_limits<std::size_t>::max() / dim) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis span dimensions overflow");
            return;
        }
        const std::size_t total = dim_x * dim_y * dim_z;
        if (op_matrix.size() < dim * dim || in_tensor.size() < total || out_tensor.size() < total) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis span size too small");
            return;
        }
        contract_axis_rectangular<AxisDir, AxisDim, AxisDim>(
            op_matrix.data(), in_tensor.data(), out_tensor.data(), dim, dim_x, dim_y, dim_z, scratch);
    }

    namespace detail {
        struct BatchedContractMeta {
            std::size_t in_elem = 0;
            std::size_t out_elem = 0;
            std::size_t total_in = 0;
            std::size_t total_out = 0;
            std::size_t op_elems = 0;
            bool op_aliased = false;
            bool aliased = false;
            bool in_place_stack = false;
        };

        template<auto AxisDir, std::size_t OutDim, std::size_t InDim, typename MatT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE inline bool compute_batched_contract_dims(
            std::size_t out_axis_dim,
            std::size_t dim_x,
            std::size_t dim_y,
            std::size_t dim_z,
            std::size_t batch_size,
            BatchedContractMeta& meta,
            const char* dim_overflow_msg,
            const char* batch_overflow_msg
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            const std::size_t od = (OutDim > 0) ? OutDim : out_axis_dim;
            const std::size_t in_dim = (InDim > 0) ? InDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
            const std::size_t out_nx = (axis_idx == 0) ? od : dim_x;
            const std::size_t out_ny = (axis_idx == 1) ? od : dim_y;
            const std::size_t out_nz = (axis_idx == 2) ? od : dim_z;

            if (!detail::checked_tensor_elements(dim_x, dim_y, dim_z, meta.in_elem) ||
                !detail::checked_tensor_elements(out_nx, out_ny, out_nz, meta.out_elem) ||
                od > std::numeric_limits<std::size_t>::max() / in_dim) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, dim_overflow_msg);
                return false;
            }
            if (batch_size > std::numeric_limits<std::size_t>::max() / meta.in_elem ||
                batch_size > std::numeric_limits<std::size_t>::max() / meta.out_elem) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, batch_overflow_msg);
                return false;
            }
            meta.total_in = batch_size * meta.in_elem;
            meta.total_out = batch_size * meta.out_elem;
            meta.op_elems = od * in_dim;
            if (meta.total_in > std::numeric_limits<std::size_t>::max() / sizeof(InT) ||
                meta.total_out > std::numeric_limits<std::size_t>::max() / sizeof(OutT) ||
                meta.op_elems > std::numeric_limits<std::size_t>::max() / sizeof(MatT)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched byte size overflow");
                return false;
            }
            return true;
        }

        template<auto AxisDir, std::size_t OutDim, std::size_t InDim, std::size_t StackCap = 1024,
                 typename MatT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE inline bool compute_batched_contract_meta(
            const MatT* op_matrix,
            const InT* in_tensor,
            const OutT* out_tensor,
            std::size_t out_axis_dim,
            std::size_t dim_x,
            std::size_t dim_y,
            std::size_t dim_z,
            std::size_t batch_size,
            BatchedContractMeta& meta
        ) {
            if (!compute_batched_contract_dims<AxisDir, OutDim, InDim, MatT, InT, OutT>(
                    out_axis_dim, dim_x, dim_y, dim_z, batch_size, meta,
                    "keisan: contract_axis_batched dimensions overflow",
                    "keisan: contract_axis_batched batch size overflow")) {
                return false;
            }
            meta.op_aliased = detail::memory_ranges_overlap(
                op_matrix, meta.op_elems * sizeof(MatT), out_tensor, meta.total_out * sizeof(OutT));
            meta.aliased = detail::memory_ranges_overlap(
                in_tensor, meta.total_in * sizeof(InT), out_tensor, meta.total_out * sizeof(OutT)) || meta.op_aliased;
            meta.in_place_stack = !meta.op_aliased &&
                static_cast<const void*>(in_tensor) == static_cast<const void*>(out_tensor) &&
                sizeof(OutT) <= sizeof(InT) &&
                meta.in_elem == meta.out_elem && meta.out_elem <= StackCap;
            return true;
        }
    } // namespace detail

    // Batched rectangular 3D tensor contraction across batch_size elements.
    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        std::span<OutT> scratch = {}
    ) {
        detail::validate_contract_static_dims<AxisDir, OutDim, InDim>(
            out_axis_dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_batched",
            "keisan: dim_x must match InDim for Axis 0 batched contraction",
            "keisan: dim_y must match InDim for Axis 1 batched contraction",
            "keisan: dim_z must match InDim for Axis 2 batched contraction");

        if (batch_size == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0 || out_axis_dim == 0) return;

        KEISAN_DEVICE_ASSERT(op_matrix != nullptr, "keisan: null matrix pointer in contract_axis_batched");
        KEISAN_DEVICE_ASSERT(in_tensor != nullptr, "keisan: null input pointer in contract_axis_batched");
        KEISAN_DEVICE_ASSERT(out_tensor != nullptr, "keisan: null output pointer in contract_axis_batched");

        constexpr std::size_t STACK_TOTAL_CAP = 1024;
        detail::BatchedContractMeta meta;
        if (!detail::compute_batched_contract_meta<AxisDir, OutDim, InDim, STACK_TOTAL_CAP>(
                op_matrix, in_tensor, out_tensor, out_axis_dim, dim_x, dim_y, dim_z, batch_size, meta)) {
            return;
        }
        const std::size_t in_elem = meta.in_elem;
        const std::size_t out_elem = meta.out_elem;
        const std::size_t total_out = meta.total_out;

        if (meta.aliased) {
            if (meta.in_place_stack) {
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                #pragma omp parallel for schedule(static) if(sizeof(OutT) == sizeof(InT) && batch_size >= 64 && total_out >= 4096)
                for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(batch_size); ++b_s) {
                    const std::size_t b = static_cast<std::size_t>(b_s);
                    OutT local_buf[STACK_TOTAL_CAP];
                    const InT* in_b = in_tensor + b * in_elem;
                    OutT* out_b = out_tensor + b * out_elem;
                    detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(op_matrix, in_b, local_buf, out_axis_dim, dim_x, dim_y, dim_z);
                    for (std::size_t idx = 0; idx < out_elem; ++idx) {
                        if constexpr (!std::is_same_v<InT, OutT> && std::is_trivially_destructible_v<OutT>) {
                            ::new (static_cast<void*>(out_b + idx)) OutT(local_buf[idx]);
                        } else {
                            out_b[idx] = local_buf[idx];
                        }
                    }
                }
#else
                OutT local_buf[STACK_TOTAL_CAP];
                for (std::size_t b = 0; b < batch_size; ++b) {
                    const InT* in_b = in_tensor + b * in_elem;
                    OutT* out_b = out_tensor + b * out_elem;
                    detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(op_matrix, in_b, local_buf, out_axis_dim, dim_x, dim_y, dim_z);
                    for (std::size_t idx = 0; idx < out_elem; ++idx) {
                        if constexpr (!std::is_same_v<InT, OutT> && std::is_trivially_destructible_v<OutT>) {
                            ::new (static_cast<void*>(out_b + idx)) OutT(local_buf[idx]);
                        } else {
                            out_b[idx] = local_buf[idx];
                        }
                    }
                }
#endif
                return;
            }
            detail::with_overlap_scratch<OutT, STACK_TOTAL_CAP>(
                total_out, scratch,
                "keisan: contract_axis_batched aliased buffer exceeds stack capacity",
                [&](OutT* buf) {
                    for (std::size_t b = 0; b < batch_size; ++b) {
                        detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(
                            op_matrix, in_tensor + b * in_elem, buf + b * out_elem, out_axis_dim, dim_x, dim_y, dim_z);
                    }
                },
                [&](const OutT* buf) {
                    for (std::size_t idx = 0; idx < total_out; ++idx) {
                        if constexpr (!std::is_same_v<InT, OutT> && std::is_trivially_destructible_v<OutT>) {
                            ::new (static_cast<void*>(out_tensor + idx)) OutT(buf[idx]);
                        } else {
                            out_tensor[idx] = buf[idx];
                        }
                    }
                }
            );
            return;
        }

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        #pragma omp parallel for schedule(static) if(batch_size >= 64 && total_out >= 4096)
        for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(batch_size); ++b_s) {
            const std::size_t b = static_cast<std::size_t>(b_s);
            detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(
                op_matrix, in_tensor + b * in_elem, out_tensor + b * out_elem, out_axis_dim, dim_x, dim_y, dim_z);
        }
#else
        for (std::size_t b = 0; b < batch_size; ++b) {
            detail::contract_axis_rect_noalias<AxisDir, OutDim, InDim>(
                op_matrix, in_tensor + b * in_elem, out_tensor + b * out_elem, out_axis_dim, dim_x, dim_y, dim_z);
        }
#endif
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0, typename MatT, typename InT, typename OutT,
             std::size_t MatrixExtent, std::size_t InExtent, std::size_t OutExtent>
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        std::span<MatT, MatrixExtent> op_matrix,
        std::span<InT, InExtent> in_tensor,
        std::span<OutT, OutExtent> out_tensor,
        std::size_t out_axis_dim,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        std::span<OutT> scratch = {}
    ) {
        detail::validate_contract_static_dims<AxisDir, OutDim, InDim>(
            out_axis_dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_batched",
            "keisan: dim_x must match InDim for Axis 0 batched contraction",
            "keisan: dim_y must match InDim for Axis 1 batched contraction",
            "keisan: dim_z must match InDim for Axis 2 batched contraction");
        if (batch_size == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0 || out_axis_dim == 0) return;
        detail::BatchedContractMeta meta;
        if (!detail::compute_batched_contract_dims<AxisDir, OutDim, InDim, MatT, InT, OutT>(
                out_axis_dim, dim_x, dim_y, dim_z, batch_size, meta,
                "keisan: contract_axis_batched span dimensions overflow",
                "keisan: contract_axis_batched span batch overflow")) {
            return;
        }
        if (op_matrix.size() < meta.op_elems || in_tensor.size() < meta.total_in || out_tensor.size() < meta.total_out) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_batched span size too small");
            return;
        }
        contract_axis_batched<AxisDir, OutDim, InDim>(
            op_matrix.data(), in_tensor.data(), out_tensor.data(), out_axis_dim, dim_x, dim_y, dim_z, batch_size, scratch);
    }

    // Batched square 3D tensor contraction across batch_size elements.
    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT>
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        std::span<OutT> scratch = {}
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        contract_axis_batched<AxisDir, AxisDim, AxisDim>(op_matrix, in_tensor, out_tensor, dim, dim_x, dim_y, dim_z, batch_size, scratch);
    }

    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT>
    inline void contract_axis_batched(
        const MatT* op_matrix,
        const InT* in_tensor,
        OutT* out_tensor,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        WorkspaceArena& arena
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        detail::validate_contract_static_dims<AxisDir, AxisDim, AxisDim>(
            dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_batched",
            "keisan: dim_x must match InDim for Axis 0 batched contraction",
            "keisan: dim_y must match InDim for Axis 1 batched contraction",
            "keisan: dim_z must match InDim for Axis 2 batched contraction");
        if (batch_size == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0) return;
        constexpr std::size_t STACK_TOTAL_CAP = 1024;
        detail::BatchedContractMeta meta;
        if (!detail::compute_batched_contract_meta<AxisDir, AxisDim, AxisDim, STACK_TOTAL_CAP>(
                op_matrix, in_tensor, out_tensor, dim, dim_x, dim_y, dim_z, batch_size, meta)) {
            return;
        }
        if (meta.aliased && !meta.in_place_stack && meta.total_out > STACK_TOTAL_CAP) {
            auto scope = arena.scope();
            auto scratch = arena.allocate<OutT>(meta.total_out);
            contract_axis_batched<AxisDir, AxisDim>(op_matrix, in_tensor, out_tensor, dim_x, dim_y, dim_z, batch_size, scratch);
            return;
        }
        contract_axis_batched<AxisDir, AxisDim>(op_matrix, in_tensor, out_tensor, dim_x, dim_y, dim_z, batch_size, std::span<OutT>{});
    }

    template<auto AxisDir, std::size_t AxisDim = 0, typename MatT, typename InT, typename OutT,
             std::size_t MatrixExtent, std::size_t InExtent, std::size_t OutExtent>
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        std::span<MatT, MatrixExtent> op_matrix,
        std::span<InT, InExtent> in_tensor,
        std::span<OutT, OutExtent> out_tensor,
        std::size_t dim_x,
        std::size_t dim_y,
        std::size_t dim_z,
        std::size_t batch_size,
        std::span<OutT> scratch = {}
    ) {
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        const std::size_t dim = (AxisDim > 0) ? AxisDim : (axis_idx == 0 ? dim_x : (axis_idx == 1 ? dim_y : dim_z));
        detail::validate_contract_static_dims<AxisDir, AxisDim, AxisDim>(
            dim, dim_x, dim_y, dim_z,
            "keisan: out_axis_dim must match OutDim in contract_axis_batched",
            "keisan: dim_x must match InDim for Axis 0 batched contraction",
            "keisan: dim_y must match InDim for Axis 1 batched contraction",
            "keisan: dim_z must match InDim for Axis 2 batched contraction");
        if (batch_size == 0 || dim_x == 0 || dim_y == 0 || dim_z == 0) return;
        detail::BatchedContractMeta meta;
        if (!detail::compute_batched_contract_dims<AxisDir, AxisDim, AxisDim, MatT, InT, OutT>(
                dim, dim_x, dim_y, dim_z, batch_size, meta,
                "keisan: contract_axis_batched span dimensions overflow",
                "keisan: contract_axis_batched span batch overflow")) {
            return;
        }
        if (op_matrix.size() < meta.op_elems || in_tensor.size() < meta.total_in || out_tensor.size() < meta.total_out) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_batched span size too small");
            return;
        }
        contract_axis_batched<AxisDir, AxisDim>(op_matrix.data(), in_tensor.data(), out_tensor.data(), dim_x, dim_y, dim_z, batch_size, scratch);
    }

} // namespace keisan
