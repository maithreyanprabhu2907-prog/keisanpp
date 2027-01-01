#pragma once

// keisan/views/view_ops.hpp - MatrixView & TensorView3D overloads for matvec and contract_axis

#include "tensor_view3d.hpp"
#include "../gemm.hpp"
#include "../ktensor.hpp"

namespace keisan {

    // ============================================================================
    // MatrixView overloads for matvec / matvec_transposed
    // ============================================================================

    namespace detail {
        template<typename T, std::size_t Rows, std::size_t Cols>
        struct is_noalias_view_target<MatrixView<T, Rows, Cols>> : std::bool_constant<!std::is_const_v<T>> {};

        template<typename T, std::size_t Nx, std::size_t Ny, std::size_t Nz>
        struct is_noalias_view_target<TensorView3D<T, Nx, Ny, Nz>> : std::bool_constant<!std::is_const_v<T>> {};

        template<typename T, std::size_t Nx, std::size_t Ny, std::size_t Nz, std::size_t Extent>
        struct is_noalias_view_target<std::span<TensorView3D<T, Nx, Ny, Nz>, Extent>>
            : std::bool_constant<!std::is_const_v<T>> {};

        template<typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void matvec_view_impl(
            MatrixView<MatT, MatRows, MatCols> matrix,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(MatRows == std::dynamic_extent || OutExt == std::dynamic_extent || MatRows == OutExt,
                          "keisan: matvec static output_vec extent mismatch with MatrixView rows");
            static_assert(MatCols == std::dynamic_extent || InExt == std::dynamic_extent || MatCols == InExt,
                          "keisan: matvec static input_vec extent mismatch with MatrixView cols");
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.cols(), "keisan: matvec input_vec size mismatch with matrix.cols()");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.rows(), "keisan: matvec output_vec size mismatch with matrix.rows()");
            if (matrix.empty()) return;

            constexpr std::size_t eff_rows = (MatRows != std::dynamic_extent) ? MatRows : OutExt;
            constexpr std::size_t eff_cols = (MatCols != std::dynamic_extent) ? MatCols : InExt;
            constexpr std::size_t static_rows = (eff_rows != std::dynamic_extent) ? eff_rows : 0;
            constexpr std::size_t static_cols = (eff_cols != std::dynamic_extent) ? eff_cols : 0;

            const std::size_t rows = (eff_rows != std::dynamic_extent) ? eff_rows : matrix.rows();
            const std::size_t cols = (eff_cols != std::dynamic_extent) ? eff_cols : matrix.cols();
            const MatT* A = matrix.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

            std::size_t mat_bytes = 0;
            if (!matrix_view_byte_span(matrix, mat_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView::matvec byte span overflow");
                return;
            }
            std::size_t x_bytes = 0;
            std::size_t y_bytes = 0;
            if (!checked_size_mul(cols, sizeof(VecInT), x_bytes) ||
                !checked_size_mul(rows, sizeof(VecOutT), y_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView::matvec operand byte size overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(x, x_bytes, y, y_bytes) ||
                               memory_ranges_overlap(A, mat_bytes, y, y_bytes);
            if (alias) {
                with_overlap_scratch<VecOutT, 128>(
                    rows,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: MatrixView::matvec aliasing scratch/buffer error",
                    [&](VecOutT* tmp) {
                        matvec_noalias<static_rows, static_cols>(A, x, tmp, rows, cols, matrix.row_stride());
                    },
                    [&](const VecOutT* tmp) {
                        for (std::size_t r = 0; r < rows; ++r) {
                            y[r] = tmp[r];
                        }
                    }
                );
                return;
            }
            matvec_noalias<static_rows, static_cols>(A, x, y, rows, cols, matrix.row_stride());
        }

        template<typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void matvec_transposed_view_impl(
            MatrixView<MatT, MatRows, MatCols> matrix,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(MatRows == std::dynamic_extent || InExt == std::dynamic_extent || MatRows == InExt,
                          "keisan: matvec_transposed static input_vec extent mismatch with MatrixView rows");
            static_assert(MatCols == std::dynamic_extent || OutExt == std::dynamic_extent || MatCols == OutExt,
                          "keisan: matvec_transposed static output_vec extent mismatch with MatrixView cols");
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.rows(), "keisan: matvec_transposed input_vec size mismatch with matrix.rows()");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.cols(), "keisan: matvec_transposed output_vec size mismatch with matrix.cols()");
            if (matrix.empty()) return;

            constexpr std::size_t eff_rows = (MatRows != std::dynamic_extent) ? MatRows : InExt;
            constexpr std::size_t eff_cols = (MatCols != std::dynamic_extent) ? MatCols : OutExt;
            constexpr std::size_t static_rows = (eff_rows != std::dynamic_extent) ? eff_rows : 0;
            constexpr std::size_t static_cols = (eff_cols != std::dynamic_extent) ? eff_cols : 0;

            const std::size_t rows = (eff_rows != std::dynamic_extent) ? eff_rows : matrix.rows();
            const std::size_t cols = (eff_cols != std::dynamic_extent) ? eff_cols : matrix.cols();
            const MatT* A = matrix.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

            std::size_t mat_bytes = 0;
            if (!matrix_view_byte_span(matrix, mat_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView::matvec_transposed byte span overflow");
                return;
            }
            std::size_t x_bytes = 0;
            std::size_t y_bytes = 0;
            if (!checked_size_mul(rows, sizeof(VecInT), x_bytes) ||
                !checked_size_mul(cols, sizeof(VecOutT), y_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: MatrixView::matvec_transposed operand byte size overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(x, x_bytes, y, y_bytes) ||
                               memory_ranges_overlap(A, mat_bytes, y, y_bytes);
            if (alias) {
                with_overlap_scratch<VecOutT, 128>(
                    cols,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: MatrixView::matvec_transposed aliasing scratch/buffer error",
                    [&](VecOutT* tmp) {
                        matvec_transposed_noalias<static_rows, static_cols>(A, x, tmp, rows, cols, matrix.row_stride());
                    },
                    [&](const VecOutT* tmp) {
                        for (std::size_t c = 0; c < cols; ++c) {
                            y[c] = tmp[c];
                        }
                    }
                );
                return;
            }
            matvec_transposed_noalias<static_rows, static_cols>(A, x, y, rows, cols, matrix.row_stride());
        }
        template<typename Dst>
        KEISAN_HOST_DEVICE_INLINE constexpr auto as_mutable_span_view(Dst& dst) noexcept {
            using Clean = std::remove_cvref_t<Dst>;
            if constexpr (is_std_span_v<Clean>) {
                return dst;
            } else if constexpr (is_std_array_v<Clean>) {
                return std::span<typename Clean::value_type, std::tuple_size_v<Clean>>(dst);
            } else {
                return std::span<typename Clean::value_type>(dst.data(), dst.size());
            }
        }

        template<typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt>
        KEISAN_HOST_DEVICE inline void matvec_view_noalias_impl(
            MatrixView<MatT, MatRows, MatCols> matrix,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec
        ) {
            static_assert(MatRows == std::dynamic_extent || OutExt == std::dynamic_extent || MatRows == OutExt,
                          "keisan: matvec static output_vec extent mismatch with MatrixView rows");
            static_assert(MatCols == std::dynamic_extent || InExt == std::dynamic_extent || MatCols == InExt,
                          "keisan: matvec static input_vec extent mismatch with MatrixView cols");
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.cols(), "keisan: matvec input_vec size mismatch with matrix.cols()");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.rows(), "keisan: matvec output_vec size mismatch with matrix.rows()");
            if (matrix.empty()) return;

            constexpr std::size_t eff_rows = (MatRows != std::dynamic_extent) ? MatRows : OutExt;
            constexpr std::size_t eff_cols = (MatCols != std::dynamic_extent) ? MatCols : InExt;
            constexpr std::size_t static_rows = (eff_rows != std::dynamic_extent) ? eff_rows : 0;
            constexpr std::size_t static_cols = (eff_cols != std::dynamic_extent) ? eff_cols : 0;

            const std::size_t rows = (eff_rows != std::dynamic_extent) ? eff_rows : matrix.rows();
            const std::size_t cols = (eff_cols != std::dynamic_extent) ? eff_cols : matrix.cols();
            const MatT* A = matrix.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t mat_bytes = 0, x_bytes = 0, y_bytes = 0;
            const bool ok = matrix_view_byte_span(matrix, mat_bytes) &&
                            checked_size_mul(cols, sizeof(VecInT), x_bytes) &&
                            checked_size_mul(rows, sizeof(VecOutT), y_bytes);
            KEISAN_ASSERT_MSG(ok, "keisan: MatrixView::matvec noalias byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(y, y_bytes, A, mat_bytes);
            KEISAN_ASSERT_NO_ALIAS(y, y_bytes, x, x_bytes);
#endif
            matvec_noalias<static_rows, static_cols>(A, x, y, rows, cols, matrix.row_stride());
        }

        template<typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt>
        KEISAN_HOST_DEVICE inline void matvec_transposed_view_noalias_impl(
            MatrixView<MatT, MatRows, MatCols> matrix,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec
        ) {
            static_assert(MatRows == std::dynamic_extent || InExt == std::dynamic_extent || MatRows == InExt,
                          "keisan: matvec_transposed static input_vec extent mismatch with MatrixView rows");
            static_assert(MatCols == std::dynamic_extent || OutExt == std::dynamic_extent || MatCols == OutExt,
                          "keisan: matvec_transposed static output_vec extent mismatch with MatrixView cols");
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.rows(), "keisan: matvec_transposed input_vec size mismatch with matrix.rows()");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), matrix.cols(), "keisan: matvec_transposed output_vec size mismatch with matrix.cols()");
            if (matrix.empty()) return;

            constexpr std::size_t eff_rows = (MatRows != std::dynamic_extent) ? MatRows : InExt;
            constexpr std::size_t eff_cols = (MatCols != std::dynamic_extent) ? MatCols : OutExt;
            constexpr std::size_t static_rows = (eff_rows != std::dynamic_extent) ? eff_rows : 0;
            constexpr std::size_t static_cols = (eff_cols != std::dynamic_extent) ? eff_cols : 0;

            const std::size_t rows = (eff_rows != std::dynamic_extent) ? eff_rows : matrix.rows();
            const std::size_t cols = (eff_cols != std::dynamic_extent) ? eff_cols : matrix.cols();
            const MatT* A = matrix.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t mat_bytes = 0, x_bytes = 0, y_bytes = 0;
            const bool ok = matrix_view_byte_span(matrix, mat_bytes) &&
                            checked_size_mul(rows, sizeof(VecInT), x_bytes) &&
                            checked_size_mul(cols, sizeof(VecOutT), y_bytes);
            KEISAN_ASSERT_MSG(ok, "keisan: MatrixView::matvec_transposed noalias byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(y, y_bytes, A, mat_bytes);
            KEISAN_ASSERT_NO_ALIAS(y, y_bytes, x, x_bytes);
#endif
            matvec_transposed_noalias<static_rows, static_cols>(A, x, y, rows, cols, matrix.row_stride());
        }
    } // namespace detail

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        std::span<VecOutT> scratch = {}
    ) {
        detail::matvec_view_impl(matrix, input_vec, output_vec, scratch);
    }

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    inline void matvec(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        WorkspaceArena& arena
    ) {
        detail::matvec_view_impl(matrix, input_vec, output_vec, arena);
    }

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename OutDst>
        requires (detail::is_contiguous_vector_v<OutDst> && !std::is_const_v<typename std::remove_cvref_t<OutDst>::value_type>)
    KEISAN_HOST_DEVICE inline void matvec(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        NoAliasProxy<OutDst> output_vec
    ) {
        decltype(auto) target = output_vec.target();
        detail::matvec_view_noalias_impl(matrix, input_vec, detail::as_mutable_span_view(target));
    }

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec_transposed(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        std::span<VecOutT> scratch = {}
    ) {
        detail::matvec_transposed_view_impl(matrix, input_vec, output_vec, scratch);
    }

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    inline void matvec_transposed(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        WorkspaceArena& arena
    ) {
        detail::matvec_transposed_view_impl(matrix, input_vec, output_vec, arena);
    }

    template<typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename VecInT, std::size_t InExt,
             typename OutDst>
        requires (detail::is_contiguous_vector_v<OutDst> && !std::is_const_v<typename std::remove_cvref_t<OutDst>::value_type>)
    KEISAN_HOST_DEVICE inline void matvec_transposed(
        MatrixView<MatT, MatRows, MatCols> matrix,
        std::span<VecInT, InExt> input_vec,
        NoAliasProxy<OutDst> output_vec
    ) {
        decltype(auto) target = output_vec.target();
        detail::matvec_transposed_view_noalias_impl(matrix, input_vec, detail::as_mutable_span_view(target));
    }

    // ============================================================================
    // TensorView3D overloads for contract_axis / contract_axis_batched
    // ============================================================================

    namespace detail {

        template<typename T, std::size_t Nx, std::size_t Ny, std::size_t Nz>
        KEISAN_HOST_DEVICE inline bool tensor_view_3d_byte_span(
            TensorView3D<T, Nx, Ny, Nz> view,
            std::size_t& out_bytes
        ) noexcept {
            return view_byte_span_3d_checked(
                       view.nx(), view.ny(), view.nz(),
                       view.stride_y(), view.stride_z(), sizeof(T), out_bytes) ==
                   ViewSpanStatus::ok;
        }

        template<typename OutT, std::size_t Nx, std::size_t Ny, std::size_t Nz>
        KEISAN_HOST_DEVICE inline void copy_contiguous_to_tensor_view_3d(
            const OutT* src,
            TensorView3D<OutT, Nx, Ny, Nz> dst
        ) noexcept {
            const std::size_t nx = dst.nx();
            const std::size_t ny = dst.ny();
            const std::size_t nz = dst.nz();
            if (dst.is_contiguous()) {
                const std::size_t total = nx * ny * nz;
                OutT* dst_ptr = dst.data();
                for (std::size_t i = 0; i < total; ++i) {
                    dst_ptr[i] = src[i];
                }
                return;
            }
            for (std::size_t z = 0; z < nz; ++z) {
                for (std::size_t y = 0; y < ny; ++y) {
                    auto dst_p = dst.pencil_x(y, z);
                    const OutT* src_p = src + (y + z * ny) * nx;
                    for (std::size_t x = 0; x < nx; ++x) {
                        dst_p[x] = src_p[x];
                    }
                }
            }
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        KEISAN_HOST_DEVICE inline void contract_axis_view_noalias(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            TensorView3D<InT, InNx, InNy, InNz> in_tensor,
            TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            constexpr std::size_t eff_out_dim =
                (OutDim > 0) ? OutDim :
                ((MatRows != std::dynamic_extent) ? MatRows :
                 ((axis_idx == 0 && OutNx != std::dynamic_extent) ? OutNx :
                  ((axis_idx == 1 && OutNy != std::dynamic_extent) ? OutNy :
                   ((axis_idx == 2 && OutNz != std::dynamic_extent) ? OutNz : 0))));
            constexpr std::size_t eff_in_dim =
                (InDim > 0) ? InDim :
                ((MatCols != std::dynamic_extent) ? MatCols :
                 ((axis_idx == 0 && InNx != std::dynamic_extent) ? InNx :
                  ((axis_idx == 1 && InNy != std::dynamic_extent) ? InNy :
                   ((axis_idx == 2 && InNz != std::dynamic_extent) ? InNz : 0))));
            constexpr std::size_t static_nx =
                (axis_idx == 0) ? eff_in_dim :
                ((InNx != std::dynamic_extent) ? InNx : ((OutNx != std::dynamic_extent) ? OutNx : 0));
            constexpr std::size_t static_ny =
                (axis_idx == 1) ? eff_in_dim :
                ((InNy != std::dynamic_extent) ? InNy : ((OutNy != std::dynamic_extent) ? OutNy : 0));
            constexpr std::size_t static_nz =
                (axis_idx == 2) ? eff_in_dim :
                ((InNz != std::dynamic_extent) ? InNz : ((OutNz != std::dynamic_extent) ? OutNz : 0));

            const std::size_t out_dim = (eff_out_dim > 0) ? eff_out_dim : op_matrix.rows();
            const std::size_t in_dim = (eff_in_dim > 0) ? eff_in_dim : op_matrix.cols();

            if constexpr (std::is_same_v<std::remove_const_t<InT>, OutT>) {
                if (op_matrix.is_contiguous() && in_tensor.is_contiguous() && out_tensor.is_contiguous()) {
                    contract_axis_rect_noalias<AxisDir, eff_out_dim, eff_in_dim, static_nx, static_ny, static_nz>(
                        op_matrix.data(),
                        in_tensor.data(),
                        out_tensor.data(),
                        out_dim,
                        in_tensor.nx(),
                        in_tensor.ny(),
                        in_tensor.nz()
                    );
                    return;
                }
            }

            if constexpr (axis_idx == 0) {
                for (std::size_t z = 0; z < in_tensor.nz(); ++z) {
                    for (std::size_t y = 0; y < in_tensor.ny(); ++y) {
                        const auto in_p = in_tensor.pencil_x(y, z);
                        auto out_p = out_tensor.pencil_x(y, z);
                        for (std::size_t i = 0; i < out_dim; ++i) {
                            const auto row_m = op_matrix.row(i);
                            OutT acc{0};
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t j = 0; j < in_dim; ++j) {
                                acc += static_cast<OutT>(row_m[j]) * static_cast<OutT>(in_p[j]);
                            }
                            out_p[i] = acc;
                        }
                    }
                }
            } else if constexpr (axis_idx == 1) {
                const std::size_t nx = in_tensor.nx();
                for (std::size_t z = 0; z < in_tensor.nz(); ++z) {
                    for (std::size_t j = 0; j < out_dim; ++j) {
                        const auto row_m = op_matrix.row(j);
                        auto out_p = out_tensor.pencil_x(j, z);
                        const auto in_p0 = in_tensor.pencil_x(0, z);
                        const OutT w0 = static_cast<OutT>(row_m[0]);
                        KEISAN_PRAGMA_SIMD
                        for (std::size_t x = 0; x < nx; ++x) {
                            out_p[x] = w0 * static_cast<OutT>(in_p0[x]);
                        }
                        for (std::size_t q = 1; q < in_dim; ++q) {
                            const auto in_pq = in_tensor.pencil_x(q, z);
                            const OutT wq = static_cast<OutT>(row_m[q]);
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t x = 0; x < nx; ++x) {
                                out_p[x] += wq * static_cast<OutT>(in_pq[x]);
                            }
                        }
                    }
                }
            } else {
                const std::size_t nx = in_tensor.nx();
                const std::size_t ny = in_tensor.ny();
                for (std::size_t k = 0; k < out_dim; ++k) {
                    const auto row_m = op_matrix.row(k);
                    const OutT w0 = static_cast<OutT>(row_m[0]);
                    for (std::size_t y = 0; y < ny; ++y) {
                        auto out_p = out_tensor.pencil_x(y, k);
                        const auto in_p0 = in_tensor.pencil_x(y, 0);
                        KEISAN_PRAGMA_SIMD
                        for (std::size_t x = 0; x < nx; ++x) {
                            out_p[x] = w0 * static_cast<OutT>(in_p0[x]);
                        }
                    }
                    for (std::size_t r = 1; r < in_dim; ++r) {
                        const OutT wr = static_cast<OutT>(row_m[r]);
                        for (std::size_t y = 0; y < ny; ++y) {
                            auto out_p = out_tensor.pencil_x(y, k);
                            const auto in_pr = in_tensor.pencil_x(y, r);
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t x = 0; x < nx; ++x) {
                                out_p[x] += wr * static_cast<OutT>(in_pr[x]);
                            }
                        }
                    }
                }
            }
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        KEISAN_HOST_DEVICE inline void validate_contract_axis_dims(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            TensorView3D<InT, InNx, InNy, InNz> in_tensor,
            TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor
        ) {
#if defined(KEISAN_NO_CHECKS)
            (void)op_matrix;
            (void)in_tensor;
            (void)out_tensor;
#else
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            static_assert(axis_idx <= 2, "keisan: contract_axis AxisDir must be 0 (X), 1 (Y), or 2 (Z)");

            if constexpr (OutDim > 0) {
                KEISAN_CHECK_SIZE_EQ(op_matrix.rows(), OutDim, "keisan: contract_axis op_matrix.rows() != OutDim");
            }
            if constexpr (InDim > 0) {
                KEISAN_CHECK_SIZE_EQ(op_matrix.cols(), InDim, "keisan: contract_axis op_matrix.cols() != InDim");
            }
            if constexpr (axis_idx == 0) {
                KEISAN_CHECK_SIZE_EQ(in_tensor.nx(), op_matrix.cols(), "keisan: contract_axis(X) in_tensor.nx() != op_matrix.cols()");
                KEISAN_CHECK_SIZE_EQ(out_tensor.nx(), op_matrix.rows(), "keisan: contract_axis(X) out_tensor.nx() != op_matrix.rows()");
                KEISAN_CHECK_SIZE_EQ(in_tensor.ny(), out_tensor.ny(), "keisan: contract_axis(X) ny mismatch");
                KEISAN_CHECK_SIZE_EQ(in_tensor.nz(), out_tensor.nz(), "keisan: contract_axis(X) nz mismatch");
            } else if constexpr (axis_idx == 1) {
                KEISAN_CHECK_SIZE_EQ(in_tensor.ny(), op_matrix.cols(), "keisan: contract_axis(Y) in_tensor.ny() != op_matrix.cols()");
                KEISAN_CHECK_SIZE_EQ(out_tensor.ny(), op_matrix.rows(), "keisan: contract_axis(Y) out_tensor.ny() != op_matrix.rows()");
                KEISAN_CHECK_SIZE_EQ(in_tensor.nx(), out_tensor.nx(), "keisan: contract_axis(Y) nx mismatch");
                KEISAN_CHECK_SIZE_EQ(in_tensor.nz(), out_tensor.nz(), "keisan: contract_axis(Y) nz mismatch");
            } else {
                KEISAN_CHECK_SIZE_EQ(in_tensor.nz(), op_matrix.cols(), "keisan: contract_axis(Z) in_tensor.nz() != op_matrix.cols()");
                KEISAN_CHECK_SIZE_EQ(out_tensor.nz(), op_matrix.rows(), "keisan: contract_axis(Z) out_tensor.nz() != op_matrix.rows()");
                KEISAN_CHECK_SIZE_EQ(in_tensor.nx(), out_tensor.nx(), "keisan: contract_axis(Z) nx mismatch");
                KEISAN_CHECK_SIZE_EQ(in_tensor.ny(), out_tensor.ny(), "keisan: contract_axis(Z) ny mismatch");
            }
#endif
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void contract_axis_view_impl(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            TensorView3D<InT, InNx, InNy, InNz> in_tensor,
            TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor,
            ScratchOrArena&& scratch_or_arena
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            static_assert(axis_idx <= 2, "keisan: contract_axis AxisDir must be 0 (X), 1 (Y), or 2 (Z)");

            validate_contract_axis_dims<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor);

            if (in_tensor.empty() || out_tensor.empty() || op_matrix.empty()) return;

            const std::size_t out_nx = out_tensor.nx();
            const std::size_t out_ny = out_tensor.ny();
            const std::size_t out_nz = out_tensor.nz();
            std::size_t out_total = 0;
            if (!checked_tensor_elements(out_nx, out_ny, out_nz, out_total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D::contract_axis output dimensions overflow");
                return;
            }

            std::size_t op_bytes = 0, in_bytes = 0, out_bytes = 0;
            if (!matrix_view_byte_span(op_matrix, op_bytes) ||
                !tensor_view_3d_byte_span(in_tensor, in_bytes) ||
                !tensor_view_3d_byte_span(out_tensor, out_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorView3D::contract_axis byte span overflow");
                return;
            }

            const bool aliased =
                memory_ranges_overlap(in_tensor.data(), in_bytes, out_tensor.data(), out_bytes) ||
                memory_ranges_overlap(op_matrix.data(), op_bytes, out_tensor.data(), out_bytes);
            if (aliased) {
                with_overlap_scratch<OutT, 1024>(
                    out_total,
                    scratch_or_arena,
                    "keisan: TensorView3D::contract_axis aliasing scratch/buffer error",
                    [&](OutT* buf) {
                        TensorView3D<OutT, OutNx, OutNy, OutNz> tmp_out(buf, out_nx, out_ny, out_nz);
                        contract_axis_view_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, tmp_out);
                    },
                    [&](const OutT* buf) {
                        copy_contiguous_to_tensor_view_3d(buf, out_tensor);
                    }
                );
                return;
            }

            contract_axis_view_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor);
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void contract_axis_batched_view_impl(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            std::span<const TensorView3D<InT, InNx, InNy, InNz>> in_tensors,
            std::span<TensorView3D<OutT, OutNx, OutNy, OutNz>> out_tensors,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(in_tensors.size(), out_tensors.size(), "keisan: contract_axis_batched view count mismatch");
            const std::size_t batch_size = in_tensors.size();
            for (std::size_t b = 0; b < batch_size; ++b) {
                validate_contract_axis_dims<AxisDir, OutDim, InDim>(op_matrix, in_tensors[b], out_tensors[b]);
            }
            if (batch_size == 0 || op_matrix.empty()) return;

            std::size_t op_bytes = 0;
            if (!matrix_view_byte_span(op_matrix, op_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched op_matrix byte span overflow");
                return;
            }

            std::size_t total_out = 0;
            bool cross_aliased = false;
            for (std::size_t b = 0; b < batch_size; ++b) {
                const auto& out_v = out_tensors[b];
                if (out_v.empty()) continue;
                std::size_t out_bytes = 0;
                if (!tensor_view_3d_byte_span(out_v, out_bytes)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched output byte span overflow");
                    return;
                }
                if (memory_ranges_overlap(op_matrix.data(), op_bytes, out_v.data(), out_bytes)) {
                    cross_aliased = true;
                }
                std::size_t elem = 0;
                if (!checked_tensor_elements(out_v.nx(), out_v.ny(), out_v.nz(), elem)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched output dimensions overflow");
                    return;
                }
                if (total_out > std::numeric_limits<std::size_t>::max() - elem) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched total_out overflow");
                    return;
                }
                total_out += elem;
            }

            if (!cross_aliased) {
                // O(batch_size) bounding check before any O(batch_size^2) cross-batch check
                bool has_in = false;
                bool has_out = false;
                std::uintptr_t min_in = 0;
                std::uintptr_t max_in = 0;
                std::uintptr_t min_out = 0;
                std::uintptr_t max_out = 0;
                for (std::size_t b = 0; b < batch_size; ++b) {
                    if (!in_tensors[b].empty()) {
                        std::size_t in_bytes = 0;
                        if (!tensor_view_3d_byte_span(in_tensors[b], in_bytes)) [[unlikely]] {
                            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched input byte span overflow");
                            return;
                        }
                        const auto p0 = reinterpret_cast<std::uintptr_t>(in_tensors[b].data());
                        const auto p1 = p0 + static_cast<std::uintptr_t>(in_bytes);
                        if (!has_in) {
                            min_in = p0;
                            max_in = p1;
                            has_in = true;
                        } else {
                            if (p0 < min_in) min_in = p0;
                            if (max_in < p1) max_in = p1;
                        }
                    }
                    if (!out_tensors[b].empty()) {
                        std::size_t out_bytes = 0;
                        (void)tensor_view_3d_byte_span(out_tensors[b], out_bytes);
                        const auto p0 = reinterpret_cast<std::uintptr_t>(out_tensors[b].data());
                        const auto p1 = p0 + static_cast<std::uintptr_t>(out_bytes);
                        if (!has_out) {
                            min_out = p0;
                            max_out = p1;
                            has_out = true;
                        } else {
                            if (p0 < min_out) min_out = p0;
                            if (max_out < p1) max_out = p1;
                        }
                    }
                }
                if (has_in && has_out && detail::addr_ranges_overlap(min_in, max_in, min_out, max_out)) {
                    for (std::size_t b = 0; b < batch_size && !cross_aliased; ++b) {
                        if (out_tensors[b].empty()) continue;
                        std::size_t out_bytes = 0;
                        (void)tensor_view_3d_byte_span(out_tensors[b], out_bytes);
                        for (std::size_t b2 = 0; b2 < batch_size; ++b2) {
                            if (b == b2 || in_tensors[b2].empty()) continue;
                            std::size_t in_bytes = 0;
                            (void)tensor_view_3d_byte_span(in_tensors[b2], in_bytes);
                            if (memory_ranges_overlap(in_tensors[b2].data(), in_bytes, out_tensors[b].data(), out_bytes)) {
                                cross_aliased = true;
                                break;
                            }
                        }
                    }
                }
            }

            if (cross_aliased) {
                with_overlap_scratch<OutT, 1024>(
                    total_out,
                    scratch_or_arena,
                    "keisan: contract_axis_batched aliasing scratch/buffer error",
                    [&](OutT* buf) {
                        std::size_t offset = 0;
                        for (std::size_t b = 0; b < batch_size; ++b) {
                            const auto& in_v = in_tensors[b];
                            const auto& out_v = out_tensors[b];
                            if (in_v.empty() || out_v.empty()) continue;
                            TensorView3D<OutT, OutNx, OutNy, OutNz> tmp_out(buf + offset, out_v.nx(), out_v.ny(), out_v.nz());
                            contract_axis_view_noalias<AxisDir, OutDim, InDim>(op_matrix, in_v, tmp_out);
                            offset += out_v.nx() * out_v.ny() * out_v.nz();
                        }
                    },
                    [&](const OutT* buf) {
                        std::size_t offset = 0;
                        for (std::size_t b = 0; b < batch_size; ++b) {
                            const auto& in_v = in_tensors[b];
                            const auto& out_v = out_tensors[b];
                            if (in_v.empty() || out_v.empty()) continue;
                            copy_contiguous_to_tensor_view_3d(buf + offset, out_v);
                            offset += out_v.nx() * out_v.ny() * out_v.nz();
                        }
                    }
                );
                return;
            }

            for (std::size_t b = 0; b < batch_size; ++b) {
                contract_axis_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensors[b], out_tensors[b], scratch_or_arena);
            }
        }
        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        KEISAN_HOST_DEVICE inline void contract_axis_view_noalias_checked(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            TensorView3D<InT, InNx, InNy, InNz> in_tensor,
            TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor
        ) {
            constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
            static_assert(axis_idx <= 2, "keisan: contract_axis AxisDir must be 0 (X), 1 (Y), or 2 (Z)");
            validate_contract_axis_dims<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor);
            if (in_tensor.empty() || out_tensor.empty() || op_matrix.empty()) return;

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t op_bytes = 0, in_bytes = 0, out_bytes = 0;
            const bool ok = matrix_view_byte_span(op_matrix, op_bytes) &&
                            tensor_view_3d_byte_span(in_tensor, in_bytes) &&
                            tensor_view_3d_byte_span(out_tensor, out_bytes);
            KEISAN_ASSERT_MSG(ok, "keisan: TensorView3D::contract_axis noalias byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(out_tensor.data(), out_bytes, in_tensor.data(), in_bytes);
            KEISAN_ASSERT_NO_ALIAS(out_tensor.data(), out_bytes, op_matrix.data(), op_bytes);
#endif
            contract_axis_view_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor);
        }

        template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
                 typename MatT, std::size_t MatRows, std::size_t MatCols,
                 typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
                 typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        KEISAN_HOST_DEVICE inline void contract_axis_batched_view_noalias_impl(
            MatrixView<MatT, MatRows, MatCols> op_matrix,
            std::span<const TensorView3D<InT, InNx, InNy, InNz>> in_tensors,
            std::span<TensorView3D<OutT, OutNx, OutNy, OutNz>> out_tensors
        ) {
            KEISAN_CHECK_SIZE_EQ(in_tensors.size(), out_tensors.size(), "keisan: contract_axis_batched view count mismatch");
            const std::size_t batch_size = in_tensors.size();
            for (std::size_t b = 0; b < batch_size; ++b) {
                validate_contract_axis_dims<AxisDir, OutDim, InDim>(op_matrix, in_tensors[b], out_tensors[b]);
            }
            if (batch_size == 0 || op_matrix.empty()) return;

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t op_bytes = 0;
            const bool op_ok = matrix_view_byte_span(op_matrix, op_bytes);
            KEISAN_ASSERT_MSG(op_ok, "keisan: contract_axis_batched noalias op_matrix byte span overflow");
            for (std::size_t b = 0; b < batch_size; ++b) {
                if (out_tensors[b].empty()) continue;
                std::size_t out_bytes = 0;
                const bool out_ok = tensor_view_3d_byte_span(out_tensors[b], out_bytes);
                KEISAN_ASSERT_MSG(out_ok, "keisan: contract_axis_batched noalias output byte span overflow");
                KEISAN_ASSERT_NO_ALIAS(out_tensors[b].data(), out_bytes, op_matrix.data(), op_bytes);
                for (std::size_t b2 = 0; b2 < batch_size; ++b2) {
                    if (in_tensors[b2].empty()) continue;
                    std::size_t in_bytes = 0;
                    const bool in_ok = tensor_view_3d_byte_span(in_tensors[b2], in_bytes);
                    KEISAN_ASSERT_MSG(in_ok, "keisan: contract_axis_batched noalias input byte span overflow");
                    KEISAN_ASSERT_NO_ALIAS(out_tensors[b].data(), out_bytes, in_tensors[b2].data(), in_bytes);
                }
            }
#endif
            for (std::size_t b = 0; b < batch_size; ++b) {
                if (in_tensors[b].empty() || out_tensors[b].empty()) continue;
                contract_axis_view_noalias<AxisDir, OutDim, InDim>(op_matrix, in_tensors[b], out_tensors[b]);
            }
        }
    } // namespace detail

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        TensorView3D<InT, InNx, InNy, InNz> in_tensor,
        TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor,
        std::span<OutT> scratch = {}
    ) {
        detail::contract_axis_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor, scratch);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    inline void contract_axis(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        TensorView3D<InT, InNx, InNy, InNz> in_tensor,
        TensorView3D<OutT, OutNx, OutNy, OutNz> out_tensor,
        WorkspaceArena& arena
    ) {
        detail::contract_axis_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensor, out_tensor, arena);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        TensorView3D<InT, InNx, InNy, InNz> in_tensor,
        NoAliasProxy<TensorView3D<OutT, OutNx, OutNy, OutNz>> out_tensor
    ) {
        detail::contract_axis_view_noalias_checked<AxisDir, OutDim, InDim>(
            op_matrix, in_tensor, out_tensor.target());
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        std::span<const TensorView3D<InT, InNx, InNy, InNz>> in_tensors,
        std::span<TensorView3D<OutT, OutNx, OutNy, OutNz>> out_tensors,
        std::span<OutT> scratch = {}
    ) {
        detail::contract_axis_batched_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensors, out_tensors, scratch);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz>
        requires (!std::is_const_v<OutT>)
    inline void contract_axis_batched(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        std::span<const TensorView3D<InT, InNx, InNy, InNz>> in_tensors,
        std::span<TensorView3D<OutT, OutNx, OutNy, OutNz>> out_tensors,
        WorkspaceArena& arena
    ) {
        detail::contract_axis_batched_view_impl<AxisDir, OutDim, InDim>(op_matrix, in_tensors, out_tensors, arena);
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InNx, std::size_t InNy, std::size_t InNz,
             typename OutT, std::size_t OutNx, std::size_t OutNy, std::size_t OutNz,
             std::size_t OutExt>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        std::span<const TensorView3D<InT, InNx, InNy, InNz>> in_tensors,
        NoAliasProxy<std::span<TensorView3D<OutT, OutNx, OutNy, OutNz>, OutExt>> out_tensors
    ) {
        detail::contract_axis_batched_view_noalias_impl<AxisDir, OutDim, InDim>(
            op_matrix, in_tensors, out_tensors.target());
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InExt,
             typename OutT, std::size_t OutExt>
        requires (!std::is_const_v<OutT> && std::is_same_v<std::remove_const_t<InT>, OutT>)
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        std::span<InT, InExt> in_buffer,
        std::span<OutT, OutExt> out_buffer,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        std::size_t batch_size
    ) {
        if (batch_size == 0 || op_matrix.empty() || nx == 0 || ny == 0 || nz == 0) return;
#if !defined(KEISAN_NO_CHECKS)
        if (!op_matrix.is_contiguous()) {
            KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: contract_axis_batched flat-buffer overload requires contiguous op_matrix");
        }
#endif
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        constexpr std::size_t eff_out_dim = (OutDim > 0) ? OutDim : ((MatRows != std::dynamic_extent) ? MatRows : 0);
        constexpr std::size_t eff_in_dim = (InDim > 0) ? InDim : ((MatCols != std::dynamic_extent) ? MatCols : 0);
        [[maybe_unused]] const std::size_t in_axis_dim = (axis_idx == 0) ? nx : (axis_idx == 1 ? ny : nz);
        KEISAN_CHECK_SIZE_EQ(in_axis_dim, op_matrix.cols(), "keisan: contract_axis_batched flat-buffer input axis mismatch with op_matrix.cols()");
        const std::size_t out_dim = op_matrix.rows();
        const std::size_t out_nx = (axis_idx == 0) ? out_dim : nx;
        const std::size_t out_ny = (axis_idx == 1) ? out_dim : ny;
        const std::size_t out_nz = (axis_idx == 2) ? out_dim : nz;
        std::size_t in_elem = 0;
        std::size_t out_elem = 0;
        if (!detail::checked_tensor_elements(nx, ny, nz, in_elem) ||
            !detail::checked_tensor_elements(out_nx, out_ny, out_nz, out_elem)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched flat-buffer dimensions overflow");
            return;
        }
        if (batch_size > std::numeric_limits<std::size_t>::max() / in_elem ||
            batch_size > std::numeric_limits<std::size_t>::max() / out_elem) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched flat-buffer batch size overflow");
            return;
        }
        const std::size_t total_in = batch_size * in_elem;
        const std::size_t total_out = batch_size * out_elem;
        if (in_buffer.size() < total_in || out_buffer.size() < total_out) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_batched flat-buffer span size too small");
            return;
        }
        contract_axis_batched<AxisDir, eff_out_dim, eff_in_dim>(
            op_matrix.data(),
            in_buffer.data(),
            out_buffer.data(),
            out_dim,
            nx,
            ny,
            nz,
            batch_size
        );
    }

    template<auto AxisDir, std::size_t OutDim = 0, std::size_t InDim = 0,
             typename MatT, std::size_t MatRows, std::size_t MatCols,
             typename InT, std::size_t InExt,
             typename OutDst>
        requires (detail::is_contiguous_vector_v<OutDst> &&
                  !std::is_const_v<typename std::remove_cvref_t<OutDst>::value_type> &&
                  std::is_same_v<std::remove_const_t<InT>, typename std::remove_cvref_t<OutDst>::value_type>)
    KEISAN_HOST_DEVICE inline void contract_axis_batched(
        MatrixView<MatT, MatRows, MatCols> op_matrix,
        std::span<InT, InExt> in_buffer,
        NoAliasProxy<OutDst> out_proxy,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        std::size_t batch_size
    ) {
        using OutT = typename std::remove_cvref_t<OutDst>::value_type;
        decltype(auto) target = out_proxy.target();
        auto out_buffer = detail::as_mutable_span_view(target);
        if (batch_size == 0 || op_matrix.empty() || nx == 0 || ny == 0 || nz == 0) return;
#if !defined(KEISAN_NO_CHECKS)
        if (!op_matrix.is_contiguous()) {
            KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: contract_axis_batched flat-buffer overload requires contiguous op_matrix");
        }
#endif
        constexpr std::size_t axis_idx = static_cast<std::size_t>(AxisDir);
        constexpr std::size_t eff_out_dim = (OutDim > 0) ? OutDim : ((MatRows != std::dynamic_extent) ? MatRows : 0);
        constexpr std::size_t eff_in_dim = (InDim > 0) ? InDim : ((MatCols != std::dynamic_extent) ? MatCols : 0);
        [[maybe_unused]] const std::size_t in_axis_dim = (axis_idx == 0) ? nx : (axis_idx == 1 ? ny : nz);
        KEISAN_CHECK_SIZE_EQ(in_axis_dim, op_matrix.cols(), "keisan: contract_axis_batched flat-buffer input axis mismatch with op_matrix.cols()");
        const std::size_t out_dim = op_matrix.rows();
        const std::size_t out_nx = (axis_idx == 0) ? out_dim : nx;
        const std::size_t out_ny = (axis_idx == 1) ? out_dim : ny;
        const std::size_t out_nz = (axis_idx == 2) ? out_dim : nz;
        std::size_t in_elem = 0;
        std::size_t out_elem = 0;
        if (!detail::checked_tensor_elements(nx, ny, nz, in_elem) ||
            !detail::checked_tensor_elements(out_nx, out_ny, out_nz, out_elem)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched flat-buffer dimensions overflow");
            return;
        }
        if (batch_size > std::numeric_limits<std::size_t>::max() / in_elem ||
            batch_size > std::numeric_limits<std::size_t>::max() / out_elem) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_axis_batched flat-buffer batch size overflow");
            return;
        }
        const std::size_t total_in = batch_size * in_elem;
        const std::size_t total_out = batch_size * out_elem;
        if (in_buffer.size() < total_in || out_buffer.size() < total_out) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_axis_batched flat-buffer span size too small");
            return;
        }
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t op_bytes = 0, in_bytes = 0, out_bytes = 0;
        const bool ok = detail::matrix_view_byte_span(op_matrix, op_bytes) &&
                        detail::checked_size_mul(total_in, sizeof(InT), in_bytes) &&
                        detail::checked_size_mul(total_out, sizeof(OutT), out_bytes);
        KEISAN_ASSERT_MSG(ok, "keisan: contract_axis_batched noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(out_buffer.data(), out_bytes, op_matrix.data(), op_bytes);
        KEISAN_ASSERT_NO_ALIAS(out_buffer.data(), out_bytes, in_buffer.data(), in_bytes);
#endif
        const MatT* op_ptr = op_matrix.data();
        const InT* in_ptr = in_buffer.data();
        OutT* out_ptr = out_buffer.data();
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        #pragma omp parallel for schedule(static) if(batch_size >= 64 && total_out >= 4096)
        for (std::ptrdiff_t b_s = 0; b_s < static_cast<std::ptrdiff_t>(batch_size); ++b_s) {
            const std::size_t b = static_cast<std::size_t>(b_s);
            detail::contract_axis_rect_noalias<AxisDir, eff_out_dim, eff_in_dim>(
                op_ptr, in_ptr + b * in_elem, out_ptr + b * out_elem, out_dim, nx, ny, nz);
        }
#else
        for (std::size_t b = 0; b < batch_size; ++b) {
            detail::contract_axis_rect_noalias<AxisDir, eff_out_dim, eff_in_dim>(
                op_ptr, in_ptr + b * in_elem, out_ptr + b * out_elem, out_dim, nx, ny, nz);
        }
#endif
    }

    // ============================================================================
    // MatrixView overloads for Level-3 BLAS GEMM
    // ============================================================================

    namespace detail {
        template<typename T,
                 std::size_t RA, std::size_t CA,
                 std::size_t RB, std::size_t CB,
                 std::size_t RC, std::size_t CC>
        inline bool validate_gemm_view_dims(
            Transpose op_a,
            Transpose op_b,
            MatrixView<const T, RA, CA> A,
            MatrixView<const T, RB, CB> B,
            MatrixView<T, RC, CC> C,
            std::size_t& out_m,
            std::size_t& out_n,
            std::size_t& out_k
        ) {
            const std::size_t m = (op_a == Transpose::NoTrans) ? A.rows() : A.cols();
            const std::size_t k_a = (op_a == Transpose::NoTrans) ? A.cols() : A.rows();
            const std::size_t n = (op_b == Transpose::NoTrans) ? B.cols() : B.rows();
#if !defined(KEISAN_NO_CHECKS)
            const std::size_t k_b = (op_b == Transpose::NoTrans) ? B.rows() : B.cols();
            if (k_a != k_b) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm inner dimension mismatch");
                return false;
            }
            if (C.rows() != m || C.cols() != n) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm output MatrixView shape mismatch");
                return false;
            }
#else
            (void)C;
#endif
            out_m = m;
            out_n = n;
            out_k = k_a;
            return true;
        }
    } // namespace detail

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        MatrixView<T, RC, CC> C,
        std::span<T> scratch,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        std::size_t m = 0, n = 0, k_a = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k_a)) return;
        gemm(op_a, op_b, m, n, k_a, alpha,
             A.data(), A.row_stride(),
             B.data(), B.row_stride(),
             beta, C.data(), C.row_stride(),
             scratch, params);
    }

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        MatrixView<T, RC, CC> C,
        WorkspaceArena& arena,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        std::size_t m = 0, n = 0, k_a = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k_a)) return;
        gemm(op_a, op_b, m, n, k_a, alpha,
             A.data(), A.row_stride(),
             B.data(), B.row_stride(),
             beta, C.data(), C.row_stride(),
             arena, params);
    }

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        MatrixView<T, RC, CC> C,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        std::size_t m = 0, n = 0, k_a = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k_a)) return;
        gemm(op_a, op_b, m, n, k_a, alpha,
             A.data(), A.row_stride(),
             B.data(), B.row_stride(),
             beta, C.data(), C.row_stride(),
             params);
    }

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        NoAliasProxy<MatrixView<T, RC, CC>> C_proxy,
        std::span<T> scratch,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        auto C = C_proxy.target();
        std::size_t m = 0, n = 0, k = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k)) return;
        detail::gemm_validate(op_a, op_b, m, n, k,
                              A.data(), A.row_stride(), B.data(), B.row_stride(), C.data(), C.row_stride());
        if (m == 0 || n == 0) return;
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C.data(), C.row_stride());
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
        detail::gemm_noalias_with_panels(
            op_a, op_b, m, n, k, alpha,
            A.data(), A.row_stride(),
            B.data(), B.row_stride(),
            beta, C.data(), C.row_stride(),
            scratch.data(), scratch.data() + pack_a_sz, eff
        );
    }

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        NoAliasProxy<MatrixView<T, RC, CC>> C_proxy,
        WorkspaceArena& arena,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        auto C = C_proxy.target();
        std::size_t m = 0, n = 0, k = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k)) return;
        detail::gemm_validate(op_a, op_b, m, n, k,
                              A.data(), A.row_stride(), B.data(), B.row_stride(), C.data(), C.row_stride());
        if (m == 0 || n == 0) return;
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C.data(), C.row_stride());
            return;
        }
        const std::size_t need = gemm_scratch_size<T>(m, n, k, params);
        auto scope = arena.scope();
        std::span<T> scratch = arena.allocate<T>(need);
        if (scratch.size() < need) return;
        gemm(op_a, op_b, alpha, A, B, beta, C_proxy, scratch, params);
    }

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        NoAliasProxy<MatrixView<T, RC, CC>> C_proxy,
        const GemmBlockParams& params = default_gemm_block_params<T>()
    ) {
        auto C = C_proxy.target();
        std::size_t m = 0, n = 0, k = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k)) return;
        detail::gemm_validate(op_a, op_b, m, n, k,
                              A.data(), A.row_stride(), B.data(), B.row_stride(), C.data(), C.row_stride());
        if (m == 0 || n == 0) return;
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C.data(), C.row_stride());
            return;
        }
        constexpr std::size_t STACK_PANEL_CAP = 8192;
        const std::size_t need = gemm_scratch_size<T>(m, n, k, params);
        if (need <= STACK_PANEL_CAP) {
            alignas(64) T stack_buf[STACK_PANEL_CAP];
            gemm(op_a, op_b, alpha, A, B, beta, C_proxy, std::span<T>(stack_buf, need), params);
            return;
        }
#if defined(KEISAN_STRICT_ZERO_MALLOC)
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
            gemm(op_a, op_b, alpha, A, B, beta, C_proxy, std::span<T>(stack_buf, small_need), small);
            return;
        }
        KEISAN_THROW_BAD_ALLOC("keisan: gemm panel buffer exceeds stack limit under KEISAN_STRICT_ZERO_MALLOC");
#else
        std::unique_ptr<T[]> heap_buf(new (std::nothrow) T[need]);
        if (!heap_buf) {
            KEISAN_THROW_BAD_ALLOC("keisan: gemm panel buffer allocation failed");
            return;
        }
        gemm(op_a, op_b, alpha, A, B, beta, C_proxy, std::span<T>(heap_buf.get(), need), params);
#endif
    }

    // Parallel MatrixView GEMM overloads with caller-sized per-thread scratch / WorkspaceArena.
    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        MatrixView<T, RC, CC> C,
        std::span<T> scratch,
        const GemmBlockParams& params,
        std::size_t max_threads
    ) {
        std::size_t m = 0, n = 0, k_a = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k_a)) return;
        gemm(op_a, op_b, m, n, k_a, alpha,
             A.data(), A.row_stride(),
             B.data(), B.row_stride(),
             beta, C.data(), C.row_stride(),
             scratch, params, max_threads);
    }

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        MatrixView<T, RC, CC> C,
        WorkspaceArena& arena,
        const GemmBlockParams& params,
        std::size_t max_threads
    ) {
        std::size_t m = 0, n = 0, k_a = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k_a)) return;
        gemm(op_a, op_b, m, n, k_a, alpha,
             A.data(), A.row_stride(),
             B.data(), B.row_stride(),
             beta, C.data(), C.row_stride(),
             arena, params, max_threads);
    }

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        NoAliasProxy<MatrixView<T, RC, CC>> C_proxy,
        std::span<T> scratch,
        const GemmBlockParams& params,
        std::size_t max_threads
    ) {
        auto C = C_proxy.target();
        std::size_t m = 0, n = 0, k = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k)) return;
        detail::gemm_validate(op_a, op_b, m, n, k,
                              A.data(), A.row_stride(), B.data(), B.row_stride(), C.data(), C.row_stride());
        if (m == 0 || n == 0) return;
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C.data(), C.row_stride());
            return;
        }
        const std::size_t req_threads = detail::gemm_resolve_max_threads(max_threads);
        detail::GemmThreadScratchLayout tlayout{};
        if (detail::compute_gemm_thread_scratch_layout_checked(
                m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc,
                req_threads, tlayout
            ) != detail::GemmCheckStatus::ok) [[unlikely]] {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::overflow_error, "keisan: gemm parallel scratch size overflow");
#endif
            return;
        }
#if !defined(KEISAN_NO_CHECKS)
        if (detail::check_gemm_scratch_capacity(scratch.size(), tlayout.total_elems) !=
            detail::GemmCheckStatus::ok) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: gemm parallel scratch span too small");
            return;
        }
#endif
        detail::gemm_noalias_with_panels_parallel(
            op_a, op_b, m, n, k, alpha,
            A.data(), A.row_stride(),
            B.data(), B.row_stride(),
            beta, C.data(), C.row_stride(),
            scratch, tlayout, req_threads
        );
    }

    template<typename T,
             std::size_t RA, std::size_t CA,
             std::size_t RB, std::size_t CB,
             std::size_t RC, std::size_t CC>
    inline void gemm(
        Transpose op_a,
        Transpose op_b,
        T alpha,
        MatrixView<const T, RA, CA> A,
        MatrixView<const T, RB, CB> B,
        T beta,
        NoAliasProxy<MatrixView<T, RC, CC>> C_proxy,
        WorkspaceArena& arena,
        const GemmBlockParams& params,
        std::size_t max_threads
    ) {
        auto C = C_proxy.target();
        std::size_t m = 0, n = 0, k = 0;
        if (!detail::validate_gemm_view_dims(op_a, op_b, A, B, C, m, n, k)) return;
        detail::gemm_validate(op_a, op_b, m, n, k,
                              A.data(), A.row_stride(), B.data(), B.row_stride(), C.data(), C.row_stride());
        if (m == 0 || n == 0) return;
        if (k == 0 || alpha == T{0}) {
            detail::gemm_scale_tile_zero_alpha(m, n, beta, C.data(), C.row_stride());
            return;
        }
        if (detail::gemm_should_use_small_fast_path(m, n, k)) {
            detail::gemm_noalias_exec(
                op_a, op_b, m, n, k, alpha,
                A.data(), A.row_stride(), B.data(), B.row_stride(),
                beta, C.data(), C.row_stride(),
                static_cast<T*>(nullptr), static_cast<T*>(nullptr), params, true
            );
            return;
        }
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
        const std::size_t req_threads = detail::gemm_resolve_max_threads(max_threads);
        if (req_threads <= 1) {
            gemm(op_a, op_b, alpha, A, B, beta, C_proxy, arena, params);
            return;
        }
        detail::GemmParallelTileGrid grid{};
        const bool grid_ok = detail::compute_gemm_parallel_tile_grid_checked(
            m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc, req_threads, grid
        ) == detail::GemmCheckStatus::ok;
        constexpr std::size_t kMaxOmpThreads =
            static_cast<std::size_t>(std::numeric_limits<int>::max());
        const std::size_t run_threads =
            std::min(std::min(req_threads, grid.num_tiles), kMaxOmpThreads);
        if (!grid_ok || !detail::gemm_should_use_parallel(m, n, k, run_threads, grid.num_tiles)) {
            gemm(op_a, op_b, alpha, A, B, beta, C_proxy, arena, params);
            return;
        }
        const std::size_t need = gemm_scratch_size<T>(m, n, k, params, run_threads);
        auto scope = arena.scope();
        std::span<T> scratch = arena.allocate<T>(need);
        if (scratch.size() < need) return;
        gemm(op_a, op_b, alpha, A, B, beta, C_proxy, scratch, params, run_threads);
#else
        (void)max_threads;
        gemm(op_a, op_b, alpha, A, B, beta, C_proxy, arena, params);
#endif
    }

} // namespace keisan
