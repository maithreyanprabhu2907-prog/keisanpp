#pragma once

// keisan/views/self_adjoint_view.hpp - Dense-backed non-owning SelfAdjointView
//
// Wraps a square MatrixView<T, R, C> referencing either the Lower or Upper triangle.
// - For real value types, the default Hermitian=false gives symmetric access (A(i,j) == A(j,i)).
// - For std::complex<R>, the default Hermitian=true gives Hermitian access:
//     * mirrored off-diagonal entries are conjugated: S(j,i) = conj(S(i,j))
//     * diagonal entries are projected to real (imaginary part ignored/zeroed)
//       across operator(), matvec, products, and to_dense. This matches Eigen's
//       product/matvec semantics while ensuring to_dense() is strictly Hermitian
//       (Eigen::SelfAdjointView::toDenseMatrix() preserves raw diagonal imag parts).
//   Setting Hermitian=false explicitly on complex types gives complex-symmetric access
//   (no conjugation, full complex diagonal preserved).
// - Zero heap allocation, zero extra storage, TriviallyCopyable, strictly reads only the
//   referenced triangle.

#include "view_ops.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace keisan {

    enum class UpLo : std::uint8_t {
        Lower = 0,
        Upper = 1
    };

    struct SelfAdjointIndex {
        std::size_t row = 0;
        std::size_t col = 0;
        bool mirrored = false;
    };

    namespace detail {

        template<typename T>
        struct is_matrix_view : std::false_type {};

        template<typename T, std::size_t Rows, std::size_t Cols>
        struct is_matrix_view<MatrixView<T, Rows, Cols>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_matrix_view_v = is_matrix_view<std::remove_cvref_t<T>>::value;

        enum class SelfAdjointCheckStatus : std::uint8_t {
            ok = 0,
            not_square,
            out_of_bounds
        };

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr SelfAdjointCheckStatus check_self_adjoint_square(
            std::size_t rows,
            std::size_t cols
        ) noexcept {
            return (rows == cols) ? SelfAdjointCheckStatus::ok : SelfAdjointCheckStatus::not_square;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr SelfAdjointCheckStatus map_self_adjoint_index(
            UpLo mode,
            std::size_t dim,
            std::size_t r,
            std::size_t c,
            SelfAdjointIndex& out
        ) noexcept {
            if (r >= dim || c >= dim) {
                return SelfAdjointCheckStatus::out_of_bounds;
            }
            if (mode == UpLo::Lower) {
                if (r >= c) {
                    out = SelfAdjointIndex{r, c, false};
                } else {
                    out = SelfAdjointIndex{c, r, true};
                }
            } else {
                if (r <= c) {
                    out = SelfAdjointIndex{r, c, false};
                } else {
                    out = SelfAdjointIndex{c, r, true};
                }
            }
            return SelfAdjointCheckStatus::ok;
        }

        template<bool Hermitian, typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr T self_adjoint_project_diag(const T& v) noexcept {
            if constexpr (Hermitian && is_complex_v<T>) {
                return T(v.real(), real_of_t<T>{0});
            } else {
                return v;
            }
        }

        template<bool Hermitian, typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr T self_adjoint_project_offdiag(
            const T& v,
            bool mirrored
        ) noexcept {
            if constexpr (Hermitian && is_complex_v<T>) {
                return mirrored ? conj_helper(v) : v;
            } else {
                (void)mirrored;
                return v;
            }
        }

    } // namespace detail

    template<typename MatView,
             UpLo Mode = UpLo::Lower,
             bool Hermitian = detail::is_complex_v<typename MatView::value_type>>
    class SelfAdjointView {
        static_assert(detail::is_matrix_view_v<MatView>,
                      "keisan: SelfAdjointView requires a keisan::MatrixView");
        static_assert(MatView::static_rows == std::dynamic_extent ||
                          MatView::static_cols == std::dynamic_extent ||
                          MatView::static_rows == MatView::static_cols,
                      "keisan: SelfAdjointView static MatrixView must be square");

    public:
        using matrix_view_type = MatView;
        using element_type = typename MatView::element_type;
        using value_type = typename MatView::value_type;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;

        static constexpr UpLo uplo = Mode;
        static constexpr bool is_hermitian = Hermitian;
        static constexpr std::size_t static_dim =
            (MatView::static_rows != std::dynamic_extent) ? MatView::static_rows : MatView::static_cols;

        constexpr SelfAdjointView() noexcept = default;

        constexpr explicit SelfAdjointView(MatView mat) : mat_(mat) {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_self_adjoint_square(mat_.rows(), mat_.cols()) != detail::SelfAdjointCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SelfAdjointView requires a square MatrixView");
            }
#endif
        }

        // Implicit conversion matching underlying MatrixView (const qualification and static->dynamic)
        template<typename OtherMatView>
            requires (detail::is_matrix_view_v<OtherMatView> &&
                      !std::is_same_v<MatView, OtherMatView> &&
                      std::is_convertible_v<const OtherMatView&, MatView>)
        constexpr SelfAdjointView(const SelfAdjointView<OtherMatView, Mode, Hermitian>& other) noexcept
            : mat_(other.matrix()) {}

        [[nodiscard]] constexpr MatView matrix() const noexcept { return mat_; }
        [[nodiscard]] constexpr element_type* data() const noexcept { return mat_.data(); }
        [[nodiscard]] constexpr std::size_t rows() const noexcept { return mat_.rows(); }
        [[nodiscard]] constexpr std::size_t cols() const noexcept { return mat_.cols(); }
        [[nodiscard]] constexpr std::size_t dim() const noexcept { return mat_.rows(); }
        [[nodiscard]] constexpr std::size_t row_stride() const noexcept { return mat_.row_stride(); }
        [[nodiscard]] constexpr bool empty() const noexcept { return mat_.empty(); }
        [[nodiscard]] constexpr bool is_contiguous() const noexcept { return mat_.is_contiguous(); }

        [[nodiscard]] constexpr value_type operator()(std::size_t r, std::size_t c) const noexcept {
            SelfAdjointIndex idx{};
            const auto st = detail::map_self_adjoint_index(Mode, mat_.rows(), r, c, idx);
            assert(st == detail::SelfAdjointCheckStatus::ok && "keisan: SelfAdjointView index out of bounds");
            (void)st;
            const value_type raw = mat_(idx.row, idx.col);
            if (idx.row == idx.col) {
                return detail::self_adjoint_project_diag<Hermitian>(raw);
            }
            return detail::self_adjoint_project_offdiag<Hermitian>(raw, idx.mirrored);
        }

    private:
        MatView mat_{};
    };

    namespace detail {

        // Scalar and SIMD row/column accumulation leaf kernels for symmetric real matvec.
        // Computes, over j in [0, len):
        //   acc      += sum_j row_ptr[j] * x_ptr[j]
        //   y_ptr[j] += row_ptr[j] * xi
        // Reading strictly from the stored triangle slice row_ptr[0..len).
        template<typename T>
        KEISAN_HOST_DEVICE_INLINE void self_adjoint_row_col_acc_scalar(
            const T* KEISAN_RESTRICT row_ptr,
            const T* KEISAN_RESTRICT x_ptr,
            T* KEISAN_RESTRICT y_ptr,
            T xi,
            std::size_t len,
            T& acc
        ) noexcept {
            for (std::size_t j = 0; j < len; ++j) {
                const T aij = row_ptr[j];
                acc += aij * x_ptr[j];
                y_ptr[j] += aij * xi;
            }
        }

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE void self_adjoint_row_col_acc_simd(
            const T* KEISAN_RESTRICT row_ptr,
            const T* KEISAN_RESTRICT x_ptr,
            T* KEISAN_RESTRICT y_ptr,
            T xi,
            std::size_t len,
            T& acc
        ) noexcept {
            if constexpr (simd::is_supported_v<T> && !is_complex_v<T>) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                const V vxi(xi);
                V vacc(T{0});
                std::size_t j = 0;
                for (; j + W <= len; j += W) {
                    const V a = V::loadu(row_ptr + j);
                    const V x = V::loadu(x_ptr + j);
                    const V y = V::loadu(y_ptr + j);
                    vacc = vacc + (a * x);
                    (y + (a * vxi)).storeu(y_ptr + j);
                }
                if (j > 0) {
                    alignas(alignof(V)) T lanes[W];
                    vacc.storeu(lanes);
                    for (std::size_t k = 0; k < W; ++k) {
                        acc += lanes[k];
                    }
                }
                for (; j < len; ++j) {
                    const T aij = row_ptr[j];
                    acc += aij * x_ptr[j];
                    y_ptr[j] += aij * xi;
                }
            } else {
                self_adjoint_row_col_acc_scalar(row_ptr, x_ptr, y_ptr, xi, len, acc);
            }
        }

        template<UpLo Mode, bool Hermitian, typename MatT, typename VecInT, typename VecOutT>
        KEISAN_HOST_DEVICE inline void self_adjoint_matvec_noalias(
            const MatT* KEISAN_RESTRICT A,
            std::size_t n,
            std::size_t ld,
            const VecInT* KEISAN_RESTRICT x,
            VecOutT* KEISAN_RESTRICT y
        ) noexcept {
            using ValT = std::remove_cv_t<MatT>;
            constexpr bool use_simd_real =
                std::is_same_v<ValT, std::remove_cv_t<VecInT>> &&
                std::is_same_v<ValT, VecOutT> &&
                simd::is_supported_v<ValT> &&
                !is_complex_v<ValT>;

            if constexpr (Mode == UpLo::Lower) {
                for (std::size_t i = 0; i < n; ++i) {
                    const MatT* row_i = A + i * ld;
                    const VecOutT xi = static_cast<VecOutT>(x[i]);
                    VecOutT acc{0};
                    if constexpr (use_simd_real) {
                        self_adjoint_row_col_acc_simd(row_i, x, y, xi, i, acc);
                    } else {
                        for (std::size_t j = 0; j < i; ++j) {
                            const ValT raw = row_i[j];
                            const VecOutT aij = static_cast<VecOutT>(self_adjoint_project_offdiag<Hermitian>(raw, false));
                            const VecOutT aji = static_cast<VecOutT>(self_adjoint_project_offdiag<Hermitian>(raw, true));
                            acc += aij * static_cast<VecOutT>(x[j]);
                            y[j] += aji * xi;
                        }
                    }
                    const VecOutT diag = static_cast<VecOutT>(self_adjoint_project_diag<Hermitian>(row_i[i]));
                    y[i] = acc + diag * xi;
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    y[i] = VecOutT{0};
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const MatT* row_i = A + i * ld;
                    const VecOutT xi = static_cast<VecOutT>(x[i]);
                    const VecOutT diag = static_cast<VecOutT>(self_adjoint_project_diag<Hermitian>(row_i[i]));
                    VecOutT acc = diag * xi;
                    const std::size_t tail = n - (i + 1);
                    if constexpr (use_simd_real) {
                        self_adjoint_row_col_acc_simd(row_i + (i + 1), x + (i + 1), y + (i + 1), xi, tail, acc);
                    } else {
                        for (std::size_t j = i + 1; j < n; ++j) {
                            const ValT raw = row_i[j];
                            const VecOutT aij = static_cast<VecOutT>(self_adjoint_project_offdiag<Hermitian>(raw, false));
                            const VecOutT aji = static_cast<VecOutT>(self_adjoint_project_offdiag<Hermitian>(raw, true));
                            acc += aij * static_cast<VecOutT>(x[j]);
                            y[j] += aji * xi;
                        }
                    }
                    y[i] += acc;
                }
            }
        }

        template<typename MatView, UpLo Mode, bool Hermitian,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void self_adjoint_matvec_impl(
            SelfAdjointView<MatView, Mode, Hermitian> sa,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), sa.dim(), "keisan: SelfAdjointView matvec input_vec size mismatch");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), sa.dim(), "keisan: SelfAdjointView matvec output_vec size mismatch");
            if (sa.empty()) return;

            const std::size_t n = sa.dim();
            const auto* A = sa.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

            std::size_t mat_bytes = 0;
            std::size_t x_bytes = 0;
            std::size_t y_bytes = 0;
            if (!matrix_view_byte_span(sa.matrix(), mat_bytes) ||
                !checked_size_mul(n, sizeof(VecInT), x_bytes) ||
                !checked_size_mul(n, sizeof(VecOutT), y_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SelfAdjointView matvec byte span overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(x, x_bytes, y, y_bytes) ||
                               memory_ranges_overlap(A, mat_bytes, y, y_bytes);
            if (alias) {
                with_overlap_scratch<VecOutT, 128>(
                    n,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: SelfAdjointView matvec aliasing scratch/buffer error",
                    [&](VecOutT* tmp) {
                        self_adjoint_matvec_noalias<Mode, Hermitian>(A, n, sa.row_stride(), x, tmp);
                    },
                    [&](const VecOutT* tmp) {
                        for (std::size_t i = 0; i < n; ++i) {
                            y[i] = tmp[i];
                        }
                    }
                );
                return;
            }
            self_adjoint_matvec_noalias<Mode, Hermitian>(A, n, sa.row_stride(), x, y);
        }

        template<typename MatView, UpLo Mode, bool Hermitian,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt>
        KEISAN_HOST_DEVICE inline void self_adjoint_matvec_noalias_checked(
            SelfAdjointView<MatView, Mode, Hermitian> sa,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec
        ) {
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), sa.dim(), "keisan: SelfAdjointView matvec input_vec size mismatch");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), sa.dim(), "keisan: SelfAdjointView matvec output_vec size mismatch");
            if (sa.empty()) return;

            const std::size_t n = sa.dim();
            const auto* A = sa.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t mat_bytes = 0, x_bytes = 0, y_bytes = 0;
            const bool ok = matrix_view_byte_span(sa.matrix(), mat_bytes) &&
                            checked_size_mul(n, sizeof(VecInT), x_bytes) &&
                            checked_size_mul(n, sizeof(VecOutT), y_bytes);
            assert(ok && "keisan: SelfAdjointView matvec noalias byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(y, y_bytes, A, mat_bytes);
            KEISAN_ASSERT_NO_ALIAS(y, y_bytes, x, x_bytes);
#endif
            self_adjoint_matvec_noalias<Mode, Hermitian>(A, n, sa.row_stride(), x, y);
        }

    } // namespace detail

    // ============================================================================
    // SelfAdjointView matvec overloads
    // ============================================================================

    template<typename MatView, UpLo Mode, bool Hermitian,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec(
        SelfAdjointView<MatView, Mode, Hermitian> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        std::span<VecOutT> scratch = {}
    ) {
        detail::self_adjoint_matvec_impl(matrix, input_vec, output_vec, scratch);
    }

    template<typename MatView, UpLo Mode, bool Hermitian,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    inline void matvec(
        SelfAdjointView<MatView, Mode, Hermitian> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        WorkspaceArena& arena
    ) {
        detail::self_adjoint_matvec_impl(matrix, input_vec, output_vec, arena);
    }

    template<typename MatView, UpLo Mode, bool Hermitian,
             typename VecInT, std::size_t InExt,
             typename OutDst>
        requires (detail::is_contiguous_vector_v<OutDst> &&
                  !std::is_const_v<typename std::remove_cvref_t<OutDst>::value_type>)
    KEISAN_HOST_DEVICE inline void matvec(
        SelfAdjointView<MatView, Mode, Hermitian> matrix,
        std::span<VecInT, InExt> input_vec,
        NoAliasProxy<OutDst> output_vec
    ) {
        decltype(auto) target = output_vec.target();
        detail::self_adjoint_matvec_noalias_checked(matrix, input_vec, detail::as_mutable_span_view(target));
    }

    // ============================================================================
    // SelfAdjointView to_dense & dense symmetric/Hermitian products (S*B, A*S)
    // ============================================================================

    namespace detail {

        template<typename T, std::size_t R, std::size_t C>
        KEISAN_HOST_DEVICE inline void copy_contiguous_to_matrix_view(
            const T* src,
            MatrixView<T, R, C> dst
        ) noexcept {
            const std::size_t rows = dst.rows();
            const std::size_t cols = dst.cols();
            if (dst.is_contiguous()) {
                T* d = dst.data();
                const std::size_t total = rows * cols;
                for (std::size_t i = 0; i < total; ++i) {
                    d[i] = src[i];
                }
                return;
            }
            for (std::size_t r = 0; r < rows; ++r) {
                T* drow = dst.data() + r * dst.row_stride();
                const T* srow = src + r * cols;
                for (std::size_t c = 0; c < cols; ++c) {
                    drow[c] = srow[c];
                }
            }
        }

        template<UpLo Mode, bool Hermitian, typename SrcT, typename DstT>
        KEISAN_HOST_DEVICE inline void self_adjoint_to_dense_noalias(
            const SrcT* KEISAN_RESTRICT S,
            std::size_t n,
            std::size_t s_ld,
            DstT* KEISAN_RESTRICT C,
            std::size_t c_ld
        ) noexcept {
            using ValT = std::remove_cv_t<SrcT>;
            for (std::size_t i = 0; i < n; ++i) {
                const SrcT* s_row = S + i * s_ld;
                DstT* c_row = C + i * c_ld;
                if constexpr (Mode == UpLo::Lower) {
                    for (std::size_t j = 0; j < i; ++j) {
                        const ValT raw = s_row[j];
                        c_row[j] = static_cast<DstT>(self_adjoint_project_offdiag<Hermitian>(raw, false));
                        C[j * c_ld + i] = static_cast<DstT>(self_adjoint_project_offdiag<Hermitian>(raw, true));
                    }
                    c_row[i] = static_cast<DstT>(self_adjoint_project_diag<Hermitian>(s_row[i]));
                } else {
                    c_row[i] = static_cast<DstT>(self_adjoint_project_diag<Hermitian>(s_row[i]));
                    for (std::size_t j = i + 1; j < n; ++j) {
                        const ValT raw = s_row[j];
                        c_row[j] = static_cast<DstT>(self_adjoint_project_offdiag<Hermitian>(raw, false));
                        C[j * c_ld + i] = static_cast<DstT>(self_adjoint_project_offdiag<Hermitian>(raw, true));
                    }
                }
            }
        }

        template<UpLo Mode, bool Hermitian, typename SrcT, typename DstT>
        KEISAN_HOST_DEVICE inline void self_adjoint_to_dense_inplace(
            DstT* C,
            std::size_t n,
            std::size_t ld
        ) noexcept {
            static_assert(std::is_same_v<std::remove_cv_t<SrcT>, DstT>,
                          "keisan: in-place to_dense requires matching element types");
            for (std::size_t i = 0; i < n; ++i) {
                DstT* row = C + i * ld;
                if constexpr (Mode == UpLo::Lower) {
                    for (std::size_t j = 0; j < i; ++j) {
                        C[j * ld + i] = self_adjoint_project_offdiag<Hermitian>(row[j], true);
                    }
                    row[i] = self_adjoint_project_diag<Hermitian>(row[i]);
                } else {
                    row[i] = self_adjoint_project_diag<Hermitian>(row[i]);
                    for (std::size_t j = i + 1; j < n; ++j) {
                        C[j * ld + i] = self_adjoint_project_offdiag<Hermitian>(row[j], true);
                    }
                }
            }
        }

        template<typename MatView, UpLo Mode, bool Hermitian,
                 typename OutT, std::size_t OutR, std::size_t OutC,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void self_adjoint_to_dense_impl(
            SelfAdjointView<MatView, Mode, Hermitian> sa,
            MatrixView<OutT, OutR, OutC> dst,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(dst.rows(), sa.dim(), "keisan: SelfAdjointView to_dense rows mismatch");
            KEISAN_CHECK_SIZE_EQ(dst.cols(), sa.dim(), "keisan: SelfAdjointView to_dense cols mismatch");
            if (sa.empty()) return;

            const std::size_t n = sa.dim();
            // Exact in-place materialization needs zero scratch memory.
            if constexpr (std::is_same_v<typename MatView::value_type, OutT>) {
                if (static_cast<const void*>(sa.data()) == static_cast<const void*>(dst.data()) &&
                    sa.row_stride() == dst.row_stride()) {
                    self_adjoint_to_dense_inplace<Mode, Hermitian, typename MatView::value_type>(
                        dst.data(), n, dst.row_stride());
                    return;
                }
            }

            std::size_t s_bytes = 0;
            std::size_t c_bytes = 0;
            std::size_t total = 0;
            if (!matrix_view_byte_span(sa.matrix(), s_bytes) ||
                !matrix_view_byte_span(dst, c_bytes) ||
                !checked_size_mul(n, n, total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SelfAdjointView to_dense byte span overflow");
                return;
            }
            if (memory_ranges_overlap(sa.data(), s_bytes, dst.data(), c_bytes)) {
                with_overlap_scratch<OutT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: SelfAdjointView to_dense aliasing scratch/buffer error",
                    [&](OutT* tmp) {
                        self_adjoint_to_dense_noalias<Mode, Hermitian>(sa.data(), n, sa.row_stride(), tmp, n);
                    },
                    [&](const OutT* tmp) {
                        copy_contiguous_to_matrix_view(tmp, dst);
                    }
                );
                return;
            }
            self_adjoint_to_dense_noalias<Mode, Hermitian>(sa.data(), n, sa.row_stride(), dst.data(), dst.row_stride());
        }

        // S * B where S is n x n self-adjoint, B is n x k, C is n x k
        template<UpLo Mode, bool Hermitian, typename ST, typename BT, typename CT>
        KEISAN_HOST_DEVICE inline void self_adjoint_mul_left_noalias(
            const ST* KEISAN_RESTRICT S,
            std::size_t n,
            std::size_t s_ld,
            const BT* KEISAN_RESTRICT B,
            std::size_t k,
            std::size_t b_ld,
            CT* KEISAN_RESTRICT C,
            std::size_t c_ld
        ) noexcept {
            using ValT = std::remove_cv_t<ST>;
            for (std::size_t i = 0; i < n; ++i) {
                CT* c_row = C + i * c_ld;
                for (std::size_t col = 0; col < k; ++col) {
                    c_row[col] = CT{0};
                }
            }
            for (std::size_t i = 0; i < n; ++i) {
                const ST* s_row = S + i * s_ld;
                const BT* b_row_i = B + i * b_ld;
                CT* c_row_i = C + i * c_ld;

                const auto apply_pair = [&](std::size_t j) noexcept {
                    const ValT raw = s_row[j];
                    const CT sij = static_cast<CT>(self_adjoint_project_offdiag<Hermitian>(raw, false));
                    const CT sji = static_cast<CT>(self_adjoint_project_offdiag<Hermitian>(raw, true));
                    const BT* b_row_j = B + j * b_ld;
                    CT* c_row_j = C + j * c_ld;
                    KEISAN_PRAGMA_SIMD
                    for (std::size_t col = 0; col < k; ++col) {
                        c_row_i[col] += sij * static_cast<CT>(b_row_j[col]);
                        c_row_j[col] += sji * static_cast<CT>(b_row_i[col]);
                    }
                };

                if constexpr (Mode == UpLo::Lower) {
                    for (std::size_t j = 0; j < i; ++j) {
                        apply_pair(j);
                    }
                }
                const CT diag = static_cast<CT>(self_adjoint_project_diag<Hermitian>(s_row[i]));
                KEISAN_PRAGMA_SIMD
                for (std::size_t col = 0; col < k; ++col) {
                    c_row_i[col] += diag * static_cast<CT>(b_row_i[col]);
                }
                if constexpr (Mode == UpLo::Upper) {
                    for (std::size_t j = i + 1; j < n; ++j) {
                        apply_pair(j);
                    }
                }
            }
        }

        // A * S where A is m x n, S is n x n self-adjoint, C is m x n
        template<UpLo Mode, bool Hermitian, typename AT, typename ST, typename CT>
        KEISAN_HOST_DEVICE inline void self_adjoint_mul_right_noalias(
            const AT* KEISAN_RESTRICT A,
            std::size_t m,
            std::size_t n,
            std::size_t a_ld,
            const ST* KEISAN_RESTRICT S,
            std::size_t s_ld,
            CT* KEISAN_RESTRICT C,
            std::size_t c_ld
        ) noexcept {
            using ValT = std::remove_cv_t<ST>;
            constexpr bool use_simd_real =
                std::is_same_v<ValT, std::remove_cv_t<AT>> &&
                std::is_same_v<ValT, CT> &&
                simd::is_supported_v<ValT> &&
                !is_complex_v<ValT>;

            for (std::size_t row = 0; row < m; ++row) {
                const AT* a_row = A + row * a_ld;
                CT* c_row = C + row * c_ld;
                if constexpr (Mode == UpLo::Lower) {
                    for (std::size_t i = 0; i < n; ++i) {
                        const ST* s_row = S + i * s_ld;
                        const CT ai = static_cast<CT>(a_row[i]);
                        CT acc{0};
                        if constexpr (use_simd_real) {
                            self_adjoint_row_col_acc_simd(s_row, a_row, c_row, ai, i, acc);
                        } else {
                            for (std::size_t j = 0; j < i; ++j) {
                                const ValT raw = s_row[j];
                                const CT sij = static_cast<CT>(self_adjoint_project_offdiag<Hermitian>(raw, false));
                                const CT sji = static_cast<CT>(self_adjoint_project_offdiag<Hermitian>(raw, true));
                                c_row[j] += ai * sij;
                                acc += static_cast<CT>(a_row[j]) * sji;
                            }
                        }
                        const CT diag = static_cast<CT>(self_adjoint_project_diag<Hermitian>(s_row[i]));
                        c_row[i] = acc + ai * diag;
                    }
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        c_row[i] = CT{0};
                    }
                    for (std::size_t i = 0; i < n; ++i) {
                        const ST* s_row = S + i * s_ld;
                        const CT ai = static_cast<CT>(a_row[i]);
                        const CT diag = static_cast<CT>(self_adjoint_project_diag<Hermitian>(s_row[i]));
                        CT acc = ai * diag;
                        const std::size_t tail = n - (i + 1);
                        if constexpr (use_simd_real) {
                            self_adjoint_row_col_acc_simd(s_row + (i + 1), a_row + (i + 1), c_row + (i + 1), ai, tail, acc);
                        } else {
                            for (std::size_t j = i + 1; j < n; ++j) {
                                const ValT raw = s_row[j];
                                const CT sij = static_cast<CT>(self_adjoint_project_offdiag<Hermitian>(raw, false));
                                const CT sji = static_cast<CT>(self_adjoint_project_offdiag<Hermitian>(raw, true));
                                c_row[j] += ai * sij;
                                acc += static_cast<CT>(a_row[j]) * sji;
                            }
                        }
                        c_row[i] += acc;
                    }
                }
            }
        }

        template<typename MatView, UpLo Mode, bool Hermitian,
                 typename BT, std::size_t BR, std::size_t BC,
                 typename CT, std::size_t CR, std::size_t CC,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void self_adjoint_mul_left_impl(
            SelfAdjointView<MatView, Mode, Hermitian> S,
            MatrixView<BT, BR, BC> B,
            MatrixView<CT, CR, CC> C,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(S.cols(), B.rows(), "keisan: self_adjoint_product(S*B) inner dim mismatch");
            KEISAN_CHECK_SIZE_EQ(C.rows(), S.rows(), "keisan: self_adjoint_product(S*B) output rows mismatch");
            KEISAN_CHECK_SIZE_EQ(C.cols(), B.cols(), "keisan: self_adjoint_product(S*B) output cols mismatch");
            if (C.empty()) return;

            const std::size_t n = S.dim();
            const std::size_t k = B.cols();
            std::size_t s_bytes = 0, b_bytes = 0, c_bytes = 0, total = 0;
            if (!matrix_view_byte_span(S.matrix(), s_bytes) ||
                !matrix_view_byte_span(B, b_bytes) ||
                !matrix_view_byte_span(C, c_bytes) ||
                !checked_size_mul(n, k, total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: self_adjoint_product(S*B) byte span overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(S.data(), s_bytes, C.data(), c_bytes) ||
                               memory_ranges_overlap(B.data(), b_bytes, C.data(), c_bytes);
            if (alias) {
                with_overlap_scratch<CT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: self_adjoint_product(S*B) aliasing scratch/buffer error",
                    [&](CT* tmp) {
                        self_adjoint_mul_left_noalias<Mode, Hermitian>(
                            S.data(), n, S.row_stride(), B.data(), k, B.row_stride(), tmp, k);
                    },
                    [&](const CT* tmp) {
                        copy_contiguous_to_matrix_view(tmp, C);
                    }
                );
                return;
            }
            self_adjoint_mul_left_noalias<Mode, Hermitian>(
                S.data(), n, S.row_stride(), B.data(), k, B.row_stride(), C.data(), C.row_stride());
        }

        template<typename AT, std::size_t AR, std::size_t AC,
                 typename MatView, UpLo Mode, bool Hermitian,
                 typename CT, std::size_t CR, std::size_t CC,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void self_adjoint_mul_right_impl(
            MatrixView<AT, AR, AC> A,
            SelfAdjointView<MatView, Mode, Hermitian> S,
            MatrixView<CT, CR, CC> C,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(A.cols(), S.rows(), "keisan: self_adjoint_product(A*S) inner dim mismatch");
            KEISAN_CHECK_SIZE_EQ(C.rows(), A.rows(), "keisan: self_adjoint_product(A*S) output rows mismatch");
            KEISAN_CHECK_SIZE_EQ(C.cols(), S.cols(), "keisan: self_adjoint_product(A*S) output cols mismatch");
            if (C.empty()) return;

            const std::size_t m = A.rows();
            const std::size_t n = S.dim();
            std::size_t a_bytes = 0, s_bytes = 0, c_bytes = 0, total = 0;
            if (!matrix_view_byte_span(A, a_bytes) ||
                !matrix_view_byte_span(S.matrix(), s_bytes) ||
                !matrix_view_byte_span(C, c_bytes) ||
                !checked_size_mul(m, n, total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: self_adjoint_product(A*S) byte span overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(A.data(), a_bytes, C.data(), c_bytes) ||
                               memory_ranges_overlap(S.data(), s_bytes, C.data(), c_bytes);
            if (alias) {
                with_overlap_scratch<CT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: self_adjoint_product(A*S) aliasing scratch/buffer error",
                    [&](CT* tmp) {
                        self_adjoint_mul_right_noalias<Mode, Hermitian>(
                            A.data(), m, n, A.row_stride(), S.data(), S.row_stride(), tmp, n);
                    },
                    [&](const CT* tmp) {
                        copy_contiguous_to_matrix_view(tmp, C);
                    }
                );
                return;
            }
            self_adjoint_mul_right_noalias<Mode, Hermitian>(
                A.data(), m, n, A.row_stride(), S.data(), S.row_stride(), C.data(), C.row_stride());
        }

    } // namespace detail

    // to_dense overloads
    template<typename MatView, UpLo Mode, bool Hermitian,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void to_dense(
        SelfAdjointView<MatView, Mode, Hermitian> sa,
        MatrixView<OutT, OutR, OutC> dst,
        std::span<OutT> scratch = {}
    ) {
        detail::self_adjoint_to_dense_impl(sa, dst, scratch);
    }

    template<typename MatView, UpLo Mode, bool Hermitian,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    inline void to_dense(
        SelfAdjointView<MatView, Mode, Hermitian> sa,
        MatrixView<OutT, OutR, OutC> dst,
        WorkspaceArena& arena
    ) {
        detail::self_adjoint_to_dense_impl(sa, dst, arena);
    }

    template<typename MatView, UpLo Mode, bool Hermitian,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void to_dense(
        SelfAdjointView<MatView, Mode, Hermitian> sa,
        NoAliasProxy<MatrixView<OutT, OutR, OutC>> dst_proxy
    ) {
        auto dst = dst_proxy.target();
        KEISAN_CHECK_SIZE_EQ(dst.rows(), sa.dim(), "keisan: SelfAdjointView to_dense rows mismatch");
        KEISAN_CHECK_SIZE_EQ(dst.cols(), sa.dim(), "keisan: SelfAdjointView to_dense cols mismatch");
        if (sa.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t s_bytes = 0, c_bytes = 0;
        const bool ok = detail::matrix_view_byte_span(sa.matrix(), s_bytes) &&
                        detail::matrix_view_byte_span(dst, c_bytes);
        assert(ok && "keisan: SelfAdjointView to_dense noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(dst.data(), c_bytes, sa.data(), s_bytes);
#endif
        detail::self_adjoint_to_dense_noalias<Mode, Hermitian>(
            sa.data(), sa.dim(), sa.row_stride(), dst.data(), dst.row_stride());
    }

    // self_adjoint_product overloads: S * B -> C
    template<typename MatView, UpLo Mode, bool Hermitian,
             typename BT, std::size_t BR, std::size_t BC,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    KEISAN_HOST_DEVICE inline void self_adjoint_product(
        SelfAdjointView<MatView, Mode, Hermitian> S,
        MatrixView<BT, BR, BC> B,
        MatrixView<CT, CR, CC> C,
        std::span<CT> scratch = {}
    ) {
        detail::self_adjoint_mul_left_impl(S, B, C, scratch);
    }

    template<typename MatView, UpLo Mode, bool Hermitian,
             typename BT, std::size_t BR, std::size_t BC,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    inline void self_adjoint_product(
        SelfAdjointView<MatView, Mode, Hermitian> S,
        MatrixView<BT, BR, BC> B,
        MatrixView<CT, CR, CC> C,
        WorkspaceArena& arena
    ) {
        detail::self_adjoint_mul_left_impl(S, B, C, arena);
    }

    template<typename MatView, UpLo Mode, bool Hermitian,
             typename BT, std::size_t BR, std::size_t BC,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    KEISAN_HOST_DEVICE inline void self_adjoint_product(
        SelfAdjointView<MatView, Mode, Hermitian> S,
        MatrixView<BT, BR, BC> B,
        NoAliasProxy<MatrixView<CT, CR, CC>> C_proxy
    ) {
        auto C = C_proxy.target();
        KEISAN_CHECK_SIZE_EQ(S.cols(), B.rows(), "keisan: self_adjoint_product(S*B) inner dim mismatch");
        KEISAN_CHECK_SIZE_EQ(C.rows(), S.rows(), "keisan: self_adjoint_product(S*B) output rows mismatch");
        KEISAN_CHECK_SIZE_EQ(C.cols(), B.cols(), "keisan: self_adjoint_product(S*B) output cols mismatch");
        if (C.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t s_bytes = 0, b_bytes = 0, c_bytes = 0;
        const bool ok = detail::matrix_view_byte_span(S.matrix(), s_bytes) &&
                        detail::matrix_view_byte_span(B, b_bytes) &&
                        detail::matrix_view_byte_span(C, c_bytes);
        assert(ok && "keisan: self_adjoint_product(S*B) noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, S.data(), s_bytes);
        KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, B.data(), b_bytes);
#endif
        detail::self_adjoint_mul_left_noalias<Mode, Hermitian>(
            S.data(), S.dim(), S.row_stride(), B.data(), B.cols(), B.row_stride(), C.data(), C.row_stride());
    }

    // self_adjoint_product overloads: A * S -> C
    template<typename AT, std::size_t AR, std::size_t AC,
             typename MatView, UpLo Mode, bool Hermitian,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    KEISAN_HOST_DEVICE inline void self_adjoint_product(
        MatrixView<AT, AR, AC> A,
        SelfAdjointView<MatView, Mode, Hermitian> S,
        MatrixView<CT, CR, CC> C,
        std::span<CT> scratch = {}
    ) {
        detail::self_adjoint_mul_right_impl(A, S, C, scratch);
    }

    template<typename AT, std::size_t AR, std::size_t AC,
             typename MatView, UpLo Mode, bool Hermitian,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    inline void self_adjoint_product(
        MatrixView<AT, AR, AC> A,
        SelfAdjointView<MatView, Mode, Hermitian> S,
        MatrixView<CT, CR, CC> C,
        WorkspaceArena& arena
    ) {
        detail::self_adjoint_mul_right_impl(A, S, C, arena);
    }

    template<typename AT, std::size_t AR, std::size_t AC,
             typename MatView, UpLo Mode, bool Hermitian,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    KEISAN_HOST_DEVICE inline void self_adjoint_product(
        MatrixView<AT, AR, AC> A,
        SelfAdjointView<MatView, Mode, Hermitian> S,
        NoAliasProxy<MatrixView<CT, CR, CC>> C_proxy
    ) {
        auto C = C_proxy.target();
        KEISAN_CHECK_SIZE_EQ(A.cols(), S.rows(), "keisan: self_adjoint_product(A*S) inner dim mismatch");
        KEISAN_CHECK_SIZE_EQ(C.rows(), A.rows(), "keisan: self_adjoint_product(A*S) output rows mismatch");
        KEISAN_CHECK_SIZE_EQ(C.cols(), S.cols(), "keisan: self_adjoint_product(A*S) output cols mismatch");
        if (C.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t a_bytes = 0, s_bytes = 0, c_bytes = 0;
        const bool ok = detail::matrix_view_byte_span(A, a_bytes) &&
                        detail::matrix_view_byte_span(S.matrix(), s_bytes) &&
                        detail::matrix_view_byte_span(C, c_bytes);
        assert(ok && "keisan: self_adjoint_product(A*S) noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, A.data(), a_bytes);
        KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, S.data(), s_bytes);
#endif
        detail::self_adjoint_mul_right_noalias<Mode, Hermitian>(
            A.data(), A.rows(), S.dim(), A.row_stride(), S.data(), S.row_stride(), C.data(), C.row_stride());
    }

} // namespace keisan
