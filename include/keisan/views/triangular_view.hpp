#pragma once

// keisan/views/triangular_view.hpp - Dense-backed non-owning TriangularView
//
// Wraps a square MatrixView<T, R, C> referencing one of four modes:
//   Lower, Upper, UnitLower, UnitUpper.
// - Reads strictly from the referenced triangle (never opposite triangle).
// - UnitLower / UnitUpper treat the diagonal as implicit 1 (never read or write diagonal).
// - Zero heap allocation, zero extra storage, TriviallyCopyable.
// - Reuses keisan::StructuredSolveStatus and leaf helpers from structured_status.hpp.
// - Supports keisan::noalias(dst) fast paths and scratch/WorkspaceArena aliasing safety.

#include "structured_status.hpp"
#include "view_ops.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace keisan {

    enum class TriangularMode : std::uint8_t {
        Lower = 0,
        Upper = 1,
        UnitLower = 2,
        UnitUpper = 3
    };

    enum class TriangularOp : std::uint8_t {
        None = 0,
        Transpose = 1,
        ConjTranspose = 2
    };

    struct TriangularAccess {
        bool in_triangle = false;
        bool is_diag = false;
        bool is_unit_diag = false;
    };

    namespace detail {

        template<typename T>
        struct is_tri_matrix_view : std::false_type {};

        template<typename T, std::size_t Rows, std::size_t Cols>
        struct is_tri_matrix_view<MatrixView<T, Rows, Cols>> : std::true_type {};

        template<typename T>
        inline constexpr bool is_tri_matrix_view_v = is_tri_matrix_view<std::remove_cvref_t<T>>::value;

        enum class TriangularCheckStatus : std::uint8_t {
            ok = 0,
            not_square,
            out_of_bounds,
            overflow,
            invalid_mode
        };

        // Pure noexcept, zero-malloc leaf kernels (also checked by SeaHorn BMC).

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool triangular_mode_is_valid(
            TriangularMode mode
        ) noexcept {
            const std::uint8_t v = static_cast<std::uint8_t>(mode);
            return v <= static_cast<std::uint8_t>(TriangularMode::UnitUpper);
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool triangular_mode_is_lower(
            TriangularMode mode
        ) noexcept {
            return mode == TriangularMode::Lower || mode == TriangularMode::UnitLower;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool triangular_mode_is_unit(
            TriangularMode mode
        ) noexcept {
            return mode == TriangularMode::UnitLower || mode == TriangularMode::UnitUpper;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool triangular_op_is_valid(
            TriangularOp op
        ) noexcept {
            const std::uint8_t v = static_cast<std::uint8_t>(op);
            return v <= static_cast<std::uint8_t>(TriangularOp::ConjTranspose);
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr TriangularMode effective_triangular_mode(
            TriangularMode mode,
            TriangularOp op
        ) noexcept {
            if (op == TriangularOp::None) {
                return mode;
            }
            switch (mode) {
                case TriangularMode::Lower:
                    return TriangularMode::Upper;
                case TriangularMode::Upper:
                    return TriangularMode::Lower;
                case TriangularMode::UnitLower:
                    return TriangularMode::UnitUpper;
                case TriangularMode::UnitUpper:
                    return TriangularMode::UnitLower;
            }
            return mode;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr bool triangular_is_forward_solve(
            TriangularMode eff_mode
        ) noexcept {
            return triangular_mode_is_lower(eff_mode);
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr TriangularCheckStatus check_triangular_square(
            std::size_t rows,
            std::size_t cols
        ) noexcept {
            return (rows == cols) ? TriangularCheckStatus::ok : TriangularCheckStatus::not_square;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr TriangularCheckStatus classify_triangular_access(
            TriangularMode mode,
            std::size_t dim,
            std::size_t r,
            std::size_t c,
            TriangularAccess& out
        ) noexcept {
            if (!triangular_mode_is_valid(mode)) {
                return TriangularCheckStatus::invalid_mode;
            }
            if (r >= dim || c >= dim) {
                return TriangularCheckStatus::out_of_bounds;
            }
            if (r == c) {
                const bool unit = triangular_mode_is_unit(mode);
                out = TriangularAccess{!unit, true, unit};
                return TriangularCheckStatus::ok;
            }
            const bool in_tri = triangular_mode_is_lower(mode) ? (r > c) : (r < c);
            out = TriangularAccess{in_tri, false, false};
            return TriangularCheckStatus::ok;
        }

        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr TriangularCheckStatus triangular_byte_span_checked(
            std::size_t dim,
            std::size_t row_stride,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (view_byte_span_2d_checked(dim, dim, row_stride, elem_size, out_bytes) != ViewSpanStatus::ok) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return TriangularCheckStatus::overflow;
            }
            return TriangularCheckStatus::ok;
        }

        // Pure pivot classification leaf for triangular_solve: unit diagonal is always ok
        // without inspecting memory; non-unit delegates to structured_status.hpp.
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr StructuredSolveStatus check_triangular_pivot_step(
            bool is_unit_diag,
            bool is_finite,
            bool is_zero
        ) noexcept {
            if (is_unit_diag) {
                return StructuredSolveStatus::ok;
            }
            return classify_pivot_value_status(is_finite, is_zero);
        }

        template<TriangularOp Op, typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr T triangular_apply_op(const T& v) noexcept {
            if constexpr (Op == TriangularOp::ConjTranspose && is_complex_v<T>) {
                return conj_helper(v);
            } else {
                return v;
            }
        }

        // ====================================================================
        // Scalar & SIMD inner dot / axpy leaf kernels (Alive2-verified)
        // ====================================================================

        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE T triangular_dot_scalar(
            const T* KEISAN_RESTRICT a,
            const T* KEISAN_RESTRICT x,
            std::size_t len,
            T init
        ) noexcept {
            T acc = init;
            for (std::size_t j = 0; j < len; ++j) {
                acc += a[j] * x[j];
            }
            return acc;
        }

        template<typename T>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE T triangular_dot_simd(
            const T* KEISAN_RESTRICT a,
            const T* KEISAN_RESTRICT x,
            std::size_t len,
            T init
        ) noexcept {
#if !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (simd::is_supported_v<T> && !is_complex_v<T>) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                V vacc(T{0});
                std::size_t j = 0;
                for (; j + W <= len; j += W) {
                    vacc = vacc + (V::loadu(a + j) * V::loadu(x + j));
                }
                T acc = init;
                if (j > 0) {
                    alignas(alignof(V)) T lanes[W];
                    vacc.storeu(lanes);
                    for (std::size_t k = 0; k < W; ++k) {
                        acc += lanes[k];
                    }
                }
                for (; j < len; ++j) {
                    acc += a[j] * x[j];
                }
                return acc;
            } else
#endif
            {
                return triangular_dot_scalar(a, x, len, init);
            }
        }

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE void triangular_axpy_scalar(
            T alpha,
            const T* KEISAN_RESTRICT a,
            T* KEISAN_RESTRICT y,
            std::size_t len
        ) noexcept {
            for (std::size_t j = 0; j < len; ++j) {
                y[j] += alpha * a[j];
            }
        }

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE void triangular_axpy_simd(
            T alpha,
            const T* KEISAN_RESTRICT a,
            T* KEISAN_RESTRICT y,
            std::size_t len
        ) noexcept {
#if !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (simd::is_supported_v<T> && !is_complex_v<T>) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                const V valpha(alpha);
                std::size_t j = 0;
                for (; j + W <= len; j += W) {
                    (V::loadu(y + j) + (valpha * V::loadu(a + j))).storeu(y + j);
                }
                for (; j < len; ++j) {
                    y[j] += alpha * a[j];
                }
            } else
#endif
            {
                triangular_axpy_scalar(alpha, a, y, len);
            }
        }

        template<typename T, std::size_t R, std::size_t C>
        KEISAN_HOST_DEVICE inline void triangular_copy_contiguous_to_matrix_view(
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

    } // namespace detail

    // ============================================================================
    // TriangularView<MatView, Mode>
    // ============================================================================

    template<typename MatView, TriangularMode Mode = TriangularMode::Lower>
    class TriangularView {
        static_assert(detail::is_tri_matrix_view_v<MatView>,
                      "keisan: TriangularView requires a keisan::MatrixView");
        static_assert(detail::triangular_mode_is_valid(Mode),
                      "keisan: TriangularView invalid TriangularMode");
        static_assert(MatView::static_rows == std::dynamic_extent ||
                          MatView::static_cols == std::dynamic_extent ||
                          MatView::static_rows == MatView::static_cols,
                      "keisan: TriangularView static MatrixView must be square");

    public:
        using matrix_view_type = MatView;
        using element_type = typename MatView::element_type;
        using value_type = typename MatView::value_type;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;

        static constexpr TriangularMode mode = Mode;
        static constexpr bool is_lower = detail::triangular_mode_is_lower(Mode);
        static constexpr bool is_upper = !is_lower;
        static constexpr bool is_unit = detail::triangular_mode_is_unit(Mode);
        static constexpr std::size_t static_dim =
            (MatView::static_rows != std::dynamic_extent) ? MatView::static_rows : MatView::static_cols;

        constexpr TriangularView() noexcept = default;

        constexpr explicit TriangularView(MatView mat) : mat_(mat) {
#if !defined(KEISAN_NO_CHECKS)
            if (detail::check_triangular_square(mat_.rows(), mat_.cols()) != detail::TriangularCheckStatus::ok) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TriangularView requires a square MatrixView");
            }
#endif
        }

        // Implicit conversion matching underlying MatrixView (const qualification and static -> dynamic)
        template<typename OtherMatView>
            requires (detail::is_tri_matrix_view_v<OtherMatView> &&
                      !std::is_same_v<MatView, OtherMatView> &&
                      std::is_convertible_v<const OtherMatView&, MatView>)
        constexpr TriangularView(const TriangularView<OtherMatView, Mode>& other) noexcept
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
            TriangularAccess acc{};
            const auto st = detail::classify_triangular_access(Mode, mat_.rows(), r, c, acc);
            assert(st == detail::TriangularCheckStatus::ok && "keisan: TriangularView index out of bounds");
            (void)st;
            if (acc.is_unit_diag) {
                return value_type{1};
            }
            if (acc.in_triangle) {
                return mat_(r, c);
            }
            return value_type{0};
        }

    private:
        MatView mat_{};
    };

    namespace detail {

        // ====================================================================
        // Triangular matvec kernels (contiguous row-major reads)
        // ====================================================================

        template<TriangularMode Mode, TriangularOp Op, typename MatT, typename VecInT, typename VecOutT>
        KEISAN_HOST_DEVICE inline void triangular_matvec_noalias(
            const MatT* KEISAN_RESTRICT T,
            std::size_t n,
            std::size_t ld,
            const VecInT* KEISAN_RESTRICT x,
            VecOutT* KEISAN_RESTRICT y
        ) noexcept {
            using ValT = std::remove_cv_t<MatT>;
            constexpr bool lower = triangular_mode_is_lower(Mode);
            constexpr bool unit = triangular_mode_is_unit(Mode);
            constexpr bool use_simd_real =
                std::is_same_v<ValT, std::remove_cv_t<VecInT>> &&
                std::is_same_v<ValT, VecOutT> &&
                simd::is_supported_v<ValT> &&
                !is_complex_v<ValT>;

            if constexpr (Op == TriangularOp::None) {
                for (std::size_t i = 0; i < n; ++i) {
                    const MatT* row_i = T + i * ld;
                    const VecOutT init = unit
                        ? static_cast<VecOutT>(x[i])
                        : static_cast<VecOutT>(row_i[i]) * static_cast<VecOutT>(x[i]);
                    if constexpr (lower) {
                        if constexpr (use_simd_real) {
                            y[i] = triangular_dot_simd(row_i, x, i, init);
                        } else {
                            VecOutT acc = init;
                            for (std::size_t j = 0; j < i; ++j) {
                                acc += static_cast<VecOutT>(row_i[j]) * static_cast<VecOutT>(x[j]);
                            }
                            y[i] = acc;
                        }
                    } else {
                        const std::size_t off = i + 1;
                        const std::size_t tail = n - off;
                        if constexpr (use_simd_real) {
                            y[i] = triangular_dot_simd(row_i + off, x + off, tail, init);
                        } else {
                            VecOutT acc = init;
                            for (std::size_t j = off; j < n; ++j) {
                                acc += static_cast<VecOutT>(row_i[j]) * static_cast<VecOutT>(x[j]);
                            }
                            y[i] = acc;
                        }
                    }
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    y[i] = unit ? static_cast<VecOutT>(x[i]) : VecOutT{0};
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const MatT* row_i = T + i * ld;
                    const VecOutT xi = static_cast<VecOutT>(x[i]);
                    if constexpr (!unit) {
                        const ValT d = triangular_apply_op<Op>(row_i[i]);
                        y[i] += static_cast<VecOutT>(d) * xi;
                    }
                    if constexpr (lower) {
                        if constexpr (use_simd_real) {
                            triangular_axpy_simd(xi, row_i, y, i);
                        } else {
                            for (std::size_t j = 0; j < i; ++j) {
                                const ValT tij = triangular_apply_op<Op>(row_i[j]);
                                y[j] += xi * static_cast<VecOutT>(tij);
                            }
                        }
                    } else {
                        const std::size_t off = i + 1;
                        const std::size_t tail = n - off;
                        if constexpr (use_simd_real) {
                            triangular_axpy_simd(xi, row_i + off, y + off, tail);
                        } else {
                            for (std::size_t j = off; j < n; ++j) {
                                const ValT tij = triangular_apply_op<Op>(row_i[j]);
                                y[j] += xi * static_cast<VecOutT>(tij);
                            }
                        }
                    }
                }
            }
        }

        template<TriangularOp Op, typename MatView, TriangularMode Mode,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void triangular_matvec_impl(
            TriangularView<MatView, Mode> tri,
            std::span<VecInT, InExt> input_vec,
            std::span<VecOutT, OutExt> output_vec,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(input_vec.size(), tri.dim(), "keisan: TriangularView matvec input size mismatch");
            KEISAN_CHECK_SIZE_EQ(output_vec.size(), tri.dim(), "keisan: TriangularView matvec output size mismatch");
            if (tri.empty()) return;

            const std::size_t n = tri.dim();
            const auto* T = tri.data();
            const VecInT* x = input_vec.data();
            VecOutT* y = output_vec.data();

            std::size_t mat_bytes = 0, x_bytes = 0, y_bytes = 0;
            if (triangular_byte_span_checked(n, tri.row_stride(), sizeof(typename MatView::value_type), mat_bytes) !=
                    TriangularCheckStatus::ok ||
                !checked_size_mul(n, sizeof(VecInT), x_bytes) ||
                !checked_size_mul(n, sizeof(VecOutT), y_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TriangularView matvec byte span overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(x, x_bytes, y, y_bytes) ||
                               memory_ranges_overlap(T, mat_bytes, y, y_bytes);
            if (alias) {
                with_overlap_scratch<VecOutT, 256>(
                    n,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: TriangularView matvec aliasing scratch/buffer error",
                    [&](VecOutT* tmp) {
                        triangular_matvec_noalias<Mode, Op>(T, n, tri.row_stride(), x, tmp);
                    },
                    [&](const VecOutT* tmp) {
                        for (std::size_t i = 0; i < n; ++i) {
                            y[i] = tmp[i];
                        }
                    }
                );
                return;
            }
            triangular_matvec_noalias<Mode, Op>(T, n, tri.row_stride(), x, y);
        }

        // ====================================================================
        // Triangular solve kernels (forward/back substitution, stage-before-commit)
        // ====================================================================

        template<TriangularMode Mode, TriangularOp Op, typename MatT, typename VecInT, typename VecOutT>
        [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus triangular_solve_stage(
            const MatT* T,
            std::size_t n,
            std::size_t ld,
            const VecInT* b,
            VecOutT* tmp
        ) noexcept {
            using ValT = std::remove_cv_t<MatT>;
            constexpr bool lower = triangular_mode_is_lower(Mode);
            constexpr bool unit = triangular_mode_is_unit(Mode);
            constexpr bool forward = triangular_is_forward_solve(effective_triangular_mode(Mode, Op));
            constexpr bool use_simd_real =
                std::is_same_v<ValT, VecOutT> &&
                simd::is_supported_v<ValT> &&
                !is_complex_v<ValT>;

            StructuredSolveStatus status = StructuredSolveStatus::ok;

            // Validate RHS and non-unit diagonals for finiteness / singularity up front so
            // non_finite always takes precedence over singular even after an earlier zero pivot.
            for (std::size_t i = 0; i < n; ++i) {
                const StructuredSolveStatus r_st = classify_rhs_status(b[i]);
                status = combine_structured_solve_status(status, r_st);
                if constexpr (!unit) {
                    const ValT d_raw = T[i * ld + i];
                    const StructuredSolveStatus p_st =
                        check_triangular_pivot_step(false, is_scalar_finite(d_raw), is_scalar_zero(d_raw));
                    status = combine_structured_solve_status(status, p_st);
                } else {
                    status = combine_structured_solve_status(status, check_triangular_pivot_step(true, true, false));
                }
                if (status == StructuredSolveStatus::non_finite) {
                    return StructuredSolveStatus::non_finite;
                }
            }
            // If any pivot was zero, also scan referenced off-diagonal triangle entries for
            // non-finite values so non_finite consistently takes precedence over singular.
            if (status == StructuredSolveStatus::singular) {
                for (std::size_t i = 0; i < n; ++i) {
                    const MatT* row_i = T + i * ld;
                    if constexpr (lower) {
                        for (std::size_t j = 0; j < i; ++j) {
                            if (!is_scalar_finite(row_i[j])) {
                                return StructuredSolveStatus::non_finite;
                            }
                        }
                    } else {
                        for (std::size_t j = i + 1; j < n; ++j) {
                            if (!is_scalar_finite(row_i[j])) {
                                return StructuredSolveStatus::non_finite;
                            }
                        }
                    }
                }
                return StructuredSolveStatus::singular;
            }

            if constexpr (Op == TriangularOp::None) {
                for (std::size_t step = 0; step < n; ++step) {
                    const std::size_t i = forward ? step : (n - 1 - step);
                    const MatT* row_i = T + i * ld;
                    VecOutT sum{0};
                    if constexpr (lower) {
                        if constexpr (use_simd_real) {
                            sum = triangular_dot_simd(row_i, tmp, i, VecOutT{0});
                        } else {
                            for (std::size_t j = 0; j < i; ++j) {
                                sum += static_cast<VecOutT>(row_i[j]) * tmp[j];
                            }
                        }
                    } else {
                        const std::size_t off = i + 1;
                        const std::size_t tail = n - off;
                        if constexpr (use_simd_real) {
                            sum = triangular_dot_simd(row_i + off, tmp + off, tail, VecOutT{0});
                        } else {
                            for (std::size_t j = off; j < n; ++j) {
                                sum += static_cast<VecOutT>(row_i[j]) * tmp[j];
                            }
                        }
                    }
                    const VecOutT rhs = static_cast<VecOutT>(b[i]) - sum;
                    if (!is_scalar_finite(rhs)) {
                        return StructuredSolveStatus::non_finite;
                    }
                    const VecOutT val = unit ? rhs : (rhs / static_cast<VecOutT>(row_i[i]));
                    if (!is_scalar_finite(val)) {
                        return StructuredSolveStatus::non_finite;
                    }
                    tmp[i] = val;
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    tmp[i] = static_cast<VecOutT>(b[i]);
                }
                for (std::size_t step = 0; step < n; ++step) {
                    const std::size_t i = forward ? step : (n - 1 - step);
                    const MatT* row_i = T + i * ld;
                    VecOutT xi = tmp[i];
                    if constexpr (!unit) {
                        const ValT d = triangular_apply_op<Op>(row_i[i]);
                        xi = xi / static_cast<VecOutT>(d);
                    }
                    if (!is_scalar_finite(xi)) {
                        return StructuredSolveStatus::non_finite;
                    }
                    tmp[i] = xi;
                    const VecOutT neg_xi = -xi;
                    if constexpr (lower) {
                        if constexpr (use_simd_real) {
                            triangular_axpy_simd(neg_xi, row_i, tmp, i);
                        } else {
                            for (std::size_t j = 0; j < i; ++j) {
                                const ValT tij = triangular_apply_op<Op>(row_i[j]);
                                tmp[j] += neg_xi * static_cast<VecOutT>(tij);
                            }
                        }
                    } else {
                        const std::size_t off = i + 1;
                        const std::size_t tail = n - off;
                        if constexpr (use_simd_real) {
                            triangular_axpy_simd(neg_xi, row_i + off, tmp + off, tail);
                        } else {
                            for (std::size_t j = off; j < n; ++j) {
                                const ValT tij = triangular_apply_op<Op>(row_i[j]);
                                tmp[j] += neg_xi * static_cast<VecOutT>(tij);
                            }
                        }
                    }
                }
            }
            return StructuredSolveStatus::ok;
        }

        template<TriangularOp Op, typename MatView, TriangularMode Mode,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt,
                 typename ScratchOrArena>
        [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus triangular_solve_impl(
            TriangularView<MatView, Mode> tri,
            std::span<VecInT, InExt> b,
            std::span<VecOutT, OutExt> x,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(is_floating_or_complex_v<VecOutT>,
                          "keisan: triangular_solve requires floating-point or std::complex output type");
            KEISAN_CHECK_SIZE_EQ(b.size(), tri.dim(), "keisan: triangular_solve RHS size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), tri.dim(), "keisan: triangular_solve output size mismatch");
            const std::size_t n = tri.dim();
            if (n == 0) {
                return StructuredSolveStatus::ok;
            }

            std::size_t mat_bytes = 0, b_bytes = 0, x_bytes = 0;
            if (triangular_byte_span_checked(n, tri.row_stride(), sizeof(typename MatView::value_type), mat_bytes) !=
                    TriangularCheckStatus::ok ||
                !checked_size_mul(n, sizeof(VecInT), b_bytes) ||
                !checked_size_mul(n, sizeof(VecOutT), x_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: triangular_solve byte span overflow");
                return StructuredSolveStatus::non_finite;
            }

            VecOutT* x_ptr = x.data();
            StructuredSolveStatus status = StructuredSolveStatus::ok;
            with_overlap_scratch<VecOutT, 256>(
                n,
                std::forward<ScratchOrArena>(scratch_or_arena),
                "keisan: triangular_solve scratch/buffer error",
                [&](VecOutT* tmp) noexcept {
                    status = triangular_solve_stage<Mode, Op>(tri.data(), n, tri.row_stride(), b.data(), tmp);
                },
                [&](const VecOutT* tmp) noexcept {
                    if (can_commit_structured_solve(status)) {
                        for (std::size_t i = 0; i < n; ++i) {
                            x_ptr[i] = tmp[i];
                        }
                    }
                }
            );
            return status;
        }

        template<TriangularOp Op, typename MatView, TriangularMode Mode,
                 typename VecInT, std::size_t InExt,
                 typename VecOutT, std::size_t OutExt>
        [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus triangular_solve_noalias_impl(
            TriangularView<MatView, Mode> tri,
            std::span<VecInT, InExt> b,
            std::span<VecOutT, OutExt> x
        ) {
            static_assert(is_floating_or_complex_v<VecOutT>,
                          "keisan: triangular_solve requires floating-point or std::complex output type");
            KEISAN_CHECK_SIZE_EQ(b.size(), tri.dim(), "keisan: triangular_solve RHS size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), tri.dim(), "keisan: triangular_solve output size mismatch");
            const std::size_t n = tri.dim();
            if (n == 0) {
                return StructuredSolveStatus::ok;
            }

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t mat_bytes = 0, b_bytes = 0, x_bytes = 0;
            const bool ok =
                (triangular_byte_span_checked(n, tri.row_stride(), sizeof(typename MatView::value_type), mat_bytes) ==
                 TriangularCheckStatus::ok) &&
                checked_size_mul(n, sizeof(VecInT), b_bytes) &&
                checked_size_mul(n, sizeof(VecOutT), x_bytes);
            assert(ok && "keisan: triangular_solve noalias byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(x.data(), x_bytes, b.data(), b_bytes);
            KEISAN_ASSERT_NO_ALIAS(x.data(), x_bytes, tri.data(), mat_bytes);
#endif

            VecOutT* x_ptr = x.data();
            StructuredSolveStatus status = StructuredSolveStatus::ok;
            std::span<VecOutT> empty_scratch{};
            with_overlap_scratch<VecOutT, 256>(
                n,
                empty_scratch,
                "keisan: triangular_solve scratch/buffer error",
                [&](VecOutT* tmp) noexcept {
                    status = triangular_solve_stage<Mode, Op>(tri.data(), n, tri.row_stride(), b.data(), tmp);
                },
                [&](const VecOutT* tmp) noexcept {
                    if (can_commit_structured_solve(status)) {
                        for (std::size_t i = 0; i < n; ++i) {
                            x_ptr[i] = tmp[i];
                        }
                    }
                }
            );
            return status;
        }

        // ====================================================================
        // to_dense, triangular_copy, triangular_scale kernels
        // ====================================================================

        template<TriangularMode Mode, typename SrcT, typename DstT>
        KEISAN_HOST_DEVICE inline void triangular_to_dense_noalias(
            const SrcT* KEISAN_RESTRICT T,
            std::size_t n,
            std::size_t t_ld,
            DstT* KEISAN_RESTRICT C,
            std::size_t c_ld
        ) noexcept {
            constexpr bool lower = triangular_mode_is_lower(Mode);
            constexpr bool unit = triangular_mode_is_unit(Mode);
            for (std::size_t i = 0; i < n; ++i) {
                const SrcT* t_row = T + i * t_ld;
                DstT* c_row = C + i * c_ld;
                if constexpr (lower) {
                    for (std::size_t j = 0; j < i; ++j) {
                        c_row[j] = static_cast<DstT>(t_row[j]);
                    }
                    c_row[i] = unit ? DstT{1} : static_cast<DstT>(t_row[i]);
                    for (std::size_t j = i + 1; j < n; ++j) {
                        c_row[j] = DstT{0};
                    }
                } else {
                    for (std::size_t j = 0; j < i; ++j) {
                        c_row[j] = DstT{0};
                    }
                    c_row[i] = unit ? DstT{1} : static_cast<DstT>(t_row[i]);
                    for (std::size_t j = i + 1; j < n; ++j) {
                        c_row[j] = static_cast<DstT>(t_row[j]);
                    }
                }
            }
        }

        template<TriangularMode Mode, typename DstT>
        KEISAN_HOST_DEVICE inline void triangular_to_dense_inplace(
            DstT* C,
            std::size_t n,
            std::size_t ld
        ) noexcept {
            constexpr bool lower = triangular_mode_is_lower(Mode);
            constexpr bool unit = triangular_mode_is_unit(Mode);
            for (std::size_t i = 0; i < n; ++i) {
                DstT* row = C + i * ld;
                if constexpr (unit) {
                    row[i] = DstT{1};
                }
                if constexpr (lower) {
                    for (std::size_t j = i + 1; j < n; ++j) {
                        row[j] = DstT{0};
                    }
                } else {
                    for (std::size_t j = 0; j < i; ++j) {
                        row[j] = DstT{0};
                    }
                }
            }
        }

        template<TriangularMode Mode, typename SrcT, typename ScalarT, typename DstT>
        KEISAN_HOST_DEVICE inline void triangular_scale_to_dense_noalias(
            const SrcT* KEISAN_RESTRICT T,
            std::size_t n,
            std::size_t t_ld,
            ScalarT alpha,
            DstT* KEISAN_RESTRICT C,
            std::size_t c_ld
        ) noexcept {
            constexpr bool lower = triangular_mode_is_lower(Mode);
            constexpr bool unit = triangular_mode_is_unit(Mode);
            const DstT a = static_cast<DstT>(alpha);
            for (std::size_t i = 0; i < n; ++i) {
                const SrcT* t_row = T + i * t_ld;
                DstT* c_row = C + i * c_ld;
                if constexpr (lower) {
                    for (std::size_t j = 0; j < i; ++j) {
                        c_row[j] = a * static_cast<DstT>(t_row[j]);
                    }
                    c_row[i] = unit ? a : (a * static_cast<DstT>(t_row[i]));
                    for (std::size_t j = i + 1; j < n; ++j) {
                        c_row[j] = DstT{0};
                    }
                } else {
                    for (std::size_t j = 0; j < i; ++j) {
                        c_row[j] = DstT{0};
                    }
                    c_row[i] = unit ? a : (a * static_cast<DstT>(t_row[i]));
                    for (std::size_t j = i + 1; j < n; ++j) {
                        c_row[j] = a * static_cast<DstT>(t_row[j]);
                    }
                }
            }
        }

        template<TriangularMode Mode, typename ScalarT, typename DstT>
        KEISAN_HOST_DEVICE inline void triangular_scale_inplace_kernel(
            DstT* C,
            std::size_t n,
            std::size_t ld,
            ScalarT alpha
        ) noexcept {
            constexpr bool lower = triangular_mode_is_lower(Mode);
            const DstT a = static_cast<DstT>(alpha);
            for (std::size_t i = 0; i < n; ++i) {
                DstT* row = C + i * ld;
                if constexpr (lower) {
                    for (std::size_t j = 0; j <= i; ++j) {
                        row[j] = a * row[j];
                    }
                } else {
                    for (std::size_t j = i; j < n; ++j) {
                        row[j] = a * row[j];
                    }
                }
            }
        }

        template<TriangularMode SrcMode, TriangularOp Op, typename SrcT, typename DstT>
        KEISAN_HOST_DEVICE inline void triangular_copy_triangle_noalias(
            const SrcT* KEISAN_RESTRICT S,
            std::size_t n,
            std::size_t s_ld,
            DstT* KEISAN_RESTRICT D,
            std::size_t d_ld
        ) noexcept {
            constexpr bool lower = triangular_mode_is_lower(SrcMode);
            constexpr bool unit = triangular_mode_is_unit(SrcMode);
            for (std::size_t i = 0; i < n; ++i) {
                const SrcT* s_row = S + i * s_ld;
                if constexpr (Op == TriangularOp::None) {
                    DstT* d_row = D + i * d_ld;
                    if constexpr (lower) {
                        for (std::size_t j = 0; j < i; ++j) {
                            d_row[j] = static_cast<DstT>(s_row[j]);
                        }
                    } else {
                        for (std::size_t j = i + 1; j < n; ++j) {
                            d_row[j] = static_cast<DstT>(s_row[j]);
                        }
                    }
                    if constexpr (!unit) {
                        d_row[i] = static_cast<DstT>(s_row[i]);
                    }
                } else {
                    if constexpr (lower) {
                        for (std::size_t j = 0; j < i; ++j) {
                            D[j * d_ld + i] = static_cast<DstT>(triangular_apply_op<Op>(s_row[j]));
                        }
                    } else {
                        for (std::size_t j = i + 1; j < n; ++j) {
                            D[j * d_ld + i] = static_cast<DstT>(triangular_apply_op<Op>(s_row[j]));
                        }
                    }
                    if constexpr (!unit) {
                        D[i * d_ld + i] = static_cast<DstT>(triangular_apply_op<Op>(s_row[i]));
                    }
                }
            }
        }

        template<typename MatView, TriangularMode Mode,
                 typename OutT, std::size_t OutR, std::size_t OutC,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void triangular_to_dense_impl(
            TriangularView<MatView, Mode> tri,
            MatrixView<OutT, OutR, OutC> dst,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(dst.rows(), tri.dim(), "keisan: TriangularView to_dense rows mismatch");
            KEISAN_CHECK_SIZE_EQ(dst.cols(), tri.dim(), "keisan: TriangularView to_dense cols mismatch");
            if (tri.empty()) return;

            const std::size_t n = tri.dim();
            if constexpr (std::is_same_v<typename MatView::value_type, OutT>) {
                if (static_cast<const void*>(tri.data()) == static_cast<const void*>(dst.data()) &&
                    tri.row_stride() == dst.row_stride()) {
                    triangular_to_dense_inplace<Mode>(dst.data(), n, dst.row_stride());
                    return;
                }
            }

            std::size_t t_bytes = 0, c_bytes = 0, total = 0;
            if (triangular_byte_span_checked(n, tri.row_stride(), sizeof(typename MatView::value_type), t_bytes) !=
                    TriangularCheckStatus::ok ||
                !matrix_view_byte_span(dst, c_bytes) ||
                !checked_size_mul(n, n, total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TriangularView to_dense byte span overflow");
                return;
            }
            if (memory_ranges_overlap(tri.data(), t_bytes, dst.data(), c_bytes)) {
                with_overlap_scratch<OutT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: TriangularView to_dense aliasing scratch/buffer error",
                    [&](OutT* tmp) {
                        triangular_to_dense_noalias<Mode>(tri.data(), n, tri.row_stride(), tmp, n);
                    },
                    [&](const OutT* tmp) {
                        triangular_copy_contiguous_to_matrix_view(tmp, dst);
                    }
                );
                return;
            }
            triangular_to_dense_noalias<Mode>(tri.data(), n, tri.row_stride(), dst.data(), dst.row_stride());
        }

        template<typename MatView, TriangularMode Mode,
                 typename ScalarT,
                 typename OutT, std::size_t OutR, std::size_t OutC,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void triangular_scale_impl(
            TriangularView<MatView, Mode> tri,
            ScalarT alpha,
            MatrixView<OutT, OutR, OutC> dst,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(dst.rows(), tri.dim(), "keisan: triangular_scale rows mismatch");
            KEISAN_CHECK_SIZE_EQ(dst.cols(), tri.dim(), "keisan: triangular_scale cols mismatch");
            if (tri.empty()) return;

            const std::size_t n = tri.dim();
            if constexpr (!triangular_mode_is_unit(Mode) && std::is_same_v<typename MatView::value_type, OutT>) {
                if (static_cast<const void*>(tri.data()) == static_cast<const void*>(dst.data()) &&
                    tri.row_stride() == dst.row_stride()) {
                    triangular_scale_inplace_kernel<Mode>(dst.data(), n, dst.row_stride(), alpha);
                    triangular_to_dense_inplace<Mode>(dst.data(), n, dst.row_stride());
                    return;
                }
            }

            std::size_t t_bytes = 0, c_bytes = 0, total = 0;
            if (triangular_byte_span_checked(n, tri.row_stride(), sizeof(typename MatView::value_type), t_bytes) !=
                    TriangularCheckStatus::ok ||
                !matrix_view_byte_span(dst, c_bytes) ||
                !checked_size_mul(n, n, total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: triangular_scale byte span overflow");
                return;
            }
            if (memory_ranges_overlap(tri.data(), t_bytes, dst.data(), c_bytes)) {
                with_overlap_scratch<OutT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: triangular_scale aliasing scratch/buffer error",
                    [&](OutT* tmp) {
                        triangular_scale_to_dense_noalias<Mode>(tri.data(), n, tri.row_stride(), alpha, tmp, n);
                    },
                    [&](const OutT* tmp) {
                        triangular_copy_contiguous_to_matrix_view(tmp, dst);
                    }
                );
                return;
            }
            triangular_scale_to_dense_noalias<Mode>(tri.data(), n, tri.row_stride(), alpha, dst.data(), dst.row_stride());
        }

        template<TriangularOp Op, typename SrcMat, TriangularMode SrcMode,
                 typename DstMat, TriangularMode DstMode,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void triangular_copy_impl(
            TriangularView<SrcMat, SrcMode> src,
            TriangularView<DstMat, DstMode> dst,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(DstMode == effective_triangular_mode(SrcMode, Op),
                          "keisan: triangular_copy destination TriangularMode must match effective_triangular_mode(SrcMode, Op)");
            using DstT = typename DstMat::value_type;
            KEISAN_CHECK_SIZE_EQ(dst.dim(), src.dim(), "keisan: triangular_copy dimension mismatch");
            if (src.empty()) return;

            const std::size_t n = src.dim();
            if constexpr (Op == TriangularOp::None && std::is_same_v<typename SrcMat::value_type, DstT>) {
                if (static_cast<const void*>(src.data()) == static_cast<const void*>(dst.data()) &&
                    src.row_stride() == dst.row_stride()) {
                    return;
                }
            }

            std::size_t s_bytes = 0, d_bytes = 0, total = 0;
            if (triangular_byte_span_checked(n, src.row_stride(), sizeof(typename SrcMat::value_type), s_bytes) !=
                    TriangularCheckStatus::ok ||
                triangular_byte_span_checked(n, dst.row_stride(), sizeof(DstT), d_bytes) !=
                    TriangularCheckStatus::ok ||
                !checked_size_mul(n, n, total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: triangular_copy byte span overflow");
                return;
            }
            if (memory_ranges_overlap(src.data(), s_bytes, dst.data(), d_bytes)) {
                with_overlap_scratch<DstT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: triangular_copy aliasing scratch/buffer error",
                    [&](DstT* tmp) {
                        triangular_copy_triangle_noalias<SrcMode, Op>(src.data(), n, src.row_stride(), tmp, n);
                    },
                    [&](const DstT* tmp) {
                        // Commit strictly the destination triangle (never touch opposite triangle or unit diag).
                        triangular_copy_triangle_noalias<DstMode, TriangularOp::None>(tmp, n, n, dst.data(), dst.row_stride());
                    }
                );
                return;
            }
            triangular_copy_triangle_noalias<SrcMode, Op>(src.data(), n, src.row_stride(), dst.data(), dst.row_stride());
        }

        // ====================================================================
        // Dense triangular product kernels: op(T) * B and A * op(T)
        // ====================================================================

        template<TriangularMode Mode, TriangularOp Op, typename TT, typename BT, typename CT>
        KEISAN_HOST_DEVICE inline void triangular_mul_left_noalias(
            const TT* KEISAN_RESTRICT T,
            std::size_t n,
            std::size_t t_ld,
            const BT* KEISAN_RESTRICT B,
            std::size_t k,
            std::size_t b_ld,
            CT* KEISAN_RESTRICT C,
            std::size_t c_ld
        ) noexcept {
            constexpr bool lower = triangular_mode_is_lower(Mode);
            constexpr bool unit = triangular_mode_is_unit(Mode);

            if constexpr (Op == TriangularOp::None) {
                for (std::size_t i = 0; i < n; ++i) {
                    const TT* t_row = T + i * t_ld;
                    const BT* b_row_i = B + i * b_ld;
                    CT* c_row = C + i * c_ld;
                    if constexpr (unit) {
                        KEISAN_PRAGMA_SIMD
                        for (std::size_t c = 0; c < k; ++c) {
                            c_row[c] = static_cast<CT>(b_row_i[c]);
                        }
                    } else {
                        const CT diag = static_cast<CT>(t_row[i]);
                        KEISAN_PRAGMA_SIMD
                        for (std::size_t c = 0; c < k; ++c) {
                            c_row[c] = diag * static_cast<CT>(b_row_i[c]);
                        }
                    }
                    if constexpr (lower) {
                        for (std::size_t j = 0; j < i; ++j) {
                            const CT tij = static_cast<CT>(t_row[j]);
                            const BT* b_row_j = B + j * b_ld;
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t c = 0; c < k; ++c) {
                                c_row[c] += tij * static_cast<CT>(b_row_j[c]);
                            }
                        }
                    } else {
                        for (std::size_t j = i + 1; j < n; ++j) {
                            const CT tij = static_cast<CT>(t_row[j]);
                            const BT* b_row_j = B + j * b_ld;
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t c = 0; c < k; ++c) {
                                c_row[c] += tij * static_cast<CT>(b_row_j[c]);
                            }
                        }
                    }
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    const BT* b_row = B + i * b_ld;
                    CT* c_row = C + i * c_ld;
                    for (std::size_t c = 0; c < k; ++c) {
                        c_row[c] = unit ? static_cast<CT>(b_row[c]) : CT{0};
                    }
                }
                for (std::size_t i = 0; i < n; ++i) {
                    const TT* t_row = T + i * t_ld;
                    const BT* b_row_i = B + i * b_ld;
                    if constexpr (!unit) {
                        const CT diag = static_cast<CT>(triangular_apply_op<Op>(t_row[i]));
                        CT* c_row_i = C + i * c_ld;
                        KEISAN_PRAGMA_SIMD
                        for (std::size_t c = 0; c < k; ++c) {
                            c_row_i[c] += diag * static_cast<CT>(b_row_i[c]);
                        }
                    }
                    if constexpr (lower) {
                        for (std::size_t j = 0; j < i; ++j) {
                            const CT tij = static_cast<CT>(triangular_apply_op<Op>(t_row[j]));
                            CT* c_row_j = C + j * c_ld;
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t c = 0; c < k; ++c) {
                                c_row_j[c] += tij * static_cast<CT>(b_row_i[c]);
                            }
                        }
                    } else {
                        for (std::size_t j = i + 1; j < n; ++j) {
                            const CT tij = static_cast<CT>(triangular_apply_op<Op>(t_row[j]));
                            CT* c_row_j = C + j * c_ld;
                            KEISAN_PRAGMA_SIMD
                            for (std::size_t c = 0; c < k; ++c) {
                                c_row_j[c] += tij * static_cast<CT>(b_row_i[c]);
                            }
                        }
                    }
                }
            }
        }

        template<TriangularMode Mode, TriangularOp Op, typename AT, typename TT, typename CT>
        KEISAN_HOST_DEVICE inline void triangular_mul_right_noalias(
            const AT* KEISAN_RESTRICT A,
            std::size_t m,
            std::size_t n,
            std::size_t a_ld,
            const TT* KEISAN_RESTRICT T,
            std::size_t t_ld,
            CT* KEISAN_RESTRICT C,
            std::size_t c_ld
        ) noexcept {
            using ValT = std::remove_cv_t<TT>;
            constexpr bool lower = triangular_mode_is_lower(Mode);
            constexpr bool unit = triangular_mode_is_unit(Mode);
            constexpr bool use_simd_real =
                std::is_same_v<ValT, std::remove_cv_t<AT>> &&
                std::is_same_v<ValT, CT> &&
                simd::is_supported_v<ValT> &&
                !is_complex_v<ValT>;

            for (std::size_t r = 0; r < m; ++r) {
                const AT* a_row = A + r * a_ld;
                CT* c_row = C + r * c_ld;
                if constexpr (Op == TriangularOp::None) {
                    for (std::size_t i = 0; i < n; ++i) {
                        c_row[i] = unit ? static_cast<CT>(a_row[i]) : CT{0};
                    }
                    for (std::size_t i = 0; i < n; ++i) {
                        const TT* t_row = T + i * t_ld;
                        const CT ai = static_cast<CT>(a_row[i]);
                        if constexpr (!unit) {
                            c_row[i] += ai * static_cast<CT>(t_row[i]);
                        }
                        if constexpr (lower) {
                            if constexpr (use_simd_real) {
                                triangular_axpy_simd(ai, t_row, c_row, i);
                            } else {
                                for (std::size_t j = 0; j < i; ++j) {
                                    c_row[j] += ai * static_cast<CT>(t_row[j]);
                                }
                            }
                        } else {
                            const std::size_t off = i + 1;
                            const std::size_t tail = n - off;
                            if constexpr (use_simd_real) {
                                triangular_axpy_simd(ai, t_row + off, c_row + off, tail);
                            } else {
                                for (std::size_t j = off; j < n; ++j) {
                                    c_row[j] += ai * static_cast<CT>(t_row[j]);
                                }
                            }
                        }
                    }
                } else {
                    for (std::size_t j = 0; j < n; ++j) {
                        const TT* t_row = T + j * t_ld;
                        const CT init = unit
                            ? static_cast<CT>(a_row[j])
                            : static_cast<CT>(a_row[j]) * static_cast<CT>(triangular_apply_op<Op>(t_row[j]));
                        if constexpr (lower) {
                            if constexpr (use_simd_real) {
                                c_row[j] = triangular_dot_simd(t_row, a_row, j, init);
                            } else {
                                CT acc = init;
                                for (std::size_t i = 0; i < j; ++i) {
                                    acc += static_cast<CT>(a_row[i]) * static_cast<CT>(triangular_apply_op<Op>(t_row[i]));
                                }
                                c_row[j] = acc;
                            }
                        } else {
                            const std::size_t off = j + 1;
                            const std::size_t tail = n - off;
                            if constexpr (use_simd_real) {
                                c_row[j] = triangular_dot_simd(t_row + off, a_row + off, tail, init);
                            } else {
                                CT acc = init;
                                for (std::size_t i = off; i < n; ++i) {
                                    acc += static_cast<CT>(a_row[i]) * static_cast<CT>(triangular_apply_op<Op>(t_row[i]));
                                }
                                c_row[j] = acc;
                            }
                        }
                    }
                }
            }
        }

        template<TriangularOp Op, typename MatView, TriangularMode Mode,
                 typename BT, std::size_t BR, std::size_t BC,
                 typename CT, std::size_t CR, std::size_t CC,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void triangular_mul_left_impl(
            TriangularView<MatView, Mode> T,
            MatrixView<BT, BR, BC> B,
            MatrixView<CT, CR, CC> C,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(T.cols(), B.rows(), "keisan: triangular_product(op(T)*B) inner dim mismatch");
            KEISAN_CHECK_SIZE_EQ(C.rows(), T.rows(), "keisan: triangular_product(op(T)*B) output rows mismatch");
            KEISAN_CHECK_SIZE_EQ(C.cols(), B.cols(), "keisan: triangular_product(op(T)*B) output cols mismatch");
            if (C.empty()) return;

            const std::size_t n = T.dim();
            const std::size_t k = B.cols();
            std::size_t t_bytes = 0, b_bytes = 0, c_bytes = 0, total = 0;
            if (triangular_byte_span_checked(n, T.row_stride(), sizeof(typename MatView::value_type), t_bytes) !=
                    TriangularCheckStatus::ok ||
                !matrix_view_byte_span(B, b_bytes) ||
                !matrix_view_byte_span(C, c_bytes) ||
                !checked_size_mul(n, k, total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: triangular_product(op(T)*B) byte span overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(T.data(), t_bytes, C.data(), c_bytes) ||
                               memory_ranges_overlap(B.data(), b_bytes, C.data(), c_bytes);
            if (alias) {
                with_overlap_scratch<CT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: triangular_product(op(T)*B) aliasing scratch/buffer error",
                    [&](CT* tmp) {
                        triangular_mul_left_noalias<Mode, Op>(
                            T.data(), n, T.row_stride(), B.data(), k, B.row_stride(), tmp, k);
                    },
                    [&](const CT* tmp) {
                        triangular_copy_contiguous_to_matrix_view(tmp, C);
                    }
                );
                return;
            }
            triangular_mul_left_noalias<Mode, Op>(
                T.data(), n, T.row_stride(), B.data(), k, B.row_stride(), C.data(), C.row_stride());
        }

        template<TriangularOp Op, typename AT, std::size_t AR, std::size_t AC,
                 typename MatView, TriangularMode Mode,
                 typename CT, std::size_t CR, std::size_t CC,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void triangular_mul_right_impl(
            MatrixView<AT, AR, AC> A,
            TriangularView<MatView, Mode> T,
            MatrixView<CT, CR, CC> C,
            ScratchOrArena&& scratch_or_arena
        ) {
            KEISAN_CHECK_SIZE_EQ(A.cols(), T.rows(), "keisan: triangular_product(A*op(T)) inner dim mismatch");
            KEISAN_CHECK_SIZE_EQ(C.rows(), A.rows(), "keisan: triangular_product(A*op(T)) output rows mismatch");
            KEISAN_CHECK_SIZE_EQ(C.cols(), T.cols(), "keisan: triangular_product(A*op(T)) output cols mismatch");
            if (C.empty()) return;

            const std::size_t m = A.rows();
            const std::size_t n = T.dim();
            std::size_t a_bytes = 0, t_bytes = 0, c_bytes = 0, total = 0;
            if (!matrix_view_byte_span(A, a_bytes) ||
                triangular_byte_span_checked(n, T.row_stride(), sizeof(typename MatView::value_type), t_bytes) !=
                    TriangularCheckStatus::ok ||
                !matrix_view_byte_span(C, c_bytes) ||
                !checked_size_mul(m, n, total)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: triangular_product(A*op(T)) byte span overflow");
                return;
            }
            const bool alias = memory_ranges_overlap(A.data(), a_bytes, C.data(), c_bytes) ||
                               memory_ranges_overlap(T.data(), t_bytes, C.data(), c_bytes);
            if (alias) {
                with_overlap_scratch<CT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: triangular_product(A*op(T)) aliasing scratch/buffer error",
                    [&](CT* tmp) {
                        triangular_mul_right_noalias<Mode, Op>(
                            A.data(), m, n, A.row_stride(), T.data(), T.row_stride(), tmp, n);
                    },
                    [&](const CT* tmp) {
                        triangular_copy_contiguous_to_matrix_view(tmp, C);
                    }
                );
                return;
            }
            triangular_mul_right_noalias<Mode, Op>(
                A.data(), m, n, A.row_stride(), T.data(), T.row_stride(), C.data(), C.row_stride());
        }

    } // namespace detail

    // ============================================================================
    // TriangularView matvec overloads
    // ============================================================================

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    KEISAN_HOST_DEVICE inline void matvec(
        TriangularView<MatView, Mode> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        std::span<VecOutT> scratch = {}
    ) {
        detail::triangular_matvec_impl<Op>(matrix, input_vec, output_vec, scratch);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    inline void matvec(
        TriangularView<MatView, Mode> matrix,
        std::span<VecInT, InExt> input_vec,
        std::span<VecOutT, OutExt> output_vec,
        WorkspaceArena& arena
    ) {
        detail::triangular_matvec_impl<Op>(matrix, input_vec, output_vec, arena);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename VecInT, std::size_t InExt,
             typename OutDst>
        requires (detail::is_contiguous_vector_v<OutDst> &&
                  !std::is_const_v<typename std::remove_cvref_t<OutDst>::value_type>)
    KEISAN_HOST_DEVICE inline void matvec(
        TriangularView<MatView, Mode> matrix,
        std::span<VecInT, InExt> input_vec,
        NoAliasProxy<OutDst> output_vec
    ) {
        decltype(auto) target = output_vec.target();
        auto out_span = detail::as_mutable_span_view(target);
        KEISAN_CHECK_SIZE_EQ(input_vec.size(), matrix.dim(), "keisan: TriangularView matvec input size mismatch");
        KEISAN_CHECK_SIZE_EQ(out_span.size(), matrix.dim(), "keisan: TriangularView matvec output size mismatch");
        if (matrix.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        const std::size_t n = matrix.dim();
        std::size_t mat_bytes = 0, x_bytes = 0, y_bytes = 0;
        const bool ok =
            (detail::triangular_byte_span_checked(n, matrix.row_stride(), sizeof(typename MatView::value_type), mat_bytes) ==
             detail::TriangularCheckStatus::ok) &&
            detail::checked_size_mul(n, sizeof(VecInT), x_bytes) &&
            detail::checked_size_mul(n, sizeof(typename decltype(out_span)::value_type), y_bytes);
        assert(ok && "keisan: TriangularView matvec noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(out_span.data(), y_bytes, matrix.data(), mat_bytes);
        KEISAN_ASSERT_NO_ALIAS(out_span.data(), y_bytes, input_vec.data(), x_bytes);
#endif
        detail::triangular_matvec_noalias<Mode, Op>(
            matrix.data(), matrix.dim(), matrix.row_stride(), input_vec.data(), out_span.data());
    }

    // ============================================================================
    // triangular_solve overloads (returns StructuredSolveStatus)
    // ============================================================================

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus triangular_solve(
        TriangularView<MatView, Mode> matrix,
        std::span<VecInT, InExt> rhs,
        std::span<VecOutT, OutExt> out,
        std::span<VecOutT> scratch = {}
    ) {
        return detail::triangular_solve_impl<Op>(matrix, rhs, out, scratch);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename VecInT, std::size_t InExt,
             typename VecOutT, std::size_t OutExt>
        requires (!std::is_const_v<VecOutT>)
    [[nodiscard]] inline StructuredSolveStatus triangular_solve(
        TriangularView<MatView, Mode> matrix,
        std::span<VecInT, InExt> rhs,
        std::span<VecOutT, OutExt> out,
        WorkspaceArena& arena
    ) {
        return detail::triangular_solve_impl<Op>(matrix, rhs, out, arena);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename VecInT, std::size_t InExt,
             typename OutDst>
        requires (detail::is_contiguous_vector_v<OutDst> &&
                  !std::is_const_v<typename std::remove_cvref_t<OutDst>::value_type>)
    [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus triangular_solve(
        TriangularView<MatView, Mode> matrix,
        std::span<VecInT, InExt> rhs,
        NoAliasProxy<OutDst> out_proxy
    ) {
        decltype(auto) target = out_proxy.target();
        return detail::triangular_solve_noalias_impl<Op>(matrix, rhs, detail::as_mutable_span_view(target));
    }

    // ============================================================================
    // to_dense overloads for TriangularView
    // ============================================================================

    template<typename MatView, TriangularMode Mode,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void to_dense(
        TriangularView<MatView, Mode> tri,
        MatrixView<OutT, OutR, OutC> dst,
        std::span<OutT> scratch = {}
    ) {
        detail::triangular_to_dense_impl(tri, dst, scratch);
    }

    template<typename MatView, TriangularMode Mode,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    inline void to_dense(
        TriangularView<MatView, Mode> tri,
        MatrixView<OutT, OutR, OutC> dst,
        WorkspaceArena& arena
    ) {
        detail::triangular_to_dense_impl(tri, dst, arena);
    }

    template<typename MatView, TriangularMode Mode,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void to_dense(
        TriangularView<MatView, Mode> tri,
        NoAliasProxy<MatrixView<OutT, OutR, OutC>> dst_proxy
    ) {
        auto dst = dst_proxy.target();
        KEISAN_CHECK_SIZE_EQ(dst.rows(), tri.dim(), "keisan: TriangularView to_dense rows mismatch");
        KEISAN_CHECK_SIZE_EQ(dst.cols(), tri.dim(), "keisan: TriangularView to_dense cols mismatch");
        if (tri.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t t_bytes = 0, c_bytes = 0;
        const bool ok =
            (detail::triangular_byte_span_checked(tri.dim(), tri.row_stride(), sizeof(typename MatView::value_type), t_bytes) ==
             detail::TriangularCheckStatus::ok) &&
            detail::matrix_view_byte_span(dst, c_bytes);
        assert(ok && "keisan: TriangularView to_dense noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(dst.data(), c_bytes, tri.data(), t_bytes);
#endif
        detail::triangular_to_dense_noalias<Mode>(
            tri.data(), tri.dim(), tri.row_stride(), dst.data(), dst.row_stride());
    }

    // ============================================================================
    // triangular_copy overloads (copies strictly the referenced triangle)
    // ============================================================================

    template<TriangularOp Op = TriangularOp::None,
             typename SrcMat, TriangularMode SrcMode,
             typename DstMat, TriangularMode DstMode>
        requires (!std::is_const_v<typename DstMat::element_type>)
    KEISAN_HOST_DEVICE inline void triangular_copy(
        TriangularView<SrcMat, SrcMode> src,
        TriangularView<DstMat, DstMode> dst,
        std::span<typename DstMat::value_type> scratch = {}
    ) {
        detail::triangular_copy_impl<Op>(src, dst, scratch);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename SrcMat, TriangularMode SrcMode,
             typename DstMat, TriangularMode DstMode>
        requires (!std::is_const_v<typename DstMat::element_type>)
    inline void triangular_copy(
        TriangularView<SrcMat, SrcMode> src,
        TriangularView<DstMat, DstMode> dst,
        WorkspaceArena& arena
    ) {
        detail::triangular_copy_impl<Op>(src, dst, arena);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename SrcMat, TriangularMode SrcMode,
             typename DstMat, TriangularMode DstMode>
        requires (!std::is_const_v<typename DstMat::element_type>)
    KEISAN_HOST_DEVICE inline void triangular_copy(
        TriangularView<SrcMat, SrcMode> src,
        NoAliasProxy<TriangularView<DstMat, DstMode>> dst_proxy
    ) {
        static_assert(DstMode == detail::effective_triangular_mode(SrcMode, Op),
                      "keisan: triangular_copy destination TriangularMode must match effective_triangular_mode(SrcMode, Op)");
        auto dst = dst_proxy.target();
        KEISAN_CHECK_SIZE_EQ(dst.dim(), src.dim(), "keisan: triangular_copy dimension mismatch");
        if (src.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t s_bytes = 0, d_bytes = 0;
        const bool ok =
            (detail::triangular_byte_span_checked(src.dim(), src.row_stride(), sizeof(typename SrcMat::value_type), s_bytes) ==
             detail::TriangularCheckStatus::ok) &&
            (detail::triangular_byte_span_checked(dst.dim(), dst.row_stride(), sizeof(typename DstMat::value_type), d_bytes) ==
             detail::TriangularCheckStatus::ok);
        assert(ok && "keisan: triangular_copy noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(dst.data(), d_bytes, src.data(), s_bytes);
#endif
        detail::triangular_copy_triangle_noalias<SrcMode, Op>(
            src.data(), src.dim(), src.row_stride(), dst.data(), dst.row_stride());
    }

    // ============================================================================
    // triangular_scale overloads (materialized alpha*T and non-unit in-place)
    // ============================================================================

    template<typename MatView, TriangularMode Mode, typename ScalarT>
        requires (!std::is_const_v<typename MatView::element_type> &&
                  !detail::triangular_mode_is_unit(Mode))
    KEISAN_HOST_DEVICE inline void triangular_scale(
        TriangularView<MatView, Mode> tri,
        ScalarT alpha
    ) noexcept {
        if (tri.empty()) return;
        detail::triangular_scale_inplace_kernel<Mode>(tri.data(), tri.dim(), tri.row_stride(), alpha);
    }

    template<typename MatView, TriangularMode Mode,
             typename ScalarT,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void triangular_scale(
        TriangularView<MatView, Mode> tri,
        ScalarT alpha,
        MatrixView<OutT, OutR, OutC> dst,
        std::span<OutT> scratch = {}
    ) {
        detail::triangular_scale_impl(tri, alpha, dst, scratch);
    }

    template<typename MatView, TriangularMode Mode,
             typename ScalarT,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    inline void triangular_scale(
        TriangularView<MatView, Mode> tri,
        ScalarT alpha,
        MatrixView<OutT, OutR, OutC> dst,
        WorkspaceArena& arena
    ) {
        detail::triangular_scale_impl(tri, alpha, dst, arena);
    }

    template<typename MatView, TriangularMode Mode,
             typename ScalarT,
             typename OutT, std::size_t OutR, std::size_t OutC>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void triangular_scale(
        TriangularView<MatView, Mode> tri,
        ScalarT alpha,
        NoAliasProxy<MatrixView<OutT, OutR, OutC>> dst_proxy
    ) {
        auto dst = dst_proxy.target();
        KEISAN_CHECK_SIZE_EQ(dst.rows(), tri.dim(), "keisan: triangular_scale rows mismatch");
        KEISAN_CHECK_SIZE_EQ(dst.cols(), tri.dim(), "keisan: triangular_scale cols mismatch");
        if (tri.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t t_bytes = 0, c_bytes = 0;
        const bool ok =
            (detail::triangular_byte_span_checked(tri.dim(), tri.row_stride(), sizeof(typename MatView::value_type), t_bytes) ==
             detail::TriangularCheckStatus::ok) &&
            detail::matrix_view_byte_span(dst, c_bytes);
        assert(ok && "keisan: triangular_scale noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(dst.data(), c_bytes, tri.data(), t_bytes);
#endif
        detail::triangular_scale_to_dense_noalias<Mode>(
            tri.data(), tri.dim(), tri.row_stride(), alpha, dst.data(), dst.row_stride());
    }

    // ============================================================================
    // triangular_product overloads: op(T) * B -> C and A * op(T) -> C
    // ============================================================================

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename BT, std::size_t BR, std::size_t BC,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    KEISAN_HOST_DEVICE inline void triangular_product(
        TriangularView<MatView, Mode> T,
        MatrixView<BT, BR, BC> B,
        MatrixView<CT, CR, CC> C,
        std::span<CT> scratch = {}
    ) {
        detail::triangular_mul_left_impl<Op>(T, B, C, scratch);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename BT, std::size_t BR, std::size_t BC,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    inline void triangular_product(
        TriangularView<MatView, Mode> T,
        MatrixView<BT, BR, BC> B,
        MatrixView<CT, CR, CC> C,
        WorkspaceArena& arena
    ) {
        detail::triangular_mul_left_impl<Op>(T, B, C, arena);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename MatView, TriangularMode Mode,
             typename BT, std::size_t BR, std::size_t BC,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    KEISAN_HOST_DEVICE inline void triangular_product(
        TriangularView<MatView, Mode> T,
        MatrixView<BT, BR, BC> B,
        NoAliasProxy<MatrixView<CT, CR, CC>> C_proxy
    ) {
        auto C = C_proxy.target();
        KEISAN_CHECK_SIZE_EQ(T.cols(), B.rows(), "keisan: triangular_product(op(T)*B) inner dim mismatch");
        KEISAN_CHECK_SIZE_EQ(C.rows(), T.rows(), "keisan: triangular_product(op(T)*B) output rows mismatch");
        KEISAN_CHECK_SIZE_EQ(C.cols(), B.cols(), "keisan: triangular_product(op(T)*B) output cols mismatch");
        if (C.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t t_bytes = 0, b_bytes = 0, c_bytes = 0;
        const bool ok =
            (detail::triangular_byte_span_checked(T.dim(), T.row_stride(), sizeof(typename MatView::value_type), t_bytes) ==
             detail::TriangularCheckStatus::ok) &&
            detail::matrix_view_byte_span(B, b_bytes) &&
            detail::matrix_view_byte_span(C, c_bytes);
        assert(ok && "keisan: triangular_product(op(T)*B) noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, T.data(), t_bytes);
        KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, B.data(), b_bytes);
#endif
        detail::triangular_mul_left_noalias<Mode, Op>(
            T.data(), T.dim(), T.row_stride(), B.data(), B.cols(), B.row_stride(), C.data(), C.row_stride());
    }

    template<TriangularOp Op = TriangularOp::None,
             typename AT, std::size_t AR, std::size_t AC,
             typename MatView, TriangularMode Mode,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    KEISAN_HOST_DEVICE inline void triangular_product(
        MatrixView<AT, AR, AC> A,
        TriangularView<MatView, Mode> T,
        MatrixView<CT, CR, CC> C,
        std::span<CT> scratch = {}
    ) {
        detail::triangular_mul_right_impl<Op>(A, T, C, scratch);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename AT, std::size_t AR, std::size_t AC,
             typename MatView, TriangularMode Mode,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    inline void triangular_product(
        MatrixView<AT, AR, AC> A,
        TriangularView<MatView, Mode> T,
        MatrixView<CT, CR, CC> C,
        WorkspaceArena& arena
    ) {
        detail::triangular_mul_right_impl<Op>(A, T, C, arena);
    }

    template<TriangularOp Op = TriangularOp::None,
             typename AT, std::size_t AR, std::size_t AC,
             typename MatView, TriangularMode Mode,
             typename CT, std::size_t CR, std::size_t CC>
        requires (!std::is_const_v<CT>)
    KEISAN_HOST_DEVICE inline void triangular_product(
        MatrixView<AT, AR, AC> A,
        TriangularView<MatView, Mode> T,
        NoAliasProxy<MatrixView<CT, CR, CC>> C_proxy
    ) {
        auto C = C_proxy.target();
        KEISAN_CHECK_SIZE_EQ(A.cols(), T.rows(), "keisan: triangular_product(A*op(T)) inner dim mismatch");
        KEISAN_CHECK_SIZE_EQ(C.rows(), A.rows(), "keisan: triangular_product(A*op(T)) output rows mismatch");
        KEISAN_CHECK_SIZE_EQ(C.cols(), T.cols(), "keisan: triangular_product(A*op(T)) output cols mismatch");
        if (C.empty()) return;
#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
        std::size_t a_bytes = 0, t_bytes = 0, c_bytes = 0;
        const bool ok =
            detail::matrix_view_byte_span(A, a_bytes) &&
            (detail::triangular_byte_span_checked(T.dim(), T.row_stride(), sizeof(typename MatView::value_type), t_bytes) ==
             detail::TriangularCheckStatus::ok) &&
            detail::matrix_view_byte_span(C, c_bytes);
        assert(ok && "keisan: triangular_product(A*op(T)) noalias byte span overflow");
        KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, A.data(), a_bytes);
        KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, T.data(), t_bytes);
#endif
        detail::triangular_mul_right_noalias<Mode, Op>(
            A.data(), A.rows(), T.dim(), A.row_stride(), T.data(), T.row_stride(), C.data(), C.row_stride());
    }

    namespace detail {

        template<typename MatView, TriangularMode Mode>
        struct is_noalias_view_target<TriangularView<MatView, Mode>>
            : std::bool_constant<!std::is_const_v<typename MatView::element_type>> {};

    } // namespace detail

} // namespace keisan
