#pragma once

// keisan/views/diagonal_view.hpp - Dense-backed non-owning DiagonalView<T, Extent>

#include "matrix_view.hpp"
#include "structured_status.hpp"

#include <vector>

namespace keisan {

    namespace detail {

        // Pure noexcept, zero-malloc leaf kernel validating DiagonalView construction invariants.
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr ViewCheckStatus check_diagonal_bounds(
            std::size_t size,
            std::size_t stride,
            const void* data,
            std::size_t static_extent = std::dynamic_extent
        ) noexcept {
            if (static_extent != std::dynamic_extent && size != static_extent) {
                return ViewCheckStatus::shape_mismatch;
            }
            if (size == 0) {
                return ViewCheckStatus::ok;
            }
            if (data == nullptr) {
                return ViewCheckStatus::null_pointer;
            }
            if (stride == 0) {
                return ViewCheckStatus::invalid_stride;
            }
            if (size > std::numeric_limits<std::size_t>::max() / stride) {
                return ViewCheckStatus::overflow;
            }
            return ViewCheckStatus::ok;
        }

        // Pure noexcept, zero-malloc leaf kernel computing DiagonalView byte span for aliasing checks.
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE constexpr ViewCheckStatus compute_diagonal_byte_span_checked(
            std::size_t size,
            std::size_t stride,
            std::size_t elem_size,
            std::size_t& out_bytes
        ) noexcept {
            if (size == 0) {
                out_bytes = 0;
                return ViewCheckStatus::ok;
            }
            if (stride == 0) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewCheckStatus::invalid_stride;
            }
            if (!strided_span_byte_size_checked(size, stride, elem_size, out_bytes)) {
                out_bytes = std::numeric_limits<std::size_t>::max();
                return ViewCheckStatus::overflow;
            }
            return ViewCheckStatus::ok;
        }

        KEISAN_HOST_DEVICE_INLINE void throw_on_diagonal_check_status(ViewCheckStatus st) {
#if !defined(KEISAN_NO_CHECKS)
            switch (st) {
                case ViewCheckStatus::ok:
                    return;
                case ViewCheckStatus::overflow:
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: DiagonalView extent overflow");
                    return;
                case ViewCheckStatus::null_pointer:
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: DiagonalView null data pointer for non-empty diagonal");
                    return;
                case ViewCheckStatus::invalid_stride:
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: DiagonalView stride must be > 0 when size > 0");
                    return;
                case ViewCheckStatus::shape_mismatch:
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: DiagonalView dynamic size must match static extent");
                    return;
                default:
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: DiagonalView invalid arguments");
                    return;
            }
#else
            (void)st;
#endif
        }

    } // namespace detail

    // ============================================================================
    // DiagonalView<T, Extent>
    // ============================================================================

    template<typename T, std::size_t Extent = std::dynamic_extent>
    class DiagonalView {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;
        using reference = T&;
        using const_reference = const T&;
        using pointer = T*;
        using const_pointer = const T*;

        static constexpr std::size_t static_extent = Extent;
        static constexpr bool has_static_extent = (Extent != std::dynamic_extent);

        constexpr DiagonalView() noexcept = default;

        constexpr explicit DiagonalView(T* data)
            requires (has_static_extent)
            : data_(data), size_(Extent), stride_(1) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(Extent, 1, data, Extent));
#endif
        }

        constexpr DiagonalView(T* data, std::size_t size, std::size_t stride = 1)
            : data_(data), size_(size), stride_(stride) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(size, stride, data, Extent));
#endif
        }

        template<std::size_t N>
            requires (Extent == std::dynamic_extent || N == std::dynamic_extent || N == Extent)
        constexpr DiagonalView(std::span<T, N> diag)
            : data_(diag.data()), size_(diag.size()), stride_(1) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(diag.size(), 1, diag.data(), Extent));
#endif
        }

        template<typename U, std::size_t N>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U> &&
                      (Extent == std::dynamic_extent || N == std::dynamic_extent || N == Extent))
        constexpr DiagonalView(std::span<U, N> diag)
            : data_(diag.data()), size_(diag.size()), stride_(1) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(diag.size(), 1, diag.data(), Extent));
#endif
        }

        constexpr DiagonalView(StridedSpan<T> diag)
            : data_(diag.data()), size_(diag.size()), stride_(diag.stride()) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(diag.size(), diag.stride(), diag.data(), Extent));
#endif
        }

        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr DiagonalView(StridedSpan<U> diag)
            : data_(diag.data()), size_(diag.size()), stride_(diag.stride()) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(diag.size(), diag.stride(), diag.data(), Extent));
#endif
        }

        template<typename Alloc>
        constexpr DiagonalView(std::vector<value_type, Alloc>& diag)
            : data_(diag.data()), size_(diag.size()), stride_(1) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(diag.size(), 1, diag.data(), Extent));
#endif
        }

        template<typename Alloc>
            requires (std::is_const_v<T>)
        constexpr DiagonalView(const std::vector<value_type, Alloc>& diag)
            : data_(diag.data()), size_(diag.size()), stride_(1) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(diag.size(), 1, diag.data(), Extent));
#endif
        }

        template<typename Alloc>
        DiagonalView(std::vector<value_type, Alloc>&&) = delete;

        template<typename Alloc>
        DiagonalView(const std::vector<value_type, Alloc>&&) = delete;

        template<std::size_t N>
            requires (Extent == std::dynamic_extent || N == Extent)
        constexpr DiagonalView(std::array<value_type, N>& diag)
            : data_(diag.data()), size_(N), stride_(1) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(N, 1, diag.data(), Extent));
#endif
        }

        template<std::size_t N>
            requires (std::is_const_v<T> && (Extent == std::dynamic_extent || N == Extent))
        constexpr DiagonalView(const std::array<value_type, N>& diag)
            : data_(diag.data()), size_(N), stride_(1) {
#if !defined(KEISAN_NO_CHECKS)
            detail::throw_on_diagonal_check_status(
                detail::check_diagonal_bounds(N, 1, diag.data(), Extent));
#endif
        }

        template<std::size_t N>
        DiagonalView(std::array<value_type, N>&&) = delete;

        template<std::size_t N>
        DiagonalView(const std::array<value_type, N>&&) = delete;

        // Implicit conversion for const qualification and static -> dynamic extent.
        template<typename U, std::size_t OtherExtent>
            requires (
                (std::is_same_v<T, U> || (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)) &&
                !(std::is_same_v<T, U> && Extent == OtherExtent) &&
                (Extent == std::dynamic_extent || Extent == OtherExtent)
            )
        constexpr DiagonalView(const DiagonalView<U, OtherExtent>& other) noexcept
            : data_(other.data()), size_(other.size()), stride_(other.stride()) {}

        [[nodiscard]] constexpr pointer data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept {
            if constexpr (Extent != std::dynamic_extent) return Extent;
            else return size_;
        }
        [[nodiscard]] constexpr std::size_t rows() const noexcept { return size(); }
        [[nodiscard]] constexpr std::size_t cols() const noexcept { return size(); }
        [[nodiscard]] constexpr std::size_t stride() const noexcept { return stride_; }
        [[nodiscard]] constexpr bool empty() const noexcept { return size() == 0; }
        [[nodiscard]] constexpr bool is_contiguous() const noexcept {
            return size() <= 1 || stride_ == 1;
        }

        [[nodiscard]] constexpr reference operator()(std::size_t i) const noexcept {
            assert(i < size() && "keisan: DiagonalView index out of bounds");
            return data_[i * stride_];
        }

        [[nodiscard]] constexpr reference operator[](std::size_t i) const noexcept {
            assert(i < size() && "keisan: DiagonalView index out of bounds");
            return data_[i * stride_];
        }

        [[nodiscard]] constexpr StridedSpan<T> strided_span() const noexcept {
            return StridedSpan<T>(data_, size(), stride_);
        }

        [[nodiscard]] constexpr std::span<T, Extent> span() const {
#if !defined(KEISAN_NO_CHECKS)
            if (!is_contiguous()) {
                KEISAN_THROW_OR_ABORT(std::logic_error, "keisan: DiagonalView::span() requires contiguous (unit-stride) storage");
            }
#endif
            if constexpr (has_static_extent) {
                return std::span<T, Extent>(data_, Extent);
            } else {
                return std::span<T>(data_, size());
            }
        }

    private:
        T* data_ = nullptr;
        std::size_t size_ = (Extent != std::dynamic_extent) ? Extent : 0;
        std::size_t stride_ = 1;
    };

    // ============================================================================
    // DiagonalView operation helpers (pure leaf kernels & SIMD fast paths)
    // ============================================================================

    namespace detail {

        template<typename Dst>
        KEISAN_HOST_DEVICE_INLINE constexpr auto diagonal_as_mutable_span(Dst& dst) noexcept {
            using Clean = std::remove_cvref_t<Dst>;
            if constexpr (is_std_span_v<Clean>) {
                return dst;
            } else if constexpr (is_std_array_v<Clean>) {
                return std::span<typename Clean::value_type, std::tuple_size_v<Clean>>(dst);
            } else {
                return std::span<typename Clean::value_type>(dst.data(), dst.size());
            }
        }

        template<typename T, std::size_t Extent>
        KEISAN_HOST_DEVICE_INLINE bool diagonal_view_byte_span(
            DiagonalView<T, Extent> diag,
            std::size_t& out_bytes
        ) noexcept {
            return compute_diagonal_byte_span_checked(
                       diag.size(), diag.stride(), sizeof(T), out_bytes) == ViewCheckStatus::ok;
        }

        template<typename T, std::size_t Rows, std::size_t Cols>
        KEISAN_HOST_DEVICE_INLINE bool diagonal_matrix_byte_span(
            MatrixView<T, Rows, Cols> mat,
            std::size_t& out_bytes
        ) noexcept {
            return view_byte_span_2d_checked(
                       mat.rows(), mat.cols(), mat.row_stride(), sizeof(T), out_bytes) == ViewSpanStatus::ok;
        }

        template<typename A, typename B>
        KEISAN_HOST_DEVICE_INLINE bool is_exact_same_elementwise(
            const A* a, std::size_t a_stride,
            const B* b, std::size_t b_stride
        ) noexcept {
            if constexpr (!std::is_same_v<std::remove_cv_t<A>, std::remove_cv_t<B>>) {
                (void)a; (void)a_stride; (void)b; (void)b_stride;
                return false;
            } else {
                return static_cast<const void*>(a) == static_cast<const void*>(b) &&
                       a_stride == b_stride;
            }
        }

        // Scalar reference kernel for contiguous diagonal matvec (used as fallback and Alive2 baseline).
        template<typename DiagT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE_INLINE void diagonal_matvec_scalar_kernel(
            const DiagT* d,
            std::size_t d_stride,
            const InT* x,
            OutT* y,
            std::size_t n
        ) noexcept {
            for (std::size_t i = 0; i < n; ++i) {
                y[i] = static_cast<OutT>(d[i * d_stride]) * static_cast<OutT>(x[i]);
            }
        }

        // SIMD fast-path kernel for disjoint contiguous same-type diagonal matvec.
        template<typename T>
#if defined(__GNUC__) && !defined(__clang__) && !defined(__SYCL_DEVICE_ONLY__)
        // Keep out-of-line on GCC so std::simd store paths are not cloned into small
        // fixed-size std::array callers under -O3 -Werror=array-bounds.
        KEISAN_NOINLINE
#endif
        KEISAN_HOST_DEVICE inline void diagonal_matvec_simd_noalias_kernel(
            const T* KEISAN_RESTRICT d,
            const T* KEISAN_RESTRICT x,
            T* KEISAN_RESTRICT y,
            std::size_t n
        ) noexcept {
            std::size_t i = 0;
#if !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                for (; i + W <= n; i += W) {
                    const V vd = V::loadu(d + i);
                    const V vx = V::loadu(x + i);
                    (vd * vx).storeu(y + i);
                }
            }
#endif
            for (; i < n; ++i) {
                y[i] = d[i] * x[i];
            }
        }

        template<typename DiagT, std::size_t Extent,
                 typename InT, std::size_t InExt,
                 typename OutT, std::size_t OutExt,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void diagonal_matvec_impl(
            DiagonalView<DiagT, Extent> diag,
            std::span<InT, InExt> x,
            std::span<OutT, OutExt> y,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(Extent == std::dynamic_extent || InExt == std::dynamic_extent || Extent == InExt,
                          "keisan: DiagonalView matvec static input extent mismatch");
            static_assert(Extent == std::dynamic_extent || OutExt == std::dynamic_extent || Extent == OutExt,
                          "keisan: DiagonalView matvec static output extent mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), diag.size(), "keisan: DiagonalView matvec input size mismatch");
            KEISAN_CHECK_SIZE_EQ(y.size(), diag.size(), "keisan: DiagonalView matvec output size mismatch");
            const std::size_t n = diag.size();
            if (n == 0) return;

            std::size_t d_bytes = 0;
            std::size_t x_bytes = 0;
            std::size_t y_bytes = 0;
            if (!diagonal_view_byte_span(diag, d_bytes) ||
                !checked_size_mul(n, sizeof(InT), x_bytes) ||
                !checked_size_mul(n, sizeof(OutT), y_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: DiagonalView matvec operand byte size overflow");
                return;
            }

            const DiagT* d_ptr = diag.data();
            const std::size_t d_stride = diag.stride();
            const InT* x_ptr = x.data();
            OutT* y_ptr = y.data();

            const bool overlap_x = memory_ranges_overlap(x_ptr, x_bytes, y_ptr, y_bytes);
            const bool overlap_d = memory_ranges_overlap(d_ptr, d_bytes, y_ptr, y_bytes);
            const bool unsafe_x = overlap_x && !is_exact_same_elementwise(y_ptr, 1, x_ptr, 1);
            const bool unsafe_d = overlap_d && !is_exact_same_elementwise(y_ptr, 1, d_ptr, d_stride);

            if (unsafe_x || unsafe_d) {
                with_overlap_scratch<OutT, 256>(
                    n,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: DiagonalView matvec aliasing scratch/buffer error",
                    [&](OutT* tmp) noexcept {
                        if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                                      std::is_same_v<std::remove_cv_t<InT>, OutT>) {
                            if (d_stride == 1) {
                                diagonal_matvec_simd_noalias_kernel(d_ptr, x_ptr, tmp, n);
                                return;
                            }
                        }
                        diagonal_matvec_scalar_kernel(d_ptr, d_stride, x_ptr, tmp, n);
                    },
                    [&](const OutT* tmp) noexcept {
                        for (std::size_t i = 0; i < n; ++i) {
                            y_ptr[i] = tmp[i];
                        }
                    }
                );
                return;
            }

            if (!overlap_x && !overlap_d) {
                if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                              std::is_same_v<std::remove_cv_t<InT>, OutT>) {
                    if (d_stride == 1) {
                        diagonal_matvec_simd_noalias_kernel(d_ptr, x_ptr, y_ptr, n);
                        return;
                    }
                }
            }
            diagonal_matvec_scalar_kernel(d_ptr, d_stride, x_ptr, y_ptr, n);
        }

        template<typename DiagT, std::size_t Extent,
                 typename InT, std::size_t InExt,
                 typename OutT, std::size_t OutExt>
        KEISAN_HOST_DEVICE inline void diagonal_matvec_noalias_impl(
            DiagonalView<DiagT, Extent> diag,
            std::span<InT, InExt> x,
            std::span<OutT, OutExt> y
        ) {
            static_assert(Extent == std::dynamic_extent || InExt == std::dynamic_extent || Extent == InExt,
                          "keisan: DiagonalView matvec static input extent mismatch");
            static_assert(Extent == std::dynamic_extent || OutExt == std::dynamic_extent || Extent == OutExt,
                          "keisan: DiagonalView matvec static output extent mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), diag.size(), "keisan: DiagonalView matvec input size mismatch");
            KEISAN_CHECK_SIZE_EQ(y.size(), diag.size(), "keisan: DiagonalView matvec output size mismatch");
            const std::size_t n = diag.size();
            if (n == 0) return;

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t d_bytes = 0;
            std::size_t x_bytes = 0;
            std::size_t y_bytes = 0;
            const bool ok = diagonal_view_byte_span(diag, d_bytes) &&
                            checked_size_mul(n, sizeof(InT), x_bytes) &&
                            checked_size_mul(n, sizeof(OutT), y_bytes);
            assert(ok && "keisan: DiagonalView matvec byte size overflow");
            KEISAN_ASSERT_NO_ALIAS(y.data(), y_bytes, x.data(), x_bytes);
            KEISAN_ASSERT_NO_ALIAS(y.data(), y_bytes, diag.data(), d_bytes);
#endif

            if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                          std::is_same_v<std::remove_cv_t<InT>, OutT>) {
                if (diag.stride() == 1) {
                    diagonal_matvec_simd_noalias_kernel(diag.data(), x.data(), y.data(), n);
                    return;
                }
            }
            diagonal_matvec_scalar_kernel(diag.data(), diag.stride(), x.data(), y.data(), n);
        }

        template<typename DiagT, typename InT, typename OutT>
        [[nodiscard]] KEISAN_HOST_DEVICE_INLINE StructuredSolveStatus diagonal_solve_validate_and_stage(
            const DiagT* d_ptr,
            std::size_t d_stride,
            const InT* b_ptr,
            OutT* tmp,
            std::size_t n
        ) noexcept {
            StructuredSolveStatus status = StructuredSolveStatus::ok;
            for (std::size_t i = 0; i < n; ++i) {
                const auto d_val = d_ptr[i * d_stride];
                const auto b_val = b_ptr[i];
                const StructuredSolveStatus p_st = classify_pivot_status(d_val);
                const StructuredSolveStatus r_st = classify_rhs_status(b_val);
                status = combine_structured_solve_status(status, combine_structured_solve_status(p_st, r_st));
                if (status == StructuredSolveStatus::non_finite) {
                    return status;
                }
                if (p_st == StructuredSolveStatus::ok && r_st == StructuredSolveStatus::ok) {
                    const OutT q = static_cast<OutT>(b_val) / static_cast<OutT>(d_val);
                    if (!is_scalar_finite(q)) {
                        return StructuredSolveStatus::non_finite;
                    }
                    if (tmp != nullptr) {
                        tmp[i] = q;
                    }
                }
            }
            return status;
        }

        template<typename DiagT, typename InT, typename OutT>
        KEISAN_HOST_DEVICE_INLINE void diagonal_solve_commit_unchecked(
            const DiagT* d_ptr,
            std::size_t d_stride,
            const InT* b_ptr,
            OutT* x_ptr,
            std::size_t n
        ) noexcept {
            for (std::size_t i = 0; i < n; ++i) {
                x_ptr[i] = static_cast<OutT>(b_ptr[i]) / static_cast<OutT>(d_ptr[i * d_stride]);
            }
        }

        template<typename DiagT, std::size_t Extent,
                 typename InT, std::size_t InExt,
                 typename OutT, std::size_t OutExt,
                 typename ScratchOrArena>
        [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus diagonal_solve_impl(
            DiagonalView<DiagT, Extent> diag,
            std::span<InT, InExt> b,
            std::span<OutT, OutExt> x,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(is_floating_or_complex_v<OutT>,
                          "keisan: diagonal_solve requires floating-point or std::complex output type");
            static_assert(Extent == std::dynamic_extent || InExt == std::dynamic_extent || Extent == InExt,
                          "keisan: diagonal_solve static RHS extent mismatch");
            static_assert(Extent == std::dynamic_extent || OutExt == std::dynamic_extent || Extent == OutExt,
                          "keisan: diagonal_solve static output extent mismatch");
            KEISAN_CHECK_SIZE_EQ(b.size(), diag.size(), "keisan: diagonal_solve RHS size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), diag.size(), "keisan: diagonal_solve output size mismatch");
            const std::size_t n = diag.size();
            if (n == 0) {
                return StructuredSolveStatus::ok;
            }

            std::size_t d_bytes = 0;
            std::size_t b_bytes = 0;
            std::size_t x_bytes = 0;
            if (!diagonal_view_byte_span(diag, d_bytes) ||
                !checked_size_mul(n, sizeof(InT), b_bytes) ||
                !checked_size_mul(n, sizeof(OutT), x_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: diagonal_solve operand byte size overflow");
                return StructuredSolveStatus::non_finite;
            }

            const DiagT* d_ptr = diag.data();
            const std::size_t d_stride = diag.stride();
            const InT* b_ptr = b.data();
            OutT* x_ptr = x.data();

            const bool overlap_b = memory_ranges_overlap(b_ptr, b_bytes, x_ptr, x_bytes);
            const bool overlap_d = memory_ranges_overlap(d_ptr, d_bytes, x_ptr, x_bytes);
            const bool unsafe_b = overlap_b && !is_exact_same_elementwise(x_ptr, 1, b_ptr, 1);
            const bool unsafe_d = overlap_d && !is_exact_same_elementwise(x_ptr, 1, d_ptr, d_stride);

            if (unsafe_b || unsafe_d) {
                StructuredSolveStatus status = StructuredSolveStatus::ok;
                with_overlap_scratch<OutT, 256>(
                    n,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: diagonal_solve aliasing scratch/buffer error",
                    [&](OutT* tmp) noexcept {
                        status = diagonal_solve_validate_and_stage(d_ptr, d_stride, b_ptr, tmp, n);
                    },
                    [&](const OutT* tmp) noexcept {
                        if (can_commit_structured_solve(status)) {
                            for (std::size_t i = 0; i < n; ++i) {
                                x_ptr[i] = tmp[i];
                            }
                        }
                    }
                );
                return status;
            }

            constexpr std::size_t kStackCap = 256;
            if (n <= kStackCap) {
                OutT local_buf[kStackCap];
                const StructuredSolveStatus status =
                    diagonal_solve_validate_and_stage(d_ptr, d_stride, b_ptr, local_buf, n);
                if (can_commit_structured_solve(status)) {
                    for (std::size_t i = 0; i < n; ++i) {
                        x_ptr[i] = local_buf[i];
                    }
                }
                return status;
            }

            const StructuredSolveStatus status =
                diagonal_solve_validate_and_stage<DiagT, InT, OutT>(d_ptr, d_stride, b_ptr, nullptr, n);
            if (can_commit_structured_solve(status)) {
                diagonal_solve_commit_unchecked(d_ptr, d_stride, b_ptr, x_ptr, n);
            }
            return status;
        }

        template<typename DiagT, std::size_t Extent,
                 typename InT, std::size_t InExt,
                 typename OutT, std::size_t OutExt>
        [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus diagonal_solve_noalias_impl(
            DiagonalView<DiagT, Extent> diag,
            std::span<InT, InExt> b,
            std::span<OutT, OutExt> x
        ) {
            static_assert(is_floating_or_complex_v<OutT>,
                          "keisan: diagonal_solve requires floating-point or std::complex output type");
            static_assert(Extent == std::dynamic_extent || InExt == std::dynamic_extent || Extent == InExt,
                          "keisan: diagonal_solve static RHS extent mismatch");
            static_assert(Extent == std::dynamic_extent || OutExt == std::dynamic_extent || Extent == OutExt,
                          "keisan: diagonal_solve static output extent mismatch");
            KEISAN_CHECK_SIZE_EQ(b.size(), diag.size(), "keisan: diagonal_solve RHS size mismatch");
            KEISAN_CHECK_SIZE_EQ(x.size(), diag.size(), "keisan: diagonal_solve output size mismatch");
            const std::size_t n = diag.size();
            if (n == 0) {
                return StructuredSolveStatus::ok;
            }

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t d_bytes = 0;
            std::size_t b_bytes = 0;
            std::size_t x_bytes = 0;
            const bool ok = diagonal_view_byte_span(diag, d_bytes) &&
                            checked_size_mul(n, sizeof(InT), b_bytes) &&
                            checked_size_mul(n, sizeof(OutT), x_bytes);
            assert(ok && "keisan: diagonal_solve byte size overflow");
            KEISAN_ASSERT_NO_ALIAS(x.data(), x_bytes, b.data(), b_bytes);
            KEISAN_ASSERT_NO_ALIAS(x.data(), x_bytes, diag.data(), d_bytes);
#endif

            constexpr std::size_t kStackCap = 256;
            if (n <= kStackCap) {
                OutT local_buf[kStackCap];
                const StructuredSolveStatus status =
                    diagonal_solve_validate_and_stage(diag.data(), diag.stride(), b.data(), local_buf, n);
                if (can_commit_structured_solve(status)) {
                    OutT* x_ptr = x.data();
                    for (std::size_t i = 0; i < n; ++i) {
                        x_ptr[i] = local_buf[i];
                    }
                }
                return status;
            }

            const StructuredSolveStatus status =
                diagonal_solve_validate_and_stage<DiagT, InT, OutT>(
                    diag.data(), diag.stride(), b.data(), nullptr, n);
            if (can_commit_structured_solve(status)) {
                diagonal_solve_commit_unchecked(diag.data(), diag.stride(), b.data(), x.data(), n);
            }
            return status;
        }

        // ====================================================================
        // Left/right diagonal matrix scaling kernels (row-wise scalar & SIMD)
        // ====================================================================

        template<typename MatT, typename OutT>
        KEISAN_HOST_DEVICE_INLINE bool is_exact_same_matrix(
            const MatT* a_ptr, std::size_t a_stride,
            const OutT* c_ptr, std::size_t c_stride
        ) noexcept {
            if constexpr (!std::is_same_v<std::remove_cv_t<MatT>, std::remove_cv_t<OutT>>) {
                (void)a_ptr; (void)a_stride; (void)c_ptr; (void)c_stride;
                return false;
            } else {
                return static_cast<const void*>(a_ptr) == static_cast<const void*>(c_ptr) &&
                       a_stride == c_stride;
            }
        }

        template<typename DiagT, typename MatT, typename OutT>
        KEISAN_HOST_DEVICE_INLINE void diagonal_left_scale_row_scalar_kernel(
            const DiagT& scale,
            const MatT* a_row,
            OutT* c_row,
            std::size_t cols
        ) noexcept {
            const OutT s = static_cast<OutT>(scale);
            for (std::size_t c = 0; c < cols; ++c) {
                c_row[c] = s * static_cast<OutT>(a_row[c]);
            }
        }

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE void diagonal_left_scale_row_simd_noalias_kernel(
            T scale,
            const T* KEISAN_RESTRICT a_row,
            T* KEISAN_RESTRICT c_row,
            std::size_t cols
        ) noexcept {
            std::size_t c = 0;
#if !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                const V vs(scale);
                for (; c + W <= cols; c += W) {
                    (vs * V::loadu(a_row + c)).storeu(c_row + c);
                }
            }
#endif
            for (; c < cols; ++c) {
                c_row[c] = scale * a_row[c];
            }
        }

        template<typename DiagT, typename MatT, typename OutT>
        KEISAN_HOST_DEVICE_INLINE void diagonal_right_scale_row_scalar_kernel(
            const MatT* a_row,
            const DiagT* d_ptr,
            std::size_t d_stride,
            OutT* c_row,
            std::size_t cols
        ) noexcept {
            for (std::size_t c = 0; c < cols; ++c) {
                c_row[c] = static_cast<OutT>(a_row[c]) * static_cast<OutT>(d_ptr[c * d_stride]);
            }
        }

        template<typename T>
        KEISAN_HOST_DEVICE_INLINE void diagonal_right_scale_row_simd_noalias_kernel(
            const T* KEISAN_RESTRICT a_row,
            const T* KEISAN_RESTRICT d_ptr,
            T* KEISAN_RESTRICT c_row,
            std::size_t cols
        ) noexcept {
            std::size_t c = 0;
#if !defined(__SYCL_DEVICE_ONLY__)
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                for (; c + W <= cols; c += W) {
                    (V::loadu(a_row + c) * V::loadu(d_ptr + c)).storeu(c_row + c);
                }
            }
#endif
            for (; c < cols; ++c) {
                c_row[c] = a_row[c] * d_ptr[c];
            }
        }

        template<typename DiagT, std::size_t Extent,
                 typename MatT, std::size_t ARows, std::size_t ACols,
                 typename OutT, std::size_t CRows, std::size_t CCols,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void diagonal_left_scale_impl(
            DiagonalView<DiagT, Extent> diag,
            MatrixView<MatT, ARows, ACols> A,
            MatrixView<OutT, CRows, CCols> C,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(Extent == std::dynamic_extent || ARows == std::dynamic_extent || Extent == ARows,
                          "keisan: diagonal_left_scale static diagonal/A rows mismatch");
            static_assert(ARows == std::dynamic_extent || CRows == std::dynamic_extent || ARows == CRows,
                          "keisan: diagonal_left_scale static A/C rows mismatch");
            static_assert(ACols == std::dynamic_extent || CCols == std::dynamic_extent || ACols == CCols,
                          "keisan: diagonal_left_scale static A/C cols mismatch");
            KEISAN_CHECK_SIZE_EQ(diag.size(), A.rows(), "keisan: diagonal_left_scale diag size mismatch with A.rows()");
            KEISAN_CHECK_SIZE_EQ(C.rows(), A.rows(), "keisan: diagonal_left_scale C.rows() mismatch with A.rows()");
            KEISAN_CHECK_SIZE_EQ(C.cols(), A.cols(), "keisan: diagonal_left_scale C.cols() mismatch with A.cols()");
            const std::size_t rows = A.rows();
            const std::size_t cols = A.cols();
            if (rows == 0 || cols == 0) return;

            std::size_t d_bytes = 0;
            std::size_t a_bytes = 0;
            std::size_t c_bytes = 0;
            if (!diagonal_view_byte_span(diag, d_bytes) ||
                !diagonal_matrix_byte_span(A, a_bytes) ||
                !diagonal_matrix_byte_span(C, c_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: diagonal_left_scale byte span overflow");
                return;
            }

            const DiagT* d_ptr = diag.data();
            const std::size_t d_stride = diag.stride();
            const MatT* a_ptr = A.data();
            const std::size_t a_rs = A.row_stride();
            OutT* c_ptr = C.data();
            const std::size_t c_rs = C.row_stride();

            const bool overlap_a = memory_ranges_overlap(a_ptr, a_bytes, c_ptr, c_bytes);
            const bool overlap_d = memory_ranges_overlap(d_ptr, d_bytes, c_ptr, c_bytes);
            const bool unsafe_a = overlap_a && !is_exact_same_matrix(a_ptr, a_rs, c_ptr, c_rs);

            if (unsafe_a) {
                std::size_t total = 0;
                if (!checked_size_mul(rows, cols, total)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: diagonal_left_scale scratch size overflow");
                    return;
                }
                with_overlap_scratch<OutT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: diagonal_left_scale aliasing scratch/buffer error",
                    [&](OutT* tmp) noexcept {
                        for (std::size_t r = 0; r < rows; ++r) {
                            const DiagT s = d_ptr[r * d_stride];
                            if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                                          std::is_same_v<std::remove_cv_t<MatT>, OutT>) {
                                diagonal_left_scale_row_simd_noalias_kernel(s, a_ptr + r * a_rs, tmp + r * cols, cols);
                            } else {
                                diagonal_left_scale_row_scalar_kernel(s, a_ptr + r * a_rs, tmp + r * cols, cols);
                            }
                        }
                    },
                    [&](const OutT* tmp) noexcept {
                        for (std::size_t r = 0; r < rows; ++r) {
                            for (std::size_t c = 0; c < cols; ++c) {
                                c_ptr[r * c_rs + c] = tmp[r * cols + c];
                            }
                        }
                    }
                );
                return;
            }

            if (overlap_d) {
                with_overlap_scratch<OutT, 256>(
                    rows,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: diagonal_left_scale diagonal-overlap scratch/buffer error",
                    [&](OutT* d_tmp) noexcept {
                        for (std::size_t r = 0; r < rows; ++r) {
                            d_tmp[r] = static_cast<OutT>(d_ptr[r * d_stride]);
                        }
                    },
                    [&](const OutT* d_tmp) noexcept {
                        for (std::size_t r = 0; r < rows; ++r) {
                            if constexpr (std::is_same_v<std::remove_cv_t<MatT>, OutT>) {
                                if (!overlap_a) {
                                    diagonal_left_scale_row_simd_noalias_kernel(d_tmp[r], a_ptr + r * a_rs, c_ptr + r * c_rs, cols);
                                    continue;
                                }
                            }
                            diagonal_left_scale_row_scalar_kernel(d_tmp[r], a_ptr + r * a_rs, c_ptr + r * c_rs, cols);
                        }
                    }
                );
                return;
            }

            for (std::size_t r = 0; r < rows; ++r) {
                const DiagT s = d_ptr[r * d_stride];
                if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                              std::is_same_v<std::remove_cv_t<MatT>, OutT>) {
                    if (!overlap_a) {
                        diagonal_left_scale_row_simd_noalias_kernel(s, a_ptr + r * a_rs, c_ptr + r * c_rs, cols);
                        continue;
                    }
                }
                diagonal_left_scale_row_scalar_kernel(s, a_ptr + r * a_rs, c_ptr + r * c_rs, cols);
            }
        }

        template<typename DiagT, std::size_t Extent,
                 typename MatT, std::size_t ARows, std::size_t ACols,
                 typename OutT, std::size_t CRows, std::size_t CCols>
        KEISAN_HOST_DEVICE inline void diagonal_left_scale_noalias_impl(
            DiagonalView<DiagT, Extent> diag,
            MatrixView<MatT, ARows, ACols> A,
            MatrixView<OutT, CRows, CCols> C
        ) {
            static_assert(Extent == std::dynamic_extent || ARows == std::dynamic_extent || Extent == ARows,
                          "keisan: diagonal_left_scale static diagonal/A rows mismatch");
            static_assert(ARows == std::dynamic_extent || CRows == std::dynamic_extent || ARows == CRows,
                          "keisan: diagonal_left_scale static A/C rows mismatch");
            static_assert(ACols == std::dynamic_extent || CCols == std::dynamic_extent || ACols == CCols,
                          "keisan: diagonal_left_scale static A/C cols mismatch");
            KEISAN_CHECK_SIZE_EQ(diag.size(), A.rows(), "keisan: diagonal_left_scale diag size mismatch with A.rows()");
            KEISAN_CHECK_SIZE_EQ(C.rows(), A.rows(), "keisan: diagonal_left_scale C.rows() mismatch with A.rows()");
            KEISAN_CHECK_SIZE_EQ(C.cols(), A.cols(), "keisan: diagonal_left_scale C.cols() mismatch with A.cols()");
            const std::size_t rows = A.rows();
            const std::size_t cols = A.cols();
            if (rows == 0 || cols == 0) return;

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t d_bytes = 0;
            std::size_t a_bytes = 0;
            std::size_t c_bytes = 0;
            const bool ok = diagonal_view_byte_span(diag, d_bytes) &&
                            diagonal_matrix_byte_span(A, a_bytes) &&
                            diagonal_matrix_byte_span(C, c_bytes);
            assert(ok && "keisan: diagonal_left_scale byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, A.data(), a_bytes);
            KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, diag.data(), d_bytes);
#endif

            const DiagT* d_ptr = diag.data();
            const std::size_t d_stride = diag.stride();
            const MatT* a_ptr = A.data();
            const std::size_t a_rs = A.row_stride();
            OutT* c_ptr = C.data();
            const std::size_t c_rs = C.row_stride();
            for (std::size_t r = 0; r < rows; ++r) {
                const DiagT s = d_ptr[r * d_stride];
                if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                              std::is_same_v<std::remove_cv_t<MatT>, OutT>) {
                    diagonal_left_scale_row_simd_noalias_kernel(s, a_ptr + r * a_rs, c_ptr + r * c_rs, cols);
                } else {
                    diagonal_left_scale_row_scalar_kernel(s, a_ptr + r * a_rs, c_ptr + r * c_rs, cols);
                }
            }
        }

        template<typename MatT, std::size_t ARows, std::size_t ACols,
                 typename DiagT, std::size_t Extent,
                 typename OutT, std::size_t CRows, std::size_t CCols,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void diagonal_right_scale_impl(
            MatrixView<MatT, ARows, ACols> A,
            DiagonalView<DiagT, Extent> diag,
            MatrixView<OutT, CRows, CCols> C,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(Extent == std::dynamic_extent || ACols == std::dynamic_extent || Extent == ACols,
                          "keisan: diagonal_right_scale static diagonal/A cols mismatch");
            static_assert(ARows == std::dynamic_extent || CRows == std::dynamic_extent || ARows == CRows,
                          "keisan: diagonal_right_scale static A/C rows mismatch");
            static_assert(ACols == std::dynamic_extent || CCols == std::dynamic_extent || ACols == CCols,
                          "keisan: diagonal_right_scale static A/C cols mismatch");
            KEISAN_CHECK_SIZE_EQ(diag.size(), A.cols(), "keisan: diagonal_right_scale diag size mismatch with A.cols()");
            KEISAN_CHECK_SIZE_EQ(C.rows(), A.rows(), "keisan: diagonal_right_scale C.rows() mismatch with A.rows()");
            KEISAN_CHECK_SIZE_EQ(C.cols(), A.cols(), "keisan: diagonal_right_scale C.cols() mismatch with A.cols()");
            const std::size_t rows = A.rows();
            const std::size_t cols = A.cols();
            if (rows == 0 || cols == 0) return;

            std::size_t d_bytes = 0;
            std::size_t a_bytes = 0;
            std::size_t c_bytes = 0;
            if (!diagonal_view_byte_span(diag, d_bytes) ||
                !diagonal_matrix_byte_span(A, a_bytes) ||
                !diagonal_matrix_byte_span(C, c_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: diagonal_right_scale byte span overflow");
                return;
            }

            const DiagT* d_ptr = diag.data();
            const std::size_t d_stride = diag.stride();
            const MatT* a_ptr = A.data();
            const std::size_t a_rs = A.row_stride();
            OutT* c_ptr = C.data();
            const std::size_t c_rs = C.row_stride();

            const bool overlap_a = memory_ranges_overlap(a_ptr, a_bytes, c_ptr, c_bytes);
            const bool overlap_d = memory_ranges_overlap(d_ptr, d_bytes, c_ptr, c_bytes);
            const bool unsafe_a = overlap_a && !is_exact_same_matrix(a_ptr, a_rs, c_ptr, c_rs);

            if (unsafe_a) {
                std::size_t total = 0;
                if (!checked_size_mul(rows, cols, total)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: diagonal_right_scale scratch size overflow");
                    return;
                }
                with_overlap_scratch<OutT, 1024>(
                    total,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: diagonal_right_scale aliasing scratch/buffer error",
                    [&](OutT* tmp) noexcept {
                        for (std::size_t r = 0; r < rows; ++r) {
                            if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                                          std::is_same_v<std::remove_cv_t<MatT>, OutT>) {
                                if (d_stride == 1) {
                                    diagonal_right_scale_row_simd_noalias_kernel(a_ptr + r * a_rs, d_ptr, tmp + r * cols, cols);
                                    continue;
                                }
                            }
                            diagonal_right_scale_row_scalar_kernel(a_ptr + r * a_rs, d_ptr, d_stride, tmp + r * cols, cols);
                        }
                    },
                    [&](const OutT* tmp) noexcept {
                        for (std::size_t r = 0; r < rows; ++r) {
                            for (std::size_t c = 0; c < cols; ++c) {
                                c_ptr[r * c_rs + c] = tmp[r * cols + c];
                            }
                        }
                    }
                );
                return;
            }

            if (overlap_d) {
                with_overlap_scratch<OutT, 256>(
                    cols,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: diagonal_right_scale diagonal-overlap scratch/buffer error",
                    [&](OutT* d_tmp) noexcept {
                        for (std::size_t c = 0; c < cols; ++c) {
                            d_tmp[c] = static_cast<OutT>(d_ptr[c * d_stride]);
                        }
                    },
                    [&](const OutT* d_tmp) noexcept {
                        for (std::size_t r = 0; r < rows; ++r) {
                            if constexpr (std::is_same_v<std::remove_cv_t<MatT>, OutT>) {
                                if (!overlap_a) {
                                    diagonal_right_scale_row_simd_noalias_kernel(a_ptr + r * a_rs, d_tmp, c_ptr + r * c_rs, cols);
                                    continue;
                                }
                            }
                            diagonal_right_scale_row_scalar_kernel(a_ptr + r * a_rs, d_tmp, 1, c_ptr + r * c_rs, cols);
                        }
                    }
                );
                return;
            }

            for (std::size_t r = 0; r < rows; ++r) {
                if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                              std::is_same_v<std::remove_cv_t<MatT>, OutT>) {
                    if (!overlap_a && d_stride == 1) {
                        diagonal_right_scale_row_simd_noalias_kernel(a_ptr + r * a_rs, d_ptr, c_ptr + r * c_rs, cols);
                        continue;
                    }
                }
                diagonal_right_scale_row_scalar_kernel(a_ptr + r * a_rs, d_ptr, d_stride, c_ptr + r * c_rs, cols);
            }
        }

        template<typename MatT, std::size_t ARows, std::size_t ACols,
                 typename DiagT, std::size_t Extent,
                 typename OutT, std::size_t CRows, std::size_t CCols>
        KEISAN_HOST_DEVICE inline void diagonal_right_scale_noalias_impl(
            MatrixView<MatT, ARows, ACols> A,
            DiagonalView<DiagT, Extent> diag,
            MatrixView<OutT, CRows, CCols> C
        ) {
            static_assert(Extent == std::dynamic_extent || ACols == std::dynamic_extent || Extent == ACols,
                          "keisan: diagonal_right_scale static diagonal/A cols mismatch");
            static_assert(ARows == std::dynamic_extent || CRows == std::dynamic_extent || ARows == CRows,
                          "keisan: diagonal_right_scale static A/C rows mismatch");
            static_assert(ACols == std::dynamic_extent || CCols == std::dynamic_extent || ACols == CCols,
                          "keisan: diagonal_right_scale static A/C cols mismatch");
            KEISAN_CHECK_SIZE_EQ(diag.size(), A.cols(), "keisan: diagonal_right_scale diag size mismatch with A.cols()");
            KEISAN_CHECK_SIZE_EQ(C.rows(), A.rows(), "keisan: diagonal_right_scale C.rows() mismatch with A.rows()");
            KEISAN_CHECK_SIZE_EQ(C.cols(), A.cols(), "keisan: diagonal_right_scale C.cols() mismatch with A.cols()");
            const std::size_t rows = A.rows();
            const std::size_t cols = A.cols();
            if (rows == 0 || cols == 0) return;

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t d_bytes = 0;
            std::size_t a_bytes = 0;
            std::size_t c_bytes = 0;
            const bool ok = diagonal_view_byte_span(diag, d_bytes) &&
                            diagonal_matrix_byte_span(A, a_bytes) &&
                            diagonal_matrix_byte_span(C, c_bytes);
            assert(ok && "keisan: diagonal_right_scale byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, A.data(), a_bytes);
            KEISAN_ASSERT_NO_ALIAS(C.data(), c_bytes, diag.data(), d_bytes);
#endif

            const DiagT* d_ptr = diag.data();
            const std::size_t d_stride = diag.stride();
            const MatT* a_ptr = A.data();
            const std::size_t a_rs = A.row_stride();
            OutT* c_ptr = C.data();
            const std::size_t c_rs = C.row_stride();
            for (std::size_t r = 0; r < rows; ++r) {
                if constexpr (std::is_same_v<std::remove_cv_t<DiagT>, OutT> &&
                              std::is_same_v<std::remove_cv_t<MatT>, OutT>) {
                    if (d_stride == 1) {
                        diagonal_right_scale_row_simd_noalias_kernel(a_ptr + r * a_rs, d_ptr, c_ptr + r * c_rs, cols);
                        continue;
                    }
                }
                diagonal_right_scale_row_scalar_kernel(a_ptr + r * a_rs, d_ptr, d_stride, c_ptr + r * c_rs, cols);
            }
        }

        template<typename DiagT, std::size_t Extent,
                 typename OutT, std::size_t Rows, std::size_t Cols,
                 typename ScratchOrArena>
        KEISAN_HOST_DEVICE inline void diagonal_to_dense_impl(
            DiagonalView<DiagT, Extent> diag,
            MatrixView<OutT, Rows, Cols> dst,
            ScratchOrArena&& scratch_or_arena
        ) {
            static_assert(Extent == std::dynamic_extent || Rows == std::dynamic_extent || Extent == Rows,
                          "keisan: to_dense static diagonal/dst rows mismatch");
            static_assert(Extent == std::dynamic_extent || Cols == std::dynamic_extent || Extent == Cols,
                          "keisan: to_dense static diagonal/dst cols mismatch");
            KEISAN_CHECK_SIZE_EQ(dst.rows(), diag.size(), "keisan: to_dense dst.rows() mismatch with diag.size()");
            KEISAN_CHECK_SIZE_EQ(dst.cols(), diag.size(), "keisan: to_dense dst.cols() mismatch with diag.size()");
            const std::size_t n = diag.size();
            if (n == 0) return;

            std::size_t d_bytes = 0;
            std::size_t m_bytes = 0;
            if (!diagonal_view_byte_span(diag, d_bytes) ||
                !diagonal_matrix_byte_span(dst, m_bytes)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: to_dense byte span overflow");
                return;
            }

            const DiagT* d_ptr = diag.data();
            const std::size_t d_stride = diag.stride();
            OutT* m_ptr = dst.data();
            const std::size_t m_rs = dst.row_stride();

            if (memory_ranges_overlap(d_ptr, d_bytes, m_ptr, m_bytes)) {
                with_overlap_scratch<OutT, 256>(
                    n,
                    std::forward<ScratchOrArena>(scratch_or_arena),
                    "keisan: to_dense aliasing scratch/buffer error",
                    [&](OutT* d_tmp) noexcept {
                        for (std::size_t i = 0; i < n; ++i) {
                            d_tmp[i] = static_cast<OutT>(d_ptr[i * d_stride]);
                        }
                    },
                    [&](const OutT* d_tmp) noexcept {
                        for (std::size_t r = 0; r < n; ++r) {
                            for (std::size_t c = 0; c < n; ++c) {
                                m_ptr[r * m_rs + c] = OutT{0};
                            }
                            m_ptr[r * m_rs + r] = d_tmp[r];
                        }
                    }
                );
                return;
            }

            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < n; ++c) {
                    m_ptr[r * m_rs + c] = OutT{0};
                }
                m_ptr[r * m_rs + r] = static_cast<OutT>(d_ptr[r * d_stride]);
            }
        }

        template<typename DiagT, std::size_t Extent,
                 typename OutT, std::size_t Rows, std::size_t Cols>
        KEISAN_HOST_DEVICE inline void diagonal_to_dense_noalias_impl(
            DiagonalView<DiagT, Extent> diag,
            MatrixView<OutT, Rows, Cols> dst
        ) {
            static_assert(Extent == std::dynamic_extent || Rows == std::dynamic_extent || Extent == Rows,
                          "keisan: to_dense static diagonal/dst rows mismatch");
            static_assert(Extent == std::dynamic_extent || Cols == std::dynamic_extent || Extent == Cols,
                          "keisan: to_dense static diagonal/dst cols mismatch");
            KEISAN_CHECK_SIZE_EQ(dst.rows(), diag.size(), "keisan: to_dense dst.rows() mismatch with diag.size()");
            KEISAN_CHECK_SIZE_EQ(dst.cols(), diag.size(), "keisan: to_dense dst.cols() mismatch with diag.size()");
            const std::size_t n = diag.size();
            if (n == 0) return;

#if !defined(KEISAN_NO_CHECKS) && !defined(NDEBUG) && !defined(__SYCL_DEVICE_ONLY__)
            std::size_t d_bytes = 0;
            std::size_t m_bytes = 0;
            const bool ok = diagonal_view_byte_span(diag, d_bytes) &&
                            diagonal_matrix_byte_span(dst, m_bytes);
            assert(ok && "keisan: to_dense byte span overflow");
            KEISAN_ASSERT_NO_ALIAS(dst.data(), m_bytes, diag.data(), d_bytes);
#endif

            const DiagT* d_ptr = diag.data();
            const std::size_t d_stride = diag.stride();
            OutT* m_ptr = dst.data();
            const std::size_t m_rs = dst.row_stride();
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < n; ++c) {
                    m_ptr[r * m_rs + c] = OutT{0};
                }
                m_ptr[r * m_rs + r] = static_cast<OutT>(d_ptr[r * d_stride]);
            }
        }

    } // namespace detail

    // ============================================================================
    // DiagonalView matvec: y = D * x
    // ============================================================================

    template<typename DiagT, std::size_t Extent,
             typename InT, std::size_t InExt,
             typename OutT, std::size_t OutExt>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void matvec(
        DiagonalView<DiagT, Extent> diag,
        std::span<InT, InExt> input_vec,
        std::span<OutT, OutExt> output_vec,
        std::span<OutT> scratch = {}
    ) {
        detail::diagonal_matvec_impl(diag, input_vec, output_vec, scratch);
    }

    template<typename DiagT, std::size_t Extent,
             typename InT, std::size_t InExt,
             typename OutT, std::size_t OutExt>
        requires (!std::is_const_v<OutT>)
    inline void matvec(
        DiagonalView<DiagT, Extent> diag,
        std::span<InT, InExt> input_vec,
        std::span<OutT, OutExt> output_vec,
        WorkspaceArena& arena
    ) {
        detail::diagonal_matvec_impl(diag, input_vec, output_vec, arena);
    }

    template<typename DiagT, std::size_t Extent,
             typename InT, std::size_t InExt,
             typename OutDst>
        requires (detail::is_contiguous_vector_v<OutDst> &&
                  !std::is_const_v<typename std::remove_cvref_t<OutDst>::value_type>)
    KEISAN_HOST_DEVICE inline void matvec(
        DiagonalView<DiagT, Extent> diag,
        std::span<InT, InExt> input_vec,
        NoAliasProxy<OutDst> output_vec
    ) {
        decltype(auto) target = output_vec.target();
        detail::diagonal_matvec_noalias_impl(diag, input_vec, detail::diagonal_as_mutable_span(target));
    }

    // ============================================================================
    // DiagonalView solve: D * x = b
    // Returns StructuredSolveStatus; leaves output untouched when status != ok.
    // ============================================================================

    template<typename DiagT, std::size_t Extent,
             typename InT, std::size_t InExt,
             typename OutT, std::size_t OutExt>
        requires (!std::is_const_v<OutT>)
    [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus diagonal_solve(
        DiagonalView<DiagT, Extent> diag,
        std::span<InT, InExt> rhs,
        std::span<OutT, OutExt> output_vec,
        std::span<OutT> scratch = {}
    ) {
        return detail::diagonal_solve_impl(diag, rhs, output_vec, scratch);
    }

    template<typename DiagT, std::size_t Extent,
             typename InT, std::size_t InExt,
             typename OutT, std::size_t OutExt>
        requires (!std::is_const_v<OutT>)
    [[nodiscard]] inline StructuredSolveStatus diagonal_solve(
        DiagonalView<DiagT, Extent> diag,
        std::span<InT, InExt> rhs,
        std::span<OutT, OutExt> output_vec,
        WorkspaceArena& arena
    ) {
        return detail::diagonal_solve_impl(diag, rhs, output_vec, arena);
    }

    template<typename DiagT, std::size_t Extent,
             typename InT, std::size_t InExt,
             typename OutDst>
        requires (detail::is_contiguous_vector_v<OutDst> &&
                  !std::is_const_v<typename std::remove_cvref_t<OutDst>::value_type>)
    [[nodiscard]] KEISAN_HOST_DEVICE inline StructuredSolveStatus diagonal_solve(
        DiagonalView<DiagT, Extent> diag,
        std::span<InT, InExt> rhs,
        NoAliasProxy<OutDst> output_vec
    ) {
        decltype(auto) target = output_vec.target();
        return detail::diagonal_solve_noalias_impl(diag, rhs, detail::diagonal_as_mutable_span(target));
    }

    // ============================================================================
    // DiagonalView left/right matrix scaling: C = D * A and C = A * D
    // ============================================================================

    template<typename DiagT, std::size_t Extent,
             typename MatT, std::size_t ARows, std::size_t ACols,
             typename OutT, std::size_t CRows, std::size_t CCols>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void diagonal_left_scale(
        DiagonalView<DiagT, Extent> diag,
        MatrixView<MatT, ARows, ACols> A,
        MatrixView<OutT, CRows, CCols> C,
        std::span<OutT> scratch = {}
    ) {
        detail::diagonal_left_scale_impl(diag, A, C, scratch);
    }

    template<typename DiagT, std::size_t Extent,
             typename MatT, std::size_t ARows, std::size_t ACols,
             typename OutT, std::size_t CRows, std::size_t CCols>
        requires (!std::is_const_v<OutT>)
    inline void diagonal_left_scale(
        DiagonalView<DiagT, Extent> diag,
        MatrixView<MatT, ARows, ACols> A,
        MatrixView<OutT, CRows, CCols> C,
        WorkspaceArena& arena
    ) {
        detail::diagonal_left_scale_impl(diag, A, C, arena);
    }

    template<typename DiagT, std::size_t Extent,
             typename MatT, std::size_t ARows, std::size_t ACols,
             typename OutT, std::size_t CRows, std::size_t CCols>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void diagonal_left_scale(
        DiagonalView<DiagT, Extent> diag,
        MatrixView<MatT, ARows, ACols> A,
        NoAliasProxy<MatrixView<OutT, CRows, CCols>> C
    ) {
        detail::diagonal_left_scale_noalias_impl(diag, A, C.target());
    }

    template<typename MatT, std::size_t ARows, std::size_t ACols,
             typename DiagT, std::size_t Extent,
             typename OutT, std::size_t CRows, std::size_t CCols>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void diagonal_right_scale(
        MatrixView<MatT, ARows, ACols> A,
        DiagonalView<DiagT, Extent> diag,
        MatrixView<OutT, CRows, CCols> C,
        std::span<OutT> scratch = {}
    ) {
        detail::diagonal_right_scale_impl(A, diag, C, scratch);
    }

    template<typename MatT, std::size_t ARows, std::size_t ACols,
             typename DiagT, std::size_t Extent,
             typename OutT, std::size_t CRows, std::size_t CCols>
        requires (!std::is_const_v<OutT>)
    inline void diagonal_right_scale(
        MatrixView<MatT, ARows, ACols> A,
        DiagonalView<DiagT, Extent> diag,
        MatrixView<OutT, CRows, CCols> C,
        WorkspaceArena& arena
    ) {
        detail::diagonal_right_scale_impl(A, diag, C, arena);
    }

    template<typename MatT, std::size_t ARows, std::size_t ACols,
             typename DiagT, std::size_t Extent,
             typename OutT, std::size_t CRows, std::size_t CCols>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void diagonal_right_scale(
        MatrixView<MatT, ARows, ACols> A,
        DiagonalView<DiagT, Extent> diag,
        NoAliasProxy<MatrixView<OutT, CRows, CCols>> C
    ) {
        detail::diagonal_right_scale_noalias_impl(A, diag, C.target());
    }

    // ============================================================================
    // DiagonalView materialization: to_dense into MatrixView
    // ============================================================================

    template<typename DiagT, std::size_t Extent,
             typename OutT, std::size_t Rows, std::size_t Cols>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void to_dense(
        DiagonalView<DiagT, Extent> diag,
        MatrixView<OutT, Rows, Cols> dst,
        std::span<OutT> scratch = {}
    ) {
        detail::diagonal_to_dense_impl(diag, dst, scratch);
    }

    template<typename DiagT, std::size_t Extent,
             typename OutT, std::size_t Rows, std::size_t Cols>
        requires (!std::is_const_v<OutT>)
    inline void to_dense(
        DiagonalView<DiagT, Extent> diag,
        MatrixView<OutT, Rows, Cols> dst,
        WorkspaceArena& arena
    ) {
        detail::diagonal_to_dense_impl(diag, dst, arena);
    }

    template<typename DiagT, std::size_t Extent,
             typename OutT, std::size_t Rows, std::size_t Cols>
        requires (!std::is_const_v<OutT>)
    KEISAN_HOST_DEVICE inline void to_dense(
        DiagonalView<DiagT, Extent> diag,
        NoAliasProxy<MatrixView<OutT, Rows, Cols>> dst
    ) {
        detail::diagonal_to_dense_noalias_impl(diag, dst.target());
    }

} // namespace keisan
