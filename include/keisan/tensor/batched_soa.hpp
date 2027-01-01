#pragma once

// keisan/tensor/batched_soa.hpp - Batched SoA linear solvers & LU factorization (N in [1, 32])

#include "batched_soa_checks.hpp"
#include "gather_scatter.hpp"

namespace keisan {

    // ============================================================================
    // Batched SoA Linear Solvers & LU Factorization (N in [1, 32])
    // ============================================================================

    struct BatchSolveResult {
        bool ok = true;
        std::size_t failed_batch_index = 0;

        [[nodiscard]] constexpr explicit operator bool() const noexcept {
            return ok;
        }
    };

    template<typename T, std::size_t Components>
    class SoaBatchView {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        static constexpr std::size_t num_components = Components;

        constexpr SoaBatchView() noexcept = default;

        constexpr SoaBatchView(T* data, std::size_t batch_size)
            : data_(data), batch_size_(batch_size), stride_(batch_size) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && Components > 0 && data == nullptr) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView null data pointer");
                return;
            }
#endif
        }

        constexpr SoaBatchView(T* data, std::size_t batch_size, std::size_t component_stride)
            : data_(data), batch_size_(batch_size), stride_(component_stride) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && Components > 0 && data == nullptr) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView null data pointer");
                return;
            }
            if (batch_size > 0 && component_stride < batch_size) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView component_stride must be >= batch_size");
                return;
            }
#endif
        }

        constexpr SoaBatchView(std::span<T> buffer, std::size_t batch_size)
            : data_(buffer.data()), batch_size_(batch_size), stride_(batch_size) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && Components > 0) {
                if (batch_size > std::numeric_limits<std::size_t>::max() / Components) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaBatchView batch_size overflow");
                    return;
                }
                if (buffer.size() < Components * batch_size) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaBatchView buffer smaller than Components * batch_size");
                    return;
                }
            }
#endif
        }

        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr SoaBatchView(const SoaBatchView<U, Components>& other) noexcept
            : data_(other.data()), batch_size_(other.batch_size()), stride_(other.component_stride()) {}

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::size_t batch_size() const noexcept { return batch_size_; }
        [[nodiscard]] constexpr std::size_t component_stride() const noexcept { return stride_; }

        [[nodiscard]] constexpr T* operator[](std::size_t comp) const noexcept {
            KEISAN_ASSERT_MSG(comp < Components, "keisan: SoaBatchView component index out of bounds");
            return data_ + comp * stride_;
        }

        [[nodiscard]] constexpr std::span<T> component(std::size_t comp) const noexcept {
            return std::span<T>((*this)[comp], batch_size_);
        }

    private:
        T* data_ = nullptr;
        std::size_t batch_size_ = 0;
        std::size_t stride_ = 0;
    };

    // Non-owning / arena-backed LU workspace deriving SoA strides and offsets from contiguous buffers.
    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    class SoaLuWorkspace {
        static_assert(N >= 1 && N <= 32, "keisan: SoaLuWorkspace<N> requires 1 <= N <= 32");

    public:
        using value_type = T;
        using pivot_index_type = PivotIndexT;
        static constexpr std::size_t matrix_dim = N;
        static constexpr std::size_t lu_components = N * N;
        static constexpr std::size_t pivot_components = (N > 1 ? N - 1 : 0);

        [[nodiscard]] static constexpr std::size_t required_lu_elements(std::size_t batch_size) noexcept {
            return lu_components * batch_size;
        }

        [[nodiscard]] static constexpr std::size_t required_pivot_elements(std::size_t batch_size) noexcept {
            return pivot_components * batch_size;
        }

        [[nodiscard]] static constexpr std::size_t required_bytes(std::size_t batch_size) {
            if (batch_size > std::numeric_limits<std::size_t>::max() / lu_components) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes LU element count overflow");
            }
            const std::size_t lu_elems = lu_components * batch_size;
            if (lu_elems > std::numeric_limits<std::size_t>::max() / sizeof(T)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes LU byte size overflow");
            }
            const std::size_t lu_bytes = lu_elems * sizeof(T);
            if constexpr (pivot_components == 0) {
                return lu_bytes;
            } else {
                constexpr std::size_t piv_align = alignof(PivotIndexT);
                constexpr std::size_t worst_pad = (piv_align > alignof(T)) ? (piv_align - alignof(T)) : 0;
                if (lu_bytes > std::numeric_limits<std::size_t>::max() - worst_pad) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes alignment padding overflow");
                }
                const std::size_t piv_offset_bound = lu_bytes + worst_pad;
                if (batch_size > std::numeric_limits<std::size_t>::max() / pivot_components) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes pivot element count overflow");
                }
                const std::size_t piv_elems = pivot_components * batch_size;
                if (piv_elems > std::numeric_limits<std::size_t>::max() / sizeof(PivotIndexT)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes pivot byte size overflow");
                }
                const std::size_t piv_bytes = piv_elems * sizeof(PivotIndexT);
                if (piv_offset_bound > std::numeric_limits<std::size_t>::max() - piv_bytes) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaLuWorkspace required_bytes total byte size overflow");
                }
                return piv_offset_bound + piv_bytes;
            }
        }

        constexpr SoaLuWorkspace() noexcept = default;

        constexpr SoaLuWorkspace(
            T* lu_data,
            PivotIndexT* pivot_data,
            std::size_t batch_size
        ) noexcept
            : lu_factors_(lu_data, batch_size),
              pivot_indices_(pivot_data, batch_size) {}

        constexpr SoaLuWorkspace(
            T* lu_data,
            PivotIndexT* pivot_data,
            std::size_t batch_size,
            std::size_t lu_component_stride,
            std::size_t pivot_component_stride
        ) noexcept
            : lu_factors_(lu_data, batch_size, lu_component_stride),
              pivot_indices_(pivot_data, batch_size, pivot_component_stride) {}

        constexpr SoaLuWorkspace(
            std::span<T> lu_buffer,
            std::span<PivotIndexT> pivot_buffer,
            std::size_t batch_size
        )
            : lu_factors_(lu_buffer, batch_size),
              pivot_indices_(pivot_buffer, batch_size) {}

        constexpr SoaLuWorkspace(
            SoaBatchView<T, lu_components> lu_factors,
            SoaBatchView<PivotIndexT, pivot_components> pivot_indices
        )
            : lu_factors_(lu_factors),
              pivot_indices_(pivot_indices) {
            if constexpr (pivot_components > 0) {
                KEISAN_CHECK_SIZE_EQ(lu_factors_.batch_size(), pivot_indices_.batch_size(),
                                     "keisan: SoaLuWorkspace batch size mismatch");
            }
        }

        KEISAN_HOST_DEVICE inline SoaLuWorkspace(
            std::span<std::byte> arena,
            std::size_t batch_size
        ) {
            if (batch_size == 0) {
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            const std::size_t needed = required_bytes(batch_size);
            if (arena.size() < needed) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaLuWorkspace arena buffer too small");
            }
            if (reinterpret_cast<std::uintptr_t>(arena.data()) % alignof(T) != 0) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaLuWorkspace arena buffer misaligned for T");
            }
#endif
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
            T* lu_ptr = std::start_lifetime_as_array<T>(
                static_cast<void*>(arena.data()), required_lu_elements(batch_size));
#else
            T* lu_ptr = ::new (static_cast<void*>(arena.data())) T[required_lu_elements(batch_size)];
#endif
            PivotIndexT* piv_ptr = nullptr;
            if constexpr (pivot_components > 0) {
                const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(arena.data());
                const std::size_t lu_bytes = required_lu_elements(batch_size) * sizeof(T);
                constexpr std::size_t piv_align = alignof(PivotIndexT);
                const std::uintptr_t piv_addr = (base_addr + lu_bytes + piv_align - 1) & ~(piv_align - 1);
                const std::size_t piv_offset = static_cast<std::size_t>(piv_addr - base_addr);
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
                piv_ptr = std::start_lifetime_as_array<PivotIndexT>(
                    static_cast<void*>(arena.data() + piv_offset), required_pivot_elements(batch_size));
#else
                piv_ptr = ::new (static_cast<void*>(arena.data() + piv_offset))
                    PivotIndexT[required_pivot_elements(batch_size)];
#endif
            }
            lu_factors_ = SoaBatchView<T, lu_components>(lu_ptr, batch_size);
            pivot_indices_ = SoaBatchView<PivotIndexT, pivot_components>(piv_ptr, batch_size);
        }

        [[nodiscard]] constexpr std::size_t batch_size() const noexcept {
            return lu_factors_.batch_size();
        }

        [[nodiscard]] constexpr SoaBatchView<T, lu_components> lu_factors() noexcept {
            return lu_factors_;
        }

        [[nodiscard]] constexpr SoaBatchView<const T, lu_components> lu_factors() const noexcept {
            return lu_factors_;
        }

        [[nodiscard]] constexpr SoaBatchView<PivotIndexT, pivot_components> pivot_indices() noexcept {
            return pivot_indices_;
        }

        [[nodiscard]] constexpr SoaBatchView<const PivotIndexT, pivot_components> pivot_indices() const noexcept {
            return pivot_indices_;
        }

    private:
        SoaBatchView<T, lu_components> lu_factors_{};
        SoaBatchView<PivotIndexT, pivot_components> pivot_indices_{};
    };

    namespace detail {
        template<typename T, typename SimdChunkFn, typename ScalarElemFn>
        KEISAN_HOST_DEVICE inline BatchSolveResult run_batched_soa_kernel(
            std::size_t batch_size,
            SimdChunkFn&& simd_chunk_fn,
            ScalarElemFn&& scalar_elem_fn
        ) {
            if (batch_size == 0) return BatchSolveResult{true, 0};

            bool any_failed = false;
            std::size_t min_failed_idx = batch_size;
            auto record_fail = [&](std::size_t idx) noexcept {
                if (!any_failed || idx < min_failed_idx) {
                    any_failed = true;
                    min_failed_idx = idx;
                }
            };

            std::size_t simd_end = 0;
            if constexpr (simd::is_supported_v<T>) {
                constexpr std::size_t W = simd::SimdVec<T>::width;
                const std::size_t num_chunks = batch_size / W;
                simd_end = num_chunks * W;
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                #pragma omp parallel for schedule(static) if(batch_size >= 256)
                for (std::ptrdiff_t chunk_s = 0; chunk_s < static_cast<std::ptrdiff_t>(num_chunks); ++chunk_s) {
                    const BatchSolveResult res = simd_chunk_fn(static_cast<std::size_t>(chunk_s) * W);
                    if (!res.ok) {
                        #pragma omp critical
                        record_fail(res.failed_batch_index);
                    }
                }
#else
                for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
                    const BatchSolveResult res = simd_chunk_fn(chunk_idx * W);
                    if (!res.ok) {
                        record_fail(res.failed_batch_index);
                    }
                }
#endif
            } else {
                (void)simd_chunk_fn;
            }

            const std::size_t tail_count = batch_size - simd_end;
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(tail_count >= 256)
            for (std::ptrdiff_t offset_s = 0; offset_s < static_cast<std::ptrdiff_t>(tail_count); ++offset_s) {
                const BatchSolveResult res = scalar_elem_fn(simd_end + static_cast<std::size_t>(offset_s));
                if (!res.ok) {
                    #pragma omp critical
                    record_fail(res.failed_batch_index);
                }
            }
#else
            (void)tail_count;
            for (std::size_t e = simd_end; e < batch_size; ++e) {
                const BatchSolveResult res = scalar_elem_fn(e);
                if (!res.ok) {
                    record_fail(res.failed_batch_index);
                }
            }
#endif
            return any_failed ? BatchSolveResult{false, min_failed_idx} : BatchSolveResult{true, 0};
        }

        template<std::size_t N, typename T, typename MatAcc, typename RhsAcc, typename SolAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult solve_batched_soa_scalar_elem(
            const MatAcc& matrix_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t e
        ) noexcept {
            T a[N][N];
            T rhs[N];
            T row_scale[N];
            bool nonfinite_mat = false;
            for (std::size_t r = 0; r < N; ++r) {
                T rmax{0};
                for (std::size_t c = 0; c < N; ++c) {
                    const T val = matrix_soa_ptrs[r * N + c][e];
                    a[r][c] = val;
                    const T aval = std::abs(val);
                    if (!std::isfinite(aval)) {
                        nonfinite_mat = true;
                    } else if (aval > rmax) {
                        rmax = aval;
                    }
                }
                row_scale[r] = rmax;
                rhs[r] = rhs_soa_ptrs[r][e];
            }
            if (nonfinite_mat) {
                return BatchSolveResult{false, e};
            }
            constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};
            bool inv_overflow[N]{};

            for (std::size_t i = 0; i < N; ++i) {
                std::size_t pivot_row = i;
                T best_abs = std::abs(a[i][i]);
                bool best_nan = !std::isfinite(best_abs);
                for (std::size_t k = i + 1; k < N; ++k) {
                    const T cand_abs = std::abs(a[k][i]);
                    if (std::isfinite(cand_abs) && (best_nan || cand_abs > best_abs)) {
                        best_abs = cand_abs;
                        best_nan = false;
                        pivot_row = k;
                    }
                }
                if (pivot_row != i) {
                    for (std::size_t c = i; c < N; ++c) {
                        const T tmp = a[i][c];
                        a[i][c] = a[pivot_row][c];
                        a[pivot_row][c] = tmp;
                    }
                    const T tmp_b = rhs[i];
                    rhs[i] = rhs[pivot_row];
                    rhs[pivot_row] = tmp_b;
                    const T tmp_s = row_scale[i];
                    row_scale[i] = row_scale[pivot_row];
                    row_scale[pivot_row] = tmp_s;
                }

                const T diag = a[i][i];
                const T sing_tol = row_scale[i] * rel_eps;
                const bool is_sing = !std::isfinite(diag) || !(row_scale[i] > T{0}) || !(std::abs(diag) > sing_tol);
                if (is_sing) {
                    return BatchSolveResult{false, e};
                }
                const T inv_diag = T{1} / diag;
                const bool use_div = !std::isfinite(inv_diag);
                inv_overflow[i] = use_div;
                a[i][i] = use_div ? diag : inv_diag;

                for (std::size_t k = i + 1; k < N; ++k) {
                    const T factor = use_div ? (a[k][i] / diag) : (a[k][i] * inv_diag);
                    for (std::size_t c = i + 1; c < N; ++c) {
                        a[k][c] -= factor * a[i][c];
                    }
                    rhs[k] -= factor * rhs[i];
                }
            }

            if constexpr (N >= 6) {
                for (std::size_t idx = N; idx > 0; --idx) {
                    const std::size_t r = idx - 1;
                    T acc = rhs[r];
                    for (std::size_t c = r + 1; c < N; ++c) {
                        acc -= a[r][c] * rhs[c];
                    }
                    rhs[r] = inv_overflow[r] ? (acc / a[r][r]) : (acc * a[r][r]);
                }
                for (std::size_t r = 0; r < N; ++r) {
                    solution_soa_ptrs[r][e] = rhs[r];
                }
            } else {
                T sol[N];
                for (std::size_t idx = N; idx > 0; --idx) {
                    const std::size_t r = idx - 1;
                    T acc = rhs[r];
                    for (std::size_t c = r + 1; c < N; ++c) {
                        acc -= a[r][c] * sol[c];
                    }
                    sol[r] = inv_overflow[r] ? (acc / a[r][r]) : (acc * a[r][r]);
                }
                for (std::size_t r = 0; r < N; ++r) {
                    solution_soa_ptrs[r][e] = sol[r];
                }
            }
            return BatchSolveResult{true, 0};
        }

        template<std::size_t N, typename T, typename PivotIndexT, typename MatAcc, typename LuAcc, typename PivAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult lu_factor_batched_soa_scalar_elem(
            const MatAcc& matrix_soa_ptrs,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            std::size_t e
        ) noexcept {
            T a[N][N];
            T row_scale[N];
            bool nonfinite_mat = false;
            for (std::size_t r = 0; r < N; ++r) {
                T rmax{0};
                for (std::size_t c = 0; c < N; ++c) {
                    const T val = matrix_soa_ptrs[r * N + c][e];
                    a[r][c] = val;
                    const T aval = std::abs(val);
                    if (!std::isfinite(aval)) {
                        nonfinite_mat = true;
                    } else if (aval > rmax) {
                        rmax = aval;
                    }
                }
                row_scale[r] = rmax;
            }
            if (nonfinite_mat) {
                return BatchSolveResult{false, e};
            }
            constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};
            bool elem_singular = false;
            PivotIndexT piv_stage[N > 1 ? N - 1 : 1]{};

            for (std::size_t i = 0; i < N; ++i) {
                std::size_t pivot_row = i;
                T best_abs = std::abs(a[i][i]);
                bool best_nan = !std::isfinite(best_abs);
                for (std::size_t k = i + 1; k < N; ++k) {
                    const T cand_abs = std::abs(a[k][i]);
                    if (std::isfinite(cand_abs) && (best_nan || cand_abs > best_abs)) {
                        best_abs = cand_abs;
                        best_nan = false;
                        pivot_row = k;
                    }
                }
                if (i + 1 < N) {
                    piv_stage[i] = static_cast<PivotIndexT>(pivot_row);
                }
                if (pivot_row != i) {
                    for (std::size_t c = 0; c < N; ++c) {
                        const T tmp = a[i][c];
                        a[i][c] = a[pivot_row][c];
                        a[pivot_row][c] = tmp;
                    }
                    const T tmp_s = row_scale[i];
                    row_scale[i] = row_scale[pivot_row];
                    row_scale[pivot_row] = tmp_s;
                }

                const T diag = a[i][i];
                const T sing_tol = row_scale[i] * rel_eps;
                bool is_sing = !std::isfinite(diag) || !(row_scale[i] > T{0}) || !(std::abs(diag) > sing_tol);
                const T safe_diag = is_sing ? T{1} : diag;
                T inv_diag = T{1} / safe_diag;
                if (!std::isfinite(inv_diag)) {
                    is_sing = true;
                    inv_diag = T{1};
                }
                if (is_sing) {
                    elem_singular = true;
                }
                a[i][i] = inv_diag;

                for (std::size_t k = i + 1; k < N; ++k) {
                    const T factor = a[k][i] * inv_diag;
                    a[k][i] = factor;
                    for (std::size_t c = i + 1; c < N; ++c) {
                        a[k][c] -= factor * a[i][c];
                    }
                }
            }

            if (elem_singular) {
                return BatchSolveResult{false, e};
            }

            for (std::size_t r = 0; r < N; ++r) {
                for (std::size_t c = 0; c < N; ++c) {
                    lu_factors_soa_ptrs[r * N + c][e] = a[r][c];
                }
            }
            if constexpr (N > 1) {
                for (std::size_t i = 0; i + 1 < N; ++i) {
                    pivot_indices_soa_ptrs[i][e] = piv_stage[i];
                }
            }
            return BatchSolveResult{true, 0};
        }

        template<std::size_t N, typename T, typename MatAcc, typename RhsAcc, typename SolAcc>
        [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa_impl(
            const MatAcc& matrix_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t batch_size
        ) {
            static_assert(N >= 1 && N <= 32, "keisan: solve_batched_soa<N> requires 1 <= N <= 32");
            auto simd_chunk = [&](std::size_t e) -> BatchSolveResult {
                if constexpr (simd::is_supported_v<T>) {
                    using V = simd::SimdVec<T>;
                    using M = typename V::mask_type;
                    constexpr std::size_t W = V::width;
                    const V max_finite(std::numeric_limits<T>::max());
                    constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};

                    V a[N][N];
                    V rhs[N];
                    V row_scale[N];
                    M nonfinite_mat(false);
                    for (std::size_t r = 0; r < N; ++r) {
                        V rmax(T{0});
                        for (std::size_t c = 0; c < N; ++c) {
                            const V val = V::loadu(matrix_soa_ptrs[r * N + c] + e);
                            a[r][c] = val;
                            const V aval = simd::abs(val);
                            nonfinite_mat = nonfinite_mat || !(aval <= max_finite);
                            rmax = simd::select(aval > rmax, aval, rmax);
                        }
                        row_scale[r] = rmax;
                        rhs[r] = V::loadu(rhs_soa_ptrs[r] + e);
                    }

                    M chunk_singular = nonfinite_mat;
                    M inv_overflow[N]{};
                    for (std::size_t i = 0; i < N; ++i) {
                        V abs_i = simd::abs(a[i][i]);
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V abs_k = simd::abs(a[k][i]);
                            const M i_nan = (abs_i != abs_i);
                            const M k_ok = (abs_k == abs_k);
                            const M do_swap = (abs_k > abs_i) || (i_nan && k_ok);
                            abs_i = simd::select(do_swap, abs_k, abs_i);
                            for (std::size_t c = i; c < N; ++c) {
                                const V ai = a[i][c];
                                const V ak = a[k][c];
                                a[i][c] = simd::select(do_swap, ak, ai);
                                a[k][c] = simd::select(do_swap, ai, ak);
                            }
                            const V bi = rhs[i];
                            const V bk = rhs[k];
                            rhs[i] = simd::select(do_swap, bk, bi);
                            rhs[k] = simd::select(do_swap, bi, bk);
                            const V si = row_scale[i];
                            const V sk = row_scale[k];
                            row_scale[i] = simd::select(do_swap, sk, si);
                            row_scale[k] = simd::select(do_swap, si, sk);
                        }

                        const V diag = a[i][i];
                        const V sing_tol = row_scale[i] * V(rel_eps);
                        const M is_sing = nonfinite_mat || !(row_scale[i] > V(T{0})) || !(abs_i > sing_tol) || !(abs_i <= max_finite);
                        chunk_singular = chunk_singular || is_sing;
                        const V safe_diag = simd::select(is_sing, V(T{1}), diag);
                        const V inv_diag = V(T{1}) / safe_diag;
                        const M inv_ovf = !(simd::abs(inv_diag) <= max_finite);
                        inv_overflow[i] = inv_ovf;
                        a[i][i] = simd::select(inv_ovf, safe_diag, inv_diag);

                        const bool any_inv_ovf = simd::any_of(inv_ovf);
                        const V safe_inv = any_inv_ovf ? simd::select(inv_ovf, V(T{0}), inv_diag) : inv_diag;
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V factor = any_inv_ovf
                                ? simd::select(inv_ovf, a[k][i] / safe_diag, a[k][i] * safe_inv)
                                : (a[k][i] * inv_diag);
                            for (std::size_t c = i + 1; c < N; ++c) {
                                a[k][c] -= factor * a[i][c];
                            }
                            rhs[k] -= factor * rhs[i];
                        }
                    }

                    V sol[N];
                    for (std::size_t idx = N; idx > 0; --idx) {
                        const std::size_t r = idx - 1;
                        V acc = rhs[r];
                        for (std::size_t c = r + 1; c < N; ++c) {
                            acc -= a[r][c] * sol[c];
                        }
                        if (simd::any_of(inv_overflow[r])) [[unlikely]] {
                            const V safe_inv = simd::select(inv_overflow[r], V(T{0}), a[r][r]);
                            sol[r] = simd::select(inv_overflow[r], acc / a[r][r], acc * safe_inv);
                        } else {
                            sol[r] = acc * a[r][r];
                        }
                    }

                    if (!simd::any_of(chunk_singular)) [[likely]] {
                        for (std::size_t r = 0; r < N; ++r) {
                            sol[r].storeu(solution_soa_ptrs[r] + e);
                        }
                        return BatchSolveResult{true, 0};
                    }
                    const std::size_t first_lane = simd::first_true_lane(chunk_singular);
                    for (std::size_t r = 0; r < N; ++r) {
                        T sol_tmp[W];
                        sol[r].storeu(sol_tmp);
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            if (!chunk_singular[lane]) {
                                solution_soa_ptrs[r][e + lane] = sol_tmp[lane];
                            }
                        }
                    }
                    return BatchSolveResult{false, e + first_lane};
                } else {
                    (void)e;
                    return BatchSolveResult{true, 0};
                }
            };
            auto scalar_elem = [&](std::size_t e) -> BatchSolveResult {
                return detail::solve_batched_soa_scalar_elem<N, T>(
                    matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, e);
            };
            return detail::run_batched_soa_kernel<T>(batch_size, simd_chunk, scalar_elem);
        }
    } // namespace detail

    // Non-throwing batched NxN linear system solver (row-equilibrated singularity check,
    // does not mutate solution_soa_ptrs for singular batch elements).
    template<std::size_t N, typename T>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa(
        const T* const* matrix_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size
    ) {
        return detail::try_solve_batched_soa_impl<N, T>(matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, batch_size);
    }

    template<std::size_t N, typename T>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaBatchView<std::type_identity_t<const T>, N> rhs,
        SoaBatchView<T, N> solutions
    ) {
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), rhs.batch_size(), "keisan: try_solve_batched_soa batch size mismatch");
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), solutions.batch_size(), "keisan: try_solve_batched_soa batch size mismatch");
        return detail::try_solve_batched_soa_impl<N, T>(matrices, rhs, solutions, matrices.batch_size());
    }

    template<std::size_t N, typename MatrixPtr, typename RhsPtr, typename SolutionPtr,
             std::size_t MatrixExtent, std::size_t RhsExtent, std::size_t SolutionExtent>
        requires (std::is_pointer_v<MatrixPtr> &&
                  std::is_pointer_v<RhsPtr> &&
                  std::is_pointer_v<SolutionPtr> &&
                  std::is_convertible_v<MatrixPtr, const std::remove_pointer_t<SolutionPtr>*> &&
                  std::is_convertible_v<RhsPtr, const std::remove_pointer_t<SolutionPtr>*>)
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa(
        std::span<MatrixPtr, MatrixExtent> matrix_soa_ptrs,
        std::span<RhsPtr, RhsExtent> rhs_soa_ptrs,
        std::span<SolutionPtr, SolutionExtent> solution_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: try_solve_batched_soa<N> requires 1 <= N <= 32");
        if (matrix_soa_ptrs.size() < N * N || rhs_soa_ptrs.size() < N || solution_soa_ptrs.size() < N) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_solve_batched_soa span size too small");
            return BatchSolveResult{false, 0};
        }
        using T = std::remove_pointer_t<SolutionPtr>;
        return try_solve_batched_soa<N, T>(matrix_soa_ptrs.data(), rhs_soa_ptrs.data(), solution_soa_ptrs.data(), batch_size);
    }

    namespace detail {
        KEISAN_HOST_DEVICE inline void format_batch_singular_msg(
            char (&buf)[96],
            const char* prefix,
            std::size_t idx
        ) noexcept {
            std::size_t pos = 0;
            while (prefix[pos] != '\0' && pos < 70) {
                buf[pos] = prefix[pos];
                ++pos;
            }
            char digits[24];
            std::size_t d = 0;
            if (idx == 0) {
                digits[d++] = '0';
            } else {
                while (idx > 0 && d < 24) {
                    digits[d++] = static_cast<char>('0' + (idx % 10));
                    idx /= 10;
                }
            }
            while (d > 0 && pos < 95) {
                buf[pos++] = digits[--d];
            }
            buf[pos] = '\0';
        }
    } // namespace detail

    template<std::size_t N, typename T>
    KEISAN_HOST_DEVICE inline void solve_batched_soa(
        const T* const* matrix_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: solve_batched_soa<N> requires 1 <= N <= 32");
        const BatchSolveResult res = try_solve_batched_soa<N, T>(
            matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, batch_size);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in solve_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<std::size_t N, typename MatrixPtr, typename RhsPtr, typename SolutionPtr,
             std::size_t MatrixExtent, std::size_t RhsExtent, std::size_t SolutionExtent>
        requires (std::is_pointer_v<MatrixPtr> &&
                  std::is_pointer_v<RhsPtr> &&
                  std::is_pointer_v<SolutionPtr> &&
                  std::is_convertible_v<MatrixPtr, const std::remove_pointer_t<SolutionPtr>*> &&
                  std::is_convertible_v<RhsPtr, const std::remove_pointer_t<SolutionPtr>*>)
    KEISAN_HOST_DEVICE inline void solve_batched_soa(
        std::span<MatrixPtr, MatrixExtent> matrix_soa_ptrs,
        std::span<RhsPtr, RhsExtent> rhs_soa_ptrs,
        std::span<SolutionPtr, SolutionExtent> solution_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: solve_batched_soa<N> requires 1 <= N <= 32");
        if (matrix_soa_ptrs.size() < N * N || rhs_soa_ptrs.size() < N || solution_soa_ptrs.size() < N) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: solve_batched_soa span size too small");
            return;
        }
        using T = std::remove_pointer_t<SolutionPtr>;
        solve_batched_soa<N, T>(matrix_soa_ptrs.data(), rhs_soa_ptrs.data(), solution_soa_ptrs.data(), batch_size);
    }

    template<std::size_t N, typename T>
    KEISAN_HOST_DEVICE inline void solve_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaBatchView<std::type_identity_t<const T>, N> rhs,
        SoaBatchView<T, N> solutions
    ) {
        const BatchSolveResult res = try_solve_batched_soa<N, T>(matrices, rhs, solutions);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in solve_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    namespace detail {
        template<std::size_t N, typename T, typename PivotIndexT, typename MatAcc, typename LuAcc, typename PivAcc>
        [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa_impl(
            const MatAcc& matrix_soa_ptrs,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            std::size_t batch_size
        ) {
            static_assert(N >= 1 && N <= 32, "keisan: lu_factor_batched_soa<N> requires 1 <= N <= 32");
            auto simd_chunk = [&](std::size_t e) -> BatchSolveResult {
                if constexpr (simd::is_supported_v<T>) {
                    using V = simd::SimdVec<T>;
                    using M = typename V::mask_type;
                    constexpr std::size_t W = V::width;
                    const V max_finite(std::numeric_limits<T>::max());
                    constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};

                    V a[N][N];
                    V row_scale[N];
                    M nonfinite_mat(false);
                    for (std::size_t r = 0; r < N; ++r) {
                        V rmax(T{0});
                        for (std::size_t c = 0; c < N; ++c) {
                            const V val = V::loadu(matrix_soa_ptrs[r * N + c] + e);
                            a[r][c] = val;
                            const V aval = simd::abs(val);
                            nonfinite_mat = nonfinite_mat || !(aval <= max_finite);
                            rmax = simd::select(aval > rmax, aval, rmax);
                        }
                        row_scale[r] = rmax;
                    }

                    M chunk_singular = nonfinite_mat;
                    PivotIndexT piv_stage[N > 1 ? N - 1 : 1][W]{};
                    for (std::size_t i = 0; i < N; ++i) {
                        V abs_i = simd::abs(a[i][i]);
                        V piv_v(static_cast<T>(i));
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V abs_k = simd::abs(a[k][i]);
                            const M i_nan = (abs_i != abs_i);
                            const M k_ok = (abs_k == abs_k);
                            const M is_better = (abs_k > abs_i) || (i_nan && k_ok);
                            abs_i = simd::select(is_better, abs_k, abs_i);
                            piv_v = simd::select(is_better, V(static_cast<T>(k)), piv_v);
                        }
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const M do_swap = (piv_v == V(static_cast<T>(k)));
                            for (std::size_t c = 0; c < N; ++c) {
                                const V ai = a[i][c];
                                const V ak = a[k][c];
                                a[i][c] = simd::select(do_swap, ak, ai);
                                a[k][c] = simd::select(do_swap, ai, ak);
                            }
                            const V si = row_scale[i];
                            const V sk = row_scale[k];
                            row_scale[i] = simd::select(do_swap, sk, si);
                            row_scale[k] = simd::select(do_swap, si, sk);
                        }

                        if constexpr (N > 1) {
                            if (i + 1 < N) {
                                T piv_tmp[W];
                                piv_v.storeu(piv_tmp);
                                for (std::size_t lane = 0; lane < W; ++lane) {
                                    piv_stage[i][lane] = static_cast<PivotIndexT>(piv_tmp[lane]);
                                }
                            }
                        }

                        const V diag = a[i][i];
                        const V sing_tol = row_scale[i] * V(rel_eps);
                        const M is_sing_base = nonfinite_mat || !(row_scale[i] > V(T{0})) || !(abs_i > sing_tol) || !(abs_i <= max_finite);
                        const V safe_diag = simd::select(is_sing_base, V(T{1}), diag);
                        const V raw_inv_diag = V(T{1}) / safe_diag;
                        const M inv_ovf = !(simd::abs(raw_inv_diag) <= max_finite);
                        const M is_sing = is_sing_base || inv_ovf;
                        chunk_singular = chunk_singular || is_sing;
                        const V inv_diag = simd::select(inv_ovf, V(T{1}), raw_inv_diag);
                        a[i][i] = inv_diag;

                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V factor = a[k][i] * inv_diag;
                            a[k][i] = factor;
                            for (std::size_t c = i + 1; c < N; ++c) {
                                a[k][c] -= factor * a[i][c];
                            }
                        }
                    }

                    if (!simd::any_of(chunk_singular)) [[likely]] {
                        for (std::size_t r = 0; r < N; ++r) {
                            for (std::size_t c = 0; c < N; ++c) {
                                a[r][c].storeu(lu_factors_soa_ptrs[r * N + c] + e);
                            }
                        }
                        if constexpr (N > 1) {
                            for (std::size_t i = 0; i + 1 < N; ++i) {
                                for (std::size_t lane = 0; lane < W; ++lane) {
                                    pivot_indices_soa_ptrs[i][e + lane] = piv_stage[i][lane];
                                }
                            }
                        }
                        return BatchSolveResult{true, 0};
                    }
                    const std::size_t first_lane = simd::first_true_lane(chunk_singular);
                    for (std::size_t r = 0; r < N; ++r) {
                        for (std::size_t c = 0; c < N; ++c) {
                            T tmp[W];
                            a[r][c].storeu(tmp);
                            for (std::size_t lane = 0; lane < W; ++lane) {
                                if (!chunk_singular[lane]) {
                                    lu_factors_soa_ptrs[r * N + c][e + lane] = tmp[lane];
                                }
                            }
                        }
                    }
                    if constexpr (N > 1) {
                        for (std::size_t i = 0; i + 1 < N; ++i) {
                            for (std::size_t lane = 0; lane < W; ++lane) {
                                if (!chunk_singular[lane]) {
                                    pivot_indices_soa_ptrs[i][e + lane] = piv_stage[i][lane];
                                }
                            }
                        }
                    }
                    return BatchSolveResult{false, e + first_lane};
                } else {
                    (void)e;
                    return BatchSolveResult{true, 0};
                }
            };
            auto scalar_elem = [&](std::size_t e) -> BatchSolveResult {
                return detail::lu_factor_batched_soa_scalar_elem<N, T, PivotIndexT>(
                    matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, e);
            };
            return detail::run_batched_soa_kernel<T>(batch_size, simd_chunk, scalar_elem);
        }
    } // namespace detail

    // Non-throwing batched LU factorization in SoA layout: P A = L U.
    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        const T* const* matrix_soa_ptrs,
        T* const* lu_factors_soa_ptrs,
        PivotIndexT* const* pivot_indices_soa_ptrs,
        std::size_t batch_size
    ) {
        return detail::try_lu_factor_batched_soa_impl<N, T, PivotIndexT>(
            matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, batch_size);
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaBatchView<T, N * N> lu_factors,
        SoaBatchView<PivotIndexT, (N > 1 ? N - 1 : 0)> pivot_indices
    ) {
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), lu_factors.batch_size(), "keisan: try_lu_factor_batched_soa batch size mismatch");
        if constexpr (N > 1) {
            KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), pivot_indices.batch_size(), "keisan: try_lu_factor_batched_soa pivot batch size mismatch");
        }
        return detail::try_lu_factor_batched_soa_impl<N, T, PivotIndexT>(
            matrices, lu_factors, pivot_indices, matrices.batch_size());
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaLuWorkspace<N, T, PivotIndexT>& workspace
    ) {
        return try_lu_factor_batched_soa<N, T, PivotIndexT>(
            matrices, workspace.lu_factors(), workspace.pivot_indices());
    }

    template<std::size_t N, typename MatrixPtr, typename LuPtr, typename PivotPtr,
             std::size_t MatrixExtent, std::size_t LuExtent, std::size_t PivotExtent>
        requires (std::is_pointer_v<MatrixPtr> &&
                  std::is_pointer_v<LuPtr> &&
                  std::is_pointer_v<PivotPtr> &&
                  std::is_convertible_v<MatrixPtr, const std::remove_pointer_t<LuPtr>*>)
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        std::span<MatrixPtr, MatrixExtent> matrix_soa_ptrs,
        std::span<LuPtr, LuExtent> lu_factors_soa_ptrs,
        std::span<PivotPtr, PivotExtent> pivot_indices_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: try_lu_factor_batched_soa<N> requires 1 <= N <= 32");
        constexpr std::size_t req_piv = (N > 1) ? (N - 1) : 0;
        if (matrix_soa_ptrs.size() < N * N || lu_factors_soa_ptrs.size() < N * N || pivot_indices_soa_ptrs.size() < req_piv) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_lu_factor_batched_soa span size too small");
            return BatchSolveResult{false, 0};
        }
        using T = std::remove_pointer_t<LuPtr>;
        using PivotIndexT = std::remove_pointer_t<PivotPtr>;
        return try_lu_factor_batched_soa<N, T, PivotIndexT>(matrix_soa_ptrs.data(), lu_factors_soa_ptrs.data(), pivot_indices_soa_ptrs.data(), batch_size);
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        const T* const* matrix_soa_ptrs,
        T* const* lu_factors_soa_ptrs,
        PivotIndexT* const* pivot_indices_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: lu_factor_batched_soa<N> requires 1 <= N <= 32");
        const BatchSolveResult res = try_lu_factor_batched_soa<N, T, PivotIndexT>(
            matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, batch_size);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in lu_factor_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<std::size_t N, typename MatrixPtr, typename LuPtr, typename PivotPtr,
             std::size_t MatrixExtent, std::size_t LuExtent, std::size_t PivotExtent>
        requires (std::is_pointer_v<MatrixPtr> &&
                  std::is_pointer_v<LuPtr> &&
                  std::is_pointer_v<PivotPtr> &&
                  std::is_convertible_v<MatrixPtr, const std::remove_pointer_t<LuPtr>*>)
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        std::span<MatrixPtr, MatrixExtent> matrix_soa_ptrs,
        std::span<LuPtr, LuExtent> lu_factors_soa_ptrs,
        std::span<PivotPtr, PivotExtent> pivot_indices_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: lu_factor_batched_soa<N> requires 1 <= N <= 32");
        constexpr std::size_t req_piv = (N > 1) ? (N - 1) : 0;
        if (matrix_soa_ptrs.size() < N * N || lu_factors_soa_ptrs.size() < N * N || pivot_indices_soa_ptrs.size() < req_piv) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: lu_factor_batched_soa span size too small");
            return;
        }
        using T = std::remove_pointer_t<LuPtr>;
        using PivotIndexT = std::remove_pointer_t<PivotPtr>;
        lu_factor_batched_soa<N, T, PivotIndexT>(matrix_soa_ptrs.data(), lu_factors_soa_ptrs.data(), pivot_indices_soa_ptrs.data(), batch_size);
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaBatchView<T, N * N> lu_factors,
        SoaBatchView<PivotIndexT, (N > 1 ? N - 1 : 0)> pivot_indices
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: lu_factor_batched_soa<N> requires 1 <= N <= 32");
        const BatchSolveResult res = try_lu_factor_batched_soa<N, T, PivotIndexT>(
            matrices, lu_factors, pivot_indices);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in lu_factor_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> matrices,
        SoaLuWorkspace<N, T, PivotIndexT>& workspace
    ) {
        lu_factor_batched_soa<N, T, PivotIndexT>(
            matrices, workspace.lu_factors(), workspace.pivot_indices());
    }

    namespace detail {
        template<std::size_t N, typename T, typename PivotIndexT,
                 typename LuAcc, typename PivAcc, typename RhsAcc, typename SolAcc>
        KEISAN_HOST_DEVICE inline void lu_solve_batched_soa_impl(
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t batch_size
        ) {
            static_assert(N >= 1 && N <= 32, "keisan: lu_solve_batched_soa<N> requires 1 <= N <= 32");
            if (batch_size == 0) return;

            std::size_t simd_end = 0;

            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                using M = typename V::mask_type;
                constexpr std::size_t W = V::width;
                const std::size_t num_chunks = batch_size / W;
                simd_end = num_chunks * W;

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
                #pragma omp parallel for schedule(static) if(batch_size >= 256)
                for (std::ptrdiff_t chunk_s = 0; chunk_s < static_cast<std::ptrdiff_t>(num_chunks); ++chunk_s) {
                    const std::size_t e = static_cast<std::size_t>(chunk_s) * W;
#else
                for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
                    const std::size_t e = chunk_idx * W;
#endif
                    V rhs[N];
                    for (std::size_t r = 0; r < N; ++r) {
                        rhs[r] = V::loadu(rhs_soa_ptrs[r] + e);
                    }

                    for (std::size_t i = 0; i + 1 < N; ++i) {
                        T piv_tmp[W];
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            const std::size_t p = static_cast<std::size_t>(pivot_indices_soa_ptrs[i][e + lane]);
                            KEISAN_DEVICE_ASSERT(p >= i && p < N, "keisan: invalid pivot index in lu_solve_batched_soa");
                            piv_tmp[lane] = static_cast<T>(p);
                        }
                        const V piv_v = V::loadu(piv_tmp);
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const M do_swap = (piv_v == V(static_cast<T>(k)));
                            const V bi = rhs[i];
                            const V bk = rhs[k];
                            rhs[i] = simd::select(do_swap, bk, bi);
                            rhs[k] = simd::select(do_swap, bi, bk);
                        }
                    }

                    for (std::size_t i = 0; i < N; ++i) {
                        for (std::size_t k = i + 1; k < N; ++k) {
                            const V factor = V::loadu(lu_factors_soa_ptrs[k * N + i] + e);
                            rhs[k] -= factor * rhs[i];
                        }
                    }

                    V sol[N];
                    for (std::size_t idx = N; idx > 0; --idx) {
                        const std::size_t r = idx - 1;
                        V acc = rhs[r];
                        for (std::size_t c = r + 1; c < N; ++c) {
                            const V u_rc = V::loadu(lu_factors_soa_ptrs[r * N + c] + e);
                            acc -= u_rc * sol[c];
                        }
                        const V inv_diag = V::loadu(lu_factors_soa_ptrs[r * N + r] + e);
                        sol[r] = acc * inv_diag;
                    }

                    for (std::size_t r = 0; r < N; ++r) {
                        sol[r].storeu(solution_soa_ptrs[r] + e);
                    }
                }
            }

            const std::size_t tail_count = batch_size - simd_end;
#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            #pragma omp parallel for schedule(static) if(tail_count >= 256)
            for (std::ptrdiff_t offset_s = 0; offset_s < static_cast<std::ptrdiff_t>(tail_count); ++offset_s) {
                const std::size_t e = simd_end + static_cast<std::size_t>(offset_s);
#else
            (void)tail_count;
            for (std::size_t e = simd_end; e < batch_size; ++e) {
#endif
                T rhs[N];
                for (std::size_t r = 0; r < N; ++r) {
                    rhs[r] = rhs_soa_ptrs[r][e];
                }

                for (std::size_t i = 0; i + 1 < N; ++i) {
                    const std::size_t p = static_cast<std::size_t>(pivot_indices_soa_ptrs[i][e]);
                    KEISAN_DEVICE_ASSERT(p >= i && p < N, "keisan: invalid pivot index in lu_solve_batched_soa");
                    if (p != i) {
                        const T tmp = rhs[i];
                        rhs[i] = rhs[p];
                        rhs[p] = tmp;
                    }
                }

                for (std::size_t i = 0; i < N; ++i) {
                    for (std::size_t k = i + 1; k < N; ++k) {
                        rhs[k] -= lu_factors_soa_ptrs[k * N + i][e] * rhs[i];
                    }
                }

                T sol[N];
                for (std::size_t idx = N; idx > 0; --idx) {
                    const std::size_t r = idx - 1;
                    T acc = rhs[r];
                    for (std::size_t c = r + 1; c < N; ++c) {
                        acc -= lu_factors_soa_ptrs[r * N + c][e] * sol[c];
                    }
                    sol[r] = acc * lu_factors_soa_ptrs[r * N + r][e];
                }

                for (std::size_t r = 0; r < N; ++r) {
                    solution_soa_ptrs[r][e] = sol[r];
                }
            }
        }
    } // namespace detail

    // Solve batched NxN linear systems using pre-factored SoA LU factors and pivot indices.
    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        const T* const* lu_factors_soa_ptrs,
        const PivotIndexT* const* pivot_indices_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size
    ) {
        detail::lu_solve_batched_soa_impl<N, T, PivotIndexT>(
            lu_factors_soa_ptrs, pivot_indices_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, batch_size);
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        SoaBatchView<std::type_identity_t<const T>, N * N> lu_factors,
        SoaBatchView<PivotIndexT, (N > 1 ? N - 1 : 0)> pivot_indices,
        SoaBatchView<std::type_identity_t<const T>, N> rhs,
        SoaBatchView<T, N> solutions
    ) {
        KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), rhs.batch_size(), "keisan: lu_solve_batched_soa batch size mismatch");
        KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), solutions.batch_size(), "keisan: lu_solve_batched_soa batch size mismatch");
        if constexpr (N > 1) {
            KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), pivot_indices.batch_size(), "keisan: lu_solve_batched_soa pivot batch size mismatch");
        }
        detail::lu_solve_batched_soa_impl<N, T, std::remove_const_t<PivotIndexT>>(
            lu_factors, pivot_indices, rhs, solutions, lu_factors.batch_size());
    }

    template<std::size_t N, typename T, typename PivotIndexT = std::uint8_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        const SoaLuWorkspace<N, T, PivotIndexT>& workspace,
        SoaBatchView<std::type_identity_t<const T>, N> rhs,
        SoaBatchView<T, N> solutions
    ) {
        lu_solve_batched_soa<N, T, const PivotIndexT>(
            workspace.lu_factors(), workspace.pivot_indices(), rhs, solutions);
    }

    template<std::size_t N, typename LuPtr, typename PivotPtr, typename RhsPtr, typename SolutionPtr,
             std::size_t LuExtent, std::size_t PivotExtent, std::size_t RhsExtent, std::size_t SolutionExtent>
        requires (std::is_pointer_v<LuPtr> &&
                  std::is_pointer_v<PivotPtr> &&
                  std::is_pointer_v<RhsPtr> &&
                  std::is_pointer_v<SolutionPtr> &&
                  std::is_convertible_v<LuPtr, const std::remove_pointer_t<SolutionPtr>*> &&
                  std::is_convertible_v<RhsPtr, const std::remove_pointer_t<SolutionPtr>*>)
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        std::span<LuPtr, LuExtent> lu_factors_soa_ptrs,
        std::span<PivotPtr, PivotExtent> pivot_indices_soa_ptrs,
        std::span<RhsPtr, RhsExtent> rhs_soa_ptrs,
        std::span<SolutionPtr, SolutionExtent> solution_soa_ptrs,
        std::size_t batch_size
    ) {
        static_assert(N >= 1 && N <= 32, "keisan: lu_solve_batched_soa<N> requires 1 <= N <= 32");
        constexpr std::size_t req_piv = (N > 1) ? (N - 1) : 0;
        if (lu_factors_soa_ptrs.size() < N * N || pivot_indices_soa_ptrs.size() < req_piv || rhs_soa_ptrs.size() < N || solution_soa_ptrs.size() < N) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: lu_solve_batched_soa span size too small");
            return;
        }
        using T = std::remove_pointer_t<SolutionPtr>;
        using PivotIndexT = std::remove_const_t<std::remove_pointer_t<PivotPtr>>;
        lu_solve_batched_soa<N, T, PivotIndexT>(lu_factors_soa_ptrs.data(), pivot_indices_soa_ptrs.data(), rhs_soa_ptrs.data(), solution_soa_ptrs.data(), batch_size);
    }

    // ============================================================================
    // Runtime-N Batched SoA Linear Solvers & LU Factorization (arbitrary N >= 1)
    // ============================================================================

    template<typename T>
    class SoaDynamicBatchView {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;

        constexpr SoaDynamicBatchView() noexcept = default;

        constexpr SoaDynamicBatchView(T* data, std::size_t num_components, std::size_t batch_size)
            : data_(data), components_(num_components), batch_size_(batch_size), stride_(batch_size) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && num_components > 0) {
                if (data == nullptr) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaDynamicBatchView null data pointer");
                    return;
                }
                std::size_t total_elems = 0;
                if (!detail::bsoa_checked_mul(num_components, batch_size, total_elems)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaDynamicBatchView size overflow");
                    return;
                }
                (void)total_elems;
            }
#endif
        }

        constexpr SoaDynamicBatchView(
            T* data,
            std::size_t num_components,
            std::size_t batch_size,
            std::size_t component_stride
        )
            : data_(data), components_(num_components), batch_size_(batch_size), stride_(component_stride) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && num_components > 0) {
                if (data == nullptr) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaDynamicBatchView null data pointer");
                    return;
                }
                if (component_stride < batch_size) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaDynamicBatchView component_stride must be >= batch_size");
                    return;
                }
                std::size_t total_elems = 0;
                if (!detail::bsoa_checked_mul(num_components, component_stride, total_elems)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaDynamicBatchView stride size overflow");
                    return;
                }
                (void)total_elems;
            }
#endif
        }

        constexpr SoaDynamicBatchView(
            std::span<T> buffer,
            std::size_t num_components,
            std::size_t batch_size
        )
            : data_(buffer.data()), components_(num_components), batch_size_(batch_size), stride_(batch_size) {
#if !defined(KEISAN_NO_CHECKS)
            if (batch_size > 0 && num_components > 0) {
                std::size_t total_elems = 0;
                if (!detail::bsoa_checked_mul(num_components, batch_size, total_elems)) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaDynamicBatchView batch_size overflow");
                    return;
                }
                if (buffer.size() < total_elems) [[unlikely]] {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaDynamicBatchView buffer smaller than num_components * batch_size");
                    return;
                }
            }
#endif
        }

        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr SoaDynamicBatchView(const SoaDynamicBatchView<U>& other) noexcept
            : data_(other.data()),
              components_(other.num_components()),
              batch_size_(other.batch_size()),
              stride_(other.component_stride()) {}

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::size_t num_components() const noexcept { return components_; }
        [[nodiscard]] constexpr std::size_t batch_size() const noexcept { return batch_size_; }
        [[nodiscard]] constexpr std::size_t component_stride() const noexcept { return stride_; }

        [[nodiscard]] constexpr T* operator[](std::size_t comp) const noexcept {
            KEISAN_ASSERT_MSG(comp < components_, "keisan: SoaDynamicBatchView component index out of bounds");
            return data_ + comp * stride_;
        }

        [[nodiscard]] constexpr std::span<T> component(std::size_t comp) const noexcept {
            return std::span<T>((*this)[comp], batch_size_);
        }

    private:
        T* data_ = nullptr;
        std::size_t components_ = 0;
        std::size_t batch_size_ = 0;
        std::size_t stride_ = 0;
    };

    namespace detail {
        template<typename U>
        KEISAN_HOST_DEVICE inline U* bsoa_start_array_lifetime(std::byte* base, std::size_t count) noexcept {
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
            return std::start_lifetime_as_array<U>(static_cast<void*>(base), count);
#else
            return ::new (static_cast<void*>(base)) U[count];
#endif
        }

        template<typename T>
        [[nodiscard]] constexpr std::size_t bsoa_active_lane_width() noexcept {
            if constexpr (simd::is_supported_v<T>) {
                return simd::SimdVec<T>::width;
            } else {
                return 1;
            }
        }

        template<typename T, typename PivotIndexT>
        [[nodiscard]] constexpr SoaDynamicScratchLayout bsoa_compute_scratch_layout_or_throw(
            BatchedSoaKernelKind kind,
            std::size_t n,
            std::size_t max_threads
        ) {
            SoaDynamicScratchLayout layout{};
            const BatchedSoaCheckStatus st = compute_dynamic_scratch_layout_checked(
                kind,
                n,
                bsoa_active_lane_width<T>(),
                max_threads,
                sizeof(T),
                alignof(T),
                sizeof(PivotIndexT),
                alignof(PivotIndexT),
                layout
            );
            if (st == BatchedSoaCheckStatus::overflow) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: batched SoA runtime-N scratch size overflow");
            } else if (st != BatchedSoaCheckStatus::ok) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: batched SoA runtime-N invalid scratch layout parameters");
            }
            return layout;
        }

        template<typename T, typename PivotIndexT>
        [[nodiscard]] constexpr SoaDynamicLuLayout bsoa_compute_lu_layout_or_throw(
            std::size_t n,
            std::size_t batch_size
        ) {
            SoaDynamicLuLayout layout{};
            const BatchedSoaCheckStatus st = compute_dynamic_lu_workspace_layout_checked(
                n,
                batch_size,
                sizeof(T),
                alignof(T),
                sizeof(PivotIndexT),
                alignof(PivotIndexT),
                static_cast<std::size_t>(std::numeric_limits<PivotIndexT>::max()),
                layout
            );
            if (st == BatchedSoaCheckStatus::overflow) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: SoaDynamicLuWorkspace required_bytes overflow");
            } else if (st == BatchedSoaCheckStatus::pivot_type_overflow) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaDynamicLuWorkspace PivotIndexT cannot represent N - 1");
            } else if (st != BatchedSoaCheckStatus::ok) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaDynamicLuWorkspace invalid dimension N");
            }
            return layout;
        }

        KEISAN_HOST_DEVICE inline std::byte* bsoa_align_scratch_base(
            std::span<std::byte> scratch,
            const SoaDynamicScratchLayout& layout
        ) noexcept {
            const std::uintptr_t raw_addr = reinterpret_cast<std::uintptr_t>(scratch.data());
            const std::uintptr_t mask = static_cast<std::uintptr_t>(layout.slice_align - 1);
            const std::uintptr_t aligned_addr = (raw_addr + mask) & ~mask;
            const std::size_t pad = static_cast<std::size_t>(aligned_addr - raw_addr);
            return scratch.data() + pad;
        }

        template<typename T, typename SimdChunkFn, typename ScalarElemFn>
        KEISAN_HOST_DEVICE inline BatchSolveResult run_batched_soa_dynamic_kernel(
            std::size_t batch_size,
            std::size_t max_threads,
            SimdChunkFn&& simd_chunk_fn,
            ScalarElemFn&& scalar_elem_fn
        ) {
            if (batch_size == 0) {
                return BatchSolveResult{true, 0};
            }

            const std::size_t w = bsoa_active_lane_width<T>();
            const std::size_t num_chunks = simd::is_supported_v<T> ? (batch_size / w) : 0;
            const std::size_t simd_end = num_chunks * w;
            const std::size_t tail_count = batch_size - simd_end;

            bool any_failed = false;
            std::size_t min_failed_idx = batch_size;
            auto record_fail = [&](bool& dst_failed, std::size_t& dst_min, std::size_t idx) noexcept {
                if (!dst_failed || idx < dst_min) {
                    dst_failed = true;
                    dst_min = idx;
                }
            };

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
            const std::size_t max_work = (num_chunks > tail_count) ? num_chunks : tail_count;
            const std::size_t total_work = num_chunks + tail_count;
            const std::size_t eff_cap = (max_threads == 0) ? 1 : max_threads;
            const int omp_max = omp_get_max_threads();
            const std::size_t omp_cap = (omp_max > 0) ? static_cast<std::size_t>(omp_max) : 1;
            std::size_t eff_threads = eff_cap;
            if (eff_threads > omp_cap) {
                eff_threads = omp_cap;
            }
            if (eff_threads > total_work) {
                eff_threads = total_work;
            }
            if (eff_threads > 1 && max_work > 0) {
                #pragma omp parallel num_threads(static_cast<int>(eff_threads))
                {
                    const int raw_tid = omp_get_thread_num();
                    const std::size_t tid = (raw_tid >= 0) ? static_cast<std::size_t>(raw_tid) : 0;
                    bool local_failed = false;
                    std::size_t local_min_idx = batch_size;

                    if constexpr (simd::is_supported_v<T>) {
                        #pragma omp for schedule(static) nowait
                        for (std::ptrdiff_t chunk_s = 0; chunk_s < static_cast<std::ptrdiff_t>(num_chunks); ++chunk_s) {
                            const BatchSolveResult res = simd_chunk_fn(static_cast<std::size_t>(chunk_s) * w, tid);
                            if (!res.ok) {
                                record_fail(local_failed, local_min_idx, res.failed_batch_index);
                            }
                        }
                    }

                    #pragma omp for schedule(static)
                    for (std::ptrdiff_t offset_s = 0; offset_s < static_cast<std::ptrdiff_t>(tail_count); ++offset_s) {
                        const BatchSolveResult res = scalar_elem_fn(simd_end + static_cast<std::size_t>(offset_s), tid);
                        if (!res.ok) {
                            record_fail(local_failed, local_min_idx, res.failed_batch_index);
                        }
                    }

                    if (local_failed) {
                        #pragma omp critical
                        record_fail(any_failed, min_failed_idx, local_min_idx);
                    }
                }
                return any_failed ? BatchSolveResult{false, min_failed_idx} : BatchSolveResult{true, 0};
            }
#else
            (void)max_threads;
            (void)tail_count;
#endif
            if constexpr (simd::is_supported_v<T>) {
                for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
                    const BatchSolveResult res = simd_chunk_fn(chunk_idx * w, 0);
                    if (!res.ok) {
                        record_fail(any_failed, min_failed_idx, res.failed_batch_index);
                    }
                }
            } else {
                (void)simd_chunk_fn;
            }

            for (std::size_t e = simd_end; e < batch_size; ++e) {
                const BatchSolveResult res = scalar_elem_fn(e, 0);
                if (!res.ok) {
                    record_fail(any_failed, min_failed_idx, res.failed_batch_index);
                }
            }
            return any_failed ? BatchSolveResult{false, min_failed_idx} : BatchSolveResult{true, 0};
        }

        template<typename T, typename MatAcc, typename RhsAcc, typename SolAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult solve_batched_soa_dynamic_scalar_elem(
            std::size_t n,
            const MatAcc& matrix_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t e,
            const SoaDynamicScratchLayout& layout,
            std::byte* slice
        ) noexcept {
            const std::size_t w = layout.lane_width;
            T* a = bsoa_start_array_lifetime<T>(slice + layout.a_offset, n * n * w);
            T* rhs = bsoa_start_array_lifetime<T>(slice + layout.rhs_offset, n * w);
            T* sol = bsoa_start_array_lifetime<T>(slice + layout.sol_offset, n * w);
            T* row_scale = bsoa_start_array_lifetime<T>(slice + layout.row_scale_offset, n * w);
            std::uint8_t* inv_overflow = bsoa_start_array_lifetime<std::uint8_t>(slice + layout.inv_ovf_offset, n * w);

            constexpr T max_finite = std::numeric_limits<T>::max();
            constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};
            bool nonfinite_mat = false;
            for (std::size_t r = 0; r < n; ++r) {
                T rmax{0};
                for (std::size_t c = 0; c < n; ++c) {
                    const T val = matrix_soa_ptrs[r * n + c][e];
                    a[r * n + c] = val;
                    const T aval = std::abs(val);
                    if (!(aval <= max_finite)) {
                        nonfinite_mat = true;
                    } else if (aval > rmax) {
                        rmax = aval;
                    }
                }
                row_scale[r] = rmax;
                rhs[r] = rhs_soa_ptrs[r][e];
            }
            if (nonfinite_mat) {
                return BatchSolveResult{false, e};
            }

            for (std::size_t i = 0; i < n; ++i) {
                std::size_t pivot_row = i;
                T best_abs = std::abs(a[i * n + i]);
                bool best_nan = !(best_abs <= max_finite) && (best_abs != best_abs);
                for (std::size_t k = i + 1; k < n; ++k) {
                    const T cand_abs = std::abs(a[k * n + i]);
                    const bool cand_finite = (cand_abs <= max_finite);
                    if (cand_finite && (best_nan || cand_abs > best_abs)) {
                        best_abs = cand_abs;
                        best_nan = false;
                        pivot_row = k;
                    }
                }
                if (pivot_row != i) {
                    for (std::size_t c = i; c < n; ++c) {
                        const T tmp = a[i * n + c];
                        a[i * n + c] = a[pivot_row * n + c];
                        a[pivot_row * n + c] = tmp;
                    }
                    const T tmp_b = rhs[i];
                    rhs[i] = rhs[pivot_row];
                    rhs[pivot_row] = tmp_b;
                    const T tmp_s = row_scale[i];
                    row_scale[i] = row_scale[pivot_row];
                    row_scale[pivot_row] = tmp_s;
                }

                const T diag = a[i * n + i];
                const T abs_diag = std::abs(diag);
                if (bsoa_is_singular_pivot(false, row_scale[i], abs_diag, rel_eps, max_finite)) {
                    return BatchSolveResult{false, e};
                }
                const T inv_diag = T{1} / diag;
                const SingularityClassification cls = bsoa_classify_solve_pivot(
                    false, row_scale[i], abs_diag, rel_eps, max_finite, std::abs(inv_diag));
                inv_overflow[i] = cls.use_div_fallback ? static_cast<std::uint8_t>(1) : static_cast<std::uint8_t>(0);
                a[i * n + i] = cls.use_div_fallback ? diag : inv_diag;

                for (std::size_t k = i + 1; k < n; ++k) {
                    const T factor = cls.use_div_fallback ? (a[k * n + i] / diag) : (a[k * n + i] * inv_diag);
                    for (std::size_t c = i + 1; c < n; ++c) {
                        a[k * n + c] = bsoa_elim_step_scalar(a[k * n + c], factor, a[i * n + c]);
                    }
                    rhs[k] = bsoa_elim_step_scalar(rhs[k], factor, rhs[i]);
                }
            }

            for (std::size_t idx = n; idx > 0; --idx) {
                const std::size_t r = idx - 1;
                T acc = rhs[r];
                for (std::size_t c = r + 1; c < n; ++c) {
                    acc = bsoa_elim_step_scalar(acc, a[r * n + c], sol[c]);
                }
                sol[r] = (inv_overflow[r] != 0) ? (acc / a[r * n + r]) : (acc * a[r * n + r]);
            }
            for (std::size_t r = 0; r < n; ++r) {
                solution_soa_ptrs[r][e] = sol[r];
            }
            return BatchSolveResult{true, 0};
        }

        template<typename T, typename MatAcc, typename RhsAcc, typename SolAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult solve_batched_soa_dynamic_simd_chunk(
            std::size_t n,
            const MatAcc& matrix_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t e,
            const SoaDynamicScratchLayout& layout,
            std::byte* slice
        ) noexcept {
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                using M = typename V::mask_type;
                constexpr std::size_t W = V::width;
                const V max_finite(std::numeric_limits<T>::max());
                constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};

                T* a = bsoa_start_array_lifetime<T>(slice + layout.a_offset, n * n * W);
                T* rhs = bsoa_start_array_lifetime<T>(slice + layout.rhs_offset, n * W);
                T* sol = bsoa_start_array_lifetime<T>(slice + layout.sol_offset, n * W);
                T* row_scale = bsoa_start_array_lifetime<T>(slice + layout.row_scale_offset, n * W);
                std::uint8_t* inv_ovf_flags = bsoa_start_array_lifetime<std::uint8_t>(slice + layout.inv_ovf_offset, n * W);

                M nonfinite_mat(false);
                for (std::size_t r = 0; r < n; ++r) {
                    V rmax(T{0});
                    for (std::size_t c = 0; c < n; ++c) {
                        const V val = V::loadu(matrix_soa_ptrs[r * n + c] + e);
                        val.storeu(a + (r * n + c) * W);
                        const V aval = simd::abs(val);
                        nonfinite_mat = nonfinite_mat || !(aval <= max_finite);
                        rmax = simd::select(aval > rmax, aval, rmax);
                    }
                    rmax.storeu(row_scale + r * W);
                    V::loadu(rhs_soa_ptrs[r] + e).storeu(rhs + r * W);
                }

                M chunk_singular = nonfinite_mat;
                for (std::size_t i = 0; i < n; ++i) {
                    std::size_t step_piv[W];
                    for (std::size_t lane = 0; lane < W; ++lane) {
                        step_piv[lane] = i;
                    }
                    V abs_i = simd::abs(V::loadu(a + (i * n + i) * W));
                    for (std::size_t k = i + 1; k < n; ++k) {
                        const V abs_k = simd::abs(V::loadu(a + (k * n + i) * W));
                        const M i_nan = (abs_i != abs_i);
                        const M k_ok = (abs_k == abs_k);
                        const M is_better = (abs_k > abs_i) || (i_nan && k_ok);
                        if (simd::any_of(is_better)) {
                            abs_i = simd::select(is_better, abs_k, abs_i);
                            for (std::size_t lane = 0; lane < W; ++lane) {
                                if (is_better[lane]) {
                                    step_piv[lane] = k;
                                }
                            }
                        }
                    }

                    for (std::size_t lane = 0; lane < W; ++lane) {
                        const std::size_t p = step_piv[lane];
                        if (p != i) {
                            for (std::size_t c = i; c < n; ++c) {
                                const std::size_t idx_i = (i * n + c) * W + lane;
                                const std::size_t idx_p = (p * n + c) * W + lane;
                                const T tmp = a[idx_i];
                                a[idx_i] = a[idx_p];
                                a[idx_p] = tmp;
                            }
                            const std::size_t bi = i * W + lane;
                            const std::size_t bp = p * W + lane;
                            const T tmp_b = rhs[bi];
                            rhs[bi] = rhs[bp];
                            rhs[bp] = tmp_b;
                            const T tmp_s = row_scale[bi];
                            row_scale[bi] = row_scale[bp];
                            row_scale[bp] = tmp_s;
                        }
                    }

                    const V diag = V::loadu(a + (i * n + i) * W);
                    const V scale_i = V::loadu(row_scale + i * W);
                    const V sing_tol = scale_i * V(rel_eps);
                    const M is_sing = nonfinite_mat || !(scale_i > V(T{0})) || !(abs_i > sing_tol) || !(abs_i <= max_finite);
                    chunk_singular = chunk_singular || is_sing;
                    const V safe_diag = simd::select(is_sing, V(T{1}), diag);
                    const V inv_diag = V(T{1}) / safe_diag;
                    const M inv_ovf = !(simd::abs(inv_diag) <= max_finite);
                    const bool any_inv_ovf = simd::any_of(inv_ovf);
                    for (std::size_t lane = 0; lane < W; ++lane) {
                        inv_ovf_flags[i * W + lane] = inv_ovf[lane] ? static_cast<std::uint8_t>(1) : static_cast<std::uint8_t>(0);
                    }
                    simd::select(inv_ovf, safe_diag, inv_diag).storeu(a + (i * n + i) * W);

                    const V safe_inv = any_inv_ovf ? simd::select(inv_ovf, V(T{0}), inv_diag) : inv_diag;
                    const V rhs_i = V::loadu(rhs + i * W);
                    for (std::size_t k = i + 1; k < n; ++k) {
                        const V a_ki = V::loadu(a + (k * n + i) * W);
                        const V factor = any_inv_ovf
                            ? simd::select(inv_ovf, a_ki / safe_diag, a_ki * safe_inv)
                            : (a_ki * inv_diag);
                        for (std::size_t c = i + 1; c < n; ++c) {
                            const V a_ic = V::loadu(a + (i * n + c) * W);
                            const V a_kc = V::loadu(a + (k * n + c) * W);
                            (a_kc - factor * a_ic).storeu(a + (k * n + c) * W);
                        }
                        const V rhs_k = V::loadu(rhs + k * W);
                        (rhs_k - factor * rhs_i).storeu(rhs + k * W);
                    }
                }

                for (std::size_t idx = n; idx > 0; --idx) {
                    const std::size_t r = idx - 1;
                    V acc = V::loadu(rhs + r * W);
                    for (std::size_t c = r + 1; c < n; ++c) {
                        const V a_rc = V::loadu(a + (r * n + c) * W);
                        const V sol_c = V::loadu(sol + c * W);
                        acc -= a_rc * sol_c;
                    }
                    bool any_ovf = false;
                    for (std::size_t lane = 0; lane < W; ++lane) {
                        if (inv_ovf_flags[r * W + lane] != 0) {
                            any_ovf = true;
                            break;
                        }
                    }
                    const V diag_or_inv = V::loadu(a + (r * n + r) * W);
                    if (any_ovf) [[unlikely]] {
                        T acc_tmp[W];
                        T d_tmp[W];
                        T out_tmp[W];
                        acc.storeu(acc_tmp);
                        diag_or_inv.storeu(d_tmp);
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            out_tmp[lane] = (inv_ovf_flags[r * W + lane] != 0)
                                ? (acc_tmp[lane] / d_tmp[lane])
                                : (acc_tmp[lane] * d_tmp[lane]);
                        }
                        V::loadu(out_tmp).storeu(sol + r * W);
                    } else {
                        (acc * diag_or_inv).storeu(sol + r * W);
                    }
                }

                if (!simd::any_of(chunk_singular)) [[likely]] {
                    for (std::size_t r = 0; r < n; ++r) {
                        V::loadu(sol + r * W).storeu(solution_soa_ptrs[r] + e);
                    }
                    return BatchSolveResult{true, 0};
                }
                const std::size_t first_lane = simd::first_true_lane(chunk_singular);
                for (std::size_t r = 0; r < n; ++r) {
                    const T* sol_r = sol + r * W;
                    for (std::size_t lane = 0; lane < W; ++lane) {
                        if (!chunk_singular[lane]) {
                            solution_soa_ptrs[r][e + lane] = sol_r[lane];
                        }
                    }
                }
                return BatchSolveResult{false, e + first_lane};
            } else {
                (void)n;
                (void)matrix_soa_ptrs;
                (void)rhs_soa_ptrs;
                (void)solution_soa_ptrs;
                (void)e;
                (void)layout;
                (void)slice;
                return BatchSolveResult{true, 0};
            }
        }

        template<typename T, typename PivotIndexT, typename MatAcc, typename LuAcc, typename PivAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult lu_factor_batched_soa_dynamic_scalar_elem(
            std::size_t n,
            const MatAcc& matrix_soa_ptrs,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            std::size_t e,
            const SoaDynamicScratchLayout& layout,
            std::byte* slice
        ) noexcept {
            const std::size_t w = layout.lane_width;
            T* a = bsoa_start_array_lifetime<T>(slice + layout.a_offset, n * n * w);
            T* row_scale = bsoa_start_array_lifetime<T>(slice + layout.row_scale_offset, n * w);
            PivotIndexT* piv_stage = (n > 1)
                ? bsoa_start_array_lifetime<PivotIndexT>(slice + layout.piv_offset, (n - 1) * w)
                : nullptr;

            constexpr T max_finite = std::numeric_limits<T>::max();
            constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};
            bool nonfinite_mat = false;
            for (std::size_t r = 0; r < n; ++r) {
                T rmax{0};
                for (std::size_t c = 0; c < n; ++c) {
                    const T val = matrix_soa_ptrs[r * n + c][e];
                    a[r * n + c] = val;
                    const T aval = std::abs(val);
                    if (!(aval <= max_finite)) {
                        nonfinite_mat = true;
                    } else if (aval > rmax) {
                        rmax = aval;
                    }
                }
                row_scale[r] = rmax;
            }
            if (nonfinite_mat) {
                return BatchSolveResult{false, e};
            }

            bool elem_singular = false;
            for (std::size_t i = 0; i < n; ++i) {
                std::size_t pivot_row = i;
                T best_abs = std::abs(a[i * n + i]);
                bool best_nan = !(best_abs <= max_finite) && (best_abs != best_abs);
                for (std::size_t k = i + 1; k < n; ++k) {
                    const T cand_abs = std::abs(a[k * n + i]);
                    const bool cand_finite = (cand_abs <= max_finite);
                    if (cand_finite && (best_nan || cand_abs > best_abs)) {
                        best_abs = cand_abs;
                        best_nan = false;
                        pivot_row = k;
                    }
                }
                if (i + 1 < n) {
                    piv_stage[i] = static_cast<PivotIndexT>(pivot_row);
                }
                if (pivot_row != i) {
                    for (std::size_t c = 0; c < n; ++c) {
                        const T tmp = a[i * n + c];
                        a[i * n + c] = a[pivot_row * n + c];
                        a[pivot_row * n + c] = tmp;
                    }
                    const T tmp_s = row_scale[i];
                    row_scale[i] = row_scale[pivot_row];
                    row_scale[pivot_row] = tmp_s;
                }

                const T diag = a[i * n + i];
                const T abs_diag = std::abs(diag);
                const bool is_sing_base = bsoa_is_singular_pivot(false, row_scale[i], abs_diag, rel_eps, max_finite);
                const T safe_diag = is_sing_base ? T{1} : diag;
                T inv_diag = T{1} / safe_diag;
                const bool is_sing = bsoa_is_singular_lu_pivot(
                    false, row_scale[i], abs_diag, rel_eps, max_finite, std::abs(inv_diag));
                if (is_sing) {
                    elem_singular = true;
                    inv_diag = T{1};
                }
                a[i * n + i] = inv_diag;

                for (std::size_t k = i + 1; k < n; ++k) {
                    const T factor = a[k * n + i] * inv_diag;
                    a[k * n + i] = factor;
                    for (std::size_t c = i + 1; c < n; ++c) {
                        a[k * n + c] = bsoa_elim_step_scalar(a[k * n + c], factor, a[i * n + c]);
                    }
                }
            }

            if (elem_singular) {
                return BatchSolveResult{false, e};
            }
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < n; ++c) {
                    lu_factors_soa_ptrs[r * n + c][e] = a[r * n + c];
                }
            }
            if (n > 1) {
                for (std::size_t i = 0; i + 1 < n; ++i) {
                    pivot_indices_soa_ptrs[i][e] = piv_stage[i];
                }
            }
            return BatchSolveResult{true, 0};
        }

        template<typename T, typename PivotIndexT, typename MatAcc, typename LuAcc, typename PivAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult lu_factor_batched_soa_dynamic_simd_chunk(
            std::size_t n,
            const MatAcc& matrix_soa_ptrs,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            std::size_t e,
            const SoaDynamicScratchLayout& layout,
            std::byte* slice
        ) noexcept {
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                using M = typename V::mask_type;
                constexpr std::size_t W = V::width;
                const V max_finite(std::numeric_limits<T>::max());
                constexpr T rel_eps = std::is_same_v<T, float> ? T{1e-6} : T{1e-14};

                T* a = bsoa_start_array_lifetime<T>(slice + layout.a_offset, n * n * W);
                T* row_scale = bsoa_start_array_lifetime<T>(slice + layout.row_scale_offset, n * W);
                PivotIndexT* piv_stage = (n > 1)
                    ? bsoa_start_array_lifetime<PivotIndexT>(slice + layout.piv_offset, (n - 1) * W)
                    : nullptr;

                M nonfinite_mat(false);
                for (std::size_t r = 0; r < n; ++r) {
                    V rmax(T{0});
                    for (std::size_t c = 0; c < n; ++c) {
                        const V val = V::loadu(matrix_soa_ptrs[r * n + c] + e);
                        val.storeu(a + (r * n + c) * W);
                        const V aval = simd::abs(val);
                        nonfinite_mat = nonfinite_mat || !(aval <= max_finite);
                        rmax = simd::select(aval > rmax, aval, rmax);
                    }
                    rmax.storeu(row_scale + r * W);
                }

                M chunk_singular = nonfinite_mat;
                for (std::size_t i = 0; i < n; ++i) {
                    std::size_t step_piv[W];
                    for (std::size_t lane = 0; lane < W; ++lane) {
                        step_piv[lane] = i;
                    }
                    V abs_i = simd::abs(V::loadu(a + (i * n + i) * W));
                    for (std::size_t k = i + 1; k < n; ++k) {
                        const V abs_k = simd::abs(V::loadu(a + (k * n + i) * W));
                        const M i_nan = (abs_i != abs_i);
                        const M k_ok = (abs_k == abs_k);
                        const M is_better = (abs_k > abs_i) || (i_nan && k_ok);
                        if (simd::any_of(is_better)) {
                            abs_i = simd::select(is_better, abs_k, abs_i);
                            for (std::size_t lane = 0; lane < W; ++lane) {
                                if (is_better[lane]) {
                                    step_piv[lane] = k;
                                }
                            }
                        }
                    }

                    if (i + 1 < n) {
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            piv_stage[i * W + lane] = static_cast<PivotIndexT>(step_piv[lane]);
                        }
                    }

                    for (std::size_t lane = 0; lane < W; ++lane) {
                        const std::size_t p = step_piv[lane];
                        if (p != i) {
                            for (std::size_t c = 0; c < n; ++c) {
                                const std::size_t idx_i = (i * n + c) * W + lane;
                                const std::size_t idx_p = (p * n + c) * W + lane;
                                const T tmp = a[idx_i];
                                a[idx_i] = a[idx_p];
                                a[idx_p] = tmp;
                            }
                            const std::size_t si = i * W + lane;
                            const std::size_t sp = p * W + lane;
                            const T tmp_s = row_scale[si];
                            row_scale[si] = row_scale[sp];
                            row_scale[sp] = tmp_s;
                        }
                    }

                    const V diag = V::loadu(a + (i * n + i) * W);
                    const V scale_i = V::loadu(row_scale + i * W);
                    const V sing_tol = scale_i * V(rel_eps);
                    const M is_sing_base = nonfinite_mat || !(scale_i > V(T{0})) || !(abs_i > sing_tol) || !(abs_i <= max_finite);
                    const V safe_diag = simd::select(is_sing_base, V(T{1}), diag);
                    const V raw_inv_diag = V(T{1}) / safe_diag;
                    const M inv_ovf = !(simd::abs(raw_inv_diag) <= max_finite);
                    const M is_sing = is_sing_base || inv_ovf;
                    chunk_singular = chunk_singular || is_sing;
                    const V inv_diag = simd::select(inv_ovf, V(T{1}), raw_inv_diag);
                    inv_diag.storeu(a + (i * n + i) * W);

                    for (std::size_t k = i + 1; k < n; ++k) {
                        const V a_ki = V::loadu(a + (k * n + i) * W);
                        const V factor = a_ki * inv_diag;
                        factor.storeu(a + (k * n + i) * W);
                        for (std::size_t c = i + 1; c < n; ++c) {
                            const V a_ic = V::loadu(a + (i * n + c) * W);
                            const V a_kc = V::loadu(a + (k * n + c) * W);
                            (a_kc - factor * a_ic).storeu(a + (k * n + c) * W);
                        }
                    }
                }

                if (!simd::any_of(chunk_singular)) [[likely]] {
                    for (std::size_t r = 0; r < n; ++r) {
                        for (std::size_t c = 0; c < n; ++c) {
                            V::loadu(a + (r * n + c) * W).storeu(lu_factors_soa_ptrs[r * n + c] + e);
                        }
                    }
                    if (n > 1) {
                        for (std::size_t i = 0; i + 1 < n; ++i) {
                            const PivotIndexT* piv_i = piv_stage + i * W;
                            for (std::size_t lane = 0; lane < W; ++lane) {
                                pivot_indices_soa_ptrs[i][e + lane] = piv_i[lane];
                            }
                        }
                    }
                    return BatchSolveResult{true, 0};
                }

                const std::size_t first_lane = simd::first_true_lane(chunk_singular);
                for (std::size_t r = 0; r < n; ++r) {
                    for (std::size_t c = 0; c < n; ++c) {
                        const T* a_rc = a + (r * n + c) * W;
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            if (!chunk_singular[lane]) {
                                lu_factors_soa_ptrs[r * n + c][e + lane] = a_rc[lane];
                            }
                        }
                    }
                }
                if (n > 1) {
                    for (std::size_t i = 0; i + 1 < n; ++i) {
                        const PivotIndexT* piv_i = piv_stage + i * W;
                        for (std::size_t lane = 0; lane < W; ++lane) {
                            if (!chunk_singular[lane]) {
                                pivot_indices_soa_ptrs[i][e + lane] = piv_i[lane];
                            }
                        }
                    }
                }
                return BatchSolveResult{false, e + first_lane};
            } else {
                (void)n;
                (void)matrix_soa_ptrs;
                (void)lu_factors_soa_ptrs;
                (void)pivot_indices_soa_ptrs;
                (void)e;
                (void)layout;
                (void)slice;
                return BatchSolveResult{true, 0};
            }
        }

        template<typename T, typename PivotIndexT, typename LuAcc, typename PivAcc, typename RhsAcc, typename SolAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult lu_solve_batched_soa_dynamic_scalar_elem(
            std::size_t n,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t e,
            const SoaDynamicScratchLayout& layout,
            std::byte* slice
        ) noexcept {
            const std::size_t w = layout.lane_width;
            T* rhs = bsoa_start_array_lifetime<T>(slice + layout.rhs_offset, n * w);
            T* sol = bsoa_start_array_lifetime<T>(slice + layout.sol_offset, n * w);
            constexpr T max_finite = std::numeric_limits<T>::max();

            for (std::size_t r = 0; r < n; ++r) {
                rhs[r] = rhs_soa_ptrs[r][e];
            }
            for (std::size_t i = 0; i + 1 < n; ++i) {
                const std::size_t p = static_cast<std::size_t>(pivot_indices_soa_ptrs[i][e]);
                if (check_pivot_index_bounds(n, i, p) != BatchedSoaCheckStatus::ok) [[unlikely]] {
                    return BatchSolveResult{false, e};
                }
                if (p != i) {
                    const T tmp = rhs[i];
                    rhs[i] = rhs[p];
                    rhs[p] = tmp;
                }
            }

            bool bad_lu = false;
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t k = i + 1; k < n; ++k) {
                    const T factor = lu_factors_soa_ptrs[k * n + i][e];
                    if (!(std::abs(factor) <= max_finite)) {
                        bad_lu = true;
                    }
                    rhs[k] = bsoa_elim_step_scalar(rhs[k], factor, rhs[i]);
                }
            }
            for (std::size_t idx = n; idx > 0; --idx) {
                const std::size_t r = idx - 1;
                T acc = rhs[r];
                for (std::size_t c = r + 1; c < n; ++c) {
                    const T u_rc = lu_factors_soa_ptrs[r * n + c][e];
                    if (!(std::abs(u_rc) <= max_finite)) {
                        bad_lu = true;
                    }
                    acc = bsoa_elim_step_scalar(acc, u_rc, sol[c]);
                }
                const T inv_diag = lu_factors_soa_ptrs[r * n + r][e];
                if (!(std::abs(inv_diag) <= max_finite)) {
                    bad_lu = true;
                }
                sol[r] = acc * inv_diag;
            }
            if (bad_lu) [[unlikely]] {
                return BatchSolveResult{false, e};
            }
            for (std::size_t r = 0; r < n; ++r) {
                solution_soa_ptrs[r][e] = sol[r];
            }
            return BatchSolveResult{true, 0};
        }

        template<typename T, typename PivotIndexT, typename LuAcc, typename PivAcc, typename RhsAcc, typename SolAcc>
        KEISAN_HOST_DEVICE inline BatchSolveResult lu_solve_batched_soa_dynamic_simd_chunk(
            std::size_t n,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t e,
            const SoaDynamicScratchLayout& layout,
            std::byte* slice
        ) noexcept {
            if constexpr (simd::is_supported_v<T>) {
                using V = simd::SimdVec<T>;
                using M = typename V::mask_type;
                constexpr std::size_t W = V::width;
                const V max_finite(std::numeric_limits<T>::max());

                T* rhs = bsoa_start_array_lifetime<T>(slice + layout.rhs_offset, n * W);
                T* sol = bsoa_start_array_lifetime<T>(slice + layout.sol_offset, n * W);

                for (std::size_t r = 0; r < n; ++r) {
                    V::loadu(rhs_soa_ptrs[r] + e).storeu(rhs + r * W);
                }

                bool bad_lane[W]{};
                bool any_bad_piv = false;
                for (std::size_t i = 0; i + 1 < n; ++i) {
                    for (std::size_t lane = 0; lane < W; ++lane) {
                        const std::size_t p = static_cast<std::size_t>(pivot_indices_soa_ptrs[i][e + lane]);
                        if (check_pivot_index_bounds(n, i, p) != BatchedSoaCheckStatus::ok) [[unlikely]] {
                            bad_lane[lane] = true;
                            any_bad_piv = true;
                            continue;
                        }
                        if (p != i) {
                            const std::size_t bi = i * W + lane;
                            const std::size_t bp = p * W + lane;
                            const T tmp = rhs[bi];
                            rhs[bi] = rhs[bp];
                            rhs[bp] = tmp;
                        }
                    }
                }

                M nonfinite_lu(false);
                for (std::size_t i = 0; i < n; ++i) {
                    const V rhs_i = V::loadu(rhs + i * W);
                    for (std::size_t k = i + 1; k < n; ++k) {
                        const V factor = V::loadu(lu_factors_soa_ptrs[k * n + i] + e);
                        nonfinite_lu = nonfinite_lu || !(simd::abs(factor) <= max_finite);
                        const V rhs_k = V::loadu(rhs + k * W);
                        (rhs_k - factor * rhs_i).storeu(rhs + k * W);
                    }
                }

                for (std::size_t idx = n; idx > 0; --idx) {
                    const std::size_t r = idx - 1;
                    V acc = V::loadu(rhs + r * W);
                    for (std::size_t c = r + 1; c < n; ++c) {
                        const V u_rc = V::loadu(lu_factors_soa_ptrs[r * n + c] + e);
                        nonfinite_lu = nonfinite_lu || !(simd::abs(u_rc) <= max_finite);
                        const V sol_c = V::loadu(sol + c * W);
                        acc -= u_rc * sol_c;
                    }
                    const V inv_diag = V::loadu(lu_factors_soa_ptrs[r * n + r] + e);
                    nonfinite_lu = nonfinite_lu || !(simd::abs(inv_diag) <= max_finite);
                    (acc * inv_diag).storeu(sol + r * W);
                }

                const bool any_nonfinite = simd::any_of(nonfinite_lu);
                if (!any_bad_piv && !any_nonfinite) [[likely]] {
                    for (std::size_t r = 0; r < n; ++r) {
                        V::loadu(sol + r * W).storeu(solution_soa_ptrs[r] + e);
                    }
                    return BatchSolveResult{true, 0};
                }

                std::size_t first_lane = W;
                for (std::size_t lane = 0; lane < W; ++lane) {
                    const bool lane_bad = bad_lane[lane] || nonfinite_lu[lane];
                    bad_lane[lane] = lane_bad;
                    if (lane_bad && first_lane == W) {
                        first_lane = lane;
                    }
                }
                for (std::size_t r = 0; r < n; ++r) {
                    const T* sol_r = sol + r * W;
                    for (std::size_t lane = 0; lane < W; ++lane) {
                        if (!bad_lane[lane]) {
                            solution_soa_ptrs[r][e + lane] = sol_r[lane];
                        }
                    }
                }
                return BatchSolveResult{false, e + first_lane};
            } else {
                (void)n;
                (void)lu_factors_soa_ptrs;
                (void)pivot_indices_soa_ptrs;
                (void)rhs_soa_ptrs;
                (void)solution_soa_ptrs;
                (void)e;
                (void)layout;
                (void)slice;
                return BatchSolveResult{true, 0};
            }
        }
    } // namespace detail

    // Non-owning / arena-backed runtime-N LU workspace deriving SoA strides and offsets.
    template<typename T, typename PivotIndexT = std::size_t>
    class SoaDynamicLuWorkspace {
    public:
        using value_type = T;
        using pivot_index_type = PivotIndexT;

        [[nodiscard]] static constexpr std::size_t required_lu_elements(std::size_t n, std::size_t batch_size) {
            return detail::bsoa_compute_lu_layout_or_throw<T, PivotIndexT>(n, batch_size).lu_elems;
        }

        [[nodiscard]] static constexpr std::size_t required_pivot_elements(std::size_t n, std::size_t batch_size) {
            return detail::bsoa_compute_lu_layout_or_throw<T, PivotIndexT>(n, batch_size).pivot_elems;
        }

        [[nodiscard]] static constexpr std::size_t required_bytes(std::size_t n, std::size_t batch_size) {
            return detail::bsoa_compute_lu_layout_or_throw<T, PivotIndexT>(n, batch_size).total_bytes;
        }

        constexpr SoaDynamicLuWorkspace() noexcept = default;

        constexpr SoaDynamicLuWorkspace(
            T* lu_data,
            PivotIndexT* pivot_data,
            std::size_t n,
            std::size_t batch_size
        )
            : n_(n),
              lu_factors_(lu_data, detail::bsoa_compute_lu_layout_or_throw<T, PivotIndexT>(n, batch_size).lu_components, batch_size),
              pivot_indices_(pivot_data, (n > 1 ? n - 1 : 0), batch_size) {}

        constexpr SoaDynamicLuWorkspace(
            T* lu_data,
            PivotIndexT* pivot_data,
            std::size_t n,
            std::size_t batch_size,
            std::size_t lu_component_stride,
            std::size_t pivot_component_stride
        )
            : n_(n),
              lu_factors_(lu_data, detail::bsoa_compute_lu_layout_or_throw<T, PivotIndexT>(n, batch_size).lu_components, batch_size, lu_component_stride),
              pivot_indices_(pivot_data, (n > 1 ? n - 1 : 0), batch_size, pivot_component_stride) {}

        constexpr SoaDynamicLuWorkspace(
            std::span<T> lu_buffer,
            std::span<PivotIndexT> pivot_buffer,
            std::size_t n,
            std::size_t batch_size
        )
            : n_(n),
              lu_factors_(lu_buffer, detail::bsoa_compute_lu_layout_or_throw<T, PivotIndexT>(n, batch_size).lu_components, batch_size),
              pivot_indices_(pivot_buffer, (n > 1 ? n - 1 : 0), batch_size) {}

        constexpr SoaDynamicLuWorkspace(
            SoaDynamicBatchView<T> lu_factors,
            SoaDynamicBatchView<PivotIndexT> pivot_indices,
            std::size_t n
        )
            : n_(n),
              lu_factors_(lu_factors),
              pivot_indices_(pivot_indices) {
#if !defined(KEISAN_NO_CHECKS)
            const auto layout = detail::bsoa_compute_lu_layout_or_throw<T, PivotIndexT>(n, lu_factors_.batch_size());
            KEISAN_CHECK_SIZE_EQ(lu_factors_.num_components(), layout.lu_components,
                                 "keisan: SoaDynamicLuWorkspace LU component count mismatch");
            if (n > 1) {
                KEISAN_CHECK_SIZE_EQ(pivot_indices_.num_components(), layout.pivot_components,
                                     "keisan: SoaDynamicLuWorkspace pivot component count mismatch");
                KEISAN_CHECK_SIZE_EQ(lu_factors_.batch_size(), pivot_indices_.batch_size(),
                                     "keisan: SoaDynamicLuWorkspace batch size mismatch");
            }
#endif
        }

        KEISAN_HOST_DEVICE inline SoaDynamicLuWorkspace(
            std::span<std::byte> arena,
            std::size_t n,
            std::size_t batch_size
        ) : n_(n) {
            if (n == 0 || batch_size == 0) {
                return;
            }
            const auto layout = detail::bsoa_compute_lu_layout_or_throw<T, PivotIndexT>(n, batch_size);
#if !defined(KEISAN_NO_CHECKS)
            if (arena.size() < layout.total_bytes) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaDynamicLuWorkspace arena buffer too small");
                return;
            }
            if (reinterpret_cast<std::uintptr_t>(arena.data()) % alignof(T) != 0) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: SoaDynamicLuWorkspace arena buffer misaligned for T");
                return;
            }
#endif
            T* lu_ptr = detail::bsoa_start_array_lifetime<T>(arena.data(), layout.lu_elems);
            PivotIndexT* piv_ptr = nullptr;
            if (n > 1) {
                const std::uintptr_t base_addr = reinterpret_cast<std::uintptr_t>(arena.data());
                constexpr std::size_t piv_align = alignof(PivotIndexT);
                const std::uintptr_t piv_addr = (base_addr + layout.lu_bytes + piv_align - 1) & ~(piv_align - 1);
                const std::size_t piv_offset = static_cast<std::size_t>(piv_addr - base_addr);
                piv_ptr = detail::bsoa_start_array_lifetime<PivotIndexT>(arena.data() + piv_offset, layout.pivot_elems);
            }
            lu_factors_ = SoaDynamicBatchView<T>(lu_ptr, layout.lu_components, batch_size);
            pivot_indices_ = SoaDynamicBatchView<PivotIndexT>(piv_ptr, layout.pivot_components, batch_size);
        }

        inline SoaDynamicLuWorkspace(
            WorkspaceArena& arena,
            std::size_t n,
            std::size_t batch_size
        ) : SoaDynamicLuWorkspace(
                (n == 0 || batch_size == 0)
                    ? std::span<std::byte>{}
                    : arena.allocate<std::byte>(required_bytes(n, batch_size)),
                n,
                batch_size
            ) {}

        [[nodiscard]] constexpr std::size_t matrix_dim() const noexcept { return n_; }
        [[nodiscard]] constexpr std::size_t batch_size() const noexcept { return lu_factors_.batch_size(); }

        [[nodiscard]] constexpr SoaDynamicBatchView<T> lu_factors() noexcept { return lu_factors_; }
        [[nodiscard]] constexpr SoaDynamicBatchView<const T> lu_factors() const noexcept { return lu_factors_; }

        [[nodiscard]] constexpr SoaDynamicBatchView<PivotIndexT> pivot_indices() noexcept { return pivot_indices_; }
        [[nodiscard]] constexpr SoaDynamicBatchView<const PivotIndexT> pivot_indices() const noexcept { return pivot_indices_; }

    private:
        std::size_t n_ = 0;
        SoaDynamicBatchView<T> lu_factors_{};
        SoaDynamicBatchView<PivotIndexT> pivot_indices_{};
    };

    // Explicit caller-scratch size helpers for runtime-N batched SoA kernels (bytes).
    template<typename T>
    [[nodiscard]] constexpr std::size_t batched_soa_solve_scratch_size(
        std::size_t n,
        std::size_t max_threads = 1
    ) {
        return detail::bsoa_compute_scratch_layout_or_throw<T, std::size_t>(
            detail::BatchedSoaKernelKind::solve, n, max_threads).total_bytes;
    }

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] constexpr std::size_t batched_soa_lu_factor_scratch_size(
        std::size_t n,
        std::size_t max_threads = 1
    ) {
        return detail::bsoa_compute_scratch_layout_or_throw<T, PivotIndexT>(
            detail::BatchedSoaKernelKind::lu_factor, n, max_threads).total_bytes;
    }

    template<typename T>
    [[nodiscard]] constexpr std::size_t batched_soa_lu_solve_scratch_size(
        std::size_t n,
        std::size_t max_threads = 1
    ) {
        return detail::bsoa_compute_scratch_layout_or_throw<T, std::size_t>(
            detail::BatchedSoaKernelKind::lu_solve, n, max_threads).total_bytes;
    }

    namespace detail {
        template<typename T, typename MatAcc, typename RhsAcc, typename SolAcc>
        [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa_dynamic_impl(
            std::size_t n,
            const MatAcc& matrix_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t batch_size,
            std::span<std::byte> scratch,
            std::size_t max_threads
        ) {
            if (n == 0 || batch_size == 0) {
                return BatchSolveResult{true, 0};
            }
            const SoaDynamicScratchLayout layout = bsoa_compute_scratch_layout_or_throw<T, std::size_t>(
                BatchedSoaKernelKind::solve, n, max_threads);
#if !defined(KEISAN_NO_CHECKS)
            if (check_bsoa_scratch_capacity(scratch.size(), layout.total_bytes) != BatchedSoaCheckStatus::ok) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_solve_batched_soa scratch buffer too small");
                return BatchSolveResult{false, 0};
            }
#endif
            std::byte* aligned_base = bsoa_align_scratch_base(scratch, layout);
            auto simd_chunk = [&](std::size_t e, std::size_t tid) -> BatchSolveResult {
                return solve_batched_soa_dynamic_simd_chunk<T>(
                    n, matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, e,
                    layout, aligned_base + tid * layout.per_thread_bytes);
            };
            auto scalar_elem = [&](std::size_t e, std::size_t tid) -> BatchSolveResult {
                return solve_batched_soa_dynamic_scalar_elem<T>(
                    n, matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, e,
                    layout, aligned_base + tid * layout.per_thread_bytes);
            };
            return run_batched_soa_dynamic_kernel<T>(batch_size, layout.max_threads, simd_chunk, scalar_elem);
        }

        template<typename T, typename PivotIndexT, typename MatAcc, typename LuAcc, typename PivAcc>
        [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa_dynamic_impl(
            std::size_t n,
            const MatAcc& matrix_soa_ptrs,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            std::size_t batch_size,
            std::span<std::byte> scratch,
            std::size_t max_threads
        ) {
            if (n == 0 || batch_size == 0) {
                return BatchSolveResult{true, 0};
            }
#if !defined(KEISAN_NO_CHECKS)
            if (check_pivot_type_range(n, static_cast<std::size_t>(std::numeric_limits<PivotIndexT>::max()))
                != BatchedSoaCheckStatus::ok) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_lu_factor_batched_soa PivotIndexT cannot represent N - 1");
                return BatchSolveResult{false, 0};
            }
#endif
            const SoaDynamicScratchLayout layout = bsoa_compute_scratch_layout_or_throw<T, PivotIndexT>(
                BatchedSoaKernelKind::lu_factor, n, max_threads);
#if !defined(KEISAN_NO_CHECKS)
            if (check_bsoa_scratch_capacity(scratch.size(), layout.total_bytes) != BatchedSoaCheckStatus::ok) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_lu_factor_batched_soa scratch buffer too small");
                return BatchSolveResult{false, 0};
            }
#endif
            std::byte* aligned_base = bsoa_align_scratch_base(scratch, layout);
            auto simd_chunk = [&](std::size_t e, std::size_t tid) -> BatchSolveResult {
                return lu_factor_batched_soa_dynamic_simd_chunk<T, PivotIndexT>(
                    n, matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, e,
                    layout, aligned_base + tid * layout.per_thread_bytes);
            };
            auto scalar_elem = [&](std::size_t e, std::size_t tid) -> BatchSolveResult {
                return lu_factor_batched_soa_dynamic_scalar_elem<T, PivotIndexT>(
                    n, matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, e,
                    layout, aligned_base + tid * layout.per_thread_bytes);
            };
            return run_batched_soa_dynamic_kernel<T>(batch_size, layout.max_threads, simd_chunk, scalar_elem);
        }

        template<typename T, typename PivotIndexT, typename LuAcc, typename PivAcc, typename RhsAcc, typename SolAcc>
        [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_solve_batched_soa_dynamic_impl(
            std::size_t n,
            const LuAcc& lu_factors_soa_ptrs,
            const PivAcc& pivot_indices_soa_ptrs,
            const RhsAcc& rhs_soa_ptrs,
            const SolAcc& solution_soa_ptrs,
            std::size_t batch_size,
            std::span<std::byte> scratch,
            std::size_t max_threads
        ) {
            if (n == 0 || batch_size == 0) {
                return BatchSolveResult{true, 0};
            }
            const SoaDynamicScratchLayout layout = bsoa_compute_scratch_layout_or_throw<T, std::size_t>(
                BatchedSoaKernelKind::lu_solve, n, max_threads);
#if !defined(KEISAN_NO_CHECKS)
            if (check_bsoa_scratch_capacity(scratch.size(), layout.total_bytes) != BatchedSoaCheckStatus::ok) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_lu_solve_batched_soa scratch buffer too small");
                return BatchSolveResult{false, 0};
            }
#endif
            std::byte* aligned_base = bsoa_align_scratch_base(scratch, layout);
            auto simd_chunk = [&](std::size_t e, std::size_t tid) -> BatchSolveResult {
                return lu_solve_batched_soa_dynamic_simd_chunk<T, PivotIndexT>(
                    n, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, e,
                    layout, aligned_base + tid * layout.per_thread_bytes);
            };
            auto scalar_elem = [&](std::size_t e, std::size_t tid) -> BatchSolveResult {
                return lu_solve_batched_soa_dynamic_scalar_elem<T, PivotIndexT>(
                    n, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, e,
                    layout, aligned_base + tid * layout.per_thread_bytes);
            };
            return run_batched_soa_dynamic_kernel<T>(batch_size, layout.max_threads, simd_chunk, scalar_elem);
        }
    } // namespace detail

    // --- Runtime-N try_solve_batched_soa & solve_batched_soa ---

    template<typename T>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa(
        std::size_t n,
        const T* const* matrix_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
#if !defined(KEISAN_NO_CHECKS)
        if (n > 0 && batch_size > 0 &&
            (matrix_soa_ptrs == nullptr || rhs_soa_ptrs == nullptr || solution_soa_ptrs == nullptr)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_solve_batched_soa null pointer table");
            return BatchSolveResult{false, 0};
        }
#endif
        return detail::try_solve_batched_soa_dynamic_impl<T>(
            n, matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, batch_size, scratch, max_threads);
    }

    template<typename T>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_solve_batched_soa(
        std::size_t n,
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), rhs.batch_size(), "keisan: try_solve_batched_soa batch size mismatch");
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), solutions.batch_size(), "keisan: try_solve_batched_soa batch size mismatch");
#if !defined(KEISAN_NO_CHECKS)
        std::size_t nn = 0;
        if (!detail::bsoa_checked_mul(n, n, nn)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: try_solve_batched_soa dimension overflow");
            return BatchSolveResult{false, 0};
        }
        KEISAN_CHECK_SIZE_EQ(matrices.num_components(), nn, "keisan: try_solve_batched_soa matrix component count mismatch");
        KEISAN_CHECK_SIZE_EQ(rhs.num_components(), n, "keisan: try_solve_batched_soa rhs component count mismatch");
        KEISAN_CHECK_SIZE_EQ(solutions.num_components(), n, "keisan: try_solve_batched_soa solution component count mismatch");
#endif
        return detail::try_solve_batched_soa_dynamic_impl<T>(
            n, matrices, rhs, solutions, matrices.batch_size(), scratch, max_threads);
    }

    template<typename T>
    [[nodiscard]] inline BatchSolveResult try_solve_batched_soa(
        std::size_t n,
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        const std::size_t needed = batched_soa_solve_scratch_size<T>(n, max_threads);
        if (n == 0 || matrices.batch_size() == 0) {
            KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), rhs.batch_size(), "keisan: try_solve_batched_soa batch size mismatch");
            KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), solutions.batch_size(), "keisan: try_solve_batched_soa batch size mismatch");
            return BatchSolveResult{true, 0};
        }
        auto scope = arena.scope();
        std::span<std::byte> scratch = arena.allocate<std::byte>(needed);
        return try_solve_batched_soa<T>(n, matrices, rhs, solutions, scratch, max_threads);
    }

    template<typename T>
    KEISAN_HOST_DEVICE inline void solve_batched_soa(
        std::size_t n,
        const T* const* matrix_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_solve_batched_soa<T>(
            n, matrix_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs, batch_size, scratch, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in solve_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<typename T>
    KEISAN_HOST_DEVICE inline void solve_batched_soa(
        std::size_t n,
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_solve_batched_soa<T>(
            n, matrices, rhs, solutions, scratch, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in solve_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<typename T>
    inline void solve_batched_soa(
        std::size_t n,
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_solve_batched_soa<T>(
            n, matrices, rhs, solutions, arena, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in solve_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    // --- Runtime-N try_lu_factor_batched_soa & lu_factor_batched_soa ---

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        std::size_t n,
        const T* const* matrix_soa_ptrs,
        T* const* lu_factors_soa_ptrs,
        PivotIndexT* const* pivot_indices_soa_ptrs,
        std::size_t batch_size,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
#if !defined(KEISAN_NO_CHECKS)
        if (n > 0 && batch_size > 0) {
            if (matrix_soa_ptrs == nullptr || lu_factors_soa_ptrs == nullptr ||
                (n > 1 && pivot_indices_soa_ptrs == nullptr)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_lu_factor_batched_soa null pointer table");
                return BatchSolveResult{false, 0};
            }
        }
#endif
        return detail::try_lu_factor_batched_soa_dynamic_impl<T, PivotIndexT>(
            n, matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, batch_size, scratch, max_threads);
    }

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        std::size_t n,
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicBatchView<T> lu_factors,
        SoaDynamicBatchView<PivotIndexT> pivot_indices,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), lu_factors.batch_size(), "keisan: try_lu_factor_batched_soa batch size mismatch");
        if (n > 1) {
            KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), pivot_indices.batch_size(), "keisan: try_lu_factor_batched_soa pivot batch size mismatch");
        }
#if !defined(KEISAN_NO_CHECKS)
        std::size_t nn = 0;
        if (!detail::bsoa_checked_mul(n, n, nn)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: try_lu_factor_batched_soa dimension overflow");
            return BatchSolveResult{false, 0};
        }
        KEISAN_CHECK_SIZE_EQ(matrices.num_components(), nn, "keisan: try_lu_factor_batched_soa matrix component count mismatch");
        KEISAN_CHECK_SIZE_EQ(lu_factors.num_components(), nn, "keisan: try_lu_factor_batched_soa LU component count mismatch");
        if (n > 1) {
            KEISAN_CHECK_SIZE_EQ(pivot_indices.num_components(), n - 1, "keisan: try_lu_factor_batched_soa pivot component count mismatch");
        }
#endif
        return detail::try_lu_factor_batched_soa_dynamic_impl<T, PivotIndexT>(
            n, matrices, lu_factors, pivot_indices, matrices.batch_size(), scratch, max_threads);
    }

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_factor_batched_soa(
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicLuWorkspace<T, PivotIndexT>& workspace,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        return try_lu_factor_batched_soa<T, PivotIndexT>(
            workspace.matrix_dim(), matrices, workspace.lu_factors(), workspace.pivot_indices(), scratch, max_threads);
    }

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] inline BatchSolveResult try_lu_factor_batched_soa(
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicLuWorkspace<T, PivotIndexT>& workspace,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        const std::size_t n = workspace.matrix_dim();
        if (n == 0 || matrices.batch_size() == 0) {
            KEISAN_CHECK_SIZE_EQ(matrices.batch_size(), workspace.batch_size(), "keisan: try_lu_factor_batched_soa batch size mismatch");
            return BatchSolveResult{true, 0};
        }
        const std::size_t needed = batched_soa_lu_factor_scratch_size<T, PivotIndexT>(n, max_threads);
        auto scope = arena.scope();
        std::span<std::byte> scratch = arena.allocate<std::byte>(needed);
        return try_lu_factor_batched_soa<T, PivotIndexT>(matrices, workspace, scratch, max_threads);
    }

    template<typename T, typename PivotIndexT = std::size_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        std::size_t n,
        const T* const* matrix_soa_ptrs,
        T* const* lu_factors_soa_ptrs,
        PivotIndexT* const* pivot_indices_soa_ptrs,
        std::size_t batch_size,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_lu_factor_batched_soa<T, PivotIndexT>(
            n, matrix_soa_ptrs, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, batch_size, scratch, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in lu_factor_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<typename T, typename PivotIndexT = std::size_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        std::size_t n,
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicBatchView<T> lu_factors,
        SoaDynamicBatchView<PivotIndexT> pivot_indices,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_lu_factor_batched_soa<T, PivotIndexT>(
            n, matrices, lu_factors, pivot_indices, scratch, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in lu_factor_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<typename T, typename PivotIndexT = std::size_t>
    KEISAN_HOST_DEVICE inline void lu_factor_batched_soa(
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicLuWorkspace<T, PivotIndexT>& workspace,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_lu_factor_batched_soa<T, PivotIndexT>(
            matrices, workspace, scratch, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in lu_factor_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<typename T, typename PivotIndexT = std::size_t>
    inline void lu_factor_batched_soa(
        SoaDynamicBatchView<std::type_identity_t<const T>> matrices,
        SoaDynamicLuWorkspace<T, PivotIndexT>& workspace,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_lu_factor_batched_soa<T, PivotIndexT>(
            matrices, workspace, arena, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: singular matrix in lu_factor_batched_soa at batch index ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    // --- Runtime-N try_lu_solve_batched_soa & lu_solve_batched_soa ---

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_solve_batched_soa(
        std::size_t n,
        const T* const* lu_factors_soa_ptrs,
        const PivotIndexT* const* pivot_indices_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
#if !defined(KEISAN_NO_CHECKS)
        if (n > 0 && batch_size > 0) {
            if (lu_factors_soa_ptrs == nullptr || rhs_soa_ptrs == nullptr ||
                solution_soa_ptrs == nullptr || (n > 1 && pivot_indices_soa_ptrs == nullptr)) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: try_lu_solve_batched_soa null pointer table");
                return BatchSolveResult{false, 0};
            }
        }
#endif
        return detail::try_lu_solve_batched_soa_dynamic_impl<T, PivotIndexT>(
            n, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs,
            batch_size, scratch, max_threads);
    }

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_solve_batched_soa(
        std::size_t n,
        SoaDynamicBatchView<std::type_identity_t<const T>> lu_factors,
        SoaDynamicBatchView<PivotIndexT> pivot_indices,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), rhs.batch_size(), "keisan: try_lu_solve_batched_soa batch size mismatch");
        KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), solutions.batch_size(), "keisan: try_lu_solve_batched_soa batch size mismatch");
        if (n > 1) {
            KEISAN_CHECK_SIZE_EQ(lu_factors.batch_size(), pivot_indices.batch_size(), "keisan: try_lu_solve_batched_soa pivot batch size mismatch");
        }
#if !defined(KEISAN_NO_CHECKS)
        std::size_t nn = 0;
        if (!detail::bsoa_checked_mul(n, n, nn)) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: try_lu_solve_batched_soa dimension overflow");
            return BatchSolveResult{false, 0};
        }
        KEISAN_CHECK_SIZE_EQ(lu_factors.num_components(), nn, "keisan: try_lu_solve_batched_soa LU component count mismatch");
        if (n > 1) {
            KEISAN_CHECK_SIZE_EQ(pivot_indices.num_components(), n - 1, "keisan: try_lu_solve_batched_soa pivot component count mismatch");
        }
        KEISAN_CHECK_SIZE_EQ(rhs.num_components(), n, "keisan: try_lu_solve_batched_soa rhs component count mismatch");
        KEISAN_CHECK_SIZE_EQ(solutions.num_components(), n, "keisan: try_lu_solve_batched_soa solution component count mismatch");
#endif
        return detail::try_lu_solve_batched_soa_dynamic_impl<T, std::remove_const_t<PivotIndexT>>(
            n, lu_factors, pivot_indices, rhs, solutions, lu_factors.batch_size(), scratch, max_threads);
    }

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] KEISAN_HOST_DEVICE inline BatchSolveResult try_lu_solve_batched_soa(
        const SoaDynamicLuWorkspace<T, PivotIndexT>& workspace,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        return try_lu_solve_batched_soa<T, const PivotIndexT>(
            workspace.matrix_dim(), workspace.lu_factors(), workspace.pivot_indices(),
            rhs, solutions, scratch, max_threads);
    }

    template<typename T, typename PivotIndexT = std::size_t>
    [[nodiscard]] inline BatchSolveResult try_lu_solve_batched_soa(
        const SoaDynamicLuWorkspace<T, PivotIndexT>& workspace,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        const std::size_t n = workspace.matrix_dim();
        if (n == 0 || workspace.batch_size() == 0) {
            KEISAN_CHECK_SIZE_EQ(workspace.batch_size(), rhs.batch_size(), "keisan: try_lu_solve_batched_soa batch size mismatch");
            KEISAN_CHECK_SIZE_EQ(workspace.batch_size(), solutions.batch_size(), "keisan: try_lu_solve_batched_soa batch size mismatch");
            return BatchSolveResult{true, 0};
        }
        const std::size_t needed = batched_soa_lu_solve_scratch_size<T>(n, max_threads);
        auto scope = arena.scope();
        std::span<std::byte> scratch = arena.allocate<std::byte>(needed);
        return try_lu_solve_batched_soa<T, PivotIndexT>(workspace, rhs, solutions, scratch, max_threads);
    }

    template<typename T, typename PivotIndexT = std::size_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        std::size_t n,
        const T* const* lu_factors_soa_ptrs,
        const PivotIndexT* const* pivot_indices_soa_ptrs,
        const T* const* rhs_soa_ptrs,
        T* const* solution_soa_ptrs,
        std::size_t batch_size,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_lu_solve_batched_soa<T, PivotIndexT>(
            n, lu_factors_soa_ptrs, pivot_indices_soa_ptrs, rhs_soa_ptrs, solution_soa_ptrs,
            batch_size, scratch, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: invalid LU factor or pivot in lu_solve_batched_soa at batch ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<typename T, typename PivotIndexT = std::size_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        std::size_t n,
        SoaDynamicBatchView<std::type_identity_t<const T>> lu_factors,
        SoaDynamicBatchView<PivotIndexT> pivot_indices,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_lu_solve_batched_soa<T, PivotIndexT>(
            n, lu_factors, pivot_indices, rhs, solutions, scratch, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: invalid LU factor or pivot in lu_solve_batched_soa at batch ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<typename T, typename PivotIndexT = std::size_t>
    KEISAN_HOST_DEVICE inline void lu_solve_batched_soa(
        const SoaDynamicLuWorkspace<T, PivotIndexT>& workspace,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        std::span<std::byte> scratch,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_lu_solve_batched_soa<T, PivotIndexT>(
            workspace, rhs, solutions, scratch, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: invalid LU factor or pivot in lu_solve_batched_soa at batch ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

    template<typename T, typename PivotIndexT = std::size_t>
    inline void lu_solve_batched_soa(
        const SoaDynamicLuWorkspace<T, PivotIndexT>& workspace,
        SoaDynamicBatchView<std::type_identity_t<const T>> rhs,
        SoaDynamicBatchView<T> solutions,
        WorkspaceArena& arena,
        std::size_t max_threads = 1
    ) {
        const BatchSolveResult res = try_lu_solve_batched_soa<T, PivotIndexT>(
            workspace, rhs, solutions, arena, max_threads);
        if (!res.ok) [[unlikely]] {
            char msg[96];
            detail::format_batch_singular_msg(msg, "keisan: invalid LU factor or pivot in lu_solve_batched_soa at batch ", res.failed_batch_index);
            KEISAN_THROW_OR_ABORT(std::runtime_error, msg);
            return;
        }
    }

} // namespace keisan
