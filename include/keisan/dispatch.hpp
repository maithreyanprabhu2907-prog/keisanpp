#pragma once

// keisan/dispatch.hpp
// Opt-in runtime CPU dispatch layer for major hot kernels:
//   - dot
//   - matvec
//   - spmv
//   - contract_axis
//
// Default header-only builds are completely unaffected (this header is not
// included by keisan/keisan.hpp).
//
// When compiled with KEISAN_RUNTIME_DISPATCH=1 and linked against the
// keisan::dispatch library (CMake option KEISAN_ENABLE_RUNTIME_DISPATCH=ON),
// hot calls perform a single acquire-load on a function-pointer table populated
// once in a thread-safe, lock-free, zero-allocation manner using CPU feature
// detection with safe baseline fallback (scalar / SSE2).
//
// When KEISAN_RUNTIME_DISPATCH is not defined, inline portable scalar
// fallbacks with the identical public API are provided so consumers remain
// header-only with zero link dependency.

#include "config/platform.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace keisan::dispatch {

    enum class IsaTier : std::uint8_t {
        scalar = 0,
        sse2 = 1,
        avx2 = 2,
        avx512 = 3,
        neon = 4
    };

    [[nodiscard]] inline const char* isa_tier_name(IsaTier tier) noexcept {
        switch (tier) {
            case IsaTier::scalar: return "scalar";
            case IsaTier::sse2: return "sse2";
            case IsaTier::avx2: return "avx2";
            case IsaTier::avx512: return "avx512";
            case IsaTier::neon: return "neon";
        }
        return "unknown";
    }

#if defined(KEISAN_RUNTIME_DISPATCH)

    // Returns true if the translation unit for `tier` was compiled into this binary.
    [[nodiscard]] bool is_tier_compiled(IsaTier tier) noexcept;

    // One-time thread-safe CPU detection returning the best supported compiled tier.
    // Guaranteed zero heap allocation and safe fallback to IsaTier::scalar.
    [[nodiscard]] IsaTier detect_isa() noexcept;

    // Returns the active dispatch tier selected by detect_isa().
    [[nodiscard]] IsaTier active_isa() noexcept;

    // ------------------------------------------------------------------------
    // Dispatched dot product (raw pointers: non-aliasing preconditions, zero malloc)
    // ------------------------------------------------------------------------
    [[nodiscard]] double dot(const double* a, const double* b, std::size_t n) noexcept;
    [[nodiscard]] float dot(const float* a, const float* b, std::size_t n) noexcept;

    [[nodiscard]] double dot_for_tier(IsaTier tier, const double* a, const double* b, std::size_t n) noexcept;
    [[nodiscard]] float dot_for_tier(IsaTier tier, const float* a, const float* b, std::size_t n) noexcept;

    // ------------------------------------------------------------------------
    // Dispatched dense row-major matvec: y = A * x (non-aliasing, zero malloc)
    // ------------------------------------------------------------------------
    void matvec(
        const double* matrix,
        const double* x,
        double* y,
        std::size_t rows,
        std::size_t cols
    ) noexcept;
    void matvec(
        const float* matrix,
        const float* x,
        float* y,
        std::size_t rows,
        std::size_t cols
    ) noexcept;

    void matvec_for_tier(
        IsaTier tier,
        const double* matrix,
        const double* x,
        double* y,
        std::size_t rows,
        std::size_t cols
    ) noexcept;
    void matvec_for_tier(
        IsaTier tier,
        const float* matrix,
        const float* x,
        float* y,
        std::size_t rows,
        std::size_t cols
    ) noexcept;

    // ------------------------------------------------------------------------
    // Dispatched CSR SpMV: y = A * x (non-aliasing, valid CSR, zero malloc)
    // ------------------------------------------------------------------------
    void spmv(
        std::size_t rows,
        std::size_t cols,
        const std::size_t* row_ptr,
        const std::size_t* col_idx,
        const double* values,
        const double* x,
        double* y
    ) noexcept;
    void spmv(
        std::size_t rows,
        std::size_t cols,
        const std::size_t* row_ptr,
        const std::size_t* col_idx,
        const float* values,
        const float* x,
        float* y
    ) noexcept;
    void spmv(
        std::size_t rows,
        std::size_t cols,
        const std::uint32_t* row_ptr,
        const std::uint32_t* col_idx,
        const double* values,
        const double* x,
        double* y
    ) noexcept;
    void spmv(
        std::size_t rows,
        std::size_t cols,
        const std::uint32_t* row_ptr,
        const std::uint32_t* col_idx,
        const float* values,
        const float* x,
        float* y
    ) noexcept;

    void spmv_for_tier(
        IsaTier tier,
        std::size_t rows,
        std::size_t cols,
        const std::size_t* row_ptr,
        const std::size_t* col_idx,
        const double* values,
        const double* x,
        double* y
    ) noexcept;
    void spmv_for_tier(
        IsaTier tier,
        std::size_t rows,
        std::size_t cols,
        const std::size_t* row_ptr,
        const std::size_t* col_idx,
        const float* values,
        const float* x,
        float* y
    ) noexcept;
    void spmv_for_tier(
        IsaTier tier,
        std::size_t rows,
        std::size_t cols,
        const std::uint32_t* row_ptr,
        const std::uint32_t* col_idx,
        const double* values,
        const double* x,
        double* y
    ) noexcept;
    void spmv_for_tier(
        IsaTier tier,
        std::size_t rows,
        std::size_t cols,
        const std::uint32_t* row_ptr,
        const std::uint32_t* col_idx,
        const float* values,
        const float* x,
        float* y
    ) noexcept;

    // ------------------------------------------------------------------------
    // Dispatched batched DG sum-factorization contract_axis (SoA layout)
    // Layout matches keisan::matrix_free::contract_axis_unchecked.
    // ------------------------------------------------------------------------
    void contract_axis(
        const double* in_data,
        double* out_data,
        std::size_t lane_width,
        std::size_t active_lanes,
        std::size_t inner,
        std::size_t outer,
        std::size_t n_in,
        std::size_t n_out,
        const double* op,
        std::size_t ld,
        bool accumulate
    ) noexcept;
    void contract_axis(
        const float* in_data,
        float* out_data,
        std::size_t lane_width,
        std::size_t active_lanes,
        std::size_t inner,
        std::size_t outer,
        std::size_t n_in,
        std::size_t n_out,
        const float* op,
        std::size_t ld,
        bool accumulate
    ) noexcept;

    void contract_axis_for_tier(
        IsaTier tier,
        const double* in_data,
        double* out_data,
        std::size_t lane_width,
        std::size_t active_lanes,
        std::size_t inner,
        std::size_t outer,
        std::size_t n_in,
        std::size_t n_out,
        const double* op,
        std::size_t ld,
        bool accumulate
    ) noexcept;
    void contract_axis_for_tier(
        IsaTier tier,
        const float* in_data,
        float* out_data,
        std::size_t lane_width,
        std::size_t active_lanes,
        std::size_t inner,
        std::size_t outer,
        std::size_t n_in,
        std::size_t n_out,
        const float* op,
        std::size_t ld,
        bool accumulate
    ) noexcept;

#else // !defined(KEISAN_RUNTIME_DISPATCH): header-only scalar fallback

    namespace detail {
        template<typename T>
        [[nodiscard]] inline T scalar_dot(const T* a, const T* b, std::size_t n) noexcept {
            if (n == 0) {
                return T{0};
            }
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

        template<typename T>
        inline void scalar_matvec(
            const T* matrix,
            const T* x,
            T* y,
            std::size_t rows,
            std::size_t cols
        ) noexcept {
            if (rows == 0 || cols == 0) {
                return;
            }
            for (std::size_t r = 0; r < rows; ++r) {
                const T* row = matrix + r * cols;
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
                y[r] = sum;
            }
        }

        template<typename T, typename IndexT>
        inline void scalar_spmv(
            std::size_t rows,
            std::size_t /*cols*/,
            const IndexT* row_ptr,
            const IndexT* col_idx,
            const T* values,
            const T* x,
            T* y
        ) noexcept {
            if (rows == 0 || row_ptr == nullptr || y == nullptr) {
                return;
            }
            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t row_start = static_cast<std::size_t>(row_ptr[r]);
                const std::size_t row_end = static_cast<std::size_t>(row_ptr[r + 1]);
                T sum{0};
                for (std::size_t k = row_start; k < row_end; ++k) {
                    sum += values[k] * x[static_cast<std::size_t>(col_idx[k])];
                }
                y[r] = sum;
            }
        }

        template<typename T>
        inline void scalar_contract_axis(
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
                        for (std::size_t l = 0; l < eff_active; ++l) {
                            T acc = accumulate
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
                        if (!accumulate) {
                            for (std::size_t l = eff_active; l < lane_width; ++l) {
                                out_row[l] = T{0};
                            }
                        }
                    }
                }
            }
        }
    } // namespace detail

    [[nodiscard]] inline bool is_tier_compiled(IsaTier tier) noexcept {
        return tier == IsaTier::scalar;
    }

    [[nodiscard]] inline IsaTier detect_isa() noexcept {
        return IsaTier::scalar;
    }

    [[nodiscard]] inline IsaTier active_isa() noexcept {
        return IsaTier::scalar;
    }

    [[nodiscard]] inline double dot(const double* a, const double* b, std::size_t n) noexcept {
        return detail::scalar_dot(a, b, n);
    }
    [[nodiscard]] inline float dot(const float* a, const float* b, std::size_t n) noexcept {
        return detail::scalar_dot(a, b, n);
    }
    [[nodiscard]] inline double dot_for_tier(IsaTier /*tier*/, const double* a, const double* b, std::size_t n) noexcept {
        return detail::scalar_dot(a, b, n);
    }
    [[nodiscard]] inline float dot_for_tier(IsaTier /*tier*/, const float* a, const float* b, std::size_t n) noexcept {
        return detail::scalar_dot(a, b, n);
    }

    inline void matvec(const double* matrix, const double* x, double* y, std::size_t rows, std::size_t cols) noexcept {
        detail::scalar_matvec(matrix, x, y, rows, cols);
    }
    inline void matvec(const float* matrix, const float* x, float* y, std::size_t rows, std::size_t cols) noexcept {
        detail::scalar_matvec(matrix, x, y, rows, cols);
    }
    inline void matvec_for_tier(IsaTier /*tier*/, const double* matrix, const double* x, double* y, std::size_t rows, std::size_t cols) noexcept {
        detail::scalar_matvec(matrix, x, y, rows, cols);
    }
    inline void matvec_for_tier(IsaTier /*tier*/, const float* matrix, const float* x, float* y, std::size_t rows, std::size_t cols) noexcept {
        detail::scalar_matvec(matrix, x, y, rows, cols);
    }

    inline void spmv(
        std::size_t rows, std::size_t cols,
        const std::size_t* row_ptr, const std::size_t* col_idx,
        const double* values, const double* x, double* y
    ) noexcept {
        detail::scalar_spmv(rows, cols, row_ptr, col_idx, values, x, y);
    }
    inline void spmv(
        std::size_t rows, std::size_t cols,
        const std::size_t* row_ptr, const std::size_t* col_idx,
        const float* values, const float* x, float* y
    ) noexcept {
        detail::scalar_spmv(rows, cols, row_ptr, col_idx, values, x, y);
    }
    inline void spmv(
        std::size_t rows, std::size_t cols,
        const std::uint32_t* row_ptr, const std::uint32_t* col_idx,
        const double* values, const double* x, double* y
    ) noexcept {
        detail::scalar_spmv(rows, cols, row_ptr, col_idx, values, x, y);
    }
    inline void spmv(
        std::size_t rows, std::size_t cols,
        const std::uint32_t* row_ptr, const std::uint32_t* col_idx,
        const float* values, const float* x, float* y
    ) noexcept {
        detail::scalar_spmv(rows, cols, row_ptr, col_idx, values, x, y);
    }

    inline void spmv_for_tier(
        IsaTier /*tier*/,
        std::size_t rows, std::size_t cols,
        const std::size_t* row_ptr, const std::size_t* col_idx,
        const double* values, const double* x, double* y
    ) noexcept {
        detail::scalar_spmv(rows, cols, row_ptr, col_idx, values, x, y);
    }
    inline void spmv_for_tier(
        IsaTier /*tier*/,
        std::size_t rows, std::size_t cols,
        const std::size_t* row_ptr, const std::size_t* col_idx,
        const float* values, const float* x, float* y
    ) noexcept {
        detail::scalar_spmv(rows, cols, row_ptr, col_idx, values, x, y);
    }
    inline void spmv_for_tier(
        IsaTier /*tier*/,
        std::size_t rows, std::size_t cols,
        const std::uint32_t* row_ptr, const std::uint32_t* col_idx,
        const double* values, const double* x, double* y
    ) noexcept {
        detail::scalar_spmv(rows, cols, row_ptr, col_idx, values, x, y);
    }
    inline void spmv_for_tier(
        IsaTier /*tier*/,
        std::size_t rows, std::size_t cols,
        const std::uint32_t* row_ptr, const std::uint32_t* col_idx,
        const float* values, const float* x, float* y
    ) noexcept {
        detail::scalar_spmv(rows, cols, row_ptr, col_idx, values, x, y);
    }

    inline void contract_axis(
        const double* in_data, double* out_data,
        std::size_t lane_width, std::size_t active_lanes,
        std::size_t inner, std::size_t outer,
        std::size_t n_in, std::size_t n_out,
        const double* op, std::size_t ld,
        bool accumulate
    ) noexcept {
        detail::scalar_contract_axis(
            in_data, out_data, lane_width, active_lanes,
            inner, outer, n_in, n_out, op, ld, accumulate
        );
    }
    inline void contract_axis(
        const float* in_data, float* out_data,
        std::size_t lane_width, std::size_t active_lanes,
        std::size_t inner, std::size_t outer,
        std::size_t n_in, std::size_t n_out,
        const float* op, std::size_t ld,
        bool accumulate
    ) noexcept {
        detail::scalar_contract_axis(
            in_data, out_data, lane_width, active_lanes,
            inner, outer, n_in, n_out, op, ld, accumulate
        );
    }
    inline void contract_axis_for_tier(
        IsaTier /*tier*/,
        const double* in_data, double* out_data,
        std::size_t lane_width, std::size_t active_lanes,
        std::size_t inner, std::size_t outer,
        std::size_t n_in, std::size_t n_out,
        const double* op, std::size_t ld,
        bool accumulate
    ) noexcept {
        detail::scalar_contract_axis(
            in_data, out_data, lane_width, active_lanes,
            inner, outer, n_in, n_out, op, ld, accumulate
        );
    }
    inline void contract_axis_for_tier(
        IsaTier /*tier*/,
        const float* in_data, float* out_data,
        std::size_t lane_width, std::size_t active_lanes,
        std::size_t inner, std::size_t outer,
        std::size_t n_in, std::size_t n_out,
        const float* op, std::size_t ld,
        bool accumulate
    ) noexcept {
        detail::scalar_contract_axis(
            in_data, out_data, lane_width, active_lanes,
            inner, outer, n_in, n_out, op, ld, accumulate
        );
    }

#endif // KEISAN_RUNTIME_DISPATCH

    // ------------------------------------------------------------------------
    // Bounds-checked std::span wrappers (respect KEISAN_NO_CHECKS / KEISAN_NO_EXCEPTIONS)
    // ------------------------------------------------------------------------
    [[nodiscard]] inline double dot(std::span<const double> a, std::span<const double> b) {
        KEISAN_CHECK_SIZE_EQ(a.size(), b.size(), "keisan::dispatch: dot span size mismatch");
        return dot(a.data(), b.data(), a.size());
    }
    [[nodiscard]] inline float dot(std::span<const float> a, std::span<const float> b) {
        KEISAN_CHECK_SIZE_EQ(a.size(), b.size(), "keisan::dispatch: dot span size mismatch");
        return dot(a.data(), b.data(), a.size());
    }

    inline void matvec(
        std::span<const double> matrix,
        std::span<const double> x,
        std::span<double> y,
        std::size_t rows,
        std::size_t cols
    ) {
        if (rows == 0 || cols == 0) {
            return;
        }
#if !defined(KEISAN_NO_CHECKS)
        if (rows > static_cast<std::size_t>(-1) / cols) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan::dispatch: matvec dimensions overflow");
            return;
        }
        if (matrix.size() < rows * cols || x.size() < cols || y.size() < rows) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan::dispatch: matvec span size too small");
            return;
        }
#endif
        matvec(matrix.data(), x.data(), y.data(), rows, cols);
    }

    inline void matvec(
        std::span<const float> matrix,
        std::span<const float> x,
        std::span<float> y,
        std::size_t rows,
        std::size_t cols
    ) {
        if (rows == 0 || cols == 0) {
            return;
        }
#if !defined(KEISAN_NO_CHECKS)
        if (rows > static_cast<std::size_t>(-1) / cols) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan::dispatch: matvec dimensions overflow");
            return;
        }
        if (matrix.size() < rows * cols || x.size() < cols || y.size() < rows) [[unlikely]] {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan::dispatch: matvec span size too small");
            return;
        }
#endif
        matvec(matrix.data(), x.data(), y.data(), rows, cols);
    }

} // namespace keisan::dispatch
