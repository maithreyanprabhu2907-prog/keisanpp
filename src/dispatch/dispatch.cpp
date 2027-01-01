// src/dispatch/dispatch.cpp
// Thread-safe, lock-free, zero-allocation runtime CPU dispatch table resolution.

#include "dispatch_table.hpp"

#include <atomic>

namespace keisan::dispatch {

    namespace {

        std::atomic<const detail::KernelTable*> g_active_table{nullptr};
        std::atomic<int> g_init_state{0}; // 0 = uninitialized, 1 = initializing, 2 = ready

        [[nodiscard]] IsaTier detect_isa_uncached() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
            __builtin_cpu_init();
#if defined(KEISAN_DISPATCH_HAS_AVX512)
            if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
                return IsaTier::avx512;
            }
#endif
#if defined(KEISAN_DISPATCH_HAS_AVX2)
            if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
                return IsaTier::avx2;
            }
#endif
#if defined(KEISAN_DISPATCH_HAS_SSE2)
            if (__builtin_cpu_supports("sse2")) {
                return IsaTier::sse2;
            }
#endif
#elif defined(KEISAN_DISPATCH_HAS_SSE2)
            return IsaTier::sse2;
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(KEISAN_DISPATCH_HAS_NEON)
            return IsaTier::neon;
#endif
#endif
            return IsaTier::scalar;
        }

        [[nodiscard]] const detail::KernelTable* table_for_tier(IsaTier tier) noexcept {
            switch (tier) {
                case IsaTier::scalar:
                    return detail::get_table_scalar();
                case IsaTier::sse2:
#if defined(KEISAN_DISPATCH_HAS_SSE2)
                    return detail::get_table_sse2();
#else
                    return detail::get_table_scalar();
#endif
                case IsaTier::avx2:
#if defined(KEISAN_DISPATCH_HAS_AVX2)
                    return detail::get_table_avx2();
#else
                    return detail::get_table_scalar();
#endif
                case IsaTier::avx512:
#if defined(KEISAN_DISPATCH_HAS_AVX512)
                    return detail::get_table_avx512();
#else
                    return detail::get_table_scalar();
#endif
                case IsaTier::neon:
#if defined(KEISAN_DISPATCH_HAS_NEON)
                    return detail::get_table_neon();
#else
                    return detail::get_table_scalar();
#endif
            }
            return detail::get_table_scalar();
        }

        [[nodiscard]] const detail::KernelTable* resolve_table_once() noexcept {
            const detail::KernelTable* cached = g_active_table.load(std::memory_order_acquire);
            if (cached != nullptr) [[likely]] {
                return cached;
            }
            int expected = 0;
            if (g_init_state.compare_exchange_strong(
                    expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
                const IsaTier detected = detect_isa_uncached();
                const detail::KernelTable* selected = table_for_tier(detected);
                g_active_table.store(selected, std::memory_order_release);
                g_init_state.store(2, std::memory_order_release);
                return selected;
            }
            while (g_init_state.load(std::memory_order_acquire) != 2) {
                // Bounded one-time wait while the initializing thread finishes CPU detection.
            }
            return g_active_table.load(std::memory_order_acquire);
        }

    } // namespace

    bool is_tier_compiled(IsaTier tier) noexcept {
        switch (tier) {
            case IsaTier::scalar:
                return true;
            case IsaTier::sse2:
#if defined(KEISAN_DISPATCH_HAS_SSE2)
                return true;
#else
                return false;
#endif
            case IsaTier::avx2:
#if defined(KEISAN_DISPATCH_HAS_AVX2)
                return true;
#else
                return false;
#endif
            case IsaTier::avx512:
#if defined(KEISAN_DISPATCH_HAS_AVX512)
                return true;
#else
                return false;
#endif
            case IsaTier::neon:
#if defined(KEISAN_DISPATCH_HAS_NEON)
                return true;
#else
                return false;
#endif
        }
        return false;
    }

    IsaTier detect_isa() noexcept {
        return resolve_table_once()->tier;
    }

    IsaTier active_isa() noexcept {
        return resolve_table_once()->tier;
    }

    double dot(const double* a, const double* b, std::size_t n) noexcept {
        return resolve_table_once()->dot_f64(a, b, n);
    }

    float dot(const float* a, const float* b, std::size_t n) noexcept {
        return resolve_table_once()->dot_f32(a, b, n);
    }

    double dot_for_tier(IsaTier tier, const double* a, const double* b, std::size_t n) noexcept {
        return table_for_tier(tier)->dot_f64(a, b, n);
    }

    float dot_for_tier(IsaTier tier, const float* a, const float* b, std::size_t n) noexcept {
        return table_for_tier(tier)->dot_f32(a, b, n);
    }

    void matvec(
        const double* matrix,
        const double* x,
        double* y,
        std::size_t rows,
        std::size_t cols
    ) noexcept {
        resolve_table_once()->matvec_f64(matrix, x, y, rows, cols);
    }

    void matvec(
        const float* matrix,
        const float* x,
        float* y,
        std::size_t rows,
        std::size_t cols
    ) noexcept {
        resolve_table_once()->matvec_f32(matrix, x, y, rows, cols);
    }

    void matvec_for_tier(
        IsaTier tier,
        const double* matrix,
        const double* x,
        double* y,
        std::size_t rows,
        std::size_t cols
    ) noexcept {
        table_for_tier(tier)->matvec_f64(matrix, x, y, rows, cols);
    }

    void matvec_for_tier(
        IsaTier tier,
        const float* matrix,
        const float* x,
        float* y,
        std::size_t rows,
        std::size_t cols
    ) noexcept {
        table_for_tier(tier)->matvec_f32(matrix, x, y, rows, cols);
    }

    void spmv(
        std::size_t rows,
        std::size_t cols,
        const std::size_t* row_ptr,
        const std::size_t* col_idx,
        const double* values,
        const double* x,
        double* y
    ) noexcept {
        resolve_table_once()->spmv_f64_sz(rows, cols, row_ptr, col_idx, values, x, y);
    }

    void spmv(
        std::size_t rows,
        std::size_t cols,
        const std::size_t* row_ptr,
        const std::size_t* col_idx,
        const float* values,
        const float* x,
        float* y
    ) noexcept {
        resolve_table_once()->spmv_f32_sz(rows, cols, row_ptr, col_idx, values, x, y);
    }

    void spmv(
        std::size_t rows,
        std::size_t cols,
        const std::uint32_t* row_ptr,
        const std::uint32_t* col_idx,
        const double* values,
        const double* x,
        double* y
    ) noexcept {
        resolve_table_once()->spmv_f64_u32(rows, cols, row_ptr, col_idx, values, x, y);
    }

    void spmv(
        std::size_t rows,
        std::size_t cols,
        const std::uint32_t* row_ptr,
        const std::uint32_t* col_idx,
        const float* values,
        const float* x,
        float* y
    ) noexcept {
        resolve_table_once()->spmv_f32_u32(rows, cols, row_ptr, col_idx, values, x, y);
    }

    void spmv_for_tier(
        IsaTier tier,
        std::size_t rows,
        std::size_t cols,
        const std::size_t* row_ptr,
        const std::size_t* col_idx,
        const double* values,
        const double* x,
        double* y
    ) noexcept {
        table_for_tier(tier)->spmv_f64_sz(rows, cols, row_ptr, col_idx, values, x, y);
    }

    void spmv_for_tier(
        IsaTier tier,
        std::size_t rows,
        std::size_t cols,
        const std::size_t* row_ptr,
        const std::size_t* col_idx,
        const float* values,
        const float* x,
        float* y
    ) noexcept {
        table_for_tier(tier)->spmv_f32_sz(rows, cols, row_ptr, col_idx, values, x, y);
    }

    void spmv_for_tier(
        IsaTier tier,
        std::size_t rows,
        std::size_t cols,
        const std::uint32_t* row_ptr,
        const std::uint32_t* col_idx,
        const double* values,
        const double* x,
        double* y
    ) noexcept {
        table_for_tier(tier)->spmv_f64_u32(rows, cols, row_ptr, col_idx, values, x, y);
    }

    void spmv_for_tier(
        IsaTier tier,
        std::size_t rows,
        std::size_t cols,
        const std::uint32_t* row_ptr,
        const std::uint32_t* col_idx,
        const float* values,
        const float* x,
        float* y
    ) noexcept {
        table_for_tier(tier)->spmv_f32_u32(rows, cols, row_ptr, col_idx, values, x, y);
    }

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
    ) noexcept {
        resolve_table_once()->contract_axis_f64(
            in_data, out_data, lane_width, active_lanes,
            inner, outer, n_in, n_out, op, ld, accumulate
        );
    }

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
    ) noexcept {
        resolve_table_once()->contract_axis_f32(
            in_data, out_data, lane_width, active_lanes,
            inner, outer, n_in, n_out, op, ld, accumulate
        );
    }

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
    ) noexcept {
        table_for_tier(tier)->contract_axis_f64(
            in_data, out_data, lane_width, active_lanes,
            inner, outer, n_in, n_out, op, ld, accumulate
        );
    }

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
    ) noexcept {
        table_for_tier(tier)->contract_axis_f32(
            in_data, out_data, lane_width, active_lanes,
            inner, outer, n_in, n_out, op, ld, accumulate
        );
    }

} // namespace keisan::dispatch
