#pragma once

// src/dispatch/dispatch_table.hpp
// Internal function-pointer table shared between dispatch.cpp and per-ISA TUs.

#include <keisan/dispatch.hpp>

#include <cstddef>
#include <cstdint>

namespace keisan::dispatch::detail {

    struct KernelTable {
        IsaTier tier;
        double (*dot_f64)(const double*, const double*, std::size_t) noexcept;
        float (*dot_f32)(const float*, const float*, std::size_t) noexcept;

        void (*matvec_f64)(const double*, const double*, double*, std::size_t, std::size_t) noexcept;
        void (*matvec_f32)(const float*, const float*, float*, std::size_t, std::size_t) noexcept;

        void (*spmv_f64_sz)(
            std::size_t, std::size_t,
            const std::size_t*, const std::size_t*,
            const double*, const double*, double*
        ) noexcept;
        void (*spmv_f32_sz)(
            std::size_t, std::size_t,
            const std::size_t*, const std::size_t*,
            const float*, const float*, float*
        ) noexcept;
        void (*spmv_f64_u32)(
            std::size_t, std::size_t,
            const std::uint32_t*, const std::uint32_t*,
            const double*, const double*, double*
        ) noexcept;
        void (*spmv_f32_u32)(
            std::size_t, std::size_t,
            const std::uint32_t*, const std::uint32_t*,
            const float*, const float*, float*
        ) noexcept;

        void (*contract_axis_f64)(
            const double*, double*,
            std::size_t, std::size_t,
            std::size_t, std::size_t,
            std::size_t, std::size_t,
            const double*, std::size_t, bool
        ) noexcept;
        void (*contract_axis_f32)(
            const float*, float*,
            std::size_t, std::size_t,
            std::size_t, std::size_t,
            std::size_t, std::size_t,
            const float*, std::size_t, bool
        ) noexcept;
    };

    const KernelTable* get_table_scalar() noexcept;

#if defined(KEISAN_DISPATCH_HAS_SSE2)
    const KernelTable* get_table_sse2() noexcept;
#endif
#if defined(KEISAN_DISPATCH_HAS_AVX2)
    const KernelTable* get_table_avx2() noexcept;
#endif
#if defined(KEISAN_DISPATCH_HAS_AVX512)
    const KernelTable* get_table_avx512() noexcept;
#endif
#if defined(KEISAN_DISPATCH_HAS_NEON)
    const KernelTable* get_table_neon() noexcept;
#endif

} // namespace keisan::dispatch::detail
