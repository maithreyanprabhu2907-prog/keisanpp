#pragma once

// keisan/simd/traits.hpp - SimdTraits, SimdMask, SimdVec forward decl

#include "../config/platform.hpp"

namespace keisan::simd {

    template<std::size_t Alignment>
    [[nodiscard]] KEISAN_FORCE_INLINE bool is_aligned(const void* ptr) noexcept {
        static_assert(Alignment > 0 && (Alignment & (Alignment - 1)) == 0,
                      "keisan::simd::is_aligned requires a power-of-two alignment");
        return (reinterpret_cast<std::uintptr_t>(ptr) & (Alignment - 1)) == 0;
    }

    template<typename T>
    struct SimdTraits {
        static constexpr bool is_supported = false;
        static constexpr std::size_t width = 1;
    };

    template<typename T>
    inline constexpr bool is_supported_v = SimdTraits<std::remove_cv_t<T>>::is_supported;

    template<typename T>
    inline constexpr std::size_t width_v = SimdTraits<std::remove_cv_t<T>>::width;

    template<typename T>
    struct SimdMask;

    template<typename T>
    struct SimdVec;

#if defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_STD_SIMD)
    inline constexpr bool needs_alignment_dispatch = false;
#elif (defined(KEISAN_HAS_SVE) || defined(KEISAN_HAS_RVV)) && !defined(KEISAN_HAS_STD_SIMD)
    inline constexpr bool needs_alignment_dispatch = false;
#elif !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && !defined(KEISAN_HAS_NEON) && !defined(KEISAN_HAS_SVE) && !defined(KEISAN_HAS_RVV)
    inline constexpr bool needs_alignment_dispatch = false;
#else
    inline constexpr bool needs_alignment_dispatch = true;
#endif

} // namespace keisan::simd
