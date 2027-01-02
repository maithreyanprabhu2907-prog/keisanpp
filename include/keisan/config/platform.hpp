#pragma once

// keisan/config/platform.hpp
// Platform detection, SIMD header guards, SYCL annotations, and error macros.

#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#if !defined(__SYCL_DEVICE_ONLY__)
#include <cstdio>
#endif
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <type_traits>

// Disabling macros (__SYCL_DEVICE_ONLY__, KEISAN_NO_INTRINSICS, KEISAN_NO_STD_SIMD)
// always override any pre-defined KEISAN_HAS_STD_SIMD so <simd> inclusion and
// backend selection stay consistent across ksimd.hpp and kcore.hpp.
#if defined(__SYCL_DEVICE_ONLY__) || defined(KEISAN_NO_INTRINSICS) || defined(KEISAN_NO_STD_SIMD)
#undef KEISAN_HAS_STD_SIMD
#elif defined(__has_include)
#if __has_include(<simd>)
#include <simd>
#if defined(__glibcxx_simd) || defined(__cpp_lib_simd)
#ifndef KEISAN_HAS_STD_SIMD
#define KEISAN_HAS_STD_SIMD 1
#endif
#else
#undef KEISAN_HAS_STD_SIMD
#endif
#else
#undef KEISAN_HAS_STD_SIMD
#endif
#else
#undef KEISAN_HAS_STD_SIMD
#endif

#if !defined(__SYCL_DEVICE_ONLY__) && !defined(KEISAN_NO_INTRINSICS) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#include <immintrin.h>
#define KEISAN_HAS_X86_INTRIN 1
#endif

#if !defined(__SYCL_DEVICE_ONLY__) && !defined(KEISAN_NO_INTRINSICS) && \
    defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#define KEISAN_HAS_SVE_VLA 1
#if defined(__ARM_FEATURE_SVE2)
#define KEISAN_HAS_SVE2 1
#endif
#if defined(__ARM_FEATURE_SVE_BITS) && (__ARM_FEATURE_SVE_BITS > 0)
#define KEISAN_HAS_SVE 1
#endif
#endif

#if !defined(__SYCL_DEVICE_ONLY__) && !defined(KEISAN_NO_INTRINSICS) && \
    (defined(__aarch64__) || defined(_M_ARM64)) && !defined(KEISAN_HAS_SVE)
#include <arm_neon.h>
#define KEISAN_HAS_NEON 1
#endif

#if !defined(__SYCL_DEVICE_ONLY__) && !defined(KEISAN_NO_INTRINSICS) && \
    defined(__riscv_vector)
#include <riscv_vector.h>
#define KEISAN_HAS_RVV_VLA 1
#if defined(__riscv_v_fixed_vlen) && (__riscv_v_fixed_vlen > 0)
#define KEISAN_HAS_RVV 1
#endif
#endif

#if defined(_OPENMP) && !defined(__SYCL_DEVICE_ONLY__)
#include <omp.h>
#endif

// ============================================================================
// SYCL & Device Compatibility Annotations (WITHOUT including SYCL headers)
// ============================================================================

#ifndef SYCL_EXTERNAL
#if defined(__SYCL_DEVICE_ONLY__) || defined(SYCL_LANGUAGE_VERSION)
#define SYCL_EXTERNAL __attribute__((sycl_device))
#else
#define SYCL_EXTERNAL
#endif
#endif

#ifndef KEISAN_DEVICE
#if defined(__SYCL_DEVICE_ONLY__)
#define KEISAN_DEVICE SYCL_EXTERNAL
#else
#define KEISAN_DEVICE
#endif
#endif

#ifndef KEISAN_HOST_DEVICE
#if defined(__SYCL_DEVICE_ONLY__) || defined(SYCL_LANGUAGE_VERSION)
#define KEISAN_HOST_DEVICE SYCL_EXTERNAL
#else
#define KEISAN_HOST_DEVICE
#endif
#endif

// ============================================================================
// Inlining, Restrict, Vectorization Pragmas, and Error Macros
// ============================================================================

#if defined(__GNUC__) || defined(__clang__)
#define KEISAN_FORCE_INLINE inline __attribute__((always_inline))
#define KEISAN_NOINLINE __attribute__((noinline))
#elif defined(_MSC_VER)
#define KEISAN_FORCE_INLINE __forceinline
#define KEISAN_NOINLINE __declspec(noinline)
#else
#define KEISAN_FORCE_INLINE inline
#define KEISAN_NOINLINE
#endif

#define KEISAN_HOST_DEVICE_INLINE KEISAN_HOST_DEVICE KEISAN_FORCE_INLINE
#define KEISAN_DEVICE_INLINE KEISAN_DEVICE KEISAN_FORCE_INLINE

#ifndef KEISAN_RESTRICT
#if defined(__GNUC__) || defined(__clang__)
#define KEISAN_RESTRICT __restrict__
#elif defined(_MSC_VER)
#define KEISAN_RESTRICT __restrict
#else
#define KEISAN_RESTRICT
#endif
#endif

#ifndef KEISAN_PRAGMA_SIMD
#if defined(__clang__)
#define KEISAN_PRAGMA_SIMD
#elif defined(__GNUC__)
#define KEISAN_PRAGMA_SIMD _Pragma("GCC ivdep")
#elif defined(_OPENMP)
#define KEISAN_PRAGMA_SIMD _Pragma("omp simd")
#else
#define KEISAN_PRAGMA_SIMD
#endif
#endif

namespace keisan::detail {

#if !defined(__SYCL_DEVICE_ONLY__)
inline constexpr void report_fatal_diagnostic(const char* msg) noexcept {
    if (!std::is_constant_evaluated()) {
        if (msg != nullptr && msg[0] != '\0') {
            (void)std::fputs(msg, stderr);
            (void)std::fputc('\n', stderr);
        } else {
            (void)std::fputs("keisan: fatal error\n", stderr);
        }
        (void)std::fflush(stderr);
    }
}
#endif

} // namespace keisan::detail

#if defined(__SYCL_DEVICE_ONLY__)
#define KEISAN_SYCL_TRAP() do { if (!std::is_constant_evaluated()) { __builtin_trap(); } } while (false)
#define KEISAN_THROW_OR_ABORT(exc_type, msg) do { (void)(msg); assert(false && (msg)); KEISAN_SYCL_TRAP(); } while (false)
#define KEISAN_THROW_BAD_ALLOC(msg) do { (void)(msg); assert(false && (msg)); KEISAN_SYCL_TRAP(); } while (false)
#define KEISAN_DEVICE_ASSERT(cond, msg) do { (void)(msg); if (!(cond)) [[unlikely]] { assert(false && (msg)); KEISAN_SYCL_TRAP(); } } while (false)
#elif defined(KEISAN_NO_EXCEPTIONS)
#define KEISAN_THROW_OR_ABORT(exc_type, msg) \
    do { \
        ::keisan::detail::report_fatal_diagnostic(msg); \
        assert(false && "keisan: fatal diagnostic"); \
        std::abort(); \
    } while (false)
#define KEISAN_THROW_BAD_ALLOC(msg) \
    do { \
        ::keisan::detail::report_fatal_diagnostic(msg); \
        assert(false && "keisan: fatal diagnostic"); \
        std::abort(); \
    } while (false)
#define KEISAN_DEVICE_ASSERT(cond, msg) \
    do { \
        if (!(cond)) [[unlikely]] { \
            ::keisan::detail::report_fatal_diagnostic(msg); \
            assert(false && "keisan: fatal diagnostic"); \
            std::abort(); \
        } \
    } while (false)
#else
#define KEISAN_THROW_OR_ABORT(exc_type, msg) throw exc_type(msg)
#define KEISAN_THROW_BAD_ALLOC(msg) \
    do { \
        ::keisan::detail::report_fatal_diagnostic(msg); \
        throw std::bad_alloc(); \
    } while (false)
#define KEISAN_DEVICE_ASSERT(cond, msg) do { if (!(cond)) { throw std::invalid_argument(msg); } } while (false)
#endif

// Customizable assertion hooks (analogous to eigen_assert).
// Define KEISAN_ASSERT(expr) or KEISAN_ASSERT_MSG(expr, msg) before including
// keisan headers to route assertion failures to a custom handler.
#if defined(KEISAN_ASSERT) && !defined(KEISAN_ASSERT_MSG)
#define KEISAN_ASSERT_MSG(expr, msg) \
    do { \
        (void)(msg); \
        KEISAN_ASSERT(expr); \
    } while (false)
#elif !defined(KEISAN_ASSERT) && defined(KEISAN_ASSERT_MSG)
#define KEISAN_ASSERT(expr) KEISAN_ASSERT_MSG(expr, "keisan assertion failed: " #expr)
#elif !defined(KEISAN_ASSERT) && !defined(KEISAN_ASSERT_MSG)
#if defined(NDEBUG)
#define KEISAN_ASSERT(expr) ((void)0)
#define KEISAN_ASSERT_MSG(expr, msg) ((void)0)
#elif defined(__SYCL_DEVICE_ONLY__)
#define KEISAN_ASSERT_MSG(expr, msg) \
    do { \
        if (!(expr)) [[unlikely]] { \
            assert(false && (msg)); \
            KEISAN_SYCL_TRAP(); \
        } \
    } while (false)
#define KEISAN_ASSERT(expr) KEISAN_ASSERT_MSG(expr, "keisan assertion failed: " #expr)
#else
#define KEISAN_ASSERT_MSG(expr, msg) \
    do { \
        if (!(expr)) [[unlikely]] { \
            ::keisan::detail::report_fatal_diagnostic(msg); \
            assert(false && "keisan: assertion failed"); \
            std::abort(); \
        } \
    } while (false)
#define KEISAN_ASSERT(expr) KEISAN_ASSERT_MSG(expr, "keisan assertion failed: " #expr)
#endif
#endif

#if defined(KEISAN_NO_CHECKS)
#define KEISAN_CHECK_SIZE_EQ(sz1, sz2, msg) ((void)0)
#else
#define KEISAN_CHECK_SIZE_EQ(sz1, sz2, msg) \
    do { \
        if ((sz1) != (sz2)) [[unlikely]] { \
            KEISAN_THROW_OR_ABORT(std::invalid_argument, msg); \
        } \
    } while (false)
#endif
