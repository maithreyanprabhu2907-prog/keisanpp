#pragma once

/*
 * keisan/ksimd.hpp
 *
 * Portable SIMD backend trait and platform/compiler configuration macros.
 *   - C++26 std::simd when KEISAN_HAS_STD_SIMD is enabled and neither
 *     KEISAN_NO_STD_SIMD nor KEISAN_NO_INTRINSICS is defined.
 *   - C++20 portable SIMD backend using x86 AVX/AVX2/SSE2 or ARM64 NEON
 *     intrinsics when available and !defined(KEISAN_NO_INTRINSICS).
 *   - Clean scalar fallback under KEISAN_NO_INTRINSICS or __SYCL_DEVICE_ONLY__.
 */

#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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
    (defined(__aarch64__) || defined(_M_ARM64))
#include <arm_neon.h>
#define KEISAN_HAS_NEON 1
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
#else
#define KEISAN_FORCE_INLINE inline
#define KEISAN_NOINLINE
#endif

#define KEISAN_HOST_DEVICE_INLINE KEISAN_HOST_DEVICE KEISAN_FORCE_INLINE
#define KEISAN_DEVICE_INLINE KEISAN_DEVICE KEISAN_FORCE_INLINE

#ifndef KEISAN_RESTRICT
#if defined(__GNUC__) || defined(__clang__)
#define KEISAN_RESTRICT __restrict__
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

#if defined(__SYCL_DEVICE_ONLY__)
#define KEISAN_SYCL_TRAP() do { if (!std::is_constant_evaluated()) { __builtin_trap(); } } while (false)
#define KEISAN_THROW_OR_ABORT(exc_type, msg) do { (void)(msg); assert(false && (msg)); KEISAN_SYCL_TRAP(); } while (false)
#define KEISAN_THROW_BAD_ALLOC(msg) do { (void)(msg); assert(false && (msg)); KEISAN_SYCL_TRAP(); } while (false)
#define KEISAN_DEVICE_ASSERT(cond, msg) do { (void)(msg); if (!(cond)) [[unlikely]] { assert(false && (msg)); KEISAN_SYCL_TRAP(); } } while (false)
#elif defined(KEISAN_NO_EXCEPTIONS)
#define KEISAN_THROW_OR_ABORT(exc_type, msg) do { (void)(msg); assert(false && (msg)); std::abort(); } while (false)
#define KEISAN_THROW_BAD_ALLOC(msg) do { (void)(msg); assert(false && (msg)); std::abort(); } while (false)
#define KEISAN_DEVICE_ASSERT(cond, msg) do { (void)(msg); if (!(cond)) { assert(false && (msg)); std::abort(); } } while (false)
#else
#define KEISAN_THROW_OR_ABORT(exc_type, msg) throw exc_type(msg)
#define KEISAN_THROW_BAD_ALLOC(msg) throw std::bad_alloc()
#define KEISAN_DEVICE_ASSERT(cond, msg) do { if (!(cond)) { throw std::invalid_argument(msg); } } while (false)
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
#elif !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && !defined(KEISAN_HAS_NEON)
    inline constexpr bool needs_alignment_dispatch = false;
#else
    inline constexpr bool needs_alignment_dispatch = true;
#endif

#if defined(KEISAN_HAS_STD_SIMD)

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    struct SimdTraits<T> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = std::simd::vec<T>::size();
    };

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    struct SimdMask<T> {
        using raw_type = typename std::simd::vec<T>::mask_type;
        static constexpr std::size_t width = std::simd::vec<T>::size();
        raw_type m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept : m_(b) {}
        KEISAN_FORCE_INLINE constexpr explicit SimdMask(raw_type m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept { return SimdMask(!m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept { return SimdMask(m_ && o.m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept { return SimdMask(m_ || o.m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept { return m_[lane]; }
    };

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    struct SimdVec<T> {
        using value_type = T;
        using mask_type = SimdMask<T>;
        using raw_type = std::simd::vec<T>;
        static constexpr std::size_t width = raw_type::size();
        raw_type v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(T s) noexcept : v_(s) {}
        KEISAN_FORCE_INLINE constexpr explicit SimdVec(raw_type v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const T* p) noexcept {
            return SimdVec(std::simd::unchecked_load<raw_type>(std::span<const T>(p, width)));
        }
        KEISAN_FORCE_INLINE void storeu(T* p) const noexcept {
            std::simd::unchecked_store(v_, std::span<T>(p, width));
        }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const T* p) noexcept {
            return SimdVec(std::simd::unchecked_load<raw_type>(
                std::span<const T>(std::assume_aligned<alignof(raw_type)>(p), width)));
        }
        KEISAN_FORCE_INLINE void storea(T* p) const noexcept {
            std::simd::unchecked_store(v_, std::span<T>(std::assume_aligned<alignof(raw_type)>(p), width));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE T operator[](std::size_t lane) const noexcept { return v_[lane]; }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(-v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(v_ + o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(v_ - o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(v_ * o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(v_ / o.v_); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ += o.v_; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ -= o.v_; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ *= o.v_; return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ /= o.v_; return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(v_ == o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(v_ != o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(v_ < o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(v_ <= o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(v_ > o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(v_ >= o.v_); }
    };

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return SimdVec<T>(std::simd::select(m.m_, a.v_, b.v_));
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        using std::abs;
        if constexpr (requires(const typename SimdVec<T>::raw_type& x) { abs(x); }) {
            return SimdVec<T>(abs(a.v_));
        } else {
            // IEEE 754 abs clears the sign bit (including -0.0 and -qNaN) without raising FE_INVALID.
            alignas(64) T buf[SimdVec<T>::width];
            a.storeu(buf);
            for (std::size_t i = 0; i < SimdVec<T>::width; ++i) {
                buf[i] = std::fabs(buf[i]);
            }
            return SimdVec<T>::loadu(buf);
        }
    }

    namespace detail_std_simd {
        using std::sqrt;
        template<typename X>
        concept has_adl_sqrt = requires(const X& x) { sqrt(x); };

        template<typename T, std::size_t W>
        KEISAN_FORCE_INLINE void fma_lanes(
            T* KEISAN_RESTRICT dst,
            const T* KEISAN_RESTRICT a,
            const T* KEISAN_RESTRICT b,
            const T* KEISAN_RESTRICT c) noexcept {
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)
            if constexpr (std::is_same_v<T, double> && W == 8) {
                _mm512_store_pd(dst, _mm512_fmadd_pd(_mm512_load_pd(a), _mm512_load_pd(b), _mm512_load_pd(c)));
                return;
            } else if constexpr (std::is_same_v<T, float> && W == 16) {
                _mm512_store_ps(dst, _mm512_fmadd_ps(_mm512_load_ps(a), _mm512_load_ps(b), _mm512_load_ps(c)));
                return;
            }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__) && defined(__FMA__)
            if constexpr (std::is_same_v<T, double> && W == 4) {
                _mm256_store_pd(dst, _mm256_fmadd_pd(_mm256_load_pd(a), _mm256_load_pd(b), _mm256_load_pd(c)));
                return;
            } else if constexpr (std::is_same_v<T, float> && W == 8) {
                _mm256_store_ps(dst, _mm256_fmadd_ps(_mm256_load_ps(a), _mm256_load_ps(b), _mm256_load_ps(c)));
                return;
            }
#endif
#if defined(KEISAN_HAS_X86_INTRIN) && defined(__FMA__) && \
    (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))
            if constexpr (std::is_same_v<T, double> && W == 2) {
                _mm_store_pd(dst, _mm_fmadd_pd(_mm_load_pd(a), _mm_load_pd(b), _mm_load_pd(c)));
                return;
            } else if constexpr (std::is_same_v<T, float> && W == 4) {
                _mm_store_ps(dst, _mm_fmadd_ps(_mm_load_ps(a), _mm_load_ps(b), _mm_load_ps(c)));
                return;
            }
#endif
#if defined(KEISAN_HAS_NEON)
            if constexpr (std::is_same_v<T, double> && W == 2) {
                vst1q_f64(dst, vfmaq_f64(vld1q_f64(c), vld1q_f64(a), vld1q_f64(b)));
                return;
            } else if constexpr (std::is_same_v<T, float> && W == 4) {
                vst1q_f32(dst, vfmaq_f32(vld1q_f32(c), vld1q_f32(a), vld1q_f32(b)));
                return;
            }
#endif
            for (std::size_t i = 0; i < W; ++i) {
                dst[i] = std::fma(a[i], b[i], c[i]);
            }
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        using std::fma;
        if constexpr (requires(const typename SimdVec<T>::raw_type& x) { fma(x, x, x); }) {
            return SimdVec<T>(fma(a.v_, b.v_, c.v_));
        } else {
            constexpr std::size_t W = SimdVec<T>::width;
            alignas(64) T ba[W], bb[W], bc[W], bo[W];
            a.storeu(ba);
            b.storeu(bb);
            c.storeu(bc);
            detail_std_simd::fma_lanes<T, W>(bo, ba, bb, bc);
            return SimdVec<T>::loadu(bo);
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sqrt(const SimdVec<T>& a) noexcept {
        if constexpr (detail_std_simd::has_adl_sqrt<typename SimdVec<T>::raw_type>) {
            using std::sqrt;
            return SimdVec<T>(sqrt(a.v_));
        } else {
            alignas(64) T buf[SimdVec<T>::width];
            a.storeu(buf);
            for (std::size_t i = 0; i < SimdVec<T>::width; ++i) {
                buf[i] = std::sqrt(buf[i]);
            }
            return SimdVec<T>::loadu(buf);
        }
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select(b < a, b, a);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select(a < b, b, a);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_add(const SimdVec<T>& a) noexcept {
        return std::simd::reduce(a.v_);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<T>& m) noexcept {
        return std::simd::any_of(m.m_);
    }

    template<typename T>
        requires (std::is_same_v<T, float> || std::is_same_v<T, double>)
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        for (std::size_t lane = 0; lane < SimdMask<T>::width; ++lane) {
            if (m[lane]) return lane;
        }
        return SimdMask<T>::width;
    }

#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX512F__)

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 8;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 16;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = 8;
        __mmask8 m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? __mmask8{0xFFU} : __mmask8{0U}) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__mmask8 m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(static_cast<__mmask8>(~m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<__mmask8>(m_ & o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<__mmask8>(m_ | o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(m_) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = 16;
        __mmask16 m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? __mmask16{0xFFFFU} : __mmask16{0U}) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__mmask16 m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(static_cast<__mmask16>(~m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<__mmask16>(m_ & o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(static_cast<__mmask16>(m_ | o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(m_) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = 8;
        __m512d v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(_mm512_set1_pd(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m512d v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(_mm512_loadu_pd(p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { _mm512_storeu_pd(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return SimdVec(_mm512_load_pd(p));
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { _mm512_store_pd(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            alignas(64) double tmp[8];
            _mm512_store_pd(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm512_castsi512_pd(_mm512_xor_si512(
                _mm512_castpd_si512(v_),
                _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL)))));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm512_add_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm512_sub_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm512_mul_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm512_div_pd(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm512_add_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm512_sub_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm512_mul_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm512_div_pd(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_EQ_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_NEQ_UQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_LT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_LE_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_GT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_pd_mask(v_, o.v_, _CMP_GE_OQ)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = 16;
        __m512 v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(_mm512_set1_ps(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m512 v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(_mm512_loadu_ps(p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { _mm512_storeu_ps(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return SimdVec(_mm512_load_ps(p));
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { _mm512_store_ps(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            alignas(64) float tmp[16];
            _mm512_store_ps(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm512_castsi512_ps(_mm512_xor_si512(
                _mm512_castps_si512(v_),
                _mm512_set1_epi32(static_cast<int>(0x80000000U)))));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm512_add_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm512_sub_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm512_mul_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm512_div_ps(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm512_add_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm512_sub_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm512_mul_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm512_div_ps(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_EQ_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_NEQ_UQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_LT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_LE_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_GT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm512_cmp_ps_mask(v_, o.v_, _CMP_GE_OQ)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm512_mask_blend_pd(m.m_, b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm512_mask_blend_ps(m.m_, b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm512_abs_pd(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm512_abs_ps(a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(_mm512_fmadd_pd(a.v_, b.v_, c.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(_mm512_fmadd_ps(a.v_, b.v_, c.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm512_sqrt_pd(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm512_sqrt_ps(a.v_));
    }

    // x86 VMIN*/VMAX* return the second operand on NaN or signed-zero tie; swap (b, a)
    // so min/max match std::min/std::max (b < a ? b : a and a < b ? b : a).
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm512_min_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm512_min_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm512_max_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm512_max_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        return _mm512_reduce_add_pd(a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        return _mm512_reduce_add_ps(a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return m.m_ != 0;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return m.m_ != 0;
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(m.m_);
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<double>::width;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(m.m_);
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<float>::width;
    }

#elif defined(KEISAN_HAS_X86_INTRIN) && defined(__AVX__)

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 4;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 8;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = 4;
        __m256d m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm256_castsi256_pd(_mm256_set1_epi64x(-1)) : _mm256_setzero_pd()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m256d m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm256_xor_pd(m_, _mm256_castsi256_pd(_mm256_set1_epi64x(-1))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_and_pd(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_or_pd(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(_mm256_movemask_pd(m_)) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = 8;
        __m256 m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm256_castsi256_ps(_mm256_set1_epi32(-1)) : _mm256_setzero_ps()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m256 m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm256_xor_ps(m_, _mm256_castsi256_ps(_mm256_set1_epi32(-1))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_and_ps(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm256_or_ps(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(_mm256_movemask_ps(m_)) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = 4;
        __m256d v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(_mm256_set1_pd(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m256d v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(_mm256_loadu_pd(p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { _mm256_storeu_pd(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return SimdVec(_mm256_load_pd(p));
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { _mm256_store_pd(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            double tmp[4];
            _mm256_storeu_pd(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm256_xor_pd(v_, _mm256_set1_pd(-0.0)));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm256_add_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm256_sub_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm256_mul_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm256_div_pd(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm256_add_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm256_sub_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm256_mul_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm256_div_pd(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_EQ_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_NEQ_UQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_LT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_LE_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_GT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_pd(v_, o.v_, _CMP_GE_OQ)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = 8;
        __m256 v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(_mm256_set1_ps(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m256 v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(_mm256_loadu_ps(p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { _mm256_storeu_ps(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return SimdVec(_mm256_load_ps(p));
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { _mm256_store_ps(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            float tmp[8];
            _mm256_storeu_ps(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm256_xor_ps(v_, _mm256_set1_ps(-0.0f)));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm256_add_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm256_sub_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm256_mul_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm256_div_ps(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm256_add_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm256_sub_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm256_mul_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm256_div_ps(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_EQ_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_NEQ_UQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_LT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_LE_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_GT_OQ)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm256_cmp_ps(v_, o.v_, _CMP_GE_OQ)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm256_blendv_pd(b.v_, a.v_, m.m_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm256_blendv_ps(b.v_, a.v_, m.m_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm256_andnot_pd(_mm256_set1_pd(-0.0), a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
#if defined(__FMA__)
        return SimdVec<double>(_mm256_fmadd_pd(a.v_, b.v_, c.v_));
#else
        return a * b + c;
#endif
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
#if defined(__FMA__)
        return SimdVec<float>(_mm256_fmadd_ps(a.v_, b.v_, c.v_));
#else
        return a * b + c;
#endif
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm256_sqrt_pd(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm256_sqrt_ps(a.v_));
    }

    // x86 VMIN*/VMAX* return the second operand on NaN or signed-zero tie; swap (b, a)
    // so min/max match std::min/std::max (b < a ? b : a and a < b ? b : a).
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm256_min_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm256_min_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm256_max_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm256_max_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        const __m128d lo = _mm256_castpd256_pd128(a.v_);
        const __m128d hi = _mm256_extractf128_pd(a.v_, 1);
        const __m128d sum2 = _mm_add_pd(lo, hi);
        const __m128d shuf = _mm_unpackhi_pd(sum2, sum2);
        return _mm_cvtsd_f64(_mm_add_sd(sum2, shuf));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        const __m128 lo = _mm256_castps256_ps128(a.v_);
        const __m128 hi = _mm256_extractf128_ps(a.v_, 1);
        const __m128 sum4 = _mm_add_ps(lo, hi);
        const __m128 shuf1 = _mm_movehdup_ps(sum4);
        const __m128 sum2 = _mm_add_ps(sum4, shuf1);
        const __m128 shuf2 = _mm_movehl_ps(sum2, sum2);
        return _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return _mm256_movemask_pd(m.m_) != 0;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return _mm256_movemask_ps(m.m_) != 0;
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(_mm256_movemask_pd(m.m_));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<double>::width;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(_mm256_movemask_ps(m.m_));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<float>::width;
    }

#elif defined(KEISAN_HAS_X86_INTRIN) && (defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2))

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 2;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 4;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = 2;
        __m128d m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm_castsi128_pd(_mm_set1_epi64x(-1)) : _mm_setzero_pd()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m128d m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm_xor_pd(m_, _mm_castsi128_pd(_mm_set1_epi64x(-1))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm_and_pd(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm_or_pd(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(_mm_movemask_pd(m_)) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = 4;
        __m128 m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? _mm_castsi128_ps(_mm_set1_epi32(-1)) : _mm_setzero_ps()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(__m128 m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(_mm_xor_ps(m_, _mm_castsi128_ps(_mm_set1_epi32(-1))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(_mm_and_ps(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(_mm_or_ps(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return ((static_cast<unsigned>(_mm_movemask_ps(m_)) >> lane) & 1U) != 0U;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = 2;
        __m128d v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(_mm_set1_pd(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m128d v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(_mm_loadu_pd(p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { _mm_storeu_pd(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return SimdVec(_mm_load_pd(p));
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { _mm_store_pd(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            alignas(16) double tmp[2];
            _mm_store_pd(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm_xor_pd(v_, _mm_set1_pd(-0.0)));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm_add_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm_sub_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm_mul_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm_div_pd(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm_add_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm_sub_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm_mul_pd(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm_div_pd(v_, o.v_); return *this; }

        // Note: SSE2 CMPPD/CMPPS lacks quiet ordered <, <=, >, >= predicates; like scalar
        // x86-64 '<' and std::simd, relational ops (and min_nan/max_nan) may raise FE_INVALID on qNaN.
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm_cmpeq_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm_cmpneq_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm_cmplt_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm_cmple_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm_cmpgt_pd(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm_cmpge_pd(v_, o.v_)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = 4;
        __m128 v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(_mm_set1_ps(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(__m128 v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(_mm_loadu_ps(p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { _mm_storeu_ps(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return SimdVec(_mm_load_ps(p));
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { _mm_store_ps(p, v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, v_);
            return tmp[lane];
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept {
            return SimdVec(_mm_xor_ps(v_, _mm_set1_ps(-0.0f)));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(_mm_add_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(_mm_sub_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(_mm_mul_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(_mm_div_ps(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = _mm_add_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = _mm_sub_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = _mm_mul_ps(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = _mm_div_ps(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(_mm_cmpeq_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(_mm_cmpneq_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(_mm_cmplt_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(_mm_cmple_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(_mm_cmpgt_ps(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(_mm_cmpge_ps(v_, o.v_)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm_or_pd(_mm_and_pd(m.m_, a.v_), _mm_andnot_pd(m.m_, b.v_)));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm_or_ps(_mm_and_ps(m.m_, a.v_), _mm_andnot_ps(m.m_, b.v_)));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm_andnot_pd(_mm_set1_pd(-0.0), a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm_andnot_ps(_mm_set1_ps(-0.0f), a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
#if defined(__FMA__)
        return SimdVec<double>(_mm_fmadd_pd(a.v_, b.v_, c.v_));
#else
        return a * b + c;
#endif
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
#if defined(__FMA__)
        return SimdVec<float>(_mm_fmadd_ps(a.v_, b.v_, c.v_));
#else
        return a * b + c;
#endif
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(_mm_sqrt_pd(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(_mm_sqrt_ps(a.v_));
    }

    // x86 MIN*/MAX* return the second operand on NaN or signed-zero tie; swap (b, a)
    // so min/max match std::min/std::max (b < a ? b : a and a < b ? b : a).
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm_min_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm_min_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(_mm_max_pd(b.v_, a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(_mm_max_ps(b.v_, a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        const __m128d shuf = _mm_unpackhi_pd(a.v_, a.v_);
        return _mm_cvtsd_f64(_mm_add_sd(a.v_, shuf));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        const __m128 shuf1 = _mm_shuffle_ps(a.v_, a.v_, _MM_SHUFFLE(2, 3, 0, 1));
        const __m128 sum2 = _mm_add_ps(a.v_, shuf1);
        const __m128 shuf2 = _mm_movehl_ps(sum2, sum2);
        return _mm_cvtss_f32(_mm_add_ss(sum2, shuf2));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return _mm_movemask_pd(m.m_) != 0;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return _mm_movemask_ps(m.m_) != 0;
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(_mm_movemask_pd(m.m_));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<double>::width;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        const unsigned mask = static_cast<unsigned>(_mm_movemask_ps(m.m_));
        return mask ? static_cast<std::size_t>(std::countr_zero(mask)) : SimdMask<float>::width;
    }

#elif defined(KEISAN_HAS_NEON)

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 2;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = 4;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = 2;
        uint64x2_t m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept : m_(vdupq_n_u64(b ? ~0ULL : 0ULL)) {}
        KEISAN_FORCE_INLINE explicit SimdMask(uint64x2_t m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(veorq_u64(m_, vdupq_n_u64(~0ULL)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(vandq_u64(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(vorrq_u64(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            uint64_t tmp[2];
            vst1q_u64(tmp, m_);
            return tmp[lane] != 0;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = 4;
        uint32x4_t m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept : m_(vdupq_n_u32(b ? ~0U : 0U)) {}
        KEISAN_FORCE_INLINE explicit SimdMask(uint32x4_t m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(veorq_u32(m_, vdupq_n_u32(~0U)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(vandq_u32(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(vorrq_u32(m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            uint32_t tmp[4];
            vst1q_u32(tmp, m_);
            return tmp[lane] != 0;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = 2;
        float64x2_t v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(vdupq_n_f64(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(float64x2_t v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(vld1q_f64(p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { vst1q_f64(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return SimdVec(vld1q_f64(std::assume_aligned<16>(p)));
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { vst1q_f64(std::assume_aligned<16>(p), v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            return (lane == 0) ? vgetq_lane_f64(v_, 0) : vgetq_lane_f64(v_, 1);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(vnegq_f64(v_)); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(vaddq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(vsubq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(vmulq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(vdivq_f64(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = vaddq_f64(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = vsubq_f64(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = vmulq_f64(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = vdivq_f64(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(vceqq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return !(*this == o); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(vcltq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(vcleq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(vcgtq_f64(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(vcgeq_f64(v_, o.v_)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = 4;
        float32x4_t v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(vdupq_n_f32(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(float32x4_t v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(vld1q_f32(p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { vst1q_f32(p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return SimdVec(vld1q_f32(std::assume_aligned<16>(p)));
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { vst1q_f32(std::assume_aligned<16>(p), v_); }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            switch (lane) {
                case 0: return vgetq_lane_f32(v_, 0);
                case 1: return vgetq_lane_f32(v_, 1);
                case 2: return vgetq_lane_f32(v_, 2);
                default: return vgetq_lane_f32(v_, 3);
            }
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(vnegq_f32(v_)); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(vaddq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(vsubq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(vmulq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(vdivq_f32(v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = vaddq_f32(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = vsubq_f32(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = vmulq_f32(v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = vdivq_f32(v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(vceqq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return !(*this == o); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(vcltq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(vcleq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(vcgtq_f32(v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(vcgeq_f32(v_, o.v_)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(vbslq_f64(m.m_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(vbslq_f32(m.m_, a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(vabsq_f64(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(vabsq_f32(a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(vfmaq_f64(c.v_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(vfmaq_f32(c.v_, a.v_, b.v_));
    }

    // c - a * b (single fmls instruction on AArch64 NEON)
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fnma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(vfmsq_f64(c.v_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fnma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(vfmsq_f32(c.v_, a.v_, b.v_));
    }

    // a * b - c
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fms(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(vfmaq_f64(vnegq_f64(c.v_), a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fms(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(vfmaq_f32(vnegq_f32(c.v_), a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(vsqrtq_f64(a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(vsqrtq_f32(a.v_));
    }

    // Use select-based min/max on NEON so NaN and signed-zero semantics match
    // std::min/std::max (and kcore.hpp OpClamp) instead of FMIN/FMAX NaN propagation.
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return select(b < a, b, a);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return select(b < a, b, a);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return select(a < b, b, a);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return select(a < b, b, a);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        return vaddvq_f64(a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        return vaddvq_f32(a.v_);
    }

    // NEON FMIN/FMAX/FMINV/FMAXV propagate NaN in hardware; signed-zero ties (+0.0 == -0.0)
    // break as -0.0 for min_nan and +0.0 for max_nan (backend-defined for reductions).
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min_nan(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(vminq_f64(a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min_nan(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(vminq_f32(a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max_nan(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(vmaxq_f64(a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max_nan(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(vmaxq_f32(a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_min_nan(const SimdVec<double>& a) noexcept {
        return vgetq_lane_f64(vminq_f64(a.v_, vextq_f64(a.v_, a.v_, 1)), 0);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_min_nan(const SimdVec<float>& a) noexcept {
        return vminvq_f32(a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_max_nan(const SimdVec<double>& a) noexcept {
        return vgetq_lane_f64(vmaxq_f64(a.v_, vextq_f64(a.v_, a.v_, 1)), 0);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_max_nan(const SimdVec<float>& a) noexcept {
        return vmaxvq_f32(a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return vmaxvq_u32(vreinterpretq_u32_u64(m.m_)) != 0;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return vmaxvq_u32(m.m_) != 0;
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        for (std::size_t lane = 0; lane < SimdMask<double>::width; ++lane) {
            if (m[lane]) return lane;
        }
        return SimdMask<double>::width;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        for (std::size_t lane = 0; lane < SimdMask<float>::width; ++lane) {
            if (m[lane]) return lane;
        }
        return SimdMask<float>::width;
    }

#else

    template<typename T>
    struct SimdMask {
        static constexpr std::size_t width = 1;
        bool m_{false};
        constexpr SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE constexpr explicit SimdMask(bool b) noexcept : m_(b) {}
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdMask operator!() const noexcept { return SimdMask(!m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdMask operator&&(const SimdMask& o) const noexcept { return SimdMask(m_ && o.m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdMask operator||(const SimdMask& o) const noexcept { return SimdMask(m_ || o.m_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool operator[](std::size_t) const noexcept { return m_; }
    };

    template<typename T>
    struct SimdVec {
        using value_type = T;
        using mask_type = SimdMask<T>;
        static constexpr std::size_t width = 1;
        T v_{};
        constexpr SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE constexpr explicit SimdVec(T s) noexcept : v_(s) {}
        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return 1; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const T* p) noexcept { return SimdVec(*p); }
        KEISAN_FORCE_INLINE void storeu(T* p) const noexcept { *p = v_; }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const T* p) noexcept { return SimdVec(*p); }
        KEISAN_FORCE_INLINE void storea(T* p) const noexcept { *p = v_; }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr T operator[](std::size_t) const noexcept { return v_; }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator-() const noexcept { return SimdVec(-v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(v_ + o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(v_ - o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(v_ * o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(v_ / o.v_); }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator+=(const SimdVec& o) noexcept { v_ += o.v_; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator-=(const SimdVec& o) noexcept { v_ -= o.v_; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator*=(const SimdVec& o) noexcept { v_ *= o.v_; return *this; }
        KEISAN_FORCE_INLINE constexpr SimdVec& operator/=(const SimdVec& o) noexcept { v_ /= o.v_; return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator==(const SimdVec& o) const noexcept { return mask_type(v_ == o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(v_ != o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator<(const SimdVec& o) const noexcept { return mask_type(v_ < o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(v_ <= o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator>(const SimdVec& o) const noexcept { return mask_type(v_ > o.v_); }
        [[nodiscard]] KEISAN_FORCE_INLINE constexpr mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(v_ >= o.v_); }
    };

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> select(const SimdMask<T>& m, const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return m.m_ ? a : b;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> abs(const SimdVec<T>& a) noexcept {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::is_constant_evaluated()) {
                return SimdVec<T>(std::fabs(a.v_));
            }
            if constexpr (sizeof(T) == sizeof(std::uint64_t) && std::numeric_limits<T>::is_iec559) {
                const auto bits = std::bit_cast<std::uint64_t>(a.v_) & 0x7FFFFFFFFFFFFFFFULL;
                return SimdVec<T>(std::bit_cast<T>(bits));
            } else if constexpr (sizeof(T) == sizeof(std::uint32_t) && std::numeric_limits<T>::is_iec559) {
                const auto bits = std::bit_cast<std::uint32_t>(a.v_) & 0x7FFFFFFFU;
                return SimdVec<T>(std::bit_cast<T>(bits));
            }
        } else if constexpr (std::is_signed_v<T>) {
            using U = std::make_unsigned_t<T>;
            return SimdVec<T>(a.v_ < T{0} ? static_cast<T>(U{0} - static_cast<U>(a.v_)) : a.v_);
        } else if constexpr (std::is_unsigned_v<T>) {
            return a;
        }
        return SimdVec<T>(a.v_ == T{0} ? T{0} : (a.v_ < T{0} ? -a.v_ : a.v_));
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> fma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        if constexpr (std::is_floating_point_v<T>) {
            if (!std::is_constant_evaluated()) {
                return SimdVec<T>(std::fma(a.v_, b.v_, c.v_));
            }
        }
        return SimdVec<T>(a.v_ * b.v_ + c.v_);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<T> sqrt(const SimdVec<T>& a) noexcept {
        using std::sqrt;
        return SimdVec<T>(sqrt(a.v_));
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> min(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return SimdVec<T>(b.v_ < a.v_ ? b.v_ : a.v_);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> max(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return SimdVec<T>(a.v_ < b.v_ ? b.v_ : a.v_);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr T reduce_add(const SimdVec<T>& a) noexcept {
        return a.v_;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr bool any_of(const SimdMask<T>& m) noexcept {
        return m.m_;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr std::size_t first_true_lane(const SimdMask<T>& m) noexcept {
        return m.m_ ? 0 : 1;
    }

#endif

#if !defined(KEISAN_HAS_NEON) || defined(KEISAN_HAS_STD_SIMD)
    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> fnma(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return fma(-a, b, c);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> fms(const SimdVec<T>& a, const SimdVec<T>& b, const SimdVec<T>& c) noexcept {
        return fma(a, b, -c);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> min_nan(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select((b < a) || (b != b), b, a);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE constexpr SimdVec<T> max_nan(const SimdVec<T>& a, const SimdVec<T>& b) noexcept {
        return select((b > a) || (b != b), b, a);
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_min_nan(const SimdVec<T>& a) noexcept {
        T res = a[0];
        for (std::size_t k = 1; k < SimdVec<T>::width; ++k) {
            const T v = a[k];
            if constexpr (std::is_floating_point_v<T>) {
                if (std::isnan(v) || v < res) { res = v; }
            } else {
                if (v < res) { res = v; }
            }
        }
        return res;
    }

    template<typename T>
    [[nodiscard]] KEISAN_FORCE_INLINE T reduce_max_nan(const SimdVec<T>& a) noexcept {
        T res = a[0];
        for (std::size_t k = 1; k < SimdVec<T>::width; ++k) {
            const T v = a[k];
            if constexpr (std::is_floating_point_v<T>) {
                if (std::isnan(v) || v > res) { res = v; }
            } else {
                if (v > res) { res = v; }
            }
        }
        return res;
    }
#endif

} // namespace keisan::simd
