#pragma once

// keisan/simd/backends/sve.hpp - Arm SVE / SVE2 backend (VLA + fixed-VL SimdVec)
//
// Two layers are provided:
// 1. keisan::simd::sve_vla (enabled when KEISAN_HAS_SVE_VLA is defined, i.e.
//    __ARM_FEATURE_SVE without KEISAN_NO_INTRINSICS / __SYCL_DEVICE_ONLY__):
//    Pure vector-length-agnostic (VLA) SVE/SVE2 operations and tail-safe array
//    kernels driven by svwhilelt_b*_u64 for arbitrary runtime vector lengths
//    (128..2048 bits) and odd tail counts with zero out-of-bounds accesses.
// 2. Fixed-width SimdTraits<T>/SimdMask<T>/SimdVec<T> specializations for
//    float and double (enabled when KEISAN_HAS_SVE is defined, requiring
//    -msve-vector-bits=N so __ARM_FEATURE_SVE_BITS is a compile-time constant
//    for SimdVec<T>::width compatibility). Integer specializations for
//    int32_t/uint32_t/int64_t/uint64_t live in include/keisan/simd/integers.hpp.

#include "../traits.hpp"

namespace keisan::simd {

#if defined(KEISAN_HAS_SVE_VLA)

    namespace sve_vla {

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE std::size_t runtime_width() noexcept {
            static_assert(sizeof(T) == 4 || sizeof(T) == 8, "sve_vla supports 32-bit and 64-bit lanes");
            if constexpr (sizeof(T) == 4) {
                return static_cast<std::size_t>(svcntw());
            } else {
                return static_cast<std::size_t>(svcntd());
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t ptrue() noexcept {
            static_assert(sizeof(T) == 4 || sizeof(T) == 8, "sve_vla supports 32-bit and 64-bit lanes");
            if constexpr (sizeof(T) == 4) {
                return svptrue_b32();
            } else {
                return svptrue_b64();
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t whilelt(std::size_t idx, std::size_t count) noexcept {
            static_assert(sizeof(T) == 4 || sizeof(T) == 8, "sve_vla supports 32-bit and 64-bit lanes");
            if constexpr (sizeof(T) == 4) {
                return svwhilelt_b32_u64(static_cast<std::uint64_t>(idx), static_cast<std::uint64_t>(count));
            } else {
                return svwhilelt_b64_u64(static_cast<std::uint64_t>(idx), static_cast<std::uint64_t>(count));
            }
        }

        // Broadcast
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t splat(float v) noexcept { return svdup_n_f32(v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t splat(double v) noexcept { return svdup_n_f64(v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t splat(std::int32_t v) noexcept { return svdup_n_s32(v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t splat(std::uint32_t v) noexcept { return svdup_n_u32(v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t splat(std::int64_t v) noexcept { return svdup_n_s64(v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t splat(std::uint64_t v) noexcept { return svdup_n_u64(v); }

        // Predicated loads/stores (zero out-of-bounds memory access for any tail count)
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t load(svbool_t pg, const float* p) noexcept { return svld1_f32(pg, p); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t load(svbool_t pg, const double* p) noexcept { return svld1_f64(pg, p); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t load(svbool_t pg, const std::int32_t* p) noexcept { return svld1_s32(pg, p); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t load(svbool_t pg, const std::uint32_t* p) noexcept { return svld1_u32(pg, p); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t load(svbool_t pg, const std::int64_t* p) noexcept { return svld1_s64(pg, p); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t load(svbool_t pg, const std::uint64_t* p) noexcept { return svld1_u64(pg, p); }

        KEISAN_FORCE_INLINE void store(svbool_t pg, float* p, svfloat32_t v) noexcept { svst1_f32(pg, p, v); }
        KEISAN_FORCE_INLINE void store(svbool_t pg, double* p, svfloat64_t v) noexcept { svst1_f64(pg, p, v); }
        KEISAN_FORCE_INLINE void store(svbool_t pg, std::int32_t* p, svint32_t v) noexcept { svst1_s32(pg, p, v); }
        KEISAN_FORCE_INLINE void store(svbool_t pg, std::uint32_t* p, svuint32_t v) noexcept { svst1_u32(pg, p, v); }
        KEISAN_FORCE_INLINE void store(svbool_t pg, std::int64_t* p, svint64_t v) noexcept { svst1_s64(pg, p, v); }
        KEISAN_FORCE_INLINE void store(svbool_t pg, std::uint64_t* p, svuint64_t v) noexcept { svst1_u64(pg, p, v); }

        // Arithmetic (signed integer ops use unsigned reinterpret for wrapping two's-complement with zero UB)
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t add(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svadd_f32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t add(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svadd_f64_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t add(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svreinterpret_s32_u32(svadd_u32_x(pg, svreinterpret_u32_s32(a), svreinterpret_u32_s32(b))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t add(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svadd_u32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t add(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svreinterpret_s64_u64(svadd_u64_x(pg, svreinterpret_u64_s64(a), svreinterpret_u64_s64(b))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t add(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svadd_u64_x(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t sub(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svsub_f32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t sub(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svsub_f64_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t sub(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svreinterpret_s32_u32(svsub_u32_x(pg, svreinterpret_u32_s32(a), svreinterpret_u32_s32(b))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t sub(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svsub_u32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t sub(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svreinterpret_s64_u64(svsub_u64_x(pg, svreinterpret_u64_s64(a), svreinterpret_u64_s64(b))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t sub(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svsub_u64_x(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t mul(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svmul_f32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t mul(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svmul_f64_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t mul(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svreinterpret_s32_u32(svmul_u32_x(pg, svreinterpret_u32_s32(a), svreinterpret_u32_s32(b))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t mul(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svmul_u32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t mul(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svreinterpret_s64_u64(svmul_u64_x(pg, svreinterpret_u64_s64(a), svreinterpret_u64_s64(b))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t mul(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svmul_u64_x(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t div(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svdiv_f32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t div(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svdiv_f64_x(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t neg(svbool_t pg, svfloat32_t a) noexcept { return svneg_f32_x(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t neg(svbool_t pg, svfloat64_t a) noexcept { return svneg_f64_x(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t neg(svbool_t pg, svint32_t a) noexcept { return svreinterpret_s32_u32(svsub_u32_x(pg, svdup_n_u32(0U), svreinterpret_u32_s32(a))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t neg(svbool_t pg, svuint32_t a) noexcept { return svsub_u32_x(pg, svdup_n_u32(0U), a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t neg(svbool_t pg, svint64_t a) noexcept { return svreinterpret_s64_u64(svsub_u64_x(pg, svdup_n_u64(0ULL), svreinterpret_u64_s64(a))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t neg(svbool_t pg, svuint64_t a) noexcept { return svsub_u64_x(pg, svdup_n_u64(0ULL), a); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t abs(svbool_t pg, svfloat32_t a) noexcept { return svabs_f32_x(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t abs(svbool_t pg, svfloat64_t a) noexcept { return svabs_f64_x(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t abs(svbool_t pg, svint32_t a) noexcept { return svsel_s32(svcmplt_s32(pg, a, svdup_n_s32(0)), neg(pg, a), a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t abs(svbool_t, svuint32_t a) noexcept { return a; }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t abs(svbool_t pg, svint64_t a) noexcept { return svsel_s64(svcmplt_s64(pg, a, svdup_n_s64(0)), neg(pg, a), a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t abs(svbool_t, svuint64_t a) noexcept { return a; }

        // FMA: a * b + c (svmla_f*_x computes op1 + op2 * op3)
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t fma(svbool_t pg, svfloat32_t a, svfloat32_t b, svfloat32_t c) noexcept { return svmla_f32_x(pg, c, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t fma(svbool_t pg, svfloat64_t a, svfloat64_t b, svfloat64_t c) noexcept { return svmla_f64_x(pg, c, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t fma(svbool_t pg, svint32_t a, svint32_t b, svint32_t c) noexcept { return add(pg, mul(pg, a, b), c); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t fma(svbool_t pg, svuint32_t a, svuint32_t b, svuint32_t c) noexcept { return add(pg, mul(pg, a, b), c); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t fma(svbool_t pg, svint64_t a, svint64_t b, svint64_t c) noexcept { return add(pg, mul(pg, a, b), c); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t fma(svbool_t pg, svuint64_t a, svuint64_t b, svuint64_t c) noexcept { return add(pg, mul(pg, a, b), c); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t sqrt(svbool_t pg, svfloat32_t a) noexcept { return svsqrt_f32_x(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t sqrt(svbool_t pg, svfloat64_t a) noexcept { return svsqrt_f64_x(pg, a); }

        // Select: returns a where m is true, b where false
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t select(svbool_t m, svfloat32_t a, svfloat32_t b) noexcept { return svsel_f32(m, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t select(svbool_t m, svfloat64_t a, svfloat64_t b) noexcept { return svsel_f64(m, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t select(svbool_t m, svint32_t a, svint32_t b) noexcept { return svsel_s32(m, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t select(svbool_t m, svuint32_t a, svuint32_t b) noexcept { return svsel_u32(m, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t select(svbool_t m, svint64_t a, svint64_t b) noexcept { return svsel_s64(m, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t select(svbool_t m, svuint64_t a, svuint64_t b) noexcept { return svsel_u64(m, a, b); }

        // Comparisons
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpeq(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svcmpeq_f32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpeq(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svcmpeq_f64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpeq(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svcmpeq_s32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpeq(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svcmpeq_u32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpeq(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svcmpeq_s64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpeq(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svcmpeq_u64(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpne(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svcmpne_f32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpne(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svcmpne_f64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpne(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svcmpne_s32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpne(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svcmpne_u32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpne(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svcmpne_s64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpne(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svcmpne_u64(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmplt(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svcmplt_f32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmplt(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svcmplt_f64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmplt(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svcmplt_s32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmplt(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svcmplt_u32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmplt(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svcmplt_s64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmplt(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svcmplt_u64(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmple(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svcmple_f32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmple(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svcmple_f64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmple(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svcmple_s32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmple(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svcmple_u32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmple(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svcmple_s64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmple(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svcmple_u64(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpgt(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svcmpgt_f32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpgt(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svcmpgt_f64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpgt(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svcmpgt_s32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpgt(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svcmpgt_u32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpgt(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svcmpgt_s64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpgt(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svcmpgt_u64(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpge(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svcmpge_f32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpge(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svcmpge_f64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpge(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svcmpge_s32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpge(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svcmpge_u32(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpge(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svcmpge_s64(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svbool_t cmpge(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svcmpge_u64(pg, a, b); }

        // min/max matching std::min/std::max (b < a ? b : a and a < b ? b : a)
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t min(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svsel_f32(svcmplt_f32(pg, b, a), b, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t min(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svsel_f64(svcmplt_f64(pg, b, a), b, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t min(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svmin_s32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t min(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svmin_u32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t min(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svmin_s64_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t min(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svmin_u64_x(pg, a, b); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t max(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svsel_f32(svcmplt_f32(pg, a, b), b, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t max(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svsel_f64(svcmplt_f64(pg, a, b), b, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t max(svbool_t pg, svint32_t a, svint32_t b) noexcept { return svmax_s32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t max(svbool_t pg, svuint32_t a, svuint32_t b) noexcept { return svmax_u32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t max(svbool_t pg, svint64_t a, svint64_t b) noexcept { return svmax_s64_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t max(svbool_t pg, svuint64_t a, svuint64_t b) noexcept { return svmax_u64_x(pg, a, b); }

        // Hardware NaN-propagating FP min/max
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t min_nan(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svmin_f32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t min_nan(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svmin_f64_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t max_nan(svbool_t pg, svfloat32_t a, svfloat32_t b) noexcept { return svmax_f32_x(pg, a, b); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t max_nan(svbool_t pg, svfloat64_t a, svfloat64_t b) noexcept { return svmax_f64_x(pg, a, b); }

        // Reductions
        [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(svbool_t pg, svfloat32_t a) noexcept { return svaddv_f32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(svbool_t pg, svfloat64_t a) noexcept { return svaddv_f64(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int32_t reduce_add(svbool_t pg, svint32_t a) noexcept {
            return static_cast<std::int32_t>(static_cast<std::uint32_t>(svaddv_u32(pg, svreinterpret_u32_s32(a))));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint32_t reduce_add(svbool_t pg, svuint32_t a) noexcept {
            return static_cast<std::uint32_t>(svaddv_u32(pg, a));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int64_t reduce_add(svbool_t pg, svint64_t a) noexcept {
            return static_cast<std::int64_t>(svaddv_u64(pg, svreinterpret_u64_s64(a)));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint64_t reduce_add(svbool_t pg, svuint64_t a) noexcept {
            return static_cast<std::uint64_t>(svaddv_u64(pg, a));
        }

        // Number-preferring FP min/max reductions (svminnmv/svmaxnmv) and exact integer reductions
        [[nodiscard]] KEISAN_FORCE_INLINE float reduce_min(svbool_t pg, svfloat32_t a) noexcept { return svminnmv_f32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE double reduce_min(svbool_t pg, svfloat64_t a) noexcept { return svminnmv_f64(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int32_t reduce_min(svbool_t pg, svint32_t a) noexcept { return svminv_s32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint32_t reduce_min(svbool_t pg, svuint32_t a) noexcept { return svminv_u32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int64_t reduce_min(svbool_t pg, svint64_t a) noexcept { return svminv_s64(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint64_t reduce_min(svbool_t pg, svuint64_t a) noexcept { return svminv_u64(pg, a); }

        [[nodiscard]] KEISAN_FORCE_INLINE float reduce_max(svbool_t pg, svfloat32_t a) noexcept { return svmaxnmv_f32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE double reduce_max(svbool_t pg, svfloat64_t a) noexcept { return svmaxnmv_f64(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int32_t reduce_max(svbool_t pg, svint32_t a) noexcept { return svmaxv_s32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint32_t reduce_max(svbool_t pg, svuint32_t a) noexcept { return svmaxv_u32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int64_t reduce_max(svbool_t pg, svint64_t a) noexcept { return svmaxv_s64(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint64_t reduce_max(svbool_t pg, svuint64_t a) noexcept { return svmaxv_u64(pg, a); }

        // NaN-propagating FP min/max reductions
        [[nodiscard]] KEISAN_FORCE_INLINE float reduce_min_nan(svbool_t pg, svfloat32_t a) noexcept { return svminv_f32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE double reduce_min_nan(svbool_t pg, svfloat64_t a) noexcept { return svminv_f64(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE float reduce_max_nan(svbool_t pg, svfloat32_t a) noexcept { return svmaxv_f32(pg, a); }
        [[nodiscard]] KEISAN_FORCE_INLINE double reduce_max_nan(svbool_t pg, svfloat64_t a) noexcept { return svmaxv_f64(pg, a); }

        // Predicate queries
        [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(svbool_t pg, svbool_t m) noexcept {
            return svptest_any(pg, m);
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(svbool_t pg, svbool_t m, std::size_t not_found) noexcept {
            static_assert(sizeof(T) == 4 || sizeof(T) == 8, "sve_vla supports 32-bit and 64-bit lanes");
            if (!svptest_any(pg, m)) {
                return not_found;
            }
            const svbool_t before = svbrkb_b_z(pg, m);
            if constexpr (sizeof(T) == 4) {
                return static_cast<std::size_t>(svcntp_b32(pg, before));
            } else {
                return static_cast<std::size_t>(svcntp_b64(pg, before));
            }
        }

        // Tail-safe VLA merging helpers for array reductions
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t merge_add(svbool_t pg, svfloat32_t acc, svfloat32_t v) noexcept { return svadd_f32_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t merge_add(svbool_t pg, svfloat64_t acc, svfloat64_t v) noexcept { return svadd_f64_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t merge_add(svbool_t pg, svint32_t acc, svint32_t v) noexcept { return svreinterpret_s32_u32(svadd_u32_m(pg, svreinterpret_u32_s32(acc), svreinterpret_u32_s32(v))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t merge_add(svbool_t pg, svuint32_t acc, svuint32_t v) noexcept { return svadd_u32_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t merge_add(svbool_t pg, svint64_t acc, svint64_t v) noexcept { return svreinterpret_s64_u64(svadd_u64_m(pg, svreinterpret_u64_s64(acc), svreinterpret_u64_s64(v))); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t merge_add(svbool_t pg, svuint64_t acc, svuint64_t v) noexcept { return svadd_u64_m(pg, acc, v); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t merge_min(svbool_t pg, svfloat32_t acc, svfloat32_t v) noexcept { return svminnm_f32_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t merge_min(svbool_t pg, svfloat64_t acc, svfloat64_t v) noexcept { return svminnm_f64_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t merge_min(svbool_t pg, svint32_t acc, svint32_t v) noexcept { return svmin_s32_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t merge_min(svbool_t pg, svuint32_t acc, svuint32_t v) noexcept { return svmin_u32_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t merge_min(svbool_t pg, svint64_t acc, svint64_t v) noexcept { return svmin_s64_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t merge_min(svbool_t pg, svuint64_t acc, svuint64_t v) noexcept { return svmin_u64_m(pg, acc, v); }

        [[nodiscard]] KEISAN_FORCE_INLINE svfloat32_t merge_max(svbool_t pg, svfloat32_t acc, svfloat32_t v) noexcept { return svmaxnm_f32_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svfloat64_t merge_max(svbool_t pg, svfloat64_t acc, svfloat64_t v) noexcept { return svmaxnm_f64_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint32_t merge_max(svbool_t pg, svint32_t acc, svint32_t v) noexcept { return svmax_s32_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint32_t merge_max(svbool_t pg, svuint32_t acc, svuint32_t v) noexcept { return svmax_u32_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svint64_t merge_max(svbool_t pg, svint64_t acc, svint64_t v) noexcept { return svmax_s64_m(pg, acc, v); }
        [[nodiscard]] KEISAN_FORCE_INLINE svuint64_t merge_max(svbool_t pg, svuint64_t acc, svuint64_t v) noexcept { return svmax_u64_m(pg, acc, v); }

        // Tail-safe VLA array kernels (zero OOB for any runtime VL and odd tail count)
        template<typename T>
        inline void array_add(const T* a, const T* b, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, add(pg, load(pg, a + i), load(pg, b + i)));
            }
        }

        template<typename T>
        inline void array_sub(const T* a, const T* b, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, sub(pg, load(pg, a + i), load(pg, b + i)));
            }
        }

        template<typename T>
        inline void array_mul(const T* a, const T* b, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, mul(pg, load(pg, a + i), load(pg, b + i)));
            }
        }

        template<typename T>
            requires std::is_floating_point_v<T>
        inline void array_div(const T* a, const T* b, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, div(pg, load(pg, a + i), load(pg, b + i)));
            }
        }

        template<typename T>
        inline void array_fma(const T* a, const T* b, const T* c, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, fma(pg, load(pg, a + i), load(pg, b + i), load(pg, c + i)));
            }
        }

        template<typename T>
        inline void array_abs(const T* a, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, abs(pg, load(pg, a + i)));
            }
        }

        template<typename T>
            requires std::is_floating_point_v<T>
        inline void array_sqrt(const T* a, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, sqrt(pg, load(pg, a + i)));
            }
        }

        template<typename T>
        inline void array_min(const T* a, const T* b, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, min(pg, load(pg, a + i), load(pg, b + i)));
            }
        }

        template<typename T>
        inline void array_max(const T* a, const T* b, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                store(pg, out + i, max(pg, load(pg, a + i), load(pg, b + i)));
            }
        }

        template<typename T>
        inline void array_select_lt(const T* a, const T* b, const T* when_true, const T* when_false, T* out, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                const svbool_t m = cmplt(pg, load(pg, a + i), load(pg, b + i));
                store(pg, out + i, select(m, load(pg, when_true + i), load(pg, when_false + i)));
            }
        }

        template<typename T>
        [[nodiscard]] inline T array_reduce_add(const T* src, std::size_t n) noexcept {
            if (n == 0) {
                return T{0};
            }
            const std::size_t vl = runtime_width<T>();
            auto acc = splat(T{0});
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                acc = merge_add(pg, acc, load(pg, src + i));
            }
            return reduce_add(ptrue<T>(), acc);
        }

        template<typename T>
        [[nodiscard]] inline T array_reduce_min(const T* src, std::size_t n) noexcept {
            if (n == 0) {
                if constexpr (std::is_floating_point_v<T>) {
                    return std::numeric_limits<T>::quiet_NaN();
                } else {
                    return std::numeric_limits<T>::max();
                }
            }
            const std::size_t vl = runtime_width<T>();
            const svbool_t pg0 = whilelt<T>(0, n);
            auto acc = load(pg0, src);
            for (std::size_t i = vl; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                acc = merge_min(pg, acc, load(pg, src + i));
            }
            return reduce_min(pg0, acc);
        }

        template<typename T>
        [[nodiscard]] inline T array_reduce_max(const T* src, std::size_t n) noexcept {
            if (n == 0) {
                if constexpr (std::is_floating_point_v<T>) {
                    return std::numeric_limits<T>::quiet_NaN();
                } else {
                    return std::numeric_limits<T>::min();
                }
            }
            const std::size_t vl = runtime_width<T>();
            const svbool_t pg0 = whilelt<T>(0, n);
            auto acc = load(pg0, src);
            for (std::size_t i = vl; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                acc = merge_max(pg, acc, load(pg, src + i));
            }
            return reduce_max(pg0, acc);
        }

        template<typename T>
        [[nodiscard]] inline std::size_t array_find_first_gt(const T* src, T threshold, std::size_t n) noexcept {
            const std::size_t vl = runtime_width<T>();
            const auto tv = splat(threshold);
            for (std::size_t i = 0; i < n; i += vl) {
                const svbool_t pg = whilelt<T>(i, n);
                const svbool_t m = cmpgt(pg, load(pg, src + i), tv);
                if (any_of(pg, m)) {
                    return i + first_true_lane<T>(pg, m, vl);
                }
            }
            return n;
        }

    } // namespace sve_vla

#endif // KEISAN_HAS_SVE_VLA

// ============================================================================
// Fixed-width SVE SimdTraits / SimdMask / SimdVec (requires -msve-vector-bits=N)
// ============================================================================
#if !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && defined(KEISAN_HAS_SVE)

    namespace detail_sve {
        using fixed_bool_t = svbool_t __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
        using fixed_f64_t = svfloat64_t __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
        using fixed_f32_t = svfloat32_t __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
        using fixed_s32_t = svint32_t __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
        using fixed_u32_t = svuint32_t __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
        using fixed_s64_t = svint64_t __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
        using fixed_u64_t = svuint64_t __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
    } // namespace detail_sve

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = static_cast<std::size_t>(__ARM_FEATURE_SVE_BITS) / 64U;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = static_cast<std::size_t>(__ARM_FEATURE_SVE_BITS) / 32U;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = SimdTraits<double>::width;
        detail_sve::fixed_bool_t m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? svptrue_b64() : svpfalse_b()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(svbool_t m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(svnot_b_z(svptrue_b64(), m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(svand_b_z(svptrue_b64(), m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(svorr_b_z(svptrue_b64(), m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            const std::uint64_t idx = static_cast<std::uint64_t>(lane);
            return svptest_any(svwhilelt_b64_u64(idx, idx + 1ULL), m_);
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = SimdTraits<float>::width;
        detail_sve::fixed_bool_t m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(b ? svptrue_b32() : svpfalse_b()) {}
        KEISAN_FORCE_INLINE explicit SimdMask(svbool_t m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(svnot_b_z(svptrue_b32(), m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(svand_b_z(svptrue_b32(), m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(svorr_b_z(svptrue_b32(), m_, o.m_));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            const std::uint64_t idx = static_cast<std::uint64_t>(lane);
            return svptest_any(svwhilelt_b32_u64(idx, idx + 1ULL), m_);
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = SimdTraits<double>::width;
        detail_sve::fixed_f64_t v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(svdup_n_f64(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(svfloat64_t v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t runtime_width() noexcept { return static_cast<std::size_t>(svcntd()); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(svld1_f64(svptrue_b64(), p));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { svst1_f64(svptrue_b64(), p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept {
            return loadu(p);
        }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { storeu(p); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec load_masked(const double* p, std::size_t count) noexcept {
            return SimdVec(svld1_f64(svwhilelt_b64_u64(0ULL, static_cast<std::uint64_t>(count)), p));
        }
        KEISAN_FORCE_INLINE void store_masked(double* p, std::size_t count) const noexcept {
            svst1_f64(svwhilelt_b64_u64(0ULL, static_cast<std::uint64_t>(count)), p, v_);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            return svlastb_f64(svwhilelt_b64_u64(0ULL, static_cast<std::uint64_t>(lane) + 1ULL), v_);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(svneg_f64_x(svptrue_b64(), v_)); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(svadd_f64_x(svptrue_b64(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(svsub_f64_x(svptrue_b64(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(svmul_f64_x(svptrue_b64(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(svdiv_f64_x(svptrue_b64(), v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = svadd_f64_x(svptrue_b64(), v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = svsub_f64_x(svptrue_b64(), v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = svmul_f64_x(svptrue_b64(), v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = svdiv_f64_x(svptrue_b64(), v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(svcmpeq_f64(svptrue_b64(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(svcmpne_f64(svptrue_b64(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(svcmplt_f64(svptrue_b64(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(svcmple_f64(svptrue_b64(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(svcmpgt_f64(svptrue_b64(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(svcmpge_f64(svptrue_b64(), v_, o.v_)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = SimdTraits<float>::width;
        detail_sve::fixed_f32_t v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(svdup_n_f32(s)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(svfloat32_t v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t runtime_width() noexcept { return static_cast<std::size_t>(svcntw()); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(svld1_f32(svptrue_b32(), p));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { svst1_f32(svptrue_b32(), p, v_); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept {
            return loadu(p);
        }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { storeu(p); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec load_masked(const float* p, std::size_t count) noexcept {
            return SimdVec(svld1_f32(svwhilelt_b32_u64(0ULL, static_cast<std::uint64_t>(count)), p));
        }
        KEISAN_FORCE_INLINE void store_masked(float* p, std::size_t count) const noexcept {
            svst1_f32(svwhilelt_b32_u64(0ULL, static_cast<std::uint64_t>(count)), p, v_);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            return svlastb_f32(svwhilelt_b32_u64(0ULL, static_cast<std::uint64_t>(lane) + 1ULL), v_);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(svneg_f32_x(svptrue_b32(), v_)); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(svadd_f32_x(svptrue_b32(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(svsub_f32_x(svptrue_b32(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(svmul_f32_x(svptrue_b32(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(svdiv_f32_x(svptrue_b32(), v_, o.v_)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = svadd_f32_x(svptrue_b32(), v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = svsub_f32_x(svptrue_b32(), v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = svmul_f32_x(svptrue_b32(), v_, o.v_); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = svdiv_f32_x(svptrue_b32(), v_, o.v_); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(svcmpeq_f32(svptrue_b32(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(svcmpne_f32(svptrue_b32(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(svcmplt_f32(svptrue_b32(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(svcmple_f32(svptrue_b32(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(svcmpgt_f32(svptrue_b32(), v_, o.v_)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(svcmpge_f32(svptrue_b32(), v_, o.v_)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(svsel_f64(m.m_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(svsel_f32(m.m_, a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(svabs_f64_x(svptrue_b64(), a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(svabs_f32_x(svptrue_b32(), a.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(svmla_f64_x(svptrue_b64(), c.v_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(svmla_f32_x(svptrue_b32(), c.v_, a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fnma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(svmls_f64_x(svptrue_b64(), c.v_, a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fnma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(svmls_f32_x(svptrue_b32(), c.v_, a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fms(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(svmla_f64_x(svptrue_b64(), svneg_f64_x(svptrue_b64(), c.v_), a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fms(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(svmla_f32_x(svptrue_b32(), svneg_f32_x(svptrue_b32(), c.v_), a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(svsqrt_f64_x(svptrue_b64(), a.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(svsqrt_f32_x(svptrue_b32(), a.v_));
    }

    // Match std::min/std::max NaN and signed-zero semantics (b < a ? b : a and a < b ? b : a).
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

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> min_nan(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(svmin_f64_x(svptrue_b64(), a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> min_nan(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(svmin_f32_x(svptrue_b32(), a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> max_nan(const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(svmax_f64_x(svptrue_b64(), a.v_, b.v_));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> max_nan(const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(svmax_f32_x(svptrue_b32(), a.v_, b.v_));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        return svaddv_f64(svptrue_b64(), a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        return svaddv_f32(svptrue_b32(), a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_min(const SimdVec<double>& a) noexcept {
        return svminnmv_f64(svptrue_b64(), a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_min(const SimdVec<float>& a) noexcept {
        return svminnmv_f32(svptrue_b32(), a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_max(const SimdVec<double>& a) noexcept {
        return svmaxnmv_f64(svptrue_b64(), a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_max(const SimdVec<float>& a) noexcept {
        return svmaxnmv_f32(svptrue_b32(), a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_min_nan(const SimdVec<double>& a) noexcept {
        return svminv_f64(svptrue_b64(), a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_min_nan(const SimdVec<float>& a) noexcept {
        return svminv_f32(svptrue_b32(), a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_max_nan(const SimdVec<double>& a) noexcept {
        return svmaxv_f64(svptrue_b64(), a.v_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_max_nan(const SimdVec<float>& a) noexcept {
        return svmaxv_f32(svptrue_b32(), a.v_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return svptest_any(svptrue_b64(), m.m_);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return svptest_any(svptrue_b32(), m.m_);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        const svbool_t pg = svptrue_b64();
        return svptest_any(pg, m.m_)
            ? static_cast<std::size_t>(svcntp_b64(pg, svbrkb_b_z(pg, m.m_)))
            : SimdMask<double>::width;
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        const svbool_t pg = svptrue_b32();
        return svptest_any(pg, m.m_)
            ? static_cast<std::size_t>(svcntp_b32(pg, svbrkb_b_z(pg, m.m_)))
            : SimdMask<float>::width;
    }

#endif // fixed-width SVE

} // namespace keisan::simd
