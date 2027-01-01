#pragma once

// keisan/simd/backends/rvv.hpp - RISC-V RVV backend (VLA + fixed-VL SimdVec)
//
// Targets RVV Intrinsic Spec v0.12 / v1.0 (__riscv_ prefixed intrinsics).
// Two layers are provided:
// 1. keisan::simd::rvv_vla (enabled when KEISAN_HAS_RVV_VLA is defined, i.e.
//    __riscv_vector without KEISAN_NO_INTRINSICS / __SYCL_DEVICE_ONLY__):
//    Pure vector-length-agnostic (VLA) RVV operations and tail-safe array
//    kernels driven by __riscv_vsetvl_e*m1 for arbitrary runtime VLEN
//    (128..1024+ bits) and odd tail counts with zero out-of-bounds accesses.
// 2. Fixed-width SimdTraits<T>/SimdMask<T>/SimdVec<T> specializations for
//    float and double (enabled when KEISAN_HAS_RVV is defined, requiring
//    -mrvv-vector-bits=zvl so __riscv_v_fixed_vlen is a compile-time constant
//    for SimdVec<T>::width compatibility). Integer specializations for
//    int32_t/uint32_t/int64_t/uint64_t live in include/keisan/simd/integers.hpp.
//    SimdMask<T> stores fixed-width u32/u64 lane masks (all-ones/zero) and
//    converts to/from vbool32_t/vbool64_t on use, avoiding compiler-version
//    quirks with riscv_rvv_vector_bits on vbool types.

#include "../traits.hpp"

namespace keisan::simd {

#if defined(KEISAN_HAS_RVV_VLA)

    namespace rvv_vla {

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE std::size_t runtime_width() noexcept {
            static_assert(sizeof(T) == 4 || sizeof(T) == 8, "rvv_vla supports 32-bit and 64-bit lanes");
            if constexpr (sizeof(T) == 4) {
                return __riscv_vsetvlmax_e32m1();
            } else {
                return __riscv_vsetvlmax_e64m1();
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE std::size_t setvl(std::size_t remaining) noexcept {
            static_assert(sizeof(T) == 4 || sizeof(T) == 8, "rvv_vla supports 32-bit and 64-bit lanes");
            if constexpr (sizeof(T) == 4) {
                return __riscv_vsetvl_e32m1(remaining);
            } else {
                return __riscv_vsetvl_e64m1(remaining);
            }
        }

        // Broadcast
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t splat(float v, std::size_t vl) noexcept { return __riscv_vfmv_v_f_f32m1(v, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t splat(double v, std::size_t vl) noexcept { return __riscv_vfmv_v_f_f64m1(v, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t splat(std::int32_t v, std::size_t vl) noexcept { return __riscv_vmv_v_x_i32m1(v, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t splat(std::uint32_t v, std::size_t vl) noexcept { return __riscv_vmv_v_x_u32m1(v, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t splat(std::int64_t v, std::size_t vl) noexcept { return __riscv_vmv_v_x_i64m1(v, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t splat(std::uint64_t v, std::size_t vl) noexcept { return __riscv_vmv_v_x_u64m1(v, vl); }

        // Vector-length-predicated loads/stores (zero OOB access for any tail count)
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t load(const float* p, std::size_t vl) noexcept { return __riscv_vle32_v_f32m1(p, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t load(const double* p, std::size_t vl) noexcept { return __riscv_vle64_v_f64m1(p, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t load(const std::int32_t* p, std::size_t vl) noexcept { return __riscv_vle32_v_i32m1(p, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t load(const std::uint32_t* p, std::size_t vl) noexcept { return __riscv_vle32_v_u32m1(p, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t load(const std::int64_t* p, std::size_t vl) noexcept { return __riscv_vle64_v_i64m1(p, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t load(const std::uint64_t* p, std::size_t vl) noexcept { return __riscv_vle64_v_u64m1(p, vl); }

        KEISAN_FORCE_INLINE void store(float* p, vfloat32m1_t v, std::size_t vl) noexcept { __riscv_vse32_v_f32m1(p, v, vl); }
        KEISAN_FORCE_INLINE void store(double* p, vfloat64m1_t v, std::size_t vl) noexcept { __riscv_vse64_v_f64m1(p, v, vl); }
        KEISAN_FORCE_INLINE void store(std::int32_t* p, vint32m1_t v, std::size_t vl) noexcept { __riscv_vse32_v_i32m1(p, v, vl); }
        KEISAN_FORCE_INLINE void store(std::uint32_t* p, vuint32m1_t v, std::size_t vl) noexcept { __riscv_vse32_v_u32m1(p, v, vl); }
        KEISAN_FORCE_INLINE void store(std::int64_t* p, vint64m1_t v, std::size_t vl) noexcept { __riscv_vse64_v_i64m1(p, v, vl); }
        KEISAN_FORCE_INLINE void store(std::uint64_t* p, vuint64m1_t v, std::size_t vl) noexcept { __riscv_vse64_v_u64m1(p, v, vl); }

        // Arithmetic (signed integer ops use unsigned reinterpret for wrapping two's-complement with zero UB)
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t add(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vfadd_vv_f32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t add(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vfadd_vv_f64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t add(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept {
            return __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vadd_vv_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(a), __riscv_vreinterpret_v_i32m1_u32m1(b), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t add(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vadd_vv_u32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t add(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept {
            return __riscv_vreinterpret_v_u64m1_i64m1(__riscv_vadd_vv_u64m1(__riscv_vreinterpret_v_i64m1_u64m1(a), __riscv_vreinterpret_v_i64m1_u64m1(b), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t add(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vadd_vv_u64m1(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t sub(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vfsub_vv_f32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t sub(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vfsub_vv_f64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t sub(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept {
            return __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vsub_vv_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(a), __riscv_vreinterpret_v_i32m1_u32m1(b), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t sub(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vsub_vv_u32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t sub(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept {
            return __riscv_vreinterpret_v_u64m1_i64m1(__riscv_vsub_vv_u64m1(__riscv_vreinterpret_v_i64m1_u64m1(a), __riscv_vreinterpret_v_i64m1_u64m1(b), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t sub(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vsub_vv_u64m1(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t mul(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vfmul_vv_f32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t mul(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vfmul_vv_f64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t mul(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept {
            return __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vmul_vv_u32m1(__riscv_vreinterpret_v_i32m1_u32m1(a), __riscv_vreinterpret_v_i32m1_u32m1(b), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t mul(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmul_vv_u32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t mul(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept {
            return __riscv_vreinterpret_v_u64m1_i64m1(__riscv_vmul_vv_u64m1(__riscv_vreinterpret_v_i64m1_u64m1(a), __riscv_vreinterpret_v_i64m1_u64m1(b), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t mul(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmul_vv_u64m1(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t div(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vfdiv_vv_f32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t div(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vfdiv_vv_f64m1(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t neg(vfloat32m1_t a, std::size_t vl) noexcept { return __riscv_vfneg_v_f32m1(a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t neg(vfloat64m1_t a, std::size_t vl) noexcept { return __riscv_vfneg_v_f64m1(a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t neg(vint32m1_t a, std::size_t vl) noexcept {
            return __riscv_vreinterpret_v_u32m1_i32m1(__riscv_vsub_vv_u32m1(__riscv_vmv_v_x_u32m1(0U, vl), __riscv_vreinterpret_v_i32m1_u32m1(a), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t neg(vuint32m1_t a, std::size_t vl) noexcept {
            return __riscv_vsub_vv_u32m1(__riscv_vmv_v_x_u32m1(0U, vl), a, vl);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t neg(vint64m1_t a, std::size_t vl) noexcept {
            return __riscv_vreinterpret_v_u64m1_i64m1(__riscv_vsub_vv_u64m1(__riscv_vmv_v_x_u64m1(0ULL, vl), __riscv_vreinterpret_v_i64m1_u64m1(a), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t neg(vuint64m1_t a, std::size_t vl) noexcept {
            return __riscv_vsub_vv_u64m1(__riscv_vmv_v_x_u64m1(0ULL, vl), a, vl);
        }

        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t abs(vfloat32m1_t a, std::size_t vl) noexcept { return __riscv_vfabs_v_f32m1(a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t abs(vfloat64m1_t a, std::size_t vl) noexcept { return __riscv_vfabs_v_f64m1(a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t abs(vint32m1_t a, std::size_t vl) noexcept {
            const vbool32_t is_neg = __riscv_vmslt_vx_i32m1_b32(a, 0, vl);
            return __riscv_vmerge_vvm_i32m1(a, neg(a, vl), is_neg, vl);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t abs(vuint32m1_t a, std::size_t) noexcept { return a; }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t abs(vint64m1_t a, std::size_t vl) noexcept {
            const vbool64_t is_neg = __riscv_vmslt_vx_i64m1_b64(a, 0, vl);
            return __riscv_vmerge_vvm_i64m1(a, neg(a, vl), is_neg, vl);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t abs(vuint64m1_t a, std::size_t) noexcept { return a; }

        // FMA: a * b + c (__riscv_vfmacc_vv(vd, vs1, vs2, vl) computes vs1 * vs2 + vd)
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t fma(vfloat32m1_t a, vfloat32m1_t b, vfloat32m1_t c, std::size_t vl) noexcept { return __riscv_vfmacc_vv_f32m1(c, a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t fma(vfloat64m1_t a, vfloat64m1_t b, vfloat64m1_t c, std::size_t vl) noexcept { return __riscv_vfmacc_vv_f64m1(c, a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t fma(vint32m1_t a, vint32m1_t b, vint32m1_t c, std::size_t vl) noexcept { return add(mul(a, b, vl), c, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t fma(vuint32m1_t a, vuint32m1_t b, vuint32m1_t c, std::size_t vl) noexcept { return add(mul(a, b, vl), c, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t fma(vint64m1_t a, vint64m1_t b, vint64m1_t c, std::size_t vl) noexcept { return add(mul(a, b, vl), c, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t fma(vuint64m1_t a, vuint64m1_t b, vuint64m1_t c, std::size_t vl) noexcept { return add(mul(a, b, vl), c, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t sqrt(vfloat32m1_t a, std::size_t vl) noexcept { return __riscv_vfsqrt_v_f32m1(a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t sqrt(vfloat64m1_t a, std::size_t vl) noexcept { return __riscv_vfsqrt_v_f64m1(a, vl); }

        // Select: returns a where m is true, b where false.
        // Note: __riscv_vmerge_vvm(op_false, op_true, mask, vl) takes false operand FIRST.
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t select(vbool32_t m, vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vmerge_vvm_f32m1(b, a, m, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t select(vbool64_t m, vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vmerge_vvm_f64m1(b, a, m, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t select(vbool32_t m, vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmerge_vvm_i32m1(b, a, m, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t select(vbool32_t m, vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmerge_vvm_u32m1(b, a, m, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t select(vbool64_t m, vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmerge_vvm_i64m1(b, a, m, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t select(vbool64_t m, vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmerge_vvm_u64m1(b, a, m, vl); }

        // Comparisons
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpeq(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vmfeq_vv_f32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpeq(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vmfeq_vv_f64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpeq(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmseq_vv_i32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpeq(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmseq_vv_u32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpeq(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmseq_vv_i64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpeq(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmseq_vv_u64m1_b64(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpne(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vmfne_vv_f32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpne(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vmfne_vv_f64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpne(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsne_vv_i32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpne(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsne_vv_u32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpne(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsne_vv_i64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpne(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsne_vv_u64m1_b64(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmplt(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vmflt_vv_f32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmplt(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vmflt_vv_f64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmplt(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmslt_vv_i32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmplt(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsltu_vv_u32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmplt(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmslt_vv_i64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmplt(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsltu_vv_u64m1_b64(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmple(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vmfle_vv_f32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmple(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vmfle_vv_f64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmple(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsle_vv_i32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmple(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsleu_vv_u32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmple(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsle_vv_i64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmple(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsleu_vv_u64m1_b64(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpgt(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vmfgt_vv_f32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpgt(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vmfgt_vv_f64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpgt(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsgt_vv_i32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpgt(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsgtu_vv_u32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpgt(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsgt_vv_i64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpgt(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsgtu_vv_u64m1_b64(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpge(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vmfge_vv_f32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpge(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vmfge_vv_f64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpge(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsge_vv_i32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t cmpge(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmsgeu_vv_u32m1_b32(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpge(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsge_vv_i64m1_b64(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t cmpge(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmsgeu_vv_u64m1_b64(a, b, vl); }

        // min/max matching std::min/std::max (b < a ? b : a and a < b ? b : a)
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t min(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return select(cmplt(b, a, vl), b, a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t min(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return select(cmplt(b, a, vl), b, a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t min(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmin_vv_i32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t min(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vminu_vv_u32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t min(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmin_vv_i64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t min(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vminu_vv_u64m1(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t max(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return select(cmplt(a, b, vl), b, a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t max(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return select(cmplt(a, b, vl), b, a, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t max(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmax_vv_i32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t max(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmaxu_vv_u32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t max(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmax_vv_i64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t max(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmaxu_vv_u64m1(a, b, vl); }

        // IEEE-754 minNum / maxNum vector ops (used internally for number-preferring reductions)
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t min_num(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vfmin_vv_f32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t min_num(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vfmin_vv_f64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t min_num(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmin_vv_i32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t min_num(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vminu_vv_u32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t min_num(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmin_vv_i64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t min_num(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vminu_vv_u64m1(a, b, vl); }

        [[nodiscard]] KEISAN_FORCE_INLINE vfloat32m1_t max_num(vfloat32m1_t a, vfloat32m1_t b, std::size_t vl) noexcept { return __riscv_vfmax_vv_f32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vfloat64m1_t max_num(vfloat64m1_t a, vfloat64m1_t b, std::size_t vl) noexcept { return __riscv_vfmax_vv_f64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint32m1_t max_num(vint32m1_t a, vint32m1_t b, std::size_t vl) noexcept { return __riscv_vmax_vv_i32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t max_num(vuint32m1_t a, vuint32m1_t b, std::size_t vl) noexcept { return __riscv_vmaxu_vv_u32m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vint64m1_t max_num(vint64m1_t a, vint64m1_t b, std::size_t vl) noexcept { return __riscv_vmax_vv_i64m1(a, b, vl); }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t max_num(vuint64m1_t a, vuint64m1_t b, std::size_t vl) noexcept { return __riscv_vmaxu_vv_u64m1(a, b, vl); }

        // Reductions (wrapping unsigned sum for integers; qNaN identity for FP minNum/maxNum)
        [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(vfloat32m1_t a, std::size_t vl) noexcept {
            return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m1_f32m1(a, __riscv_vfmv_v_f_f32m1(0.0f, vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(vfloat64m1_t a, std::size_t vl) noexcept {
            return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredusum_vs_f64m1_f64m1(a, __riscv_vfmv_v_f_f64m1(0.0, vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int32_t reduce_add(vint32m1_t a, std::size_t vl) noexcept {
            const vuint32m1_t res = __riscv_vredsum_vs_u32m1_u32m1(
                __riscv_vreinterpret_v_i32m1_u32m1(a), __riscv_vmv_v_x_u32m1(0U, vl), vl);
            return static_cast<std::int32_t>(__riscv_vmv_x_s_u32m1_u32(res));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint32_t reduce_add(vuint32m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_u32m1_u32(__riscv_vredsum_vs_u32m1_u32m1(a, __riscv_vmv_v_x_u32m1(0U, vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int64_t reduce_add(vint64m1_t a, std::size_t vl) noexcept {
            const vuint64m1_t res = __riscv_vredsum_vs_u64m1_u64m1(
                __riscv_vreinterpret_v_i64m1_u64m1(a), __riscv_vmv_v_x_u64m1(0ULL, vl), vl);
            return static_cast<std::int64_t>(__riscv_vmv_x_s_u64m1_u64(res));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint64_t reduce_add(vuint64m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_u64m1_u64(__riscv_vredsum_vs_u64m1_u64m1(a, __riscv_vmv_v_x_u64m1(0ULL, vl), vl));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE float reduce_min(vfloat32m1_t a, std::size_t vl) noexcept {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmin_vs_f32m1_f32m1(a, __riscv_vfmv_v_f_f32m1(qnan, vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE double reduce_min(vfloat64m1_t a, std::size_t vl) noexcept {
            const double qnan = std::numeric_limits<double>::quiet_NaN();
            return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredmin_vs_f64m1_f64m1(a, __riscv_vfmv_v_f_f64m1(qnan, vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int32_t reduce_min(vint32m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_i32m1_i32(__riscv_vredmin_vs_i32m1_i32m1(a, __riscv_vmv_v_x_i32m1(std::numeric_limits<std::int32_t>::max(), vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint32_t reduce_min(vuint32m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_u32m1_u32(__riscv_vredminu_vs_u32m1_u32m1(a, __riscv_vmv_v_x_u32m1(std::numeric_limits<std::uint32_t>::max(), vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int64_t reduce_min(vint64m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_i64m1_i64(__riscv_vredmin_vs_i64m1_i64m1(a, __riscv_vmv_v_x_i64m1(std::numeric_limits<std::int64_t>::max(), vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint64_t reduce_min(vuint64m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_u64m1_u64(__riscv_vredminu_vs_u64m1_u64m1(a, __riscv_vmv_v_x_u64m1(std::numeric_limits<std::uint64_t>::max(), vl), vl));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE float reduce_max(vfloat32m1_t a, std::size_t vl) noexcept {
            const float qnan = std::numeric_limits<float>::quiet_NaN();
            return __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredmax_vs_f32m1_f32m1(a, __riscv_vfmv_v_f_f32m1(qnan, vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE double reduce_max(vfloat64m1_t a, std::size_t vl) noexcept {
            const double qnan = std::numeric_limits<double>::quiet_NaN();
            return __riscv_vfmv_f_s_f64m1_f64(__riscv_vfredmax_vs_f64m1_f64m1(a, __riscv_vfmv_v_f_f64m1(qnan, vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int32_t reduce_max(vint32m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_i32m1_i32(__riscv_vredmax_vs_i32m1_i32m1(a, __riscv_vmv_v_x_i32m1(std::numeric_limits<std::int32_t>::min(), vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint32_t reduce_max(vuint32m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_u32m1_u32(__riscv_vredmaxu_vs_u32m1_u32m1(a, __riscv_vmv_v_x_u32m1(0U, vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::int64_t reduce_max(vint64m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_i64m1_i64(__riscv_vredmax_vs_i64m1_i64m1(a, __riscv_vmv_v_x_i64m1(std::numeric_limits<std::int64_t>::min(), vl), vl));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::uint64_t reduce_max(vuint64m1_t a, std::size_t vl) noexcept {
            return __riscv_vmv_x_s_u64m1_u64(__riscv_vredmaxu_vs_u64m1_u64m1(a, __riscv_vmv_v_x_u64m1(0ULL, vl), vl));
        }

        // Mask queries
        [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(vbool32_t m, std::size_t vl) noexcept {
            return __riscv_vcpop_m_b32(m, vl) != 0U;
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(vbool64_t m, std::size_t vl) noexcept {
            return __riscv_vcpop_m_b64(m, vl) != 0U;
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(vbool32_t m, std::size_t vl, std::size_t not_found) noexcept {
            const long idx = __riscv_vfirst_m_b32(m, vl);
            return (idx >= 0) ? static_cast<std::size_t>(idx) : not_found;
        }
        [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(vbool64_t m, std::size_t vl, std::size_t not_found) noexcept {
            const long idx = __riscv_vfirst_m_b64(m, vl);
            return (idx >= 0) ? static_cast<std::size_t>(idx) : not_found;
        }

        // Tail-safe VLA array kernels (zero OOB for any runtime VLEN and odd tail count)
        template<typename T>
        inline void array_add(const T* a, const T* b, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, add(load(a + i, vl), load(b + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
        inline void array_sub(const T* a, const T* b, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, sub(load(a + i, vl), load(b + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
        inline void array_mul(const T* a, const T* b, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, mul(load(a + i, vl), load(b + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
            requires std::is_floating_point_v<T>
        inline void array_div(const T* a, const T* b, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, div(load(a + i, vl), load(b + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
        inline void array_fma(const T* a, const T* b, const T* c, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, fma(load(a + i, vl), load(b + i, vl), load(c + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
        inline void array_abs(const T* a, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, abs(load(a + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
            requires std::is_floating_point_v<T>
        inline void array_sqrt(const T* a, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, sqrt(load(a + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
        inline void array_min(const T* a, const T* b, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, min(load(a + i, vl), load(b + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
        inline void array_max(const T* a, const T* b, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                store(out + i, max(load(a + i, vl), load(b + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
        inline void array_select_lt(const T* a, const T* b, const T* when_true, const T* when_false, T* out, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                const auto m = cmplt(load(a + i, vl), load(b + i, vl), vl);
                store(out + i, select(m, load(when_true + i, vl), load(when_false + i, vl), vl), vl);
                i += vl;
            }
        }

        template<typename T>
        [[nodiscard]] inline T array_reduce_add(const T* src, std::size_t n) noexcept {
            if (n == 0) {
                return T{0};
            }
            const std::size_t vlmax = runtime_width<T>();
            auto v_acc = splat(T{0}, vlmax);
            std::size_t i = 0;
            for (; n - i >= vlmax; i += vlmax) {
                v_acc = add(v_acc, load(src + i, vlmax), vlmax);
            }
            T total = reduce_add(v_acc, vlmax);
            if (i < n) {
                const std::size_t vl = setvl<T>(n - i);
                const T tail = reduce_add(load(src + i, vl), vl);
                if constexpr (std::is_integral_v<T>) {
                    using U = std::make_unsigned_t<T>;
                    total = static_cast<T>(static_cast<U>(total) + static_cast<U>(tail));
                } else {
                    total += tail;
                }
            }
            return total;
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
            const std::size_t vlmax = runtime_width<T>();
            if (n < vlmax) {
                const std::size_t vl = setvl<T>(n);
                return reduce_min(load(src, vl), vl);
            }
            auto v_acc = load(src, vlmax);
            std::size_t i = vlmax;
            for (; n - i >= vlmax; i += vlmax) {
                v_acc = min_num(v_acc, load(src + i, vlmax), vlmax);
            }
            T res = reduce_min(v_acc, vlmax);
            if (i < n) {
                const std::size_t vl = setvl<T>(n - i);
                const T tail = reduce_min(load(src + i, vl), vl);
                if constexpr (std::is_floating_point_v<T>) {
                    if (std::isnan(res) || tail < res) {
                        res = tail;
                    }
                } else {
                    if (tail < res) {
                        res = tail;
                    }
                }
            }
            return res;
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
            const std::size_t vlmax = runtime_width<T>();
            if (n < vlmax) {
                const std::size_t vl = setvl<T>(n);
                return reduce_max(load(src, vl), vl);
            }
            auto v_acc = load(src, vlmax);
            std::size_t i = vlmax;
            for (; n - i >= vlmax; i += vlmax) {
                v_acc = max_num(v_acc, load(src + i, vlmax), vlmax);
            }
            T res = reduce_max(v_acc, vlmax);
            if (i < n) {
                const std::size_t vl = setvl<T>(n - i);
                const T tail = reduce_max(load(src + i, vl), vl);
                if constexpr (std::is_floating_point_v<T>) {
                    if (std::isnan(res) || tail > res) {
                        res = tail;
                    }
                } else {
                    if (tail > res) {
                        res = tail;
                    }
                }
            }
            return res;
        }

        template<typename T>
        [[nodiscard]] inline std::size_t array_find_first_gt(const T* src, T threshold, std::size_t n) noexcept {
            for (std::size_t i = 0; i < n;) {
                const std::size_t vl = setvl<T>(n - i);
                const auto m = cmpgt(load(src + i, vl), splat(threshold, vl), vl);
                const std::size_t hit = first_true_lane(m, vl, vl);
                if (hit < vl) {
                    return i + hit;
                }
                i += vl;
            }
            return n;
        }

    } // namespace rvv_vla

#endif // KEISAN_HAS_RVV_VLA

// ============================================================================
// Fixed-width RVV SimdTraits / SimdMask / SimdVec (requires -mrvv-vector-bits=zvl)
// ============================================================================
#if !defined(KEISAN_HAS_STD_SIMD) && !defined(KEISAN_HAS_X86_INTRIN) && defined(KEISAN_HAS_RVV)

    namespace detail_rvv {
        using fixed_f64_t = vfloat64m1_t __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
        using fixed_f32_t = vfloat32m1_t __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
        using fixed_s32_t = vint32m1_t __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
        using fixed_u32_t = vuint32m1_t __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
        using fixed_s64_t = vint64m1_t __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));
        using fixed_u64_t = vuint64m1_t __attribute__((riscv_rvv_vector_bits(__riscv_v_fixed_vlen)));

        [[nodiscard]] KEISAN_FORCE_INLINE vuint64m1_t from_vbool64(vbool64_t m, std::size_t vl) noexcept {
            return __riscv_vmerge_vxm_u64m1(__riscv_vmv_v_x_u64m1(0ULL, vl), ~0ULL, m, vl);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE vuint32m1_t from_vbool32(vbool32_t m, std::size_t vl) noexcept {
            return __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0U, vl), ~0U, m, vl);
        }
    } // namespace detail_rvv

    template<>
    struct SimdTraits<double> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = static_cast<std::size_t>(__riscv_v_fixed_vlen) / 64U;
    };

    template<>
    struct SimdTraits<float> {
        static constexpr bool is_supported = true;
        static constexpr std::size_t width = static_cast<std::size_t>(__riscv_v_fixed_vlen) / 32U;
    };

    template<>
    struct SimdMask<double> {
        static constexpr std::size_t width = SimdTraits<double>::width;
        detail_rvv::fixed_u64_t m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(__riscv_vmv_v_x_u64m1(b ? ~0ULL : 0ULL, width)) {}
        KEISAN_FORCE_INLINE explicit SimdMask(vbool64_t m) noexcept
            : m_(detail_rvv::from_vbool64(m, width)) {}
        KEISAN_FORCE_INLINE explicit SimdMask(vuint64m1_t m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE vbool64_t to_vbool() const noexcept {
            return __riscv_vmsne_vx_u64m1_b64(m_, 0ULL, width);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(__riscv_vnot_v_u64m1(m_, width));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(__riscv_vand_vv_u64m1(m_, o.m_, width));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(__riscv_vor_vv_u64m1(m_, o.m_, width));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return __riscv_vmv_x_s_u64m1_u64(__riscv_vslidedown_vx_u64m1(m_, lane, width)) != 0ULL;
        }
    };

    template<>
    struct SimdMask<float> {
        static constexpr std::size_t width = SimdTraits<float>::width;
        detail_rvv::fixed_u32_t m_{};

        SimdMask() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdMask(bool b) noexcept
            : m_(__riscv_vmv_v_x_u32m1(b ? ~0U : 0U, width)) {}
        KEISAN_FORCE_INLINE explicit SimdMask(vbool32_t m) noexcept
            : m_(detail_rvv::from_vbool32(m, width)) {}
        KEISAN_FORCE_INLINE explicit SimdMask(vuint32m1_t m) noexcept : m_(m) {}

        [[nodiscard]] KEISAN_FORCE_INLINE vbool32_t to_vbool() const noexcept {
            return __riscv_vmsne_vx_u32m1_b32(m_, 0U, width);
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator!() const noexcept {
            return SimdMask(__riscv_vnot_v_u32m1(m_, width));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator&&(const SimdMask& o) const noexcept {
            return SimdMask(__riscv_vand_vv_u32m1(m_, o.m_, width));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdMask operator||(const SimdMask& o) const noexcept {
            return SimdMask(__riscv_vor_vv_u32m1(m_, o.m_, width));
        }
        [[nodiscard]] KEISAN_FORCE_INLINE bool operator[](std::size_t lane) const noexcept {
            return __riscv_vmv_x_s_u32m1_u32(__riscv_vslidedown_vx_u32m1(m_, lane, width)) != 0U;
        }
    };

    template<>
    struct SimdVec<double> {
        using value_type = double;
        using mask_type = SimdMask<double>;
        static constexpr std::size_t width = SimdTraits<double>::width;
        detail_rvv::fixed_f64_t v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(double s) noexcept : v_(__riscv_vfmv_v_f_f64m1(s, width)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(vfloat64m1_t v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t runtime_width() noexcept { return __riscv_vsetvlmax_e64m1(); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const double* p) noexcept {
            return SimdVec(__riscv_vle64_v_f64m1(p, width));
        }
        KEISAN_FORCE_INLINE void storeu(double* p) const noexcept { __riscv_vse64_v_f64m1(p, v_, width); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const double* p) noexcept { return loadu(p); }
        KEISAN_FORCE_INLINE void storea(double* p) const noexcept { storeu(p); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec load_masked(const double* p, std::size_t count) noexcept {
            return SimdVec(__riscv_vle64_v_f64m1(p, __riscv_vsetvl_e64m1(count)));
        }
        KEISAN_FORCE_INLINE void store_masked(double* p, std::size_t count) const noexcept {
            __riscv_vse64_v_f64m1(p, v_, __riscv_vsetvl_e64m1(count));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE double operator[](std::size_t lane) const noexcept {
            return __riscv_vfmv_f_s_f64m1_f64(__riscv_vslidedown_vx_f64m1(v_, lane, width));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(__riscv_vfneg_v_f64m1(v_, width)); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(__riscv_vfadd_vv_f64m1(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(__riscv_vfsub_vv_f64m1(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(__riscv_vfmul_vv_f64m1(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(__riscv_vfdiv_vv_f64m1(v_, o.v_, width)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = __riscv_vfadd_vv_f64m1(v_, o.v_, width); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = __riscv_vfsub_vv_f64m1(v_, o.v_, width); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = __riscv_vfmul_vv_f64m1(v_, o.v_, width); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = __riscv_vfdiv_vv_f64m1(v_, o.v_, width); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfeq_vv_f64m1_b64(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfne_vv_f64m1_b64(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(__riscv_vmflt_vv_f64m1_b64(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfle_vv_f64m1_b64(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfgt_vv_f64m1_b64(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfge_vv_f64m1_b64(v_, o.v_, width)); }
    };

    template<>
    struct SimdVec<float> {
        using value_type = float;
        using mask_type = SimdMask<float>;
        static constexpr std::size_t width = SimdTraits<float>::width;
        detail_rvv::fixed_f32_t v_{};

        SimdVec() noexcept = default;
        KEISAN_FORCE_INLINE explicit SimdVec(float s) noexcept : v_(__riscv_vfmv_v_f_f32m1(s, width)) {}
        KEISAN_FORCE_INLINE explicit SimdVec(vfloat32m1_t v) noexcept : v_(v) {}

        [[nodiscard]] static KEISAN_FORCE_INLINE constexpr std::size_t size() noexcept { return width; }
        [[nodiscard]] static KEISAN_FORCE_INLINE std::size_t runtime_width() noexcept { return __riscv_vsetvlmax_e32m1(); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loadu(const float* p) noexcept {
            return SimdVec(__riscv_vle32_v_f32m1(p, width));
        }
        KEISAN_FORCE_INLINE void storeu(float* p) const noexcept { __riscv_vse32_v_f32m1(p, v_, width); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec loada(const float* p) noexcept { return loadu(p); }
        KEISAN_FORCE_INLINE void storea(float* p) const noexcept { storeu(p); }
        [[nodiscard]] static KEISAN_FORCE_INLINE SimdVec load_masked(const float* p, std::size_t count) noexcept {
            return SimdVec(__riscv_vle32_v_f32m1(p, __riscv_vsetvl_e32m1(count)));
        }
        KEISAN_FORCE_INLINE void store_masked(float* p, std::size_t count) const noexcept {
            __riscv_vse32_v_f32m1(p, v_, __riscv_vsetvl_e32m1(count));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE float operator[](std::size_t lane) const noexcept {
            return __riscv_vfmv_f_s_f32m1_f32(__riscv_vslidedown_vx_f32m1(v_, lane, width));
        }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+() const noexcept { return *this; }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-() const noexcept { return SimdVec(__riscv_vfneg_v_f32m1(v_, width)); }

        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator+(const SimdVec& o) const noexcept { return SimdVec(__riscv_vfadd_vv_f32m1(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator-(const SimdVec& o) const noexcept { return SimdVec(__riscv_vfsub_vv_f32m1(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator*(const SimdVec& o) const noexcept { return SimdVec(__riscv_vfmul_vv_f32m1(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE SimdVec operator/(const SimdVec& o) const noexcept { return SimdVec(__riscv_vfdiv_vv_f32m1(v_, o.v_, width)); }

        KEISAN_FORCE_INLINE SimdVec& operator+=(const SimdVec& o) noexcept { v_ = __riscv_vfadd_vv_f32m1(v_, o.v_, width); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator-=(const SimdVec& o) noexcept { v_ = __riscv_vfsub_vv_f32m1(v_, o.v_, width); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator*=(const SimdVec& o) noexcept { v_ = __riscv_vfmul_vv_f32m1(v_, o.v_, width); return *this; }
        KEISAN_FORCE_INLINE SimdVec& operator/=(const SimdVec& o) noexcept { v_ = __riscv_vfdiv_vv_f32m1(v_, o.v_, width); return *this; }

        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator==(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfeq_vv_f32m1_b32(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator!=(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfne_vv_f32m1_b32(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<(const SimdVec& o) const noexcept { return mask_type(__riscv_vmflt_vv_f32m1_b32(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator<=(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfle_vv_f32m1_b32(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfgt_vv_f32m1_b32(v_, o.v_, width)); }
        [[nodiscard]] KEISAN_FORCE_INLINE mask_type operator>=(const SimdVec& o) const noexcept { return mask_type(__riscv_vmfge_vv_f32m1_b32(v_, o.v_, width)); }
    };

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> select(const SimdMask<double>& m, const SimdVec<double>& a, const SimdVec<double>& b) noexcept {
        return SimdVec<double>(__riscv_vmerge_vvm_f64m1(b.v_, a.v_, m.to_vbool(), SimdVec<double>::width));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> select(const SimdMask<float>& m, const SimdVec<float>& a, const SimdVec<float>& b) noexcept {
        return SimdVec<float>(__riscv_vmerge_vvm_f32m1(b.v_, a.v_, m.to_vbool(), SimdVec<float>::width));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> abs(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(__riscv_vfabs_v_f64m1(a.v_, SimdVec<double>::width));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> abs(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(__riscv_vfabs_v_f32m1(a.v_, SimdVec<float>::width));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> fma(const SimdVec<double>& a, const SimdVec<double>& b, const SimdVec<double>& c) noexcept {
        return SimdVec<double>(__riscv_vfmacc_vv_f64m1(c.v_, a.v_, b.v_, SimdVec<double>::width));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> fma(const SimdVec<float>& a, const SimdVec<float>& b, const SimdVec<float>& c) noexcept {
        return SimdVec<float>(__riscv_vfmacc_vv_f32m1(c.v_, a.v_, b.v_, SimdVec<float>::width));
    }

    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<double> sqrt(const SimdVec<double>& a) noexcept {
        return SimdVec<double>(__riscv_vfsqrt_v_f64m1(a.v_, SimdVec<double>::width));
    }
    [[nodiscard]] KEISAN_FORCE_INLINE SimdVec<float> sqrt(const SimdVec<float>& a) noexcept {
        return SimdVec<float>(__riscv_vfsqrt_v_f32m1(a.v_, SimdVec<float>::width));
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

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_add(const SimdVec<double>& a) noexcept {
        return rvv_vla::reduce_add(a.v_, SimdVec<double>::width);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_add(const SimdVec<float>& a) noexcept {
        return rvv_vla::reduce_add(a.v_, SimdVec<float>::width);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_min(const SimdVec<double>& a) noexcept {
        return rvv_vla::reduce_min(a.v_, SimdVec<double>::width);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_min(const SimdVec<float>& a) noexcept {
        return rvv_vla::reduce_min(a.v_, SimdVec<float>::width);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE double reduce_max(const SimdVec<double>& a) noexcept {
        return rvv_vla::reduce_max(a.v_, SimdVec<double>::width);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE float reduce_max(const SimdVec<float>& a) noexcept {
        return rvv_vla::reduce_max(a.v_, SimdVec<float>::width);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<double>& m) noexcept {
        return rvv_vla::any_of(m.to_vbool(), SimdMask<double>::width);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE bool any_of(const SimdMask<float>& m) noexcept {
        return rvv_vla::any_of(m.to_vbool(), SimdMask<float>::width);
    }

    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<double>& m) noexcept {
        return rvv_vla::first_true_lane(m.to_vbool(), SimdMask<double>::width, SimdMask<double>::width);
    }
    [[nodiscard]] KEISAN_FORCE_INLINE std::size_t first_true_lane(const SimdMask<float>& m) noexcept {
        return rvv_vla::first_true_lane(m.to_vbool(), SimdMask<float>::width, SimdMask<float>::width);
    }

#endif // fixed-width RVV

} // namespace keisan::simd
