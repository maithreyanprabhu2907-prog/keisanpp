#pragma once

// keisan/matrix_free/dg_sumfact.hpp
// Composable, stateless, zero-allocation, SIMD-across-elements DG
// sum-factorization, even-odd decomposition, and batched face trace
// interpolation/projection helpers over EntityBatchView<T, LaneWidth>.
// Callers own mesh geometry, Jacobians, quadrature weights, and PDE physics
// (deal.II step-67 style; ADR 0004).

#include "dg_sumfact_checks.hpp"
#include "cell_batch.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <type_traits>

namespace keisan::matrix_free {

    using CentrosymmetryMode = detail::CentrosymmetryMode;
    using detail::EvenOddPairLayout;
    using detail::TensorAxisGeometry;

    enum class TensorAxis : std::size_t {
        X = 0,
        Y = 1,
        Z = 2
    };

    // Tensor-product element extents in lexicographic X-fastest layout:
    //   1D: dim=1, (nx)
    //   2D: dim=2, (nx, ny)
    //   3D: dim=3, (nx, ny, nz)
    struct DgTensorExtents {
        std::size_t dim = 3;
        std::size_t nx = 1;
        std::size_t ny = 1;
        std::size_t nz = 1;

        [[nodiscard]] static constexpr DgTensorExtents make_1d(std::size_t n_x) noexcept {
            return DgTensorExtents{1, n_x, 1, 1};
        }

        [[nodiscard]] static constexpr DgTensorExtents make_2d(
            std::size_t n_x,
            std::size_t n_y
        ) noexcept {
            return DgTensorExtents{2, n_x, n_y, 1};
        }

        [[nodiscard]] static constexpr DgTensorExtents make_3d(
            std::size_t n_x,
            std::size_t n_y,
            std::size_t n_z
        ) noexcept {
            return DgTensorExtents{3, n_x, n_y, n_z};
        }
    };

    // Returns exact per-fiber, per-lane multiply count for even-odd contraction
    // of a centrosymmetric (n_out x n_in) 1D operator (0 on overflow).
    [[nodiscard]] constexpr std::size_t even_odd_mul_count(
        std::size_t n_out,
        std::size_t n_in
    ) noexcept {
        EvenOddPairLayout layout{};
        if (detail::compute_even_odd_pair_layout_checked(n_out, n_in, layout) !=
            detail::MatrixFreeCheckStatus::ok) {
            return 0;
        }
        return layout.mul_count_per_fiber;
    }

    namespace detail {

        inline constexpr std::size_t kEvenOddStackChunk = 16;

        [[nodiscard]] inline bool dg_byte_ranges_overlap(
            const void* a,
            std::size_t a_bytes,
            const void* b,
            std::size_t b_bytes
        ) noexcept {
            if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) {
                return false;
            }
            const auto a_beg = reinterpret_cast<std::uintptr_t>(a);
            const auto b_beg = reinterpret_cast<std::uintptr_t>(b);
            constexpr std::uintptr_t kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
            const auto a_len = static_cast<std::uintptr_t>(a_bytes);
            const auto b_len = static_cast<std::uintptr_t>(b_bytes);
            const auto a_end = (a_len > kMaxAddr - a_beg) ? kMaxAddr : (a_beg + a_len);
            const auto b_end = (b_len > kMaxAddr - b_beg) ? kMaxAddr : (b_beg + b_len);
            return a_beg < b_end && b_beg < a_end;
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE T dg_scalar_mul_add(T a, T b, T c) noexcept {
            if constexpr (std::is_floating_point_v<T>) {
                return std::fma(a, b, c);
            } else {
                return a * b + c;
            }
        }

        template<typename T>
        [[nodiscard]] KEISAN_FORCE_INLINE simd::SimdVec<T> dg_vec_mul_add(
            const simd::SimdVec<T>& a,
            const simd::SimdVec<T>& b,
            const simd::SimdVec<T>& c
        ) noexcept {
            if constexpr (std::is_floating_point_v<T>) {
                return simd::fma(a, b, c);
            } else {
                return a * b + c;
            }
        }

        template<typename T, std::size_t LaneWidth>
        inline void dg_zero_output_batch(
            T* out_data,
            std::size_t out_dofs
        ) noexcept {
            for (std::size_t d = 0; d < out_dofs; ++d) {
                T* row = out_data + d * LaneWidth;
                for (std::size_t l = 0; l < LaneWidth; ++l) {
                    row[l] = T{0};
                }
            }
        }

        template<typename T>
        [[nodiscard]] inline MatrixFreeCheckStatus dg_check_contract_buffers(
            const TensorAxisGeometry& geom,
            std::size_t lane_width,
            std::size_t active_lanes,
            const T* in_data,
            const T* out_data,
            const T* op,
            std::size_t ld
        ) noexcept {
            if (geom.out_dofs == 0 || active_lanes == 0) {
                if (geom.out_dofs > 0 && out_data == nullptr) {
                    return MatrixFreeCheckStatus::null_pointer;
                }
                return MatrixFreeCheckStatus::ok;
            }
            if (out_data == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }
            if (geom.n_in == 0) {
                return MatrixFreeCheckStatus::ok;
            }
            if (in_data == nullptr || op == nullptr) {
                return MatrixFreeCheckStatus::null_pointer;
            }

            std::size_t in_bytes = 0;
            std::size_t out_bytes = 0;
            std::size_t op_elems = 0;
            std::size_t last_row = 0;
            std::size_t op_bytes = 0;
            if (!mf_checked_mul(geom.in_dofs, lane_width, in_bytes) ||
                !mf_checked_mul(in_bytes, sizeof(T), in_bytes) ||
                !mf_checked_mul(geom.out_dofs, lane_width, out_bytes) ||
                !mf_checked_mul(out_bytes, sizeof(T), out_bytes) ||
                !mf_checked_mul(geom.n_out - 1, ld, last_row) ||
                !mf_checked_add(last_row, geom.n_in, op_elems) ||
                !mf_checked_mul(op_elems, sizeof(T), op_bytes)) {
                return MatrixFreeCheckStatus::overflow;
            }

            if (dg_byte_ranges_overlap(in_data, in_bytes, out_data, out_bytes) ||
                dg_byte_ranges_overlap(op, op_bytes, out_data, out_bytes)) {
                return MatrixFreeCheckStatus::invalid_dimension;
            }
            return MatrixFreeCheckStatus::ok;
        }

        // Unchecked full-width SIMD-across-elements batched tensor-product contraction.
        // Executes zero cross-lane reductions inside the element.
        // When active_lanes < LaneWidth, inactive tail lanes [active_lanes, LaneWidth)
        // are never read from in_data; on overwrite they are zero-filled in out_data,
        // and on accumulate they are left untouched.
        template<typename T, std::size_t LaneWidth, bool Accumulate>
        inline void contract_axis_unchecked(
            const T* KEISAN_RESTRICT in_data,
            T* KEISAN_RESTRICT out_data,
            std::size_t active_lanes,
            const TensorAxisGeometry& geom,
            const T* KEISAN_RESTRICT op,
            std::size_t ld
        ) noexcept {
            const std::size_t out_dofs = geom.out_dofs;
            if (out_dofs == 0) {
                return;
            }
            if (active_lanes == 0 || geom.n_in == 0) {
                if constexpr (!Accumulate) {
                    dg_zero_output_batch<T, LaneWidth>(out_data, out_dofs);
                }
                return;
            }

            const std::size_t inner = geom.inner;
            const std::size_t outer = geom.outer;
            const std::size_t n_in = geom.n_in;
            const std::size_t n_out = geom.n_out;
            const std::size_t in_fiber_stride = n_in * inner;
            const std::size_t out_fiber_stride = n_out * inner;

            constexpr bool kUseSimd = simd::is_supported_v<T>;
            if constexpr (kUseSimd) {
                using V = simd::SimdVec<T>;
                constexpr std::size_t W = V::width;
                if constexpr (LaneWidth >= W && (LaneWidth % W == 0)) {
                    if (active_lanes == LaneWidth) {
                        // Branch-free full-width SIMD hot path across all LaneWidth elements.
                        for (std::size_t o = 0; o < outer; ++o) {
                            const std::size_t in_base_o = o * in_fiber_stride;
                            const std::size_t out_base_o = o * out_fiber_stride;
                            for (std::size_t ii = 0; ii < inner; ++ii) {
                                const std::size_t in_base = in_base_o + ii;
                                const std::size_t out_base = out_base_o + ii;
                                for (std::size_t r = 0; r < n_out; ++r) {
                                    const T* op_row = op + r * ld;
                                    T* out_row = out_data + (out_base + r * inner) * LaneWidth;
                                    for (std::size_t l = 0; l < LaneWidth; l += W) {
                                        V acc = Accumulate
                                            ? dg_vec_mul_add(
                                                  V(op_row[0]),
                                                  V::loadu(in_data + in_base * LaneWidth + l),
                                                  V::loadu(out_row + l)
                                              )
                                            : (V(op_row[0]) *
                                               V::loadu(in_data + in_base * LaneWidth + l));
                                        for (std::size_t q = 1; q < n_in; ++q) {
                                            const T* in_row =
                                                in_data + (in_base + q * inner) * LaneWidth;
                                            acc = dg_vec_mul_add(
                                                V(op_row[q]), V::loadu(in_row + l), acc
                                            );
                                        }
                                        acc.storeu(out_row + l);
                                    }
                                }
                            }
                        }
                        return;
                    }
                }
            }

            // General active_lanes <= LaneWidth path (SIMD on complete vector chunks,
            // scalar only on active tail lanes; inactive tail lanes are never read).
            for (std::size_t o = 0; o < outer; ++o) {
                const std::size_t in_base_o = o * in_fiber_stride;
                const std::size_t out_base_o = o * out_fiber_stride;
                for (std::size_t ii = 0; ii < inner; ++ii) {
                    const std::size_t in_base = in_base_o + ii;
                    const std::size_t out_base = out_base_o + ii;
                    for (std::size_t r = 0; r < n_out; ++r) {
                        const T* op_row = op + r * ld;
                        T* out_row = out_data + (out_base + r * inner) * LaneWidth;

                        std::size_t l = 0;
                        if constexpr (kUseSimd) {
                            using V = simd::SimdVec<T>;
                            constexpr std::size_t W = V::width;
                            if constexpr (LaneWidth >= W) {
                                const std::size_t full_end = (active_lanes / W) * W;
                                for (; l < full_end; l += W) {
                                    V acc = Accumulate
                                        ? dg_vec_mul_add(
                                              V(op_row[0]),
                                              V::loadu(in_data + in_base * LaneWidth + l),
                                              V::loadu(out_row + l)
                                          )
                                        : (V(op_row[0]) *
                                           V::loadu(in_data + in_base * LaneWidth + l));
                                    for (std::size_t q = 1; q < n_in; ++q) {
                                        const T* in_row =
                                            in_data + (in_base + q * inner) * LaneWidth;
                                        acc = dg_vec_mul_add(
                                            V(op_row[q]), V::loadu(in_row + l), acc
                                        );
                                    }
                                    acc.storeu(out_row + l);
                                }
                            }
                        }

                        for (; l < active_lanes; ++l) {
                            T acc = Accumulate
                                ? dg_scalar_mul_add(
                                      op_row[0], in_data[in_base * LaneWidth + l], out_row[l]
                                  )
                                : (op_row[0] * in_data[in_base * LaneWidth + l]);
                            for (std::size_t q = 1; q < n_in; ++q) {
                                acc = dg_scalar_mul_add(
                                    op_row[q],
                                    in_data[(in_base + q * inner) * LaneWidth + l],
                                    acc
                                );
                            }
                            out_row[l] = acc;
                        }

                        if constexpr (!Accumulate) {
                            for (; l < LaneWidth; ++l) {
                                out_row[l] = T{0};
                            }
                        }
                    }
                }
            }
        }

        // Core scalar-lane or SIMD-vector-lane helper for one fiber in even-odd
        // centrosymmetric contraction. Processes a single chunk of LaneT values
        // (either simd::SimdVec<T> or scalar T) with zero heap allocation and
        // strictly half the per-lane multiplies:
        //   symmetric:      y[i] = y_e + y_o,   y[ri] = y_e - y_o,   mid_out uses x_e
        //   skew_symmetric: y[i] = y_e + y_o,   y[ri] = y_o - y_e,   mid_out uses x_o
        template<typename T, std::size_t LaneWidth, bool Accumulate, bool IsSkew, typename VecOps>
        KEISAN_FORCE_INLINE void even_odd_fiber_chunk_impl(
            const T* KEISAN_RESTRICT in_data,
            T* KEISAN_RESTRICT out_data,
            std::size_t in_base,
            std::size_t out_base,
            std::size_t inner,
            std::size_t n_in,
            std::size_t n_out,
            const EvenOddPairLayout& layout,
            const T* KEISAN_RESTRICT op,
            std::size_t ld,
            std::size_t lane_offset,
            VecOps&& ops
        ) noexcept {
            using Reg = typename std::remove_cvref_t<VecOps>::reg_type;
            const std::size_t half_in = layout.half_in;
            const std::size_t half_out = layout.half_out;
            const bool has_mid_in = layout.has_mid_in;
            const bool has_mid_out = layout.has_mid_out;
            const std::size_t mid_in = layout.mid_in;
            const std::size_t mid_out = layout.mid_out;

            const T* mid_in_ptr = has_mid_in
                ? (in_data + (in_base + mid_in * inner) * LaneWidth + lane_offset)
                : nullptr;
            const Reg x_mid = has_mid_in ? ops.load(mid_in_ptr) : ops.zero();

            // Cache x_even / x_odd in a tiny fixed stack buffer when half_in fits
            // (covers polynomial orders up to p = 31); for larger orders, stream
            // in kEvenOddStackChunk-sized blocks with zero heap allocation.
            const std::size_t j_step = (half_in <= kEvenOddStackChunk)
                ? (half_in > 0 ? half_in : std::size_t{1})
                : kEvenOddStackChunk;

            for (std::size_t i = 0; i < half_out; ++i) {
                const std::size_t ri = (n_out - 1) - i;
                const T* op_row = op + i * ld;
                Reg y_e = ops.zero();
                Reg y_o = ops.zero();

                for (std::size_t j0 = 0; j0 < half_in; j0 += j_step) {
                    const std::size_t j_end = (j0 + j_step < half_in) ? (j0 + j_step) : half_in;
                    Reg x_e[kEvenOddStackChunk]{};
                    Reg x_o[kEvenOddStackChunk]{};
                    for (std::size_t k = 0; k < (j_end - j0); ++k) {
                        const std::size_t j = j0 + k;
                        const std::size_t rj = (n_in - 1) - j;
                        const Reg xj = ops.load(in_data + (in_base + j * inner) * LaneWidth + lane_offset);
                        const Reg xrj = ops.load(in_data + (in_base + rj * inner) * LaneWidth + lane_offset);
                        x_e[k] = ops.add(xj, xrj);
                        x_o[k] = ops.sub(xj, xrj);
                    }
                    for (std::size_t k = 0; k < (j_end - j0); ++k) {
                        const std::size_t j = j0 + k;
                        const std::size_t rj = (n_in - 1) - j;
                        const T a = op_row[j];
                        const T b = op_row[rj];
                        const T sp = static_cast<T>(0.5) * (a + b);
                        const T sm = static_cast<T>(0.5) * (a - b);
                        y_e = ops.fmadd(ops.splat(sp), x_e[k], y_e);
                        y_o = ops.fmadd(ops.splat(sm), x_o[k], y_o);
                    }
                }

                if (has_mid_in) {
                    y_e = ops.fmadd(ops.splat(op_row[mid_in]), x_mid, y_e);
                }

                const Reg y_i = ops.add(y_e, y_o);
                const Reg y_ri = IsSkew ? ops.sub(y_o, y_e) : ops.sub(y_e, y_o);

                T* out_i = out_data + (out_base + i * inner) * LaneWidth + lane_offset;
                T* out_ri = out_data + (out_base + ri * inner) * LaneWidth + lane_offset;
                if constexpr (Accumulate) {
                    ops.store(out_i, ops.add(ops.load(out_i), y_i));
                    ops.store(out_ri, ops.add(ops.load(out_ri), y_ri));
                } else {
                    ops.store(out_i, y_i);
                    ops.store(out_ri, y_ri);
                }
            }

            if (has_mid_out) {
                const T* op_mid = op + mid_out * ld;
                Reg y_mid = ops.zero();
                if (half_in == 0) {
                    if (has_mid_in) {
                        y_mid = ops.mul(ops.splat(op_mid[mid_in]), x_mid);
                    }
                } else {
                    for (std::size_t j = 0; j < half_in; ++j) {
                        const std::size_t rj = (n_in - 1) - j;
                        const Reg xj = ops.load(in_data + (in_base + j * inner) * LaneWidth + lane_offset);
                        const Reg xrj = ops.load(in_data + (in_base + rj * inner) * LaneWidth + lane_offset);
                        const Reg x_comb = IsSkew ? ops.sub(xj, xrj) : ops.add(xj, xrj);
                        y_mid = ops.fmadd(ops.splat(op_mid[j]), x_comb, y_mid);
                    }
                    if (has_mid_in) {
                        y_mid = ops.fmadd(ops.splat(op_mid[mid_in]), x_mid, y_mid);
                    }
                }
                T* out_mid = out_data + (out_base + mid_out * inner) * LaneWidth + lane_offset;
                if constexpr (Accumulate) {
                    ops.store(out_mid, ops.add(ops.load(out_mid), y_mid));
                } else {
                    ops.store(out_mid, y_mid);
                }
            }
        }

        template<typename T>
        struct DgScalarVecOps {
            using reg_type = T;
            [[nodiscard]] KEISAN_FORCE_INLINE T zero() const noexcept { return T{0}; }
            [[nodiscard]] KEISAN_FORCE_INLINE T splat(T s) const noexcept { return s; }
            [[nodiscard]] KEISAN_FORCE_INLINE T load(const T* p) const noexcept { return *p; }
            KEISAN_FORCE_INLINE void store(T* p, T v) const noexcept { *p = v; }
            [[nodiscard]] KEISAN_FORCE_INLINE T add(T a, T b) const noexcept { return a + b; }
            [[nodiscard]] KEISAN_FORCE_INLINE T sub(T a, T b) const noexcept { return a - b; }
            [[nodiscard]] KEISAN_FORCE_INLINE T mul(T a, T b) const noexcept { return a * b; }
            [[nodiscard]] KEISAN_FORCE_INLINE T fmadd(T a, T b, T c) const noexcept {
                return dg_scalar_mul_add(a, b, c);
            }
        };

        template<typename T>
        struct DgSimdVecOps {
            using reg_type = simd::SimdVec<T>;
            [[nodiscard]] KEISAN_FORCE_INLINE reg_type zero() const noexcept { return reg_type(T{0}); }
            [[nodiscard]] KEISAN_FORCE_INLINE reg_type splat(T s) const noexcept { return reg_type(s); }
            [[nodiscard]] KEISAN_FORCE_INLINE reg_type load(const T* p) const noexcept { return reg_type::loadu(p); }
            KEISAN_FORCE_INLINE void store(T* p, const reg_type& v) const noexcept { v.storeu(p); }
            [[nodiscard]] KEISAN_FORCE_INLINE reg_type add(const reg_type& a, const reg_type& b) const noexcept { return a + b; }
            [[nodiscard]] KEISAN_FORCE_INLINE reg_type sub(const reg_type& a, const reg_type& b) const noexcept { return a - b; }
            [[nodiscard]] KEISAN_FORCE_INLINE reg_type mul(const reg_type& a, const reg_type& b) const noexcept { return a * b; }
            [[nodiscard]] KEISAN_FORCE_INLINE reg_type fmadd(
                const reg_type& a, const reg_type& b, const reg_type& c
            ) const noexcept {
                return dg_vec_mul_add(a, b, c);
            }
        };

        template<typename T, std::size_t LaneWidth, bool Accumulate, bool IsSkew>
        inline void even_odd_contract_axis_mode_unchecked(
            const T* KEISAN_RESTRICT in_data,
            T* KEISAN_RESTRICT out_data,
            std::size_t active_lanes,
            const TensorAxisGeometry& geom,
            const EvenOddPairLayout& layout,
            const T* KEISAN_RESTRICT op,
            std::size_t ld
        ) noexcept {
            const std::size_t out_dofs = geom.out_dofs;
            if (out_dofs == 0) {
                return;
            }
            if (active_lanes == 0 || geom.n_in == 0) {
                if constexpr (!Accumulate) {
                    dg_zero_output_batch<T, LaneWidth>(out_data, out_dofs);
                }
                return;
            }

            const std::size_t inner = geom.inner;
            const std::size_t outer = geom.outer;
            const std::size_t n_in = geom.n_in;
            const std::size_t n_out = geom.n_out;
            const std::size_t in_fiber_stride = n_in * inner;
            const std::size_t out_fiber_stride = n_out * inner;

            constexpr bool kUseSimd = simd::is_supported_v<T>;
            const DgScalarVecOps<T> scalar_ops{};

            for (std::size_t o = 0; o < outer; ++o) {
                const std::size_t in_base_o = o * in_fiber_stride;
                const std::size_t out_base_o = o * out_fiber_stride;
                for (std::size_t ii = 0; ii < inner; ++ii) {
                    const std::size_t in_base = in_base_o + ii;
                    const std::size_t out_base = out_base_o + ii;

                    std::size_t l = 0;
                    if constexpr (kUseSimd) {
                        using V = simd::SimdVec<T>;
                        constexpr std::size_t W = V::width;
                        if constexpr (LaneWidth >= W) {
                            const DgSimdVecOps<T> simd_ops{};
                            const std::size_t full_end = (active_lanes / W) * W;
                            for (; l < full_end; l += W) {
                                even_odd_fiber_chunk_impl<T, LaneWidth, Accumulate, IsSkew>(
                                    in_data, out_data, in_base, out_base, inner, n_in, n_out,
                                    layout, op, ld, l, simd_ops
                                );
                            }
                        }
                    }

                    for (; l < active_lanes; ++l) {
                        even_odd_fiber_chunk_impl<T, LaneWidth, Accumulate, IsSkew>(
                            in_data, out_data, in_base, out_base, inner, n_in, n_out,
                            layout, op, ld, l, scalar_ops
                        );
                    }

                    if constexpr (!Accumulate) {
                        if (active_lanes < LaneWidth) {
                            for (std::size_t r = 0; r < n_out; ++r) {
                                T* out_row = out_data + (out_base + r * inner) * LaneWidth;
                                for (std::size_t tl = active_lanes; tl < LaneWidth; ++tl) {
                                    out_row[tl] = T{0};
                                }
                            }
                        }
                    }
                }
            }
        }

        template<typename T, std::size_t LaneWidth, bool Accumulate>
        inline void even_odd_contract_axis_unchecked(
            const T* KEISAN_RESTRICT in_data,
            T* KEISAN_RESTRICT out_data,
            std::size_t active_lanes,
            const TensorAxisGeometry& geom,
            const EvenOddPairLayout& layout,
            const T* KEISAN_RESTRICT op,
            std::size_t ld,
            CentrosymmetryMode mode
        ) noexcept {
            if (mode == CentrosymmetryMode::skew_symmetric) {
                even_odd_contract_axis_mode_unchecked<T, LaneWidth, Accumulate, true>(
                    in_data, out_data, active_lanes, geom, layout, op, ld
                );
            } else {
                even_odd_contract_axis_mode_unchecked<T, LaneWidth, Accumulate, false>(
                    in_data, out_data, active_lanes, geom, layout, op, ld
                );
            }
        }

        template<typename T, std::size_t LaneWidth>
        [[nodiscard]] inline MatrixFreeCheckStatus validate_contract_axis(
            EntityBatchView<const T, LaneWidth> in_view,
            EntityBatchView<T, LaneWidth> out_view,
            const DgTensorExtents& extents,
            TensorAxis axis,
            const T* op,
            std::size_t n_out,
            std::size_t ld,
            TensorAxisGeometry& out_geom
        ) noexcept {
            auto st = compute_tensor_axis_geometry_checked(
                extents.dim, static_cast<std::size_t>(axis),
                extents.nx, extents.ny, extents.nz, n_out, out_geom
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            if (in_view.active_lanes != out_view.active_lanes) {
                return MatrixFreeCheckStatus::invalid_dimension;
            }
            st = check_dg_batch_contract_args(
                out_geom, in_view.dofs_per_entity, out_view.dofs_per_entity,
                LaneWidth, in_view.active_lanes, ld
            );
            if (st != MatrixFreeCheckStatus::ok) {
                return st;
            }
            return dg_check_contract_buffers(
                out_geom, LaneWidth, in_view.active_lanes, in_view.data, out_view.data, op, ld
            );
        }

    } // namespace detail

    // ------------------------------------------------------------------------
    // Batched 1D/2D/3D tensor-product contract_axis (non-throwing + throwing)
    // ------------------------------------------------------------------------

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_contract_axis(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        const DgTensorExtents& extents,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        bool accumulate = false
    ) noexcept {
        TensorAxisGeometry geom{};
        const auto st = detail::validate_contract_axis<T, LaneWidth>(
            in_view, out_view, extents, axis, op, n_out, ld, geom
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (accumulate) {
            detail::contract_axis_unchecked<T, LaneWidth, true>(
                in_view.data, out_view.data, in_view.active_lanes, geom, op, ld
            );
        } else {
            detail::contract_axis_unchecked<T, LaneWidth, false>(
                in_view.data, out_view.data, in_view.active_lanes, geom, op, ld
            );
        }
        return MatrixFreeStatus::ok;
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void contract_axis(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        const DgTensorExtents& extents,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        bool accumulate = false
    ) {
        TensorAxisGeometry geom{};
#if !defined(KEISAN_NO_CHECKS)
        const auto st = detail::validate_contract_axis<T, LaneWidth>(
            in_view, out_view, extents, axis, op, n_out, ld, geom
        );
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(st, "keisan: contract_axis invalid dimensions, overlap, or capacity");
            return;
        }
#else
        const auto st = detail::compute_tensor_axis_geometry_checked(
            extents.dim, static_cast<std::size_t>(axis),
            extents.nx, extents.ny, extents.nz, n_out, geom
        );
        if (st != MatrixFreeStatus::ok) {
            return;
        }
#endif
        if (accumulate) {
            detail::contract_axis_unchecked<T, LaneWidth, true>(
                in_view.data, out_view.data, in_view.active_lanes, geom, op, ld
            );
        } else {
            detail::contract_axis_unchecked<T, LaneWidth, false>(
                in_view.data, out_view.data, in_view.active_lanes, geom, op, ld
            );
        }
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_contract_axis_1d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        bool accumulate = false
    ) noexcept {
        return try_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_1d(nx), TensorAxis::X, op, n_out, ld, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void contract_axis_1d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        bool accumulate = false
    ) {
        contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_1d(nx), TensorAxis::X, op, n_out, ld, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_contract_axis_2d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        std::size_t ny,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        bool accumulate = false
    ) noexcept {
        return try_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_2d(nx, ny), axis, op, n_out, ld, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void contract_axis_2d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        std::size_t ny,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        bool accumulate = false
    ) {
        contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_2d(nx, ny), axis, op, n_out, ld, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_contract_axis_3d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        bool accumulate = false
    ) noexcept {
        return try_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_3d(nx, ny, nz), axis, op, n_out, ld, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void contract_axis_3d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        bool accumulate = false
    ) {
        contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_3d(nx, ny, nz), axis, op, n_out, ld, accumulate
        );
    }

    // ------------------------------------------------------------------------
    // Even-odd centrosymmetric contraction (validated via check_centrosymmetric_1d)
    // ------------------------------------------------------------------------

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires std::is_floating_point_v<T>
    [[nodiscard]] inline MatrixFreeStatus try_even_odd_contract_axis(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        const DgTensorExtents& extents,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100),
        bool accumulate = false
    ) noexcept {
        if (mode != CentrosymmetryMode::symmetric &&
            mode != CentrosymmetryMode::skew_symmetric) {
            return MatrixFreeStatus::invalid_dimension;
        }
        TensorAxisGeometry geom{};
        auto st = detail::validate_contract_axis<T, LaneWidth>(
            in_view, out_view, extents, axis, op, n_out, ld, geom
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        // Always validate centrosymmetry via the pure noexcept leaf check (ADR 0004).
        st = detail::check_even_odd_centrosymmetry<T>(
            op, geom.n_out, geom.n_in, ld, mode, abs_tol
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        EvenOddPairLayout layout{};
        st = detail::compute_even_odd_pair_layout_checked(geom.n_out, geom.n_in, layout);
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (accumulate) {
            detail::even_odd_contract_axis_unchecked<T, LaneWidth, true>(
                in_view.data, out_view.data, in_view.active_lanes, geom, layout, op, ld, mode
            );
        } else {
            detail::even_odd_contract_axis_unchecked<T, LaneWidth, false>(
                in_view.data, out_view.data, in_view.active_lanes, geom, layout, op, ld, mode
            );
        }
        return MatrixFreeStatus::ok;
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires std::is_floating_point_v<T>
    inline void even_odd_contract_axis(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        const DgTensorExtents& extents,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100),
        bool accumulate = false
    ) {
#if !defined(KEISAN_NO_CHECKS)
        const auto st = try_even_odd_contract_axis<T, LaneWidth>(
            in_view, out_view, extents, axis, op, n_out, ld, mode, abs_tol, accumulate
        );
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(
                st, "keisan: even_odd_contract_axis invalid dimensions or non-centrosymmetric operator"
            );
        }
#else
        (void)abs_tol;
        TensorAxisGeometry geom{};
        EvenOddPairLayout layout{};
        if (detail::compute_tensor_axis_geometry_checked(
                extents.dim, static_cast<std::size_t>(axis),
                extents.nx, extents.ny, extents.nz, n_out, geom
            ) != MatrixFreeStatus::ok ||
            detail::compute_even_odd_pair_layout_checked(geom.n_out, geom.n_in, layout) !=
                MatrixFreeStatus::ok) {
            return;
        }
        if (accumulate) {
            detail::even_odd_contract_axis_unchecked<T, LaneWidth, true>(
                in_view.data, out_view.data, in_view.active_lanes, geom, layout, op, ld, mode
            );
        } else {
            detail::even_odd_contract_axis_unchecked<T, LaneWidth, false>(
                in_view.data, out_view.data, in_view.active_lanes, geom, layout, op, ld, mode
            );
        }
#endif
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires std::is_floating_point_v<T>
    [[nodiscard]] inline MatrixFreeStatus try_even_odd_contract_axis_1d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100),
        bool accumulate = false
    ) noexcept {
        return try_even_odd_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_1d(nx), TensorAxis::X,
            op, n_out, ld, mode, abs_tol, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires std::is_floating_point_v<T>
    inline void even_odd_contract_axis_1d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100),
        bool accumulate = false
    ) {
        even_odd_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_1d(nx), TensorAxis::X,
            op, n_out, ld, mode, abs_tol, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires std::is_floating_point_v<T>
    [[nodiscard]] inline MatrixFreeStatus try_even_odd_contract_axis_2d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        std::size_t ny,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100),
        bool accumulate = false
    ) noexcept {
        return try_even_odd_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_2d(nx, ny), axis,
            op, n_out, ld, mode, abs_tol, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires std::is_floating_point_v<T>
    inline void even_odd_contract_axis_2d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        std::size_t ny,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100),
        bool accumulate = false
    ) {
        even_odd_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_2d(nx, ny), axis,
            op, n_out, ld, mode, abs_tol, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires std::is_floating_point_v<T>
    [[nodiscard]] inline MatrixFreeStatus try_even_odd_contract_axis_3d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100),
        bool accumulate = false
    ) noexcept {
        return try_even_odd_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_3d(nx, ny, nz), axis,
            op, n_out, ld, mode, abs_tol, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires std::is_floating_point_v<T>
    inline void even_odd_contract_axis_3d(
        EntityBatchView<const T, LaneWidth> in_view,
        EntityBatchView<T, LaneWidth> out_view,
        std::size_t nx,
        std::size_t ny,
        std::size_t nz,
        TensorAxis axis,
        const T* op,
        std::size_t n_out,
        std::size_t ld,
        CentrosymmetryMode mode,
        T abs_tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100),
        bool accumulate = false
    ) {
        even_odd_contract_axis<T, LaneWidth>(
            in_view, out_view, DgTensorExtents::make_3d(nx, ny, nz), axis,
            op, n_out, ld, mode, abs_tol, accumulate
        );
    }

    // ------------------------------------------------------------------------
    // Batched face trace interpolation & projection helpers
    // ------------------------------------------------------------------------
    //
    // Two composable layers:
    //   1. Volume <-> Face trace (uniform local_face across the batch, arbitrary
    //      1D normal-axis weights face_weights[n_norm]):
    //        - try_interpolate_cell_to_face_trace / interpolate_cell_to_face_trace
    //        - try_project_face_trace_to_cell     / project_face_trace_to_cell
    //   2. Face-buffer interpolation & projection directly composable inside
    //      interior_face_loop / boundary_face_loop kernels (where in_minus,
    //      in_plus, out_minus, out_plus are face-sized EntityBatchView objects):
    //        - try_interpolate_face_trace_1d / interpolate_face_trace_1d
    //        - try_project_face_trace_1d     / project_face_trace_1d
    //        - try_interpolate_face_trace_2d / interpolate_face_trace_2d
    //        - try_project_face_trace_2d     / project_face_trace_2d
    //
    // Projection helpers take the caller's explicit projection/transpose operator
    // (e.g., I_f^T or M_f^T W_f) with zero hidden allocations or transposes.

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_interpolate_cell_to_face_trace(
        EntityBatchView<const T, LaneWidth> cell_in,
        EntityBatchView<T, LaneWidth> face_out,
        const DgTensorExtents& extents,
        std::size_t local_face,
        std::span<const T> face_weights,
        bool accumulate = false
    ) noexcept {
        std::size_t norm_axis = 0;
        std::size_t side = 0;
        TensorAxisGeometry geom{};
        auto st = detail::compute_face_trace_geometry_checked(
            extents.dim, local_face, extents.nx, extents.ny, extents.nz,
            norm_axis, side, geom
        );
        (void)side;
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (face_weights.size() < geom.n_in) {
            return MatrixFreeStatus::size_too_small;
        }
        if (cell_in.active_lanes != face_out.active_lanes) {
            return MatrixFreeStatus::invalid_dimension;
        }
        st = detail::check_dg_batch_contract_args(
            geom, cell_in.dofs_per_entity, face_out.dofs_per_entity,
            LaneWidth, cell_in.active_lanes, geom.n_in
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        st = detail::dg_check_contract_buffers(
            geom, LaneWidth, cell_in.active_lanes, cell_in.data, face_out.data,
            face_weights.data(), geom.n_in
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (accumulate) {
            detail::contract_axis_unchecked<T, LaneWidth, true>(
                cell_in.data, face_out.data, cell_in.active_lanes, geom,
                face_weights.data(), geom.n_in
            );
        } else {
            detail::contract_axis_unchecked<T, LaneWidth, false>(
                cell_in.data, face_out.data, cell_in.active_lanes, geom,
                face_weights.data(), geom.n_in
            );
        }
        return MatrixFreeStatus::ok;
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void interpolate_cell_to_face_trace(
        EntityBatchView<const T, LaneWidth> cell_in,
        EntityBatchView<T, LaneWidth> face_out,
        const DgTensorExtents& extents,
        std::size_t local_face,
        std::span<const T> face_weights,
        bool accumulate = false
    ) {
#if !defined(KEISAN_NO_CHECKS)
        const auto st = try_interpolate_cell_to_face_trace<T, LaneWidth>(
            cell_in, face_out, extents, local_face, face_weights, accumulate
        );
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(
                st, "keisan: interpolate_cell_to_face_trace invalid face, weights, or capacity"
            );
        }
#else
        std::size_t norm_axis = 0;
        std::size_t side = 0;
        TensorAxisGeometry geom{};
        if (detail::compute_face_trace_geometry_checked(
                extents.dim, local_face, extents.nx, extents.ny, extents.nz,
                norm_axis, side, geom
            ) != MatrixFreeStatus::ok) {
            return;
        }
        (void)side;
        if (accumulate) {
            detail::contract_axis_unchecked<T, LaneWidth, true>(
                cell_in.data, face_out.data, cell_in.active_lanes, geom,
                face_weights.data(), geom.n_in
            );
        } else {
            detail::contract_axis_unchecked<T, LaneWidth, false>(
                cell_in.data, face_out.data, cell_in.active_lanes, geom,
                face_weights.data(), geom.n_in
            );
        }
#endif
    }

    // Transpose projection from a uniform face trace (in_dofs = face DoFs) back
    // into a cell volume (out_dofs = cell DoFs) along the face's normal axis:
    //   cell_out(..., q, ...) (+)= face_weights[q] * face_in(..., ...)
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_project_face_trace_to_cell(
        EntityBatchView<const T, LaneWidth> face_in,
        EntityBatchView<T, LaneWidth> cell_out,
        const DgTensorExtents& extents,
        std::size_t local_face,
        std::span<const T> face_weights,
        bool accumulate = false
    ) noexcept {
        std::size_t norm_axis = 0;
        std::size_t side = 0;
        TensorAxisGeometry interp_geom{};
        auto st = detail::compute_face_trace_geometry_checked(
            extents.dim, local_face, extents.nx, extents.ny, extents.nz,
            norm_axis, side, interp_geom
        );
        (void)side;
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        const std::size_t n_norm = interp_geom.n_in;
        if (face_weights.size() < n_norm) {
            return MatrixFreeStatus::size_too_small;
        }
        if (face_in.active_lanes != cell_out.active_lanes) {
            return MatrixFreeStatus::invalid_dimension;
        }
        // Reverse contract_axis geometry: (n_norm x 1) operator with leading dimension 1.
        TensorAxisGeometry proj_geom{};
        proj_geom.inner = interp_geom.inner;
        proj_geom.outer = interp_geom.outer;
        proj_geom.n_in = 1;
        proj_geom.n_out = n_norm;
        proj_geom.in_dofs = interp_geom.out_dofs;
        proj_geom.out_dofs = interp_geom.in_dofs;

        st = detail::check_dg_batch_contract_args(
            proj_geom, face_in.dofs_per_entity, cell_out.dofs_per_entity,
            LaneWidth, face_in.active_lanes, 1
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        st = detail::dg_check_contract_buffers(
            proj_geom, LaneWidth, face_in.active_lanes, face_in.data, cell_out.data,
            face_weights.data(), 1
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        if (accumulate) {
            detail::contract_axis_unchecked<T, LaneWidth, true>(
                face_in.data, cell_out.data, face_in.active_lanes, proj_geom,
                face_weights.data(), 1
            );
        } else {
            detail::contract_axis_unchecked<T, LaneWidth, false>(
                face_in.data, cell_out.data, face_in.active_lanes, proj_geom,
                face_weights.data(), 1
            );
        }
        return MatrixFreeStatus::ok;
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void project_face_trace_to_cell(
        EntityBatchView<const T, LaneWidth> face_in,
        EntityBatchView<T, LaneWidth> cell_out,
        const DgTensorExtents& extents,
        std::size_t local_face,
        std::span<const T> face_weights,
        bool accumulate = false
    ) {
#if !defined(KEISAN_NO_CHECKS)
        const auto st = try_project_face_trace_to_cell<T, LaneWidth>(
            face_in, cell_out, extents, local_face, face_weights, accumulate
        );
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(
                st, "keisan: project_face_trace_to_cell invalid face, weights, or capacity"
            );
        }
#else
        std::size_t norm_axis = 0;
        std::size_t side = 0;
        TensorAxisGeometry interp_geom{};
        if (detail::compute_face_trace_geometry_checked(
                extents.dim, local_face, extents.nx, extents.ny, extents.nz,
                norm_axis, side, interp_geom
            ) != MatrixFreeStatus::ok) {
            return;
        }
        (void)side;
        TensorAxisGeometry proj_geom{};
        proj_geom.inner = interp_geom.inner;
        proj_geom.outer = interp_geom.outer;
        proj_geom.n_in = 1;
        proj_geom.n_out = interp_geom.n_in;
        proj_geom.in_dofs = interp_geom.out_dofs;
        proj_geom.out_dofs = interp_geom.in_dofs;
        if (accumulate) {
            detail::contract_axis_unchecked<T, LaneWidth, true>(
                face_in.data, cell_out.data, face_in.active_lanes, proj_geom,
                face_weights.data(), 1
            );
        } else {
            detail::contract_axis_unchecked<T, LaneWidth, false>(
                face_in.data, cell_out.data, face_in.active_lanes, proj_geom,
                face_weights.data(), 1
            );
        }
#endif
    }

    // 1D face interpolation (2D DG meshes): face nodal DoFs (n_in) -> face quadrature (n_out).
    // Composes directly inside interior_face_loop / boundary_face_loop kernels.
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_interpolate_face_trace_1d(
        EntityBatchView<const T, LaneWidth> face_in,
        EntityBatchView<T, LaneWidth> face_q_out,
        std::size_t n_in,
        std::size_t n_out,
        const T* interp_op,
        std::size_t ld,
        bool accumulate = false
    ) noexcept {
        return try_contract_axis_1d<T, LaneWidth>(
            face_in, face_q_out, n_in, interp_op, n_out, ld, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void interpolate_face_trace_1d(
        EntityBatchView<const T, LaneWidth> face_in,
        EntityBatchView<T, LaneWidth> face_q_out,
        std::size_t n_in,
        std::size_t n_out,
        const T* interp_op,
        std::size_t ld,
        bool accumulate = false
    ) {
        contract_axis_1d<T, LaneWidth>(
            face_in, face_q_out, n_in, interp_op, n_out, ld, accumulate
        );
    }

    // 1D face projection (2D DG meshes): face quadrature (n_in) -> face nodal DoFs (n_out).
    // Caller supplies the explicit projection matrix proj_op (n_out x n_in), e.g., I_f^T * W_f.
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_project_face_trace_1d(
        EntityBatchView<const T, LaneWidth> face_q_in,
        EntityBatchView<T, LaneWidth> face_out,
        std::size_t n_in,
        std::size_t n_out,
        const T* proj_op,
        std::size_t ld,
        bool accumulate = false
    ) noexcept {
        return try_contract_axis_1d<T, LaneWidth>(
            face_q_in, face_out, n_in, proj_op, n_out, ld, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void project_face_trace_1d(
        EntityBatchView<const T, LaneWidth> face_q_in,
        EntityBatchView<T, LaneWidth> face_out,
        std::size_t n_in,
        std::size_t n_out,
        const T* proj_op,
        std::size_t ld,
        bool accumulate = false
    ) {
        contract_axis_1d<T, LaneWidth>(
            face_q_in, face_out, n_in, proj_op, n_out, ld, accumulate
        );
    }

    // 2D tensor-product face interpolation (3D DG meshes):
    //   (n_in_x, n_in_y) -> tmp (n_out_x, n_in_y) -> (n_out_x, n_out_y)
    // Zero heap allocation; caller provides tmp scratch view.
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_interpolate_face_trace_2d(
        EntityBatchView<const T, LaneWidth> face_in,
        EntityBatchView<T, LaneWidth> face_q_out,
        EntityBatchView<T, LaneWidth> tmp,
        std::size_t n_in_x,
        std::size_t n_in_y,
        std::size_t n_out_x,
        std::size_t n_out_y,
        const T* op_x,
        std::size_t ld_x,
        const T* op_y,
        std::size_t ld_y,
        bool accumulate = false
    ) noexcept {
        // Validate both stages before writing tmp or face_q_out.
        TensorAxisGeometry gx{};
        TensorAxisGeometry gy{};
        auto st = detail::validate_contract_axis<T, LaneWidth>(
            face_in, tmp, DgTensorExtents::make_2d(n_in_x, n_in_y),
            TensorAxis::X, op_x, n_out_x, ld_x, gx
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }
        const EntityBatchView<const T, LaneWidth> tmp_const{
            tmp.data, tmp.dofs_per_entity, tmp.active_lanes
        };
        st = detail::validate_contract_axis<T, LaneWidth>(
            tmp_const, face_q_out, DgTensorExtents::make_2d(n_out_x, n_in_y),
            TensorAxis::Y, op_y, n_out_y, ld_y, gy
        );
        if (st != MatrixFreeStatus::ok) {
            return st;
        }

        detail::contract_axis_unchecked<T, LaneWidth, false>(
            face_in.data, tmp.data, face_in.active_lanes, gx, op_x, ld_x
        );
        if (accumulate) {
            detail::contract_axis_unchecked<T, LaneWidth, true>(
                tmp.data, face_q_out.data, face_in.active_lanes, gy, op_y, ld_y
            );
        } else {
            detail::contract_axis_unchecked<T, LaneWidth, false>(
                tmp.data, face_q_out.data, face_in.active_lanes, gy, op_y, ld_y
            );
        }
        return MatrixFreeStatus::ok;
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void interpolate_face_trace_2d(
        EntityBatchView<const T, LaneWidth> face_in,
        EntityBatchView<T, LaneWidth> face_q_out,
        EntityBatchView<T, LaneWidth> tmp,
        std::size_t n_in_x,
        std::size_t n_in_y,
        std::size_t n_out_x,
        std::size_t n_out_y,
        const T* op_x,
        std::size_t ld_x,
        const T* op_y,
        std::size_t ld_y,
        bool accumulate = false
    ) {
#if !defined(KEISAN_NO_CHECKS)
        const auto st = try_interpolate_face_trace_2d<T, LaneWidth>(
            face_in, face_q_out, tmp, n_in_x, n_in_y, n_out_x, n_out_y,
            op_x, ld_x, op_y, ld_y, accumulate
        );
        if (st != MatrixFreeStatus::ok) {
            detail::throw_matrix_free_status(
                st, "keisan: interpolate_face_trace_2d invalid dimensions, overlap, or capacity"
            );
        }
#else
        TensorAxisGeometry gx{};
        TensorAxisGeometry gy{};
        if (detail::compute_tensor_axis_geometry_checked(
                2, 0, n_in_x, n_in_y, 1, n_out_x, gx
            ) != MatrixFreeStatus::ok ||
            detail::compute_tensor_axis_geometry_checked(
                2, 1, n_out_x, n_in_y, 1, n_out_y, gy
            ) != MatrixFreeStatus::ok) {
            return;
        }
        detail::contract_axis_unchecked<T, LaneWidth, false>(
            face_in.data, tmp.data, face_in.active_lanes, gx, op_x, ld_x
        );
        if (accumulate) {
            detail::contract_axis_unchecked<T, LaneWidth, true>(
                tmp.data, face_q_out.data, face_in.active_lanes, gy, op_y, ld_y
            );
        } else {
            detail::contract_axis_unchecked<T, LaneWidth, false>(
                tmp.data, face_q_out.data, face_in.active_lanes, gy, op_y, ld_y
            );
        }
#endif
    }

    // 2D tensor-product face projection (3D DG meshes):
    //   (n_in_x, n_in_y) -> tmp (n_out_x, n_in_y) -> (n_out_x, n_out_y)
    // Caller supplies explicit projection operators proj_x (n_out_x x n_in_x)
    // and proj_y (n_out_y x n_in_y), e.g., I_x^T W_x and I_y^T W_y.
    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    [[nodiscard]] inline MatrixFreeStatus try_project_face_trace_2d(
        EntityBatchView<const T, LaneWidth> face_q_in,
        EntityBatchView<T, LaneWidth> face_out,
        EntityBatchView<T, LaneWidth> tmp,
        std::size_t n_in_x,
        std::size_t n_in_y,
        std::size_t n_out_x,
        std::size_t n_out_y,
        const T* proj_x,
        std::size_t ld_x,
        const T* proj_y,
        std::size_t ld_y,
        bool accumulate = false
    ) noexcept {
        return try_interpolate_face_trace_2d<T, LaneWidth>(
            face_q_in, face_out, tmp, n_in_x, n_in_y, n_out_x, n_out_y,
            proj_x, ld_x, proj_y, ld_y, accumulate
        );
    }

    template<typename T, std::size_t LaneWidth = default_lane_width<T>()>
        requires (!std::is_const_v<T>)
    inline void project_face_trace_2d(
        EntityBatchView<const T, LaneWidth> face_q_in,
        EntityBatchView<T, LaneWidth> face_out,
        EntityBatchView<T, LaneWidth> tmp,
        std::size_t n_in_x,
        std::size_t n_in_y,
        std::size_t n_out_x,
        std::size_t n_out_y,
        const T* proj_x,
        std::size_t ld_x,
        const T* proj_y,
        std::size_t ld_y,
        bool accumulate = false
    ) {
        interpolate_face_trace_2d<T, LaneWidth>(
            face_q_in, face_out, tmp, n_in_x, n_in_y, n_out_x, n_out_y,
            proj_x, ld_x, proj_y, ld_y, accumulate
        );
    }

} // namespace keisan::matrix_free
