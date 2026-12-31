#pragma once

// keisan/tensor/contract_nd.hpp
// General N-D tensor contraction engine lowered onto cache-blocked Level-3 GEMM.
// Features:
//   - Direct zero-copy GEMM lowering for matricizable (free..., contract...) and
//     (contract..., free...) operands with NoTrans / Trans / ConjTrans and full
//     aliasing / noalias safety checks.
//   - Axis coalescing across adjacent contiguous/strided/broadcast/negative-stride axes.
//   - Contiguous inner-axis pack/unpack/scale loops and increment-based odometers
//     (eliminating per-element % and / from hot loops).
//   - Optional OpenMP parallel GEMM lowering via caller scratch / WorkspaceArena
//     with zero hidden heap allocation under KEISAN_STRICT_ZERO_MALLOC.
//   - Deduplicated high-rank (> 32) packing & scaling helpers.
//
// Arbitrary-rank strided tensor views (TensorViewND, DynTensorView) live in
// keisan/views/tensor_view_nd.hpp and are re-exported here for backwards compatibility.

#include "contract_nd_checks.hpp"
#include "../gemm.hpp"
#include "../kmem.hpp"
#include "../views/tensor_view_nd.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace keisan {

    // Options for N-D tensor contraction:
    //   max_threads: 1 = serial (default), 0 = omp_get_max_threads(), >1 = explicit cap.
    //   conj_a/conj_b: conjugate A / B elements (for std::complex; maps onto ConjTrans
    //                  on zero-copy transposed lowering, or conjugates during pack).
    struct ContractNdOptions {
        std::size_t max_threads = 1;
        bool conj_a = false;
        bool conj_b = false;
    };

    namespace detail {

        template<std::size_t N>
        [[nodiscard]] inline bool compute_contiguous_strides_checked(
            const std::array<std::size_t, N>& shape,
            std::array<std::ptrdiff_t, N>& out_strides,
            std::size_t& out_size
        ) noexcept {
            return compute_nd_contiguous_strides_checked(shape, out_strides, out_size) ==
                   ViewCheckStatus::ok;
        }

        [[nodiscard]] inline bool compute_dyn_numel_checked(
            std::span<const std::size_t> shape,
            std::size_t& out_size
        ) noexcept {
            return check_nd_shape(shape, out_size) == ViewCheckStatus::ok;
        }

        [[nodiscard]] inline std::ptrdiff_t compute_linear_offset(
            std::span<const std::size_t> idx,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            std::ptrdiff_t off = 0;
            for (std::size_t d = 0; d < idx.size(); ++d) {
                off += static_cast<std::ptrdiff_t>(idx[d]) * strides[d];
            }
            return off;
        }

        inline void unravel_index_row_major(
            std::size_t linear,
            std::span<const std::size_t> shape,
            std::span<std::size_t> out_idx
        ) noexcept {
            for (std::size_t ri = shape.size(); ri > 0; --ri) {
                const std::size_t d = ri - 1;
                const std::size_t ext = shape[d];
                if (ext == 0) {
                    out_idx[d] = 0;
                } else {
                    out_idx[d] = linear % ext;
                    linear /= ext;
                }
            }
        }

        // Compute flat byte span covering a non-negative-stride view for conservative alias checks.
        // Returns max size_t if negative strides or overflow are present (conservative fallback).
        template<typename T>
        [[nodiscard]] inline std::size_t dyn_tensor_alias_bytes(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            std::size_t bytes = 0;
            const auto st = view_byte_span_nd_checked(shape, strides, sizeof(T), bytes);
            return (st == ViewSpanStatus::ok) ? bytes : std::numeric_limits<std::size_t>::max();
        }

        // Single-element offset computation for arbitrary rank (used only when rank > 32
        // so there is zero stack limit and zero code duplication).
        [[nodiscard]] inline std::ptrdiff_t cnd_odometer_offset(
            std::size_t linear,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::span<const std::size_t> axes
        ) noexcept {
            std::ptrdiff_t off = 0;
            std::size_t tmp = linear;
            for (std::size_t ri = axes.size(); ri > 0; --ri) {
                const std::size_t axis = axes[ri - 1];
                const std::size_t ext = shape[axis];
                const std::size_t c = tmp % ext;
                tmp /= ext;
                off += static_cast<std::ptrdiff_t>(c) * strides[axis];
            }
            return off;
        }

        [[nodiscard]] inline std::ptrdiff_t cnd_odometer_offset_all(
            std::size_t linear,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            std::ptrdiff_t off = 0;
            std::size_t tmp = linear;
            for (std::size_t ri = shape.size(); ri > 0; --ri) {
                const std::size_t d = ri - 1;
                const std::size_t ext = shape[d];
                const std::size_t c = tmp % ext;
                tmp /= ext;
                off += static_cast<std::ptrdiff_t>(c) * strides[d];
            }
            return off;
        }

        // Increment-based odometer step across groups [0..num_groups).
        // Updates coord and running offset in place with zero % and zero /.
        inline bool cnd_step_odometer(
            std::span<const ContractNdAxisGroup> groups,
            std::span<std::size_t> coord,
            std::ptrdiff_t& running_off
        ) noexcept {
            for (std::size_t ri = groups.size(); ri > 0; --ri) {
                const std::size_t d = ri - 1;
                const std::size_t next = coord[d] + 1;
                if (next < groups[d].extent) {
                    coord[d] = next;
                    running_off += groups[d].stride;
                    return true;
                }
                running_off -= static_cast<std::ptrdiff_t>(coord[d]) * groups[d].stride;
                coord[d] = 0;
            }
            return false;
        }

        inline bool cnd_step_dual_odometer(
            std::span<const ContractNdDualAxisGroup> groups,
            std::span<std::size_t> coord,
            std::ptrdiff_t& running_off_a,
            std::ptrdiff_t& running_off_b
        ) noexcept {
            for (std::size_t ri = groups.size(); ri > 0; --ri) {
                const std::size_t d = ri - 1;
                const std::size_t next = coord[d] + 1;
                if (next < groups[d].extent) {
                    coord[d] = next;
                    running_off_a += groups[d].stride_a;
                    running_off_b += groups[d].stride_b;
                    return true;
                }
                running_off_a -= static_cast<std::ptrdiff_t>(coord[d]) * groups[d].stride_a;
                running_off_b -= static_cast<std::ptrdiff_t>(coord[d]) * groups[d].stride_b;
                coord[d] = 0;
            }
            return false;
        }

        [[nodiscard]] inline Transpose cnd_make_transpose(
            bool is_trans,
            bool is_conj
        ) noexcept {
            if (!is_trans) {
                return Transpose::NoTrans;
            }
            return is_conj ? Transpose::ConjTrans : Transpose::Trans;
        }

        template<typename T>
        inline void contract_nd_scale_only(
            T* c_data,
            std::span<const std::size_t> c_shape,
            std::span<const std::ptrdiff_t> c_strides,
            std::size_t c_numel,
            T beta
        ) noexcept {
            if (c_numel == 0 || beta == T{1}) {
                return;
            }
            const bool is_zero = (beta == T{0});
            const std::size_t rc = c_shape.size();
            if (rc <= kContractNdMaxStackRank) {
                std::array<ContractNdAxisGroup, kContractNdMaxStackRank> groups{};
                std::size_t ng = 0;
                std::size_t total = 0;
                const auto st = cnd_coalesce_all_axes(
                    c_shape.data(), c_strides.data(), rc,
                    groups.data(), kContractNdMaxStackRank, ng, total
                );
                if (st == ContractNdCheckStatus::ok) {
                    if (ng == 0) {
                        c_data[0] = is_zero ? T{0} : (beta * c_data[0]);
                        return;
                    }
                    if (ng == 1) {
                        const std::ptrdiff_t stride = groups[0].stride;
                        if (stride == 1) {
                            if (is_zero) {
                                for (std::size_t i = 0; i < total; ++i) {
                                    c_data[i] = T{0};
                                }
                            } else {
                                for (std::size_t i = 0; i < total; ++i) {
                                    c_data[i] = beta * c_data[i];
                                }
                            }
                            return;
                        }
                        if (is_zero) {
                            for (std::size_t i = 0; i < total; ++i) {
                                c_data[static_cast<std::ptrdiff_t>(i) * stride] = T{0};
                            }
                        } else {
                            for (std::size_t i = 0; i < total; ++i) {
                                T& dst = c_data[static_cast<std::ptrdiff_t>(i) * stride];
                                dst = beta * dst;
                            }
                        }
                        return;
                    }
                    const std::size_t chunk_len = groups[ng - 1].extent;
                    const std::ptrdiff_t chunk_stride = groups[ng - 1].stride;
                    const std::span<const ContractNdAxisGroup> outer_g(groups.data(), ng - 1);
                    std::array<std::size_t, kContractNdMaxStackRank> coord{};
                    const std::span<std::size_t> coord_v(coord.data(), ng - 1);
                    std::ptrdiff_t base_off = 0;
                    for (;;) {
                        T* dst = c_data + base_off;
                        if (chunk_stride == 1) {
                            if (is_zero) {
                                for (std::size_t ii = 0; ii < chunk_len; ++ii) {
                                    dst[ii] = T{0};
                                }
                            } else {
                                for (std::size_t ii = 0; ii < chunk_len; ++ii) {
                                    dst[ii] = beta * dst[ii];
                                }
                            }
                        } else {
                            if (is_zero) {
                                for (std::size_t ii = 0; ii < chunk_len; ++ii) {
                                    dst[static_cast<std::ptrdiff_t>(ii) * chunk_stride] = T{0};
                                }
                            } else {
                                for (std::size_t ii = 0; ii < chunk_len; ++ii) {
                                    T& elem = dst[static_cast<std::ptrdiff_t>(ii) * chunk_stride];
                                    elem = beta * elem;
                                }
                            }
                        }
                        if (!cnd_step_odometer(outer_g, coord_v, base_off)) {
                            break;
                        }
                    }
                    return;
                }
            }
            // High-rank fallback (> 32) using single zero-allocation helper.
            for (std::size_t i = 0; i < c_numel; ++i) {
                const std::ptrdiff_t off = cnd_odometer_offset_all(i, c_shape, c_strides);
                c_data[off] = is_zero ? T{0} : (beta * c_data[off]);
            }
        }

        // Validate contraction metadata and populate free/contracted axis tables.
        // Returns true on success; throws/aborts on invalid input when checks are enabled.
        inline bool validate_and_plan_contract_nd(
            std::span<const std::size_t> shape_a,
            std::span<const std::size_t> shape_b,
            std::span<const std::size_t> shape_c,
            std::span<const std::size_t> axes_a,
            std::span<const std::size_t> axes_b,
            std::span<std::size_t> free_a,
            std::span<std::size_t> free_b,
            std::size_t& out_m,
            std::size_t& out_n,
            std::size_t& out_k
        ) {
            const std::size_t ra = shape_a.size();
            const std::size_t rb = shape_b.size();
            const std::size_t nc = axes_a.size();

#if !defined(KEISAN_NO_CHECKS)
            const std::size_t rc = shape_c.size();
            if (nc != axes_b.size()) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd axes_a and axes_b length mismatch");
                return false;
            }
            if (nc > ra || nc > rb) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd contracted axis count exceeds tensor rank");
                return false;
            }
            if ((ra - nc) + (rb - nc) != rc) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd output tensor rank does not match free axes");
                return false;
            }
            for (std::size_t i = 0; i < nc; ++i) {
                if (axes_a[i] >= ra || axes_b[i] >= rb) {
                    KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: contract_nd contracted axis out of bounds");
                    return false;
                }
                for (std::size_t j = i + 1; j < nc; ++j) {
                    if (axes_a[i] == axes_a[j] || axes_b[i] == axes_b[j]) {
                        KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd duplicate contracted axis");
                        return false;
                    }
                }
                if (shape_a[axes_a[i]] != shape_b[axes_b[i]]) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd contracted axis extent mismatch");
                    return false;
                }
            }
#else
            (void)shape_c;
#endif
            std::size_t fa_count = 0;
            for (std::size_t d = 0; d < ra; ++d) {
                bool is_c = false;
                for (std::size_t i = 0; i < nc; ++i) {
                    if (axes_a[i] == d) {
                        is_c = true;
                        break;
                    }
                }
                if (!is_c) {
                    free_a[fa_count++] = d;
                }
            }
            std::size_t fb_count = 0;
            for (std::size_t d = 0; d < rb; ++d) {
                bool is_c = false;
                for (std::size_t i = 0; i < nc; ++i) {
                    if (axes_b[i] == d) {
                        is_c = true;
                        break;
                    }
                }
                if (!is_c) {
                    free_b[fb_count++] = d;
                }
            }

            std::size_t m = 1;
            std::size_t n = 1;
            std::size_t k = 1;
            for (std::size_t i = 0; i < fa_count; ++i) {
                const std::size_t ext = shape_a[free_a[i]];
#if !defined(KEISAN_NO_CHECKS)
                if (shape_c[i] != ext) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd output shape mismatch for A free axis");
                    return false;
                }
#endif
                if (mul_overflows(m, ext, m)) {
#if !defined(KEISAN_NO_CHECKS)
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_nd M dimension overflow");
#endif
                    return false;
                }
            }
            for (std::size_t i = 0; i < fb_count; ++i) {
                const std::size_t ext = shape_b[free_b[i]];
#if !defined(KEISAN_NO_CHECKS)
                if (shape_c[fa_count + i] != ext) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd output shape mismatch for B free axis");
                    return false;
                }
#endif
                if (mul_overflows(n, ext, n)) {
#if !defined(KEISAN_NO_CHECKS)
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_nd N dimension overflow");
#endif
                    return false;
                }
            }
            for (std::size_t i = 0; i < nc; ++i) {
                if (mul_overflows(k, shape_a[axes_a[i]], k)) {
#if !defined(KEISAN_NO_CHECKS)
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_nd K dimension overflow");
#endif
                    return false;
                }
            }
            out_m = m;
            out_n = n;
            out_k = k;
            return true;
        }

        template<typename T>
        inline void cnd_copy_chunk(
            const T* src,
            T* KEISAN_RESTRICT dst,
            std::size_t len,
            std::ptrdiff_t src_stride,
            bool do_conj
        ) noexcept {
            if (!do_conj) {
                if (src_stride == 1) {
                    for (std::size_t i = 0; i < len; ++i) {
                        dst[i] = src[i];
                    }
                } else {
                    for (std::size_t i = 0; i < len; ++i) {
                        dst[i] = src[static_cast<std::ptrdiff_t>(i) * src_stride];
                    }
                }
            } else {
                if (src_stride == 1) {
                    for (std::size_t i = 0; i < len; ++i) {
                        dst[i] = gemm_maybe_conj(src[i], true);
                    }
                } else {
                    for (std::size_t i = 0; i < len; ++i) {
                        dst[i] = gemm_maybe_conj(src[static_cast<std::ptrdiff_t>(i) * src_stride], true);
                    }
                }
            }
        }

        // Unified coalesced & contiguous-inner-axis 2D packing kernel shared by
        // both A -> (M x K) and B -> (K x N) packing. Eliminates per-element % and /
        // for all tensors with rank <= 32, and uses a single deduplicated fallback
        // for arbitrary high rank (> 32).
        template<typename T>
        KEISAN_FORCE_INLINE void pack_tensor_to_mat_2d(
            const T* data,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::span<const std::size_t> outer_axes,
            std::span<const std::size_t> inner_axes,
            std::size_t outer_sz,
            std::size_t inner_sz,
            T* KEISAN_RESTRICT out_mat,
            bool do_conj = false
        ) noexcept {
            if (outer_sz == 0 || inner_sz == 0) {
                return;
            }
            const std::size_t nf = outer_axes.size();
            const std::size_t nc = inner_axes.size();
            if (nf <= kContractNdMaxStackRank && nc <= kContractNdMaxStackRank) {
                std::array<ContractNdAxisGroup, kContractNdMaxStackRank> outer_g{};
                std::array<ContractNdAxisGroup, kContractNdMaxStackRank> inner_g{};
                std::size_t no = 0;
                std::size_t ni = 0;
                std::size_t tot_o = 0;
                std::size_t tot_i = 0;
                const auto so = cnd_coalesce_axes(
                    shape.data(), shape.size(), strides.data(),
                    outer_axes.data(), nf,
                    outer_g.data(), kContractNdMaxStackRank, no, tot_o
                );
                const auto si = cnd_coalesce_axes(
                    shape.data(), shape.size(), strides.data(),
                    inner_axes.data(), nc,
                    inner_g.data(), kContractNdMaxStackRank, ni, tot_i
                );
                if (so == ContractNdCheckStatus::ok && si == ContractNdCheckStatus::ok) {
                    if (no <= 1 && ni <= 1) {
                        const std::ptrdiff_t os = (no == 1) ? outer_g[0].stride : 0;
                        const std::ptrdiff_t is = (ni == 1) ? inner_g[0].stride : 1;
                        if (is == 1 && !do_conj) {
                            for (std::size_t oi = 0; oi < outer_sz; ++oi) {
                                const T* src_row = data + static_cast<std::ptrdiff_t>(oi) * os;
                                T* dst_row = out_mat + oi * inner_sz;
                                for (std::size_t ii = 0; ii < inner_sz; ++ii) {
                                    dst_row[ii] = src_row[ii];
                                }
                            }
                        } else {
                            for (std::size_t oi = 0; oi < outer_sz; ++oi) {
                                const T* src_row = data + static_cast<std::ptrdiff_t>(oi) * os;
                                T* dst_row = out_mat + oi * inner_sz;
                                cnd_copy_chunk(src_row, dst_row, inner_sz, is, do_conj);
                            }
                        }
                        return;
                    }

                    // General coalesced path: increment-based odometers (zero % / /)
                    // with contiguous inner-axis chunk copy.
                    const std::size_t chunk_len = (ni == 0) ? 1 : inner_g[ni - 1].extent;
                    const std::ptrdiff_t chunk_stride = (ni == 0) ? 1 : inner_g[ni - 1].stride;
                    const std::size_t inner_odom_cnt = (ni > 0) ? (ni - 1) : 0;
                    const std::span<const ContractNdAxisGroup> outer_span(outer_g.data(), no);
                    const std::span<const ContractNdAxisGroup> inner_span(inner_g.data(), inner_odom_cnt);

                    std::array<std::size_t, kContractNdMaxStackRank> o_coord{};
                    std::array<std::size_t, kContractNdMaxStackRank> i_coord{};
                    const std::span<std::size_t> o_coord_v(o_coord.data(), no);
                    const std::span<std::size_t> i_coord_v(i_coord.data(), inner_odom_cnt);

                    std::ptrdiff_t outer_off = 0;
                    for (std::size_t oi = 0; oi < outer_sz; ++oi) {
                        T* dst_row = out_mat + oi * inner_sz;
                        std::size_t dst_pos = 0;
                        std::ptrdiff_t inner_off = 0;
                        for (std::size_t d = 0; d < inner_odom_cnt; ++d) {
                            i_coord_v[d] = 0;
                        }
                        for (;;) {
                            cnd_copy_chunk(
                                data + outer_off + inner_off,
                                dst_row + dst_pos,
                                chunk_len,
                                chunk_stride,
                                do_conj
                            );
                            dst_pos += chunk_len;
                            if (inner_odom_cnt == 0 ||
                                !cnd_step_odometer(inner_span, i_coord_v, inner_off)) {
                                break;
                            }
                        }
                        if (no == 0 || !cnd_step_odometer(outer_span, o_coord_v, outer_off)) {
                            break;
                        }
                    }
                    return;
                }
            }

            // Single deduplicated high-rank (> 32) fallback using zero-allocation helper.
            for (std::size_t oi = 0; oi < outer_sz; ++oi) {
                const std::ptrdiff_t base_off = cnd_odometer_offset(oi, shape, strides, outer_axes);
                T* dst_row = out_mat + oi * inner_sz;
                for (std::size_t ii = 0; ii < inner_sz; ++ii) {
                    const std::ptrdiff_t k_off = cnd_odometer_offset(ii, shape, strides, inner_axes);
                    dst_row[ii] = gemm_maybe_conj(data[base_off + k_off], do_conj);
                }
            }
        }

        template<typename T>
        KEISAN_FORCE_INLINE void pack_tensor_to_mat_mk(
            const T* data,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::span<const std::size_t> free_axes,
            std::span<const std::size_t> contract_axes,
            std::size_t m,
            std::size_t k,
            T* KEISAN_RESTRICT out_mk,
            bool do_conj = false
        ) noexcept {
            pack_tensor_to_mat_2d(
                data, shape, strides, free_axes, contract_axes, m, k, out_mk, do_conj
            );
        }

        template<typename T>
        KEISAN_FORCE_INLINE void pack_tensor_to_mat_kn(
            const T* data,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::span<const std::size_t> contract_axes,
            std::span<const std::size_t> free_axes,
            std::size_t k,
            std::size_t n,
            T* KEISAN_RESTRICT out_kn,
            bool do_conj = false
        ) noexcept {
            pack_tensor_to_mat_2d(
                data, shape, strides, contract_axes, free_axes, k, n, out_kn, do_conj
            );
        }

        template<typename T>
        inline void cnd_unpack_chunk(
            const T* KEISAN_RESTRICT src,
            T* dst,
            std::size_t len,
            std::ptrdiff_t dst_stride,
            T beta,
            bool beta_zero
        ) noexcept {
            if (beta_zero) {
                if (dst_stride == 1) {
                    for (std::size_t i = 0; i < len; ++i) {
                        dst[i] = src[i];
                    }
                } else {
                    for (std::size_t i = 0; i < len; ++i) {
                        dst[static_cast<std::ptrdiff_t>(i) * dst_stride] = src[i];
                    }
                }
            } else {
                if (dst_stride == 1) {
                    for (std::size_t i = 0; i < len; ++i) {
                        dst[i] = src[i] + beta * dst[i];
                    }
                } else {
                    for (std::size_t i = 0; i < len; ++i) {
                        T& elem = dst[static_cast<std::ptrdiff_t>(i) * dst_stride];
                        elem = src[i] + beta * elem;
                    }
                }
            }
        }

        // Coalesced, zero-% / zero-/ unpack of dense (M x N) GEMM output into strided C.
        template<typename T>
        inline void unpack_mat_to_tensor_c(
            const T* KEISAN_RESTRICT mat_c,
            std::size_t m,
            std::size_t n,
            T beta,
            T* c_data,
            std::span<const std::size_t> c_shape,
            std::span<const std::ptrdiff_t> c_strides,
            std::size_t fa_cnt,
            std::size_t fb_cnt
        ) noexcept {
            if (m == 0 || n == 0) {
                return;
            }
            const bool beta_zero = (beta == T{0});
            const std::size_t rc = c_shape.size();
            if (fa_cnt <= kContractNdMaxStackRank && fb_cnt <= kContractNdMaxStackRank &&
                fa_cnt + fb_cnt == rc) {
                std::array<std::size_t, kContractNdMaxStackRank> ca_axes{};
                std::array<std::size_t, kContractNdMaxStackRank> cb_axes{};
                for (std::size_t i = 0; i < fa_cnt; ++i) {
                    ca_axes[i] = i;
                }
                for (std::size_t i = 0; i < fb_cnt; ++i) {
                    cb_axes[i] = fa_cnt + i;
                }
                std::array<ContractNdAxisGroup, kContractNdMaxStackRank> mg{};
                std::array<ContractNdAxisGroup, kContractNdMaxStackRank> ng_arr{};
                std::size_t nm = 0;
                std::size_t nn = 0;
                std::size_t tot_m = 0;
                std::size_t tot_n = 0;
                const auto sm = cnd_coalesce_axes(
                    c_shape.data(), rc, c_strides.data(),
                    ca_axes.data(), fa_cnt,
                    mg.data(), kContractNdMaxStackRank, nm, tot_m
                );
                const auto sn = cnd_coalesce_axes(
                    c_shape.data(), rc, c_strides.data(),
                    cb_axes.data(), fb_cnt,
                    ng_arr.data(), kContractNdMaxStackRank, nn, tot_n
                );
                if (sm == ContractNdCheckStatus::ok && sn == ContractNdCheckStatus::ok) {
                    if (nm <= 1 && nn <= 1) {
                        const std::ptrdiff_t ms = (nm == 1) ? mg[0].stride : 0;
                        const std::ptrdiff_t ns = (nn == 1) ? ng_arr[0].stride : 1;
                        for (std::size_t mi = 0; mi < m; ++mi) {
                            cnd_unpack_chunk(
                                mat_c + mi * n,
                                c_data + static_cast<std::ptrdiff_t>(mi) * ms,
                                n, ns, beta, beta_zero
                            );
                        }
                        return;
                    }
                    const std::size_t chunk_len = (nn == 0) ? 1 : ng_arr[nn - 1].extent;
                    const std::ptrdiff_t chunk_stride = (nn == 0) ? 1 : ng_arr[nn - 1].stride;
                    const std::size_t inner_odom_cnt = (nn > 0) ? (nn - 1) : 0;
                    const std::span<const ContractNdAxisGroup> m_span(mg.data(), nm);
                    const std::span<const ContractNdAxisGroup> n_span(ng_arr.data(), inner_odom_cnt);
                    std::array<std::size_t, kContractNdMaxStackRank> m_coord{};
                    std::array<std::size_t, kContractNdMaxStackRank> n_coord{};
                    const std::span<std::size_t> m_coord_v(m_coord.data(), nm);
                    const std::span<std::size_t> n_coord_v(n_coord.data(), inner_odom_cnt);

                    std::ptrdiff_t m_off = 0;
                    for (std::size_t mi = 0; mi < m; ++mi) {
                        const T* src_row = mat_c + mi * n;
                        std::size_t src_pos = 0;
                        std::ptrdiff_t n_off = 0;
                        for (std::size_t d = 0; d < inner_odom_cnt; ++d) {
                            n_coord_v[d] = 0;
                        }
                        for (;;) {
                            cnd_unpack_chunk(
                                src_row + src_pos,
                                c_data + m_off + n_off,
                                chunk_len,
                                chunk_stride,
                                beta,
                                beta_zero
                            );
                            src_pos += chunk_len;
                            if (inner_odom_cnt == 0 ||
                                !cnd_step_odometer(n_span, n_coord_v, n_off)) {
                                break;
                            }
                        }
                        if (nm == 0 || !cnd_step_odometer(m_span, m_coord_v, m_off)) {
                            break;
                        }
                    }
                    return;
                }
            }

            // High-rank fallback (> 32) using zero-allocation helper.
            for (std::size_t mi = 0; mi < m; ++mi) {
                const T* src_row = mat_c + mi * n;
                for (std::size_t ni = 0; ni < n; ++ni) {
                    const std::size_t lin = mi * n + ni;
                    const std::ptrdiff_t off_c = cnd_odometer_offset_all(lin, c_shape, c_strides);
                    c_data[off_c] = beta_zero ? src_row[ni] : (src_row[ni] + beta * c_data[off_c]);
                }
            }
        }

        // Zero-allocation dual-axis flatten for 0..2 axes (avoids 32-element stack
        // arrays and std::span temporaries on common 2D/3D/4D contractions).
        [[nodiscard]] KEISAN_FORCE_INLINE bool cnd_try_flatten_dual_axes_small(
            std::span<const std::size_t> shape_a,
            std::span<const std::ptrdiff_t> strides_a,
            std::span<const std::size_t> axes_a,
            std::span<const std::ptrdiff_t> strides_b,
            std::size_t b_axis_base,
            bool use_axes_b_span,
            std::span<const std::size_t> axes_b,
            std::ptrdiff_t& out_sa,
            std::ptrdiff_t& out_sb
        ) noexcept {
            const std::size_t cnt = axes_a.size();
            if (cnt == 0) {
                out_sa = 0;
                out_sb = 0;
                return true;
            }
            if (cnt == 1) {
                const std::size_t aa0 = axes_a[0];
                const std::size_t ab0 = use_axes_b_span ? axes_b[0] : b_axis_base;
                if (aa0 >= shape_a.size() || aa0 >= strides_a.size() || ab0 >= strides_b.size()) {
                    return false;
                }
                if (shape_a[aa0] == 1) {
                    out_sa = 0;
                    out_sb = 0;
                } else {
                    out_sa = strides_a[aa0];
                    out_sb = strides_b[ab0];
                }
                return true;
            }
            if (cnt == 2) {
                const std::size_t aa0 = axes_a[0];
                const std::size_t aa1 = axes_a[1];
                const std::size_t ab0 = use_axes_b_span ? axes_b[0] : b_axis_base;
                const std::size_t ab1 = use_axes_b_span ? axes_b[1] : (b_axis_base + 1);
                if (aa0 >= shape_a.size() || aa1 >= shape_a.size() ||
                    aa0 >= strides_a.size() || aa1 >= strides_a.size() ||
                    ab0 >= strides_b.size() || ab1 >= strides_b.size()) {
                    return false;
                }
                const ContractNdCoalesceDualPair p = cnd_try_coalesce_pair_dual(
                    shape_a[aa0], strides_a[aa0], strides_b[ab0],
                    shape_a[aa1], strides_a[aa1], strides_b[ab1]
                );
                if (!p.can_merge) {
                    return false;
                }
                out_sa = p.merged_stride_a;
                out_sb = p.merged_stride_b;
                return true;
            }
            return false;
        }

        template<typename T>
        KEISAN_FORCE_INLINE void cnd_direct_flat_3loop(
            const T* a_data,
            const T* b_data,
            T* c_data,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            std::ptrdiff_t sam,
            std::ptrdiff_t scm,
            std::ptrdiff_t sbn,
            std::ptrdiff_t scn,
            std::ptrdiff_t sak,
            std::ptrdiff_t sbk,
            T alpha,
            T beta,
            bool beta_zero,
            bool conj_a,
            bool conj_b
        ) noexcept {
            for (std::size_t mi = 0; mi < m; ++mi) {
                const T* a_base = a_data + static_cast<std::ptrdiff_t>(mi) * sam;
                T* c_base = c_data + static_cast<std::ptrdiff_t>(mi) * scm;
                for (std::size_t ni = 0; ni < n; ++ni) {
                    const T* b_base = b_data + static_cast<std::ptrdiff_t>(ni) * sbn;
                    T acc{0};
                    if (!conj_a && !conj_b) {
                        for (std::size_t ki = 0; ki < k; ++ki) {
                            acc = acc +
                                a_base[static_cast<std::ptrdiff_t>(ki) * sak] *
                                b_base[static_cast<std::ptrdiff_t>(ki) * sbk];
                        }
                    } else {
                        for (std::size_t ki = 0; ki < k; ++ki) {
                            acc = acc +
                                gemm_maybe_conj(a_base[static_cast<std::ptrdiff_t>(ki) * sak], conj_a) *
                                gemm_maybe_conj(b_base[static_cast<std::ptrdiff_t>(ki) * sbk], conj_b);
                        }
                    }
                    T& dst = c_base[static_cast<std::ptrdiff_t>(ni) * scn];
                    dst = beta_zero ? (alpha * acc) : (alpha * acc + beta * dst);
                }
            }
        }

        template<typename T>
        KEISAN_FORCE_INLINE void contract_nd_direct_zero_alloc(
            const T* a_data,
            std::span<const std::size_t> shape_a,
            std::span<const std::ptrdiff_t> strides_a,
            const T* b_data,
            std::span<const std::size_t> shape_b,
            std::span<const std::ptrdiff_t> strides_b,
            T* c_data,
            std::span<const std::size_t> shape_c,
            std::span<const std::ptrdiff_t> strides_c,
            std::span<const std::size_t> axes_a,
            std::span<const std::size_t> axes_b,
            std::span<const std::size_t> free_a,
            std::span<const std::size_t> free_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            T beta,
            bool conj_a = false,
            bool conj_b = false
        ) noexcept {
            const std::size_t fa = free_a.size();
            const std::size_t fb = free_b.size();
            const std::size_t nc = axes_a.size();
            // Explicitly bound rank counts (callers already cap rank at MAX_STACK_RANK = 32)
            // so GCC 16 -O3 does not emit -Werror=aggressive-loop-optimizations on span indexing.
            if (fa > kContractNdMaxStackRank ||
                fb > kContractNdMaxStackRank ||
                nc > kContractNdMaxStackRank) {
                return;
            }
            if (m == 0 || n == 0 || k == 0) {
                return;
            }
            (void)shape_c;
            const bool beta_zero = (beta == T{0});

            // Fast zero-stack-array path for common 0..2 axis groups (2D/3D/4D contractions).
            if (fa <= 2 && fb <= 2 && nc <= 2) {
                std::ptrdiff_t sam = 0, scm = 0, sbn = 0, scn = 0, sak = 0, sbk = 0;
                if (cnd_try_flatten_dual_axes_small(
                        shape_a, strides_a, free_a, strides_c, 0, false, free_a, sam, scm) &&
                    cnd_try_flatten_dual_axes_small(
                        shape_b, strides_b, free_b, strides_c, fa, false, free_b, sbn, scn) &&
                    cnd_try_flatten_dual_axes_small(
                        shape_a, strides_a, axes_a, strides_b, 0, true, axes_b, sak, sbk)) {
                    cnd_direct_flat_3loop(
                        a_data, b_data, c_data, m, n, k,
                        sam, scm, sbn, scn, sak, sbk,
                        alpha, beta, beta_zero, conj_a, conj_b
                    );
                    return;
                }
            }

            std::array<std::size_t, kContractNdMaxStackRank> c_fa_axes{};
            std::array<std::size_t, kContractNdMaxStackRank> c_fb_axes{};
            for (std::size_t i = 0; i < fa; ++i) {
                c_fa_axes[i] = i;
            }
            for (std::size_t i = 0; i < fb; ++i) {
                c_fb_axes[i] = fa + i;
            }

            std::array<ContractNdDualAxisGroup, kContractNdMaxStackRank> mg{};
            std::array<ContractNdDualAxisGroup, kContractNdMaxStackRank> ng{};
            std::array<ContractNdDualAxisGroup, kContractNdMaxStackRank> kg{};
            std::size_t nm = 0;
            std::size_t nn = 0;
            std::size_t nk = 0;
            std::size_t tot_m = 0;
            std::size_t tot_n = 0;
            std::size_t tot_k = 0;
            const auto sm = cnd_coalesce_dual_axes(
                shape_a.data(), shape_a.size(), strides_a.data(), free_a.data(),
                strides_c.size(), strides_c.data(), c_fa_axes.data(), fa,
                mg.data(), kContractNdMaxStackRank, nm, tot_m
            );
            const auto sn = cnd_coalesce_dual_axes(
                shape_b.data(), shape_b.size(), strides_b.data(), free_b.data(),
                strides_c.size(), strides_c.data(), c_fb_axes.data(), fb,
                ng.data(), kContractNdMaxStackRank, nn, tot_n
            );
            const auto sk = cnd_coalesce_dual_axes(
                shape_a.data(), shape_a.size(), strides_a.data(), axes_a.data(),
                shape_b.size(), strides_b.data(), axes_b.data(), nc,
                kg.data(), kContractNdMaxStackRank, nk, tot_k
            );
            if (sm != ContractNdCheckStatus::ok ||
                sn != ContractNdCheckStatus::ok ||
                sk != ContractNdCheckStatus::ok) {
                return;
            }

            // Fast path when M, N, and K each coalesce to <= 1 dual group (zero % / /).
            if (nm <= 1 && nn <= 1 && nk <= 1) {
                const std::ptrdiff_t sam = (nm == 1) ? mg[0].stride_a : 0;
                const std::ptrdiff_t scm = (nm == 1) ? mg[0].stride_b : 0;
                const std::ptrdiff_t sbn = (nn == 1) ? ng[0].stride_a : 0;
                const std::ptrdiff_t scn = (nn == 1) ? ng[0].stride_b : 0;
                const std::ptrdiff_t sak = (nk == 1) ? kg[0].stride_a : 0;
                const std::ptrdiff_t sbk = (nk == 1) ? kg[0].stride_b : 0;
                cnd_direct_flat_3loop(
                    a_data, b_data, c_data, m, n, k,
                    sam, scm, sbn, scn, sak, sbk,
                    alpha, beta, beta_zero, conj_a, conj_b
                );
                return;
            }

            // General coalesced direct path: increment-based odometers (zero % / /).
            const std::span<const ContractNdDualAxisGroup> m_span(mg.data(), nm);
            const std::span<const ContractNdDualAxisGroup> n_span(ng.data(), nn);
            std::array<std::size_t, kContractNdMaxStackRank> m_coord{};
            std::array<std::size_t, kContractNdMaxStackRank> n_coord{};
            std::array<std::size_t, kContractNdMaxStackRank> k_coord{};
            const std::span<std::size_t> m_coord_v(m_coord.data(), nm);
            const std::span<std::size_t> n_coord_v(n_coord.data(), nn);

            const std::size_t k_chunk = (nk == 0) ? 1 : kg[nk - 1].extent;
            const std::ptrdiff_t k_sa = (nk == 0) ? 0 : kg[nk - 1].stride_a;
            const std::ptrdiff_t k_sb = (nk == 0) ? 0 : kg[nk - 1].stride_b;
            const std::size_t k_odom_cnt = (nk > 0) ? (nk - 1) : 0;
            const std::span<const ContractNdDualAxisGroup> k_outer_span(kg.data(), k_odom_cnt);
            const std::span<std::size_t> k_outer_coord(k_coord.data(), k_odom_cnt);

            std::ptrdiff_t off_a_m = 0;
            std::ptrdiff_t off_c_m = 0;
            for (std::size_t mi = 0; mi < m; ++mi) {
                std::ptrdiff_t off_b_n = 0;
                std::ptrdiff_t off_c_n = 0;
                for (std::size_t d = 0; d < nn; ++d) {
                    n_coord_v[d] = 0;
                }
                for (std::size_t ni = 0; ni < n; ++ni) {
                    T acc{0};
                    std::ptrdiff_t off_ka = 0;
                    std::ptrdiff_t off_kb = 0;
                    for (std::size_t d = 0; d < k_odom_cnt; ++d) {
                        k_outer_coord[d] = 0;
                    }
                    for (;;) {
                        const T* a_ptr = a_data + off_a_m + off_ka;
                        const T* b_ptr = b_data + off_b_n + off_kb;
                        if (!conj_a && !conj_b) {
                            for (std::size_t ki = 0; ki < k_chunk; ++ki) {
                                acc = acc +
                                    a_ptr[static_cast<std::ptrdiff_t>(ki) * k_sa] *
                                    b_ptr[static_cast<std::ptrdiff_t>(ki) * k_sb];
                            }
                        } else {
                            for (std::size_t ki = 0; ki < k_chunk; ++ki) {
                                acc = acc +
                                    gemm_maybe_conj(a_ptr[static_cast<std::ptrdiff_t>(ki) * k_sa], conj_a) *
                                    gemm_maybe_conj(b_ptr[static_cast<std::ptrdiff_t>(ki) * k_sb], conj_b);
                            }
                        }
                        if (k_odom_cnt == 0 ||
                            !cnd_step_dual_odometer(k_outer_span, k_outer_coord, off_ka, off_kb)) {
                            break;
                        }
                    }
                    T& dst = c_data[off_c_m + off_c_n];
                    dst = beta_zero ? (alpha * acc) : (alpha * acc + beta * dst);
                    if (nn == 0 || !cnd_step_dual_odometer(n_span, n_coord_v, off_b_n, off_c_n)) {
                        break;
                    }
                }
                if (nm == 0 || !cnd_step_dual_odometer(m_span, m_coord_v, off_a_m, off_c_m)) {
                    break;
                }
            }
        }

        // Zero-copy GEMM lowering plan produced from coalesced A, B, and C operands.
        struct ContractNdZeroCopyPlan {
            bool eligible = false;
            Transpose op_a = Transpose::NoTrans;
            Transpose op_b = Transpose::NoTrans;
            std::size_t lda = 0;
            std::size_t ldb = 0;
            std::size_t ldc = 0;
        };

        [[nodiscard]] inline ContractNdZeroCopyPlan cnd_plan_zero_copy_gemm(
            std::span<const std::size_t> shape_a,
            std::span<const std::ptrdiff_t> strides_a,
            std::span<const std::size_t> shape_b,
            std::span<const std::ptrdiff_t> strides_b,
            std::span<const std::size_t> shape_c,
            std::span<const std::ptrdiff_t> strides_c,
            std::span<const std::size_t> axes_a,
            std::span<const std::size_t> axes_b,
            std::span<const std::size_t> free_a,
            std::span<const std::size_t> free_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            bool conj_a,
            bool conj_b
        ) noexcept {
            ContractNdZeroCopyPlan plan{};
            const std::size_t fa = free_a.size();
            const std::size_t fb = free_b.size();
            const std::size_t nc = axes_a.size();
            if (fa > kContractNdMaxStackRank ||
                fb > kContractNdMaxStackRank ||
                nc > kContractNdMaxStackRank ||
                m == 0 || n == 0 || k == 0) {
                return plan;
            }

            std::array<ContractNdAxisGroup, kContractNdMaxStackRank> ag_m{};
            std::array<ContractNdAxisGroup, kContractNdMaxStackRank> ag_k{};
            std::array<ContractNdAxisGroup, kContractNdMaxStackRank> bg_k{};
            std::array<ContractNdAxisGroup, kContractNdMaxStackRank> bg_n{};
            std::array<ContractNdAxisGroup, kContractNdMaxStackRank> cg_m{};
            std::array<ContractNdAxisGroup, kContractNdMaxStackRank> cg_n{};
            std::array<std::size_t, kContractNdMaxStackRank> c_fa_axes{};
            std::array<std::size_t, kContractNdMaxStackRank> c_fb_axes{};
            for (std::size_t i = 0; i < fa; ++i) {
                c_fa_axes[i] = i;
            }
            for (std::size_t i = 0; i < fb; ++i) {
                c_fb_axes[i] = fa + i;
            }

            std::size_t nam = 0, nak = 0, nbk = 0, nbn = 0, ncm = 0, ncn = 0;
            std::size_t dummy = 0;
            if (cnd_coalesce_axes(shape_a.data(), shape_a.size(), strides_a.data(),
                                  free_a.data(), fa, ag_m.data(), kContractNdMaxStackRank, nam, dummy) != ContractNdCheckStatus::ok ||
                cnd_coalesce_axes(shape_a.data(), shape_a.size(), strides_a.data(),
                                  axes_a.data(), nc, ag_k.data(), kContractNdMaxStackRank, nak, dummy) != ContractNdCheckStatus::ok ||
                cnd_coalesce_axes(shape_b.data(), shape_b.size(), strides_b.data(),
                                  axes_b.data(), nc, bg_k.data(), kContractNdMaxStackRank, nbk, dummy) != ContractNdCheckStatus::ok ||
                cnd_coalesce_axes(shape_b.data(), shape_b.size(), strides_b.data(),
                                  free_b.data(), fb, bg_n.data(), kContractNdMaxStackRank, nbn, dummy) != ContractNdCheckStatus::ok ||
                cnd_coalesce_axes(shape_c.data(), shape_c.size(), strides_c.data(),
                                  c_fa_axes.data(), fa, cg_m.data(), kContractNdMaxStackRank, ncm, dummy) != ContractNdCheckStatus::ok ||
                cnd_coalesce_axes(shape_c.data(), shape_c.size(), strides_c.data(),
                                  c_fb_axes.data(), fb, cg_n.data(), kContractNdMaxStackRank, ncn, dummy) != ContractNdCheckStatus::ok) {
                return plan;
            }

            const ContractNdMatrixLayout mat_a = cnd_classify_matrix_operand(
                m, k,
                nam, (nam == 1) ? ag_m[0].stride : 0,
                nak, (nak == 1) ? ag_k[0].stride : 0,
                true
            );
            const ContractNdMatrixLayout mat_b = cnd_classify_matrix_operand(
                k, n,
                nbk, (nbk == 1) ? bg_k[0].stride : 0,
                nbn, (nbn == 1) ? bg_n[0].stride : 0,
                true
            );
            const ContractNdMatrixLayout mat_c = cnd_classify_matrix_operand(
                m, n,
                ncm, (ncm == 1) ? cg_m[0].stride : 0,
                ncn, (ncn == 1) ? cg_n[0].stride : 0,
                false
            );
            if (!mat_a.valid || !mat_b.valid || !mat_c.valid) {
                return plan;
            }

            bool a_tr = false, a_cj = false;
            bool b_tr = false, b_cj = false;
            if (!cnd_resolve_op_trans(mat_a.is_trans, conj_a, a_tr, a_cj) ||
                !cnd_resolve_op_trans(mat_b.is_trans, conj_b, b_tr, b_cj)) {
                return plan;
            }

            plan.eligible = true;
            plan.op_a = cnd_make_transpose(a_tr, a_cj);
            plan.op_b = cnd_make_transpose(b_tr, b_cj);
            plan.lda = mat_a.ld;
            plan.ldb = mat_b.ld;
            plan.ldc = mat_c.ld;
            return plan;
        }

        template<typename T>
        [[nodiscard]] inline bool cnd_views_disjoint(
            const T* a_data,
            std::span<const std::size_t> shape_a,
            std::span<const std::ptrdiff_t> strides_a,
            const T* b_data,
            std::span<const std::size_t> shape_b,
            std::span<const std::ptrdiff_t> strides_b,
            const T* c_data,
            std::span<const std::size_t> shape_c,
            std::span<const std::ptrdiff_t> strides_c
        ) noexcept {
            std::size_t a_bytes = 0, b_bytes = 0, c_bytes = 0;
            const auto a_st = view_byte_span_nd_checked(shape_a, strides_a, sizeof(T), a_bytes);
            const auto b_st = view_byte_span_nd_checked(shape_b, strides_b, sizeof(T), b_bytes);
            const auto c_st = view_byte_span_nd_checked(shape_c, strides_c, sizeof(T), c_bytes);
            const bool overlaps =
                check_view_disjoint(reinterpret_cast<std::uintptr_t>(c_data), c_bytes, c_st,
                                    reinterpret_cast<std::uintptr_t>(a_data), a_bytes, a_st) != AliasPreconditionStatus::ok ||
                check_view_disjoint(reinterpret_cast<std::uintptr_t>(c_data), c_bytes, c_st,
                                    reinterpret_cast<std::uintptr_t>(b_data), b_bytes, b_st) != AliasPreconditionStatus::ok;
            return !overlaps;
        }

        template<typename T>
        [[nodiscard]] inline std::size_t cnd_zero_copy_gemm_scratch_need(
            std::size_t m,
            std::size_t n,
            std::size_t k,
            std::size_t max_threads
        ) noexcept {
            if (gemm_should_use_small_fast_path(m, n, k)) {
                return 0;
            }
            const GemmBlockParams params = default_gemm_block_params<T>();
            const std::size_t req_threads = gemm_resolve_max_threads(max_threads);
            GemmThreadScratchLayout tlayout{};
            if (compute_gemm_thread_scratch_layout_checked(
                    m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc,
                    req_threads, tlayout
                ) != GemmCheckStatus::ok) {
                return std::numeric_limits<std::size_t>::max();
            }
            return tlayout.total_elems;
        }

        template<typename T>
        inline void cnd_exec_gemm_noalias(
            Transpose op_a,
            Transpose op_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            const T* A,
            std::size_t lda,
            const T* B,
            std::size_t ldb,
            T beta,
            T* C,
            std::size_t ldc,
            std::span<T> gemm_buf,
            std::size_t max_threads
        ) noexcept {
            const GemmBlockParams params = default_gemm_block_params<T>();
            const std::size_t req_threads = gemm_resolve_max_threads(max_threads);
            if (req_threads > 1 && !gemm_should_use_small_fast_path(m, n, k)) {
                GemmThreadScratchLayout tlayout{};
                if (compute_gemm_thread_scratch_layout_checked(
                        m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc,
                        req_threads, tlayout
                    ) == GemmCheckStatus::ok &&
                    gemm_buf.size() >= tlayout.total_elems) {
                    gemm_noalias_with_panels_parallel(
                        op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                        gemm_buf, tlayout, req_threads
                    );
                    return;
                }
            }
            if (gemm_should_use_small_fast_path(m, n, k)) {
                gemm_noalias_with_panels(
                    op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                    static_cast<T*>(nullptr), static_cast<T*>(nullptr), params
                );
                return;
            }
            GemmPanelLayout layout{};
            if (compute_gemm_panel_layout_checked(
                    m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc, layout
                ) != GemmCheckStatus::ok || gemm_buf.size() < layout.total_elems) {
                return;
            }
            GemmBlockParams eff{layout.mr, layout.nr, layout.mc, layout.kc, layout.nc};
            std::size_t a_off = 0;
            std::size_t b_off = layout.pack_a_elems;
            if (gemm_buf.data() != nullptr &&
                gemm_align_panel_offsets_checked(
                    static_cast<std::size_t>(reinterpret_cast<std::uintptr_t>(gemm_buf.data())),
                    sizeof(T),
                    layout.pack_a_elems,
                    layout.pack_b_elems,
                    gemm_buf.size(),
                    kGemmPanelAlignment,
                    a_off,
                    b_off
                ) != GemmCheckStatus::ok) {
                a_off = 0;
                b_off = layout.pack_a_elems;
            }
            gemm_noalias_with_panels(
                op_a, op_b, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc,
                gemm_buf.data() + a_off, gemm_buf.data() + b_off, eff
            );
        }

        template<typename T>
        inline void contract_nd_gemm_with_scratch(
            const T* a_data,
            std::span<const std::size_t> shape_a,
            std::span<const std::ptrdiff_t> strides_a,
            const T* b_data,
            std::span<const std::size_t> shape_b,
            std::span<const std::ptrdiff_t> strides_b,
            T* c_data,
            std::span<const std::size_t> shape_c,
            std::span<const std::ptrdiff_t> strides_c,
            std::span<const std::size_t> axes_a,
            std::span<const std::size_t> axes_b,
            std::span<const std::size_t> free_a,
            std::span<const std::size_t> free_b,
            std::size_t m,
            std::size_t n,
            std::size_t k,
            T alpha,
            T beta,
            std::span<T> scratch,
            std::size_t max_threads = 1,
            bool conj_a = false,
            bool conj_b = false
        ) {
            const GemmBlockParams params = default_gemm_block_params<T>();
            const std::size_t req_threads = gemm_resolve_max_threads(max_threads);
            const std::size_t gemm_need = gemm_scratch_size<T>(m, n, k, params, req_threads);
            ContractNdScratchLayout slayout{};
            if (cnd_compute_scratch_layout_checked(m, n, k, gemm_need, slayout) !=
                ContractNdCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_nd scratch size overflow");
#endif
                return;
            }
            if (scratch.size() < slayout.total_elems) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd scratch span too small");
#endif
                return;
            }
            T* mat_a = scratch.data();
            T* mat_b = mat_a + slayout.mk;
            T* mat_c = mat_b + slayout.kn;
            std::span<T> gemm_buf(mat_c + slayout.mn, slayout.gemm_elems);

            pack_tensor_to_mat_mk(a_data, shape_a, strides_a, free_a, axes_a, m, k, mat_a, conj_a);
            pack_tensor_to_mat_kn(b_data, shape_b, strides_b, axes_b, free_b, k, n, mat_b, conj_b);

            cnd_exec_gemm_noalias(
                Transpose::NoTrans, Transpose::NoTrans,
                m, n, k,
                alpha, mat_a, k,
                mat_b, n,
                T{0}, mat_c, n,
                gemm_buf, req_threads
            );

            unpack_mat_to_tensor_c(
                mat_c, m, n, beta, c_data, shape_c, strides_c, free_a.size(), free_b.size()
            );
        }

        template<typename T>
        inline void contract_nd_impl(
            DynTensorView<const T> A,
            DynTensorView<const T> B,
            DynTensorView<T> C,
            std::span<const std::size_t> axes_a,
            std::span<const std::size_t> axes_b,
            T alpha,
            T beta,
            std::span<T> scratch,
            bool assume_noalias,
            const ContractNdOptions& opts
        ) {
            const std::size_t ra = A.rank();
            const std::size_t rb = B.rank();
            if (ra > kContractNdMaxStackRank || rb > kContractNdMaxStackRank) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd rank exceeds stack axis limit (32)");
#endif
                return;
            }
            std::array<std::size_t, kContractNdMaxStackRank> free_a_buf{};
            std::array<std::size_t, kContractNdMaxStackRank> free_b_buf{};
            std::size_t m = 0, n = 0, k = 0;
            if (!validate_and_plan_contract_nd(
                    A.shape(), B.shape(), C.shape(), axes_a, axes_b,
                    std::span<std::size_t>(free_a_buf.data(), ra),
                    std::span<std::size_t>(free_b_buf.data(), rb),
                    m, n, k)) {
                return;
            }
            if (m == 0 || n == 0) {
                return;
            }
            if (k == 0 || alpha == T{0}) {
                contract_nd_scale_only(C.data(), C.shape(), C.strides(), C.size(), beta);
                return;
            }
            if (assume_noalias) {
                KEISAN_ASSERT_ND_NO_ALIAS(C.data(), C.shape(), C.strides(), sizeof(T),
                                          A.data(), A.shape(), A.strides(), sizeof(T));
                KEISAN_ASSERT_ND_NO_ALIAS(C.data(), C.shape(), C.strides(), sizeof(T),
                                          B.data(), B.shape(), B.strides(), sizeof(T));
            }

            const std::size_t fa_cnt = ra - axes_a.size();
            const std::size_t fb_cnt = rb - axes_b.size();
            const std::span<const std::size_t> free_a(free_a_buf.data(), fa_cnt);
            const std::span<const std::size_t> free_b(free_b_buf.data(), fb_cnt);

            const bool disjoint = assume_noalias ||
                cnd_views_disjoint(A.data(), A.shape(), A.strides(),
                                   B.data(), B.shape(), B.strides(),
                                   C.data(), C.shape(), C.strides());

            // 1. Direct zero-copy GEMM lowering when operands are matricizable and disjoint.
            if (disjoint) {
                const ContractNdZeroCopyPlan zc = cnd_plan_zero_copy_gemm(
                    A.shape(), A.strides(), B.shape(), B.strides(), C.shape(), C.strides(),
                    axes_a, axes_b, free_a, free_b, m, n, k, opts.conj_a, opts.conj_b
                );
                if (zc.eligible) {
                    const std::size_t req_threads = gemm_resolve_max_threads(opts.max_threads);
                    const std::size_t zc_need_par =
                        cnd_zero_copy_gemm_scratch_need<T>(m, n, k, req_threads);
                    const std::size_t zc_need_ser =
                        (req_threads > 1) ? cnd_zero_copy_gemm_scratch_need<T>(m, n, k, 1) : zc_need_par;
                    if (zc_need_par != std::numeric_limits<std::size_t>::max() &&
                        scratch.size() >= zc_need_par) {
                        cnd_exec_gemm_noalias(
                            zc.op_a, zc.op_b, m, n, k,
                            alpha, A.data(), zc.lda, B.data(), zc.ldb,
                            beta, C.data(), zc.ldc,
                            scratch, req_threads
                        );
                        return;
                    }
                    if (zc_need_ser != std::numeric_limits<std::size_t>::max() &&
                        scratch.size() >= zc_need_ser) {
                        cnd_exec_gemm_noalias(
                            zc.op_a, zc.op_b, m, n, k,
                            alpha, A.data(), zc.lda, B.data(), zc.ldb,
                            beta, C.data(), zc.ldc,
                            scratch, 1
                        );
                        return;
                    }
                }
            }

            // 2. Safe packed GEMM lowering (aliasing-safe: packs A and B before writing C).
            const GemmBlockParams params = default_gemm_block_params<T>();
            const std::size_t req_threads = gemm_resolve_max_threads(opts.max_threads);
            const std::size_t gemm_need_par = gemm_scratch_size<T>(m, n, k, params, req_threads);
            ContractNdScratchLayout slayout_par{};
            const bool par_ok =
                cnd_compute_scratch_layout_checked(m, n, k, gemm_need_par, slayout_par) ==
                ContractNdCheckStatus::ok;
            if (par_ok && slayout_par.total_elems > 0 && scratch.size() >= slayout_par.total_elems) {
                contract_nd_gemm_with_scratch(
                    A.data(), A.shape(), A.strides(),
                    B.data(), B.shape(), B.strides(),
                    C.data(), C.shape(), C.strides(),
                    axes_a, axes_b, free_a, free_b,
                    m, n, k, alpha, beta, scratch,
                    req_threads, opts.conj_a, opts.conj_b
                );
                return;
            }
            if (req_threads > 1) {
                const std::size_t gemm_need_ser = gemm_scratch_size<T>(m, n, k, params, 1);
                ContractNdScratchLayout slayout_ser{};
                const bool ser_ok =
                    cnd_compute_scratch_layout_checked(m, n, k, gemm_need_ser, slayout_ser) ==
                    ContractNdCheckStatus::ok;
                if (ser_ok && slayout_ser.total_elems > 0 && scratch.size() >= slayout_ser.total_elems) {
                    contract_nd_gemm_with_scratch(
                        A.data(), A.shape(), A.strides(),
                        B.data(), B.shape(), B.strides(),
                        C.data(), C.shape(), C.strides(),
                        axes_a, axes_b, free_a, free_b,
                        m, n, k, alpha, beta, scratch,
                        1, opts.conj_a, opts.conj_b
                    );
                    return;
                }
            }

            // 3. Direct coalesced fallback (zero allocation; requires disjoint C).
#if !defined(KEISAN_NO_CHECKS)
            if (!assume_noalias && !disjoint) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd direct path requires non-overlapping C (provide scratch for aliasing)");
                return;
            }
#endif
            contract_nd_direct_zero_alloc(
                A.data(), A.shape(), A.strides(),
                B.data(), B.shape(), B.strides(),
                C.data(), C.shape(), C.strides(),
                axes_a, axes_b, free_a, free_b,
                m, n, k, alpha, beta, opts.conj_a, opts.conj_b
            );
        }

        template<typename T>
        [[nodiscard]] inline std::size_t contract_nd_effective_scratch_need(
            DynTensorView<const T> A,
            DynTensorView<const T> B,
            DynTensorView<T> C,
            std::span<const std::size_t> axes_a,
            std::span<const std::size_t> axes_b,
            bool assume_noalias,
            const ContractNdOptions& opts,
            bool allow_zero_for_small
        ) {
            const std::size_t ra = A.rank();
            const std::size_t rb = B.rank();
            if (ra <= kContractNdMaxStackRank && rb <= kContractNdMaxStackRank &&
                axes_a.size() == axes_b.size() && axes_a.size() <= ra && axes_b.size() <= rb &&
                (ra - axes_a.size()) + (rb - axes_b.size()) == C.rank()) {
                std::array<std::size_t, kContractNdMaxStackRank> free_a_buf{};
                std::array<std::size_t, kContractNdMaxStackRank> free_b_buf{};
                std::size_t fa_cnt = 0;
                for (std::size_t d = 0; d < ra; ++d) {
                    bool is_c = false;
                    for (std::size_t ax : axes_a) {
                        if (ax == d) {
                            is_c = true;
                            break;
                        }
                    }
                    if (!is_c) {
                        free_a_buf[fa_cnt++] = d;
                    }
                }
                std::size_t fb_cnt = 0;
                for (std::size_t d = 0; d < rb; ++d) {
                    bool is_c = false;
                    for (std::size_t ax : axes_b) {
                        if (ax == d) {
                            is_c = true;
                            break;
                        }
                    }
                    if (!is_c) {
                        free_b_buf[fb_cnt++] = d;
                    }
                }
                std::size_t m = 1, n = 1, k = 1;
                bool dim_ok = true;
                for (std::size_t i = 0; i < fa_cnt && dim_ok; ++i) {
                    dim_ok = cnd_checked_mul(m, A.shape()[free_a_buf[i]], m);
                }
                for (std::size_t i = 0; i < fb_cnt && dim_ok; ++i) {
                    dim_ok = cnd_checked_mul(n, B.shape()[free_b_buf[i]], n);
                }
                for (std::size_t i = 0; i < axes_a.size() && dim_ok; ++i) {
                    dim_ok = (axes_a[i] < ra && axes_b[i] < rb &&
                              A.shape()[axes_a[i]] == B.shape()[axes_b[i]] &&
                              cnd_checked_mul(k, A.shape()[axes_a[i]], k));
                }
                if (dim_ok) {
                    if (m == 0 || n == 0 || k == 0) {
                        return 0;
                    }
                    const bool disjoint = assume_noalias ||
                        cnd_views_disjoint(A.data(), A.shape(), A.strides(),
                                           B.data(), B.shape(), B.strides(),
                                           C.data(), C.shape(), C.strides());
                    if (disjoint) {
                        const ContractNdZeroCopyPlan zc = cnd_plan_zero_copy_gemm(
                            A.shape(), A.strides(), B.shape(), B.strides(), C.shape(), C.strides(),
                            axes_a, axes_b,
                            std::span<const std::size_t>(free_a_buf.data(), fa_cnt),
                            std::span<const std::size_t>(free_b_buf.data(), fb_cnt),
                            m, n, k, opts.conj_a, opts.conj_b
                        );
                        if (zc.eligible) {
                            std::size_t zc_need = std::numeric_limits<std::size_t>::max();
                            if (allow_zero_for_small) {
                                zc_need = cnd_zero_copy_gemm_scratch_need<T>(m, n, k, opts.max_threads);
                            } else {
                                const GemmBlockParams params = default_gemm_block_params<T>();
                                const std::size_t req_threads = gemm_resolve_max_threads(opts.max_threads);
                                GemmThreadScratchLayout tlayout{};
                                if (compute_gemm_thread_scratch_layout_checked(
                                        m, n, k, params.mr, params.nr, params.mc, params.kc, params.nc,
                                        req_threads, tlayout
                                    ) == GemmCheckStatus::ok) {
                                    zc_need = tlayout.total_elems;
                                }
                            }
                            if (zc_need != std::numeric_limits<std::size_t>::max()) {
                                return zc_need;
                            }
                        }
                    }
                }
            }
            const GemmBlockParams params = default_gemm_block_params<T>();
            const std::size_t req_threads = gemm_resolve_max_threads(opts.max_threads);
            std::size_t m = 1, n = 1, k = 1;
            for (std::size_t d = 0; d < ra; ++d) {
                bool is_c = false;
                for (std::size_t ax : axes_a) {
                    if (ax == d) {
                        is_c = true;
                        break;
                    }
                }
                if (is_c) {
                    if (mul_overflows(k, A.shape()[d], k)) {
                        return 0;
                    }
                } else {
                    if (mul_overflows(m, A.shape()[d], m)) {
                        return 0;
                    }
                }
            }
            for (std::size_t d = 0; d < rb; ++d) {
                bool is_c = false;
                for (std::size_t ax : axes_b) {
                    if (ax == d) {
                        is_c = true;
                        break;
                    }
                }
                if (!is_c) {
                    if (mul_overflows(n, B.shape()[d], n)) {
                        return 0;
                    }
                }
            }
            const std::size_t gemm_need = gemm_scratch_size<T>(m, n, k, params, req_threads);
            ContractNdScratchLayout slayout{};
            if (cnd_compute_scratch_layout_checked(m, n, k, gemm_need, slayout) !=
                ContractNdCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_nd scratch size overflow");
#endif
                return 0;
            }
            return slayout.total_elems;
        }

        template<typename T>
        inline void contract_nd_convenience_impl(
            DynTensorView<const T> A,
            DynTensorView<const T> B,
            DynTensorView<T> C,
            std::span<const std::size_t> axes_a,
            std::span<const std::size_t> axes_b,
            T alpha,
            T beta,
            bool assume_noalias,
            const ContractNdOptions& opts
        ) {
            constexpr std::size_t STACK_SCRATCH_CAP = 8192;
            const std::size_t need =
                contract_nd_effective_scratch_need(A, B, C, axes_a, axes_b, assume_noalias, opts, true);
            if (need == 0) {
                contract_nd_impl(A, B, C, axes_a, axes_b, alpha, beta, std::span<T>{}, assume_noalias, opts);
                return;
            }
            if (need <= STACK_SCRATCH_CAP) {
                alignas(64) T stack_buf[STACK_SCRATCH_CAP];
                contract_nd_impl(
                    A, B, C, axes_a, axes_b, alpha, beta,
                    std::span<T>(stack_buf, need), assume_noalias, opts
                );
                return;
            }
#if defined(KEISAN_STRICT_ZERO_MALLOC)
            contract_nd_impl(A, B, C, axes_a, axes_b, alpha, beta, std::span<T>{}, assume_noalias, opts);
#else
            std::unique_ptr<T[]> heap_buf(new (std::nothrow) T[need]);
            if (!heap_buf) {
                KEISAN_THROW_BAD_ALLOC("keisan: contract_nd scratch allocation failed");
                return;
            }
            contract_nd_impl(
                A, B, C, axes_a, axes_b, alpha, beta,
                std::span<T>(heap_buf.get(), need), assume_noalias, opts
            );
#endif
        }

        template<typename T>
        inline void contract_nd_arena_impl(
            DynTensorView<const T> A,
            DynTensorView<const T> B,
            DynTensorView<T> C,
            std::span<const std::size_t> axes_a,
            std::span<const std::size_t> axes_b,
            WorkspaceArena& arena,
            T alpha,
            T beta,
            bool assume_noalias,
            const ContractNdOptions& opts
        ) {
            const std::size_t need =
                contract_nd_effective_scratch_need(A, B, C, axes_a, axes_b, assume_noalias, opts, false);
            if (need == 0) {
                contract_nd_impl(A, B, C, axes_a, axes_b, alpha, beta, std::span<T>{}, assume_noalias, opts);
                return;
            }
            auto scope = arena.scope();
            std::span<T> scratch = arena.allocate<T>(need);
            if (scratch.size() < need) {
                return;
            }
            contract_nd_impl(A, B, C, axes_a, axes_b, alpha, beta, scratch, assume_noalias, opts);
        }

    } // namespace detail

    // Scratch elements required to lower an N-D tensor contraction onto cache-blocked GEMM
    // with up to max_threads worker threads (max_threads == 0 resolves to omp_get_max_threads()
    // when OpenMP is enabled, else 1). Conservative upper bound valid for both packed and
    // zero-copy paths.
    template<typename T>
    [[nodiscard]] inline std::size_t contract_nd_scratch_size(
        std::span<const std::size_t> shape_a,
        std::span<const std::size_t> shape_b,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        std::size_t max_threads
    ) {
        std::size_t m = 1;
        std::size_t n = 1;
        std::size_t k = 1;
        for (std::size_t d = 0; d < shape_a.size(); ++d) {
            bool is_c = false;
            for (std::size_t a : axes_a) {
                if (a == d) {
                    is_c = true;
                    break;
                }
            }
            if (is_c) {
                if (detail::mul_overflows(k, shape_a[d], k)) {
                    return 0;
                }
            } else {
                if (detail::mul_overflows(m, shape_a[d], m)) {
                    return 0;
                }
            }
        }
        for (std::size_t d = 0; d < shape_b.size(); ++d) {
            bool is_c = false;
            for (std::size_t b : axes_b) {
                if (b == d) {
                    is_c = true;
                    break;
                }
            }
            if (!is_c) {
                if (detail::mul_overflows(n, shape_b[d], n)) {
                    return 0;
                }
            }
        }
        const GemmBlockParams params = default_gemm_block_params<T>();
        const std::size_t gemm_need = gemm_scratch_size<T>(m, n, k, params, max_threads);
        detail::ContractNdScratchLayout slayout{};
        if (detail::cnd_compute_scratch_layout_checked(m, n, k, gemm_need, slayout) !=
            detail::ContractNdCheckStatus::ok) {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_nd scratch size overflow");
#endif
            return 0;
        }
        return slayout.total_elems;
    }

    // Single-thread scratch sizing overload (unchanged signature).
    template<typename T>
    [[nodiscard]] inline std::size_t contract_nd_scratch_size(
        std::span<const std::size_t> shape_a,
        std::span<const std::size_t> shape_b,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b
    ) {
        return contract_nd_scratch_size<T>(shape_a, shape_b, axes_a, axes_b, 1);
    }

    // General runtime-rank tensor contraction with explicit caller scratch span (zero-malloc):
    //   C[free_a..., free_b...] = alpha * sum_{axes_a == axes_b} A[...] * B[...] + beta * C[...]
    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        DynTensorView<T> C,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        T alpha,
        T beta,
        std::span<T> scratch
    ) {
        detail::contract_nd_impl(
            A, B, C, axes_a, axes_b, alpha, beta, scratch, false, ContractNdOptions{}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        DynTensorView<T> C,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        T alpha,
        T beta,
        std::span<T> scratch,
        std::size_t max_threads
    ) {
        detail::contract_nd_impl(
            A, B, C, axes_a, axes_b, alpha, beta, scratch, false, ContractNdOptions{max_threads, false, false}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        DynTensorView<T> C,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        T alpha,
        T beta,
        std::span<T> scratch,
        const ContractNdOptions& opts
    ) {
        detail::contract_nd_impl(A, B, C, axes_a, axes_b, alpha, beta, scratch, false, opts);
    }

    // Explicit noalias runtime-rank tensor contraction (skips runtime overlap check;
    // asserts disjointness via KEISAN_ASSERT_ND_NO_ALIAS in checked debug builds).
    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        NoAliasProxy<DynTensorView<T>> C_proxy,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        T alpha,
        T beta,
        std::span<T> scratch
    ) {
        detail::contract_nd_impl(
            A, B, C_proxy.target(), axes_a, axes_b, alpha, beta, scratch, true, ContractNdOptions{}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        NoAliasProxy<DynTensorView<T>> C_proxy,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        T alpha,
        T beta,
        std::span<T> scratch,
        std::size_t max_threads
    ) {
        detail::contract_nd_impl(
            A, B, C_proxy.target(), axes_a, axes_b, alpha, beta, scratch, true,
            ContractNdOptions{max_threads, false, false}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        NoAliasProxy<DynTensorView<T>> C_proxy,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        T alpha,
        T beta,
        std::span<T> scratch,
        const ContractNdOptions& opts
    ) {
        detail::contract_nd_impl(
            A, B, C_proxy.target(), axes_a, axes_b, alpha, beta, scratch, true, opts
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        NoAliasProxy<DynTensorView<T>> C_proxy,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        T alpha = T{1},
        T beta = T{0}
    ) {
        detail::contract_nd_convenience_impl(
            A, B, C_proxy.target(), axes_a, axes_b, alpha, beta, true, ContractNdOptions{}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        NoAliasProxy<DynTensorView<T>> C_proxy,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        WorkspaceArena& arena,
        T alpha = T{1},
        T beta = T{0}
    ) {
        detail::contract_nd_arena_impl(
            A, B, C_proxy.target(), axes_a, axes_b, arena, alpha, beta, true, ContractNdOptions{}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        NoAliasProxy<DynTensorView<T>> C_proxy,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        WorkspaceArena& arena,
        T alpha,
        T beta,
        std::size_t max_threads
    ) {
        detail::contract_nd_arena_impl(
            A, B, C_proxy.target(), axes_a, axes_b, arena, alpha, beta, true,
            ContractNdOptions{max_threads, false, false}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        NoAliasProxy<DynTensorView<T>> C_proxy,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        WorkspaceArena& arena,
        T alpha,
        T beta,
        const ContractNdOptions& opts
    ) {
        detail::contract_nd_arena_impl(
            A, B, C_proxy.target(), axes_a, axes_b, arena, alpha, beta, true, opts
        );
    }

    // Convenience runtime-rank tensor contraction (uses stack buffer when small,
    // WorkspaceArena overload for explicit zero-malloc control).
    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        DynTensorView<T> C,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        T alpha = T{1},
        T beta = T{0}
    ) {
        detail::contract_nd_convenience_impl(
            A, B, C, axes_a, axes_b, alpha, beta, false, ContractNdOptions{}
        );
    }

    // WorkspaceArena overload for runtime-rank tensor contraction.
    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        DynTensorView<T> C,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        WorkspaceArena& arena,
        T alpha = T{1},
        T beta = T{0}
    ) {
        detail::contract_nd_arena_impl(
            A, B, C, axes_a, axes_b, arena, alpha, beta, false, ContractNdOptions{}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        DynTensorView<T> C,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        WorkspaceArena& arena,
        T alpha,
        T beta,
        std::size_t max_threads
    ) {
        detail::contract_nd_arena_impl(
            A, B, C, axes_a, axes_b, arena, alpha, beta, false,
            ContractNdOptions{max_threads, false, false}
        );
    }

    template<typename T>
    inline void contract_nd(
        DynTensorView<const T> A,
        DynTensorView<const T> B,
        DynTensorView<T> C,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b,
        WorkspaceArena& arena,
        T alpha,
        T beta,
        const ContractNdOptions& opts
    ) {
        detail::contract_nd_arena_impl(
            A, B, C, axes_a, axes_b, arena, alpha, beta, false, opts
        );
    }

    // Compile-time rank TensorViewND contraction overloads (caller scratch / arena / convenience / options).
    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        TensorViewND<T, RC> C,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        T alpha,
        T beta,
        std::span<T> scratch
    ) {
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            DynTensorView<T>(C.data(), C.shape(), C.strides()),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            alpha, beta, scratch
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        TensorViewND<T, RC> C,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        T alpha,
        T beta,
        std::span<T> scratch,
        std::size_t max_threads
    ) {
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            DynTensorView<T>(C.data(), C.shape(), C.strides()),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            alpha, beta, scratch, max_threads
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        TensorViewND<T, RC> C,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        T alpha,
        T beta,
        std::span<T> scratch,
        const ContractNdOptions& opts
    ) {
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            DynTensorView<T>(C.data(), C.shape(), C.strides()),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            alpha, beta, scratch, opts
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        TensorViewND<T, RC> C,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        WorkspaceArena& arena,
        T alpha = T{1},
        T beta = T{0}
    ) {
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            DynTensorView<T>(C.data(), C.shape(), C.strides()),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            arena, alpha, beta
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        TensorViewND<T, RC> C,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        WorkspaceArena& arena,
        T alpha,
        T beta,
        std::size_t max_threads
    ) {
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            DynTensorView<T>(C.data(), C.shape(), C.strides()),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            arena, alpha, beta, max_threads
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        TensorViewND<T, RC> C,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        WorkspaceArena& arena,
        T alpha,
        T beta,
        const ContractNdOptions& opts
    ) {
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            DynTensorView<T>(C.data(), C.shape(), C.strides()),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            arena, alpha, beta, opts
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        TensorViewND<T, RC> C,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        T alpha = T{1},
        T beta = T{0}
    ) {
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            DynTensorView<T>(C.data(), C.shape(), C.strides()),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            alpha, beta
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        NoAliasProxy<TensorViewND<T, RC>> C_proxy,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        T alpha,
        T beta,
        std::span<T> scratch
    ) {
        const auto C = C_proxy.target();
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            noalias(DynTensorView<T>(C.data(), C.shape(), C.strides())),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            alpha, beta, scratch
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        NoAliasProxy<TensorViewND<T, RC>> C_proxy,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        T alpha,
        T beta,
        std::span<T> scratch,
        std::size_t max_threads
    ) {
        const auto C = C_proxy.target();
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            noalias(DynTensorView<T>(C.data(), C.shape(), C.strides())),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            alpha, beta, scratch, max_threads
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        NoAliasProxy<TensorViewND<T, RC>> C_proxy,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        T alpha,
        T beta,
        std::span<T> scratch,
        const ContractNdOptions& opts
    ) {
        const auto C = C_proxy.target();
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            noalias(DynTensorView<T>(C.data(), C.shape(), C.strides())),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            alpha, beta, scratch, opts
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        NoAliasProxy<TensorViewND<T, RC>> C_proxy,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        WorkspaceArena& arena,
        T alpha = T{1},
        T beta = T{0}
    ) {
        const auto C = C_proxy.target();
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            noalias(DynTensorView<T>(C.data(), C.shape(), C.strides())),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            arena, alpha, beta
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        NoAliasProxy<TensorViewND<T, RC>> C_proxy,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        WorkspaceArena& arena,
        T alpha,
        T beta,
        std::size_t max_threads
    ) {
        const auto C = C_proxy.target();
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            noalias(DynTensorView<T>(C.data(), C.shape(), C.strides())),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            arena, alpha, beta, max_threads
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        NoAliasProxy<TensorViewND<T, RC>> C_proxy,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        WorkspaceArena& arena,
        T alpha,
        T beta,
        const ContractNdOptions& opts
    ) {
        const auto C = C_proxy.target();
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            noalias(DynTensorView<T>(C.data(), C.shape(), C.strides())),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            arena, alpha, beta, opts
        );
    }

    template<typename T, std::size_t RA, std::size_t RB, std::size_t RC, std::size_t NC>
        requires (RA + RB == RC + 2 * NC)
    inline void contract_nd(
        TensorViewND<const T, RA> A,
        TensorViewND<const T, RB> B,
        NoAliasProxy<TensorViewND<T, RC>> C_proxy,
        const std::array<std::size_t, NC>& axes_a,
        const std::array<std::size_t, NC>& axes_b,
        T alpha = T{1},
        T beta = T{0}
    ) {
        const auto C = C_proxy.target();
        contract_nd(
            DynTensorView<const T>(A.data(), A.shape(), A.strides()),
            DynTensorView<const T>(B.data(), B.shape(), B.strides()),
            noalias(DynTensorView<T>(C.data(), C.shape(), C.strides())),
            std::span<const std::size_t>(axes_a),
            std::span<const std::size_t>(axes_b),
            alpha, beta
        );
    }

} // namespace keisan
