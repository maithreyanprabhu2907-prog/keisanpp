#pragma once

// keisan/tensor/contract_nd.hpp
// Arbitrary-rank strided tensor views (TensorViewND, DynTensorView) and
// general N-D tensor contraction engine lowered onto cache-blocked Level-3 GEMM.

#include "../gemm.hpp"
#include "../kmem.hpp"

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

    namespace detail {

        template<std::size_t N>
        [[nodiscard]] inline bool compute_contiguous_strides_checked(
            const std::array<std::size_t, N>& shape,
            std::array<std::ptrdiff_t, N>& out_strides,
            std::size_t& out_size
        ) noexcept {
            std::size_t total = 1;
            for (std::size_t i = 0; i < N; ++i) {
                if (mul_overflows(total, shape[i], total)) {
                    return false;
                }
            }
            out_size = total;
            std::size_t stride = 1;
            for (std::size_t ri = N; ri > 0; --ri) {
                const std::size_t idx = ri - 1;
                if (stride > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
                    return false;
                }
                out_strides[idx] = static_cast<std::ptrdiff_t>(stride);
                if (shape[idx] > 0) {
                    if (mul_overflows(stride, shape[idx], stride)) {
                        stride = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
                    }
                }
            }
            return true;
        }

        [[nodiscard]] inline bool compute_dyn_numel_checked(
            std::span<const std::size_t> shape,
            std::size_t& out_size
        ) noexcept {
            std::size_t total = 1;
            for (std::size_t d : shape) {
                if (mul_overflows(total, d, total)) {
                    return false;
                }
            }
            out_size = total;
            return true;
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
        // Returns max size_t if negative strides are present (conservative fallback).
        template<typename T>
        [[nodiscard]] inline std::size_t dyn_tensor_alias_bytes(
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) noexcept {
            std::size_t max_off = 0;
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if (shape[d] == 0) {
                    return 0;
                }
                if (strides[d] < 0) {
                    return std::numeric_limits<std::size_t>::max();
                }
                std::size_t term = 0;
                if (mul_overflows(shape[d] - 1, static_cast<std::size_t>(strides[d]), term) ||
                    add_overflows(max_off, term, max_off)) {
                    return std::numeric_limits<std::size_t>::max();
                }
            }
            std::size_t elems = 0;
            std::size_t bytes = 0;
            if (add_overflows(max_off, 1, elems) || mul_overflows(elems, sizeof(T), bytes)) {
                return std::numeric_limits<std::size_t>::max();
            }
            return bytes;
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
            constexpr std::size_t MAX_STACK_RANK = 32;
            const std::size_t rc = c_shape.size();
            if (rc <= MAX_STACK_RANK) {
                std::array<std::size_t, MAX_STACK_RANK> idx{};
                const std::span<std::size_t> idx_view(idx.data(), rc);
                for (std::size_t lin = 0; lin < c_numel; ++lin) {
                    unravel_index_row_major(lin, c_shape, idx_view);
                    const std::ptrdiff_t off = compute_linear_offset(idx_view, c_strides);
                    if (beta == T{0}) {
                        c_data[off] = T{0};
                    } else {
                        c_data[off] = beta * c_data[off];
                    }
                }
                return;
            }
            // High-rank fallback (> 32) using odometer iteration with zero allocation.
            std::size_t rem_numel = c_numel;
            std::ptrdiff_t off = 0;
            for (std::size_t i = 0; i < rem_numel; ++i) {
                std::size_t tmp = i;
                off = 0;
                for (std::size_t ri = rc; ri > 0; --ri) {
                    const std::size_t d = ri - 1;
                    const std::size_t coord = tmp % c_shape[d];
                    tmp /= c_shape[d];
                    off += static_cast<std::ptrdiff_t>(coord) * c_strides[d];
                }
                c_data[off] = (beta == T{0}) ? T{0} : (beta * c_data[off]);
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
        inline void pack_tensor_to_mat_mk(
            const T* data,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::span<const std::size_t> free_axes,
            std::span<const std::size_t> contract_axes,
            std::size_t m,
            std::size_t k,
            T* KEISAN_RESTRICT out_mk
        ) noexcept {
            constexpr std::size_t MAX_STACK = 32;
            const std::size_t rank = shape.size();
            const std::size_t nf = free_axes.size();
            const std::size_t nc = contract_axes.size();

            if (rank <= MAX_STACK) {
                for (std::size_t mi = 0; mi < m; ++mi) {
                    std::size_t tmp_m = mi;
                    std::ptrdiff_t base_off = 0;
                    for (std::size_t ri = nf; ri > 0; --ri) {
                        const std::size_t axis = free_axes[ri - 1];
                        const std::size_t ext = shape[axis];
                        const std::size_t c = tmp_m % ext;
                        tmp_m /= ext;
                        base_off += static_cast<std::ptrdiff_t>(c) * strides[axis];
                    }
                    T* dst_row = out_mk + mi * k;
                    for (std::size_t ki = 0; ki < k; ++ki) {
                        std::size_t tmp_k = ki;
                        std::ptrdiff_t k_off = 0;
                        for (std::size_t ri = nc; ri > 0; --ri) {
                            const std::size_t axis = contract_axes[ri - 1];
                            const std::size_t ext = shape[axis];
                            const std::size_t c = tmp_k % ext;
                            tmp_k /= ext;
                            k_off += static_cast<std::ptrdiff_t>(c) * strides[axis];
                        }
                        dst_row[ki] = data[base_off + k_off];
                    }
                }
                return;
            }
            for (std::size_t mi = 0; mi < m; ++mi) {
                std::size_t tmp_m = mi;
                std::ptrdiff_t base_off = 0;
                for (std::size_t ri = nf; ri > 0; --ri) {
                    const std::size_t axis = free_axes[ri - 1];
                    const std::size_t ext = shape[axis];
                    const std::size_t c = tmp_m % ext;
                    tmp_m /= ext;
                    base_off += static_cast<std::ptrdiff_t>(c) * strides[axis];
                }
                T* dst_row = out_mk + mi * k;
                for (std::size_t ki = 0; ki < k; ++ki) {
                    std::size_t tmp_k = ki;
                    std::ptrdiff_t k_off = 0;
                    for (std::size_t ri = nc; ri > 0; --ri) {
                        const std::size_t axis = contract_axes[ri - 1];
                        const std::size_t ext = shape[axis];
                        const std::size_t c = tmp_k % ext;
                        tmp_k /= ext;
                        k_off += static_cast<std::ptrdiff_t>(c) * strides[axis];
                    }
                    dst_row[ki] = data[base_off + k_off];
                }
            }
        }

        template<typename T>
        inline void pack_tensor_to_mat_kn(
            const T* data,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides,
            std::span<const std::size_t> contract_axes,
            std::span<const std::size_t> free_axes,
            std::size_t k,
            std::size_t n,
            T* KEISAN_RESTRICT out_kn
        ) noexcept {
            const std::size_t nc = contract_axes.size();
            const std::size_t nf = free_axes.size();
            for (std::size_t ki = 0; ki < k; ++ki) {
                std::size_t tmp_k = ki;
                std::ptrdiff_t base_off = 0;
                for (std::size_t ri = nc; ri > 0; --ri) {
                    const std::size_t axis = contract_axes[ri - 1];
                    const std::size_t ext = shape[axis];
                    const std::size_t c = tmp_k % ext;
                    tmp_k /= ext;
                    base_off += static_cast<std::ptrdiff_t>(c) * strides[axis];
                }
                T* dst_row = out_kn + ki * n;
                for (std::size_t ni = 0; ni < n; ++ni) {
                    std::size_t tmp_n = ni;
                    std::ptrdiff_t n_off = 0;
                    for (std::size_t ri = nf; ri > 0; --ri) {
                        const std::size_t axis = free_axes[ri - 1];
                        const std::size_t ext = shape[axis];
                        const std::size_t c = tmp_n % ext;
                        tmp_n /= ext;
                        n_off += static_cast<std::ptrdiff_t>(c) * strides[axis];
                    }
                    dst_row[ni] = data[base_off + n_off];
                }
            }
        }

        template<typename T>
        inline void contract_nd_direct_zero_alloc(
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
            T beta
        ) noexcept {
            const std::size_t fa = free_a.size();
            const std::size_t fb = free_b.size();
            const std::size_t nc = axes_a.size();
            (void)shape_c;

            for (std::size_t mi = 0; mi < m; ++mi) {
                std::size_t tmp_m = mi;
                std::ptrdiff_t off_a_base = 0;
                std::ptrdiff_t off_c_base = 0;
                for (std::size_t ri = fa; ri > 0; --ri) {
                    const std::size_t idx = ri - 1;
                    const std::size_t axis_a = free_a[idx];
                    const std::size_t ext = shape_a[axis_a];
                    const std::size_t coord = tmp_m % ext;
                    tmp_m /= ext;
                    off_a_base += static_cast<std::ptrdiff_t>(coord) * strides_a[axis_a];
                    off_c_base += static_cast<std::ptrdiff_t>(coord) * strides_c[idx];
                }
                for (std::size_t ni = 0; ni < n; ++ni) {
                    std::size_t tmp_n = ni;
                    std::ptrdiff_t off_b_base = 0;
                    std::ptrdiff_t off_c = off_c_base;
                    for (std::size_t ri = fb; ri > 0; --ri) {
                        const std::size_t idx = ri - 1;
                        const std::size_t axis_b = free_b[idx];
                        const std::size_t ext = shape_b[axis_b];
                        const std::size_t coord = tmp_n % ext;
                        tmp_n /= ext;
                        off_b_base += static_cast<std::ptrdiff_t>(coord) * strides_b[axis_b];
                        off_c += static_cast<std::ptrdiff_t>(coord) * strides_c[fa + idx];
                    }
                    T acc{0};
                    for (std::size_t ki = 0; ki < k; ++ki) {
                        std::size_t tmp_k = ki;
                        std::ptrdiff_t off_ka = 0;
                        std::ptrdiff_t off_kb = 0;
                        for (std::size_t ri = nc; ri > 0; --ri) {
                            const std::size_t idx = ri - 1;
                            const std::size_t axis_a = axes_a[idx];
                            const std::size_t axis_b = axes_b[idx];
                            const std::size_t ext = shape_a[axis_a];
                            const std::size_t coord = tmp_k % ext;
                            tmp_k /= ext;
                            off_ka += static_cast<std::ptrdiff_t>(coord) * strides_a[axis_a];
                            off_kb += static_cast<std::ptrdiff_t>(coord) * strides_b[axis_b];
                        }
                        acc = acc + a_data[off_a_base + off_ka] * b_data[off_b_base + off_kb];
                    }
                    c_data[off_c] = (beta == T{0})
                        ? (alpha * acc)
                        : (alpha * acc + beta * c_data[off_c]);
                }
            }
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
            std::span<T> scratch
        ) {
            const std::size_t mk = m * k;
            const std::size_t kn = k * n;
            const std::size_t mn = m * n;
            const GemmBlockParams params = default_gemm_block_params<T>();
            const std::size_t gemm_need = gemm_scratch_size<T>(m, n, k, params);
            const std::size_t need = mk + kn + mn + gemm_need;
            if (scratch.size() < need) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd scratch span too small");
#endif
                return;
            }
            T* mat_a = scratch.data();
            T* mat_b = mat_a + mk;
            T* mat_c = mat_b + kn;
            std::span<T> gemm_buf(mat_c + mn, gemm_need);

            pack_tensor_to_mat_mk(a_data, shape_a, strides_a, free_a, axes_a, m, k, mat_a);
            pack_tensor_to_mat_kn(b_data, shape_b, strides_b, axes_b, free_b, k, n, mat_b);

            gemm(
                Transpose::NoTrans, Transpose::NoTrans,
                m, n, k,
                alpha, mat_a, k,
                mat_b, n,
                T{0}, mat_c, n,
                gemm_buf, params
            );

            const std::size_t fa = free_a.size();
            const std::size_t fb = free_b.size();
            (void)shape_c;
            for (std::size_t mi = 0; mi < m; ++mi) {
                std::size_t tmp_m = mi;
                std::ptrdiff_t off_c_base = 0;
                for (std::size_t ri = fa; ri > 0; --ri) {
                    const std::size_t idx = ri - 1;
                    const std::size_t ext = shape_a[free_a[idx]];
                    const std::size_t coord = tmp_m % ext;
                    tmp_m /= ext;
                    off_c_base += static_cast<std::ptrdiff_t>(coord) * strides_c[idx];
                }
                const T* src_row = mat_c + mi * n;
                for (std::size_t ni = 0; ni < n; ++ni) {
                    std::size_t tmp_n = ni;
                    std::ptrdiff_t off_c = off_c_base;
                    for (std::size_t ri = fb; ri > 0; --ri) {
                        const std::size_t idx = ri - 1;
                        const std::size_t ext = shape_b[free_b[idx]];
                        const std::size_t coord = tmp_n % ext;
                        tmp_n /= ext;
                        off_c += static_cast<std::ptrdiff_t>(coord) * strides_c[fa + idx];
                    }
                    c_data[off_c] = (beta == T{0})
                        ? src_row[ni]
                        : (src_row[ni] + beta * c_data[off_c]);
                }
            }
        }

    } // namespace detail

    // Non-owning arbitrary-rank strided tensor view (compile-time Rank, zero heap allocation).
    template<typename T, std::size_t Rank>
    class TensorViewND {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        static constexpr std::size_t rank_v = Rank;

        constexpr TensorViewND() noexcept = default;

        TensorViewND(T* data, const std::array<std::size_t, Rank>& shape)
            : data_(data), shape_(shape) {
            if (!detail::compute_contiguous_strides_checked(shape_, strides_, numel_)) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorViewND shape overflow");
#endif
                numel_ = 0;
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            if (numel_ > 0 && data_ == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorViewND null data pointer");
                return;
            }
#endif
        }

        TensorViewND(
            T* data,
            const std::array<std::size_t, Rank>& shape,
            const std::array<std::ptrdiff_t, Rank>& strides
        ) : data_(data), shape_(shape), strides_(strides) {
            if (!detail::compute_dyn_numel_checked(shape_, numel_)) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: TensorViewND shape overflow");
#endif
                numel_ = 0;
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            if (numel_ > 0 && data_ == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: TensorViewND null data pointer");
                return;
            }
#endif
        }

        // Implicit const conversion (TensorViewND<T, Rank> -> TensorViewND<const T, Rank>).
        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr TensorViewND(const TensorViewND<U, Rank>& other) noexcept
            : data_(other.data()), shape_(other.shape()), strides_(other.strides()), numel_(other.size()) {}

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr const std::array<std::size_t, Rank>& shape() const noexcept { return shape_; }
        [[nodiscard]] constexpr const std::array<std::ptrdiff_t, Rank>& strides() const noexcept { return strides_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept { return numel_; }
        [[nodiscard]] static constexpr std::size_t rank() noexcept { return Rank; }
        [[nodiscard]] constexpr std::size_t extent(std::size_t axis) const noexcept { return shape_[axis]; }
        [[nodiscard]] constexpr std::ptrdiff_t stride(std::size_t axis) const noexcept { return strides_[axis]; }

        template<typename... Indices>
            requires (sizeof...(Indices) == Rank && (std::is_convertible_v<Indices, std::size_t> && ...))
        [[nodiscard]] KEISAN_FORCE_INLINE T& operator()(Indices... indices) const noexcept {
            const std::array<std::size_t, Rank> idx{static_cast<std::size_t>(indices)...};
            std::ptrdiff_t off = 0;
            for (std::size_t d = 0; d < Rank; ++d) {
                off += static_cast<std::ptrdiff_t>(idx[d]) * strides_[d];
            }
            return data_[off];
        }

    private:
        T* data_ = nullptr;
        std::array<std::size_t, Rank> shape_{};
        std::array<std::ptrdiff_t, Rank> strides_{};
        std::size_t numel_ = 0;
    };

    // Non-owning runtime-rank strided tensor view (zero heap allocation).
    template<typename T>
    class DynTensorView {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;

        constexpr DynTensorView() noexcept = default;

        DynTensorView(
            T* data,
            std::span<const std::size_t> shape,
            std::span<const std::ptrdiff_t> strides
        ) : data_(data), shape_(shape), strides_(strides) {
#if !defined(KEISAN_NO_CHECKS)
            if (shape.size() != strides.size()) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: DynTensorView shape/strides rank mismatch");
                return;
            }
#endif
            if (!detail::compute_dyn_numel_checked(shape_, numel_)) {
#if !defined(KEISAN_NO_CHECKS)
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: DynTensorView shape overflow");
#endif
                numel_ = 0;
                return;
            }
#if !defined(KEISAN_NO_CHECKS)
            if (numel_ > 0 && data_ == nullptr) {
                KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: DynTensorView null data pointer");
                return;
            }
#endif
        }

        template<typename U>
            requires (std::is_const_v<T> && std::is_same_v<std::remove_const_t<T>, U>)
        constexpr DynTensorView(const DynTensorView<U>& other) noexcept
            : data_(other.data()), shape_(other.shape()), strides_(other.strides()), numel_(other.size()) {}

        [[nodiscard]] constexpr T* data() const noexcept { return data_; }
        [[nodiscard]] constexpr std::span<const std::size_t> shape() const noexcept { return shape_; }
        [[nodiscard]] constexpr std::span<const std::ptrdiff_t> strides() const noexcept { return strides_; }
        [[nodiscard]] constexpr std::size_t size() const noexcept { return numel_; }
        [[nodiscard]] constexpr std::size_t rank() const noexcept { return shape_.size(); }

    private:
        T* data_ = nullptr;
        std::span<const std::size_t> shape_{};
        std::span<const std::ptrdiff_t> strides_{};
        std::size_t numel_ = 0;
    };

    // Scratch elements required to lower an N-D tensor contraction onto cache-blocked GEMM.
    template<typename T>
    [[nodiscard]] inline std::size_t contract_nd_scratch_size(
        std::span<const std::size_t> shape_a,
        std::span<const std::size_t> shape_b,
        std::span<const std::size_t> axes_a,
        std::span<const std::size_t> axes_b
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
        std::size_t mk = 0, kn = 0, mn = 0, tmp = 0, total = 0;
        const std::size_t gemm_need = gemm_scratch_size<T>(m, n, k);
        if (detail::mul_overflows(m, k, mk) ||
            detail::mul_overflows(k, n, kn) ||
            detail::mul_overflows(m, n, mn) ||
            detail::add_overflows(mk, kn, tmp) ||
            detail::add_overflows(tmp, mn, tmp) ||
            detail::add_overflows(tmp, gemm_need, total)) {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::length_error, "keisan: contract_nd scratch size overflow");
#endif
            return 0;
        }
        return total;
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
        constexpr std::size_t MAX_STACK_RANK = 32;
        const std::size_t ra = A.rank();
        const std::size_t rb = B.rank();
        if (ra > MAX_STACK_RANK || rb > MAX_STACK_RANK) {
#if !defined(KEISAN_NO_CHECKS)
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd rank exceeds stack axis limit (32)");
#endif
            return;
        }
        std::array<std::size_t, MAX_STACK_RANK> free_a_buf{};
        std::array<std::size_t, MAX_STACK_RANK> free_b_buf{};
        std::size_t m = 0, n = 0, k = 0;
        if (!detail::validate_and_plan_contract_nd(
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
            detail::contract_nd_scale_only(C.data(), C.shape(), C.strides(), C.size(), beta);
            return;
        }
        const std::size_t fa_cnt = ra - axes_a.size();
        const std::size_t fb_cnt = rb - axes_b.size();
        const std::span<const std::size_t> free_a(free_a_buf.data(), fa_cnt);
        const std::span<const std::size_t> free_b(free_b_buf.data(), fb_cnt);

        // Always lower through GEMM when scratch is large enough (also guarantees full aliasing safety
        // because A and B are packed before C is ever written!).
        const std::size_t need = contract_nd_scratch_size<T>(A.shape(), B.shape(), axes_a, axes_b);
        if (need > 0 && scratch.size() >= need) {
            detail::contract_nd_gemm_with_scratch(
                A.data(), A.shape(), A.strides(),
                B.data(), B.shape(), B.strides(),
                C.data(), C.shape(), C.strides(),
                axes_a, axes_b, free_a, free_b,
                m, n, k, alpha, beta, scratch
            );
            return;
        }

        // Direct fallback: verify no aliasing between C and A/B.
#if !defined(KEISAN_NO_CHECKS)
        const std::size_t a_bytes = detail::dyn_tensor_alias_bytes<T>(A.shape(), A.strides());
        const std::size_t b_bytes = detail::dyn_tensor_alias_bytes<T>(B.shape(), B.strides());
        const std::size_t c_bytes = detail::dyn_tensor_alias_bytes<T>(C.shape(), C.strides());
        if (detail::gemm_ranges_overlap(C.data(), c_bytes, A.data(), a_bytes) ||
            detail::gemm_ranges_overlap(C.data(), c_bytes, B.data(), b_bytes)) {
            KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: contract_nd direct path requires non-overlapping C (provide scratch for aliasing)");
            return;
        }
#endif
        detail::contract_nd_direct_zero_alloc(
            A.data(), A.shape(), A.strides(),
            B.data(), B.shape(), B.strides(),
            C.data(), C.shape(), C.strides(),
            axes_a, axes_b, free_a, free_b,
            m, n, k, alpha, beta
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
        constexpr std::size_t STACK_SCRATCH_CAP = 8192;
        const std::size_t need = contract_nd_scratch_size<T>(A.shape(), B.shape(), axes_a, axes_b);
        if (need <= STACK_SCRATCH_CAP) {
            alignas(64) T stack_buf[STACK_SCRATCH_CAP];
            contract_nd(A, B, C, axes_a, axes_b, alpha, beta, std::span<T>(stack_buf, need));
            return;
        }
#if defined(KEISAN_STRICT_ZERO_MALLOC)
        contract_nd(A, B, C, axes_a, axes_b, alpha, beta, std::span<T>{});
#else
        std::unique_ptr<T[]> heap_buf(new (std::nothrow) T[need]);
        if (!heap_buf) {
            KEISAN_THROW_BAD_ALLOC("keisan: contract_nd scratch allocation failed");
            return;
        }
        contract_nd(A, B, C, axes_a, axes_b, alpha, beta, std::span<T>(heap_buf.get(), need));
#endif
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
        const std::size_t need = contract_nd_scratch_size<T>(A.shape(), B.shape(), axes_a, axes_b);
        auto scope = arena.scope();
        std::span<T> scratch = arena.allocate<T>(need);
        if (scratch.size() < need) {
            return;
        }
        contract_nd(A, B, C, axes_a, axes_b, alpha, beta, scratch);
    }

    // Compile-time rank TensorViewND contraction overloads (caller scratch / arena / convenience).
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

} // namespace keisan
