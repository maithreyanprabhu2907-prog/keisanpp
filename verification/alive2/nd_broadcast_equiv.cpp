// Alive2 LLVM-IR equivalence target checking contiguous SIMD vs broadcast/strided
// scalar kernels for N-D TensorViewND lazy expressions (under -fno-fast-math -ffp-contract=off).
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "keisan/views.hpp"

namespace {

template<typename T, std::size_t Rank>
KEISAN_FORCE_INLINE constexpr keisan::detail::NDViewRef<T, Rank> make_ref(
    const T* data,
    const std::array<std::size_t, Rank>& shape,
    const std::array<std::ptrdiff_t, Rank>& strides,
    std::size_t numel
) noexcept {
    keisan::detail::NDViewRef<T, Rank> ref{};
    ref.data_ = data;
    ref.shape_ = shape;
    for (std::size_t d = 0; d < Rank; ++d) {
        ref.strides_[d] = (shape[d] == 1) ? std::ptrdiff_t{0} : strides[d];
    }
    ref.numel_ = numel;
    return ref;
}

} // namespace

// --- Contiguous 2x4 double add: scalar strided-offset loop vs flat SIMD loop (lane 3 & lane 7) ---
extern "C" double src_nd_contig_add_d2x4_lane3(
    double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
    double b0, double b1, double b2, double b3, double b4, double b5, double b6, double b7
) noexcept {
    const double a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const double b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    double dst[8] = {};
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            dst[r * 4 + c] = a[r * 4 + c] + b[r * 4 + c];
        }
    }
    return dst[3];
}

extern "C" double tgt_nd_contig_add_d2x4_lane3(
    double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
    double b0, double b1, double b2, double b3, double b4, double b5, double b6, double b7
) noexcept {
    const double a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const double b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    double dst[8] = {};
    const auto va = make_ref<double, 2>(a, {2, 4}, {4, 1}, 8);
    const auto vb = make_ref<double, 2>(b, {2, 4}, {4, 1}, 8);
    const keisan::detail::NDBinExpr<keisan::detail::OpAdd, decltype(va), decltype(vb)> expr(
        keisan::detail::OpAdd{}, va, vb
    );
    keisan::detail::assign_nd_flat_simd_loop<true, double, 2>(dst, 8, {2, 4}, expr);
    return dst[3];
}

extern "C" double src_nd_contig_add_d2x4_lane7(
    double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
    double b0, double b1, double b2, double b3, double b4, double b5, double b6, double b7
) noexcept {
    const double a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const double b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    double dst[8] = {};
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            dst[r * 4 + c] = a[r * 4 + c] + b[r * 4 + c];
        }
    }
    return dst[7];
}

extern "C" double tgt_nd_contig_add_d2x4_lane7(
    double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
    double b0, double b1, double b2, double b3, double b4, double b5, double b6, double b7
) noexcept {
    const double a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const double b[8] = {b0, b1, b2, b3, b4, b5, b6, b7};
    double dst[8] = {};
    const auto va = make_ref<double, 2>(a, {2, 4}, {4, 1}, 8);
    const auto vb = make_ref<double, 2>(b, {2, 4}, {4, 1}, 8);
    const keisan::detail::NDBinExpr<keisan::detail::OpAdd, decltype(va), decltype(vb)> expr(
        keisan::detail::OpAdd{}, va, vb
    );
    keisan::detail::assign_nd_flat_simd_loop<true, double, 2>(dst, 8, {2, 4}, expr);
    return dst[7];
}

// --- Contiguous tail handling (5 doubles = 1 AVX2 vec + 1 scalar tail) ---
extern "C" double src_nd_contig_tail_d5_lane4(
    double a0, double a1, double a2, double a3, double a4,
    double b0, double b1, double b2, double b3, double b4
) noexcept {
    const double a[5] = {a0, a1, a2, a3, a4};
    const double b[5] = {b0, b1, b2, b3, b4};
    double dst[5] = {};
    for (std::size_t i = 0; i < 5; ++i) {
        dst[i] = a[i] + b[i];
    }
    return dst[4];
}

extern "C" double tgt_nd_contig_tail_d5_lane4(
    double a0, double a1, double a2, double a3, double a4,
    double b0, double b1, double b2, double b3, double b4
) noexcept {
    const double a[5] = {a0, a1, a2, a3, a4};
    const double b[5] = {b0, b1, b2, b3, b4};
    double dst[5] = {};
    const auto va = make_ref<double, 1>(a, {5}, {1}, 5);
    const auto vb = make_ref<double, 1>(b, {5}, {1}, 5);
    const keisan::detail::NDBinExpr<keisan::detail::OpAdd, decltype(va), decltype(vb)> expr(
        keisan::detail::OpAdd{}, va, vb
    );
    keisan::detail::assign_nd_flat_simd_loop<true, double, 1>(dst, 5, {5}, expr);
    return dst[4];
}

// --- Row broadcast (2x4 + 4): scalar zero-stride loop vs inner-axis SIMD loop ---
extern "C" double src_nd_bcast_row_add_d2x4_lane6(
    double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
    double b0, double b1, double b2, double b3
) noexcept {
    const double a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const double b[4] = {b0, b1, b2, b3};
    double dst[8] = {};
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            dst[r * 4 + c] = a[r * 4 + c] + b[c];
        }
    }
    return dst[6];
}

extern "C" double tgt_nd_bcast_row_add_d2x4_lane6(
    double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
    double b0, double b1, double b2, double b3
) noexcept {
    const double a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const double b[4] = {b0, b1, b2, b3};
    double dst[8] = {};
    const auto va = make_ref<double, 2>(a, {2, 4}, {4, 1}, 8);
    const auto vb = make_ref<double, 1>(b, {4}, {1}, 4);
    const keisan::detail::NDBinExpr<keisan::detail::OpAdd, decltype(va), decltype(vb)> expr(
        keisan::detail::OpAdd{}, va, vb
    );
    for (std::size_t r = 0; r < 2; ++r) {
        const std::array<std::size_t, 2> outer{r, 0};
        keisan::detail::assign_nd_inner_simd_loop<true, double, 2>(dst + r * 4, 4, outer, expr);
    }
    return dst[6];
}

// --- Column broadcast (2x4 + 2x1): scalar zero-stride inner axis vs SIMD broadcast load ---
extern "C" double src_nd_bcast_col_add_d2x4_lane5(
    double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
    double c0, double c1
) noexcept {
    const double a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const double col[2] = {c0, c1};
    double dst[8] = {};
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            dst[r * 4 + c] = a[r * 4 + c] + col[r];
        }
    }
    return dst[5];
}

extern "C" double tgt_nd_bcast_col_add_d2x4_lane5(
    double a0, double a1, double a2, double a3, double a4, double a5, double a6, double a7,
    double c0, double c1
) noexcept {
    const double a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const double col[2] = {c0, c1};
    double dst[8] = {};
    const auto va = make_ref<double, 2>(a, {2, 4}, {4, 1}, 8);
    const auto vc = make_ref<double, 2>(col, {2, 1}, {1, 0}, 2);
    const keisan::detail::NDBinExpr<keisan::detail::OpAdd, decltype(va), decltype(vc)> expr(
        keisan::detail::OpAdd{}, va, vc
    );
    for (std::size_t r = 0; r < 2; ++r) {
        const std::array<std::size_t, 2> outer{r, 0};
        keisan::detail::assign_nd_inner_simd_loop<true, double, 2>(dst + r * 4, 4, outer, expr);
    }
    return dst[5];
}

// --- Ternary broadcast FMA (2x4 int64_t): scalar a*s+b vs inner-axis SIMD OpFma ---
extern "C" std::int64_t src_nd_bcast_fma_i64_2x4_lane6(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6, std::int64_t a7,
    std::int64_t s0, std::int64_t s1,
    std::int64_t b0, std::int64_t b1, std::int64_t b2, std::int64_t b3
) noexcept {
    const std::int64_t a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const std::int64_t s[2] = {s0, s1};
    const std::int64_t b[4] = {b0, b1, b2, b3};
    std::int64_t dst[8] = {};
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            dst[r * 4 + c] = a[r * 4 + c] * s[r] + b[c];
        }
    }
    return dst[6];
}

extern "C" std::int64_t tgt_nd_bcast_fma_i64_2x4_lane6(
    std::int64_t a0, std::int64_t a1, std::int64_t a2, std::int64_t a3,
    std::int64_t a4, std::int64_t a5, std::int64_t a6, std::int64_t a7,
    std::int64_t s0, std::int64_t s1,
    std::int64_t b0, std::int64_t b1, std::int64_t b2, std::int64_t b3
) noexcept {
    const std::int64_t a[8] = {a0, a1, a2, a3, a4, a5, a6, a7};
    const std::int64_t s[2] = {s0, s1};
    const std::int64_t b[4] = {b0, b1, b2, b3};
    std::int64_t dst[8] = {};
    const auto va = make_ref<std::int64_t, 2>(a, {2, 4}, {4, 1}, 8);
    const auto vs = make_ref<std::int64_t, 2>(s, {2, 1}, {1, 0}, 2);
    const auto vb = make_ref<std::int64_t, 1>(b, {4}, {1}, 4);
    const keisan::detail::NDTernaryExpr<keisan::detail::OpFma, decltype(va), decltype(vs), decltype(vb)> expr(
        keisan::detail::OpFma{}, va, vs, vb
    );
    for (std::size_t r = 0; r < 2; ++r) {
        const std::array<std::size_t, 2> outer{r, 0};
        keisan::detail::assign_nd_inner_simd_loop<true, std::int64_t, 2>(dst + r * 4, 4, outer, expr);
    }
    return dst[6];
}

// --- Negative-stride broadcast eval_at equivalence (int64_t 2x3 + reversed 3) ---
extern "C" std::int64_t src_nd_bcast_neg_stride_i64_lane2(
    std::int64_t a0, std::int64_t a1, std::int64_t a2,
    std::int64_t a3, std::int64_t a4, std::int64_t a5,
    std::int64_t b0, std::int64_t b1, std::int64_t b2
) noexcept {
    const std::int64_t a[6] = {a0, a1, a2, a3, a4, a5};
    const std::int64_t b[3] = {b0, b1, b2};
    return a[0 * 3 + 2] + b[2 - 2];
}

extern "C" std::int64_t tgt_nd_bcast_neg_stride_i64_lane2(
    std::int64_t a0, std::int64_t a1, std::int64_t a2,
    std::int64_t a3, std::int64_t a4, std::int64_t a5,
    std::int64_t b0, std::int64_t b1, std::int64_t b2
) noexcept {
    const std::int64_t a[6] = {a0, a1, a2, a3, a4, a5};
    const std::int64_t b[3] = {b0, b1, b2};
    const auto va = make_ref<std::int64_t, 2>(a, {2, 3}, {3, 1}, 6);
    const auto vb_rev = make_ref<std::int64_t, 1>(b + 2, {3}, {-1}, 3);
    const keisan::detail::NDBinExpr<keisan::detail::OpAdd, decltype(va), decltype(vb_rev)> expr(
        keisan::detail::OpAdd{}, va, vb_rev
    );
    return expr.at({0, 2});
}
