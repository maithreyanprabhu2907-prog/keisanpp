// Alive2 LLVM-IR equivalence harness for strided and negative-stride N-D linear-offset
// computation (compute_nd_linear_offset) vs independent reference indexing.
// Covers:
//   - Rank 2 general signed strides (positive, negative, zero, mixed-sign; fully symbolic 64-bit)
//   - Rank 3 general signed strides (fully symbolic 64-bit)
//   - Rank 2 reverse axis 0 indexing (symbolic 64-bit indices & strides, fixed extent 4)
//   - Rank 2 transpose indexing (permute {1, 0}; fully symbolic 64-bit)
//   - Rank 3 stepped slice + reverse along axis 1 (symbolic 64-bit indices & strides, fixed slice params)
#include <array>
#include <cstddef>
#include <cstdint>
#include "keisan/views/checks.hpp"

// --- Rank 2 arbitrary signed strides (two's-complement exact) ---
extern "C" std::ptrdiff_t src_strided_offset_rank2(
    std::size_t i0, std::size_t i1,
    std::ptrdiff_t s0, std::ptrdiff_t s1
) noexcept {
    const std::size_t t0 = i0 * static_cast<std::size_t>(s0);
    const std::size_t t1 = i1 * static_cast<std::size_t>(s1);
    return static_cast<std::ptrdiff_t>(t0 + t1);
}

extern "C" std::ptrdiff_t tgt_strided_offset_rank2(
    std::size_t i0, std::size_t i1,
    std::ptrdiff_t s0, std::ptrdiff_t s1
) noexcept {
    const std::array<std::ptrdiff_t, 2> strides{s0, s1};
    return keisan::detail::compute_nd_linear_offset<2>({i0, i1}, strides);
}

// --- Rank 3 arbitrary signed strides ---
extern "C" std::ptrdiff_t src_strided_offset_rank3(
    std::size_t i0, std::size_t i1, std::size_t i2,
    std::ptrdiff_t s0, std::ptrdiff_t s1, std::ptrdiff_t s2
) noexcept {
    const std::size_t t0 = i0 * static_cast<std::size_t>(s0);
    const std::size_t t1 = i1 * static_cast<std::size_t>(s1);
    const std::size_t t2 = i2 * static_cast<std::size_t>(s2);
    return static_cast<std::ptrdiff_t>(t0 + t1 + t2);
}

extern "C" std::ptrdiff_t tgt_strided_offset_rank3(
    std::size_t i0, std::size_t i1, std::size_t i2,
    std::ptrdiff_t s0, std::ptrdiff_t s1, std::ptrdiff_t s2
) noexcept {
    const std::array<std::ptrdiff_t, 3> strides{s0, s1, s2};
    return keisan::detail::compute_nd_linear_offset<3>({i0, i1, i2}, strides);
}

// --- Rank 2 reverse axis 0 (negative stride; extent d0 = 4, symbolic 64-bit indices & strides) ---
extern "C" std::ptrdiff_t src_reversed_axis0_offset_rank2(
    std::size_t i0, std::size_t i1,
    std::ptrdiff_t s0, std::ptrdiff_t s1
) noexcept {
    constexpr std::size_t d0 = 4;
    const std::size_t rev_i0 = (d0 - 1) - i0;
    return static_cast<std::ptrdiff_t>(
        rev_i0 * static_cast<std::size_t>(s0) + i1 * static_cast<std::size_t>(s1)
    );
}

extern "C" std::ptrdiff_t tgt_reversed_axis0_offset_rank2(
    std::size_t i0, std::size_t i1,
    std::ptrdiff_t s0, std::ptrdiff_t s1
) noexcept {
    constexpr std::size_t d0 = 4;
    const std::size_t base_off = (d0 - 1) * static_cast<std::size_t>(s0);
    const std::ptrdiff_t neg_s0 = static_cast<std::ptrdiff_t>(std::size_t{0} - static_cast<std::size_t>(s0));
    const std::ptrdiff_t rel = keisan::detail::compute_nd_linear_offset<2>({i0, i1}, {neg_s0, s1});
    return static_cast<std::ptrdiff_t>(base_off + static_cast<std::size_t>(rel));
}

// --- Rank 2 transpose (permute {1, 0}) ---
extern "C" std::ptrdiff_t src_transpose_offset_rank2(
    std::size_t i0, std::size_t i1,
    std::ptrdiff_t s0, std::ptrdiff_t s1
) noexcept {
    return keisan::detail::compute_nd_linear_offset<2>({i1, i0}, {s0, s1});
}

extern "C" std::ptrdiff_t tgt_transpose_offset_rank2(
    std::size_t i0, std::size_t i1,
    std::ptrdiff_t s0, std::ptrdiff_t s1
) noexcept {
    return keisan::detail::compute_nd_linear_offset<2>({i0, i1}, {s1, s0});
}

// --- Rank 3 stepped slice + reverse along axis 1 (start=1, step=2, count=3; symbolic i0,i1,i2,s0,s2) ---
extern "C" std::ptrdiff_t src_slice_reverse_offset_rank3(
    std::size_t i0, std::size_t i1, std::size_t i2,
    std::ptrdiff_t s0, std::ptrdiff_t s2
) noexcept {
    constexpr std::size_t start1 = 1;
    constexpr std::size_t step1 = 2;
    constexpr std::size_t count1 = 3;
    constexpr std::ptrdiff_t s1 = 4;
    const std::size_t orig_i1 = start1 + ((count1 - 1) - i1) * step1;
    return static_cast<std::ptrdiff_t>(
        i0 * static_cast<std::size_t>(s0) +
        orig_i1 * static_cast<std::size_t>(s1) +
        i2 * static_cast<std::size_t>(s2)
    );
}

extern "C" std::ptrdiff_t tgt_slice_reverse_offset_rank3(
    std::size_t i0, std::size_t i1, std::size_t i2,
    std::ptrdiff_t s0, std::ptrdiff_t s2
) noexcept {
    constexpr std::size_t start1 = 1;
    constexpr std::size_t step1 = 2;
    constexpr std::size_t count1 = 3;
    constexpr std::ptrdiff_t s1 = 4;
    const std::size_t s1_u = static_cast<std::size_t>(s1);
    const std::size_t sl_base = start1 * s1_u;
    const std::size_t sl_stride = step1 * s1_u;
    const std::size_t rev_base = sl_base + (count1 - 1) * sl_stride;
    const std::ptrdiff_t neg_sl_stride = static_cast<std::ptrdiff_t>(std::size_t{0} - sl_stride);
    const std::ptrdiff_t rel = keisan::detail::compute_nd_linear_offset<3>(
        {i0, i1, i2}, {s0, neg_sl_stride, s2}
    );
    return static_cast<std::ptrdiff_t>(rev_base + static_cast<std::size_t>(rel));
}
