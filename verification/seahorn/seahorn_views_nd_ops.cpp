// Bounded-safety BMC harness (sea bpf --with-arith-overflow=true --bmc=opsem --bound=6,
// NOT unbounded CHC "Proved") for pure N-D view transform leaf kernels in views/checks.hpp:
//   - check_nd_axis
//   - check_nd_slice_axis (normal, empty slice, step == 0, out-of-range, overflow)
//   - check_nd_reverse_axis (positive/negative strides, PTRDIFF_MIN guard)
//   - check_nd_permutation (bounds + uniqueness for rank 3)
//   - compute_nd_offset_range_checked & compute_nd_byte_span_checked
//   - compute_nd_alias_range_checked (address underflow / overflow)
//   - check_nd_row_major_contiguous, check_nd_reshape, check_nd_squeeze_axis, check_nd_unsqueeze_axis
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "keisan/views/checks.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
std::ptrdiff_t nd_ptrdiff_t(void);
std::uintptr_t nd_uintptr_t(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();
    constexpr std::ptrdiff_t kMaxDiff = std::numeric_limits<std::ptrdiff_t>::max();
    constexpr std::size_t kMaxPos = static_cast<std::size_t>(kMaxDiff);
    constexpr std::size_t kMaxNeg = kMaxPos + 1;

    // 1. Axis bounds
    const std::size_t axis = nd_size_t();
    const std::size_t rank = nd_size_t();
    if (keisan::detail::check_nd_axis(axis, rank) == keisan::detail::ViewCheckStatus::ok) {
        sassert(axis < rank);
    }

    // 2. Permutation validity & uniqueness (rank 3)
    const std::size_t p0 = nd_size_t();
    const std::size_t p1 = nd_size_t();
    const std::size_t p2 = nd_size_t();
    const std::array<std::size_t, 3> perm3{p0, p1, p2};
    if (keisan::detail::check_nd_permutation(std::span<const std::size_t>(perm3), 3) ==
        keisan::detail::ViewCheckStatus::ok) {
        sassert(p0 < 3 && p1 < 3 && p2 < 3);
        sassert(p0 != p1 && p0 != p2 && p1 != p2);
    }

    // 3. Slice bounds & empty-slice non-advancing pointer offset
    const std::size_t ext = nd_size_t();
    const std::size_t start = nd_size_t();
    const std::size_t stop = nd_size_t();
    const std::size_t step = nd_size_t();
    const std::ptrdiff_t st = nd_ptrdiff_t();
    std::size_t out_count = 0;
    std::ptrdiff_t out_off = 0;
    std::ptrdiff_t out_st = 0;
    if (keisan::detail::check_nd_slice_axis(ext, start, stop, step, st, out_count, out_off, out_st) ==
        keisan::detail::ViewCheckStatus::ok) {
        sassert(step > 0);
        sassert(start <= stop && stop <= ext);
        if (start == stop) {
            sassert(out_count == 0);
            sassert(out_off == 0);
        } else {
            sassert(out_count > 0);
            sassert(out_count <= stop - start);
        }
    }

    // 4. Reverse axis safety (never negates PTRDIFF_MIN when extent > 1)
    std::ptrdiff_t rev_off = 0;
    std::ptrdiff_t rev_st = 0;
    if (keisan::detail::check_nd_reverse_axis(ext, st, rev_off, rev_st) ==
        keisan::detail::ViewCheckStatus::ok) {
        if (ext <= 1) {
            sassert(rev_off == 0);
            sassert(rev_st == st);
        } else {
            sassert(st != kMinDiff);
            sassert(rev_st == -st);
        }
    }

    // 5. Negative-stride offset range & conservative alias byte span (rank 2, constant shape {2, 2})
    const std::ptrdiff_t st0 = nd_ptrdiff_t();
    const std::ptrdiff_t st1 = nd_ptrdiff_t();
    const std::array<std::size_t, 2> sh2{2, 2};
    const std::array<std::ptrdiff_t, 2> str2{st0, st1};
    keisan::NDOffsetRange orng{};
    if (keisan::detail::compute_nd_offset_range_checked(
            std::span<const std::size_t>(sh2),
            std::span<const std::ptrdiff_t>(str2),
            orng
        ) == keisan::detail::ViewCheckStatus::ok) {
        sassert(orng.min_offset <= 0);
        sassert(orng.max_offset >= 0);
        if (st0 >= 0 && st1 >= 0) {
            sassert(static_cast<std::size_t>(st0) <= kMaxPos - static_cast<std::size_t>(st1));
            sassert(orng.min_offset == 0);
            sassert(orng.max_offset == st0 + st1);
        } else if (st0 < 0 && st1 < 0) {
            const std::size_t n0 = std::size_t{0} - static_cast<std::size_t>(st0);
            const std::size_t n1 = std::size_t{0} - static_cast<std::size_t>(st1);
            sassert(n0 <= kMaxNeg - n1);
            sassert(orng.max_offset == 0);
        }
    }

    keisan::NDByteSpan bspan{};
    if (keisan::detail::compute_nd_byte_span_checked(
            std::span<const std::size_t>(sh2),
            std::span<const std::ptrdiff_t>(str2),
            8,
            bspan
        ) == keisan::detail::ViewCheckStatus::ok) {
        sassert(bspan.min_byte_offset <= 0);
        sassert(bspan.span_bytes >= 8);
    }

    const std::uintptr_t base_addr = nd_uintptr_t();
    keisan::NDAliasRange arange{};
    if (keisan::detail::compute_nd_alias_range_checked(
            base_addr,
            std::span<const std::size_t>(sh2),
            std::span<const std::ptrdiff_t>(str2),
            8,
            arange
        ) == keisan::detail::ViewCheckStatus::ok) {
        sassert(base_addr != 0);
        sassert(arange.begin <= base_addr);
        sassert(arange.bytes <= std::numeric_limits<std::uintptr_t>::max() - arange.begin);
        sassert(arange.begin + arange.bytes > base_addr);
    }

    // 6. Squeeze / unsqueeze bounds (rank 2)
    const std::size_t sq_d0 = nd_size_t();
    const std::size_t sq_d1 = nd_size_t();
    const std::array<std::size_t, 2> sq_sh{sq_d0, sq_d1};
    if (keisan::detail::check_nd_squeeze_axis(std::span<const std::size_t>(sq_sh), axis) ==
        keisan::detail::ViewCheckStatus::ok) {
        sassert(axis < 2);
        sassert(sq_sh[axis] == 1);
    }
    if (keisan::detail::check_nd_unsqueeze_axis(2, axis) == keisan::detail::ViewCheckStatus::ok) {
        sassert(axis <= 2);
    }

    // 7. Row-major contiguity implies positive expected strides (rank 2, non-empty)
    const std::size_t cd0 = nd_size_t();
    const std::size_t cd1 = nd_size_t();
    if (cd0 > 1 && cd1 > 1) {
        const std::array<std::size_t, 2> csh{cd0, cd1};
        if (keisan::detail::check_nd_row_major_contiguous(
                std::span<const std::size_t>(csh),
                std::span<const std::ptrdiff_t>(str2)
            ) == keisan::detail::ViewCheckStatus::ok) {
            sassert(st1 == 1);
            sassert(st0 > 0 && static_cast<std::size_t>(st0) == cd1);
        }
    }

    // 8. Reshape checks: non-contiguous rejection, shape-mismatch rejection, element-count match, overflow rejection
    std::size_t reshape_numel = 0;
    const std::array<std::size_t, 1> rsh4{4};
    if (keisan::detail::check_nd_reshape(
            std::span<const std::size_t>(sh2),
            std::span<const std::ptrdiff_t>(str2),
            std::span<const std::size_t>(rsh4),
            reshape_numel
        ) == keisan::detail::ViewCheckStatus::ok) {
        sassert(reshape_numel == 4);
        sassert(st1 == 1 && st0 == 2);
    }

    const std::array<std::ptrdiff_t, 2> contig_str2{2, 1};
    const std::array<std::ptrdiff_t, 2> noncontig_str2{3, 1};
    sassert(keisan::detail::check_nd_reshape(
                std::span<const std::size_t>(sh2),
                std::span<const std::ptrdiff_t>(noncontig_str2),
                std::span<const std::size_t>(rsh4),
                reshape_numel
            ) == keisan::detail::ViewCheckStatus::not_contiguous);

    const std::size_t r_ext = nd_size_t();
    const std::array<std::size_t, 1> rsh_sym{r_ext};
    if (keisan::detail::check_nd_reshape(
            std::span<const std::size_t>(sh2),
            std::span<const std::ptrdiff_t>(contig_str2),
            std::span<const std::size_t>(rsh_sym),
            reshape_numel
        ) == keisan::detail::ViewCheckStatus::ok) {
        sassert(reshape_numel == 4);
        sassert(r_ext == 4);
    }

    const std::array<std::size_t, 2> rsh_mismatch{3, 2};
    sassert(keisan::detail::check_nd_reshape(
                std::span<const std::size_t>(sh2),
                std::span<const std::ptrdiff_t>(contig_str2),
                std::span<const std::size_t>(rsh_mismatch),
                reshape_numel
            ) == keisan::detail::ViewCheckStatus::shape_mismatch);

    const std::array<std::size_t, 2> rsh_ovf{std::numeric_limits<std::size_t>::max(), 2};
    sassert(keisan::detail::check_nd_reshape(
                std::span<const std::size_t>(sh2),
                std::span<const std::ptrdiff_t>(contig_str2),
                std::span<const std::size_t>(rsh_ovf),
                reshape_numel
            ) == keisan::detail::ViewCheckStatus::overflow);

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
