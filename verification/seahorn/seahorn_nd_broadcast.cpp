// Bounded-safety BMC harness (sea bpf --inline --with-arith-overflow=true --bmc=opsem --bound=6,
// NOT unbounded CHC "Proved") for pure N-D broadcast leaf kernels in views/checks.hpp:
//   - check_nd_broadcast_shape (rank 2->3, prepended & size-1 axes, rank-reduction rejection)
//   - compute_nd_broadcast_strides_checked (zero-stride for prepended & size-1 dims,
//     exact preservation of arbitrary positive/negative strides for matched dims)
//   - compute_nd_common_broadcast_shape_checked (NumPy max-extent rule & overflow check)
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
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t s0 = nd_size_t();
    const std::size_t s1 = nd_size_t();
    const std::size_t d0 = nd_size_t();
    const std::size_t d1 = nd_size_t();
    const std::size_t d2 = nd_size_t();
    const std::ptrdiff_t st0 = nd_ptrdiff_t();
    const std::ptrdiff_t st1 = nd_ptrdiff_t();

    // 1. Broadcast shape compatibility (symbolic rank 2 -> rank 3, prepended axis)
    const std::array<std::size_t, 2> src2{s0, s1};
    const std::array<std::size_t, 3> dst3{d0, d1, d2};
    if (keisan::detail::check_nd_broadcast_shape(
            std::span<const std::size_t>(src2),
            std::span<const std::size_t>(dst3)
        ) == keisan::detail::ViewCheckStatus::ok) {
        sassert(s0 == d1 || s0 == 1);
        sassert(s1 == d2 || s1 == 1);
    }

    // Rank reduction must be rejected
    sassert(
        keisan::detail::check_nd_broadcast_shape(
            std::span<const std::size_t>(dst3),
            std::span<const std::size_t>(src2)
        ) == keisan::detail::ViewCheckStatus::rank_mismatch
    );

    // 2. Zero-stride broadcast offset kernel (rank 2 -> rank 3, symbolic positive/negative strides)
    const std::array<std::size_t, 2> bs_src{2, 1};
    const std::array<std::size_t, 3> bs_dst{3, 2, 4};
    const std::array<std::ptrdiff_t, 2> src_st2{st0, st1};
    std::array<std::ptrdiff_t, 3> out_st3{};
    std::size_t out_numel = 0;
    if (keisan::detail::compute_nd_broadcast_strides_checked(
            std::span<const std::size_t>(bs_src),
            std::span<const std::ptrdiff_t>(src_st2),
            std::span<const std::size_t>(bs_dst),
            std::span<std::ptrdiff_t>(out_st3),
            out_numel
        ) == keisan::detail::ViewCheckStatus::ok) {
        // Prepended axis & size-1 source axis always get stride 0; matching axis preserves exact stride
        sassert(out_st3[0] == 0);
        sassert(out_st3[1] == st0);
        sassert(out_st3[2] == 0);
        sassert(out_numel == 24);
    }

    // 3. Common broadcast shape (symbolic rank 1 + rank 2, extent alignment + product bounds)
    const std::array<std::size_t, 1> src1{s1};
    const std::array<std::size_t, 2> dst2{d1, d2};
    std::array<std::size_t, 2> common2{};
    std::size_t common_numel = 0;
    if (keisan::detail::compute_nd_common_broadcast_shape_checked(
            std::span<const std::size_t>(src1),
            std::span<const std::size_t>(dst2),
            std::span<std::size_t>(common2),
            common_numel
        ) == keisan::detail::ViewCheckStatus::ok) {
        sassert(common2[0] == d1);
        sassert(s1 == d2 || s1 == 1 || d2 == 1);
        if (s1 == d2) {
            sassert(common2[1] == s1);
        } else if (s1 == 1) {
            sassert(common2[1] == d2);
        } else {
            sassert(common2[1] == s1);
        }
        if (common2[0] == 0 || common2[1] == 0) {
            sassert(common_numel == 0);
        } else if (common2[0] == 1) {
            sassert(common_numel == common2[1]);
        } else if (common2[1] == 1) {
            sassert(common_numel == common2[0]);
        }
    }

    // 4. Concrete overflow rejection in common broadcast shape
    constexpr std::size_t kBig = (std::numeric_limits<std::size_t>::max() / 2) + 2;
    const std::array<std::size_t, 2> ov_a{kBig, 1};
    const std::array<std::size_t, 2> ov_b{1, 2};
    std::array<std::size_t, 2> ov_out{};
    std::size_t ov_numel = 0;
    sassert(
        keisan::detail::compute_nd_common_broadcast_shape_checked(
            std::span<const std::size_t>(ov_a),
            std::span<const std::size_t>(ov_b),
            std::span<std::size_t>(ov_out),
            ov_numel
        ) == keisan::detail::ViewCheckStatus::overflow
    );

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}