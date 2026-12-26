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
    constexpr std::size_t kMaxPos = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    constexpr std::size_t kMaxNeg = kMaxPos + 1;
    constexpr std::ptrdiff_t kMinDiff = std::numeric_limits<std::ptrdiff_t>::min();

    const std::ptrdiff_t st0 = nd_ptrdiff_t();
    const std::ptrdiff_t st1 = nd_ptrdiff_t();
    const std::array<std::ptrdiff_t, 2> strides2{st0, st1};

    // 1. Combined positive-sum and negative-sum bound in check_nd_strides (rank 2).
    // Constant {2, 2} shape eliminates nonlinear bvmul/bvudiv so Z3 verifies
    // pos_sum <= kMaxPos and neg_sum <= kMaxNeg directly.
    const std::array<std::size_t, 2> unit_shape2{2, 2};
    if (keisan::detail::check_nd_strides(
            std::span<const std::size_t>(unit_shape2),
            std::span<const std::ptrdiff_t>(strides2)
        ) == keisan::detail::ViewCheckStatus::ok) {
        if (st0 >= 0 && st1 >= 0) {
            sassert(static_cast<std::size_t>(st0) <= kMaxPos - static_cast<std::size_t>(st1));
        } else if (st0 < 0 && st1 < 0) {
            const std::size_t n0 = std::size_t{0} - static_cast<std::size_t>(st0);
            const std::size_t n1 = std::size_t{0} - static_cast<std::size_t>(st1);
            sassert(n0 <= kMaxNeg - n1);
        }
    }

    // 2. Checked linear offset computation (rank 2: zero, positive, negative, and mixed-sign strides)
    const std::size_t i0 = nd_size_t();
    const std::size_t i1 = nd_size_t();
    const std::array<std::size_t, 2> idx2{i0, i1};
    std::ptrdiff_t out_off = 0;
    if (keisan::detail::compute_nd_linear_offset_checked(
            std::span<const std::size_t>(idx2),
            std::span<const std::ptrdiff_t>(strides2),
            out_off
        ) == keisan::detail::ViewCheckStatus::ok) {
        if (i0 == 0 && i1 == 0) {
            sassert(out_off == 0);
        } else if (i0 == 1 && i1 == 0 && st0 < 0) {
            sassert(out_off == st0);
        } else if (i0 == 1 && i1 == 1) {
            std::size_t pos = 0;
            std::size_t neg = 0;
            if (st0 >= 0) {
                pos += static_cast<std::size_t>(st0);
            } else {
                neg += std::size_t{0} - static_cast<std::size_t>(st0);
            }
            if (st1 >= 0) {
                const std::size_t a1 = static_cast<std::size_t>(st1);
                sassert(pos <= std::numeric_limits<std::size_t>::max() - a1);
                pos += a1;
            } else {
                const std::size_t a1 = std::size_t{0} - static_cast<std::size_t>(st1);
                sassert(neg <= std::numeric_limits<std::size_t>::max() - a1);
                neg += a1;
            }
            if (pos >= neg) {
                const std::size_t mag = pos - neg;
                sassert(mag <= kMaxPos);
                sassert(out_off == static_cast<std::ptrdiff_t>(mag));
            } else {
                const std::size_t mag = neg - pos;
                sassert(mag <= kMaxNeg);
                sassert(out_off == (mag == kMaxNeg ? kMinDiff : -static_cast<std::ptrdiff_t>(mag)));
            }
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
