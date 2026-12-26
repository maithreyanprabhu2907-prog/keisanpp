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

    // 1. Rank match
    const std::size_t r1 = nd_size_t();
    const std::size_t r2 = nd_size_t();
    if (keisan::detail::check_nd_rank_match(r1, r2) == keisan::detail::ViewCheckStatus::ok) {
        sassert(r1 == r2);
    }

    // 2. Shape product overflow & exactness (rank 2)
    const std::size_t d0 = nd_size_t();
    const std::size_t d1 = nd_size_t();
    const std::array<std::size_t, 2> shape2{d0, d1};
    std::size_t numel = 0;
    if (keisan::detail::check_nd_shape(std::span<const std::size_t>(shape2), numel) ==
        keisan::detail::ViewCheckStatus::ok) {
        if (d0 != 0) {
            sassert(d1 <= std::numeric_limits<std::size_t>::max() / d0);
        }
        sassert(numel == d0 * d1);
    }

    // 3. Non-empty null pointer invariant
    const std::size_t ptr_flag = nd_size_t();
    const void* ptr = (ptr_flag == 0) ? nullptr : reinterpret_cast<const void*>(static_cast<std::uintptr_t>(0x1000));
    if (keisan::detail::check_nd_data_pointer(ptr, numel) == keisan::detail::ViewCheckStatus::ok) {
        sassert(numel == 0 || ptr != nullptr);
    }

    // 4. Arbitrary positive/negative stride span overflow check (rank 2)
    const std::ptrdiff_t st0 = nd_ptrdiff_t();
    const std::ptrdiff_t st1 = nd_ptrdiff_t();
    const std::array<std::ptrdiff_t, 2> strides2{st0, st1};
    if (keisan::detail::check_nd_strides(
            std::span<const std::size_t>(shape2),
            std::span<const std::ptrdiff_t>(strides2)
        ) == keisan::detail::ViewCheckStatus::ok) {
        if (d0 > 1 && d1 > 0) {
            std::size_t term0 = 0;
            if (st0 >= 0) {
                const std::size_t abs0 = static_cast<std::size_t>(st0);
                sassert(keisan::detail::checked_size_mul(d0 - 1, abs0, term0));
                sassert(term0 <= kMaxPos);
            } else {
                const std::size_t abs0 = std::size_t{0} - static_cast<std::size_t>(st0);
                sassert(keisan::detail::checked_size_mul(d0 - 1, abs0, term0));
                sassert(term0 <= kMaxNeg);
            }
        }
        if (d1 > 1 && d0 > 0) {
            std::size_t term1 = 0;
            if (st1 >= 0) {
                const std::size_t abs1 = static_cast<std::size_t>(st1);
                sassert(keisan::detail::checked_size_mul(d1 - 1, abs1, term1));
                sassert(term1 <= kMaxPos);
            } else {
                const std::size_t abs1 = std::size_t{0} - static_cast<std::size_t>(st1);
                sassert(keisan::detail::checked_size_mul(d1 - 1, abs1, term1));
                sassert(term1 <= kMaxNeg);
            }
        }
    }

    // 5. Checked linear offset computation (rank 2, positive and negative strides)
    const std::size_t i0 = nd_size_t();
    const std::size_t i1 = nd_size_t();
    const std::array<std::size_t, 2> idx2{i0, i1};
    std::ptrdiff_t out_off = 0;
    if (keisan::detail::compute_nd_linear_offset_checked(
            std::span<const std::size_t>(idx2),
            std::span<const std::ptrdiff_t>(strides2),
            out_off
        ) == keisan::detail::ViewCheckStatus::ok) {
        if (i0 == 1 && i1 == 1 && st0 >= 0 && st1 >= 0) {
            sassert(static_cast<std::size_t>(st0) <= kMaxPos - static_cast<std::size_t>(st1));
            sassert(out_off == st0 + st1);
        }
        if (i0 == 0 && i1 == 0) {
            sassert(out_off == 0);
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
