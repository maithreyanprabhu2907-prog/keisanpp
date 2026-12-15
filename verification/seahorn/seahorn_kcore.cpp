#include <cstdint>
#include "keisan/kcore.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::uintptr_t nd_uptr(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::uintptr_t a_beg = nd_uptr();
    const std::uintptr_t a_end = nd_uptr();
    const std::uintptr_t b_beg = nd_uptr();
    const std::uintptr_t b_end = nd_uptr();
    __VERIFIER_assume(a_beg < a_end);
    __VERIFIER_assume(b_beg < b_end);

    const bool ab = keisan::detail::addr_ranges_overlap(a_beg, a_end, b_beg, b_end);
    const bool ba = keisan::detail::addr_ranges_overlap(b_beg, b_end, a_beg, a_end);
    sassert(ab == ba);
    sassert(keisan::detail::addr_ranges_overlap(a_beg, a_end, a_beg, a_end));
#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
