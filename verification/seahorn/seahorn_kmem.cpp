#include <cstddef>
#include <cstdint>
#include "keisan/kmem.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::size_t nd_size_t(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t offset = nd_size_t();
    const std::size_t capacity = nd_size_t();
    const std::size_t count = nd_size_t();
    const std::size_t elem_size = sizeof(double);

    const auto plan = keisan::detail::plan_arena_allocate(offset, capacity, count, elem_size, 64);

    if (plan.status == keisan::detail::ArenaAllocStatus::ok) {
        if (count == 0) {
            sassert(plan.aligned_offset == offset);
            sassert(plan.next_offset == offset);
        } else {
            sassert(plan.aligned_offset >= offset);
            sassert((plan.aligned_offset & 63ULL) == 0ULL);
            sassert(plan.next_offset <= capacity);
            sassert(plan.next_offset >= plan.aligned_offset);
            sassert(plan.next_offset - plan.aligned_offset == count * elem_size);
        }
    } else {
        sassert(plan.aligned_offset == offset);
        sassert(plan.next_offset == offset);
    }
#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
