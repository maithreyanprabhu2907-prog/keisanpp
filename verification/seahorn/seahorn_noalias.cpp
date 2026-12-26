#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

#include "keisan/kcore.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::uintptr_t nd_uptr(void);
std::size_t nd_size(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    using keisan::detail::AliasPreconditionStatus;
    using keisan::detail::OverlapKind;
    using keisan::detail::addr_ranges_overlap;
    using keisan::detail::check_disjoint_range;
    using keisan::detail::strided_span_byte_size_checked;

    const std::uintptr_t a_beg = nd_uptr();
    const std::size_t a_bytes = nd_size();
    const std::uintptr_t b_beg = nd_uptr();
    const std::size_t b_bytes = nd_size();

    // 1. Symmetry of the noalias disjointness precondition leaf kernel
    const AliasPreconditionStatus st_ab = check_disjoint_range(a_beg, a_bytes, b_beg, b_bytes);
    const AliasPreconditionStatus st_ba = check_disjoint_range(b_beg, b_bytes, a_beg, a_bytes);
    sassert(st_ab == st_ba);

    // 2. Soundness: ok implies either empty/null or strictly non-overflowing & disjoint
    constexpr auto kMaxAddr = std::numeric_limits<std::uintptr_t>::max();
    if (st_ab == AliasPreconditionStatus::ok) {
        if (a_beg != 0 && b_beg != 0 && a_bytes != 0 && b_bytes != 0) {
            sassert(a_bytes <= kMaxAddr - a_beg);
            sassert(b_bytes <= kMaxAddr - b_beg);
            sassert(!addr_ranges_overlap(a_beg, a_beg + a_bytes, b_beg, b_beg + b_bytes));
        }
    } else if (st_ab == AliasPreconditionStatus::overlap) {
        sassert(a_beg != 0 && b_beg != 0 && a_bytes != 0 && b_bytes != 0);
        sassert(a_bytes <= kMaxAddr - a_beg);
        sassert(b_bytes <= kMaxAddr - b_beg);
        sassert(addr_ranges_overlap(a_beg, a_beg + a_bytes, b_beg, b_beg + b_bytes));
    } else {
        sassert(st_ab == AliasPreconditionStatus::overflow);
        sassert(a_beg != 0 && b_beg != 0 && a_bytes != 0 && b_bytes != 0);
        sassert(a_bytes > kMaxAddr - a_beg || b_bytes > kMaxAddr - b_beg);
    }

    // 3. Checked strided span byte-size computation: no silent wraparound
    const std::size_t s_n = nd_size();
    const std::size_t s_stride = nd_size();
    std::size_t s_bytes = 0;
    if (strided_span_byte_size_checked(s_n, s_stride, sizeof(double), s_bytes)) {
        if (s_n == 0) {
            sassert(s_bytes == 0);
        } else if (s_stride == 0) {
            sassert(s_bytes == sizeof(double));
        } else {
            const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
            std::size_t span_off = 0;
            sassert(keisan::detail::checked_size_mul(s_n - 1, s_stride, span_off));
            sassert(span_off <= max_sz - 1);
            const std::size_t span_elems = span_off + 1;
            std::size_t chk_bytes = 0;
            sassert(keisan::detail::checked_size_mul(span_elems, sizeof(double), chk_bytes));
            sassert(s_bytes == chk_bytes);
        }
    }

    // 4. Agreement between check_disjoint_range and classify_overlap(VecRef)
    const std::uintptr_t p_beg = nd_uptr();
    const std::size_t n_elems = nd_size();
    __VERIFIER_assume(p_beg != 0 && n_elems > 0 && n_elems <= 1024);
    __VERIFIER_assume(p_beg <= kMaxAddr - n_elems * sizeof(double));
    const std::uintptr_t d_beg = nd_uptr();
    const std::size_t d_bytes = nd_size();
    __VERIFIER_assume(d_beg != 0 && d_bytes > 0 && d_bytes <= 8192);
    __VERIFIER_assume(d_beg <= kMaxAddr - d_bytes);

    if (check_disjoint_range(p_beg, n_elems * sizeof(double), d_beg, d_bytes) ==
        AliasPreconditionStatus::ok) {
        const std::span<const double> src_span(reinterpret_cast<const double*>(p_beg), n_elems);
        const keisan::detail::VecRef<std::span<const double>> ref(src_span);
        const OverlapKind kind = keisan::detail::classify_overlap(
            ref,
            reinterpret_cast<const char*>(d_beg),
            reinterpret_cast<const char*>(d_beg + d_bytes),
            sizeof(double),
            1
        );
        sassert(kind == OverlapKind::None);
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
