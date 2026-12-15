#include <cstdint>
#include <span>
#include "keisan/kcore.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::uint8_t nd_u8(void);
std::uintptr_t nd_uptr(void);
std::size_t nd_size(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

static keisan::detail::OverlapKind nd_overlap_kind() {
    const std::uint8_t v = nd_u8();
    __VERIFIER_assume(v <= 2);
    return static_cast<keisan::detail::OverlapKind>(v);
}

int main() {
    using keisan::detail::OverlapKind;
    using keisan::detail::combine_overlap;
    using keisan::detail::addr_ranges_overlap;

    const OverlapKind a = nd_overlap_kind();
    const OverlapKind b = nd_overlap_kind();
    const OverlapKind c = nd_overlap_kind();

    // Commutativity
    sassert(combine_overlap(a, b) == combine_overlap(b, a));
    // Associativity
    sassert(combine_overlap(combine_overlap(a, b), c) == combine_overlap(a, combine_overlap(b, c)));
    // Idempotence
    sassert(combine_overlap(a, a) == a);
    // Identity (None) and Absorber (Partial)
    sassert(combine_overlap(OverlapKind::None, a) == a);
    sassert(combine_overlap(OverlapKind::Partial, a) == OverlapKind::Partial);
    // Order preservation: None < Exact < Partial
    if (a != OverlapKind::None) {
        sassert(combine_overlap(a, b) != OverlapKind::None);
    }

    // addr_ranges_overlap + classify_overlap consistency
    const std::uintptr_t p_beg = nd_uptr();
    const std::size_t n_elems = nd_size();
    __VERIFIER_assume(p_beg != 0 && n_elems > 0 && n_elems <= 1024);
    __VERIFIER_assume(p_beg <= UINTPTR_MAX - n_elems * sizeof(double));
    const std::uintptr_t p_end = p_beg + n_elems * sizeof(double);

    const std::uintptr_t d_beg = nd_uptr();
    const std::uintptr_t d_end = nd_uptr();
    __VERIFIER_assume(d_beg != 0 && d_beg < d_end);

    const std::size_t dst_stride = nd_size();
    __VERIFIER_assume(dst_stride >= 1 && dst_stride <= 8);

    const std::span<const double> src_span(reinterpret_cast<const double*>(p_beg), n_elems);
    const keisan::detail::VecRef<std::span<const double>> ref(src_span);
    const OverlapKind kind = keisan::detail::classify_overlap(
        ref,
        reinterpret_cast<const char*>(d_beg),
        reinterpret_cast<const char*>(d_end),
        sizeof(double),
        dst_stride
    );

    const bool overlaps = addr_ranges_overlap(p_beg, p_end, d_beg, d_end);
    if (!overlaps) {
        sassert(kind == OverlapKind::None);
    } else if (p_beg == d_beg && dst_stride == 1) {
        sassert(kind == OverlapKind::Exact);
    } else {
        sassert(kind == OverlapKind::Partial);
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
