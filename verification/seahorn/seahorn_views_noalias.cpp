#include <array>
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
std::ptrdiff_t nd_ptrdiff(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    using keisan::detail::AliasPreconditionStatus;
    using keisan::detail::ViewSpanStatus;
    using keisan::detail::addr_ranges_overlap;
    using keisan::detail::check_disjoint_range;
    using keisan::detail::check_nd_views_disjoint;
    using keisan::detail::check_view_disjoint;
    using keisan::detail::view_byte_span_2d_checked;
    using keisan::detail::view_byte_span_3d_checked;
    using keisan::detail::view_byte_span_nd_checked;
    using keisan::detail::view_signed_byte_range_nd_checked;

    constexpr std::size_t kMaxSz = std::numeric_limits<std::size_t>::max();
    constexpr std::uintptr_t kMaxAddr = std::numeric_limits<std::uintptr_t>::max();

    const std::size_t sel =
#if defined(KEISAN_VIEWS_NOALIAS_CASE)
        KEISAN_VIEWS_NOALIAS_CASE;
#else
        nd_size();
#endif

    if (sel == 0) {
        // 1. 2D view byte-span overflow & zero-stride invariants
        const std::size_t r = nd_size();
        const std::size_t c = nd_size();
        const std::size_t rs = nd_size();
        std::size_t bytes2 = 0;
        const ViewSpanStatus st2 = view_byte_span_2d_checked(r, c, rs, sizeof(double), bytes2);
        if (r == 0 || c == 0) {
            sassert(st2 == ViewSpanStatus::ok && bytes2 == 0);
        } else if (st2 == ViewSpanStatus::ok) {
            sassert(bytes2 >= sizeof(double));
            if (r > 1) sassert(rs > 0);
        } else {
            sassert(st2 == ViewSpanStatus::overflow && bytes2 == kMaxSz);
        }
    } else if (sel == 1) {
        // 2. 3D view byte-span overflow & zero-stride invariants
        const std::size_t nx = nd_size();
        const std::size_t ny = nd_size();
        const std::size_t nz = nd_size();
        const std::size_t sy = nd_size();
        const std::size_t sz = nd_size();
        std::size_t bytes3 = 0;
        const ViewSpanStatus st3 = view_byte_span_3d_checked(nx, ny, nz, sy, sz, sizeof(double), bytes3);
        if (nx == 0 || ny == 0 || nz == 0) {
            sassert(st3 == ViewSpanStatus::ok && bytes3 == 0);
        } else if (st3 == ViewSpanStatus::ok) {
            sassert(bytes3 >= sizeof(double));
            if (ny > 1) sassert(sy > 0);
            if (nz > 1) sassert(sz > 0);
        } else {
            sassert(st3 == ViewSpanStatus::overflow && bytes3 == kMaxSz);
        }
    } else if (sel == 2) {
        // 3. N-D view byte-span (rank 2) including negative-stride conservative fallback
        const std::size_t d0 = nd_size();
        const std::size_t d1 = nd_size();
        const std::array<std::size_t, 2> nd_sh{d0, d1};
        const std::array<std::ptrdiff_t, 2> nd_st{nd_ptrdiff(), nd_ptrdiff()};
        std::size_t nd_bytes = 0;
        const ViewSpanStatus st_nd = view_byte_span_nd_checked(
            std::span<const std::size_t>(nd_sh),
            std::span<const std::ptrdiff_t>(nd_st),
            sizeof(double),
            nd_bytes
        );
        const bool any_zero = (d0 == 0 || d1 == 0);
        const bool any_active_neg = ((d0 > 1 && nd_st[0] < 0) || (d1 > 1 && nd_st[1] < 0));
        if (any_zero) {
            sassert(st_nd == ViewSpanStatus::ok && nd_bytes == 0);
        } else if (st_nd == ViewSpanStatus::negative_stride) {
            sassert(any_active_neg && nd_bytes == kMaxSz);
        } else if (st_nd == ViewSpanStatus::ok) {
            sassert(!any_active_neg && nd_bytes >= sizeof(double));
        } else {
            sassert(st_nd == ViewSpanStatus::overflow && nd_bytes == kMaxSz);
        }
    } else if (sel == 3) {
        // 4. Unified check_view_disjoint symmetry & negative-stride conservative fallback
        const std::uintptr_t a_beg = nd_uptr();
        const std::uintptr_t b_beg = nd_uptr();
        const std::size_t a_bytes = nd_size();
        const std::size_t b_bytes = nd_size();
        const std::size_t a_tag = nd_size();
        const std::size_t b_tag = nd_size();
        const ViewSpanStatus a_st = (a_tag == 0) ? ViewSpanStatus::ok
            : (a_tag == 1 ? ViewSpanStatus::negative_stride : ViewSpanStatus::overflow);
        const ViewSpanStatus b_st = (b_tag == 0) ? ViewSpanStatus::ok
            : (b_tag == 1 ? ViewSpanStatus::negative_stride : ViewSpanStatus::overflow);
        const AliasPreconditionStatus dj_ab = check_view_disjoint(a_beg, a_bytes, a_st, b_beg, b_bytes, b_st);
        const AliasPreconditionStatus dj_ba = check_view_disjoint(b_beg, b_bytes, b_st, a_beg, a_bytes, a_st);
        sassert(dj_ab == dj_ba);
        if (dj_ab == AliasPreconditionStatus::ok && a_beg != 0 && b_beg != 0 &&
            !(a_st == ViewSpanStatus::ok && a_bytes == 0) &&
            !(b_st == ViewSpanStatus::ok && b_bytes == 0)) {
            sassert(a_st == ViewSpanStatus::ok && b_st == ViewSpanStatus::ok);
            sassert(check_disjoint_range(a_beg, a_bytes, b_beg, b_bytes) == AliasPreconditionStatus::ok);
        }
        if (a_beg != 0 && b_beg != 0 &&
            !(b_st == ViewSpanStatus::ok && b_bytes == 0) &&
            a_st == ViewSpanStatus::negative_stride && b_st == ViewSpanStatus::ok) {
            sassert(dj_ab == AliasPreconditionStatus::overlap);
        }
    } else if (sel == 4) {
        // 5. Signed bounding range for N-D negative strides (symbolic base: underflow, overflow,
        // exact bounding span), including explicit PTRDIFF_MIN edge case.
        const std::uintptr_t base = nd_uptr();
        const std::size_t d0 = 4;
        const std::array<std::size_t, 2> sh_neg{2, d0};
        const std::array<std::ptrdiff_t, 2> st_neg{-5, -2};
        std::uintptr_t lo = 0;
        std::size_t span_bytes = 0;
        const AliasPreconditionStatus rng_st = view_signed_byte_range_nd_checked(
            base,
            std::span<const std::size_t>(sh_neg),
            std::span<const std::ptrdiff_t>(st_neg),
            sizeof(double),
            lo,
            span_bytes
        );
        if (rng_st == AliasPreconditionStatus::ok && base != 0) {
            sassert(lo <= base);
            sassert(span_bytes == (5u + 6u + 1u) * sizeof(double));
            sassert(static_cast<std::uintptr_t>(span_bytes) <= kMaxAddr - lo);
            sassert(base - lo == 11u * sizeof(double));
        } else if (base != 0) {
            sassert(rng_st == AliasPreconditionStatus::overflow);
            sassert(base < 11u * sizeof(double) ||
                    static_cast<std::uintptr_t>(12u * sizeof(double)) > kMaxAddr - (base - 11u * sizeof(double)));
        }
        const std::array<std::size_t, 1> sh_min{2};
        const std::array<std::ptrdiff_t, 1> st_min{std::numeric_limits<std::ptrdiff_t>::min()};
        std::uintptr_t lo_min = 0;
        std::size_t bytes_min = 0;
        sassert(view_signed_byte_range_nd_checked(
                    base, sh_min, st_min, sizeof(double), lo_min, bytes_min) ==
                ((base == 0) ? AliasPreconditionStatus::ok : AliasPreconditionStatus::overflow));
    } else {
        // 6. Exact reversed 1D view disjointness (symmetric & exact)
        const std::uintptr_t p1 = nd_uptr();
        const std::uintptr_t p2 = nd_uptr();
        __VERIFIER_assume(p1 >= 64 && p1 <= kMaxAddr - 64);
        __VERIFIER_assume(p2 >= 64 && p2 <= kMaxAddr - 64);
        const std::array<std::size_t, 1> sh1{4};
        const std::array<std::ptrdiff_t, 1> rev1{-1};
        const std::array<std::ptrdiff_t, 1> fwd1{1};
        const AliasPreconditionStatus nd_dj_12 = check_nd_views_disjoint(
            reinterpret_cast<const void*>(p1), sh1, rev1, sizeof(double),
            reinterpret_cast<const void*>(p2), sh1, fwd1, sizeof(double));
        const AliasPreconditionStatus nd_dj_21 = check_nd_views_disjoint(
            reinterpret_cast<const void*>(p2), sh1, fwd1, sizeof(double),
            reinterpret_cast<const void*>(p1), sh1, rev1, sizeof(double));
        sassert(nd_dj_12 == nd_dj_21);
        const std::uintptr_t r1_lo = p1 - 3u * sizeof(double);
        const std::uintptr_t r1_hi = p1 + sizeof(double);
        const std::uintptr_t r2_lo = p2;
        const std::uintptr_t r2_hi = p2 + 4u * sizeof(double);
        if (nd_dj_12 == AliasPreconditionStatus::ok) {
            sassert(!addr_ranges_overlap(r1_lo, r1_hi, r2_lo, r2_hi));
        } else {
            sassert(nd_dj_12 == AliasPreconditionStatus::overlap);
            sassert(addr_ranges_overlap(r1_lo, r1_hi, r2_lo, r2_hi));
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
