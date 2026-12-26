#include <cstddef>
#include <cstdint>

#include "keisan/views/self_adjoint_view.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
void __VERIFIER_assume(int);
std::size_t nd_size(void);
std::uint8_t nd_u8(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    using keisan::SelfAdjointIndex;
    using keisan::UpLo;
    using keisan::detail::SelfAdjointCheckStatus;
    using keisan::detail::check_self_adjoint_square;
    using keisan::detail::map_self_adjoint_index;

    // 1. Square-view validation leaf kernel
    const std::size_t rows = nd_size();
    const std::size_t cols = nd_size();
    const SelfAdjointCheckStatus sq_st = check_self_adjoint_square(rows, cols);
    if (sq_st == SelfAdjointCheckStatus::ok) {
        sassert(rows == cols);
    } else {
        sassert(sq_st == SelfAdjointCheckStatus::not_square);
        sassert(rows != cols);
    }

    // 2. Triangle-mirroring index bounds leaf kernel (both Lower and Upper)
    const std::size_t dim = nd_size();
    const std::size_t r = nd_size();
    const std::size_t c = nd_size();
    const UpLo mode = (nd_u8() & 1u) ? UpLo::Upper : UpLo::Lower;

    SelfAdjointIndex idx{};
    idx.row = 99;
    idx.col = 99;
    idx.mirrored = true;
    const SelfAdjointCheckStatus map_st = map_self_adjoint_index(mode, dim, r, c, idx);

    if (map_st == SelfAdjointCheckStatus::ok) {
        // Output indices are strictly in-bounds.
        sassert(r < dim && c < dim);
        sassert(idx.row < dim && idx.col < dim);

        // Reads stay strictly inside the referenced triangle (never opposite triangle).
        if (mode == UpLo::Lower) {
            sassert(idx.row >= idx.col);
            if (r >= c) {
                sassert(idx.row == r && idx.col == c && !idx.mirrored);
            } else {
                sassert(idx.row == c && idx.col == r && idx.mirrored);
                sassert(idx.row > idx.col);
            }
        } else {
            sassert(idx.row <= idx.col);
            if (r <= c) {
                sassert(idx.row == r && idx.col == c && !idx.mirrored);
            } else {
                sassert(idx.row == c && idx.col == r && idx.mirrored);
                sassert(idx.row < idx.col);
            }
        }

        // Diagonal entries are never mirrored.
        if (r == c) {
            sassert(idx.row == r && idx.col == c && !idx.mirrored);
        }

        // Involution: mapping the resolved stored index stays fixed and unmirrored.
        SelfAdjointIndex fixed{};
        const SelfAdjointCheckStatus fix_st = map_self_adjoint_index(mode, dim, idx.row, idx.col, fixed);
        sassert(fix_st == SelfAdjointCheckStatus::ok);
        sassert(fixed.row == idx.row && fixed.col == idx.col && !fixed.mirrored);
    } else {
        sassert(map_st == SelfAdjointCheckStatus::out_of_bounds);
        sassert(r >= dim || c >= dim);
        // Output remains untouched on error.
        sassert(idx.row == 99 && idx.col == 99 && idx.mirrored);
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
