#include <cstddef>
#include "keisan/views.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t rows = nd_size_t();
    const std::size_t cols = nd_size_t();
    const std::size_t rs = nd_size_t();
    const std::size_t cs = nd_size_t();

    const auto st_str = keisan::detail::check_matrix_mdspan_strides(rows, cols, rs, cs);
    if (st_str == keisan::detail::ViewCheckStatus::ok) {
        if (rows > 0 && cols > 0) {
            sassert(cs == 1);
        }
        if (rows > 1) {
            sassert(rs >= cols);
        }
    }

    const std::size_t r_off = nd_size_t();
    const std::size_t c_off = nd_size_t();
    const std::size_t sub_r = nd_size_t();
    const std::size_t sub_c = nd_size_t();
    const auto st_sub = keisan::detail::check_matrix_subview(rows, cols, r_off, c_off, sub_r, sub_c);
    if (st_sub == keisan::detail::ViewCheckStatus::ok) {
        sassert(r_off <= rows);
        sassert(sub_r <= rows - r_off);
        sassert(c_off <= cols);
        sassert(sub_c <= cols - c_off);
    }

    const std::size_t nx = nd_size_t();
    const std::size_t ny = nd_size_t();
    const std::size_t nz = nd_size_t();
    const std::size_t ox = nd_size_t();
    const std::size_t oy = nd_size_t();
    const std::size_t oz = nd_size_t();
    const std::size_t sx = nd_size_t();
    const std::size_t sy = nd_size_t();
    const std::size_t sz = nd_size_t();
    const auto st_t3sub = keisan::detail::check_tensor3d_subview(nx, ny, nz, ox, oy, oz, sx, sy, sz);
    if (st_t3sub == keisan::detail::ViewCheckStatus::ok) {
        sassert(ox <= nx && sx <= nx - ox);
        sassert(oy <= ny && sy <= ny - oy);
        sassert(oz <= nz && sz <= nz - oz);
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
