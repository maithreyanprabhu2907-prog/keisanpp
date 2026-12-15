#include <cstddef>
#include <limits>
#include "keisan/views.hpp"
#include "keisan/kcore.hpp"

extern "C" {
void __VERIFIER_error(void) __attribute__((noreturn));
std::size_t nd_size_t(void);
}

#define sassert(cond) do { if (!(cond)) __VERIFIER_error(); } while (0)

int main() {
    const std::size_t rows = nd_size_t();
    const std::size_t cols = nd_size_t();
    const std::size_t buf = nd_size_t();

    const auto st_span = keisan::detail::check_matrix_span_bounds(rows, cols, buf);
    if (st_span == keisan::detail::ViewCheckStatus::ok && rows > 0 && cols > 0) {
        sassert(rows <= std::numeric_limits<std::size_t>::max() / cols);
        sassert(rows * cols <= buf);
    }

    const std::size_t nx = nd_size_t();
    const std::size_t ny = nd_size_t();
    const std::size_t nz = nd_size_t();
    const auto st_t3 = keisan::detail::check_tensor3d_span_bounds(nx, ny, nz, buf);
    if (st_t3 == keisan::detail::ViewCheckStatus::ok && nx > 0 && ny > 0 && nz > 0) {
        sassert(nx <= std::numeric_limits<std::size_t>::max() / ny);
        sassert((nx * ny) <= std::numeric_limits<std::size_t>::max() / nz);
        sassert(nx * ny * nz <= buf);
    }

    std::size_t total = 0;
    if (keisan::detail::checked_tensor_elements(nx, ny, nz, total)) {
        if (nx > 0 && ny > 0 && nz > 0) {
            sassert(total == nx * ny * nz);
        } else {
            sassert(total == 0);
        }
    }

    const std::size_t sx = nd_size_t();
    const std::size_t sy = nd_size_t();
    const std::size_t sz = nd_size_t();
    const auto st_t3str = keisan::detail::check_tensor3d_mdspan_strides(nx, ny, nz, sx, sy, sz);
    if (st_t3str == keisan::detail::ViewCheckStatus::ok) {
        if (nx > 0 && ny > 0 && nz > 0) {
            sassert(sx == 1);
        }
        if (ny > 1) {
            sassert(sy >= nx);
        }
        if (ny > 0) {
            sassert(sy <= std::numeric_limits<std::size_t>::max() / ny);
        }
    }

#ifdef KEISAN_VACUITY_CHECK
    sassert(false);
#endif
    return 0;
}
