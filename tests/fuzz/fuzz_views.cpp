#include "fuzz_common.hpp"
#include <keisan/keisan.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    FuzzedDataProvider fdp(data, size);

    try {
        if (fdp.ConsumeBool()) {
            // MatrixView<double>
            const std::size_t rows = fdp.ConsumeIntegralInRange<std::size_t>(0, 16);
            const std::size_t cols = fdp.ConsumeIntegralInRange<std::size_t>(0, 16);
            const std::size_t pad = fdp.ConsumeIntegralInRange<std::size_t>(0, 4);
            const std::size_t row_stride = cols + pad;
            std::vector<double> buf(rows * row_stride + 1, 1.0);

            keisan::MatrixView<double> mv(
                (rows == 0 || cols == 0) ? nullptr : buf.data(),
                rows, cols, row_stride);

            if (rows > 0 && cols > 0) {
                const std::size_t r = fdp.ConsumeIntegralInRange<std::size_t>(0, rows - 1);
                const std::size_t c = fdp.ConsumeIntegralInRange<std::size_t>(0, cols - 1);
                mv(r, c) = 42.0;
                if (buf[r * row_stride + c] != 42.0) {
                    fuzz_fail("MatrixView(r,c) did not write the expected row-major element");
                }
                auto row_sp = mv.row(r);
                auto col_sp = mv.col(c);
                (void)row_sp[c];
                (void)col_sp[r];
            }

            // Test subview (including possibly out-of-range to exercise validation)
            const std::size_t ro = fdp.ConsumeIntegralInRange<std::size_t>(0, rows + 2);
            const std::size_t co = fdp.ConsumeIntegralInRange<std::size_t>(0, cols + 2);
            const std::size_t nr = fdp.ConsumeIntegralInRange<std::size_t>(0, rows + 2);
            const std::size_t nc = fdp.ConsumeIntegralInRange<std::size_t>(0, cols + 2);
            auto sub = mv.subview(ro, co, nr, nc);
            if (nr > 0 && nc > 0) {
                // ro <= rows - nr, co <= cols - nc must hold if construction succeeded.
                sub(0, 0) = 123.0;
                if (buf[ro * row_stride + co] != 123.0) {
                    fuzz_fail("MatrixView subview(0,0) did not map to parent offset");
                }
            }

#if defined(KEISAN_HAS_STD_MDSPAN)
            auto md = sub.to_mdspan();
            keisan::MatrixView<double> roundtrip(md);
            (void)roundtrip.rows();
#else
            (void)sub.rows();
#endif
        } else {
            // TensorView3D<double>
            const std::size_t nx = fdp.ConsumeIntegralInRange<std::size_t>(0, 8);
            const std::size_t ny = fdp.ConsumeIntegralInRange<std::size_t>(0, 8);
            const std::size_t nz = fdp.ConsumeIntegralInRange<std::size_t>(0, 8);
            const std::size_t sy = nx + fdp.ConsumeIntegralInRange<std::size_t>(0, 2);
            const std::size_t min_sz = (std::max)(nx, ny * sy);
            const std::size_t sz = min_sz + fdp.ConsumeIntegralInRange<std::size_t>(0, 4);

            std::vector<double> buf(nz * sz + 1, 2.0);
            keisan::TensorView3D<double> tv(
                (nx == 0 || ny == 0 || nz == 0) ? nullptr : buf.data(),
                nx, ny, nz, sy, sz);

            if (nx > 0 && ny > 0 && nz > 0) {
                const std::size_t x = fdp.ConsumeIntegralInRange<std::size_t>(0, nx - 1);
                const std::size_t y = fdp.ConsumeIntegralInRange<std::size_t>(0, ny - 1);
                const std::size_t z = fdp.ConsumeIntegralInRange<std::size_t>(0, nz - 1);
                tv(x, y, z) = 7.0;
                if (buf[x + y * sy + z * sz] != 7.0) {
                    fuzz_fail("TensorView3D(x,y,z) did not write the expected X-fastest element");
                }
                auto slice = tv.slice_z(z);
                (void)slice(y, x);
            }

            const std::size_t xo = fdp.ConsumeIntegralInRange<std::size_t>(0, nx + 1);
            const std::size_t yo = fdp.ConsumeIntegralInRange<std::size_t>(0, ny + 1);
            const std::size_t zo = fdp.ConsumeIntegralInRange<std::size_t>(0, nz + 1);
            const std::size_t snx = fdp.ConsumeIntegralInRange<std::size_t>(0, nx + 1);
            const std::size_t sny = fdp.ConsumeIntegralInRange<std::size_t>(0, ny + 1);
            const std::size_t snz = fdp.ConsumeIntegralInRange<std::size_t>(0, nz + 1);
            auto sub = tv.subview(xo, yo, zo, snx, sny, snz);
            if (snx > 0 && sny > 0 && snz > 0) {
                sub(0, 0, 0) = 321.0;
                if (buf[xo + yo * sy + zo * sz] != 321.0) {
                    fuzz_fail("TensorView3D subview(0,0,0) did not map to parent offset");
                }
            }

#if defined(KEISAN_HAS_STD_MDSPAN)
            auto md = sub.to_mdspan();
            keisan::TensorView3D<double> roundtrip(md);
            (void)roundtrip.nx();
#else
            (void)sub.nx();
#endif
        }
    } catch (const std::exception&) {
        // Expected validation errors
    }

    return 0;
}
