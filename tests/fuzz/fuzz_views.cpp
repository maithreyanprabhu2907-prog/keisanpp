#include "fuzz_common.hpp"
#include <keisan/keisan.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    FuzzedDataProvider fdp(data, size);

    try {
        const int mode = fdp.ConsumeIntegralInRange<int>(0, 5);
        if (mode == 0) {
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
        } else if (mode == 1) {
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
        } else if (mode == 2) {
            // TensorViewND slicing, negative-stride reverse, permute, unsqueeze/squeeze, broadcast, noalias expr
            using namespace keisan::ops;
            const std::size_t d0 = fdp.ConsumeIntegralInRange<std::size_t>(1, 5);
            const std::size_t d1 = fdp.ConsumeIntegralInRange<std::size_t>(1, 5);
            const std::size_t d2 = fdp.ConsumeIntegralInRange<std::size_t>(1, 5);
            std::vector<double> src_buf(d0 * d1 * d2, 0.0);
            for (std::size_t i = 0; i < src_buf.size(); ++i) {
                src_buf[i] = static_cast<double>(i + 1);
            }
            keisan::TensorViewND<double, 3> src(src_buf.data(), {d0, d1, d2});

            const std::size_t axis = fdp.ConsumeIntegralInRange<std::size_t>(0, 2);
            const std::size_t start = fdp.ConsumeIntegralInRange<std::size_t>(0, src.extent(axis));
            const std::size_t stop = fdp.ConsumeIntegralInRange<std::size_t>(0, src.extent(axis));
            const std::size_t step = fdp.ConsumeIntegralInRange<std::size_t>(0, 3);
            auto sl = src.slice(axis, start, stop, step);
            auto rv = sl.reverse(axis);

            std::array<std::size_t, 3> perm{0, 1, 2};
            if (fdp.ConsumeBool()) std::swap(perm[0], perm[2]);
            if (fdp.ConsumeBool()) std::swap(perm[1], perm[2]);
            auto pm = rv.permute(perm);

            if (!pm.empty()) {
                const auto shape = pm.shape();
                std::vector<double> bias_buf(shape[2], 0.5);
                std::vector<double> dst_buf(pm.size(), 0.0);
                std::vector<double> ref_buf(pm.size(), 0.0);
                keisan::TensorViewND<const double, 1> bias(bias_buf.data(), {shape[2]});
                keisan::TensorViewND<double, 3> dst(dst_buf.data(), shape);
                keisan::TensorViewND<double, 3> ref(ref_buf.data(), shape);

                // Exercise broadcast + lazy N-D expression through both noalias and checked assign
                const auto expr = pm * 2.0 + bias;
                keisan::noalias(dst) <<= expr;
                keisan::assign(ref, expr);
                for (std::size_t i = 0; i < pm.size(); ++i) {
                    if (dst_buf[i] != ref_buf[i]) {
                        fuzz_fail("TensorViewND noalias assign diverged from checked assign");
                    }
                }

                // Exercise unsqueeze/squeeze roundtrip
                auto uq = bias.unsqueeze(0);
                auto sq = uq.squeeze(0);
                if (sq.extent(0) != shape[2] || sq(0) != bias(0)) {
                    fuzz_fail("TensorViewND unsqueeze/squeeze roundtrip mismatch");
                }

                // Also test DynTensorView direct assign with reverse
                std::vector<double> dyn_dst_buf(pm.size(), 0.0);
                std::array<std::size_t, 3> dyn_shape = shape;
                std::array<std::ptrdiff_t, 3> dyn_strides{
                    static_cast<std::ptrdiff_t>(shape[1] * shape[2]),
                    static_cast<std::ptrdiff_t>(shape[2]),
                    1
                };
                std::array<std::size_t, 3> rev_shape{};
                std::array<std::ptrdiff_t, 3> rev_strides{};
                keisan::DynTensorView<double> dyn_src(ref_buf.data(), dyn_shape, dyn_strides);
                keisan::DynTensorView<double> dyn_dst(dyn_dst_buf.data(), dyn_shape, dyn_strides);
                auto dyn_rev = dyn_src.reverse(
                    fdp.ConsumeIntegralInRange<std::size_t>(0, 2),
                    rev_shape, rev_strides
                );
                dyn_dst <<= dyn_rev;
                (void)dyn_dst_buf[0];

#if defined(KEISAN_HAS_STD_MDSPAN)
                if (sl.size() > 0) {
                    auto md = sl.to_mdspan();
                    auto rt = keisan::TensorViewND<double, 3>::from_mdspan(md);
                    if (rt.shape() != sl.shape()) {
                        fuzz_fail("TensorViewND std::mdspan roundtrip shape mismatch");
                    }
                }
#endif
            }
        } else if (mode == 3) {
            // DiagonalView: matvec, diagonal_solve status contract, scaling, to_dense
            const std::size_t n = fdp.ConsumeIntegralInRange<std::size_t>(0, 12);
            const std::size_t stride = fdp.ConsumeIntegralInRange<std::size_t>(1, 3);
            std::vector<double> diag_buf(n * stride + 1, 2.0);
            bool expect_singular = false;
            bool expect_non_finite = false;
            for (std::size_t i = 0; i < n; ++i) {
                const int kind = fdp.ConsumeIntegralInRange<int>(0, 7);
                if (kind == 0) {
                    diag_buf[i * stride] = 0.0;
                    expect_singular = true;
                } else if (kind == 1) {
                    diag_buf[i * stride] = std::numeric_limits<double>::quiet_NaN();
                    expect_non_finite = true;
                } else {
                    diag_buf[i * stride] = 1.0 + static_cast<double>(kind);
                }
            }
            keisan::DiagonalView<const double> D(n == 0 ? nullptr : diag_buf.data(), n, stride);
            std::vector<double> rhs(n, 3.0);
            std::vector<double> out(n, 42.0);
            const std::vector<double> sentinel = out;
            const auto st = keisan::diagonal_solve(D, std::span<const double>(rhs), std::span<double>(out));
            if (expect_non_finite) {
                if (st != keisan::StructuredSolveStatus::non_finite || out != sentinel) {
                    fuzz_fail("diagonal_solve non_finite contract violated");
                }
            } else if (expect_singular) {
                if (st != keisan::StructuredSolveStatus::singular || out != sentinel) {
                    fuzz_fail("diagonal_solve singular contract violated");
                }
            } else if (st != keisan::StructuredSolveStatus::ok) {
                fuzz_fail("diagonal_solve unexpectedly failed on valid diagonal");
            }
            if (n > 0) {
                std::vector<double> dense(n * n, -1.0);
                keisan::MatrixView<double> DM(dense.data(), n, n);
                keisan::to_dense(D, keisan::noalias(DM));
                if (dense[0] != diag_buf[0] && !expect_non_finite) {
                    fuzz_fail("DiagonalView to_dense mismatch");
                }
            }
        } else if (mode == 4) {
            // TriangularView: Lower/Upper/UnitLower/UnitUpper with poisoned opposite triangle
            // (and poisoned diagonal for UnitLower/UnitUpper).
            const std::size_t n = fdp.ConsumeIntegralInRange<std::size_t>(0, 8);
            const double poison = std::numeric_limits<double>::quiet_NaN();
            const int tri_mode = fdp.ConsumeIntegralInRange<int>(0, 3);
            const bool is_lower = (tri_mode == 0 || tri_mode == 2);
            const bool is_unit = (tri_mode == 2 || tri_mode == 3);
            std::vector<double> mat_buf(n * n, poison);
            std::vector<double> rhs(n, 1.0);
            std::vector<double> out(n, 99.0);
            std::vector<double> dense_buf(n * n, 0.0);
            bool has_zero = false;
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < n; ++c) {
                    if (r == c) {
                        if (!is_unit) {
                            const int kind = fdp.ConsumeIntegralInRange<int>(0, 6);
                            mat_buf[r * n + c] = (kind == 0) ? 0.0 : (2.0 + static_cast<double>(kind));
                            if (kind == 0) has_zero = true;
                        }
                    } else if ((is_lower && r > c) || (!is_lower && r < c)) {
                        mat_buf[r * n + c] = static_cast<double>(fdp.ConsumeIntegralInRange<int>(-2, 2)) * 0.25;
                    }
                }
            }
            keisan::MatrixView<const double> M(n == 0 ? nullptr : mat_buf.data(), n, n);
            keisan::MatrixView<double> DM(n == 0 ? nullptr : dense_buf.data(), n, n);
            const std::vector<double> sentinel = out;
            auto run_tri = [&](auto tri) {
                if (n > 0) keisan::to_dense(tri, keisan::noalias(DM));
                const auto st = keisan::triangular_solve(tri, std::span<const double>(rhs), std::span<double>(out));
                if (is_unit) {
                    if (st != keisan::StructuredSolveStatus::ok) {
                        fuzz_fail("TriangularView unit mode unexpectedly failed solve");
                    }
                } else if (has_zero && (st != keisan::StructuredSolveStatus::singular || out != sentinel)) {
                    fuzz_fail("TriangularView singular contract violated");
                }
                if (st != keisan::StructuredSolveStatus::ok && out != sentinel) {
                    fuzz_fail("TriangularView failed solve modified output");
                }
            };
            switch (tri_mode) {
                case 0:
                    run_tri(keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower>(M));
                    break;
                case 1:
                    run_tri(keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Upper>(M));
                    break;
                case 2:
                    run_tri(keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::UnitLower>(M));
                    break;
                default:
                    run_tri(keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::UnitUpper>(M));
                    break;
            }
            for (std::size_t r = 0; r < n; ++r) {
                if (is_unit && dense_buf[r * n + r] != 1.0) {
                    fuzz_fail("TriangularView unit diagonal not materialized as 1.0");
                }
                for (std::size_t c = 0; c < n; ++c) {
                    const double v = dense_buf[r * n + c];
                    if (!std::isfinite(v)) {
                        fuzz_fail("TriangularView to_dense leaked poisoned entry");
                    }
                    if (((is_lower && r < c) || (!is_lower && r > c)) && v != 0.0) {
                        fuzz_fail("TriangularView to_dense opposite triangle not zero");
                    }
                }
            }
        } else {
            // SelfAdjointView with poisoned opposite triangle (real symmetric and complex Hermitian)
            const std::size_t n = fdp.ConsumeIntegralInRange<std::size_t>(0, 8);
            const bool lower = fdp.ConsumeBool();
            const bool use_complex = fdp.ConsumeBool();
            if (!use_complex) {
                const double poison = std::numeric_limits<double>::quiet_NaN();
                std::vector<double> mat_buf(n * n, poison);
                for (std::size_t r = 0; r < n; ++r) {
                    for (std::size_t c = 0; c < n; ++c) {
                        if ((lower && r >= c) || (!lower && r <= c)) {
                            mat_buf[r * n + c] = static_cast<double>(fdp.ConsumeIntegralInRange<int>(-5, 5));
                        }
                    }
                }
                keisan::MatrixView<const double> M(n == 0 ? nullptr : mat_buf.data(), n, n);
                std::vector<double> x(n, 1.0);
                std::vector<double> y(n, 0.0);
                std::vector<double> dense_buf(n * n, 0.0);
                keisan::MatrixView<double> DM(n == 0 ? nullptr : dense_buf.data(), n, n);
                if (lower) {
                    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower, false> S(M);
                    if (n > 0) {
                        keisan::to_dense(S, keisan::noalias(DM));
                        keisan::matvec(S, std::span<const double>(x), keisan::noalias(y));
                    }
                } else {
                    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Upper, false> S(M);
                    if (n > 0) {
                        keisan::to_dense(S, keisan::noalias(DM));
                        keisan::matvec(S, std::span<const double>(x), keisan::noalias(y));
                    }
                }
                for (std::size_t r = 0; r < n; ++r) {
                    if (!std::isfinite(y[r])) {
                        fuzz_fail("SelfAdjointView matvec leaked poisoned opposite triangle");
                    }
                    for (std::size_t c = 0; c < n; ++c) {
                        if (!std::isfinite(dense_buf[r * n + c]) || dense_buf[r * n + c] != dense_buf[c * n + r]) {
                            fuzz_fail("SelfAdjointView to_dense symmetry or poison invariant violated");
                        }
                    }
                }
            } else {
                using cd = std::complex<double>;
                const cd poison(std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN());
                std::vector<cd> mat_buf(n * n, poison);
                for (std::size_t r = 0; r < n; ++r) {
                    for (std::size_t c = 0; c < n; ++c) {
                        if ((lower && r >= c) || (!lower && r <= c)) {
                            const double re = static_cast<double>(fdp.ConsumeIntegralInRange<int>(-5, 5));
                            const double im = (r == c)
                                ? static_cast<double>(fdp.ConsumeIntegralInRange<int>(1, 7))
                                : static_cast<double>(fdp.ConsumeIntegralInRange<int>(-5, 5));
                            mat_buf[r * n + c] = cd(re, im);
                        }
                    }
                }
                keisan::MatrixView<const cd> M(n == 0 ? nullptr : mat_buf.data(), n, n);
                std::vector<cd> x(n, cd(1.0, -0.5));
                std::vector<cd> y(n, cd(0.0, 0.0));
                std::vector<cd> dense_buf(n * n, cd(0.0, 0.0));
                keisan::MatrixView<cd> DM(n == 0 ? nullptr : dense_buf.data(), n, n);
                if (lower) {
                    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower, true> H(M);
                    if (n > 0) {
                        keisan::to_dense(H, keisan::noalias(DM));
                        keisan::matvec(H, std::span<const cd>(x), keisan::noalias(y));
                    }
                } else {
                    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Upper, true> H(M);
                    if (n > 0) {
                        keisan::to_dense(H, keisan::noalias(DM));
                        keisan::matvec(H, std::span<const cd>(x), keisan::noalias(y));
                    }
                }
                for (std::size_t r = 0; r < n; ++r) {
                    if (!std::isfinite(y[r].real()) || !std::isfinite(y[r].imag())) {
                        fuzz_fail("SelfAdjointView Hermitian matvec leaked poisoned opposite triangle");
                    }
                    if (dense_buf[r * n + r].imag() != 0.0) {
                        fuzz_fail("SelfAdjointView Hermitian to_dense did not project diagonal imag to zero");
                    }
                    for (std::size_t c = 0; c < n; ++c) {
                        const cd v = dense_buf[r * n + c];
                        const cd conj_t = std::conj(dense_buf[c * n + r]);
                        if (!std::isfinite(v.real()) || !std::isfinite(v.imag()) || v != conj_t) {
                            fuzz_fail("SelfAdjointView Hermitian to_dense invariant violated");
                        }
                    }
                }
            }
        }
    } catch (const std::exception&) {
        // Expected validation errors
    }

    return 0;
}
