#include "fuzz_common.hpp"
#include <keisan/keisan.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <span>
#include <vector>

namespace {

template <std::size_t N>
void fuzz_batched_soa(FuzzedDataProvider& fdp) {
    const std::size_t batch = fdp.ConsumeIntegralInRange<std::size_t>(1, 8);
    std::vector<double> A(N * N * batch, 0.0);
    std::vector<double> b(N * batch, 0.0);
    std::vector<double> x(N * batch, 0.0);

    for (std::size_t i = 0; i < A.size() && fdp.remaining_bytes() > 0; ++i) {
        A[i] = fdp.ConsumeFloatingPointInRange<double>(-10.0, 10.0);
    }
    for (std::size_t i = 0; i < b.size() && fdp.remaining_bytes() > 0; ++i) {
        b[i] = fdp.ConsumeFloatingPointInRange<double>(-10.0, 10.0);
    }

    keisan::SoaBatchView<const double, N * N> Av(std::span<const double>(A), batch);
    keisan::SoaBatchView<const double, N> bv(std::span<const double>(b), batch);
    keisan::SoaBatchView<double, N> xv(std::span<double>(x), batch);

    using Ws = keisan::SoaLuWorkspace<N, double, std::size_t>;
    const std::size_t req = Ws::required_bytes(batch);
    std::vector<std::uint64_t> backing((req + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t), 0);
    std::span<std::byte> arena(reinterpret_cast<std::byte*>(backing.data()), req);

    Ws ws(arena, batch);
    auto lu_res = keisan::try_lu_factor_batched_soa<N, double, std::size_t>(Av, ws);
    if (lu_res.ok) {
        keisan::lu_solve_batched_soa<N, double, std::size_t>(ws, bv, xv);
    }

    // Also test direct try_solve_batched_soa
    std::vector<double> A_copy = A;
    keisan::SoaBatchView<double, N * N> Av_mut(std::span<double>(A_copy), batch);
    auto solve_res = keisan::try_solve_batched_soa<N, double>(Av_mut, bv, xv);
    (void)solve_res;
}

void fuzz_colored_scatter_add(FuzzedDataProvider& fdp) {
    const std::size_t dst_len = fdp.ConsumeIntegralInRange<std::size_t>(1, 32);
    const std::size_t count = fdp.ConsumeIntegralInRange<std::size_t>(0, 48);
    const std::size_t max_threads = fdp.ConsumeIntegralInRange<std::size_t>(1, 3);
    std::vector<std::size_t> indices(count, 0);
    std::vector<double> vals(count, 1.0);
    for (std::size_t i = 0; i < count; ++i) {
        indices[i] = fdp.ConsumeIntegralInRange<std::size_t>(0, dst_len - 1);
        if (fdp.remaining_bytes() > 0) {
            vals[i] = fdp.ConsumeFloatingPointInRange<double>(-5.0, 5.0);
        }
    }
    std::vector<std::size_t> ordered(count, 0);
    std::vector<std::size_t> offsets(count + 1, 0);
    const std::size_t ws_elems = keisan::matrix_free::color_entities_exact_scratch_size(count, dst_len, count);
    std::vector<std::size_t> ws(ws_elems, 0);
    std::size_t ncols = 0;
    const auto st = keisan::matrix_free::try_color_entities_exact(
        count, dst_len,
        [&](std::size_t e, auto&& emit) { emit(indices[e]); },
        std::span<std::size_t>(ordered), std::span<std::size_t>(offsets),
        std::span<std::size_t>(ws), ncols
    );
    if (st != keisan::matrix_free::MatrixFreeStatus::ok) {
        return;
    }
    const keisan::matrix_free::ColorPartitionView cview{
        std::span<const std::size_t>(offsets.data(), ncols + 1),
        std::span<const std::size_t>(ordered)
    };
    std::vector<double> out_c(dst_len, 0.0);
    std::vector<double> out_s(dst_len, 0.0);
    keisan::scatter_add(std::span<double>(out_c), std::span<const double>(vals),
                        std::span<const std::size_t>(indices), cview, max_threads);
    keisan::scatter_add(std::span<double>(out_s), std::span<const double>(vals),
                        std::span<const std::size_t>(indices));
    for (std::size_t i = 0; i < dst_len; ++i) {
        if (std::isfinite(out_c[i]) && std::isfinite(out_s[i]) &&
            std::abs(out_c[i] - out_s[i]) > 1e-10 * (1.0 + std::abs(out_s[i]))) {
            fuzz_fail("colored scatter_add diverged from serial scatter_add");
        }
    }
}

void fuzz_batched_soa_runtime(FuzzedDataProvider& fdp) {
    const bool large_n = fdp.ConsumeBool();
    const std::size_t n = large_n ? fdp.ConsumeIntegralInRange<std::size_t>(33, 38)
                                  : fdp.ConsumeIntegralInRange<std::size_t>(1, 12);
    const std::size_t batch = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
    std::vector<double> mat(n * n * batch, 0.0);
    std::vector<double> rhs(n * batch, 1.0);
    std::vector<double> sol(n * batch, -9.0);
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t r = 0; r < n; ++r) {
            mat[(r * n + r) * batch + b] = static_cast<double>(n) + 2.0;
        }
    }
    const bool inject_singular = fdp.ConsumeBool();
    const bool inject_nan = fdp.ConsumeBool();
    if (inject_singular) {
        const std::size_t bad = fdp.ConsumeIntegralInRange<std::size_t>(0, batch - 1);
        mat[bad] = 0.0;
    }
    if (inject_nan) {
        const std::size_t bad = fdp.ConsumeIntegralInRange<std::size_t>(0, batch - 1);
        mat[bad] = std::numeric_limits<double>::quiet_NaN();
    }

    keisan::SoaDynamicBatchView<const double> mv(mat.data(), n * n, batch);
    keisan::SoaDynamicBatchView<const double> rv(rhs.data(), n, batch);
    keisan::SoaDynamicBatchView<double> sv(sol.data(), n, batch);

    const std::size_t ws_bytes = keisan::SoaDynamicLuWorkspace<double>::required_bytes(n, batch);
    std::vector<std::byte> ws_buf(ws_bytes);
    keisan::SoaDynamicLuWorkspace<double> ws(ws_buf, n, batch);

    std::vector<std::byte> fac_sc(keisan::batched_soa_lu_factor_scratch_size<double>(n));
    std::vector<std::byte> lsol_sc(keisan::batched_soa_lu_solve_scratch_size<double>(n));
    std::vector<std::byte> dir_sc(keisan::batched_soa_solve_scratch_size<double>(n));

    const auto f_res = keisan::try_lu_factor_batched_soa<double>(mv, ws, fac_sc);
    if (f_res.ok) {
        const auto s_res = keisan::try_lu_solve_batched_soa<double>(ws, rv, sv, lsol_sc);
        (void)s_res;
    }
    const auto d_res = keisan::try_solve_batched_soa<double>(n, mv, rv, sv, dir_sc);
    (void)d_res;
}

void fuzz_gemm(FuzzedDataProvider& fdp) {
    const std::size_t m = fdp.ConsumeIntegralInRange<std::size_t>(0, 20);
    const std::size_t n = fdp.ConsumeIntegralInRange<std::size_t>(0, 20);
    const std::size_t k = fdp.ConsumeIntegralInRange<std::size_t>(0, 20);
    const bool use_complex = fdp.ConsumeBool();
    const bool trans_a = fdp.ConsumeBool();
    const bool trans_b = fdp.ConsumeBool();
    const std::size_t threads = fdp.ConsumeIntegralInRange<std::size_t>(1, 3);

    if (use_complex) {
        using C = std::complex<double>;
        const auto op_a = trans_a ? keisan::Transpose::ConjTrans : keisan::Transpose::NoTrans;
        const auto op_b = trans_b ? keisan::Transpose::Trans : keisan::Transpose::NoTrans;
        const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? m : k;
        const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? k : m;
        const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? k : n;
        const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? n : k;
        std::vector<C> A(std::max<std::size_t>(1, a_rows * a_cols), {0.25, -0.1});
        std::vector<C> B(std::max<std::size_t>(1, b_rows * b_cols), {0.5, 0.2});
        std::vector<C> C_out(std::max<std::size_t>(1, m * n), {0.1, -0.2});
        const auto params = keisan::default_gemm_block_params<C>();
        const std::size_t need = keisan::gemm_scratch_size<C>(m, n, k, params, threads);
        std::vector<C> scratch(need);
        keisan::gemm(
            op_a, op_b, m, n, k, C{1.0, 0.25},
            A.data(), std::max<std::size_t>(1, a_cols),
            B.data(), std::max<std::size_t>(1, b_cols),
            C{0.5, -0.25}, C_out.data(), std::max<std::size_t>(1, n),
            std::span<C>(scratch), params, threads
        );
    } else {
        const auto op_a = trans_a ? keisan::Transpose::Trans : keisan::Transpose::NoTrans;
        const auto op_b = trans_b ? keisan::Transpose::Trans : keisan::Transpose::NoTrans;
        const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? m : k;
        const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? k : m;
        const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? k : n;
        const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? n : k;
        std::vector<double> A(std::max<std::size_t>(1, a_rows * a_cols), 0.25);
        std::vector<double> B(std::max<std::size_t>(1, b_rows * b_cols), -0.5);
        std::vector<double> C_out(std::max<std::size_t>(1, m * n), 1.0);
        const auto params = keisan::default_gemm_block_params<double>();
        const std::size_t need = keisan::gemm_scratch_size<double>(m, n, k, params, threads);
        std::vector<double> scratch(need);
        keisan::gemm(
            op_a, op_b, m, n, k, 1.5,
            A.data(), std::max<std::size_t>(1, a_cols),
            B.data(), std::max<std::size_t>(1, b_cols),
            0.5, C_out.data(), std::max<std::size_t>(1, n),
            std::span<double>(scratch), params, threads
        );
        if (fdp.ConsumeBool() && m == k && n == k && m > 0) {
            // Aliased C == A path
            keisan::gemm(
                keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
                m, n, k, 1.0, A.data(), m, B.data(), n, 0.0, A.data(), m,
                std::span<double>(scratch), params
            );
        }
    }
}

void fuzz_contract_nd(FuzzedDataProvider& fdp) {
    const std::size_t d0 = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
    const std::size_t d1 = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
    const std::size_t d2 = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
    const std::size_t d3 = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
    const bool packed_mode = fdp.ConsumeBool();
    const bool use_noalias = fdp.ConsumeBool();
    const bool use_complex = fdp.ConsumeBool();
    const std::size_t threads = fdp.ConsumeIntegralInRange<std::size_t>(1, 2);

    const std::array<std::size_t, 3> sa = packed_mode ? std::array<std::size_t, 3>{d0, d1, d2}
                                                      : std::array<std::size_t, 3>{d0, d2, d1};
    const std::array<std::size_t, 3> sb = packed_mode ? std::array<std::size_t, 3>{d3, d1, d2}
                                                      : std::array<std::size_t, 3>{d1, d2, d3};
    const std::array<std::size_t, 4> sc{d0, d2, d3, d2};
    const std::array<std::size_t, 1> aa{packed_mode ? std::size_t{1} : std::size_t{2}};
    const std::array<std::size_t, 1> ab{packed_mode ? std::size_t{1} : std::size_t{0}};
    const std::array<std::size_t, 4> sc_mat{d0, d2, d2, d3};

    if (use_complex) {
        using C = std::complex<double>;
        std::vector<C> a(d0 * d1 * d2, {0.2, -0.1});
        std::vector<C> b(d1 * d2 * d3, {0.3, 0.4});
        std::vector<C> c(d0 * d2 * d2 * d3, {0.0, 0.0});
        const auto& out_shape = packed_mode ? sc : sc_mat;
        const std::size_t need = keisan::contract_nd_scratch_size<C>(sa, sb, aa, ab, threads);
        std::vector<C> scratch(need);
        keisan::TensorViewND<const C, 3> Av(a.data(), sa);
        keisan::TensorViewND<const C, 3> Bv(b.data(), sb);
        keisan::TensorViewND<C, 4> Cv(c.data(), out_shape);
        const keisan::ContractNdOptions opts{threads, true, fdp.ConsumeBool()};
        if (use_noalias) {
            keisan::contract_nd(Av, Bv, keisan::noalias(Cv), aa, ab, C{1.0, 0.0}, C{0.0, 0.0}, std::span<C>(scratch), opts);
        } else {
            keisan::contract_nd(Av, Bv, Cv, aa, ab, C{1.0, 0.0}, C{0.0, 0.0}, std::span<C>(scratch), opts);
        }
    } else {
        std::vector<double> a(d0 * d1 * d2, 0.5);
        std::vector<double> b(d1 * d2 * d3, -0.25);
        std::vector<double> c(d0 * d2 * d2 * d3, 0.1);
        const auto& out_shape = packed_mode ? sc : sc_mat;
        const std::size_t need = keisan::contract_nd_scratch_size<double>(sa, sb, aa, ab, threads);
        std::vector<double> scratch(need);
        keisan::TensorViewND<const double, 3> Av(a.data(), sa);
        keisan::TensorViewND<const double, 3> Bv(b.data(), sb);
        keisan::TensorViewND<double, 4> Cv(c.data(), out_shape);
        const keisan::ContractNdOptions opts{threads, false, false};
        if (use_noalias) {
            keisan::contract_nd(Av, Bv, keisan::noalias(Cv), aa, ab, 1.0, 0.5, std::span<double>(scratch), opts);
        } else {
            keisan::contract_nd(Av, Bv, Cv, aa, ab, 1.0, 0.5, std::span<double>(scratch), opts);
        }
    }
}

void fuzz_matrix_free(FuzzedDataProvider& fdp) {
    constexpr std::size_t kP = 2;
    constexpr std::size_t kDofsPerCell = kP * kP * kP; // 8
    constexpr std::size_t kDofsPerFace = kP * kP;      // 4
    constexpr std::size_t kLaneWidth = keisan::matrix_free::default_lane_width<double>();
    const std::size_t num_cells = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
    const std::size_t threads = fdp.ConsumeIntegralInRange<std::size_t>(1, 2);
    const std::size_t num_dofs = num_cells * kDofsPerCell;

    std::vector<std::size_t> cell_dofs(num_dofs);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        cell_dofs[i] = i;
    }
    const keisan::matrix_free::MeshCellConnectivity mesh{num_cells, kDofsPerCell, cell_dofs};

    std::vector<keisan::matrix_free::InteriorFaceInfo> ifaces;
    for (std::size_t c = 0; c + 1 < num_cells; ++c) {
        ifaces.push_back({c, c + 1, 1, 0, 0});
    }
    std::vector<keisan::matrix_free::BoundaryFaceInfo> bfaces{{0, 0, 1}, {num_cells - 1, 1, 2}};

    const auto cell_colors = keisan::matrix_free::build_cell_coloring(mesh, num_dofs);
    const auto iface_colors = keisan::matrix_free::build_interior_face_coloring(mesh, ifaces, num_dofs, 6);
    const auto bface_colors = keisan::matrix_free::build_boundary_face_coloring(mesh, bfaces, num_dofs, 6);
    const auto c_cv = cell_colors.view();
    const auto i_cv = iface_colors.view();
    const auto b_cv = bface_colors.view();

    auto fmap = [](std::uint32_t lf, std::size_t fd, std::uint32_t) -> std::size_t {
        return (lf == 0) ? fd : (fd + kDofsPerFace);
    };
    const auto ext = keisan::matrix_free::DgTensorExtents::make_3d(kP, kP, kP);
    const std::array<double, 4> sym_op{1.0, 0.25, 0.25, 1.0};
    const std::array<double, 2> trace_w{0.5, 0.5};
    std::vector<double> src(num_dofs, 1.0), dst(num_dofs, 0.0);
    std::array<double, kDofsPerFace * kLaneWidth> trace_buf{};

    const std::size_t mf_need =
        keisan::matrix_free::matrix_free_loop_scratch_size<double, kLaneWidth>(kDofsPerCell, kDofsPerFace, threads);
    keisan::WorkspaceArena arena(mf_need * sizeof(double) + 1024);

    auto cell_fn = [&](std::size_t,
                       std::span<const std::size_t>,
                       keisan::matrix_free::EntityBatchView<const double, kLaneWidth> in_v,
                       keisan::matrix_free::EntityBatchView<double, kLaneWidth> out_v) {
        (void)keisan::matrix_free::try_even_odd_contract_axis(
            in_v, out_v, ext, keisan::matrix_free::TensorAxis::X,
            sym_op.data(), kP, kP, keisan::matrix_free::CentrosymmetryMode::symmetric
        );
        keisan::matrix_free::EntityBatchView<double, kLaneWidth> tv{trace_buf.data(), kDofsPerFace, in_v.active_lanes};
        (void)keisan::matrix_free::try_interpolate_cell_to_face_trace(in_v, tv, ext, 0, std::span<const double>(trace_w));
        (void)keisan::matrix_free::try_project_face_trace_to_cell(
            keisan::matrix_free::EntityBatchView<const double, kLaneWidth>{trace_buf.data(), kDofsPerFace, in_v.active_lanes},
            out_v, ext, 0, std::span<const double>(trace_w), true
        );
    };
    auto iface_fn = [](std::size_t,
                       std::span<const std::size_t>,
                       keisan::matrix_free::EntityBatchView<const double, kLaneWidth> um,
                       keisan::matrix_free::EntityBatchView<const double, kLaneWidth> up,
                       keisan::matrix_free::EntityBatchView<double, kLaneWidth> ym,
                       keisan::matrix_free::EntityBatchView<double, kLaneWidth> yp) {
        for (std::size_t d = 0; d < kDofsPerFace; ++d) {
            for (std::size_t l = 0; l < um.active_lanes; ++l) {
                ym(d, l) += 0.1 * (up(d, l) - um(d, l));
                yp(d, l) -= 0.1 * (up(d, l) - um(d, l));
            }
        }
    };
    auto bface_fn = [](std::size_t,
                       std::span<const std::size_t>,
                       keisan::matrix_free::EntityBatchView<const double, kLaneWidth> um,
                       keisan::matrix_free::EntityBatchView<double, kLaneWidth> ym) {
        for (std::size_t d = 0; d < kDofsPerFace; ++d) {
            for (std::size_t l = 0; l < um.active_lanes; ++l) {
                ym(d, l) += 0.2 * um(d, l);
            }
        }
    };
    (void)keisan::matrix_free::try_matrix_free_loop<double, kLaneWidth>(
        mesh, c_cv, ifaces, i_cv, bfaces, b_cv, kDofsPerFace, fmap,
        std::span<const double>(src), std::span<double>(dst),
        cell_fn, iface_fn, bface_fn, arena, threads, 6
    );

    // WorkStream deterministic ring buffer sweep
    const std::size_t entities = fdp.ConsumeIntegralInRange<std::size_t>(0, 24);
    const std::size_t bsz = fdp.ConsumeIntegralInRange<std::size_t>(1, 8);
    const std::size_t ring = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
    std::vector<double> ws_buf(keisan::matrix_free::workstream_loop_scratch_size<double>(ring, bsz));
    std::vector<double> ws_out(entities, 0.0);
    (void)keisan::matrix_free::try_workstream_loop<double>(
        entities, bsz, bsz, ring,
        [](std::size_t, std::size_t begin, std::size_t end, std::span<double> slot) {
            for (std::size_t e = begin; e < end; ++e) slot[e - begin] = static_cast<double>(e);
        },
        [&](std::size_t, std::size_t begin, std::size_t end, std::span<const double> slot) {
            for (std::size_t e = begin; e < end; ++e) ws_out[e] = slot[e - begin];
        },
        std::span<double>(ws_buf), threads
    );
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, std::size_t size) {
    FuzzedDataProvider fdp(data, size);

    const int target = fdp.ConsumeIntegralInRange<int>(0, 8);
    try {
        if (target == 0) {
            // gather & scatter_add
            const std::size_t src_len = fdp.ConsumeIntegralInRange<std::size_t>(0, 64);
            const std::size_t count = fdp.ConsumeIntegralInRange<std::size_t>(0, 64);
            std::vector<double> src(src_len, 1.5);
            std::vector<double> dst(count, 0.0);
            std::vector<double> scratch(count, 0.0);
            std::vector<std::ptrdiff_t> indices(count, 0);
            for (std::size_t i = 0; i < count; ++i) {
                indices[i] = fdp.ConsumeIntegralInRange<std::ptrdiff_t>(
                    -1, static_cast<std::ptrdiff_t>(src_len) + 1);
            }
            if (fdp.ConsumeBool()) {
                keisan::gather(std::span<double>(dst), std::span<const double>(src),
                               std::span<const std::ptrdiff_t>(indices), std::span<double>(scratch));
            } else {
                std::vector<double> out(src_len, 0.0);
                std::vector<double> vals(count, 1.0);
                keisan::scatter_add(std::span<double>(out), std::span<const double>(vals),
                                    std::span<const std::ptrdiff_t>(indices), std::span<double>(scratch));
            }
        } else if (target == 1) {
            // contract_axis
            const std::size_t nx = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
            const std::size_t ny = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
            const std::size_t nz = fdp.ConsumeIntegralInRange<std::size_t>(1, 6);
            const int axis = fdp.ConsumeIntegralInRange<int>(0, 2);
            const std::size_t dim = (axis == 0) ? nx : (axis == 1 ? ny : nz);
            std::vector<double> op(dim * dim, 0.5);
            std::vector<double> in(nx * ny * nz, 1.0);
            std::vector<double> out(nx * ny * nz, 0.0);
            const bool aliased = fdp.ConsumeBool();
            double* out_ptr = aliased ? in.data() : out.data();
            if (axis == 0) {
                keisan::contract_axis<keisan::Axis::X>(op.data(), in.data(), out_ptr, nx, ny, nz);
            } else if (axis == 1) {
                keisan::contract_axis<keisan::Axis::Y>(op.data(), in.data(), out_ptr, nx, ny, nz);
            } else {
                keisan::contract_axis<keisan::Axis::Z>(op.data(), in.data(), out_ptr, nx, ny, nz);
            }
        } else if (target == 2) {
            // contract_axis_batched
            const std::size_t nx = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            const std::size_t ny = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            const std::size_t nz = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            const std::size_t batch = fdp.ConsumeIntegralInRange<std::size_t>(1, 4);
            const int axis = fdp.ConsumeIntegralInRange<int>(0, 2);
            const std::size_t dim = (axis == 0) ? nx : (axis == 1 ? ny : nz);
            std::vector<double> op(dim * dim, 0.25);
            std::vector<double> in(nx * ny * nz * batch, 1.0);
            std::vector<double> out(nx * ny * nz * batch, 0.0);
            std::vector<double> scratch(nx * ny * nz, 0.0);
            if (axis == 0) {
                keisan::contract_axis_batched<keisan::Axis::X>(
                    op.data(), in.data(), out.data(), nx, ny, nz, batch, std::span<double>(scratch));
            } else if (axis == 1) {
                keisan::contract_axis_batched<keisan::Axis::Y>(
                    op.data(), in.data(), out.data(), nx, ny, nz, batch, std::span<double>(scratch));
            } else {
                keisan::contract_axis_batched<keisan::Axis::Z>(
                    op.data(), in.data(), out.data(), nx, ny, nz, batch, std::span<double>(scratch));
            }
        } else if (target == 3) {
            // SoaLuWorkspace + try_lu_factor_batched_soa + try_solve_batched_soa
            const int n_sel = fdp.ConsumeIntegralInRange<int>(1, 4);
            switch (n_sel) {
                case 1: fuzz_batched_soa<1>(fdp); break;
                case 2: fuzz_batched_soa<2>(fdp); break;
                case 3: fuzz_batched_soa<3>(fdp); break;
                case 4: fuzz_batched_soa<4>(fdp); break;
            }
        } else if (target == 4) {
            fuzz_colored_scatter_add(fdp);
        } else if (target == 5) {
            fuzz_batched_soa_runtime(fdp);
        } else if (target == 6) {
            fuzz_gemm(fdp);
        } else if (target == 7) {
            fuzz_contract_nd(fdp);
        } else {
            fuzz_matrix_free(fdp);
        }
    } catch (const std::exception&) {
        // Expected validation errors
    }

    return 0;
}
