#include <gtest/gtest.h>

#include <keisan/keisan.hpp>

#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace {

std::vector<double> make_centrosymmetric_op(std::size_t n) {
    std::vector<double> op(n * n, 0.0);
    for (std::size_t i = 0; i < (n + 1) / 2; ++i) {
        const std::size_t ri = (n - 1) - i;
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t rj = (n - 1) - j;
            const double v = 0.25 * static_cast<double>(static_cast<int>((i * 5 + j * 3) % 7) - 3);
            op[i * n + j] = v;
            op[ri * n + rj] = v;
        }
    }
    return op;
}

TEST(Roadmap33IntegrationTest, ColoredMatrixFreeDgLoopWithEvenOddAndFaceTracesZeroMalloc) {
    KEISAN_CONTRACT("roadmap33.e2e.composed", "matrix_free.checks");

    constexpr std::size_t kP = 3;
    constexpr std::size_t kDofsPerCell = kP * kP * kP; // 27
    constexpr std::size_t kDofsPerFace = kP * kP;      // 9
    constexpr std::size_t kNumCells = 4;
    constexpr std::size_t kNumDofs = kNumCells * kDofsPerCell;
    constexpr std::size_t kLaneWidth = keisan::matrix_free::default_lane_width<double>();

    std::vector<std::size_t> cell_dofs(kNumCells * kDofsPerCell);
    for (std::size_t c = 0; c < kNumCells; ++c) {
        for (std::size_t ld = 0; ld < kDofsPerCell; ++ld) {
            cell_dofs[c * kDofsPerCell + ld] = c * kDofsPerCell + ld;
        }
    }
    const keisan::matrix_free::MeshCellConnectivity mesh{kNumCells, kDofsPerCell, cell_dofs};

    const std::array<keisan::matrix_free::InteriorFaceInfo, 3> ifaces{{
        {0, 1, 1, 0, 0},
        {1, 2, 1, 0, 0},
        {2, 3, 1, 0, 0},
    }};
    const std::array<keisan::matrix_free::BoundaryFaceInfo, 2> bfaces{{
        {0, 0, 1},
        {3, 1, 2},
    }};

    const auto cell_colors = keisan::matrix_free::build_cell_coloring(mesh, kNumDofs);
    const auto iface_colors = keisan::matrix_free::build_interior_face_coloring(mesh, ifaces, kNumDofs, 6);
    const auto bface_colors = keisan::matrix_free::build_boundary_face_coloring(mesh, bfaces, kNumDofs, 6);

    const auto cell_cv = cell_colors.view();
    const auto iface_cv = iface_colors.view();
    const auto bface_cv = bface_colors.view();

    auto face_to_cell_dof = [](std::uint32_t local_face, std::size_t fdof, std::uint32_t) -> std::size_t {
        const std::size_t j = fdof % kP;
        const std::size_t k = fdof / kP;
        const std::size_t i = (local_face == 0) ? 0 : (kP - 1);
        return (k * kP + j) * kP + i;
    };

    const auto ext = keisan::matrix_free::DgTensorExtents::make_3d(kP, kP, kP);
    const auto sym_op = make_centrosymmetric_op(kP);
    const std::array<double, kP> trace_w{0.5, 0.25, 0.25};

    std::vector<double> u_src(kNumDofs);
    for (std::size_t i = 0; i < kNumDofs; ++i) {
        u_src[i] = std::sin(0.1 * static_cast<double>(i + 1));
    }
    std::vector<double> y_eo(kNumDofs, 0.0);
    std::vector<double> y_dense(kNumDofs, 0.0);

    const std::size_t mf_need =
        keisan::matrix_free::matrix_free_loop_scratch_size<double, kLaneWidth>(kDofsPerCell, kDofsPerFace, 2);
    keisan::WorkspaceArena arena(mf_need * sizeof(double) + 1024);

    // Pre-allocate trace scratch outside zero-malloc guard
    std::array<double, kDofsPerFace * kLaneWidth> trace_buf{};
    std::array<double, kDofsPerCell * kLaneWidth> lift_buf{};

    auto run_loop = [&](std::vector<double>& dst, bool use_even_odd) {
        auto cell_fn = [&](std::size_t,
                           std::span<const std::size_t>,
                           keisan::matrix_free::EntityBatchView<const double, kLaneWidth> in_v,
                           keisan::matrix_free::EntityBatchView<double, kLaneWidth> out_v) {
            if (use_even_odd) {
                keisan::matrix_free::even_odd_contract_axis(
                    in_v, out_v, ext, keisan::matrix_free::TensorAxis::X,
                    sym_op.data(), kP, kP, keisan::matrix_free::CentrosymmetryMode::symmetric
                );
            } else {
                keisan::matrix_free::contract_axis(
                    in_v, out_v, ext, keisan::matrix_free::TensorAxis::X,
                    sym_op.data(), kP, kP
                );
            }
            keisan::matrix_free::EntityBatchView<double, kLaneWidth> tv{trace_buf.data(), kDofsPerFace, in_v.active_lanes};
            keisan::matrix_free::EntityBatchView<double, kLaneWidth> lv{lift_buf.data(), kDofsPerCell, in_v.active_lanes};
            keisan::matrix_free::interpolate_cell_to_face_trace(in_v, tv, ext, 0, std::span<const double>(trace_w));
            keisan::matrix_free::project_face_trace_to_cell(
                keisan::matrix_free::EntityBatchView<const double, kLaneWidth>{trace_buf.data(), kDofsPerFace, in_v.active_lanes},
                lv, ext, 0, std::span<const double>(trace_w)
            );
            for (std::size_t d = 0; d < kDofsPerCell; ++d) {
                for (std::size_t l = 0; l < in_v.active_lanes; ++l) {
                    out_v(d, l) += 0.1 * lv(d, l);
                }
            }
        };
        auto iface_fn = [](std::size_t,
                           std::span<const std::size_t>,
                           keisan::matrix_free::EntityBatchView<const double, kLaneWidth> um,
                           keisan::matrix_free::EntityBatchView<const double, kLaneWidth> up,
                           keisan::matrix_free::EntityBatchView<double, kLaneWidth> ym,
                           keisan::matrix_free::EntityBatchView<double, kLaneWidth> yp) {
            for (std::size_t d = 0; d < kDofsPerFace; ++d) {
                for (std::size_t l = 0; l < um.active_lanes; ++l) {
                    const double flux = 0.5 * (up(d, l) - um(d, l));
                    ym(d, l) -= flux;
                    yp(d, l) += flux;
                }
            }
        };
        auto bface_fn = [](std::size_t,
                           std::span<const std::size_t>,
                           keisan::matrix_free::EntityBatchView<const double, kLaneWidth> um,
                           keisan::matrix_free::EntityBatchView<double, kLaneWidth> ym) {
            for (std::size_t d = 0; d < kDofsPerFace; ++d) {
                for (std::size_t l = 0; l < um.active_lanes; ++l) {
                    ym(d, l) += 0.25 * um(d, l);
                }
            }
        };
        return keisan::matrix_free::try_matrix_free_loop<double, kLaneWidth>(
            mesh, cell_cv, ifaces, iface_cv, bfaces, bface_cv, kDofsPerFace,
            face_to_cell_dof, std::span<const double>(u_src), std::span<double>(dst),
            cell_fn, iface_fn, bface_fn, arena, 1, 6
        );
    };

    keisan::matrix_free::MatrixFreeStatus st_eo{};
    keisan::matrix_free::MatrixFreeStatus st_dense{};
#if defined(_OPENMP)
    int warmup_sum = 0;
    #pragma omp parallel reduction(+:warmup_sum)
    { warmup_sum += 1; }
    (void)warmup_sum;
#endif
    {
        ZeroMallocGuard guard("roadmap33_matrix_free_dg_loop");
        st_eo = run_loop(y_eo, true);
        st_dense = run_loop(y_dense, false);
    }
    EXPECT_EQ(st_eo, keisan::matrix_free::MatrixFreeStatus::ok);
    EXPECT_EQ(st_dense, keisan::matrix_free::MatrixFreeStatus::ok);
    EXPECT_EQ(arena.allocated_bytes(), 0u);

    for (std::size_t i = 0; i < kNumDofs; ++i) {
        EXPECT_TRUE(std::isfinite(y_eo[i]));
        EXPECT_NEAR(y_eo[i], y_dense[i], 1e-12);
    }
}

TEST(Roadmap33IntegrationTest, WorkStreamLoopDeterminismAndColoredScatterAddZeroMalloc) {
    KEISAN_CONTRACT("roadmap33.e2e.composed", "matrix_free.checks");

    constexpr std::size_t kEntities = 128;
    constexpr std::size_t kBatch = 16;
    constexpr std::size_t kSlotElems = kBatch;
    constexpr std::size_t kRingSlots = 4;
    constexpr std::size_t kDstLen = 17;

    std::vector<double> ws_buf(keisan::matrix_free::workstream_loop_scratch_size<double>(kRingSlots, kSlotElems));
    std::vector<double> out_serial(kEntities, 0.0);
    std::vector<double> out_parallel(kEntities, 0.0);

    auto make_worker = [](std::size_t) {
        return [](std::size_t, std::size_t begin, std::size_t end, std::span<double> slot) {
            for (std::size_t e = begin; e < end; ++e) {
                slot[e - begin] = static_cast<double>((e * 37) % 97) * 0.125 - 2.0;
            }
        };
    };
    auto make_copier = [](std::vector<double>& out, double& acc_order) {
        return [&](std::size_t, std::size_t begin, std::size_t end, std::span<const double> slot) {
            for (std::size_t e = begin; e < end; ++e) {
                const double v = slot[e - begin];
                out[e] = v;
                acc_order = acc_order * 0.5 + v;
            }
        };
    };

    double acc_serial = 0.0;
    double acc_par = 0.0;

    std::vector<std::size_t> idx(kEntities);
    for (std::size_t i = 0; i < kEntities; ++i) {
        idx[i] = (i * 5 + 3) % kDstLen;
    }
    std::vector<std::size_t> ordered(kEntities), offsets(kEntities + 1);
    std::vector<std::size_t> color_ws(keisan::matrix_free::color_entities_exact_scratch_size(kEntities, kDstLen, kEntities));
    std::size_t num_colors = 0;
    ASSERT_EQ(
        keisan::matrix_free::try_color_entities_exact(
            kEntities, kDstLen,
            [&](std::size_t e, auto&& emit) { emit(idx[e]); },
            std::span<std::size_t>(ordered), std::span<std::size_t>(offsets),
            std::span<std::size_t>(color_ws), num_colors
        ),
        keisan::matrix_free::MatrixFreeStatus::ok
    );
    const keisan::matrix_free::ColorPartitionView cview{
        std::span<const std::size_t>(offsets.data(), num_colors + 1),
        std::span<const std::size_t>(ordered)
    };
    std::vector<double> dst_serial(kDstLen, 0.0);
    std::vector<double> dst_colored(kDstLen, 0.0);

    keisan::matrix_free::MatrixFreeStatus s1{};
    keisan::matrix_free::MatrixFreeStatus s2{};
    {
        ZeroMallocGuard guard("roadmap33_workstream_and_colored_scatter");
        s1 = keisan::matrix_free::try_workstream_loop<double>(
            kEntities, kBatch, kSlotElems, kRingSlots,
            make_worker(1), make_copier(out_serial, acc_serial),
            std::span<double>(ws_buf), 1
        );
        s2 = keisan::matrix_free::try_workstream_loop<double>(
            kEntities, kBatch, kSlotElems, kRingSlots,
            make_worker(2), make_copier(out_parallel, acc_par),
            std::span<double>(ws_buf), 2
        );
        keisan::scatter_add(
            std::span<double>(dst_colored), std::span<const double>(out_parallel),
            std::span<const std::size_t>(idx), cview, 2
        );
        keisan::scatter_add(
            std::span<double>(dst_serial), std::span<const double>(out_serial),
            std::span<const std::size_t>(idx)
        );
    }
    EXPECT_EQ(s1, keisan::matrix_free::MatrixFreeStatus::ok);
    EXPECT_EQ(s2, keisan::matrix_free::MatrixFreeStatus::ok);
    EXPECT_EQ(acc_serial, acc_par);
    EXPECT_EQ(out_serial, out_parallel);
    for (std::size_t i = 0; i < kDstLen; ++i) {
        EXPECT_NEAR(dst_colored[i], dst_serial[i], 1e-12);
    }
}

TEST(Roadmap33IntegrationTest, ContractNdAndParallelComplexGemmPipelineZeroMalloc) {
    KEISAN_CONTRACT("roadmap33.e2e.composed", "gemm.checks");

    using C = std::complex<double>;
    constexpr std::size_t M = 4, K = 6, N = 5;
    std::vector<C> a_buf(2 * 2 * K), b_buf(K * N), mid_buf(M * N, {0.0, 0.0});
    std::vector<C> d_buf(N * 3), out_buf(M * 3, {0.0, 0.0}), ref_buf(M * 3, {0.0, 0.0});

    for (std::size_t i = 0; i < a_buf.size(); ++i) {
        a_buf[i] = {0.2 * static_cast<double>(i % 7) - 0.5, 0.1 * static_cast<double>(i % 5) - 0.2};
    }
    for (std::size_t i = 0; i < b_buf.size(); ++i) {
        b_buf[i] = {0.15 * static_cast<double>(i % 9) - 0.6, -0.1 * static_cast<double>(i % 4)};
    }
    for (std::size_t i = 0; i < d_buf.size(); ++i) {
        d_buf[i] = {0.1 * static_cast<double>(i % 6) + 0.1, 0.05 * static_cast<double>(i % 3)};
    }

    const std::array<std::size_t, 3> sa{2, 2, K};
    const std::array<std::size_t, 2> sb{K, N};
    const std::array<std::size_t, 3> sc{2, 2, N};
    const std::array<std::size_t, 1> aa{2}, ab{0};
    const keisan::TensorViewND<const C, 3> A(a_buf.data(), sa);
    const keisan::TensorViewND<const C, 2> B(b_buf.data(), sb);
    keisan::TensorViewND<C, 3> Mid(mid_buf.data(), sc);

    const keisan::ContractNdOptions cnd_opts{2, true, false};
    const std::size_t cnd_need = keisan::contract_nd_scratch_size<C>(sa, sb, aa, ab, 2);
    const auto gparams = keisan::default_gemm_block_params<C>();
    const std::size_t gemm_need = keisan::gemm_scratch_size<C>(M, 3, N, gparams, 2);
    std::vector<C> cnd_scratch(cnd_need);
    std::vector<C> gemm_scratch(gemm_need);

    {
        ZeroMallocGuard guard("roadmap33_contract_nd_and_parallel_gemm");
        keisan::contract_nd(
            A, B, keisan::noalias(Mid), aa, ab,
            C{1.0, 0.0}, C{0.0, 0.0}, std::span<C>(cnd_scratch), cnd_opts
        );
        keisan::gemm(
            keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
            M, 3, N, C{1.0, 0.0}, mid_buf.data(), N, d_buf.data(), 3,
            C{0.0, 0.0}, out_buf.data(), 3, std::span<C>(gemm_scratch), gparams, 2
        );
    }

    // Independent scalar reference: mid = conj(A) * B, ref = mid * D
    std::vector<C> mid_ref(M * N, {0.0, 0.0});
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            C sum{0.0, 0.0};
            for (std::size_t p = 0; p < K; ++p) {
                sum += std::conj(a_buf[i * K + p]) * b_buf[p * N + j];
            }
            mid_ref[i * N + j] = sum;
        }
    }
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            C sum{0.0, 0.0};
            for (std::size_t p = 0; p < N; ++p) {
                sum += mid_ref[i * N + p] * d_buf[p * 3 + j];
            }
            ref_buf[i * 3 + j] = sum;
        }
    }

    for (std::size_t i = 0; i < ref_buf.size(); ++i) {
        EXPECT_NEAR(out_buf[i].real(), ref_buf[i].real(), 1e-12);
        EXPECT_NEAR(out_buf[i].imag(), ref_buf[i].imag(), 1e-12);
    }
}

TEST(Roadmap33IntegrationTest, RuntimeNBatchedSoaMixedSingularAndNonFiniteLanesZeroMalloc) {
    KEISAN_CONTRACT("roadmap33.e2e.composed");

    constexpr std::size_t kN = 35; // > 32 ceiling
    constexpr std::size_t kBatch = 8;

    std::vector<double> mat_buf(kN * kN * kBatch, 0.0);
    std::vector<double> rhs_buf(kN * kBatch, 1.0);
    std::vector<double> sol_buf(kN * kBatch, -7.0);

    for (std::size_t b = 0; b < kBatch; ++b) {
        for (std::size_t r = 0; r < kN; ++r) {
            mat_buf[(r * kN + r) * kBatch + b] = 2.0 + static_cast<double>(r % 5);
        }
    }
    // Lane 3: singular (zero row); Lane 6: non-finite (NaN)
    mat_buf[0 * kBatch + 3] = 0.0;
    mat_buf[0 * kBatch + 6] = std::numeric_limits<double>::quiet_NaN();

    keisan::SoaDynamicBatchView<const double> mat_v(mat_buf.data(), kN * kN, kBatch);
    keisan::SoaDynamicBatchView<const double> rhs_v(rhs_buf.data(), kN, kBatch);
    keisan::SoaDynamicBatchView<double> sol_v(sol_buf.data(), kN, kBatch);

    const std::size_t ws_bytes = keisan::SoaDynamicLuWorkspace<double>::required_bytes(kN, kBatch);
    std::vector<std::byte> ws_storage(ws_bytes);
    keisan::SoaDynamicLuWorkspace<double> ws(ws_storage, kN, kBatch);

    std::vector<std::byte> fac_scratch(keisan::batched_soa_lu_factor_scratch_size<double>(kN));
    std::vector<std::byte> sol_scratch(keisan::batched_soa_lu_solve_scratch_size<double>(kN));
    std::vector<std::byte> direct_scratch(keisan::batched_soa_solve_scratch_size<double>(kN));

    keisan::BatchSolveResult res_lu{};
    keisan::BatchSolveResult res_direct{};
    {
        ZeroMallocGuard guard("roadmap33_runtime_soa_mixed_lanes");
        res_lu = keisan::try_lu_factor_batched_soa<double>(mat_v, ws, fac_scratch);
        res_direct = keisan::try_solve_batched_soa<double>(kN, mat_v, rhs_v, sol_v, direct_scratch);
    }

    EXPECT_FALSE(res_lu.ok);
    EXPECT_EQ(res_lu.failed_batch_index, 3u); // min failed index
    EXPECT_FALSE(res_direct.ok);
    EXPECT_EQ(res_direct.failed_batch_index, 3u);

    // Failed lanes preserve sentinel output (no-write contract)
    for (std::size_t r = 0; r < kN; ++r) {
        EXPECT_EQ(sol_buf[r * kBatch + 3], -7.0);
        EXPECT_EQ(sol_buf[r * kBatch + 6], -7.0);
    }
    // Valid lanes are solved accurately
    for (std::size_t b : {0u, 1u, 2u, 4u, 5u, 7u}) {
        for (std::size_t r = 0; r < kN; ++r) {
            const double expected = 1.0 / (2.0 + static_cast<double>(r % 5));
            EXPECT_NEAR(sol_buf[r * kBatch + b], expected, 1e-12);
        }
    }

    // Factor + solve on a clean batch succeeds zero-malloc
    mat_buf[0 * kBatch + 3] = 2.0;
    mat_buf[0 * kBatch + 6] = 2.0;
    keisan::BatchSolveResult clean_fac{};
    keisan::BatchSolveResult clean_sol{};
    {
        ZeroMallocGuard guard("roadmap33_runtime_soa_clean_batch");
        clean_fac = keisan::try_lu_factor_batched_soa<double>(mat_v, ws, fac_scratch);
        clean_sol = keisan::try_lu_solve_batched_soa<double>(ws, rhs_v, sol_v, sol_scratch);
    }
    EXPECT_TRUE(clean_fac.ok);
    EXPECT_TRUE(clean_sol.ok);
    for (std::size_t b = 0; b < kBatch; ++b) {
        for (std::size_t r = 0; r < kN; ++r) {
            const double expected = 1.0 / (2.0 + static_cast<double>(r % 5));
            EXPECT_NEAR(sol_buf[r * kBatch + b], expected, 1e-12);
        }
    }
}

} // namespace
