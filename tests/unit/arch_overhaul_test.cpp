#include <gtest/gtest.h>

#include <keisan/keisan.hpp>
#include <keisan/gemm.hpp>
#include <keisan/matrix_free.hpp>

#include "../support/zero_malloc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <set>
#include <vector>

namespace {

    template<typename T>
    void naive_gemm(
        keisan::Transpose op_a,
        keisan::Transpose op_b,
        std::size_t m,
        std::size_t n,
        std::size_t k,
        T alpha,
        const T* A, std::size_t lda,
        const T* B, std::size_t ldb,
        T beta,
        T* C, std::size_t ldc
    ) {
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < n; ++j) {
                T acc{0};
                for (std::size_t p = 0; p < k; ++p) {
                    const T a = (op_a == keisan::Transpose::NoTrans) ? A[i * lda + p] : A[p * lda + i];
                    const T b = (op_b == keisan::Transpose::NoTrans) ? B[p * ldb + j] : B[j * ldb + p];
                    acc += a * b;
                }
                C[i * ldc + j] = (beta == T{0}) ? (alpha * acc) : (alpha * acc + beta * C[i * ldc + j]);
            }
        }
    }

} // namespace

// ============================================================================
// L1/L2/L3 Cache-Panel Packing & Level-3 BLAS GEMM
// ============================================================================

TEST(GemmTest, AllTransposeModesAndOddSizesDouble) {
    std::mt19937_64 rng(42);
    std::uniform_real_distribution<double> dist(-1.5, 1.5);

    struct Shape { std::size_t m, n, k; };
    const std::vector<Shape> shapes = {
        {1, 1, 1},
        {3, 5, 7},
        {4, 8, 16},
        {17, 23, 19},
        {65, 49, 37},
        {130, 115, 97},
    };
    const std::array<keisan::Transpose, 2> ops = {
        keisan::Transpose::NoTrans,
        keisan::Transpose::Trans
    };

    // Exercise multi-panel L1/L2/L3 blocking even on medium sizes.
    const keisan::GemmBlockParams custom_params{4, keisan::default_gemm_block_params<double>().nr, 16, 24, 32};

    for (const auto& s : shapes) {
        for (auto op_a : ops) {
            for (auto op_b : ops) {
                const std::size_t a_rows = (op_a == keisan::Transpose::NoTrans) ? s.m : s.k;
                const std::size_t a_cols = (op_a == keisan::Transpose::NoTrans) ? s.k : s.m;
                const std::size_t b_rows = (op_b == keisan::Transpose::NoTrans) ? s.k : s.n;
                const std::size_t b_cols = (op_b == keisan::Transpose::NoTrans) ? s.n : s.k;
                const std::size_t lda = a_cols + 3;
                const std::size_t ldb = b_cols + 2;
                const std::size_t ldc = s.n + 4;

                std::vector<double> A(a_rows * lda, 0.0);
                std::vector<double> B(b_rows * ldb, 0.0);
                std::vector<double> C(s.m * ldc, 0.0);
                std::vector<double> C_ref(s.m * ldc, 0.0);

                for (auto& v : A) v = dist(rng);
                for (auto& v : B) v = dist(rng);
                for (std::size_t i = 0; i < C.size(); ++i) {
                    const double v = dist(rng);
                    C[i] = v;
                    C_ref[i] = v;
                }

                const double alpha = 1.25;
                const double beta = -0.75;
                naive_gemm(op_a, op_b, s.m, s.n, s.k, alpha, A.data(), lda, B.data(), ldb, beta, C_ref.data(), ldc);

                std::vector<double> scratch(keisan::gemm_scratch_size<double>(s.m, s.n, s.k, custom_params));
                {
                    ZeroMallocGuard guard("gemm_scratch");
                    keisan::gemm(
                        op_a, op_b, s.m, s.n, s.k, alpha,
                        A.data(), lda, B.data(), ldb, beta, C.data(), ldc,
                        std::span<double>(scratch), custom_params
                    );
                }

                for (std::size_t i = 0; i < s.m; ++i) {
                    for (std::size_t j = 0; j < s.n; ++j) {
                        EXPECT_NEAR(C[i * ldc + j], C_ref[i * ldc + j], 1e-11)
                            << "m=" << s.m << " n=" << s.n << " k=" << s.k
                            << " op_a=" << int(op_a) << " op_b=" << int(op_b);
                    }
                }
            }
        }
    }
}

TEST(GemmTest, BetaZeroDoesNotReadNanOutput) {
    constexpr std::size_t M = 13, N = 17, K = 11;
    std::vector<float> A(M * K, 2.0f);
    std::vector<float> B(K * N, 3.0f);
    std::vector<float> C(M * N, std::numeric_limits<float>::quiet_NaN());

    keisan::WorkspaceArena arena(1024 * 1024);
    keisan::gemm(
        keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
        M, N, K, 0.5f, A.data(), K, B.data(), N, 0.0f, C.data(), N, arena
    );
    const float expected = 0.5f * static_cast<float>(K) * 6.0f;
    for (float v : C) {
        EXPECT_TRUE(std::isfinite(v));
        EXPECT_FLOAT_EQ(v, expected);
    }
}

TEST(GemmTest, MatrixViewAndAliasingSafe) {
    constexpr std::size_t N = 12;
    std::vector<double> A(N * N, 0.0);
    std::vector<double> ref(N * N, 0.0);
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < N; ++j) {
            A[i * N + j] = static_cast<double>(i + 1) * 0.1 + static_cast<double>(j) * 0.05;
        }
    }
    naive_gemm(
        keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
        N, N, N, 1.0, A.data(), N, A.data(), N, 0.0, ref.data(), N
    );

    keisan::MatrixView<const double> vA(A.data(), N, N);
    keisan::MatrixView<double> vC(A.data(), N, N);
    keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans, 1.0, vA, vA, 0.0, vC);

    for (std::size_t i = 0; i < N * N; ++i) {
        EXPECT_NEAR(A[i], ref[i], 1e-12);
    }
}

TEST(GemmTest, AlphaZeroAndPanelPackingPadding) {
    std::vector<double> A = {1, 2, 3, 4, 5, 6}; // 2 x 3
    std::vector<double> packed(4 * 3, 999.0);
    keisan::detail::pack_panel_a(keisan::Transpose::NoTrans, A.data(), 3, 2, 3, 4, packed.data());
    // Tail rows 2 and 3 must be zero-padded for every k.
    for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_DOUBLE_EQ(packed[k * 4 + 0], A[0 * 3 + k]);
        EXPECT_DOUBLE_EQ(packed[k * 4 + 1], A[1 * 3 + k]);
        EXPECT_DOUBLE_EQ(packed[k * 4 + 2], 0.0);
        EXPECT_DOUBLE_EQ(packed[k * 4 + 3], 0.0);
    }

    std::vector<double> C = {1.0, 2.0, 3.0, 4.0};
    std::vector<double> B(6, 1.0);
    keisan::gemm(
        keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
        2, 2, 3, 0.0, A.data(), 3, B.data(), 2, 3.0, C.data(), 2
    );
    EXPECT_DOUBLE_EQ(C[0], 3.0);
    EXPECT_DOUBLE_EQ(C[1], 6.0);
    EXPECT_DOUBLE_EQ(C[2], 9.0);
    EXPECT_DOUBLE_EQ(C[3], 12.0);
}

// ============================================================================
// Arbitrary-Rank Tensor Contraction Engine
// ============================================================================

TEST(TensorContractNDTest, MultiAxisRank4ByRank3Contraction) {
    std::mt19937_64 rng(123);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);

    // A: [2, 3, 4, 5], B: [4, 2, 6], contract (axis 0 of A with axis 1 of B => dim 2)
    // and (axis 2 of A with axis 0 of B => dim 4).
    // Output C: free_a=[1, 3] => (3, 5), free_b=[2] => (6) => C shape [3, 5, 6].
    std::array<std::size_t, 4> shape_a{2, 3, 4, 5};
    std::array<std::size_t, 3> shape_b{4, 2, 6};
    std::array<std::size_t, 3> shape_c{3, 5, 6};

    std::vector<double> a_buf(2 * 3 * 4 * 5);
    std::vector<double> b_buf(4 * 2 * 6);
    std::vector<double> c_buf(3 * 5 * 6, std::numeric_limits<double>::quiet_NaN());
    for (auto& v : a_buf) v = dist(rng);
    for (auto& v : b_buf) v = dist(rng);

    keisan::TensorViewND<const double, 4> tA(a_buf.data(), shape_a);
    keisan::TensorViewND<const double, 3> tB(b_buf.data(), shape_b);
    keisan::TensorViewND<double, 3> tC(c_buf.data(), shape_c);

    std::array<std::size_t, 2> axes_a{0, 2};
    std::array<std::size_t, 2> axes_b{1, 0};

    keisan::WorkspaceArena arena(1024 * 1024);
    {
        ZeroMallocGuard guard("contract_nd_arena");
        keisan::contract_nd(tA, tB, tC, axes_a, axes_b, arena, 1.5, 0.0);
    }

    for (std::size_t i1 = 0; i1 < 3; ++i1) {
        for (std::size_t i3 = 0; i3 < 5; ++i3) {
            for (std::size_t j2 = 0; j2 < 6; ++j2) {
                double ref = 0.0;
                for (std::size_t c0 = 0; c0 < 2; ++c0) {
                    for (std::size_t c1 = 0; c1 < 4; ++c1) {
                        ref += tA(c0, i1, c1, i3) * tB(c1, c0, j2);
                    }
                }
                EXPECT_NEAR(tC(i1, i3, j2), 1.5 * ref, 1e-12);
            }
        }
    }
}

TEST(TensorContractNDTest, Rank5DirectAndBetaAccumulation) {
    // A: [2, 2, 3, 2, 2], B: [2, 3, 2], contract (2, 1) and (3, 0) => C: [2, 2, 2, 2]
    std::array<std::size_t, 5> sa{2, 2, 3, 2, 2};
    std::array<std::size_t, 3> sb{2, 3, 2};
    std::array<std::size_t, 4> sc{2, 2, 2, 2};

    std::vector<double> a_buf(48), b_buf(12), c_buf(16, 2.0);
    for (std::size_t i = 0; i < a_buf.size(); ++i) a_buf[i] = static_cast<double>((i % 7) + 1) * 0.25;
    for (std::size_t i = 0; i < b_buf.size(); ++i) b_buf[i] = static_cast<double>((i % 5) + 1) * 0.5;

    keisan::TensorViewND<const double, 5> tA(a_buf.data(), sa);
    keisan::TensorViewND<const double, 3> tB(b_buf.data(), sb);
    keisan::TensorViewND<double, 4> tC(c_buf.data(), sc);

    std::array<std::size_t, 2> axes_a{2, 3};
    std::array<std::size_t, 2> axes_b{1, 0};

    // Pass empty scratch to force the direct zero-malloc path.
    {
        ZeroMallocGuard guard("contract_nd_direct");
        keisan::contract_nd(tA, tB, tC, axes_a, axes_b, 1.0, 0.5, std::span<double>{});
    }

    for (std::size_t a0 = 0; a0 < 2; ++a0) {
        for (std::size_t a1 = 0; a1 < 2; ++a1) {
            for (std::size_t a4 = 0; a4 < 2; ++a4) {
                for (std::size_t b2 = 0; b2 < 2; ++b2) {
                    double ref = 0.0;
                    for (std::size_t c0 = 0; c0 < 3; ++c0) {
                        for (std::size_t c1 = 0; c1 < 2; ++c1) {
                            ref += tA(a0, a1, c0, c1, a4) * tB(c1, c0, b2);
                        }
                    }
                    EXPECT_NEAR(tC(a0, a1, a4, b2), ref + 0.5 * 2.0, 1e-12);
                }
            }
        }
    }
}

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
TEST(TensorContractNDTest, ValidationRejectsInvalidAxes) {
    std::vector<double> a(6, 1.0), b(6, 1.0), c(4, 0.0);
    keisan::TensorViewND<const double, 2> tA(a.data(), {2, 3});
    keisan::TensorViewND<const double, 2> tB(b.data(), {2, 3});
    keisan::TensorViewND<double, 2> tC(c.data(), {2, 2});
    EXPECT_THROW(
        keisan::contract_nd(tA, tB, tC, std::array<std::size_t, 1>{0}, std::array<std::size_t, 1>{1}),
        std::invalid_argument
    );
}
#endif

// ============================================================================
// Matrix-Free Cell-Batching, Graph Coloring & Face-Integral Scheduler
// ============================================================================

TEST(MatrixFreeTest, ExactColoringAndParallelCellFaceLoop) {
    // 1D chain of 19 DG cells (intentionally odd/non-multiple of LaneWidth),
    // 2 DoFs per cell (left=0, right=1), continuous shared nodes or discontinuous
    // nodes — use *shared* vertex DoFs here so coloring MUST separate neighbors!
    constexpr std::size_t num_cells = 19;
    constexpr std::size_t dofs_per_cell = 2;
    constexpr std::size_t num_dofs = num_cells + 1;

    std::vector<std::size_t> cell_dofs(num_cells * dofs_per_cell);
    for (std::size_t c = 0; c < num_cells; ++c) {
        cell_dofs[c * 2 + 0] = c;
        cell_dofs[c * 2 + 1] = c + 1;
    }
    keisan::matrix_free::MeshCellConnectivity mesh{
        num_cells, dofs_per_cell, std::span<const std::size_t>(cell_dofs)
    };

    std::vector<keisan::matrix_free::InteriorFaceInfo> ifaces;
    for (std::size_t c = 0; c + 1 < num_cells; ++c) {
        ifaces.push_back({c, c + 1, 1u, 0u, 0u});
    }
    std::vector<keisan::matrix_free::BoundaryFaceInfo> bfaces = {
        {0, 0u, 1u},
        {num_cells - 1, 1u, 2u},
    };

    const auto cell_colors = keisan::matrix_free::build_cell_coloring(mesh, num_dofs);
    const auto iface_colors = keisan::matrix_free::build_interior_face_coloring(mesh, ifaces, num_dofs);
    const auto bface_colors = keisan::matrix_free::build_boundary_face_coloring(mesh, bfaces, num_dofs);

    // Verify strictly conflict-free cell coloring.
    for (std::size_t col = 0; col < cell_colors.num_colors(); ++col) {
        std::set<std::size_t> seen;
        const auto cell_view = cell_colors.view();
        for (std::size_t cid : cell_view.color_entities(col)) {
            for (std::size_t d : mesh.dofs_of(cid)) {
                EXPECT_TRUE(seen.insert(d).second) << "Duplicate DoF in same cell color";
            }
        }
    }
    // Verify strictly conflict-free interior-face coloring (no two distinct faces share a DoF).
    for (std::size_t col = 0; col < iface_colors.num_colors(); ++col) {
        std::set<std::size_t> seen;
        const auto iface_view = iface_colors.view();
        for (std::size_t fid : iface_view.color_entities(col)) {
            std::set<std::size_t> face_dofs;
            for (std::size_t d : mesh.dofs_of(ifaces[fid].cell_minus)) {
                face_dofs.insert(d);
            }
            for (std::size_t d : mesh.dofs_of(ifaces[fid].cell_plus)) {
                face_dofs.insert(d);
            }
            for (std::size_t d : face_dofs) {
                EXPECT_TRUE(seen.insert(d).second) << "Two distinct faces in same color share DoF " << d;
            }
        }
    }

    auto face_map = [](std::uint32_t local_face, std::size_t /*fd*/, std::uint32_t /*orient*/) -> std::size_t {
        return static_cast<std::size_t>(local_face);
    };

    std::vector<double> src(num_dofs, 0.0);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        src[i] = static_cast<double>(i + 1) * 0.5;
    }

    // Reference serial accumulation.
    std::vector<double> dst_ref(num_dofs, 0.0);
    for (std::size_t c = 0; c < num_cells; ++c) {
        dst_ref[c] += 2.0 * src[c] + src[c + 1];
        dst_ref[c + 1] += src[c] + 3.0 * src[c + 1];
    }
    for (const auto& f : ifaces) {
        const std::size_t dm = mesh.dofs_of(f.cell_minus)[f.local_face_minus];
        const std::size_t dp = mesh.dofs_of(f.cell_plus)[f.local_face_plus];
        const double jump = src[dm] - src[dp];
        dst_ref[dm] += 0.25 * jump;
        dst_ref[dp] -= 0.25 * jump;
    }
    for (const auto& bf : bfaces) {
        const std::size_t dm = mesh.dofs_of(bf.cell_minus)[bf.local_face_minus];
        dst_ref[dm] += 0.5 * src[dm];
    }

    std::vector<double> dst(num_dofs, 0.0);
    keisan::WorkspaceArena arena(1024 * 1024);
    constexpr std::size_t W = keisan::matrix_free::default_lane_width<double>();
    constexpr std::size_t max_threads = 4;

    // One-time OpenMP runtime / OMPT tool warmup before strict zero-malloc assertions.
    keisan::matrix_free::matrix_free_loop<double, W>(
        mesh,
        cell_colors.view(),
        ifaces, iface_colors.view(),
        bfaces, bface_colors.view(),
        1, face_map,
        src, dst,
        [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
           keisan::matrix_free::EntityBatchView<const double, W> in,
           keisan::matrix_free::EntityBatchView<double, W> out) {
            for (std::size_t l = 0; l < in.active_lanes; ++l) {
                out(0, l) = 2.0 * in(0, l) + in(1, l);
                out(1, l) = in(0, l) + 3.0 * in(1, l);
            }
        },
        [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
           keisan::matrix_free::EntityBatchView<const double, W> in_m,
           keisan::matrix_free::EntityBatchView<const double, W> in_p,
           keisan::matrix_free::EntityBatchView<double, W> out_m,
           keisan::matrix_free::EntityBatchView<double, W> out_p) {
            for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                const double jump = in_m(0, l) - in_p(0, l);
                out_m(0, l) = 0.25 * jump;
                out_p(0, l) = -0.25 * jump;
            }
        },
        [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
           keisan::matrix_free::EntityBatchView<const double, W> in_m,
           keisan::matrix_free::EntityBatchView<double, W> out_m) {
            for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                out_m(0, l) = 0.5 * in_m(0, l);
            }
        },
        arena,
        max_threads
    );
    EXPECT_EQ(arena.allocated_bytes(), 0u);
    for (std::size_t i = 0; i < num_dofs; ++i) {
        EXPECT_NEAR(dst[i], dst_ref[i], 1e-12) << "parallel warmup dof=" << i;
    }

    // Strict zero-malloc check on single-threaded execution.
    std::fill(dst.begin(), dst.end(), 0.0);
    {
        ZeroMallocGuard guard("matrix_free_loop_serial");
        keisan::matrix_free::matrix_free_loop<double, W>(
            mesh,
            cell_colors.view(),
            ifaces, iface_colors.view(),
            bfaces, bface_colors.view(),
            1, face_map,
            src, dst,
            [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
               keisan::matrix_free::EntityBatchView<const double, W> in,
               keisan::matrix_free::EntityBatchView<double, W> out) {
                for (std::size_t l = 0; l < in.active_lanes; ++l) {
                    out(0, l) = 2.0 * in(0, l) + in(1, l);
                    out(1, l) = in(0, l) + 3.0 * in(1, l);
                }
            },
            [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
               keisan::matrix_free::EntityBatchView<const double, W> in_m,
               keisan::matrix_free::EntityBatchView<const double, W> in_p,
               keisan::matrix_free::EntityBatchView<double, W> out_m,
               keisan::matrix_free::EntityBatchView<double, W> out_p) {
                for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                    const double jump = in_m(0, l) - in_p(0, l);
                    out_m(0, l) = 0.25 * jump;
                    out_p(0, l) = -0.25 * jump;
                }
            },
            [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
               keisan::matrix_free::EntityBatchView<const double, W> in_m,
               keisan::matrix_free::EntityBatchView<double, W> out_m) {
                for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                    out_m(0, l) = 0.5 * in_m(0, l);
                }
            },
            arena,
            1
        );
    }
    for (std::size_t i = 0; i < num_dofs; ++i) {
        EXPECT_NEAR(dst[i], dst_ref[i], 1e-12) << "serial dof=" << i;
    }

    // Now exercise the multi-threaded color-parallel path (warmed up so OpenMP runtime pool
    // initialization does not register as a library allocation).
    std::fill(dst.begin(), dst.end(), 0.0);
    keisan::matrix_free::matrix_free_loop<double, W>(
        mesh,
        cell_colors.view(),
        ifaces, iface_colors.view(),
        bfaces, bface_colors.view(),
        1, face_map,
        src, dst,
        [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
           keisan::matrix_free::EntityBatchView<const double, W> in,
           keisan::matrix_free::EntityBatchView<double, W> out) {
            for (std::size_t l = 0; l < in.active_lanes; ++l) {
                out(0, l) = 2.0 * in(0, l) + in(1, l);
                out(1, l) = in(0, l) + 3.0 * in(1, l);
            }
        },
        [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
           keisan::matrix_free::EntityBatchView<const double, W> in_m,
           keisan::matrix_free::EntityBatchView<const double, W> in_p,
           keisan::matrix_free::EntityBatchView<double, W> out_m,
           keisan::matrix_free::EntityBatchView<double, W> out_p) {
            for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                const double jump = in_m(0, l) - in_p(0, l);
                out_m(0, l) = 0.25 * jump;
                out_p(0, l) = -0.25 * jump;
            }
        },
        [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
           keisan::matrix_free::EntityBatchView<const double, W> in_m,
           keisan::matrix_free::EntityBatchView<double, W> out_m) {
            for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                out_m(0, l) = 0.5 * in_m(0, l);
            }
        },
        arena,
        max_threads
    );
    for (std::size_t i = 0; i < num_dofs; ++i) {
        EXPECT_NEAR(dst[i], dst_ref[i], 1e-12) << "parallel dof=" << i;
    }

    // Re-run multi-threaded with ZeroMallocGuard after OpenMP pool init.
    std::fill(dst.begin(), dst.end(), 0.0);
    {
        ZeroMallocGuard guard("matrix_free_loop_parallel_warm");
        keisan::matrix_free::matrix_free_loop<double, W>(
            mesh,
            cell_colors.view(),
            ifaces, iface_colors.view(),
            bfaces, bface_colors.view(),
            1, face_map,
            src, dst,
            [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
               keisan::matrix_free::EntityBatchView<const double, W> in,
               keisan::matrix_free::EntityBatchView<double, W> out) {
                for (std::size_t l = 0; l < in.active_lanes; ++l) {
                    out(0, l) = 2.0 * in(0, l) + in(1, l);
                    out(1, l) = in(0, l) + 3.0 * in(1, l);
                }
            },
            [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
               keisan::matrix_free::EntityBatchView<const double, W> in_m,
               keisan::matrix_free::EntityBatchView<const double, W> in_p,
               keisan::matrix_free::EntityBatchView<double, W> out_m,
               keisan::matrix_free::EntityBatchView<double, W> out_p) {
                for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                    const double jump = in_m(0, l) - in_p(0, l);
                    out_m(0, l) = 0.25 * jump;
                    out_p(0, l) = -0.25 * jump;
                }
            },
            [](std::size_t /*batch*/, std::span<const std::size_t> /*ids*/,
               keisan::matrix_free::EntityBatchView<const double, W> in_m,
               keisan::matrix_free::EntityBatchView<double, W> out_m) {
                for (std::size_t l = 0; l < in_m.active_lanes; ++l) {
                    out_m(0, l) = 0.5 * in_m(0, l);
                }
            },
            arena,
            max_threads
        );
    }

    for (std::size_t i = 0; i < num_dofs; ++i) {
        EXPECT_NEAR(dst[i], dst_ref[i], 1e-12) << "dof=" << i;
    }
}

TEST(MatrixFreeTest, HighDegreeColoringExceeds64Colors) {
    // 70 entities all sharing DoF 0 => must produce exactly 70 distinct colors, zero conflicts.
    constexpr std::size_t n = 70;
    std::vector<std::size_t> dofs(n, 0);
    keisan::matrix_free::MeshCellConnectivity mesh{n, 1, dofs};
    const auto part = keisan::matrix_free::build_cell_coloring(mesh, 1);
    EXPECT_EQ(part.num_colors(), n);
    for (std::size_t c = 0; c < part.num_colors(); ++c) {
        EXPECT_EQ(part.view().color_entities(c).size(), 1u);
    }
}
