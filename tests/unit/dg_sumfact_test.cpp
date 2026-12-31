#include <gtest/gtest.h>
#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/matrix_free.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using keisan::matrix_free::BoundaryFaceInfo;
using keisan::matrix_free::CentrosymmetryMode;
using keisan::matrix_free::ColorPartitionView;
using keisan::matrix_free::DgTensorExtents;
using keisan::matrix_free::EntityBatchView;
using keisan::matrix_free::EvenOddPairLayout;
using keisan::matrix_free::InteriorFaceInfo;
using keisan::matrix_free::MatrixFreeStatus;
using keisan::matrix_free::MeshCellConnectivity;
using keisan::matrix_free::TensorAxis;
using keisan::matrix_free::TensorAxisGeometry;
using keisan::matrix_free::boundary_face_loop;
using keisan::matrix_free::contract_axis;
using keisan::matrix_free::contract_axis_1d;
using keisan::matrix_free::contract_axis_2d;
using keisan::matrix_free::contract_axis_3d;
using keisan::matrix_free::even_odd_contract_axis;
using keisan::matrix_free::even_odd_contract_axis_1d;
using keisan::matrix_free::even_odd_contract_axis_2d;
using keisan::matrix_free::even_odd_contract_axis_3d;
using keisan::matrix_free::even_odd_mul_count;
using keisan::matrix_free::face_loop_scratch_size;
using keisan::matrix_free::interior_face_loop;
using keisan::matrix_free::interpolate_cell_to_face_trace;
using keisan::matrix_free::interpolate_face_trace_1d;
using keisan::matrix_free::interpolate_face_trace_2d;
using keisan::matrix_free::project_face_trace_to_cell;
using keisan::matrix_free::project_face_trace_1d;
using keisan::matrix_free::project_face_trace_2d;
using keisan::matrix_free::try_contract_axis;
using keisan::matrix_free::try_contract_axis_1d;
using keisan::matrix_free::try_contract_axis_2d;
using keisan::matrix_free::try_contract_axis_3d;
using keisan::matrix_free::try_even_odd_contract_axis;
using keisan::matrix_free::try_even_odd_contract_axis_1d;
using keisan::matrix_free::try_even_odd_contract_axis_2d;
using keisan::matrix_free::try_even_odd_contract_axis_3d;
using keisan::matrix_free::try_interpolate_cell_to_face_trace;
using keisan::matrix_free::try_interpolate_face_trace_1d;
using keisan::matrix_free::try_interpolate_face_trace_2d;
using keisan::matrix_free::try_project_face_trace_to_cell;
using keisan::matrix_free::try_project_face_trace_1d;
using keisan::matrix_free::try_project_face_trace_2d;

using keisan::matrix_free::detail::check_dg_batch_contract_args;
using keisan::matrix_free::detail::check_dg_operator_dims;
using keisan::matrix_free::detail::check_even_odd_pair_indices;
using keisan::matrix_free::detail::compute_dg_fiber_offset_checked;
using keisan::matrix_free::detail::compute_even_odd_pair_layout_checked;
using keisan::matrix_free::detail::compute_face_trace_geometry_checked;
using keisan::matrix_free::detail::compute_tensor_axis_geometry_checked;

template<typename T>
std::vector<T> make_centrosymmetric_op(
    std::size_t n_out,
    std::size_t n_in,
    std::size_t ld,
    CentrosymmetryMode mode,
    std::uint64_t seed
) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.5, 1.5);
    std::vector<T> mat(n_out * ld, static_cast<T>(0));
    const std::size_t half_rows = (n_out / 2) + (n_out & std::size_t{1});
    const std::size_t half_cols = (n_in / 2) + (n_in & std::size_t{1});
    const bool odd_rows = (n_out % 2) != 0;
    const bool odd_cols = (n_in % 2) != 0;
    const T sign = (mode == CentrosymmetryMode::symmetric) ? T{1} : T{-1};

    for (std::size_t i = 0; i < half_rows; ++i) {
        const std::size_t ri = (n_out - 1) - i;
        const std::size_t j_end = (odd_rows && i == ri) ? half_cols : n_in;
        for (std::size_t j = 0; j < j_end; ++j) {
            const std::size_t rj = (n_in - 1) - j;
            T v = static_cast<T>(dist(rng));
            if (mode == CentrosymmetryMode::skew_symmetric &&
                odd_rows && odd_cols && i == ri && j == rj) {
                v = T{0};
            }
            mat[i * ld + j] = v;
            mat[ri * ld + rj] = sign * v;
        }
    }
    return mat;
}

template<typename T, std::size_t LaneWidth>
void reference_contract_axis(
    const T* in_data,
    T* out_data,
    std::size_t active_lanes,
    const DgTensorExtents& ext,
    TensorAxis axis,
    const T* op,
    std::size_t n_out,
    std::size_t ld,
    bool accumulate
) {
    TensorAxisGeometry g{};
    ASSERT_EQ(compute_tensor_axis_geometry_checked(
                  ext.dim, static_cast<std::size_t>(axis),
                  ext.nx, ext.ny, ext.nz, n_out, g
              ),
              MatrixFreeStatus::ok);
    for (std::size_t o = 0; o < g.outer; ++o) {
        for (std::size_t ii = 0; ii < g.inner; ++ii) {
            for (std::size_t r = 0; r < g.n_out; ++r) {
                const std::size_t out_dof = (o * g.n_out + r) * g.inner + ii;
                for (std::size_t l = 0; l < active_lanes; ++l) {
                    T acc = accumulate ? out_data[out_dof * LaneWidth + l] : T{0};
                    for (std::size_t q = 0; q < g.n_in; ++q) {
                        const std::size_t in_dof = (o * g.n_in + q) * g.inner + ii;
                        acc += op[r * ld + q] * in_data[in_dof * LaneWidth + l];
                    }
                    out_data[out_dof * LaneWidth + l] = acc;
                }
            }
        }
    }
}

template<typename T>
constexpr T test_tol() noexcept {
    return std::is_same_v<T, float> ? static_cast<T>(2e-4f) : static_cast<T>(1e-11);
}

TEST(DgSumFactChecksTest, GeometryOverflowAndBounds) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    TensorAxisGeometry g{};

    EXPECT_EQ(compute_tensor_axis_geometry_checked(0, 0, 2, 2, 2, 2, g),
              MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(compute_tensor_axis_geometry_checked(4, 0, 2, 2, 2, 2, g),
              MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(compute_tensor_axis_geometry_checked(1, 1, 2, 2, 2, 2, g),
              MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(compute_tensor_axis_geometry_checked(2, 2, 2, 2, 2, 2, g),
              MatrixFreeStatus::invalid_dimension);

    // 3D (3, 4, 5) along Y -> inner=3, n_in=4, outer=5, n_out=6
    EXPECT_EQ(compute_tensor_axis_geometry_checked(3, 1, 3, 4, 5, 6, g),
              MatrixFreeStatus::ok);
    EXPECT_EQ(g.inner, 3u);
    EXPECT_EQ(g.n_in, 4u);
    EXPECT_EQ(g.outer, 5u);
    EXPECT_EQ(g.n_out, 6u);
    EXPECT_EQ(g.in_dofs, 60u);
    EXPECT_EQ(g.out_dofs, 90u);

    // Overflow checks
    EXPECT_EQ(compute_tensor_axis_geometry_checked(3, 0, 2, kMax, 2, 2, g),
              MatrixFreeStatus::overflow);
    EXPECT_EQ(compute_tensor_axis_geometry_checked(3, 2, kMax, 2, 2, 2, g),
              MatrixFreeStatus::overflow);
    EXPECT_EQ(compute_tensor_axis_geometry_checked(3, 1, 1024, 1024, 1024, kMax, g),
              MatrixFreeStatus::overflow);

    // Operator dimensions
    EXPECT_EQ(check_dg_operator_dims(4, 5, 4), MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(check_dg_operator_dims(4, 5, 5), MatrixFreeStatus::ok);
    EXPECT_EQ(check_dg_operator_dims(kMax, 2, kMax), MatrixFreeStatus::overflow);
    EXPECT_EQ(check_dg_operator_dims(0, 5, 0), MatrixFreeStatus::ok);

    // Batch contract arg checks
    EXPECT_EQ(compute_tensor_axis_geometry_checked(2, 0, 3, 4, 1, 5, g),
              MatrixFreeStatus::ok);
    EXPECT_EQ(check_dg_batch_contract_args(g, 12, 20, 4, 4, 3), MatrixFreeStatus::ok);
    EXPECT_EQ(check_dg_batch_contract_args(g, 12, 20, 0, 0, 3), MatrixFreeStatus::invalid_dimension);
    EXPECT_EQ(check_dg_batch_contract_args(g, 12, 20, 4, 5, 3), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(check_dg_batch_contract_args(g, 11, 20, 4, 4, 3), MatrixFreeStatus::size_too_small);
    EXPECT_EQ(check_dg_batch_contract_args(g, 12, 19, 4, 4, 3), MatrixFreeStatus::size_too_small);

    // Even-odd pairing layout & multiply count halving
    EvenOddPairLayout eo{};
    EXPECT_EQ(compute_even_odd_pair_layout_checked(4, 4, eo), MatrixFreeStatus::ok);
    EXPECT_EQ(eo.half_out, 2u);
    EXPECT_EQ(eo.half_in, 2u);
    EXPECT_FALSE(eo.has_mid_out);
    EXPECT_FALSE(eo.has_mid_in);
    EXPECT_EQ(eo.mul_count_per_fiber, 8u);
    EXPECT_EQ(even_odd_mul_count(6, 6), 18u);
    EXPECT_EQ(even_odd_mul_count(5, 5), 13u);
    EXPECT_EQ(even_odd_mul_count(4, 3), 6u);
    EXPECT_EQ(even_odd_mul_count(3, 4), 6u);
    EXPECT_EQ(even_odd_mul_count(1, 1), 1u);
    EXPECT_EQ(even_odd_mul_count(kMax, kMax), 0u);

    std::size_t ri = 0;
    std::size_t rj = 0;
    EXPECT_EQ(check_even_odd_pair_indices(5, 4, 1, 1, ri, rj), MatrixFreeStatus::ok);
    EXPECT_EQ(ri, 3u);
    EXPECT_EQ(rj, 2u);
    EXPECT_EQ(check_even_odd_pair_indices(5, 4, 2, 0, ri, rj), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(check_even_odd_pair_indices(4, 5, 0, 2, ri, rj), MatrixFreeStatus::out_of_range);

    // Fiber offset checked
    std::size_t off = 0;
    EXPECT_EQ(compute_dg_fiber_offset_checked(2, 5, 3, 4, 1, 3, 60, off), MatrixFreeStatus::ok);
    EXPECT_EQ(off, 34u);
    EXPECT_EQ(compute_dg_fiber_offset_checked(5, 5, 0, 4, 0, 3, 60, off), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(compute_dg_fiber_offset_checked(0, 5, 4, 4, 0, 3, 60, off), MatrixFreeStatus::out_of_range);
    EXPECT_EQ(compute_dg_fiber_offset_checked(0, 5, 0, 4, 3, 3, 60, off), MatrixFreeStatus::out_of_range);

    // Face trace geometry
    std::size_t norm_axis = 0;
    std::size_t side = 0;
    EXPECT_EQ(compute_face_trace_geometry_checked(3, 3, 2, 4, 5, norm_axis, side, g),
              MatrixFreeStatus::ok);
    EXPECT_EQ(norm_axis, 1u);
    EXPECT_EQ(side, 1u);
    EXPECT_EQ(g.in_dofs, 40u);
    EXPECT_EQ(g.out_dofs, 10u);
    EXPECT_EQ(compute_face_trace_geometry_checked(2, 4, 3, 3, 1, norm_axis, side, g),
              MatrixFreeStatus::out_of_range);
}

TEST(DgSumFactTest, ContractAxis1D2D3DRectangularPaddedLdAndTailLanes) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t W = 4;
    std::mt19937_64 rng(0xD65001ULL);
    std::uniform_real_distribution<double> dist(-2.0, 2.0);

    // 3D (nx=3, ny=4, nz=2) -> test all 3 axes with rectangular ops and padded ld
    const DgTensorExtents ext3 = DgTensorExtents::make_3d(3, 4, 2);
    const std::size_t in_dofs = 3 * 4 * 2;
    for (TensorAxis axis : {TensorAxis::X, TensorAxis::Y, TensorAxis::Z}) {
        const std::size_t n_in = (axis == TensorAxis::X) ? 3 : ((axis == TensorAxis::Y) ? 4 : 2);
        const std::size_t n_out = n_in + 2;
        const std::size_t ld = n_in + 3;
        const std::size_t out_dofs = (in_dofs / n_in) * n_out;

        std::vector<double> op(n_out * ld, 999.0);
        for (std::size_t r = 0; r < n_out; ++r) {
            for (std::size_t q = 0; q < n_in; ++q) {
                op[r * ld + q] = dist(rng);
            }
        }

        // Test full batch (active=W) and partial tail batch (active=2) with NaN in inactive lanes
        for (std::size_t active : {W, std::size_t{2}, std::size_t{1}}) {
            std::vector<double> in_buf(in_dofs * W, std::numeric_limits<double>::quiet_NaN());
            for (std::size_t d = 0; d < in_dofs; ++d) {
                for (std::size_t l = 0; l < active; ++l) {
                    in_buf[d * W + l] = dist(rng);
                }
            }
            const double sentinel = -777.0;
            std::vector<double> out_buf(out_dofs * W, sentinel);
            std::vector<double> ref_buf(out_dofs * W, sentinel);

            const EntityBatchView<const double, W> in_v{in_buf.data(), in_dofs, active};
            const EntityBatchView<double, W> out_v{out_buf.data(), out_dofs, active};

            {
                ZeroMallocGuard guard("contract_axis_overwrite");
                ASSERT_EQ((try_contract_axis<double, W>(in_v, out_v, ext3, axis, op.data(), n_out, ld, false)),
                          MatrixFreeStatus::ok);
            }
            reference_contract_axis<double, W>(
                in_buf.data(), ref_buf.data(), active, ext3, axis, op.data(), n_out, ld, false
            );
            for (std::size_t d = 0; d < out_dofs; ++d) {
                for (std::size_t l = 0; l < active; ++l) {
                    EXPECT_NEAR(out_buf[d * W + l], ref_buf[d * W + l], test_tol<double>());
                }
                for (std::size_t l = active; l < W; ++l) {
                    EXPECT_DOUBLE_EQ(out_buf[d * W + l], 0.0);
                }
            }

            // Accumulate mode preserves inactive tail lanes untouched
            std::fill(out_buf.begin(), out_buf.end(), 1.25);
            std::fill(ref_buf.begin(), ref_buf.end(), 1.25);
            for (std::size_t d = 0; d < out_dofs; ++d) {
                for (std::size_t l = active; l < W; ++l) {
                    out_buf[d * W + l] = sentinel;
                }
            }
            {
                ZeroMallocGuard guard("contract_axis_accumulate");
                ASSERT_EQ((try_contract_axis<double, W>(in_v, out_v, ext3, axis, op.data(), n_out, ld, true)),
                          MatrixFreeStatus::ok);
            }
            reference_contract_axis<double, W>(
                in_buf.data(), ref_buf.data(), active, ext3, axis, op.data(), n_out, ld, true
            );
            for (std::size_t d = 0; d < out_dofs; ++d) {
                for (std::size_t l = 0; l < active; ++l) {
                    EXPECT_NEAR(out_buf[d * W + l], ref_buf[d * W + l], test_tol<double>());
                }
                for (std::size_t l = active; l < W; ++l) {
                    EXPECT_DOUBLE_EQ(out_buf[d * W + l], sentinel);
                }
            }
        }
    }

    // Exercise 1D, 2D, and 3D convenience wrappers (including throwing forms)
    const std::array<double, 6> op2x3{1.0, -2.0, 0.5, 0.25, 1.5, -1.0};
    std::vector<double> in1d(3 * W, 1.0);
    std::vector<double> out1d(2 * W, 0.0);
    contract_axis_1d<double, W>(
        EntityBatchView<const double, W>{in1d.data(), 3, W},
        EntityBatchView<double, W>{out1d.data(), 2, W},
        3, op2x3.data(), 2, 3
    );
    EXPECT_NEAR(out1d[0], -0.5, test_tol<double>());
    EXPECT_NEAR(out1d[W], 0.75, test_tol<double>());

    std::vector<double> in2d(6 * W, 2.0);
    std::vector<double> out2d(4 * W, 0.0);
    contract_axis_2d<double, W>(
        EntityBatchView<const double, W>{in2d.data(), 6, W},
        EntityBatchView<double, W>{out2d.data(), 4, W},
        3, 2, TensorAxis::X, op2x3.data(), 2, 3
    );
    EXPECT_NEAR(out2d[0], -1.0, test_tol<double>());

    std::vector<double> in3d(6 * W, 1.0);
    std::vector<double> out3d(4 * W, 0.0);
    contract_axis_3d<double, W>(
        EntityBatchView<const double, W>{in3d.data(), 6, W},
        EntityBatchView<double, W>{out3d.data(), 4, W},
        1, 3, 2, TensorAxis::Y, op2x3.data(), 2, 3
    );
    EXPECT_NEAR(out3d[0], -0.5, test_tol<double>());

    // Non-power-of-two LaneWidth < SIMD width (e.g. LaneWidth=3 on AVX2 double)
    std::vector<double> in_w3(3 * 3, 1.0);
    std::vector<double> out_w3(2 * 3, 5.0);
    ASSERT_EQ((try_contract_axis_1d<double, 3>(
                   EntityBatchView<const double, 3>{in_w3.data(), 3, 2},
                   EntityBatchView<double, 3>{out_w3.data(), 2, 2},
                   3, op2x3.data(), 2, 3, false
               )),
              MatrixFreeStatus::ok);
    EXPECT_NEAR(out_w3[0], -0.5, test_tol<double>());
    EXPECT_NEAR(out_w3[1], -0.5, test_tol<double>());
    EXPECT_DOUBLE_EQ(out_w3[2], 0.0);
    EXPECT_NEAR(out_w3[3], 0.75, test_tol<double>());
    EXPECT_NEAR(out_w3[4], 0.75, test_tol<double>());
    EXPECT_DOUBLE_EQ(out_w3[5], 0.0);
}

TEST(DgSumFactTest, EvenOddSymmetricAndSkewEvenOddRectangularAndLargeChunk) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t W = 8;
    std::mt19937_64 rng(0xE0E001ULL);
    std::uniform_real_distribution<double> dist(-1.5, 1.5);

    const std::array<std::pair<std::size_t, std::size_t>, 7> shapes{{
        {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 3}, {4, 5}, {35, 34}
    }};

    for (CentrosymmetryMode mode : {CentrosymmetryMode::symmetric, CentrosymmetryMode::skew_symmetric}) {
        for (const auto& [n_out, n_in] : shapes) {
            const std::size_t ld = n_in + 2;
            const auto op = make_centrosymmetric_op<float>(
                n_out, n_in, ld, mode, 0xABC000ULL + n_out * 31u + n_in + static_cast<std::size_t>(mode)
            );
            const std::size_t ny = (n_in <= 5) ? 2 : 1;
            const DgTensorExtents ext = DgTensorExtents::make_2d(n_in, ny);
            const std::size_t in_dofs = n_in * ny;
            const std::size_t out_dofs = n_out * ny;

            for (std::size_t active : {W, std::size_t{5}, std::size_t{1}}) {
                std::vector<float> in_buf(in_dofs * W, std::numeric_limits<float>::quiet_NaN());
                for (std::size_t d = 0; d < in_dofs; ++d) {
                    for (std::size_t l = 0; l < active; ++l) {
                        in_buf[d * W + l] = static_cast<float>(dist(rng));
                    }
                }
                std::vector<float> out_eo(out_dofs * W, -99.0f);
                std::vector<float> out_ref(out_dofs * W, -99.0f);

                const EntityBatchView<const float, W> in_v{in_buf.data(), in_dofs, active};
                const EntityBatchView<float, W> out_v{out_eo.data(), out_dofs, active};
                {
                    ZeroMallocGuard guard("even_odd_contract_axis");
                    ASSERT_EQ((try_even_odd_contract_axis<float, W>(
                                   in_v, out_v, ext, TensorAxis::X, op.data(), n_out, ld, mode, 1e-5f, false
                               )),
                              MatrixFreeStatus::ok);
                }
                reference_contract_axis<float, W>(
                    in_buf.data(), out_ref.data(), active, ext, TensorAxis::X, op.data(), n_out, ld, false
                );
                for (std::size_t d = 0; d < out_dofs; ++d) {
                    for (std::size_t l = 0; l < active; ++l) {
                        EXPECT_NEAR(out_eo[d * W + l], out_ref[d * W + l], test_tol<float>());
                    }
                    for (std::size_t l = active; l < W; ++l) {
                        EXPECT_FLOAT_EQ(out_eo[d * W + l], 0.0f);
                    }
                }
            }
        }
    }

    // Convenience wrappers (1D/2D/3D) with double
    const auto sym3 = make_centrosymmetric_op<double>(3, 3, 3, CentrosymmetryMode::symmetric, 11);
    const auto skew4 = make_centrosymmetric_op<double>(4, 4, 4, CentrosymmetryMode::skew_symmetric, 12);
    std::vector<double> in_s(3 * 4, 1.0);
    std::vector<double> out_s(3 * 4, 0.0);
    std::vector<double> ref_s(3 * 4, 0.0);
    ASSERT_EQ((try_even_odd_contract_axis_1d<double, 4>(
                   EntityBatchView<const double, 4>{in_s.data(), 3, 4},
                   EntityBatchView<double, 4>{out_s.data(), 3, 4},
                   3, sym3.data(), 3, 3, CentrosymmetryMode::symmetric
               )),
              MatrixFreeStatus::ok);
    reference_contract_axis<double, 4>(
        in_s.data(), ref_s.data(), 4, DgTensorExtents::make_1d(3), TensorAxis::X, sym3.data(), 3, 3, false
    );
    for (std::size_t i = 0; i < out_s.size(); ++i) {
        EXPECT_NEAR(out_s[i], ref_s[i], test_tol<double>());
    }

    std::vector<double> in_2d(8 * 4, 0.5);
    std::vector<double> out_2d(8 * 4, 0.25);
    std::vector<double> ref_2d(8 * 4, 0.25);
    even_odd_contract_axis_2d<double, 4>(
        EntityBatchView<const double, 4>{in_2d.data(), 8, 4},
        EntityBatchView<double, 4>{out_2d.data(), 8, 4},
        2, 4, TensorAxis::Y, skew4.data(), 4, 4, CentrosymmetryMode::skew_symmetric, 1e-12, true
    );
    reference_contract_axis<double, 4>(
        in_2d.data(), ref_2d.data(), 4, DgTensorExtents::make_2d(2, 4), TensorAxis::Y, skew4.data(), 4, 4, true
    );
    for (std::size_t i = 0; i < out_2d.size(); ++i) {
        EXPECT_NEAR(out_2d[i], ref_2d[i], test_tol<double>());
    }

    std::vector<double> in_3d(16 * 4, -0.75);
    std::vector<double> out_3d(16 * 4, 0.0);
    std::vector<double> ref_3d(16 * 4, 0.0);
    even_odd_contract_axis_3d<double, 4>(
        EntityBatchView<const double, 4>{in_3d.data(), 16, 4},
        EntityBatchView<double, 4>{out_3d.data(), 16, 4},
        2, 2, 4, TensorAxis::Z, skew4.data(), 4, 4, CentrosymmetryMode::skew_symmetric
    );
    reference_contract_axis<double, 4>(
        in_3d.data(), ref_3d.data(), 4, DgTensorExtents::make_3d(2, 2, 4), TensorAxis::Z, skew4.data(), 4, 4, false
    );
    for (std::size_t i = 0; i < out_3d.size(); ++i) {
        EXPECT_NEAR(out_3d[i], ref_3d[i], test_tol<double>());
    }
}

TEST(DgSumFactTest, RejectsNonCentrosymmetricOverlapAndBadArgs) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t W = 4;
    std::vector<double> in_buf(4 * W, 1.0);
    std::vector<double> out_buf(4 * W, 42.0);
    const std::array<double, 16> bad_op{
        1.0, 2.0, 3.0, 4.0,
        5.0, 6.0, 7.0, 8.0,
        8.0, 7.0, 6.0, 5.0,
        4.0, 3.0, 2.0, 99.0 // breaks symmetry
    };

    const EntityBatchView<const double, W> in_v{in_buf.data(), 4, W};
    const EntityBatchView<double, W> out_v{out_buf.data(), 4, W};
    EXPECT_EQ((try_even_odd_contract_axis_1d<double, W>(
                   in_v, out_v, 4, bad_op.data(), 4, 4, CentrosymmetryMode::symmetric
               )),
              MatrixFreeStatus::not_centrosymmetric);
    // Output must remain untouched on error.
    for (double v : out_buf) {
        EXPECT_DOUBLE_EQ(v, 42.0);
    }

    // Valid symmetric matrix rejected in skew_symmetric mode.
    const auto sym = make_centrosymmetric_op<double>(4, 4, 4, CentrosymmetryMode::symmetric, 77);
    EXPECT_EQ((try_even_odd_contract_axis_1d<double, W>(
                   in_v, out_v, 4, sym.data(), 4, 4, CentrosymmetryMode::skew_symmetric
               )),
              MatrixFreeStatus::not_centrosymmetric);

    // Non-finite entry rejected.
    auto nan_op = sym;
    nan_op[5] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_EQ((try_even_odd_contract_axis_1d<double, W>(
                   in_v, out_v, 4, nan_op.data(), 4, 4, CentrosymmetryMode::symmetric
               )),
              MatrixFreeStatus::not_centrosymmetric);

    // Overlapping in/out rejected.
    EXPECT_EQ((try_contract_axis_1d<double, W>(
                   EntityBatchView<const double, W>{out_buf.data(), 4, W},
                   out_v, 4, sym.data(), 4, 4
               )),
              MatrixFreeStatus::invalid_dimension);

    // Mismatched active lanes rejected.
    EXPECT_EQ((try_contract_axis_1d<double, W>(
                   EntityBatchView<const double, W>{in_buf.data(), 4, 3},
                   out_v, 4, sym.data(), 4, 4
               )),
              MatrixFreeStatus::invalid_dimension);

    // Out-of-range active_lanes rejected.
    EXPECT_EQ((try_contract_axis_1d<double, W>(
                   EntityBatchView<const double, W>{in_buf.data(), 4, W + 1},
                   EntityBatchView<double, W>{out_buf.data(), 4, W + 1},
                   4, sym.data(), 4, 4
               )),
              MatrixFreeStatus::out_of_range);

#if !defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS)
    EXPECT_THROW(
        even_odd_contract_axis_1d<double>(
            in_v, out_v, 4, bad_op.data(), 4, 4, CentrosymmetryMode::symmetric
        ),
        std::invalid_argument
    );
#endif
}

TEST(DgSumFactTest, VolumeFaceTraceRoundTripAndFaceLoopsComposition) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t W = 4;
    const DgTensorExtents ext = DgTensorExtents::make_3d(3, 2, 2);
    const std::size_t cell_dofs = 12;

    std::vector<double> cell_in(cell_dofs * W, 0.0);
    for (std::size_t d = 0; d < cell_dofs; ++d) {
        for (std::size_t l = 0; l < W; ++l) {
            cell_in[d * W + l] = static_cast<double>(d + 1) + 0.1 * static_cast<double>(l);
        }
    }

    // Volume -> face trace -> transpose projection adjoint identity:
    // <I_f u, g>_face == <u, I_f^T g>_cell
    for (std::size_t lf = 0; lf < 6; ++lf) {
        const std::size_t n_norm = (lf / 2 == 0) ? 3 : 2;
        const std::size_t face_dofs = cell_dofs / n_norm;
        std::vector<double> weights(n_norm);
        for (std::size_t q = 0; q < n_norm; ++q) {
            weights[q] = 0.3 * static_cast<double>(q + 1) - 0.15;
        }
        std::vector<double> face_u(face_dofs * W, 0.0);
        std::vector<double> face_g(face_dofs * W, 0.0);
        std::vector<double> cell_p(cell_dofs * W, 0.0);
        for (std::size_t i = 0; i < face_g.size(); ++i) {
            face_g[i] = 0.25 * static_cast<double>((i % 7) + 1);
        }

        {
            ZeroMallocGuard guard("volume_face_trace");
            ASSERT_EQ((try_interpolate_cell_to_face_trace<double, W>(
                           EntityBatchView<const double, W>{cell_in.data(), cell_dofs, 3},
                           EntityBatchView<double, W>{face_u.data(), face_dofs, 3},
                           ext, lf, weights, false
                       )),
                      MatrixFreeStatus::ok);
            ASSERT_EQ((try_project_face_trace_to_cell<double, W>(
                           EntityBatchView<const double, W>{face_g.data(), face_dofs, 3},
                           EntityBatchView<double, W>{cell_p.data(), cell_dofs, 3},
                           ext, lf, weights, false
                       )),
                      MatrixFreeStatus::ok);
        }
        for (std::size_t l = 0; l < 3; ++l) {
            double lhs = 0.0;
            double rhs = 0.0;
            for (std::size_t fd = 0; fd < face_dofs; ++fd) {
                lhs += face_u[fd * W + l] * face_g[fd * W + l];
            }
            for (std::size_t cd = 0; cd < cell_dofs; ++cd) {
                rhs += cell_in[cd * W + l] * cell_p[cd * W + l];
            }
            EXPECT_NEAR(lhs, rhs, 1e-11);
        }
    }

    // Compose 1D & 2D face trace interpolation/projection inside interior_face_loop
    // and boundary_face_loop (2x1 grid of 2D DG cells with 2x2 faces = 4 DoFs/face).
    constexpr std::size_t n_cells = 4;
    constexpr std::size_t n_dofs_cell = 8; // 2x4 local layout -> 4 DoFs per face
    constexpr std::size_t n_dofs_face = 4; // 2x2 face for 2D face trace helpers
    std::vector<std::size_t> cell_dofs_tbl(n_cells * n_dofs_cell);
    for (std::size_t i = 0; i < cell_dofs_tbl.size(); ++i) {
        cell_dofs_tbl[i] = i;
    }
    const MeshCellConnectivity mesh{n_cells, n_dofs_cell, cell_dofs_tbl};

    auto face_map = [](std::uint32_t lf, std::size_t fd, std::uint32_t orient) -> std::size_t {
        const std::size_t idx = (orient == 0u) ? fd : ((n_dofs_face - 1) - fd);
        return static_cast<std::size_t>(lf) * n_dofs_face + idx;
    };

    const std::array<InteriorFaceInfo, 2> ifaces{{
        {0, 1, 1u, 0u, 0u},
        {2, 3, 1u, 0u, 1u}
    }};
    const std::array<std::size_t, 2> iface_ids{0, 1};
    const std::array<std::size_t, 2> iface_offs{0, 2};
    const ColorPartitionView iface_colors{iface_ids, iface_offs};

    const std::array<BoundaryFaceInfo, 2> bfaces{{
        {0, 0u, 1u},
        {3, 1u, 2u}
    }};
    const std::array<std::size_t, 2> bface_ids{0, 1};
    const std::array<std::size_t, 2> bface_offs{0, 2};
    const ColorPartitionView bface_colors{bface_ids, bface_offs};

    const std::array<double, 4> interp_x{1.0, 0.0, 0.25, 0.75};
    const std::array<double, 4> interp_y{0.8, 0.2, 0.1, 0.9};
    const std::array<double, 4> proj_x{1.0, 0.25, 0.0, 0.75};
    const std::array<double, 4> proj_y{0.8, 0.1, 0.2, 0.9};

    std::vector<double> global_src(n_cells * n_dofs_cell, 0.0);
    for (std::size_t i = 0; i < global_src.size(); ++i) {
        global_src[i] = 0.5 + 0.125 * static_cast<double>(i);
    }
    std::vector<double> global_dst(global_src.size(), 0.0);
    std::vector<double> global_ref(global_src.size(), 0.0);

    constexpr std::size_t max_threads = 2;
    std::vector<double> scratch(face_loop_scratch_size<double, W>(n_dofs_face, max_threads), 0.0);

#if defined(_OPENMP)
    int warmup_sum = 0;
    #pragma omp parallel reduction(+:warmup_sum)
    { warmup_sum += 1; }
    (void)warmup_sum;
#endif
    {
        ZeroMallocGuard guard("face_loops_with_dg_trace");
        interior_face_loop<double, W>(
            mesh, ifaces, iface_colors, n_dofs_face, face_map,
            global_src, global_dst,
            [&](std::size_t,
                std::span<const std::size_t>,
                EntityBatchView<const double, W> in_m,
                EntityBatchView<const double, W> in_p,
                EntityBatchView<double, W> out_m,
                EntityBatchView<double, W> out_p) {
                std::array<double, n_dofs_face * W> qm{};
                std::array<double, n_dofs_face * W> qp{};
                std::array<double, n_dofs_face * W> tmp{};
                std::array<double, n_dofs_face * W> fm{};
                std::array<double, n_dofs_face * W> fp{};
                const std::size_t act = in_m.active_lanes;
                const EntityBatchView<double, W> qm_v{qm.data(), n_dofs_face, act};
                const EntityBatchView<double, W> qp_v{qp.data(), n_dofs_face, act};
                const EntityBatchView<double, W> tmp_v{tmp.data(), n_dofs_face, act};
                EntityBatchView<double, W> fm_v{fm.data(), n_dofs_face, act};
                EntityBatchView<double, W> fp_v{fp.data(), n_dofs_face, act};

                interpolate_face_trace_2d<double, W>(
                    in_m, qm_v, tmp_v, 2, 2, 2, 2, interp_x.data(), 2, interp_y.data(), 2
                );
                interpolate_face_trace_2d<double, W>(
                    in_p, qp_v, tmp_v, 2, 2, 2, 2, interp_x.data(), 2, interp_y.data(), 2
                );
                for (std::size_t fd = 0; fd < n_dofs_face; ++fd) {
                    for (std::size_t l = 0; l < act; ++l) {
                        const double jump = qm_v(fd, l) - qp_v(fd, l);
                        fm_v(fd, l) = 0.5 * jump;
                        fp_v(fd, l) = -0.5 * jump;
                    }
                }
                project_face_trace_2d<double, W>(
                    EntityBatchView<const double, W>{fm.data(), n_dofs_face, act},
                    out_m, tmp_v, 2, 2, 2, 2, proj_x.data(), 2, proj_y.data(), 2
                );
                project_face_trace_2d<double, W>(
                    EntityBatchView<const double, W>{fp.data(), n_dofs_face, act},
                    out_p, tmp_v, 2, 2, 2, 2, proj_x.data(), 2, proj_y.data(), 2
                );
            },
            scratch, max_threads, 2
        );

        boundary_face_loop<double, W>(
            mesh, bfaces, bface_colors, n_dofs_face, face_map,
            global_src, global_dst,
            [&](std::size_t,
                std::span<const std::size_t>,
                EntityBatchView<const double, W> in_m,
                EntityBatchView<double, W> out_m) {
                std::array<double, n_dofs_face * W> qm{};
                const std::size_t act = in_m.active_lanes;
                const EntityBatchView<double, W> qm_v{qm.data(), n_dofs_face, act};
                const std::array<double, 16> op4{
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    0.0, 0.0, 0.0, 1.0
                };
                interpolate_face_trace_1d<double, W>(in_m, qm_v, 4, 4, op4.data(), 4);
                project_face_trace_1d<double, W>(
                    EntityBatchView<const double, W>{qm.data(), n_dofs_face, act},
                    out_m, 4, 4, op4.data(), 4
                );
            },
            scratch, max_threads, 2
        );
    }

    // Serial reference with LaneWidth = 1
    std::vector<double> scratch_ref(face_loop_scratch_size<double, 1>(n_dofs_face, 1), 0.0);
    interior_face_loop<double, 1>(
        mesh, ifaces, iface_colors, n_dofs_face, face_map,
        global_src, global_ref,
        [&](std::size_t,
            std::span<const std::size_t>,
            EntityBatchView<const double, 1> in_m,
            EntityBatchView<const double, 1> in_p,
            EntityBatchView<double, 1> out_m,
            EntityBatchView<double, 1> out_p) {
            std::array<double, n_dofs_face> qm{};
            std::array<double, n_dofs_face> qp{};
            std::array<double, n_dofs_face> tmp{};
            std::array<double, n_dofs_face> fm{};
            std::array<double, n_dofs_face> fp{};
            const EntityBatchView<double, 1> qm_v{qm.data(), n_dofs_face, 1};
            const EntityBatchView<double, 1> qp_v{qp.data(), n_dofs_face, 1};
            const EntityBatchView<double, 1> tmp_v{tmp.data(), n_dofs_face, 1};
            EntityBatchView<double, 1> fm_v{fm.data(), n_dofs_face, 1};
            EntityBatchView<double, 1> fp_v{fp.data(), n_dofs_face, 1};
            interpolate_face_trace_2d<double, 1>(
                in_m, qm_v, tmp_v, 2, 2, 2, 2, interp_x.data(), 2, interp_y.data(), 2
            );
            interpolate_face_trace_2d<double, 1>(
                in_p, qp_v, tmp_v, 2, 2, 2, 2, interp_x.data(), 2, interp_y.data(), 2
            );
            for (std::size_t fd = 0; fd < n_dofs_face; ++fd) {
                const double jump = qm_v(fd, 0) - qp_v(fd, 0);
                fm_v(fd, 0) = 0.5 * jump;
                fp_v(fd, 0) = -0.5 * jump;
            }
            project_face_trace_2d<double, 1>(
                EntityBatchView<const double, 1>{fm.data(), n_dofs_face, 1},
                out_m, tmp_v, 2, 2, 2, 2, proj_x.data(), 2, proj_y.data(), 2
            );
            project_face_trace_2d<double, 1>(
                EntityBatchView<const double, 1>{fp.data(), n_dofs_face, 1},
                out_p, tmp_v, 2, 2, 2, 2, proj_x.data(), 2, proj_y.data(), 2
            );
        },
        scratch_ref, 1, 2
    );
    boundary_face_loop<double, 1>(
        mesh, bfaces, bface_colors, n_dofs_face, face_map,
        global_src, global_ref,
        [&](std::size_t,
            std::span<const std::size_t>,
            EntityBatchView<const double, 1> in_m,
            EntityBatchView<double, 1> out_m) {
            for (std::size_t fd = 0; fd < n_dofs_face; ++fd) {
                out_m(fd, 0) = in_m(fd, 0);
            }
        },
        scratch_ref, 1, 2
    );

    for (std::size_t i = 0; i < global_dst.size(); ++i) {
        EXPECT_NEAR(global_dst[i], global_ref[i], 1e-12);
    }
}

} // namespace
