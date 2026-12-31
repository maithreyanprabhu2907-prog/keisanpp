#include "common.hpp"

#include <keisan/matrix_free.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using namespace keisan_diff;
using keisan::matrix_free::CentrosymmetryMode;
using keisan::matrix_free::DgTensorExtents;
using keisan::matrix_free::EntityBatchView;
using keisan::matrix_free::MatrixFreeStatus;
using keisan::matrix_free::TensorAxis;
using keisan::matrix_free::try_contract_axis;
using keisan::matrix_free::try_even_odd_contract_axis;
using keisan::matrix_free::try_interpolate_face_trace_2d;
using keisan::matrix_free::try_project_face_trace_2d;

template<typename T>
RowMajorMatrix<T> make_centrosymmetric_eigen(
    Rng& rng,
    std::size_t n_out,
    std::size_t n_in,
    CentrosymmetryMode mode
) {
    RowMajorMatrix<T> m(static_cast<Eigen::Index>(n_out), static_cast<Eigen::Index>(n_in));
    m.setZero();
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
            T v = rng.uniform<T>(T{-1.5}, T{1.5});
            if (mode == CentrosymmetryMode::skew_symmetric &&
                odd_rows && odd_cols && i == ri && j == rj) {
                v = T{0};
            }
            m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
            m(static_cast<Eigen::Index>(ri), static_cast<Eigen::Index>(rj)) = sign * v;
        }
    }
    return m;
}

template<typename T, std::size_t LaneWidth>
void run_contract_axis_eigen_case(
    std::size_t dim,
    std::size_t nx,
    std::size_t ny,
    std::size_t nz,
    TensorAxis axis,
    std::size_t n_out,
    std::size_t active,
    std::uint64_t seed
) {
    Rng rng(seed);
    const std::size_t eff_ny = (dim >= 2) ? ny : 1;
    const std::size_t eff_nz = (dim == 3) ? nz : 1;
    const DgTensorExtents ext{dim, nx, eff_ny, eff_nz};
    const std::size_t n_in = (axis == TensorAxis::X) ? nx : ((axis == TensorAxis::Y) ? eff_ny : eff_nz);
    const std::size_t in_dofs = nx * eff_ny * eff_nz;
    const std::size_t out_dofs = (in_dofs / n_in) * n_out;
    const std::size_t ld = n_in + 2;

    const auto M = make_row_major_matrix<T>(rng, n_out, n_in, T{-1.5}, T{1.5});
    std::vector<T> op(n_out * ld, T{123});
    for (std::size_t r = 0; r < n_out; ++r) {
        for (std::size_t c = 0; c < n_in; ++c) {
            op[r * ld + c] = M(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
        }
    }

    std::vector<T> in_soa(in_dofs * LaneWidth, std::numeric_limits<T>::quiet_NaN());
    std::vector<std::vector<T>> in_lanes(active, std::vector<T>(in_dofs));
    for (std::size_t l = 0; l < active; ++l) {
        for (std::size_t d = 0; d < in_dofs; ++d) {
            const T v = rng.uniform<T>(T{-2}, T{2});
            in_lanes[l][d] = v;
            in_soa[d * LaneWidth + l] = v;
        }
    }

    std::vector<T> out_soa(out_dofs * LaneWidth, T{-99});
    ASSERT_EQ((try_contract_axis<T, LaneWidth>(
                   EntityBatchView<const T, LaneWidth>{in_soa.data(), in_dofs, active},
                   EntityBatchView<T, LaneWidth>{out_soa.data(), out_dofs, active},
                   ext, axis, op.data(), n_out, ld, false
               )),
              MatrixFreeStatus::ok);

    const keisan::Axis k_axis = static_cast<keisan::Axis>(static_cast<std::size_t>(axis));
    for (std::size_t l = 0; l < active; ++l) {
        const auto expected = eigen_contract_reference(k_axis, M, in_lanes[l], nx, eff_ny, eff_nz);
        std::vector<T> actual(out_dofs);
        for (std::size_t d = 0; d < out_dofs; ++d) {
            actual[d] = out_soa[d * LaneWidth + l];
        }
        expect_vectors_near(actual, expected, Tolerance::for_type<T>(), "dg contract_axis");
    }
    for (std::size_t d = 0; d < out_dofs; ++d) {
        for (std::size_t l = active; l < LaneWidth; ++l) {
            EXPECT_EQ(out_soa[d * LaneWidth + l], T{0});
        }
    }
}

template<typename T, std::size_t LaneWidth>
void run_even_odd_eigen_case(
    std::size_t n_out,
    std::size_t n_in,
    CentrosymmetryMode mode,
    std::size_t active,
    std::uint64_t seed
) {
    Rng rng(seed);
    const std::size_t ny = (n_in <= 9) ? 3 : 1;
    const std::size_t nz = (n_in <= 5) ? 2 : 1;
    const DgTensorExtents ext = DgTensorExtents::make_3d(n_in, ny, nz);
    const std::size_t in_dofs = n_in * ny * nz;
    const std::size_t out_dofs = n_out * ny * nz;
    const std::size_t ld = n_in + 1;

    const auto M = make_centrosymmetric_eigen<T>(rng, n_out, n_in, mode);
    std::vector<T> op(n_out * ld, T{-77});
    for (std::size_t r = 0; r < n_out; ++r) {
        for (std::size_t c = 0; c < n_in; ++c) {
            op[r * ld + c] = M(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c));
        }
    }

    std::vector<T> in_soa(in_dofs * LaneWidth, std::numeric_limits<T>::quiet_NaN());
    std::vector<std::vector<T>> in_lanes(active, std::vector<T>(in_dofs));
    for (std::size_t l = 0; l < active; ++l) {
        for (std::size_t d = 0; d < in_dofs; ++d) {
            const T v = rng.uniform<T>(T{-2}, T{2});
            in_lanes[l][d] = v;
            in_soa[d * LaneWidth + l] = v;
        }
    }

    std::vector<T> out_soa(out_dofs * LaneWidth, T{0});
    const T tol = std::numeric_limits<T>::epsilon() * static_cast<T>(100);
    ASSERT_EQ((try_even_odd_contract_axis<T, LaneWidth>(
                   EntityBatchView<const T, LaneWidth>{in_soa.data(), in_dofs, active},
                   EntityBatchView<T, LaneWidth>{out_soa.data(), out_dofs, active},
                   ext, TensorAxis::X, op.data(), n_out, ld, mode, tol, false
               )),
              MatrixFreeStatus::ok);

    for (std::size_t l = 0; l < active; ++l) {
        const auto expected = eigen_contract_reference(keisan::Axis::X, M, in_lanes[l], n_in, ny, nz);
        std::vector<T> actual(out_dofs);
        for (std::size_t d = 0; d < out_dofs; ++d) {
            actual[d] = out_soa[d * LaneWidth + l];
        }
        expect_vectors_near(actual, expected, Tolerance::for_type<T>(), "dg even_odd_contract_axis");
    }
}

TEST(EigenDgSumFactTest, ContractAxis1D2D3DDoubleAndFloat) {
    KEISAN_CONTRACT("matrix_free.checks");
    run_contract_axis_eigen_case<double, 4>(1, 5, 1, 1, TensorAxis::X, 7, 4, kDefaultSeed + 1);
    run_contract_axis_eigen_case<double, 4>(1, 4, 1, 1, TensorAxis::X, 3, 2, kDefaultSeed + 2);
    run_contract_axis_eigen_case<double, 4>(2, 4, 5, 1, TensorAxis::X, 6, 3, kDefaultSeed + 3);
    run_contract_axis_eigen_case<double, 4>(2, 4, 5, 1, TensorAxis::Y, 3, 4, kDefaultSeed + 4);
    run_contract_axis_eigen_case<double, 4>(3, 3, 4, 5, TensorAxis::X, 4, 4, kDefaultSeed + 5);
    run_contract_axis_eigen_case<double, 4>(3, 3, 4, 5, TensorAxis::Y, 2, 2, kDefaultSeed + 6);
    run_contract_axis_eigen_case<double, 4>(3, 3, 4, 5, TensorAxis::Z, 6, 1, kDefaultSeed + 7);

    run_contract_axis_eigen_case<float, 8>(1, 6, 1, 1, TensorAxis::X, 4, 5, kDefaultSeed + 11);
    run_contract_axis_eigen_case<float, 8>(2, 3, 5, 1, TensorAxis::Y, 7, 8, kDefaultSeed + 12);
    run_contract_axis_eigen_case<float, 8>(3, 3, 2, 4, TensorAxis::Z, 3, 6, kDefaultSeed + 13);
}

TEST(EigenDgSumFactTest, EvenOddDecompositionEvenOddOrdersAndRectangular) {
    KEISAN_CONTRACT("matrix_free.checks");
    const std::array<std::pair<std::size_t, std::size_t>, 7> shapes{{
        {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 4}, {4, 5}, {7, 9}
    }};
    for (CentrosymmetryMode mode : {CentrosymmetryMode::symmetric, CentrosymmetryMode::skew_symmetric}) {
        for (const auto& [n_out, n_in] : shapes) {
            run_even_odd_eigen_case<double, 4>(
                n_out, n_in, mode, 3, kDefaultSeed + 100 + n_out * 17 + n_in + static_cast<std::size_t>(mode)
            );
            run_even_odd_eigen_case<float, 8>(
                n_out, n_in, mode, 5, kDefaultSeed + 200 + n_out * 19 + n_in + static_cast<std::size_t>(mode)
            );
        }
    }
    // Larger polynomial order exercising chunked even-odd stack buffering (> 32)
    run_even_odd_eigen_case<double, 4>(34, 35, CentrosymmetryMode::symmetric, 4, kDefaultSeed + 501);
    run_even_odd_eigen_case<double, 4>(35, 34, CentrosymmetryMode::skew_symmetric, 2, kDefaultSeed + 502);
}

TEST(EigenDgSumFactTest, FaceTrace2DInterpolationAndProjectionMatchKronecker) {
    KEISAN_CONTRACT("matrix_free.checks");
    constexpr std::size_t W = 4;
    Rng rng(kDefaultSeed + 900);
    const std::size_t nx = 3;
    const std::size_t ny = 4;
    const std::size_t qx = 5;
    const std::size_t qy = 3;

    const auto Ix = make_row_major_matrix<double>(rng, qx, nx, -1.0, 1.0);
    const auto Iy = make_row_major_matrix<double>(rng, qy, ny, -1.0, 1.0);
    std::vector<double> ix_raw(Ix.data(), Ix.data() + qx * nx);
    std::vector<double> iy_raw(Iy.data(), Iy.data() + qy * ny);

    const std::size_t in_dofs = nx * ny;
    const std::size_t out_dofs = qx * qy;
    const std::size_t tmp_dofs = qx * ny;
    std::vector<double> in_soa(in_dofs * W, std::numeric_limits<double>::quiet_NaN());
    std::vector<std::vector<double>> in_lanes(3, std::vector<double>(in_dofs));
    for (std::size_t l = 0; l < 3; ++l) {
        for (std::size_t d = 0; d < in_dofs; ++d) {
            const double v = rng.uniform<double>(-1.0, 1.0);
            in_lanes[l][d] = v;
            in_soa[d * W + l] = v;
        }
    }

    std::vector<double> q_soa(out_dofs * W, 0.0);
    std::vector<double> tmp_soa(tmp_dofs * W, 0.0);
    ASSERT_EQ((try_interpolate_face_trace_2d<double, W>(
                   EntityBatchView<const double, W>{in_soa.data(), in_dofs, 3},
                   EntityBatchView<double, W>{q_soa.data(), out_dofs, 3},
                   EntityBatchView<double, W>{tmp_soa.data(), tmp_dofs, 3},
                   nx, ny, qx, qy, ix_raw.data(), nx, iy_raw.data(), ny, false
               )),
              MatrixFreeStatus::ok);

    // Compare against Eigen: (Iy * U_in * Ix^T) where U_in is row-major (ny x nx)
    for (std::size_t l = 0; l < 3; ++l) {
        Eigen::Map<const RowMajorMatrix<double>> U(
            in_lanes[l].data(), static_cast<Eigen::Index>(ny), static_cast<Eigen::Index>(nx)
        );
        const RowMajorMatrix<double> Q = Iy * U * Ix.transpose();
        std::vector<double> actual(out_dofs);
        for (std::size_t d = 0; d < out_dofs; ++d) {
            actual[d] = q_soa[d * W + l];
        }
        std::vector<double> expected(Q.data(), Q.data() + out_dofs);
        expect_vectors_near(actual, expected, Tolerance::for_type<double>(), "face_trace_2d interp");
    }

    // Projection round-trip with Ix^T and Iy^T
    const RowMajorMatrix<double> Px = Ix.transpose();
    const RowMajorMatrix<double> Py = Iy.transpose();
    std::vector<double> px_raw(Px.data(), Px.data() + nx * qx);
    std::vector<double> py_raw(Py.data(), Py.data() + ny * qy);
    std::vector<double> p_soa(in_dofs * W, 0.0);
    std::vector<double> ptmp_soa(nx * qy * W, 0.0);
    ASSERT_EQ((try_project_face_trace_2d<double, W>(
                   EntityBatchView<const double, W>{q_soa.data(), out_dofs, 3},
                   EntityBatchView<double, W>{p_soa.data(), in_dofs, 3},
                   EntityBatchView<double, W>{ptmp_soa.data(), nx * qy, 3},
                   qx, qy, nx, ny, px_raw.data(), qx, py_raw.data(), qy, false
               )),
              MatrixFreeStatus::ok);
    for (std::size_t l = 0; l < 3; ++l) {
        Eigen::Map<const RowMajorMatrix<double>> U(
            in_lanes[l].data(), static_cast<Eigen::Index>(ny), static_cast<Eigen::Index>(nx)
        );
        const RowMajorMatrix<double> P = Py * (Iy * U * Ix.transpose()) * Px.transpose();
        std::vector<double> actual(in_dofs);
        for (std::size_t d = 0; d < in_dofs; ++d) {
            actual[d] = p_soa[d * W + l];
        }
        std::vector<double> expected(P.data(), P.data() + in_dofs);
        expect_vectors_near(actual, expected, Tolerance::for_type<double>(), "face_trace_2d project");
    }
}

} // namespace
