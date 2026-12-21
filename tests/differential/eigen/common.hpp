#pragma once

#include "support/contract.hpp"
#include "support/eigen.hpp"
#include "support/rng.hpp"
#include "support/tolerance.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <span>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <vector>

namespace keisan_diff {

using keisan_test::ErrorStats;
using keisan_test::Rng;
using keisan_test::RowMajorMatrix;
using keisan_test::Tolerance;
using keisan_test::to_aligned_vec;
using keisan_test::to_eigen_sparse;
using keisan_test::to_eigen_vec;
using keisan_test::to_keisan_csr;
using keisan_test::to_std_vec;

inline constexpr std::uint64_t kDefaultSeed = 0x4B454953414E5050ULL;

template<typename T>
[[nodiscard]] RowMajorMatrix<T> make_row_major_matrix(
    Rng& rng, std::size_t rows, std::size_t cols, T lo = T{-1}, T hi = T{1}
) {
    RowMajorMatrix<T> m(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
    for (Eigen::Index r = 0; r < m.rows(); ++r) {
        for (Eigen::Index c = 0; c < m.cols(); ++c) {
            m(r, c) = rng.uniform<T>(lo, hi);
        }
    }
    return m;
}

template<typename T>
[[nodiscard]] RowMajorMatrix<T> make_well_conditioned_matrix(Rng& rng, std::size_t n) {
    RowMajorMatrix<T> m = make_row_major_matrix<T>(rng, n, n, T{-1}, T{1});
    for (std::size_t i = 0; i < n; ++i) {
        T row_sum = T{0};
        for (std::size_t j = 0; j < n; ++j) {
            if (i != j) {
                row_sum += std::abs(m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
            }
        }
        const T diag = m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i));
        const T sign = (diag >= T{0}) ? T{1} : T{-1};
        m(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) = sign * (row_sum + T{1.5});
    }
    return m;
}

template<typename T>
[[nodiscard]] std::vector<T> eigen_contract_reference(
    keisan::Axis axis,
    const RowMajorMatrix<T>& M,
    const std::vector<T>& in_tensor,
    std::size_t nx, std::size_t ny, std::size_t nz
) {
    const auto od = static_cast<std::size_t>(M.rows());
    if (axis == keisan::Axis::X) {
        Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> X_mat(
            in_tensor.data(), static_cast<Eigen::Index>(nx), static_cast<Eigen::Index>(ny * nz)
        );
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor> Y_mat = M * X_mat;
        return std::vector<T>(Y_mat.data(), Y_mat.data() + Y_mat.size());
    }
    if (axis == keisan::Axis::Y) {
        std::vector<T> out(nx * od * nz);
        for (std::size_t z = 0; z < nz; ++z) {
            Eigen::Map<const RowMajorMatrix<T>> S_in(
                in_tensor.data() + z * nx * ny,
                static_cast<Eigen::Index>(ny),
                static_cast<Eigen::Index>(nx)
            );
            Eigen::Map<RowMajorMatrix<T>> S_out(
                out.data() + z * nx * od,
                static_cast<Eigen::Index>(od),
                static_cast<Eigen::Index>(nx)
            );
            S_out = M * S_in;
        }
        return out;
    }
    Eigen::Map<const RowMajorMatrix<T>> Z_in(
        in_tensor.data(), static_cast<Eigen::Index>(nz), static_cast<Eigen::Index>(nx * ny)
    );
    RowMajorMatrix<T> Z_out = M * Z_in;
    return std::vector<T>(Z_out.data(), Z_out.data() + Z_out.size());
}

namespace detail {

template<typename T>
inline bool check_finite_element(
    T actual, T expected, Tolerance tol, double& abs_err, double& rel_err
) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(actual) || !std::isfinite(expected)) {
            abs_err = std::numeric_limits<double>::infinity();
            rel_err = std::numeric_limits<double>::infinity();
            return false;
        }
        const double a = static_cast<double>(actual);
        const double b = static_cast<double>(expected);
        abs_err = std::abs(a - b);
        const double scale = std::max(std::abs(a), std::abs(b));
        rel_err = (scale > 0.0) ? (abs_err / scale) : abs_err;
        if (tol.abs == 0.0 && tol.rel == 0.0) {
            return actual == expected;
        }
        return abs_err <= tol.abs + tol.rel * scale;
    } else {
        const bool ok = (actual == expected);
        abs_err = ok ? 0.0 : static_cast<double>(actual > expected ? actual - expected : expected - actual);
        rel_err = abs_err;
        return ok;
    }
}

} // namespace detail

template<typename T>
inline void expect_scalars_near(
    T actual, T expected, Tolerance tol = Tolerance::for_type<T>(),
    std::string_view label = "scalar"
) {
    double abs_err = 0.0;
    double rel_err = 0.0;
    const bool ok = detail::check_finite_element(actual, expected, tol, abs_err, rel_err);
    EXPECT_TRUE(ok) << label << " mismatch: actual=" << std::setprecision(17) << actual
                    << " expected=" << expected
                    << " abs_err=" << abs_err
                    << " rel_err=" << rel_err
                    << " (tol_abs=" << tol.abs << ", tol_rel=" << tol.rel << ")";
}

template<typename T>
inline void expect_exact_scalars(
    T actual, T expected, std::string_view label = "scalar"
) {
    expect_scalars_near(actual, expected, Tolerance::exact(), label);
}

template<typename T>
inline void expect_vectors_near(
    std::span<const T> actual, std::span<const T> expected,
    Tolerance tol = Tolerance::for_type<T>(), std::string_view label = "vector"
) {
    ASSERT_EQ(actual.size(), expected.size()) << label << " size mismatch";
    std::size_t mismatches = 0;
    std::size_t first_bad = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;
    std::size_t max_abs_idx = 0;
    std::size_t max_rel_idx = 0;

    for (std::size_t i = 0; i < actual.size(); ++i) {
        double abs_err = 0.0;
        double rel_err = 0.0;
        const bool ok = detail::check_finite_element(actual[i], expected[i], tol, abs_err, rel_err);
        if (abs_err > max_abs) {
            max_abs = abs_err;
            max_abs_idx = i;
        }
        if (rel_err > max_rel) {
            max_rel = rel_err;
            max_rel_idx = i;
        }
        if (!ok) {
            if (mismatches == 0) {
                first_bad = i;
            }
            ++mismatches;
        }
    }

    EXPECT_EQ(mismatches, 0U)
        << label << " mismatch (" << mismatches << "/" << actual.size()
        << " elements failed), first failure at idx=" << first_bad
        << ": actual=" << std::setprecision(17) << actual[first_bad]
        << " expected=" << expected[first_bad]
        << ", max_abs=" << max_abs << " (idx=" << max_abs_idx << ")"
        << ", max_rel=" << max_rel << " (idx=" << max_rel_idx << ")"
        << " [tol_abs=" << tol.abs << ", tol_rel=" << tol.rel << "]";
}

template<typename T>
inline void expect_vectors_near(
    const std::vector<T>& actual, const std::vector<T>& expected,
    Tolerance tol = Tolerance::for_type<T>(), std::string_view label = "vector"
) {
    expect_vectors_near(std::span<const T>(actual), std::span<const T>(expected), tol, label);
}

template<typename T>
inline void expect_vectors_near(
    const keisan::aligned_vector<T>& actual, const keisan::aligned_vector<T>& expected,
    Tolerance tol = Tolerance::for_type<T>(), std::string_view label = "vector"
) {
    expect_vectors_near(std::span<const T>(actual), std::span<const T>(expected), tol, label);
}

template<typename T, typename Derived>
inline void expect_vectors_near(
    std::span<const T> actual, const Eigen::MatrixBase<Derived>& expected,
    Tolerance tol = Tolerance::for_type<T>(), std::string_view label = "vector"
) {
    const auto exp_vec = to_std_vec(expected);
    expect_vectors_near(actual, std::span<const T>(exp_vec), tol, label);
}

template<typename T, typename Derived>
inline void expect_vectors_near(
    const std::vector<T>& actual, const Eigen::MatrixBase<Derived>& expected,
    Tolerance tol = Tolerance::for_type<T>(), std::string_view label = "vector"
) {
    expect_vectors_near(std::span<const T>(actual), expected, tol, label);
}

template<typename T, typename Derived>
inline void expect_vectors_near(
    const keisan::aligned_vector<T>& actual, const Eigen::MatrixBase<Derived>& expected,
    Tolerance tol = Tolerance::for_type<T>(), std::string_view label = "vector"
) {
    expect_vectors_near(std::span<const T>(actual), expected, tol, label);
}

template<typename T, std::size_t Rows, std::size_t Cols, typename Derived>
inline void expect_matrices_near(
    keisan::MatrixView<const T, Rows, Cols> actual,
    const Eigen::MatrixBase<Derived>& expected,
    Tolerance tol = Tolerance::for_type<std::remove_const_t<T>>(),
    std::string_view label = "matrix"
) {
    using Scalar = std::remove_const_t<T>;
    ASSERT_EQ(actual.rows(), static_cast<std::size_t>(expected.rows())) << label << " row mismatch";
    ASSERT_EQ(actual.cols(), static_cast<std::size_t>(expected.cols())) << label << " col mismatch";

    std::size_t mismatches = 0;
    std::size_t first_r = 0;
    std::size_t first_c = 0;
    double max_abs = 0.0;
    double max_rel = 0.0;

    for (std::size_t r = 0; r < actual.rows(); ++r) {
        for (std::size_t c = 0; c < actual.cols(); ++c) {
            const Scalar a = actual(r, c);
            const Scalar b = static_cast<Scalar>(
                expected(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c))
            );
            double abs_err = 0.0;
            double rel_err = 0.0;
            const bool ok = detail::check_finite_element(a, b, tol, abs_err, rel_err);
            max_abs = std::max(max_abs, abs_err);
            max_rel = std::max(max_rel, rel_err);
            if (!ok) {
                if (mismatches == 0) {
                    first_r = r;
                    first_c = c;
                }
                ++mismatches;
            }
        }
    }

    EXPECT_EQ(mismatches, 0U)
        << label << " mismatch (" << mismatches << "/" << (actual.rows() * actual.cols())
        << " entries failed), first failure at (" << first_r << ", " << first_c << ")"
        << ": actual=" << std::setprecision(17) << actual(first_r, first_c)
        << " expected=" << expected(static_cast<Eigen::Index>(first_r), static_cast<Eigen::Index>(first_c))
        << ", max_abs=" << max_abs << ", max_rel=" << max_rel
        << " [tol_abs=" << tol.abs << ", tol_rel=" << tol.rel << "]";
}

template<typename T, std::size_t Rows, std::size_t Cols, typename Derived>
inline void expect_matrices_near(
    keisan::MatrixView<T, Rows, Cols> actual,
    const Eigen::MatrixBase<Derived>& expected,
    Tolerance tol = Tolerance::for_type<std::remove_const_t<T>>(),
    std::string_view label = "matrix"
) {
    expect_matrices_near(
        keisan::MatrixView<const std::remove_const_t<T>, Rows, Cols>(actual),
        expected, tol, label
    );
}

} // namespace keisan_diff
