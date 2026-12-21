#pragma once

#include "support/tolerance.hpp"

#include <keisan/keisan.hpp>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace keisan_test {

template<typename T>
using RowMajorMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template<typename T>
[[nodiscard]] Eigen::Matrix<std::remove_const_t<T>, Eigen::Dynamic, 1>
to_eigen_vec(std::span<T> v) {
    using Scalar = std::remove_const_t<T>;
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> out(static_cast<Eigen::Index>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        out(static_cast<Eigen::Index>(i)) = v[i];
    }
    return out;
}

template<typename T>
[[nodiscard]] Eigen::Matrix<T, Eigen::Dynamic, 1> to_eigen_vec(const std::vector<T>& v) {
    return to_eigen_vec(std::span<const T>(v));
}

template<typename T>
[[nodiscard]] Eigen::Matrix<T, Eigen::Dynamic, 1>
to_eigen_vec(const keisan::aligned_vector<T>& v) {
    return to_eigen_vec(std::span<const T>(v));
}

template<typename Derived>
[[nodiscard]] std::vector<typename Derived::Scalar>
to_std_vec(const Eigen::MatrixBase<Derived>& v) {
    using Scalar = typename Derived::Scalar;
    const auto n = static_cast<std::size_t>(v.size());
    std::vector<Scalar> out(n);
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        out[static_cast<std::size_t>(i)] = v(i);
    }
    return out;
}

template<typename Derived>
[[nodiscard]] keisan::aligned_vector<typename Derived::Scalar>
to_aligned_vec(const Eigen::MatrixBase<Derived>& v) {
    using Scalar = typename Derived::Scalar;
    const auto n = static_cast<std::size_t>(v.size());
    keisan::aligned_vector<Scalar> out(n);
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        out[static_cast<std::size_t>(i)] = v(i);
    }
    return out;
}

template<typename T, std::size_t Rows, std::size_t Cols>
[[nodiscard]] RowMajorMatrix<std::remove_const_t<T>>
to_eigen_mat(keisan::MatrixView<T, Rows, Cols> view) {
    using Scalar = std::remove_const_t<T>;
    RowMajorMatrix<Scalar> out(
        static_cast<Eigen::Index>(view.rows()),
        static_cast<Eigen::Index>(view.cols())
    );
    for (std::size_t r = 0; r < view.rows(); ++r) {
        for (std::size_t c = 0; c < view.cols(); ++c) {
            out(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = view(r, c);
        }
    }
    return out;
}

template<typename T>
[[nodiscard]] RowMajorMatrix<std::remove_const_t<T>>
to_eigen_mat(std::span<T> data, std::size_t rows, std::size_t cols, std::size_t row_stride = 0) {
    using Scalar = std::remove_const_t<T>;
    const std::size_t stride = (row_stride == 0) ? cols : row_stride;
    RowMajorMatrix<Scalar> out(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) =
                data[r * stride + c];
        }
    }
    return out;
}

template<typename Derived, typename T, std::size_t Rows, std::size_t Cols>
void copy_to_keisan(const Eigen::MatrixBase<Derived>& mat, keisan::MatrixView<T, Rows, Cols> dst) {
    for (std::size_t r = 0; r < dst.rows(); ++r) {
        for (std::size_t c = 0; c < dst.cols(); ++c) {
            dst(r, c) = static_cast<T>(
                mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c))
            );
        }
    }
}

template<typename T, typename IndexT = std::size_t>
[[nodiscard]] Eigen::SparseMatrix<std::remove_const_t<T>, Eigen::RowMajor, int>
to_eigen_sparse(const keisan::CsrMatrixView<T, IndexT>& view) {
    using Scalar = std::remove_const_t<T>;
    std::vector<Eigen::Triplet<Scalar, int>> triplets;
    triplets.reserve(view.nnz());
    const auto* rp = view.row_ptr();
    const auto* ci = view.col_idx();
    const auto* vals = view.values();
    for (std::size_t r = 0; r < view.rows(); ++r) {
        const auto start = static_cast<std::size_t>(rp[r]);
        const auto end = static_cast<std::size_t>(rp[r + 1]);
        for (std::size_t k = start; k < end; ++k) {
            triplets.emplace_back(static_cast<int>(r), static_cast<int>(ci[k]), vals[k]);
        }
    }
    Eigen::SparseMatrix<Scalar, Eigen::RowMajor, int> mat(
        static_cast<Eigen::Index>(view.rows()),
        static_cast<Eigen::Index>(view.cols())
    );
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}

template<typename T, typename IndexT = std::size_t>
[[nodiscard]] Eigen::SparseMatrix<T, Eigen::RowMajor, int>
to_eigen_sparse(const keisan::CsrMatrix<T, IndexT>& csr) {
    return to_eigen_sparse(csr.view());
}

template<typename IndexT = std::size_t, typename T, typename StorageIndex>
[[nodiscard]] keisan::CsrMatrix<T, IndexT>
to_keisan_csr(const Eigen::SparseMatrix<T, Eigen::RowMajor, StorageIndex>& mat) {
    Eigen::SparseMatrix<T, Eigen::RowMajor, StorageIndex> copy = mat;
    copy.makeCompressed();
    const auto rows = static_cast<std::size_t>(copy.rows());
    const auto cols = static_cast<std::size_t>(copy.cols());
    const auto nnz = static_cast<std::size_t>(copy.nonZeros());

    keisan::aligned_vector<IndexT> row_ptr(rows + 1);
    keisan::aligned_vector<IndexT> col_idx(nnz);
    keisan::aligned_vector<T> values(nnz);

    const auto* outer = copy.outerIndexPtr();
    const auto* inner = copy.innerIndexPtr();
    const auto* val = copy.valuePtr();

    for (std::size_t r = 0; r <= rows; ++r) {
        row_ptr[r] = static_cast<IndexT>(outer[r]);
    }
    for (std::size_t k = 0; k < nnz; ++k) {
        col_idx[k] = static_cast<IndexT>(inner[k]);
        values[k] = val[k];
    }
    return keisan::CsrMatrix<T, IndexT>(
        rows, cols, std::move(row_ptr), std::move(col_idx), std::move(values)
    );
}

template<typename T, typename Derived>
[[nodiscard]] inline ErrorStats compare_vectors(
    std::span<const T> actual, const Eigen::MatrixBase<Derived>& expected,
    Tolerance tol = Tolerance::for_type<T>()
) {
    auto exp_vec = to_std_vec(expected);
    return compare_vectors(actual, std::span<const T>(exp_vec), tol);
}

template<typename T, typename Derived>
[[nodiscard]] inline ErrorStats compare_vectors(
    const std::vector<T>& actual, const Eigen::MatrixBase<Derived>& expected,
    Tolerance tol = Tolerance::for_type<T>()
) {
    return compare_vectors(std::span<const T>(actual), expected, tol);
}

template<typename T, typename Derived>
[[nodiscard]] inline ErrorStats compare_vectors(
    const keisan::aligned_vector<T>& actual, const Eigen::MatrixBase<Derived>& expected,
    Tolerance tol = Tolerance::for_type<T>()
) {
    return compare_vectors(std::span<const T>(actual), expected, tol);
}

} // namespace keisan_test
