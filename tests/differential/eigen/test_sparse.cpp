#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace {

using namespace keisan_diff;

template<typename T>
Eigen::SparseMatrix<T, Eigen::RowMajor, int> make_random_sparse(
    Rng& rng,
    std::size_t rows,
    std::size_t cols,
    double density,
    T lo = T{-1},
    T hi = T{1}
) {
    std::vector<Eigen::Triplet<T, int>> triplets;
    triplets.reserve(static_cast<std::size_t>(static_cast<double>(rows * cols) * density) + rows);
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            if (rng.bernoulli(density)) {
                T val = rng.uniform<T>(lo, hi);
                if (val == T{0}) {
                    val = T{1};
                }
                triplets.emplace_back(static_cast<int>(r), static_cast<int>(c), val);
            }
        }
    }
    Eigen::SparseMatrix<T, Eigen::RowMajor, int> mat(static_cast<int>(rows), static_cast<int>(cols));
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}

template<typename T>
Eigen::SparseMatrix<T, Eigen::RowMajor, int> make_sparse_spd_laplacian_2d(
    std::size_t nx, std::size_t ny, T diag_shift = T{0.1}
) {
    const std::size_t n = nx * ny;
    std::vector<Eigen::Triplet<T, int>> triplets;
    triplets.reserve(5 * n);
    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const int idx = static_cast<int>(y * nx + x);
            const T diag = T{4} + diag_shift;
            triplets.emplace_back(idx, idx, diag);
            if (x > 0) {
                triplets.emplace_back(idx, idx - 1, T{-1});
            }
            if (x + 1 < nx) {
                triplets.emplace_back(idx, idx + 1, T{-1});
            }
            if (y > 0) {
                triplets.emplace_back(idx, idx - static_cast<int>(nx), T{-1});
            }
            if (y + 1 < ny) {
                triplets.emplace_back(idx, idx + static_cast<int>(nx), T{-1});
            }
        }
    }
    Eigen::SparseMatrix<T, Eigen::RowMajor, int> mat(static_cast<int>(n), static_cast<int>(n));
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}

template<typename T>
Eigen::SparseMatrix<T, Eigen::RowMajor, int> make_sparse_nonsym_convdiff_2d(
    std::size_t nx,
    std::size_t ny,
    T advection = T{0.4},
    T diag_shift = T{0.2}
) {
    const std::size_t n = nx * ny;
    std::vector<Eigen::Triplet<T, int>> triplets;
    triplets.reserve(5 * n);
    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const int idx = static_cast<int>(y * nx + x);
            triplets.emplace_back(idx, idx, T{4} + diag_shift);
            if (x > 0) {
                triplets.emplace_back(idx, idx - 1, T{-1} - advection);
            }
            if (x + 1 < nx) {
                triplets.emplace_back(idx, idx + 1, T{-1} + advection * T{0.25});
            }
            if (y > 0) {
                triplets.emplace_back(idx, idx - static_cast<int>(nx), T{-1} - advection * T{0.5});
            }
            if (y + 1 < ny) {
                triplets.emplace_back(idx, idx + static_cast<int>(nx), T{-1} + advection * T{0.15});
            }
        }
    }
    Eigen::SparseMatrix<T, Eigen::RowMajor, int> mat(static_cast<int>(n), static_cast<int>(n));
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}

template<typename T>
Eigen::SparseMatrix<T, Eigen::RowMajor, int> make_tridiagonal(std::size_t n, T sub, T diag, T sup) {
    std::vector<Eigen::Triplet<T, int>> triplets;
    triplets.reserve(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
        const int ii = static_cast<int>(i);
        triplets.emplace_back(ii, ii, diag);
        if (i > 0) {
            triplets.emplace_back(ii, ii - 1, sub);
        }
        if (i + 1 < n) {
            triplets.emplace_back(ii, ii + 1, sup);
        }
    }
    Eigen::SparseMatrix<T, Eigen::RowMajor, int> mat(static_cast<int>(n), static_cast<int>(n));
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}

template<typename T>
Eigen::SparseMatrix<T, Eigen::RowMajor, int> make_block_diag_dominant(
    Rng& rng,
    std::size_t num_blocks,
    std::size_t block_size
) {
    const std::size_t n = num_blocks * block_size;
    std::vector<Eigen::Triplet<T, int>> triplets;
    triplets.reserve(n * block_size + 4 * n);
    for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::size_t base = b * block_size;
        for (std::size_t r = 0; r < block_size; ++r) {
            for (std::size_t c = 0; c < block_size; ++c) {
                T v = rng.uniform<T>(T{-0.5}, T{0.5});
                if (r == c) {
                    v += static_cast<T>(block_size) * T{3} + T{4};
                }
                triplets.emplace_back(static_cast<int>(base + r), static_cast<int>(base + c), v);
            }
        }
        if (b + 1 < num_blocks) {
            const int r_cur = static_cast<int>(base + block_size - 1);
            const int c_nxt = static_cast<int>(base + block_size);
            triplets.emplace_back(r_cur, c_nxt, T{-0.25});
            triplets.emplace_back(c_nxt, r_cur, T{-0.25});
        }
    }
    Eigen::SparseMatrix<T, Eigen::RowMajor, int> mat(static_cast<int>(n), static_cast<int>(n));
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}

template<typename T>
Eigen::Matrix<T, Eigen::Dynamic, 1> solve_with_eigen_lu(
    const Eigen::SparseMatrix<T, Eigen::RowMajor, int>& A_row,
    const Eigen::Matrix<T, Eigen::Dynamic, 1>& b
) {
    Eigen::SparseMatrix<T, Eigen::ColMajor, int> A_col = A_row;
    Eigen::SparseLU<Eigen::SparseMatrix<T, Eigen::ColMajor, int>> lu;
    lu.compute(A_col);
    EXPECT_EQ(lu.info(), Eigen::Success);
    Eigen::Matrix<T, Eigen::Dynamic, 1> x = lu.solve(b);
    EXPECT_EQ(lu.info(), Eigen::Success);
    return x;
}

template<typename T>
Tolerance solver_tol() {
    if constexpr (std::is_same_v<T, float>) {
        return Tolerance{1e-3, 1e-3};
    } else {
        return Tolerance{1e-7, 1e-7};
    }
}

template<typename T>
T solver_rtol() {
    if constexpr (std::is_same_v<T, float>) {
        return T{1e-5f};
    } else {
        return T{1e-10};
    }
}

template<typename T, typename IndexT>
void test_csr_construction_and_views() {
    Rng rng(1001);
    const std::size_t rows = 17;
    const std::size_t cols = 23;
    auto dense = make_row_major_matrix<T>(rng, rows, cols, T{-2}, T{2});
    // Zero out some entries and put tiny entries to test drop_tol
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            if ((r + c) % 3 == 0) {
                dense(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = T{0};
            } else if ((r * 5 + c) % 7 == 0) {
                dense(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = T{1e-4};
            }
        }
    }

    auto csr_exact = keisan::CsrMatrix<T, IndexT>::from_dense(dense.data(), rows, cols);
    EXPECT_EQ(csr_exact.rows(), rows);
    EXPECT_EQ(csr_exact.cols(), cols);
    EXPECT_FALSE(csr_exact.empty());

    Eigen::SparseMatrix<T, Eigen::RowMajor, int> eigen_exact = dense.sparseView();
    eigen_exact.makeCompressed();
    EXPECT_EQ(csr_exact.nnz(), static_cast<std::size_t>(eigen_exact.nonZeros()));

    auto eigen_roundtrip = to_eigen_sparse(csr_exact);
    auto x_vec = rng.make_aligned_vector<T>(cols, T{-1}, T{1});
    auto x_eigen = to_eigen_vec(x_vec);

    keisan::aligned_vector<T> y_keisan(rows, T{0});
    keisan::spmv(csr_exact, std::span<const T>(x_vec), std::span<T>(y_keisan));
    Eigen::Matrix<T, Eigen::Dynamic, 1> y_eigen = eigen_exact * x_eigen;
    Eigen::Matrix<T, Eigen::Dynamic, 1> y_rt = eigen_roundtrip * x_eigen;
    expect_vectors_near(y_keisan, y_eigen, Tolerance::for_type<T>(), "from_dense exact spmv");
    expect_vectors_near(y_keisan, y_rt, Tolerance::for_type<T>(), "roundtrip spmv");

    // drop_tol = 1e-3 should drop the 1e-4 entries
    const T drop_tol = T{1e-3};
    auto csr_dropped = keisan::CsrMatrix<T, IndexT>::from_dense(dense.data(), rows, cols, drop_tol);
    Eigen::SparseMatrix<T, Eigen::RowMajor, int> eigen_dropped = dense.sparseView(T{1}, drop_tol);
    eigen_dropped.makeCompressed();
    EXPECT_EQ(csr_dropped.nnz(), static_cast<std::size_t>(eigen_dropped.nonZeros()));
    keisan::spmv(csr_dropped.const_view(), std::span<const T>(x_vec), std::span<T>(y_keisan));
    Eigen::Matrix<T, Eigen::Dynamic, 1> y_eigen_drop = eigen_dropped * x_eigen;
    expect_vectors_near(y_keisan, y_eigen_drop, Tolerance::for_type<T>(), "from_dense drop_tol spmv");

    // CsrMatrixView spans and const conversion
    keisan::CsrMatrixView<T, IndexT> mut_view = csr_exact.view();
    keisan::CsrMatrixView<const T, IndexT> const_view = mut_view;
    EXPECT_EQ(const_view.rows(), rows);
    EXPECT_EQ(const_view.cols(), cols);
    EXPECT_EQ(const_view.nnz(), csr_exact.nnz());
    EXPECT_EQ(const_view.row_ptrs_span().size(), rows + 1);
    EXPECT_EQ(const_view.col_indices_span().size(), csr_exact.nnz());
    EXPECT_EQ(const_view.values_span().size(), csr_exact.nnz());

    keisan::CsrMatrixView<const T, IndexT> span_view(
        rows, cols,
        const_view.row_ptrs_span(),
        const_view.col_indices_span(),
        const_view.values_span()
    );
    keisan::spmv(span_view, std::span<const T>(x_vec), std::span<T>(y_keisan));
    expect_vectors_near(y_keisan, y_eigen, Tolerance::for_type<T>(), "span-constructed CsrMatrixView spmv");

    // Empty matrix edge cases
    keisan::CsrMatrix<T, IndexT> empty_mat;
    EXPECT_TRUE(empty_mat.empty());
    EXPECT_EQ(empty_mat.nnz(), 0U);
    std::vector<T> empty_v;
    keisan::spmv(empty_mat, std::span<const T>(empty_v), std::span<T>(empty_v));
}

template<typename T, typename IndexT>
void test_spmv_shapes_and_openmp() {
    Rng rng(2002);
    struct Shape {
        std::size_t r;
        std::size_t c;
        double density;
    };
    const Shape shapes[] = {
        {1, 1, 1.0},
        {7, 13, 0.5},
        {37, 19, 0.35},
        {64, 64, 0.2},
        {1200, 1100, 0.01} // exercises OpenMP path (rows >= 1024 || nnz >= 4096)
    };

    for (const auto& s : shapes) {
        auto A_eigen = make_random_sparse<T>(rng, s.r, s.c, s.density);
        auto A_csr = to_keisan_csr<IndexT>(A_eigen);
        auto x_vec = rng.make_aligned_vector<T>(s.c, T{-2}, T{2});
        auto x_eigen = to_eigen_vec(x_vec);

        keisan::aligned_vector<T> y_keisan(s.r, T{999});
        keisan::spmv(A_csr, std::span<const T>(x_vec), std::span<T>(y_keisan));

        Eigen::Matrix<T, Eigen::Dynamic, 1> y_eigen = A_eigen * x_eigen;
        Tolerance tol = Tolerance::for_type<T>();
        if (s.r >= 1000 && std::is_same_v<T, float>) {
            tol = Tolerance{1e-4, 1e-4};
        }
        expect_vectors_near(y_keisan, y_eigen, tol, "spmv shape");
    }
}

template<typename T, typename IndexT>
void test_jacobi_preconditioner() {
    Rng rng(3003);
    const std::size_t n = 45;
    auto A_eigen = make_sparse_nonsym_convdiff_2d<T>(5, 9);
    // Inject one zero-diagonal row to verify fallback to 1.0
    A_eigen.coeffRef(7, 7) = T{0};
    auto A_csr = to_keisan_csr<IndexT>(A_eigen);

    keisan::JacobiPreconditioner<T, IndexT> jac(A_csr);
    EXPECT_EQ(jac.size(), n);

    auto x = rng.make_aligned_vector<T>(n, T{-3}, T{3});
    keisan::aligned_vector<T> y(n, T{0});
    jac.apply(std::span<const T>(x), std::span<T>(y));

    Eigen::Matrix<T, Eigen::Dynamic, 1> expected(static_cast<Eigen::Index>(n));
    for (std::size_t i = 0; i < n; ++i) {
        const T d = A_eigen.coeff(static_cast<int>(i), static_cast<int>(i));
        expected(static_cast<Eigen::Index>(i)) = (d != T{0}) ? (x[i] / d) : x[i];
    }
    expect_vectors_near(y, expected, Tolerance::for_type<T>(), "JacobiPreconditioner::apply");

    // operator() overload
    keisan::aligned_vector<T> y2(n, T{0});
    jac(std::span<const T>(x), std::span<T>(y2));
    expect_vectors_near(y2, expected, Tolerance::for_type<T>(), "JacobiPreconditioner::operator()");
}

template<typename T, typename IndexT>
void test_block_jacobi_preconditioner() {
    Rng rng(4004);
    for (std::size_t bs : {std::size_t{1}, std::size_t{3}, std::size_t{4}}) {
        const std::size_t num_blocks = 8;
        const std::size_t n = num_blocks * bs;
        auto A_eigen = make_block_diag_dominant<T>(rng, num_blocks, bs);
        auto A_csr = to_keisan_csr<IndexT>(A_eigen);

        keisan::BlockJacobiPreconditioner<T, IndexT> bj(A_csr, bs);
        EXPECT_EQ(bj.size(), n);
        EXPECT_EQ(bj.block_size(), bs);
        EXPECT_EQ(bj.num_blocks(), num_blocks);

        auto x = rng.make_aligned_vector<T>(n, T{-2}, T{2});
        keisan::aligned_vector<T> y(n, T{0});
        bj.apply(std::span<const T>(x), std::span<T>(y));

        Eigen::Matrix<T, Eigen::Dynamic, 1> expected(static_cast<Eigen::Index>(n));
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> A_dense(A_eigen);
        auto x_eig = to_eigen_vec(x);
        for (std::size_t b = 0; b < num_blocks; ++b) {
            const auto base = static_cast<Eigen::Index>(b * bs);
            const auto ibs = static_cast<Eigen::Index>(bs);
            auto blk = A_dense.block(base, base, ibs, ibs);
            expected.segment(base, ibs) = blk.partialPivLu().solve(x_eig.segment(base, ibs));
        }

        expect_vectors_near(y, expected, Tolerance::for_type<T>(), "BlockJacobiPreconditioner::apply");
    }
}

template<typename T, typename IndexT>
void test_ilu0_preconditioner() {
    Rng rng(5005);
    // On a tridiagonal matrix, ILU(0) produces zero fill-in and is an EXACT LU factorization!
    const std::size_t n = 32;
    auto A_eigen = make_tridiagonal<T>(n, T{-1.2}, T{4.5}, T{-0.8});
    auto A_csr = to_keisan_csr<IndexT>(A_eigen);

    keisan::Ilu0Preconditioner<T, IndexT> ilu(A_csr);
    EXPECT_EQ(ilu.size(), n);

    auto b = rng.make_aligned_vector<T>(n, T{-2}, T{2});
    keisan::aligned_vector<T> x(n, T{0});
    ilu.apply(std::span<const T>(b), std::span<T>(x));

    auto x_ref = solve_with_eigen_lu(A_eigen, to_eigen_vec(b));
    expect_vectors_near(x, x_ref, Tolerance::for_type<T>(), "Ilu0Preconditioner exact on tridiagonal");

    // Test analyze() + factorize()/update() reuse with modified values on same sparsity pattern
    auto A2_eigen = make_tridiagonal<T>(n, T{-0.5}, T{6.0}, T{-1.1});
    auto A2_csr = to_keisan_csr<IndexT>(A2_eigen);
    ilu.update(A2_csr);
    ilu(std::span<const T>(b), std::span<T>(x));
    auto x2_ref = solve_with_eigen_lu(A2_eigen, to_eigen_vec(b));
    expect_vectors_near(x, x2_ref, Tolerance::for_type<T>(), "Ilu0Preconditioner::update");
}

template<typename T, typename IndexT>
void test_cg_vs_eigen() {
    Rng rng(6006);
    const std::size_t nx = 16;
    const std::size_t ny = 16;
    const std::size_t n = nx * ny;

    auto A_eigen = make_sparse_spd_laplacian_2d<T>(nx, ny, T{0.05});
    auto A_csr = to_keisan_csr<IndexT>(A_eigen);
    auto b_vec = rng.make_aligned_vector<T>(n, T{-1}, T{1});
    auto b_eigen = to_eigen_vec(b_vec);

    // Reference: Eigen::ConjugateGradient & Eigen::SimplicialLDLT
    Eigen::ConjugateGradient<
        Eigen::SparseMatrix<T, Eigen::RowMajor, int>,
        Eigen::Lower | Eigen::Upper,
        Eigen::IdentityPreconditioner> eig_cg;
    eig_cg.setTolerance(solver_rtol<T>());
    eig_cg.setMaxIterations(2000);
    eig_cg.compute(A_eigen);
    Eigen::Matrix<T, Eigen::Dynamic, 1> x_eig_cg = eig_cg.solve(b_eigen);
    EXPECT_EQ(eig_cg.info(), Eigen::Success);

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<T, Eigen::ColMajor, int>> ldlt;
    ldlt.compute(Eigen::SparseMatrix<T, Eigen::ColMajor, int>(A_eigen));
    EXPECT_EQ(ldlt.info(), Eigen::Success);
    Eigen::Matrix<T, Eigen::Dynamic, 1> x_ldlt = ldlt.solve(b_eigen);

    // 1. Unpreconditioned CG with scratch span
    {
        keisan::aligned_vector<T> x(n, T{0});
        keisan::aligned_vector<T> scratch(keisan::cg_scratch_size(n));
        auto res = keisan::cg_solve(
            A_csr, std::span<const T>(b_vec), std::span<T>(x), std::span<T>(scratch), solver_rtol<T>(), 2000
        );
        EXPECT_TRUE(res.converged);
        EXPECT_EQ(res.status, keisan::KrylovStatus::converged);
        expect_vectors_near(x, x_eig_cg, solver_tol<T>(), "cg_solve unprecond vs Eigen::CG");
        expect_vectors_near(x, x_ldlt, solver_tol<T>(), "cg_solve unprecond vs Eigen::SimplicialLDLT");
    }

    // 2. Preconditioned CG (Jacobi) with WorkspaceArena + observer
    {
        keisan::JacobiPreconditioner<T, IndexT> jac(A_csr);
        keisan::WorkspaceArena arena(1024 * 1024);
        keisan::aligned_vector<T> x(n, T{0});
        std::vector<T> history;
        auto observer = [&](std::size_t iter, T rnorm) {
            EXPECT_EQ(iter, history.size());
            history.push_back(rnorm);
        };
        auto res = keisan::cg_solve(
            A_csr, std::span<const T>(b_vec), std::span<T>(x), arena, jac, observer, solver_rtol<T>(), 2000
        );
        EXPECT_TRUE(res.converged);
        ASSERT_FALSE(history.empty());
        EXPECT_LE(history.back(), solver_rtol<T>() * b_eigen.norm() + T{1e-12});
        expect_vectors_near(x, x_ldlt, solver_tol<T>(), "cg_solve Jacobi vs Eigen::SimplicialLDLT");
    }

    // 3. Preconditioned CG (BlockJacobi)
    {
        keisan::BlockJacobiPreconditioner<T, IndexT> bj(A_csr, 4);
        keisan::WorkspaceArena arena(1024 * 1024);
        keisan::aligned_vector<T> x(n, T{0});
        auto res = keisan::cg_solve(
            A_csr.view(), std::span<const T>(b_vec), std::span<T>(x), arena, bj, solver_rtol<T>(), 2000
        );
        EXPECT_TRUE(res.converged);
        expect_vectors_near(x, x_ldlt, solver_tol<T>(), "cg_solve BlockJacobi vs Eigen::SimplicialLDLT");
    }

    // 4. Zero RHS edge case
    {
        keisan::aligned_vector<T> b_zero(n, T{0});
        keisan::aligned_vector<T> x_zero(n, T{5});
        keisan::aligned_vector<T> scratch(keisan::cg_scratch_size(n));
        auto res = keisan::cg_solve(
            A_csr, std::span<const T>(b_zero), std::span<T>(x_zero), std::span<T>(scratch)
        );
        EXPECT_TRUE(res.converged);
        EXPECT_EQ(res.iterations, 0U);
        expect_vectors_near(
            x_zero, Eigen::Matrix<T, Eigen::Dynamic, 1>::Zero(static_cast<Eigen::Index>(n)),
            Tolerance::exact(), "cg_solve zero RHS"
        );
    }
}

template<typename T, typename IndexT>
void test_gmres_vs_eigen() {
    Rng rng(7007);
    const std::size_t nx = 10;
    const std::size_t ny = 10;
    const std::size_t n = nx * ny;

    auto A_eigen = make_sparse_nonsym_convdiff_2d<T>(nx, ny, T{0.45}, T{0.15});
    auto A_csr = to_keisan_csr<IndexT>(A_eigen);
    auto b_vec = rng.make_aligned_vector<T>(n, T{-1}, T{1});
    auto b_eigen = to_eigen_vec(b_vec);
    auto x_ref = solve_with_eigen_lu(A_eigen, b_eigen);

    // 1. Unpreconditioned restarted GMRES(15) (forces restarts since n = 100 > 15)
    {
        keisan::aligned_vector<T> x(n, T{0});
        const std::size_t restart = 15;
        keisan::aligned_vector<T> scratch(keisan::gmres_scratch_size(n, restart));
        auto res = keisan::gmres_solve(
            A_csr, std::span<const T>(b_vec), std::span<T>(x), std::span<T>(scratch),
            restart, solver_rtol<T>(), 2000
        );
        EXPECT_TRUE(res.converged);
        expect_vectors_near(x, x_ref, solver_tol<T>(), "gmres_solve(15) unprecond vs Eigen::SparseLU");
    }

    // 2. Right-preconditioned GMRES(20) with ILU(0) + WorkspaceArena + observer
    {
        keisan::Ilu0Preconditioner<T, IndexT> ilu(A_csr);
        keisan::WorkspaceArena arena(2 * 1024 * 1024);
        keisan::aligned_vector<T> x(n, T{0});
        std::size_t obs_calls = 0;
        auto observer = [&](std::size_t, T) { ++obs_calls; };
        auto res = keisan::gmres_solve(
            A_csr, std::span<const T>(b_vec), std::span<T>(x), arena, ilu, observer,
            20, solver_rtol<T>(), 1000
        );
        EXPECT_TRUE(res.converged);
        EXPECT_GT(obs_calls, 1U);
        expect_vectors_near(x, x_ref, solver_tol<T>(), "gmres_solve ILU0 vs Eigen::SparseLU");

        // Direct Eigen residual check
        Eigen::Matrix<T, Eigen::Dynamic, 1> r_eig = A_eigen * to_eigen_vec(x) - b_eigen;
        EXPECT_LE(r_eig.norm(), solver_rtol<T>() * b_eigen.norm() * T{10});
    }

    // 3. Right-preconditioned GMRES with Jacobi
    {
        keisan::JacobiPreconditioner<T, IndexT> jac(A_csr);
        keisan::WorkspaceArena arena(2 * 1024 * 1024);
        keisan::aligned_vector<T> x(n, T{0});
        auto res = keisan::gmres_solve(
            A_csr.view(), std::span<const T>(b_vec), std::span<T>(x), arena, jac,
            25, solver_rtol<T>(), 2000
        );
        EXPECT_TRUE(res.converged);
        expect_vectors_near(x, x_ref, solver_tol<T>(), "gmres_solve Jacobi vs Eigen::SparseLU");
    }

    // 4. Zero RHS edge case
    {
        keisan::aligned_vector<T> b_zero(n, T{0});
        keisan::aligned_vector<T> x_zero(n, T{-3});
        keisan::WorkspaceArena arena(1024 * 1024);
        auto res = keisan::gmres_solve(A_csr, std::span<const T>(b_zero), std::span<T>(x_zero), arena, 10);
        EXPECT_TRUE(res.converged);
        EXPECT_EQ(res.iterations, 0U);
        expect_vectors_near(
            x_zero, Eigen::Matrix<T, Eigen::Dynamic, 1>::Zero(static_cast<Eigen::Index>(n)),
            Tolerance::exact(), "gmres_solve zero RHS"
        );
    }
}

template<typename T, typename IndexT>
void test_bicgstab_vs_eigen() {
    Rng rng(8008);
    const std::size_t nx = 12;
    const std::size_t ny = 12;
    const std::size_t n = nx * ny;

    auto A_eigen = make_sparse_nonsym_convdiff_2d<T>(nx, ny, T{0.35}, T{0.2});
    auto A_csr = to_keisan_csr<IndexT>(A_eigen);
    auto b_vec = rng.make_aligned_vector<T>(n, T{-1}, T{1});
    auto b_eigen = to_eigen_vec(b_vec);

    // Reference: Eigen::BiCGSTAB & Eigen::SparseLU
    Eigen::BiCGSTAB<Eigen::SparseMatrix<T, Eigen::RowMajor, int>, Eigen::IdentityPreconditioner> eig_bicg;
    eig_bicg.setTolerance(solver_rtol<T>());
    eig_bicg.setMaxIterations(2000);
    eig_bicg.compute(A_eigen);
    Eigen::Matrix<T, Eigen::Dynamic, 1> x_eig_bicg = eig_bicg.solve(b_eigen);
    EXPECT_EQ(eig_bicg.info(), Eigen::Success);

    auto x_ref = solve_with_eigen_lu(A_eigen, b_eigen);

    // 1. Unpreconditioned BiCGSTAB with scratch span
    // In binary32 without FMA contraction differences (GCC 16 -O3 and Clang -ffp-contract=off),
    // unpreconditioned BiCGSTAB stagnates right at rel ~ 1.23e-5 on this 12x12 conv-diff problem;
    // keep 1e-5 for preconditioned float solves and 1e-10 for double.
    {
        const T unprecond_rtol = std::is_same_v<T, float> ? T{2e-5f} : solver_rtol<T>();
        keisan::aligned_vector<T> x(n, T{0});
        keisan::aligned_vector<T> scratch(keisan::bicgstab_scratch_size(n));
        auto res = keisan::bicgstab_solve(
            A_csr, std::span<const T>(b_vec), std::span<T>(x), std::span<T>(scratch),
            unprecond_rtol, 2000
        );
        EXPECT_TRUE(res.converged);
        expect_vectors_near(x, x_eig_bicg, solver_tol<T>(), "bicgstab_solve unprecond vs Eigen::BiCGSTAB");
        expect_vectors_near(x, x_ref, solver_tol<T>(), "bicgstab_solve unprecond vs Eigen::SparseLU");
    }

    // 2. Right-preconditioned BiCGSTAB with ILU(0) + WorkspaceArena + observer
    {
        keisan::Ilu0Preconditioner<T, IndexT> ilu(A_csr);
        keisan::WorkspaceArena arena(1024 * 1024);
        keisan::aligned_vector<T> x(n, T{0});
        std::size_t obs_calls = 0;
        auto observer = [&](std::size_t, T) { ++obs_calls; };
        auto res = keisan::bicgstab_solve(
            A_csr, std::span<const T>(b_vec), std::span<T>(x), arena, ilu, observer,
            solver_rtol<T>(), 1000
        );
        EXPECT_TRUE(res.converged);
        EXPECT_GT(obs_calls, 1U);
        expect_vectors_near(x, x_ref, solver_tol<T>(), "bicgstab_solve ILU0 vs Eigen::SparseLU");
    }

    // 3. Right-preconditioned BiCGSTAB with Jacobi
    {
        keisan::JacobiPreconditioner<T, IndexT> jac(A_csr);
        keisan::WorkspaceArena arena(1024 * 1024);
        keisan::aligned_vector<T> x(n, T{0});
        auto res = keisan::bicgstab_solve(
            A_csr.view(), std::span<const T>(b_vec), std::span<T>(x), arena, jac,
            solver_rtol<T>(), 2000
        );
        EXPECT_TRUE(res.converged);
        expect_vectors_near(x, x_ref, solver_tol<T>(), "bicgstab_solve Jacobi vs Eigen::SparseLU");
    }

    // 4. Zero RHS edge case
    {
        keisan::aligned_vector<T> b_zero(n, T{0});
        keisan::aligned_vector<T> x_zero(n, T{7});
        keisan::WorkspaceArena arena(1024 * 1024);
        auto res = keisan::bicgstab_solve(A_csr, std::span<const T>(b_zero), std::span<T>(x_zero), arena);
        EXPECT_TRUE(res.converged);
        EXPECT_EQ(res.iterations, 0U);
        expect_vectors_near(
            x_zero, Eigen::Matrix<T, Eigen::Dynamic, 1>::Zero(static_cast<Eigen::Index>(n)),
            Tolerance::exact(), "bicgstab_solve zero RHS"
        );
    }
}

template<typename T, typename IndexT>
void test_csr_edge_cases_and_spmv_overloads() {
    Rng rng(9001);

    // 1. Empty shapes: 0x0, 0x5, 5x0
    {
        keisan::CsrMatrix<T, IndexT> m00 = keisan::CsrMatrix<T, IndexT>::from_dense(nullptr, 0, 0);
        keisan::CsrMatrix<T, IndexT> m05 = keisan::CsrMatrix<T, IndexT>::from_dense(nullptr, 0, 5);
        keisan::CsrMatrix<T, IndexT> m50 = keisan::CsrMatrix<T, IndexT>::from_dense(nullptr, 5, 0);
        EXPECT_TRUE(m00.empty() && m05.empty() && m50.empty());

        std::vector<T> x5(5, T{1});
        std::vector<T> y5(5, T{42});
        std::vector<T> empty_v;
        keisan::spmv(m00, std::span<const T>(empty_v), std::span<T>(empty_v));
        keisan::spmv(m05, std::span<const T>(x5), std::span<T>(empty_v));
        keisan::spmv(m50, std::span<const T>(empty_v), std::span<T>(y5));
        // spmv on 5x0 (rows > 0 && cols == 0) zeroes y5
        for (std::size_t i = 0; i < y5.size(); ++i) {
            EXPECT_EQ(y5[i], T{0});
        }
    }

    // 2. Rectangular matrix with all-zero rows + raw pointer CsrMatrixView + mutable values()
    {
        const std::size_t rows = 11;
        const std::size_t cols = 7;
        auto dense = make_row_major_matrix<T>(rng, rows, cols, T{-2}, T{2});
        for (std::size_t r = 0; r < rows; r += 2) {
            dense.row(static_cast<Eigen::Index>(r)).setZero();
        }
        Eigen::SparseMatrix<T, Eigen::RowMajor, int> A_eig = dense.sparseView();
        A_eig.makeCompressed();
        auto A_csr = keisan::CsrMatrix<T, IndexT>::from_dense(dense.data(), rows, cols);

        // Raw pointer CsrMatrixView constructor & implicit conversion
        keisan::CsrMatrixView<const T, IndexT> raw_view(
            A_csr.rows(), A_csr.cols(),
            A_csr.row_ptr().data(), A_csr.col_idx().data(), A_csr.values().data()
        );
        keisan::CsrMatrixView<T, IndexT> implicit_view = A_csr;
        EXPECT_EQ(implicit_view.nnz(), A_csr.nnz());

        auto x = rng.make_vector<T>(cols, T{-1}, T{1});
        std::vector<T> y(rows, T{99});
        keisan::spmv(raw_view, std::span<const T>(x), std::span<T>(y));
        Eigen::Matrix<T, Eigen::Dynamic, 1> y_eig = A_eig * to_eigen_vec(x);
        expect_vectors_near(y, y_eig, Tolerance::for_type<T>(), "spmv zero-row rectangular");

        // Mutate values() in-place and re-verify
        for (auto& v : A_csr.values()) {
            v *= T{2};
        }
        A_eig *= T{2};
        keisan::spmv(implicit_view, std::span<T>(x), std::span<T>(y));
        y_eig = A_eig * to_eigen_vec(x);
        expect_vectors_near(y, y_eig, Tolerance::for_type<T>(), "spmv after mutable values()");
    }
}

void test_spmv_mixed_and_complex() {
    Rng rng(9002);
    // Mixed precision: float matrix * double vector -> double output
    {
        const std::size_t r = 29;
        const std::size_t c = 17;
        auto A_f = make_random_sparse<float>(rng, r, c, 0.4);
        auto A_csr_f = to_keisan_csr<std::size_t>(A_f);
        auto x_d = rng.make_aligned_vector<double>(c, -1.0, 1.0);
        keisan::aligned_vector<double> y_d(r, 0.0);
        keisan::spmv(A_csr_f, std::span<const double>(x_d), std::span<double>(y_d));

        Eigen::SparseMatrix<double, Eigen::RowMajor, int> A_d = A_f.template cast<double>();
        Eigen::VectorXd y_eig = A_d * to_eigen_vec(x_d);
        expect_vectors_near(y_d, y_eig, Tolerance{1e-12, 1e-12}, "spmv mixed float-mat double-vec");
    }

    // Complex double spmv
    {
        using C = std::complex<double>;
        const std::size_t r = 13;
        const std::size_t c = 19;
        auto A_re = make_random_sparse<double>(rng, r, c, 0.35);
        auto A_im = make_random_sparse<double>(rng, r, c, 0.35);
        std::vector<Eigen::Triplet<C, int>> triplets;
        for (int k = 0; k < A_re.outerSize(); ++k) {
            for (Eigen::SparseMatrix<double, Eigen::RowMajor, int>::InnerIterator it(A_re, k); it; ++it) {
                triplets.emplace_back(it.row(), it.col(), C(it.value(), 0.0));
            }
        }
        for (int k = 0; k < A_im.outerSize(); ++k) {
            for (Eigen::SparseMatrix<double, Eigen::RowMajor, int>::InnerIterator it(A_im, k); it; ++it) {
                triplets.emplace_back(it.row(), it.col(), C(0.0, it.value()));
            }
        }
        Eigen::SparseMatrix<C, Eigen::RowMajor, int> A_eig(static_cast<int>(r), static_cast<int>(c));
        A_eig.setFromTriplets(triplets.begin(), triplets.end());
        A_eig.makeCompressed();

        auto A_csr = to_keisan_csr<std::size_t>(A_eig);
        keisan::aligned_vector<C> x(c);
        for (std::size_t i = 0; i < c; ++i) {
            x[i] = C(rng.uniform<double>(-1.0, 1.0), rng.uniform<double>(-1.0, 1.0));
        }
        keisan::aligned_vector<C> y(r, C{0, 0});
        keisan::spmv(A_csr, std::span<const C>(x), std::span<C>(y));
        Eigen::Matrix<C, Eigen::Dynamic, 1> y_eig = A_eig * to_eigen_vec(x);
        std::vector<double> y_re(r);
        std::vector<double> y_im(r);
        for (std::size_t i = 0; i < r; ++i) {
            y_re[i] = y[i].real();
            y_im[i] = y[i].imag();
        }
        expect_vectors_near(y_re, y_eig.real(), Tolerance{1e-12, 1e-12}, "spmv complex<double> real");
        expect_vectors_near(y_im, y_eig.imag(), Tolerance{1e-12, 1e-12}, "spmv complex<double> imag");
    }
}

template<typename T, typename IndexT>
void test_preconditioner_edge_cases() {
    Rng rng(9003);

    // 1. JacobiPreconditioner: default ctor + setup + inv_diagonal / inv_diagonal_span
    {
        auto A_eig = make_sparse_spd_laplacian_2d<T>(4, 4, T{0.5});
        auto A_csr = to_keisan_csr<IndexT>(A_eig);
        keisan::JacobiPreconditioner<T, IndexT> jac;
        jac.setup(A_csr);
        EXPECT_EQ(jac.inv_diagonal().size(), 16U);
        EXPECT_EQ(jac.inv_diagonal_span().size(), 16U);

        Eigen::Matrix<T, Eigen::Dynamic, 1> expected_inv(16);
        for (int i = 0; i < 16; ++i) {
            expected_inv(i) = T{1} / A_eig.coeff(i, i);
        }
        expect_vectors_near(jac.inv_diagonal(), expected_inv, Tolerance::for_type<T>(), "Jacobi::inv_diagonal");

        // Re-setup from CsrMatrixView
        auto A2_eig = make_sparse_spd_laplacian_2d<T>(3, 3, T{1.0});
        auto A2_csr = to_keisan_csr<IndexT>(A2_eig);
        jac.setup(A2_csr.view());
        EXPECT_EQ(jac.size(), 9U);
    }

    // 2. BlockJacobiPreconditioner: default ctor + setup, bs=2, bs=n (single block), singular block fallback
    {
        const std::size_t n = 8;
        auto A_eig = make_block_diag_dominant<T>(rng, 4, 2);
        auto A_csr = to_keisan_csr<IndexT>(A_eig);

        keisan::BlockJacobiPreconditioner<T, IndexT> bj;
        bj.setup(A_csr, 2);
        EXPECT_EQ(bj.inv_blocks().size(), 4U * 2U * 2U);
        EXPECT_EQ(bj.inv_blocks_span().size(), 4U * 2U * 2U);

        // bs == n (single full block)
        bj.setup(A_csr.view(), n);
        EXPECT_EQ(bj.num_blocks(), 1U);
        EXPECT_EQ(bj.block_size(), n);

        auto x = rng.make_aligned_vector<T>(n, T{-1}, T{1});
        keisan::aligned_vector<T> y(n, T{0});
        bj.apply(std::span<const T>(x), std::span<T>(y));
        auto x_ref = solve_with_eigen_lu(A_eig, to_eigen_vec(x));
        expect_vectors_near(y, x_ref, Tolerance::for_type<T>(), "BlockJacobi bs==n");

        // Singular block (all zeros in block 0, identity-like in block 1)
        Eigen::SparseMatrix<T, Eigen::RowMajor, int> S_eig(4, 4);
        S_eig.insert(2, 2) = T{2};
        S_eig.insert(3, 3) = T{4};
        S_eig.makeCompressed();
        auto S_csr = to_keisan_csr<IndexT>(S_eig);
        bj.setup(S_csr, 2);
        keisan::aligned_vector<T> xs = {T{3}, T{5}, T{8}, T{12}};
        keisan::aligned_vector<T> ys(4, T{0});
        bj(std::span<const T>(xs), std::span<T>(ys));
        Eigen::Matrix<T, Eigen::Dynamic, 1> ys_exp(4);
        ys_exp << T{3}, T{5}, T{4}, T{3};
        expect_vectors_near(ys, ys_exp, Tolerance::for_type<T>(), "BlockJacobi singular block fallback");
    }

    // 3. Ilu0Preconditioner on general non-tridiagonal sparse matrix (2D convection-diffusion with fill-in)
    {
        const std::size_t nx = 5;
        const std::size_t ny = 5;
        const std::size_t n = nx * ny;
        auto A_eig = make_sparse_nonsym_convdiff_2d<T>(nx, ny, T{0.3}, T{0.5});
        auto A_csr = to_keisan_csr<IndexT>(A_eig);

        keisan::Ilu0Preconditioner<T, IndexT> ilu;
        ilu.analyze(A_csr);
        ilu.factorize(A_csr);
        EXPECT_EQ(ilu.size(), n);
        EXPECT_EQ(ilu.nnz(), A_csr.nnz());
        EXPECT_EQ(ilu.lu_values().size(), ilu.nnz());
        EXPECT_EQ(ilu.lu_values_span().size(), ilu.nnz());

        // Independent reference ILU(0) on A_csr's sorted CSR pattern
        std::vector<T> ref_lu(A_csr.values().begin(), A_csr.values().end());
        const auto& rp = A_csr.row_ptr();
        const auto& ci = A_csr.col_idx();
        std::vector<std::size_t> diag(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t p = rp[i]; p < rp[i + 1]; ++p) {
                if (ci[p] == i) {
                    diag[i] = p;
                    break;
                }
            }
        }
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t p = rp[i]; p < diag[i]; ++p) {
                const std::size_t k = ci[p];
                ref_lu[p] /= ref_lu[diag[k]];
                const T lik = ref_lu[p];
                for (std::size_t q = diag[k] + 1; q < rp[k + 1]; ++q) {
                    const std::size_t j = ci[q];
                    for (std::size_t m = rp[i]; m < rp[i + 1]; ++m) {
                        if (ci[m] == j) {
                            ref_lu[m] -= lik * ref_lu[q];
                            break;
                        }
                    }
                }
            }
        }
        expect_vectors_near(
            ilu.lu_values_span(), std::span<const T>(ref_lu),
            Tolerance::for_type<T>(), "Ilu0 general sparse LU values"
        );

        // Re-factorize via CsrMatrixView + update(CsrMatrixView)
        auto A2_eig = make_sparse_nonsym_convdiff_2d<T>(nx, ny, T{0.2}, T{1.5});
        auto A2_csr = to_keisan_csr<IndexT>(A2_eig);
        ilu.update(A2_csr.view());
        auto b = rng.make_aligned_vector<T>(n, T{-1}, T{1});
        keisan::aligned_vector<T> x(n, T{0});
        keisan::WorkspaceArena arena(1024 * 1024);
        auto res = keisan::gmres_solve(
            A2_csr, std::span<const T>(b), std::span<T>(x), arena, ilu, 20, solver_rtol<T>(), 500
        );
        EXPECT_TRUE(res.converged);
        expect_vectors_near(x, solve_with_eigen_lu(A2_eig, to_eigen_vec(b)), solver_tol<T>(), "Ilu0 general sparse GMRES solve");
    }
}

template<typename T, typename IndexT>
void test_all_solver_overloads_and_edges() {
    Rng rng(9004);
    const std::size_t n = 36; // 6x6 grid
    auto A_spd_eig = make_sparse_spd_laplacian_2d<T>(6, 6, T{0.2});
    auto A_spd = to_keisan_csr<IndexT>(A_spd_eig);
    auto A_ns_eig = make_sparse_nonsym_convdiff_2d<T>(6, 6, T{0.3}, T{0.2});
    auto A_ns = to_keisan_csr<IndexT>(A_ns_eig);

    auto b = rng.make_aligned_vector<T>(n, T{-1}, T{1});
    auto b_eig = to_eigen_vec(b);
    auto x_spd_ref = solve_with_eigen_lu(A_spd_eig, b_eig);
    auto x_ns_ref = solve_with_eigen_lu(A_ns_eig, b_eig);

    keisan::JacobiPreconditioner<T, IndexT> jac_spd(A_spd);
    keisan::JacobiPreconditioner<T, IndexT> jac_ns(A_ns);
    keisan::WorkspaceArena arena(1024 * 1024);
    const T rtol = solver_rtol<T>();

    // Exercise all 16 overloads of cg_solve
    {
        keisan::aligned_vector<T> scratch_nopre(keisan::cg_scratch_size(n));
        keisan::aligned_vector<T> scratch_pre(keisan::cg_preconditioned_scratch_size(n));
        std::size_t obs_count = 0;
        auto obs = [&](std::size_t, T) { ++obs_count; };
        auto check_cg = [&](const char* label, const keisan::aligned_vector<T>& x, keisan::KrylovResult<T> res) {
            EXPECT_TRUE(res.converged) << label;
            expect_vectors_near(x, x_spd_ref, solver_tol<T>(), label);
        };

        keisan::aligned_vector<T> x(n, T{0});
        // CsrMatrixView + scratch
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg view scratch", x, keisan::cg_solve(A_spd.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg view scratch obs", x, keisan::cg_solve(A_spd.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), obs, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg view scratch pre", x, keisan::cg_solve(A_spd.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_spd, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg view scratch pre obs", x, keisan::cg_solve(A_spd.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_spd, obs, rtol));
        // CsrMatrixView + arena
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg view arena", x, keisan::cg_solve(A_spd.view(), std::span<const T>(b), std::span<T>(x), arena, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg view arena obs", x, keisan::cg_solve(A_spd.view(), std::span<const T>(b), std::span<T>(x), arena, obs, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg view arena pre", x, keisan::cg_solve(A_spd.view(), std::span<const T>(b), std::span<T>(x), arena, jac_spd, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg view arena pre obs", x, keisan::cg_solve(A_spd.view(), std::span<const T>(b), std::span<T>(x), arena, jac_spd, obs, rtol));
        // CsrMatrix + scratch
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg mat scratch", x, keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg mat scratch obs", x, keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), obs, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg mat scratch pre", x, keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_spd, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg mat scratch pre obs", x, keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_spd, obs, rtol));
        // CsrMatrix + arena
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg mat arena", x, keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x), arena, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg mat arena obs", x, keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x), arena, obs, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg mat arena pre", x, keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x), arena, jac_spd, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_cg("cg mat arena pre obs", x, keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x), arena, jac_spd, obs, rtol));
        EXPECT_GT(obs_count, 0U);
    }

    // Exercise all 16 overloads of gmres_solve
    {
        const std::size_t restart = 15;
        keisan::aligned_vector<T> scratch_nopre(keisan::gmres_scratch_size(n, restart));
        keisan::aligned_vector<T> scratch_pre(keisan::gmres_preconditioned_scratch_size(n, restart));
        std::size_t obs_count = 0;
        auto obs = [&](std::size_t, T) { ++obs_count; };
        auto check_gmres = [&](const char* label, const keisan::aligned_vector<T>& x, keisan::KrylovResult<T> res) {
            EXPECT_TRUE(res.converged) << label;
            expect_vectors_near(x, x_ns_ref, solver_tol<T>(), label);
        };

        keisan::aligned_vector<T> x(n, T{0});
        // CsrMatrixView + scratch
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres view scratch", x, keisan::gmres_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres view scratch obs", x, keisan::gmres_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), obs, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres view scratch pre", x, keisan::gmres_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_ns, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres view scratch pre obs", x, keisan::gmres_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_ns, obs, restart, rtol));
        // CsrMatrixView + arena
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres view arena", x, keisan::gmres_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), arena, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres view arena obs", x, keisan::gmres_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), arena, obs, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres view arena pre", x, keisan::gmres_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), arena, jac_ns, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres view arena pre obs", x, keisan::gmres_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), arena, jac_ns, obs, restart, rtol));
        // CsrMatrix + scratch
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres mat scratch", x, keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres mat scratch obs", x, keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), obs, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres mat scratch pre", x, keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_ns, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres mat scratch pre obs", x, keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_ns, obs, restart, rtol));
        // CsrMatrix + arena
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres mat arena", x, keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x), arena, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres mat arena obs", x, keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x), arena, obs, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres mat arena pre", x, keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x), arena, jac_ns, restart, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_gmres("gmres mat arena pre obs", x, keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x), arena, jac_ns, obs, restart, rtol));
        EXPECT_GT(obs_count, 0U);
    }

    // Exercise all 16 overloads of bicgstab_solve
    {
        keisan::aligned_vector<T> scratch_nopre(keisan::bicgstab_scratch_size(n));
        keisan::aligned_vector<T> scratch_pre(keisan::bicgstab_preconditioned_scratch_size(n));
        std::size_t obs_count = 0;
        auto obs = [&](std::size_t, T) { ++obs_count; };
        auto check_bicg = [&](const char* label, const keisan::aligned_vector<T>& x, keisan::KrylovResult<T> res) {
            EXPECT_TRUE(res.converged) << label;
            expect_vectors_near(x, x_ns_ref, solver_tol<T>(), label);
        };

        keisan::aligned_vector<T> x(n, T{0});
        // CsrMatrixView + scratch
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab view scratch", x, keisan::bicgstab_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab view scratch obs", x, keisan::bicgstab_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), obs, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab view scratch pre", x, keisan::bicgstab_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_ns, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab view scratch pre obs", x, keisan::bicgstab_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_ns, obs, rtol));
        // CsrMatrixView + arena
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab view arena", x, keisan::bicgstab_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), arena, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab view arena obs", x, keisan::bicgstab_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), arena, obs, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab view arena pre", x, keisan::bicgstab_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), arena, jac_ns, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab view arena pre obs", x, keisan::bicgstab_solve(A_ns.view(), std::span<const T>(b), std::span<T>(x), arena, jac_ns, obs, rtol));
        // CsrMatrix + scratch
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab mat scratch", x, keisan::bicgstab_solve(A_ns, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab mat scratch obs", x, keisan::bicgstab_solve(A_ns, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_nopre), obs, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab mat scratch pre", x, keisan::bicgstab_solve(A_ns, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_ns, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab mat scratch pre obs", x, keisan::bicgstab_solve(A_ns, std::span<const T>(b), std::span<T>(x), std::span<T>(scratch_pre), jac_ns, obs, rtol));
        // CsrMatrix + arena
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab mat arena", x, keisan::bicgstab_solve(A_ns, std::span<const T>(b), std::span<T>(x), arena, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab mat arena obs", x, keisan::bicgstab_solve(A_ns, std::span<const T>(b), std::span<T>(x), arena, obs, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab mat arena pre", x, keisan::bicgstab_solve(A_ns, std::span<const T>(b), std::span<T>(x), arena, jac_ns, rtol));
        std::fill(x.begin(), x.end(), T{0});
        check_bicg("bicgstab mat arena pre obs", x, keisan::bicgstab_solve(A_ns, std::span<const T>(b), std::span<T>(x), arena, jac_ns, obs, rtol));
        EXPECT_GT(obs_count, 0U);
    }

    // Edge cases: n=0, n=1, max_iters=1 (non-convergence status), restart=1
    {
        keisan::CsrMatrix<T, IndexT> m0;
        std::vector<T> empty_v;
        EXPECT_TRUE(keisan::cg_solve(m0, std::span<const T>(empty_v), std::span<T>(empty_v), arena).converged);
        EXPECT_TRUE(keisan::gmres_solve(m0, std::span<const T>(empty_v), std::span<T>(empty_v), arena).converged);
        EXPECT_TRUE(keisan::bicgstab_solve(m0, std::span<const T>(empty_v), std::span<T>(empty_v), arena).converged);

        T d1 = T{4};
        auto m1 = keisan::CsrMatrix<T, IndexT>::from_dense(&d1, 1, 1);
        std::vector<T> b1 = {T{12}};
        std::vector<T> x1(1, T{0});
        EXPECT_TRUE(keisan::cg_solve(m1, std::span<const T>(b1), std::span<T>(x1), arena).converged);
        expect_scalars_near(x1[0], T{3}, Tolerance::for_type<T>(), "cg 1x1");
        x1[0] = T{0};
        EXPECT_TRUE(keisan::gmres_solve(m1, std::span<const T>(b1), std::span<T>(x1), arena, 1).converged);
        expect_scalars_near(x1[0], T{3}, Tolerance::for_type<T>(), "gmres 1x1");
        x1[0] = T{0};
        EXPECT_TRUE(keisan::bicgstab_solve(m1, std::span<const T>(b1), std::span<T>(x1), arena).converged);
        expect_scalars_near(x1[0], T{3}, Tolerance::for_type<T>(), "bicgstab 1x1");

        // max_iters=1 should return max_iterations status on n=36
        keisan::aligned_vector<T> x_short(n, T{0});
        auto r_cg = keisan::cg_solve(A_spd, std::span<const T>(b), std::span<T>(x_short), arena, T{0}, 1, T{0});
        EXPECT_FALSE(r_cg.converged);
        EXPECT_EQ(r_cg.status, keisan::KrylovStatus::max_iterations);
        std::fill(x_short.begin(), x_short.end(), T{0});
        auto r_gm = keisan::gmres_solve(A_ns, std::span<const T>(b), std::span<T>(x_short), arena, 5, T{0}, 1, T{0});
        EXPECT_FALSE(r_gm.converged);
        EXPECT_EQ(r_gm.status, keisan::KrylovStatus::max_iterations);
    }
}

} // namespace

TEST(EigenSparseTest, CsrConstructionAndViewsDouble) {
    KEISAN_CONTRACT("sparse.csr.construction", "sparse.csr.views");
    test_csr_construction_and_views<double, std::size_t>();
    test_csr_construction_and_views<double, std::uint32_t>();
}

TEST(EigenSparseTest, CsrConstructionAndViewsFloat) {
    KEISAN_CONTRACT("sparse.csr.construction", "sparse.csr.views");
    test_csr_construction_and_views<float, std::size_t>();
    test_csr_construction_and_views<float, std::uint32_t>();
}

TEST(EigenSparseTest, SpmvVsEigenDouble) {
    KEISAN_CONTRACT("sparse.spmv.reference");
    test_spmv_shapes_and_openmp<double, std::size_t>();
    test_spmv_shapes_and_openmp<double, std::uint32_t>();
}

TEST(EigenSparseTest, SpmvVsEigenFloat) {
    KEISAN_CONTRACT("sparse.spmv.reference");
    test_spmv_shapes_and_openmp<float, std::size_t>();
    test_spmv_shapes_and_openmp<float, std::uint32_t>();
}

TEST(EigenSparseTest, PreconditionersDouble) {
    KEISAN_CONTRACT("sparse.preconditioner.jacobi", "sparse.preconditioner.block_jacobi", "sparse.preconditioner.ilu0");
    test_jacobi_preconditioner<double, std::size_t>();
    test_block_jacobi_preconditioner<double, std::size_t>();
    test_ilu0_preconditioner<double, std::size_t>();
}

TEST(EigenSparseTest, PreconditionersFloat) {
    KEISAN_CONTRACT("sparse.preconditioner.jacobi", "sparse.preconditioner.block_jacobi", "sparse.preconditioner.ilu0");
    test_jacobi_preconditioner<float, std::uint32_t>();
    test_block_jacobi_preconditioner<float, std::uint32_t>();
    test_ilu0_preconditioner<float, std::uint32_t>();
}

TEST(EigenSparseTest, CgVsEigenDouble) {
    KEISAN_CONTRACT("sparse.solver.cg_accuracy");
    test_cg_vs_eigen<double, std::size_t>();
}

TEST(EigenSparseTest, CgVsEigenFloat) {
    KEISAN_CONTRACT("sparse.solver.cg_accuracy");
    test_cg_vs_eigen<float, std::uint32_t>();
}

TEST(EigenSparseTest, GmresVsEigenDouble) {
    KEISAN_CONTRACT("sparse.solver.gmres_accuracy");
    test_gmres_vs_eigen<double, std::size_t>();
}

TEST(EigenSparseTest, GmresVsEigenFloat) {
    KEISAN_CONTRACT("sparse.solver.gmres_accuracy");
    test_gmres_vs_eigen<float, std::uint32_t>();
}

TEST(EigenSparseTest, BicgstabVsEigenDouble) {
    KEISAN_CONTRACT("sparse.solver.bicgstab_accuracy");
    test_bicgstab_vs_eigen<double, std::size_t>();
}

TEST(EigenSparseTest, BicgstabVsEigenFloat) {
    KEISAN_CONTRACT("sparse.solver.bicgstab_accuracy");
    test_bicgstab_vs_eigen<float, std::uint32_t>();
}

TEST(EigenSparseTest, CsrEdgeCasesAndSpmvOverloads) {
    KEISAN_CONTRACT("sparse.validation.csr_metadata", "sparse.spmv.overloads");
    test_csr_edge_cases_and_spmv_overloads<double, std::size_t>();
    test_csr_edge_cases_and_spmv_overloads<float, std::uint32_t>();
    test_spmv_mixed_and_complex();
}

TEST(EigenSparseTest, PreconditionerEdgeCases) {
    KEISAN_CONTRACT("sparse.preconditioner.status", "sparse.validation.aliasing");
    test_preconditioner_edge_cases<double, std::size_t>();
    test_preconditioner_edge_cases<float, std::uint32_t>();
}

TEST(EigenSparseTest, AllSolverOverloadsAndEdges) {
    KEISAN_CONTRACT("sparse.solver.overloads", "sparse.solver.aliasing", "sparse.validation.aliasing");
    test_all_solver_overloads_and_edges<double, std::size_t>();
    test_all_solver_overloads_and_edges<float, std::uint32_t>();
}
