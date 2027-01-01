// benchmarks/bench_peer_eigen.cpp — Non-§3.3 Eigen 5.0 peer benchmarks
// Covers: kcore, kreduce, sparse (CSR spmv & Krylov solvers), and views
// (matvec, DiagonalView, TriangularView, SelfAdjointView).
// Usage: bench_peer_eigen [--quick] [--threads N]

#include <keisan/keisan.hpp>

#if defined(KEISAN_HAS_EIGEN_BENCH)
#include <Eigen/Dense>
#include <Eigen/Sparse>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define BENCH_NOINLINE __attribute__((noinline))
#else
#define BENCH_NOINLINE
#endif

namespace {

inline void escape_memory(void* p) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "r"(p) : "memory");
#else
    (void)p;
#endif
}

template<typename T>
inline void do_not_optimize(T& val) {
    escape_memory(&val);
}

struct Timing {
    double min_ms;
    double max_ms;
};

template<typename F>
Timing time_kernel(F&& f, int reps, int trials = 5) {
    for (int i = 0; i < 2; ++i) {
        f();
    }
    Timing t{1e300, 0.0};
    for (int k = 0; k < trials; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) {
            f();
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(reps);
        t.min_ms = std::min(t.min_ms, ms);
        t.max_ms = std::max(t.max_ms, ms);
    }
    return t;
}

void print_metric(const char* name, double value, const char* unit, const Timing& t) {
    const double spread = (t.min_ms > 0.0) ? (t.max_ms / t.min_ms) : 0.0;
    std::printf("%-54s %10.3f %-10s (min=%.4f ms, spread=%.2fx)\n",
                name, value, unit, t.min_ms, spread);
}

void check_or_fail(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "SANITY CHECK FAILED: %s\n", msg);
        std::exit(1);
    }
}

double max_abs_diff(std::span<const double> a, std::span<const double> b) {
    check_or_fail(a.size() == b.size(), "max_abs_diff size mismatch");
    double err = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::abs(a[i] - b[i]));
    }
    return err;
}

double max_abs_diff_complex(
    std::span<const std::complex<double>> a,
    std::span<const std::complex<double>> b
) {
    check_or_fail(a.size() == b.size(), "max_abs_diff_complex size mismatch");
    double err = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        err = std::max(err, std::abs(a[i] - b[i]));
    }
    return err;
}

// -----------------------------------------------------------------------------
// [1] kcore: fused 1D vector expression ops & complex expressions
// -----------------------------------------------------------------------------

BENCH_NOINLINE void run_kcore_fused(
    const keisan::aligned_vector<double>& x,
    const keisan::aligned_vector<double>& y,
    const keisan::aligned_vector<double>& z,
    keisan::aligned_vector<double>& dst
) {
    using namespace keisan::ops;
    keisan::noalias(dst) <<= 1.75 * x + y * (-0.5) - (x * y) / (keisan::abs(z) + 1.0);
    escape_memory(dst.data());
}

BENCH_NOINLINE void run_kcore_axpy(
    const keisan::aligned_vector<double>& x,
    const keisan::aligned_vector<double>& y,
    keisan::aligned_vector<double>& dst
) {
    using namespace keisan::ops;
    keisan::noalias(dst) <<= 2.25 * x + y;
    escape_memory(dst.data());
}

BENCH_NOINLINE void run_kcore_complex(
    std::span<const std::complex<double>> a,
    std::span<const std::complex<double>> b,
    keisan::aligned_vector<std::complex<double>>& dst
) {
    using namespace keisan::ops;
    keisan::noalias(dst) <<= keisan::conj(a) * b + 0.5 * a;
    escape_memory(dst.data());
}

void bench_kcore(bool quick) {
    const std::size_t n = quick ? 65536 : 262144;
    const int trials = quick ? 3 : 5;
    const int reps = quick ? 80 : 120;
    std::printf("\n[1] kcore: fused 1D vector & complex expressions (N=%zu)\n", n);

    keisan::aligned_vector<double> x(n), y(n), z(n), dst(n, 0.0), ref(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(static_cast<int>((i * 13) % 29) - 14);
        x[i] = 0.1 * d;
        y[i] = 0.05 * static_cast<double>(static_cast<int>((i * 7) % 19) - 9);
        z[i] = 1.0 + 0.05 * static_cast<double>(i % 17);
    }

    // Fused 1D expression: 1.75*x - 0.5*y - (x*y)/(|z|+1)
    {
        for (std::size_t i = 0; i < n; ++i) {
            ref[i] = 1.75 * x[i] + y[i] * (-0.5) - (x[i] * y[i]) / (std::abs(z[i]) + 1.0);
        }
        run_kcore_fused(x, y, z, dst);
        check_or_fail(max_abs_diff(dst, ref) < 1e-12, "kcore fused expr vs scalar");

        const double bytes = static_cast<double>(n) * sizeof(double) * 4.0;
        const Timing t_k = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            run_kcore_fused(x, y, z, dst);
        }, reps, trials);
        print_metric("kcore fused 1D expr (noalias)", bytes / (t_k.min_ms * 1e6), "GB/s", t_k);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const Eigen::ArrayXd> ex(x.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<const Eigen::ArrayXd> ey(y.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<const Eigen::ArrayXd> ez(z.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<Eigen::ArrayXd> edst(ref.data(), static_cast<Eigen::Index>(n));
        edst = 1.75 * ex + ey * (-0.5) - (ex * ey) / (ez.abs() + 1.0);
        run_kcore_fused(x, y, z, dst);
        check_or_fail(max_abs_diff(dst, ref) < 1e-12, "kcore fused expr vs Eigen 5.0");

        const Timing t_e = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            edst = 1.75 * ex + ey * (-0.5) - (ex * ey) / (ez.abs() + 1.0);
            escape_memory(ref.data());
        }, reps, trials);
        print_metric("Eigen5 ArrayXd fused 1D expr", bytes / (t_e.min_ms * 1e6), "GB/s", t_e);
#endif
    }

    // Fused AXPY: 2.25*x + y
    {
        for (std::size_t i = 0; i < n; ++i) {
            ref[i] = 2.25 * x[i] + y[i];
        }
        run_kcore_axpy(x, y, dst);
        check_or_fail(max_abs_diff(dst, ref) < 1e-12, "kcore axpy vs scalar");

        const double bytes = static_cast<double>(n) * sizeof(double) * 3.0;
        const Timing t_k = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            run_kcore_axpy(x, y, dst);
        }, reps, trials);
        print_metric("kcore fused axpy 2.25*x + y (noalias)", bytes / (t_k.min_ms * 1e6), "GB/s", t_k);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const Eigen::ArrayXd> ex(x.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<const Eigen::ArrayXd> ey(y.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<Eigen::ArrayXd> edst(ref.data(), static_cast<Eigen::Index>(n));
        edst = 2.25 * ex + ey;
        run_kcore_axpy(x, y, dst);
        check_or_fail(max_abs_diff(dst, ref) < 1e-12, "kcore axpy vs Eigen 5.0");

        const Timing t_e = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            edst = 2.25 * ex + ey;
            escape_memory(ref.data());
        }, reps, trials);
        print_metric("Eigen5 ArrayXd axpy 2.25*x + y", bytes / (t_e.min_ms * 1e6), "GB/s", t_e);
#endif
    }

    // Complex expression: conj(a) * b + 0.5 * a
    {
        using C = std::complex<double>;
        keisan::aligned_vector<C> a(n), b(n), cdst(n, C{0.0, 0.0}), cref(n, C{0.0, 0.0});
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = C(0.1 * static_cast<double>(static_cast<int>((i * 5) % 17) - 8),
                     0.1 * static_cast<double>(static_cast<int>((i * 3) % 13) - 6));
            b[i] = C(0.1 * static_cast<double>(static_cast<int>((i * 7) % 19) - 9),
                     -0.1 * static_cast<double>(static_cast<int>((i * 11) % 15) - 7));
            cref[i] = std::conj(a[i]) * b[i] + 0.5 * a[i];
        }
        const std::span<const C> av(a);
        const std::span<const C> bv(b);
        run_kcore_complex(av, bv, cdst);
        check_or_fail(max_abs_diff_complex(cdst, cref) < 1e-12, "kcore complex expr vs scalar");

        const double bytes = static_cast<double>(n) * sizeof(C) * 3.0;
        const Timing t_k = time_kernel([&] {
            a[0] = (a[0].real() > 2.0) ? C{0.1, 0.2} : (a[0] + C{1e-4, 0.0});
            run_kcore_complex(av, bv, cdst);
        }, reps, trials);
        print_metric("kcore complex conj(a)*b + 0.5*a", bytes / (t_k.min_ms * 1e6), "GB/s", t_k);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const Eigen::ArrayXcd> ea(a.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<const Eigen::ArrayXcd> eb(b.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<Eigen::ArrayXcd> eout(cref.data(), static_cast<Eigen::Index>(n));
        eout = ea.conjugate() * eb + 0.5 * ea;
        run_kcore_complex(av, bv, cdst);
        check_or_fail(max_abs_diff_complex(cdst, cref) < 1e-12, "kcore complex expr vs Eigen 5.0");

        const Timing t_e = time_kernel([&] {
            a[0] = (a[0].real() > 2.0) ? C{0.1, 0.2} : (a[0] + C{1e-4, 0.0});
            eout = ea.conjugate() * eb + 0.5 * ea;
            escape_memory(cref.data());
        }, reps, trials);
        print_metric("Eigen5 ArrayXcd conj(a)*b + 0.5*a", bytes / (t_e.min_ms * 1e6), "GB/s", t_e);
#endif
    }
}

// -----------------------------------------------------------------------------
// [2] kreduce: sum, dot, norm_l2
// -----------------------------------------------------------------------------

void bench_kreduce(bool quick) {
    const std::size_t n = quick ? 262144 : 1048576;
    const int trials = quick ? 3 : 5;
    const int reps = quick ? 40 : 60;
    std::printf("\n[2] kreduce: sum, dot, norm_l2 (double, N=%zu)\n", n);

    keisan::aligned_vector<double> u(n), v(n);
    double ref_sum = 0.0;
    double ref_dot = 0.0;
    double ref_sq = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        u[i] = 0.5 + 0.01 * static_cast<double>(static_cast<int>((i * 7) % 19) - 9);
        v[i] = -0.25 + 0.02 * static_cast<double>(static_cast<int>((i * 5) % 17) - 8);
        ref_sum += u[i];
        ref_dot += u[i] * v[i];
        ref_sq += u[i] * u[i];
    }
    const double ref_norm = std::sqrt(ref_sq);
    const double tol = 1e-9 * std::max(1.0, std::abs(ref_sum));

    check_or_fail(std::abs(keisan::sum(u, keisan::ReductionPolicy::FAST) - ref_sum) < tol, "kreduce sum FAST");
    check_or_fail(std::abs(keisan::sum(u, keisan::ReductionPolicy::REPRODUCIBLE) - ref_sum) < tol, "kreduce sum REPRO");
    check_or_fail(std::abs(keisan::dot(u, v, keisan::ReductionPolicy::FAST) - ref_dot) < tol, "kreduce dot FAST");
    check_or_fail(std::abs(keisan::dot(u, v, keisan::ReductionPolicy::REPRODUCIBLE) - ref_dot) < tol, "kreduce dot REPRO");
    check_or_fail(std::abs(keisan::norm_l2(u, keisan::ReductionPolicy::FAST) - ref_norm) < 1e-9 * ref_norm, "kreduce norm_l2 FAST");
    check_or_fail(std::abs(keisan::norm_l2(u, keisan::ReductionPolicy::REPRODUCIBLE) - ref_norm) < 1e-9 * ref_norm, "kreduce norm_l2 REPRO");

    const double b1 = static_cast<double>(n) * sizeof(double);
    const double b2 = static_cast<double>(n) * sizeof(double) * 2.0;
    double sink = 0.0;

    // sum
    {
        const Timing t_f = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += keisan::sum(u, keisan::ReductionPolicy::FAST);
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("kreduce::sum (FAST)", b1 / (t_f.min_ms * 1e6), "GB/s", t_f);

        const Timing t_r = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += keisan::sum(u, keisan::ReductionPolicy::REPRODUCIBLE);
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("kreduce::sum (REPRODUCIBLE)", b1 / (t_r.min_ms * 1e6), "GB/s", t_r);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const Eigen::VectorXd> eu(u.data(), static_cast<Eigen::Index>(n));
        const Timing t_e = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += eu.sum();
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("Eigen5 VectorXd::sum", b1 / (t_e.min_ms * 1e6), "GB/s", t_e);
#endif
    }

    // dot
    {
        const Timing t_f = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += keisan::dot(u, v, keisan::ReductionPolicy::FAST);
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("kreduce::dot (FAST)", b2 / (t_f.min_ms * 1e6), "GB/s", t_f);

        const Timing t_r = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += keisan::dot(u, v, keisan::ReductionPolicy::REPRODUCIBLE);
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("kreduce::dot (REPRODUCIBLE)", b2 / (t_r.min_ms * 1e6), "GB/s", t_r);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const Eigen::VectorXd> eu(u.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<const Eigen::VectorXd> ev(v.data(), static_cast<Eigen::Index>(n));
        const Timing t_e = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += eu.dot(ev);
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("Eigen5 VectorXd::dot", b2 / (t_e.min_ms * 1e6), "GB/s", t_e);
#endif
    }

    // norm_l2
    {
        const Timing t_f = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += keisan::norm_l2(u, keisan::ReductionPolicy::FAST);
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("kreduce::norm_l2 (FAST)", b1 / (t_f.min_ms * 1e6), "GB/s", t_f);

        const Timing t_r = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += keisan::norm_l2(u, keisan::ReductionPolicy::REPRODUCIBLE);
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("kreduce::norm_l2 (REPRODUCIBLE)", b1 / (t_r.min_ms * 1e6), "GB/s", t_r);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const Eigen::VectorXd> eu(u.data(), static_cast<Eigen::Index>(n));
        const Timing t_e = time_kernel([&] {
            u[0] = (u[0] > 2.0) ? 0.5 : (u[0] + 1e-6);
            sink += eu.norm();
            do_not_optimize(sink);
        }, reps, trials);
        print_metric("Eigen5 VectorXd::norm", b1 / (t_e.min_ms * 1e6), "GB/s", t_e);
#endif
    }
}

// -----------------------------------------------------------------------------
// [3] sparse: CSR spmv & Krylov solvers (cg_solve, gmres_solve, bicgstab_solve)
// -----------------------------------------------------------------------------

keisan::CsrMatrix<double, std::uint32_t> build_laplacian_2d(
    std::size_t nx, std::size_t ny, double diag_shift = 0.05
) {
    const std::size_t n = nx * ny;
    keisan::aligned_vector<std::uint32_t> row_ptr(n + 1, 0U);
    keisan::aligned_vector<std::uint32_t> col_idx;
    keisan::aligned_vector<double> values;
    col_idx.reserve(5 * n);
    values.reserve(5 * n);

    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t r = y * nx + x;
            row_ptr[r] = static_cast<std::uint32_t>(col_idx.size());
            if (y > 0) {
                col_idx.push_back(static_cast<std::uint32_t>(r - nx));
                values.push_back(-1.0);
            }
            if (x > 0) {
                col_idx.push_back(static_cast<std::uint32_t>(r - 1));
                values.push_back(-1.0);
            }
            col_idx.push_back(static_cast<std::uint32_t>(r));
            values.push_back(4.0 + diag_shift);
            if (x + 1 < nx) {
                col_idx.push_back(static_cast<std::uint32_t>(r + 1));
                values.push_back(-1.0);
            }
            if (y + 1 < ny) {
                col_idx.push_back(static_cast<std::uint32_t>(r + nx));
                values.push_back(-1.0);
            }
        }
    }
    row_ptr[n] = static_cast<std::uint32_t>(col_idx.size());
    return keisan::CsrMatrix<double, std::uint32_t>(
        n, n, std::move(row_ptr), std::move(col_idx), std::move(values)
    );
}

keisan::CsrMatrix<double, std::uint32_t> build_convdiff_2d(
    std::size_t nx, std::size_t ny, double adv = 0.25, double diag_shift = 0.4
) {
    const std::size_t n = nx * ny;
    keisan::aligned_vector<std::uint32_t> row_ptr(n + 1, 0U);
    keisan::aligned_vector<std::uint32_t> col_idx;
    keisan::aligned_vector<double> values;
    col_idx.reserve(5 * n);
    values.reserve(5 * n);

    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t r = y * nx + x;
            row_ptr[r] = static_cast<std::uint32_t>(col_idx.size());
            if (y > 0) {
                col_idx.push_back(static_cast<std::uint32_t>(r - nx));
                values.push_back(-1.0 - adv * 0.5);
            }
            if (x > 0) {
                col_idx.push_back(static_cast<std::uint32_t>(r - 1));
                values.push_back(-1.0 - adv);
            }
            col_idx.push_back(static_cast<std::uint32_t>(r));
            values.push_back(4.0 + diag_shift);
            if (x + 1 < nx) {
                col_idx.push_back(static_cast<std::uint32_t>(r + 1));
                values.push_back(-1.0 + adv * 0.25);
            }
            if (y + 1 < ny) {
                col_idx.push_back(static_cast<std::uint32_t>(r + nx));
                values.push_back(-1.0 + adv * 0.15);
            }
        }
    }
    row_ptr[n] = static_cast<std::uint32_t>(col_idx.size());
    return keisan::CsrMatrix<double, std::uint32_t>(
        n, n, std::move(row_ptr), std::move(col_idx), std::move(values)
    );
}

keisan::aligned_vector<double> make_rhs(std::size_t n) {
    keisan::aligned_vector<double> b(n);
    for (std::size_t i = 0; i < n; ++i) {
        b[i] = std::sin(0.013 * static_cast<double>(i + 1));
    }
    return b;
}

#if defined(KEISAN_HAS_EIGEN_BENCH)
Eigen::SparseMatrix<double, Eigen::RowMajor, int> to_eigen_csr(
    const keisan::CsrMatrix<double, std::uint32_t>& csr
) {
    std::vector<Eigen::Triplet<double, int>> triplets;
    triplets.reserve(csr.nnz());
    const auto* rp = csr.row_ptr().data();
    const auto* ci = csr.col_idx().data();
    const auto* vals = csr.values().data();
    for (std::size_t r = 0; r < csr.rows(); ++r) {
        for (std::uint32_t k = rp[r]; k < rp[r + 1]; ++k) {
            triplets.emplace_back(static_cast<int>(r), static_cast<int>(ci[k]), vals[k]);
        }
    }
    Eigen::SparseMatrix<double, Eigen::RowMajor, int> mat(
        static_cast<Eigen::Index>(csr.rows()),
        static_cast<Eigen::Index>(csr.cols())
    );
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}
#endif

void bench_sparse(bool quick) {
    const int trials = quick ? 3 : 5;
    std::printf("\n[3] sparse: CSR spmv & Krylov solvers\n");

    // 3a. CSR SpMV (2D SPD Laplacian)
    {
        const std::size_t grid = quick ? 128 : 256;
        const auto A = build_laplacian_2d(grid, grid, 0.05);
        const std::size_t n = A.rows();
        const std::size_t nnz = A.nnz();
        keisan::aligned_vector<double> x = make_rhs(n);
        keisan::aligned_vector<double> y(n, 0.0);
        const double bytes = static_cast<double>(nnz) * (sizeof(double) + sizeof(std::uint32_t))
                           + static_cast<double>(n) * (sizeof(std::uint32_t) + 2.0 * sizeof(double));
        const int reps = quick ? 30 : 20;

        keisan::spmv(A.const_view(), std::span<const double>(x), std::span<double>(y));
        char lbl[96];
        const Timing t_k = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-6);
            keisan::spmv(A.const_view(), std::span<const double>(x), std::span<double>(y));
            escape_memory(y.data());
        }, reps, trials);
        std::snprintf(lbl, sizeof(lbl), "sparse::spmv 2D %zux%zu (double/u32)", grid, grid);
        print_metric(lbl, bytes / (t_k.min_ms * 1e6), "GB/s", t_k);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        const auto eA = to_eigen_csr(A);
        keisan::aligned_vector<double> ey_buf(n, 0.0);
        Eigen::Map<const Eigen::VectorXd> ex(x.data(), static_cast<Eigen::Index>(n));
        Eigen::Map<Eigen::VectorXd> ey(ey_buf.data(), static_cast<Eigen::Index>(n));
        keisan::spmv(A.const_view(), std::span<const double>(x), std::span<double>(y));
        ey.noalias() = eA * ex;
        check_or_fail(max_abs_diff(y, ey_buf) < 1e-12, "sparse::spmv vs Eigen 5.0");

        const Timing t_e = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-6);
            ey.noalias() = eA * ex;
            escape_memory(ey_buf.data());
        }, reps, trials);
        std::snprintf(lbl, sizeof(lbl), "Eigen5 SparseMatrix*vec 2D %zux%zu", grid, grid);
        print_metric(lbl, bytes / (t_e.min_ms * 1e6), "GB/s", t_e);
#endif
    }

    // 3b. Krylov solvers
    const std::size_t sgrid = quick ? 32 : 48;
    const std::size_t n = sgrid * sgrid;
    constexpr double rtol = 1e-8;
    constexpr std::size_t max_iters = 1000;
    const auto A_spd = build_laplacian_2d(sgrid, sgrid, 0.05);
    const auto A_ns = build_convdiff_2d(sgrid, sgrid, 0.25, 0.4);
    const auto b = make_rhs(n);
    keisan::aligned_vector<double> x(n, 0.0);
    keisan::WorkspaceArena arena(8 * 1024 * 1024);

    keisan::JacobiPreconditioner<double, std::uint32_t> jac_spd(A_spd);
    keisan::JacobiPreconditioner<double, std::uint32_t> jac_ns(A_ns);

    keisan::KrylovResult<double> last_res{};
    char lbl[96];

    // CG (SPD)
    {
        auto run_cg = [&] {
            std::fill(x.begin(), x.end(), 0.0);
            last_res = keisan::cg_solve(
                A_spd.const_view(), std::span<const double>(b), std::span<double>(x), arena, rtol, max_iters
            );
            do_not_optimize(last_res.residual_norm);
        };
        run_cg();
        check_or_fail(last_res.converged, "cg_solve unprecond converged");
        const std::size_t cg_iters = last_res.iterations;
        const Timing t_k = time_kernel(run_cg, quick ? 3 : 5, trials);
        std::snprintf(lbl, sizeof(lbl), "sparse::cg_solve (%zux%zu, %zu it)", sgrid, sgrid, cg_iters);
        print_metric(lbl, t_k.min_ms, "ms", t_k);

        auto run_cg_j = [&] {
            std::fill(x.begin(), x.end(), 0.0);
            last_res = keisan::cg_solve(
                A_spd.const_view(), std::span<const double>(b), std::span<double>(x), arena, jac_spd, rtol, max_iters
            );
            do_not_optimize(last_res.residual_norm);
        };
        run_cg_j();
        check_or_fail(last_res.converged, "cg_solve Jacobi converged");
        const std::size_t cgj_iters = last_res.iterations;
        const Timing t_kj = time_kernel(run_cg_j, quick ? 3 : 5, trials);
        std::snprintf(lbl, sizeof(lbl), "sparse::cg_solve+Jacobi (%zux%zu, %zu it)", sgrid, sgrid, cgj_iters);
        print_metric(lbl, t_kj.min_ms, "ms", t_kj);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        const auto eA = to_eigen_csr(A_spd);
        Eigen::Map<const Eigen::VectorXd> eb(b.data(), static_cast<Eigen::Index>(n));
        Eigen::VectorXd ex(static_cast<Eigen::Index>(n));

        Eigen::ConjugateGradient<
            Eigen::SparseMatrix<double, Eigen::RowMajor, int>,
            Eigen::Lower | Eigen::Upper,
            Eigen::IdentityPreconditioner> eig_cg;
        eig_cg.setTolerance(rtol);
        eig_cg.setMaxIterations(static_cast<Eigen::Index>(max_iters));
        eig_cg.compute(eA);
        ex = eig_cg.solve(eb);
        check_or_fail(eig_cg.info() == Eigen::Success, "Eigen CG converged");
        const Eigen::Index eig_cg_iters = eig_cg.iterations();
        const Timing t_e = time_kernel([&] {
            ex = eig_cg.solve(eb);
            escape_memory(ex.data());
        }, quick ? 3 : 5, trials);
        std::snprintf(lbl, sizeof(lbl), "Eigen5 CG Identity (%zux%zu, %ld it)",
                      sgrid, sgrid, static_cast<long>(eig_cg_iters));
        print_metric(lbl, t_e.min_ms, "ms", t_e);

        Eigen::ConjugateGradient<
            Eigen::SparseMatrix<double, Eigen::RowMajor, int>,
            Eigen::Lower | Eigen::Upper,
            Eigen::DiagonalPreconditioner<double>> eig_cg_d;
        eig_cg_d.setTolerance(rtol);
        eig_cg_d.setMaxIterations(static_cast<Eigen::Index>(max_iters));
        eig_cg_d.compute(eA);
        ex = eig_cg_d.solve(eb);
        check_or_fail(eig_cg_d.info() == Eigen::Success, "Eigen CG DiagonalPrecond converged");
        const Eigen::Index eig_cgd_iters = eig_cg_d.iterations();
        const Timing t_ed = time_kernel([&] {
            ex = eig_cg_d.solve(eb);
            escape_memory(ex.data());
        }, quick ? 3 : 5, trials);
        std::snprintf(lbl, sizeof(lbl), "Eigen5 CG Diagonal (%zux%zu, %ld it)",
                      sgrid, sgrid, static_cast<long>(eig_cgd_iters));
        print_metric(lbl, t_ed.min_ms, "ms", t_ed);
#endif
    }

    // GMRES(30) & BiCGSTAB (Nonsymmetric 2D ConvDiff)
    {
        auto run_gmres = [&] {
            std::fill(x.begin(), x.end(), 0.0);
            last_res = keisan::gmres_solve(
                A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, 30, rtol, max_iters
            );
            do_not_optimize(last_res.residual_norm);
        };
        run_gmres();
        check_or_fail(last_res.converged, "gmres_solve unprecond converged");
        const std::size_t gm_iters = last_res.iterations;
        const Timing t_gm = time_kernel(run_gmres, quick ? 2 : 4, trials);
        std::snprintf(lbl, sizeof(lbl), "sparse::gmres_solve(30) (%zux%zu, %zu it)", sgrid, sgrid, gm_iters);
        print_metric(lbl, t_gm.min_ms, "ms", t_gm);

        auto run_gmres_j = [&] {
            std::fill(x.begin(), x.end(), 0.0);
            last_res = keisan::gmres_solve(
                A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, jac_ns, 30, rtol, max_iters
            );
            do_not_optimize(last_res.residual_norm);
        };
        run_gmres_j();
        check_or_fail(last_res.converged, "gmres_solve Jacobi converged");
        const std::size_t gmj_iters = last_res.iterations;
        const Timing t_gmj = time_kernel(run_gmres_j, quick ? 2 : 4, trials);
        std::snprintf(lbl, sizeof(lbl), "sparse::gmres_solve(30)+Jacobi (%zux%zu, %zu it)", sgrid, sgrid, gmj_iters);
        print_metric(lbl, t_gmj.min_ms, "ms", t_gmj);

        auto run_bi = [&] {
            std::fill(x.begin(), x.end(), 0.0);
            last_res = keisan::bicgstab_solve(
                A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, rtol, max_iters
            );
            do_not_optimize(last_res.residual_norm);
        };
        run_bi();
        check_or_fail(last_res.converged, "bicgstab_solve unprecond converged");
        const std::size_t bi_iters = last_res.iterations;
        const Timing t_bi = time_kernel(run_bi, quick ? 3 : 5, trials);
        std::snprintf(lbl, sizeof(lbl), "sparse::bicgstab_solve (%zux%zu, %zu it)", sgrid, sgrid, bi_iters);
        print_metric(lbl, t_bi.min_ms, "ms", t_bi);

        auto run_bi_j = [&] {
            std::fill(x.begin(), x.end(), 0.0);
            last_res = keisan::bicgstab_solve(
                A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, jac_ns, rtol, max_iters
            );
            do_not_optimize(last_res.residual_norm);
        };
        run_bi_j();
        check_or_fail(last_res.converged, "bicgstab_solve Jacobi converged");
        const std::size_t bij_iters = last_res.iterations;
        const Timing t_bij = time_kernel(run_bi_j, quick ? 3 : 5, trials);
        std::snprintf(lbl, sizeof(lbl), "sparse::bicgstab_solve+Jacobi (%zux%zu, %zu it)", sgrid, sgrid, bij_iters);
        print_metric(lbl, t_bij.min_ms, "ms", t_bij);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        const auto eA = to_eigen_csr(A_ns);
        Eigen::Map<const Eigen::VectorXd> eb(b.data(), static_cast<Eigen::Index>(n));
        Eigen::VectorXd ex(static_cast<Eigen::Index>(n));

        Eigen::BiCGSTAB<
            Eigen::SparseMatrix<double, Eigen::RowMajor, int>,
            Eigen::IdentityPreconditioner> eig_bi;
        eig_bi.setTolerance(rtol);
        eig_bi.setMaxIterations(static_cast<Eigen::Index>(max_iters));
        eig_bi.compute(eA);
        ex = eig_bi.solve(eb);
        check_or_fail(eig_bi.info() == Eigen::Success, "Eigen BiCGSTAB converged");
        const Eigen::Index eig_bi_iters = eig_bi.iterations();
        const Timing t_e = time_kernel([&] {
            ex = eig_bi.solve(eb);
            escape_memory(ex.data());
        }, quick ? 3 : 5, trials);
        std::snprintf(lbl, sizeof(lbl), "Eigen5 BiCGSTAB Identity (%zux%zu, %ld it)",
                      sgrid, sgrid, static_cast<long>(eig_bi_iters));
        print_metric(lbl, t_e.min_ms, "ms", t_e);

        Eigen::BiCGSTAB<
            Eigen::SparseMatrix<double, Eigen::RowMajor, int>,
            Eigen::DiagonalPreconditioner<double>> eig_bi_d;
        eig_bi_d.setTolerance(rtol);
        eig_bi_d.setMaxIterations(static_cast<Eigen::Index>(max_iters));
        eig_bi_d.compute(eA);
        ex = eig_bi_d.solve(eb);
        check_or_fail(eig_bi_d.info() == Eigen::Success, "Eigen BiCGSTAB DiagonalPrecond converged");
        const Eigen::Index eig_bid_iters = eig_bi_d.iterations();
        const Timing t_ed = time_kernel([&] {
            ex = eig_bi_d.solve(eb);
            escape_memory(ex.data());
        }, quick ? 3 : 5, trials);
        std::snprintf(lbl, sizeof(lbl), "Eigen5 BiCGSTAB Diagonal (%zux%zu, %ld it)",
                      sgrid, sgrid, static_cast<long>(eig_bid_iters));
        print_metric(lbl, t_ed.min_ms, "ms", t_ed);
#endif
    }
}

// -----------------------------------------------------------------------------
// [4] views: matvec, DiagonalView, TriangularView, SelfAdjointView
// -----------------------------------------------------------------------------

void bench_views(bool quick) {
    const int trials = quick ? 3 : 5;
    const std::size_t m = quick ? 128 : 256;
    const std::size_t k = quick ? 32 : 64;
    const std::size_t n_diag = quick ? 65536 : 262144;
    std::printf("\n[4] views: matvec, DiagonalView, TriangularView, SelfAdjointView (N=%zu, K=%zu)\n", m, k);

#if defined(KEISAN_HAS_EIGEN_BENCH)
    using RM = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
#endif

    // 4a. MatrixView matvec
    {
        std::vector<double> A(m * m), x(m), y(m, 0.0), ref(m, 0.0);
        for (std::size_t i = 0; i < A.size(); ++i) {
            A[i] = 0.01 * static_cast<double>(static_cast<int>((i * 7) % 19) - 9);
        }
        for (std::size_t i = 0; i < m; ++i) {
            x[i] = 0.1 * static_cast<double>(static_cast<int>((i * 5) % 13) - 6);
        }
        for (std::size_t i = 0; i < m; ++i) {
            double acc = 0.0;
            for (std::size_t j = 0; j < m; ++j) acc += A[i * m + j] * x[j];
            ref[i] = acc;
        }
        keisan::MatrixView<const double> Av(A.data(), m, m);
        keisan::matvec(Av, std::span<const double>(x), std::span<double>(y));
        check_or_fail(max_abs_diff(y, ref) < 1e-11, "views::matvec vs scalar");

        const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(m);
        const int reps = quick ? 400 : 150;
        const Timing t_k = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            keisan::matvec(Av, std::span<const double>(x), std::span<double>(y));
            escape_memory(y.data());
        }, reps, trials);
        print_metric("views::MatrixView matvec", flops / (t_k.min_ms * 1e6), "GFLOP/s", t_k);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const RM> eA(A.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m));
        Eigen::Map<const Eigen::VectorXd> ex(x.data(), static_cast<Eigen::Index>(m));
        Eigen::Map<Eigen::VectorXd> ey(ref.data(), static_cast<Eigen::Index>(m));
        keisan::matvec(Av, std::span<const double>(x), std::span<double>(y));
        ey.noalias() = eA * ex;
        check_or_fail(max_abs_diff(y, ref) < 1e-11, "views::matvec vs Eigen 5.0");

        const Timing t_e = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            ey.noalias() = eA * ex;
            escape_memory(ref.data());
        }, reps, trials);
        print_metric("Eigen5 MatrixXd * VectorXd", flops / (t_e.min_ms * 1e6), "GFLOP/s", t_e);
#endif
    }

    // 4b. DiagonalView: matvec, diagonal_solve, diagonal_left_scale, diagonal_right_scale
    {
        std::vector<double> d(n_diag), x(n_diag), y(n_diag, 0.0), ref(n_diag, 0.0);
        for (std::size_t i = 0; i < n_diag; ++i) {
            d[i] = 1.5 + 0.01 * static_cast<double>(i % 23);
            x[i] = 0.25 + 0.01 * static_cast<double>(static_cast<int>((i * 3) % 17) - 8);
        }
        keisan::DiagonalView<const double> Dv(d);
        const double bytes = static_cast<double>(n_diag) * sizeof(double) * 3.0;
        const int reps = quick ? 80 : 120;

        keisan::matvec(Dv, std::span<const double>(x), keisan::noalias(y));
        for (std::size_t i = 0; i < n_diag; ++i) ref[i] = d[i] * x[i];
        check_or_fail(max_abs_diff(y, ref) < 1e-12, "DiagonalView matvec vs scalar");
        const Timing t_dm = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.25 : (x[0] + 1e-4);
            keisan::matvec(Dv, std::span<const double>(x), keisan::noalias(y));
            escape_memory(y.data());
        }, reps, trials);
        print_metric("views::DiagonalView matvec", bytes / (t_dm.min_ms * 1e6), "GB/s", t_dm);

        const auto st = keisan::diagonal_solve(Dv, std::span<const double>(x), keisan::noalias(y));
        check_or_fail(st == keisan::StructuredSolveStatus::ok, "DiagonalView solve ok");
        for (std::size_t i = 0; i < n_diag; ++i) ref[i] = x[i] / d[i];
        check_or_fail(max_abs_diff(y, ref) < 1e-12, "DiagonalView solve vs scalar");
        const Timing t_ds = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.25 : (x[0] + 1e-4);
            (void)keisan::diagonal_solve(Dv, std::span<const double>(x), keisan::noalias(y));
            escape_memory(y.data());
        }, reps, trials);
        print_metric("views::DiagonalView diagonal_solve", bytes / (t_ds.min_ms * 1e6), "GB/s", t_ds);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const Eigen::VectorXd> ed_vec(d.data(), static_cast<Eigen::Index>(n_diag));
        Eigen::Map<const Eigen::VectorXd> ex(x.data(), static_cast<Eigen::Index>(n_diag));
        Eigen::Map<Eigen::VectorXd> ey(ref.data(), static_cast<Eigen::Index>(n_diag));
        const auto eD = ed_vec.asDiagonal();

        const Timing t_edm = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.25 : (x[0] + 1e-4);
            ey.noalias() = eD * ex;
            escape_memory(ref.data());
        }, reps, trials);
        print_metric("Eigen5 DiagonalMatrix * vec", bytes / (t_edm.min_ms * 1e6), "GB/s", t_edm);

        const Timing t_eds = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.25 : (x[0] + 1e-4);
            ey.noalias() = eD.inverse() * ex;
            escape_memory(ref.data());
        }, reps, trials);
        print_metric("Eigen5 DiagonalMatrix::inverse * vec", bytes / (t_eds.min_ms * 1e6), "GB/s", t_eds);
#endif

        // Diagonal left/right matrix scaling (m x m)
        std::vector<double> dm(m), A(m * m), C(m * m, 0.0), Cref(m * m, 0.0);
        for (std::size_t i = 0; i < m; ++i) dm[i] = 1.2 + 0.01 * static_cast<double>(i % 19);
        for (std::size_t i = 0; i < A.size(); ++i) {
            A[i] = 0.05 * static_cast<double>(static_cast<int>((i * 11) % 23) - 11);
        }
        keisan::DiagonalView<const double> Dmv(dm);
        keisan::MatrixView<const double> Av(A.data(), m, m);
        keisan::MatrixView<double> Cv(C.data(), m, m);
        const double sbytes = static_cast<double>(2 * m * m + m) * sizeof(double);
        const int sreps = quick ? 300 : 120;

        keisan::diagonal_left_scale(Dmv, Av, keisan::noalias(Cv));
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < m; ++j) Cref[i * m + j] = dm[i] * A[i * m + j];
        }
        check_or_fail(max_abs_diff(C, Cref) < 1e-12, "DiagonalView left_scale vs scalar");
        const Timing t_dl = time_kernel([&] {
            A[0] = (A[0] > 2.0) ? 0.1 : (A[0] + 1e-4);
            keisan::diagonal_left_scale(Dmv, Av, keisan::noalias(Cv));
            escape_memory(C.data());
        }, sreps, trials);
        print_metric("views::DiagonalView left_scale (D*A)", sbytes / (t_dl.min_ms * 1e6), "GB/s", t_dl);

        keisan::diagonal_right_scale(Av, Dmv, keisan::noalias(Cv));
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < m; ++j) Cref[i * m + j] = A[i * m + j] * dm[j];
        }
        check_or_fail(max_abs_diff(C, Cref) < 1e-12, "DiagonalView right_scale vs scalar");
        const Timing t_dr = time_kernel([&] {
            A[0] = (A[0] > 2.0) ? 0.1 : (A[0] + 1e-4);
            keisan::diagonal_right_scale(Av, Dmv, keisan::noalias(Cv));
            escape_memory(C.data());
        }, sreps, trials);
        print_metric("views::DiagonalView right_scale (A*D)", sbytes / (t_dr.min_ms * 1e6), "GB/s", t_dr);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const Eigen::VectorXd> edm_v(dm.data(), static_cast<Eigen::Index>(m));
        Eigen::Map<const RM> eA(A.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m));
        Eigen::Map<RM> eC(Cref.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m));
        const auto eDm = edm_v.asDiagonal();

        const Timing t_edl = time_kernel([&] {
            A[0] = (A[0] > 2.0) ? 0.1 : (A[0] + 1e-4);
            eC.noalias() = eDm * eA;
            escape_memory(Cref.data());
        }, sreps, trials);
        print_metric("Eigen5 DiagonalMatrix * MatrixXd", sbytes / (t_edl.min_ms * 1e6), "GB/s", t_edl);

        const Timing t_edr = time_kernel([&] {
            A[0] = (A[0] > 2.0) ? 0.1 : (A[0] + 1e-4);
            eC.noalias() = eA * eDm;
            escape_memory(Cref.data());
        }, sreps, trials);
        print_metric("Eigen5 MatrixXd * DiagonalMatrix", sbytes / (t_edr.min_ms * 1e6), "GB/s", t_edr);
#endif
    }

    // 4c. TriangularView (Lower): matvec, triangular_solve, triangular_product
    {
        std::vector<double> L(m * m, 0.0), B(m * k), x(m), b(m), y(m, 0.0), sol(m, 0.0), out(m * k, 0.0);
        std::vector<double> ref_v(m, 0.0), ref_m(m * k, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j < i; ++j) {
                L[i * m + j] = 0.005 * static_cast<double>(static_cast<int>((i * 7 + j * 3) % 13) - 6);
            }
            L[i * m + i] = static_cast<double>(m) + 2.0;
            x[i] = 0.1 * static_cast<double>(static_cast<int>((i * 5) % 17) - 8);
            b[i] = 0.2 * static_cast<double>(static_cast<int>((i * 11) % 19) - 9);
        }
        for (std::size_t i = 0; i < B.size(); ++i) {
            B[i] = 0.05 * static_cast<double>(static_cast<int>((i * 9) % 23) - 11);
        }

        keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower> kt(
            keisan::MatrixView<const double>(L.data(), m, m)
        );
        keisan::MatrixView<const double> Bv(B.data(), m, k);
        keisan::MatrixView<double> outv(out.data(), m, k);

        const double mv_flops = static_cast<double>(m * (m + 1));
        const double sv_flops = static_cast<double>(m * m);
        const double mm_flops = static_cast<double>(m * (m + 1) * k);
        const int mv_reps = quick ? 400 : 150;
        const int mm_reps = quick ? 40 : 25;

        keisan::matvec(kt, std::span<const double>(x), std::span<double>(y));
        const auto tst = keisan::triangular_solve(kt, std::span<const double>(b), std::span<double>(sol));
        check_or_fail(tst == keisan::StructuredSolveStatus::ok, "TriangularView solve ok");
        keisan::triangular_product(kt, Bv, outv);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const RM> eL_raw(L.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m));
        const auto eL = eL_raw.triangularView<Eigen::Lower>();
        Eigen::Map<const Eigen::VectorXd> ex(x.data(), static_cast<Eigen::Index>(m));
        Eigen::Map<const Eigen::VectorXd> eb(b.data(), static_cast<Eigen::Index>(m));
        Eigen::Map<const RM> eB(B.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(k));
        Eigen::Map<Eigen::VectorXd> eref_v(ref_v.data(), static_cast<Eigen::Index>(m));
        Eigen::Map<RM> eref_m(ref_m.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(k));

        eref_v.noalias() = eL * ex;
        check_or_fail(max_abs_diff(y, ref_v) < 1e-11, "TriangularView matvec vs Eigen 5.0");
        eref_v = eL.solve(eb);
        check_or_fail(max_abs_diff(sol, ref_v) < 1e-11, "TriangularView solve vs Eigen 5.0");
        eref_m.noalias() = eL * eB;
        check_or_fail(max_abs_diff(out, ref_m) < 1e-11, "TriangularView product vs Eigen 5.0");
#else
        (void)ref_v;
        (void)ref_m;
#endif

        const Timing t_tm = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            keisan::matvec(kt, std::span<const double>(x), std::span<double>(y));
            escape_memory(y.data());
        }, mv_reps, trials);
        print_metric("views::TriangularView(L) matvec", mv_flops / (t_tm.min_ms * 1e6), "GFLOP/s", t_tm);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        const Timing t_etm = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            eref_v.noalias() = eL * ex;
            escape_memory(ref_v.data());
        }, mv_reps, trials);
        print_metric("Eigen5 triangularView(L) * vec", mv_flops / (t_etm.min_ms * 1e6), "GFLOP/s", t_etm);
#endif

        const Timing t_ts = time_kernel([&] {
            b[0] = (b[0] > 2.0) ? 0.2 : (b[0] + 1e-4);
            (void)keisan::triangular_solve(kt, std::span<const double>(b), std::span<double>(sol));
            escape_memory(sol.data());
        }, mv_reps, trials);
        print_metric("views::TriangularView(L) solve", sv_flops / (t_ts.min_ms * 1e6), "GFLOP/s", t_ts);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        const Timing t_ets = time_kernel([&] {
            b[0] = (b[0] > 2.0) ? 0.2 : (b[0] + 1e-4);
            eref_v = eL.solve(eb);
            escape_memory(ref_v.data());
        }, mv_reps, trials);
        print_metric("Eigen5 triangularView(L)::solve", sv_flops / (t_ets.min_ms * 1e6), "GFLOP/s", t_ets);
#endif

        const Timing t_tp = time_kernel([&] {
            B[0] = (B[0] > 2.0) ? 0.05 : (B[0] + 1e-4);
            keisan::triangular_product(kt, Bv, outv);
            escape_memory(out.data());
        }, mm_reps, trials);
        print_metric("views::TriangularView(L) product L*B", mm_flops / (t_tp.min_ms * 1e6), "GFLOP/s", t_tp);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        const Timing t_etp = time_kernel([&] {
            B[0] = (B[0] > 2.0) ? 0.05 : (B[0] + 1e-4);
            eref_m.noalias() = eL * eB;
            escape_memory(ref_m.data());
        }, mm_reps, trials);
        print_metric("Eigen5 triangularView(L) * MatrixXd", mm_flops / (t_etp.min_ms * 1e6), "GFLOP/s", t_etp);
#endif
    }

    // 4d. SelfAdjointView (Lower): matvec, self_adjoint_product
    {
        std::vector<double> S(m * m, 0.0), B(m * k), x(m), y(m, 0.0), out(m * k, 0.0);
        std::vector<double> ref_v(m, 0.0), ref_m(m * k, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                S[i * m + j] = 0.01 * static_cast<double>(static_cast<int>((i * 13 + j * 5) % 19) - 9);
            }
            x[i] = 0.1 * static_cast<double>(static_cast<int>((i * 7) % 13) - 6);
        }
        for (std::size_t i = 0; i < B.size(); ++i) {
            B[i] = 0.05 * static_cast<double>(static_cast<int>((i * 3) % 17) - 8);
        }

        keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> ks(
            keisan::MatrixView<const double>(S.data(), m, m)
        );
        keisan::MatrixView<const double> Bv(B.data(), m, k);
        keisan::MatrixView<double> outv(out.data(), m, k);

        const double mv_flops = 2.0 * static_cast<double>(m * m);
        const double mm_flops = 2.0 * static_cast<double>(m * m * k);
        const int mv_reps = quick ? 300 : 120;
        const int mm_reps = quick ? 30 : 20;

        keisan::matvec(ks, std::span<const double>(x), std::span<double>(y));
        keisan::self_adjoint_product(ks, Bv, outv);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        Eigen::Map<const RM> eS_raw(S.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(m));
        const auto eS = eS_raw.selfadjointView<Eigen::Lower>();
        Eigen::Map<const Eigen::VectorXd> ex(x.data(), static_cast<Eigen::Index>(m));
        Eigen::Map<const RM> eB(B.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(k));
        Eigen::Map<Eigen::VectorXd> eref_v(ref_v.data(), static_cast<Eigen::Index>(m));
        Eigen::Map<RM> eref_m(ref_m.data(), static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(k));

        eref_v.noalias() = eS * ex;
        check_or_fail(max_abs_diff(y, ref_v) < 1e-11, "SelfAdjointView matvec vs Eigen 5.0");
        eref_m.noalias() = eS * eB;
        check_or_fail(max_abs_diff(out, ref_m) < 1e-11, "SelfAdjointView product vs Eigen 5.0");
#else
        (void)ref_v;
        (void)ref_m;
#endif

        const Timing t_sm = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            keisan::matvec(ks, std::span<const double>(x), std::span<double>(y));
            escape_memory(y.data());
        }, mv_reps, trials);
        print_metric("views::SelfAdjointView(L) matvec", mv_flops / (t_sm.min_ms * 1e6), "GFLOP/s", t_sm);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        const Timing t_esm = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 0.1 : (x[0] + 1e-4);
            eref_v.noalias() = eS * ex;
            escape_memory(ref_v.data());
        }, mv_reps, trials);
        print_metric("Eigen5 selfadjointView(L) * vec", mv_flops / (t_esm.min_ms * 1e6), "GFLOP/s", t_esm);
#endif

        const Timing t_sp = time_kernel([&] {
            B[0] = (B[0] > 2.0) ? 0.05 : (B[0] + 1e-4);
            keisan::self_adjoint_product(ks, Bv, outv);
            escape_memory(out.data());
        }, mm_reps, trials);
        print_metric("views::SelfAdjointView(L) product S*B", mm_flops / (t_sp.min_ms * 1e6), "GFLOP/s", t_sp);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        const Timing t_esp = time_kernel([&] {
            B[0] = (B[0] > 2.0) ? 0.05 : (B[0] + 1e-4);
            eref_m.noalias() = eS * eB;
            escape_memory(ref_m.data());
        }, mm_reps, trials);
        print_metric("Eigen5 selfadjointView(L) * MatrixXd", mm_flops / (t_esp.min_ms * 1e6), "GFLOP/s", t_esp);
#endif
    }
}

} // namespace

int main(int argc, char** argv) {
    bool quick = false;
    std::size_t threads = 1;
#if defined(_OPENMP)
    threads = static_cast<std::size_t>(std::max(1, omp_get_max_threads()));
#endif
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--quick") {
            quick = true;
        } else if (arg == "--threads" && i + 1 < argc) {
            const long v = std::strtol(argv[++i], nullptr, 10);
            if (v > 0) threads = static_cast<std::size_t>(v);
        }
    }
#if defined(_OPENMP)
    omp_set_dynamic(0);
    omp_set_num_threads(static_cast<int>(threads));
    const int openmp_enabled = 1;
#else
    threads = 1;
    const int openmp_enabled = 0;
#endif
#if defined(KEISAN_HAS_EIGEN_BENCH)
    const int eigen_enabled = 1;
#else
    const int eigen_enabled = 0;
#endif
    std::printf("keisan++ bench_peer_eigen (%s) OPENMP=%d THREADS=%zu EIGEN_BENCH=%d\n",
                quick ? "quick" : "full", openmp_enabled, threads, eigen_enabled);

    bench_kcore(quick);
    bench_kreduce(quick);
    bench_sparse(quick);
    bench_views(quick);
    std::printf("STATUS=OK\n");
    return 0;
}
