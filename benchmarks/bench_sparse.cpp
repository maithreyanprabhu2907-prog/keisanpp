// benchmarks/bench_sparse.cpp — Sparse CSR SpMV, preconditioner, and Krylov solver benchmarks

#include <keisan/keisan.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

using namespace keisan;

namespace {

inline void escape_memory(void* p) {
    __asm__ __volatile__("" : : "r"(p) : "memory");
}

template<typename T>
inline void do_not_optimize(T& value) {
    escape_memory(&value);
}

struct Timing {
    double min_ms;
    double max_ms;
};

template<typename F>
Timing time_kernel(F&& f, int reps, int trials = 3) {
    f();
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

template<typename T, typename IndexT>
CsrMatrix<T, IndexT> build_laplacian_2d(std::size_t nx, std::size_t ny, T diag_shift = T{0.05}) {
    const std::size_t n = nx * ny;
    aligned_vector<IndexT> row_ptr(n + 1, IndexT{0});
    aligned_vector<IndexT> col_idx;
    aligned_vector<T> values;
    col_idx.reserve(5 * n);
    values.reserve(5 * n);

    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t r = y * nx + x;
            row_ptr[r] = static_cast<IndexT>(col_idx.size());
            if (y > 0) {
                col_idx.push_back(static_cast<IndexT>(r - nx));
                values.push_back(T{-1});
            }
            if (x > 0) {
                col_idx.push_back(static_cast<IndexT>(r - 1));
                values.push_back(T{-1});
            }
            col_idx.push_back(static_cast<IndexT>(r));
            values.push_back(T{4} + diag_shift);
            if (x + 1 < nx) {
                col_idx.push_back(static_cast<IndexT>(r + 1));
                values.push_back(T{-1});
            }
            if (y + 1 < ny) {
                col_idx.push_back(static_cast<IndexT>(r + nx));
                values.push_back(T{-1});
            }
        }
    }
    row_ptr[n] = static_cast<IndexT>(col_idx.size());
    return CsrMatrix<T, IndexT>(n, n, std::move(row_ptr), std::move(col_idx), std::move(values));
}

template<typename T, typename IndexT>
CsrMatrix<T, IndexT> build_laplacian_3d(std::size_t nx, std::size_t ny, std::size_t nz, T diag_shift = T{0.05}) {
    const std::size_t n = nx * ny * nz;
    const std::size_t stride_z = nx * ny;
    aligned_vector<IndexT> row_ptr(n + 1, IndexT{0});
    aligned_vector<IndexT> col_idx;
    aligned_vector<T> values;
    col_idx.reserve(7 * n);
    values.reserve(7 * n);

    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t x = 0; x < nx; ++x) {
                const std::size_t r = z * stride_z + y * nx + x;
                row_ptr[r] = static_cast<IndexT>(col_idx.size());
                if (z > 0) {
                    col_idx.push_back(static_cast<IndexT>(r - stride_z));
                    values.push_back(T{-1});
                }
                if (y > 0) {
                    col_idx.push_back(static_cast<IndexT>(r - nx));
                    values.push_back(T{-1});
                }
                if (x > 0) {
                    col_idx.push_back(static_cast<IndexT>(r - 1));
                    values.push_back(T{-1});
                }
                col_idx.push_back(static_cast<IndexT>(r));
                values.push_back(T{6} + diag_shift);
                if (x + 1 < nx) {
                    col_idx.push_back(static_cast<IndexT>(r + 1));
                    values.push_back(T{-1});
                }
                if (y + 1 < ny) {
                    col_idx.push_back(static_cast<IndexT>(r + nx));
                    values.push_back(T{-1});
                }
                if (z + 1 < nz) {
                    col_idx.push_back(static_cast<IndexT>(r + stride_z));
                    values.push_back(T{-1});
                }
            }
        }
    }
    row_ptr[n] = static_cast<IndexT>(col_idx.size());
    return CsrMatrix<T, IndexT>(n, n, std::move(row_ptr), std::move(col_idx), std::move(values));
}

template<typename T, typename IndexT>
CsrMatrix<T, IndexT> build_convdiff_2d(std::size_t nx, std::size_t ny, T adv = T{0.25}, T diag_shift = T{0.4}) {
    const std::size_t n = nx * ny;
    aligned_vector<IndexT> row_ptr(n + 1, IndexT{0});
    aligned_vector<IndexT> col_idx;
    aligned_vector<T> values;
    col_idx.reserve(5 * n);
    values.reserve(5 * n);

    for (std::size_t y = 0; y < ny; ++y) {
        for (std::size_t x = 0; x < nx; ++x) {
            const std::size_t r = y * nx + x;
            row_ptr[r] = static_cast<IndexT>(col_idx.size());
            if (y > 0) {
                col_idx.push_back(static_cast<IndexT>(r - nx));
                values.push_back(T{-1} - adv * T{0.5});
            }
            if (x > 0) {
                col_idx.push_back(static_cast<IndexT>(r - 1));
                values.push_back(T{-1} - adv);
            }
            col_idx.push_back(static_cast<IndexT>(r));
            values.push_back(T{4} + diag_shift);
            if (x + 1 < nx) {
                col_idx.push_back(static_cast<IndexT>(r + 1));
                values.push_back(T{-1} + adv * T{0.25});
            }
            if (y + 1 < ny) {
                col_idx.push_back(static_cast<IndexT>(r + nx));
                values.push_back(T{-1} + adv * T{0.15});
            }
        }
    }
    row_ptr[n] = static_cast<IndexT>(col_idx.size());
    return CsrMatrix<T, IndexT>(n, n, std::move(row_ptr), std::move(col_idx), std::move(values));
}

template<typename T>
aligned_vector<T> make_rhs(std::size_t n) {
    aligned_vector<T> b(n);
    for (std::size_t i = 0; i < n; ++i) {
        b[i] = static_cast<T>(std::sin(0.013 * static_cast<double>(i + 1)));
    }
    return b;
}

template<typename T, typename IndexT>
void bench_spmv_case(const char* name, const CsrMatrix<T, IndexT>& A, int reps) {
    const std::size_t n = A.rows();
    const std::size_t nnz = A.nnz();
    aligned_vector<T> x = make_rhs<T>(n);
    aligned_vector<T> y(n, T{0});

    const Timing t = time_kernel([&]() {
        spmv(A.const_view(), std::span<const T>(x), std::span<T>(y));
        do_not_optimize(y[0]);
        x[0] += T{1e-12};
        escape_memory(x.data());
    }, reps);

    const double sec = t.min_ms * 1e-3;
    const double bytes = static_cast<double>(nnz) * (sizeof(T) + sizeof(IndexT))
                       + static_cast<double>(n) * (sizeof(IndexT) + 2.0 * sizeof(T));
    const double gbps = (bytes / sec) * 1e-9;
    const double gflops = (2.0 * static_cast<double>(nnz) / sec) * 1e-9;
    std::printf("  %-34s n=%-7zu nnz=%-8zu  min=%.4f ms  %6.2f GB/s  %5.2f GFLOP/s\n",
                name, n, nnz, t.min_ms, gbps, gflops);
}

template<typename T, typename IndexT>
void bench_preconditioners_case(const char* tag, std::size_t nx, std::size_t ny) {
    const auto A = build_laplacian_2d<T, IndexT>(nx, ny);
    const std::size_t n = A.rows();
    aligned_vector<T> x = make_rhs<T>(n);
    aligned_vector<T> y(n, T{0});

    JacobiPreconditioner<T, IndexT> jac;
    const Timing t_jac_setup = time_kernel([&]() {
        jac.setup(A.const_view());
        escape_memory(const_cast<T*>(jac.inv_diagonal().data()));
    }, 20);
    const Timing t_jac_apply = time_kernel([&]() {
        jac.apply(std::span<const T>(x), std::span<T>(y));
        do_not_optimize(y[0]);
        x[0] += T{1e-12};
    }, 100);

    BlockJacobiPreconditioner<T, IndexT> bj;
    const Timing t_bj_setup = time_kernel([&]() {
        bj.setup(A.const_view(), 4);
        escape_memory(const_cast<T*>(bj.inv_blocks().data()));
    }, 5);
    const Timing t_bj_apply = time_kernel([&]() {
        bj.apply(std::span<const T>(x), std::span<T>(y));
        do_not_optimize(y[0]);
        x[0] += T{1e-12};
    }, 50);

    Ilu0Preconditioner<T, IndexT> ilu;
    ilu.analyze(A.const_view());
    const Timing t_ilu_setup = time_kernel([&]() {
        ilu.setup(A.const_view());
        escape_memory(const_cast<T*>(ilu.lu_values().data()));
    }, 3);
    const Timing t_ilu_factor = time_kernel([&]() {
        ilu.factorize(A.const_view());
        escape_memory(const_cast<T*>(ilu.lu_values().data()));
    }, 10);
    const Timing t_ilu_apply = time_kernel([&]() {
        ilu.apply(std::span<const T>(x), std::span<T>(y));
        do_not_optimize(y[0]);
        x[0] += T{1e-12};
    }, 20);

    std::printf("  [%s, n=%zu] Jacobi:      setup=%.4f ms  apply=%.4f ms\n", tag, n, t_jac_setup.min_ms, t_jac_apply.min_ms);
    std::printf("  [%s, n=%zu] BlockJacobi: setup=%.4f ms  apply=%.4f ms\n", tag, n, t_bj_setup.min_ms, t_bj_apply.min_ms);
    std::printf("  [%s, n=%zu] ILU(0):      setup=%.4f ms  factor=%.4f ms  apply=%.4f ms\n",
                tag, n, t_ilu_setup.min_ms, t_ilu_factor.min_ms, t_ilu_apply.min_ms);
}

template<typename Fn>
void report_solver(const char* name, Fn&& solve_fn, int reps = 1) {
    KrylovResult<double> last_res{};
    const Timing t = time_kernel([&]() {
        last_res = solve_fn();
        do_not_optimize(last_res.residual_norm);
    }, reps, 2);
    std::printf("  %-34s min=%.3f ms  iters=%4zu  conv=%d  res=%.2e\n",
                name, t.min_ms, last_res.iterations, last_res.converged ? 1 : 0, last_res.residual_norm);
}

void bench_solvers() {
    constexpr std::size_t nx = 32;
    constexpr std::size_t ny = 32;
    constexpr std::size_t n = nx * ny;
    constexpr double rtol = 1e-8;
    constexpr std::size_t max_iters = 1000;

    const auto A_spd = build_laplacian_2d<double, std::uint32_t>(nx, ny, 0.05);
    const auto A_ns = build_convdiff_2d<double, std::uint32_t>(nx, ny, 0.25, 0.4);
    const auto b = make_rhs<double>(n);
    aligned_vector<double> x(n, 0.0);
    WorkspaceArena arena(4 * 1024 * 1024);

    JacobiPreconditioner<double, std::uint32_t> jac_spd(A_spd);
    BlockJacobiPreconditioner<double, std::uint32_t> bj_spd(A_spd, 4);

    std::printf("\n[Krylov CG — SPD 2D Laplacian %zux%zu (n=%zu)]\n", nx, ny, n);
    report_solver("CG (unpreconditioned)", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return cg_solve(A_spd.const_view(), std::span<const double>(b), std::span<double>(x), arena, rtol, max_iters);
    });
    report_solver("CG + Jacobi", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return cg_solve(A_spd.const_view(), std::span<const double>(b), std::span<double>(x), arena, jac_spd, rtol, max_iters);
    });
    report_solver("CG + BlockJacobi(bs=4)", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return cg_solve(A_spd.const_view(), std::span<const double>(b), std::span<double>(x), arena, bj_spd, rtol, max_iters);
    });

    JacobiPreconditioner<double, std::uint32_t> jac_ns(A_ns);
    BlockJacobiPreconditioner<double, std::uint32_t> bj_ns(A_ns, 4);
    Ilu0Preconditioner<double, std::uint32_t> ilu_ns(A_ns);

    std::printf("\n[Krylov GMRES(30) — Nonsymmetric 2D ConvDiff %zux%zu (n=%zu)]\n", nx, ny, n);
    report_solver("GMRES(30) (unpreconditioned)", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return gmres_solve(A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, 30, rtol, max_iters);
    });
    report_solver("GMRES(30) + Jacobi", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return gmres_solve(A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, jac_ns, 30, rtol, max_iters);
    });
    report_solver("GMRES(30) + BlockJacobi(bs=4)", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return gmres_solve(A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, bj_ns, 30, rtol, max_iters);
    });
    report_solver("GMRES(30) + ILU(0)", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return gmres_solve(A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, ilu_ns, 30, rtol, max_iters);
    });

    std::printf("\n[Krylov BiCGSTAB — Nonsymmetric 2D ConvDiff %zux%zu (n=%zu)]\n", nx, ny, n);
    report_solver("BiCGSTAB (unpreconditioned)", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return bicgstab_solve(A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, rtol, max_iters);
    });
    report_solver("BiCGSTAB + Jacobi", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return bicgstab_solve(A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, jac_ns, rtol, max_iters);
    });
    report_solver("BiCGSTAB + BlockJacobi(bs=4)", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return bicgstab_solve(A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, bj_ns, rtol, max_iters);
    });
    report_solver("BiCGSTAB + ILU(0)", [&]() {
        std::fill(x.begin(), x.end(), 0.0);
        return bicgstab_solve(A_ns.const_view(), std::span<const double>(b), std::span<double>(x), arena, ilu_ns, rtol, max_iters);
    });
}

} // namespace

int main() {
    std::printf("=== keisanpp Sparse Benchmark Suite ===\n");
#if defined(_OPENMP)
    std::printf("OpenMP max threads: %d\n", omp_get_max_threads());
#else
    std::printf("OpenMP: disabled\n");
#endif

    std::printf("\n[CSR SpMV — 2D & 3D Laplacians]\n");
    bench_spmv_case("2D 128x128 double / uint32", build_laplacian_2d<double, std::uint32_t>(128, 128), 10);
    bench_spmv_case("2D 128x128 double / size_t", build_laplacian_2d<double, std::size_t>(128, 128), 10);
    bench_spmv_case("2D 128x128 float  / uint32", build_laplacian_2d<float, std::uint32_t>(128, 128), 10);
    bench_spmv_case("2D 256x256 double / uint32", build_laplacian_2d<double, std::uint32_t>(256, 256), 5);
    bench_spmv_case("2D 256x256 float  / uint32", build_laplacian_2d<float, std::uint32_t>(256, 256), 5);
    bench_spmv_case("3D 32x32x32 double / uint32", build_laplacian_3d<double, std::uint32_t>(32, 32, 32), 5);
    bench_spmv_case("3D 32x32x32 float  / uint32", build_laplacian_3d<float, std::uint32_t>(32, 32, 32), 5);

    std::printf("\n[Preconditioner Setup & Apply — 2D 128x128]\n");
    bench_preconditioners_case<double, std::uint32_t>("double", 128, 128);
    bench_preconditioners_case<float, std::uint32_t>("float", 128, 128);

    bench_solvers();
    return 0;
}
