// benchmarks/bench_roadmap_33.cpp — §3.3 roadmap benchmarks & optional Eigen 5.0 comparisons
// Usage: bench_roadmap_33 [--quick] [--threads N]

#include <keisan/keisan.hpp>

#if defined(KEISAN_HAS_EIGEN_BENCH)
#include <Eigen/Dense>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string_view>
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
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
        t.min_ms = std::min(t.min_ms, ms);
        t.max_ms = std::max(t.max_ms, ms);
    }
    return t;
}

void print_metric(const char* name, double value, const char* unit, const Timing& t) {
    const double spread = (t.min_ms > 0.0) ? (t.max_ms / t.min_ms) : 0.0;
    std::printf("%-52s %10.3f %-10s (min=%.4f ms, spread=%.2fx)\n",
                name, value, unit, t.min_ms, spread);
}

void check_or_fail(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "SANITY CHECK FAILED: %s\n", msg);
        std::exit(1);
    }
}

void ref_gemm_real(
    std::size_t m, std::size_t n, std::size_t k,
    double alpha, const double* A, std::size_t lda,
    const double* B, std::size_t ldb,
    double beta, double* C, std::size_t ldc
) {
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double acc = 0.0;
            for (std::size_t p = 0; p < k; ++p) {
                acc += A[i * lda + p] * B[p * ldb + j];
            }
            C[i * ldc + j] = alpha * acc + beta * C[i * ldc + j];
        }
    }
}

// -----------------------------------------------------------------------------
// 1. Real, Complex (ConjTrans/planar), and OpenMP Parallel GEMM
// -----------------------------------------------------------------------------

BENCH_NOINLINE void run_gemm_real_serial(
    std::size_t m, std::size_t n, std::size_t k,
    const double* A, const double* B, double* C, std::span<double> scratch
) {
    keisan::gemm(
        keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
        m, n, k, 1.0, A, k, B, n, 0.0, C, n, scratch
    );
    escape_memory(C);
}

BENCH_NOINLINE void run_gemm_real_parallel(
    std::size_t m, std::size_t n, std::size_t k,
    const double* A, const double* B, double* C,
    std::span<double> scratch, std::size_t max_threads
) {
    const auto params = keisan::default_gemm_block_params<double>();
    keisan::gemm(
        keisan::Transpose::NoTrans, keisan::Transpose::NoTrans,
        m, n, k, 1.0, A, k, B, n, 0.0, C, n, scratch, params, max_threads
    );
    escape_memory(C);
}

BENCH_NOINLINE void run_gemm_complex_conj(
    std::size_t m, std::size_t n, std::size_t k,
    const std::complex<double>* A, const std::complex<double>* B,
    std::complex<double>* C, std::span<std::complex<double>> scratch
) {
    keisan::gemm(
        keisan::Transpose::ConjTrans, keisan::Transpose::NoTrans,
        m, n, k, std::complex<double>{1.0, 0.0}, A, m, B, n,
        std::complex<double>{0.0, 0.0}, C, n, scratch
    );
    escape_memory(C);
}

void bench_gemm_suite(bool quick, std::size_t threads) {
    std::printf("\n[1] GEMM: real / complex ConjTrans / parallel (threads=%zu)\n", threads);
    const int trials = quick ? 3 : 5;

    // Small fast-path 16x16x16
    {
        constexpr std::size_t M = 16, N = 16, K = 16;
        std::vector<double> A(M * K), B(K * N), C(M * N, 0.0), C_ref(M * N, 0.0);
        for (std::size_t i = 0; i < A.size(); ++i) A[i] = 0.01 * static_cast<double>(static_cast<int>((i * 7) % 19) - 9);
        for (std::size_t i = 0; i < B.size(); ++i) B[i] = 0.01 * static_cast<double>(static_cast<int>((i * 5) % 17) - 8);
        const std::size_t need = keisan::gemm_scratch_size<double>(M, N, K);
        std::vector<double> scratch(need, 0.0);

        run_gemm_real_serial(M, N, K, A.data(), B.data(), C.data(), scratch);
        ref_gemm_real(M, N, K, 1.0, A.data(), K, B.data(), N, 0.0, C_ref.data(), N);
        double max_err = 0.0;
        for (std::size_t i = 0; i < C.size(); ++i) max_err = std::max(max_err, std::abs(C[i] - C_ref[i]));
        check_or_fail(max_err < 1e-12, "gemm 16x16 real");

        const int reps = quick ? 2000 : 8000;
        const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        auto t = time_kernel([&] {
            A[0] = (A[0] > 1.0) ? 0.1 : (A[0] + 1e-4);
            run_gemm_real_serial(M, N, K, A.data(), B.data(), C.data(), scratch);
        }, reps, trials);
        print_metric("gemm<double> 16x16x16 (serial)", flops / (t.min_ms * 1e6), "GFLOP/s", t);
    }

    // Blocked real 256x256x256 & 512x512x512
    const std::array<std::size_t, 2> real_sizes = quick ? std::array<std::size_t, 2>{128, 256}
                                                        : std::array<std::size_t, 2>{256, 512};
    for (std::size_t sz : real_sizes) {
        const std::size_t M = sz, N = sz, K = sz;
        std::vector<double> A(M * K), B(K * N), C(M * N, 0.0), C_ref(M * N, 0.0);
        for (std::size_t i = 0; i < A.size(); ++i) A[i] = 0.005 * static_cast<double>(static_cast<int>((i * 11) % 23) - 11);
        for (std::size_t i = 0; i < B.size(); ++i) B[i] = 0.005 * static_cast<double>(static_cast<int>((i * 13) % 29) - 14);
        const auto params = keisan::default_gemm_block_params<double>();
        const std::size_t ser_need = keisan::gemm_scratch_size<double>(M, N, K, params);
        const std::size_t par_need = keisan::gemm_scratch_size<double>(M, N, K, params, threads);
        std::vector<double> ser_scratch(ser_need, 0.0);
        std::vector<double> par_scratch(par_need, 0.0);

        run_gemm_real_serial(M, N, K, A.data(), B.data(), C.data(), ser_scratch);
        run_gemm_real_parallel(M, N, K, A.data(), B.data(), C_ref.data(), par_scratch, threads);
        double max_err = 0.0;
        for (std::size_t i = 0; i < C.size(); ++i) max_err = std::max(max_err, std::abs(C[i] - C_ref[i]));
        check_or_fail(max_err < 1e-11, "gemm real serial vs parallel");

        const int reps = (sz <= 256) ? (quick ? 8 : 20) : 5;
        const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        char lbl[80];

        auto t_ser = time_kernel([&] {
            A[0] = (A[0] > 1.0) ? 0.1 : (A[0] + 1e-4);
            run_gemm_real_serial(M, N, K, A.data(), B.data(), C.data(), ser_scratch);
        }, reps, trials);
        std::snprintf(lbl, sizeof(lbl), "gemm<double> %zux%zux%zu (serial)", M, N, K);
        print_metric(lbl, flops / (t_ser.min_ms * 1e6), "GFLOP/s", t_ser);

        auto t_par = time_kernel([&] {
            A[0] = (A[0] > 1.0) ? 0.1 : (A[0] + 1e-4);
            run_gemm_real_parallel(M, N, K, A.data(), B.data(), C.data(), par_scratch, threads);
        }, reps, trials);
        std::snprintf(lbl, sizeof(lbl), "gemm<double> %zux%zux%zu (par %zut)", M, N, K, threads);
        print_metric(lbl, flops / (t_par.min_ms * 1e6), "GFLOP/s", t_par);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        using RM = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<const RM> eA(A.data(), static_cast<Eigen::Index>(M), static_cast<Eigen::Index>(K));
        Eigen::Map<const RM> eB(B.data(), static_cast<Eigen::Index>(K), static_cast<Eigen::Index>(N));
        Eigen::Map<RM> eC(C_ref.data(), static_cast<Eigen::Index>(M), static_cast<Eigen::Index>(N));
        eC.noalias() = eA * eB;
        double e_err = 0.0;
        for (std::size_t i = 0; i < C.size(); ++i) e_err = std::max(e_err, std::abs(C[i] - C_ref[i]));
        check_or_fail(e_err < 1e-10, "gemm real vs Eigen 5.0");

        auto t_eig = time_kernel([&] {
            A[0] = (A[0] > 1.0) ? 0.1 : (A[0] + 1e-4);
            eC.noalias() = eA * eB;
            escape_memory(C_ref.data());
        }, reps, trials);
        std::snprintf(lbl, sizeof(lbl), "Eigen5<double> %zux%zux%zu (matmul)", M, N, K);
        print_metric(lbl, flops / (t_eig.min_ms * 1e6), "GFLOP/s", t_eig);
#endif
    }

    // Complex ConjTrans planar GEMM
    {
        const std::size_t sz = quick ? 128 : 256;
        const std::size_t M = sz, N = sz, K = sz;
        std::vector<std::complex<double>> A(K * M), B(K * N), C(M * N, {0.0, 0.0}), C_ref(M * N, {0.0, 0.0});
        for (std::size_t i = 0; i < A.size(); ++i) {
            A[i] = {0.01 * static_cast<double>(static_cast<int>((i * 7) % 13) - 6), 0.01 * static_cast<double>(static_cast<int>((i * 3) % 11) - 5)};
            B[i] = {0.01 * static_cast<double>(static_cast<int>((i * 5) % 17) - 8), -0.01 * static_cast<double>(static_cast<int>((i * 9) % 13) - 6)};
        }
        const std::size_t need = keisan::gemm_scratch_size<std::complex<double>>(M, N, K);
        std::vector<std::complex<double>> scratch(need);

        run_gemm_complex_conj(M, N, K, A.data(), B.data(), C.data(), scratch);
        const int reps = quick ? 8 : 15;
        const double flops = 8.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
        char lbl[80];

        auto t_kc = time_kernel([&] {
            A[0] += std::complex<double>{1e-4, 0.0};
            if (A[0].real() > 1.0) A[0] = {0.1, 0.05};
            run_gemm_complex_conj(M, N, K, A.data(), B.data(), C.data(), scratch);
        }, reps, trials);
        std::snprintf(lbl, sizeof(lbl), "gemm<complex<double>> ConjTrans %zu", sz);
        print_metric(lbl, flops / (t_kc.min_ms * 1e6), "GFLOP/s", t_kc);

#if defined(KEISAN_HAS_EIGEN_BENCH)
        using CRM = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
        Eigen::Map<const CRM> eA(A.data(), static_cast<Eigen::Index>(K), static_cast<Eigen::Index>(M));
        Eigen::Map<const CRM> eB(B.data(), static_cast<Eigen::Index>(K), static_cast<Eigen::Index>(N));
        Eigen::Map<CRM> eC(C_ref.data(), static_cast<Eigen::Index>(M), static_cast<Eigen::Index>(N));
        run_gemm_complex_conj(M, N, K, A.data(), B.data(), C.data(), scratch);
        eC.noalias() = eA.adjoint() * eB;
        double e_err = 0.0;
        for (std::size_t i = 0; i < C.size(); ++i) e_err = std::max(e_err, std::abs(C[i] - C_ref[i]));
        check_or_fail(e_err < 1e-10, "gemm complex ConjTrans vs Eigen 5.0");

        auto t_eig = time_kernel([&] {
            A[0] += std::complex<double>{1e-4, 0.0};
            if (A[0].real() > 1.0) A[0] = {0.1, 0.05};
            eC.noalias() = eA.adjoint() * eB;
            escape_memory(C_ref.data());
        }, reps, trials);
        std::snprintf(lbl, sizeof(lbl), "Eigen5<complex<double>> adjoint %zu", sz);
        print_metric(lbl, flops / (t_eig.min_ms * 1e6), "GFLOP/s", t_eig);
#else
        (void)C_ref;
#endif
    }
}

// -----------------------------------------------------------------------------
// 2. contract_nd: matricizable zero-copy vs general permuted packing
// -----------------------------------------------------------------------------

void bench_contract_nd(bool quick, std::size_t threads) {
    std::printf("\n[2] contract_nd: matricizable (zero-copy) & general (packed)\n");
    const int trials = quick ? 3 : 5;
    const int reps = quick ? 10 : 25;

    // Matricizable: A(8,8,32) x B(32,8,8) contracting axis 2 with axis 0 -> C(8,8,8,8)
    // m = 64, k = 32, n = 64
    {
        std::vector<double> a_buf(8 * 8 * 32), b_buf(32 * 8 * 8), c_buf(8 * 8 * 8 * 8, 0.0);
        for (std::size_t i = 0; i < a_buf.size(); ++i) a_buf[i] = 0.02 * static_cast<double>(static_cast<int>((i * 5) % 13) - 6);
        for (std::size_t i = 0; i < b_buf.size(); ++i) b_buf[i] = 0.02 * static_cast<double>(static_cast<int>((i * 7) % 11) - 5);
        const std::array<std::size_t, 3> sa{8, 8, 32}, sb{32, 8, 8};
        const std::array<std::size_t, 4> sc{8, 8, 8, 8};
        const std::array<std::size_t, 1> aa{2}, ab{0};
        const std::size_t need = keisan::contract_nd_scratch_size<double>(sa, sb, aa, ab, threads);
        std::vector<double> scratch(need, 0.0);

        keisan::TensorViewND<const double, 3> A(a_buf.data(), sa);
        keisan::TensorViewND<const double, 3> B(b_buf.data(), sb);
        keisan::TensorViewND<double, 4> C(c_buf.data(), sc);
        const keisan::ContractNdOptions opts{threads, false, false};

        keisan::contract_nd(A, B, keisan::noalias(C), aa, ab, 1.0, 0.0, std::span<double>(scratch), opts);
        double chk = 0.0;
        for (double v : c_buf) chk += std::abs(v);
        check_or_fail(chk > 0.0 && std::isfinite(chk), "contract_nd matricizable non-zero finite");

        const double flops = 2.0 * 64.0 * 64.0 * 32.0;
        auto t = time_kernel([&] {
            a_buf[0] = (a_buf[0] > 1.0) ? 0.1 : (a_buf[0] + 1e-4);
            keisan::contract_nd(A, B, keisan::noalias(C), aa, ab, 1.0, 0.0, std::span<double>(scratch), opts);
            escape_memory(c_buf.data());
        }, reps * 4, trials);
        print_metric("contract_nd matricizable (8,8,32)x(32,8,8)", flops / (t.min_ms * 1e6), "GFLOP/s", t);
    }

    // General (forces packing): A(8,32,8) x B(8,32,8) contracting axis 1 with axis 1 -> C(8,8,8,8)
    {
        std::vector<double> a_buf(8 * 32 * 8), b_buf(8 * 32 * 8), c_buf(8 * 8 * 8 * 8, 0.0);
        for (std::size_t i = 0; i < a_buf.size(); ++i) a_buf[i] = 0.02 * static_cast<double>(static_cast<int>((i * 5) % 13) - 6);
        for (std::size_t i = 0; i < b_buf.size(); ++i) b_buf[i] = 0.02 * static_cast<double>(static_cast<int>((i * 7) % 11) - 5);
        const std::array<std::size_t, 3> sa{8, 32, 8}, sb{8, 32, 8};
        const std::array<std::size_t, 4> sc{8, 8, 8, 8};
        const std::array<std::size_t, 1> aa{1}, ab{1};
        const std::size_t need = keisan::contract_nd_scratch_size<double>(sa, sb, aa, ab, threads);
        std::vector<double> scratch(need, 0.0);

        keisan::TensorViewND<const double, 3> A(a_buf.data(), sa);
        keisan::TensorViewND<const double, 3> B(b_buf.data(), sb);
        keisan::TensorViewND<double, 4> C(c_buf.data(), sc);
        const keisan::ContractNdOptions opts{threads, false, false};

        keisan::contract_nd(A, B, keisan::noalias(C), aa, ab, 1.0, 0.0, std::span<double>(scratch), opts);
        double chk = 0.0;
        for (double v : c_buf) chk += std::abs(v);
        check_or_fail(chk > 0.0 && std::isfinite(chk), "contract_nd general non-zero finite");

        const double flops = 2.0 * 64.0 * 64.0 * 32.0;
        auto t = time_kernel([&] {
            a_buf[0] = (a_buf[0] > 1.0) ? 0.1 : (a_buf[0] + 1e-4);
            keisan::contract_nd(A, B, keisan::noalias(C), aa, ab, 1.0, 0.0, std::span<double>(scratch), opts);
            escape_memory(c_buf.data());
        }, reps * 4, trials);
        print_metric("contract_nd general packed (8,32,8)x(8,32,8)", flops / (t.min_ms * 1e6), "GFLOP/s", t);
    }
}

// -----------------------------------------------------------------------------
// 3. matrix_free cell_loop, even_odd_contract_axis, colored scatter_add, workstream_loop
// -----------------------------------------------------------------------------

std::vector<double> make_sym_op(std::size_t n) {
    std::vector<double> op(n * n, 0.0);
    for (std::size_t i = 0; i < (n + 1) / 2; ++i) {
        const std::size_t ri = (n - 1) - i;
        for (std::size_t j = 0; j < n; ++j) {
            const std::size_t rj = (n - 1) - j;
            const double v = 0.1 * static_cast<double>(static_cast<int>((i * 7 + j * 3) % 11) - 5);
            op[i * n + j] = v;
            op[ri * n + rj] = v;
        }
    }
    return op;
}

void bench_matrix_free_suite(bool quick, std::size_t threads) {
    std::printf("\n[3] matrix_free: cell_loop / even_odd / colored scatter_add / workstream_loop\n");
    const int trials = quick ? 3 : 5;

    // 3D structured cell mesh with shared vertex/DoF coloring
    const std::size_t nx = quick ? 8 : 12;
    const std::size_t num_cells = nx * nx * nx;
    constexpr std::size_t dofs_per_cell = 64; // 4x4x4
    const std::size_t num_dofs = num_cells * 16 + dofs_per_cell;
    std::vector<std::size_t> cell_dofs(num_cells * dofs_per_cell);
    for (std::size_t c = 0; c < num_cells; ++c) {
        const std::size_t base = c * 16;
        for (std::size_t ld = 0; ld < dofs_per_cell; ++ld) {
            cell_dofs[c * dofs_per_cell + ld] = base + ld;
        }
    }
    const keisan::matrix_free::MeshCellConnectivity mesh{num_cells, dofs_per_cell, cell_dofs};
    const auto cell_colors = keisan::matrix_free::build_cell_coloring(mesh, num_dofs);
    const auto cell_cview = cell_colors.view();

    std::vector<double> src(num_dofs, 1.0), dst(num_dofs, 0.0);
    const std::size_t cl_need = keisan::matrix_free::cell_loop_scratch_size<double>(dofs_per_cell, threads);
    std::vector<double> cl_scratch(cl_need, 0.0);
    const auto op4 = make_sym_op(4);
    const auto ext4 = keisan::matrix_free::DgTensorExtents::make_3d(4, 4, 4);

    auto cell_kernel = [&](std::size_t,
                           std::span<const std::size_t>,
                           keisan::matrix_free::EntityBatchView<const double, keisan::matrix_free::default_lane_width<double>()> in_v,
                           keisan::matrix_free::EntityBatchView<double, keisan::matrix_free::default_lane_width<double>()> out_v) {
        keisan::matrix_free::even_odd_contract_axis(
            in_v, out_v, ext4, keisan::matrix_free::TensorAxis::X,
            op4.data(), 4, 4, keisan::matrix_free::CentrosymmetryMode::symmetric
        );
    };

    std::fill(dst.begin(), dst.end(), 0.0);
    keisan::matrix_free::cell_loop(
        mesh, cell_cview, std::span<const double>(src), std::span<double>(dst),
        cell_kernel, std::span<double>(cl_scratch), threads
    );
    double dst_sum = 0.0;
    for (double v : dst) dst_sum += std::abs(v);
    check_or_fail(dst_sum > 0.0 && std::isfinite(dst_sum), "matrix_free cell_loop");

    const int cl_reps = quick ? 20 : 60;
    auto t_cl = time_kernel([&] {
        src[0] = (src[0] > 2.0) ? 1.0 : (src[0] + 1e-3);
        std::fill(dst.begin(), dst.end(), 0.0);
        keisan::matrix_free::cell_loop(
            mesh, cell_cview, std::span<const double>(src), std::span<double>(dst),
            cell_kernel, std::span<double>(cl_scratch), threads
        );
        escape_memory(dst.data());
    }, cl_reps, trials);
    print_metric("matrix_free::cell_loop (4^3, even_odd X)",
                 static_cast<double>(num_cells) / (t_cl.min_ms * 1e3), "Mcell/s", t_cl);

    // Direct even_odd_contract_axis vs dense contract_axis (p=6, batch=4)
    {
        constexpr std::size_t P = 6;
        constexpr std::size_t W = keisan::matrix_free::default_lane_width<double>();
        const std::size_t dofs = P * P * P;
        const auto ext = keisan::matrix_free::DgTensorExtents::make_3d(P, P, P);
        const auto op = make_sym_op(P);
        std::vector<double> in_b(dofs * W, 1.0), out_dense(dofs * W, 0.0), out_eo(dofs * W, 0.0);
        keisan::matrix_free::EntityBatchView<const double, W> vin{in_b.data(), dofs, W};
        keisan::matrix_free::EntityBatchView<double, W> vd{out_dense.data(), dofs, W};
        keisan::matrix_free::EntityBatchView<double, W> veo{out_eo.data(), dofs, W};

        keisan::matrix_free::contract_axis(vin, vd, ext, keisan::matrix_free::TensorAxis::X, op.data(), P, P);
        keisan::matrix_free::even_odd_contract_axis(
            vin, veo, ext, keisan::matrix_free::TensorAxis::X,
            op.data(), P, P, keisan::matrix_free::CentrosymmetryMode::symmetric
        );
        double max_err = 0.0;
        for (std::size_t i = 0; i < out_dense.size(); ++i) {
            max_err = std::max(max_err, std::abs(out_dense[i] - out_eo[i]));
        }
        check_or_fail(max_err < 1e-12, "even_odd vs dense contract_axis");

        const double flops = 2.0 * static_cast<double>(W * P * P * P * P);
        const int reps = quick ? 400 : 1500;
        auto t_d = time_kernel([&] {
            in_b[0] = (in_b[0] > 2.0) ? 1.0 : (in_b[0] + 1e-3);
            keisan::matrix_free::contract_axis(vin, vd, ext, keisan::matrix_free::TensorAxis::X, op.data(), P, P);
            escape_memory(out_dense.data());
        }, reps, trials);
        print_metric("dg contract_axis 3D p=6 X (dense)", flops / (t_d.min_ms * 1e6), "GFLOP/s", t_d);

        auto t_eo = time_kernel([&] {
            in_b[0] = (in_b[0] > 2.0) ? 1.0 : (in_b[0] + 1e-3);
            keisan::matrix_free::even_odd_contract_axis(
                vin, veo, ext, keisan::matrix_free::TensorAxis::X,
                op.data(), P, P, keisan::matrix_free::CentrosymmetryMode::symmetric
            );
            escape_memory(out_eo.data());
        }, reps, trials);
        print_metric("dg even_odd_contract_axis 3D p=6 X", flops / (t_eo.min_ms * 1e6), "GFLOP/s", t_eo);
    }

    // Colored parallel scatter_add
    {
        const std::size_t count = quick ? 65536 : 131072;
        const std::size_t dst_len = count / 4;
        std::vector<double> vals(count, 1.0), out_s(dst_len, 0.0), out_c(dst_len, 0.0);
        std::vector<std::size_t> idx(count);
        for (std::size_t i = 0; i < count; ++i) {
            idx[i] = (i * 2654435761ULL) % dst_len;
        }
        // Build exact conflict-free coloring over single-DoF entities
        std::vector<std::size_t> ordered(count), offsets(count + 1);
        const std::size_t ws_elems = keisan::matrix_free::color_entities_exact_scratch_size(count, dst_len, count);
        std::vector<std::size_t> ws(ws_elems);
        std::size_t ncols = 0;
        const auto cst = keisan::matrix_free::try_color_entities_exact(
            count, dst_len,
            [&](std::size_t e, auto&& emit) { emit(idx[e]); },
            std::span<std::size_t>(ordered), std::span<std::size_t>(offsets),
            std::span<std::size_t>(ws), ncols
        );
        check_or_fail(cst == keisan::matrix_free::MatrixFreeStatus::ok, "color scatter_add");
        const keisan::matrix_free::ColorPartitionView cview{
            std::span<const std::size_t>(offsets.data(), ncols + 1),
            std::span<const std::size_t>(ordered)
        };
        keisan::scatter_add(std::span<double>(out_s), std::span<const double>(vals), std::span<const std::size_t>(idx));
        keisan::scatter_add(std::span<double>(out_c), std::span<const double>(vals), std::span<const std::size_t>(idx), cview, threads);
        double max_err = 0.0;
        for (std::size_t i = 0; i < dst_len; ++i) max_err = std::max(max_err, std::abs(out_s[i] - out_c[i]));
        check_or_fail(max_err < 1e-12, "colored scatter_add matches serial");

        const double bytes = static_cast<double>(count) * (3.0 * sizeof(double) + sizeof(std::size_t));
        const int reps = quick ? 20 : 60;
        auto t_cs = time_kernel([&] {
            vals[0] = (vals[0] > 2.0) ? 1.0 : (vals[0] + 1e-3);
            keisan::scatter_add(std::span<double>(out_c), std::span<const double>(vals), std::span<const std::size_t>(idx), cview, threads);
            escape_memory(out_c.data());
        }, reps, trials);
        print_metric("colored scatter_add (parallel)", bytes / (t_cs.min_ms * 1e6), "GB/s", t_cs);
    }

    // workstream_loop
    {
        const std::size_t num_entities = quick ? 4096 : 16384;
        const std::size_t batch_size = 64;
        const std::size_t slot_elems = batch_size * 4;
        const std::size_t ring_slots = keisan::matrix_free::workstream_default_ring_slots(threads);
        const std::size_t ws_need = keisan::matrix_free::workstream_loop_scratch_size<double>(ring_slots, slot_elems);
        std::vector<double> ws_buf(ws_need, 0.0);
        std::vector<double> out_ws(num_entities, 0.0);

        auto worker = [&](std::size_t, std::size_t begin, std::size_t end, std::span<double> slot) {
            for (std::size_t e = begin; e < end; ++e) {
                const std::size_t loc = e - begin;
                const double x = static_cast<double>(e + 1) * 0.001;
                slot[loc * 4 + 0] = x * x + 1.0;
                slot[loc * 4 + 1] = x * 0.5;
                slot[loc * 4 + 2] = x * 2.0 - 0.3;
                slot[loc * 4 + 3] = x * x * 0.25;
            }
        };
        auto copier = [&](std::size_t, std::size_t begin, std::size_t end, std::span<const double> slot) {
            for (std::size_t e = begin; e < end; ++e) {
                const std::size_t loc = e - begin;
                out_ws[e] = slot[loc * 4 + 0] + slot[loc * 4 + 1] + slot[loc * 4 + 2] + slot[loc * 4 + 3];
            }
        };
        const auto st = keisan::matrix_free::try_workstream_loop<double>(
            num_entities, batch_size, slot_elems, ring_slots, worker, copier,
            std::span<double>(ws_buf), threads
        );
        check_or_fail(st == keisan::matrix_free::MatrixFreeStatus::ok, "workstream_loop ok");
        check_or_fail(std::isfinite(out_ws[num_entities - 1]) && out_ws[0] > 0.0, "workstream_loop finite");

        const int reps = quick ? 40 : 120;
        auto t_ws = time_kernel([&] {
            (void)keisan::matrix_free::try_workstream_loop<double>(
                num_entities, batch_size, slot_elems, ring_slots, worker, copier,
                std::span<double>(ws_buf), threads
            );
            escape_memory(out_ws.data());
        }, reps, trials);
        print_metric("matrix_free::workstream_loop (ring)",
                     static_cast<double>(num_entities) / (t_ws.min_ms * 1e3), "Ment/s", t_ws);
    }
}

// -----------------------------------------------------------------------------
// 4. Runtime-N batched_soa (N=4, 16, 40 — demonstrating N > 32)
// -----------------------------------------------------------------------------

void bench_batched_soa_runtime_one(std::size_t n, std::size_t batch, int reps, int trials) {
    std::vector<double> mat_buf(n * n * batch, 0.05);
    std::vector<double> rhs_buf(n * batch, 1.0);
    std::vector<double> sol_buf(n * batch, 0.0);

    for (std::size_t r = 0; r < n; ++r) {
        for (std::size_t b = 0; b < batch; ++b) {
            mat_buf[(r * n + r) * batch + b] = static_cast<double>(n) + 2.0;
        }
    }

    keisan::SoaDynamicBatchView<const double> mat_v(mat_buf.data(), n * n, batch);
    keisan::SoaDynamicBatchView<const double> rhs_v(rhs_buf.data(), n, batch);
    keisan::SoaDynamicBatchView<double> sol_v(sol_buf.data(), n, batch);

    const std::size_t ws_bytes = keisan::SoaDynamicLuWorkspace<double>::required_bytes(n, batch);
    std::vector<std::byte> ws_arena_buf(ws_bytes + 64);
    keisan::SoaDynamicLuWorkspace<double> ws(std::span<std::byte>(ws_arena_buf.data(), ws_bytes), n, batch);

    const std::size_t fac_bytes = keisan::batched_soa_lu_factor_scratch_size<double>(n);
    const std::size_t sol_bytes = keisan::batched_soa_lu_solve_scratch_size<double>(n);
    const std::size_t s_bytes = keisan::batched_soa_solve_scratch_size<double>(n);
    std::vector<std::byte> fac_scratch(fac_bytes);
    std::vector<std::byte> sol_scratch(sol_bytes);
    std::vector<std::byte> s_scratch(s_bytes);

    auto s_res = keisan::try_solve_batched_soa<double>(n, mat_v, rhs_v, sol_v, s_scratch);
    check_or_fail(s_res.ok, "runtime-N try_solve_batched_soa");
    auto f_res = keisan::try_lu_factor_batched_soa<double>(mat_v, ws, fac_scratch);
    check_or_fail(f_res.ok, "runtime-N try_lu_factor_batched_soa");
    auto l_res = keisan::try_lu_solve_batched_soa<double>(ws, rhs_v, sol_v, sol_scratch);
    check_or_fail(l_res.ok, "runtime-N try_lu_solve_batched_soa");

    char lbl[80];
    auto t_s = time_kernel([&] {
        rhs_buf[0] = (rhs_buf[0] > 2.0) ? 1.0 : (rhs_buf[0] + 1e-3);
        (void)keisan::try_solve_batched_soa<double>(n, mat_v, rhs_v, sol_v, s_scratch);
        escape_memory(sol_buf.data());
    }, reps, trials);
    std::snprintf(lbl, sizeof(lbl), "batched_soa runtime solve N=%zu B=%zu", n, batch);
    print_metric(lbl, static_cast<double>(batch) / (t_s.min_ms * 1e3), "Msolv/s", t_s);

    auto t_f = time_kernel([&] {
        mat_buf[0] = (mat_buf[0] > static_cast<double>(n) + 3.0) ? (static_cast<double>(n) + 2.0) : (mat_buf[0] + 1e-4);
        (void)keisan::try_lu_factor_batched_soa<double>(mat_v, ws, fac_scratch);
        escape_memory(ws_arena_buf.data());
    }, reps, trials);
    std::snprintf(lbl, sizeof(lbl), "batched_soa runtime lu_factor N=%zu B=%zu", n, batch);
    print_metric(lbl, static_cast<double>(batch) / (t_f.min_ms * 1e3), "Mfac/s", t_f);

    auto t_l = time_kernel([&] {
        rhs_buf[0] = (rhs_buf[0] > 2.0) ? 1.0 : (rhs_buf[0] + 1e-3);
        (void)keisan::try_lu_solve_batched_soa<double>(ws, rhs_v, sol_v, sol_scratch);
        escape_memory(sol_buf.data());
    }, reps, trials);
    std::snprintf(lbl, sizeof(lbl), "batched_soa runtime lu_solve N=%zu B=%zu", n, batch);
    print_metric(lbl, static_cast<double>(batch) / (t_l.min_ms * 1e3), "Msolv/s", t_l);

#if defined(KEISAN_HAS_EIGEN_BENCH)
    Eigen::MatrixXd eA(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    Eigen::VectorXd eb(static_cast<Eigen::Index>(n));
    Eigen::VectorXd ex(static_cast<Eigen::Index>(n));
    auto t_eig = time_kernel([&] {
        for (std::size_t b = 0; b < batch; ++b) {
            for (std::size_t r = 0; r < n; ++r) {
                for (std::size_t c = 0; c < n; ++c) {
                    eA(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = mat_buf[(r * n + c) * batch + b];
                }
                eb(static_cast<Eigen::Index>(r)) = rhs_buf[r * batch + b];
            }
            ex = eA.partialPivLu().solve(eb);
            for (std::size_t r = 0; r < n; ++r) sol_buf[r * batch + b] = ex(static_cast<Eigen::Index>(r));
        }
        escape_memory(sol_buf.data());
    }, std::max(1, reps / 4), trials);
    std::snprintf(lbl, sizeof(lbl), "Eigen5 PartialPivLU loop N=%zu B=%zu", n, batch);
    print_metric(lbl, static_cast<double>(batch) / (t_eig.min_ms * 1e3), "Msolv/s", t_eig);
#endif
}

void bench_batched_soa_suite(bool quick) {
    std::printf("\n[4] Runtime-N batched_soa (N=4, 16, 40)\n");
    const int trials = quick ? 3 : 5;
    bench_batched_soa_runtime_one(4, 128, quick ? 80 : 300, trials);
    bench_batched_soa_runtime_one(16, 128, quick ? 15 : 50, trials);
    bench_batched_soa_runtime_one(40, 64, quick ? 5 : 15, trials);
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
    std::printf("keisan++ bench_roadmap_33 (%s) OPENMP=%d THREADS=%zu EIGEN_BENCH=%d\n",
                quick ? "quick" : "full", openmp_enabled, threads, eigen_enabled);

    bench_gemm_suite(quick, threads);
    bench_contract_nd(quick, threads);
    bench_matrix_free_suite(quick, threads);
    bench_batched_soa_suite(quick);
    std::printf("STATUS=OK\n");
    return 0;
}
