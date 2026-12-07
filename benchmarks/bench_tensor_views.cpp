// benchmarks/bench_tensor_views.cpp — Benchmarks for ktensor.hpp & views.hpp
// Usage: bench_tensor_views [--quick]

#include <keisan/keisan.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <vector>

#define BENCH_NOINLINE __attribute__((noinline))

namespace {

inline void escape_memory(void* p) {
    asm volatile("" : : "r"(p) : "memory");
}

struct Timing {
    double min_ms;
    double max_ms;
};

template <typename F>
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
    std::printf("%-48s %10.3f %-10s (min=%.4f ms, spread=%.2fx)\n",
                name, value, unit, t.min_ms, spread);
}

// -----------------------------------------------------------------------------
// 1. matvec vs matvec_static vs matvec_transposed vs MatrixView
// -----------------------------------------------------------------------------

template<std::size_t R, std::size_t C>
BENCH_NOINLINE void run_matvec_static_kernel(const double* A, const double* x, double* y) {
    keisan::matvec_static<R, C>(A, x, y);
    escape_memory(y);
}

BENCH_NOINLINE void run_matvec_dyn_kernel(const double* A, const double* x, double* y, std::size_t r, std::size_t c) {
    keisan::matvec(A, x, y, r, c);
    escape_memory(y);
}

BENCH_NOINLINE void run_matvec_transposed_kernel(const double* A, const double* x, double* y, std::size_t r, std::size_t c) {
    keisan::matvec_transposed(A, x, y, r, c);
    escape_memory(y);
}

BENCH_NOINLINE void run_matvec_view_kernel(
    keisan::MatrixView<const double> A, std::span<const double> x, std::span<double> y
) {
    keisan::matvec(A, x, y);
    escape_memory(y.data());
}

void bench_matvec(bool quick) {
    std::printf("\n[1] matvec / matvec_static / matvec_transposed / MatrixView (double)\n");
    const int trials = quick ? 3 : 5;

    // 16x16
    {
        constexpr std::size_t R = 16, C = 16;
        std::vector<double> A(R * C, 0.5), x(C, 1.0), y(R, 0.0);
        std::vector<double> A_big(32 * 32, 0.5);
        keisan::MatrixView<const double> mv_contig(A.data(), R, C);
        keisan::MatrixView<const double> mv_strided =
            keisan::MatrixView<const double>(A_big.data(), 32, 32).subview(4, 4, R, C);

        const int reps = quick ? 5000 : 20000;
        const double flops = 2.0 * R * C;

        auto t_stat = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_static_kernel<R, C>(A.data(), x.data(), y.data());
        }, reps, trials);
        print_metric("matvec_static<16,16>", (flops / (t_stat.min_ms * 1e6)), "GFLOP/s", t_stat);

        auto t_dyn = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_dyn_kernel(A.data(), x.data(), y.data(), R, C);
        }, reps, trials);
        print_metric("matvec(16,16) dynamic", (flops / (t_dyn.min_ms * 1e6)), "GFLOP/s", t_dyn);

        auto t_tr = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_transposed_kernel(A.data(), x.data(), y.data(), R, C);
        }, reps, trials);
        print_metric("matvec_transposed(16,16)", (flops / (t_tr.min_ms * 1e6)), "GFLOP/s", t_tr);

        auto t_vc = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_view_kernel(mv_contig, x, y);
        }, reps, trials);
        print_metric("MatrixView(16,16) contiguous", (flops / (t_vc.min_ms * 1e6)), "GFLOP/s", t_vc);

        auto t_vs = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_view_kernel(mv_strided, x, y);
        }, reps, trials);
        print_metric("MatrixView(16,16) strided subview", (flops / (t_vs.min_ms * 1e6)), "GFLOP/s", t_vs);
    }

    // 256x256
    {
        constexpr std::size_t R = 256, C = 256;
        std::vector<double> A(R * C, 0.25), x(C, 1.0), y(R, 0.0);
        std::vector<double> A_big(512 * 512, 0.25);
        keisan::MatrixView<const double> mv_contig(A.data(), R, C);
        keisan::MatrixView<const double> mv_strided =
            keisan::MatrixView<const double>(A_big.data(), 512, 512).subview(32, 32, R, C);

        const int reps = quick ? 50 : 200;
        const double flops = 2.0 * R * C;

        auto t_dyn = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_dyn_kernel(A.data(), x.data(), y.data(), R, C);
        }, reps, trials);
        print_metric("matvec(256,256) dynamic", (flops / (t_dyn.min_ms * 1e6)), "GFLOP/s", t_dyn);

        auto t_tr = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_transposed_kernel(A.data(), x.data(), y.data(), R, C);
        }, reps, trials);
        print_metric("matvec_transposed(256,256)", (flops / (t_tr.min_ms * 1e6)), "GFLOP/s", t_tr);

        auto t_vc = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_view_kernel(mv_contig, x, y);
        }, reps, trials);
        print_metric("MatrixView(256,256) contiguous", (flops / (t_vc.min_ms * 1e6)), "GFLOP/s", t_vc);

        auto t_vs = time_kernel([&] {
            x[0] = (x[0] > 2.0) ? 1.0 : (x[0] + 1e-4);
            run_matvec_view_kernel(mv_strided, x, y);
        }, reps, trials);
        print_metric("MatrixView(256,256) strided subview", (flops / (t_vs.min_ms * 1e6)), "GFLOP/s", t_vs);
    }
}

// -----------------------------------------------------------------------------
// 2. contract_axis_batched (Axis::X/Y/Z, N=4,6,8, float & double) + TensorView3D
// -----------------------------------------------------------------------------

template<typename T, keisan::Axis AxisDir, std::size_t N>
BENCH_NOINLINE void run_contract_batched_kernel(
    const T* M, const T* in, T* out, std::size_t batch
) {
    keisan::contract_axis_batched<AxisDir, N, N>(M, in, out, N, N, N, N, batch);
    escape_memory(out);
}

template<typename T, keisan::Axis AxisDir, std::size_t N>
void bench_contract_one(const char* label, std::size_t batch, int reps, int trials) {
    std::vector<T> M(N * N, T(0.25));
    std::vector<T> in(batch * N * N * N, T(1.0));
    std::vector<T> out(batch * N * N * N, T(0.0));
    const double flops = static_cast<double>(batch) * 2.0 * N * N * N * N;

    auto t = time_kernel([&] {
        in[0] = (in[0] > T(2.0)) ? T(1.0) : (in[0] + T(1e-3));
        run_contract_batched_kernel<T, AxisDir, N>(M.data(), in.data(), out.data(), batch);
    }, reps, trials);
    print_metric(label, flops / (t.min_ms * 1e6), "GFLOP/s", t);
}

void bench_contractions(bool quick) {
    std::printf("\n[2] contract_axis_batched (X/Y/Z, N=4,6,8) & TensorView3D\n");
    const std::size_t batch = 256;
    const int reps = quick ? 10 : 30;
    const int trials = quick ? 3 : 4;

    bench_contract_one<double, keisan::Axis::X, 4>("contract_batched<X, N=4> (double)", batch, reps, trials);
    bench_contract_one<double, keisan::Axis::Y, 4>("contract_batched<Y, N=4> (double)", batch, reps, trials);
    bench_contract_one<double, keisan::Axis::Z, 4>("contract_batched<Z, N=4> (double)", batch, reps, trials);

    bench_contract_one<double, keisan::Axis::X, 6>("contract_batched<X, N=6> (double)", batch, reps, trials);
    bench_contract_one<double, keisan::Axis::Y, 6>("contract_batched<Y, N=6> (double)", batch, reps, trials);
    bench_contract_one<double, keisan::Axis::Z, 6>("contract_batched<Z, N=6> (double)", batch, reps, trials);

    bench_contract_one<double, keisan::Axis::X, 8>("contract_batched<X, N=8> (double)", batch, reps, trials);
    bench_contract_one<double, keisan::Axis::Y, 8>("contract_batched<Y, N=8> (double)", batch, reps, trials);
    bench_contract_one<double, keisan::Axis::Z, 8>("contract_batched<Z, N=8> (double)", batch, reps, trials);

    bench_contract_one<float, keisan::Axis::X, 8>("contract_batched<X, N=8> (float)", batch, reps, trials);
    bench_contract_one<float, keisan::Axis::Y, 8>("contract_batched<Y, N=8> (float)", batch, reps, trials);
    bench_contract_one<float, keisan::Axis::Z, 8>("contract_batched<Z, N=8> (float)", batch, reps, trials);

    // TensorView3D flat-buffer batched overload (N=6, double)
    {
        constexpr std::size_t N = 6;
        std::vector<double> M(N * N, 0.25);
        std::vector<double> in(batch * N * N * N, 1.0);
        std::vector<double> out(batch * N * N * N, 0.0);
        keisan::MatrixView<const double, N, N> Mv(M.data());
        const double flops = static_cast<double>(batch) * 2.0 * N * N * N * N;

        auto tv_x = time_kernel([&] {
            in[0] = (in[0] > 2.0) ? 1.0 : (in[0] + 1e-3);
            keisan::contract_axis_batched<keisan::Axis::X>(Mv, std::span<const double>(in), std::span<double>(out), N, N, N, batch);
            escape_memory(out.data());
        }, reps, trials);
        print_metric("TensorView3D flat batched<X, N=6> (double)", flops / (tv_x.min_ms * 1e6), "GFLOP/s", tv_x);

        // Single-element TensorView3D contiguous vs strided subview
        std::vector<double> tv_big_in(12 * 12 * 12, 1.0), tv_big_out(12 * 12 * 12, 0.0);
        keisan::TensorView3D<const double> in_c(in.data(), N, N, N);
        keisan::TensorView3D<double> out_c(out.data(), N, N, N);
        auto in_s = keisan::TensorView3D<const double>(tv_big_in.data(), 12, 12, 12).subview(2, 2, 2, N, N, N);
        auto out_s = keisan::TensorView3D<double>(tv_big_out.data(), 12, 12, 12).subview(2, 2, 2, N, N, N);
        const double single_flops = 2.0 * N * N * N * N;
        const int single_reps = quick ? 500 : 2000;

        auto t_sc = time_kernel([&] {
            in[0] = (in[0] > 2.0) ? 1.0 : (in[0] + 1e-3);
            keisan::contract_axis<keisan::Axis::Y>(Mv, in_c, out_c);
            escape_memory(out.data());
        }, single_reps, trials);
        print_metric("TensorView3D contract<Y, N=6> contiguous", single_flops / (t_sc.min_ms * 1e6), "GFLOP/s", t_sc);

        auto t_ss = time_kernel([&] {
            tv_big_in[0] = (tv_big_in[0] > 2.0) ? 1.0 : (tv_big_in[0] + 1e-3);
            keisan::contract_axis<keisan::Axis::Y>(Mv, in_s, out_s);
            escape_memory(tv_big_out.data());
        }, single_reps, trials);
        print_metric("TensorView3D contract<Y, N=6> strided", single_flops / (t_ss.min_ms * 1e6), "GFLOP/s", t_ss);
    }
}

// -----------------------------------------------------------------------------
// 3. Batched SoA solvers: solve_batched_soa vs lu_factor + lu_solve (N=4,8,16)
// -----------------------------------------------------------------------------

template<std::size_t N>
void bench_batched_solver_one(std::size_t batch, int reps, int trials) {
    std::vector<double> mat_buf(N * N * batch, 0.1);
    std::vector<double> rhs_buf(N * batch, 1.0);
    std::vector<double> sol_buf(N * batch, 0.0);

    keisan::SoaBatchView<double, N * N> mat_v(mat_buf.data(), batch);
    keisan::SoaBatchView<double, N> rhs_v(rhs_buf.data(), batch);
    keisan::SoaBatchView<double, N> sol_v(sol_buf.data(), batch);

    for (std::size_t r = 0; r < N; ++r) {
        for (std::size_t b = 0; b < batch; ++b) {
            mat_v[r * N + r][b] = static_cast<double>(N) + 2.0;
        }
    }

    std::vector<double> lu_buf(N * N * batch, 0.0);
    std::vector<std::uint8_t> piv_buf((N > 1 ? N - 1 : 0) * batch, 0);
    keisan::SoaLuWorkspace<N, double> ws(lu_buf.data(), piv_buf.data(), batch);

    char lbl[64];

    auto t_solve = time_kernel([&] {
        rhs_buf[0] = (rhs_buf[0] > 2.0) ? 1.0 : (rhs_buf[0] + 1e-3);
        keisan::solve_batched_soa<N, double>(
            keisan::SoaBatchView<const double, N * N>(mat_v),
            keisan::SoaBatchView<const double, N>(rhs_v),
            sol_v);
        escape_memory(sol_buf.data());
    }, reps, trials);
    std::snprintf(lbl, sizeof(lbl), "solve_batched_soa<N=%zu, B=%zu>", N, batch);
    print_metric(lbl, static_cast<double>(batch) / (t_solve.min_ms * 1e3), "Msolv/s", t_solve);

    auto t_lu_fac = time_kernel([&] {
        mat_buf[0] = (mat_buf[0] > static_cast<double>(N) + 3.0) ? (static_cast<double>(N) + 2.0) : (mat_buf[0] + 1e-4);
        keisan::lu_factor_batched_soa<N, double>(
            keisan::SoaBatchView<const double, N * N>(mat_v), ws);
        escape_memory(lu_buf.data());
    }, reps, trials);
    std::snprintf(lbl, sizeof(lbl), "lu_factor_batched_soa<N=%zu, B=%zu>", N, batch);
    print_metric(lbl, static_cast<double>(batch) / (t_lu_fac.min_ms * 1e3), "Mfac/s", t_lu_fac);

    auto t_lu_sol = time_kernel([&] {
        rhs_buf[0] = (rhs_buf[0] > 2.0) ? 1.0 : (rhs_buf[0] + 1e-3);
        keisan::lu_solve_batched_soa<N, double>(
            ws, keisan::SoaBatchView<const double, N>(rhs_v), sol_v);
        escape_memory(sol_buf.data());
    }, reps, trials);
    std::snprintf(lbl, sizeof(lbl), "lu_solve_batched_soa<N=%zu, B=%zu>", N, batch);
    print_metric(lbl, static_cast<double>(batch) / (t_lu_sol.min_ms * 1e3), "Msolv/s", t_lu_sol);
}

void bench_batched_solvers(bool quick) {
    std::printf("\n[3] Batched SoA solvers: solve vs lu_factor + lu_solve (double)\n");
    const std::size_t batch = 128;
    const int trials = quick ? 3 : 5;
    bench_batched_solver_one<4>(batch, quick ? 200 : 1000, trials);
    bench_batched_solver_one<8>(batch, quick ? 80 : 300, trials);
    bench_batched_solver_one<16>(batch, quick ? 20 : 60, trials);
}

// -----------------------------------------------------------------------------
// 4. transpose_aos_to_soa / transpose_soa_to_aos, gather, scatter_add
// -----------------------------------------------------------------------------

void bench_data_movement(bool quick) {
    std::printf("\n[4] AoS <-> SoA transpose, gather, scatter_add (double)\n");
    const int trials = quick ? 3 : 5;
    const int reps = quick ? 50 : 200;

    // AoS <-> SoA
    {
        constexpr std::size_t num_tuples = 65536;
        constexpr std::size_t tuple_size = 8;
        std::vector<double> aos(num_tuples * tuple_size, 1.0);
        std::vector<double> soa(num_tuples * tuple_size, 0.0);
        const double bytes = 2.0 * num_tuples * tuple_size * sizeof(double);

        auto t_a2s = time_kernel([&] {
            aos[0] = (aos[0] > 2.0) ? 1.0 : (aos[0] + 1e-3);
            keisan::transpose_aos_to_soa(aos.data(), soa.data(), num_tuples, tuple_size);
            escape_memory(soa.data());
        }, reps, trials);
        print_metric("transpose_aos_to_soa (65536x8)", bytes / (t_a2s.min_ms * 1e6), "GB/s", t_a2s);

        auto t_s2a = time_kernel([&] {
            soa[0] = (soa[0] > 2.0) ? 1.0 : (soa[0] + 1e-3);
            keisan::transpose_soa_to_aos(soa.data(), aos.data(), num_tuples, tuple_size);
            escape_memory(aos.data());
        }, reps, trials);
        print_metric("transpose_soa_to_aos (65536x8)", bytes / (t_s2a.min_ms * 1e6), "GB/s", t_s2a);
    }

    // gather & scatter_add
    {
        constexpr std::size_t n = 65536;
        std::vector<double> src(n, 1.0), dst(n, 1.0);
        std::vector<std::size_t> idx(n);
        for (std::size_t i = 0; i < n; ++i) {
            idx[i] = (i * 2654435761ULL) & (n - 1);
        }
        const double gather_bytes = n * (2.0 * sizeof(double) + sizeof(std::size_t));
        const double scatter_bytes = n * (3.0 * sizeof(double) + sizeof(std::size_t));

        auto t_g = time_kernel([&] {
            src[0] = (src[0] > 2.0) ? 1.0 : (src[0] + 1e-3);
            keisan::gather(dst.data(), src.data(), idx.data(), n);
            escape_memory(dst.data());
        }, reps, trials);
        print_metric("gather (65536)", gather_bytes / (t_g.min_ms * 1e6), "GB/s", t_g);

        auto t_sa = time_kernel([&] {
            src[0] = (src[0] > 2.0) ? 1.0 : (src[0] + 1e-3);
            keisan::scatter_add(dst.data(), src.data(), idx.data(), n);
            escape_memory(dst.data());
        }, reps, trials);
        print_metric("scatter_add (65536)", scatter_bytes / (t_sa.min_ms * 1e6), "GB/s", t_sa);
    }
}

} // namespace

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--quick") {
            quick = true;
        }
    }
    std::printf("keisan++ bench_tensor_views (%s)\n", quick ? "quick" : "full");
    bench_matvec(quick);
    bench_contractions(quick);
    bench_batched_solvers(quick);
    bench_data_movement(quick);
    return 0;
}
