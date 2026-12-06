#include <keisan/keisan.hpp>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

using Clock = std::chrono::steady_clock;

template <typename Fn>
double measure_ns(Fn&& fn, int warmup = 10, int iters = 200) {
    for (int i = 0; i < warmup; ++i) fn();
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) fn();
    const auto t1 = Clock::now();
    return std::chrono::duration<double, std::nano>(t1 - t0).count() / static_cast<double>(iters);
}

void bench_contract_axis_odd(std::size_t nx, std::size_t ny, std::size_t nz, int iters) {
    using namespace keisan;
    std::vector<double> dx(nx * nx), dy(ny * ny), dz(nz * nz);
    for (std::size_t i = 0; i < dx.size(); ++i) dx[i] = 0.01 * static_cast<double>((i % 7) + 1);
    for (std::size_t i = 0; i < dy.size(); ++i) dy[i] = 0.01 * static_cast<double>((i % 5) + 1);
    for (std::size_t i = 0; i < dz.size(); ++i) dz[i] = 0.01 * static_cast<double>((i % 3) + 1);

    const std::size_t total = nx * ny * nz;
    std::vector<double> in(total), out(total, 0.0), ref(total, 0.0);
    for (std::size_t i = 0; i < total; ++i) in[i] = 0.5 + 0.001 * static_cast<double>(i % 97);

    // Reference check for Axis::X
    for (std::size_t z = 0; z < nz; ++z) {
        for (std::size_t y = 0; y < ny; ++y) {
            for (std::size_t ox = 0; ox < nx; ++ox) {
                double s = 0.0;
                for (std::size_t ix = 0; ix < nx; ++ix) {
                    s += dx[ox * nx + ix] * in[(z * ny + y) * nx + ix];
                }
                ref[(z * ny + y) * nx + ox] = s;
            }
        }
    }
    contract_axis<Axis::X>(dx.data(), in.data(), out.data(), nx, ny, nz);
    for (std::size_t i = 0; i < total; ++i) {
        if (std::abs(out[i] - ref[i]) >= 1e-11) {
            std::cerr << "contract_axis mismatch at " << i << '\n';
            std::exit(1);
        }
    }

    volatile double sink = 0.0;
    const double ns_x = measure_ns([&] {
        contract_axis<Axis::X>(dx.data(), in.data(), out.data(), nx, ny, nz);
        sink = out[0];
    }, 10, iters);
    const double ns_y = measure_ns([&] {
        contract_axis<Axis::Y>(dy.data(), in.data(), out.data(), nx, ny, nz);
        sink = out[0];
    }, 10, iters);
    const double ns_z = measure_ns([&] {
        contract_axis<Axis::Z>(dz.data(), in.data(), out.data(), nx, ny, nz);
        sink = out[0];
    }, 10, iters);
    (void)sink;

    auto gflops = [](std::size_t ops, double ns) {
        return static_cast<double>(ops) / ns;
    };

    std::cout << "contract_axis (" << nx << "x" << ny << "x" << nz << " = " << total << " elems):\n"
              << "  Axis::X  " << std::setw(9) << std::fixed << std::setprecision(1) << ns_x << " ns  ("
              << std::setprecision(2) << gflops(2 * nx * nx * ny * nz, ns_x) << " GFLOP/s)\n"
              << "  Axis::Y  " << std::setw(9) << std::setprecision(1) << ns_y << " ns  ("
              << std::setprecision(2) << gflops(2 * ny * ny * nx * nz, ns_y) << " GFLOP/s)\n"
              << "  Axis::Z  " << std::setw(9) << std::setprecision(1) << ns_z << " ns  ("
              << std::setprecision(2) << gflops(2 * nz * nz * nx * ny, ns_z) << " GFLOP/s)\n";
}

void bench_transpose_odd(std::size_t num_tuples, std::size_t tuple_size, int iters) {
    using namespace keisan;
    const std::size_t n = num_tuples * tuple_size;
    std::vector<double> aos(n), soa(n, 0.0), aos_back(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) aos[i] = static_cast<double>(i) * 0.25;

    transpose_aos_to_soa(aos.data(), soa.data(), num_tuples, tuple_size);
    transpose_soa_to_aos(soa.data(), aos_back.data(), num_tuples, tuple_size);
    for (std::size_t i = 0; i < n; ++i) {
        if (aos_back[i] != aos[i]) {
            std::cerr << "transpose round-trip mismatch at " << i << '\n';
            std::exit(1);
        }
    }

    volatile double sink = 0.0;
    const double ns_a2s = measure_ns([&] {
        transpose_aos_to_soa(aos.data(), soa.data(), num_tuples, tuple_size);
        sink = soa[0];
    }, 5, iters);
    const double ns_s2a = measure_ns([&] {
        transpose_soa_to_aos(soa.data(), aos_back.data(), num_tuples, tuple_size);
        sink = aos_back[0];
    }, 5, iters);
    (void)sink;

    const double bytes = 2.0 * static_cast<double>(n * sizeof(double));
    std::cout << "transpose (num_tuples=" << num_tuples << ", tuple_size=" << tuple_size << "):\n"
              << "  aos_to_soa  " << std::setw(10) << std::fixed << std::setprecision(1) << ns_a2s << " ns  ("
              << std::setprecision(2) << (bytes / ns_a2s) << " GB/s)\n"
              << "  soa_to_aos  " << std::setw(10) << std::setprecision(1) << ns_s2a << " ns  ("
              << std::setprecision(2) << (bytes / ns_s2a) << " GB/s)\n";
}

int main() {
    std::cout << "=== contract_axis (odd dims) ===\n";
    bench_contract_axis_odd(3, 5, 7, 50000);
    bench_contract_axis_odd(5, 7, 9, 20000);
    bench_contract_axis_odd(7, 9, 11, 10000);
    bench_contract_axis_odd(13, 17, 19, 2000);

    std::cout << "\n=== transpose_aos_to_soa / transpose_soa_to_aos (odd sizes) ===\n";
    bench_transpose_odd(100003, 3, 200);
    bench_transpose_odd(100003, 5, 200);
    bench_transpose_odd(100003, 7, 200);
    bench_transpose_odd(100003, 9, 200);
    return 0;
}
