// benchmarks/bench_core_reduce.cpp — Benchmarks for kcore, kmem, and kreduce
// Covers:
//  1. WorkspaceArena vs aligned_vector / std::vector scratch allocation + compute
//  2. StridedSpan vs contiguous std::span in assign, sum, and dot
//  3. Reductions across policies (FAST, REPRODUCIBLE, COMPENSATED, parallel) and
//     types (float, double, std::complex<double>): sum, dot/dot_conj, norm_l1,
//     norm_inf, reduce_min, reduce_max.

#include <keisan/keisan.hpp>

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstddef>
#include <cstdio>
#include <span>
#include <vector>

#define BENCH_NOINLINE __attribute__((noinline))

namespace {

inline void escape_memory(void* p) {
    asm volatile("" : : "r"(p) : "memory");
}

template <typename T>
inline void do_not_optimize(T& val) {
    escape_memory(&val);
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

void print_row(const char* name, const Timing& t, double bytes_moved) {
    const double gbps = (t.min_ms > 0.0) ? (bytes_moved / (t.min_ms * 1e6)) : 0.0;
    const double spread = (t.min_ms > 0.0) ? (t.max_ms / t.min_ms) : 0.0;
    std::printf("  %-42s  min=%8.4f ms  bw=%7.2f GB/s  spread=%.2f\n",
                name, t.min_ms, gbps, spread);
}

// -----------------------------------------------------------------------------
// 1. WorkspaceArena vs std::vector / aligned_vector scratch
// -----------------------------------------------------------------------------

BENCH_NOINLINE void k_scratch_std_vector(const double* a, const double* b, double* dst, std::size_t n) {
    using namespace keisan::ops;
    std::vector<double> tmp(n);
    std::span<const double> sa(a, n);
    std::span<const double> sb(b, n);
    keisan::assign(std::span<double>(tmp), sa * 1.5 + sb);
    keisan::assign(std::span<double>(dst, n), std::span<const double>(tmp) * 0.5 + 1.0);
    escape_memory(dst);
}

BENCH_NOINLINE void k_scratch_aligned_vector(const double* a, const double* b, double* dst, std::size_t n) {
    using namespace keisan::ops;
    keisan::aligned_vector<double> tmp(n);
    std::span<const double> sa(a, n);
    std::span<const double> sb(b, n);
    keisan::assign(tmp, sa * 1.5 + sb);
    keisan::assign(std::span<double>(dst, n), tmp * 0.5 + 1.0);
    escape_memory(dst);
}

BENCH_NOINLINE void k_scratch_workspace_arena(const double* a, const double* b, double* dst,
                                              std::size_t n, keisan::WorkspaceArena& arena) {
    using namespace keisan::ops;
    auto scope = arena.scope();
    std::span<double> tmp = arena.allocate<double>(n);
    std::span<const double> sa(a, n);
    std::span<const double> sb(b, n);
    keisan::assign(tmp, sa * 1.5 + sb);
    keisan::assign(std::span<double>(dst, n), std::span<const double>(tmp) * 0.5 + 1.0);
    escape_memory(dst);
}

BENCH_NOINLINE void k_overlap_heap_fallback(double* buf, std::size_t n) {
    using namespace keisan::ops;
    std::span<double> dst(buf + 1, n - 1);
    std::span<const double> src(buf, n - 1);
    keisan::assign(dst, src * 0.999 + 1e-6);
    escape_memory(buf);
}

BENCH_NOINLINE void k_overlap_arena(double* buf, std::size_t n, keisan::WorkspaceArena& arena) {
    using namespace keisan::ops;
    std::span<double> dst(buf + 1, n - 1);
    std::span<const double> src(buf, n - 1);
    keisan::assign(dst, src * 0.999 + 1e-6, arena);
    escape_memory(buf);
}

void bench_workspace_arena() {
    std::printf("\n[1] WorkspaceArena vs std::vector / aligned_vector scratch\n");
    for (std::size_t n : {std::size_t{8192}, std::size_t{65536}}) {
        std::printf("  N=%zu (double):\n", n);
        keisan::aligned_vector<double> a(n, 1.25);
        keisan::aligned_vector<double> b(n, 2.50);
        keisan::aligned_vector<double> dst(n, 0.0);
        keisan::WorkspaceArena arena(n * sizeof(double) * 4 + 4096);
        const int reps = (n <= 8192) ? 500 : 100;
        // 2 passes: read a,b -> write tmp; read tmp -> write dst (5*n*8 bytes)
        const double bytes = static_cast<double>(n) * sizeof(double) * 5.0;

        print_row("std::vector scratch + assign",
                  time_kernel([&]() {
                      a[0] += 1e-9;
                      k_scratch_std_vector(a.data(), b.data(), dst.data(), n);
                  }, reps),
                  bytes);
        print_row("aligned_vector scratch + assign",
                  time_kernel([&]() {
                      a[0] += 1e-9;
                      k_scratch_aligned_vector(a.data(), b.data(), dst.data(), n);
                  }, reps),
                  bytes);
        print_row("WorkspaceArena scratch + assign",
                  time_kernel([&]() {
                      a[0] += 1e-9;
                      k_scratch_workspace_arena(a.data(), b.data(), dst.data(), n, arena);
                  }, reps),
                  bytes);
    }

    // Overlap > StackCap (1024)
    {
        constexpr std::size_t n = 4096;
        std::printf("  Partial overlap N=%zu (> StackCap=1024):\n", n);
        std::vector<double> buf(n, 1.0);
        keisan::WorkspaceArena arena(n * sizeof(double) * 2 + 4096);
        const double bytes = static_cast<double>(n - 1) * sizeof(double) * 2.0;
        print_row("assign overlap (heap fallback)",
                  time_kernel([&]() {
                      buf[0] = 1.0;
                      k_overlap_heap_fallback(buf.data(), n);
                  }, 400),
                  bytes);
        print_row("assign overlap (WorkspaceArena)",
                  time_kernel([&]() {
                      buf[0] = 1.0;
                      k_overlap_arena(buf.data(), n, arena);
                  }, 400),
                  bytes);
    }
}

// -----------------------------------------------------------------------------
// 2. StridedSpan vs contiguous std::span
// -----------------------------------------------------------------------------

BENCH_NOINLINE void k_assign_contig(std::span<double> dst, std::span<const double> src) {
    using namespace keisan::ops;
    keisan::assign(dst, src * 2.0 + 1.0);
    escape_memory(dst.data());
}

BENCH_NOINLINE void k_assign_strided(keisan::StridedSpan<double> dst, keisan::StridedSpan<const double> src) {
    using namespace keisan::ops;
    keisan::assign(dst, src * 2.0 + 1.0);
    escape_memory(dst.data());
}

BENCH_NOINLINE double k_sum_contig(std::span<const double> src) {
    return keisan::sum(src);
}

BENCH_NOINLINE double k_sum_strided(keisan::StridedSpan<const double> src) {
    return keisan::sum(src);
}

BENCH_NOINLINE double k_dot_contig(std::span<const double> a, std::span<const double> b) {
    return keisan::dot(a, b);
}

BENCH_NOINLINE double k_dot_strided(keisan::StridedSpan<const double> a, keisan::StridedSpan<const double> b) {
    return keisan::dot(a, b);
}

void bench_strided_vs_contiguous() {
    constexpr std::size_t n = 100000;
    constexpr std::size_t stride = 3;
    constexpr int reps = 100;
    std::printf("\n[2] StridedSpan (stride=%zu) vs contiguous std::span (N=%zu, double)\n", stride, n);

    keisan::aligned_vector<double> c_src(n, 1.25);
    keisan::aligned_vector<double> c_src2(n, 0.75);
    keisan::aligned_vector<double> c_dst(n, 0.0);

    std::vector<double> s_src_buf(n * stride, 1.25);
    std::vector<double> s_src2_buf(n * stride, 0.75);
    std::vector<double> s_dst_buf(n * stride, 0.0);

    keisan::StridedSpan<double> s_src(s_src_buf.data(), n, stride);
    keisan::StridedSpan<double> s_src2(s_src2_buf.data(), n, stride);
    keisan::StridedSpan<double> s_dst(s_dst_buf.data(), n, stride);

    double sink = 0.0;
    const double assign_bytes = static_cast<double>(n) * sizeof(double) * 2.0;
    const double sum_bytes = static_cast<double>(n) * sizeof(double);
    const double dot_bytes = static_cast<double>(n) * sizeof(double) * 2.0;

    print_row("assign contiguous span",
              time_kernel([&]() {
                  c_src[0] += 1e-9;
                  k_assign_contig(c_dst, c_src);
              }, reps),
              assign_bytes);
    print_row("assign StridedSpan (stride=3)",
              time_kernel([&]() {
                  s_src[0] += 1e-9;
                  k_assign_strided(s_dst, keisan::StridedSpan<const double>(s_src.data(), n, stride));
              }, reps),
              assign_bytes);

    print_row("sum contiguous span",
              time_kernel([&]() {
                  c_src[0] += 1e-9;
                  sink += k_sum_contig(c_src);
                  do_not_optimize(sink);
              }, reps),
              sum_bytes);
    print_row("sum StridedSpan (stride=3)",
              time_kernel([&]() {
                  s_src[0] += 1e-9;
                  sink += k_sum_strided(keisan::StridedSpan<const double>(s_src.data(), n, stride));
                  do_not_optimize(sink);
              }, reps),
              sum_bytes);

    print_row("dot contiguous span",
              time_kernel([&]() {
                  c_src[0] += 1e-9;
                  sink += k_dot_contig(c_src, c_src2);
                  do_not_optimize(sink);
              }, reps),
              dot_bytes);
    print_row("dot StridedSpan (stride=3)",
              time_kernel([&]() {
                  s_src[0] += 1e-9;
                  sink += k_dot_strided(
                      keisan::StridedSpan<const double>(s_src.data(), n, stride),
                      keisan::StridedSpan<const double>(s_src2.data(), n, stride));
                  do_not_optimize(sink);
              }, reps),
              dot_bytes);
}

// -----------------------------------------------------------------------------
// 3. Reductions across policies & types
// -----------------------------------------------------------------------------

template <typename T>
void bench_real_reductions(const char* type_label) {
    constexpr std::size_t n = 200000; // > 131072 OpenMP threshold
    constexpr int reps = 30;
    constexpr int par_reps = 5;
    std::printf("\n[3] Reductions (%s, N=%zu)\n", type_label, n);

    keisan::aligned_vector<T> u(n);
    keisan::aligned_vector<T> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        u[i] = static_cast<T>(1.0 + static_cast<double>(i % 17) * 0.1);
        v[i] = static_cast<T>(0.5 - static_cast<double>(i % 13) * 0.05);
    }

    T sink{0};
    const double b1 = static_cast<double>(n) * sizeof(T);
    const double b2 = static_cast<double>(n) * sizeof(T) * 2.0;

    auto bump = [&]() { u[0] += static_cast<T>(1e-6); };

    print_row("sum (FAST)",
              time_kernel([&]() { bump(); sink += keisan::sum(u, keisan::ReductionPolicy::FAST); do_not_optimize(sink); }, reps, 3), b1);
    print_row("sum (REPRODUCIBLE)",
              time_kernel([&]() { bump(); sink += keisan::sum(u, keisan::ReductionPolicy::REPRODUCIBLE); do_not_optimize(sink); }, reps, 3), b1);
    print_row("sum (COMPENSATED)",
              time_kernel([&]() { bump(); sink += keisan::sum(u, keisan::ReductionPolicy::COMPENSATED); do_not_optimize(sink); }, reps, 3), b1);
    print_row("sum_parallel (FAST)",
              time_kernel([&]() { bump(); sink += keisan::sum_parallel(u, keisan::ReductionPolicy::FAST); do_not_optimize(sink); }, par_reps, 3), b1);

    print_row("dot (FAST)",
              time_kernel([&]() { bump(); sink += keisan::dot(u, v, keisan::ReductionPolicy::FAST); do_not_optimize(sink); }, reps, 3), b2);
    print_row("dot (REPRODUCIBLE)",
              time_kernel([&]() { bump(); sink += keisan::dot(u, v, keisan::ReductionPolicy::REPRODUCIBLE); do_not_optimize(sink); }, reps, 3), b2);
    print_row("dot (COMPENSATED)",
              time_kernel([&]() { bump(); sink += keisan::dot(u, v, keisan::ReductionPolicy::COMPENSATED); do_not_optimize(sink); }, reps, 3), b2);
    print_row("dot_parallel (FAST)",
              time_kernel([&]() { bump(); sink += keisan::dot_parallel(u, v, keisan::ReductionPolicy::FAST); do_not_optimize(sink); }, par_reps, 3), b2);

    print_row("norm_l1 (FAST)",
              time_kernel([&]() { bump(); sink += keisan::norm_l1(u, keisan::ReductionPolicy::FAST); do_not_optimize(sink); }, reps, 3), b1);
    print_row("norm_inf",
              time_kernel([&]() { bump(); sink += keisan::norm_inf(u); do_not_optimize(sink); }, reps, 3), b1);
    print_row("reduce_min",
              time_kernel([&]() { bump(); sink += keisan::reduce_min(u); do_not_optimize(sink); }, reps, 3), b1);
    print_row("reduce_max",
              time_kernel([&]() { bump(); sink += keisan::reduce_max(u); do_not_optimize(sink); }, reps, 3), b1);
}

void bench_complex_reductions() {
    using C = std::complex<double>;
    constexpr std::size_t n = 200000;
    constexpr int reps = 20;
    constexpr int par_reps = 5;
    std::printf("\n[3] Reductions (std::complex<double>, N=%zu)\n", n);

    keisan::aligned_vector<C> u(n);
    keisan::aligned_vector<C> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        u[i] = C(1.0 + static_cast<double>(i % 17) * 0.1, -0.5 + static_cast<double>(i % 11) * 0.05);
        v[i] = C(0.5 - static_cast<double>(i % 13) * 0.05, 0.25 + static_cast<double>(i % 7) * 0.03);
    }

    C csink{0.0, 0.0};
    double rsink = 0.0;
    const double b1 = static_cast<double>(n) * sizeof(C);
    const double b2 = static_cast<double>(n) * sizeof(C) * 2.0;

    auto bump = [&]() { u[0] += C(1e-9, 0.0); };

    print_row("sum (FAST)",
              time_kernel([&]() { bump(); csink += keisan::sum(u, keisan::ReductionPolicy::FAST); do_not_optimize(csink); }, reps, 3), b1);
    print_row("sum (REPRODUCIBLE)",
              time_kernel([&]() { bump(); csink += keisan::sum(u, keisan::ReductionPolicy::REPRODUCIBLE); do_not_optimize(csink); }, reps, 3), b1);
    print_row("sum (COMPENSATED)",
              time_kernel([&]() { bump(); csink += keisan::sum(u, keisan::ReductionPolicy::COMPENSATED); do_not_optimize(csink); }, reps, 3), b1);
    print_row("sum_parallel (FAST)",
              time_kernel([&]() { bump(); csink += keisan::sum_parallel(u, keisan::ReductionPolicy::FAST); do_not_optimize(csink); }, par_reps, 3), b1);

    print_row("dot_conj (FAST)",
              time_kernel([&]() { bump(); csink += keisan::dot_conj(u, v, keisan::ReductionPolicy::FAST); do_not_optimize(csink); }, reps, 3), b2);
    print_row("dot_conj (REPRODUCIBLE)",
              time_kernel([&]() { bump(); csink += keisan::dot_conj(u, v, keisan::ReductionPolicy::REPRODUCIBLE); do_not_optimize(csink); }, reps, 3), b2);
    print_row("dot_conj (COMPENSATED)",
              time_kernel([&]() { bump(); csink += keisan::dot_conj(u, v, keisan::ReductionPolicy::COMPENSATED); do_not_optimize(csink); }, reps, 3), b2);
    print_row("dot_parallel (FAST)",
              time_kernel([&]() { bump(); csink += keisan::dot_parallel(u, v, keisan::ReductionPolicy::FAST); do_not_optimize(csink); }, par_reps, 3), b2);

    print_row("norm_l1 (FAST)",
              time_kernel([&]() { bump(); rsink += keisan::norm_l1(u, keisan::ReductionPolicy::FAST); do_not_optimize(rsink); }, reps, 3), b1);
    print_row("norm_inf",
              time_kernel([&]() { bump(); rsink += keisan::norm_inf(u); do_not_optimize(rsink); }, reps, 3), b1);
}

} // namespace

int main() {
    std::printf("=== keisanpp bench_core_reduce ===\n");
    bench_workspace_arena();
    bench_strided_vs_contiguous();
    bench_real_reductions<float>("float");
    bench_real_reductions<double>("double");
    bench_complex_reductions();
    std::printf("\nDone.\n");
    return 0;
}
