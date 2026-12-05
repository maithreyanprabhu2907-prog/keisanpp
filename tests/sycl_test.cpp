#if defined(SYCL_LANGUAGE_VERSION) || (defined(__has_include) && __has_include(<sycl/sycl.hpp>))
#define KEISAN_TEST_HAS_SYCL 1
#include <sycl/sycl.hpp>
#else
#define KEISAN_TEST_HAS_SYCL 0
#endif

#include <keisan/keisan.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <iostream>

#define KEISAN_SYCL_ASSERT(cond)                                                       \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::cerr << "[FAIL] " << #cond << " at " << __FILE__ << ":" << __LINE__   \
                      << "\n";                                                         \
            std::abort();                                                              \
        }                                                                              \
    } while (false)

namespace {

constexpr std::size_t kVecLen = 8;
constexpr std::size_t kBatch = 4;

// Compile-time SyclCompatible checks for views and BinExpr / TernaryExpr ASTs.
void check_sycl_compatible_types() {
    using namespace keisan::ops;
    double dummy[kVecLen]{};
    keisan::StridedSpan<const double> a(dummy, kVecLen, 1);
    keisan::StridedSpan<const double> b(dummy, kVecLen, 1);
    keisan::StridedSpan<const double> c(dummy, kVecLen, 1);

    auto bin_expr = 2.0 * a + b;
    auto tern_expr = keisan::fma(a, b, c);

    static_assert(keisan::SyclCompatible<keisan::StridedSpan<double>>);
    static_assert(keisan::SyclCompatible<keisan::StridedSpan<const double>>);
    static_assert(keisan::SyclCompatible<keisan::MatrixView<double>>);
    static_assert(keisan::SyclCompatible<keisan::TensorView3D<double>>);
    static_assert(keisan::SyclCompatible<decltype(bin_expr)>);
    static_assert(keisan::SyclCompatible<decltype(tern_expr)>);

    (void)bin_expr;
    (void)tern_expr;
}

#if KEISAN_TEST_HAS_SYCL
int run_sycl_kernels() {
    using namespace keisan::ops;

    sycl::queue q;
    std::cout << "[SYCL] Running kernels on: "
              << q.get_device().get_info<sycl::info::device::name>() << "\n";

    // 1. BinExpr & TernaryExpr + sum inside parallel_for
    {
        const std::size_t total = kBatch * kVecLen;
        double* a = sycl::malloc_shared<double>(total, q);
        double* b = sycl::malloc_shared<double>(total, q);
        double* c = sycl::malloc_shared<double>(total, q);
        double* out_bin = sycl::malloc_shared<double>(total, q);
        double* out_tern = sycl::malloc_shared<double>(total, q);
        double* out_sum = sycl::malloc_shared<double>(kBatch, q);

        for (std::size_t item = 0; item < kBatch; ++item) {
            for (std::size_t i = 0; i < kVecLen; ++i) {
                const std::size_t idx = item * kVecLen + i;
                a[idx] = static_cast<double>(i + 1);
                b[idx] = static_cast<double>(item + 1) * 0.5;
                c[idx] = 1.0;
                out_bin[idx] = 0.0;
                out_tern[idx] = 0.0;
            }
            out_sum[item] = 0.0;
        }

        q.parallel_for(sycl::range<1>(kBatch), [=](sycl::id<1> id) {
            const std::size_t item = id[0];
            const std::size_t off = item * kVecLen;
            keisan::StridedSpan<const double> sa(a + off, kVecLen, 1);
            keisan::StridedSpan<const double> sb(b + off, kVecLen, 1);
            keisan::StridedSpan<const double> sc(c + off, kVecLen, 1);
            keisan::StridedSpan<double> s_bin(out_bin + off, kVecLen, 1);
            keisan::StridedSpan<double> s_tern(out_tern + off, kVecLen, 1);

            auto bin_expr = 2.0 * sa + sb;
            auto tern_expr = keisan::fma(sa, sb, sc);

            keisan::assign(s_bin, bin_expr);
            keisan::assign(s_tern, tern_expr);
            out_sum[item] = keisan::sum(bin_expr);
        }).wait();

        for (std::size_t item = 0; item < kBatch; ++item) {
            double expected_sum = 0.0;
            const double bv = static_cast<double>(item + 1) * 0.5;
            for (std::size_t i = 0; i < kVecLen; ++i) {
                const std::size_t idx = item * kVecLen + i;
                const double av = static_cast<double>(i + 1);
                const double exp_b = 2.0 * av + bv;
                const double exp_t = av * bv + 1.0;
                KEISAN_SYCL_ASSERT(std::abs(out_bin[idx] - exp_b) < 1e-12);
                KEISAN_SYCL_ASSERT(std::abs(out_tern[idx] - exp_t) < 1e-12);
                expected_sum += exp_b;
            }
            KEISAN_SYCL_ASSERT(std::abs(out_sum[item] - expected_sum) < 1e-12);
        }

        sycl::free(a, q);
        sycl::free(b, q);
        sycl::free(c, q);
        sycl::free(out_bin, q);
        sycl::free(out_tern, q);
        sycl::free(out_sum, q);
    }

    // 2. matvec_static<3, 3> inside parallel_for
    {
        constexpr std::size_t R = 3;
        constexpr std::size_t C = 3;
        double* mat = sycl::malloc_shared<double>(R * C, q);
        double* x = sycl::malloc_shared<double>(kBatch * C, q);
        double* y = sycl::malloc_shared<double>(kBatch * R, q);

        // Row-major 3x3 matrix: [1 2 3; 0 1 4; 5 6 0]
        const double h_mat[R * C] = {1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0};
        for (std::size_t i = 0; i < R * C; ++i) mat[i] = h_mat[i];
        for (std::size_t item = 0; item < kBatch; ++item) {
            const double scale = static_cast<double>(item + 1);
            x[item * C + 0] = 1.0 * scale;
            x[item * C + 1] = 2.0 * scale;
            x[item * C + 2] = 3.0 * scale;
        }

        q.parallel_for(sycl::range<1>(kBatch), [=](sycl::id<1> id) {
            const std::size_t item = id[0];
            keisan::matvec_static<R, C>(mat, x + item * C, y + item * R);
        }).wait();

        for (std::size_t item = 0; item < kBatch; ++item) {
            const double scale = static_cast<double>(item + 1);
            KEISAN_SYCL_ASSERT(std::abs(y[item * R + 0] - 14.0 * scale) < 1e-12);
            KEISAN_SYCL_ASSERT(std::abs(y[item * R + 1] - 14.0 * scale) < 1e-12);
            KEISAN_SYCL_ASSERT(std::abs(y[item * R + 2] - 17.0 * scale) < 1e-12);
        }

        sycl::free(mat, q);
        sycl::free(x, q);
        sycl::free(y, q);
    }

    // 3. contract_axis<Axis::X, 2> inside parallel_for
    {
        constexpr std::size_t N = 2;
        constexpr std::size_t TSize = N * N * N;
        double* op = sycl::malloc_shared<double>(N * N, q);
        double* in_t = sycl::malloc_shared<double>(kBatch * TSize, q);
        double* out_t = sycl::malloc_shared<double>(kBatch * TSize, q);

        // 2x2 operator: [2 1; 0 3]
        op[0] = 2.0; op[1] = 1.0;
        op[2] = 0.0; op[3] = 3.0;

        for (std::size_t item = 0; item < kBatch; ++item) {
            for (std::size_t i = 0; i < TSize; ++i) {
                in_t[item * TSize + i] = static_cast<double>(item + 1);
                out_t[item * TSize + i] = 0.0;
            }
        }

        q.parallel_for(sycl::range<1>(kBatch), [=](sycl::id<1> id) {
            const std::size_t item = id[0];
            keisan::contract_axis<keisan::Axis::X, N>(
                op, in_t + item * TSize, out_t + item * TSize, N, N, N);
        }).wait();

        for (std::size_t item = 0; item < kBatch; ++item) {
            const double s = static_cast<double>(item + 1);
            for (std::size_t z = 0; z < N; ++z) {
                for (std::size_t y = 0; y < N; ++y) {
                    const std::size_t base = item * TSize + y * N + z * N * N;
                    KEISAN_SYCL_ASSERT(std::abs(out_t[base + 0] - 3.0 * s) < 1e-12);
                    KEISAN_SYCL_ASSERT(std::abs(out_t[base + 1] - 3.0 * s) < 1e-12);
                }
            }
        }

        sycl::free(op, q);
        sycl::free(in_t, q);
        sycl::free(out_t, q);
    }

    std::cout << "[PASS] sycl_test\n";
    return 0;
}
#else
int run_host_fallback_check() {
    using namespace keisan::ops;
    std::array<double, kVecLen> a{1, 2, 3, 4, 5, 6, 7, 8};
    std::array<double, kVecLen> b{0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5};
    std::array<double, kVecLen> c{1, 1, 1, 1, 1, 1, 1, 1};
    std::array<double, kVecLen> out_bin{};
    std::array<double, kVecLen> out_tern{};

    keisan::StridedSpan<const double> sa(a.data(), kVecLen, 1);
    keisan::StridedSpan<const double> sb(b.data(), kVecLen, 1);
    keisan::StridedSpan<const double> sc(c.data(), kVecLen, 1);
    keisan::StridedSpan<double> s_bin(out_bin.data(), kVecLen, 1);
    keisan::StridedSpan<double> s_tern(out_tern.data(), kVecLen, 1);

    auto bin_expr = 2.0 * sa + sb;
    auto tern_expr = keisan::fma(sa, sb, sc);
    keisan::assign(s_bin, bin_expr);
    keisan::assign(s_tern, tern_expr);
    const double total = keisan::sum(bin_expr);

    KEISAN_SYCL_ASSERT(std::abs(out_bin[0] - 2.5) < 1e-12);
    KEISAN_SYCL_ASSERT(std::abs(out_tern[0] - 1.5) < 1e-12);
    KEISAN_SYCL_ASSERT(std::abs(total - 76.0) < 1e-12);

    const std::array<double, 9> mat{1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0};
    const std::array<double, 3> x{1.0, 2.0, 3.0};
    std::array<double, 3> y{};
    keisan::matvec_static<3, 3>(mat.data(), x.data(), y.data());
    KEISAN_SYCL_ASSERT(std::abs(y[0] - 14.0) < 1e-12);
    KEISAN_SYCL_ASSERT(std::abs(y[1] - 14.0) < 1e-12);
    KEISAN_SYCL_ASSERT(std::abs(y[2] - 17.0) < 1e-12);

    const std::array<double, 4> op{2.0, 1.0, 0.0, 3.0};
    const std::array<double, 8> in_t{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    std::array<double, 8> out_t{};
    keisan::contract_axis<keisan::Axis::X, 2>(op.data(), in_t.data(), out_t.data(), 2, 2, 2);
    for (double v : out_t) {
        KEISAN_SYCL_ASSERT(std::abs(v - 3.0) < 1e-12);
    }

    std::cout << "[PASS] sycl_test (host-only compile/check; SYCL headers not present)\n";
    return 0;
}
#endif

} // namespace

int main() {
    check_sycl_compatible_types();
#if KEISAN_TEST_HAS_SYCL
    return run_sycl_kernels();
#else
    return run_host_fallback_check();
#endif
}
