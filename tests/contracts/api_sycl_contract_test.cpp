#include "support/contract.hpp"

#include <keisan/kcore.hpp>
#include <keisan/kreduce.hpp>
#include <keisan/ksimd.hpp>
#include <keisan/ktensor.hpp>
#include <keisan/views.hpp>

#include <array>
#include <complex>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

TEST(ApiSyclContract, CompatibilityPredicatesAndHostFallback) {
    KEISAN_CONTRACT("api.compat.sycl");

    static_assert(keisan::is_sycl_compatible_v<double>);
    static_assert(keisan::is_sycl_compatible_v<float>);
    static_assert(keisan::is_sycl_compatible_v<int>);
    static_assert(keisan::is_sycl_compatible_v<std::complex<double>>);
    static_assert(keisan::is_sycl_compatible_v<keisan::simd::SimdVec<double>>);
    static_assert(std::is_trivially_copyable_v<keisan::simd::SimdVec<double>>);
    static_assert(keisan::simd::SimdTraits<double>::width >= 1);
    static_assert(std::is_trivially_copyable_v<keisan::simd::SimdMask<double>>);

    struct NonTrivial {
        int x;
        ~NonTrivial() {}
    };
    static_assert(keisan::is_sycl_compatible_v<int*>);
    static_assert(!keisan::is_sycl_compatible_v<std::vector<double>>);
    static_assert(!keisan::is_sycl_compatible_v<NonTrivial>);
    static_assert(!keisan::is_sycl_compatible_v<std::string>);

    using namespace keisan::ops;
    std::array<double, 8> a{1, 2, 3, 4, 5, 6, 7, 8};
    std::array<double, 8> b{8, 7, 6, 5, 4, 3, 2, 1};
    std::array<double, 8> out{};
    out <<= a + b;
    for (double v : out) {
        EXPECT_DOUBLE_EQ(v, 9.0);
    }
}

TEST(ApiSyclContract, SyclCompatibleViewsAndAstTypes) {
    KEISAN_CONTRACT("api.compat.sycl");

    using namespace keisan::ops;
    constexpr std::size_t kVecLen = 8;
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
    static_assert(keisan::SyclCompatible<keisan::TensorViewND<double, 2>>);
    static_assert(keisan::SyclCompatible<keisan::TensorViewND<const double, 3>>);
    static_assert(keisan::SyclCompatible<decltype(bin_expr)>);
    static_assert(keisan::SyclCompatible<decltype(tern_expr)>);

    keisan::TensorViewND<const double, 2> nd_a(dummy, {2, 4});
    keisan::TensorViewND<const double, 1> nd_b(dummy, {4});
    keisan::TensorViewND<const double, 2> nd_c(dummy, {2, 1});
    auto nd_bc = keisan::broadcast_to(nd_b, std::array<std::size_t, 3>{2, 2, 4});
    auto nd_unary = keisan::abs(nd_a);
    auto nd_bin = 2.0 * nd_a + nd_b;
    auto nd_tern = keisan::fma(nd_a, nd_b, nd_c);
    static_assert(keisan::SyclCompatible<decltype(nd_bc)>);
    static_assert(keisan::SyclCompatible<decltype(nd_unary)>);
    static_assert(keisan::SyclCompatible<decltype(nd_bin)>);
    static_assert(keisan::SyclCompatible<decltype(nd_tern)>);

    SUCCEED();
}

TEST(ApiSyclContract, HostFallbackKernels) {
    KEISAN_CONTRACT("api.compat.sycl");

    using namespace keisan::ops;
    constexpr std::size_t kVecLen = 8;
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

    EXPECT_NEAR(out_bin[0], 2.5, 1e-12);
    EXPECT_NEAR(out_tern[0], 1.5, 1e-12);
    EXPECT_NEAR(total, 76.0, 1e-12);

    const std::array<double, 9> mat{1.0, 2.0, 3.0, 0.0, 1.0, 4.0, 5.0, 6.0, 0.0};
    const std::array<double, 3> x{1.0, 2.0, 3.0};
    std::array<double, 3> y{};
    keisan::matvec_static<3, 3>(mat.data(), x.data(), y.data());
    EXPECT_NEAR(y[0], 14.0, 1e-12);
    EXPECT_NEAR(y[1], 14.0, 1e-12);
    EXPECT_NEAR(y[2], 17.0, 1e-12);

    const std::array<double, 4> op{2.0, 1.0, 0.0, 3.0};
    const std::array<double, 8> in_t{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
    std::array<double, 8> out_t{};
    keisan::contract_axis<keisan::Axis::X, 2>(op.data(), in_t.data(), out_t.data(), 2, 2, 2);
    for (double v : out_t) {
        EXPECT_NEAR(v, 3.0, 1e-12);
    }
}
