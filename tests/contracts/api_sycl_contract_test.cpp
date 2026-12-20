#include "support/contract.hpp"

#include <keisan/kcore.hpp>
#include <keisan/ksimd.hpp>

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
