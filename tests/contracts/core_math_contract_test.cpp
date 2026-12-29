#include "support/contract.hpp"
#include "support/death_test.hpp"
#include "support/rng.hpp"
#include "support/tolerance.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/keisan.hpp>

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <complex>
#include <cstdio>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace keisan;
using namespace keisan::ops;

template<typename T, std::size_t N, typename Ref>
void expect_near_n(
    const std::array<T, N>& actual,
    std::size_t n,
    Ref&& ref,
    double tol
) {
    const T t = static_cast<T>(tol);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_TRUE(keisan_test::approx_equal(
            actual[i], static_cast<T>(ref(i)), t, t
        ));
    }
}

template<typename T, std::size_t N, typename Ref>
void expect_exact_n(
    const std::array<T, N>& actual,
    std::size_t n,
    Ref&& ref
) {
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_EQ(actual[i], static_cast<T>(ref(i)));
    }
}

template<typename T, std::size_t N>
void fill_seeded_n(
    std::array<T, N>& dst,
    std::size_t n,
    keisan_test::Rng& rng,
    T lo,
    T hi
) {
    std::span<T> span(dst.data(), n);
    rng.fill_uniform(span, lo, hi);
}

template<typename T>
void check_math_elementwise_reference() {
    constexpr std::size_t kMaxN = 33;
    const std::size_t sizes[] = {0, 1, 3, 7, 8, 9, 16, 17, 33};
    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
    keisan_test::Rng rng(keisan_test::kDefaultSeed);

    for (std::size_t n : sizes) {
        std::array<T, kMaxN> x{};
        std::array<T, kMaxN> y{};
        std::array<T, kMaxN> z{};
        std::array<T, kMaxN> out{};
        rng.fill_uniform(std::span<T>(x.data(), n), T{0.25}, T{2.0});
        rng.fill_uniform(std::span<T>(y.data(), n), T{-1.25}, T{1.25});
        rng.fill_uniform(std::span<T>(z.data(), n), T{-0.5}, T{0.5});

        const std::span<const T> xv(x.data(), n);
        const std::span<const T> yv(y.data(), n);
        const std::span<const T> zv(z.data(), n);
        std::span<T> ov(out.data(), n);

        {
            ZeroMallocGuard guard("math_ref_abs");
            ov <<= abs(yv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::abs(y[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_sqrt");
            ov <<= sqrt(xv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::sqrt(x[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_exp");
            ov <<= exp(zv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::exp(z[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_log");
            ov <<= log(xv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::log(x[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_trig");
            ov <<= sin(yv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::sin(y[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_cos");
            ov <<= cos(yv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::cos(y[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_tan");
            ov <<= tan(yv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::tan(y[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_tanh");
            ov <<= tanh(yv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::tanh(y[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_expm1");
            ov <<= expm1(xv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::expm1(x[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_log1p");
            ov <<= log1p(xv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::log1p(x[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_atan2");
            ov <<= atan2(yv, xv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::atan2(y[i], x[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_copysign");
            ov <<= copysign(xv, yv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::copysign(x[i], y[i]); }, tol);

        {
            ZeroMallocGuard guard("math_ref_pow");
            ov <<= pow(xv, T{1.5});
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::pow(x[i], T{1.5});
        }, tol);

        {
            ZeroMallocGuard guard("math_ref_unary_mix");
            ov <<= abs(yv) * T{0.5} + sqrt(xv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::abs(y[i]) * T{0.5} + std::sqrt(x[i]);
        }, tol);
    }
}

template<typename T>
void check_fma_reference() {
    constexpr std::size_t kMaxN = 33;
    const std::size_t sizes[] = {0, 1, 3, 7, 8, 9, 16, 17, 33};
    const double tol = std::is_same_v<T, float> ? 1e-5 : 1e-12;
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 17);

    for (std::size_t n : sizes) {
        std::array<T, kMaxN> a{};
        std::array<T, kMaxN> b{};
        std::array<T, kMaxN> c{};
        std::array<T, kMaxN> out{};
        rng.fill_uniform(std::span<T>(a.data(), n), T{-2.0}, T{2.0});
        rng.fill_uniform(std::span<T>(b.data(), n), T{-2.0}, T{2.0});
        rng.fill_uniform(std::span<T>(c.data(), n), T{-2.0}, T{2.0});
        const std::span<const T> av(a.data(), n);
        const std::span<const T> bv(b.data(), n);
        const std::span<const T> cv(c.data(), n);
        std::span<T> ov(out.data(), n);

        {
            ZeroMallocGuard guard("fma_reference_all_vectors");
            ov <<= fma(av, bv, cv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::fma(a[i], b[i], c[i]);
        }, tol);

        {
            ZeroMallocGuard guard("fma_reference_scalar_mid");
            ov <<= fma(av, T{1.25}, cv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::fma(a[i], T{1.25}, c[i]);
        }, tol);

        {
            ZeroMallocGuard guard("fma_reference_scalar_add");
            ov <<= fma(av, bv, T{-0.75});
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::fma(a[i], b[i], T{-0.75});
        }, tol);

        {
            ZeroMallocGuard guard("fma_reference_scalar_lhs");
            ov <<= fma(T{0.5}, av, bv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::fma(T{0.5}, a[i], b[i]);
        }, tol);
    }
}

inline constexpr std::array<double, 4> kConstexprA{1.0, 2.0, 3.0, 4.0};
inline constexpr std::array<double, 4> kConstexprB{5.0, 6.0, 7.0, 8.0};

constexpr double constexpr_expression_value() {
    constexpr auto e1 = 2.0 * kConstexprA + kConstexprB;
    constexpr auto e2 = -e1 / 2.0;
    constexpr auto e3 = keisan::fma(kConstexprA, 2.0, kConstexprB);
    constexpr auto e4 = keisan::clamp(e2, -5.0, 5.0);
    constexpr auto e5 = keisan::min(kConstexprA, 2.5);
    constexpr auto e6 = keisan::max(kConstexprA, 2.5);
    constexpr auto e7 = keisan::abs(-kConstexprA);
    static_assert(decltype(e1)::static_extent == 4);
    static_assert(decltype(e2)::static_extent == 4);
    static_assert(e1[0] == 7.0 && e1[3] == 16.0);
    static_assert(e2[0] == -3.5 && e2[1] == -5.0);
    static_assert(e3[0] == 7.0 && e3[2] == 13.0);
    static_assert(e4[0] == -3.5 && e4[2] == -5.0);
    static_assert(e5[2] == 2.5 && e6[0] == 2.5);
    static_assert(e7[1] == 2.0);
    constexpr double s1 = keisan::sum(e1);
    constexpr double s2 = keisan::sum(e2);
    constexpr double s4 = keisan::sum(e4);
    constexpr double s5 = keisan::sum(e5);
    constexpr double s6 = keisan::sum(e6);
    constexpr double s7 = keisan::sum(e7);
    constexpr double d = keisan::dot(kConstexprA, kConstexprB);
    constexpr double nsq = keisan::norm_l2_squared(kConstexprA);
    constexpr double mn = keisan::reduce_min(e2);
    constexpr double mx = keisan::reduce_max(e2);
    return s1 + s2 + s4 + s5 + s6 + s7 + d + nsq + mn + mx;
}

inline constexpr std::array<int, 5> kConstexprIntA{1, 2, 3, 4, 5};
inline constexpr std::array<int, 5> kConstexprIntB{2, 2, 2, 2, 2};

constexpr int constexpr_integral_value() {
    constexpr auto e1 = 3 * kConstexprIntA - kConstexprIntB + 1;
    constexpr auto e2 = kConstexprIntA / 2;
    constexpr auto e3 = keisan::min(kConstexprIntA, 3);
    constexpr auto e4 = keisan::max(kConstexprIntA, 3);
    constexpr auto e5 = keisan::clamp(kConstexprIntA, 2, 4);
    constexpr auto e6 = keisan::fma(kConstexprIntA, kConstexprIntB, 1);
    static_assert(decltype(e1)::static_extent == 5);
    static_assert(e1[0] == 2 && e1[4] == 14);
    static_assert(e2[0] == 0 && e2[4] == 2);
    return keisan::sum(e1) + keisan::sum(e2) + keisan::sum(e3) +
           keisan::sum(e4) + keisan::sum(e5) + keisan::sum(e6) +
           keisan::dot(kConstexprIntA, kConstexprIntB);
}

constexpr double kConstexprExpression = constexpr_expression_value();
constexpr int kConstexprIntegral = constexpr_integral_value();
static_assert(constexpr_expression_value() == kConstexprExpression);
static_assert(constexpr_integral_value() == kConstexprIntegral);

} // namespace

TEST(CoreMathContract, AllocatorCustom) {
    KEISAN_CONTRACT("core.allocator.custom");

    static_assert(std::is_same_v<
        aligned_vector<double>::allocator_type,
        aligned_allocator<double, 64>
    >);
    static_assert(aligned_allocator<double, 64>::alignment == 64);
    static_assert(std::is_same_v<
        aligned_allocator<double, 64>::rebind<float>::other,
        aligned_allocator<float, 64>
    >);

    aligned_allocator<double, 64> alloc;
    EXPECT_EQ(alloc.allocate(0), static_cast<double*>(nullptr));
    alloc.deallocate(nullptr, 0);

    aligned_allocator<double, 64> same;
    aligned_allocator<float, 32> other_alignment;
    EXPECT_TRUE(alloc == same);
    EXPECT_FALSE(alloc != same);
    EXPECT_FALSE(alloc == other_alignment);

    for (std::size_t count : {std::size_t{1}, std::size_t{7}, std::size_t{16}, std::size_t{65}}) {
        double* ptr = alloc.allocate(count);
        ASSERT_NE(ptr, static_cast<double*>(nullptr));
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(ptr) % 64u, 0u);
        for (std::size_t i = 0; i < count; ++i) {
            ptr[i] = static_cast<double>(i + 1);
        }
        double total = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            total += ptr[i];
        }
        EXPECT_DOUBLE_EQ(total, static_cast<double>(count * (count + 1)) / 2.0);
        alloc.deallocate(ptr, count);
    }

    for (std::size_t count : {std::size_t{0}, std::size_t{1}, std::size_t{17}, std::size_t{64}}) {
        aligned_vector<double> values(count, 2.5);
        EXPECT_EQ(values.size(), count);
        if (count != 0) {
            ASSERT_NE(values.data(), static_cast<double*>(nullptr));
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(values.data()) % 64u, 0u);
            for (double v : values) {
                EXPECT_DOUBLE_EQ(v, 2.5);
            }
        }
        aligned_vector<float> narrow(count, 1.5f);
        EXPECT_EQ(narrow.size(), count);
        if (count != 0) {
            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(narrow.data()) % 64u, 0u);
        }
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW(
        (void)alloc.allocate(std::numeric_limits<std::size_t>::max()),
        std::bad_array_new_length
    );
#endif
}

TEST(CoreMathContract, AssignParallelReference) {
    KEISAN_CONTRACT("core.assign_parallel.reference");

    constexpr std::size_t kMaxN = 65;
    std::array<double, kMaxN> a{};
    std::array<double, kMaxN> b{};
    std::array<double, kMaxN> out{};
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 21);
    rng.fill_uniform(std::span<double>(a), -2.0, 2.0);
    rng.fill_uniform(std::span<double>(b), -2.0, 2.0);

    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7},
                          std::size_t{17}, std::size_t{65}}) {
        std::fill(out.begin(), out.end(), -99.0);
        const std::span<const double> av(a.data(), n);
        const std::span<const double> bv(b.data(), n);
        std::span<double> ov(out.data(), n);
        {
            ZeroMallocGuard guard("assign_parallel_reference");
            assign_parallel(ov, 2.0 * av + bv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return 2.0 * a[i] + b[i];
        }, 1e-12);

        if (n != 0) {
            std::fill(out.begin(), out.end(), -77.0);
            {
                ZeroMallocGuard guard("assign_into_reference");
                assign_into(out.data(), n, 3.0 * av - bv);
            }
            expect_near_n(out, n, [&](std::size_t i) {
                return 3.0 * a[i] - b[i];
            }, 1e-12);
        }
    }

    {
        std::array<double, 17> buf{};
        std::array<double, 17> original{};
        for (std::size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<double>(i + 1);
            original[i] = buf[i];
        }
        std::span<double> dst(buf.data() + 1, 16);
        std::span<const double> src(buf.data(), 16);
        {
            ZeroMallocGuard guard("assign_parallel_partial_overlap");
            assign_parallel(dst, 2.0 * src + 1.0);
        }
        EXPECT_DOUBLE_EQ(buf[0], original[0]);
        for (std::size_t i = 0; i < 16; ++i) {
            EXPECT_DOUBLE_EQ(buf[i + 1], 2.0 * original[i] + 1.0);
        }
    }

    {
        constexpr std::size_t kFixed = kMaxN;
        std::array<double, kFixed> fixed_out{};
        {
            ZeroMallocGuard guard("assign_fixed_extent_reference");
            assign_fixed_extent<kFixed>(
                fixed_out.data(), kFixed, 0.5 * std::span<const double>(a) +
                    std::span<const double>(b)
            );
        }
        expect_near_n(fixed_out, kFixed, [&](std::size_t i) {
            return 0.5 * a[i] + b[i];
        }, 1e-12);
    }

    {
        WorkspaceArena arena(4096);
        EXPECT_EQ(arena.allocated_bytes(), 0u);
        auto scope_mem = arena.allocate<double>(32);
        ASSERT_EQ(scope_mem.size(), 32u);
        EXPECT_EQ(reinterpret_cast<std::uintptr_t>(scope_mem.data()) % 64u, 0u);
        arena.reset();
        EXPECT_EQ(arena.allocated_bytes(), 0u);

        std::array<double, kMaxN> arena_out{};
        {
            ZeroMallocGuard guard("assign_arena_reference");
            assign(
                arena_out,
                std::span<const double>(a) * 1.5 - std::span<const double>(b),
                arena
            );
        }
        expect_near_n(arena_out, kMaxN, [&](std::size_t i) {
            return 1.5 * a[i] - b[i];
        }, 1e-12);
        EXPECT_EQ(arena.allocated_bytes(), 0u);
    }
}

TEST(CoreMathContract, AssignStreamReference) {
    KEISAN_CONTRACT("core.assign_stream.reference");

    constexpr std::size_t kMaxN = 33;
    std::array<double, kMaxN> a{};
    std::array<double, kMaxN> b{};
    std::array<double, kMaxN> out{};
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 22);
    rng.fill_uniform(std::span<double>(a), -1.5, 1.5);
    rng.fill_uniform(std::span<double>(b), 0.5, 2.5);

    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7},
                          std::size_t{17}, std::size_t{33}}) {
        std::fill(out.begin(), out.end(), -3.0);
        const std::span<const double> av(a.data(), n);
        const std::span<const double> bv(b.data(), n);
        std::span<double> ov(out.data(), n);
        {
            ZeroMallocGuard guard("assign_stream_span_reference");
            assign_stream(ov, 2.0 * av + bv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return 2.0 * a[i] + b[i];
        }, 1e-12);
    }

    {
        std::array<double, 17> buf{};
        std::array<double, 17> original{};
        for (std::size_t i = 0; i < buf.size(); ++i) {
            buf[i] = static_cast<double>(i + 1);
            original[i] = buf[i];
        }
        std::span<double> dst(buf.data() + 1, 16);
        std::span<const double> src(buf.data(), 16);
        {
            ZeroMallocGuard guard("assign_stream_span_partial_overlap");
            assign_stream(dst, 2.0 * src - 1.0);
        }
        EXPECT_DOUBLE_EQ(buf[0], original[0]);
        for (std::size_t i = 0; i < 16; ++i) {
            EXPECT_DOUBLE_EQ(buf[i + 1], 2.0 * original[i] - 1.0);
        }
    }

    {
        std::vector<double> dst(16, -5.0);
        dst.reserve(32);
        const double* const original_ptr = dst.data();
        const std::array<double, 16> src = {
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
            9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0
        };
        {
            ZeroMallocGuard guard("assign_stream_vector_resize_equal");
            assign_stream(dst, std::span<const double>(src) * 2.0);
        }
        EXPECT_EQ(dst.size(), 16u);
        EXPECT_EQ(dst.data(), original_ptr);
        for (std::size_t i = 0; i < dst.size(); ++i) {
            EXPECT_DOUBLE_EQ(dst[i], 2.0 * src[i]);
        }
        {
            ZeroMallocGuard guard("assign_stream_vector_resize_smaller");
            assign_stream(dst, abs(std::span<const double>(src)));
        }
        EXPECT_EQ(dst.size(), 16u);
        EXPECT_EQ(dst.data(), original_ptr);
        for (std::size_t i = 0; i < dst.size(); ++i) {
            EXPECT_DOUBLE_EQ(dst[i], std::abs(src[i]));
        }
        {
            ZeroMallocGuard guard("assign_stream_vector_resize_larger");
            assign_stream(dst, std::span<const double>(src) + 1.0);
        }
        EXPECT_EQ(dst.size(), 16u);
        EXPECT_EQ(dst.data(), original_ptr);
        for (std::size_t i = 0; i < dst.size(); ++i) {
            EXPECT_DOUBLE_EQ(dst[i], src[i] + 1.0);
        }
    }

    {
        std::vector<double> empty;
        {
            ZeroMallocGuard guard("assign_stream_empty_vector");
            assign_stream(empty, std::span<const double>());
        }
        EXPECT_TRUE(empty.empty());
    }

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::vector<double> too_small(2, 7.0);
        too_small.reserve(2);
        const std::array<double, 4> src = {1.0, 2.0, 3.0, 4.0};
        EXPECT_THROW(
            assign_stream(too_small, std::span<const double>(src)),
            std::length_error
        );
        EXPECT_EQ(too_small.size(), 2u);
        EXPECT_DOUBLE_EQ(too_small[0], 7.0);
        EXPECT_DOUBLE_EQ(too_small[1], 7.0);
    }
#endif
}

TEST(CoreMathContract, ComplexArithmetic) {
    KEISAN_CONTRACT("core.complex.arithmetic");

    constexpr std::size_t N = 8;
    std::array<std::complex<double>, N> a = {{
        {1.0, 2.0}, {-3.0, 0.5}, {0.0, -4.0}, {2.5, 1.5},
        {-1.25, 2.25}, {7.0, 0.0}, {0.0, 3.0}, {-2.0, -2.0}
    }};
    std::array<std::complex<double>, N> b = {{
        {2.0, -1.0}, {4.0, 2.0}, {1.0, 2.0}, {-0.5, 0.25},
        {3.0, -3.0}, {0.5, 1.5}, {-1.0, 0.0}, {4.0, -1.0}
    }};
    std::array<std::complex<double>, N> out{};
    std::array<double, N> mag{};

    {
        ZeroMallocGuard guard("complex_add_sub_mul_div");
        out <<= a + b;
        out <<= a - b;
        out <<= a * b;
        out <<= a / b;
    }

    {
        ZeroMallocGuard guard("complex_add_reference");
        out <<= a + b;
    }
    for (std::size_t i = 0; i < N; ++i) {
        const std::complex<double> expected = a[i] + b[i];
        EXPECT_TRUE(keisan_test::approx_equal(out[i].real(), expected.real(), 1e-12, 1e-12));
        EXPECT_TRUE(keisan_test::approx_equal(out[i].imag(), expected.imag(), 1e-12, 1e-12));
    }

    {
        ZeroMallocGuard guard("complex_mul_div_reference");
        out <<= (a * b) / b;
    }
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_TRUE(keisan_test::approx_equal(out[i].real(), a[i].real(), 1e-12, 1e-12));
        EXPECT_TRUE(keisan_test::approx_equal(out[i].imag(), a[i].imag(), 1e-12, 1e-12));
    }

    {
        ZeroMallocGuard guard("complex_conj_abs_scalar");
        out <<= conj(a);
        mag <<= abs(a);
        out <<= -a + 2.0 * a;
        out <<= a / 2.0;
    }
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(mag[i], std::abs(a[i]));
        EXPECT_DOUBLE_EQ(out[i].real(), a[i].real() / 2.0);
        EXPECT_DOUBLE_EQ(out[i].imag(), a[i].imag() / 2.0);
    }

    {
        ZeroMallocGuard guard("complex_conj_abs_reference");
        mag <<= abs(a);
    }
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(mag[i], std::abs(a[i]));
    }

    {
        ZeroMallocGuard guard("complex_conj_reference");
        out <<= conj(a);
    }
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(out[i].real(), a[i].real());
        EXPECT_DOUBLE_EQ(out[i].imag(), -a[i].imag());
    }

    {
        std::array<std::complex<double>, 4> large_a{};
        std::array<std::complex<double>, 4> large_b{};
        std::array<std::complex<double>, 4> large_q{};
        for (std::size_t i = 0; i < 4; ++i) {
            large_a[i] = {1e200, 1e200};
            large_b[i] = {1e200, 1e200};
        }
        {
            ZeroMallocGuard guard("complex_large_division");
            large_q <<= large_a / large_b;
        }
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_TRUE(std::isfinite(large_q[i].real()));
            EXPECT_TRUE(std::isfinite(large_q[i].imag()));
            EXPECT_TRUE(keisan_test::approx_equal(large_q[i].real(), 1.0, 1e-12, 1e-12));
            EXPECT_TRUE(keisan_test::approx_equal(large_q[i].imag(), 0.0, 1e-12, 1e-12));
        }
    }

    {
        std::array<std::complex<float>, 4> af = {{
            {1.0f, 2.0f}, {-3.0f, 4.0f}, {0.5f, -1.5f}, {2.0f, 0.0f}
        }};
        std::array<std::complex<float>, 4> bf = {{
            {2.0f, -1.0f}, {1.0f, 2.0f}, {-0.5f, 3.0f}, {4.0f, 2.0f}
        }};
        std::array<std::complex<float>, 4> qf{};
        {
            ZeroMallocGuard guard("complex_float_arithmetic");
            qf <<= (af + bf) * af / bf;
        }
        for (std::size_t i = 0; i < 4; ++i) {
            const std::complex<float> expected = (af[i] + bf[i]) * af[i] / bf[i];
            EXPECT_TRUE(keisan_test::approx_equal(qf[i].real(), expected.real(), 1e-5f, 1e-5f));
            EXPECT_TRUE(keisan_test::approx_equal(qf[i].imag(), expected.imag(), 1e-5f, 1e-5f));
        }
    }
}

TEST(CoreMathContract, ConceptsConstraints) {
    KEISAN_CONTRACT("core.concepts.constraints");

    static_assert(Scalar<int>);
    static_assert(Scalar<float>);
    static_assert(Scalar<double>);
    static_assert(Scalar<long double>);
    static_assert(Scalar<const double&>);
    static_assert(Scalar<std::complex<float>>);
    static_assert(Scalar<std::complex<double>>);
    static_assert(!Scalar<bool>);
    static_assert(!Scalar<void>);
    static_assert(!Scalar<double*>);
    static_assert(!Scalar<std::array<double, 2>>);

    static_assert(NumericVector<std::array<double, 4>>);
    static_assert(NumericVector<std::array<int, 0>>);
    static_assert(NumericVector<std::vector<float>>);
    static_assert(NumericVector<aligned_vector<double>>);
    static_assert(NumericVector<std::span<double>>);
    static_assert(NumericVector<std::span<const double, 4>>);
    static_assert(NumericVector<StridedSpan<double>>);
    static_assert(NumericVector<StridedSpan<const double>>);
    static_assert(!NumericVector<std::array<bool, 2>>);
    static_assert(!NumericVector<std::array<double*, 2>>);
    static_assert(!NumericVector<std::vector<bool>>);
    static_assert(!NumericVector<double>);

    static_assert(std::is_same_v<real_of_t<double>, double>);
    static_assert(std::is_same_v<real_of_t<float>, float>);
    static_assert(std::is_same_v<real_of_t<int>, int>);
    static_assert(std::is_same_v<real_of_t<std::complex<double>>, double>);
    static_assert(std::is_same_v<real_of_t<std::complex<float>>, float>);
    static_assert(std::is_same_v<real_of<std::complex<double>>::type, double>);

    static_assert(requires(std::array<double, 2>& a) { keisan::abs(a); });
    static_assert(![]<typename T>() { return requires(T& a) { keisan::abs(a); }; }.template operator()<std::array<bool, 2>>());
    static_assert(![]<typename T>() { return requires(T x) { keisan::assign_into(&x, std::size_t{1}, x); }; }.template operator()<double>());
    static_assert(requires(std::array<double, 2>& a) {
        keisan::assign_into(a.data(), a.size(), a);
    });

    std::array<int, 2> values = {4, 9};
    EXPECT_EQ(keisan::sum(values), 13);
}

TEST(CoreMathContract, ExpressionAliasing) {
    KEISAN_CONTRACT("core.expression.aliasing");

    {
        std::array<double, 17> a{};
        std::array<double, 17> original{};
        for (std::size_t i = 0; i < a.size(); ++i) {
            original[i] = static_cast<double>(i + 1);
            a[i] = original[i];
        }
        {
            ZeroMallocGuard guard("alias_self_compound");
            a += a;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_DOUBLE_EQ(a[i], 2.0 * original[i]);
        }
        {
            ZeroMallocGuard guard("alias_self_assign");
            a <<= a;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_DOUBLE_EQ(a[i], 2.0 * original[i]);
        }
        {
            ZeroMallocGuard guard("alias_self_multiply");
            a *= a;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_DOUBLE_EQ(a[i], 4.0 * original[i] * original[i]);
        }
    }

    {
        std::array<double, 33> buf{};
        std::array<double, 33> original{};
        for (std::size_t i = 0; i < buf.size(); ++i) {
            original[i] = static_cast<double>(i + 1);
            buf[i] = original[i];
        }
        {
            ZeroMallocGuard guard("alias_shifted_assign_into");
            assign_into(buf.data() + 1, 16, std::span<const double>(buf.data(), 16));
        }
        EXPECT_DOUBLE_EQ(buf[0], original[0]);
        for (std::size_t i = 0; i < 16; ++i) {
            EXPECT_DOUBLE_EQ(buf[i + 1], original[i]);
        }

        buf = original;
        {
            ZeroMallocGuard guard("alias_shifted_compound");
            std::span<double> dst(buf.data() + 1, 16);
            dst += std::span<const double>(buf.data(), 16);
        }
        EXPECT_DOUBLE_EQ(buf[0], original[0]);
        for (std::size_t i = 0; i < 16; ++i) {
            EXPECT_DOUBLE_EQ(buf[i + 1], original[i + 1] + original[i]);
        }

        buf = original;
        {
            ZeroMallocGuard guard("alias_shifted_expression");
            std::span<const double> src(buf.data(), 8);
            assign_into(buf.data() + 2, 8, 2.0 * src + 1.0);
        }
        EXPECT_DOUBLE_EQ(buf[0], original[0]);
        EXPECT_DOUBLE_EQ(buf[1], original[1]);
        for (std::size_t i = 0; i < 8; ++i) {
            EXPECT_DOUBLE_EQ(buf[i + 2], 2.0 * original[i] + 1.0);
        }
    }

    {
        std::array<double, 12> data{};
        for (std::size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<double>(i + 1);
        }
        const std::array<double, 12> original = data;
        StridedSpan<double> dst(data.data(), 4, 2);
        std::span<const double> src(data.data(), 4);
        {
            ZeroMallocGuard guard("alias_strided_assign");
            dst <<= src;
        }
        EXPECT_DOUBLE_EQ(data[0], original[0]);
        EXPECT_DOUBLE_EQ(data[2], original[1]);
        EXPECT_DOUBLE_EQ(data[4], original[2]);
        EXPECT_DOUBLE_EQ(data[6], original[3]);
        EXPECT_DOUBLE_EQ(data[1], original[1]);
    }

    {
        std::array<double, 12> data{};
        for (std::size_t i = 0; i < data.size(); ++i) {
            data[i] = static_cast<double>(i + 1);
        }
        StridedSpan<double> dst(data.data(), 4, 2);
        std::span<const double> src(data.data(), 4);
        {
            ZeroMallocGuard guard("alias_strided_compound");
            dst += src;
        }
        EXPECT_DOUBLE_EQ(data[0], 2.0);
        EXPECT_DOUBLE_EQ(data[2], 5.0);
        EXPECT_DOUBLE_EQ(data[4], 8.0);
        EXPECT_DOUBLE_EQ(data[6], 11.0);
        EXPECT_DOUBLE_EQ(data[8], 9.0);
    }

    {
        std::array<double, 19> v{};
        std::array<double, 19> original{};
        for (std::size_t i = 0; i < v.size(); ++i) {
            original[i] = 0.25 * static_cast<double>(i + 1);
            v[i] = original[i];
        }
        {
            ZeroMallocGuard guard("alias_exact_expression");
            std::span<double> vv(v);
            vv <<= 2.0 * vv + 1.0;
        }
        for (std::size_t i = 0; i < v.size(); ++i) {
            EXPECT_DOUBLE_EQ(v[i], 2.0 * original[i] + 1.0);
        }
        {
            ZeroMallocGuard guard("alias_exact_mul_self");
            std::span<double> vv(v);
            vv *= std::span<const double>(v);
        }
        for (std::size_t i = 0; i < v.size(); ++i) {
            const double prev = 2.0 * original[i] + 1.0;
            EXPECT_DOUBLE_EQ(v[i], prev * prev);
        }
        {
            ZeroMallocGuard guard("alias_exact_sub_self");
            std::span<double> vv(v);
            vv -= std::span<const double>(v);
        }
        for (double value : v) {
            EXPECT_DOUBLE_EQ(value, 0.0);
        }
    }

    {
        std::array<double, 9> nondiv{};
        for (std::size_t i = 0; i < nondiv.size(); ++i) {
            nondiv[i] = static_cast<double>(i + 1);
        }
        {
            ZeroMallocGuard guard("alias_self_divide");
            std::span<double> vv(nondiv);
            vv /= std::span<const double>(nondiv);
        }
        for (double value : nondiv) {
            EXPECT_DOUBLE_EQ(value, 1.0);
        }
    }
}

TEST(CoreMathContract, ExpressionArithmeticReference) {
    KEISAN_CONTRACT("core.expression.arithmetic.reference");

    constexpr std::size_t kMaxN = 33;
    const std::size_t sizes[] = {0, 1, 2, 3, 7, 8, 9, 16, 17, 31, 33};
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 31);

    for (std::size_t n : sizes) {
        std::array<double, kMaxN> a{};
        std::array<double, kMaxN> b{};
        std::array<double, kMaxN> out{};
        rng.fill_uniform(std::span<double>(a.data(), n), 0.25, 2.5);
        rng.fill_uniform(std::span<double>(b.data(), n), 0.5, 3.0);
        const std::span<const double> av(a.data(), n);
        const std::span<const double> bv(b.data(), n);

        auto run = [&](auto&& expr, auto&& ref, const char* guard_name) {
            std::fill(out.begin(), out.end(), -123.0);
            {
                ZeroMallocGuard guard(guard_name);
                assign_into(out.data(), n, expr);
            }
            expect_near_n(out, n, ref, 1e-12);
        };

        run(av + bv, [&](std::size_t i) { return a[i] + b[i]; }, "arith_add");
        run(av - bv, [&](std::size_t i) { return a[i] - b[i]; }, "arith_sub");
        run(av * bv, [&](std::size_t i) { return a[i] * b[i]; }, "arith_mul");
        run(av / bv, [&](std::size_t i) { return a[i] / b[i]; }, "arith_div");
        run(-av, [&](std::size_t i) { return -a[i]; }, "arith_neg");
        run(+av, [&](std::size_t i) { return a[i]; }, "arith_pos");
        run(2.5 + av, [&](std::size_t i) { return 2.5 + a[i]; }, "arith_scalar_add_lhs");
        run(2.5 - av, [&](std::size_t i) { return 2.5 - a[i]; }, "arith_scalar_sub_lhs");
        run(2.5 * av, [&](std::size_t i) { return 2.5 * a[i]; }, "arith_scalar_mul_lhs");
        run(2.5 / av, [&](std::size_t i) { return 2.5 / a[i]; }, "arith_scalar_div_lhs");
        run(av + 2.5, [&](std::size_t i) { return a[i] + 2.5; }, "arith_scalar_add_rhs");
        run(av - 2.5, [&](std::size_t i) { return a[i] - 2.5; }, "arith_scalar_sub_rhs");
        run(av * 2.5, [&](std::size_t i) { return a[i] * 2.5; }, "arith_scalar_mul_rhs");
        run(av / 2.5, [&](std::size_t i) { return a[i] / 2.5; }, "arith_scalar_div_rhs");
        run(
            (av + bv) * 2.0 - av / bv,
            [&](std::size_t i) { return (a[i] + b[i]) * 2.0 - a[i] / b[i]; },
            "arith_nested"
        );
    }
}

TEST(CoreMathContract, ExpressionConstexpr) {
    KEISAN_CONTRACT("core.expression.constexpr");

    static_assert(kConstexprExpression == 0.0 || kConstexprExpression != 0.0);
    static_assert(kConstexprIntegral == 0 || kConstexprIntegral != 0);
    EXPECT_NE(kConstexprExpression, 0.0);
    EXPECT_NE(kConstexprIntegral, 0);

    constexpr std::array<double, 4> a{1.0, 2.0, 3.0, 4.0};
    constexpr std::array<double, 4> b{5.0, 6.0, 7.0, 8.0};
    constexpr double e_sum = keisan::sum(2.0 * a + b);
    constexpr double e_dot = keisan::dot(a, b);
    constexpr double e_norm = keisan::norm_l2_squared(a);
    constexpr double e_min = keisan::reduce_min(-a);
    constexpr double e_max = keisan::reduce_max(-a);
    constexpr double e_abs = keisan::sum(keisan::abs(-a));
    constexpr double e_fma = keisan::sum(keisan::fma(a, 2.0, b));
    constexpr double e_clamp = keisan::sum(keisan::clamp(-a, -3.0, -1.5));
    constexpr double e_lim = keisan::sum(keisan::min(a, 2.5)) +
                             keisan::sum(keisan::max(a, 2.5));
    constexpr double e_repro = keisan::sum(a, ReductionPolicy::REPRODUCIBLE);
    static_assert(e_sum == 46.0);
    static_assert(e_dot == 70.0);
    static_assert(e_norm == 30.0);
    static_assert(e_min == -4.0);
    static_assert(e_max == -1.0);
    static_assert(e_abs == 10.0);
    static_assert(e_fma == 46.0);
    static_assert(e_clamp == -9.5);
    static_assert(e_lim == 20.0);
    static_assert(e_repro == 10.0);
}

TEST(CoreMathContract, ExpressionDeletedOverloads) {
    KEISAN_CONTRACT("core.expression.deleted_overloads");

    using Arr = std::array<double, 2>;
    using ArrL = Arr&;
    using ArrR = Arr&&;
    using ConstArrL = const Arr&;
    using ConstArrR = const Arr&&;
    using VolatileArrR = volatile Arr&&;
    using ConstVolatileArrR = const volatile Arr&&;

    static_assert(requires {
        std::declval<ArrL>() + std::declval<ArrL>();
    });
    static_assert(requires {
        std::declval<double>() + std::declval<ArrL>();
    });
    static_assert(requires {
        std::declval<ArrL>() * std::declval<double>();
    });
    static_assert(requires {
        std::declval<ArrL>() - std::declval<ArrL>();
    });
    static_assert(requires {
        std::declval<ArrL>() / std::declval<ArrL>();
    });
    static_assert(requires {
        -std::declval<ArrL>();
    });
    static_assert(requires {
        +std::declval<ArrL>();
    });

    static_assert(![]<typename L, typename R>() { return requires { std::declval<L>() + std::declval<R>(); }; }.template operator()<ArrR, ArrL>());
    static_assert(![]<typename L, typename R>() { return requires { std::declval<L>() + std::declval<R>(); }; }.template operator()<ArrL, ArrR>());
    static_assert(![]<typename L, typename R>() { return requires { std::declval<L>() - std::declval<R>(); }; }.template operator()<ArrR, ArrL>());
    static_assert(![]<typename L, typename R>() { return requires { std::declval<L>() * std::declval<R>(); }; }.template operator()<ArrL, ArrR>());
    static_assert(![]<typename L, typename R>() { return requires { std::declval<L>() / std::declval<R>(); }; }.template operator()<ArrR, ArrL>());
    static_assert(![]<typename T>() { return requires { -std::declval<T>(); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { +std::declval<T>(); }; }.template operator()<ArrR>());
    static_assert(requires { -std::declval<ConstArrL>(); });
    static_assert(requires { +std::declval<ConstArrL>(); });
    static_assert(![]<typename T>() { return requires { -std::declval<T>(); }; }.template operator()<ConstArrR>());
    static_assert(![]<typename T>() { return requires { +std::declval<T>(); }; }.template operator()<ConstArrR>());
    static_assert(![]<typename T>() { return requires { -std::declval<T>(); }; }.template operator()<VolatileArrR>());
    static_assert(![]<typename T>() { return requires { +std::declval<T>(); }; }.template operator()<VolatileArrR>());
    static_assert(![]<typename T>() { return requires { -std::declval<T>(); }; }.template operator()<ConstVolatileArrR>());
    static_assert(![]<typename T>() { return requires { +std::declval<T>(); }; }.template operator()<ConstVolatileArrR>());
    static_assert(![]<typename L, typename R>() { return requires { std::declval<L>() + std::declval<R>(); }; }.template operator()<double, ArrR>());
    static_assert(![]<typename L, typename R>() { return requires { std::declval<L>() * std::declval<R>(); }; }.template operator()<ArrR, double>());

    static_assert(requires {
        keisan::abs(std::declval<ArrL>());
        keisan::conj(std::declval<ArrL>());
        keisan::sqrt(std::declval<ArrL>());
        keisan::exp(std::declval<ArrL>());
        keisan::log(std::declval<ArrL>());
        keisan::sin(std::declval<ArrL>());
        keisan::cos(std::declval<ArrL>());
        keisan::tan(std::declval<ArrL>());
        keisan::tanh(std::declval<ArrL>());
        keisan::expm1(std::declval<ArrL>());
        keisan::log1p(std::declval<ArrL>());
    });
    static_assert(requires {
        keisan::min(std::declval<ArrL>(), std::declval<ArrL>());
        keisan::max(std::declval<ArrL>(), std::declval<ArrL>());
        keisan::atan2(std::declval<ArrL>(), std::declval<ArrL>());
        keisan::copysign(std::declval<ArrL>(), std::declval<ArrL>());
        keisan::pow(std::declval<ArrL>(), std::declval<ArrL>());
    });
    static_assert(requires {
        keisan::fma(std::declval<ArrL>(), std::declval<ArrL>(), std::declval<ArrL>());
        keisan::clamp(std::declval<ArrL>(), std::declval<double>(), std::declval<double>());
    });

    static_assert(![]<typename T>() { return requires { keisan::abs(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::conj(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::sqrt(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::exp(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::log(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::sin(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::cos(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::tan(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::tanh(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::expm1(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename T>() { return requires { keisan::log1p(std::declval<T>()); }; }.template operator()<ArrR>());
    static_assert(![]<typename A, typename B>() { return requires { keisan::min(std::declval<A>(), std::declval<B>()); }; }.template operator()<ArrR, ArrL>());
    static_assert(![]<typename A, typename B>() { return requires { keisan::max(std::declval<A>(), std::declval<B>()); }; }.template operator()<ArrL, ArrR>());
    static_assert(![]<typename A, typename B>() { return requires { keisan::atan2(std::declval<A>(), std::declval<B>()); }; }.template operator()<ArrR, ArrL>());
    static_assert(![]<typename A, typename B>() { return requires { keisan::copysign(std::declval<A>(), std::declval<B>()); }; }.template operator()<ArrL, ArrR>());
    static_assert(![]<typename A, typename B>() { return requires { keisan::pow(std::declval<A>(), std::declval<B>()); }; }.template operator()<ArrL, ArrR>());
    static_assert(![]<typename A, typename B, typename C>() { return requires { keisan::fma(std::declval<A>(), std::declval<B>(), std::declval<C>()); }; }.template operator()<ArrR, ArrL, ArrL>());
    static_assert(![]<typename A, typename B, typename C>() { return requires { keisan::clamp(std::declval<A>(), std::declval<B>(), std::declval<C>()); }; }.template operator()<ArrR, double, double>());

    static_assert(requires {
        std::declval<std::vector<double>&&>() + std::declval<ArrL>();
    });
    static_assert(requires {
        std::declval<ArrL>() + std::declval<std::vector<double>&&>();
    });

    Arr a = {1.0, 2.0};
    Arr b = {3.0, 4.0};
    Arr out{};
    {
        ZeroMallocGuard guard("deleted_overloads_lvalue_ok");
        out <<= a + b;
    }
    EXPECT_DOUBLE_EQ(out[0], 4.0);
    EXPECT_DOUBLE_EQ(out[1], 6.0);

    const std::vector<double> const_vec = {1.5, -2.5};
    std::vector<double> vec_out(2, 0.0);
    {
        ZeroMallocGuard guard("deleted_overloads_const_lval_vec_unary");
        vec_out <<= -const_vec;
    }
    EXPECT_DOUBLE_EQ(vec_out[0], -1.5);
    EXPECT_DOUBLE_EQ(vec_out[1], 2.5);
}

TEST(CoreMathContract, ExpressionEmptyExtent) {
    KEISAN_CONTRACT("core.expression.empty_extent");

    std::array<double, 0> empty_a{};
    std::array<double, 0> empty_b{};
    std::array<double, 0> empty_out{};

    {
        const auto e = 2.0 * empty_a + empty_b;
        const auto e2 = abs(empty_a) - empty_b;
        const auto e3 = fma(empty_a, empty_b, empty_a);
        const auto e4 = clamp(empty_a, -1.0, 1.0);
        const auto e5 = min(empty_a, empty_b);
        const auto e6 = max(empty_a, empty_b);
        EXPECT_EQ(e.size(), 0u);
        EXPECT_EQ(e2.size(), 0u);
        EXPECT_EQ(e3.size(), 0u);
        EXPECT_EQ(e4.size(), 0u);
        EXPECT_EQ(e5.size(), 0u);
        EXPECT_EQ(e6.size(), 0u);

        ZeroMallocGuard guard("empty_array_operations");
        empty_out <<= e;
        empty_out += e;
        empty_out -= 1.0;
        empty_out *= 2.0;
        empty_out /= 2.0;
        assign_into(empty_out.data(), 0, e);
        assign_fixed_extent<0>(empty_out.data(), 0, e);
        assign(std::span<double>(empty_out), e);
        assign_stream(std::span<double>(empty_out), e);
        assign_into(empty_a.data(), 0, abs(empty_b));
    }

    {
        std::array<double, 2> sentinel = {42.0, 84.0};
        std::array<double, 2> source = {3.0, 4.0};
        std::span<double> empty_dst(sentinel.data() + 1, 0);
        std::span<const double> empty_src(source.data() + 1, 0);
        {
            auto expr = 5.0 * empty_src + 1.0;
            EXPECT_EQ(expr.size(), 0u);
            ZeroMallocGuard guard("empty_span_operations");
            empty_dst <<= expr;
            empty_dst += expr;
            empty_dst -= 1.0;
            assign_into(empty_dst.data(), 0, expr);
            assign_stream(empty_dst, expr);
            assign_parallel(empty_dst, expr);
        }
        EXPECT_DOUBLE_EQ(sentinel[0], 42.0);
        EXPECT_DOUBLE_EQ(sentinel[1], 84.0);
        EXPECT_DOUBLE_EQ(source[0], 3.0);
        EXPECT_DOUBLE_EQ(source[1], 4.0);
    }

    {
        StridedSpan<double> empty_strided(nullptr, 0, 3);
        std::array<double, 0> empty_rhs{};
        {
            ZeroMallocGuard guard("empty_strided_operations");
            assign(empty_strided, abs(empty_rhs));
            empty_strided += empty_rhs;
            assign(empty_strided, 2.0 * empty_rhs);
        }
        EXPECT_EQ(empty_strided.size(), 0u);
    }

    {
        std::vector<double> empty_vec;
        std::array<double, 0> empty_rhs{};
        {
            ZeroMallocGuard guard("empty_vector_stream");
            assign_stream(empty_vec, 2.0 * empty_rhs);
        }
        EXPECT_TRUE(empty_vec.empty());
    }
}

TEST(CoreMathContract, ExpressionFusedReference) {
    KEISAN_CONTRACT("core.expression.fused.reference");

    constexpr std::size_t kMaxN = 65;
    const std::size_t sizes[] = {1, 3, 7, 8, 9, 15, 16, 17, 31, 33, 64, 65};
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 41);

    for (std::size_t n : sizes) {
        std::array<double, kMaxN> a{};
        std::array<double, kMaxN> b{};
        std::array<double, kMaxN> c{};
        std::array<double, kMaxN> out{};
        rng.fill_uniform(std::span<double>(a.data(), n), -1.5, 1.5);
        rng.fill_uniform(std::span<double>(b.data(), n), -1.5, 1.5);
        rng.fill_uniform(std::span<double>(c.data(), n), 0.5, 2.5);
        const std::span<const double> av(a.data(), n);
        const std::span<const double> bv(b.data(), n);
        const std::span<const double> cv(c.data(), n);
        std::span<double> ov(out.data(), n);

        {
            ZeroMallocGuard guard("fused_linear");
            ov <<= 2.0 * av + bv - cv;
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return 2.0 * a[i] + b[i] - c[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("fused_mul_add");
            ov <<= av * bv + cv;
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return a[i] * b[i] + c[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("fused_nested");
            ov <<= (av + bv) * (cv - av) / (1.0 + bv * bv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return (a[i] + b[i]) * (c[i] - a[i]) / (1.0 + b[i] * b[i]);
        }, 1e-12);

        {
            ZeroMallocGuard guard("fused_explicit_fma");
            ov <<= fma(av, bv, cv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::fma(a[i], b[i], c[i]);
        }, 1e-12);
    }

    {
        std::array<float, 33> af{};
        std::array<float, 33> bf{};
        std::array<float, 33> cf{};
        std::array<float, 33> outf{};
        const std::span<const float> av(af.data(), 17);
        const std::span<const float> bv(bf.data(), 17);
        const std::span<const float> cv(cf.data(), 17);
        for (std::size_t i = 0; i < 17; ++i) {
            af[i] = static_cast<float>(0.25 * static_cast<double>(i + 1));
            bf[i] = static_cast<float>(-0.5 + 0.125 * static_cast<double>(i));
            cf[i] = static_cast<float>(1.0 + 0.0625 * static_cast<double>(i));
        }
        {
            ZeroMallocGuard guard("fused_float");
            std::span<float> ov(outf.data(), 17);
            ov <<= av * bv + cv;
        }
        expect_near_n(outf, 17, [&](std::size_t i) {
            return af[i] * bf[i] + cf[i];
        }, 1e-5);
    }
}

TEST(CoreMathContract, ExpressionMixedTypes) {
    KEISAN_CONTRACT("core.expression.mixed_types");

    constexpr std::size_t N = 17;
    std::array<float, N> af{};
    std::array<double, N> bd{};
    std::array<int, N> iv{};
    std::array<double, N> out_d{};
    std::array<float, N> out_f{};
    std::array<int, N> out_i{};
    for (std::size_t i = 0; i < N; ++i) {
        af[i] = static_cast<float>(i) * 0.5f - 2.0f;
        bd[i] = 0.25 * static_cast<double>(i + 1);
        iv[i] = static_cast<int>(i) - 5;
    }

    {
        ZeroMallocGuard guard("mixed_float_double");
        std::span<const float> av(af.data(), N);
        std::span<const double> bv(bd.data(), N);
        std::span<double> ov(out_d.data(), N);
        ov <<= av + bv;
        out_f <<= af * bd;
        ov <<= av * 2.0 + bv;
    }
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(out_d[i], static_cast<double>(af[i]) * 2.0 + bd[i]);
        EXPECT_FLOAT_EQ(out_f[i], static_cast<float>(static_cast<double>(af[i]) * bd[i]));
    }

    {
        ZeroMallocGuard guard("mixed_int_double");
        std::span<const int> ivs(iv.data(), N);
        std::span<const double> bvs(bd.data(), N);
        std::span<double> ov(out_d.data(), N);
        ov <<= ivs + bvs;
        std::span<int> oi(out_i.data(), N);
        oi <<= bvs * 2.5;
    }
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_DOUBLE_EQ(out_d[i], static_cast<double>(iv[i]) + bd[i]);
        EXPECT_EQ(out_i[i], static_cast<int>(bd[i] * 2.5));
    }

    {
        std::array<double, 12> aos{};
        for (std::size_t i = 0; i < aos.size(); ++i) {
            aos[i] = static_cast<double>(i + 1);
        }
        std::array<double, 4> dense{2.0, 3.0, 4.0, 5.0};
        std::array<double, 4> dense_out{};
        StridedSpan<const double> strided(aos.data(), 4, 2);
        {
            ZeroMallocGuard guard("mixed_strided_span");
            std::span<double> ov(dense_out.data(), 4);
            ov <<= strided + dense;
        }
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_DOUBLE_EQ(dense_out[i], aos[i * 2] + dense[i]);
        }
        std::array<double, 12> dst_data{};
        {
            ZeroMallocGuard guard("mixed_strided_target");
            StridedSpan<double> dst(dst_data.data(), 4, 2);
            dst <<= strided * dense;
        }
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_DOUBLE_EQ(dst_data[i * 2], aos[i * 2] * dense[i]);
            EXPECT_DOUBLE_EQ(dst_data[i * 2 + 1], 0.0);
        }
    }

    {
        std::array<std::complex<double>, 4> z = {{
            {1.0, 2.0}, {3.0, -1.0}, {0.0, 4.0}, {-2.0, 0.5}
        }};
        std::array<double, 4> r = {2.0, -1.0, 0.5, 3.0};
        std::array<std::complex<double>, 4> zo{};
        {
            ZeroMallocGuard guard("mixed_complex_real");
            zo <<= z * r + z;
        }
        for (std::size_t i = 0; i < 4; ++i) {
            const std::complex<double> expected = z[i] * r[i] + z[i];
            EXPECT_DOUBLE_EQ(zo[i].real(), expected.real());
            EXPECT_DOUBLE_EQ(zo[i].imag(), expected.imag());
        }
    }

    {
        aligned_vector<double> av(8, 0.0);
        std::array<float, 8> af8{};
        for (std::size_t i = 0; i < 8; ++i) {
            av[i] = static_cast<double>(i + 1);
            af8[i] = static_cast<float>(i) * 0.5f;
        }
        const double* const ptr = av.data();
        {
            ZeroMallocGuard guard("mixed_custom_allocator");
            av <<= av * af8 + 1.0;
        }
        EXPECT_EQ(av.data(), ptr);
        for (std::size_t i = 0; i < 8; ++i) {
            const double expected = static_cast<double>(i + 1) * static_cast<double>(af8[i]) + 1.0;
            EXPECT_DOUBLE_EQ(av[i], expected);
        }
    }
}

TEST(CoreMathContract, ExpressionRvalueRecycle) {
    KEISAN_CONTRACT("core.expression.rvalue_recycle");

    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7}, std::size_t{33}}) {
        auto make_a = [n]() {
            std::vector<double> v(n);
            for (std::size_t i = 0; i < n; ++i) {
                v[i] = static_cast<double>(i + 1);
            }
            return v;
        };
        auto make_b = [n]() {
            std::vector<double> v(n);
            for (std::size_t i = 0; i < n; ++i) {
                v[i] = 0.5 * static_cast<double>(i + 2);
            }
            return v;
        };

        {
            std::vector<double> a = make_a();
            const std::vector<double> b = make_b();
            const double* a_ptr = a.data();
            std::vector<double> out;
            {
                ZeroMallocGuard guard("rvalue_recycle_add_lhs");
                out = std::move(a) + b;
            }
            EXPECT_EQ(out.size(), n);
            if (n != 0) { EXPECT_EQ(out.data(), a_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out[i], static_cast<double>(i + 1) + b[i]);
            }
        }

        {
            std::vector<double> a = make_a();
            const std::vector<double> b = make_b();
            const double* a_ptr = a.data();
            std::vector<double> out;
            {
                ZeroMallocGuard guard("rvalue_recycle_sub_mul_div");
                out = std::move(a) - b;
            }
            EXPECT_EQ(out.size(), n);
            if (n != 0) { EXPECT_EQ(out.data(), a_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out[i], static_cast<double>(i + 1) - b[i]);
            }
            std::vector<double> c = make_a();
            const double* c_ptr = c.data();
            std::vector<double> out_mul;
            {
                ZeroMallocGuard guard("rvalue_recycle_mul_lhs");
                out_mul = std::move(c) * b;
            }
            EXPECT_EQ(out_mul.size(), n);
            if (n != 0) { EXPECT_EQ(out_mul.data(), c_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out_mul[i], static_cast<double>(i + 1) * b[i]);
            }
            std::vector<double> d = make_a();
            const double* d_ptr = d.data();
            std::vector<double> out_div;
            {
                ZeroMallocGuard guard("rvalue_recycle_div_lhs");
                out_div = std::move(d) / b;
            }
            EXPECT_EQ(out_div.size(), n);
            if (n != 0) { EXPECT_EQ(out_div.data(), d_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out_div[i], static_cast<double>(i + 1) / b[i]);
            }
        }

        {
            std::vector<double> a = make_a();
            const double* a_ptr = a.data();
            std::vector<double> out;
            {
                ZeroMallocGuard guard("rvalue_recycle_unary_neg");
                out = -std::move(a);
            }
            EXPECT_EQ(out.size(), n);
            if (n != 0) { EXPECT_EQ(out.data(), a_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out[i], -static_cast<double>(i + 1));
            }
            std::vector<double> c = make_a();
            const double* c_ptr = c.data();
            std::vector<double> out_pos;
            {
                ZeroMallocGuard guard("rvalue_recycle_unary_pos");
                out_pos = +std::move(c);
            }
            EXPECT_EQ(out_pos.size(), n);
            if (n != 0) { EXPECT_EQ(out_pos.data(), c_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out_pos[i], static_cast<double>(i + 1));
            }
        }

        {
            std::vector<double> a = make_a();
            const double* a_ptr = a.data();
            std::vector<double> out;
            {
                ZeroMallocGuard guard("rvalue_recycle_scalar_rhs");
                out = std::move(a) * 2.5;
            }
            EXPECT_EQ(out.size(), n);
            if (n != 0) { EXPECT_EQ(out.data(), a_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out[i], static_cast<double>(i + 1) * 2.5);
            }

            std::vector<double> b = make_a();
            const double* b_ptr = b.data();
            std::vector<double> out_lhs;
            {
                ZeroMallocGuard guard("rvalue_recycle_scalar_lhs");
                out_lhs = 10.0 - std::move(b);
            }
            EXPECT_EQ(out_lhs.size(), n);
            if (n != 0) { EXPECT_EQ(out_lhs.data(), b_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out_lhs[i], 10.0 - static_cast<double>(i + 1));
            }

            std::vector<double> c = make_a();
            const double* c_ptr = c.data();
            std::vector<double> out_div;
            {
                ZeroMallocGuard guard("rvalue_recycle_scalar_div_lhs");
                out_div = 10.0 / std::move(c);
            }
            EXPECT_EQ(out_div.size(), n);
            if (n != 0) { EXPECT_EQ(out_div.data(), c_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out_div[i], 10.0 / static_cast<double>(i + 1));
            }
        }

        {
            std::vector<double> a = make_a();
            std::vector<double> b = make_b();
            const double* a_ptr = a.data();
            const double* b_ptr = b.data();
            std::vector<double> out;
            {
                ZeroMallocGuard guard("rvalue_recycle_rhs_vector");
                out = b + std::move(a);
            }
            EXPECT_EQ(out.size(), n);
            if (n != 0) { EXPECT_EQ(out.data(), a_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out[i], static_cast<double>(i + 1) + b[i]);
            }
            std::vector<double> c = make_a();
            std::vector<double> d = make_b();
            const double* c_ptr = c.data();
            std::vector<double> out_both;
            {
                ZeroMallocGuard guard("rvalue_recycle_both_vectors");
                out_both = std::move(c) * std::move(d);
            }
            EXPECT_EQ(out_both.size(), n);
            if (n != 0) { EXPECT_EQ(out_both.data(), c_ptr); }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out_both[i], static_cast<double>(i + 1) * b[i]);
            }
            (void)b_ptr;
        }

        {
            std::vector<float> af(n);
            for (std::size_t i = 0; i < n; ++i) {
                af[i] = static_cast<float>(i + 1);
            }
            std::vector<double> out(n, 0.0);
            std::vector<double> b = make_b();
            {
                ZeroMallocGuard guard("rvalue_recycle_mixed_owned_leaf");
                assign_into(out.data(), n, std::move(af) + b);
            }
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_DOUBLE_EQ(out[i], static_cast<double>(i + 1) + b[i]);
            }
        }
    }
}

TEST(CoreMathContract, ExpressionTriviallyCopyable) {
    KEISAN_CONTRACT("core.expression.trivially_copyable");

    using Arr = std::array<double, 4>;
    using Vec = std::vector<double>;
    static_assert(std::is_trivially_copyable_v<Arr>);
    static_assert(std::is_trivially_copyable_v<StridedSpan<double>>);
    static_assert(is_sycl_compatible_v<Arr>);
    static_assert(is_sycl_compatible_v<StridedSpan<const double>>);
    static_assert(is_sycl_compatible_v<int>);
    static_assert(is_sycl_compatible_v<const double&>);
    static_assert(!is_sycl_compatible_v<Vec>);
    static_assert(!is_sycl_compatible_v<std::complex<double>> == false);

    Arr a = {1.0, 2.0, 3.0, 4.0};
    Arr b = {5.0, 6.0, 7.0, 8.0};
    Arr out{};
    StridedSpan<const double> sa(a.data(), 4, 1);
    StridedSpan<const double> sb(b.data(), 4, 1);

    auto bin = 2.0 * sa + sb;
    auto un = -bin;
    auto tern = fma(sa, sb, sa);
    static_assert(is_sycl_compatible_v<decltype(bin)>);
    static_assert(is_sycl_compatible_v<decltype(un)>);
    static_assert(is_sycl_compatible_v<decltype(tern)>);
    static_assert(std::is_trivially_copyable_v<decltype(bin)>);
    static_assert(std::is_trivially_copyable_v<decltype(un)>);
    static_assert(std::is_trivially_copyable_v<decltype(tern)>);

    using OwnedMixed = decltype(
        std::declval<std::vector<float>&&>() + std::declval<std::array<double, 2>&>()
    );
    static_assert(!std::is_trivially_copyable_v<OwnedMixed>);
    static_assert(!is_sycl_compatible_v<OwnedMixed>);

    const auto bin_copy = bin;
    const auto un_copy = un;
    const auto tern_copy = tern;
    {
        ZeroMallocGuard guard("trivially_copyable_eval");
        assign_into(out.data(), 4, bin_copy);
    }
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(out[i], 2.0 * a[i] + b[i]);
    }
    {
        ZeroMallocGuard guard("trivially_copyable_unary_eval");
        assign_into(out.data(), 4, un_copy);
    }
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(out[i], -(2.0 * a[i] + b[i]));
    }
    {
        ZeroMallocGuard guard("trivially_copyable_ternary_eval");
        assign_into(out.data(), 4, tern_copy);
    }
    for (std::size_t i = 0; i < 4; ++i) {
        EXPECT_DOUBLE_EQ(out[i], std::fma(a[i], b[i], a[i]));
    }
}

TEST(CoreMathContract, OpsAxpyAxpby) {
    KEISAN_CONTRACT("core.ops.axpy_axpby");

    constexpr std::size_t kMaxN = 65;
    std::array<double, kMaxN> x{};
    std::array<double, kMaxN> y{};
    std::array<double, kMaxN> out{};
    std::array<double, kMaxN> original_y{};
    keisan_test::Rng rng(keisan_test::kDefaultSeed + 51);
    rng.fill_uniform(std::span<double>(x), -2.0, 2.0);
    rng.fill_uniform(std::span<double>(y), -3.0, 3.0);

    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{3},
                          std::size_t{7}, std::size_t{16}, std::size_t{33},
                          std::size_t{65}}) {
        original_y = y;
        const std::span<const double> xv(x.data(), n);
        const std::span<const double> yv(y.data(), n);
        std::span<double> ov(out.data(), n);
        {
            ZeroMallocGuard guard("axpy_out_of_place");
            ov <<= 2.5 * xv + yv;
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return 2.5 * x[i] + original_y[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("axpby_out_of_place");
            ov <<= 1.5 * xv + (-0.5) * yv;
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return 1.5 * x[i] - 0.5 * original_y[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("axpy_fma_out_of_place");
            ov <<= fma(2.5, xv, yv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::fma(2.5, x[i], original_y[i]);
        }, 1e-12);

        y = original_y;
        {
            ZeroMallocGuard guard("axpy_in_place");
            std::span<double> yv_mut(y.data(), n);
            yv_mut <<= 2.5 * xv + yv_mut;
        }
        expect_near_n(y, n, [&](std::size_t i) {
            return 2.5 * x[i] + original_y[i];
        }, 1e-12);

        y = original_y;
        {
            ZeroMallocGuard guard("axpby_in_place");
            std::span<double> yv_mut(y.data(), n);
            yv_mut <<= 1.5 * xv + (-0.5) * yv_mut;
        }
        expect_near_n(y, n, [&](std::size_t i) {
            return 1.5 * x[i] - 0.5 * original_y[i];
        }, 1e-12);
        y = original_y;
    }
}

TEST(CoreMathContract, OpsCompoundAssignment) {
    KEISAN_CONTRACT("core.ops.compound_assignment");

    constexpr std::size_t kMaxN = 33;
    std::array<double, kMaxN> a{};
    std::array<double, kMaxN> b{};
    for (std::size_t i = 0; i < kMaxN; ++i) {
        a[i] = static_cast<double>(i + 1);
        b[i] = 0.5 * static_cast<double>(i + 2);
    }
    const std::array<double, kMaxN> a_orig = a;

    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7},
                          std::size_t{17}, std::size_t{33}}) {
        a = a_orig;
        std::span<double> av(a.data(), n);
        const std::span<const double> bv(b.data(), n);
        {
            ZeroMallocGuard guard("compound_vector");
            av += bv;
        }
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_DOUBLE_EQ(a[i], a_orig[i] + b[i]);
        }
        for (std::size_t i = n; i < kMaxN; ++i) {
            EXPECT_DOUBLE_EQ(a[i], a_orig[i]);
        }
        {
            ZeroMallocGuard guard("compound_vector_ops");
            av -= bv;
            av *= bv + 1.0;
            av /= 2.0;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const double expected = ((a_orig[i] + b[i] - b[i]) * (b[i] + 1.0)) / 2.0;
            EXPECT_DOUBLE_EQ(a[i], expected);
        }
    }

    {
        std::array<double, 8> vals{};
        for (std::size_t i = 0; i < vals.size(); ++i) vals[i] = static_cast<double>(i + 1);
        {
            ZeroMallocGuard guard("compound_scalar");
            vals += 2.0;
            vals -= 1.0;
            vals *= 3.0;
            vals /= 2.0;
        }
        for (std::size_t i = 0; i < vals.size(); ++i) {
            const double expected = ((static_cast<double>(i + 1) + 2.0 - 1.0) * 3.0) / 2.0;
            EXPECT_DOUBLE_EQ(vals[i], expected);
        }
        {
            ZeroMallocGuard guard("compound_expression_rhs");
            vals += 2.0 * vals + 1.0;
        }
        for (std::size_t i = 0; i < vals.size(); ++i) {
            const double prev = ((static_cast<double>(i + 1) + 2.0 - 1.0) * 3.0) / 2.0;
            EXPECT_DOUBLE_EQ(vals[i], prev + 2.0 * prev + 1.0);
        }
    }

    {
        std::array<double, 8> data{};
        std::array<double, 8> rhs{};
        for (std::size_t i = 0; i < 8; ++i) {
            data[i] = static_cast<double>(i + 1);
            rhs[i] = 0.5 * static_cast<double>(i + 1);
        }
        const std::array<double, 8> original = data;
        StridedSpan<double> strided(data.data(), 4, 2);
        std::span<const double> rspan(rhs.data(), 4);
        {
            ZeroMallocGuard guard("compound_strided");
            auto returned = (strided += rspan);
            EXPECT_EQ(returned.size(), 4u);
            returned *= 2.0;
        }
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_DOUBLE_EQ(data[2 * i], (original[2 * i] + rhs[i]) * 2.0);
            EXPECT_DOUBLE_EQ(data[2 * i + 1], original[2 * i + 1]);
        }
    }

    {
        std::array<int, 8> iv = {1, 2, 3, 4, 5, 6, 7, 8};
        std::array<int, 8> ir = {2, 1, 2, 1, 2, 1, 2, 1};
        {
            ZeroMallocGuard guard("compound_integral");
            iv += ir;
            iv *= 2;
            iv -= 1;
            iv /= 3;
        }
        for (std::size_t i = 0; i < 8; ++i) {
            const int expected = (((1 + static_cast<int>(i)) + ir[i]) * 2 - 1) / 3;
            EXPECT_EQ(iv[i], expected);
        }
    }

    static_assert(noexcept(
        std::declval<std::array<double, 2>&>() += 1.0
    ));
}

TEST(CoreMathContract, OpsCompoundScalarMixedTypeSemantics) {
    KEISAN_CONTRACT("core.ops.compound_assignment");

    {
        std::vector<int> v(17, 3);
        {
            ZeroMallocGuard guard("compound_scalar_mixed_mul");
            v *= 1.5;
        }
        for (int x : v) {
            EXPECT_EQ(x, 4);
        }
    }
    {
        std::vector<int> v(17, 3);
        v -= 0.9;
        for (int x : v) {
            EXPECT_EQ(x, 2);
        }
    }
    {
        std::vector<int> v(17, 10);
        v /= 2.5;
        for (int x : v) {
            EXPECT_EQ(x, 4);
        }
    }
    {
        std::vector<int> v(17, 3);
        v /= 0.9;
        for (int x : v) {
            EXPECT_EQ(x, 3);
        }
    }
    {
        std::array<int, 13> arr{};
        arr.fill(5);
        arr *= 0.9;
        for (int x : arr) {
            EXPECT_EQ(x, 4);
        }
    }
    {
        std::array<int, 17> buf{};
        buf.fill(3);
        std::span<int> sp(buf.data(), buf.size());
        sp *= 1.5;
        for (int x : buf) {
            EXPECT_EQ(x, 4);
        }
    }
    {
        std::array<int, 8> buf{};
        buf[0] = 3;
        buf[2] = 3;
        buf[4] = 3;
        buf[6] = 3;
        StridedSpan<int> strided(buf.data(), 4, 2);
        strided *= 1.5;
        for (std::size_t i = 0; i < buf.size(); ++i) {
            EXPECT_EQ(buf[i], (i % 2 == 0) ? 4 : 0);
        }
    }
    {
        std::vector<float> v(17);
        std::vector<float> expected(17);
        for (std::size_t i = 0; i < v.size(); ++i) {
            v[i] = expected[i] = static_cast<float>(i + 1) * 0.3f;
        }
        v *= 0.1;
        for (float& x : expected) {
            x = static_cast<float>(static_cast<double>(x) * 0.1);
        }
        for (std::size_t i = 0; i < v.size(); ++i) {
            EXPECT_FLOAT_EQ(v[i], expected[i]);
        }
    }
    {
        std::vector<int> v(17, 3);
        v += 0.9;
        for (int x : v) {
            EXPECT_EQ(x, 3);
        }
        v += 1.5;
        for (int x : v) {
            EXPECT_EQ(x, 4);
        }
    }
    {
        const std::vector<int> base(17, 3);
        std::vector<int> out(17, 0);

        std::vector<int> v_mul = base;
        v_mul *= 1.5;
        keisan::assign(out, base * 1.5);
        EXPECT_EQ(v_mul, out);

        std::vector<int> v_add = base;
        v_add += 1.5;
        keisan::assign(out, base + 1.5);
        EXPECT_EQ(v_add, out);

        std::vector<int> v_sub = base;
        v_sub -= 0.9;
        keisan::assign(out, base - 0.9);
        EXPECT_EQ(v_sub, out);

        std::vector<int> v_div = base;
        v_div /= 0.9;
        keisan::assign(out, base / 0.9);
        EXPECT_EQ(v_div, out);
    }
    {
        std::vector<int> v(17, 3);
        {
            ZeroMallocGuard guard("noalias_compound_scalar_mixed");
            keisan::noalias(v) *= 1.5;
        }
        for (int x : v) {
            EXPECT_EQ(x, 4);
        }
        keisan::noalias(v) /= 0.9;
        for (int x : v) {
            EXPECT_EQ(x, 4);
        }
    }
    {
        std::vector<std::int32_t> vi32(17, 5);
        std::vector<std::int32_t> out_i32(17, 0);
        const std::vector<std::int32_t> base_i32 = vi32;
        vi32 += std::uint32_t{3};
        keisan::assign(out_i32, base_i32 + std::uint32_t{3});
        EXPECT_EQ(vi32, out_i32);
        for (std::int32_t x : vi32) {
            EXPECT_EQ(x, 8);
        }
    }
    {
        std::vector<std::int64_t> vi64(17, 10);
        std::vector<std::int64_t> out_i64(17, 0);
        const std::vector<std::int64_t> base_i64 = vi64;
        vi64 *= 1.5;
        keisan::assign(out_i64, base_i64 * 1.5);
        EXPECT_EQ(vi64, out_i64);
        for (std::int64_t x : vi64) {
            EXPECT_EQ(x, 15);
        }
    }
    {
        std::vector<std::int16_t> vi16(17, 3);
        std::vector<std::int16_t> out_i16(17, 0);
        const std::vector<std::int16_t> base_i16 = vi16;
        vi16 += 1.5;
        keisan::assign(out_i16, base_i16 + 1.5);
        EXPECT_EQ(vi16, out_i16);
        for (std::int16_t x : vi16) {
            EXPECT_EQ(x, 4);
        }
    }
    {
        const std::vector<std::complex<float>> base_cf(17, {1.0f, 2.0f});
        std::vector<std::complex<float>> v_cf = base_cf;
        v_cf *= 1.5;
        for (const auto& z : v_cf) {
            EXPECT_FLOAT_EQ(z.real(), 1.5f);
            EXPECT_FLOAT_EQ(z.imag(), 3.0f);
        }
        const std::complex<double> cd{0.5, -1.0};
        v_cf += cd;
        for (const auto& z : v_cf) {
            EXPECT_FLOAT_EQ(z.real(), 2.0f);
            EXPECT_FLOAT_EQ(z.imag(), 2.0f);
        }
        v_cf *= std::complex<double>{0.0, 1.0};
        for (const auto& z : v_cf) {
            EXPECT_FLOAT_EQ(z.real(), -2.0f);
            EXPECT_FLOAT_EQ(z.imag(), 2.0f);
        }
        // C++ std::complex<float> binary ops with double/complex<double> are not provided by libstdc++;
        // verify same-precision binary expr parity with compound assignment for complex<float> * float.
        std::vector<std::complex<float>> out_cf(17);
        keisan::assign(out_cf, base_cf * 1.5f);
        std::vector<std::complex<float>> v_cf_f = base_cf;
        v_cf_f *= 1.5f;
        for (std::size_t i = 0; i < v_cf_f.size(); ++i) {
            EXPECT_FLOAT_EQ(v_cf_f[i].real(), out_cf[i].real());
            EXPECT_FLOAT_EQ(v_cf_f[i].imag(), out_cf[i].imag());
        }
    }
}

TEST(CoreMathContract, OpsScalarLhs) {
    KEISAN_CONTRACT("core.ops.scalar_lhs");

    constexpr std::size_t kMaxN = 33;
    std::array<double, kMaxN> a{};
    std::array<double, kMaxN> out{};
    for (std::size_t i = 0; i < kMaxN; ++i) {
        a[i] = 0.25 * static_cast<double>(i + 1);
    }

    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7},
                          std::size_t{17}, std::size_t{33}}) {
        const std::span<const double> av(a.data(), n);
        std::span<double> ov(out.data(), n);
        {
            ZeroMallocGuard guard("scalar_lhs_add");
            ov <<= 2.5 + av;
        }
        expect_near_n(out, n, [&](std::size_t i) { return 2.5 + a[i]; }, 1e-12);
        {
            ZeroMallocGuard guard("scalar_lhs_sub");
            ov <<= 2.5 - av;
        }
        expect_near_n(out, n, [&](std::size_t i) { return 2.5 - a[i]; }, 1e-12);
        {
            ZeroMallocGuard guard("scalar_lhs_mul");
            ov <<= 2.5 * av;
        }
        expect_near_n(out, n, [&](std::size_t i) { return 2.5 * a[i]; }, 1e-12);
        {
            ZeroMallocGuard guard("scalar_lhs_div");
            ov <<= 2.5 / av;
        }
        expect_near_n(out, n, [&](std::size_t i) { return 2.5 / a[i]; }, 1e-12);
    }

    {
        std::array<int, 6> iv = {-3, -1, 0, 2, 5, 9};
        std::array<int, 6> iout{};
        std::array<double, 6> dout{};
        {
            ZeroMallocGuard guard("scalar_lhs_integral");
            iout <<= 3 * iv - 2;
            dout <<= 2.0 * iv + 0.5;
        }
        for (std::size_t i = 0; i < iv.size(); ++i) {
            EXPECT_EQ(iout[i], 3 * iv[i] - 2);
            EXPECT_DOUBLE_EQ(dout[i], 2.0 * static_cast<double>(iv[i]) + 0.5);
        }
    }
}

TEST(CoreMathContract, ValidationSizeMismatch) {
    KEISAN_CONTRACT("core.validation.size_mismatch");

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    std::array<double, 4> a = {1.0, 2.0, 3.0, 4.0};
    std::array<double, 3> b = {10.0, 20.0, 30.0};
    std::array<double, 4> out = {99.0, 99.0, 99.0, 99.0};
    const std::array<double, 4> sentinel = out;
    const std::span<const double> bv(b);

    EXPECT_THROW((void)(a + b), std::invalid_argument);
    EXPECT_THROW((void)(a - b), std::invalid_argument);
    EXPECT_THROW((void)(a * b), std::invalid_argument);
    EXPECT_THROW((void)(a / b), std::invalid_argument);
    EXPECT_THROW((void)keisan::fma(a, b, a), std::invalid_argument);
    EXPECT_THROW((void)keisan::clamp(a, b, 1.0), std::invalid_argument);
    EXPECT_THROW((void)keisan::min(a, b), std::invalid_argument);
    EXPECT_THROW((void)keisan::max(a, b), std::invalid_argument);

    EXPECT_THROW(keisan::assign_into(out.data(), out.size(), b), std::invalid_argument);
    EXPECT_EQ(out, sentinel);
    EXPECT_THROW((keisan::assign_fixed_extent<4>(out.data(), 4, b)), std::invalid_argument);
    EXPECT_EQ(out, sentinel);
    EXPECT_THROW(keisan::assign(std::span<double>(out), bv), std::invalid_argument);
    EXPECT_EQ(out, sentinel);
    EXPECT_THROW(keisan::assign_stream(std::span<double>(out), bv), std::invalid_argument);
    EXPECT_EQ(out, sentinel);
    EXPECT_THROW(keisan::assign_parallel(std::span<double>(out), bv), std::invalid_argument);
    EXPECT_EQ(out, sentinel);
    EXPECT_THROW((std::span<double>(out) <<= bv), std::invalid_argument);
    EXPECT_EQ(out, sentinel);

    EXPECT_THROW(out += bv, std::invalid_argument);
    EXPECT_EQ(out, sentinel);
    EXPECT_THROW(out -= bv, std::invalid_argument);
    EXPECT_EQ(out, sentinel);
    EXPECT_THROW(out *= bv, std::invalid_argument);
    EXPECT_EQ(out, sentinel);
    EXPECT_THROW(out /= bv, std::invalid_argument);
    EXPECT_EQ(out, sentinel);

    {
        StridedSpan<double> ss(out.data(), 2, 2);
        EXPECT_THROW(ss <<= bv, std::invalid_argument);
        EXPECT_EQ(out, sentinel);
        EXPECT_THROW(ss += bv, std::invalid_argument);
        EXPECT_EQ(out, sentinel);
        EXPECT_THROW(keisan::assign(ss, bv), std::invalid_argument);
        EXPECT_EQ(out, sentinel);
    }

    {
        std::vector<double> small(2, 7.0);
        small.reserve(2);
        EXPECT_THROW(keisan::assign_stream(small, bv), std::length_error);
        EXPECT_EQ(small.size(), 2u);
        EXPECT_DOUBLE_EQ(small[0], 7.0);
        EXPECT_DOUBLE_EQ(small[1], 7.0);
    }
#elif defined(KEISAN_NO_CHECKS)
    {
        std::array<double, 2> small_a = {1.0, 2.0};
        std::array<double, 4> big_b = {10.0, 20.0, 30.0, 40.0};
#if !defined(KEISAN_NO_EXCEPTIONS)
        // BinExpr checks operand size even under KEISAN_NO_CHECKS.
        EXPECT_THROW((void)(small_a + big_b), std::invalid_argument);
#endif
        (void)small_a;

        std::array<double, 4> out = {99.0, 99.0, 99.0, 99.0};
        // Under KEISAN_NO_CHECKS, assign_into skips KEISAN_CHECK_SIZE_EQ and uses src.size().
        keisan::assign_into(out.data(), 2, big_b);
        EXPECT_DOUBLE_EQ(out[0], 10.0);
        EXPECT_DOUBLE_EQ(out[1], 20.0);
        EXPECT_DOUBLE_EQ(out[2], 30.0);
        EXPECT_DOUBLE_EQ(out[3], 40.0);

        out = {99.0, 99.0, 99.0, 99.0};
        std::span<double> out_span(out.data(), 2);
        std::span<const double> big_span(big_b.data(), 4);
        out_span <<= big_span;
        EXPECT_DOUBLE_EQ(out[0], 10.0);
        EXPECT_DOUBLE_EQ(out[1], 20.0);
        EXPECT_DOUBLE_EQ(out[2], 99.0);
        EXPECT_DOUBLE_EQ(out[3], 99.0);

        std::array<double, 2> compound = {1.0, 2.0};
        std::span<double> compound_span(compound);
        compound_span += big_span;
        EXPECT_DOUBLE_EQ(compound[0], 11.0);
        EXPECT_DOUBLE_EQ(compound[1], 22.0);

        std::array<double, 4> strided_data = {1.0, 2.0, 3.0, 4.0};
        StridedSpan<double> strided(strided_data.data(), 2, 2);
        strided += big_span;
        EXPECT_DOUBLE_EQ(strided_data[0], 11.0);
        EXPECT_DOUBLE_EQ(strided_data[2], 23.0);
        EXPECT_DOUBLE_EQ(strided_data[1], 2.0);
    }
#else
    {
        std::array<double, 4> lhs = {1.0, 2.0, 3.0, 4.0};
        const std::array<double, 4> rhs = {5.0, 6.0, 7.0, 8.0};
        lhs += rhs;
        EXPECT_DOUBLE_EQ(lhs[0], 6.0);
        EXPECT_DOUBLE_EQ(lhs[3], 12.0);
        keisan::assign_into(lhs.data(), lhs.size(), rhs);
        EXPECT_DOUBLE_EQ(lhs[0], 5.0);
        EXPECT_DOUBLE_EQ(lhs[3], 8.0);
    }
#endif
}

TEST(CoreMathContract, AssignCapacityAndArrayTwoArg) {
    KEISAN_CONTRACT("core.validation.size_mismatch");

#if !defined(KEISAN_NO_EXCEPTIONS)
    {
        const std::vector<double> src = {1.0, 2.0, 3.0, 4.0, 5.0};
        WorkspaceArena arena(256);

        auto expect_cap_err = [&](auto&& fn, const char* expected_cap) {
            bool caught = false;
            try {
                fn();
            } catch (const std::length_error& e) {
                caught = true;
                const char* msg = e.what();
                EXPECT_NE(std::strstr(msg, expected_cap), nullptr) << msg;
                EXPECT_NE(std::strstr(msg, "5"), nullptr) << msg;
                EXPECT_NE(std::strstr(msg, "reserve"), nullptr) << msg;
                EXPECT_NE(std::strstr(msg, "capacity"), nullptr) << msg;
                EXPECT_NE(std::strstr(msg, "size"), nullptr) << msg;
            }
            EXPECT_TRUE(caught);
        };

        {
            std::vector<double> empty_dst;
            expect_cap_err([&]() { empty_dst <<= src; }, "0");
            expect_cap_err([&]() { keisan::assign(empty_dst, src); }, "0");
            expect_cap_err([&]() { keisan::assign(empty_dst, src, arena); }, "0");
            expect_cap_err([&]() { keisan::noalias(empty_dst) <<= src; }, "0");
            expect_cap_err([&]() { keisan::assign_stream(empty_dst, src); }, "0");
#if defined(KEISAN_STRICT_ZERO_MALLOC)
            expect_cap_err([&]() { keisan::assign_parallel(empty_dst, src); }, "0");
#endif
            EXPECT_EQ(empty_dst.size(), 0u);
        }
        {
            std::vector<double> small_dst;
            small_dst.reserve(2);
            const std::size_t cap = small_dst.capacity();
            char cap_str[32]{};
            std::snprintf(cap_str, sizeof(cap_str), "%zu", cap);
            expect_cap_err([&]() { small_dst <<= src; }, cap_str);
            expect_cap_err([&]() { keisan::assign(small_dst, src); }, cap_str);
            expect_cap_err([&]() { keisan::assign(small_dst, src, arena); }, cap_str);
            expect_cap_err([&]() { keisan::noalias(small_dst) <<= src; }, cap_str);
            expect_cap_err([&]() { keisan::assign_stream(small_dst, src); }, cap_str);
#if defined(KEISAN_STRICT_ZERO_MALLOC)
            expect_cap_err([&]() { keisan::assign_parallel(small_dst, src); }, cap_str);
#endif
            EXPECT_EQ(small_dst.size(), 0u);
            EXPECT_EQ(small_dst.capacity(), cap);
        }
    }
#endif

    {
        const std::array<double, 5> src5 = {1.0, 2.0, 3.0, 4.0, 5.0};
        const std::array<double, 8> src8 = {2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0};
        std::vector<double> out;
        out.reserve(8);
        const std::size_t cap = out.capacity();
        {
            ZeroMallocGuard guard("prereserved_assign_and_shift");
            keisan::assign(out, 2.0 * src5);
            EXPECT_EQ(out.size(), 5u);
            EXPECT_EQ(out.capacity(), cap);
            out <<= src8 + 1.0;
            EXPECT_EQ(out.size(), 8u);
            EXPECT_EQ(out.capacity(), cap);
        }
        for (std::size_t i = 0; i < 8; ++i) {
            EXPECT_DOUBLE_EQ(out[i], src8[i] + 1.0);
        }
    }

    {
        std::array<double, 4> a = {1.0, 2.0, 3.0, 4.0};
        const std::array<double, 4> b = {10.0, 20.0, 30.0, 40.0};
        std::array<double, 4> out{};
        {
            ZeroMallocGuard guard("assign_array_two_arg_disjoint");
            keisan::assign(out, a + b);
        }
        EXPECT_DOUBLE_EQ(out[0], 11.0);
        EXPECT_DOUBLE_EQ(out[3], 44.0);

        {
            ZeroMallocGuard guard("assign_array_two_arg_exact_overlap");
            keisan::assign(a, 2.0 * a + 1.0);
        }
        EXPECT_DOUBLE_EQ(a[0], 3.0);
        EXPECT_DOUBLE_EQ(a[1], 5.0);
        EXPECT_DOUBLE_EQ(a[2], 7.0);
        EXPECT_DOUBLE_EQ(a[3], 9.0);

        {
            ZeroMallocGuard guard("assign_array_two_arg_self");
            keisan::assign(a, a);
        }
        EXPECT_DOUBLE_EQ(a[0], 3.0);
        EXPECT_DOUBLE_EQ(a[3], 9.0);

        // Partial overlap cannot be formed legally on a standalone std::array<double, 4>&;
        // exercise the same assign_fixed_extent<4> kernel via std::span<double, 4>.
        std::array<double, 6> buf = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0};
        std::span<double, 4> dst_view(buf.data() + 1, 4);
        std::span<const double> src_view(buf.data(), 4);
        {
            ZeroMallocGuard guard("assign_fixed_extent_partial_overlap");
            keisan::assign(dst_view, src_view);
        }
        EXPECT_DOUBLE_EQ(buf[0], 1.0);
        EXPECT_DOUBLE_EQ(buf[1], 1.0);
        EXPECT_DOUBLE_EQ(buf[2], 2.0);
        EXPECT_DOUBLE_EQ(buf[3], 3.0);
        EXPECT_DOUBLE_EQ(buf[4], 4.0);
        EXPECT_DOUBLE_EQ(buf[5], 6.0);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
        const std::array<double, 3> wrong = {1.0, 2.0, 3.0};
        EXPECT_THROW(keisan::assign(out, wrong), std::invalid_argument);
#endif
    }
}

TEST(CoreMathContract, ExpressionValueCategoryMatrix) {
    KEISAN_CONTRACT("core.expression.rvalue_recycle");

    using VecD = std::vector<double>;
    using VecF = std::vector<float>;
    using VecI = std::vector<int>;

    using LL = decltype(std::declval<VecD&>() + std::declval<VecD&>());
    using RL = decltype(std::declval<VecD&&>() + std::declval<VecD&>());
    using LR = decltype(std::declval<VecD&>() + std::declval<VecD&&>());
    using RR = decltype(std::declval<VecD&&>() + std::declval<VecD&&>());
    using MixedRL = decltype(std::declval<VecF&&>() + std::declval<VecD&>());
    using MixedFS = decltype(std::declval<VecF&&>() + std::declval<double>());
    using MixedIS = decltype(std::declval<VecI&&>() + std::declval<double>());
    using SameDS = decltype(std::declval<VecD&&>() + std::declval<int>());

    static_assert(VectorExpression<LL> && !std::is_same_v<std::remove_cvref_t<LL>, VecD>);
    static_assert(std::is_same_v<RL, VecD>);
    static_assert(std::is_same_v<LR, VecD>);
    static_assert(std::is_same_v<RR, VecD>);
    static_assert(VectorExpression<MixedRL> && !std::is_same_v<std::remove_cvref_t<MixedRL>, VecF> &&
                  !std::is_same_v<std::remove_cvref_t<MixedRL>, VecD>);
    static_assert(VectorExpression<MixedFS> && !std::is_same_v<std::remove_cvref_t<MixedFS>, VecF>);
    static_assert(VectorExpression<MixedIS> && !std::is_same_v<std::remove_cvref_t<MixedIS>, VecI>);
    static_assert(std::is_same_v<SameDS, VecD>);

    const std::size_t n = 17;
    auto make_vec = [&]() {
        VecD v(n);
        for (std::size_t i = 0; i < n; ++i) {
            v[i] = static_cast<double>(i + 1);
        }
        return v;
    };
    VecD b(n);
    VecD c(n);
    for (std::size_t i = 0; i < n; ++i) {
        b[i] = 0.5 * static_cast<double>(i + 2);
        c[i] = 1.25 - 0.1 * static_cast<double>(i);
    }
    VecD out;
    out.reserve(n);
    out <<= make_vec() + b * c;
    ASSERT_EQ(out.size(), n);
    for (std::size_t i = 0; i < n; ++i) {
        const double expected = static_cast<double>(i + 1) + b[i] * c[i];
        EXPECT_DOUBLE_EQ(out[i], expected);
    }
}

TEST(CoreMathContract, MathAbsSignbit) {
    KEISAN_CONTRACT("math.elementwise.abs_signbit");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const double denorm = std::numeric_limits<double>::denorm_min();
    const std::array<double, 12> values = {
        0.0, -0.0, 1.0, -1.0, inf, -inf, nan, -nan,
        denorm, -denorm, std::numeric_limits<double>::max(),
        -std::numeric_limits<double>::max()
    };
    std::array<double, 12> magnitudes{};
    {
        ZeroMallocGuard guard("math_abs_special");
        magnitudes <<= abs(values);
    }
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (std::isnan(values[i])) {
            EXPECT_TRUE(std::isnan(magnitudes[i]));
        } else {
            EXPECT_DOUBLE_EQ(magnitudes[i], std::fabs(values[i]));
            EXPECT_FALSE(std::signbit(magnitudes[i]));
        }
    }

    const std::array<double, 6> mags = {3.0, -3.0, 0.0, 0.0, inf, 2.5};
    const std::array<double, 6> signs = {-1.0, 1.0, -1.0, 1.0, -1.0, -0.0};
    std::array<double, 6> copied{};
    {
        ZeroMallocGuard guard("math_copysign_special");
        copied <<= copysign(mags, signs);
    }
    for (std::size_t i = 0; i < mags.size(); ++i) {
        const double expected = std::copysign(mags[i], signs[i]);
        EXPECT_EQ(std::signbit(copied[i]), std::signbit(expected));
        EXPECT_DOUBLE_EQ(copied[i], expected);
    }

    const std::array<std::complex<double>, 4> z = {{
        {3.0, 4.0}, {-5.0, 12.0}, {0.0, -7.0}, {0.0, 0.0}
    }};
    std::array<double, 4> z_abs{};
    {
        ZeroMallocGuard guard("math_complex_abs");
        z_abs <<= abs(z);
    }
    expect_near_n(z_abs, 4, [&](std::size_t i) { return std::abs(z[i]); }, 1e-12);

    std::array<double, 4> conj_check{};
    const std::span<const double> first4(values.data(), 4);
    {
        ZeroMallocGuard guard("math_real_conj_identity");
        conj_check <<= keisan::conj(first4);
    }
    expect_near_n(conj_check, 4, [&](std::size_t i) { return values[i]; }, 0.0);

    // Regression (ksimd BUG-2): abs(-qNaN) must clear sign bit without FE_INVALID.
    {
        const double neg_qnan = -std::numeric_limits<double>::quiet_NaN();
        std::array<double, 4> nan_in{neg_qnan, -0.0, -1.5, 2.0};
        std::array<double, 4> nan_out{};
        std::feclearexcept(FE_ALL_EXCEPT);
        nan_out <<= keisan::abs(nan_in);
        const int raised = std::fetestexcept(FE_INVALID);
        EXPECT_TRUE(std::isnan(nan_out[0]));
        EXPECT_FALSE(std::signbit(nan_out[0]));
        EXPECT_EQ(raised, 0);
        EXPECT_FALSE(std::signbit(nan_out[1]));
    }

    // Regression (ksimd BUG-1): FMA single-rounding preserves cancellation residue
    // on FMA-capable / scalar-std::fma backends; unfused SSE2 fallback rounds twice.
    {
        constexpr double x = 1.0 + 0x1p-27;
        constexpr double y = 1.0 - 0x1p-27;
        std::array<double, 4> fa{x, x, x, x};
        std::array<double, 4> fb{y, y, y, y};
        std::array<double, 4> fc{-1.0, -1.0, -1.0, -1.0};
        std::array<double, 4> fout{};
        fout <<= keisan::fma(fa, fb, fc);
#if defined(__FMA__) || defined(__AVX512F__) || defined(KEISAN_HAS_NEON) || defined(KEISAN_NO_INTRINSICS)
        const double ref = std::fma(x, y, -1.0);
        EXPECT_DOUBLE_EQ(fout[0], ref);
        EXPECT_NE(fout[0], 0.0);
#else
        EXPECT_TRUE(fout[0] == std::fma(x, y, -1.0) || fout[0] == x * y + (-1.0));
#endif
    }
}

TEST(CoreMathContract, MathBoundarySizes) {
    KEISAN_CONTRACT("math.elementwise.boundary_sizes");

    constexpr std::size_t kMaxN = 65;
    const std::size_t sizes[] = {
        0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65
    };
    std::array<double, kMaxN> x{};
    std::array<double, kMaxN> y{};
    std::array<double, kMaxN> out{};
    for (std::size_t i = 0; i < kMaxN; ++i) {
        x[i] = 0.1 + 0.05 * static_cast<double>((i * 7) % 23);
        y[i] = -1.0 + 0.1 * static_cast<double>((i * 5) % 19);
    }

    for (std::size_t n : sizes) {
        const std::span<const double> xv(x.data(), n);
        const std::span<const double> yv(y.data(), n);
        std::span<double> ov(out.data(), n);

        {
            ZeroMallocGuard guard("boundary_abs");
            ov <<= abs(yv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::fabs(y[i]); }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_sqrt");
            ov <<= sqrt(xv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::sqrt(x[i]); }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_exp_log");
            ov <<= exp(yv * 0.5);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::exp(y[i] * 0.5); }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_log");
            ov <<= log(xv);
        }
        expect_near_n(out, n, [&](std::size_t i) { return std::log(x[i]); }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_fma");
            ov <<= keisan::fma(xv, yv, xv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::fma(x[i], y[i], x[i]);
        }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_clamp");
            ov <<= keisan::clamp(yv, -0.5, 0.5);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return y[i] < -0.5 ? -0.5 : (y[i] > 0.5 ? 0.5 : y[i]);
        }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_min_max");
            ov <<= keisan::min(xv, yv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return x[i] < y[i] ? x[i] : y[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_max");
            ov <<= keisan::max(xv, yv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return x[i] > y[i] ? x[i] : y[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_copysign");
            ov <<= copysign(xv, yv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::copysign(x[i], y[i]);
        }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_atan2");
            ov <<= atan2(yv, xv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::atan2(y[i], x[i]);
        }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_pow");
            ov <<= pow(xv, 1.5);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::pow(x[i], 1.5);
        }, 1e-12);

        {
            ZeroMallocGuard guard("boundary_trig_hyperbolic");
            ov <<= tanh(yv) + sin(yv) + cos(yv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return std::tanh(y[i]) + std::sin(y[i]) + std::cos(y[i]);
        }, 1e-12);
    }
}

TEST(CoreMathContract, MathIntegral) {
    KEISAN_CONTRACT("math.elementwise.integral");

    const std::array<int, 8> a = {
        std::numeric_limits<int>::min(), -42, -7, -1, 0, 1, 17, 12345
    };
    const std::array<unsigned, 8> u = {0u, 1u, 7u, 15u, 255u, 1024u, 65535u, 1000000u};
    const std::array<int, 8> b = {2, 3, -2, 5, 0, -4, 1, 6};
    std::array<int, 8> ai{};
    std::array<unsigned, 8> au{};
    std::array<double, 8> ad{};

    {
        ZeroMallocGuard guard("integral_abs");
        ai <<= abs(a);
        au <<= abs(u);
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] == std::numeric_limits<int>::min()) {
            EXPECT_EQ(static_cast<unsigned>(ai[i]), 2147483648u);
        } else {
            EXPECT_EQ(ai[i], a[i] < 0 ? -a[i] : a[i]);
        }
        EXPECT_EQ(au[i], u[i]);
    }

    {
        ZeroMallocGuard guard("integral_min_max_clamp");
        ai <<= min(a, 0) + max(a, 10);
        std::array<int, 8> clamped{};
        clamped <<= clamp(a, -7, 7);
        for (std::size_t i = 0; i < a.size(); ++i) {
            const int expected_min = a[i] < 0 ? a[i] : 0;
            const int expected_max = a[i] > 10 ? a[i] : 10;
            EXPECT_EQ(ai[i], static_cast<int>(
                static_cast<unsigned>(expected_min) + static_cast<unsigned>(expected_max)
            ));
            const int expected_clamp = a[i] < -7 ? -7 : (a[i] > 7 ? 7 : a[i]);
            EXPECT_EQ(clamped[i], expected_clamp);
        }
    }

    {
        ZeroMallocGuard guard("integral_fma");
        const std::array<int, 8> small_a = {1, 2, 3, 4, 5, 6, 7, 8};
        std::array<int, 8> f{};
        f <<= fma(small_a, b, small_a);
        for (std::size_t i = 0; i < small_a.size(); ++i) {
            EXPECT_EQ(f[i], small_a[i] * b[i] + small_a[i]);
        }
    }

    {
        ZeroMallocGuard guard("integral_promotions");
        ad <<= sqrt(u);
        std::array<double, 8> exp_out{};
        exp_out <<= exp(a * 0 + 0);
        std::array<int, 8> div_out{};
        div_out <<= a / 2;
        for (std::size_t i = 0; i < a.size(); ++i) {
            EXPECT_DOUBLE_EQ(ad[i], std::sqrt(static_cast<double>(u[i])));
            EXPECT_DOUBLE_EQ(exp_out[i], 1.0);
            if (a[i] == std::numeric_limits<int>::min()) {
                EXPECT_EQ(div_out[i], std::numeric_limits<int>::min() / 2);
            } else {
                EXPECT_EQ(div_out[i], a[i] / 2);
            }
        }
    }

    {
        ZeroMallocGuard guard("integral_mixed");
        std::array<long long, 4> big = {
            std::numeric_limits<long long>::min(), -9LL, 5LL, 10000000000LL
        };
        std::array<long long, 4> big_abs{};
        big_abs <<= abs(big);
        EXPECT_EQ(static_cast<unsigned long long>(big_abs[0]), 9223372036854775808ULL);
        EXPECT_EQ(big_abs[1], 9LL);
        EXPECT_EQ(big_abs[2], 5LL);
        EXPECT_EQ(big_abs[3], 10000000000LL);
        (void)b;
    }
}

TEST(CoreMathContract, MathElementwiseReference) {
    KEISAN_CONTRACT("math.elementwise.reference");

    check_math_elementwise_reference<double>();
    check_math_elementwise_reference<float>();
}

TEST(CoreMathContract, MathFmaReference) {
    KEISAN_CONTRACT("math.fma.reference");

    check_fma_reference<double>();
    check_fma_reference<float>();

    {
        std::array<double, 5> av{};
        av.fill(2.0);
        std::array<double, 5> out{};
        const double a = 2.0;
        const double b = -3.0;
        const double c = 4.0;
        {
            ZeroMallocGuard guard("fma_scalar_all");
            assign_into(out.data(), out.size(), keisan::fma(av, b, c));
        }
        for (double v : out) {
            EXPECT_DOUBLE_EQ(v, std::fma(a, b, c));
        }
    }

    {
        std::array<double, 4> a = {1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> b = {0.5, -1.0, 2.0, 3.0};
        std::array<double, 4> c = {10.0, 20.0, 30.0, 40.0};
        std::array<double, 4> out{};
        {
            ZeroMallocGuard guard("fma_exact_small");
            out <<= fma(a, b, c);
        }
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_DOUBLE_EQ(out[i], std::fma(a[i], b[i], c[i]));
        }
    }
}

TEST(CoreMathContract, MathFmaRoundoffBound) {
    KEISAN_CONTRACT("math.fma.roundoff_bound");

    {
        constexpr double delta = 0x1p-30;
        const std::array<double, 4> a = {
            1.0 + delta, 1.0 + delta, -1.0 - delta, 1.5 + delta
        };
        const std::array<double, 4> b = {
            1.0 - delta, 1.0 - delta, 1.0 - delta, 1.0 - delta
        };
        const std::array<double, 4> c = {
            -1.0, -1.0, 1.0, -1.5
        };
        std::array<double, 4> out{};
        {
            ZeroMallocGuard guard("fma_roundoff_cancellation");
            out <<= fma(a, b, c);
        }
#if defined(__FMA__) || defined(__AVX512F__) || defined(KEISAN_HAS_NEON) || defined(KEISAN_NO_INTRINSICS)
        for (std::size_t i = 0; i < 4; ++i) {
            const double expected = std::fma(a[i], b[i], c[i]);
            EXPECT_DOUBLE_EQ(out[i], expected);
        }
        volatile double unfused = a[0] * b[0];
        EXPECT_DOUBLE_EQ(unfused - 1.0, 0.0);
        EXPECT_NE(out[0], 0.0);
        EXPECT_NEAR(out[0], -0x1p-60, 1e-30);
#else
        for (std::size_t i = 0; i < 4; ++i) {
            EXPECT_TRUE(out[i] == std::fma(a[i], b[i], c[i]) || out[i] == a[i] * b[i] + c[i]);
        }
#endif
    }

    {
        constexpr std::size_t kMaxN = 65;
        std::array<double, kMaxN> a{};
        std::array<double, kMaxN> b{};
        std::array<double, kMaxN> c{};
        std::array<double, kMaxN> out{};
        keisan_test::Rng rng(keisan_test::kDefaultSeed + 61);
        rng.fill_uniform(std::span<double>(a), -4.0, 4.0);
        rng.fill_uniform(std::span<double>(b), -4.0, 4.0);
        rng.fill_uniform(std::span<double>(c), -4.0, 4.0);
        {
            ZeroMallocGuard guard("fma_roundoff_seeded_double");
            out <<= fma(a, b, c);
        }
        const long double eps = static_cast<long double>(std::numeric_limits<double>::epsilon());
        for (std::size_t i = 0; i < kMaxN; ++i) {
            const long double ref = static_cast<long double>(a[i]) *
                                    static_cast<long double>(b[i]) +
                                    static_cast<long double>(c[i]);
            const long double err = std::fabs(static_cast<long double>(out[i]) - ref);
            const long double scale = std::fabs(static_cast<long double>(a[i]) * b[i]) +
                                      std::fabs(static_cast<long double>(c[i]));
            EXPECT_LE(err, 4.0L * eps * scale + static_cast<long double>(std::numeric_limits<double>::denorm_min()));
            EXPECT_DOUBLE_EQ(out[i], std::fma(a[i], b[i], c[i]));
        }
    }

    {
        constexpr std::size_t kMaxN = 33;
        std::array<float, kMaxN> a{};
        std::array<float, kMaxN> b{};
        std::array<float, kMaxN> c{};
        std::array<float, kMaxN> out{};
        keisan_test::Rng rng(keisan_test::kDefaultSeed + 62);
        rng.fill_uniform(std::span<float>(a), -4.0f, 4.0f);
        rng.fill_uniform(std::span<float>(b), -4.0f, 4.0f);
        rng.fill_uniform(std::span<float>(c), -4.0f, 4.0f);
        {
            ZeroMallocGuard guard("fma_roundoff_seeded_float");
            out <<= fma(a, b, c);
        }
        const long double eps = static_cast<long double>(std::numeric_limits<float>::epsilon());
        for (std::size_t i = 0; i < kMaxN; ++i) {
            const long double ref = static_cast<long double>(a[i]) *
                                    static_cast<long double>(b[i]) +
                                    static_cast<long double>(c[i]);
            const long double err = std::fabs(static_cast<long double>(out[i]) - ref);
            const long double scale = std::fabs(static_cast<long double>(a[i]) * b[i]) +
                                      std::fabs(static_cast<long double>(c[i]));
            EXPECT_LE(err, 4.0L * eps * scale + static_cast<long double>(std::numeric_limits<float>::denorm_min()));
            EXPECT_FLOAT_EQ(out[i], std::fma(a[i], b[i], c[i]));
        }
    }
}

TEST(CoreMathContract, MathLimitersClampMinMax) {
    KEISAN_CONTRACT("math.limiters.clamp_min_max");

    constexpr std::size_t kMaxN = 33;
    std::array<double, kMaxN> v{};
    std::array<double, kMaxN> lo{};
    std::array<double, kMaxN> hi{};
    std::array<double, kMaxN> out{};
    for (std::size_t i = 0; i < kMaxN; ++i) {
        v[i] = -2.0 + 0.125 * static_cast<double>(i);
        lo[i] = -0.75 + 0.025 * static_cast<double>(i);
        hi[i] = 0.5 + 0.025 * static_cast<double>(i);
    }
    for (std::size_t n : {std::size_t{0}, std::size_t{1}, std::size_t{7},
                          std::size_t{16}, std::size_t{33}}) {
        const std::span<const double> vv(v.data(), n);
        const std::span<const double> lv(lo.data(), n);
        const std::span<const double> hv(hi.data(), n);
        std::span<double> ov(out.data(), n);
        {
            ZeroMallocGuard guard("limiters_scalar_bounds");
            ov <<= clamp(vv, -0.5, 0.5);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            const double value = v[i];
            return value < -0.5 ? -0.5 : (value > 0.5 ? 0.5 : value);
        }, 1e-12);

        {
            ZeroMallocGuard guard("limiters_vector_bounds");
            ov <<= keisan::clamp(vv, lv, hv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            const double value = v[i];
            return value < lo[i] ? lo[i] : (value > hi[i] ? hi[i] : value);
        }, 1e-12);

        {
            ZeroMallocGuard guard("limiters_min_vector");
            ov <<= keisan::min(vv, lv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return v[i] < lo[i] ? v[i] : lo[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("limiters_max_vector");
            ov <<= keisan::max(vv, hv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return v[i] > hi[i] ? v[i] : hi[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("limiters_min_scalar_lhs");
            ov <<= min(-0.25, vv);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return -0.25 < v[i] ? -0.25 : v[i];
        }, 1e-12);

        {
            ZeroMallocGuard guard("limiters_max_scalar_rhs");
            ov <<= max(vv, 0.25);
        }
        expect_near_n(out, n, [&](std::size_t i) {
            return v[i] > 0.25 ? v[i] : 0.25;
        }, 1e-12);
    }

    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        const std::array<double, 8> special = {
            nan, -inf, inf, -0.5, 0.5, -0.6, 0.6, 0.0
        };
        std::array<double, 8> clamped{};
        {
            ZeroMallocGuard guard("limiters_special");
            clamped <<= clamp(special, -0.5, 0.5);
        }
        EXPECT_TRUE(std::isnan(clamped[0]));
        EXPECT_DOUBLE_EQ(clamped[1], -0.5);
        EXPECT_DOUBLE_EQ(clamped[2], 0.5);
        EXPECT_DOUBLE_EQ(clamped[3], -0.5);
        EXPECT_DOUBLE_EQ(clamped[4], 0.5);
        EXPECT_DOUBLE_EQ(clamped[5], -0.5);
        EXPECT_DOUBLE_EQ(clamped[6], 0.5);
        EXPECT_DOUBLE_EQ(clamped[7], 0.0);
    }

    {
        const std::array<int, 7> iv = {-10, -2, 0, 2, 5, 10, 42};
        std::array<int, 7> out_i{};
        {
            ZeroMallocGuard guard("limiters_integral");
            out_i <<= clamp(iv, -2, 5);
        }
        const std::array<int, 7> expected = {-2, -2, 0, 2, 5, 5, 5};
        EXPECT_EQ(out_i, expected);
    }
}

TEST(CoreMathContract, ExamplesOdeAccuracy) {
    KEISAN_CONTRACT("examples.ode.accuracy");

    constexpr std::size_t M = 16;
    std::array<double, M> lambda{};
    for (std::size_t i = 0; i < M; ++i) {
        lambda[i] = 0.5 + 0.1 * static_cast<double>(i);
    }

    auto run_rk4 = [&](std::size_t steps) -> double {
        const double dt = 1.0 / static_cast<double>(steps);
        std::array<double, M> y{};
        y.fill(1.0);
        std::array<double, M> k1{};
        std::array<double, M> k2{};
        std::array<double, M> k3{};
        std::array<double, M> k4{};
        std::array<double, M> tmp{};
        for (std::size_t step = 0; step < steps; ++step) {
            ZeroMallocGuard guard("ode_rk4_step");
            assign_into(k1.data(), M, -lambda * y);
            assign_into(tmp.data(), M, y + (0.5 * dt) * k1);
            assign_into(k2.data(), M, -lambda * tmp);
            assign_into(tmp.data(), M, y + (0.5 * dt) * k2);
            assign_into(k3.data(), M, -lambda * tmp);
            assign_into(tmp.data(), M, y + dt * k3);
            assign_into(k4.data(), M, -lambda * tmp);
            y += (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }

        double norm_ref_sq = 0.0;
        double sum_ref = 0.0;
        double max_err = 0.0;
        for (std::size_t i = 0; i < M; ++i) {
            const double exact = std::exp(-lambda[i]);
            max_err = std::max(max_err, std::abs(y[i] - exact));
            norm_ref_sq += y[i] * y[i];
            sum_ref += y[i];
        }
        EXPECT_TRUE(keisan_test::approx_equal(
            keisan::norm(y), std::sqrt(norm_ref_sq), 1e-12, 1e-12
        ));
        EXPECT_TRUE(keisan_test::approx_equal(
            keisan::sum(y), sum_ref, 1e-12, 1e-12
        ));
        return max_err;
    };

    const double err_10 = run_rk4(10);
    const double err_20 = run_rk4(20);
    const double err_40 = run_rk4(40);
    const double order_1 = std::log2(err_10 / err_20);
    const double order_2 = std::log2(err_20 / err_40);
    EXPECT_GT(order_1, 3.9);
    EXPECT_GT(order_2, 3.95);

    {
        constexpr std::size_t Q = 4;
        const double x0 = std::sqrt(3.0 / 7.0 - (2.0 / 7.0) * std::sqrt(6.0 / 5.0));
        const double x1 = std::sqrt(3.0 / 7.0 + (2.0 / 7.0) * std::sqrt(6.0 / 5.0));
        const double w0 = (18.0 + std::sqrt(30.0)) / 36.0;
        const double w1 = (18.0 - std::sqrt(30.0)) / 36.0;
        const std::array<double, Q> nodes = {-x1, -x0, x0, x1};
        const std::array<double, Q> weights = {w1, w0, w0, w1};

        std::array<double, Q * Q * Q> f{};
        std::array<double, Q * Q * Q> w{};
        for (std::size_t kz = 0; kz < Q; ++kz) {
            for (std::size_t jy = 0; jy < Q; ++jy) {
                for (std::size_t ix = 0; ix < Q; ++ix) {
                    const double xv = nodes[ix];
                    const double yv = nodes[jy];
                    const double zv = nodes[kz];
                    const std::size_t idx = ix + Q * (jy + Q * kz);
                    f[idx] = std::pow(xv, 6) +
                             std::pow(yv, 4) * (zv * zv) +
                             3.0 * (xv * xv) * (yv * yv) * (zv * zv);
                    w[idx] = weights[ix] * weights[jy] * weights[kz];
                }
            }
        }
        double num_integral = 0.0;
        {
            ZeroMallocGuard guard("ode_quadrature_dot");
            num_integral = dot(f, w);
        }
        const double exact_integral = 8.0 / 7.0 + 8.0 / 15.0 + 8.0 / 9.0;
        EXPECT_TRUE(keisan_test::approx_equal(
            num_integral, exact_integral, 1e-13, 1e-13
        ));
    }
}

TEST(CoreMathContract, ApiConfigNoChecks) {
    KEISAN_CONTRACT("api.config.no_checks");

#if defined(KEISAN_NO_CHECKS)
    {
        std::array<double, 2> buffer = {1.0, 2.0};
        StridedSpan<double> unchecked(buffer.data(), 2, 0);
        EXPECT_EQ(unchecked.size(), 2u);
        EXPECT_EQ(unchecked.stride(), 0u);

        std::array<double, 2> small = {1.0, 2.0};
        std::array<double, 4> large = {10.0, 20.0, 30.0, 40.0};
#if !defined(KEISAN_NO_EXCEPTIONS)
        // BinExpr checks operand size even under KEISAN_NO_CHECKS.
        EXPECT_THROW((void)(small + large), std::invalid_argument);
#endif
        (void)small;

        std::array<double, 4> dst = {9.0, 9.0, 9.0, 9.0};
        // Under KEISAN_NO_CHECKS, assign_into skips KEISAN_CHECK_SIZE_EQ and uses src.size().
        keisan::assign_into(dst.data(), 2, large);
        EXPECT_DOUBLE_EQ(dst[0], 10.0);
        EXPECT_DOUBLE_EQ(dst[1], 20.0);
        EXPECT_DOUBLE_EQ(dst[2], 30.0);
        EXPECT_DOUBLE_EQ(dst[3], 40.0);

        dst = {9.0, 9.0, 9.0, 9.0};
        std::span<double> dst_span(dst.data(), 2);
        std::span<const double> large_span(large.data(), 4);
        dst_span <<= large_span;
        EXPECT_DOUBLE_EQ(dst[0], 10.0);
        EXPECT_DOUBLE_EQ(dst[1], 20.0);
        EXPECT_DOUBLE_EQ(dst[2], 9.0);
        dst_span += large_span;
        EXPECT_DOUBLE_EQ(dst[0], 20.0);
        EXPECT_DOUBLE_EQ(dst[1], 40.0);
    }
#else
    {
        std::array<double, 4> a = {1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> b = {5.0, 6.0, 7.0, 8.0};
        std::array<double, 4> out{};
        {
            ZeroMallocGuard guard("config_checks_default_valid");
            out <<= a + b;
        }
        EXPECT_DOUBLE_EQ(out[0], 6.0);
        EXPECT_DOUBLE_EQ(out[3], 12.0);
    }
#if !defined(KEISAN_NO_EXCEPTIONS)
    {
        std::array<double, 2> buffer = {1.0, 2.0};
        EXPECT_THROW(
            (StridedSpan<double>(buffer.data(), 2, 0)),
            std::invalid_argument
        );
        std::array<double, 2> small = {1.0, 2.0};
        std::array<double, 4> large = {10.0, 20.0, 30.0, 40.0};
        EXPECT_THROW((void)(small + large), std::invalid_argument);
        std::array<double, 4> dst = {9.0, 9.0, 9.0, 9.0};
        EXPECT_THROW(keisan::assign_into(dst.data(), 2, large), std::invalid_argument);
        EXPECT_DOUBLE_EQ(dst[0], 9.0);
        EXPECT_DOUBLE_EQ(dst[3], 9.0);
    }
#endif
#endif
}

#if defined(KEISAN_NO_EXCEPTIONS) && !defined(KEISAN_NO_CHECKS) && !defined(__SANITIZE_THREAD__)
namespace {
void trigger_no_exceptions_abort() {
    std::array<double, 2> buf{1.0, 2.0};
    StridedSpan<double> bad(buf.data(), 2, 0);
    (void)bad;
}
} // namespace
#endif

TEST(CoreMathContract, ApiConfigNoExceptions) {
    KEISAN_CONTRACT("api.config.no_exceptions");

#if defined(KEISAN_NO_EXCEPTIONS)
    static_assert(noexcept(std::declval<aligned_allocator<double, 64>&>().deallocate(
        static_cast<double*>(nullptr), 0
    )));
    static_assert(noexcept(simd::is_aligned<64>(nullptr)));
    std::array<double, 4> a = {1.0, 2.0, 3.0, 4.0};
    std::array<double, 4> b = {5.0, 6.0, 7.0, 8.0};
    std::array<double, 4> out{};
    {
        ZeroMallocGuard guard("no_exceptions_valid_paths");
        out <<= a + b;
    }
    EXPECT_DOUBLE_EQ(out[0], 6.0);
    EXPECT_DOUBLE_EQ(out[3], 12.0);
#if !defined(KEISAN_NO_CHECKS) && !defined(__SANITIZE_THREAD__)
    // Verify KEISAN_THROW_OR_ABORT terminates with SIGABRT under KEISAN_NO_EXCEPTIONS.
    KEISAN_EXPECT_ABORT(trigger_no_exceptions_abort());
#endif
#else
    {
        std::array<double, 4> a = {1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> b = {5.0, 6.0, 7.0, 8.0};
        std::array<double, 4> out{};
        {
            ZeroMallocGuard guard("exceptions_enabled_valid_paths");
            out <<= a + b;
        }
        EXPECT_DOUBLE_EQ(out[0], 6.0);
        EXPECT_DOUBLE_EQ(out[3], 12.0);
    }
#if !defined(KEISAN_NO_CHECKS)
    {
        std::array<double, 2> small = {1.0, 2.0};
        std::array<double, 4> large = {10.0, 20.0, 30.0, 40.0};
        EXPECT_THROW((void)(small + large), std::invalid_argument);
        std::array<double, 4> dst = {9.0, 9.0, 9.0, 9.0};
        EXPECT_THROW(keisan::assign_into(dst.data(), 2, large), std::invalid_argument);
        EXPECT_DOUBLE_EQ(dst[0], 9.0);
        EXPECT_DOUBLE_EQ(dst[3], 9.0);
    }
#endif
#endif
}
