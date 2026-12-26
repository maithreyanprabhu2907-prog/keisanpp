#include <gtest/gtest.h>

#include <keisan/kcore.hpp>
#include <keisan/kmem.hpp>
#include <keisan/views.hpp>

#include "support/zero_malloc.hpp"

#include <array>
#include <complex>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

TEST(StructuredStatusLeafTest, PivotAndRhsClassificationAndCombinator) {
    using keisan::StructuredSolveStatus;
    using keisan::detail::can_commit_structured_solve;
    using keisan::detail::classify_pivot_status;
    using keisan::detail::classify_pivot_value_status;
    using keisan::detail::classify_rhs_status;
    using keisan::detail::classify_rhs_value_status;
    using keisan::detail::combine_structured_solve_status;

    static_assert(std::is_same_v<std::underlying_type_t<StructuredSolveStatus>, unsigned char>);
    static_assert(static_cast<unsigned char>(StructuredSolveStatus::ok) == 0u);

    // Pure bool leaf kernels
    EXPECT_EQ(classify_pivot_value_status(true, false), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_pivot_value_status(true, true), StructuredSolveStatus::singular);
    EXPECT_EQ(classify_pivot_value_status(false, false), StructuredSolveStatus::non_finite);
    EXPECT_EQ(classify_pivot_value_status(false, true), StructuredSolveStatus::non_finite);

    EXPECT_EQ(classify_rhs_value_status(true), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_rhs_value_status(false), StructuredSolveStatus::non_finite);

    // Combinator monoid: ok identity, non_finite absorbing, singular preserved
    EXPECT_EQ(combine_structured_solve_status(StructuredSolveStatus::ok, StructuredSolveStatus::ok),
              StructuredSolveStatus::ok);
    EXPECT_EQ(combine_structured_solve_status(StructuredSolveStatus::ok, StructuredSolveStatus::singular),
              StructuredSolveStatus::singular);
    EXPECT_EQ(combine_structured_solve_status(StructuredSolveStatus::singular, StructuredSolveStatus::ok),
              StructuredSolveStatus::singular);
    EXPECT_EQ(combine_structured_solve_status(StructuredSolveStatus::singular, StructuredSolveStatus::singular),
              StructuredSolveStatus::singular);
    EXPECT_EQ(combine_structured_solve_status(StructuredSolveStatus::singular, StructuredSolveStatus::non_finite),
              StructuredSolveStatus::non_finite);
    EXPECT_EQ(combine_structured_solve_status(StructuredSolveStatus::non_finite, StructuredSolveStatus::singular),
              StructuredSolveStatus::non_finite);
    EXPECT_EQ(combine_structured_solve_status(StructuredSolveStatus::non_finite, StructuredSolveStatus::ok),
              StructuredSolveStatus::non_finite);

    EXPECT_TRUE(can_commit_structured_solve(StructuredSolveStatus::ok));
    EXPECT_FALSE(can_commit_structured_solve(StructuredSolveStatus::singular));
    EXPECT_FALSE(can_commit_structured_solve(StructuredSolveStatus::non_finite));

    // Real scalar classification
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_EQ(classify_pivot_status(2.5), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_pivot_status(-3.0), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_pivot_status(0.0), StructuredSolveStatus::singular);
    EXPECT_EQ(classify_pivot_status(-0.0), StructuredSolveStatus::singular);
    EXPECT_EQ(classify_pivot_status(qnan), StructuredSolveStatus::non_finite);
    EXPECT_EQ(classify_pivot_status(inf), StructuredSolveStatus::non_finite);
    EXPECT_EQ(classify_pivot_status(-inf), StructuredSolveStatus::non_finite);

    EXPECT_EQ(classify_rhs_status(0.0), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_rhs_status(-4.2), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_rhs_status(qnan), StructuredSolveStatus::non_finite);
    EXPECT_EQ(classify_rhs_status(inf), StructuredSolveStatus::non_finite);

    // Complex scalar classification
    using cd = std::complex<double>;
    EXPECT_EQ(classify_pivot_status(cd{0.0, 2.0}), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_pivot_status(cd{2.0, 0.0}), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_pivot_status(cd{0.0, 0.0}), StructuredSolveStatus::singular);
    EXPECT_EQ(classify_pivot_status(cd{-0.0, 0.0}), StructuredSolveStatus::singular);
    EXPECT_EQ(classify_pivot_status(cd{qnan, 1.0}), StructuredSolveStatus::non_finite);
    EXPECT_EQ(classify_pivot_status(cd{1.0, inf}), StructuredSolveStatus::non_finite);
    EXPECT_EQ(classify_pivot_status(cd{0.0, qnan}), StructuredSolveStatus::non_finite);

    EXPECT_EQ(classify_rhs_status(cd{1.0, -2.0}), StructuredSolveStatus::ok);
    EXPECT_EQ(classify_rhs_status(cd{inf, 0.0}), StructuredSolveStatus::non_finite);
    EXPECT_EQ(classify_rhs_status(cd{0.0, -inf}), StructuredSolveStatus::non_finite);
}

TEST(DiagonalViewTest, ConstructionConstQualificationStridedAndBounds) {
    static_assert(std::is_trivially_copyable_v<keisan::DiagonalView<double>>);
    static_assert(std::is_trivially_copyable_v<keisan::DiagonalView<const double>>);
    static_assert(std::is_trivially_copyable_v<keisan::DiagonalView<double, 4>>);
    static_assert(std::is_trivially_copyable_v<keisan::DiagonalView<std::complex<double>>>);
    static_assert(std::is_trivially_copyable_v<keisan::DiagonalView<const std::complex<float>, 3>>);

    // Rvalue containers must not bind to DiagonalView
    static_assert(!std::is_constructible_v<keisan::DiagonalView<const double>, std::vector<double>&&>);
    static_assert(!std::is_constructible_v<keisan::DiagonalView<const double>, std::array<double, 3>&&>);
    static_assert(!std::is_constructible_v<keisan::DiagonalView<double>, const std::vector<double>&>);
    static_assert(!std::is_constructible_v<keisan::DiagonalView<double, 3>, const std::array<double, 3>&>);
    static_assert(!std::is_constructible_v<keisan::DiagonalView<double, 4>, std::span<double, 3>>);
    static_assert(!std::is_constructible_v<keisan::DiagonalView<double, 4>, std::array<double, 3>&>);

    // Implicit const and static->dynamic conversion
    static_assert(std::is_convertible_v<keisan::DiagonalView<double, 4>, keisan::DiagonalView<const double, 4>>);
    static_assert(std::is_convertible_v<keisan::DiagonalView<double, 4>, keisan::DiagonalView<double>>);
    static_assert(std::is_convertible_v<keisan::DiagonalView<double, 4>, keisan::DiagonalView<const double>>);
    static_assert(!std::is_convertible_v<keisan::DiagonalView<const double>, keisan::DiagonalView<double>>);

    // Contiguous std::span, std::vector, std::array
    std::vector<double> vec{2.0, -3.0, 5.0};
    std::array<double, 3> arr{1.0, 4.0, 9.0};
    std::span<double> sp(vec);
    const std::vector<double>& cvec = vec;

    keisan::DiagonalView<double> d_vec(vec);
    keisan::DiagonalView<const double> cd_vec(cvec);
    keisan::DiagonalView<double, 3> d_arr(arr);
    keisan::DiagonalView<double> d_span(sp);

    EXPECT_EQ(d_vec.size(), 3u);
    EXPECT_EQ(d_vec.rows(), 3u);
    EXPECT_EQ(d_vec.cols(), 3u);
    EXPECT_EQ(d_vec.stride(), 1u);
    EXPECT_TRUE(d_vec.is_contiguous());
    EXPECT_FALSE(d_vec.empty());
    EXPECT_DOUBLE_EQ(d_vec(0), 2.0);
    EXPECT_DOUBLE_EQ(d_vec[1], -3.0);
    EXPECT_DOUBLE_EQ(cd_vec(2), 5.0);
    EXPECT_DOUBLE_EQ(d_arr[1], 4.0);
    EXPECT_DOUBLE_EQ(d_span(2), 5.0);
    EXPECT_EQ(d_arr.span().size(), 3u);

    // StridedSpan wrapping (e.g., diagonal of a 3x3 row-major matrix, stride = 4)
    std::array<double, 9> mat{10.0, 1.0, 2.0, 3.0, 20.0, 4.0, 5.0, 6.0, 30.0};
    keisan::StridedSpan<double> ss(mat.data(), 3, 4);
    keisan::DiagonalView<double> d_strided(ss);
    keisan::DiagonalView<const double> cd_strided = d_strided;
    EXPECT_FALSE(d_strided.is_contiguous());
    EXPECT_EQ(d_strided.stride(), 4u);
    EXPECT_DOUBLE_EQ(cd_strided(0), 10.0);
    EXPECT_DOUBLE_EQ(cd_strided(1), 20.0);
    EXPECT_DOUBLE_EQ(cd_strided(2), 30.0);
    EXPECT_EQ(d_strided.strided_span().stride(), 4u);

    // Complex diagonal
    std::array<std::complex<double>, 2> cdiag{{{1.0, 2.0}, {-3.0, 4.0}}};
    keisan::DiagonalView<const std::complex<double>, 2> cd(cdiag);
    EXPECT_EQ(cd(0), std::complex<double>(1.0, 2.0));
    EXPECT_EQ(cd[1], std::complex<double>(-3.0, 4.0));

    // Empty view
    keisan::DiagonalView<double> d_empty;
    EXPECT_TRUE(d_empty.empty());
    EXPECT_EQ(d_empty.size(), 0u);
    EXPECT_EQ(d_empty.data(), nullptr);
    EXPECT_TRUE(d_empty.is_contiguous());

    // Bounds checks
#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((keisan::DiagonalView<double>(nullptr, 2, 1)), std::invalid_argument);
    EXPECT_THROW((keisan::DiagonalView<double>(vec.data(), 2, 0)), std::invalid_argument);
    EXPECT_THROW((keisan::DiagonalView<double, 4>(vec.data(), 3, 1)), std::invalid_argument);
    EXPECT_THROW((keisan::DiagonalView<double, 4>(sp)), std::invalid_argument);
    EXPECT_THROW((keisan::DiagonalView<double>(vec.data(), std::numeric_limits<std::size_t>::max(), 2)),
                 std::length_error);
    EXPECT_THROW((void)d_strided.span(), std::logic_error);
#endif

    // Zero heap allocation construction & access
    ZeroMallocGuard guard("DiagonalView construction and access");
    keisan::DiagonalView<const double> d_z(arr);
    volatile double sum = d_z(0) + d_z(1) + d_z(2);
    EXPECT_DOUBLE_EQ(sum, 14.0);
}

TEST(DiagonalViewTest, MatvecContiguousStridedComplexAliasingAndNoAlias) {
    // 1. Contiguous real double (tail-exercising length 7 > AVX2 width 4)
    std::array<double, 7> d_buf{2.0, -3.0, 0.5, 4.0, -1.5, 7.0, 0.0};
    std::array<double, 7> x_buf{1.0, 2.0, -4.0, 3.0, 6.0, -1.0, 9.0};
    std::array<double, 7> y_buf{};
    std::array<double, 7> y_noalias{};
    const std::array<double, 7> expected{2.0, -6.0, -2.0, 12.0, -9.0, -7.0, 0.0};

    keisan::DiagonalView<const double> D(d_buf);
    {
        ZeroMallocGuard guard("DiagonalView matvec disjoint & noalias");
        keisan::matvec(D, std::span<const double>(x_buf), std::span<double>(y_buf));
        keisan::matvec(D, std::span<const double>(x_buf), keisan::noalias(y_noalias));
    }
    for (std::size_t i = 0; i < 7; ++i) {
        EXPECT_DOUBLE_EQ(y_buf[i], expected[i]);
        EXPECT_DOUBLE_EQ(y_noalias[i], expected[i]);
    }

    // 2. Float SIMD length 9 (8 + 1 tail)
    std::array<float, 9> df{1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::array<float, 9> xf{9, 8, 7, 6, 5, 4, 3, 2, 1};
    std::array<float, 9> yf{};
    keisan::matvec(keisan::DiagonalView<const float>(df), std::span<const float>(xf), keisan::noalias(yf));
    for (std::size_t i = 0; i < 9; ++i) {
        EXPECT_FLOAT_EQ(yf[i], df[i] * xf[i]);
    }

    // 3. Strided diagonal
    std::array<double, 12> mat_buf{2.0, 99.0, 99.0, 99.0, -3.0, 99.0, 99.0, 99.0, 4.0, 99.0, 99.0, 99.0};
    keisan::DiagonalView<const double> Ds(keisan::StridedSpan<const double>(mat_buf.data(), 3, 4));
    std::array<double, 3> xs{5.0, 6.0, 7.0};
    std::array<double, 3> ys{};
    keisan::matvec(Ds, std::span<const double>(xs), std::span<double>(ys));
    EXPECT_DOUBLE_EQ(ys[0], 10.0);
    EXPECT_DOUBLE_EQ(ys[1], -18.0);
    EXPECT_DOUBLE_EQ(ys[2], 28.0);

    // 4. Exact in-place aliasing: y == x and y == d
    std::array<double, 7> x_inplace = x_buf;
    {
        ZeroMallocGuard guard("DiagonalView matvec exact in-place");
        keisan::matvec(D, std::span<const double>(x_inplace), std::span<double>(x_inplace));
    }
    for (std::size_t i = 0; i < 7; ++i) {
        EXPECT_DOUBLE_EQ(x_inplace[i], expected[i]);
    }
    std::array<double, 7> d_inplace = d_buf;
    keisan::matvec(keisan::DiagonalView<const double>(d_inplace), std::span<const double>(x_buf), std::span<double>(d_inplace));
    for (std::size_t i = 0; i < 7; ++i) {
        EXPECT_DOUBLE_EQ(d_inplace[i], expected[i]);
    }

    // 5. Partial overlap: y shifted by 1 relative to x, and y overlapping strided diagonal
    std::array<double, 8> overlap_buf{1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
    keisan::matvec(D, std::span<const double>(overlap_buf.data(), 7), std::span<double>(overlap_buf.data() + 1, 7));
    for (std::size_t i = 0; i < 7; ++i) {
        EXPECT_DOUBLE_EQ(overlap_buf[i + 1], d_buf[i] * static_cast<double>(i + 1));
    }
    // Diagonal read from mat_buf stride 4, written to mat_buf[0..3)
    std::array<double, 12> strided_ov = mat_buf;
    keisan::matvec(
        keisan::DiagonalView<const double>(keisan::StridedSpan<const double>(strided_ov.data(), 3, 4)),
        std::span<const double>(xs),
        std::span<double>(strided_ov.data(), 3));
    EXPECT_DOUBLE_EQ(strided_ov[0], 10.0);
    EXPECT_DOUBLE_EQ(strided_ov[1], -18.0);
    EXPECT_DOUBLE_EQ(strided_ov[2], 28.0);

    // 6. Complex diagonal & vector + mixed real*complex
    using cd = std::complex<double>;
    std::array<cd, 2> dc{{{1.0, 2.0}, {3.0, -1.0}}};
    std::array<cd, 2> xc{{{2.0, -1.0}, {0.0, 4.0}}};
    std::array<cd, 2> yc{};
    keisan::matvec(keisan::DiagonalView<const cd>(dc), std::span<const cd>(xc), std::span<cd>(yc));
    EXPECT_EQ(yc[0], cd(4.0, 3.0));
    EXPECT_EQ(yc[1], cd(4.0, 12.0));

    // 7. Large partial overlap with WorkspaceArena (exercises arena scratch path)
    constexpr std::size_t large_n = 300;
    std::vector<double> d_lg(large_n, 2.0);
    std::vector<double> ov_lg(large_n + 1);
    for (std::size_t i = 0; i <= large_n; ++i) ov_lg[i] = static_cast<double>(i);
    keisan::WorkspaceArena arena(large_n * sizeof(double) + 128);
    {
        ZeroMallocGuard guard("DiagonalView matvec large overlap arena");
        keisan::matvec(
            keisan::DiagonalView<const double>(d_lg),
            std::span<const double>(ov_lg.data(), large_n),
            std::span<double>(ov_lg.data() + 1, large_n),
            arena);
    }
    for (std::size_t i = 0; i < large_n; ++i) {
        EXPECT_DOUBLE_EQ(ov_lg[i + 1], 2.0 * static_cast<double>(i));
    }

    // 8. Size mismatch check
#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    std::array<double, 2> short_v{};
    EXPECT_THROW(keisan::matvec(D, std::span<const double>(short_v), std::span<double>(y_buf)),
                 std::invalid_argument);
    EXPECT_THROW(keisan::matvec(D, std::span<const double>(x_buf), std::span<double>(short_v)),
                 std::invalid_argument);
#endif
}

TEST(DiagonalViewTest, DiagonalSolveOkSingularNonFiniteAliasingAndNoAlias) {
    using keisan::StructuredSolveStatus;

    // 1. Contiguous real double ok (disjoint & noalias)
    std::array<double, 4> d_ok{2.0, -4.0, 0.5, 5.0};
    std::array<double, 4> b_ok{6.0, 12.0, -1.5, 25.0};
    std::array<double, 4> x_out{};
    std::array<double, 4> x_na{};
    keisan::DiagonalView<const double> D_ok(d_ok);
    {
        ZeroMallocGuard guard("diagonal_solve ok disjoint & noalias");
        EXPECT_EQ(keisan::diagonal_solve(D_ok, std::span<const double>(b_ok), std::span<double>(x_out)),
                  StructuredSolveStatus::ok);
        EXPECT_EQ(keisan::diagonal_solve(D_ok, std::span<const double>(b_ok), keisan::noalias(x_na)),
                  StructuredSolveStatus::ok);
    }
    EXPECT_DOUBLE_EQ(x_out[0], 3.0);
    EXPECT_DOUBLE_EQ(x_out[1], -3.0);
    EXPECT_DOUBLE_EQ(x_out[2], -3.0);
    EXPECT_DOUBLE_EQ(x_out[3], 5.0);
    for (std::size_t i = 0; i < 4; ++i) EXPECT_DOUBLE_EQ(x_na[i], x_out[i]);

    // 2. Strided diagonal ok
    std::array<double, 9> mat_d{2.0, 7.0, 7.0, 7.0, 4.0, 7.0, 7.0, 7.0, -5.0};
    std::array<double, 3> b_s{8.0, -12.0, 15.0};
    std::array<double, 3> x_s{};
    EXPECT_EQ(keisan::diagonal_solve(
                  keisan::DiagonalView<const double>(keisan::StridedSpan<const double>(mat_d.data(), 3, 4)),
                  std::span<const double>(b_s), std::span<double>(x_s)),
              StructuredSolveStatus::ok);
    EXPECT_DOUBLE_EQ(x_s[0], 4.0);
    EXPECT_DOUBLE_EQ(x_s[1], -3.0);
    EXPECT_DOUBLE_EQ(x_s[2], -3.0);

    // 3. Singular zero pivot leaves output completely untouched (even for indices before zero!)
    std::array<double, 4> d_zero{2.0, -4.0, 0.0, 5.0};
    std::array<double, 4> sentinel{11.0, 22.0, 33.0, 44.0};
    std::array<double, 4> x_sing = sentinel;
    {
        ZeroMallocGuard guard("diagonal_solve singular zero-malloc");
        EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_zero),
                                         std::span<const double>(b_ok), std::span<double>(x_sing)),
                  StructuredSolveStatus::singular);
        EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_zero),
                                         std::span<const double>(b_ok), keisan::noalias(x_sing)),
                  StructuredSolveStatus::singular);
    }
    for (std::size_t i = 0; i < 4; ++i) EXPECT_DOUBLE_EQ(x_sing[i], sentinel[i]);

    // -0.0 pivot is also singular
    std::array<double, 2> d_negz{1.0, -0.0};
    std::array<double, 2> b_negz{1.0, 1.0};
    std::array<double, 2> x_negz{7.0, 8.0};
    EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_negz),
                                     std::span<const double>(b_negz), std::span<double>(x_negz)),
              StructuredSolveStatus::singular);
    EXPECT_DOUBLE_EQ(x_negz[0], 7.0);
    EXPECT_DOUBLE_EQ(x_negz[1], 8.0);

    // 4. Non-finite pivot (NaN / Inf) and non-finite RHS leave output untouched
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    std::array<double, 4> d_nan{2.0, 0.0, qnan, 5.0}; // non_finite wins over singular
    std::array<double, 4> d_inf{2.0, inf, 1.0, 5.0};
    std::array<double, 4> b_nan{1.0, 2.0, 3.0, qnan};
    std::array<double, 4> b_inf{1.0, -inf, 3.0, 4.0};
    std::array<double, 4> x_nf = sentinel;
    EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_nan),
                                     std::span<const double>(b_ok), std::span<double>(x_nf)),
              StructuredSolveStatus::non_finite);
    for (std::size_t i = 0; i < 4; ++i) EXPECT_DOUBLE_EQ(x_nf[i], sentinel[i]);
    EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_inf),
                                     std::span<const double>(b_ok), std::span<double>(x_nf)),
              StructuredSolveStatus::non_finite);
    for (std::size_t i = 0; i < 4; ++i) EXPECT_DOUBLE_EQ(x_nf[i], sentinel[i]);
    EXPECT_EQ(keisan::diagonal_solve(D_ok, std::span<const double>(b_nan), std::span<double>(x_nf)),
              StructuredSolveStatus::non_finite);
    for (std::size_t i = 0; i < 4; ++i) EXPECT_DOUBLE_EQ(x_nf[i], sentinel[i]);
    EXPECT_EQ(keisan::diagonal_solve(D_ok, std::span<const double>(b_inf), keisan::noalias(x_nf)),
              StructuredSolveStatus::non_finite);
    for (std::size_t i = 0; i < 4; ++i) EXPECT_DOUBLE_EQ(x_nf[i], sentinel[i]);

    // 5. Quotient overflow returns non_finite without modifying output
    std::array<double, 2> d_tiny{2.0, 1e-300};
    std::array<double, 2> b_huge{4.0, 1e300};
    std::array<double, 2> x_ovf{99.0, 88.0};
    EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_tiny),
                                     std::span<const double>(b_huge), std::span<double>(x_ovf)),
              StructuredSolveStatus::non_finite);
    EXPECT_DOUBLE_EQ(x_ovf[0], 99.0);
    EXPECT_DOUBLE_EQ(x_ovf[1], 88.0);

    // 6. Exact in-place x == b (ok and failing)
    std::array<double, 4> x_inp = b_ok;
    {
        ZeroMallocGuard guard("diagonal_solve exact in-place");
        EXPECT_EQ(keisan::diagonal_solve(D_ok, std::span<const double>(x_inp), std::span<double>(x_inp)),
                  StructuredSolveStatus::ok);
    }
    EXPECT_DOUBLE_EQ(x_inp[0], 3.0);
    EXPECT_DOUBLE_EQ(x_inp[1], -3.0);
    EXPECT_DOUBLE_EQ(x_inp[2], -3.0);
    EXPECT_DOUBLE_EQ(x_inp[3], 5.0);

    std::array<double, 4> x_inp_fail = sentinel;
    EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_zero),
                                     std::span<const double>(x_inp_fail), std::span<double>(x_inp_fail)),
              StructuredSolveStatus::singular);
    for (std::size_t i = 0; i < 4; ++i) EXPECT_DOUBLE_EQ(x_inp_fail[i], sentinel[i]);

    // 7. Partial overlap (shifted x relative to b)
    std::array<double, 5> ov{6.0, 12.0, -1.5, 25.0, 99.0};
    EXPECT_EQ(keisan::diagonal_solve(D_ok, std::span<const double>(ov.data(), 4),
                                     std::span<double>(ov.data() + 1, 4)),
              StructuredSolveStatus::ok);
    EXPECT_DOUBLE_EQ(ov[1], 3.0);
    EXPECT_DOUBLE_EQ(ov[2], -3.0);
    EXPECT_DOUBLE_EQ(ov[3], -3.0);
    EXPECT_DOUBLE_EQ(ov[4], 5.0);

    // 8. Complex and mixed real-diag / complex-RHS solve
    using cd = std::complex<double>;
    std::array<cd, 2> dc{{{1.0, 2.0}, {0.0, 2.0}}};
    std::array<cd, 2> bc{{{4.0, 3.0}, {4.0, -2.0}}};
    std::array<cd, 2> xc{};
    EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const cd>(dc),
                                     std::span<const cd>(bc), std::span<cd>(xc)),
              StructuredSolveStatus::ok);
    EXPECT_NEAR(xc[0].real(), 2.0, 1e-12);
    EXPECT_NEAR(xc[0].imag(), -1.0, 1e-12);
    EXPECT_NEAR(xc[1].real(), -1.0, 1e-12);
    EXPECT_NEAR(xc[1].imag(), -2.0, 1e-12);

    std::array<cd, 2> dc_sing{{{1.0, 0.0}, {0.0, 0.0}}};
    std::array<cd, 2> xc_sent{{{7.0, 8.0}, {9.0, 10.0}}};
    EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const cd>(dc_sing),
                                     std::span<const cd>(bc), std::span<cd>(xc_sent)),
              StructuredSolveStatus::singular);
    EXPECT_EQ(xc_sent[0], cd(7.0, 8.0));
    EXPECT_EQ(xc_sent[1], cd(9.0, 10.0));

    // Mixed real DiagonalView<double> with complex<double> RHS & output
    std::array<double, 2> dr{2.0, -4.0};
    std::array<cd, 2> xm{};
    EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(dr),
                                     std::span<const cd>(bc), std::span<cd>(xm)),
              StructuredSolveStatus::ok);
    EXPECT_EQ(xm[0], cd(2.0, 1.5));
    EXPECT_EQ(xm[1], cd(-1.0, 0.5));

    // 9. Large (n = 300 > StackCap 256) zero-malloc validation and WorkspaceArena partial overlap
    constexpr std::size_t large_n = 300;
    std::vector<double> d_lg(large_n, 2.0);
    std::vector<double> b_lg(large_n, 10.0);
    std::vector<double> x_lg(large_n, 77.0);
    d_lg[large_n - 1] = 0.0;
    {
        ZeroMallocGuard guard("diagonal_solve large failing zero-malloc");
        EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_lg),
                                         std::span<const double>(b_lg), keisan::noalias(x_lg)),
                  StructuredSolveStatus::singular);
    }
    EXPECT_DOUBLE_EQ(x_lg[0], 77.0);
    EXPECT_DOUBLE_EQ(x_lg[large_n - 1], 77.0);

    d_lg[large_n - 1] = 5.0;
    std::vector<double> ov_lg(large_n + 1, 10.0);
    keisan::WorkspaceArena arena(large_n * sizeof(double) + 128);
    {
        ZeroMallocGuard guard("diagonal_solve large overlap arena");
        EXPECT_EQ(keisan::diagonal_solve(keisan::DiagonalView<const double>(d_lg),
                                         std::span<const double>(ov_lg.data(), large_n),
                                         std::span<double>(ov_lg.data() + 1, large_n), arena),
                  StructuredSolveStatus::ok);
    }
    EXPECT_DOUBLE_EQ(ov_lg[1], 5.0);
    EXPECT_DOUBLE_EQ(ov_lg[large_n], 2.0);

    // 10. Empty diagonal returns ok
    keisan::DiagonalView<const double> D_empty;
    EXPECT_EQ(keisan::diagonal_solve(D_empty, std::span<const double>{}, std::span<double>{}),
              StructuredSolveStatus::ok);
}

TEST(DiagonalViewTest, LeftAndRightMatrixScalingAliasingAndNoAlias) {
    // A is 3x5 (exercises AVX2 width 4 + 1 tail for double row scaling)
    std::array<double, 15> A_buf{
        1, 2, 3, 4, 5,
        -1, 0, 2, -3, 4,
        10, 20, 30, 40, 50
    };
    std::array<double, 3> d_left{2.0, -3.0, 0.5};
    std::array<double, 5> d_right{1.0, -2.0, 3.0, 0.5, -1.0};
    std::array<double, 15> C_left{};
    std::array<double, 15> C_left_na{};
    std::array<double, 15> C_right{};
    std::array<double, 15> C_right_na{};

    keisan::MatrixView<const double> A(A_buf.data(), 3, 5);
    keisan::DiagonalView<const double> Dl(d_left);
    keisan::DiagonalView<const double> Dr(d_right);
    keisan::MatrixView<double> Cl(C_left.data(), 3, 5);
    keisan::MatrixView<double> Cl_na(C_left_na.data(), 3, 5);
    keisan::MatrixView<double> Cr(C_right.data(), 3, 5);
    keisan::MatrixView<double> Cr_na(C_right_na.data(), 3, 5);

    {
        ZeroMallocGuard guard("diagonal left/right scale disjoint & noalias");
        keisan::diagonal_left_scale(Dl, A, Cl);
        keisan::diagonal_left_scale(Dl, A, keisan::noalias(Cl_na));
        keisan::diagonal_right_scale(A, Dr, Cr);
        keisan::diagonal_right_scale(A, Dr, keisan::noalias(Cr_na));
    }

    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 5; ++c) {
            EXPECT_DOUBLE_EQ(Cl(r, c), d_left[r] * A(r, c));
            EXPECT_DOUBLE_EQ(Cl_na(r, c), d_left[r] * A(r, c));
            EXPECT_DOUBLE_EQ(Cr(r, c), A(r, c) * d_right[c]);
            EXPECT_DOUBLE_EQ(Cr_na(r, c), A(r, c) * d_right[c]);
        }
    }

    // In-place C == A (zero scratch, zero malloc)
    std::array<double, 15> inplace_l = A_buf;
    std::array<double, 15> inplace_r = A_buf;
    keisan::MatrixView<double> Ml(inplace_l.data(), 3, 5);
    keisan::MatrixView<double> Mr(inplace_r.data(), 3, 5);
    {
        ZeroMallocGuard guard("diagonal left/right scale exact in-place");
        keisan::diagonal_left_scale(Dl, keisan::MatrixView<const double>(Ml), Ml);
        keisan::diagonal_right_scale(keisan::MatrixView<const double>(Mr), Dr, Mr);
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 5; ++c) {
            EXPECT_DOUBLE_EQ(Ml(r, c), d_left[r] * A(r, c));
            EXPECT_DOUBLE_EQ(Mr(r, c), A(r, c) * d_right[c]);
        }
    }

    // Partial overlap: C overlaps diagonal D (diagonal extracted from row 0 / col 0 of M itself!)
    std::array<double, 9> self_l{2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
    keisan::MatrixView<double> M_self_l(self_l.data(), 3, 3);
    keisan::DiagonalView<const double> D_col0(M_self_l.col(0));
    const std::array<double, 9> self_l_orig = self_l;
    keisan::diagonal_left_scale(D_col0, keisan::MatrixView<const double>(M_self_l), M_self_l);
    for (std::size_t r = 0; r < 3; ++r) {
        const double dr_val = self_l_orig[r * 3];
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_DOUBLE_EQ(M_self_l(r, c), dr_val * self_l_orig[r * 3 + c]);
        }
    }

    std::array<double, 9> self_r{2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0};
    keisan::MatrixView<double> M_self_r(self_r.data(), 3, 3);
    keisan::DiagonalView<const double> D_row0(M_self_r.row(0));
    const std::array<double, 9> self_r_orig = self_r;
    keisan::diagonal_right_scale(keisan::MatrixView<const double>(M_self_r), D_row0, M_self_r);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_DOUBLE_EQ(M_self_r(r, c), self_r_orig[r * 3 + c] * self_r_orig[c]);
        }
    }

    // Complex scaling on padded (strided) MatrixView
    using cd = std::complex<double>;
    std::array<cd, 12> c_buf{};
    for (std::size_t i = 0; i < 12; ++i) c_buf[i] = cd(static_cast<double>(i + 1), -1.0);
    keisan::MatrixView<cd> c_sub(c_buf.data(), 2, 3, 5);
    std::array<cd, 2> cd_l{{{1.0, 1.0}, {0.0, -2.0}}};
    std::array<cd, 3> cd_r{{{2.0, 0.0}, {0.0, 1.0}, {-1.0, 1.0}}};
    std::array<cd, 12> c_out_buf{};
    keisan::MatrixView<cd> c_out(c_out_buf.data(), 2, 3, 4);
    keisan::diagonal_left_scale(keisan::DiagonalView<const cd>(cd_l), keisan::MatrixView<const cd>(c_sub), c_out);
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_EQ(c_out(r, c), cd_l[r] * c_sub(r, c));
        }
    }
    keisan::diagonal_right_scale(keisan::MatrixView<const cd>(c_sub), keisan::DiagonalView<const cd>(cd_r), c_out);
    for (std::size_t r = 0; r < 2; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            EXPECT_EQ(c_out(r, c), c_sub(r, c) * cd_r[c]);
        }
    }

    // Partial shifted A/C overlap
    std::array<double, 16> shift_buf{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    keisan::MatrixView<const double> A_shift(shift_buf.data(), 3, 4);
    keisan::MatrixView<double> C_shift(shift_buf.data() + 1, 3, 4);
    std::array<double, 4> d4{2.0, 3.0, -1.0, 4.0};
    keisan::diagonal_right_scale(A_shift, keisan::DiagonalView<const double>(d4), C_shift);
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 4; ++c) {
            const double orig = static_cast<double>(r * 4 + c + 1);
            EXPECT_DOUBLE_EQ(C_shift(r, c), orig * d4[c]);
        }
    }

    // Dimension mismatch checks
#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW(keisan::diagonal_left_scale(Dr, A, Cl), std::invalid_argument);
    EXPECT_THROW(keisan::diagonal_right_scale(A, Dl, Cr), std::invalid_argument);
#endif
}

TEST(DiagonalViewTest, ToDenseMaterializationAliasingAndNoAlias) {
    // 1. Disjoint & noalias real double (padded row_stride)
    std::array<double, 3> d{2.0, -5.0, 7.0};
    std::array<double, 15> buf_a;
    buf_a.fill(99.0);
    std::array<double, 15> buf_b;
    buf_b.fill(99.0);
    keisan::MatrixView<double> Ma(buf_a.data(), 3, 3, 5);
    keisan::MatrixView<double> Mb(buf_b.data(), 3, 3, 5);
    keisan::DiagonalView<const double> D(d);
    {
        ZeroMallocGuard guard("DiagonalView to_dense disjoint & noalias");
        keisan::to_dense(D, Ma);
        keisan::to_dense(D, keisan::noalias(Mb));
    }
    for (std::size_t r = 0; r < 3; ++r) {
        for (std::size_t c = 0; c < 3; ++c) {
            const double expected = (r == c) ? d[r] : 0.0;
            EXPECT_DOUBLE_EQ(Ma(r, c), expected);
            EXPECT_DOUBLE_EQ(Mb(r, c), expected);
        }
        // Padding columns must remain untouched
        EXPECT_DOUBLE_EQ(buf_a[r * 5 + 3], 99.0);
        EXPECT_DOUBLE_EQ(buf_a[r * 5 + 4], 99.0);
    }

    // 2. Self-aliasing: D wraps the diagonal of M itself!
    std::array<double, 9> self_m{11.0, 1.0, 2.0, 3.0, 22.0, 4.0, 5.0, 6.0, 33.0};
    keisan::MatrixView<double> Ms(self_m.data(), 3, 3);
    keisan::DiagonalView<const double> Ds(keisan::StridedSpan<const double>(self_m.data(), 3, 4));
    keisan::to_dense(Ds, Ms);
    EXPECT_DOUBLE_EQ(Ms(0, 0), 11.0);
    EXPECT_DOUBLE_EQ(Ms(1, 1), 22.0);
    EXPECT_DOUBLE_EQ(Ms(2, 2), 33.0);
    EXPECT_DOUBLE_EQ(Ms(0, 1), 0.0);
    EXPECT_DOUBLE_EQ(Ms(1, 0), 0.0);
    EXPECT_DOUBLE_EQ(Ms(2, 1), 0.0);

    // 3. Complex materialization
    using cd = std::complex<double>;
    std::array<cd, 2> dc{{{1.0, -2.0}, {3.0, 4.0}}};
    std::array<cd, 4> mc_buf;
    mc_buf.fill(cd{9.0, 9.0});
    keisan::MatrixView<cd> Mc(mc_buf.data(), 2, 2);
    keisan::to_dense(keisan::DiagonalView<const cd>(dc), Mc);
    EXPECT_EQ(Mc(0, 0), cd(1.0, -2.0));
    EXPECT_EQ(Mc(0, 1), cd(0.0, 0.0));
    EXPECT_EQ(Mc(1, 0), cd(0.0, 0.0));
    EXPECT_EQ(Mc(1, 1), cd(3.0, 4.0));

    // 4. Dimension mismatch check
#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    std::array<double, 6> rect_buf{};
    keisan::MatrixView<double> Mrect(rect_buf.data(), 2, 3);
    EXPECT_THROW(keisan::to_dense(D, Mrect), std::invalid_argument);
#endif
}

} // namespace
