#include <gtest/gtest.h>

#include <keisan/views.hpp>

#include "support/contract.hpp"
#include "support/zero_malloc.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

using keisan::MatrixView;
using keisan::StructuredSolveStatus;
using keisan::TriangularAccess;
using keisan::TriangularMode;
using keisan::TriangularOp;
using keisan::TriangularView;
using keisan::WorkspaceArena;

template<typename T>
constexpr T poison_val() noexcept {
    if constexpr (keisan::detail::is_complex_v<T>) {
        using R = keisan::detail::real_of_t<T>;
        const R q = std::numeric_limits<R>::quiet_NaN();
        return T(q, q);
    } else {
        return std::numeric_limits<T>::quiet_NaN();
    }
}

template<typename T>
bool is_near(const T& a, const T& b, double tol) noexcept {
    if constexpr (keisan::detail::is_complex_v<T>) {
        return std::abs(a.real() - b.real()) <= tol && std::abs(a.imag() - b.imag()) <= tol;
    } else {
        return std::abs(static_cast<double>(a) - static_cast<double>(b)) <= tol;
    }
}

template<typename T>
T apply_op_scalar(const T& v, TriangularOp op) noexcept {
    if constexpr (keisan::detail::is_complex_v<T>) {
        return (op == TriangularOp::ConjTranspose) ? std::conj(v) : v;
    } else {
        (void)op;
        return v;
    }
}

template<typename T, TriangularMode Mode>
T ref_tri_entry(const std::vector<T>& full, std::size_t n, std::size_t r, std::size_t c) noexcept {
    const bool is_lower = (Mode == TriangularMode::Lower || Mode == TriangularMode::UnitLower);
    const bool is_unit = (Mode == TriangularMode::UnitLower || Mode == TriangularMode::UnitUpper);
    if (r == c) {
        return is_unit ? T{1} : full[r * n + c];
    }
    if (is_lower) {
        return (r > c) ? full[r * n + c] : T{0};
    }
    return (r < c) ? full[r * n + c] : T{0};
}

template<typename T, TriangularMode Mode>
std::vector<T> make_poisoned_backing(const std::vector<T>& full, std::size_t n, std::size_t ld) {
    const bool is_lower = (Mode == TriangularMode::Lower || Mode == TriangularMode::UnitLower);
    const bool is_unit = (Mode == TriangularMode::UnitLower || Mode == TriangularMode::UnitUpper);
    std::vector<T> buf(n * ld, poison_val<T>());
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const bool keep = (i == j) ? !is_unit : (is_lower ? (i > j) : (i < j));
            if (keep) {
                buf[i * ld + j] = full[i * n + j];
            }
        }
    }
    return buf;
}

template<typename T, TriangularMode Mode>
std::vector<T> ref_dense_matvec(
    const std::vector<T>& full,
    std::size_t n,
    TriangularOp op,
    const std::vector<T>& x
) {
    std::vector<T> y(n, T{0});
    for (std::size_t i = 0; i < n; ++i) {
        T acc{0};
        for (std::size_t j = 0; j < n; ++j) {
            const T a = (op == TriangularOp::None)
                ? ref_tri_entry<T, Mode>(full, n, i, j)
                : apply_op_scalar(ref_tri_entry<T, Mode>(full, n, j, i), op);
            acc += a * x[j];
        }
        y[i] = acc;
    }
    return y;
}

template<typename T, TriangularMode Mode>
std::vector<T> ref_dense_mul_left(
    const std::vector<T>& full,
    std::size_t n,
    TriangularOp op,
    const std::vector<T>& B,
    std::size_t k,
    std::size_t b_ld
) {
    std::vector<T> C(n * k, T{0});
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c = 0; c < k; ++c) {
            T acc{0};
            for (std::size_t j = 0; j < n; ++j) {
                const T t = (op == TriangularOp::None)
                    ? ref_tri_entry<T, Mode>(full, n, i, j)
                    : apply_op_scalar(ref_tri_entry<T, Mode>(full, n, j, i), op);
                acc += t * B[j * b_ld + c];
            }
            C[i * k + c] = acc;
        }
    }
    return C;
}

template<typename T, TriangularMode Mode>
std::vector<T> ref_dense_mul_right(
    const std::vector<T>& A,
    std::size_t m,
    std::size_t n,
    std::size_t a_ld,
    const std::vector<T>& full,
    TriangularOp op
) {
    std::vector<T> C(m * n, T{0});
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t j = 0; j < n; ++j) {
            T acc{0};
            for (std::size_t i = 0; i < n; ++i) {
                const T t = (op == TriangularOp::None)
                    ? ref_tri_entry<T, Mode>(full, n, i, j)
                    : apply_op_scalar(ref_tri_entry<T, Mode>(full, n, j, i), op);
                acc += A[r * a_ld + i] * t;
            }
            C[r * n + j] = acc;
        }
    }
    return C;
}

template<typename T, TriangularMode Mode>
void run_matvec_mode_check(const std::vector<T>& full, std::size_t n, std::size_t ld,
                           const std::vector<T>& x, double tol) {
    auto backed = make_poisoned_backing<T, Mode>(full, n, ld);
    MatrixView<const T> mv(backed.data(), n, n, ld);
    TriangularView<MatrixView<const T>, Mode> tv(mv);

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            ASSERT_TRUE(is_near(tv(i, j), ref_tri_entry<T, Mode>(full, n, i, j), tol))
                << "entry (" << i << "," << j << ")";
        }
    }

    auto check_op = [&]<TriangularOp Op>() {
        const auto ref = ref_dense_matvec<T, Mode>(full, n, Op, x);
        std::vector<T> y_def(n, poison_val<T>());
        std::vector<T> y_na(n, poison_val<T>());
        std::vector<T> y_inplace = x;
        std::vector<T> y_arena_in = x;
        WorkspaceArena arena(4096);

        {
            ZeroMallocGuard guard("TriangularView::matvec");
            keisan::matvec<Op>(tv, std::span<const T>(x), std::span<T>(y_def));
            keisan::matvec<Op>(tv, std::span<const T>(x), keisan::noalias(y_na));
            keisan::matvec<Op>(tv, std::span<const T>(y_inplace), std::span<T>(y_inplace));
            keisan::matvec<Op>(tv, std::span<const T>(y_arena_in), std::span<T>(y_arena_in), arena);
        }

        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_TRUE(is_near(y_def[i], ref[i], tol));
            EXPECT_TRUE(is_near(y_na[i], ref[i], tol));
            EXPECT_TRUE(is_near(y_inplace[i], ref[i], tol));
            EXPECT_TRUE(is_near(y_arena_in[i], ref[i], tol));
        }
    };

    check_op.template operator()<TriangularOp::None>();
    check_op.template operator()<TriangularOp::Transpose>();
    if constexpr (keisan::detail::is_complex_v<T>) {
        check_op.template operator()<TriangularOp::ConjTranspose>();
    }
}

template<typename T, TriangularMode Mode>
void run_solve_mode_check(const std::vector<T>& full, std::size_t n, std::size_t ld,
                          const std::vector<T>& x_true, double tol) {
    auto backed = make_poisoned_backing<T, Mode>(full, n, ld);
    MatrixView<const T> mv(backed.data(), n, n, ld);
    TriangularView<MatrixView<const T>, Mode> tv(mv);

    auto check_op = [&]<TriangularOp Op>() {
        const auto rhs = ref_dense_matvec<T, Mode>(full, n, Op, x_true);
        std::vector<T> x_def(n, poison_val<T>());
        std::vector<T> x_na(n, poison_val<T>());
        std::vector<T> x_inplace = rhs;
        std::vector<T> x_arena_in = rhs;
        WorkspaceArena arena(4096);

        StructuredSolveStatus s1 = StructuredSolveStatus::singular;
        StructuredSolveStatus s2 = StructuredSolveStatus::singular;
        StructuredSolveStatus s3 = StructuredSolveStatus::singular;
        StructuredSolveStatus s4 = StructuredSolveStatus::singular;
        {
            ZeroMallocGuard guard("TriangularView::triangular_solve");
            s1 = keisan::triangular_solve<Op>(tv, std::span<const T>(rhs), std::span<T>(x_def));
            s2 = keisan::triangular_solve<Op>(tv, std::span<const T>(rhs), keisan::noalias(x_na));
            s3 = keisan::triangular_solve<Op>(tv, std::span<const T>(x_inplace), std::span<T>(x_inplace));
            s4 = keisan::triangular_solve<Op>(tv, std::span<const T>(x_arena_in), std::span<T>(x_arena_in), arena);
        }

        ASSERT_EQ(s1, StructuredSolveStatus::ok);
        ASSERT_EQ(s2, StructuredSolveStatus::ok);
        ASSERT_EQ(s3, StructuredSolveStatus::ok);
        ASSERT_EQ(s4, StructuredSolveStatus::ok);
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_TRUE(is_near(x_def[i], x_true[i], tol));
            EXPECT_TRUE(is_near(x_na[i], x_true[i], tol));
            EXPECT_TRUE(is_near(x_inplace[i], x_true[i], tol));
            EXPECT_TRUE(is_near(x_arena_in[i], x_true[i], tol));
        }
    };

    check_op.template operator()<TriangularOp::None>();
    check_op.template operator()<TriangularOp::Transpose>();
    if constexpr (keisan::detail::is_complex_v<T>) {
        check_op.template operator()<TriangularOp::ConjTranspose>();
    }
}

template<typename T, TriangularMode Mode>
void run_product_mode_check(const std::vector<T>& full, std::size_t n, std::size_t ld, double tol) {
    constexpr std::size_t k = 6;
    constexpr std::size_t m = 5;
    constexpr std::size_t b_ld = 8;
    constexpr std::size_t a_ld = 12; // >= n=10

    auto backed = make_poisoned_backing<T, Mode>(full, n, ld);
    MatrixView<const T> mv(backed.data(), n, n, ld);
    TriangularView<MatrixView<const T>, Mode> tv(mv);

    std::vector<T> B_buf(n * b_ld, poison_val<T>());
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c = 0; c < k; ++c) {
            if constexpr (keisan::detail::is_complex_v<T>) {
                B_buf[i * b_ld + c] = T(0.15 * static_cast<double>(i + c) - 0.5,
                                        -0.1 * static_cast<double>(static_cast<int>(i) - static_cast<int>(c)));
            } else {
                B_buf[i * b_ld + c] = 0.2 * static_cast<double>(i + 2 * c) - 0.8;
            }
        }
    }
    MatrixView<const T> B(B_buf.data(), n, k, b_ld);

    std::vector<T> A_buf(m * a_ld, poison_val<T>());
    for (std::size_t r = 0; r < m; ++r) {
        for (std::size_t i = 0; i < n; ++i) {
            if constexpr (keisan::detail::is_complex_v<T>) {
                A_buf[r * a_ld + i] = T(0.12 * static_cast<double>(2 * r + i) - 0.6,
                                        0.09 * static_cast<double>(static_cast<int>(r) - static_cast<int>(i)));
            } else {
                A_buf[r * a_ld + i] = 0.17 * static_cast<double>(r * 3 + i) - 0.9;
            }
        }
    }
    MatrixView<const T> A(A_buf.data(), m, n, a_ld);

    auto check_op = [&]<TriangularOp Op>() {
        const auto ref_l = ref_dense_mul_left<T, Mode>(full, n, Op, B_buf, k, b_ld);
        const auto ref_r = ref_dense_mul_right<T, Mode>(A_buf, m, n, a_ld, full, Op);

        std::vector<T> cl_def(n * k, poison_val<T>());
        std::vector<T> cl_na(n * k, poison_val<T>());
        std::vector<T> cl_alias(n * b_ld, poison_val<T>());
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t c = 0; c < k; ++c) cl_alias[i * b_ld + c] = B_buf[i * b_ld + c];
        }

        std::vector<T> cr_def(m * n, poison_val<T>());
        std::vector<T> cr_na(m * n, poison_val<T>());
        std::vector<T> cr_alias(m * a_ld, poison_val<T>());
        for (std::size_t r = 0; r < m; ++r) {
            for (std::size_t i = 0; i < n; ++i) cr_alias[r * a_ld + i] = A_buf[r * a_ld + i];
        }

        WorkspaceArena arena(16384);

        {
            ZeroMallocGuard guard("TriangularView::triangular_product");
            keisan::triangular_product<Op>(tv, B, MatrixView<T>(cl_def.data(), n, k));
            keisan::triangular_product<Op>(tv, B, keisan::noalias(MatrixView<T>(cl_na.data(), n, k)));
            keisan::triangular_product<Op>(
                tv,
                MatrixView<const T>(cl_alias.data(), n, k, b_ld),
                MatrixView<T>(cl_alias.data(), n, k, b_ld),
                arena);

            keisan::triangular_product<Op>(A, tv, MatrixView<T>(cr_def.data(), m, n));
            keisan::triangular_product<Op>(A, tv, keisan::noalias(MatrixView<T>(cr_na.data(), m, n)));
            keisan::triangular_product<Op>(
                MatrixView<const T>(cr_alias.data(), m, n, a_ld),
                tv,
                MatrixView<T>(cr_alias.data(), m, n, a_ld));
        }

        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t c = 0; c < k; ++c) {
                EXPECT_TRUE(is_near(cl_def[i * k + c], ref_l[i * k + c], tol));
                EXPECT_TRUE(is_near(cl_na[i * k + c], ref_l[i * k + c], tol));
                EXPECT_TRUE(is_near(cl_alias[i * b_ld + c], ref_l[i * k + c], tol));
            }
        }
        for (std::size_t r = 0; r < m; ++r) {
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_TRUE(is_near(cr_def[r * n + i], ref_r[r * n + i], tol));
                EXPECT_TRUE(is_near(cr_na[r * n + i], ref_r[r * n + i], tol));
                EXPECT_TRUE(is_near(cr_alias[r * a_ld + i], ref_r[r * n + i], tol));
            }
        }
    };

    check_op.template operator()<TriangularOp::None>();
    check_op.template operator()<TriangularOp::Transpose>();
    if constexpr (keisan::detail::is_complex_v<T>) {
        check_op.template operator()<TriangularOp::ConjTranspose>();
    }
}

TEST(TriangularViewTest, TypeTraitsAndZeroOverhead) {
    KEISAN_CONTRACT("views.triangular");
    using LowerD = TriangularView<MatrixView<double>, TriangularMode::Lower>;
    using UpperConstD = TriangularView<MatrixView<const double>, TriangularMode::Upper>;
    using UnitLowerF = TriangularView<MatrixView<float, 4, 4>, TriangularMode::UnitLower>;
    using UnitUpperC = TriangularView<MatrixView<std::complex<double>>, TriangularMode::UnitUpper>;

    static_assert(std::is_trivially_copyable_v<LowerD>);
    static_assert(std::is_trivially_copyable_v<UpperConstD>);
    static_assert(std::is_trivially_copyable_v<UnitLowerF>);
    static_assert(std::is_trivially_copyable_v<UnitUpperC>);
    static_assert(sizeof(LowerD) == sizeof(MatrixView<double>));
    static_assert(sizeof(UpperConstD) == sizeof(MatrixView<const double>));
    static_assert(sizeof(UnitLowerF) == sizeof(MatrixView<float, 4, 4>));
    static_assert(sizeof(UnitUpperC) == sizeof(MatrixView<std::complex<double>>));

    static_assert(std::is_convertible_v<LowerD, TriangularView<MatrixView<const double>, TriangularMode::Lower>>);
    static_assert(std::is_convertible_v<UnitLowerF, TriangularView<MatrixView<const float>, TriangularMode::UnitLower>>);
    static_assert(!std::is_convertible_v<LowerD, UpperConstD>);
    static_assert(LowerD::mode == TriangularMode::Lower);
    static_assert(LowerD::is_lower && !LowerD::is_upper && !LowerD::is_unit);
    static_assert(UpperConstD::is_upper && !UpperConstD::is_lower && !UpperConstD::is_unit);
    static_assert(UnitLowerF::is_lower && !UnitLowerF::is_upper && UnitLowerF::is_unit);
    static_assert(UnitUpperC::is_upper && !UnitUpperC::is_lower && UnitUpperC::is_unit);

    SUCCEED();
}

TEST(TriangularViewTest, LeafKernelsCheckInvariants) {
    KEISAN_CONTRACT("views.triangular");
    using keisan::detail::TriangularCheckStatus;
    using keisan::detail::check_triangular_pivot_step;
    using keisan::detail::check_triangular_square;
    using keisan::detail::classify_triangular_access;
    using keisan::detail::effective_triangular_mode;

    EXPECT_EQ(check_triangular_square(4, 4), TriangularCheckStatus::ok);
    EXPECT_EQ(check_triangular_square(3, 4), TriangularCheckStatus::not_square);

    EXPECT_EQ(effective_triangular_mode(TriangularMode::Lower, TriangularOp::None), TriangularMode::Lower);
    EXPECT_EQ(effective_triangular_mode(TriangularMode::Lower, TriangularOp::Transpose), TriangularMode::Upper);
    EXPECT_EQ(effective_triangular_mode(TriangularMode::UnitUpper, TriangularOp::ConjTranspose), TriangularMode::UnitLower);

    TriangularAccess acc{};
    EXPECT_EQ(classify_triangular_access(TriangularMode::UnitLower, 3, 1, 1, acc), TriangularCheckStatus::ok);
    EXPECT_TRUE(acc.is_diag && acc.is_unit_diag && !acc.in_triangle);
    EXPECT_EQ(classify_triangular_access(TriangularMode::Lower, 3, 2, 0, acc), TriangularCheckStatus::ok);
    EXPECT_TRUE(acc.in_triangle && !acc.is_diag && !acc.is_unit_diag);
    EXPECT_EQ(classify_triangular_access(TriangularMode::Lower, 3, 0, 2, acc), TriangularCheckStatus::ok);
    EXPECT_FALSE(acc.in_triangle || acc.is_diag || acc.is_unit_diag);
    EXPECT_EQ(classify_triangular_access(TriangularMode::Upper, 3, 3, 0, acc), TriangularCheckStatus::out_of_bounds);

    EXPECT_EQ(check_triangular_pivot_step(true, false, true), StructuredSolveStatus::ok);
    EXPECT_EQ(check_triangular_pivot_step(false, false, true), StructuredSolveStatus::non_finite);
    EXPECT_EQ(check_triangular_pivot_step(false, true, true), StructuredSolveStatus::singular);
    EXPECT_EQ(check_triangular_pivot_step(false, true, false), StructuredSolveStatus::ok);
}

TEST(TriangularViewTest, RejectsNonSquareMatrixView) {
    KEISAN_CONTRACT("views.triangular");
#if defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS)
    GTEST_SKIP() << "Exception check requires checks and exceptions enabled";
#else
    std::vector<double> buf(12, 1.0);
    MatrixView<double> rect(buf.data(), 3, 4);
    EXPECT_THROW((TriangularView<MatrixView<double>, TriangularMode::Lower>(rect)), std::invalid_argument);
    EXPECT_THROW((TriangularView<MatrixView<double>, TriangularMode::Upper>(rect)), std::invalid_argument);
    EXPECT_THROW((TriangularView<MatrixView<double>, TriangularMode::UnitLower>(rect)), std::invalid_argument);
    EXPECT_THROW((TriangularView<MatrixView<double>, TriangularMode::UnitUpper>(rect)), std::invalid_argument);
#endif
}

TEST(TriangularViewTest, MatvecAllModesStridedPoisonedRealAndComplex) {
    KEISAN_CONTRACT("views.triangular.matvec");
    constexpr std::size_t n = 10;
    constexpr std::size_t ld = 13;

    std::vector<double> full_d(n * n);
    std::vector<double> x_d(n);
    for (std::size_t i = 0; i < n; ++i) {
        x_d[i] = 0.25 * static_cast<double>(i + 1) - 1.1;
        for (std::size_t j = 0; j < n; ++j) {
            full_d[i * n + j] = (i == j)
                ? (1.5 + 0.3 * static_cast<double>(i))
                : (0.1 * static_cast<double>(static_cast<int>(i * 3 - j * 2)) - 0.05);
        }
    }

    run_matvec_mode_check<double, TriangularMode::Lower>(full_d, n, ld, x_d, 1e-12);
    run_matvec_mode_check<double, TriangularMode::Upper>(full_d, n, ld, x_d, 1e-12);
    run_matvec_mode_check<double, TriangularMode::UnitLower>(full_d, n, ld, x_d, 1e-12);
    run_matvec_mode_check<double, TriangularMode::UnitUpper>(full_d, n, ld, x_d, 1e-12);

    using C = std::complex<double>;
    std::vector<C> full_c(n * n);
    std::vector<C> x_c(n);
    for (std::size_t i = 0; i < n; ++i) {
        x_c[i] = C(0.2 * static_cast<double>(i) - 0.7, 0.3 * static_cast<double>(n - i) - 1.2);
        for (std::size_t j = 0; j < n; ++j) {
            full_c[i * n + j] = (i == j)
                ? C(2.0 + 0.2 * static_cast<double>(i), -0.4 + 0.1 * static_cast<double>(i))
                : C(0.1 * static_cast<double>(static_cast<int>(i) - static_cast<int>(j)),
                    0.07 * static_cast<double>(static_cast<int>(i + j) - 5));
        }
    }

    run_matvec_mode_check<C, TriangularMode::Lower>(full_c, n, ld, x_c, 1e-12);
    run_matvec_mode_check<C, TriangularMode::Upper>(full_c, n, ld, x_c, 1e-12);
    run_matvec_mode_check<C, TriangularMode::UnitLower>(full_c, n, ld, x_c, 1e-12);
    run_matvec_mode_check<C, TriangularMode::UnitUpper>(full_c, n, ld, x_c, 1e-12);
}

TEST(TriangularViewTest, SolveAllModesStridedPoisonedRealAndComplex) {
    KEISAN_CONTRACT("views.triangular.solve");
    constexpr std::size_t n = 10;
    constexpr std::size_t ld = 13;

    std::vector<double> full_d(n * n);
    std::vector<double> x_d(n);
    for (std::size_t i = 0; i < n; ++i) {
        x_d[i] = 0.3 * static_cast<double>(i) - 1.4;
        for (std::size_t j = 0; j < n; ++j) {
            full_d[i * n + j] = (i == j)
                ? (2.5 + 0.2 * static_cast<double>(i))
                : (0.04 * static_cast<double>(static_cast<int>(i * 2 - j * 3)) - 0.02);
        }
    }

    run_solve_mode_check<double, TriangularMode::Lower>(full_d, n, ld, x_d, 1e-11);
    run_solve_mode_check<double, TriangularMode::Upper>(full_d, n, ld, x_d, 1e-11);
    run_solve_mode_check<double, TriangularMode::UnitLower>(full_d, n, ld, x_d, 1e-11);
    run_solve_mode_check<double, TriangularMode::UnitUpper>(full_d, n, ld, x_d, 1e-11);

    using C = std::complex<double>;
    std::vector<C> full_c(n * n);
    std::vector<C> x_c(n);
    for (std::size_t i = 0; i < n; ++i) {
        x_c[i] = C(0.25 * static_cast<double>(i) - 0.9, -0.2 * static_cast<double>(i) + 0.8);
        for (std::size_t j = 0; j < n; ++j) {
            full_c[i * n + j] = (i == j)
                ? C(3.0 + 0.1 * static_cast<double>(i), -0.5 + 0.05 * static_cast<double>(i))
                : C(0.03 * static_cast<double>(static_cast<int>(i) - static_cast<int>(j)),
                    0.02 * static_cast<double>(static_cast<int>(i + j) - 4));
        }
    }

    run_solve_mode_check<C, TriangularMode::Lower>(full_c, n, ld, x_c, 1e-11);
    run_solve_mode_check<C, TriangularMode::Upper>(full_c, n, ld, x_c, 1e-11);
    run_solve_mode_check<C, TriangularMode::UnitLower>(full_c, n, ld, x_c, 1e-11);
    run_solve_mode_check<C, TriangularMode::UnitUpper>(full_c, n, ld, x_c, 1e-11);
}

TEST(TriangularViewTest, SolveSingularAndNonFiniteLeaveOutputUntouched) {
    KEISAN_CONTRACT("views.triangular.solve");
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();

    // 1. Singular zero pivot (Lower, non-unit)
    {
        std::array<double, 9> mat{2.0, qnan, qnan, 1.0, 0.0, qnan, -1.0, 0.5, 3.0};
        std::array<double, 3> b{4.0, 5.0, 6.0};
        std::array<double, 3> x{7.0, 8.0, 9.0};
        TriangularView<MatrixView<const double>, TriangularMode::Lower> L(MatrixView<const double>(mat.data(), 3, 3));
        EXPECT_EQ(keisan::triangular_solve(L, std::span<const double>(b), std::span<double>(x)),
                  StructuredSolveStatus::singular);
        EXPECT_EQ(x, (std::array<double, 3>{7.0, 8.0, 9.0}));

        // In-place singular solve leaves b/x untouched
        std::array<double, 3> bx{4.0, 5.0, 6.0};
        EXPECT_EQ(keisan::triangular_solve(L, std::span<const double>(bx), std::span<double>(bx)),
                  StructuredSolveStatus::singular);
        EXPECT_EQ(bx, (std::array<double, 3>{4.0, 5.0, 6.0}));

        // Transpose singular solve leaves x untouched
        EXPECT_EQ(keisan::triangular_solve<TriangularOp::Transpose>(L, std::span<const double>(b), std::span<double>(x)),
                  StructuredSolveStatus::singular);
        EXPECT_EQ(x, (std::array<double, 3>{7.0, 8.0, 9.0}));
    }

    // 2. Non-finite pivot takes precedence over earlier zero pivot
    {
        std::array<double, 9> mat{0.0, qnan, qnan, 1.0, qnan, qnan, 0.0, 0.0, 1.0};
        std::array<double, 3> b{1.0, 2.0, 3.0};
        std::array<double, 3> x{-1.0, -2.0, -3.0};
        TriangularView<MatrixView<const double>, TriangularMode::Lower> L(MatrixView<const double>(mat.data(), 3, 3));
        EXPECT_EQ(keisan::triangular_solve(L, std::span<const double>(b), std::span<double>(x)),
                  StructuredSolveStatus::non_finite);
        EXPECT_EQ(x, (std::array<double, 3>{-1.0, -2.0, -3.0}));
    }

    // 3. Non-finite RHS leaves output untouched
    {
        std::array<double, 4> mat{2.0, qnan, 1.0, 3.0};
        std::array<double, 2> b{1.0, inf};
        std::array<double, 2> x{11.0, 22.0};
        TriangularView<MatrixView<const double>, TriangularMode::Lower> L(MatrixView<const double>(mat.data(), 2, 2));
        EXPECT_EQ(keisan::triangular_solve(L, std::span<const double>(b), std::span<double>(x)),
                  StructuredSolveStatus::non_finite);
        EXPECT_EQ(x, (std::array<double, 2>{11.0, 22.0}));
    }

    // 4. Non-finite off-diagonal in referenced triangle takes precedence over singular pivot
    {
        std::array<double, 9> mat{0.0, qnan, qnan, inf, 2.0, qnan, 0.0, 0.0, 1.0};
        std::array<double, 3> b{1.0, 2.0, 3.0};
        std::array<double, 3> x{5.0, 6.0, 7.0};
        TriangularView<MatrixView<const double>, TriangularMode::Lower> L(MatrixView<const double>(mat.data(), 3, 3));
        EXPECT_EQ(keisan::triangular_solve(L, std::span<const double>(b), std::span<double>(x)),
                  StructuredSolveStatus::non_finite);
        EXPECT_EQ(x, (std::array<double, 3>{5.0, 6.0, 7.0}));
    }

    // 5. Intermediate division overflow returns non_finite and leaves output untouched
    {
        std::array<double, 4> mat{1e-300, qnan, 0.0, 1.0};
        std::array<double, 2> b{1e200, 1.0};
        std::array<double, 2> x{42.0, 43.0};
        TriangularView<MatrixView<const double>, TriangularMode::Lower> L(MatrixView<const double>(mat.data(), 2, 2));
        EXPECT_EQ(keisan::triangular_solve(L, std::span<const double>(b), std::span<double>(x)),
                  StructuredSolveStatus::non_finite);
        EXPECT_EQ(x, (std::array<double, 2>{42.0, 43.0}));
    }

    // 6. Unit mode ignores zero/NaN on diagonal!
    {
        std::array<double, 4> mat{qnan, qnan, 2.0, 0.0};
        std::array<double, 2> b{3.0, 7.0};
        std::array<double, 2> x{0.0, 0.0};
        TriangularView<MatrixView<const double>, TriangularMode::UnitLower> UL(MatrixView<const double>(mat.data(), 2, 2));
        EXPECT_EQ(keisan::triangular_solve(UL, std::span<const double>(b), std::span<double>(x)),
                  StructuredSolveStatus::ok);
        EXPECT_DOUBLE_EQ(x[0], 3.0);
        EXPECT_DOUBLE_EQ(x[1], 1.0);
    }

    // 7. Complex zero pivot (0, 0) is singular; NaN imag part is non_finite
    {
        using C = std::complex<double>;
        std::array<C, 4> mat_sing{C(2.0, 1.0), C(qnan, qnan), C(0.5, -0.5), C(0.0, 0.0)};
        std::array<C, 2> b{C(1.0, 0.0), C(2.0, 1.0)};
        std::array<C, 2> x{C(9.0, 9.0), C(8.0, 8.0)};
        TriangularView<MatrixView<const C>, TriangularMode::Lower> L(MatrixView<const C>(mat_sing.data(), 2, 2));
        EXPECT_EQ(keisan::triangular_solve(L, std::span<const C>(b), std::span<C>(x)),
                  StructuredSolveStatus::singular);
        EXPECT_EQ(x[0], C(9.0, 9.0));
        EXPECT_EQ(x[1], C(8.0, 8.0));

        std::array<C, 4> mat_nf{C(2.0, 1.0), C(qnan, qnan), C(0.5, -0.5), C(1.0, qnan)};
        TriangularView<MatrixView<const C>, TriangularMode::Lower> Lnf(MatrixView<const C>(mat_nf.data(), 2, 2));
        EXPECT_EQ(keisan::triangular_solve(Lnf, std::span<const C>(b), std::span<C>(x)),
                  StructuredSolveStatus::non_finite);
        EXPECT_EQ(x[0], C(9.0, 9.0));
        EXPECT_EQ(x[1], C(8.0, 8.0));
    }
}

TEST(TriangularViewTest, ToDenseCopyAndScalePreserveUnreferencedEntries) {
    KEISAN_CONTRACT("views.triangular.to_dense");
    constexpr std::size_t n = 4;
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    std::vector<double> full{
        2.0, -3.0, 4.0, -5.0,
        1.5, 3.0, -2.5, 0.5,
        -0.5, 2.0, 4.0, 1.0,
        0.25, -1.0, 0.75, 5.0
    };

    // 1. to_dense (including in-place materialization & noalias)
    auto backed_ul = make_poisoned_backing<double, TriangularMode::UnitLower>(full, n, n);
    TriangularView<MatrixView<double>, TriangularMode::UnitLower> UL(MatrixView<double>(backed_ul.data(), n, n));
    std::vector<double> dense(n * n, qnan);
    std::vector<double> dense_na(n * n, qnan);
    {
        ZeroMallocGuard guard("TriangularView::to_dense");
        keisan::to_dense(UL, MatrixView<double>(dense.data(), n, n));
        keisan::to_dense(UL, keisan::noalias(MatrixView<double>(dense_na.data(), n, n)));
        keisan::to_dense(UL, MatrixView<double>(backed_ul.data(), n, n)); // in-place
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double exp = ref_tri_entry<double, TriangularMode::UnitLower>(full, n, i, j);
            EXPECT_DOUBLE_EQ(dense[i * n + j], exp);
            EXPECT_DOUBLE_EQ(dense_na[i * n + j], exp);
            EXPECT_DOUBLE_EQ(backed_ul[i * n + j], exp);
        }
    }

    // 2. triangular_copy strictly writes referenced triangle (leaves opposite & unit diag intact)
    auto src_buf = make_poisoned_backing<double, TriangularMode::UnitLower>(full, n, n);
    TriangularView<MatrixView<const double>, TriangularMode::UnitLower> src_ul(
        MatrixView<const double>(src_buf.data(), n, n));
    std::vector<double> dst_same(n * n, 99.0);
    std::vector<double> dst_trans(n * n, 77.0);
    {
        ZeroMallocGuard guard("TriangularView::triangular_copy");
        keisan::triangular_copy(
            src_ul, TriangularView<MatrixView<double>, TriangularMode::UnitLower>(MatrixView<double>(dst_same.data(), n, n)));
        keisan::triangular_copy<TriangularOp::Transpose>(
            src_ul,
            keisan::noalias(TriangularView<MatrixView<double>, TriangularMode::UnitUpper>(MatrixView<double>(dst_trans.data(), n, n))));
    }
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i > j) {
                EXPECT_DOUBLE_EQ(dst_same[i * n + j], full[i * n + j]);
                EXPECT_DOUBLE_EQ(dst_trans[j * n + i], full[i * n + j]);
                EXPECT_DOUBLE_EQ(dst_trans[i * n + j], 77.0);
            } else {
                EXPECT_DOUBLE_EQ(dst_same[i * n + j], 99.0);
                if (i == j) {
                    EXPECT_DOUBLE_EQ(dst_trans[i * n + j], 77.0);
                }
            }
        }
    }

    // 3. triangular_scale (out-of-place for unit mode, in-place for non-unit without touching opposite)
    std::vector<double> scaled_ul(n * n, qnan);
    keisan::triangular_scale(src_ul, 2.5, MatrixView<double>(scaled_ul.data(), n, n));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double exp = 2.5 * ref_tri_entry<double, TriangularMode::UnitLower>(full, n, i, j);
            EXPECT_DOUBLE_EQ(scaled_ul[i * n + j], exp);
        }
    }

    auto upper_buf = make_poisoned_backing<double, TriangularMode::Upper>(full, n, n);
    // Put sentinel in lower triangle to confirm in-place scale never touches it
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < i; ++j) upper_buf[i * n + j] = -123.0;
    }
    TriangularView<MatrixView<double>, TriangularMode::Upper> U(MatrixView<double>(upper_buf.data(), n, n));
    keisan::triangular_scale(U, -3.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            if (i <= j) {
                EXPECT_DOUBLE_EQ(upper_buf[i * n + j], -3.0 * full[i * n + j]);
            } else {
                EXPECT_DOUBLE_EQ(upper_buf[i * n + j], -123.0);
            }
        }
    }

    // Complex ConjTranspose copy
    using C = std::complex<double>;
    std::vector<C> c_src{C(1, 2), C(qnan, qnan), C(3, -4), C(5, 6)};
    std::vector<C> c_dst(4, C(88, 99));
    keisan::triangular_copy<TriangularOp::ConjTranspose>(
        TriangularView<MatrixView<const C>, TriangularMode::Lower>(MatrixView<const C>(c_src.data(), 2, 2)),
        TriangularView<MatrixView<C>, TriangularMode::Upper>(MatrixView<C>(c_dst.data(), 2, 2)));
    EXPECT_EQ(c_dst[0], C(1, -2));
    EXPECT_EQ(c_dst[1], C(3, 4));
    EXPECT_EQ(c_dst[2], C(88, 99));
    EXPECT_EQ(c_dst[3], C(5, -6));
}

TEST(TriangularViewTest, DenseProductsAllModesStridedPoisonedRealAndComplex) {
    KEISAN_CONTRACT("views.triangular.product");
    constexpr std::size_t n = 10;
    constexpr std::size_t ld = 13;

    std::vector<double> full_d(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            full_d[i * n + j] = (i == j)
                ? (1.8 + 0.15 * static_cast<double>(i))
                : (0.09 * static_cast<double>(static_cast<int>(i * 3 - j * 2)) - 0.04);
        }
    }

    run_product_mode_check<double, TriangularMode::Lower>(full_d, n, ld, 1e-11);
    run_product_mode_check<double, TriangularMode::Upper>(full_d, n, ld, 1e-11);
    run_product_mode_check<double, TriangularMode::UnitLower>(full_d, n, ld, 1e-11);
    run_product_mode_check<double, TriangularMode::UnitUpper>(full_d, n, ld, 1e-11);

    using C = std::complex<double>;
    std::vector<C> full_c(n * n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            full_c[i * n + j] = (i == j)
                ? C(2.1 + 0.1 * static_cast<double>(i), -0.3 + 0.08 * static_cast<double>(i))
                : C(0.08 * static_cast<double>(static_cast<int>(i) - static_cast<int>(j)),
                    -0.06 * static_cast<double>(static_cast<int>(i + j) - 6));
        }
    }

    run_product_mode_check<C, TriangularMode::Lower>(full_c, n, ld, 1e-11);
    run_product_mode_check<C, TriangularMode::Upper>(full_c, n, ld, 1e-11);
    run_product_mode_check<C, TriangularMode::UnitLower>(full_c, n, ld, 1e-11);
    run_product_mode_check<C, TriangularMode::UnitUpper>(full_c, n, ld, 1e-11);
}

TEST(TriangularViewTest, EmptyViewOperationsAreNoOps) {
    KEISAN_CONTRACT("views.triangular");
    MatrixView<double> empty_mat(nullptr, 0, 0);
    TriangularView<MatrixView<double>, TriangularMode::Lower> empty_tri(empty_mat);
    EXPECT_TRUE(empty_tri.empty());
    EXPECT_EQ(empty_tri.dim(), 0u);
    std::span<const double> x{};
    std::span<double> y{};
    keisan::matvec(empty_tri, x, y);
    EXPECT_EQ(keisan::triangular_solve(empty_tri, x, y), StructuredSolveStatus::ok);
    keisan::to_dense(empty_tri, empty_mat);
    keisan::triangular_copy(empty_tri, empty_tri);
    keisan::triangular_scale(empty_tri, 2.0);
    keisan::triangular_product(empty_tri, empty_mat, empty_mat);
    keisan::triangular_product(empty_mat, empty_tri, empty_mat);
}

} // namespace
