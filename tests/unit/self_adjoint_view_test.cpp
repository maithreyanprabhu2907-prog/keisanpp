#include <gtest/gtest.h>

#include <keisan/kcore.hpp>
#include <keisan/kmem.hpp>
#include <keisan/views.hpp>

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

using cd = std::complex<double>;
using cf = std::complex<float>;

static_assert(std::is_trivially_copyable_v<keisan::SelfAdjointView<keisan::MatrixView<double>, keisan::UpLo::Lower>>);
static_assert(std::is_trivially_copyable_v<keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Upper>>);
static_assert(std::is_trivially_copyable_v<keisan::SelfAdjointView<keisan::MatrixView<cd>, keisan::UpLo::Lower, true>>);
static_assert(std::is_trivially_copyable_v<keisan::SelfAdjointView<keisan::MatrixView<const cd, 4, 4>, keisan::UpLo::Upper, false>>);
static_assert(sizeof(keisan::SelfAdjointView<keisan::MatrixView<double>>) == sizeof(keisan::MatrixView<double>));

TEST(SelfAdjointViewTest, ConstructionValidationAndConstConversion) {
    std::array<double, 12> buf{};
    keisan::MatrixView<double> rect(buf.data(), 3, 4);
#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW(
        (keisan::SelfAdjointView<keisan::MatrixView<double>, keisan::UpLo::Lower>(rect)),
        std::invalid_argument);
    EXPECT_THROW(
        (keisan::SelfAdjointView<keisan::MatrixView<double>, keisan::UpLo::Upper>(rect)),
        std::invalid_argument);
#endif

    keisan::MatrixView<double> empty(nullptr, 0, 0);
    keisan::SelfAdjointView<keisan::MatrixView<double>, keisan::UpLo::Lower> empty_view(empty);
    EXPECT_TRUE(empty_view.empty());
    EXPECT_EQ(empty_view.rows(), 0u);
    EXPECT_EQ(empty_view.cols(), 0u);

    std::array<double, 9> sq_buf{1, 2, 3, 4, 5, 6, 7, 8, 9};
    keisan::MatrixView<double> sq(sq_buf.data(), 3, 3);
    keisan::SelfAdjointView<keisan::MatrixView<double>, keisan::UpLo::Lower> s_mut(sq);
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> s_const = s_mut;
    EXPECT_EQ(s_const.rows(), 3u);
    EXPECT_EQ(s_const.cols(), 3u);
    EXPECT_EQ(s_const.data(), sq_buf.data());
    EXPECT_TRUE(s_const.is_contiguous());
}

TEST(SelfAdjointViewTest, ElementAccessMirrorsStoredTriangleAndIgnoresPoison) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();

    // Lower: opposite (upper) triangle poisoned with NaN
    std::array<double, 9> low_buf{
        2.0, qnan, qnan,
        3.0, 5.0,  qnan,
        -1.0, 4.0, 7.0
    };
    keisan::MatrixView<const double> low_mv(low_buf.data(), 3, 3);
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> low(low_mv);
    EXPECT_DOUBLE_EQ(low(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(low(0, 1), 3.0);
    EXPECT_DOUBLE_EQ(low(1, 0), 3.0);
    EXPECT_DOUBLE_EQ(low(0, 2), -1.0);
    EXPECT_DOUBLE_EQ(low(2, 0), -1.0);
    EXPECT_DOUBLE_EQ(low(1, 2), 4.0);
    EXPECT_DOUBLE_EQ(low(2, 1), 4.0);
    EXPECT_DOUBLE_EQ(low(2, 2), 7.0);

    // Upper: opposite (lower) triangle poisoned with NaN
    std::array<double, 9> up_buf{
        2.0,  3.0, -1.0,
        qnan, 5.0,  4.0,
        qnan, qnan, 7.0
    };
    keisan::MatrixView<const double> up_mv(up_buf.data(), 3, 3);
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Upper> up(up_mv);
    EXPECT_DOUBLE_EQ(up(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(up(1, 0), 3.0);
    EXPECT_DOUBLE_EQ(up(0, 1), 3.0);
    EXPECT_DOUBLE_EQ(up(2, 0), -1.0);
    EXPECT_DOUBLE_EQ(up(0, 2), -1.0);
    EXPECT_DOUBLE_EQ(up(2, 1), 4.0);
    EXPECT_DOUBLE_EQ(up(1, 2), 4.0);
    EXPECT_DOUBLE_EQ(up(2, 2), 7.0);

    // Complex Hermitian: real diagonal projection & conjugation on mirrored entries
    const cd cnan(qnan, qnan);
    std::array<cd, 9> herm_low_buf{
        cd(2.0, 99.0),  cnan,           cnan,
        cd(3.0, -4.0),  cd(5.0, -42.0), cnan,
        cd(-1.0, 2.0),  cd(4.0, 1.5),   cd(7.0, 13.0)
    };
    keisan::MatrixView<const cd> h_low_mv(herm_low_buf.data(), 3, 3);
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower> h_low(h_low_mv);
    EXPECT_EQ(h_low(0, 0), cd(2.0, 0.0));
    EXPECT_EQ(h_low(1, 1), cd(5.0, 0.0));
    EXPECT_EQ(h_low(2, 2), cd(7.0, 0.0));
    EXPECT_EQ(h_low(1, 0), cd(3.0, -4.0));
    EXPECT_EQ(h_low(0, 1), cd(3.0, 4.0));
    EXPECT_EQ(h_low(2, 0), cd(-1.0, 2.0));
    EXPECT_EQ(h_low(0, 2), cd(-1.0, -2.0));

    // Complex symmetric (Hermitian = false): no conjugation, full diagonal kept
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower, false> sym_low(h_low_mv);
    EXPECT_EQ(sym_low(0, 0), cd(2.0, 99.0));
    EXPECT_EQ(sym_low(0, 1), cd(3.0, -4.0));
}

template<typename T>
std::vector<T> ref_matvec(
    const std::vector<T>& dense,
    std::size_t n,
    const std::vector<T>& x
) {
    std::vector<T> y(n, T{0});
    for (std::size_t i = 0; i < n; ++i) {
        T s{0};
        for (std::size_t j = 0; j < n; ++j) {
            s += dense[i * n + j] * x[j];
        }
        y[i] = s;
    }
    return y;
}

TEST(SelfAdjointViewTest, MatvecRealSymmetricLowerAndUpperIgnorePoisonAndVectorize) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    // Sizes covering scalar tail, exact SIMD width, and multiple SIMD blocks
    for (const std::size_t n : {0u, 1u, 3u, 4u, 7u, 8u, 13u}) {
        std::vector<double> full(n * n, 0.0);
        std::vector<double> low_buf(n * n, qnan);
        std::vector<double> up_buf(n * n, qnan);
        std::vector<double> x(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) {
            x[i] = static_cast<double>(i + 1) * 0.5 - 1.25;
            for (std::size_t j = 0; j <= i; ++j) {
                const double val = static_cast<double>((i + 1) * 3 + (j + 1) * 7) * 0.1 - 1.0;
                full[i * n + j] = val;
                full[j * n + i] = val;
                low_buf[i * n + j] = val;
                up_buf[j * n + i] = val;
            }
        }
        const auto expected = ref_matvec(full, n, x);

        keisan::MatrixView<const double> low_mv(low_buf.data(), n, n);
        keisan::MatrixView<const double> up_mv(up_buf.data(), n, n);
        keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> s_low(low_mv);
        keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Upper> s_up(up_mv);

        std::vector<double> y_low(n, -999.0);
        std::vector<double> y_up(n, -999.0);
        {
            ZeroMallocGuard guard("SelfAdjointView matvec");
            keisan::matvec(s_low, std::span<const double>(x), std::span<double>(y_low));
            keisan::matvec(s_up, std::span<const double>(x), std::span<double>(y_up));
        }
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(y_low[i], expected[i], 1e-12);
            EXPECT_NEAR(y_up[i], expected[i], 1e-12);
        }

        // noalias fast path
        std::vector<double> y_na(n, -999.0);
        keisan::matvec(s_low, std::span<const double>(x), keisan::noalias(y_na));
        for (std::size_t i = 0; i < n; ++i) {
            EXPECT_NEAR(y_na[i], expected[i], 1e-12);
        }

        // Aliased in-place (y == x) without noalias uses scratch/arena safely
        if (n > 0) {
            std::vector<double> alias_xy = x;
            keisan::matvec(s_low, std::span<const double>(alias_xy), std::span<double>(alias_xy));
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_NEAR(alias_xy[i], expected[i], 1e-12);
            }
            alias_xy = x;
            keisan::matvec(s_up, std::span<const double>(alias_xy), std::span<double>(alias_xy));
            for (std::size_t i = 0; i < n; ++i) {
                EXPECT_NEAR(alias_xy[i], expected[i], 1e-12);
            }
        }
    }
}

TEST(SelfAdjointViewTest, MatvecComplexHermitianAndStridedAndAliasing) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const cd cnan(qnan, qnan);
    constexpr std::size_t n = 5;
    constexpr std::size_t ld = 8;

    std::vector<cd> full(n * n, cd(0.0, 0.0));
    std::vector<cd> low_strided(n * ld, cnan);
    std::vector<cd> up_strided(n * ld, cnan);
    std::vector<cd> x(n);
    for (std::size_t i = 0; i < n; ++i) {
        x[i] = cd(static_cast<double>(i) * 0.3 - 0.5, static_cast<double>(i) * -0.2 + 0.4);
        const double diag_re = static_cast<double>(i + 1) * 1.5;
        full[i * n + i] = cd(diag_re, 0.0);
        // Poison imaginary part on diagonal; Hermitian mode must ignore it
        low_strided[i * ld + i] = cd(diag_re, 123.0 + static_cast<double>(i));
        up_strided[i * ld + i] = cd(diag_re, -77.0 - static_cast<double>(i));
        for (std::size_t j = 0; j < i; ++j) {
            const cd val(static_cast<double>(i * 2 + j) * 0.25 - 0.3,
                         static_cast<double>(i - j) * 0.4 - 0.2);
            full[i * n + j] = val;
            full[j * n + i] = std::conj(val);
            low_strided[i * ld + j] = val;
            up_strided[j * ld + i] = std::conj(val);
        }
    }
    const auto expected = ref_matvec(full, n, x);

    keisan::MatrixView<const cd> low_mv(low_strided.data(), n, n, ld);
    keisan::MatrixView<const cd> up_mv(up_strided.data(), n, n, ld);
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower> s_low(low_mv);
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Upper> s_up(up_mv);

    std::vector<cd> y_low(n, cnan);
    std::vector<cd> y_up(n, cnan);
    keisan::WorkspaceArena arena(1024);
    keisan::matvec(s_low, std::span<const cd>(x), std::span<cd>(y_low), arena);
    keisan::matvec(s_up, std::span<const cd>(x), std::span<cd>(y_up), arena);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(y_low[i].real(), expected[i].real(), 1e-12);
        EXPECT_NEAR(y_low[i].imag(), expected[i].imag(), 1e-12);
        EXPECT_NEAR(y_up[i].real(), expected[i].real(), 1e-12);
        EXPECT_NEAR(y_up[i].imag(), expected[i].imag(), 1e-12);
    }

    // Aliased y overlapping matrix storage itself (row 0 of matrix buffer)
    std::vector<cd> mat_alias = low_strided;
    keisan::MatrixView<const cd> mat_alias_mv(mat_alias.data(), n, n, ld);
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower> s_alias(mat_alias_mv);
    std::span<cd> y_in_mat(mat_alias.data(), n);
    keisan::matvec(s_alias, std::span<const cd>(x), y_in_mat);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(y_in_mat[i].real(), expected[i].real(), 1e-12);
        EXPECT_NEAR(y_in_mat[i].imag(), expected[i].imag(), 1e-12);
    }
}

template<typename T>
std::vector<T> ref_matmul(
    const std::vector<T>& A, std::size_t m, std::size_t k,
    const std::vector<T>& B, std::size_t n
) {
    std::vector<T> C(m * n, T{0});
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            T acc{0};
            for (std::size_t p = 0; p < k; ++p) {
                acc += A[i * k + p] * B[p * n + j];
            }
            C[i * n + j] = acc;
        }
    }
    return C;
}

TEST(SelfAdjointViewTest, ToDenseRealAndHermitianAndAliasing) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const cd cnan(qnan, qnan);
    constexpr std::size_t n = 4;

    std::vector<cd> full(n * n, cd(0.0, 0.0));
    std::vector<cd> low_buf(n * n, cnan);
    std::vector<cd> up_buf(n * n, cnan);
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(i + 1) * 2.0;
        full[i * n + i] = cd(d, 0.0);
        low_buf[i * n + i] = cd(d, 10.0 + static_cast<double>(i));
        up_buf[i * n + i] = cd(d, -20.0 - static_cast<double>(i));
        for (std::size_t j = 0; j < i; ++j) {
            const cd v(static_cast<double>(i + j + 1) * 0.5, static_cast<double>(i - j) * -0.75);
            full[i * n + j] = v;
            full[j * n + i] = std::conj(v);
            low_buf[i * n + j] = v;
            up_buf[j * n + i] = std::conj(v);
        }
    }

    std::vector<cd> dst_low(n * n, cnan);
    std::vector<cd> dst_up(n * n, cnan);
    keisan::MatrixView<const cd> low_mv(low_buf.data(), n, n);
    keisan::MatrixView<const cd> up_mv(up_buf.data(), n, n);
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower> s_low(low_mv);
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Upper> s_up(up_mv);

    {
        ZeroMallocGuard guard("SelfAdjointView to_dense");
        keisan::to_dense(s_low, keisan::MatrixView<cd>(dst_low.data(), n, n));
        keisan::to_dense(s_up, keisan::noalias(keisan::MatrixView<cd>(dst_up.data(), n, n)));
    }
    EXPECT_EQ(dst_low, full);
    EXPECT_EQ(dst_up, full);

    // Exact in-place materialization (C == S.matrix())
    std::vector<cd> inplace_low = low_buf;
    keisan::MatrixView<cd> ip_mv(inplace_low.data(), n, n);
    keisan::SelfAdjointView<keisan::MatrixView<cd>, keisan::UpLo::Lower> s_ip(ip_mv);
    keisan::to_dense(s_ip, ip_mv);
    EXPECT_EQ(inplace_low, full);

    // Partial overlap materialization (shifted destination in same buffer)
    std::vector<cd> big(n * n + 2, cnan);
    std::copy(low_buf.begin(), low_buf.end(), big.begin());
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower> s_part(
        keisan::MatrixView<const cd>(big.data(), n, n));
    keisan::MatrixView<cd> dst_part(big.data() + 2, n, n);
    keisan::to_dense(s_part, dst_part);
    for (std::size_t i = 0; i < n * n; ++i) {
        EXPECT_EQ(big[i + 2], full[i]);
    }
}

TEST(SelfAdjointViewTest, DenseProductsLeftAndRightRealAndComplexHermitian) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const cd cnan(qnan, qnan);
    constexpr std::size_t n = 6;
    constexpr std::size_t k = 5;
    constexpr std::size_t m = 4;

    // --- Real symmetric (Lower & Upper, strided) ---
    constexpr std::size_t s_ld = 9;
    std::vector<double> S_full(n * n, 0.0);
    std::vector<double> S_low_buf(n * s_ld, qnan);
    std::vector<double> S_up_buf(n * s_ld, qnan);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            const double val = static_cast<double>((i + 1) * 5 + (j + 1) * 2) * 0.1 - 0.8;
            S_full[i * n + j] = val;
            S_full[j * n + i] = val;
            S_low_buf[i * s_ld + j] = val;
            S_up_buf[j * s_ld + i] = val;
        }
    }
    std::vector<double> B(n * k);
    for (std::size_t i = 0; i < n * k; ++i) B[i] = static_cast<double>(i % 7) * 0.3 - 0.7;
    std::vector<double> A(m * n);
    for (std::size_t i = 0; i < m * n; ++i) A[i] = static_cast<double>(i % 5) * 0.4 - 0.6;

    const auto SB_ref = ref_matmul(S_full, n, n, B, k);
    const auto AS_ref = ref_matmul(A, m, n, S_full, n);

    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> s_low(
        keisan::MatrixView<const double>(S_low_buf.data(), n, n, s_ld));
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Upper> s_up(
        keisan::MatrixView<const double>(S_up_buf.data(), n, n, s_ld));

    std::vector<double> C_sb_low(n * k, qnan);
    std::vector<double> C_sb_up(n * k, qnan);
    std::vector<double> C_as_low(m * n, qnan);
    std::vector<double> C_as_up(m * n, qnan);
    {
        ZeroMallocGuard guard("SelfAdjointView products");
        keisan::self_adjoint_product(
            s_low, keisan::MatrixView<const double>(B.data(), n, k),
            keisan::MatrixView<double>(C_sb_low.data(), n, k));
        keisan::self_adjoint_product(
            s_up, keisan::MatrixView<const double>(B.data(), n, k),
            keisan::noalias(keisan::MatrixView<double>(C_sb_up.data(), n, k)));
        keisan::self_adjoint_product(
            keisan::MatrixView<const double>(A.data(), m, n), s_low,
            keisan::MatrixView<double>(C_as_low.data(), m, n));
        keisan::self_adjoint_product(
            keisan::MatrixView<const double>(A.data(), m, n), s_up,
            keisan::noalias(keisan::MatrixView<double>(C_as_up.data(), m, n)));
    }
    for (std::size_t i = 0; i < n * k; ++i) {
        EXPECT_NEAR(C_sb_low[i], SB_ref[i], 1e-12);
        EXPECT_NEAR(C_sb_up[i], SB_ref[i], 1e-12);
    }
    for (std::size_t i = 0; i < m * n; ++i) {
        EXPECT_NEAR(C_as_low[i], AS_ref[i], 1e-12);
        EXPECT_NEAR(C_as_up[i], AS_ref[i], 1e-12);
    }

    // Aliased in-place: S * B -> B, and A * S -> A
    std::vector<double> B_alias = B;
    keisan::self_adjoint_product(
        s_low, keisan::MatrixView<const double>(B_alias.data(), n, k),
        keisan::MatrixView<double>(B_alias.data(), n, k));
    for (std::size_t i = 0; i < n * k; ++i) {
        EXPECT_NEAR(B_alias[i], SB_ref[i], 1e-12);
    }
    std::vector<double> A_alias = A;
    keisan::self_adjoint_product(
        keisan::MatrixView<const double>(A_alias.data(), m, n), s_up,
        keisan::MatrixView<double>(A_alias.data(), m, n));
    for (std::size_t i = 0; i < m * n; ++i) {
        EXPECT_NEAR(A_alias[i], AS_ref[i], 1e-12);
    }

    // --- Complex Hermitian (Lower & Upper, poisoned opposite triangle & imag diagonal) ---
    std::vector<cd> H_full(n * n, cd(0.0, 0.0));
    std::vector<cd> H_low_buf(n * n, cnan);
    std::vector<cd> H_up_buf(n * n, cnan);
    for (std::size_t i = 0; i < n; ++i) {
        const double d = static_cast<double>(i + 1) * 1.1;
        H_full[i * n + i] = cd(d, 0.0);
        H_low_buf[i * n + i] = cd(d, 55.0 + static_cast<double>(i));
        H_up_buf[i * n + i] = cd(d, -33.0 - static_cast<double>(i));
        for (std::size_t j = 0; j < i; ++j) {
            const cd val(static_cast<double>(i + j) * 0.2 - 0.5,
                         static_cast<double>(i - j) * 0.35 - 0.1);
            H_full[i * n + j] = val;
            H_full[j * n + i] = std::conj(val);
            H_low_buf[i * n + j] = val;
            H_up_buf[j * n + i] = std::conj(val);
        }
    }
    std::vector<cd> Bc(n * k);
    for (std::size_t i = 0; i < n * k; ++i) {
        Bc[i] = cd(static_cast<double>(i % 5) * 0.25 - 0.5, static_cast<double>(i % 3) * -0.4 + 0.2);
    }
    std::vector<cd> Ac(m * n);
    for (std::size_t i = 0; i < m * n; ++i) {
        Ac[i] = cd(static_cast<double>(i % 6) * 0.3 - 0.7, static_cast<double>(i % 4) * 0.2 - 0.3);
    }
    const auto HB_ref = ref_matmul(H_full, n, n, Bc, k);
    const auto AH_ref = ref_matmul(Ac, m, n, H_full, n);

    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower> h_low(
        keisan::MatrixView<const cd>(H_low_buf.data(), n, n));
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Upper> h_up(
        keisan::MatrixView<const cd>(H_up_buf.data(), n, n));

    std::vector<cd> C_hb_low(n * k, cnan), C_hb_up(n * k, cnan);
    std::vector<cd> C_ah_low(m * n, cnan), C_ah_up(m * n, cnan);
    keisan::WorkspaceArena arena(4096);
    keisan::self_adjoint_product(h_low, keisan::MatrixView<const cd>(Bc.data(), n, k),
                                 keisan::MatrixView<cd>(C_hb_low.data(), n, k), arena);
    keisan::self_adjoint_product(h_up, keisan::MatrixView<const cd>(Bc.data(), n, k),
                                 keisan::MatrixView<cd>(C_hb_up.data(), n, k), arena);
    keisan::self_adjoint_product(keisan::MatrixView<const cd>(Ac.data(), m, n), h_low,
                                 keisan::MatrixView<cd>(C_ah_low.data(), m, n), arena);
    keisan::self_adjoint_product(keisan::MatrixView<const cd>(Ac.data(), m, n), h_up,
                                 keisan::MatrixView<cd>(C_ah_up.data(), m, n), arena);
    for (std::size_t i = 0; i < n * k; ++i) {
        EXPECT_NEAR(C_hb_low[i].real(), HB_ref[i].real(), 1e-12);
        EXPECT_NEAR(C_hb_low[i].imag(), HB_ref[i].imag(), 1e-12);
        EXPECT_NEAR(C_hb_up[i].real(), HB_ref[i].real(), 1e-12);
        EXPECT_NEAR(C_hb_up[i].imag(), HB_ref[i].imag(), 1e-12);
    }
    for (std::size_t i = 0; i < m * n; ++i) {
        EXPECT_NEAR(C_ah_low[i].real(), AH_ref[i].real(), 1e-12);
        EXPECT_NEAR(C_ah_low[i].imag(), AH_ref[i].imag(), 1e-12);
        EXPECT_NEAR(C_ah_up[i].real(), AH_ref[i].real(), 1e-12);
        EXPECT_NEAR(C_ah_up[i].imag(), AH_ref[i].imag(), 1e-12);
    }
}

TEST(SelfAdjointViewTest, StrictZeroMallocAndArenaFailureOnLargeAliasedOps) {
#if defined(KEISAN_STRICT_ZERO_MALLOC) && !defined(KEISAN_NO_EXCEPTIONS)
    constexpr std::size_t n = 160;
    std::vector<double> mat(n * n, 1.0);
    std::vector<double> vec(n, 1.0);
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> s(
        keisan::MatrixView<const double>(mat.data(), n, n));
    EXPECT_THROW(
        keisan::matvec(s, std::span<const double>(vec), std::span<double>(vec)),
        std::bad_alloc);

    constexpr std::size_t p = 36;
    std::vector<double> sbuf(p * p, 1.0);
    std::vector<double> bbuf(p * p, 1.0);
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> sp(
        keisan::MatrixView<const double>(sbuf.data(), p, p));
    EXPECT_THROW(
        keisan::self_adjoint_product(
            sp, keisan::MatrixView<const double>(bbuf.data(), p, p),
            keisan::MatrixView<double>(bbuf.data(), p, p)),
        std::bad_alloc);
#elif !defined(KEISAN_NO_EXCEPTIONS)
    keisan::WorkspaceArena tiny_arena(8);
    constexpr std::size_t n = 160;
    std::vector<double> mat(n * n, 1.0);
    std::vector<double> vec(n, 1.0);
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> s(
        keisan::MatrixView<const double>(mat.data(), n, n));
    EXPECT_THROW(
        keisan::matvec(s, std::span<const double>(vec), std::span<double>(vec), tiny_arena),
        std::length_error);

    constexpr std::size_t p = 36;
    std::vector<double> sbuf(p * p, 1.0);
    std::vector<double> bbuf(p * p, 1.0);
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> sp(
        keisan::MatrixView<const double>(sbuf.data(), p, p));
    EXPECT_THROW(
        keisan::self_adjoint_product(
            sp, keisan::MatrixView<const double>(bbuf.data(), p, p),
            keisan::MatrixView<double>(bbuf.data(), p, p), tiny_arena),
        std::length_error);
#else
    SUCCEED();
#endif
}

TEST(SelfAdjointViewTest, ComplexSymmetricNonHermitianMode) {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const cd cnan(qnan, qnan);
    constexpr std::size_t n = 3;
    constexpr std::size_t k = 2;

    std::vector<cd> full{
        cd(1.0, 2.0),  cd(3.0, -1.0), cd(0.5, 4.0),
        cd(3.0, -1.0), cd(5.0, -3.0), cd(2.0, 1.0),
        cd(0.5, 4.0),  cd(2.0, 1.0),  cd(-2.0, 6.0)
    };
    std::vector<cd> low_buf{
        cd(1.0, 2.0),  cnan,          cnan,
        cd(3.0, -1.0), cd(5.0, -3.0), cnan,
        cd(0.5, 4.0),  cd(2.0, 1.0),  cd(-2.0, 6.0)
    };
    std::vector<cd> up_buf{
        cd(1.0, 2.0),  cd(3.0, -1.0), cd(0.5, 4.0),
        cnan,          cd(5.0, -3.0), cd(2.0, 1.0),
        cnan,          cnan,          cd(-2.0, 6.0)
    };
    std::vector<cd> x{cd(1.0, -1.0), cd(2.0, 0.5), cd(-0.5, 3.0)};
    std::vector<cd> B{cd(1.0, 0.0), cd(0.0, 1.0), cd(-1.0, 2.0), cd(3.0, -1.0), cd(0.5, 0.5), cd(2.0, -2.0)};

    const auto mv_ref = ref_matvec(full, n, x);
    const auto sb_ref = ref_matmul(full, n, n, B, k);
    const auto as_ref = ref_matmul(B, k, n, full, n); // reuse B as 2x3

    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Lower, false> s_low(
        keisan::MatrixView<const cd>(low_buf.data(), n, n));
    keisan::SelfAdjointView<keisan::MatrixView<const cd>, keisan::UpLo::Upper, false> s_up(
        keisan::MatrixView<const cd>(up_buf.data(), n, n));

    std::vector<cd> y_low(n), y_up(n), d_low(n * n), sb_low(n * k), as_up(k * n);
    keisan::matvec(s_low, std::span<const cd>(x), std::span<cd>(y_low));
    keisan::matvec(s_up, std::span<const cd>(x), std::span<cd>(y_up));
    keisan::to_dense(s_low, keisan::MatrixView<cd>(d_low.data(), n, n));
    keisan::self_adjoint_product(s_low, keisan::MatrixView<const cd>(B.data(), n, k),
                                 keisan::MatrixView<cd>(sb_low.data(), n, k));
    keisan::self_adjoint_product(keisan::MatrixView<const cd>(B.data(), k, n), s_up,
                                 keisan::MatrixView<cd>(as_up.data(), k, n));

    EXPECT_EQ(d_low, full);
    for (std::size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(y_low[i].real(), mv_ref[i].real(), 1e-12);
        EXPECT_NEAR(y_low[i].imag(), mv_ref[i].imag(), 1e-12);
        EXPECT_NEAR(y_up[i].real(), mv_ref[i].real(), 1e-12);
        EXPECT_NEAR(y_up[i].imag(), mv_ref[i].imag(), 1e-12);
    }
    for (std::size_t i = 0; i < n * k; ++i) {
        EXPECT_NEAR(sb_low[i].real(), sb_ref[i].real(), 1e-12);
        EXPECT_NEAR(sb_low[i].imag(), sb_ref[i].imag(), 1e-12);
        EXPECT_NEAR(as_up[i].real(), as_ref[i].real(), 1e-12);
        EXPECT_NEAR(as_up[i].imag(), as_ref[i].imag(), 1e-12);
    }
}

TEST(SelfAdjointViewTest, RowColAccumulationScalarVsSimdParity) {
    // Verify scalar and SIMD leaf kernels agree across lengths and types.
    for (const std::size_t len : {0u, 1u, 3u, 4u, 7u, 8u, 11u, 16u, 19u}) {
        std::vector<double> row_d(len), x_d(len), y_sc_d(len), y_sv_d(len);
        std::vector<float> row_f(len), x_f(len), y_sc_f(len), y_sv_f(len);
        std::vector<std::int64_t> row_i(len), x_i(len), y_sc_i(len), y_sv_i(len);
        for (std::size_t j = 0; j < len; ++j) {
            row_d[j] = static_cast<double>(j) * 0.5 - 2.0;
            x_d[j] = static_cast<double>(j % 5) * 0.25 + 0.5;
            y_sc_d[j] = y_sv_d[j] = static_cast<double>(j) * 0.1;
            row_f[j] = static_cast<float>(row_d[j]);
            x_f[j] = static_cast<float>(x_d[j]);
            y_sc_f[j] = y_sv_f[j] = static_cast<float>(y_sc_d[j]);
            row_i[j] = static_cast<std::int64_t>(j) - 5;
            x_i[j] = static_cast<std::int64_t>(j * 3 + 1);
            y_sc_i[j] = y_sv_i[j] = static_cast<std::int64_t>(j);
        }
        double acc_sc_d = 0.0, acc_sv_d = 0.0;
        keisan::detail::self_adjoint_row_col_acc_scalar(row_d.data(), x_d.data(), y_sc_d.data(), 1.5, len, acc_sc_d);
        keisan::detail::self_adjoint_row_col_acc_simd(row_d.data(), x_d.data(), y_sv_d.data(), 1.5, len, acc_sv_d);
        EXPECT_NEAR(acc_sv_d, acc_sc_d, 1e-12);
        for (std::size_t j = 0; j < len; ++j) EXPECT_DOUBLE_EQ(y_sv_d[j], y_sc_d[j]);

        float acc_sc_f = 0.0f, acc_sv_f = 0.0f;
        keisan::detail::self_adjoint_row_col_acc_scalar(row_f.data(), x_f.data(), y_sc_f.data(), 1.5f, len, acc_sc_f);
        keisan::detail::self_adjoint_row_col_acc_simd(row_f.data(), x_f.data(), y_sv_f.data(), 1.5f, len, acc_sv_f);
        EXPECT_NEAR(acc_sv_f, acc_sc_f, 1e-5f);
        for (std::size_t j = 0; j < len; ++j) EXPECT_FLOAT_EQ(y_sv_f[j], y_sc_f[j]);

        std::int64_t acc_sc_i = 0, acc_sv_i = 0;
        keisan::detail::self_adjoint_row_col_acc_scalar(row_i.data(), x_i.data(), y_sc_i.data(), std::int64_t{7}, len, acc_sc_i);
        keisan::detail::self_adjoint_row_col_acc_simd(row_i.data(), x_i.data(), y_sv_i.data(), std::int64_t{7}, len, acc_sv_i);
        EXPECT_EQ(acc_sv_i, acc_sc_i);
        EXPECT_EQ(y_sv_i, y_sc_i);
    }
}

} // namespace
