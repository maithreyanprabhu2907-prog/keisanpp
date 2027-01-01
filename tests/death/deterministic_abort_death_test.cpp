#include "support/contract.hpp"
#include "support/death_test.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/kcore.hpp>
#include <keisan/kmem.hpp>
#include <keisan/views.hpp>

#include <array>
#include <cstddef>
#include <cstdlib>
#include <new>

namespace {

void trigger_alias_abort() {
    std::array<double, 4> buf{1.0, 2.0, 3.0, 4.0};
    KEISAN_ASSERT_NO_ALIAS(buf.data(), 3 * sizeof(double), buf.data() + 1, 3 * sizeof(double));
}

void trigger_strided_oob_abort() {
    std::array<double, 3> a{1.0, 2.0, 3.0};
    keisan::StridedSpan<const double> span(a.data(), 3, 1);
    volatile double x = span[3];
    (void)x;
}

void trigger_matrix_view_oob_abort() {
    std::array<double, 4> buf{1.0, 2.0, 3.0, 4.0};
    keisan::MatrixView<double> mat(buf.data(), 2, 2);
    volatile double x = mat(2, 0);
    (void)x;
}

void trigger_noalias_same_type_overlap_abort() {
    std::array<double, 8> buf{1, 2, 3, 4, 5, 6, 7, 8};
    std::span<double> full(buf);
    keisan::noalias(full.subspan(1, 6)) <<= full.subspan(0, 6);
}

void trigger_noalias_expr_overlap_abort() {
    using namespace keisan::ops;
    std::array<double, 8> buf{1, 2, 3, 4, 5, 6, 7, 8};
    std::span<double> full(buf);
    keisan::noalias(full.subspan(1, 6)) <<= full.subspan(0, 6) * 2.0 + 1.0;
}

void trigger_noalias_compound_overlap_abort() {
    std::array<double, 8> buf{1, 2, 3, 4, 5, 6, 7, 8};
    std::span<double> full(buf);
    keisan::noalias(full.subspan(0, 6)) += full.subspan(1, 6);
}

void trigger_noalias_exact_self_overlap_abort() {
    std::array<double, 8> buf{1, 2, 3, 4, 5, 6, 7, 8};
    keisan::noalias(buf) <<= buf;
}

void trigger_noalias_strided_compound_overlap_abort() {
    std::array<double, 8> buf{1, 2, 3, 4, 5, 6, 7, 8};
    keisan::StridedSpan<double> ss(buf.data(), 4, 2);
    std::span<const double> src(buf.data() + 1, 4);
    keisan::noalias(ss) += src;
}

void trigger_noalias_matvec_yx_overlap_abort() {
    std::array<double, 16> A_buf{};
    std::array<double, 4> buf{1, 2, 3, 4};
    keisan::MatrixView<const double> A(A_buf.data(), 4, 4);
    keisan::matvec(A, std::span<const double>(buf), keisan::noalias(buf));
}

void trigger_noalias_matvec_yA_overlap_abort() {
    std::array<double, 16> A_buf{};
    std::array<double, 4> x{1, 2, 3, 4};
    keisan::MatrixView<const double> A(A_buf.data(), 4, 4);
    keisan::matvec(A, std::span<const double>(x), keisan::noalias(std::span<double>(A_buf.data(), 4)));
}

void trigger_noalias_matvec_transposed_overlap_abort() {
    std::array<double, 16> A_buf{};
    std::array<double, 4> buf{1, 2, 3, 4};
    keisan::MatrixView<const double> A(A_buf.data(), 4, 4);
    keisan::matvec_transposed(A, std::span<const double>(buf), keisan::noalias(buf));
}

void trigger_noalias_gemm_cA_overlap_abort() {
    std::array<double, 16> A_buf{};
    std::array<double, 16> B_buf{};
    keisan::MatrixView<const double> A(A_buf.data(), 4, 4);
    keisan::MatrixView<const double> B(B_buf.data(), 4, 4);
    keisan::MatrixView<double> C(A_buf.data(), 4, 4);
    keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans, 1.0, A, B, 0.0, keisan::noalias(C));
}

void trigger_noalias_gemm_cB_overlap_abort() {
    std::array<double, 16> A_buf{};
    std::array<double, 16> B_buf{};
    keisan::MatrixView<const double> A(A_buf.data(), 4, 4);
    keisan::MatrixView<const double> B(B_buf.data(), 4, 4);
    keisan::MatrixView<double> C(B_buf.data(), 4, 4);
    keisan::gemm(keisan::Transpose::NoTrans, keisan::Transpose::NoTrans, 1.0, A, B, 0.0, keisan::noalias(C));
}

void trigger_noalias_contract_axis_overlap_abort() {
    std::array<double, 4> op_buf{1, 0, 0, 1};
    std::array<double, 8> buf{1, 2, 3, 4, 5, 6, 7, 8};
    keisan::MatrixView<const double> op(op_buf.data(), 2, 2);
    keisan::TensorView3D<const double> in_v(buf.data(), 2, 2, 2);
    keisan::TensorView3D<double> out_v(buf.data(), 2, 2, 2);
    keisan::contract_axis<keisan::Axis::X>(op, in_v, keisan::noalias(out_v));
}

void trigger_noalias_contract_axis_batched_cross_overlap_abort() {
    std::array<double, 4> op_buf{1, 0, 0, 1};
    std::array<double, 16> buf{};
    keisan::MatrixView<const double> op(op_buf.data(), 2, 2);
    std::array<keisan::TensorView3D<const double>, 2> in_v{
        keisan::TensorView3D<const double>(buf.data(), 2, 2, 2),
        keisan::TensorView3D<const double>(buf.data() + 8, 2, 2, 2)
    };
    std::array<keisan::TensorView3D<double>, 2> out_v{
        keisan::TensorView3D<double>(buf.data() + 8, 2, 2, 2),
        keisan::TensorView3D<double>(buf.data(), 2, 2, 2)
    };
    keisan::contract_axis_batched<keisan::Axis::X>(
        op,
        std::span<const keisan::TensorView3D<const double>>(in_v),
        keisan::noalias(std::span<keisan::TensorView3D<double>>(out_v)));
}

void trigger_noalias_contract_nd_overlap_abort() {
    std::array<double, 6> a_buf{1, 2, 3, 4, 5, 6};
    std::array<double, 6> b_buf{7, 8, 9, 10, 11, 12};
    keisan::TensorViewND<const double, 2> A(a_buf.data(), {2, 3});
    keisan::TensorViewND<const double, 2> B(b_buf.data(), {3, 2});
    keisan::TensorViewND<double, 2> C(a_buf.data(), {2, 2});
    keisan::contract_nd(A, B, keisan::noalias(C), std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0});
}

void trigger_noalias_contract_nd_neg_stride_overlap_abort() {
    std::array<double, 8> buf{1, 2, 3, 4, 5, 6, 7, 8};
    std::array<double, 6> b_buf{7, 8, 9, 10, 11, 12};
    const std::array<std::size_t, 2> rev_sh{2, 3};
    const std::array<std::ptrdiff_t, 2> rev_st{-3, -1};
    // A_rev covers buf[0..5], C covers buf[3..6] -> true overlap
    keisan::TensorViewND<const double, 2> A_rev(buf.data() + 5, rev_sh, rev_st);
    keisan::TensorViewND<const double, 2> B(b_buf.data(), {3, 2});
    keisan::TensorViewND<double, 2> C(buf.data() + 3, {2, 2});
    keisan::contract_nd(A_rev, B, keisan::noalias(C), std::array<std::size_t, 1>{1}, std::array<std::size_t, 1>{0});
}

void trigger_noalias_self_adjoint_matvec_overlap_abort() {
    std::array<double, 16> s_buf{};
    std::array<double, 4> x{1, 2, 3, 4};
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> S(
        keisan::MatrixView<const double>(s_buf.data(), 4, 4));
    keisan::matvec(S, std::span<const double>(x), keisan::noalias(x));
}

void trigger_noalias_self_adjoint_product_left_overlap_abort() {
    std::array<double, 16> s_buf{};
    std::array<double, 16> b_buf{};
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> S(
        keisan::MatrixView<const double>(s_buf.data(), 4, 4));
    keisan::MatrixView<const double> B(b_buf.data(), 4, 4);
    keisan::MatrixView<double> C(b_buf.data(), 4, 4);
    keisan::self_adjoint_product(S, B, keisan::noalias(C));
}

void trigger_noalias_self_adjoint_product_right_overlap_abort() {
    std::array<double, 16> s_buf{};
    std::array<double, 16> a_buf{};
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Upper> S(
        keisan::MatrixView<const double>(s_buf.data(), 4, 4));
    keisan::MatrixView<const double> A(a_buf.data(), 4, 4);
    keisan::MatrixView<double> C(s_buf.data(), 4, 4);
    keisan::self_adjoint_product(A, S, keisan::noalias(C));
}

void trigger_noalias_self_adjoint_to_dense_overlap_abort() {
    std::array<double, 16> s_buf{};
    keisan::SelfAdjointView<keisan::MatrixView<const double>, keisan::UpLo::Lower> S(
        keisan::MatrixView<const double>(s_buf.data(), 4, 4));
    keisan::MatrixView<double> C(s_buf.data(), 4, 4);
    keisan::to_dense(S, keisan::noalias(C));
}

} // namespace

TEST(DeterministicAbortDeath, AssertNoAliasAbortsOnOverlap) {
    KEISAN_CONTRACT("core.expression.aliasing");

#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_alias_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasSameTypeOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing");

#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_same_type_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasExprOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing");

#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_expr_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasCompoundOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing");

#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_compound_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasExactSelfOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing");

#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_exact_self_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasStridedCompoundOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing");

#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_strided_compound_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, StridedSpanOutOfBoundsOperatorAbortsInDebug) {
    KEISAN_CONTRACT("kmem.strided_span.contract");

#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_strided_oob_abort());
#endif
}

TEST(DeterministicAbortDeath, MatrixViewOutOfBoundsAbortsInDebug) {
    KEISAN_CONTRACT("views.matrix.contract");

#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_matrix_view_oob_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasMatvecYXOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.matrix.matvec");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_matvec_yx_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasMatvecYAOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.matrix.matvec");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_matvec_yA_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasMatvecTransposedOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.matrix.matvec");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_matvec_transposed_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasGemmCAOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.matrix.gemm");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_gemm_cA_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasGemmCBOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.matrix.gemm");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_gemm_cB_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasContractAxisOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.tensor3d.contract");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_contract_axis_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasContractAxisBatchedCrossOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "tensor.contract_axis_batched.aliasing");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_contract_axis_batched_cross_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasContractNdOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "tensor.contract_nd.reference");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_contract_nd_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasContractNdNegStrideOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "tensor.contract_nd.reference");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_contract_nd_neg_stride_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasSelfAdjointMatvecOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.self_adjoint");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_self_adjoint_matvec_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasSelfAdjointProductLeftOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.self_adjoint");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_self_adjoint_product_left_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasSelfAdjointProductRightOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.self_adjoint");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_self_adjoint_product_right_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasSelfAdjointToDenseOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.self_adjoint");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    KEISAN_EXPECT_ABORT(trigger_noalias_self_adjoint_to_dense_overlap_abort());
#endif
}

TEST(DeterministicAbortDeath, NoAliasDiagonalMatvecOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.diagonal.matvec");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 4> d{1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> buf{1.0, 2.0, 3.0, 4.0};
        keisan::matvec(keisan::DiagonalView<const double>(d), std::span<const double>(buf), keisan::noalias(buf));
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, NoAliasDiagonalSolveOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.diagonal.solve");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 4> d{1.0, 2.0, 3.0, 4.0};
        std::array<double, 4> buf{1.0, 2.0, 3.0, 4.0};
        (void)keisan::diagonal_solve(
            keisan::DiagonalView<const double>(d), std::span<const double>(buf), keisan::noalias(buf));
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, NoAliasDiagonalLeftScaleOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.diagonal.scale");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 2> d{1.0, 2.0};
        std::array<double, 4> a{1.0, 2.0, 3.0, 4.0};
        keisan::MatrixView<double> M(a.data(), 2, 2);
        keisan::diagonal_left_scale(
            keisan::DiagonalView<const double>(d), keisan::MatrixView<const double>(M), keisan::noalias(M));
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, NoAliasDiagonalRightScaleOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.diagonal.scale");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 2> d{1.0, 2.0};
        std::array<double, 4> a{1.0, 2.0, 3.0, 4.0};
        keisan::MatrixView<double> M(a.data(), 2, 2);
        keisan::diagonal_right_scale(
            keisan::MatrixView<const double>(M), keisan::DiagonalView<const double>(d), keisan::noalias(M));
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, NoAliasDiagonalToDenseOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.diagonal.to_dense");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 9> m{1, 0, 0, 0, 2, 0, 0, 0, 3};
        keisan::MatrixView<double> M(m.data(), 3, 3);
        keisan::DiagonalView<const double> D(keisan::StridedSpan<const double>(m.data(), 3, 4));
        keisan::to_dense(D, keisan::noalias(M));
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, NoAliasTriangularMatvecOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.triangular.matvec");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 4> t{2.0, 0.0, 1.0, 3.0};
        std::array<double, 2> x{1.0, 2.0};
        keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower> L(
            keisan::MatrixView<const double>(t.data(), 2, 2));
        keisan::matvec(L, std::span<const double>(x), keisan::noalias(x));
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, NoAliasTriangularSolveOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.triangular.solve");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 4> t{2.0, 0.0, 1.0, 3.0};
        std::array<double, 2> b{1.0, 2.0};
        keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower> L(
            keisan::MatrixView<const double>(t.data(), 2, 2));
        const auto st = keisan::triangular_solve(L, std::span<const double>(b), keisan::noalias(b));
        (void)st;
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, NoAliasTriangularToDenseOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.triangular.to_dense");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 4> t{2.0, 0.0, 1.0, 3.0};
        keisan::MatrixView<double> M(t.data(), 2, 2);
        keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower> L{
            keisan::MatrixView<const double>(M)};
        keisan::to_dense(L, keisan::noalias(M));
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, NoAliasTriangularProductOverlapAbortsInDebug) {
    KEISAN_CONTRACT("core.expression.aliasing", "views.triangular.product");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    auto run = [] {
        std::array<double, 4> t{2.0, 0.0, 1.0, 3.0};
        std::array<double, 4> b{1.0, 2.0, 3.0, 4.0};
        keisan::TriangularView<keisan::MatrixView<const double>, keisan::TriangularMode::Lower> L(
            keisan::MatrixView<const double>(t.data(), 2, 2));
        keisan::MatrixView<double> B(b.data(), 2, 2);
        keisan::triangular_product(L, keisan::MatrixView<const double>(B), keisan::noalias(B));
    };
    KEISAN_EXPECT_ABORT(run());
#endif
}

TEST(DeterministicAbortDeath, ThrowBadAllocPreservesDiagnosticAndCatchability) {
    KEISAN_CONTRACT("core.validation.size_mismatch", "kmem.aligned_allocator.zero_malloc_tracking");
#if defined(KEISAN_NO_EXCEPTIONS) || defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Requires exceptions enabled and non-TSan death-test environment";
#else
    auto run = [] {
        try {
            KEISAN_THROW_BAD_ALLOC("keisan: bad_alloc_diag_sentinel");
        } catch (const std::bad_alloc&) {
            std::_Exit(42);
        }
        std::_Exit(1);
    };
    EXPECT_EXIT(
        run(),
        ::testing::ExitedWithCode(42),
        "keisan: bad_alloc_diag_sentinel"
    );
#endif
}

TEST(DeterministicAbortDeath, ThrowBadAllocIsZeroMallocSafe) {
    KEISAN_CONTRACT("core.validation.size_mismatch", "kmem.aligned_allocator.zero_malloc_tracking");
#if defined(KEISAN_NO_EXCEPTIONS) || defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Requires exceptions enabled and non-TSan death-test environment";
#else
    auto run = [] {
        bool caught = false;
        {
            ZeroMallocGuard guard("keisan_throw_bad_alloc_diag");
            try {
                KEISAN_THROW_BAD_ALLOC("keisan: zero_malloc_bad_alloc_sentinel");
            } catch (const std::bad_alloc&) {
                caught = true;
            }
        }
        std::_Exit(caught ? 42 : 1);
    };
    EXPECT_EXIT(
        run(),
        ::testing::ExitedWithCode(42),
        "keisan: zero_malloc_bad_alloc_sentinel"
    );
#endif
}

TEST(DeterministicAbortDeath, DefaultAssertMsgEmitsDiagnosticAndAbortsInDebug) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(KEISAN_NO_EXCEPTIONS) || \
    defined(__SANITIZE_THREAD__)
    GTEST_SKIP() << "Abort death tests require Debug assertions without TSan/NO_CHECKS/NO_EXCEPTIONS";
#else
    bool cond = false;
    EXPECT_EXIT(
        KEISAN_ASSERT_MSG(cond, "keisan: assert_msg_diag_sentinel"),
        ::testing::KilledBySignal(SIGABRT),
        "keisan: assert_msg_diag_sentinel"
    );
#endif
}
