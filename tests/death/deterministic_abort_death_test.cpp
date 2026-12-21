#include "support/contract.hpp"
#include "support/death_test.hpp"

#include <keisan/kcore.hpp>
#include <keisan/kmem.hpp>
#include <keisan/views.hpp>

#include <array>
#include <cstddef>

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
