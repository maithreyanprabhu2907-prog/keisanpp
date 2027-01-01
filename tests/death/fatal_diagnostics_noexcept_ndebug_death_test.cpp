#ifndef KEISAN_NO_EXCEPTIONS
#define KEISAN_NO_EXCEPTIONS
#endif
#ifndef NDEBUG
#define NDEBUG
#endif

#include "support/contract.hpp"
#include "support/death_test.hpp"

#include <keisan/config/platform.hpp>

#include <cstddef>
#include <cstring>
#include <stdexcept>

TEST(FatalDiagnosticsNoExceptNdebugDeath, ThrowOrAbortEmitsDiagnosticUnderNoExceptionsAndNdebug) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
    EXPECT_EXIT(
        KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: diag_throw_or_abort_ndebug_sentinel"),
        ::testing::KilledBySignal(SIGABRT),
        "keisan: diag_throw_or_abort_ndebug_sentinel"
    );
}

TEST(FatalDiagnosticsNoExceptNdebugDeath, ThrowBadAllocEmitsDiagnosticUnderNoExceptionsAndNdebug) {
    KEISAN_CONTRACT("core.validation.size_mismatch", "kmem.aligned_allocator.zero_malloc_tracking");
    EXPECT_EXIT(
        KEISAN_THROW_BAD_ALLOC("keisan: diag_bad_alloc_ndebug_sentinel"),
        ::testing::KilledBySignal(SIGABRT),
        "keisan: diag_bad_alloc_ndebug_sentinel"
    );
}

TEST(FatalDiagnosticsNoExceptNdebugDeath, DeviceAssertEmitsDiagnosticUnderNoExceptionsAndNdebug) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
    bool cond = false;
    EXPECT_EXIT(
        KEISAN_DEVICE_ASSERT(cond, "keisan: diag_device_assert_ndebug_sentinel"),
        ::testing::KilledBySignal(SIGABRT),
        "keisan: diag_device_assert_ndebug_sentinel"
    );
}

TEST(FatalDiagnosticsNoExceptNdebugDeath, CheckSizeEqEmitsDiagnosticUnderNoExceptionsAndNdebug) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
#if defined(KEISAN_NO_CHECKS)
    GTEST_SKIP() << "KEISAN_CHECK_SIZE_EQ disabled under KEISAN_NO_CHECKS";
#else
    std::size_t a = 2;
    std::size_t b = 5;
    EXPECT_EXIT(
        KEISAN_CHECK_SIZE_EQ(a, b, "keisan: diag_size_eq_ndebug_sentinel"),
        ::testing::KilledBySignal(SIGABRT),
        "keisan: diag_size_eq_ndebug_sentinel"
    );
#endif
}

TEST(FatalDiagnosticsNoExceptNdebugDeath, ThrowOrAbortDynamicMessageBufferEmitsDiagnostic) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
    char buf[96] = {};
    static constexpr char kMsg[] = "keisan: dynamic_diag_buffer_sentinel";
    std::memcpy(buf, kMsg, sizeof(kMsg));
    EXPECT_EXIT(
        KEISAN_THROW_OR_ABORT(std::runtime_error, buf),
        ::testing::KilledBySignal(SIGABRT),
        "keisan: dynamic_diag_buffer_sentinel"
    );
}

TEST(FatalDiagnosticsNoExceptNdebugDeath, ThrowOrAbortNullMessageFallsBackSafely) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
    const char* null_msg = nullptr;
    EXPECT_EXIT(
        KEISAN_THROW_OR_ABORT(std::runtime_error, null_msg),
        ::testing::KilledBySignal(SIGABRT),
        "keisan: fatal error"
    );
}

TEST(FatalDiagnosticsNoExceptNdebugDeath, DefaultAssertIsCompiledOutUnderNdebug) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
    bool cond = false;
    KEISAN_ASSERT(cond);
    KEISAN_ASSERT_MSG(cond, "keisan: should_not_fire_under_ndebug");
    EXPECT_FALSE(cond);
}
