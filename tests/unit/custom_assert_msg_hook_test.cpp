#include "support/contract.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {
int g_custom_assert_msg_hits = 0;
const char* g_custom_assert_last_msg = nullptr;
bool g_custom_assert_exit_on_fail = false;
} // namespace

#define KEISAN_ASSERT_MSG(expr, msg)                             \
    do {                                                         \
        if (!(expr)) {                                           \
            ++g_custom_assert_msg_hits;                          \
            g_custom_assert_last_msg = (msg);                    \
            if (g_custom_assert_exit_on_fail) {                  \
                const char* m_ = (msg);                          \
                if (m_ != nullptr) {                             \
                    (void)std::fputs(m_, stderr);                \
                    (void)std::fputc('\n', stderr);              \
                }                                                \
                (void)std::fflush(stderr);                       \
                std::_Exit(77);                                  \
            }                                                    \
        }                                                        \
    } while (false)

#include <keisan/kcore.hpp>
#include <keisan/kmem.hpp>
#include <keisan/views.hpp>

TEST(CustomAssertMsgHook, DirectAssertMsgAndAssertCaptureMessage) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
    g_custom_assert_msg_hits = 0;
    g_custom_assert_last_msg = nullptr;
    g_custom_assert_exit_on_fail = false;

    bool cond_true = true;
    bool cond_false = false;

    KEISAN_ASSERT_MSG(cond_true, "keisan: should_not_trigger");
    EXPECT_EQ(g_custom_assert_msg_hits, 0);

    KEISAN_ASSERT_MSG(cond_false, "keisan: custom_msg_hook_sentinel");
    EXPECT_EQ(g_custom_assert_msg_hits, 1);
    ASSERT_NE(g_custom_assert_last_msg, nullptr);
    EXPECT_STREQ(g_custom_assert_last_msg, "keisan: custom_msg_hook_sentinel");

    g_custom_assert_last_msg = nullptr;
    KEISAN_ASSERT(cond_false);
    EXPECT_EQ(g_custom_assert_msg_hits, 2);
    ASSERT_NE(g_custom_assert_last_msg, nullptr);
    EXPECT_NE(std::strstr(g_custom_assert_last_msg, "cond_false"), nullptr);
}

TEST(CustomAssertMsgHook, AliasAndStridedSpanOobPassMessageToHook) {
    KEISAN_CONTRACT("core.expression.aliasing", "kmem.strided_span.contract");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(__SYCL_DEVICE_ONLY__)
    GTEST_SKIP() << "Requires Debug builds without KEISAN_NO_CHECKS";
#else
    g_custom_assert_msg_hits = 0;
    g_custom_assert_last_msg = nullptr;
    g_custom_assert_exit_on_fail = false;

    std::array<double, 4> buf{1.0, 2.0, 3.0, 4.0};
    KEISAN_ASSERT_NO_ALIAS(buf.data(), 3 * sizeof(double), buf.data() + 1, 3 * sizeof(double));
    EXPECT_EQ(g_custom_assert_msg_hits, 1);
    ASSERT_NE(g_custom_assert_last_msg, nullptr);
    EXPECT_STREQ(g_custom_assert_last_msg, "keisan: memory ranges must not alias or overflow");

#if !defined(__SANITIZE_THREAD__) && !defined(_WIN32)
    auto trigger_oob = [] {
        g_custom_assert_exit_on_fail = true;
        std::array<double, 3> a{1.0, 2.0, 3.0};
        keisan::StridedSpan<const double> span(a.data(), 3, 1);
        volatile double x = span[3];
        (void)x;
        std::_Exit(1);
    };
    EXPECT_EXIT(
        trigger_oob(),
        ::testing::ExitedWithCode(77),
        "keisan: StridedSpan index out of bounds"
    );
#endif
#endif
}
