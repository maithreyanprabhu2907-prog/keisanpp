#include "support/contract.hpp"

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstring>

namespace {
int g_custom_assert_hits = 0;
const char* g_custom_assert_expr = nullptr;
} // namespace

#define KEISAN_ASSERT(expr)                                      \
    do {                                                         \
        if (!(expr)) {                                           \
            ++g_custom_assert_hits;                              \
            g_custom_assert_expr = #expr;                        \
        }                                                        \
    } while (false)

#include <keisan/kcore.hpp>
#include <keisan/kmem.hpp>
#include <keisan/views.hpp>

TEST(CustomAssertHook, DirectAssertAndAssertMsgRouteThroughCustomHook) {
    KEISAN_CONTRACT("core.validation.size_mismatch");
    g_custom_assert_hits = 0;
    g_custom_assert_expr = nullptr;

    bool cond_true = true;
    bool cond_false = false;

    KEISAN_ASSERT(cond_true);
    EXPECT_EQ(g_custom_assert_hits, 0);

    KEISAN_ASSERT(cond_false);
    EXPECT_EQ(g_custom_assert_hits, 1);
    ASSERT_NE(g_custom_assert_expr, nullptr);
    EXPECT_NE(std::strstr(g_custom_assert_expr, "cond_false"), nullptr);

    g_custom_assert_expr = nullptr;
    KEISAN_ASSERT_MSG(cond_false, "keisan: routed_to_one_arg_hook");
    EXPECT_EQ(g_custom_assert_hits, 2);
    ASSERT_NE(g_custom_assert_expr, nullptr);
    EXPECT_NE(std::strstr(g_custom_assert_expr, "cond_false"), nullptr);
}

TEST(CustomAssertHook, AssertNoAliasRoutesThroughCustomHook) {
    KEISAN_CONTRACT("core.expression.aliasing", "core.validation.size_mismatch");
#if defined(NDEBUG) || defined(KEISAN_NO_CHECKS) || defined(__SYCL_DEVICE_ONLY__)
    GTEST_SKIP() << "KEISAN_ASSERT_NO_ALIAS requires Debug builds without KEISAN_NO_CHECKS";
#else
    g_custom_assert_hits = 0;
    g_custom_assert_expr = nullptr;

    std::array<double, 4> buf{1.0, 2.0, 3.0, 4.0};
    KEISAN_ASSERT_NO_ALIAS(buf.data(), 3 * sizeof(double), buf.data() + 1, 3 * sizeof(double));
    EXPECT_EQ(g_custom_assert_hits, 1);
    EXPECT_NE(g_custom_assert_expr, nullptr);
#endif
}
