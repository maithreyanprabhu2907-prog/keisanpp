#include "support/contract.hpp"

#include <keisan/kmem.hpp>
#include <keisan/ktensor.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>

TEST(ViewsKmemContract, StridedSpanSetupChecks) {
    KEISAN_CONTRACT("kmem.strided_span.contract", "kmem.validation.overflow");

    std::array<double, 8> buffer{};
    keisan::StridedSpan<double> empty(nullptr, 0, 0);
    EXPECT_EQ(empty.size(), 0u);
    EXPECT_EQ(empty.stride(), 0u);

    keisan::StridedSpan<double> valid(buffer.data(), 4, 2);
    EXPECT_EQ(valid.size(), 4u);
    EXPECT_EQ(valid.stride(), 2u);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    constexpr std::size_t max_size = std::numeric_limits<std::size_t>::max();
    EXPECT_THROW((keisan::StridedSpan<double>(nullptr, 1, 1)), std::invalid_argument);
    EXPECT_THROW((keisan::StridedSpan<double>(buffer.data(), 4, 0)), std::invalid_argument);
    EXPECT_THROW((keisan::StridedSpan<double>(buffer.data(), 2, max_size / 2 + 1)),
                 std::length_error);

    const auto sub = valid.subspan(1, 2);
    EXPECT_EQ(sub.size(), 2u);
    EXPECT_EQ(sub.data(), buffer.data() + 2);
    const auto tail = valid.subspan(4);
    EXPECT_TRUE(tail.empty());
    EXPECT_THROW((void)valid.subspan(5), std::out_of_range);
    EXPECT_THROW((void)valid.subspan(4, 1), std::out_of_range);
#elif defined(KEISAN_NO_CHECKS)
    constexpr std::size_t max_size = std::numeric_limits<std::size_t>::max();
    keisan::StridedSpan<double> unchecked(nullptr, 1, 0);
    EXPECT_EQ(unchecked.size(), 1u);
    EXPECT_EQ(unchecked.stride(), 0u);
    keisan::StridedSpan<double> overflowed(buffer.data(), 2, max_size / 2 + 1);
    EXPECT_EQ(overflowed.size(), 2u);
#endif

    static_assert(!noexcept(keisan::StridedSpan<double>(std::declval<double*>(), 1u, 1u)));
    static_assert(!noexcept(std::declval<const keisan::StridedSpan<double>&>().subspan(0u)));
    static_assert(noexcept(std::declval<const keisan::StridedSpan<double>&>()[0u]));
    static_assert(noexcept(std::declval<const keisan::StridedSpan<double>&>().begin()));
}

TEST(ViewsKmemContract, SoaBatchViewSetupChecks) {
    KEISAN_CONTRACT("tensor.batched_soa.strided_view");

    std::array<double, 24> buffer{};
    keisan::SoaBatchView<double, 4> view(buffer.data(), 4);
    EXPECT_EQ(view.batch_size(), 4u);
    EXPECT_EQ(view.component_stride(), 4u);
    EXPECT_EQ(view[3], buffer.data() + 12);
    EXPECT_EQ(view.component(2).size(), 4u);

    keisan::SoaBatchView<double, 4> empty(nullptr, 0);
    EXPECT_EQ(empty.batch_size(), 0u);
    keisan::SoaBatchView<double, 0> zero_components(nullptr, 4);
    EXPECT_EQ(zero_components.batch_size(), 4u);
    keisan::SoaBatchView<double, 4> valid_strided(buffer.data(), 4, 5);
    EXPECT_EQ(valid_strided.component_stride(), 5u);

#if !defined(KEISAN_NO_CHECKS) && !defined(KEISAN_NO_EXCEPTIONS)
    EXPECT_THROW((keisan::SoaBatchView<double, 4>(nullptr, 4)), std::invalid_argument);
    EXPECT_THROW((keisan::SoaBatchView<double, 4>(buffer.data(), 4, 3)), std::invalid_argument);
    EXPECT_THROW((keisan::SoaBatchView<double, 4>(nullptr, 4, 8)), std::invalid_argument);
#elif defined(KEISAN_NO_CHECKS)
    keisan::SoaBatchView<double, 4> unchecked(nullptr, 4, 3);
    EXPECT_EQ(unchecked.batch_size(), 4u);
    EXPECT_EQ(unchecked.component_stride(), 3u);
#endif

    static_assert(!noexcept(keisan::SoaBatchView<double, 4>(std::declval<double*>(), 4u)));
    static_assert(
        !noexcept(keisan::SoaBatchView<double, 4>(std::declval<double*>(), 4u, 8u))
    );
    static_assert(noexcept(std::declval<const keisan::SoaBatchView<double, 4>&>()[0u]));
    static_assert(
        noexcept(std::declval<const keisan::SoaBatchView<double, 4>&>().component(0u))
    );
}
