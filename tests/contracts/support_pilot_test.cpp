#include "support/contract.hpp"
#include "support/rng.hpp"
#include "support/zero_malloc.hpp"

#include <keisan/kmem.hpp>

#include <cstddef>
#include <cstdint>

TEST(SupportPilot, ContractIdAndZeroMallocTracking) {
    KEISAN_CONTRACT("kmem.aligned_allocator.zero_malloc_tracking");

#if !defined(KEISAN_TEST_NO_ALLOC_TRACKING)
    const std::size_t before = keisan_test::g_alloc_count.load(std::memory_order_acquire);
    keisan_test::g_track_allocs.store(true, std::memory_order_release);
    keisan::aligned_vector<double> values(16, 1.0);
    double* volatile data_sink = values.data();
    keisan_test::g_track_allocs.store(false, std::memory_order_release);
    const std::size_t after = keisan_test::g_alloc_count.load(std::memory_order_acquire);
    EXPECT_NE(data_sink, nullptr);
    EXPECT_GT(after, before);
#else
    keisan::aligned_vector<double> values(16, 1.0);
#endif

    double sum = 0.0;
    {
        ZeroMallocGuard guard("support_pilot_no_alloc");
        for (double value : values) {
            sum += value;
        }
    }
    EXPECT_DOUBLE_EQ(sum, 16.0);
}

TEST(SupportPilot, InfrastructureDeterministicRng) {
    const auto first = keisan_test::fixed_seed_sequence(8);
    const auto replay = keisan_test::fixed_seed_sequence(8);
    const auto other = keisan_test::fixed_seed_sequence(8, keisan_test::kDefaultSeed + 1);
    EXPECT_EQ(first, replay);
    EXPECT_NE(first, other);

    keisan_test::Rng a(keisan_test::kDefaultSeed);
    keisan_test::Rng b(keisan_test::kDefaultSeed);
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(a.uniform<std::uint64_t>(0, 1000), b.uniform<std::uint64_t>(0, 1000));
    }
}
