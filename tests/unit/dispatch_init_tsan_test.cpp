#include <gtest/gtest.h>

#include <keisan/dispatch.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <thread>
#include <vector>

// Dedicated binary so keisan::dispatch's one-time initialization state is
// guaranteed uninitialized when all threads cross the start barrier.
TEST(RuntimeDispatchInitTsanTest, ColdInitAcrossThreadsIsRaceFree) {
    constexpr int kThreads = 16;
    constexpr std::size_t kN = 131;

    std::array<double, kN> a{};
    std::array<double, kN> b{};
    a.fill(1.25);
    b.fill(0.8);

    std::array<double, 4 * 5> mat{};
    std::array<double, 5> x{};
    mat.fill(0.5);
    x.fill(2.0);

    std::array<std::size_t, 3> rp = {0, 2, 5};
    std::array<std::size_t, 5> ci = {0, 3, 1, 2, 4};
    std::array<double, 5> vals = {1.0, 2.0, 3.0, 4.0, 5.0};

    std::array<double, 2 * 3 * 8> in_dg{};
    std::array<double, 3 * 2> op_dg{};
    in_dg.fill(0.25);
    op_dg.fill(1.0);

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};

    std::array<keisan::dispatch::IsaTier, kThreads> tiers{};
    std::array<double, kThreads> dot_results{};
    std::array<double, kThreads> mv_results{};
    std::array<double, kThreads> spmv_results{};
    std::array<double, kThreads> ca_results{};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            const auto idx = static_cast<std::size_t>(t);
            std::array<double, 4> y_mv{};
            std::array<double, 2> y_spmv{};
            std::array<double, 3 * 3 * 8> y_ca{};

            ready.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
            }

            // Race directly on cold initialization across all 4 entry points.
            if ((t & 3) == 0) {
                dot_results[idx] = keisan::dispatch::dot(a.data(), b.data(), kN);
                keisan::dispatch::matvec(mat.data(), x.data(), y_mv.data(), 4, 5);
                keisan::dispatch::spmv(2, 5, rp.data(), ci.data(), vals.data(), x.data(), y_spmv.data());
                keisan::dispatch::contract_axis(
                    in_dg.data(), y_ca.data(), 8, 8, 1, 3, 2, 3, op_dg.data(), 2, false
                );
            } else if ((t & 3) == 1) {
                keisan::dispatch::matvec(mat.data(), x.data(), y_mv.data(), 4, 5);
                dot_results[idx] = keisan::dispatch::dot(a.data(), b.data(), kN);
                keisan::dispatch::contract_axis(
                    in_dg.data(), y_ca.data(), 8, 8, 1, 3, 2, 3, op_dg.data(), 2, false
                );
                keisan::dispatch::spmv(2, 5, rp.data(), ci.data(), vals.data(), x.data(), y_spmv.data());
            } else if ((t & 3) == 2) {
                keisan::dispatch::spmv(2, 5, rp.data(), ci.data(), vals.data(), x.data(), y_spmv.data());
                keisan::dispatch::contract_axis(
                    in_dg.data(), y_ca.data(), 8, 8, 1, 3, 2, 3, op_dg.data(), 2, false
                );
                dot_results[idx] = keisan::dispatch::dot(a.data(), b.data(), kN);
                keisan::dispatch::matvec(mat.data(), x.data(), y_mv.data(), 4, 5);
            } else {
                keisan::dispatch::contract_axis(
                    in_dg.data(), y_ca.data(), 8, 8, 1, 3, 2, 3, op_dg.data(), 2, false
                );
                keisan::dispatch::spmv(2, 5, rp.data(), ci.data(), vals.data(), x.data(), y_spmv.data());
                keisan::dispatch::matvec(mat.data(), x.data(), y_mv.data(), 4, 5);
                dot_results[idx] = keisan::dispatch::dot(a.data(), b.data(), kN);
            }
            tiers[idx] = keisan::dispatch::active_isa();
            mv_results[idx] = y_mv[0];
            spmv_results[idx] = y_spmv[1];
            ca_results[idx] = y_ca[0];
        });
    }

    while (ready.load(std::memory_order_acquire) != kThreads) {
    }
    go.store(true, std::memory_order_release);

    for (auto& th : threads) {
        th.join();
    }

    for (int t = 0; t < kThreads; ++t) {
        const auto idx = static_cast<std::size_t>(t);
        EXPECT_EQ(tiers[idx], tiers[0]);
        EXPECT_TRUE(keisan::dispatch::is_tier_compiled(tiers[idx]));
        EXPECT_NEAR(dot_results[idx], static_cast<double>(kN), 1e-11);
        EXPECT_NEAR(mv_results[idx], 5.0, 1e-12);
        EXPECT_NEAR(spmv_results[idx], 24.0, 1e-12);
        EXPECT_NEAR(ca_results[idx], 0.5, 1e-12);
    }
}
