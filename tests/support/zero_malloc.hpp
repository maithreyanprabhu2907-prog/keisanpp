#pragma once

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <iostream>

#if defined(__SANITIZE_THREAD__)
#define KEISAN_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define KEISAN_TEST_TSAN 1
#endif
#endif

#if defined(__SANITIZE_ADDRESS__)
#define KEISAN_TEST_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define KEISAN_TEST_ASAN 1
#endif
#endif

// Sanitizer runtimes intercept operator new, so the counting override is
// unavailable there; guards degrade to no-ops instead of false positives.
#if defined(KEISAN_TEST_TSAN) || defined(KEISAN_TEST_ASAN)
#define KEISAN_TEST_NO_ALLOC_TRACKING 1
#endif

namespace keisan_test {
inline std::atomic<bool> g_track_allocs{false};
inline std::atomic<std::size_t> g_alloc_count{0};
} // namespace keisan_test

struct ZeroMallocGuard {
    const char* name;
    std::size_t start;

    explicit ZeroMallocGuard(const char* n) noexcept
        : name(n), start(keisan_test::g_alloc_count.load(std::memory_order_acquire)) {
#if !defined(KEISAN_TEST_NO_ALLOC_TRACKING)
        keisan_test::g_track_allocs.store(true, std::memory_order_release);
#else
        (void)name;
        (void)start;
#endif
    }

    ZeroMallocGuard(const ZeroMallocGuard&) = delete;
    ZeroMallocGuard& operator=(const ZeroMallocGuard&) = delete;

    ~ZeroMallocGuard() {
#if !defined(KEISAN_TEST_NO_ALLOC_TRACKING)
        keisan_test::g_track_allocs.store(false, std::memory_order_release);
        const std::size_t delta =
            keisan_test::g_alloc_count.load(std::memory_order_acquire) - start;
        if (delta != 0) {
            std::cerr << "[FAIL] ZeroMallocGuard(" << name << "): expected 0 mallocs, got "
                      << delta << "\n";
            std::abort();
        }
#endif
    }
};
