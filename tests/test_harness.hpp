#pragma once

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 11)
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif

#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <new>

#define TEST_ASSERT(expr)                                                                 \
    do {                                                                                  \
        if (!(expr)) {                                                                    \
            std::cerr << "[FAIL] " << #expr << " at " << __FILE__ << ":" << __LINE__      \
                      << "\n";                                                            \
            std::abort();                                                                 \
        }                                                                                 \
    } while (false)

#define AUDIT_ASSERT(cond, msg)                                                           \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::cerr << "[FAIL] " << (msg) << " (" << #cond << ") at "                   \
                      << __FILE__ << ":" << __LINE__ << "\n";                             \
            std::abort();                                                                 \
        }                                                                                 \
    } while (false)

#undef assert
#define assert(expr) TEST_ASSERT(expr)

#if defined(__SANITIZE_THREAD__)
#define KEISAN_TEST_TSAN 1
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
#define KEISAN_TEST_TSAN 1
#endif
#endif

inline std::atomic<bool> g_track_allocs{false};
inline std::atomic<std::size_t> g_alloc_count{0};

struct ZeroMallocGuard {
    const char* name;
    std::size_t start;

    explicit ZeroMallocGuard(const char* n) noexcept
        : name(n), start(g_alloc_count.load(std::memory_order_acquire)) {
#if !defined(KEISAN_TEST_TSAN)
        g_track_allocs.store(true, std::memory_order_release);
#else
        (void)name;
        (void)start;
#endif
    }

    ZeroMallocGuard(const ZeroMallocGuard&) = delete;
    ZeroMallocGuard& operator=(const ZeroMallocGuard&) = delete;

    ~ZeroMallocGuard() {
#if !defined(KEISAN_TEST_TSAN)
        g_track_allocs.store(false, std::memory_order_release);
        const std::size_t delta = g_alloc_count.load(std::memory_order_acquire) - start;
        if (delta != 0) {
            std::cerr << "[FAIL] ZeroMallocGuard(" << name << "): expected 0 mallocs, got "
                      << delta << "\n";
            std::abort();
        }
#endif
    }
};

#if !defined(KEISAN_TEST_TSAN)
namespace keisan_test_detail {

inline void* alloc_aligned_impl(std::size_t size, std::size_t align) noexcept {
    const std::size_t bytes = size == 0 ? 1 : size;
    void* p = nullptr;
    const std::size_t a = align < sizeof(void*) ? sizeof(void*) : align;
    if (posix_memalign(&p, a, bytes) != 0) {
        return nullptr;
    }
    return p;
}

inline void free_aligned_impl(void* ptr) noexcept {
    std::free(ptr); // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}

inline void* alloc_unaligned(std::size_t size) noexcept {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    return std::malloc(size == 0 ? 1 : size);
}

inline void* alloc_aligned(std::size_t size, std::align_val_t al) noexcept {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    return alloc_aligned_impl(size, static_cast<std::size_t>(al));
}

[[noreturn]] inline void throw_or_abort() {
#if defined(KEISAN_NO_EXCEPTIONS) || (defined(__clang__) && !__has_feature(cxx_exceptions)) || (defined(__GNUC__) && !defined(__EXCEPTIONS))
    std::abort();
#else
    throw std::bad_alloc{};
#endif
}

} // namespace keisan_test_detail

void* operator new(std::size_t size) {
    void* p = keisan_test_detail::alloc_unaligned(size);
    if (!p) keisan_test_detail::throw_or_abort();
    return p;
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void* operator new(std::size_t size, std::align_val_t al) {
    void* p = keisan_test_detail::alloc_aligned(size, al);
    if (!p) keisan_test_detail::throw_or_abort();
    return p;
}

void* operator new[](std::size_t size, std::align_val_t al) {
    return ::operator new(size, al);
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    return keisan_test_detail::alloc_unaligned(size);
}

void* operator new[](std::size_t size, const std::nothrow_t&) noexcept {
    return keisan_test_detail::alloc_unaligned(size);
}

void* operator new(std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept {
    return keisan_test_detail::alloc_aligned(size, al);
}

void* operator new[](std::size_t size, std::align_val_t al, const std::nothrow_t&) noexcept {
    return keisan_test_detail::alloc_aligned(size, al);
}

void operator delete(void* ptr) noexcept {
    std::free(ptr); // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr); // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}

void operator delete[](void* ptr) noexcept {
    std::free(ptr); // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}

void operator delete[](void* ptr, std::size_t) noexcept {
    std::free(ptr); // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}

void operator delete(void* ptr, std::align_val_t) noexcept {
    keisan_test_detail::free_aligned_impl(ptr);
}

void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept {
    keisan_test_detail::free_aligned_impl(ptr);
}

void operator delete[](void* ptr, std::align_val_t) noexcept {
    keisan_test_detail::free_aligned_impl(ptr);
}

void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    keisan_test_detail::free_aligned_impl(ptr);
}

void operator delete(void* ptr, const std::nothrow_t&) noexcept {
    std::free(ptr); // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}

void operator delete[](void* ptr, const std::nothrow_t&) noexcept {
    std::free(ptr); // NOLINT(clang-analyzer-unix.MismatchedDeallocator)
}

void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    keisan_test_detail::free_aligned_impl(ptr);
}

void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    keisan_test_detail::free_aligned_impl(ptr);
}
#endif // !defined(KEISAN_TEST_TSAN)
