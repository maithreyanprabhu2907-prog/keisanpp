#include "support/zero_malloc.hpp"

#include <cstdlib>
#if defined(_WIN32)
#include <malloc.h>
#endif
#include <new>

#if !defined(KEISAN_TEST_NO_ALLOC_TRACKING)
namespace keisan_test_detail {

inline void* alloc_aligned_impl(std::size_t size, std::size_t align) noexcept {
    const std::size_t bytes = size == 0 ? 1 : size;
    const std::size_t a = align < sizeof(void*) ? sizeof(void*) : align;
#if defined(_WIN32)
    return _aligned_malloc(bytes, a);
#else
    void* p = nullptr;
    if (posix_memalign(&p, a, bytes) != 0) {
        return nullptr;
    }
    return p;
#endif
}

#if defined(_MSC_VER)
__declspec(noinline) inline void free_aligned_impl(void* ptr) noexcept {
    _aligned_free(ptr);
}
#elif defined(_WIN32)
__attribute__((noinline)) inline void free_aligned_impl(void* ptr) noexcept {
    _aligned_free(ptr);
}
#elif defined(__GNUC__) || defined(__clang__)
__attribute__((noinline)) inline void free_aligned_impl(void* ptr) noexcept {
    std::free(ptr);
}
#else
inline void free_aligned_impl(void* ptr) noexcept {
    std::free(ptr);
}
#endif

inline void* alloc_unaligned(std::size_t size) noexcept {
    if (keisan_test::g_track_allocs.load(std::memory_order_relaxed)) {
        keisan_test::g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    return std::malloc(size == 0 ? 1 : size);
}

inline void* alloc_aligned(std::size_t size, std::align_val_t al) noexcept {
    if (keisan_test::g_track_allocs.load(std::memory_order_relaxed)) {
        keisan_test::g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    return alloc_aligned_impl(size, static_cast<std::size_t>(al));
}

[[noreturn]] inline void throw_or_abort() {
#if defined(KEISAN_NO_EXCEPTIONS)
    std::abort();
#elif defined(__clang__)
#if !__has_feature(cxx_exceptions)
    std::abort();
#else
    throw std::bad_alloc{};
#endif
#elif defined(__GNUC__) && !defined(__EXCEPTIONS)
    std::abort();
#elif defined(_MSC_VER) && !defined(_CPPUNWIND)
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
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr) noexcept {
    std::free(ptr);
}

void operator delete[](void* ptr, std::size_t) noexcept {
    std::free(ptr);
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
    std::free(ptr);
}

void operator delete[](void* ptr, const std::nothrow_t&) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    keisan_test_detail::free_aligned_impl(ptr);
}

void operator delete[](void* ptr, std::align_val_t, const std::nothrow_t&) noexcept {
    keisan_test_detail::free_aligned_impl(ptr);
}
#endif // !defined(KEISAN_TEST_NO_ALLOC_TRACKING)
