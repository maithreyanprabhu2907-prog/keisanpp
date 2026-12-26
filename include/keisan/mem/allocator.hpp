#pragma once

// keisan/mem/allocator.hpp - 64-byte cache-line aligned allocator & aligned_vector

#include "../ksimd.hpp"
#include <bit>
#include <cassert>
#include <cstddef>
#include <iterator>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace keisan {

    // ============================================================================
    // 64-Byte Cache-Line Aligned Memory
    // ============================================================================

    namespace detail {
        inline void* aligned_alloc_helper(std::size_t align, std::size_t bytes) {
            if (bytes == 0) return nullptr;
#if defined(KEISAN_NO_EXCEPTIONS) || defined(__SYCL_DEVICE_ONLY__)
            void* ptr = ::operator new(bytes, std::align_val_t{align}, std::nothrow);
            if (!ptr) {
                KEISAN_THROW_BAD_ALLOC("keisan: aligned allocation failed");
                return nullptr;
            }
            return ptr;
#else
            return ::operator new(bytes, std::align_val_t{align});
#endif
        }

        inline void aligned_free_helper(void* ptr, std::size_t align) noexcept {
            if (!ptr) return;
            ::operator delete(ptr, std::align_val_t{align});
        }
    } // namespace detail

    template<typename T, std::size_t Alignment = 64>
    struct aligned_allocator {
        static_assert(std::has_single_bit(Alignment),
                      "keisan: aligned_allocator Alignment must be a power of two");
        static_assert(Alignment >= alignof(T),
                      "keisan: aligned_allocator Alignment must be >= alignof(T)");
        using value_type = T;
        static constexpr std::size_t alignment = Alignment;

        template<typename OtherT>
        struct rebind {
            using other = aligned_allocator<OtherT, Alignment>;
        };

        constexpr aligned_allocator() noexcept = default;

        template<typename OtherT>
        constexpr aligned_allocator(const aligned_allocator<OtherT, Alignment>&) noexcept {}

        [[nodiscard]] T* allocate(std::size_t count) {
            if (count == 0) return nullptr;
            if (count > std::size_t(-1) / sizeof(T)) {
#if defined(KEISAN_NO_EXCEPTIONS) || defined(__SYCL_DEVICE_ONLY__)
                KEISAN_THROW_OR_ABORT(std::bad_array_new_length, "keisan: aligned_allocator size overflow");
                return nullptr;
#else
                throw std::bad_array_new_length{};
#endif
            }
            return static_cast<T*>(detail::aligned_alloc_helper(Alignment, count * sizeof(T)));
        }

        void deallocate(T* ptr, [[maybe_unused]] std::size_t count) noexcept {
            detail::aligned_free_helper(ptr, Alignment);
        }

        template<typename OtherT, std::size_t OtherAlignment>
        constexpr bool operator==(const aligned_allocator<OtherT, OtherAlignment>&) const noexcept {
            return Alignment == OtherAlignment;
        }

        template<typename OtherT, std::size_t OtherAlignment>
        constexpr bool operator!=(const aligned_allocator<OtherT, OtherAlignment>&) const noexcept {
            return Alignment != OtherAlignment;
        }
    };

    template<typename T>
    using aligned_vector = std::vector<T, aligned_allocator<T, 64>>;

} // namespace keisan
