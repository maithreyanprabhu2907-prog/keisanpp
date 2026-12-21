#pragma once

/*
 * keisan/kmem.hpp
 *
 * 64-byte cache-line aligned memory allocator, aligned_vector,
 * zero-malloc bump WorkspaceArena, and StridedSpan view.
 */

#include "ksimd.hpp"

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

    // ============================================================================
    // StridedSpan<T>
    // ============================================================================

    template<typename T>
    class StridedSpan {
    public:
        using element_type = T;
        using value_type = std::remove_cv_t<T>;
        using size_type = std::size_t;
        using difference_type = std::ptrdiff_t;
        using reference = T&;
        using const_reference = const T&;
        using pointer = T*;
        using const_pointer = const T*;

        class iterator {
        public:
            using iterator_category = std::random_access_iterator_tag;
            using value_type = std::remove_cv_t<T>;
            using difference_type = std::ptrdiff_t;
            using pointer = T*;
            using reference = T&;

            constexpr iterator() noexcept = default;
            constexpr iterator(T* ptr, std::size_t stride) noexcept : ptr_(ptr), stride_(stride) {}

            [[nodiscard]] constexpr reference operator*() const noexcept { return *ptr_; }
            [[nodiscard]] constexpr pointer operator->() const noexcept { return ptr_; }
            [[nodiscard]] constexpr reference operator[](difference_type n) const noexcept {
                return ptr_[n * static_cast<difference_type>(stride_)];
            }

            constexpr iterator& operator++() noexcept { ptr_ += stride_; return *this; }
            constexpr iterator operator++(int) noexcept { auto tmp = *this; ++(*this); return tmp; }
            constexpr iterator& operator--() noexcept { ptr_ -= stride_; return *this; }
            constexpr iterator operator--(int) noexcept { auto tmp = *this; --(*this); return tmp; }

            constexpr iterator& operator+=(difference_type n) noexcept {
                ptr_ += n * static_cast<difference_type>(stride_);
                return *this;
            }
            constexpr iterator& operator-=(difference_type n) noexcept {
                ptr_ -= n * static_cast<difference_type>(stride_);
                return *this;
            }

            [[nodiscard]] friend constexpr iterator operator+(iterator it, difference_type n) noexcept { return it += n; }
            [[nodiscard]] friend constexpr iterator operator+(difference_type n, iterator it) noexcept { return it += n; }
            [[nodiscard]] friend constexpr iterator operator-(iterator it, difference_type n) noexcept { return it -= n; }
            [[nodiscard]] friend constexpr difference_type operator-(const iterator& a, const iterator& b) noexcept {
                return (a.ptr_ == b.ptr_ || a.stride_ == 0) ? 0 : (a.ptr_ - b.ptr_) / static_cast<difference_type>(a.stride_);
            }

            [[nodiscard]] friend constexpr bool operator==(const iterator& a, const iterator& b) noexcept { return a.ptr_ == b.ptr_; }
            [[nodiscard]] friend constexpr auto operator<=>(const iterator& a, const iterator& b) noexcept { return a.ptr_ <=> b.ptr_; }

        private:
            T* ptr_ = nullptr;
            std::size_t stride_ = 1;
        };

        using const_iterator = iterator;

        constexpr StridedSpan() noexcept : ptr_(nullptr), size_(0), stride_(1) {}
        constexpr StridedSpan(T* ptr, std::size_t size, std::size_t stride)
            : ptr_(ptr), size_(size), stride_(stride) {
#if !defined(KEISAN_NO_CHECKS)
            if (size > 0) [[unlikely]] {
                if (ptr == nullptr) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: StridedSpan null data pointer");
                    return;
                }
                if (stride == 0) {
                    KEISAN_THROW_OR_ABORT(std::invalid_argument, "keisan: StridedSpan stride must be > 0 when size > 0");
                    return;
                }
                if (size > std::numeric_limits<std::size_t>::max() / stride) {
                    KEISAN_THROW_OR_ABORT(std::length_error, "keisan: StridedSpan extent overflow");
                    return;
                }
            }
#endif
        }

        [[nodiscard]] constexpr std::size_t size() const noexcept { return size_; }
        [[nodiscard]] constexpr std::size_t stride() const noexcept { return stride_; }
        [[nodiscard]] constexpr bool empty() const noexcept { return size_ == 0; }
        [[nodiscard]] constexpr pointer data() const noexcept { return ptr_; }

        [[nodiscard]] constexpr iterator begin() const noexcept { return iterator(ptr_, stride_); }
        [[nodiscard]] constexpr iterator end() const noexcept { return iterator(ptr_ + size_ * stride_, stride_); }

        [[nodiscard]] constexpr StridedSpan subspan(std::size_t offset, std::size_t count = std::dynamic_extent) const {
#if !defined(KEISAN_NO_CHECKS)
            if (offset > size_) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: StridedSpan subspan offset out of bounds");
                return StridedSpan();
            }
            const std::size_t remaining = size_ - offset;
            const std::size_t actual_count = (count == std::dynamic_extent) ? remaining : count;
            if (actual_count > remaining) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::out_of_range, "keisan: StridedSpan subspan count out of bounds");
                return StridedSpan();
            }
            return StridedSpan(ptr_ + offset * stride_, actual_count, stride_);
#else
            const std::size_t actual_count = (count == std::dynamic_extent) ? (size_ - offset) : count;
            return StridedSpan(ptr_ + offset * stride_, actual_count, stride_);
#endif
        }

        [[nodiscard]] constexpr reference operator[](std::size_t index) const noexcept {
            assert(index < size_ && "keisan: StridedSpan index out of bounds");
            return ptr_[index * stride_];
        }

    private:
        T* ptr_;
        std::size_t size_;
        std::size_t stride_;
    };

    namespace detail {
        enum class ArenaAllocStatus : unsigned char { ok = 0, overflow, capacity_exceeded };

        struct ArenaAllocPlan {
            ArenaAllocStatus status;
            std::size_t aligned_offset;
            std::size_t next_offset;
        };

        [[nodiscard]] constexpr ArenaAllocPlan plan_arena_allocate(
            std::size_t offset,
            std::size_t capacity,
            std::size_t count,
            std::size_t elem_size,
            std::size_t alignment = 64
        ) noexcept {
            if (count == 0) {
                return {ArenaAllocStatus::ok, offset, offset};
            }
            if (elem_size != 0 && count > std::numeric_limits<std::size_t>::max() / elem_size) {
                return {ArenaAllocStatus::overflow, offset, offset};
            }
            const std::size_t bytes = count * elem_size;
            if (offset > capacity) {
                return {ArenaAllocStatus::capacity_exceeded, offset, offset};
            }
            const std::size_t mask = alignment - 1;
            const std::size_t aligned_offset = (offset + mask) & ~mask;
            if (aligned_offset < offset || aligned_offset > capacity || bytes > capacity - aligned_offset) {
                return {ArenaAllocStatus::capacity_exceeded, offset, offset};
            }
            return {ArenaAllocStatus::ok, aligned_offset, aligned_offset + bytes};
        }
    } // namespace detail

    // ============================================================================
    // WorkspaceArena (64B-Aligned Bump Allocator)
    // ============================================================================

    class WorkspaceArena {
    public:
        explicit WorkspaceArena(std::size_t capacity_bytes = 1024 * 1024)
            : capacity_(capacity_bytes), offset_(0) {
            buffer_ = static_cast<char*>(detail::aligned_alloc_helper(64, capacity_bytes));
            if (!buffer_) {
                capacity_ = 0;
            }
        }

        ~WorkspaceArena() {
            if (buffer_) {
                detail::aligned_free_helper(buffer_, 64);
            }
        }

        WorkspaceArena(const WorkspaceArena&) = delete;
        WorkspaceArena& operator=(const WorkspaceArena&) = delete;

        WorkspaceArena(WorkspaceArena&& other) noexcept
            : buffer_(other.buffer_), capacity_(other.capacity_), offset_(other.offset_) {
            other.buffer_ = nullptr;
            other.capacity_ = 0;
            other.offset_ = 0;
        }

        WorkspaceArena& operator=(WorkspaceArena&& other) noexcept {
            if (this != &other) {
                if (buffer_) detail::aligned_free_helper(buffer_, 64);
                buffer_ = other.buffer_;
                capacity_ = other.capacity_;
                offset_ = other.offset_;
                other.buffer_ = nullptr;
                other.capacity_ = 0;
                other.offset_ = 0;
            }
            return *this;
        }

        template<typename T>
        [[nodiscard]] std::span<T> allocate(std::size_t count) {
            constexpr std::size_t alignment = 64;
            static_assert(alignof(T) <= alignment, "keisan: WorkspaceArena does not support over-aligned types (> 64 bytes)");
            static_assert(std::is_trivially_destructible_v<T>, "keisan: WorkspaceArena only supports trivially destructible types");
            const detail::ArenaAllocPlan plan = detail::plan_arena_allocate(offset_, capacity_, count, sizeof(T), alignment);
            if (plan.status == detail::ArenaAllocStatus::overflow) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: WorkspaceArena allocation size overflow");
                return {};
            }
            if (plan.status == detail::ArenaAllocStatus::capacity_exceeded) [[unlikely]] {
                KEISAN_THROW_OR_ABORT(std::length_error, "keisan: WorkspaceArena capacity exceeded");
                return {};
            }
            if (count == 0) {
                return {};
            }
            const std::size_t aligned_offset = plan.aligned_offset;
#if defined(__has_feature)
#if __has_feature(type_sanitizer)
            __builtin_memset(buffer_ + aligned_offset, 0, count * sizeof(T));
#endif
#endif
#if defined(__cpp_lib_start_lifetime_as) && __cpp_lib_start_lifetime_as >= 202207L
            T* ptr = std::start_lifetime_as_array<T>(buffer_ + aligned_offset, count);
#else
            T* ptr = ::new (static_cast<void*>(buffer_ + aligned_offset)) T[count];
#endif
            // Commit the bump offset only after element lifetime/construction succeeds.
            offset_ = plan.next_offset;
            return std::span<T>(ptr, count);
        }

        void reset() noexcept {
            offset_ = 0;
        }

        class Scope {
        public:
            explicit Scope(WorkspaceArena& arena) noexcept
                : arena_(arena), saved_offset_(arena.offset_) {}
            ~Scope() { arena_.offset_ = saved_offset_; }
            Scope(const Scope&) = delete;
            Scope& operator=(const Scope&) = delete;
        private:
            WorkspaceArena& arena_;
            std::size_t saved_offset_;
        };

        [[nodiscard]] Scope scope() noexcept { return Scope(*this); }

        [[nodiscard]] std::size_t allocated_bytes() const noexcept { return offset_; }
        [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

    private:
        char* buffer_;
        std::size_t capacity_;
        std::size_t offset_;
    };

} // namespace keisan
