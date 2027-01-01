#pragma once

// keisan/mem/strided_span.hpp - StridedSpan<T> non-owning view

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
            if (!std::is_constant_evaluated() && size > 0) [[unlikely]] {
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
            KEISAN_ASSERT_MSG(index < size_, "keisan: StridedSpan index out of bounds");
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

} // namespace keisan
