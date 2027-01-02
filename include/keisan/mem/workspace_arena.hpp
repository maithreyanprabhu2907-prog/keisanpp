#pragma once

// keisan/mem/workspace_arena.hpp - WorkspaceArena 64B-aligned bump allocator

#include "allocator.hpp"
#include "strided_span.hpp"
#include <cstring>

namespace keisan {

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
            std::memset(buffer_ + aligned_offset, 0, count * sizeof(T));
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
