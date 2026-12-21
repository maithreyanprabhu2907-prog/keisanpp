#pragma once

#include <cstdio>
#include <cstdlib>

#if __has_include(<fuzzer/FuzzedDataProvider.h>)
#include <fuzzer/FuzzedDataProvider.h>
#else

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

class FuzzedDataProvider {
public:
    FuzzedDataProvider(const uint8_t* data, size_t size)
        : data_ptr_(data), remaining_bytes_(size) {}

    ~FuzzedDataProvider() = default;

    size_t remaining_bytes() const { return remaining_bytes_; }

    bool ConsumeBool() { return (ConsumeIntegral<uint8_t>() & 1U) != 0; }

    template <typename T>
    T ConsumeIntegral() {
        return ConsumeIntegralInRange<T>(
            (std::numeric_limits<T>::min)(),
            (std::numeric_limits<T>::max)()
        );
    }

    template <typename T>
    T ConsumeIntegralInRange(T min, T max) {
        static_assert(std::is_integral_v<T>, "An integral type is required.");
        if (min >= max) return min;

        using U = std::make_unsigned_t<T>;
        const U range = static_cast<U>(max) - static_cast<U>(min);
        U result = 0;
        size_t offset = 0;

        while (offset < sizeof(T) * CHAR_BIT &&
               (range >> offset) > 0 &&
               remaining_bytes_ != 0) {
            --remaining_bytes_;
            result = static_cast<U>((result << CHAR_BIT) | data_ptr_[remaining_bytes_]);
            offset += CHAR_BIT;
        }

        if (range != (std::numeric_limits<U>::max)()) {
            result = static_cast<U>(result % (range + 1));
        }

        return static_cast<T>(static_cast<U>(min) + result);
    }

    template <typename T>
    T ConsumeFloatingPoint() {
        return ConsumeFloatingPointInRange<T>(
            -(std::numeric_limits<T>::max)(),
            (std::numeric_limits<T>::max)()
        );
    }

    template <typename T>
    T ConsumeFloatingPointInRange(T min, T max) {
        static_assert(std::is_floating_point_v<T>, "A floating point type is required.");
        if (min >= max) return min;

        T range = 0;
        T result = min;
        if (max > 0 && min < 0 && max > (std::numeric_limits<T>::max)() + min) {
            range = (max / T(2)) - (min / T(2));
            if (ConsumeBool()) {
                result += range;
            }
        } else {
            range = max - min;
        }

        return result + range * ConsumeProbability<T>();
    }

    template <typename T>
    T ConsumeProbability() {
        static_assert(std::is_floating_point_v<T>, "A floating point type is required.");
        using UInt = std::conditional_t<sizeof(T) <= sizeof(uint32_t), uint32_t, uint64_t>;
        const UInt max_val = (std::numeric_limits<UInt>::max)();
        return static_cast<T>(ConsumeIntegral<UInt>()) / static_cast<T>(max_val);
    }

    template <typename T>
    std::vector<T> ConsumeBytes(size_t num_bytes) {
        num_bytes = (std::min)(num_bytes, remaining_bytes_);
        std::vector<T> result(num_bytes);
        if (num_bytes > 0) {
            std::memcpy(result.data(), data_ptr_, num_bytes);
            data_ptr_ += num_bytes;
            remaining_bytes_ -= num_bytes;
        }
        return result;
    }

private:
    const uint8_t* data_ptr_;
    size_t remaining_bytes_;
};

#endif

[[noreturn]] inline void fuzz_fail(const char* what) {
    std::fprintf(stderr, "fuzz invariant failure: %s\n", what);
    std::fflush(stderr);
    std::abort();
}
