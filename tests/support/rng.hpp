#pragma once

#include <keisan/kmem.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <type_traits>
#include <vector>

namespace keisan_test {

inline constexpr std::uint64_t kDefaultSeed = 0x5EED1234CAFEBEEFULL;

constexpr std::uint64_t splitmix64_next(std::uint64_t& state) noexcept {
    state += 0x9E3779B97F4A7C15ULL;
    std::uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline std::vector<std::uint64_t> fixed_seed_sequence(
    std::size_t count, std::uint64_t master_seed = kDefaultSeed
) {
    std::vector<std::uint64_t> seeds;
    seeds.reserve(count);
    std::uint64_t state = master_seed;
    for (std::size_t i = 0; i < count; ++i) {
        seeds.push_back(splitmix64_next(state));
    }
    return seeds;
}

class Rng {
public:
    explicit Rng(std::uint64_t seed = kDefaultSeed) noexcept : eng_(seed) {}

    void reseed(std::uint64_t seed) noexcept { eng_.seed(seed); }

    template<typename T>
    [[nodiscard]] T uniform(T lo = T{0}, T hi = T{1}) {
        if constexpr (std::is_floating_point_v<T>) {
            std::uniform_real_distribution<T> dist(lo, hi);
            return dist(eng_);
        } else if constexpr (std::is_integral_v<T>) {
            std::uniform_int_distribution<T> dist(lo, hi);
            return dist(eng_);
        } else {
            static_assert(std::is_arithmetic_v<T>, "Rng::uniform requires arithmetic type");
        }
    }

    template<typename T>
    [[nodiscard]] T normal(T mean = T{0}, T stddev = T{1}) {
        static_assert(std::is_floating_point_v<T>, "Rng::normal requires floating-point type");
        std::normal_distribution<T> dist(mean, stddev);
        return dist(eng_);
    }

    [[nodiscard]] std::size_t index(std::size_t bound) {
        if (bound == 0) return 0;
        std::uniform_int_distribution<std::size_t> dist(0, bound - 1);
        return dist(eng_);
    }

    [[nodiscard]] bool bernoulli(double p = 0.5) {
        std::bernoulli_distribution dist(p);
        return dist(eng_);
    }

    template<typename T>
    void fill_uniform(std::span<T> dst, T lo = T{-1}, T hi = T{1}) {
        for (auto& x : dst) {
            x = uniform<T>(lo, hi);
        }
    }

    template<typename T>
    void fill_normal(std::span<T> dst, T mean = T{0}, T stddev = T{1}) {
        for (auto& x : dst) {
            x = normal<T>(mean, stddev);
        }
    }

    template<typename T>
    [[nodiscard]] std::vector<T> make_vector(std::size_t n, T lo = T{-1}, T hi = T{1}) {
        std::vector<T> v(n);
        fill_uniform(std::span<T>(v), lo, hi);
        return v;
    }

    template<typename T>
    [[nodiscard]] keisan::aligned_vector<T> make_aligned_vector(
        std::size_t n, T lo = T{-1}, T hi = T{1}
    ) {
        keisan::aligned_vector<T> v(n);
        fill_uniform(std::span<T>(v), lo, hi);
        return v;
    }

    template<typename T>
    [[nodiscard]] T finite(T lo = T{-10}, T hi = T{10}) {
        static_assert(std::is_floating_point_v<T>, "Rng::finite requires floating-point type");
        return uniform<T>(lo, hi);
    }

    template<typename T>
    [[nodiscard]] T denormal() {
        static_assert(std::is_floating_point_v<T>, "Rng::denormal requires floating-point type");
        const T dmin = std::numeric_limits<T>::denorm_min();
        const T val = dmin * static_cast<T>(uniform<int>(1, 255));
        return bernoulli() ? val : -val;
    }

    template<typename T>
    [[nodiscard]] T edge_value() {
        static_assert(std::is_floating_point_v<T>, "Rng::edge_value requires floating-point type");
        switch (index(10)) {
            case 0: return std::numeric_limits<T>::quiet_NaN();
            case 1: return std::numeric_limits<T>::infinity();
            case 2: return -std::numeric_limits<T>::infinity();
            case 3:
            case 4: return denormal<T>();
            case 5: return T{0};
            case 6: return -T{0};
            default: return finite<T>();
        }
    }

    template<typename T>
    void fill_denormal(std::span<T> dst) {
        for (auto& x : dst) {
            x = denormal<T>();
        }
    }

    template<typename T>
    void fill_mixed_edge(std::span<T> dst) {
        for (auto& x : dst) {
            x = edge_value<T>();
        }
    }

    [[nodiscard]] std::size_t injection_index(std::size_t n, int mode) {
        if (n <= 1) return 0;
        if (mode == 0) return 0;
        if (mode == 1) return n - 1;
        return index(n);
    }

private:
    std::mt19937_64 eng_;
};

} // namespace keisan_test
