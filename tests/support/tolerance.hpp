#pragma once

#include <keisan/kmem.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <type_traits>
#include <vector>

namespace keisan_test {

template<typename T>
inline bool approx_or_special_eq(
    T actual, T expected, T rel_tol, T abs_tol = T{0}
) noexcept {
    if constexpr (!std::is_floating_point_v<T>) {
        return actual == expected;
    } else {
        if (std::isnan(expected)) {
            return std::isnan(actual);
        }
        if (std::isnan(actual)) {
            return false;
        }
        if (std::isinf(expected)) {
            return std::isinf(actual) && (std::signbit(actual) == std::signbit(expected));
        }
        if (std::isinf(actual)) {
            return false;
        }
        const T diff = std::abs(actual - expected);
        const T scale = std::max(std::abs(actual), std::abs(expected));
        return diff <= abs_tol + rel_tol * scale;
    }
}

template<typename T>
inline bool approx_equal(
    T actual, T expected, T rel_tol = static_cast<T>(1e-12),
    T abs_tol = static_cast<T>(1e-12)
) noexcept {
    return approx_or_special_eq(actual, expected, rel_tol, abs_tol);
}

struct Tolerance {
    double abs = 1e-12;
    double rel = 1e-12;

    static constexpr Tolerance exact() noexcept { return {0.0, 0.0}; }

    template<typename T>
    static constexpr Tolerance for_type() noexcept {
        if constexpr (std::is_same_v<std::remove_cv_t<T>, float>) {
            return {1e-5, 1e-5};
        } else if constexpr (std::is_same_v<std::remove_cv_t<T>, double>) {
            return {1e-12, 1e-12};
        } else {
            return {0.0, 0.0};
        }
    }
};

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
    std::size_t max_abs_idx = 0;
    std::size_t max_rel_idx = 0;
    std::size_t count = 0;
    std::size_t mismatches = 0;
    std::size_t first_mismatch = 0;

    [[nodiscard]] constexpr bool ok() const noexcept { return mismatches == 0; }
};

namespace detail {

template<typename T>
inline bool element_matches(T actual, T expected, Tolerance tol) noexcept {
    if constexpr (!std::is_floating_point_v<T>) {
        (void)tol;
        return actual == expected;
    } else {
        return approx_or_special_eq(
            actual, expected, static_cast<T>(tol.rel), static_cast<T>(tol.abs)
        );
    }
}

template<typename T>
inline void record_error(
    T actual, T expected, std::size_t idx, ErrorStats& stats
) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        if (std::isfinite(actual) && std::isfinite(expected)) {
            const double a = static_cast<double>(actual);
            const double e = static_cast<double>(expected);
            const double abs_err = std::abs(a - e);
            const double scale = std::max(std::abs(a), std::abs(e));
            const double rel_err = (scale > 0.0) ? (abs_err / scale) : abs_err;
            if (abs_err > stats.max_abs) {
                stats.max_abs = abs_err;
                stats.max_abs_idx = idx;
            }
            if (rel_err > stats.max_rel) {
                stats.max_rel = rel_err;
                stats.max_rel_idx = idx;
            }
        }
    } else {
        const double abs_err =
            std::abs(static_cast<double>(actual) - static_cast<double>(expected));
        if (abs_err > stats.max_abs) {
            stats.max_abs = abs_err;
            stats.max_abs_idx = idx;
        }
    }
}

} // namespace detail

template<typename T>
inline ErrorStats compare_scalars(
    T actual, T expected, Tolerance tol = Tolerance::for_type<T>()
) noexcept {
    ErrorStats stats;
    stats.count = 1;
    if (!detail::element_matches(actual, expected, tol)) {
        stats.mismatches = 1;
        detail::record_error(actual, expected, 0, stats);
    } else if constexpr (std::is_floating_point_v<T>) {
        detail::record_error(actual, expected, 0, stats);
    }
    return stats;
}

template<typename T>
inline ErrorStats compare_vectors(
    std::span<const T> actual, std::span<const T> expected,
    Tolerance tol = Tolerance::for_type<T>()
) noexcept {
    ErrorStats stats;
    if (actual.size() != expected.size()) {
        stats.mismatches = 1;
        stats.count = std::max(actual.size(), expected.size());
        stats.max_abs = std::numeric_limits<double>::infinity();
        stats.max_rel = std::numeric_limits<double>::infinity();
        return stats;
    }
    stats.count = actual.size();
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (!detail::element_matches(actual[i], expected[i], tol)) {
            if (stats.mismatches == 0) {
                stats.first_mismatch = i;
            }
            ++stats.mismatches;
        }
        detail::record_error(actual[i], expected[i], i, stats);
    }
    return stats;
}

template<typename T>
inline ErrorStats compare_vectors(
    const std::vector<T>& actual, const std::vector<T>& expected,
    Tolerance tol = Tolerance::for_type<T>()
) noexcept {
    return compare_vectors(
        std::span<const T>(actual), std::span<const T>(expected), tol
    );
}

template<typename T>
inline ErrorStats compare_vectors(
    const keisan::aligned_vector<T>& actual, const keisan::aligned_vector<T>& expected,
    Tolerance tol = Tolerance::for_type<T>()
) noexcept {
    return compare_vectors(
        std::span<const T>(actual), std::span<const T>(expected), tol
    );
}

template<typename T>
inline ErrorStats compare_exact_vectors(
    std::span<const T> actual, std::span<const T> expected
) noexcept {
    return compare_vectors(actual, expected, Tolerance::exact());
}

} // namespace keisan_test
