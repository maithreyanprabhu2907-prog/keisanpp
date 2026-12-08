#pragma once

#include <keisan/keisan.hpp>

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace keisan_tools {

// ============================================================================
// Test Registration & Runner
// ============================================================================

struct TestFailure : public std::runtime_error {
    std::string file;
    int line;

    TestFailure(std::string msg, std::string file_in, int line_in)
        : std::runtime_error(std::move(msg)), file(std::move(file_in)), line(line_in) {}
};

struct TestCase {
    std::string name;
    std::string file;
    int line;
    std::function<void()> fn;
};

class TestRegistry {
public:
    static TestRegistry& instance() {
        static TestRegistry reg;
        return reg;
    }

    void add(TestCase tc) {
        tests_.push_back(std::move(tc));
    }

    [[nodiscard]] const std::vector<TestCase>& tests() const noexcept {
        return tests_;
    }

private:
    TestRegistry() = default;
    std::vector<TestCase> tests_;
};

struct TestRegistrar {
    TestRegistrar(const char* name, const char* file, int line, std::function<void()> fn) {
        TestRegistry::instance().add(TestCase{name, file, line, std::move(fn)});
    }
};

#define KEISAN_TOOLS_CONCAT_IMPL(a, b) a##b
#define KEISAN_TOOLS_CONCAT(a, b) KEISAN_TOOLS_CONCAT_IMPL(a, b)

#define KEISAN_TEST(test_name)                                                              \
    static void KEISAN_TOOLS_CONCAT(keisan_test_fn_, test_name)();                          \
    static ::keisan_tools::TestRegistrar KEISAN_TOOLS_CONCAT(keisan_test_reg_, test_name)(  \
        #test_name, __FILE__, __LINE__,                                                     \
        &KEISAN_TOOLS_CONCAT(keisan_test_fn_, test_name));                                  \
    static void KEISAN_TOOLS_CONCAT(keisan_test_fn_, test_name)()

#define KEISAN_FAIL(msg)                                                                    \
    do {                                                                                    \
        std::ostringstream keisan_fail_oss_;                                                \
        keisan_fail_oss_ << msg;                                                            \
        throw ::keisan_tools::TestFailure(keisan_fail_oss_.str(), __FILE__, __LINE__);      \
    } while (false)

#define KEISAN_REQUIRE(cond)                                                                \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            KEISAN_FAIL("Condition failed: " #cond);                                        \
        }                                                                                   \
    } while (false)

#define KEISAN_REQUIRE_MSG(cond, msg)                                                       \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            KEISAN_FAIL("Condition failed: " #cond " | " << msg);                           \
        }                                                                                   \
    } while (false)

inline int run_all_tests(int argc, char** argv) {
    bool list_only = false;
    std::vector<std::string_view> filters;
    for (int i = 1; i < argc; ++i) {
        std::string_view arg(argv[i]);
        if (arg == "--list" || arg == "-l") {
            list_only = true;
        } else {
            filters.push_back(arg);
        }
    }

    const auto& tests = TestRegistry::instance().tests();
    if (list_only) {
        for (const auto& t : tests) {
            std::cout << t.name << "\n";
        }
        return 0;
    }

    auto matches = [&](std::string_view name) {
        if (filters.empty()) return true;
        for (auto f : filters) {
            if (name.find(f) != std::string_view::npos) return true;
        }
        return false;
    };

    std::size_t total = 0;
    std::size_t passed = 0;
    std::size_t failed = 0;

    for (const auto& t : tests) {
        if (!matches(t.name)) continue;
        ++total;
        std::cout << "[ RUN      ] " << t.name << "\n";
        const auto t0 = std::chrono::steady_clock::now();
        try {
            t.fn();
            const auto t1 = std::chrono::steady_clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "[       OK ] " << t.name << " (" << std::fixed << std::setprecision(2)
                      << ms << " ms)\n";
            ++passed;
        } catch (const TestFailure& e) {
            std::cerr << "[  FAILED  ] " << t.name << "\n"
                      << "             at " << e.file << ":" << e.line << "\n"
                      << "             " << e.what() << "\n";
            ++failed;
        } catch (const std::exception& e) {
            std::cerr << "[  FAILED  ] " << t.name << "\n"
                      << "             uncaught std::exception: " << e.what() << "\n";
            ++failed;
        } catch (...) {
            std::cerr << "[  FAILED  ] " << t.name << "\n"
                      << "             uncaught unknown exception\n";
            ++failed;
        }
    }

    std::cout << "[==========] " << passed << "/" << total << " tests passed";
    if (failed > 0) {
        std::cout << " (" << failed << " failed)";
    }
    std::cout << "\n";
    return failed == 0 ? 0 : 1;
}

// ============================================================================
// Deterministic RNG
// ============================================================================

class Rng {
public:
    static constexpr std::uint64_t default_seed = 0x4B454953414E5050ULL;

    explicit Rng(std::uint64_t seed = default_seed) noexcept : eng_(seed) {}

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
    [[nodiscard]] keisan::aligned_vector<T> make_aligned_vector(std::size_t n, T lo = T{-1}, T hi = T{1}) {
        keisan::aligned_vector<T> v(n);
        fill_uniform(std::span<T>(v), lo, hi);
        return v;
    }

    template<typename T>
    [[nodiscard]] Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
    make_row_major_matrix(std::size_t rows, std::size_t cols, T lo = T{-1}, T hi = T{1}) {
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> m(
            static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
        for (Eigen::Index r = 0; r < m.rows(); ++r) {
            for (Eigen::Index c = 0; c < m.cols(); ++c) {
                m(r, c) = uniform<T>(lo, hi);
            }
        }
        return m;
    }

    template<typename T>
    [[nodiscard]] Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>
    make_spd_matrix(std::size_t n, T diag_boost = T{1}) {
        auto a = make_row_major_matrix<T>(n, n, T{-1}, T{1});
        Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> spd = a.transpose() * a;
        spd.diagonal().array() += diag_boost + static_cast<T>(n) * T{0.1};
        return spd;
    }

private:
    std::mt19937_64 eng_;
};

// ============================================================================
// Eigen <-> keisanpp Conversion Helpers
// ============================================================================

template<typename T>
using RowMajorMatrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

template<typename T>
[[nodiscard]] Eigen::Matrix<std::remove_const_t<T>, Eigen::Dynamic, 1>
to_eigen_vec(std::span<T> v) {
    using Scalar = std::remove_const_t<T>;
    Eigen::Matrix<Scalar, Eigen::Dynamic, 1> out(static_cast<Eigen::Index>(v.size()));
    for (std::size_t i = 0; i < v.size(); ++i) {
        out(static_cast<Eigen::Index>(i)) = v[i];
    }
    return out;
}

template<typename T>
[[nodiscard]] Eigen::Matrix<T, Eigen::Dynamic, 1>
to_eigen_vec(const std::vector<T>& v) {
    return to_eigen_vec(std::span<const T>(v));
}

template<typename T>
[[nodiscard]] Eigen::Matrix<T, Eigen::Dynamic, 1>
to_eigen_vec(const keisan::aligned_vector<T>& v) {
    return to_eigen_vec(std::span<const T>(v));
}

template<typename Derived>
[[nodiscard]] std::vector<typename Derived::Scalar>
to_std_vec(const Eigen::MatrixBase<Derived>& v) {
    using Scalar = typename Derived::Scalar;
    const auto n = static_cast<std::size_t>(v.size());
    std::vector<Scalar> out(n);
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        out[static_cast<std::size_t>(i)] = v(i);
    }
    return out;
}

template<typename Derived>
[[nodiscard]] keisan::aligned_vector<typename Derived::Scalar>
to_aligned_vec(const Eigen::MatrixBase<Derived>& v) {
    using Scalar = typename Derived::Scalar;
    const auto n = static_cast<std::size_t>(v.size());
    keisan::aligned_vector<Scalar> out(n);
    for (Eigen::Index i = 0; i < v.size(); ++i) {
        out[static_cast<std::size_t>(i)] = v(i);
    }
    return out;
}

template<typename T, std::size_t Rows, std::size_t Cols>
[[nodiscard]] RowMajorMatrix<std::remove_const_t<T>>
to_eigen_mat(keisan::MatrixView<T, Rows, Cols> view) {
    using Scalar = std::remove_const_t<T>;
    RowMajorMatrix<Scalar> out(
        static_cast<Eigen::Index>(view.rows()),
        static_cast<Eigen::Index>(view.cols()));
    for (std::size_t r = 0; r < view.rows(); ++r) {
        for (std::size_t c = 0; c < view.cols(); ++c) {
            out(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = view(r, c);
        }
    }
    return out;
}

template<typename T>
[[nodiscard]] RowMajorMatrix<std::remove_const_t<T>>
to_eigen_mat(std::span<T> data, std::size_t rows, std::size_t cols, std::size_t row_stride = 0) {
    using Scalar = std::remove_const_t<T>;
    const std::size_t stride = (row_stride == 0) ? cols : row_stride;
    RowMajorMatrix<Scalar> out(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(cols));
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            out(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = data[r * stride + c];
        }
    }
    return out;
}

template<typename Derived, typename T, std::size_t Rows, std::size_t Cols>
void copy_to_keisan(const Eigen::MatrixBase<Derived>& mat, keisan::MatrixView<T, Rows, Cols> dst) {
    if (static_cast<std::size_t>(mat.rows()) != dst.rows() ||
        static_cast<std::size_t>(mat.cols()) != dst.cols()) {
        KEISAN_FAIL("copy_to_keisan dimension mismatch: Eigen("
                    << mat.rows() << "x" << mat.cols() << ") vs keisan("
                    << dst.rows() << "x" << dst.cols() << ")");
    }
    for (std::size_t r = 0; r < dst.rows(); ++r) {
        for (std::size_t c = 0; c < dst.cols(); ++c) {
            dst(r, c) = static_cast<T>(mat(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)));
        }
    }
}

template<typename T, typename IndexT = std::size_t>
[[nodiscard]] Eigen::SparseMatrix<std::remove_const_t<T>, Eigen::RowMajor, int>
to_eigen_sparse(const keisan::CsrMatrixView<T, IndexT>& view) {
    using Scalar = std::remove_const_t<T>;
    std::vector<Eigen::Triplet<Scalar, int>> triplets;
    triplets.reserve(view.nnz());
    const auto* rp = view.row_ptr();
    const auto* ci = view.col_idx();
    const auto* vals = view.values();
    for (std::size_t r = 0; r < view.rows(); ++r) {
        const auto start = static_cast<std::size_t>(rp[r]);
        const auto end = static_cast<std::size_t>(rp[r + 1]);
        for (std::size_t k = start; k < end; ++k) {
            triplets.emplace_back(static_cast<int>(r), static_cast<int>(ci[k]), vals[k]);
        }
    }
    Eigen::SparseMatrix<Scalar, Eigen::RowMajor, int> mat(
        static_cast<Eigen::Index>(view.rows()),
        static_cast<Eigen::Index>(view.cols()));
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}

template<typename T, typename IndexT = std::size_t>
[[nodiscard]] Eigen::SparseMatrix<T, Eigen::RowMajor, int>
to_eigen_sparse(const keisan::CsrMatrix<T, IndexT>& csr) {
    return to_eigen_sparse(csr.view());
}

template<typename IndexT = std::size_t, typename T, typename StorageIndex>
[[nodiscard]] keisan::CsrMatrix<T, IndexT>
to_keisan_csr(const Eigen::SparseMatrix<T, Eigen::RowMajor, StorageIndex>& mat) {
    Eigen::SparseMatrix<T, Eigen::RowMajor, StorageIndex> copy = mat;
    copy.makeCompressed();
    const auto rows = static_cast<std::size_t>(copy.rows());
    const auto cols = static_cast<std::size_t>(copy.cols());
    const auto nnz = static_cast<std::size_t>(copy.nonZeros());

    keisan::aligned_vector<IndexT> row_ptr(rows + 1);
    keisan::aligned_vector<IndexT> col_idx(nnz);
    keisan::aligned_vector<T> values(nnz);

    const auto* outer = copy.outerIndexPtr();
    const auto* inner = copy.innerIndexPtr();
    const auto* val = copy.valuePtr();

    for (std::size_t r = 0; r <= rows; ++r) {
        row_ptr[r] = static_cast<IndexT>(outer[r]);
    }
    for (std::size_t k = 0; k < nnz; ++k) {
        col_idx[k] = static_cast<IndexT>(inner[k]);
        values[k] = val[k];
    }
    return keisan::CsrMatrix<T, IndexT>(rows, cols, std::move(row_ptr), std::move(col_idx), std::move(values));
}

// ============================================================================
// Comparison & Diagnostics
// ============================================================================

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
};

namespace detail {

template<typename T>
inline bool is_finite_val(T v) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        return std::isfinite(v);
    } else {
        (void)v;
        return true;
    }
}

template<typename T>
inline void check_element(T actual, T expected, Tolerance tol, bool& ok, double& abs_err, double& rel_err) noexcept {
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(actual) || !std::isfinite(expected)) {
            ok = false;
            abs_err = std::numeric_limits<double>::infinity();
            rel_err = std::numeric_limits<double>::infinity();
            return;
        }
        const double a = static_cast<double>(actual);
        const double b = static_cast<double>(expected);
        abs_err = std::abs(a - b);
        const double scale = std::max(std::abs(a), std::abs(b));
        rel_err = (scale > 0.0) ? (abs_err / scale) : abs_err;
        if (tol.abs == 0.0 && tol.rel == 0.0) {
            ok = (actual == expected);
        } else {
            ok = (abs_err <= tol.abs + tol.rel * scale);
        }
    } else {
        ok = (actual == expected);
        abs_err = ok ? 0.0 : static_cast<double>(actual > expected ? actual - expected : expected - actual);
        rel_err = abs_err;
    }
}

} // namespace detail

template<typename T>
inline void compare_scalars(T actual, T expected, Tolerance tol = Tolerance::for_type<T>(),
                            std::string_view label = "scalar") {
    bool ok = false;
    double abs_err = 0.0;
    double rel_err = 0.0;
    detail::check_element(actual, expected, tol, ok, abs_err, rel_err);
    if (!ok) {
        KEISAN_FAIL(label << " mismatch: actual=" << std::setprecision(17) << actual
                          << " expected=" << expected
                          << " abs_err=" << abs_err
                          << " rel_err=" << rel_err
                          << " (tol_abs=" << tol.abs << ", tol_rel=" << tol.rel << ")");
    }
}

template<typename T>
inline void compare_exact_scalars(T actual, T expected, std::string_view label = "scalar") {
    compare_scalars(actual, expected, Tolerance::exact(), label);
}

template<typename T>
inline ErrorStats compare_vectors(std::span<const T> actual, std::span<const T> expected,
                                  Tolerance tol = Tolerance::for_type<T>(),
                                  std::string_view label = "vector") {
    if (actual.size() != expected.size()) {
        KEISAN_FAIL(label << " size mismatch: actual.size()=" << actual.size()
                          << " expected.size()=" << expected.size());
    }

    ErrorStats stats;
    stats.count = actual.size();
    std::size_t first_bad_idx = 0;

    for (std::size_t i = 0; i < actual.size(); ++i) {
        bool ok = false;
        double abs_err = 0.0;
        double rel_err = 0.0;
        detail::check_element(actual[i], expected[i], tol, ok, abs_err, rel_err);
        if (abs_err > stats.max_abs) {
            stats.max_abs = abs_err;
            stats.max_abs_idx = i;
        }
        if (rel_err > stats.max_rel) {
            stats.max_rel = rel_err;
            stats.max_rel_idx = i;
        }
        if (!ok) {
            if (stats.mismatches == 0) {
                first_bad_idx = i;
            }
            ++stats.mismatches;
        }
    }

    if (stats.mismatches > 0) {
        KEISAN_FAIL(label << " mismatch (" << stats.mismatches << "/" << stats.count
                          << " elements failed)\n"
                          << "             first failure at idx=" << first_bad_idx
                          << ": actual=" << std::setprecision(17) << actual[first_bad_idx]
                          << " expected=" << expected[first_bad_idx] << "\n"
                          << "             max_abs=" << stats.max_abs << " (idx=" << stats.max_abs_idx << ")"
                          << ", max_rel=" << stats.max_rel << " (idx=" << stats.max_rel_idx << ")"
                          << " [tol_abs=" << tol.abs << ", tol_rel=" << tol.rel << "]");
    }
    return stats;
}

template<typename T>
inline ErrorStats compare_vectors(const std::vector<T>& actual, const std::vector<T>& expected,
                                  Tolerance tol = Tolerance::for_type<T>(),
                                  std::string_view label = "vector") {
    return compare_vectors(std::span<const T>(actual), std::span<const T>(expected), tol, label);
}

template<typename T>
inline ErrorStats compare_vectors(const keisan::aligned_vector<T>& actual, const keisan::aligned_vector<T>& expected,
                                  Tolerance tol = Tolerance::for_type<T>(),
                                  std::string_view label = "vector") {
    return compare_vectors(std::span<const T>(actual), std::span<const T>(expected), tol, label);
}

template<typename T, typename Derived>
inline ErrorStats compare_vectors(std::span<const T> actual, const Eigen::MatrixBase<Derived>& expected,
                                  Tolerance tol = Tolerance::for_type<T>(),
                                  std::string_view label = "vector") {
    auto exp_vec = to_std_vec(expected);
    return compare_vectors(actual, std::span<const T>(exp_vec), tol, label);
}

template<typename T, typename Derived>
inline ErrorStats compare_vectors(const std::vector<T>& actual, const Eigen::MatrixBase<Derived>& expected,
                                  Tolerance tol = Tolerance::for_type<T>(),
                                  std::string_view label = "vector") {
    return compare_vectors(std::span<const T>(actual), expected, tol, label);
}

template<typename T, typename Derived>
inline ErrorStats compare_vectors(const keisan::aligned_vector<T>& actual, const Eigen::MatrixBase<Derived>& expected,
                                  Tolerance tol = Tolerance::for_type<T>(),
                                  std::string_view label = "vector") {
    return compare_vectors(std::span<const T>(actual), expected, tol, label);
}

template<typename T>
inline ErrorStats compare_exact_vectors(std::span<const T> actual, std::span<const T> expected,
                                        std::string_view label = "vector") {
    return compare_vectors(actual, expected, Tolerance::exact(), label);
}

template<typename T, std::size_t Rows, std::size_t Cols, typename Derived>
inline ErrorStats compare_matrices(keisan::MatrixView<const T, Rows, Cols> actual,
                                   const Eigen::MatrixBase<Derived>& expected,
                                   Tolerance tol = Tolerance::for_type<std::remove_const_t<T>>(),
                                   std::string_view label = "matrix") {
    using Scalar = std::remove_const_t<T>;
    if (actual.rows() != static_cast<std::size_t>(expected.rows()) ||
        actual.cols() != static_cast<std::size_t>(expected.cols())) {
        KEISAN_FAIL(label << " dimension mismatch: actual("
                          << actual.rows() << "x" << actual.cols() << ") vs expected("
                          << expected.rows() << "x" << expected.cols() << ")");
    }

    ErrorStats stats;
    stats.count = actual.rows() * actual.cols();
    std::size_t first_r = 0, first_c = 0;

    for (std::size_t r = 0; r < actual.rows(); ++r) {
        for (std::size_t c = 0; c < actual.cols(); ++c) {
            const Scalar a = actual(r, c);
            const Scalar b = static_cast<Scalar>(expected(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)));
            bool ok = false;
            double abs_err = 0.0;
            double rel_err = 0.0;
            detail::check_element(a, b, tol, ok, abs_err, rel_err);
            const std::size_t flat_idx = r * actual.cols() + c;
            if (abs_err > stats.max_abs) {
                stats.max_abs = abs_err;
                stats.max_abs_idx = flat_idx;
            }
            if (rel_err > stats.max_rel) {
                stats.max_rel = rel_err;
                stats.max_rel_idx = flat_idx;
            }
            if (!ok) {
                if (stats.mismatches == 0) {
                    first_r = r;
                    first_c = c;
                }
                ++stats.mismatches;
            }
        }
    }

    if (stats.mismatches > 0) {
        KEISAN_FAIL(label << " mismatch (" << stats.mismatches << "/" << stats.count
                          << " entries failed)\n"
                          << "             first failure at (" << first_r << ", " << first_c << "): actual="
                          << std::setprecision(17) << actual(first_r, first_c)
                          << " expected=" << expected(static_cast<Eigen::Index>(first_r),
                                                      static_cast<Eigen::Index>(first_c)) << "\n"
                          << "             max_abs=" << stats.max_abs << ", max_rel=" << stats.max_rel
                          << " [tol_abs=" << tol.abs << ", tol_rel=" << tol.rel << "]");
    }
    return stats;
}

template<typename T, std::size_t Rows, std::size_t Cols, typename Derived>
inline ErrorStats compare_matrices(keisan::MatrixView<T, Rows, Cols> actual,
                                   const Eigen::MatrixBase<Derived>& expected,
                                   Tolerance tol = Tolerance::for_type<std::remove_const_t<T>>(),
                                   std::string_view label = "matrix") {
    return compare_matrices(keisan::MatrixView<const std::remove_const_t<T>, Rows, Cols>(actual),
                            expected, tol, label);
}

} // namespace keisan_tools
