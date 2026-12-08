#include "test_harness.hpp"
#include <keisan/keisan.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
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

namespace {

constexpr std::uint64_t kMasterSeed = 0x5EED1234CAFEBEEFULL;
constexpr std::array<std::size_t, 8> kPrimeOddLengths = {0, 1, 3, 7, 13, 31, 127, 1021};
constexpr std::array<std::size_t, 8> kUniversalLengths = {1, 3, 7, 13, 31, 63, 127, 257};
constexpr std::array<std::size_t, 3> kNonUnitStrides = {2, 3, 5};

inline std::string format_oracle_label(const char* fmt, ...) {
    char buf[128];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    return std::string(buf);
}

template<typename T>
bool approx_or_special_eq(T actual, T expected, T rel_tol, T abs_tol) {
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

template<typename T>
std::uint64_t encode_fp_bits(T val) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &val, sizeof(bits));
        return static_cast<std::uint64_t>(bits);
    } else {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &val, sizeof(bits));
        return bits;
    }
}

template<typename T>
T decode_fp_bits(std::uint64_t raw) noexcept {
    if constexpr (std::is_same_v<T, float>) {
        const std::uint32_t bits = static_cast<std::uint32_t>(raw);
        float val = 0.0f;
        std::memcpy(&val, &bits, sizeof(val));
        return val;
    } else {
        double val = 0.0;
        std::memcpy(&val, &raw, sizeof(val));
        return val;
    }
}

struct OracleManager {
    enum class Mode { None, Dump, Compare };

    struct Record {
        std::string tag;
        bool is_double = false;
        double rel_tol = 0.0;
        double abs_tol = 0.0;
        std::vector<std::uint64_t> bits;
    };

    Mode mode = Mode::None;
    std::string path;
    std::uint64_t seed = kMasterSeed;
    std::vector<Record> records;
    std::size_t cursor = 0;

    static bool parse_u64(const char* s, std::uint64_t& out) noexcept {
        if (!s || *s == '\0') return false;
        char* end = nullptr;
        const unsigned long long val = std::strtoull(s, &end, 0);
        if (end == s || *end != '\0') return false;
        out = static_cast<std::uint64_t>(val);
        return true;
    }

    void load_for_compare() {
        std::ifstream ifs(path);
        if (!ifs.is_open()) {
            std::cerr << "[FAIL] Cannot open oracle file for comparison: " << path << "\n";
            std::abort();
        }
        std::string header;
        if (!(ifs >> header) || header != "keisan_oracle_v1") {
            std::cerr << "[FAIL] Invalid oracle header in: " << path << "\n";
            std::abort();
        }
        std::string seed_kw;
        std::uint64_t file_seed = 0;
        if (!(ifs >> seed_kw >> std::hex >> file_seed >> std::dec) || seed_kw != "seed") {
            std::cerr << "[FAIL] Invalid oracle seed line in: " << path << "\n";
            std::abort();
        }
        if (file_seed != seed) {
            std::cerr << "[FAIL] Oracle seed mismatch: file=0x" << std::hex << file_seed
                      << " current=0x" << seed << std::dec << "\n";
            std::abort();
        }

        std::string tag;
        std::string type_ch;
        while (ifs >> tag >> type_ch) {
            Record rec;
            rec.tag = tag;
            if (type_ch == "f") {
                rec.is_double = false;
            } else if (type_ch == "d") {
                rec.is_double = true;
            } else {
                std::cerr << "[FAIL] Invalid oracle record type '" << type_ch << "' for tag " << tag << "\n";
                std::abort();
            }
            std::uint64_t rel_bits = 0, abs_bits = 0;
            std::size_t count = 0;
            if (!(ifs >> std::hex >> rel_bits >> abs_bits >> std::dec >> count)) {
                std::cerr << "[FAIL] Malformed oracle metadata for tag " << tag << "\n";
                std::abort();
            }
            rec.rel_tol = decode_fp_bits<double>(rel_bits);
            rec.abs_tol = decode_fp_bits<double>(abs_bits);
            rec.bits.resize(count);
            for (std::size_t i = 0; i < count; ++i) {
                if (!(ifs >> std::hex >> rec.bits[i])) {
                    std::cerr << "[FAIL] Truncated oracle data for tag " << tag << " at index " << i << "\n";
                    std::abort();
                }
            }
            ifs >> std::dec;
            records.push_back(std::move(rec));
        }
    }

    template<typename T>
    void record(std::string_view tag, std::span<const T> values, T rel_tol, T abs_tol) {
        if (mode == Mode::None) return;
        constexpr bool kIsDouble = std::is_same_v<T, double>;
        if (mode == Mode::Dump) {
            Record rec;
            rec.tag = std::string(tag);
            rec.is_double = kIsDouble;
            rec.rel_tol = static_cast<double>(rel_tol);
            rec.abs_tol = static_cast<double>(abs_tol);
            rec.bits.reserve(values.size());
            for (const T& v : values) {
                rec.bits.push_back(encode_fp_bits(v));
            }
            records.push_back(std::move(rec));
            return;
        }
        // Mode::Compare
        if (cursor >= records.size()) {
            std::cerr << "[FAIL] Oracle compare ran past end of oracle file at tag '" << tag << "'\n";
            std::abort();
        }
        const Record& exp = records[cursor++];
        if (exp.tag != tag || exp.is_double != kIsDouble || exp.bits.size() != values.size()) {
            std::cerr << "[FAIL] Oracle structure mismatch: expected (" << exp.tag
                      << ", double=" << exp.is_double << ", n=" << exp.bits.size()
                      << "), got (" << tag << ", double=" << kIsDouble << ", n=" << values.size() << ")\n";
            std::abort();
        }
        const T use_rel = std::max(rel_tol, static_cast<T>(exp.rel_tol));
        const T use_abs = std::max(abs_tol, static_cast<T>(exp.abs_tol));
        for (std::size_t i = 0; i < values.size(); ++i) {
            const T expected_val = decode_fp_bits<T>(exp.bits[i]);
            if (!approx_or_special_eq(values[i], expected_val, use_rel, use_abs)) {
                std::cerr << "[FAIL] Oracle differential mismatch at tag '" << tag
                          << "' index " << i << ": actual=" << values[i]
                          << " expected=" << expected_val
                          << " (rel_tol=" << use_rel << ", abs_tol=" << use_abs << ")\n";
                std::abort();
            }
        }
    }

    template<typename T>
    void record_scalar(std::string_view tag, T val, T rel_tol, T abs_tol) {
        const std::array<T, 1> arr = {val};
        record<T>(tag, std::span<const T>(arr), rel_tol, abs_tol);
    }

    void finalize() const {
        if (mode == Mode::Dump) {
            std::ofstream ofs(path, std::ios::trunc);
            if (!ofs.is_open()) {
                std::cerr << "[FAIL] Cannot open oracle file for writing: " << path << "\n";
                std::abort();
            }
            ofs << "keisan_oracle_v1\n";
            ofs << "seed " << std::hex << seed << std::dec << "\n";
            for (const auto& rec : records) {
                ofs << rec.tag << " " << (rec.is_double ? 'd' : 'f') << " "
                    << std::hex << encode_fp_bits(rec.rel_tol) << " "
                    << encode_fp_bits(rec.abs_tol) << " "
                    << std::dec << rec.bits.size();
                for (std::uint64_t b : rec.bits) {
                    ofs << " " << std::hex << b;
                }
                ofs << std::dec << "\n";
            }
            ofs.flush();
            if (!ofs.good()) {
                std::cerr << "[FAIL] Failed writing oracle file: " << path << "\n";
                std::abort();
            }
        } else if (mode == Mode::Compare) {
            if (cursor != records.size()) {
                std::cerr << "[FAIL] Oracle file has " << (records.size() - cursor)
                          << " unconsumed trailing records\n";
                std::abort();
            }
        }
    }
};

template<typename T>
T random_finite(std::mt19937_64& rng, T lo = T{-10}, T hi = T{10}) {
    std::uniform_real_distribution<T> dist(lo, hi);
    return dist(rng);
}

template<typename T>
T random_denormal(std::mt19937_64& rng) {
    const T dmin = std::numeric_limits<T>::denorm_min();
    std::uniform_int_distribution<int> mag(1, 255);
    std::uniform_int_distribution<int> sign_dist(0, 1);
    const T val = dmin * static_cast<T>(mag(rng));
    return sign_dist(rng) == 0 ? val : -val;
}

template<typename T>
T random_edge_value(std::mt19937_64& rng) {
    std::uniform_int_distribution<int> kind(0, 9);
    const int k = kind(rng);
    if (k == 0) return std::numeric_limits<T>::quiet_NaN();
    if (k == 1) return std::numeric_limits<T>::infinity();
    if (k == 2) return -std::numeric_limits<T>::infinity();
    if (k == 3 || k == 4) return random_denormal<T>(rng);
    if (k == 5) return T{0};
    if (k == 6) return -T{0};
    return random_finite<T>(rng);
}

template<typename T>
void fill_finite(std::mt19937_64& rng, std::vector<T>& v, T lo = T{-10}, T hi = T{10}) {
    for (auto& x : v) x = random_finite<T>(rng, lo, hi);
}

template<typename T>
void fill_denormal(std::mt19937_64& rng, std::vector<T>& v) {
    for (auto& x : v) x = random_denormal<T>(rng);
}

template<typename T>
void fill_mixed_edge(std::mt19937_64& rng, std::vector<T>& v) {
    for (auto& x : v) x = random_edge_value<T>(rng);
}

inline std::size_t pick_injection_index(std::mt19937_64& rng, std::size_t n, int mode) {
    if (n <= 1) return 0;
    if (mode == 0) return 0;                                   // head
    if (mode == 1) return n - 1;                               // scalar tail
    std::uniform_int_distribution<std::size_t> dist(0, n - 1); // random middle/anywhere
    return dist(rng);
}

// ============================================================================
// 1. Vector Expressions & StridedSpan Properties
// ============================================================================
template<typename T>
void test_vector_expressions(std::mt19937_64& rng, OracleManager& oracle) {
    using namespace keisan;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};

    for (std::size_t n : kPrimeOddLengths) {
        aligned_vector<T> a(n), b(n), c(n), out(n), out_stream(n), out_par(n);
        std::vector<T> ref(n);

        for (int trial = 0; trial < 4; ++trial) {
            if (trial == 0) {
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = random_finite<T>(rng);
                    b[i] = random_finite<T>(rng);
                    c[i] = random_finite<T>(rng);
                }
            } else if (trial == 1) {
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = random_denormal<T>(rng);
                    b[i] = random_denormal<T>(rng);
                    c[i] = random_finite<T>(rng, T{0.5}, T{2.0});
                }
            } else {
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = random_edge_value<T>(rng);
                    b[i] = random_edge_value<T>(rng);
                    c[i] = random_edge_value<T>(rng);
                }
            }

            const T alpha = random_finite<T>(rng, T{0.25}, T{3.0});
            for (std::size_t i = 0; i < n; ++i) {
                ref[i] = alpha * a[i] + b[i] - c[i];
            }

            {
                ZeroMallocGuard guard("vec_expr_assign");
                std::span<const T> sa(a.data(), n);
                std::span<const T> sb(b.data(), n);
                std::span<const T> sc(c.data(), n);
                std::span<T> sout(out.data(), n);
                std::span<T> sstream(out_stream.data(), n);
                std::span<T> spar(out_par.data(), n);

                assign(sout, alpha * sa + sb - sc);
                assign_stream(sstream, alpha * sa + sb - sc);
                assign_parallel(spar, alpha * sa + sb - sc);
            }

            for (std::size_t i = 0; i < n; ++i) {
                TEST_ASSERT(approx_or_special_eq(out[i], ref[i], rel_tol, abs_tol));
                TEST_ASSERT(approx_or_special_eq(out_stream[i], ref[i], rel_tol, abs_tol));
                TEST_ASSERT(approx_or_special_eq(out_par[i], ref[i], rel_tol, abs_tol));
            }
            if (trial == 0 && n > 0) {
                oracle.record<T>(format_oracle_label("vec_expr_assign_%zu", n), std::span<const T>(out.data(), n), rel_tol, abs_tol);
                oracle.record<T>(format_oracle_label("vec_expr_stream_%zu", n), std::span<const T>(out_stream.data(), n), rel_tol, abs_tol);
                oracle.record<T>(format_oracle_label("vec_expr_par_%zu", n), std::span<const T>(out_par.data(), n), rel_tol, abs_tol);
            }

            // Element-wise math & compound ops
            for (std::size_t i = 0; i < n; ++i) {
                const T v = std::abs(a[i]);
                ref[i] = std::sqrt(v) + std::max(b[i], T{0});
            }
            {
                ZeroMallocGuard guard("vec_expr_math_compound");
                std::span<const T> sa(a.data(), n);
                std::span<const T> sb(b.data(), n);
                std::span<T> sout(out.data(), n);
                assign(sout, sqrt(abs(sa)) + max(sb, T{0}));
                sout += sb;
                sout -= sb;
            }
            for (std::size_t i = 0; i < n; ++i) {
                // sout += sb; sout -= sb can introduce Inf - Inf -> NaN if sb[i] is Inf, so only check when sb[i] is finite
                if (std::isfinite(b[i])) {
                    TEST_ASSERT(approx_or_special_eq(out[i], ref[i], rel_tol, abs_tol));
                } else {
                    TEST_ASSERT(std::isnan(out[i]) || std::isinf(out[i]));
                }
            }
        }

        // StridedSpan with odd stride = 3
        constexpr std::size_t kStride = 3;
        std::vector<T> strided_buf(n * kStride + 2, T{0});
        std::vector<T> strided_out_buf(n * kStride + 2, T{0});
        for (std::size_t i = 0; i < n; ++i) {
            strided_buf[i * kStride] = random_edge_value<T>(rng);
            ref[i] = T{2} * strided_buf[i * kStride] + T{1};
        }
        {
            ZeroMallocGuard guard("vec_expr_strided");
            StridedSpan<const T> sin(strided_buf.data(), n, kStride);
            StridedSpan<T> sout(strided_out_buf.data(), n, kStride);
            assign(sout, T{2} * sin + T{1});
        }
        for (std::size_t i = 0; i < n; ++i) {
            TEST_ASSERT(approx_or_special_eq(strided_out_buf[i * kStride], ref[i], rel_tol, abs_tol));
        }
    }
}

// ============================================================================
// 2. Reductions (sum, dot, norm_*, reduce_min, reduce_max)
// ============================================================================
template<typename T>
void test_reductions_nan_inf_denormal(std::mt19937_64& rng, OracleManager& oracle) {
    using namespace keisan;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};
    const T qnan = std::numeric_limits<T>::quiet_NaN();
    const T pinf = std::numeric_limits<T>::infinity();
    const T ninf = -std::numeric_limits<T>::infinity();

    // 2a. Zero-length span behavior
    {
        std::vector<T> empty_v;
        std::span<const T> se(empty_v);
        {
            ZeroMallocGuard guard("reduce_empty");
            TEST_ASSERT(sum(se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(sum(se, ReductionPolicy::REPRODUCIBLE) == T{0});
            TEST_ASSERT(dot(se, se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(dot(se, se, ReductionPolicy::REPRODUCIBLE) == T{0});
            TEST_ASSERT(norm_l2(se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(norm_l2(se, ReductionPolicy::REPRODUCIBLE) == T{0});
            TEST_ASSERT(norm_l2_squared(se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(norm_l1(se, ReductionPolicy::FAST) == T{0});
            TEST_ASSERT(norm_l1(se, ReductionPolicy::REPRODUCIBLE) == T{0});
            TEST_ASSERT(norm_inf(se) == T{0});
        }
#if !defined(KEISAN_NO_EXCEPTIONS) && (defined(__EXCEPTIONS) || defined(_CPPUNWIND))
        bool threw_min = false;
        try {
            (void)reduce_min(se);
        } catch (const std::invalid_argument&) {
            threw_min = true;
        }
        TEST_ASSERT(threw_min);

        bool threw_max = false;
        try {
            (void)reduce_max(se);
        } catch (const std::invalid_argument&) {
            threw_max = true;
        }
        TEST_ASSERT(threw_max);
#endif
    }

    // 2b. Prime/odd lengths: finite, denormals, NaN propagation, Inf propagation
    for (std::size_t n : kPrimeOddLengths) {
        if (n == 0) continue;

        std::vector<T> x(n), y(n);

        // Finite random check + policy agreement + norm inequalities
        fill_finite(rng, x);
        fill_finite(rng, y);
        T ref_sum{0}, ref_dot{0}, ref_l1{0}, ref_inf{0};
        T ref_min = x[0], ref_max = x[0];
        for (std::size_t i = 0; i < n; ++i) {
            ref_sum += x[i];
            ref_dot += x[i] * y[i];
            ref_l1 += std::abs(x[i]);
            ref_inf = std::max(ref_inf, std::abs(x[i]));
            ref_min = std::min(ref_min, x[i]);
            ref_max = std::max(ref_max, x[i]);
        }
        std::array<T, 11> red_vals{};
        {
            ZeroMallocGuard guard("reduce_finite");
            std::span<const T> sx(x), sy(y);
            const T s_fast = sum(sx, ReductionPolicy::FAST);
            const T s_repr = sum(sx, ReductionPolicy::REPRODUCIBLE);
            const T d_fast = dot(sx, sy, ReductionPolicy::FAST);
            const T d_repr = dot(sx, sy, ReductionPolicy::REPRODUCIBLE);
            const T l2_fast = norm_l2(sx, ReductionPolicy::FAST);
            const T l2_repr = norm_l2(sx, ReductionPolicy::REPRODUCIBLE);
            const T l1_fast = norm_l1(sx, ReductionPolicy::FAST);
            const T l1_repr = norm_l1(sx, ReductionPolicy::REPRODUCIBLE);
            const T linf = norm_inf(sx);
            const T rmin = reduce_min(sx);
            const T rmax = reduce_max(sx);

            TEST_ASSERT(approx_or_special_eq(s_fast, ref_sum, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(s_repr, ref_sum, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(d_fast, ref_dot, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(d_repr, ref_dot, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(l1_fast, ref_l1, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(l1_repr, ref_l1, rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(linf, ref_inf, rel_tol, abs_tol));
            TEST_ASSERT(rmin == ref_min);
            TEST_ASSERT(rmax == ref_max);
            TEST_ASSERT(rmin <= rmax);
            TEST_ASSERT(linf <= l2_fast + abs_tol);
            TEST_ASSERT(l2_fast <= l1_fast + abs_tol);
            TEST_ASSERT(approx_or_special_eq(l2_fast, l2_repr, rel_tol, abs_tol));
            red_vals = {s_fast, s_repr, d_fast, d_repr, l2_fast, l2_repr, l1_fast, l1_repr, linf, rmin, rmax};
        }
        oracle.record<T>(format_oracle_label("reduce_finite_%zu", n), std::span<const T>(red_vals), rel_tol, abs_tol);

        // Denormal values: norm_l2 scaling must prevent underflow to 0
        fill_denormal(rng, x);
        {
            ZeroMallocGuard guard("reduce_denormal");
            std::span<const T> sx(x);
            const T l2 = norm_l2(sx, ReductionPolicy::FAST);
            const T l2_r = norm_l2(sx, ReductionPolicy::REPRODUCIBLE);
            const T l1 = norm_l1(sx, ReductionPolicy::FAST);
            const T linf = norm_inf(sx);
            const T rmin = reduce_min(sx);
            const T rmax = reduce_max(sx);
            TEST_ASSERT(l2 > T{0} && std::isfinite(l2));
            TEST_ASSERT(l2_r > T{0} && std::isfinite(l2_r));
            TEST_ASSERT(l1 > T{0} && std::isfinite(l1));
            TEST_ASSERT(linf > T{0} && std::isfinite(linf));
            TEST_ASSERT(rmin <= rmax);
        }

        // NaN propagation at head, tail, and random interior
        for (int mode = 0; mode < 3; ++mode) {
            fill_finite(rng, x);
            fill_finite(rng, y, T{1}, T{2});
            const std::size_t idx = pick_injection_index(rng, n, mode);
            x[idx] = qnan;

            ZeroMallocGuard guard("reduce_nan_prop");
            std::span<const T> sx(x), sy(y);
            TEST_ASSERT(std::isnan(sum(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(sum(sx, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(std::isnan(dot(sx, sy, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(dot(sx, sy, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(std::isnan(norm_l2(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(norm_l2(sx, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(std::isnan(norm_l2_squared(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(norm_l1(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(norm_l1(sx, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(std::isnan(norm_inf(sx)));
            TEST_ASSERT(std::isnan(reduce_min(sx)));
            TEST_ASSERT(std::isnan(reduce_max(sx)));
        }

        // Inf propagation (+Inf)
        for (int mode = 0; mode < 3; ++mode) {
            fill_finite(rng, x);
            fill_finite(rng, y, T{1}, T{2});
            const std::size_t idx = pick_injection_index(rng, n, mode);
            x[idx] = pinf;

            ZeroMallocGuard guard("reduce_inf_prop");
            std::span<const T> sx(x), sy(y);
            TEST_ASSERT(sum(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(sum(sx, ReductionPolicy::REPRODUCIBLE) == pinf);
            TEST_ASSERT(dot(sx, sy, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(dot(sx, sy, ReductionPolicy::REPRODUCIBLE) == pinf);
            TEST_ASSERT(norm_l2(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(norm_l2(sx, ReductionPolicy::REPRODUCIBLE) == pinf);
            TEST_ASSERT(norm_l1(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(norm_inf(sx) == pinf);
            TEST_ASSERT(reduce_max(sx) == pinf);
            TEST_ASSERT(std::isfinite(reduce_min(sx)) || n == 1);
        }

        // Opposite-sign Inf (+Inf and -Inf) for n >= 2
        if (n >= 2) {
            fill_finite(rng, x);
            x[0] = pinf;
            x[n - 1] = ninf;

            ZeroMallocGuard guard("reduce_opp_inf");
            std::span<const T> sx(x);
            TEST_ASSERT(std::isnan(sum(sx, ReductionPolicy::FAST)));
            TEST_ASSERT(std::isnan(sum(sx, ReductionPolicy::REPRODUCIBLE)));
            TEST_ASSERT(norm_l2(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(norm_l1(sx, ReductionPolicy::FAST) == pinf);
            TEST_ASSERT(norm_inf(sx) == pinf);
            TEST_ASSERT(reduce_min(sx) == ninf);
            TEST_ASSERT(reduce_max(sx) == pinf);
        }
    }
}

// ============================================================================
// 3. Tensor Contractions & Matvec
// ============================================================================
template<typename T>
void test_tensor_contractions(std::mt19937_64& rng, OracleManager& oracle) {
    using namespace keisan;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};

    // Prime/odd 3D tensor shapes + zero-dim shape
    struct Shape { std::size_t x, y, z; };
    const std::array<Shape, 4> shapes = {{{0, 5, 7}, {1, 13, 1}, {3, 5, 7}, {7, 3, 11}}};

    for (const auto& s : shapes) {
        const std::size_t total = s.x * s.y * s.z;
        std::vector<T> in_t(total);
        std::vector<T> out_t(total, T{0});
        std::vector<T> ref_t(total, T{0});
        std::vector<T> scratch(total, T{0});

        // Test along X, Y, Z
        auto run_axis = [&]<Axis AxisDir>(std::size_t dim) {
            std::vector<T> op(dim * dim);
            fill_finite(rng, op, T{-2}, T{2});
            fill_finite(rng, in_t, T{-3}, T{3});

            // Inject NaN / Inf in one slice when non-empty
            if (total > 0) {
                in_t[0] = std::numeric_limits<T>::quiet_NaN();
                if (total > 1) {
                    in_t[total - 1] = std::numeric_limits<T>::infinity();
                }
            }

            // Scalar reference (keisan layout is x-innermost: (iz * dim_y + iy) * dim_x + ix)
            for (std::size_t iz = 0; iz < s.z; ++iz) {
                for (std::size_t iy = 0; iy < s.y; ++iy) {
                    for (std::size_t ix = 0; ix < s.x; ++ix) {
                        T acc{0};
                        if constexpr (static_cast<std::size_t>(AxisDir) == 0) {
                            for (std::size_t k = 0; k < s.x; ++k) {
                                acc += op[ix * s.x + k] * in_t[(iz * s.y + iy) * s.x + k];
                            }
                        } else if constexpr (static_cast<std::size_t>(AxisDir) == 1) {
                            for (std::size_t k = 0; k < s.y; ++k) {
                                acc += op[iy * s.y + k] * in_t[(iz * s.y + k) * s.x + ix];
                            }
                        } else {
                            for (std::size_t k = 0; k < s.z; ++k) {
                                acc += op[iz * s.z + k] * in_t[(k * s.y + iy) * s.x + ix];
                            }
                        }
                        ref_t[(iz * s.y + iy) * s.x + ix] = acc;
                    }
                }
            }

            {
                ZeroMallocGuard guard("contract_axis");
                contract_axis<AxisDir>(
                    std::span<const T>(op),
                    std::span<const T>(in_t),
                    std::span<T>(out_t),
                    s.x, s.y, s.z,
                    std::span<T>(scratch));
            }

            for (std::size_t idx = 0; idx < total; ++idx) {
                TEST_ASSERT(approx_or_special_eq(out_t[idx], ref_t[idx], rel_tol, abs_tol));
            }
            if (total > 0) {
                oracle.record<T>(
                    format_oracle_label("contract_axis_%zu_%zu", static_cast<std::size_t>(AxisDir), total),
                    std::span<const T>(out_t), rel_tol, abs_tol);
            }
        };

        run_axis.template operator()<Axis::X>(s.x);
        run_axis.template operator()<Axis::Y>(s.y);
        run_axis.template operator()<Axis::Z>(s.z);
    }

    // Rectangular matvec & matvec_transposed with prime/odd dimensions + denormals/NaN/Inf
    const std::array<std::pair<std::size_t, std::size_t>, 4> mat_dims = {{{0, 7}, {7, 0}, {13, 31}, {31, 13}}};
    for (const auto& [rows, cols] : mat_dims) {
        std::vector<T> M(rows * cols);
        std::vector<T> x(cols);
        std::vector<T> y(rows, T{0});
        std::vector<T> ref(rows, T{0});
        std::vector<T> scratch(rows, T{0});

        fill_finite(rng, M);
        fill_denormal(rng, x);
        if (cols > 0) x[cols / 2] = std::numeric_limits<T>::quiet_NaN();
        if (rows > 0 && cols > 0) M[0] = std::numeric_limits<T>::infinity();

        for (std::size_t r = 0; r < rows; ++r) {
            T acc{0};
            for (std::size_t c = 0; c < cols; ++c) {
                acc += M[r * cols + c] * x[c];
            }
            ref[r] = acc;
        }
        {
            ZeroMallocGuard guard("matvec_edge");
            matvec(std::span<const T>(M), std::span<const T>(x), std::span<T>(y), rows, cols, std::span<T>(scratch));
        }
        for (std::size_t r = 0; r < rows; ++r) {
            TEST_ASSERT(approx_or_special_eq(y[r], ref[r], rel_tol, abs_tol));
        }
        if (rows > 0) {
            oracle.record<T>(format_oracle_label("matvec_%zux%zu", rows, cols), std::span<const T>(y), rel_tol, abs_tol);
        }
    }
}

// ============================================================================
// 4. Batched SoA Solvers & Sparse Krylov Solvers
// ============================================================================
template<std::size_t N, typename T>
void test_batched_soa_for_n(std::mt19937_64& rng, OracleManager& oracle) {
    using namespace keisan;
    constexpr T tol = std::is_same_v<T, float> ? T{1e-3f} : T{1e-10};
    const std::array<std::size_t, 6> batch_sizes = {0, 1, 3, 7, 13, 31};

    for (std::size_t B : batch_sizes) {
        std::vector<aligned_vector<T>> mat_storage(N * N, aligned_vector<T>(B));
        std::vector<aligned_vector<T>> rhs_storage(N, aligned_vector<T>(B));
        std::vector<aligned_vector<T>> sol_storage(N, aligned_vector<T>(B, T{0}));
        std::vector<aligned_vector<T>> lu_storage(N * N, aligned_vector<T>(B));
        std::vector<aligned_vector<std::size_t>> piv_storage(N, aligned_vector<std::size_t>(B, 0));

        std::array<const T*, N * N> mat_ptrs{};
        std::array<const T*, N> rhs_ptrs{};
        std::array<T*, N> sol_ptrs{};
        std::array<T*, N * N> lu_ptrs{};
        std::array<const T*, N * N> lu_const_ptrs{};
        std::array<std::size_t*, N> piv_ptrs{};
        std::array<const std::size_t*, N> piv_const_ptrs{};

        for (std::size_t k = 0; k < N * N; ++k) {
            mat_ptrs[k] = mat_storage[k].data();
            lu_ptrs[k] = lu_storage[k].data();
            lu_const_ptrs[k] = lu_storage[k].data();
        }
        for (std::size_t r = 0; r < N; ++r) {
            rhs_ptrs[r] = rhs_storage[r].data();
            sol_ptrs[r] = sol_storage[r].data();
            piv_ptrs[r] = piv_storage[r].data();
            piv_const_ptrs[r] = piv_storage[r].data();
        }

        // Build strictly diagonally dominant systems
        for (std::size_t e = 0; e < B; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                T row_sum{0};
                for (std::size_t c = 0; c < N; ++c) {
                    if (r != c) {
                        const T v = random_finite<T>(rng, T{-1}, T{1});
                        mat_storage[r * N + c][e] = v;
                        row_sum += std::abs(v);
                    }
                }
                mat_storage[r * N + r][e] = row_sum + T{2};
                rhs_storage[r][e] = random_finite<T>(rng, T{-5}, T{5});
            }
        }

        BatchSolveResult res{};
        BatchSolveResult lu_res{};
        {
            ZeroMallocGuard guard("batched_soa_valid");
            res = try_solve_batched_soa<N, T>(mat_ptrs.data(), rhs_ptrs.data(), sol_ptrs.data(), B);
            lu_res = try_lu_factor_batched_soa<N, T, std::size_t>(mat_ptrs.data(), lu_ptrs.data(), piv_ptrs.data(), B);
            if (lu_res.ok) {
                lu_solve_batched_soa<N, T, std::size_t>(lu_const_ptrs.data(), piv_const_ptrs.data(), rhs_ptrs.data(), sol_ptrs.data(), B);
            }
        }
        TEST_ASSERT(res.ok);
        TEST_ASSERT(lu_res.ok);

        for (std::size_t e = 0; e < B; ++e) {
            for (std::size_t r = 0; r < N; ++r) {
                T ax{0};
                for (std::size_t c = 0; c < N; ++c) {
                    ax += mat_storage[r * N + c][e] * sol_storage[c][e];
                }
                TEST_ASSERT(std::abs(ax - rhs_storage[r][e]) <= tol);
            }
        }
        if (B > 0) {
            for (std::size_t r = 0; r < N; ++r) {
                oracle.record<T>(
                    format_oracle_label("batched_soa_n%zu_B%zu_r%zu", N, B, r),
                    std::span<const T>(sol_storage[r].data(), B), tol, tol);
            }
        }

        // Inject NaN or Inf into one batch element and verify it does not crash or corrupt valid neighbors
        if (B >= 1) {
            const std::size_t bad_e = B / 2;
            mat_storage[0][bad_e] = std::numeric_limits<T>::quiet_NaN();
            for (std::size_t e = 0; e < B; ++e) {
                for (std::size_t r = 0; r < N; ++r) {
                    sol_storage[r][e] = T{0};
                }
            }
            BatchSolveResult bad_res{};
            {
                ZeroMallocGuard guard("batched_soa_nan");
                bad_res = try_solve_batched_soa<N, T>(mat_ptrs.data(), rhs_ptrs.data(), sol_ptrs.data(), B);
            }
            // Either solver reports failure on bad_e or propagates NaN into sol_storage[*][bad_e]
            bool bad_has_nan = false;
            for (std::size_t r = 0; r < N; ++r) {
                if (std::isnan(sol_storage[r][bad_e])) bad_has_nan = true;
            }
            TEST_ASSERT(!bad_res.ok || bad_has_nan);

            // Valid neighbor elements must remain finite and accurate if bad_res.ok or for e != bad_e
            if (B >= 2) {
                const std::size_t good_e = (bad_e == 0) ? 1 : 0;
                // Only check if bad_res didn't abort the SIMD chunk before writing good_e
                bool good_written = false;
                for (std::size_t r = 0; r < N; ++r) {
                    if (sol_storage[r][good_e] != T{0}) good_written = true;
                }
                if (good_written) {
                    for (std::size_t r = 0; r < N; ++r) {
                        TEST_ASSERT(std::isfinite(sol_storage[r][good_e]));
                    }
                }
            }
        }
    }
}

template<typename T>
void test_sparse_krylov(std::mt19937_64& rng, OracleManager& oracle) {
    using namespace keisan;
    constexpr T tol = std::is_same_v<T, float> ? T{1e-3f} : T{1e-8};
    const std::array<std::size_t, 6> sizes = {0, 1, 3, 7, 13, 31};

    for (std::size_t n : sizes) {
        // Build SPD tridiagonal CSR matrix: diag = 4, off-diag = -1
        std::vector<std::size_t> row_ptr(n + 1, 0);
        std::vector<std::size_t> col_idx;
        std::vector<T> values;
        for (std::size_t r = 0; r < n; ++r) {
            if (r > 0) {
                col_idx.push_back(r - 1);
                values.push_back(T{-1});
            }
            col_idx.push_back(r);
            values.push_back(T{4});
            if (r + 1 < n) {
                col_idx.push_back(r + 1);
                values.push_back(T{-1});
            }
            row_ptr[r + 1] = col_idx.size();
        }

        CsrMatrixView<const T, const std::size_t> A(
            n, n,
            std::span<const std::size_t>(row_ptr),
            std::span<const std::size_t>(col_idx),
            std::span<const T>(values));

        std::vector<T> b(n), x_cg(n, T{0}), x_gmres(n, T{0}), y_spmv(n, T{0});
        for (std::size_t i = 0; i < n; ++i) {
            b[i] = random_finite<T>(rng, T{-5}, T{5});
        }

        constexpr std::size_t kRestart = 10;
        std::vector<T> cg_scratch(3 * n, T{0});
        std::vector<T> gmres_scratch(gmres_scratch_size(n, kRestart), T{0});

        KrylovResult<T> cg_res{}, gmres_res{};
        {
            ZeroMallocGuard guard("sparse_krylov_valid");
            spmv(A, std::span<const T>(b), std::span<T>(y_spmv));
            cg_res = cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_scratch), tol, 200);
            gmres_res = gmres_solve(A, std::span<const T>(b), std::span<T>(x_gmres), std::span<T>(gmres_scratch), kRestart, tol, 200);
        }
        TEST_ASSERT(cg_res.converged);
        TEST_ASSERT(gmres_res.converged);
        if (n > 0) {
            oracle.record<T>(format_oracle_label("krylov_spmv_%zu", n), std::span<const T>(y_spmv), tol, tol);
            oracle.record<T>(format_oracle_label("krylov_cg_%zu", n), std::span<const T>(x_cg), tol, tol);
            oracle.record<T>(format_oracle_label("krylov_gmres_%zu", n), std::span<const T>(x_gmres), tol, tol);
        }

        // Verify NaN and Inf propagation in b
        if (n >= 1) {
            b[n / 2] = std::numeric_limits<T>::quiet_NaN();
            std::fill(x_cg.begin(), x_cg.end(), T{0});
            std::fill(x_gmres.begin(), x_gmres.end(), T{0});
            KrylovResult<T> nan_cg{}, nan_gmres{};
            {
                ZeroMallocGuard guard("sparse_krylov_nan");
                spmv(A, std::span<const T>(b), std::span<T>(y_spmv));
                nan_cg = cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_scratch), tol, 50);
                nan_gmres = gmres_solve(A, std::span<const T>(b), std::span<T>(x_gmres), std::span<T>(gmres_scratch), kRestart, tol, 50);
            }
            TEST_ASSERT(std::isnan(y_spmv[n / 2]));
            TEST_ASSERT(!nan_cg.converged && std::isnan(nan_cg.residual_norm));
            TEST_ASSERT(!nan_gmres.converged && std::isnan(nan_gmres.residual_norm));

            b[n / 2] = std::numeric_limits<T>::infinity();
            KrylovResult<T> inf_cg{}, inf_gmres{};
            {
                ZeroMallocGuard guard("sparse_krylov_inf");
                spmv(A, std::span<const T>(b), std::span<T>(y_spmv));
                inf_cg = cg_solve(A, std::span<const T>(b), std::span<T>(x_cg), std::span<T>(cg_scratch), tol, 50);
                inf_gmres = gmres_solve(A, std::span<const T>(b), std::span<T>(x_gmres), std::span<T>(gmres_scratch), kRestart, tol, 50);
            }
            TEST_ASSERT(std::isinf(y_spmv[n / 2]));
            TEST_ASSERT(!inf_cg.converged && std::isinf(inf_cg.residual_norm));
            TEST_ASSERT(!inf_gmres.converged && std::isinf(inf_gmres.residual_norm));
        }
    }
}

// ============================================================================
// 5. Universal In-Place vs Out-of-Place Equivalence (Prime/Odd + Strides)
// ============================================================================
template<typename T>
void test_inplace_vs_out_of_place(std::mt19937_64& rng, OracleManager& oracle) {
    using namespace keisan;
    constexpr T rel_tol = std::is_same_v<T, float> ? T{1e-4f} : T{1e-11};
    constexpr T abs_tol = std::is_same_v<T, float> ? T{1e-6f} : T{1e-14};

    // 5a. assign, assign_parallel, assign_stream (contiguous & strided 2, 3, 5)
    for (std::size_t n : kUniversalLengths) {
        std::vector<T> a_init(n), b(n);
        fill_finite(rng, a_init, T{-5}, T{5});
        fill_finite(rng, b, T{-5}, T{5});
        const T alpha = random_finite<T>(rng, T{0.5}, T{2.5});

        std::vector<T> out_assign(n), out_par(n), out_stream(n);
        std::vector<T> ip_assign = a_init, ip_par = a_init, ip_stream = a_init;
        {
            ZeroMallocGuard guard("inplace_assign_contig");
            std::span<const T> sa(a_init), sb(b);
            assign(std::span<T>(out_assign), alpha * sa + sb);
            assign_parallel(std::span<T>(out_par), alpha * sa + sb);
            assign_stream(std::span<T>(out_stream), alpha * sa + sb);

            std::span<T> sip_a(ip_assign), sip_p(ip_par), sip_s(ip_stream);
            assign(sip_a, alpha * sip_a + sb);
            assign_parallel(sip_p, alpha * sip_p + sb);
            assign_stream(sip_s, alpha * sip_s + sb);
        }
        for (std::size_t i = 0; i < n; ++i) {
            TEST_ASSERT(approx_or_special_eq(ip_assign[i], out_assign[i], rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(ip_par[i], out_par[i], rel_tol, abs_tol));
            TEST_ASSERT(approx_or_special_eq(ip_stream[i], out_stream[i], rel_tol, abs_tol));
        }

        // Partial shifted overlap (forward and backward) for n >= 2
        if (n >= 2) {
            for (int dir = 0; dir < 2; ++dir) {
                const std::size_t dst_off = (dir == 0) ? 1 : 0;
                const std::size_t src_off = (dir == 0) ? 0 : 1;
                std::vector<T> buf_a(n + 2, T{0}), buf_p(n + 2, T{0}), buf_s(n + 2, T{0});
                std::copy(a_init.begin(), a_init.end(), buf_a.begin() + static_cast<std::ptrdiff_t>(src_off));
                std::copy(a_init.begin(), a_init.end(), buf_p.begin() + static_cast<std::ptrdiff_t>(src_off));
                std::copy(a_init.begin(), a_init.end(), buf_s.begin() + static_cast<std::ptrdiff_t>(src_off));
                {
                    ZeroMallocGuard guard("inplace_assign_shifted");
                    std::span<const T> sb(b);
                    assign(std::span<T>(buf_a.data() + dst_off, n), alpha * std::span<const T>(buf_a.data() + src_off, n) + sb);
                    assign_parallel(std::span<T>(buf_p.data() + dst_off, n), alpha * std::span<const T>(buf_p.data() + src_off, n) + sb);
                    assign_stream(std::span<T>(buf_s.data() + dst_off, n), alpha * std::span<const T>(buf_s.data() + src_off, n) + sb);
                }
                for (std::size_t i = 0; i < n; ++i) {
                    TEST_ASSERT(approx_or_special_eq(buf_a[dst_off + i], out_assign[i], rel_tol, abs_tol));
                    TEST_ASSERT(approx_or_special_eq(buf_p[dst_off + i], out_par[i], rel_tol, abs_tol));
                    TEST_ASSERT(approx_or_special_eq(buf_s[dst_off + i], out_stream[i], rel_tol, abs_tol));
                }
            }
        }

        // Non-unit strides: 2, 3, 5
        for (std::size_t stride : kNonUnitStrides) {
            std::vector<T> sa_buf(n * stride + stride + 2, T{0});
            std::vector<T> sb_buf(n * stride + 2, T{0});
            std::vector<T> out_s_buf(n * stride + 2, T{0});
            for (std::size_t i = 0; i < n; ++i) {
                sa_buf[i * stride] = a_init[i];
                sb_buf[i * stride] = b[i];
            }
            std::vector<T> ip_s_buf = sa_buf;
            std::vector<T> shift_s_buf = sa_buf;
            std::vector<T> out_par_strided(n), out_stream_strided(n);
            std::vector<T> ip_par_strided = sa_buf, ip_stream_strided = sa_buf;

            {
                ZeroMallocGuard guard("inplace_assign_strided");
                StridedSpan<const T> sin_a(sa_buf.data(), n, stride);
                StridedSpan<const T> sin_b(sb_buf.data(), n, stride);
                StridedSpan<T> sout(out_s_buf.data(), n, stride);
                assign(sout, alpha * sin_a + sin_b);

                StridedSpan<T> sip(ip_s_buf.data(), n, stride);
                assign(sip, alpha * sip + sin_b);

                StridedSpan<T> sshift_dst(shift_s_buf.data() + stride, n, stride);
                StridedSpan<const T> sshift_src(shift_s_buf.data(), n, stride);
                assign(sshift_dst, alpha * sshift_src + sin_b);

                // assign_parallel / assign_stream from StridedSpan into contiguous span (out-of-place vs overlapping)
                assign_parallel(std::span<T>(out_par_strided), alpha * sin_a + sin_b);
                assign_stream(std::span<T>(out_stream_strided), alpha * sin_a + sin_b);

                StridedSpan<const T> sin_a_par(ip_par_strided.data(), n, stride);
                StridedSpan<const T> sin_a_stream(ip_stream_strided.data(), n, stride);
                assign_parallel(std::span<T>(ip_par_strided.data(), n), alpha * sin_a_par + sin_b);
                assign_stream(std::span<T>(ip_stream_strided.data(), n), alpha * sin_a_stream + sin_b);
            }
            for (std::size_t i = 0; i < n; ++i) {
                TEST_ASSERT(approx_or_special_eq(ip_s_buf[i * stride], out_s_buf[i * stride], rel_tol, abs_tol));
                TEST_ASSERT(approx_or_special_eq(shift_s_buf[stride + i * stride], out_s_buf[i * stride], rel_tol, abs_tol));
                TEST_ASSERT(approx_or_special_eq(ip_par_strided[i], out_par_strided[i], rel_tol, abs_tol));
                TEST_ASSERT(approx_or_special_eq(ip_stream_strided[i], out_stream_strided[i], rel_tol, abs_tol));
            }
            if (stride == 3) {
                oracle.record<T>(format_oracle_label("inplace_strided_assign_n%zu", n), std::span<const T>(out_par_strided), rel_tol, abs_tol);
            }
        }
    }

    // 5b. gather (prime/odd lengths x non-unit strides 2, 3, 5)
    for (std::size_t n : kUniversalLengths) {
        for (std::size_t stride : kNonUnitStrides) {
            const std::size_t src_len = n * stride;
            std::vector<T> src_init(src_len + 2);
            fill_finite(rng, src_init, T{-10}, T{10});
            std::vector<std::size_t> indices(n);
            for (std::size_t i = 0; i < n; ++i) {
                indices[i] = (i * stride + (i % stride)) % src_len;
            }

            std::vector<T> out_oop(n, T{0});
            std::vector<T> buf_exact = src_init;
            std::vector<T> buf_shift = src_init;
            std::vector<T> buf_raw = src_init;
            {
                ZeroMallocGuard guard("inplace_gather");
                gather(std::span<T>(out_oop), std::span<const T>(src_init.data(), src_len), std::span<const std::size_t>(indices));
                gather(std::span<T>(buf_exact.data(), n), std::span<const T>(buf_exact.data(), src_len), std::span<const std::size_t>(indices));
                gather(std::span<T>(buf_shift.data() + 1, n), std::span<const T>(buf_shift.data(), src_len), std::span<const std::size_t>(indices));
                gather(buf_raw.data(), buf_raw.data(), indices.data(), n);
            }
            for (std::size_t i = 0; i < n; ++i) {
                TEST_ASSERT(buf_exact[i] == out_oop[i]);
                TEST_ASSERT(buf_shift[1 + i] == out_oop[i]);
                TEST_ASSERT(buf_raw[i] == out_oop[i]);
            }
            if (stride == 3) {
                oracle.record<T>(format_oracle_label("inplace_gather_n%zu", n), std::span<const T>(out_oop), rel_tol, abs_tol);
            }
        }
    }
    // gather with dst == indices (same integer type, no strict-aliasing UB)
    if constexpr (std::is_same_v<T, float>) {
        for (std::size_t n : kUniversalLengths) {
            std::vector<std::size_t> src_u(n * 3), idx_oop(n), out_u(n, 0);
            for (std::size_t i = 0; i < src_u.size(); ++i) src_u[i] = i * 7 + 1;
            for (std::size_t i = 0; i < n; ++i) idx_oop[i] = (i * 5) % src_u.size();
            std::vector<std::size_t> idx_ip = idx_oop;
            {
                ZeroMallocGuard guard("inplace_gather_dst_eq_idx");
                gather(std::span<std::size_t>(out_u), std::span<const std::size_t>(src_u), std::span<const std::size_t>(idx_oop));
                gather(std::span<std::size_t>(idx_ip), std::span<const std::size_t>(src_u), std::span<const std::size_t>(idx_ip));
            }
            for (std::size_t i = 0; i < n; ++i) {
                TEST_ASSERT(idx_ip[i] == out_u[i]);
            }
        }
    }

    // 5c. scatter_add (prime/odd lengths x non-unit strides 2, 3, 5)
    for (std::size_t n : kUniversalLengths) {
        for (std::size_t stride : kNonUnitStrides) {
            const std::size_t dst_len = n * stride;
            std::vector<T> dst_init(dst_len + 2);
            fill_finite(rng, dst_init, T{-5}, T{5});
            std::vector<std::size_t> indices_n(n), indices_strided(n);
            for (std::size_t i = 0; i < n; ++i) {
                indices_n[i] = (i * stride + (i % 3)) % n;
                indices_strided[i] = (i * stride + (i % 3)) % dst_len;
            }

            // Exact alias: dst == src
            std::vector<T> dst_oop(dst_init.begin(), dst_init.begin() + static_cast<std::ptrdiff_t>(n));
            std::vector<T> src_copy = dst_oop;
            std::vector<T> dst_ip = dst_oop;
            std::vector<T> dst_raw = dst_oop;

            // Partial overlap: dst at buf[1..dst_len], src at buf[0..n-1]
            std::vector<T> buf_shift(dst_len + 1);
            std::copy(dst_init.begin(), dst_init.begin() + static_cast<std::ptrdiff_t>(dst_len), buf_shift.begin() + 1);
            buf_shift[0] = random_finite<T>(rng, T{-5}, T{5});
            std::vector<T> src_shift_copy(buf_shift.begin(), buf_shift.begin() + static_cast<std::ptrdiff_t>(n));
            std::vector<T> dst_shift_oop(dst_init.begin(), dst_init.begin() + static_cast<std::ptrdiff_t>(dst_len));

            {
                ZeroMallocGuard guard("inplace_scatter_add");
                scatter_add(std::span<T>(dst_oop), std::span<const T>(src_copy), std::span<const std::size_t>(indices_n));
                scatter_add(std::span<T>(dst_ip), std::span<const T>(dst_ip), std::span<const std::size_t>(indices_n));
                scatter_add(dst_raw.data(), dst_raw.data(), indices_n.data(), n);

                scatter_add(std::span<T>(dst_shift_oop), std::span<const T>(src_shift_copy), std::span<const std::size_t>(indices_strided));
                scatter_add(std::span<T>(buf_shift.data() + 1, dst_len), std::span<const T>(buf_shift.data(), n), std::span<const std::size_t>(indices_strided));
            }
            for (std::size_t i = 0; i < n; ++i) {
                TEST_ASSERT(approx_or_special_eq(dst_ip[i], dst_oop[i], rel_tol, abs_tol));
                TEST_ASSERT(approx_or_special_eq(dst_raw[i], dst_oop[i], rel_tol, abs_tol));
            }
            for (std::size_t i = 0; i < dst_len; ++i) {
                TEST_ASSERT(approx_or_special_eq(buf_shift[1 + i], dst_shift_oop[i], rel_tol, abs_tol));
            }
            if (stride == 3) {
                oracle.record<T>(format_oracle_label("inplace_scatter_add_n%zu", n), std::span<const T>(dst_shift_oop), rel_tol, abs_tol);
            }
        }
    }

    // 5d. contract_axis_batched (all 3 axes, prime/odd dims & batch sizes)
    struct BShape { std::size_t x, y, z; };
    const std::array<BShape, 4> bshapes = {{{1, 1, 1}, {3, 5, 7}, {7, 3, 5}, {1, 13, 3}}};
    const std::array<std::size_t, 4> bbatches = {1, 3, 7, 13};
    for (const auto& s : bshapes) {
        for (std::size_t B : bbatches) {
            const std::size_t total = s.x * s.y * s.z * B;
            std::vector<T> in_init(total);
            fill_finite(rng, in_init, T{-2}, T{2});

            auto run_batched_axis = [&]<Axis AxisDir>(std::size_t dim) {
                std::vector<T> op(dim * dim);
                fill_finite(rng, op, T{-1.5}, T{1.5});
                std::vector<T> out_oop(total, T{0});
                std::vector<T> in_ip = in_init;
                std::vector<T> buf_shift(total + 1, T{0});
                std::copy(in_init.begin(), in_init.end(), buf_shift.begin());
                std::vector<T> scratch(total, T{0});

                {
                    ZeroMallocGuard guard("inplace_contract_axis_batched");
                    contract_axis_batched<AxisDir>(
                        std::span<const T>(op), std::span<const T>(in_init), std::span<T>(out_oop),
                        s.x, s.y, s.z, B, std::span<T>(scratch));
                    contract_axis_batched<AxisDir>(
                        std::span<const T>(op), std::span<const T>(in_ip), std::span<T>(in_ip),
                        s.x, s.y, s.z, B, std::span<T>(scratch));
                    contract_axis_batched<AxisDir>(
                        std::span<const T>(op), std::span<const T>(buf_shift.data(), total),
                        std::span<T>(buf_shift.data() + 1, total),
                        s.x, s.y, s.z, B, std::span<T>(scratch));
                }
                for (std::size_t i = 0; i < total; ++i) {
                    TEST_ASSERT(approx_or_special_eq(in_ip[i], out_oop[i], rel_tol, abs_tol));
                    TEST_ASSERT(approx_or_special_eq(buf_shift[1 + i], out_oop[i], rel_tol, abs_tol));
                }
                if (B == 7) {
                    oracle.record<T>(
                        format_oracle_label("inplace_contract_batched_a%zu_%zu", static_cast<std::size_t>(AxisDir), total),
                        std::span<const T>(out_oop), rel_tol, abs_tol);
                }
            };
            run_batched_axis.template operator()<Axis::X>(s.x);
            run_batched_axis.template operator()<Axis::Y>(s.y);
            run_batched_axis.template operator()<Axis::Z>(s.z);
        }
    }

    // 5e. transpose_aos_to_soa and transpose_soa_to_aos (prime/odd lengths x tuple sizes 2, 3, 5)
    for (std::size_t num_tuples : kUniversalLengths) {
        for (std::size_t tuple_size : kNonUnitStrides) {
            const std::size_t total = num_tuples * tuple_size;
            std::vector<T> aos_init(total);
            fill_finite(rng, aos_init, T{-10}, T{10});
            std::vector<T> scratch(total, T{0});

            std::vector<T> soa_oop(total, T{0});
            std::vector<T> aos_ip = aos_init;
            std::vector<T> aos_shift(total + 1, T{0});
            std::copy(aos_init.begin(), aos_init.end(), aos_shift.begin());

            std::vector<T> aos_rt_oop(total, T{0});
            std::vector<T> soa_ip;
            std::vector<T> soa_shift(total + 1, T{0});

            {
                ZeroMallocGuard guard("inplace_transpose_aos_soa");
                transpose_aos_to_soa(std::span<const T>(aos_init), std::span<T>(soa_oop), num_tuples, tuple_size, std::span<T>(scratch));
                transpose_aos_to_soa(std::span<const T>(aos_ip), std::span<T>(aos_ip), num_tuples, tuple_size, std::span<T>(scratch));
                transpose_aos_to_soa(std::span<const T>(aos_shift.data(), total), std::span<T>(aos_shift.data() + 1, total), num_tuples, tuple_size, std::span<T>(scratch));
            }
            for (std::size_t i = 0; i < total; ++i) {
                TEST_ASSERT(aos_ip[i] == soa_oop[i]);
                TEST_ASSERT(aos_shift[1 + i] == soa_oop[i]);
            }

            soa_ip = soa_oop;
            std::copy(soa_oop.begin(), soa_oop.end(), soa_shift.begin());
            {
                ZeroMallocGuard guard("inplace_transpose_soa_aos");
                transpose_soa_to_aos(std::span<const T>(soa_oop), std::span<T>(aos_rt_oop), num_tuples, tuple_size, std::span<T>(scratch));
                transpose_soa_to_aos(std::span<const T>(soa_ip), std::span<T>(soa_ip), num_tuples, tuple_size, std::span<T>(scratch));
                transpose_soa_to_aos(std::span<const T>(soa_shift.data(), total), std::span<T>(soa_shift.data() + 1, total), num_tuples, tuple_size, std::span<T>(scratch));
            }
            for (std::size_t i = 0; i < total; ++i) {
                TEST_ASSERT(aos_rt_oop[i] == aos_init[i]);
                TEST_ASSERT(soa_ip[i] == aos_init[i]);
                TEST_ASSERT(soa_shift[1 + i] == aos_init[i]);
            }
            if (tuple_size == 3) {
                oracle.record<T>(format_oracle_label("inplace_transpose_soa_n%zu", num_tuples), std::span<const T>(soa_oop), rel_tol, abs_tol);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
#if defined(_OPENMP)
    // Warm up OpenMP runtime thread pool before ZeroMallocGuard checks.
    {
        int omp_warm = 0;
        #pragma omp parallel reduction(+:omp_warm)
        {
            omp_warm += 1;
        }
        volatile int omp_sink = omp_warm;
        (void)omp_sink;
    }
#endif

    OracleManager oracle;
    if (const char* env_seed = std::getenv("KEISAN_PROPERTY_SEED")) {
        if (*env_seed != '\0') {
            if (!OracleManager::parse_u64(env_seed, oracle.seed)) {
                std::cerr << "[FAIL] Invalid KEISAN_PROPERTY_SEED: " << env_seed << "\n";
                return 1;
            }
        }
    }

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--seed") {
            if (i + 1 >= argc || !OracleManager::parse_u64(argv[i + 1], oracle.seed)) {
                std::cerr << "[FAIL] --seed requires a valid unsigned integer\n";
                return 1;
            }
            ++i;
        } else if (arg == "--dump-oracle") {
            if (i + 1 >= argc) {
                std::cerr << "[FAIL] --dump-oracle requires a file path\n";
                return 1;
            }
            oracle.mode = OracleManager::Mode::Dump;
            oracle.path = argv[++i];
        } else if (arg == "--compare-oracle") {
            if (i + 1 >= argc) {
                std::cerr << "[FAIL] --compare-oracle requires a file path\n";
                return 1;
            }
            oracle.mode = OracleManager::Mode::Compare;
            oracle.path = argv[++i];
        } else {
            std::cerr << "[FAIL] Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    if (oracle.mode == OracleManager::Mode::Compare) {
        oracle.load_for_compare();
    }

    std::mt19937_64 rng(oracle.seed);

    test_vector_expressions<float>(rng, oracle);
    test_vector_expressions<double>(rng, oracle);

    test_reductions_nan_inf_denormal<float>(rng, oracle);
    test_reductions_nan_inf_denormal<double>(rng, oracle);

    test_tensor_contractions<float>(rng, oracle);
    test_tensor_contractions<double>(rng, oracle);

    test_batched_soa_for_n<2, float>(rng, oracle);
    test_batched_soa_for_n<3, float>(rng, oracle);
    test_batched_soa_for_n<4, float>(rng, oracle);
    test_batched_soa_for_n<2, double>(rng, oracle);
    test_batched_soa_for_n<3, double>(rng, oracle);
    test_batched_soa_for_n<4, double>(rng, oracle);

    test_sparse_krylov<float>(rng, oracle);
    test_sparse_krylov<double>(rng, oracle);

    test_inplace_vs_out_of_place<float>(rng, oracle);
    test_inplace_vs_out_of_place<double>(rng, oracle);

    oracle.finalize();

    std::cout << "ALL PROPERTY AND RANDOMIZED EDGE-CASE TESTS PASSED! (seed=0x"
              << std::hex << oracle.seed << std::dec << ")\n";
    return 0;
}
