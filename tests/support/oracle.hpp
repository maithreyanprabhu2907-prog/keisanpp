#pragma once

#include "support/rng.hpp"
#include "support/tolerance.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace keisan_test {

template<typename T>
[[nodiscard]] inline std::uint64_t encode_fp_bits(T val) noexcept {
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
[[nodiscard]] inline T decode_fp_bits(std::uint64_t raw) noexcept {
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

class OracleManager {
public:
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
    std::uint64_t seed = kDefaultSeed;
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
        records.clear();
        cursor = 0;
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
                std::cerr << "[FAIL] Invalid oracle record type '" << type_ch
                          << "' for tag " << tag << "\n";
                std::abort();
            }
            std::uint64_t rel_bits = 0;
            std::uint64_t abs_bits = 0;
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
                    std::cerr << "[FAIL] Truncated oracle data for tag " << tag
                              << " at index " << i << "\n";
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
        if (cursor >= records.size()) {
            std::cerr << "[FAIL] Oracle compare ran past end of oracle file at tag '" << tag
                      << "'\n";
            std::abort();
        }
        const Record& exp = records[cursor++];
        if (exp.tag != tag || exp.is_double != kIsDouble || exp.bits.size() != values.size()) {
            std::cerr << "[FAIL] Oracle structure mismatch: expected (" << exp.tag
                      << ", double=" << exp.is_double << ", n=" << exp.bits.size()
                      << "), got (" << tag << ", double=" << kIsDouble
                      << ", n=" << values.size() << ")\n";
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

} // namespace keisan_test
