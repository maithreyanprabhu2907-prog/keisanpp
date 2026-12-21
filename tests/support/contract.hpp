#pragma once

#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <string>

namespace keisan_test_detail {
inline std::string join_contract_ids(std::initializer_list<const char*> ids) {
    std::size_t total = 0;
    for (const char* id : ids) {
        total += (id == nullptr ? 0 : std::strlen(id)) + 1;
    }
    if (total == 0) return {};
    std::string joined(total - 1, '\0');
    std::size_t pos = 0;
    for (const char* id : ids) {
        if (pos != 0) joined[pos++] = ',';
        const std::size_t len = id == nullptr ? 0 : std::strlen(id);
        if (len != 0) std::memcpy(joined.data() + pos, id, len);
        pos += len;
    }
    return joined;
}
inline const char* current_build_mode() noexcept {
#if defined(KEISAN_NO_CHECKS) && defined(KEISAN_NO_EXCEPTIONS)
    return "no_checks+no_exceptions";
#elif defined(KEISAN_NO_CHECKS)
    return "no_checks";
#elif defined(KEISAN_NO_EXCEPTIONS)
    return "no_exceptions";
#else
    return "default";
#endif
}
} // namespace keisan_test_detail

// Multiple IDs may be passed in one call because GoogleTest replaces repeated
// properties with the same key; the linkage validator splits on commas.
#define KEISAN_CONTRACT(...)                                                                \
    do {                                                                                    \
        ::testing::Test::RecordProperty(                                                    \
            "contract_ids",                                                                 \
            keisan_test_detail::join_contract_ids({__VA_ARGS__})                           \
        );                                                                                  \
        ::testing::Test::RecordProperty(                                                    \
            "build_mode",                                                                   \
            keisan_test_detail::current_build_mode()                                        \
        );                                                                                  \
    } while (false)
