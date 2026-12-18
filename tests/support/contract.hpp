#pragma once

#include <gtest/gtest.h>

#include <string>

#define KEISAN_CONTRACT(contract_id)                                                        \
    do {                                                                                    \
        ::testing::Test::RecordProperty("contract_ids", std::string(contract_id));          \
    } while (false)
