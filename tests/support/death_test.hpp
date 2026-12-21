#pragma once

#include <gtest/gtest.h>

#include <csignal>

#define KEISAN_EXPECT_ABORT(statement)                                                      \
    EXPECT_EXIT(statement, ::testing::KilledBySignal(SIGABRT), "")

#define KEISAN_ASSERT_ABORT(statement)                                                      \
    ASSERT_EXIT(statement, ::testing::KilledBySignal(SIGABRT), "")
