/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

#include <gtest/gtest.h>
#include <mpi.h>
#include <ucp/api/ucp.h>
#include <ucxx/context.h>

#include <rapidsmpf/communicator/logger.hpp>
#include <rapidsmpf/communicator/ucxx.hpp>
#include <rapidsmpf/communicator/ucxx_utils.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/progress_thread.hpp>

#include "communicator/ucxx_internal.hpp"

namespace {

struct ProgressModeFeatureFlagsParam {
    rapidsmpf::ucxx::ProgressMode progress_mode;
    bool wakeup_enabled;
};

class ProgressModeFeatureFlagsTest
    : public ::testing::TestWithParam<ProgressModeFeatureFlagsParam> {};

TEST_P(ProgressModeFeatureFlagsTest, CreatesContextWithExpectedFeatureFlags) {
    auto const context =
        rapidsmpf::ucxx::detail::create_context(GetParam().progress_mode);
    auto const default_flags = ::ucxx::Context::defaultFeatureFlags;
    auto const expected_flags =
        GetParam().wakeup_enabled ? default_flags : default_flags & ~UCP_FEATURE_WAKEUP;

    EXPECT_EQ(context->getFeatureFlags(), expected_flags);
}

INSTANTIATE_TEST_SUITE_P(
    ProgressModes,
    ProgressModeFeatureFlagsTest,
    ::testing::Values(
        ProgressModeFeatureFlagsParam{rapidsmpf::ucxx::ProgressMode::Blocking, true},
        ProgressModeFeatureFlagsParam{rapidsmpf::ucxx::ProgressMode::Polling, false},
        ProgressModeFeatureFlagsParam{
            rapidsmpf::ucxx::ProgressMode::ThreadBlocking, true
        },
        ProgressModeFeatureFlagsParam{rapidsmpf::ucxx::ProgressMode::ThreadPolling, false}
    )
);

TEST(UCXXLifetimeTest, ReleasesWorkerAndContextWhenCommunicatorIsDestroyed) {
    auto options =
        rapidsmpf::config::Options(rapidsmpf::config::get_environment_variables());
    auto context =
        rapidsmpf::ucxx::detail::create_context(rapidsmpf::ucxx::ProgressMode::Polling);
    auto worker = context->workerBuilder().build();
    std::weak_ptr<::ucxx::Context> weak_context = context;
    std::weak_ptr<::ucxx::Worker> weak_worker = worker;
    context.reset();

    auto initialized_rank =
        rapidsmpf::ucxx::init(std::move(worker), 1, std::nullopt, options);
    std::weak_ptr<rapidsmpf::ucxx::SharedResources> weak_resources =
        initialized_rank->shared_resources_;
    auto communicator = std::make_shared<rapidsmpf::ucxx::UCXX>(
        std::move(initialized_rank),
        std::make_shared<rapidsmpf::ProgressThread>(),
        rapidsmpf::Logger::from_options(options)
    );

    communicator.reset();

    EXPECT_TRUE(weak_resources.expired());
    EXPECT_TRUE(weak_worker.expired());
    EXPECT_TRUE(weak_context.expired());
}

// The communicator returns the options it was created with, as a shared handle: a value
// inserted through it is visible in the creation options. Uses its own communicator and
// options, so that the environment's shared options are not modified.
TEST(UCXXOptions, ReturnsCreationOptions) {
    rapidsmpf::config::Options options{
        std::unordered_map<std::string, std::string>{{"test_ucxx_options_probe", "1"}}
    };
    auto comm = rapidsmpf::ucxx::init_using_mpi(
        MPI_COMM_WORLD,
        options,
        std::make_shared<rapidsmpf::ProgressThread>(),
        rapidsmpf::Logger::from_options(options)
    );
    EXPECT_EQ(comm->options().get_strings().at("test_ucxx_options_probe"), "1");
    auto handle = comm->options();
    ASSERT_TRUE(handle.insert_if_absent("test_ucxx_options_inserted", "2"));
    EXPECT_EQ(options.get_strings().at("test_ucxx_options_inserted"), "2");
}

}  // namespace
