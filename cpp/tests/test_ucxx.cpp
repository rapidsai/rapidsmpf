/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <ucp/api/ucp.h>
#include <ucxx/context.h>

#include <rapidsmpf/communicator/ucxx.hpp>

#include "communicator/ucxx_internal.hpp"
#include "environment.hpp"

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

TEST(UCXXTeardownTest, DoesNotWaitForPeerWithIncompleteSend) {
    auto comm = GlobalEnvironment->new_comm();
    if (comm == nullptr || comm->nranks() < 2) {
        GTEST_SKIP() << "Requires a dedicated communicator with at least 2 ranks";
    }
    auto const rank = comm->rank();
    if (rank != 0) {
        // Too large to be sent eagerly, so the send cannot complete before rank 0
        // receives it, which it never does.
        auto future = comm->send(
            std::make_unique<std::vector<std::uint8_t>>(64 << 20), 0, rapidsmpf::Tag{0, 0}
        );
        // Give the send time to reach rank 0.
        std::this_thread::sleep_for(std::chrono::milliseconds{200});
        // Dropping the future in flight aborts the communicator locally.
        future.reset();
        comm.reset();
    }
    GlobalEnvironment->barrier();
    if (rank == 0) {
        // Destroying the communicator closes the endpoint to a peer that is gone, which
        // must not wait for it. Abort instead of hanging if it does.
        std::mutex mutex;
        std::condition_variable cv;
        bool destroyed = false;
        std::thread watchdog([&] {
            std::unique_lock lock(mutex);
            if (!cv.wait_for(lock, std::chrono::seconds{60}, [&] { return destroyed; })) {
                std::fprintf(
                    stderr, "destroying the communicator did not return within 60 s\n"
                );
                std::fflush(nullptr);
                std::_Exit(EXIT_FAILURE);
            }
        });
        comm.reset();
        {
            std::lock_guard lock(mutex);
            destroyed = true;
        }
        cv.notify_one();
        watchdog.join();
    }
    GlobalEnvironment->barrier();
}

}  // namespace
