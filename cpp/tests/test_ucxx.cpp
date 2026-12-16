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
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <ucp/api/ucp.h>
#include <ucxx/context.h>
#include <ucxx/exception.h>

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

/// @brief Exits the process if not destroyed within `timeout`, instead of hanging.
class Watchdog {
  public:
    explicit Watchdog(std::chrono::seconds timeout)
        : thread_{[this, timeout] {
              std::unique_lock lock(mutex_);
              if (!cv_.wait_for(lock, timeout, [this] { return done_; })) {
                  std::fprintf(stderr, "watchdog: the test did not finish in time\n");
                  std::fflush(nullptr);
                  std::_Exit(EXIT_FAILURE);
              }
          }} {}

    Watchdog(Watchdog const&) = delete;
    Watchdog& operator=(Watchdog const&) = delete;

    ~Watchdog() {
        {
            std::lock_guard lock(mutex_);
            done_ = true;
        }
        cv_.notify_one();
        thread_.join();
    }

  private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool done_{false};
    std::thread thread_;
};

/// @brief Sets an environment variable, restoring its previous value when destroyed.
class ScopedEnv {
  public:
    ScopedEnv(char const* name, char const* value) : name_{name} {
        if (char const* old = std::getenv(name)) {
            old_ = old;
        }
        ::setenv(name, value, 1);
    }

    ScopedEnv(ScopedEnv const&) = delete;
    ScopedEnv& operator=(ScopedEnv const&) = delete;

    ~ScopedEnv() {
        if (old_.has_value()) {
            ::setenv(name_.c_str(), old_->c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }

  private:
    std::string name_;
    std::optional<std::string> old_;
};

/// @brief Expects `fn` to return in less than `bound`.
template <typename F>
void expect_bounded(F&& fn, std::chrono::seconds bound, char const* what) {
    auto const t0 = std::chrono::steady_clock::now();
    std::forward<F>(fn)();
    EXPECT_LT(std::chrono::steady_clock::now() - t0, bound) << what << " took too long";
}

/// @brief Destroys `comm` and expects it to take less than `bound`.
void expect_bounded_teardown(
    std::shared_ptr<rapidsmpf::Communicator>& comm, std::chrono::seconds bound
) {
    auto const what =
        "destroying the communicator on rank " + std::to_string(comm->rank());
    expect_bounded([&] { comm.reset(); }, bound, what.c_str());
}

/**
 * @brief Create a dedicated communicator that communicates over TCP.
 *
 * Over TCP, closing an endpoint needs the peer to progress its worker, unlike over
 * shared memory or CUDA IPC.
 */
std::shared_ptr<rapidsmpf::Communicator> new_tcp_comm() {
    // UCX reads these only when the communicator's context is created, on this thread.
    // No other thread, including those of the new communicator, reads the environment,
    // so setting and restoring it here doesn't race in practice.
    ScopedEnv tls{"UCX_TLS", "tcp,self"};
    ScopedEnv devices{"UCX_NET_DEVICES", "lo"};
    return GlobalEnvironment->new_comm();
}

/**
 * @brief Make rank 1 a peer that is alive but no longer progresses `comm`'s worker.
 *
 * Rank 1 sends a message to rank 0 that rank 0 never receives, drops the future in
 * flight, and destroys its communicator. The leaked send keeps rank 1's worker alive
 * without anything progressing it.
 */
void stop_progressing_rank_1(
    std::shared_ptr<rapidsmpf::Communicator>& comm, std::chrono::seconds bound
) {
    if (comm->rank() != 1) {
        return;
    }
    // Too large to be sent eagerly, so the send cannot complete before rank 0 receives
    // it, which it never does.
    auto future = comm->send(
        std::make_unique<std::vector<std::uint8_t>>(64 << 20), 0, rapidsmpf::Tag{0, 0}
    );
    // Give the send time to reach rank 0.
    std::this_thread::sleep_for(std::chrono::milliseconds{200});
    future.reset();
    expect_bounded_teardown(comm, bound);
}

constexpr auto teardown_bound = std::chrono::seconds{3};

TEST(UCXXTeardownTest, DoesNotWaitForPeerThatStoppedProgressing) {
    // Declared first, so that it also covers destroying the communicator.
    Watchdog watchdog{std::chrono::seconds{60}};
    auto comm = new_tcp_comm();
    if (comm == nullptr || comm->nranks() < 2) {
        GTEST_SKIP() << "Requires a dedicated communicator with at least 2 ranks";
    }
    auto const rank = comm->rank();
    stop_progressing_rank_1(comm, teardown_bound);
    GlobalEnvironment->barrier();
    // Rank 0 closes its endpoint to rank 1, which no longer progresses.
    if (rank == 0) {
        expect_bounded_teardown(comm, teardown_bound);
    }
    GlobalEnvironment->barrier();
    // The other ranks close their endpoint to rank 0, which must not have become a
    // peer that no longer progresses either.
    if (rank > 1) {
        expect_bounded_teardown(comm, teardown_bound);
    }
    GlobalEnvironment->barrier();
}

TEST(UCXXTeardownTest, CompletedFutureOutlivesCommunicator) {
    // Declared first, so that it also covers destroying the communicator.
    Watchdog watchdog{std::chrono::seconds{60}};
    auto comm = new_tcp_comm();
    if (comm == nullptr || comm->nranks() < 2) {
        GTEST_SKIP() << "Requires a dedicated communicator with at least 2 ranks";
    }
    auto const rank = comm->rank();
    // Rank 0 completes a send to rank 1 and a receive from rank 1 that fails, because
    // the message doesn't fit, and keeps both futures.
    std::unique_ptr<rapidsmpf::Communicator::Future> sent;
    std::unique_ptr<rapidsmpf::Communicator::Future> failed;
    if (rank == 0) {
        sent = comm->send(
            std::make_unique<std::vector<std::uint8_t>>(64), 1, rapidsmpf::Tag{1, 0}
        );
        while (!comm->test(sent)) {
        }
        failed = comm->recv_sync_host_data(
            1, rapidsmpf::Tag{2, 0}, std::make_unique<std::vector<std::uint8_t>>(64)
        );
        bool threw = false;
        while (!threw) {
            try {
                ASSERT_FALSE(comm->test(failed)) << "the truncated receive succeeded";
            } catch (::ucxx::Error const&) {
                threw = true;
            }
        }
        // Throws again, also after the request was released.
        EXPECT_THROW(std::ignore = comm->test(failed), ::ucxx::Error);
    } else if (rank == 1) {
        auto received = comm->recv_sync_host_data(
            0, rapidsmpf::Tag{1, 0}, std::make_unique<std::vector<std::uint8_t>>(64)
        );
        while (!comm->test(received)) {
        }
        auto truncated = comm->send(
            std::make_unique<std::vector<std::uint8_t>>(128), 0, rapidsmpf::Tag{2, 0}
        );
        while (!comm->test(truncated)) {
        }
    }
    GlobalEnvironment->barrier();
    stop_progressing_rank_1(comm, teardown_bound);
    GlobalEnvironment->barrier();
    if (rank == 0) {
        expect_bounded_teardown(comm, teardown_bound);
        // The futures must not hold the endpoint to rank 1, whose close would then
        // wait without the communicator's progress thread.
        expect_bounded(
            [&] { sent.reset(); }, teardown_bound, "destroying the completed future"
        );
        expect_bounded(
            [&] { failed.reset(); }, teardown_bound, "destroying the failed future"
        );
    }
    GlobalEnvironment->barrier();
    if (rank > 1) {
        expect_bounded_teardown(comm, teardown_bound);
    }
    GlobalEnvironment->barrier();
}

}  // namespace
