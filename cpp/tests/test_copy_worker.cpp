/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/copy_worker.hpp>

using namespace rapidsmpf;

TEST(CopyWorker, RunsJobsInSubmissionOrder) {
    CopyWorker worker;
    std::vector<int> order;
    std::vector<std::future<void>> futures;
    for (int i = 0; i < 100; ++i) {
        futures.push_back(worker.submit([&order, i] { order.push_back(i); }));
    }
    for (auto& f : futures) {
        f.get();
    }
    ASSERT_EQ(order.size(), 100);
    for (int i = 0; i < 100; ++i) {
        EXPECT_EQ(order[static_cast<std::size_t>(i)], i);
    }
}

TEST(CopyWorker, RunsJobsOffTheSubmittingThread) {
    CopyWorker worker;
    std::thread::id job_thread;
    worker.submit([&] { job_thread = std::this_thread::get_id(); }).get();
    EXPECT_NE(job_thread, std::this_thread::get_id());
}

TEST(CopyWorker, ThrowingJobOnlyFailsItsOwnFuture) {
    CopyWorker worker;
    auto failing = worker.submit([] { throw std::runtime_error("job failed"); });
    bool ran = false;
    auto next = worker.submit([&] { ran = true; });
    EXPECT_THROW(failing.get(), std::runtime_error);
    next.get();
    EXPECT_TRUE(ran);
}

TEST(CopyWorker, ResumesAfterIdle) {
    CopyWorker worker;
    for (int i = 0; i < 20; ++i) {
        worker.submit([] {}).get();
        // Let the worker run out of jobs and pause before the next submit.
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
}

// The destructor waits for the running job. A job that has not started either runs or is
// discarded, depending on whether the worker reached it first, and a discarded job's
// future throws `broken_promise`. Either way, no future is left hanging.
TEST(CopyWorker, DestructorFinishesTheRunningJob) {
    std::promise<void> release;
    std::future<void> blocked;
    std::future<void> pending;
    {
        CopyWorker worker;
        auto started = std::make_shared<std::promise<void>>();
        auto started_future = started->get_future();
        blocked = worker.submit([&, started] {
            started->set_value();
            release.get_future().wait();
        });
        pending = worker.submit([] {});
        started_future.wait();
        release.set_value();
    }
    blocked.get();
    try {
        pending.get();
    } catch (std::future_error const& e) {
        EXPECT_EQ(e.code(), std::future_errc::broken_promise);
    }
}

TEST(CopyWorker, IsSharedByTheBufferResource) {
    rmm::mr::cuda_memory_resource mr;
    auto br = BufferResource::create(mr);
    auto& worker = br->copy_worker();
    EXPECT_EQ(&worker, &br->copy_worker());
    worker.submit([] {}).get();
}
