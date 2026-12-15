/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <utility>

#include <cuda_runtime_api.h>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/copy_worker.hpp>

namespace rapidsmpf {

CopyWorker::CopyWorker() {
    RAPIDSMPF_CUDA_TRY(cudaGetDevice(&device_));
    loop_ = std::make_unique<detail::PausableThreadLoop>([this] { run_next(); });
}

CopyWorker::~CopyWorker() noexcept {
    // Stop the thread before the job queue is destroyed.
    loop_->stop();
}

std::future<void> CopyWorker::submit(std::function<void()> job) {
    std::packaged_task<void()> task{[device = device_, job = std::move(job)] {
        RAPIDSMPF_CUDA_TRY(cudaSetDevice(device));
        job();
    }};
    auto ret = task.get_future();
    std::lock_guard lock(mutex_);
    jobs_.push_back(std::move(task));
    // Under the lock, so it cannot be undone by `run_next()` pausing on an empty queue.
    loop_->resume();
    return ret;
}

void CopyWorker::run_next() {
    std::packaged_task<void()> task;
    {
        std::lock_guard lock(mutex_);
        if (jobs_.empty()) {
            // Under the lock, so a concurrent `submit()` resumes the loop afterwards.
            loop_->pause_nb();
            return;
        }
        task = std::move(jobs_.front());
        jobs_.pop_front();
    }
    // A packaged task stores an exception thrown by the job in its future.
    task();
}

}  // namespace rapidsmpf
