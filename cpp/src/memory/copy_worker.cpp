/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <utility>

#include <cuda_runtime_api.h>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/copy_worker.hpp>

namespace rapidsmpf {

namespace {
int current_device() {
    int device{0};
    RAPIDSMPF_CUDA_TRY(cudaGetDevice(&device));
    return device;
}
}  // namespace

CopyWorker::CopyWorker() : device_{current_device()} {}

CopyWorker::~CopyWorker() noexcept = default;

std::future<void> CopyWorker::submit(std::function<void()> job) {
    std::packaged_task<void()> task{std::move(job)};
    auto ret = task.get_future();
    std::lock_guard lock(mutex_);
    jobs_.push_back(std::move(task));
    // Under the lock, so it cannot be undone by `run_next()` pausing on an empty queue.
    loop_.resume();
    return ret;
}

void CopyWorker::run_next() {
    if (!device_is_set_) {
        RAPIDSMPF_CUDA_TRY(cudaSetDevice(device_));
        device_is_set_ = true;
    }
    std::packaged_task<void()> task;
    {
        std::lock_guard lock(mutex_);
        if (jobs_.empty()) {
            // Under the lock, so a concurrent `submit()` resumes the loop afterwards.
            loop_.pause_nb();
            return;
        }
        task = std::move(jobs_.front());
        jobs_.pop_front();
    }
    // A packaged task stores an exception thrown by the job in its future.
    task();
}

}  // namespace rapidsmpf
