/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>

#include <rapidsmpf/pausable_thread_loop.hpp>

namespace rapidsmpf {

/**
 * @brief A single thread that runs blocking jobs, such as copying a buffer between
 * memory types, off the calling thread.
 *
 * Jobs run one at a time, in submission order. A job may block, for example on disk
 * I/O or a stream synchronization. The thread is paused while there are no jobs.
 *
 * Each job runs with the CUDA device that was current when the worker was created.
 *
 * Owned by `BufferResource`, see `BufferResource::copy_worker()`.
 */
class CopyWorker {
  public:
    /**
     * @brief Create a paused worker that uses the current CUDA device.
     *
     * @throws rapidsmpf::cuda_error If the current CUDA device can't be queried.
     */
    CopyWorker();

    /**
     * @brief Stop and join the thread.
     *
     * Jobs that have not started are discarded, and their futures throw
     * `std::future_error` with `std::future_errc::broken_promise`.
     */
    ~CopyWorker() noexcept;

    CopyWorker(CopyWorker const&) = delete;
    CopyWorker& operator=(CopyWorker const&) = delete;
    CopyWorker(CopyWorker&&) = delete;
    CopyWorker& operator=(CopyWorker&&) = delete;

    /**
     * @brief Submit a job.
     *
     * May be called from any thread.
     *
     * @param job The job to run.
     * @return A future that becomes ready when the job has run. If the job throws, the
     * future holds the exception, and later jobs are not affected.
     */
    [[nodiscard]] std::future<void> submit(std::function<void()> job);

  private:
    /// @brief The loop function: run the next job, or pause if there is none.
    void run_next();

    int device_{0};
    std::mutex mutex_;
    std::deque<std::packaged_task<void()>> jobs_;
    std::unique_ptr<detail::PausableThreadLoop> loop_;
};

}  // namespace rapidsmpf
