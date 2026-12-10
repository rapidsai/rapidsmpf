/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <string_view>
#include <utility>

#include <rapidsmpf/communicator/logger.hpp>
#include <rapidsmpf/error.hpp>

namespace rapidsmpf::detail {

/**
 * @brief The error of an operation driven by a `ProgressThread` (shuffler, collectives).
 *
 * Holds the error that made the progress function of the operation fail, and a flag
 * that the operation can check without taking its mutex. They are read in two ways:
 *  - `has_error()` and `rethrow_if_error()`, with the operation's mutex held, see the
 *    error as soon as it was recorded. `wait()` and status queries, such as
 *    `finished()`, which must fail as soon as `wait()` does, use them.
 *  - `rethrow_if_failed()` doesn't take the mutex unless the operation failed, so it is
 *    cheap enough for hot paths, such as inserting data. It lags behind: it only sees
 *    the error once the finished callback returned, see `report()`.
 *
 * The error is guarded by the operation's mutex, which this class does not own, since
 * it also guards the rest of the operation's state.
 */
class ProgressError {
  public:
    /**
     * @brief Report the error that made the progress function of the operation fail.
     *
     * The `ProgressThread::ErrorCallback` of the operation. Records the first error,
     * wakes up the threads waiting on `cv`, which then rethrow it, and invokes the
     * finished callback so that asynchronous waiters wake up too.
     *
     * The error is recorded, and the waiters woken up, before the finished callback is
     * invoked. The documentation of the operations relies on this ordering: a caller
     * driven by the finished callback calls `wait()`, which then returns immediately and
     * rethrows the error. `rethrow_if_failed()` only sees the error after the finished
     * callback returned: an insertion that throws may destroy the operation, e.g., a
     * streaming actor unwinding, and the streaming wrappers require the callback to have
     * run by then. Keep this ordering when changing this function.
     *
     * An error raised after the operation completed, e.g., by a throwing finished
     * callback, is only logged: the result is complete, so it is not failed.
     *
     * @param error The exception that made the progress function fail.
     * @param mutex The mutex of the operation, which guards `completed` and the error.
     * @param cv The condition variable the threads waiting on the operation wait on.
     * @param completed Returns whether the operation completed, called with `mutex` held.
     * @param finished_callback The finished callback of the operation, consumed.
     * @param logger The logger of the operation.
     * @param operation The name of the operation, for the log.
     */
    template <typename Completed>
    void report(
        std::exception_ptr error,
        std::mutex& mutex,
        std::condition_variable& cv,
        Completed const& completed,
        std::function<void()>& finished_callback,
        Logger& logger,
        std::string_view operation
    ) noexcept {
        // Never let a failure to log escape, which would terminate the process.
        auto const warn = [&](std::string_view what,
                              std::exception_ptr const& e) noexcept {
            try {
                logger.warn(what, " the ", operation, ": ", exception_message(e));
            } catch (...) {
            }
        };
        {
            std::lock_guard lock(mutex);
            if (completed()) {
                warn("ignoring error raised after completing", error);
                return;
            }
            if (error_ == nullptr) {
                error_ = std::move(error);
            }
        }
        cv.notify_all();
        // Also notify the asynchronous waiters, who rethrow when extracting.
        if (auto callback = std::move(finished_callback)) {
            try {
                callback();
            } catch (...) {
                warn("finished callback threw after failing", std::current_exception());
            }
        }
        failed_.store(true, std::memory_order_release);
    }

    /**
     * @brief Rethrow the error if the operation failed, for hot paths.
     *
     * Only takes `mutex` if the operation failed. Lags behind `has_error()`: right after
     * `wait()` threw, it may not throw yet, see `report()`.
     *
     * @param mutex The mutex of the operation, which guards the error.
     *
     * @throws Rethrows the error if the operation failed.
     */
    void rethrow_if_failed(std::mutex& mutex) const {
        if (failed_.load(std::memory_order_acquire)) {
            std::lock_guard lock(mutex);
            std::rethrow_exception(error_);
        }
    }

    /**
     * @brief Whether an error was recorded.
     *
     * @param lock A lock holding the operation's mutex, which guards the error.
     *
     * @return True if the progress function of the operation failed.
     */
    template <typename Lock>
    [[nodiscard]] bool has_error([[maybe_unused]] Lock const& lock) const noexcept {
        return error_ != nullptr;
    }

    /**
     * @brief Rethrow the error, if one was recorded.
     *
     * @param lock A lock holding the operation's mutex, which guards the error.
     *
     * @throws Rethrows the error if the progress function of the operation failed.
     */
    template <typename Lock>
    void rethrow_if_error([[maybe_unused]] Lock const& lock) const {
        if (error_ != nullptr) {
            std::rethrow_exception(error_);
        }
    }

  private:
    std::exception_ptr error_{};  ///< The first error, guarded by the operation's mutex.
    /// @brief Set once the error was reported and the finished callback returned.
    std::atomic<bool> failed_{false};
};

}  // namespace rapidsmpf::detail
