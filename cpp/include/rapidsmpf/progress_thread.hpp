/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <unordered_map>

#include <rapidsmpf/pausable_thread_loop.hpp>
#include <rapidsmpf/statistics.hpp>

namespace rapidsmpf {

/**
 * @brief A progress thread that can execute arbitrary functions.
 *
 * Execute each of the registered arbitrary functions in a separate thread. The
 * functions are executed in the order they were registered, and a newly registered
 * function will only execute for the first time in the next iteration of the
 * progress thread.
 *
 * Exceptions never escape the progress thread. If a function throws, it is marked as
 * done, it is never called again, and the exception is passed to the function's error
 * callback (see `add_function()`). The other functions are not affected. If the
 * progress thread itself fails, outside of any function (e.g., if it cannot initialize
 * its CUDA context), every registered function fails with that exception and no new
 * function can be added.
 *
 * The functions and their error callbacks are called, and destroyed, while the progress
 * thread holds its internal lock. So they must neither call into the `ProgressThread`,
 * nor acquire a lock that any thread may hold while calling into the `ProgressThread`,
 * e.g., `add_function()` or `remove_function()`. Otherwise they may deadlock.
 */
class ProgressThread {
  public:
    /**
     * @brief The progress state of a function, can be either `InProgress` or `Done`.
     */
    enum ProgressState : bool {
        InProgress,
        Done,
    };

    /**
     * @typedef FunctionIndex
     * @brief The sequential index of a function within a ProgressThread.
     */
    using FunctionIndex = std::uint64_t;

    /**
     * @typedef ProgressThreadAddress
     * @brief The address of a ProgressThread instance.
     */
    using ProgressThreadAddress = std::uintptr_t;

    /**
     * @brief The unique ID of a function registered with `ProgressThread`.
     * Composed of the ProgressThread address and a sequential function index.
     */
    struct FunctionID {
        ProgressThreadAddress thread_address{
            ProgressThreadAddress(0)
        };  ///< The address of the ProgressThread instance
        FunctionIndex function_index{0};  ///< The sequential index of the function

        /**
         * @brief Construct a FunctionID with an invalid address.
         *
         * For a valid object the constructor that takes `thread_addr` and `index`
         * must be used.
         *
         * @note This is the default constructor.
         */
        FunctionID() = default;

        /**
         * @brief Construct a new FunctionID
         *
         * @param thread_addr The address of the ProgressThread instance
         * @param index The sequential index of the function
         */
        constexpr FunctionID(ProgressThreadAddress thread_addr, FunctionIndex index)
            : thread_address(thread_addr), function_index(index) {}

        /**
         * @brief Check if the FunctionID is valid.
         *
         * @return True if the FunctionID is valid, false otherwise.
         */
        [[nodiscard]] constexpr bool is_valid() const {
            return thread_address != ProgressThreadAddress(0);
        }
    };

    /**
     * @typedef Function
     * @brief The function type supported by `ProgressThread`, returning the progress
     * state of the function.
     */
    using Function = std::function<ProgressState()>;

    /**
     * @typedef ErrorCallback
     * @brief Callback invoked on the progress thread with the exception that made a
     * function fail.
     *
     * The callback is typically used to store the exception and wake up the threads
     * waiting on the function, so that they can rethrow it. It is subject to the same
     * locking constraints as the functions, see `ProgressThread`. It must not throw; if
     * it does, the process is terminated.
     */
    using ErrorCallback = std::function<void(std::exception_ptr)>;

    /**
     * @brief Store state of a function.
     */
    class FunctionState {
      public:
        /**
         * @brief Construct state of a function.
         *
         * @param function The function to execute.
         * @param on_error The callback to invoke if the function fails.
         */
        FunctionState(Function&& function, ErrorCallback&& on_error);

        /**
         * @brief Execute the function.
         *
         * @note Calling this from multiple threads is not allowed.
         */
        void operator()();

        /**
         * @brief Mark the function as failed and report `error` to `on_error`.
         *
         * If `on_error` is empty, the failure is fatal.
         *
         * @param error The exception that made the function fail.
         */
        void fail(std::exception_ptr error) noexcept;

        Function function;  ///< The function to execute.
        ErrorCallback on_error;  ///< The callback to invoke if the function fails.
        bool is_done{false};  ///< Whether the function has completed (or failed)
    };

    /**
     * @brief Construct a new progress thread that can handle multiple functions.
     *
     * @param statistics The statistics instance to use (disabled by default).
     * @param sleep The duration to sleep between each progress loop iteration.
     * If 0, the thread yields execution instead of sleeping. Anecdotally, a 1 us
     * sleep time (the default) is sufficient to avoid starvation and get smooth
     * progress.
     */
    ProgressThread(
        std::shared_ptr<Statistics> statistics = Statistics::disabled(),
        Duration sleep = std::chrono::microseconds{1}
    );

    ~ProgressThread();

    /**
     * @brief Stop the thread.
     *
     * Blocks until the current iteration of the event loop is done and the thread has
     * exited, also when called concurrently or repeatedly. Afterwards, `remove_function`
     * returns without waiting, `add_function` throws, and functions that are not done are
     * never called again. These functions are not failed, so their error callbacks are
     * not called.
     */
    void stop();

    /**
     * @brief Insert a function to process as part of the event loop.
     *
     * @note This function does not need to be thread-safe if not used in
     * multiple progress threads.
     *
     * @param function The function to register.
     * @param on_error The callback invoked on the progress thread if `function` throws,
     * or if the progress thread itself fails while `function` is registered, after which
     * `function` is considered done and is never called again. See `ErrorCallback`. If
     * empty, an exception thrown by `function` is fatal and terminates the process.
     *
     * @return The unique ID of the function that was registered.
     *
     * @throws Rethrows the exception that made the progress thread fail, if any.
     * @throws std::logic_error if the progress thread is stopped.
     */
    FunctionID add_function(Function&& function, ErrorCallback&& on_error = nullptr);

    /**
     * @brief Remove a function and stop processing it as part of the event loop.
     *
     * This function blocks until the function is done (returning `ProgressState::Done`)
     * or has failed, or until the progress thread is paused, stopped or failed. The
     * exception of a failed function is not rethrown, it is reported to the function's
     * error callback instead.
     *
     * @param function_id The unique function ID returned by `add_function`.
     *
     * @throws std::logic_error if the function was not registered with this
     * `ProgressThread` or was already removed.
     */
    void remove_function(FunctionID function_id);

    /**
     * @brief Pause the progress thread.
     *
     * @note This blocks until the thread is actually paused.
     */
    void pause();

    /**
     * @brief Resume the progress thread.
     */
    void resume();

    /**
     * @brief Check if the progress thread is currently running.
     *
     * @return true if the thread is running, false otherwise.
     */
    bool is_running() const;

    /**
     * @brief @return The statistics instance on this progress thread.
     */
    std::shared_ptr<Statistics> statistics() const noexcept;

  private:
    /**
     * @brief The event loop progressing each of the functions.
     *
     * The event loop continuously progresses registered functions in no
     * specific order.
     */
    void event_loop();

    /**
     * @brief Fail all registered functions after the progress thread itself failed.
     *
     * Called on the progress thread by the underlying thread loop.
     *
     * @param error The exception that made the progress thread fail.
     */
    void handle_thread_error(std::exception_ptr error) noexcept;

    std::shared_ptr<Statistics> statistics_;
    std::exception_ptr thread_error_{};  ///< Set if the progress thread itself failed.
    bool active_{false};
    bool stopped_{false};  ///< Set by `stop()`, the thread never runs again.

    // We use two mutexes:
    //  - `control_mutex_` guards the transitions between running, paused and stopped,
    //    which change both the event loop and the status of the progress thread. It is
    //    always taken before `mutex_`.
    //  - `mutex_` guards the registered functions and the status of the progress
    //    thread (running, stopped, failed), which the event loop shares. The event loop
    //    holds it while it runs the functions.
    // One mutex is not enough because `pause` and `stop` wait for the event loop, so
    // they must change `thread_` without holding `mutex_` and then update `active_`
    // under it. Without `control_mutex_`, other calls could interleave between the two
    // steps and, e.g., leave `active_` true while `thread_` is paused.
    std::mutex control_mutex_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    FunctionIndex next_function_id_{0};
    std::unordered_map<FunctionIndex, FunctionState> functions_;

    // Keep `thread_` as the last member so the progress thread cannot run
    // before all other members have been fully initialized.
    detail::PausableThreadLoop thread_;
};

static_assert(StatisticsProvider<ProgressThread>);

}  // namespace rapidsmpf
