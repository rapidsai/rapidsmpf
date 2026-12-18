/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <concepts>
#include <coroutine>
#include <cstdint>
#include <mutex>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

#include <coro/coro.hpp>

namespace rapidsmpf::streaming {

/**
 * @brief Collect the results of multiple finished coroutines.
 *
 * This helper consumes a range of coroutine result objects (e.g., from
 * `coro::when_all` or `coro::when_any`) and extracts their return values by
 * invoking `.return_value()` on each element.
 *
 * - If the tasks produce a non-void type `T`, all values are collected into a
 *   `std::vector<T>` and returned.
 * - If the tasks return `void`, the function simply invokes `.return_value()`
 *   on each element to surface any unhandled exceptions and then returns `void`.
 *
 * @tparam Range A range type whose elements support a `.return_value()` member
 * function. Typically the result of functions and coroutines like `coro::when_all`
 * and `coro::wait_all`
 *
 * @param task_results A range of completed coroutine results.
 * @return `std::vector<T>` if the underlying tasks return a value of type `T` or
 * `void` if the underlying tasks return `void`.
 *
 * @note All result types must be the same. If your coroutines produce heterogeneous
 * result types, this helper cannot be used; you must instead extract each result
 * manually by calling `.return_value()` on each element, or use the `tuple` form of
 * `coro_results`.
 *
 * @note The return values of libcoro's gather functions such as `coro::when_all`
 * and `coro::wait_all` must always be retrieved by calling `.return_value()` (either
 * directly or via this helper). Failing to do so leaves exceptions unobserved, which
 * can cause the streaming pipeline to deadlock or hang indefinitely while waiting for
 * error propagation.
 */
template <std::ranges::range Range>
auto coro_results(Range&& task_results) {
    using first_ref_t = std::ranges::range_value_t<Range>;
    using raw_ret_t = decltype(std::declval<first_ref_t>().return_value());
    using val_t = std::remove_cvref_t<raw_ret_t>;

    if constexpr (std::is_void_v<val_t>) {
        // Just surface exceptions; return void.
        for (auto&& r : task_results) {
            r.return_value();
        }
    } else {
        std::vector<val_t> ret;
        if constexpr (std::ranges::sized_range<Range>) {
            ret.reserve(task_results.size());
        }
        for (auto&& r : task_results) {
            ret.emplace_back(r.return_value());
        }
        return ret;
    }
}

/**
 * @brief Collect the results of multiple finished coroutines from a tuple.
 *
 * This overload works with a tuple of coroutine result objects, typically from
 * `co_await coro::when_all(...)`.
 *
 * - If the tasks produce non-void types, all values are collected into a
 *   `std::tuple<T1, T2, ...>` and returned.
 * - If the tasks return `void`, the function simply invokes `.return_value()`
 *   on each element to surface any unhandled exceptions and then returns `void`.
 *
 * @tparam Args Types of coroutine result objects in the tuple
 * @param results Tuple of coroutine result objects to extract values from
 * @return `std::tuple<T1, T2, ...>` if the underlying tasks return values, or
 * `void` if all underlying tasks return `void`.
 */
template <typename... Args>
auto coro_results(std::tuple<Args...>&& results) {
    return std::apply(
        [](auto&&... result) {
            if constexpr ((std::is_void_v<std::remove_cvref_t<
                               decltype(std::declval<
                                            std::remove_reference_t<decltype(result)>>()
                                            .return_value())>>
                           && ...))
            {
                (result.return_value(), ...);
            } else {
                return std::make_tuple(
                    std::forward<decltype(result)>(result).return_value()...
                );
            }
        },
        std::move(results)
    );
}

/**
 * @brief A condition variable for coroutines.
 *
 * Use this instead of `coro::condition_variable`, which loses waiters or notifications
 * when several tasks notify concurrently, and whose notifier acquires the waiters' mutex
 * before resuming a waiter, so that a task cannot notify while holding it.
 *
 * Waiters are resumed inline by the notifying task, without any lock held, and then
 * re-acquire the mutex themselves. Notifying is allowed with or without holding the
 * mutex.
 */
class CoroConditionVariable {
  public:
    /**
     * @brief Construct a condition variable for waiters that lock @p mutex.
     *
     * @param mutex The mutex that protects the state the waiters wait on. Must outlive
     * this object.
     */
    explicit CoroConditionVariable(coro::mutex& mutex) noexcept : mutex_{mutex} {}

    CoroConditionVariable(CoroConditionVariable const&) = delete;
    CoroConditionVariable& operator=(CoroConditionVariable const&) = delete;
    CoroConditionVariable(CoroConditionVariable&&) = delete;
    CoroConditionVariable& operator=(CoroConditionVariable&&) = delete;

    /**
     * @brief Wait until a predicate holds.
     *
     * @param lock A lock held on the mutex given at construction. A lock on any other
     * mutex is undefined behavior.
     * @param predicate Returns true when the wait is over. Called with @p lock held.
     * @return A coroutine that completes, with @p lock held, once @p predicate is true.
     *
     * @throws std::bad_alloc If the waiter cannot be enqueued. @p lock is then not held.
     */
    template <std::predicate Predicate>
    [[nodiscard]] coro::task<void> wait(coro::scoped_lock& lock, Predicate predicate) {
        while (!predicate()) {
            // Read while still holding `lock`: a notification that follows a change of
            // the waited-on state then always changes the epoch.
            std::uint64_t epoch = 0;
            {
                std::lock_guard guard{waiters_mutex_};
                epoch = epoch_;
            }
            lock.unlock();
            co_await Suspend{.cv = *this, .epoch = epoch};
            lock = co_await mutex_.scoped_lock();
        }
    }

    /**
     * @brief Wake one waiter, if any. Does not allocate.
     */
    void notify_one() {
        std::coroutine_handle<> waiter;
        {
            std::lock_guard guard{waiters_mutex_};
            ++epoch_;
            if (waiters_.empty()) {
                return;
            }
            waiter = waiters_.front();
            waiters_.erase(waiters_.begin());
        }
        waiter.resume();
    }

    /**
     * @brief Wake all waiters. Does not allocate.
     */
    void notify_all() {
        std::vector<std::coroutine_handle<>> waiters;
        {
            std::lock_guard guard{waiters_mutex_};
            ++epoch_;
            waiters.swap(waiters_);
        }
        for (auto waiter : waiters) {
            waiter.resume();
        }
    }

  private:
    /// @brief Suspends a waiter unless a notification arrived since it read `epoch`.
    struct Suspend {
        CoroConditionVariable& cv;
        std::uint64_t epoch;

        [[nodiscard]] bool await_ready() const noexcept {
            return false;
        }

        [[nodiscard]] bool await_suspend(std::coroutine_handle<> waiter) {
            std::lock_guard guard{cv.waiters_mutex_};
            if (cv.epoch_ != epoch) {
                return false;
            }
            cv.waiters_.push_back(waiter);
            return true;
        }

        void await_resume() const noexcept {}
    };

    coro::mutex& mutex_;
    std::mutex waiters_mutex_;  ///< Protects `waiters_` and `epoch_`. Never held long.
    std::vector<std::coroutine_handle<>> waiters_;  ///< In notification order.
    std::uint64_t epoch_{0};  ///< Incremented by every notification.
};

/**
 * @brief Shut down a `coro::ring_buffer` or `coro::queue`.
 *
 * Use this instead of calling `shutdown()` on the container directly whenever a
 * `shutdown_drain()` of the same container may run concurrently. libcoro's `shutdown()`
 * returns without stopping the container if a concurrent `shutdown_drain()` moves it
 * from running to draining first, and the drain then waits forever for a consumer that
 * is gone. A second call always stops the container, because by then it is draining or
 * stopped.
 *
 * @param container The ring buffer or queue to shut down.
 * @return A coroutine that completes once the container is stopped.
 */
template <typename Container>
coro::task<void> shutdown_coro_container(Container& container) {
    co_await container.shutdown();
    co_await container.shutdown();
}

}  // namespace rapidsmpf::streaming
