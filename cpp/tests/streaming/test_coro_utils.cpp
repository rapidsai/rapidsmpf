/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <memory>
#include <tuple>

#include <gtest/gtest.h>

#include <coro/coro.hpp>

#include <rapidsmpf/streaming/core/coro_utils.hpp>

#include "../utils.hpp"

using namespace rapidsmpf::streaming;

// The tests drive interleavings by hand on one thread: `coro::mutex` resumes its waiters
// inline and last-in first-out when it is unlocked, and `CoroConditionVariable` resumes
// its waiters inline when notified.

namespace {
// Objects shared by the coroutines of a test. A failing test leaks them, since
// destroying a task that is still suspended crashes.
struct State {
    coro::mutex mtx;
    CoroConditionVariable cv{mtx};
    bool flag_a{false};
    bool flag_b{false};
};

template <typename... Tasks>
void leak(std::unique_ptr<State>& state, std::unique_ptr<Tasks>&... tasks) {
    std::ignore = state.release();
    ((std::ignore = tasks.release()), ...);
}
}  // namespace

// A notification that arrives while a waiter is between releasing the mutex and
// suspending wakes the waiter.
TEST(CoroUtils, CoroConditionVariableKeepsNotificationBeforeSuspend) {
    auto state = std::make_unique<State>();
    auto& s = *state;
    int predicate_calls = 0;
    auto wait_for_a = [&]() -> coro::task<void> {
        auto lock = co_await s.mtx.scoped_lock();
        co_await s.cv.wait(lock, [&] {
            ++predicate_calls;
            return s.flag_a;
        });
    };
    auto set_a_and_notify = [&]() -> coro::task<void> {
        {
            auto lock = co_await s.mtx.scoped_lock();
            s.flag_a = true;
        }
        s.cv.notify_one();
    };
    auto waiter = std::make_unique<coro::task<void>>(wait_for_a());
    auto setter = std::make_unique<coro::task<void>>(set_a_and_notify());

    waiter->resume();  // Waits on `cv`, releasing `mtx`.
    ASSERT_FALSE(waiter->is_ready());
    ASSERT_TRUE(s.mtx.try_lock());
    setter->resume();  // Queues on `mtx`.
    s.cv.notify_one();  // Wakes the waiter, which queues on `mtx`.
    // Resumes the waiter, which finds `flag_a` false and releases `mtx` to wait again.
    // That resumes the setter, which notifies before the waiter has suspended.
    s.mtx.unlock();

    EXPECT_TRUE(setter->is_ready());
    EXPECT_TRUE(waiter->is_ready());
    // False before waiting, false after the first wake-up, true after skipping the
    // suspend. Fewer calls mean the interleaving above did not happen.
    EXPECT_EQ(predicate_calls, 3);
    if (!setter->is_ready() || !waiter->is_ready()) {
        leak(state, waiter, setter);
    }
}

// A waiter woken by a notification can notify the condition variable again before the
// first notification returns.
TEST(CoroUtils, CoroConditionVariableNotifyFromWokenWaiter) {
    // Notifying from the woken waiter deadlocks if a lock is held while resuming it.
    run_or_abort("CoroConditionVariableNotifyFromWokenWaiter", [] {
        auto state = std::make_unique<State>();
        auto& s = *state;
        auto wait_for_a_then_set_b = [&]() -> coro::task<void> {
            auto lock = co_await s.mtx.scoped_lock();
            co_await s.cv.wait(lock, [&] { return s.flag_a; });
            s.flag_b = true;
            lock.unlock();
            s.cv.notify_all();
        };
        auto wait_for_b = [&]() -> coro::task<void> {
            auto lock = co_await s.mtx.scoped_lock();
            co_await s.cv.wait(lock, [&] { return s.flag_b; });
        };
        auto first = std::make_unique<coro::task<void>>(wait_for_a_then_set_b());
        auto second = std::make_unique<coro::task<void>>(wait_for_b());

        first->resume();
        second->resume();
        ASSERT_FALSE(first->is_ready());
        ASSERT_FALSE(second->is_ready());
        coro::sync_wait([&]() -> coro::task<void> {
            auto lock = co_await s.mtx.scoped_lock();
            s.flag_a = true;
        }());
        // Wakes `first`, which notifies again while this call is still resuming it.
        s.cv.notify_one();

        EXPECT_TRUE(first->is_ready());
        EXPECT_TRUE(second->is_ready());
        if (!first->is_ready() || !second->is_ready()) {
            leak(state, first, second);
        }
    });
}

// Notifying while holding the mutex wakes the waiter once the mutex is released.
TEST(CoroUtils, CoroConditionVariableNotifyHoldingMutex) {
    auto state = std::make_unique<State>();
    auto& s = *state;
    auto wait_for_a = [&]() -> coro::task<void> {
        auto lock = co_await s.mtx.scoped_lock();
        co_await s.cv.wait(lock, [&] { return s.flag_a; });
    };
    auto waiter = std::make_unique<coro::task<void>>(wait_for_a());

    waiter->resume();
    ASSERT_FALSE(waiter->is_ready());
    ASSERT_TRUE(s.mtx.try_lock());
    s.flag_a = true;
    s.cv.notify_one();  // Wakes the waiter, which queues on `mtx`.
    EXPECT_FALSE(waiter->is_ready());
    s.mtx.unlock();

    EXPECT_TRUE(waiter->is_ready());
    if (!waiter->is_ready()) {
        leak(state, waiter);
    }
}
