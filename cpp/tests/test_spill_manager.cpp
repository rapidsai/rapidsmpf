/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */


#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <mutex>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <rapidsmpf/communicator/mpi.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/shuffler/shuffler.hpp>
#include <rapidsmpf/utils/misc.hpp>

#include "utils.hpp"


using namespace rapidsmpf;
using HeadroomResult = SpillManager::HeadroomResult;

namespace rapidsmpf {

// Found by gtest through argument-dependent lookup, so a failed comparison prints the
// fields rather than the struct's raw bytes.
inline void PrintTo(SpillManager::HeadroomResult const& result, std::ostream* os) {
    *os << "{deficit=" << result.deficit << ", spilled=" << result.spilled << "}";
}

}  // namespace rapidsmpf

namespace {

/// @brief A buffer resource whose device memory sits exactly at its limit.
///
/// Any device reservation overbooks, and a spill function simulates freeing memory by
/// raising the returned limit. By default there is no periodic spill thread, so only the
/// test spills. With one, its periodic checks find no deficit, since the device memory
/// is at its limit, not over it.
std::pair<std::shared_ptr<BufferResource>, std::int64_t> br_at_device_limit(
    std::optional<Duration> periodic_spill_check = std::nullopt
) {
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, 0}},
        periodic_spill_check
    );
    auto const limit =
        safe_cast<std::int64_t>(br->device_mr_adaptor().current_allocated());
    br->set_memory_limit(MemoryType::DEVICE, limit);
    return {std::move(br), limit};
}

}  // namespace

TEST(SpillManager, SpillFunction) {
    // Drive available device memory by adjusting the DEVICE limit at runtime.
    // No real allocations occur in this test, so memory_available equals the
    // currently configured limit.
    std::int64_t mem_available = 10_KiB;
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, mem_available}}
    );
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 10_KiB);

    // Spill function that increases the available memory perfectly.
    SpillManager::SpillFunction func1 =
        [&br, &mem_available](std::size_t amount, MemoryType) -> std::size_t {
        mem_available += safe_cast<std::int64_t>(amount);
        br->set_memory_limit(MemoryType::DEVICE, mem_available);
        return amount;
    };
    br->spill_manager().add_spill_function(func1, /* priority = */ 1);
    EXPECT_EQ(br->spill_manager().spill(10_KiB, MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 20_KiB);

    // Spill function that never spill any memory but has a higher priority.
    bool func2_called = false;
    SpillManager::SpillFunction func2 =
        [&func2_called](std::size_t, MemoryType) -> std::size_t {
        func2_called = true;
        return 0;
    };
    auto fid2 = br->spill_manager().add_spill_function(func2, /* priority = */ 2);
    EXPECT_EQ(br->spill_manager().spill(10_KiB, MemoryType::DEVICE), 10_KiB);
    EXPECT_TRUE(func2_called);
    func2_called = false;
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 30_KiB);

    // Removing `func2` means it shouldn't run.
    br->spill_manager().remove_spill_function(fid2);
    EXPECT_EQ(br->spill_manager().spill(10_KiB, MemoryType::DEVICE), 10_KiB);
    EXPECT_FALSE(func2_called);
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 40_KiB);

    // If the headroom is already there, no spilling should be happening.
    auto const available = br->spill_manager().spill_to_make_headroom(10_KiB);
    EXPECT_EQ(available, (HeadroomResult{.deficit = 0, .spilled = 0}));
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 40_KiB);

    // If the headroom isn't there, we should spill to get the headroom.
    auto const short_of = br->spill_manager().spill_to_make_headroom(100_KiB);
    EXPECT_EQ(short_of, (HeadroomResult{.deficit = 60_KiB, .spilled = 60_KiB}));
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 100_KiB);

    // A negative headroom is allowed.
    auto const negative = br->spill_manager().spill_to_make_headroom(-100_KiB);
    EXPECT_EQ(negative, (HeadroomResult{.deficit = 0, .spilled = 0}));
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 100_KiB);
}

TEST(SpillManager, ThrowingFunctionDoesNotBlockLowerPriorityFunctions) {
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), PinnedMemoryDisabled, {}, std::nullopt
    );
    bool high_priority_called{false};
    bool low_priority_called{false};
    br->spill_manager().add_spill_function(
        [&](std::size_t, MemoryType) -> std::size_t {
            high_priority_called = true;
            throw std::runtime_error("injected high-priority failure");
        },
        /* priority = */ 1
    );
    br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            low_priority_called = true;
            return amount;
        },
        /* priority = */ 0
    );

    // The lower-priority function makes up the full amount, so the earlier error does
    // not fail a spill that ultimately succeeded.
    EXPECT_EQ(br->spill_manager().spill(10_KiB, MemoryType::DEVICE), 10_KiB);
    EXPECT_TRUE(high_priority_called);
    EXPECT_TRUE(low_priority_called);
}

TEST(SpillManager, ThrowingFunctionRethrowsIfLowerPrioritiesFallShort) {
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), PinnedMemoryDisabled, {}, std::nullopt
    );
    br->spill_manager().add_spill_function(
        [](std::size_t, MemoryType) -> std::size_t {
            throw std::runtime_error("injected high-priority failure");
        },
        /* priority = */ 1
    );
    br->spill_manager().add_spill_function(
        [](std::size_t amount, MemoryType) -> std::size_t { return amount - 1; },
        /* priority = */ 0
    );

    EXPECT_THROW(
        std::ignore = br->spill_manager().spill(10_KiB, MemoryType::DEVICE),
        std::runtime_error
    );
}

TEST(SpillManager, HeadroomAccountsForReservations) {
    // As in `SpillFunction`, availability is driven by the DEVICE limit since no real
    // allocations occur.
    std::int64_t mem_available = 100_KiB;
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, mem_available}}
    );
    SpillManager::SpillFunction func =
        [&br, &mem_available](std::size_t amount, MemoryType) -> std::size_t {
        mem_available += safe_cast<std::int64_t>(amount);
        br->set_memory_limit(MemoryType::DEVICE, mem_available);
        return amount;
    };
    br->spill_manager().add_spill_function(func, /* priority = */ 0);

    // Without a reservation, a headroom equal to the availability doesn't spill.
    auto const unreserved = br->spill_manager().spill_to_make_headroom(100_KiB);
    EXPECT_EQ(unreserved, (HeadroomResult{.deficit = 0, .spilled = 0}));

    // Reserving 40 KiB leaves the availability untouched but 40 KiB less reservable,
    // and the same headroom now spills that amount.
    auto [reservation, overbooking] =
        br->reserve(MemoryType::DEVICE, 40_KiB, AllowOverbooking::NO);
    EXPECT_EQ(overbooking, 0);
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 100_KiB);
    EXPECT_EQ(br->memory_available_for_reservation(MemoryType::DEVICE), 60_KiB);
    auto const reserved = br->spill_manager().spill_to_make_headroom(100_KiB);
    EXPECT_EQ(reserved, (HeadroomResult{.deficit = 40_KiB, .spilled = 40_KiB}));
    EXPECT_EQ(br->memory_available_for_reservation(MemoryType::DEVICE), 100_KiB);
}

TEST(SpillManager, HeadroomReportsTheShortfallNotWhatWasSpilled) {
    auto [br, limit] = br_at_device_limit();

    // Frees 1 KiB however much it is asked for.
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t, MemoryType) -> std::size_t {
            limit += 1_KiB;
            br->set_memory_limit(MemoryType::DEVICE, limit);
            return 1_KiB;
        },
        /* priority = */ 0
    );

    auto const result = br->spill_manager().spill_to_make_headroom(10_KiB);
    EXPECT_EQ(result, (HeadroomResult{.deficit = 10_KiB, .spilled = 1_KiB}));

    br->spill_manager().remove_spill_function(fid);
}

TEST(SpillManager, ReserveAndSpillCreditsAConcurrentSpill) {
    std::mutex mutex;
    std::condition_variable cv;
    bool entered{false};
    bool released{false};

    auto [br, limit] = br_at_device_limit();

    // Frees 8 KiB whenever it runs, whatever it is asked for, which is what spilling in
    // whole buffers looks like. The first call blocks so the test can overlap it.
    std::vector<std::size_t> asks;
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            {
                std::unique_lock lock(mutex);
                asks.push_back(amount);
                if (!entered) {
                    entered = true;
                    cv.notify_all();
                    cv.wait(lock, [&] { return released; });
                }
            }
            limit += 8_KiB;
            br->set_memory_limit(MemoryType::DEVICE, limit);
            return 8_KiB;
        },
        /* priority = */ 0
    );

    // Hold a spill open, so the reservation below has to queue behind it.
    std::thread spiller{[&] {
        std::ignore = br->spill_manager().spill(1_KiB, MemoryType::DEVICE);
    }};
    {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return entered; });
    }

    // Overbooks by 4 KiB, then waits on the spill lock.
    std::thread reserver{[&] {
        std::ignore = br->reserve_device_memory_and_spill(4_KiB, AllowOverbooking::NO);
    }};
    // Release only once the reservation has made available memory negative, otherwise
    // the reserver finds the memory already free and the test exercises nothing.
    while (br->memory_available_for_reservation(MemoryType::DEVICE) >= 0) {
        std::this_thread::yield();
    }
    {
        std::lock_guard lock(mutex);
        released = true;
    }
    cv.notify_all();
    spiller.join();
    reserver.join();
    br->spill_manager().remove_spill_function(fid);

    // The blocked spill freed 8 KiB against 4 KiB of overbooking, so the reservation
    // needed nothing further and the spill function ran once, not twice.
    EXPECT_EQ(asks.size(), 1u);
    EXPECT_EQ(asks.front(), 1_KiB);
}

TEST(SpillManager, ReserveAndSpillIgnoresAConcurrentCallersOverbooking) {
    auto [br, limit] = br_at_device_limit();

    // Frees exactly what it is asked for. Then another caller's overbooked reservation
    // lands, after this call's spill and before it judges whether the spill was enough.
    std::optional<MemoryReservation> other;
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            limit += safe_cast<std::int64_t>(amount);
            br->set_memory_limit(MemoryType::DEVICE, limit);
            if (!other.has_value()) {
                other.emplace(
                    br->reserve(MemoryType::DEVICE, 8_KiB, AllowOverbooking::YES).first
                );
            }
            return amount;
        },
        /* priority = */ 0
    );

    // This call's own overbooking was covered in full. The other caller's is not its to
    // answer for, so it must not fail on account of it.
    EXPECT_NO_THROW(
        std::ignore = br->reserve_device_memory_and_spill(4_KiB, AllowOverbooking::NO)
    );

    br->spill_manager().remove_spill_function(fid);
}

TEST(SpillManager, ReserveAndSpillIgnoresAnEarlierCallersOverbooking) {
    auto [br, limit] = br_at_device_limit();

    // Only 4 KiB is spillable, enough for one caller's overbooking and not two.
    std::size_t spillable{4_KiB};
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            auto const freed = std::min(amount, spillable);
            spillable -= freed;
            limit += safe_cast<std::int64_t>(freed);
            br->set_memory_limit(MemoryType::DEVICE, limit);
            return freed;
        },
        /* priority = */ 0
    );

    // Another caller has already overbooked by 4 KiB, so `reserve()` reports this call's
    // overbooking as 8 KiB. Half of that is not this call's to cover.
    auto earlier = br->reserve(MemoryType::DEVICE, 4_KiB, AllowOverbooking::YES).first;
    EXPECT_NO_THROW(
        std::ignore = br->reserve_device_memory_and_spill(4_KiB, AllowOverbooking::NO)
    );

    br->spill_manager().remove_spill_function(fid);
}

class SpillManagerProgressCounters : public ::testing::TestWithParam<MemoryType> {};

INSTANTIATE_TEST_SUITE_P(
    AddressableMemoryTypes,
    SpillManagerProgressCounters,
    ::testing::ValuesIn(ADDRESSABLE_MEMORY_TYPES.begin(), ADDRESSABLE_MEMORY_TYPES.end()),
    [](::testing::TestParamInfo<MemoryType> const& info) {
        return std::string{to_string(info.param)};
    }
);

TEST_P(SpillManagerProgressCounters, TrackSpillExecution) {
    auto const mem_type = GetParam();
    auto br = br_at_device_limit().first;
    auto& manager = br->spill_manager();

    EXPECT_FALSE(manager.spilling_now(mem_type));
    EXPECT_EQ(manager.spill_generation(mem_type), 0u);

    // Observed from inside the spill function, which is the window a waiter needs to
    // see. The generation only moves once the function has returned.
    bool seen_in_flight{false};
    bool other_in_flight{false};
    std::uint64_t seen_generation{0};
    auto const fid = manager.add_spill_function(
        [&](std::size_t, MemoryType) -> std::size_t {
            seen_in_flight = manager.spilling_now(mem_type);
            seen_generation = manager.spill_generation(mem_type);
            // Spills of other memory types must not be visible.
            other_in_flight =
                std::ranges::any_of(ADDRESSABLE_MEMORY_TYPES, [&](auto other) {
                    return other != mem_type && manager.spilling_now(other);
                });
            return 0;
        },
        /* priority = */ 0
    );

    std::ignore = manager.spill(1_KiB, mem_type);
    EXPECT_TRUE(seen_in_flight);
    EXPECT_EQ(seen_generation, 0u);
    EXPECT_FALSE(manager.spilling_now(mem_type));
    EXPECT_EQ(manager.spill_generation(mem_type), 1u);
    EXPECT_FALSE(other_in_flight);
    EXPECT_TRUE(std::ranges::all_of(ADDRESSABLE_MEMORY_TYPES, [&](auto other) {
        return other == mem_type || manager.spill_generation(other) == 0;
    }));

    // A zero-byte ask runs no spill function, so there is nothing for a waiter to wait
    // for and the generation must not move.
    seen_in_flight = false;
    std::ignore = manager.spill(0, mem_type);
    EXPECT_FALSE(seen_in_flight);
    EXPECT_EQ(manager.spill_generation(mem_type), 1u);

    // `spill_to_make_headroom()` returns before spilling when the headroom is already
    // available, which is a different early exit from the zero-byte ask above.
    std::ignore = manager.spill_to_make_headroom(0, mem_type);
    EXPECT_EQ(manager.spill_generation(mem_type), 1u);

    manager.remove_spill_function(fid);
}

TEST(SpillManager, ProgressCountersSurviveAThrowingSpillFunction) {
    auto br = br_at_device_limit().first;
    auto& manager = br->spill_manager();

    auto const fid = manager.add_spill_function(
        [](std::size_t, MemoryType) -> std::size_t { throw std::runtime_error("boom"); },
        /* priority = */ 0
    );

    EXPECT_THROW(
        std::ignore = manager.spill(1_KiB, MemoryType::DEVICE), std::runtime_error
    );

    // A throwing spill function must not leave the manager looking permanently busy,
    // which would make every waiter extend its deadline forever.
    EXPECT_FALSE(manager.spilling_now(MemoryType::DEVICE));
    EXPECT_EQ(manager.spill_generation(MemoryType::DEVICE), 1u);

    manager.remove_spill_function(fid);
}

TEST(SpillManager, SpillFunctionReceivesRequestedMemoryType) {
    auto br = br_at_device_limit().first;
    auto& manager = br->spill_manager();

    std::vector<std::pair<std::size_t, MemoryType>> calls;
    auto const fid = manager.add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            calls.emplace_back(amount, mem_type);
            return amount;
        },
        /* priority = */ 0
    );

    EXPECT_EQ(manager.spill(1_KiB, MemoryType::DEVICE), 1_KiB);
    EXPECT_EQ(manager.spill(2_KiB, MemoryType::HOST), 2_KiB);
    EXPECT_EQ(
        calls,
        (std::vector<std::pair<std::size_t, MemoryType>>{
            {1_KiB, MemoryType::DEVICE}, {2_KiB, MemoryType::HOST}
        })
    );

    manager.remove_spill_function(fid);
}

TEST(SpillManager, SpillRejectsDisk) {
    auto br = br_at_device_limit().first;
    auto& manager = br->spill_manager();

    bool called = false;
    auto const fid = manager.add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            called = true;
            return amount;
        },
        /* priority = */ 0
    );

    EXPECT_THROW(
        std::ignore = manager.spill(1_KiB, MemoryType::DISK), std::invalid_argument
    );
    EXPECT_FALSE(called);

    manager.remove_spill_function(fid);
}

TEST(SpillManager, HeadroomForAnotherMemoryType) {
    auto br = create_br(std::nullopt, 10_KiB);
    auto& manager = br->spill_manager();

    std::vector<std::pair<std::size_t, MemoryType>> calls;
    auto const fid = manager.add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            calls.emplace_back(amount, mem_type);
            br->set_memory_limit(
                mem_type, br->memory_available(mem_type) + safe_cast<std::int64_t>(amount)
            );
            return amount;
        },
        /* priority = */ 0
    );

    // Enough HOST headroom, nothing is spilled.
    EXPECT_EQ(
        manager.spill_to_make_headroom(4_KiB, MemoryType::HOST),
        (HeadroomResult{.deficit = 0, .spilled = 0})
    );
    EXPECT_TRUE(calls.empty());

    // The shortfall is measured on, and spilled from, HOST.
    EXPECT_EQ(
        manager.spill_to_make_headroom(16_KiB, MemoryType::HOST),
        (HeadroomResult{.deficit = 6_KiB, .spilled = 6_KiB})
    );
    EXPECT_EQ(
        calls,
        (std::vector<std::pair<std::size_t, MemoryType>>{{6_KiB, MemoryType::HOST}})
    );

    // DISK cannot be spilled.
    EXPECT_THROW(
        std::ignore = manager.spill_to_make_headroom(0, MemoryType::DISK),
        std::invalid_argument
    );

    manager.remove_spill_function(fid);
}

TEST(SpillManager, PeriodicSpillMakesHeadroomInHost) {
    // Only HOST has a limit, so only HOST can fall short of its headroom.
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::HOST, 10_KiB}},
        std::chrono::milliseconds{1}
    );
    auto& manager = br->spill_manager();

    // A spill function that simulates freeing HOST memory by raising its limit.
    std::mutex mutex;
    std::condition_variable cv;
    std::size_t host_spilled{0};
    bool spilled_other_type{false};
    auto const fid = manager.add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            if (mem_type != MemoryType::HOST) {
                std::lock_guard lock(mutex);
                spilled_other_type = true;
                return 0;
            }
            br->set_memory_limit(
                mem_type, br->memory_available(mem_type) + safe_cast<std::int64_t>(amount)
            );
            {
                std::lock_guard lock(mutex);
                host_spilled += amount;
            }
            cv.notify_all();
            return amount;
        },
        /* priority = */ 0
    );

    // Overbook HOST by 6 KiB. Nothing spills it except the periodic thread.
    auto [reservation, overbooking] =
        br->reserve(MemoryType::HOST, 16_KiB, AllowOverbooking::YES);
    EXPECT_EQ(overbooking, 6_KiB);

    {
        std::unique_lock lock(mutex);
        EXPECT_TRUE(cv.wait_for(lock, std::chrono::seconds{30}, [&] {
            return host_spilled > 0;
        }));
        EXPECT_EQ(host_spilled, 6_KiB);
        EXPECT_FALSE(spilled_other_type);
    }
    EXPECT_GE(br->memory_available(MemoryType::HOST), 0);

    manager.remove_spill_function(fid);
}

TEST(SpillManager, PeriodicSpillSurvivesAThrowingSpillFunction) {
    constexpr int num_failures = 3;
    testing::internal::CaptureStderr();
    {
        auto br = BufferResource::create(
            rmm::mr::get_current_device_resource_ref(),
            PinnedMemoryDisabled,
            {{MemoryType::HOST, 10_KiB}},
            std::chrono::milliseconds{1}
        );
        auto& manager = br->spill_manager();

        // Fails a few times, like a spill whose target allocation fails, then frees
        // HOST memory by raising its limit.
        std::mutex mutex;
        std::condition_variable cv;
        int calls{0};
        bool spilled{false};
        auto const fid = manager.add_spill_function(
            [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
                if (mem_type != MemoryType::HOST) {
                    return 0;
                }
                std::lock_guard lock(mutex);
                if (++calls <= num_failures) {
                    throw std::runtime_error("injected spill failure");
                }
                br->set_memory_limit(
                    mem_type,
                    br->memory_available(mem_type) + safe_cast<std::int64_t>(amount)
                );
                spilled = true;
                cv.notify_all();
                return amount;
            },
            /* priority = */ 0
        );

        // Overbook HOST. Nothing spills it except the periodic thread.
        auto [reservation, overbooking] =
            br->reserve(MemoryType::HOST, 16_KiB, AllowOverbooking::YES);
        EXPECT_EQ(overbooking, 6_KiB);
        {
            // The thread keeps running after the failures and retries until it
            // succeeds.
            std::unique_lock lock(mutex);
            EXPECT_TRUE(cv.wait_for(lock, std::chrono::seconds{30}, [&] {
                return spilled;
            }));
            EXPECT_EQ(calls, num_failures + 1);
        }
        manager.remove_spill_function(fid);
    }  // Destroying `br` joins the spill thread, so its output is complete.
    auto const log = testing::internal::GetCapturedStderr();

    // The streak of failures is reported once, followed by the recovery.
    auto count = [&](std::string const& needle) {
        std::size_t n = 0;
        for (auto pos = log.find(needle); pos != std::string::npos;
             pos = log.find(needle, pos + needle.size()))
        {
            ++n;
        }
        return n;
    };
    EXPECT_EQ(
        count("periodic spill from HOST failed, will retry: injected spill failure"), 1u
    ) << log;
    EXPECT_EQ(
        count("periodic spill from HOST no longer fails, after 3 failed attempt(s)"), 1u
    ) << log;
}

TEST(SpillManager, AsyncHeadroomRunsOnTheSpillThread) {
    // A long period, so a prompt result shows that the request woke the thread.
    auto [br, limit] = br_at_device_limit(std::chrono::seconds{10});
    std::thread::id spilled_on;
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            spilled_on = std::this_thread::get_id();
            limit += safe_cast<std::int64_t>(amount);
            br->set_memory_limit(MemoryType::DEVICE, limit);
            return amount;
        },
        /* priority = */ 0
    );

    auto future = br->spill_manager().async_spill_to_make_headroom(10_KiB);
    ASSERT_EQ(future.wait_for(std::chrono::seconds{5}), std::future_status::ready);
    EXPECT_EQ(
        future.get().result, (HeadroomResult{.deficit = 10_KiB, .spilled = 10_KiB})
    );
    EXPECT_NE(spilled_on, std::this_thread::get_id());
    EXPECT_EQ(br->memory_available_for_reservation(MemoryType::DEVICE), 10_KiB);

    br->spill_manager().remove_spill_function(fid);
}

TEST(SpillManager, AsyncHeadroomRequestsQueuedBehindASpillDoNotSpillAgain) {
    std::mutex mutex;
    std::condition_variable cv;
    bool entered{false};
    bool released{false};
    int calls{0};

    auto [br, limit] = br_at_device_limit(std::chrono::seconds{10});
    auto& manager = br->spill_manager();
    // The first call blocks, so the test can queue requests while it runs.
    auto const fid = manager.add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            {
                std::unique_lock lock(mutex);
                ++calls;
                if (!entered) {
                    entered = true;
                    cv.notify_all();
                    cv.wait(lock, [&] { return released; });
                }
            }
            limit += safe_cast<std::int64_t>(amount);
            br->set_memory_limit(MemoryType::DEVICE, limit);
            return amount;
        },
        /* priority = */ 0
    );

    auto first = manager.async_spill_to_make_headroom(10_KiB);
    {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return entered; });
    }
    std::vector<std::future<SpillManager::TypedHeadroomResult>> queued;
    for (int i = 0; i < 8; ++i) {
        queued.push_back(manager.async_spill_to_make_headroom(10_KiB));
    }
    {
        std::lock_guard lock(mutex);
        released = true;
    }
    cv.notify_all();

    EXPECT_EQ(first.get().result, (HeadroomResult{.deficit = 10_KiB, .spilled = 10_KiB}));
    for (auto& future : queued) {
        ASSERT_EQ(future.wait_for(std::chrono::seconds{5}), std::future_status::ready);
        EXPECT_EQ(future.get().result, (HeadroomResult{.deficit = 0, .spilled = 0}));
    }
    {
        std::lock_guard lock(mutex);
        EXPECT_EQ(calls, 1);
    }

    manager.remove_spill_function(fid);
}

TEST(SpillManager, AsyncHeadroomWithoutSpillThreadFailsTheFuture) {
    auto br = br_at_device_limit().first;
    bool spilled{false};
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            spilled = true;
            return amount;
        },
        /* priority = */ 0
    );

    // Nothing can run the request asynchronously, so it is rejected, not run inline.
    auto future = br->spill_manager().async_spill_to_make_headroom(10_KiB);
    ASSERT_EQ(future.wait_for(std::chrono::seconds{0}), std::future_status::ready);
    EXPECT_THROW(std::ignore = future.get(), std::future_error);
    EXPECT_FALSE(spilled);

    br->spill_manager().remove_spill_function(fid);
}

TEST(SpillManager, AsyncHeadroomRejectsUnspillableMemoryTypes) {
    auto br = br_at_device_limit(std::chrono::seconds{10}).first;
    auto& manager = br->spill_manager();

    EXPECT_THROW(
        std::ignore = manager.async_spill_to_make_headroom(1_KiB, MemoryType::DISK),
        std::invalid_argument
    );
    std::vector<MemoryType> const none;
    EXPECT_THROW(
        std::ignore = manager.async_spill_to_make_headroom(1_KiB, none),
        std::invalid_argument
    );
    std::vector<MemoryType> const with_disk{MemoryType::DEVICE, MemoryType::DISK};
    EXPECT_THROW(
        std::ignore = manager.async_spill_to_make_headroom(1_KiB, with_disk),
        std::invalid_argument
    );
    std::vector<MemoryType> const twice{MemoryType::DEVICE, MemoryType::DEVICE};
    EXPECT_THROW(
        std::ignore = manager.async_spill_to_make_headroom(1_KiB, twice),
        std::invalid_argument
    );
}

TEST(SpillManager, AsyncHeadroomStaysQueuedUntilSomethingIsFreed) {
    enum class Mode {
        THROW,
        FREE_NOTHING,
        FREE
    };
    std::mutex mutex;
    std::condition_variable cv;
    Mode mode{Mode::THROW};
    int calls{0};

    // A long period, so only a new request makes the thread retry.
    auto [br, limit] = br_at_device_limit(std::chrono::seconds{10});
    auto& manager = br->spill_manager();
    auto const fid = manager.add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            std::lock_guard lock(mutex);
            ++calls;
            cv.notify_all();
            switch (mode) {
            case Mode::THROW:
                throw std::runtime_error("injected spill failure");
            case Mode::FREE_NOTHING:
                return 0;
            case Mode::FREE:
                limit += safe_cast<std::int64_t>(amount);
                br->set_memory_limit(MemoryType::DEVICE, limit);
                return amount;
            }
            return 0;
        },
        /* priority = */ 0
    );
    auto const wait_for_calls = [&](int n) {
        std::unique_lock lock(mutex);
        return cv.wait_for(lock, std::chrono::seconds{5}, [&] { return calls >= n; });
    };
    auto const set_mode = [&](Mode m) {
        std::lock_guard lock(mutex);
        mode = m;
    };

    // A throwing spill counts as freeing nothing: the request stays queued, and the
    // thread doesn't retry it until it is woken.
    auto first = manager.async_spill_to_make_headroom(10_KiB);
    ASSERT_TRUE(wait_for_calls(1));
    EXPECT_EQ(
        first.wait_for(std::chrono::milliseconds{100}), std::future_status::timeout
    );

    // A new request wakes the thread. The first request in the queue frees nothing, so
    // the thread stops there and both stay queued.
    set_mode(Mode::FREE_NOTHING);
    auto second = manager.async_spill_to_make_headroom(10_KiB);
    ASSERT_TRUE(wait_for_calls(2));
    EXPECT_EQ(
        second.wait_for(std::chrono::milliseconds{100}), std::future_status::timeout
    );
    EXPECT_EQ(first.wait_for(std::chrono::seconds{0}), std::future_status::timeout);
    {
        std::lock_guard lock(mutex);
        EXPECT_EQ(calls, 2);
    }

    // Once a spill frees memory, every request completes, and only one spills.
    set_mode(Mode::FREE);
    auto third = manager.async_spill_to_make_headroom(10_KiB);
    std::size_t spilled{0};
    for (auto* future : {&first, &second, &third}) {
        ASSERT_EQ(future->wait_for(std::chrono::seconds{5}), std::future_status::ready);
        auto const result = future->get();
        EXPECT_EQ(result.mem_type, MemoryType::DEVICE);
        spilled += result.result.spilled;
    }
    EXPECT_EQ(spilled, 10_KiB);
    {
        std::lock_guard lock(mutex);
        EXPECT_EQ(calls, 3);
    }

    manager.remove_spill_function(fid);
}

TEST(SpillManager, AsyncHeadroomTriesTheSmallestDeficitFirst) {
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, 0}, {MemoryType::HOST, 4_KiB}},
        std::chrono::seconds{10}
    );
    auto limit = safe_cast<std::int64_t>(br->device_mr_adaptor().current_allocated());
    br->set_memory_limit(MemoryType::DEVICE, limit);
    auto& manager = br->spill_manager();

    // HOST frees nothing, DEVICE frees what is asked.
    std::vector<std::pair<std::size_t, MemoryType>> calls;  // only the spill thread
    auto const fid = manager.add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            calls.emplace_back(amount, mem_type);
            if (mem_type == MemoryType::HOST) {
                return 0;
            }
            limit += safe_cast<std::int64_t>(amount);
            br->set_memory_limit(MemoryType::DEVICE, limit);
            return amount;
        },
        /* priority = */ 0
    );

    // HOST has the smaller deficit, so it is tried first, despite the preference for
    // DEVICE. It frees nothing, so DEVICE is tried next.
    std::vector<MemoryType> const mem_types{MemoryType::DEVICE, MemoryType::HOST};
    auto future = manager.async_spill_to_make_headroom(10_KiB, mem_types);
    ASSERT_EQ(future.wait_for(std::chrono::seconds{5}), std::future_status::ready);
    auto const result = future.get();
    EXPECT_EQ(result.mem_type, MemoryType::DEVICE);
    EXPECT_EQ(result.result, (HeadroomResult{.deficit = 10_KiB, .spilled = 10_KiB}));
    EXPECT_EQ(
        calls,
        (std::vector<std::pair<std::size_t, MemoryType>>{
            {6_KiB, MemoryType::HOST}, {10_KiB, MemoryType::DEVICE}
        })
    );

    manager.remove_spill_function(fid);
}

TEST(SpillManager, DestroyingFailsPendingAsyncHeadroomRequests) {
    std::mutex mutex;
    std::condition_variable cv;
    bool entered{false};
    bool queued{false};
    // Only touched by the spill thread until the destructor has joined it.
    std::vector<std::future<SpillManager::TypedHeadroomResult>> probes;

    auto br = br_at_device_limit().first;
    // A separate manager, so the test can destroy it while `br` stays alive.
    auto manager = std::make_unique<SpillManager>(br.get(), std::chrono::seconds{10});
    // `unique_ptr::reset()` clears `manager` before destroying the manager.
    SpillManager* const raw = manager.get();
    // Blocks the first spill until destruction has begun, so the request queued behind
    // it is never run. Destruction waits for this spill to return, so calling into the
    // manager from here is safe even then. Once stopping, a new request is rejected at
    // once, which tells the spill that destruction has begun.
    std::ignore = manager->add_spill_function(
        [&](std::size_t amount, MemoryType) -> std::size_t {
            {
                std::unique_lock lock(mutex);
                if (entered) {
                    return amount;  // A later spill, e.g. a periodic check.
                }
                entered = true;
                cv.notify_all();
                cv.wait(lock, [&] { return queued; });
            }
            while (true) {
                probes.push_back(raw->async_spill_to_make_headroom(10_KiB));
                if (probes.back().wait_for(std::chrono::seconds{0})
                    == std::future_status::ready)
                {
                    return amount;
                }
                std::this_thread::yield();
            }
        },
        /* priority = */ 0
    );

    auto first = manager->async_spill_to_make_headroom(10_KiB);
    {
        std::unique_lock lock(mutex);
        cv.wait(lock, [&] { return entered; });
    }
    auto pending = manager->async_spill_to_make_headroom(10_KiB);
    {
        std::lock_guard lock(mutex);
        queued = true;
    }
    cv.notify_all();
    // Blocks until the first spill returns, which it does once destruction has begun.
    manager.reset();

    // The running spill finishes, everything not started is failed, never run.
    EXPECT_EQ(first.get().result, (HeadroomResult{.deficit = 10_KiB, .spilled = 10_KiB}));
    ASSERT_EQ(pending.wait_for(std::chrono::seconds{0}), std::future_status::ready);
    EXPECT_THROW(std::ignore = pending.get(), std::future_error);
    for (auto& probe : probes) {
        ASSERT_EQ(probe.wait_for(std::chrono::seconds{0}), std::future_status::ready);
        EXPECT_THROW(std::ignore = probe.get(), std::future_error);
    }
}
