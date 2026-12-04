/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <rmm/mr/per_device_resource.hpp>

#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/spill.hpp>
#include <rapidsmpf/memory/spill_events.hpp>

#include "utils.hpp"

using namespace rapidsmpf;

namespace {

std::shared_ptr<BufferResource> make_resource(
    std::size_t max_memory_events = 1000000,
    std::optional<Duration> periodic_spill_check = std::nullopt
) {
    return BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, 1024}},
        periodic_spill_check,
        std::make_shared<StreamPool>(1),
        Statistics::disabled(),
        std::nullopt,
        std::chrono::milliseconds{100},
        AllowOverbooking::YES,
        max_memory_events
    );
}

void record(BufferResource& br, ReservationContext owner, std::uint64_t bytes = 8) {
    br.record_spill(
        owner,
        MemoryType::DEVICE,
        MemoryType::HOST,
        bytes,
        std::chrono::steady_clock::now()
    );
}

TEST(SpillEvents, ScopesNestAndRestore) {
    auto const outer = ReservationContextCreator{}.create();
    auto const inner = ReservationContextCreator{}.create();
    EXPECT_EQ(SpillScope::current(), nullptr);
    {
        SpillScope const a{SpillReason::DEVICE_RESERVATION, outer};
        ASSERT_EQ(SpillScope::current(), &a);
        {
            SpillScope const b{SpillReason::PERIODIC};
            ASSERT_EQ(SpillScope::current(), &b);
            EXPECT_EQ(b.reason(), SpillReason::PERIODIC);
            EXPECT_FALSE(b.trigger().is_attributed());
            {
                SpillScope const c{SpillReason::SHUFFLE_HEADROOM, inner};
                EXPECT_EQ(SpillScope::current()->trigger(), inner);
            }
            EXPECT_EQ(SpillScope::current(), &b);
        }
        EXPECT_EQ(SpillScope::current(), &a);
        EXPECT_EQ(a.trigger(), outer);
    }
    EXPECT_EQ(SpillScope::current(), nullptr);
}

TEST(SpillEvents, ScopesAreThreadLocal) {
    SpillScope const scope{SpillReason::DEVICE_RESERVATION};
    SpillScope const* seen = &scope;
    std::thread([&] { seen = SpillScope::current(); }).join();
    EXPECT_EQ(seen, nullptr);
}

TEST(SpillEvents, RecordReadsInnermostScope) {
    auto br = make_resource();
    auto const owner = ReservationContextCreator{}.create();
    auto const trigger = ReservationContextCreator{}.create();
    br->start_memory_event_recording();
    record(*br, owner);
    {
        SpillScope const outer{SpillReason::PERIODIC};
        SpillScope const scope{SpillReason::DEVICE_RESERVATION, trigger};
        auto const start = std::chrono::steady_clock::now();
        br->record_spill(owner, MemoryType::HOST, MemoryType::DISK, 16, start);
    }
    auto batch = br->stop_memory_event_recording();
    EXPECT_TRUE(batch.reservation_events.empty());
    ASSERT_EQ(batch.spill_events.size(), 2);
    EXPECT_EQ(batch.dropped_spill_event_count, 0);

    auto const& unscoped = batch.spill_events[0];
    EXPECT_EQ(unscoped.reason, SpillReason::UNKNOWN);
    EXPECT_FALSE(unscoped.trigger.is_attributed());
    EXPECT_EQ(unscoped.owner, owner);
    EXPECT_EQ(unscoped.source_type, MemoryType::DEVICE);
    EXPECT_EQ(unscoped.destination_type, MemoryType::HOST);
    EXPECT_EQ(unscoped.bytes, 8);

    auto const& scoped = batch.spill_events[1];
    EXPECT_EQ(scoped.reason, SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(scoped.trigger, trigger);
    EXPECT_EQ(scoped.owner, owner);
    EXPECT_EQ(scoped.source_type, MemoryType::HOST);
    EXPECT_EQ(scoped.destination_type, MemoryType::DISK);
    EXPECT_EQ(scoped.bytes, 16);
    for (auto const& event : batch.spill_events) {
        EXPECT_GT(event.start_ns, 0);
        EXPECT_LE(event.start_ns, event.end_ns);
    }
}

TEST(SpillEvents, TimestampsShareReservationAnchors) {
    auto br = make_resource();
    br->start_memory_event_recording();
    auto reservation = br->reserve_or_fail(10, MemoryType::DEVICE);
    auto const start = std::chrono::steady_clock::now();
    br->record_spill({}, MemoryType::DEVICE, MemoryType::HOST, 10, start);
    reservation.clear();
    auto batch = br->stop_memory_event_recording();
    ASSERT_EQ(batch.reservation_events.size(), 2);
    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_GE(batch.spill_events[0].start_ns, batch.reservation_events[0].timestamp_ns);
    EXPECT_LE(batch.spill_events[0].end_ns, batch.reservation_events[1].timestamp_ns);
}

TEST(SpillEvents, NothingRecordedWhenDisabledOrEmpty) {
    auto br = make_resource();
    record(*br, {});
    br->start_memory_event_recording();
    record(*br, {}, 0);
    auto batch = br->stop_memory_event_recording();
    EXPECT_TRUE(batch.spill_events.empty());
    EXPECT_EQ(batch.dropped_spill_event_count, 0);
    record(*br, {});
    EXPECT_TRUE(br->drain_memory_events().spill_events.empty());
}

TEST(SpillEvents, CapAppliesPerEventKind) {
    auto br = make_resource(2);
    br->start_memory_event_recording();
    auto reservation = br->reserve_or_fail(100, MemoryType::DEVICE);
    for (int i = 0; i < 3; ++i) {
        record(*br, {});
    }
    auto drained = br->drain_memory_events();
    EXPECT_EQ(drained.reservation_events.size(), 1);
    EXPECT_EQ(drained.dropped_reservation_event_count, 0);
    EXPECT_EQ(drained.spill_events.size(), 2);
    EXPECT_EQ(drained.dropped_spill_event_count, 1);

    // Draining frees space and resets the dropped count.
    record(*br, {});
    reservation.clear();
    auto final = br->stop_memory_event_recording();
    EXPECT_EQ(final.spill_events.size(), 1);
    EXPECT_EQ(final.dropped_spill_event_count, 0);
    EXPECT_EQ(final.reservation_events.size(), 1);
}

TEST(SpillEvents, DeviceReservationAttributesTrigger) {
    auto br = make_resource();
    auto const requester = ReservationContextCreator{}.create();
    auto const holder = ReservationContextCreator{}.create();
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            br->record_spill(
                holder,
                mem_type,
                MemoryType::HOST,
                amount,
                std::chrono::steady_clock::now()
            );
            return amount;
        },
        0
    );
    br->start_memory_event_recording();
    auto reservation =
        br->reserve_device_memory_and_spill(4096, AllowOverbooking::YES, requester);
    auto batch = br->stop_memory_event_recording();
    br->spill_manager().remove_spill_function(fid);

    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_EQ(batch.spill_events[0].reason, SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(batch.spill_events[0].trigger, requester);
    EXPECT_EQ(batch.spill_events[0].owner, holder);
    EXPECT_EQ(SpillScope::current(), nullptr);
}

TEST(SpillEvents, DirectSpillIsUnknown) {
    auto br = make_resource();
    auto const holder = ReservationContextCreator{}.create();
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            br->record_spill(
                holder,
                mem_type,
                MemoryType::HOST,
                amount,
                std::chrono::steady_clock::now()
            );
            return amount;
        },
        0
    );
    br->start_memory_event_recording();
    EXPECT_EQ(br->spill_manager().spill(10, MemoryType::DEVICE), 10);
    auto batch = br->stop_memory_event_recording();
    br->spill_manager().remove_spill_function(fid);

    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_EQ(batch.spill_events[0].reason, SpillReason::UNKNOWN);
    EXPECT_FALSE(batch.spill_events[0].trigger.is_attributed());
    EXPECT_EQ(batch.spill_events[0].owner, holder);
}

TEST(SpillEvents, PeriodicSpillHasNoTrigger) {
    auto br = make_resource(1000000, std::chrono::milliseconds{1});
    auto const holder = ReservationContextCreator{}.create();
    std::atomic<bool> spilled{false};
    br->start_memory_event_recording();
    br->set_memory_limit(MemoryType::DEVICE, -1);
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t amount, MemoryType mem_type) -> std::size_t {
            if (mem_type != MemoryType::DEVICE || spilled.exchange(true)) {
                return 0;
            }
            br->record_spill(
                holder,
                mem_type,
                MemoryType::HOST,
                amount,
                std::chrono::steady_clock::now()
            );
            return amount;
        },
        0
    );
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (!spilled.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    br->spill_manager().remove_spill_function(fid);
    br->set_memory_limit(MemoryType::DEVICE, 1024);
    auto batch = br->stop_memory_event_recording();

    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_EQ(batch.spill_events[0].reason, SpillReason::PERIODIC);
    EXPECT_FALSE(batch.spill_events[0].trigger.is_attributed());
    EXPECT_EQ(batch.spill_events[0].owner, holder);
}

TEST(SpillEvents, SpillPartitionsRecordsOwner) {
    auto br = make_resource();
    auto const owner = ReservationContextCreator{}.create();
    auto stream = br->stream_pool()->get_stream();
    std::vector<PackedData> partitions;
    partitions.push_back(generate_packed_data(10, 0, stream, *br));
    partitions.push_back(generate_packed_data(20, 0, stream, *br, MemoryType::HOST));
    auto const device_bytes = partitions[0].data->size;

    br->start_memory_event_recording();
    {
        SpillScope const scope{SpillReason::DEVICE_RESERVATION, owner};
        partitions = spill_partitions(std::move(partitions), br.get(), owner);
    }
    // Unspilling promotes data back to the device, which is not a spill.
    partitions =
        unspill_partitions(std::move(partitions), br.get(), AllowOverbooking::YES, owner);
    auto batch = br->stop_memory_event_recording();

    ASSERT_EQ(batch.spill_events.size(), 1);
    auto const& event = batch.spill_events[0];
    EXPECT_EQ(event.reason, SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(event.trigger, owner);
    EXPECT_EQ(event.owner, owner);
    EXPECT_EQ(event.source_type, MemoryType::DEVICE);
    EXPECT_EQ(event.destination_type, MemoryType::HOST);
    EXPECT_EQ(event.bytes, device_bytes);
}

TEST(SpillEvents, ReasonNames) {
    EXPECT_STREQ(to_string(SpillReason::UNKNOWN), "UNKNOWN");
    EXPECT_STREQ(to_string(SpillReason::DEVICE_RESERVATION), "DEVICE_RESERVATION");
    EXPECT_STREQ(to_string(SpillReason::SHUFFLE_HEADROOM), "SHUFFLE_HEADROOM");
    EXPECT_STREQ(to_string(SpillReason::SHUFFLE_PLACEMENT), "SHUFFLE_PLACEMENT");
    EXPECT_STREQ(to_string(SpillReason::FORCED_RECEIVE), "FORCED_RECEIVE");
    EXPECT_STREQ(to_string(SpillReason::PERIODIC), "PERIODIC");
}

}  // namespace
