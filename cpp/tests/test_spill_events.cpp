/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <rmm/mr/per_device_resource.hpp>

#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/spill.hpp>
#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/memory/spill_manager.hpp>

#include "utils.hpp"

using namespace rapidsmpf;

namespace {

std::shared_ptr<BufferResource> make_resource(
    std::size_t max_spill_events = 1000000,
    std::optional<Duration> periodic_spill_check = std::nullopt,
    std::size_t max_reservation_events = 1000000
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
        max_reservation_events,
        max_spill_events
    );
}

void record(BufferResource& br, ReservationContext owner, std::uint64_t bytes = 8) {
    SpillRecorder{br}.record({
        .owner = owner,
        .source_type = MemoryType::DEVICE,
        .destination_type = MemoryType::HOST,
        .bytes = bytes,
        .start = std::chrono::steady_clock::now(),
    });
}

// A spill function that records one move of `amount` bytes held by `holder`.
SpillManager::SpillFunction record_as(ReservationContext holder) {
    return [holder](
               std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
           ) -> std::size_t {
        recorder.record({
            .owner = holder,
            .source_type = mem_type,
            .destination_type = MemoryType::HOST,
            .bytes = amount,
            .start = std::chrono::steady_clock::now(),
        });
        return amount;
    };
}

TEST(SpillEvents, RecorderStampsReasonAndTrigger) {
    auto br = make_resource();
    auto const owner = ReservationContextCreator{}.create();
    auto const trigger = ReservationContextCreator{}.create();
    br->start_memory_event_recording();
    record(*br, owner);
    SpillRecorder const recorder{
        *br, {.reason = SpillReason::DEVICE_RESERVATION, .trigger = trigger}
    };
    EXPECT_EQ(recorder.reason(), SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(recorder.trigger(), trigger);
    auto const start = std::chrono::steady_clock::now();
    recorder.record({
        .owner = owner,
        .source_type = MemoryType::HOST,
        .destination_type = MemoryType::DISK,
        .bytes = 16,
        .start = start,
    });
    auto batch = br->stop_memory_event_recording();
    EXPECT_TRUE(batch.reservation_events.empty());
    ASSERT_EQ(batch.spill_events.size(), 2);
    EXPECT_EQ(batch.dropped_spill_event_count, 0);

    auto const& unattributed = batch.spill_events[0];
    EXPECT_EQ(unattributed.reason, SpillReason::UNKNOWN);
    EXPECT_FALSE(unattributed.trigger.is_attributed());
    EXPECT_EQ(unattributed.owner, owner);
    EXPECT_EQ(unattributed.source_type, MemoryType::DEVICE);
    EXPECT_EQ(unattributed.destination_type, MemoryType::HOST);
    EXPECT_EQ(unattributed.bytes, 8);

    auto const& attributed = batch.spill_events[1];
    EXPECT_EQ(attributed.reason, SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(attributed.trigger, trigger);
    EXPECT_EQ(attributed.owner, owner);
    EXPECT_EQ(attributed.source_type, MemoryType::HOST);
    EXPECT_EQ(attributed.destination_type, MemoryType::DISK);
    EXPECT_EQ(attributed.bytes, 16);
    for (auto const& event : batch.spill_events) {
        EXPECT_GT(event.start_ns, 0);
        EXPECT_LE(event.start_ns, event.end_ns);
    }
}

TEST(SpillEvents, RecorderWorksFromAnyThread) {
    auto br = make_resource();
    auto const trigger = ReservationContextCreator{}.create();
    br->start_memory_event_recording();
    SpillRecorder const recorder{
        *br, {.reason = SpillReason::SHUFFLE_HEADROOM, .trigger = trigger}
    };
    std::thread([&] {
        recorder.record({
            .source_type = MemoryType::DEVICE,
            .destination_type = MemoryType::HOST,
            .bytes = 8,
            .start = std::chrono::steady_clock::now(),
        });
    }).join();
    auto batch = br->stop_memory_event_recording();
    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_EQ(batch.spill_events[0].reason, SpillReason::SHUFFLE_HEADROOM);
    EXPECT_EQ(batch.spill_events[0].trigger, trigger);
    EXPECT_FALSE(batch.spill_events[0].owner.is_attributed());
}

TEST(SpillEvents, SpillManagerPassesCause) {
    auto br = make_resource();
    auto const trigger = ReservationContextCreator{}.create();
    auto const holder = ReservationContextCreator{}.create();
    auto const fid = br->spill_manager().add_spill_function(record_as(holder), 0);
    br->start_memory_event_recording();
    EXPECT_EQ(
        br->spill_manager().spill(
            10,
            MemoryType::DEVICE,
            {.reason = SpillReason::SHUFFLE_HEADROOM, .trigger = trigger}
        ),
        10
    );
    br->set_memory_limit(MemoryType::DEVICE, -1);
    std::ignore = br->spill_manager().spill_to_make_headroom(
        0,
        MemoryType::DEVICE,
        {.reason = SpillReason::SHUFFLE_PLACEMENT, .trigger = holder}
    );
    br->set_memory_limit(MemoryType::DEVICE, 1024);
    auto batch = br->stop_memory_event_recording();
    br->spill_manager().remove_spill_function(fid);

    ASSERT_EQ(batch.spill_events.size(), 2);
    EXPECT_EQ(batch.spill_events[0].reason, SpillReason::SHUFFLE_HEADROOM);
    EXPECT_EQ(batch.spill_events[0].trigger, trigger);
    EXPECT_EQ(batch.spill_events[1].reason, SpillReason::SHUFFLE_PLACEMENT);
    EXPECT_EQ(batch.spill_events[1].trigger, holder);
    for (auto const& event : batch.spill_events) {
        EXPECT_EQ(event.owner, holder);
    }
}

TEST(SpillEvents, TimestampsShareReservationAnchors) {
    auto br = make_resource();
    br->start_memory_event_recording();
    auto reservation = br->reserve_or_fail(10, MemoryType::DEVICE);
    auto const start = std::chrono::steady_clock::now();
    SpillRecorder{*br}.record({
        .source_type = MemoryType::DEVICE,
        .destination_type = MemoryType::HOST,
        .bytes = 10,
        .start = start,
    });
    reservation.clear();
    auto batch = br->stop_memory_event_recording();
    ASSERT_EQ(batch.reservation_events.size(), 2);
    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_GE(batch.spill_events[0].start_ns, batch.reservation_events[0].timestamp_ns);
    EXPECT_GE(batch.spill_events[0].end_ns, batch.spill_events[0].start_ns);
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

TEST(SpillEvents, SpillFromPriorSessionIsNotRecorded) {
    auto br = make_resource();
    br->start_memory_event_recording();
    auto const start = std::chrono::steady_clock::now();
    auto const end = std::chrono::steady_clock::now();
    auto const prior = br->stop_memory_event_recording();
    br->start_memory_event_recording();
    SpillRecorder{*br}.record({
        .source_type = MemoryType::DEVICE,
        .destination_type = MemoryType::HOST,
        .bytes = 10,
        .start = start,
        .end = end,
    });
    // A spill that straddles the session start is kept.
    SpillRecorder{*br}.record({
        .source_type = MemoryType::DEVICE,
        .destination_type = MemoryType::HOST,
        .bytes = 20,
        .start = start,
    });
    auto const next = br->stop_memory_event_recording();
    EXPECT_TRUE(prior.spill_events.empty());
    ASSERT_EQ(next.spill_events.size(), 1);
    EXPECT_EQ(next.spill_events[0].bytes, 20);
    EXPECT_EQ(next.dropped_spill_event_count, 0);
}

TEST(SpillEvents, SpillEventCapIsIndependent) {
    auto br = make_resource(2);
    EXPECT_EQ(br->max_spill_events(), 2);
    auto stream = br->stream_pool()->get_stream();
    std::vector<PackedData> partitions;
    partitions.push_back(generate_packed_data(2, 0, stream, *br, MemoryType::HOST));
    br->start_memory_event_recording();
    record(*br, {});
    partitions =
        unspill_partitions(std::move(partitions), br.get(), AllowOverbooking::NO);
    record(*br, {});
    auto drained = br->drain_memory_events();
    EXPECT_EQ(drained.reservation_events.size(), 2);
    EXPECT_EQ(drained.dropped_reservation_event_count, 0);
    ASSERT_EQ(drained.spill_events.size(), 2);
    EXPECT_EQ(drained.spill_events[0].destination_type, MemoryType::HOST);
    EXPECT_EQ(drained.spill_events[1].destination_type, MemoryType::DEVICE);
    EXPECT_EQ(drained.dropped_spill_event_count, 1);

    // Draining frees space and resets the dropped count.
    record(*br, {});
    auto final = br->stop_memory_event_recording();
    EXPECT_EQ(final.spill_events.size(), 1);
    EXPECT_EQ(final.dropped_spill_event_count, 0);
    EXPECT_TRUE(final.reservation_events.empty());
}

TEST(SpillEvents, DrainSpillEventsPreservesReservationEvents) {
    auto br = make_resource(1, std::nullopt, 1);
    auto const idle = br->drain_spill_events();
    EXPECT_TRUE(idle.spill_events.empty());
    EXPECT_EQ(idle.dropped_spill_event_count, 0);

    br->start_memory_event_recording();
    auto reservation = br->reserve_or_fail(10, MemoryType::DEVICE);
    // The release is dropped because the reservation event filled the cap.
    reservation.clear();
    record(*br, {}, 8);
    record(*br, {}, 16);

    auto const first = br->drain_spill_events();
    ASSERT_EQ(first.spill_events.size(), 1);
    EXPECT_EQ(first.spill_events.front().bytes, 8);
    EXPECT_EQ(first.dropped_spill_event_count, 1);

    auto const empty = br->drain_spill_events();
    EXPECT_TRUE(empty.spill_events.empty());
    EXPECT_EQ(empty.dropped_spill_event_count, 0);

    record(*br, {}, 32);
    auto const final = br->stop_memory_event_recording();
    ASSERT_EQ(final.spill_events.size(), 1);
    EXPECT_EQ(final.spill_events.front().bytes, 32);
    EXPECT_EQ(final.dropped_spill_event_count, 0);
    ASSERT_EQ(final.reservation_events.size(), 1);
    EXPECT_EQ(final.reservation_events.front().byte_delta, 10);
    EXPECT_EQ(final.dropped_reservation_event_count, 1);
}

TEST(SpillEvents, DrainReservationEventsPreservesSpillEvents) {
    auto br = make_resource(1, std::nullopt, 1);
    auto const idle = br->drain_reservation_events();
    EXPECT_TRUE(idle.reservation_events.empty());
    EXPECT_EQ(idle.dropped_reservation_event_count, 0);

    auto const owner = ReservationContextCreator{}.create();
    br->start_memory_event_recording();
    auto reservation = br->reserve_or_fail(10, MemoryType::DEVICE, owner);
    br->release(reservation, 2);  // Dropped because the reservation filled the cap.
    record(*br, {}, 8);
    record(*br, {}, 16);

    auto const first = br->drain_reservation_events();
    ASSERT_EQ(first.reservation_events.size(), 1);
    EXPECT_EQ(first.reservation_events.front().reservation_context, owner);
    EXPECT_EQ(first.reservation_events.front().byte_delta, 10);
    EXPECT_EQ(first.dropped_reservation_event_count, 1);

    auto const empty = br->drain_reservation_events();
    EXPECT_TRUE(empty.reservation_events.empty());
    EXPECT_EQ(empty.dropped_reservation_event_count, 0);

    reservation.clear();
    auto const final = br->stop_memory_event_recording();
    ASSERT_EQ(final.reservation_events.size(), 1);
    EXPECT_EQ(final.reservation_events.front().reservation_context, owner);
    EXPECT_EQ(final.reservation_events.front().byte_delta, -8);
    EXPECT_EQ(final.dropped_reservation_event_count, 0);
    ASSERT_EQ(final.spill_events.size(), 1);
    EXPECT_EQ(final.spill_events.front().bytes, 8);
    EXPECT_EQ(final.dropped_spill_event_count, 1);
}

TEST(SpillEvents, DeviceReservationAttributesTrigger) {
    auto br = make_resource();
    auto const requester = ReservationContextCreator{}.create();
    auto const holder = ReservationContextCreator{}.create();
    auto const fid = br->spill_manager().add_spill_function(record_as(holder), 0);
    br->start_memory_event_recording();
    auto reservation =
        br->reserve_device_memory_and_spill(4096, AllowOverbooking::YES, requester);
    auto batch = br->stop_memory_event_recording();
    br->spill_manager().remove_spill_function(fid);

    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_EQ(batch.spill_events[0].reason, SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(batch.spill_events[0].trigger, requester);
    EXPECT_EQ(batch.spill_events[0].owner, holder);
}

TEST(SpillEvents, DirectSpillIsUnknown) {
    auto br = make_resource();
    auto const holder = ReservationContextCreator{}.create();
    auto const fid = br->spill_manager().add_spill_function(record_as(holder), 0);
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
        [&](std::size_t amount,
            MemoryType mem_type,
            SpillRecorder const& recorder) -> std::size_t {
            if (mem_type != MemoryType::DEVICE || spilled.exchange(true)) {
                return 0;
            }
            recorder.record({
                .owner = holder,
                .source_type = mem_type,
                .destination_type = MemoryType::HOST,
                .bytes = amount,
                .start = std::chrono::steady_clock::now(),
            });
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

TEST(SpillEvents, PartitionRoundTripRecordsBothDirections) {
    auto br = make_resource();
    auto const owner = ReservationContextCreator{}.create();
    auto const requester = ReservationContextCreator{}.create();
    auto stream = br->stream_pool()->get_stream();
    std::vector<PackedData> partitions;
    partitions.push_back(generate_packed_data(10, 0, stream, *br));
    partitions.push_back(generate_packed_data(20, 0, stream, *br, MemoryType::HOST));
    auto const device_bytes = partitions[0].data->size;
    auto const host_bytes = partitions[1].data->size;

    br->start_memory_event_recording();
    partitions = spill_partitions(std::move(partitions), br.get(), owner);
    partitions = unspill_partitions(
        std::move(partitions), br.get(), AllowOverbooking::NO, requester
    );
    auto batch = br->stop_memory_event_recording();

    ASSERT_EQ(batch.spill_events.size(), 2);
    auto const& event = batch.spill_events[0];
    EXPECT_EQ(event.reason, SpillReason::UNKNOWN);
    EXPECT_EQ(event.trigger, owner);
    EXPECT_EQ(event.owner, owner);
    EXPECT_EQ(event.source_type, MemoryType::DEVICE);
    EXPECT_EQ(event.destination_type, MemoryType::HOST);
    EXPECT_EQ(event.bytes, device_bytes);
    auto const& unspill = batch.spill_events[1];
    EXPECT_EQ(unspill.reason, SpillReason::UNKNOWN);
    EXPECT_EQ(unspill.trigger, requester);
    EXPECT_FALSE(unspill.owner.is_attributed());
    EXPECT_EQ(unspill.source_type, MemoryType::HOST);
    EXPECT_EQ(unspill.destination_type, MemoryType::DEVICE);
    EXPECT_EQ(unspill.bytes, device_bytes + host_bytes);
    EXPECT_GE(unspill.start_ns, event.end_ns);
    EXPECT_GE(unspill.end_ns, unspill.start_ns);
}

TEST(SpillEvents, UnspillPartitionsDoesNotRecordPartialRestore) {
    auto br = make_resource();
    auto stream = br->stream_pool()->get_stream();
    std::vector<PackedData> partitions;
    partitions.push_back(generate_packed_data(8, 0, stream, *br, MemoryType::HOST));
    partitions.push_back(generate_packed_data(8, 1, stream, *br, MemoryType::HOST));
    std::ignore = partitions.back().data->exclusive_data_access();

    br->start_memory_event_recording();
    EXPECT_THROW(
        std::ignore =
            unspill_partitions(std::move(partitions), br.get(), AllowOverbooking::NO),
        std::logic_error
    );
    partitions.back().data->unlock();
    EXPECT_EQ(partitions.front().data->mem_type(), MemoryType::DEVICE);
    EXPECT_EQ(partitions.back().data->mem_type(), MemoryType::HOST);
    EXPECT_TRUE(br->drain_memory_events().spill_events.empty());

    auto const remaining_bytes = partitions.back().data->size;
    partitions =
        unspill_partitions(std::move(partitions), br.get(), AllowOverbooking::NO);
    auto const batch = br->stop_memory_event_recording();
    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_EQ(batch.spill_events.front().bytes, remaining_bytes);
}

TEST(SpillEvents, UnspillAggregatesBySourceAfterEviction) {
    TempDir spill_dir;
    auto br = create_br(spill_dir.path());
    br->set_memory_limit(MemoryType::DEVICE, 1024);
    auto const holder = ReservationContextCreator{}.create();
    auto const requester = ReservationContextCreator{}.create();
    auto stream = br->stream_pool()->get_stream();
    // The existing data fills the 1024-byte device limit.
    std::vector<PackedData> held;
    held.push_back(generate_packed_data(256, 0, stream, *br));
    std::vector<PackedData> incoming;
    incoming.push_back(generate_packed_data(8, 0, stream, *br, MemoryType::HOST));
    incoming.push_back(generate_packed_data(8, 1, stream, *br, MemoryType::HOST));
    incoming.push_back(generate_packed_data(8, 2, stream, *br, MemoryType::DISK));
    auto const nbytes = incoming.front().data->size;
    auto const fid = br->spill_manager().add_spill_function(
        [&](std::size_t, MemoryType, SpillRecorder const& recorder) {
            auto const freed = held.front().data->size;
            held = spill_partitions(std::move(held), br.get(), holder, &recorder);
            return freed;
        },
        0
    );

    br->start_memory_event_recording();
    incoming = unspill_partitions(
        std::move(incoming), br.get(), AllowOverbooking::NO, requester
    );
    auto const batch = br->stop_memory_event_recording();
    br->spill_manager().remove_spill_function(fid);

    ASSERT_EQ(batch.spill_events.size(), 3);
    auto const& spill = batch.spill_events[0];
    EXPECT_EQ(spill.reason, SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(spill.trigger, requester);
    EXPECT_EQ(spill.owner, holder);
    auto const& host = batch.spill_events[1];
    auto const& disk = batch.spill_events[2];
    EXPECT_EQ(host.source_type, MemoryType::HOST);
    EXPECT_EQ(host.bytes, 2 * nbytes);
    EXPECT_EQ(disk.source_type, MemoryType::DISK);
    EXPECT_EQ(disk.bytes, nbytes);
    for (auto const* unspill : {&host, &disk}) {
        EXPECT_EQ(unspill->trigger, requester);
        EXPECT_EQ(unspill->destination_type, MemoryType::DEVICE);
        EXPECT_GE(unspill->start_ns, spill.end_ns);
    }
    EXPECT_EQ(host.start_ns, disk.start_ns);
    EXPECT_EQ(host.end_ns, disk.end_ns);
}

TEST(SpillEvents, SpillPartitionsUsesRecorder) {
    auto br = make_resource();
    auto const owner = ReservationContextCreator{}.create();
    auto const trigger = ReservationContextCreator{}.create();
    auto stream = br->stream_pool()->get_stream();
    std::vector<PackedData> partitions;
    partitions.push_back(generate_packed_data(10, 0, stream, *br));

    SpillRecorder const recorder{
        *br, {.reason = SpillReason::DEVICE_RESERVATION, .trigger = trigger}
    };
    br->start_memory_event_recording();
    partitions = spill_partitions(std::move(partitions), br.get(), owner, &recorder);
    auto batch = br->stop_memory_event_recording();

    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_EQ(batch.spill_events[0].reason, SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(batch.spill_events[0].trigger, trigger);
    EXPECT_EQ(batch.spill_events[0].owner, owner);
}

TEST(SpillEvents, ReasonNames) {
    EXPECT_STREQ(to_string(SpillReason::UNKNOWN), "UNKNOWN");
    EXPECT_STREQ(to_string(SpillReason::DEVICE_RESERVATION), "DEVICE_RESERVATION");
    EXPECT_STREQ(to_string(SpillReason::SHUFFLE_HEADROOM), "SHUFFLE_HEADROOM");
    EXPECT_STREQ(to_string(SpillReason::SHUFFLE_PLACEMENT), "SHUFFLE_PLACEMENT");
    EXPECT_STREQ(to_string(SpillReason::FORCED_RECEIVE), "FORCED_RECEIVE");
    EXPECT_STREQ(to_string(SpillReason::PERIODIC), "PERIODIC");
    EXPECT_STREQ(to_string(SpillReason::HEADROOM_REQUEST), "HEADROOM_REQUEST");
}

}  // namespace
