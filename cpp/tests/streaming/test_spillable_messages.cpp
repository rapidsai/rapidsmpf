/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <rmm/mr/per_device_resource.hpp>

#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/statistics.hpp>
#include <rapidsmpf/streaming/chunks/packed_data.hpp>
#include <rapidsmpf/streaming/core/channel.hpp>
#include <rapidsmpf/streaming/core/context.hpp>
#include <rapidsmpf/streaming/core/spillable_messages.hpp>

#include "../utils.hpp"
#include "base_streaming_fixture.hpp"

using namespace rapidsmpf;
using namespace rapidsmpf::streaming;

class StreamingSpillableMessages : public BaseStreamingFixture {
  public:
    void SetUp() override {
        SetUpWithThreads(8);
    }

    void TearDown() override {
        BaseStreamingFixture::TearDown();
    }
};

/**
 * @brief Create a simple integer message for testing.
 *
 * @param sequence_number Sequence number assigned to the message.
 * @param payload Integer payload value.
 * @param mem_type Memory type associated with the payload.
 * @param spillable Indicates whether the message content is spillable.
 * @return A new `Message` instance containing the integer payload.
 */
Message create_int_msg(
    std::uint64_t sequence_number,
    int payload,
    MemoryType mem_type,
    ContentDescription::Spillable spillable
) {
    auto cd = ContentDescription{{{mem_type, sizeof(int)}}, spillable};
    // We never copy or move to device memory, we just pretend.
    auto relocated_cd = [](Message const& msg, MemoryReservation const& reservation) {
        return ContentDescription{
            {{reservation.mem_type(), sizeof(int)}},
            msg.content_description().spillable() ? ContentDescription::Spillable::YES
                                                  : ContentDescription::Spillable::NO
        };
    };
    return {
        sequence_number,
        std::make_unique<int>(payload),
        cd,
        Message::Callbacks{
            .copy = [relocated_cd](Message const& msg, MemoryReservation& reservation)
                -> Message {
                return Message{
                    msg.sequence_number(),
                    std::make_unique<int>(msg.get<int>()),
                    relocated_cd(msg, reservation),
                    msg.callbacks()
                };
            },
            .move =
                [relocated_cd](Message&& msg, MemoryReservation& reservation) -> Message {
                auto cd = relocated_cd(msg, reservation);
                auto callbacks = msg.callbacks();
                auto payload = std::make_unique<int>(msg.release<int>());
                return Message{msg.sequence_number(), std::move(payload), cd, callbacks};
            }
        }
    };
}

TEST_F(StreamingSpillableMessages, ExtractError) {
    SpillableMessages msgs;
    EXPECT_THROW(std::ignore = msgs.extract(0), std::out_of_range);
}

TEST_F(StreamingSpillableMessages, InsertSpillExtract) {
    SpillableMessages msgs;
    EXPECT_TRUE(msgs.get_content_descriptions().empty());

    auto mid1 = msgs.insert(
        create_int_msg(1, 2, MemoryType::DEVICE, ContentDescription::Spillable::YES)
    );
    EXPECT_EQ(msgs.get_content_descriptions().size(), 1);
    EXPECT_EQ(
        msgs.get_content_descriptions().at(mid1).content_size(MemoryType::DEVICE),
        sizeof(int)
    );
    EXPECT_EQ(msgs.spill(mid1, br.get(), SpillRecorder{*br}), sizeof(int));
    EXPECT_EQ(msgs.spill(mid1, br.get(), SpillRecorder{*br}), 0);
    EXPECT_EQ(msgs.spill(123, br.get(), SpillRecorder{*br}), 0);

    auto mid2 = msgs.insert(
        create_int_msg(2, 3, MemoryType::DEVICE, ContentDescription::Spillable::NO)
    );
    EXPECT_EQ(msgs.get_content_descriptions().size(), 2);
    EXPECT_EQ(
        msgs.get_content_descriptions().at(mid2).content_size(MemoryType::DEVICE),
        sizeof(int)
    );
    EXPECT_EQ(msgs.spill(mid2, br.get(), SpillRecorder{*br}), 0);

    auto msg = msgs.extract(mid1);
    EXPECT_EQ(msg.sequence_number(), 1);
    EXPECT_EQ(msg.get<int>(), 2);
    EXPECT_THROW(std::ignore = msgs.extract(mid1), std::out_of_range);
    EXPECT_EQ(msgs.get_content_descriptions().size(), 1);

    msg = msgs.extract(mid2);
    EXPECT_EQ(msg.sequence_number(), 2);
    EXPECT_EQ(msg.get<int>(), 3);
    EXPECT_THROW(std::ignore = msgs.extract(mid2), std::out_of_range);
    EXPECT_TRUE(msgs.get_content_descriptions().empty());
}

TEST_F(StreamingSpillableMessages, SpillUsesMessageReservationContext) {
    SpillableMessages msgs;
    auto const context = ReservationContextCreator{}.create();
    auto mid = msgs.insert(
        create_int_msg(1, 2, MemoryType::DEVICE, ContentDescription::Spillable::YES),
        context
    );

    br->start_memory_event_recording();
    EXPECT_EQ(msgs.spill(mid, br.get(), SpillRecorder{*br}), sizeof(int));
    auto batch = br->stop_memory_event_recording();

    ASSERT_FALSE(batch.reservation_events.empty());
    EXPECT_EQ(batch.dropped_reservation_event_count, 0);
    std::int64_t delta_sum = 0;
    for (auto const& event : batch.reservation_events) {
        EXPECT_EQ(event.reservation_context, context);
        delta_sum += event.byte_delta;
    }
    EXPECT_EQ(delta_sum, 0);
}

TEST_F(StreamingSpillableMessages, SpillRecordsOwnerAndTrigger) {
    SpillableMessages msgs;
    auto const owner = ReservationContextCreator{}.create();
    auto const trigger = ReservationContextCreator{}.create();
    auto mid = msgs.insert(
        create_int_msg(1, 2, MemoryType::DEVICE, ContentDescription::Spillable::YES),
        owner
    );
    auto unspillable = msgs.insert(
        create_int_msg(2, 3, MemoryType::DEVICE, ContentDescription::Spillable::NO), owner
    );

    br->start_memory_event_recording();
    SpillRecorder const recorder{
        *br, {.reason = SpillReason::DEVICE_RESERVATION, .trigger = trigger}
    };
    EXPECT_EQ(msgs.spill(mid, br.get(), recorder), sizeof(int));
    EXPECT_EQ(msgs.spill(mid, br.get(), recorder), 0);
    EXPECT_EQ(msgs.spill(unspillable, br.get(), recorder), 0);
    // Copies don't evict anything.
    auto res = br->reserve_or_fail(sizeof(int), MemoryType::HOST);
    std::ignore = msgs.copy(mid, res);
    auto batch = br->stop_memory_event_recording();

    ASSERT_EQ(batch.spill_events.size(), 1);
    auto const& event = batch.spill_events[0];
    EXPECT_EQ(event.reason, SpillReason::DEVICE_RESERVATION);
    EXPECT_EQ(event.trigger, trigger);
    EXPECT_EQ(event.owner, owner);
    EXPECT_EQ(event.source_type, MemoryType::DEVICE);
    EXPECT_EQ(event.destination_type, MemoryType::HOST);
    EXPECT_EQ(event.bytes, sizeof(int));
}

TEST_F(StreamingSpillableMessages, SpillRecordsIntoTheRecorderResource) {
    SpillableMessages msgs;
    auto mid = msgs.insert(
        create_int_msg(1, 2, MemoryType::DEVICE, ContentDescription::Spillable::YES)
    );
    auto initiator = BufferResource::create(rmm::mr::get_current_device_resource_ref());

    br->start_memory_event_recording();
    initiator->start_memory_event_recording();
    EXPECT_EQ(msgs.spill(mid, br.get(), SpillRecorder{*initiator}), sizeof(int));
    EXPECT_EQ(initiator->stop_memory_event_recording().spill_events.size(), 1);
    EXPECT_TRUE(br->stop_memory_event_recording().spill_events.empty());
}

TEST_F(StreamingSpillableMessages, SpillRecordsOneEventPerSourceType) {
    SpillableMessages msgs;
    auto const owner = ReservationContextCreator{}.create();
    // Content in device and pinned host memory. Spilling from pinned host moves both
    // to a lower memory type, releasing both sources.
    ContentDescription const cd{
        {{MemoryType::DEVICE, 4}, {MemoryType::PINNED_HOST, 8}},
        ContentDescription::Spillable::YES
    };
    auto mid = msgs.insert(
        Message{
            0,
            std::make_unique<int>(1),
            cd,
            Message::Callbacks{
                .move = [](Message&& msg, MemoryReservation& reservation) -> Message {
                    auto callbacks = msg.callbacks();
                    auto payload = std::make_unique<int>(msg.release<int>());
                    return Message{
                        0,
                        std::move(payload),
                        ContentDescription{
                            {{reservation.mem_type(), 12}},
                            ContentDescription::Spillable::YES
                        },
                        callbacks
                    };
                }
            }
        },
        owner
    );

    br->start_memory_event_recording();
    EXPECT_EQ(msgs.spill(mid, br.get(), SpillRecorder{*br}, MemoryType::PINNED_HOST), 8);
    auto batch = br->stop_memory_event_recording();

    ASSERT_EQ(batch.spill_events.size(), 2);
    EXPECT_EQ(batch.spill_events[0].source_type, MemoryType::DEVICE);
    EXPECT_EQ(batch.spill_events[0].bytes, 4);
    EXPECT_EQ(batch.spill_events[1].source_type, MemoryType::PINNED_HOST);
    EXPECT_EQ(batch.spill_events[1].bytes, 8);
    for (auto const& event : batch.spill_events) {
        EXPECT_EQ(event.reason, SpillReason::UNKNOWN);
        EXPECT_EQ(event.owner, owner);
        EXPECT_EQ(event.destination_type, MemoryType::HOST);
        EXPECT_EQ(event.start_ns, batch.spill_events[0].start_ns);
        EXPECT_EQ(event.end_ns, batch.spill_events[0].end_ns);
    }
}

TEST_F(StreamingSpillableMessages, ChannelSendAttributesHeldMessages) {
    auto const sender = ReservationContextCreator{}.create();
    auto ch = ctx->create_channel();
    auto sm = ctx->spillable_messages();
    br->start_memory_event_recording();
    EXPECT_TRUE(
        coro::sync_wait(ch->send(
            create_int_msg(0, 1, MemoryType::DEVICE, ContentDescription::Spillable::YES),
            sender
        ))
    );
    EXPECT_EQ(
        sm->try_spill(br.get(), 1, MemoryType::DEVICE, SpillRecorder{*br}), sizeof(int)
    );
    coro::sync_wait(ch->shutdown());
    auto batch = br->stop_memory_event_recording();

    ASSERT_EQ(batch.spill_events.size(), 1);
    EXPECT_EQ(batch.spill_events[0].owner, sender);
    for (auto const& event : batch.reservation_events) {
        EXPECT_EQ(event.reservation_context, sender);
    }
}

TEST_F(StreamingSpillableMessages, SpillWithoutReservation) {
    SpillableMessages msgs;
    auto mid = msgs.insert(
        create_int_msg(1, 42, MemoryType::DEVICE, ContentDescription::Spillable::YES)
    );

    br->set_memory_limit(MemoryType::HOST, 0);
    EXPECT_EQ(msgs.spill(mid, br.get(), SpillRecorder{*br}), 0);
    EXPECT_EQ(
        msgs.get_content_description(mid).content_size(MemoryType::DEVICE), sizeof(int)
    );

    br->set_memory_limit(MemoryType::HOST, sizeof(int));
    EXPECT_EQ(msgs.spill(mid, br.get(), SpillRecorder{*br}), sizeof(int));
    EXPECT_EQ(msgs.extract(mid).get<int>(), 42);
}

TEST_F(StreamingSpillableMessages, DiskSpill) {
    TempDir disk_dir;
    auto disk_br = create_br(disk_dir.path(), 0);  // No host room, so spill goes to disk.
    constexpr std::size_t n_elements = 64;
    constexpr std::size_t size = n_elements * sizeof(int);

    SpillableMessages msgs;
    auto mid = msgs.insert(to_message(
        0,
        std::make_unique<PackedData>(
            generate_packed_data(n_elements, 0, stream, *disk_br)
        )
    ));
    EXPECT_EQ(msgs.spill(mid, disk_br.get(), SpillRecorder{*disk_br}), size);
    EXPECT_EQ(msgs.get_content_description(mid).content_size(MemoryType::DISK), size);

    // Extraction returns the message in its current (disk) memory tier.
    auto spilled = msgs.extract(mid).release<PackedData>();
    EXPECT_EQ(spilled.data->mem_type(), MemoryType::DISK);
    validate_packed_data(std::move(spilled), n_elements, 0, stream, *disk_br);
}

TEST_F(StreamingSpillableMessages, SpillFromHostToDisk) {
    TempDir disk_dir;
    auto disk_br = create_br(disk_dir.path());
    constexpr std::size_t n_elements = 64;
    constexpr std::size_t size = n_elements * sizeof(int);

    SpillableMessages msgs;
    auto mid = msgs.insert(to_message(
        0,
        std::make_unique<PackedData>(
            generate_packed_data(n_elements, 0, stream, *disk_br, MemoryType::HOST)
        )
    ));

    // Nothing on the device.
    EXPECT_EQ(msgs.spill(mid, disk_br.get(), SpillRecorder{*disk_br}), 0);
    EXPECT_EQ(
        msgs.spill(mid, disk_br.get(), SpillRecorder{*disk_br}, MemoryType::HOST), size
    );
    EXPECT_EQ(msgs.get_content_description(mid).content_size(MemoryType::DISK), size);
    // DISK has no spill target.
    EXPECT_EQ(
        msgs.spill(mid, disk_br.get(), SpillRecorder{*disk_br}, MemoryType::DISK), 0
    );

    auto spilled = msgs.extract(mid).release<PackedData>();
    EXPECT_EQ(spilled.data->mem_type(), MemoryType::DISK);
    validate_packed_data(std::move(spilled), n_elements, 0, stream, *disk_br);
}

TEST_F(StreamingSpillableMessages, SpillToFullTargetIsPartial) {
    // The host limit is zero and there is no disk, so the message has nowhere to go.
    auto no_room_br = create_br(std::nullopt, 0);
    constexpr std::size_t n_elements = 64;

    SpillableMessages msgs;
    auto mid = msgs.insert(to_message(
        0,
        std::make_unique<PackedData>(
            generate_packed_data(n_elements, 0, stream, *no_room_br)
        )
    ));
    std::size_t spilled{1};
    EXPECT_NO_THROW(
        spilled = msgs.spill(mid, no_room_br.get(), SpillRecorder{*no_room_br})
    );
    EXPECT_EQ(spilled, 0);
}

TEST_F(StreamingSpillableMessages, MultiThreadedRandomInsertSpillExtract) {
    using MID = SpillableMessages::MessageId;

    constexpr int num_producers = 5;
    constexpr int msgs_per_producer = 1000;
    constexpr int num_spillers = 10;
    constexpr int num_consumers = 10;
    constexpr int total_msgs = num_producers * msgs_per_producer;

    SpillableMessages msgs;
    std::atomic<int> extracted_sum{0};
    std::vector<std::thread> threads;

    // Producers: insert messages with payload=1 and spillable=YES.
    for (int i = 0; i < num_producers; ++i) {
        threads.emplace_back([&msgs, i] {
            for (int j = 0; j < msgs_per_producer; ++j) {
                std::ignore = msgs.insert(create_int_msg(
                    msgs_per_producer * i + j,
                    1,
                    MemoryType::DEVICE,
                    ContentDescription::Spillable::YES
                ));
            }
        });
    }

    // Spillers: randomly try to spill IDs in [0, total_msgs]; OK if non-existent.
    for (int i = 0; i < num_spillers; ++i) {
        threads.emplace_back([this, &msgs, i] {
            std::mt19937 rng{static_cast<std::mt19937::result_type>(0xD00 + i)};
            std::uniform_int_distribution<MID> dist(0, total_msgs * num_spillers);
            for (int j = 0; j < total_msgs; ++j) {
                std::ignore = msgs.spill(dist(rng), br.get(), SpillRecorder{*br});
            }
        });
    }

    // Consumers: randomly try to extract IDs in [0, total_msgs]; ignore misses.
    for (int i = 0; i < num_consumers; ++i) {
        threads.emplace_back([&msgs, &extracted_sum, i] {
            std::mt19937 rng{static_cast<std::mt19937::result_type>(0xC00 + i)};
            std::uniform_int_distribution<MID> dist(0, total_msgs);
            for (int j = 0; j < total_msgs; ++j) {
                try {
                    auto msg = msgs.extract(dist(rng));
                    extracted_sum += msg.get<int>();  // payload is 1
                } catch (std::out_of_range const&) {
                    // Already extracted or never existed — ignore
                }
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    // Final sweep.
    for (MID mid = 0; mid <= static_cast<MID>(total_msgs); ++mid) {
        try {
            auto msg = msgs.extract(mid);
            extracted_sum += msg.get<int>();
        } catch (std::out_of_range const&) {
            // Already extracted or never existed — ignore
        }
    }

    // All inserted messages had payload=1
    EXPECT_EQ(extracted_sum.load(), total_msgs);
    EXPECT_TRUE(msgs.get_content_descriptions().empty());
}

TEST_F(StreamingSpillableMessages, SpillInFlightMessages) {
    constexpr int num_producer_producer_pairs = 16;
    constexpr int msgs_per_producer = 100;
    std::vector<Actor> actors;
    std::atomic<std::size_t> spilled_expect{0};
    std::atomic<std::size_t> spilled_got{0};

    // Create many producer-consumer pairs and spill in-flight messages.
    for (int i = 0; i < num_producer_producer_pairs; ++i) {
        auto ch = ctx->create_channel();
        actors.emplace_back(
            [](int i,
               std::shared_ptr<Context> ctx,
               std::shared_ptr<Channel> ch_out) -> Actor {
                ShutdownAtExit c{ch_out};
                co_await ctx->executor()->schedule();
                for (int j = 0; j < msgs_per_producer; ++j) {
                    auto seq = i * num_producer_producer_pairs + j;
                    co_await ch_out->send(create_int_msg(
                        seq, seq, MemoryType::DEVICE, ContentDescription::Spillable::YES
                    ));
                }
                co_await ch_out->drain(ctx->executor());
            }(i, ctx, ch)
        );
        actors.emplace_back(
            [](int i,
               std::atomic<std::size_t>& spilled_expect,
               std::atomic<std::size_t>& spilled_got,
               std::shared_ptr<Context> ctx,
               std::shared_ptr<Channel> ch_in) -> Actor {
                ShutdownAtExit c{ch_in};
                co_await ctx->executor()->schedule();
                for (int j = 0; j < msgs_per_producer; ++j) {
                    spilled_expect.fetch_add(
                        ctx->br()->spill_manager().spill(1024, MemoryType::DEVICE),
                        std::memory_order_relaxed
                    );

                    auto msg = co_await ch_in->receive();
                    if (msg.empty()) {
                        break;
                    }

                    spilled_got.fetch_add(
                        msg.content_description().content_size(MemoryType::HOST),
                        std::memory_order_relaxed
                    );
                    auto seq = i * num_producer_producer_pairs + j;
                    EXPECT_EQ(msg.sequence_number(), seq);
                    EXPECT_EQ(msg.release<int>(), seq);
                }
            }(i, spilled_expect, spilled_got, ctx, ch)
        );
    }

    // Randomize the actor order.
    std::shuffle(actors.begin(), actors.end(), std::mt19937{std::random_device{}()});
    run_actor_network(std::move(actors));

    EXPECT_EQ(
        spilled_expect.load(std::memory_order_relaxed),
        spilled_got.load(std::memory_order_relaxed)
    );
}

TEST_F(StreamingSpillableMessages, CopyInvalidIdThrows) {
    SpillableMessages msgs;

    // Try to copy a non-existent ID should throw.
    auto reservation = br->reserve_or_fail(10, MemoryType::DEVICE);
    EXPECT_THROW(std::ignore = msgs.copy(1234, reservation), std::out_of_range);
}

TEST_F(StreamingSpillableMessages, Copy) {
    SpillableMessages msgs;

    // Original message is HOST-backed and spillable.
    auto mid = msgs.insert(
        create_int_msg(1, 42, MemoryType::HOST, ContentDescription::Spillable::YES)
    );

    // Sanity check of the initial content description.
    auto cds_before = msgs.get_content_descriptions();
    ASSERT_EQ(cds_before.size(), 1);
    EXPECT_EQ(cds_before.at(mid).content_size(MemoryType::HOST), sizeof(int));
    EXPECT_EQ(cds_before.at(mid).content_size(MemoryType::DEVICE), 0);

    // Let's copy.
    auto reservation = br->reserve_or_fail(10, MemoryType::DEVICE);
    auto copy = msgs.copy(mid, reservation);

    // Copied message has same sequence number and payload.
    EXPECT_EQ(copy.sequence_number(), 1);
    EXPECT_EQ(copy.get<int>(), 42);

    // Copied message should now report DEVICE-backed content, not HOST.
    EXPECT_EQ(copy.content_description().content_size(MemoryType::DEVICE), sizeof(int));
    EXPECT_EQ(copy.content_description().content_size(MemoryType::HOST), 0);

    // Original message is still present and unchanged in the container.
    auto cds_after = msgs.get_content_descriptions();
    ASSERT_EQ(cds_after.size(), 1);
    EXPECT_EQ(cds_after.at(mid).content_size(MemoryType::HOST), sizeof(int));
    EXPECT_EQ(cds_after.at(mid).content_size(MemoryType::DEVICE), 0);

    // We can still extract the original message and it has the same payload.
    auto original = msgs.extract(mid);
    EXPECT_EQ(original.sequence_number(), 1);
    EXPECT_EQ(original.get<int>(), 42);
}

TEST_F(StreamingSpillableMessages, SpillMovesRatherThanCopies) {
    int copies = 0;
    int moves = 0;
    Message::Callbacks callbacks{
        .copy = [&copies](Message const& msg, MemoryReservation&) -> Message {
            ++copies;
            return Message{
                msg.sequence_number(),
                std::make_unique<int>(msg.get<int>()),
                msg.content_description(),
                msg.callbacks()
            };
        },
        .move = [&moves](Message&& msg, MemoryReservation& reservation) -> Message {
            ++moves;
            auto callbacks = msg.callbacks();
            ContentDescription cd{
                {{reservation.mem_type(), sizeof(int)}},
                ContentDescription::Spillable::YES
            };
            auto payload = std::make_unique<int>(msg.release<int>());
            return Message{msg.sequence_number(), std::move(payload), cd, callbacks};
        }
    };
    ContentDescription cd{
        {{MemoryType::DEVICE, sizeof(int)}}, ContentDescription::Spillable::YES
    };

    SpillableMessages msgs;
    auto mid = msgs.insert(Message{1, std::make_unique<int>(2), cd, callbacks});
    EXPECT_EQ(msgs.spill(mid, br.get(), SpillRecorder{*br}), sizeof(int));
    EXPECT_EQ(moves, 1);
    EXPECT_EQ(copies, 0);
    EXPECT_EQ(msgs.extract(mid).get<int>(), 2);
}

TEST_F(StreamingSpillableMessages, SpillingPackedDataIsTracked) {
    // `PackedData` moves its buffer through `BufferResource::move()`, which opens a spill
    // token, so bringing the data back to device records how long it was away.
    auto stats = Statistics::create();
    auto tracked_br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {},
        std::nullopt,
        std::make_shared<StreamPool>(1),
        stats
    );
    constexpr std::size_t size = 1024;
    auto [res, _] = tracked_br->reserve(MemoryType::DEVICE, size, AllowOverbooking::YES);
    auto packed = std::make_unique<PackedData>(
        std::make_unique<std::vector<std::uint8_t>>(1),
        tracked_br->make_buffer(size, stream, res)
    );

    SpillableMessages msgs;
    auto mid = msgs.insert(to_message(0, std::move(packed)));
    EXPECT_EQ(msgs.spill(mid, tracked_br.get(), SpillRecorder{*tracked_br}), size);
    EXPECT_FALSE(stats->has_stat("buffer-spilled-time"));  // Still away.

    auto spilled = msgs.extract(mid).release<PackedData>();
    EXPECT_EQ(spilled.data->mem_type(), MemoryType::HOST);
    auto [back, __] =
        tracked_br->reserve(MemoryType::DEVICE, size, AllowOverbooking::YES);
    std::ignore = tracked_br->move(std::move(spilled.data), back);
    ASSERT_TRUE(stats->has_stat("buffer-spilled-time"));
    EXPECT_EQ(stats->get_stat("buffer-spilled-time").count(), 1);
}

TEST_F(StreamingSpillableMessages, FailedSpillIsReportedByExtract) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }
    // PINNED_HOST is the first spill target, and its allocation fails.
    auto capped_br = create_br_with_capped_pinned_pool();
    constexpr std::size_t size = exceeds_capped_pinned_pool;
    auto [res, _] = capped_br->reserve(MemoryType::DEVICE, size, AllowOverbooking::YES);
    auto packed = std::make_unique<PackedData>(
        std::make_unique<std::vector<std::uint8_t>>(1),
        capped_br->make_buffer(size, stream, res)
    );

    SpillableMessages msgs;
    auto mid = msgs.insert(to_message(0, std::move(packed)));
    try {
        std::ignore = msgs.spill(mid, capped_br.get(), SpillRecorder{*capped_br});
        GTEST_SKIP() << "the capped pinned pool served " << size << " bytes";
    } catch (cuda::cuda_error const&) {
    }

    // `Message::move()` lost the payload. The message is not spilled again, and
    // extracting it reports the failure instead of returning an empty message.
    EXPECT_EQ(msgs.get_content_description(mid).content_size(MemoryType::DEVICE), 0);
    EXPECT_EQ(msgs.spill(mid, capped_br.get(), SpillRecorder{*capped_br}), 0);
    EXPECT_THROW(std::ignore = msgs.extract(mid), std::runtime_error);
    EXPECT_THROW(std::ignore = msgs.extract(mid), std::out_of_range);  // Removed.
}

TEST_F(StreamingSpillableMessages, DiscardAfterFailedSpill) {
    SpillableMessages msgs;
    auto cd = ContentDescription{
        {{MemoryType::DEVICE, sizeof(int)}}, ContentDescription::Spillable::YES
    };
    auto mid = msgs.insert(
        Message{
            0,
            std::make_unique<int>(42),
            cd,
            Message::Callbacks{.move = [](Message&&, MemoryReservation&) -> Message {
                throw std::runtime_error("move failed");
            }}
        }
    );
    EXPECT_THROW(
        std::ignore = msgs.spill(mid, br.get(), SpillRecorder{*br}), std::runtime_error
    );
    EXPECT_NO_THROW(msgs.discard(mid));
    EXPECT_TRUE(msgs.get_content_descriptions().empty());
    EXPECT_NO_THROW(msgs.discard(mid));
    EXPECT_THROW(std::ignore = msgs.extract(mid), std::out_of_range);
}

TEST_F(StreamingSpillableMessages, SpillThatFailsBeforeMovingKeepsTheMessage) {
    // Without a move callback, `Message::move()` throws before touching the message.
    auto cd = ContentDescription{
        {{MemoryType::DEVICE, sizeof(int)}}, ContentDescription::Spillable::YES
    };
    SpillableMessages msgs;
    auto mid = msgs.insert(Message{0, std::make_unique<int>(42), cd, {}});
    EXPECT_THROW(
        std::ignore = msgs.spill(mid, br.get(), SpillRecorder{*br}), std::invalid_argument
    );
    EXPECT_EQ(msgs.extract(mid).get<int>(), 42);
}

class StreamingSpillableMessagesWithSpillOrder
    : public StreamingSpillableMessages,
      public ::testing::WithParamInterface<SpillableMessages::SpillOrder> {};

INSTANTIATE_TEST_SUITE_P(
    SpillOrder,
    StreamingSpillableMessagesWithSpillOrder,
    ::testing::Values(
        SpillableMessages::SpillOrder::EARLIEST_FIRST,
        SpillableMessages::SpillOrder::LATEST_FIRST
    ),
    [](testing::TestParamInfo<SpillableMessages::SpillOrder> const& info) {
        return info.param == SpillableMessages::SpillOrder::EARLIEST_FIRST
                   ? "EarliestFirst"
                   : "LatestFirst";
    }
);

TEST_P(StreamingSpillableMessagesWithSpillOrder, Spill) {
    auto const order = GetParam();
    constexpr int num_msgs = 3;

    SpillableMessages msgs{order};
    std::vector<SpillableMessages::MessageId> ids;
    for (int i = 0; i < num_msgs; ++i) {
        ids.push_back(msgs.insert(
            create_int_msg(i, i, MemoryType::DEVICE, ContentDescription::Spillable::YES)
        ));
    }

    // Spilling one message's worth must stop after a single message.
    EXPECT_EQ(
        msgs.try_spill(br.get(), sizeof(int), MemoryType::DEVICE, SpillRecorder{*br}),
        sizeof(int)
    );

    auto const cds = msgs.get_content_descriptions();
    bool const earliest = order == SpillableMessages::SpillOrder::EARLIEST_FIRST;
    auto device_size = [&](auto mid) {
        return cds.at(mid).content_size(MemoryType::DEVICE);
    };
    EXPECT_EQ(device_size(ids.front()), earliest ? 0 : sizeof(int));
    EXPECT_EQ(device_size(ids[1]), sizeof(int));
    EXPECT_EQ(device_size(ids.back()), earliest ? sizeof(int) : 0);

    // Spilling more than what remains spills everything else.
    EXPECT_EQ(
        msgs.try_spill(
            br.get(), 100 * sizeof(int), MemoryType::DEVICE, SpillRecorder{*br}
        ),
        (num_msgs - 1) * sizeof(int)
    );
}
