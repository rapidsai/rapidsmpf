/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cstring>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/routed.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/tag_transport.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::communicator {

namespace {

/// Sentinel message ID that marks a termination marker.
constexpr std::uint64_t termination_sentinel = UINT64_MAX;

/// The trailer appended to the metadata of every message.
struct Trailer {
    std::uint64_t message_id;  ///< The message ID, or `termination_sentinel`.
    /// The payload size, or the number of messages sent for a termination marker.
    std::uint64_t payload_size;
    std::uint8_t transport;  ///< The index of the transport of the payload.
    std::uint8_t input;  ///< The memory type the payload is sent in.
};

/// Size of the serialized trailer.
constexpr std::size_t trailer_size =
    sizeof(std::uint64_t) + sizeof(std::uint64_t) + 2 * sizeof(std::uint8_t);

/**
 * @brief Append the trailer to the metadata of a message.
 *
 * Format: [metadata][message_id (8 bytes)][payload_size (8 bytes)][transport (1 byte)]
 * [input memory type (1 byte)]
 */
std::unique_ptr<std::vector<std::uint8_t>> append_trailer(
    std::vector<std::uint8_t> metadata, Trailer const& trailer
) {
    auto ret = std::make_unique<std::vector<std::uint8_t>>(std::move(metadata));
    std::size_t const offset = ret->size();
    ret->resize(offset + trailer_size);
    auto* p = ret->data() + offset;
    std::memcpy(p, &trailer.message_id, sizeof(std::uint64_t));
    p += sizeof(std::uint64_t);
    std::memcpy(p, &trailer.payload_size, sizeof(std::uint64_t));
    p += sizeof(std::uint64_t);
    std::memcpy(p, &trailer.transport, sizeof(std::uint8_t));
    p += sizeof(std::uint8_t);
    std::memcpy(p, &trailer.input, sizeof(std::uint8_t));
    return ret;
}

/// @brief Read the trailer of a received metadata message and remove it.
Trailer pop_trailer(std::vector<std::uint8_t>& msg) {
    RAPIDSMPF_EXPECTS(msg.size() >= trailer_size, "Truncated metadata");
    std::size_t const offset = msg.size() - trailer_size;
    auto const* p = msg.data() + offset;
    Trailer ret{};
    std::memcpy(&ret.message_id, p, sizeof(std::uint64_t));
    p += sizeof(std::uint64_t);
    std::memcpy(&ret.payload_size, p, sizeof(std::uint64_t));
    p += sizeof(std::uint64_t);
    std::memcpy(&ret.transport, p, sizeof(std::uint8_t));
    p += sizeof(std::uint8_t);
    std::memcpy(&ret.input, p, sizeof(std::uint8_t));
    msg.resize(offset);
    return ret;
}

/// @brief The memory types @p transport takes as input, in decreasing preference.
std::vector<MemoryType> inputs_of(Transport const& transport) {
    std::vector<MemoryType> ret;
    for (MemoryType type : MEMORY_TYPES) {
        if (std::ranges::any_of(transport.memory_type_pairs(), [&](auto const& pair) {
                return pair.first == type;
            }))
        {
            ret.push_back(type);
        }
    }
    return ret;
}

/// @brief The memory types @p transport can write a payload sent in @p input into, in
/// decreasing preference.
std::vector<MemoryType> outputs_of(Transport const& transport, MemoryType input) {
    std::vector<MemoryType> ret;
    for (MemoryType type : MEMORY_TYPES) {
        if (contains(transport.memory_type_pairs(), MemoryTypePair{input, type})) {
            ret.push_back(type);
        }
    }
    return ret;
}

/**
 * @brief Allocate a staging buffer in one of @p accepted.
 *
 * Reserves memory like `BufferResource::ensure_memory_type()`: the least preferred
 * memory type that fits, and otherwise, with @p mode `AllocationMode::MUST_SUCCEED`,
 * overbooks the least preferred one.
 *
 * @return The buffer, or `nullptr` if nothing fits and @p mode is
 * `AllocationMode::MAY_FAIL`.
 * @throws rapidsmpf::reservation_error If nothing fits, @p mode is
 * `AllocationMode::MUST_SUCCEED` and overbooking is not allowed.
 */
std::unique_ptr<Buffer> allocate_staging(
    BufferResource* br,
    std::size_t size,
    std::span<MemoryType const> accepted,
    MetadataPayloadExchange::AllocationMode mode
) {
    RAPIDSMPF_EXPECTS(!accepted.empty(), "no memory type to stage in");
    auto res = br->try_reserve(size, accepted | std::views::reverse);
    if (!res.has_value()) {
        if (mode == MetadataPayloadExchange::AllocationMode::MAY_FAIL) {
            return nullptr;
        }
        RAPIDSMPF_EXPECTS(
            br->allow_overbooking_by_default() == AllowOverbooking::YES,
            "cannot reserve memory for a staging buffer and overbooking is not allowed",
            rapidsmpf::reservation_error
        );
        res = br->reserve(accepted.back(), size, AllowOverbooking::YES).first;
    }
    return br->make_buffer(br->stream_pool()->get_stream(), std::move(*res));
}

/// @brief Copy @p size bytes of @p src into @p dst and wait for the copy to finish.
void staging_copy(
    std::shared_ptr<Statistics> const& statistics,
    Buffer& dst,
    Buffer const& src,
    std::size_t size
) {
    buffer_copy(statistics, dst, src, size);
    dst.stream().sync();
}

}  // namespace

RoutedMetadataPayloadExchange::RoutedMetadataPayloadExchange(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    ReceiveBufferPolicy receive_buffer_policy,
    Duration allocation_timeout,
    BufferResource* br
)
    : comm_{std::move(comm)},
      metadata_tag_{op_id, 0},
      receive_buffer_policy_{std::move(receive_buffer_policy)},
      allocation_timeout_{allocation_timeout},
      br_{br} {
    RAPIDSMPF_EXPECTS(br_ != nullptr, "the buffer resource pointer cannot be NULL");
    RAPIDSMPF_EXPECTS(
        receive_buffer_policy_.allocate != nullptr,
        "the receive buffer allocator cannot be empty",
        std::invalid_argument
    );
    for (Rank peer : peers) {
        RAPIDSMPF_EXPECTS(
            peer >= 0 && peer < comm_->nranks(),
            "peer is not a valid rank",
            std::out_of_range
        );
        RAPIDSMPF_EXPECTS(
            peer != comm_->rank(),
            "peers cannot include the calling rank",
            std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            peers_.try_emplace(peer).second,
            "peers cannot contain duplicates",
            std::invalid_argument
        );
    }
    statistics_ = br_->statistics();

    transports_.push_back(std::make_unique<TagTransport>(comm_, Tag{op_id, 1}));

    // Payloads no transport takes are staged, so every memory type is sendable.
    sendable_memory_types_.assign(MEMORY_TYPES.begin(), MEMORY_TYPES.end());
}

RoutedMetadataPayloadExchange::~RoutedMetadataPayloadExchange() noexcept {
    if (finished_ && is_idle()) {
        return;
    }
    try {
        comm_->logger()->warn(
            "destroying a RoutedMetadataPayloadExchange that is not finished and idle (",
            finished_ ? "finished" : "not finished",
            ", metadata sends in flight: ",
            metadata_sends_.size(),
            ", payload transfers in flight: ",
            std::ranges::all_of(transports_, [](auto const& t) { return t->is_idle(); })
                ? "no"
                : "yes",
            ", uncollected received messages: ",
            received_messages_.size(),
            ", unreleased sent messages: ",
            sent_messages_.size(),
            ")"
        );
    } catch (...) {
        // Ignore logging failures.
    }
}

std::span<MemoryType const> RoutedMetadataPayloadExchange::sendable_memory_types(
    [[maybe_unused]] Rank dst
) const {
    return sendable_memory_types_;
}

std::uint8_t RoutedMetadataPayloadExchange::select_transport(MemoryType input) const {
    for (std::size_t i = 0; i < transports_.size(); ++i) {
        if (contains(inputs_of(*transports_[i]), input)) {
            return safe_cast<std::uint8_t>(i);
        }
    }
    // No transport takes `input`, so the payload is staged for the preferred transport.
    return 0;
}

void RoutedMetadataPayloadExchange::send(std::unique_ptr<Message> message) {
    std::vector<std::unique_ptr<Message>> messages;
    messages.push_back(std::move(message));
    send(std::move(messages));
}

void RoutedMetadataPayloadExchange::send(
    std::vector<std::unique_ptr<Message>>&& messages
) {
    auto& log = *comm_->logger();
    auto const t0 = Clock::now();

    RAPIDSMPF_EXPECTS(!finished_, "send() called after finish()");

    for (auto const& message : messages) {
        auto const dst = message->peer_rank();
        RAPIDSMPF_EXPECTS(
            peers_.contains(dst), "the destination is not a peer", std::invalid_argument
        );
        RAPIDSMPF_EXPECTS(
            message->data() == nullptr
                || contains(sendable_memory_types(dst), message->data()->mem_type()),
            "the payload's memory type is not sendable to its destination",
            std::invalid_argument
        );
    }

    for (auto&& message : messages) {
        auto const dst = message->peer_rank();
        std::size_t const payload_size =
            (message->data() != nullptr) ? message->data()->size : 0;
        bool const retain = message->after_send() == AfterSend::RETAIN;

        // The payload to hand to the transport. If the transport doesn't take the
        // payload's memory type, it is a staged copy, and a retained message keeps the
        // original payload.
        std::unique_ptr<Buffer> payload;
        std::uint8_t transport = 0;
        if (payload_size > 0) {
            transport = select_transport(message->data()->mem_type());
            auto const inputs = inputs_of(*transports_[transport]);
            if (contains(inputs, message->data()->mem_type())) {
                payload = message->release_data();
            } else {
                payload = allocate_staging(
                    br_, payload_size, inputs, AllocationMode::MUST_SUCCEED
                );
                staging_copy(statistics_, *payload, *message->data(), payload_size);
                statistics_->add_bytes_stat(
                    "metadata-payload-exchange-staged-sends", payload_size
                );
                if (!retain) {
                    std::ignore = message->release_data();
                }
            }
        }
        MemoryType const input =
            payload != nullptr ? payload->mem_type() : MemoryType::HOST;

        auto& state = peers_.at(dst);
        state.messages_sent++;

        // Format: [rank (32 bits)][sequence (32 bits)]
        TransferID const id =
            (safe_cast<std::uint64_t>(comm_->rank()) << 32) | next_message_id_++;

        log.trace("send metadata to ", dst, " (message_id=", id, ")");

        // A retained message keeps its metadata, so it is copied. Otherwise, it is
        // released to avoid the copy.
        metadata_sends_.push_back(comm_->send(
            append_trailer(
                retain ? message->metadata() : message->release_metadata(),
                {.message_id = id,
                 .payload_size = payload_size,
                 .transport = transport,
                 .input = static_cast<std::uint8_t>(input)}
            ),
            dst,
            metadata_tag_
        ));

        // Send the payload right after the metadata.
        if (payload_size > 0) {
            if (retain) {
                retained_payloads_.emplace(id, nullptr);
            }
            transports_[transport]->send(dst, id, std::move(payload));
        }
        if (retain) {
            state.retained.push_back(
                {.message = std::move(message), .id = id, .has_payload = payload_size > 0}
            );
        }
    }

    statistics_->add_duration_stat(
        "metadata-payload-exchange-send-messages", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::progress() {
    auto const t0 = Clock::now();

    receive_metadata();
    start_payload_receives();
    progress_transports();
    deliver_received();
    if (!metadata_sends_.empty()) {
        std::ignore = comm_->test_some(metadata_sends_);
    }
    release_retained();

    statistics_->add_duration_stat(
        "metadata-payload-exchange-progress", Clock::now() - t0
    );
}

std::vector<std::unique_ptr<RoutedMetadataPayloadExchange::Message>>
RoutedMetadataPayloadExchange::recv() {
    return std::move(received_messages_);
}

std::vector<std::unique_ptr<RoutedMetadataPayloadExchange::Message>>
RoutedMetadataPayloadExchange::release_sent() {
    return std::move(sent_messages_);
}

void RoutedMetadataPayloadExchange::finish() {
    if (finished_) {
        return;
    }
    finished_ = true;

    // Send a termination marker to every peer, with the number of messages sent to it
    // in place of the payload size, so the peer knows when it has received them all.
    for (auto const& [peer, state] : peers_) {
        metadata_sends_.push_back(comm_->send(
            append_trailer(
                {},
                {.message_id = termination_sentinel,
                 .payload_size = state.messages_sent,
                 .transport = 0,
                 .input = 0}
            ),
            peer,
            metadata_tag_
        ));
    }
}

bool RoutedMetadataPayloadExchange::is_finished() const {
    return finished_;
}

bool RoutedMetadataPayloadExchange::is_idle() const {
    if (!metadata_sends_.empty() || !received_messages_.empty() || !sent_messages_.empty()
        || !std::ranges::all_of(transports_, [](auto const& t) { return t->is_idle(); }))
    {
        return false;
    }
    // After finish(), also require all peers to have sent their termination markers
    // and all their messages to have been received.
    return std::ranges::all_of(peers_, [&](auto const& peer) {
        return peer.second.io_idle() && (!finished_ || peer.second.received_all());
    });
}

void RoutedMetadataPayloadExchange::receive_metadata() {
    auto& log = *comm_->logger();
    auto const t0 = Clock::now();

    // Use per-peer recv_from to avoid consuming messages belonging to a future
    // collective on the same tag (see rapidsai/rapidsmpf#927).
    for (auto& [peer, state] : peers_) {
        if (state.received_all()) {
            continue;
        }
        while (true) {
            auto msg = comm_->recv_from(peer, metadata_tag_);
            if (!msg) {
                break;
            }
            Trailer const trailer = pop_trailer(*msg);

            if (trailer.message_id == termination_sentinel) {
                state.messages_expected = trailer.payload_size;
                state.terminated = true;
                log.trace(
                    "recv termination from ",
                    peer,
                    " (expected_messages=",
                    trailer.payload_size,
                    ")"
                );
                break;
            }
            RAPIDSMPF_EXPECTS(
                trailer.payload_size == 0
                    || (trailer.transport < transports_.size()
                        && trailer.input < MEMORY_TYPES.size()),
                "corrupt metadata trailer"
            );
            state.messages_received++;
            log.trace("recv_from ", peer, " (message_id=", trailer.message_id, ")");

            auto& incoming = state.incoming.emplace_back(
                Incoming{
                    .message = std::make_unique<Message>(peer, std::move(*msg), nullptr),
                    .id = trailer.message_id,
                    .payload_size = trailer.payload_size,
                    .transport = trailer.transport,
                    .input = static_cast<MemoryType>(trailer.input),
                    .arrival = next_arrival_++,
                }
            );
            if (trailer.payload_size > 0) {
                // Buffers are allocated in message order per peer, so only try to
                // allocate when no earlier message from this peer is still waiting.
                state.num_awaiting_buffer++;
                total_awaiting_buffer_++;
                if (state.num_awaiting_buffer == 1) {
                    std::ignore =
                        try_attach_receive_buffer(incoming, AllocationMode::MAY_FAIL);
                }
                if (incoming.is_awaiting_buffer() && !allocation_stall_start_.has_value())
                {
                    allocation_stall_start_ = Clock::now();
                }
            }
        }
    }

    statistics_->add_duration_stat(
        "metadata-payload-exchange-receive-metadata", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::start_payload_receives() {
    auto const t0 = Clock::now();

    force_allocation_progress_if_stalled();

    for (auto& [src, state] : peers_) {
        auto& incoming = state.incoming;
        while (!incoming.empty()) {
            auto& msg = incoming.front();
            if (msg.payload_size == 0) {
                // A message without payload is delivered once no earlier message from
                // the same peer is still waiting for its payload.
                if (!state.in_transit.empty()) {
                    break;
                }
                received_messages_.push_back(std::move(msg.message));
                incoming.pop_front();
                continue;
            }
            // Allocate the buffer if the message still waits for one. If that fails,
            // retry on a later call.
            if (msg.is_awaiting_buffer()
                && !try_attach_receive_buffer(msg, AllocationMode::MAY_FAIL))
            {
                break;
            }
            // The receive buffer must be ready before the transport writes to it.
            if (!msg.message->data()->is_latest_write_done()) {
                break;
            }
            transports_[msg.transport]->recv(src, msg.id, msg.message->release_data());
            state.in_transit.push_back(std::move(msg));
            incoming.pop_front();
            // Start at most one payload receive per peer and call.
            break;
        }
    }

    statistics_->add_duration_stat(
        "metadata-payload-exchange-setup-data-receives", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::progress_transports() {
    for (auto& transport : transports_) {
        auto completed = transport->progress();
        for (auto& [id, buffer] : completed.received) {
            RAPIDSMPF_EXPECTS(
                received_payloads_.emplace(id, std::move(buffer)).second,
                "payload received twice"
            );
        }
        for (auto& [id, buffer] : completed.sent) {
            // The payloads of messages sent with `AfterSend::DISCARD` are freed here.
            if (auto it = retained_payloads_.find(id); it != retained_payloads_.end()) {
                it->second = std::move(buffer);
            }
        }
    }
}

void RoutedMetadataPayloadExchange::deliver_received() {
    auto const t0 = Clock::now();

    // Deliver in order per peer, stopping at the first message without its payload.
    for (auto& [src, state] : peers_) {
        auto& in_transit = state.in_transit;
        while (!in_transit.empty() && !received_payloads_.empty()) {
            auto& msg = in_transit.front();
            auto node = received_payloads_.extract(msg.id);
            if (node.empty()) {
                break;
            }
            auto payload = std::move(node.mapped());
            if (msg.staged_into != nullptr) {
                staging_copy(statistics_, *msg.staged_into, *payload, msg.payload_size);
                statistics_->add_bytes_stat(
                    "metadata-payload-exchange-staged-receives", msg.payload_size
                );
                payload = std::move(msg.staged_into);
            }
            if (msg.forced_allocation
                && receive_buffer_policy_.on_forced_receive != nullptr)
            {
                payload =
                    receive_buffer_policy_.on_forced_receive(br_, std::move(payload));
                RAPIDSMPF_EXPECTS(
                    payload != nullptr,
                    "on_forced_receive returned nullptr",
                    std::logic_error
                );
            }
            msg.message->set_data(std::move(payload));
            received_messages_.push_back(std::move(msg.message));
            in_transit.pop_front();
        }
    }

    statistics_->add_duration_stat(
        "metadata-payload-exchange-complete-data-transfers", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::release_retained() {
    for (auto& [_, state] : peers_) {
        auto& retained = state.retained;
        // Release messages in send order, stopping at the first incomplete send.
        while (!retained.empty()) {
            auto& r = retained.front();
            if (r.has_payload) {
                auto it = retained_payloads_.find(r.id);
                if (it->second == nullptr) {
                    break;
                }
                // A staged payload was a copy, and the message kept the original.
                if (r.message->data() == nullptr) {
                    r.message->set_data(std::move(it->second));
                }
                retained_payloads_.erase(it);
            }
            sent_messages_.push_back(std::move(r.message));
            retained.pop_front();
        }
    }
}

bool RoutedMetadataPayloadExchange::try_attach_receive_buffer(
    Incoming& incoming, AllocationMode mode
) {
    RAPIDSMPF_EXPECTS(
        incoming.is_awaiting_buffer(), "message is not waiting for a buffer"
    );
    auto buffer = receive_buffer_policy_.allocate(br_, incoming.payload_size, mode);
    if (buffer == nullptr) {
        RAPIDSMPF_EXPECTS(
            mode == AllocationMode::MAY_FAIL,
            "receive buffer allocator returned nullptr although it must succeed",
            std::runtime_error
        );
        return false;
    }
    // If the transport can't write into the allocated buffer, receive into a staging
    // buffer and copy it into the allocated buffer once the payload has arrived.
    // With `AllocationMode::MAY_FAIL`, a staging buffer that doesn't fit fails the
    // whole allocation, so it is retried later.
    auto const outputs = outputs_of(*transports_[incoming.transport], incoming.input);
    if (!contains(outputs, buffer->mem_type())) {
        auto staging = allocate_staging(br_, incoming.payload_size, outputs, mode);
        if (staging == nullptr) {
            return false;
        }
        incoming.staged_into = std::move(buffer);
        buffer = std::move(staging);
    }
    incoming.message->set_data(std::move(buffer));

    peers_.at(incoming.message->peer_rank()).num_awaiting_buffer--;
    total_awaiting_buffer_--;

    // An allocation succeeded, so restart the stall period if messages still wait.
    if (total_awaiting_buffer_ > 0) {
        allocation_stall_start_ = Clock::now();
    } else {
        allocation_stall_start_.reset();
    }
    return true;
}

void RoutedMetadataPayloadExchange::force_allocation_progress_if_stalled() {
    if (!allocation_stall_start_.has_value()
        || Clock::now() - *allocation_stall_start_ < allocation_timeout_)
    {
        return;
    }
    // Find the oldest message waiting for a buffer. Per peer, that is the first
    // waiting message, since buffers are allocated in message order.
    Incoming* oldest = nullptr;
    for (auto& [_, state] : peers_) {
        auto it = std::ranges::find_if(state.incoming, &Incoming::is_awaiting_buffer);
        if (it != state.incoming.end()
            && (oldest == nullptr || it->arrival < oldest->arrival))
        {
            oldest = &*it;
        }
    }
    RAPIDSMPF_EXPECTS(oldest != nullptr, "no message is waiting for a buffer");
    // The oldest message may not have been tried since the last allocation succeeded,
    // for example when it waited behind an earlier message from the same peer. Only
    // force it if a normal allocation fails.
    if (try_attach_receive_buffer(*oldest, AllocationMode::MAY_FAIL)) {
        return;
    }
    std::ignore = try_attach_receive_buffer(*oldest, AllocationMode::MUST_SUCCEED);
    statistics_->add_stat("metadata-payload-exchange-forced-allocations", 1);
    oldest->forced_allocation = true;
}

}  // namespace rapidsmpf::communicator
