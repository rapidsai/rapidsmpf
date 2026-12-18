/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <chrono>
#include <cstring>
#include <future>
#include <ranges>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/routed.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/utils/misc.hpp>

#include "routes/tag_route.hpp"

namespace rapidsmpf::communicator {

namespace {

/// Sentinel message ID that marks a termination marker.
constexpr std::uint64_t termination_sentinel = UINT64_MAX;

/// The trailer appended to the metadata of every message.
struct Trailer {
    std::uint64_t message_id;  ///< The message ID, or `termination_sentinel`.
    /// The payload size, or the number of messages sent for a termination marker.
    std::uint64_t payload_size;
    std::uint8_t route;  ///< The index of the route of the payload.
    std::uint8_t input;  ///< The memory type the payload is sent in.
};

/// Size of the serialized trailer.
constexpr std::size_t trailer_size =
    sizeof(std::uint64_t) + sizeof(std::uint64_t) + 2 * sizeof(std::uint8_t);

/**
 * @brief Append the trailer to the metadata of a message.
 *
 * Format: [metadata][message_id (8 bytes)][payload_size (8 bytes)][route (1 byte)]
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
    std::memcpy(p, &trailer.route, sizeof(std::uint8_t));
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
    std::memcpy(&ret.route, p, sizeof(std::uint8_t));
    p += sizeof(std::uint8_t);
    std::memcpy(&ret.input, p, sizeof(std::uint8_t));
    msg.resize(offset);
    return ret;
}

/// @brief Check if @p f is ready, without blocking.
bool is_ready(std::shared_future<void> const& f) {
    return f.wait_for(std::chrono::seconds{0}) == std::future_status::ready;
}

/// @brief The memory types @p route takes as input, in decreasing preference.
std::vector<MemoryType> inputs_of(Route const& route) {
    std::vector<MemoryType> ret;
    for (MemoryType type : MEMORY_TYPES) {
        if (std::ranges::any_of(route.transfer_memory_types(), [&](auto const& t) {
                return t.input == type;
            }))
        {
            ret.push_back(type);
        }
    }
    return ret;
}

/// @brief The memory types @p route can write a payload sent in @p input into, in
/// decreasing preference.
std::vector<MemoryType> outputs_of(Route const& route, MemoryType input) {
    std::vector<MemoryType> ret;
    for (MemoryType type : MEMORY_TYPES) {
        if (contains(
                route.transfer_memory_types(),
                TransferMemoryTypes{.input = input, .output = type}
            ))
        {
            ret.push_back(type);
        }
    }
    return ret;
}

}  // namespace

RoutedMetadataPayloadExchange::RoutedMetadataPayloadExchange(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    std::vector<Rank> peers,
    ReceiveBufferPolicy receive_buffer_policy,
    Duration allocation_timeout,
    BufferResource* br,
    ReservationContext reservation_context
)
    : comm_{std::move(comm)},
      metadata_tag_{op_id, 0},
      receive_buffer_policy_{std::move(receive_buffer_policy)},
      allocation_timeout_{allocation_timeout},
      br_{br},
      reservation_context_{reservation_context} {
    static_assert(std::is_same_v<TransferID, Route::TransferID>);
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

    routes_.push_back(std::make_unique<TagRoute>(comm_, Tag{op_id, 1}));
}

RoutedMetadataPayloadExchange::~RoutedMetadataPayloadExchange() noexcept {
    // Staging copies in flight use buffers owned by this exchange.
    for (auto& [_, state] : peers_) {
        for (auto& out : state.outgoing) {
            if (out.staging.valid()) {
                out.staging.wait();
            }
        }
        for (auto& in : state.in_transit) {
            if (in.staging.valid()) {
                in.staging.wait();
            }
        }
    }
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
            std::ranges::all_of(routes_, [](auto const& t) { return t->is_idle(); })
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
    // Payloads no route takes are staged, so every memory type is sendable.
    return MEMORY_TYPES;
}

std::uint8_t RoutedMetadataPayloadExchange::select_route(MemoryType input) const {
    for (std::size_t i = 0; i < routes_.size(); ++i) {
        if (contains(inputs_of(*routes_[i]), input)) {
            return safe_cast<std::uint8_t>(i);
        }
    }
    // No route takes `input`, so the payload is staged for the preferred route.
    return 0;
}

std::unique_ptr<Buffer> RoutedMetadataPayloadExchange::allocate_staging(
    std::size_t size,
    std::span<MemoryType const> accepted,
    AllocationMode mode,
    SpillManager::HeadroomRequester& requester
) {
    RAPIDSMPF_EXPECTS(!accepted.empty(), "no memory type to stage in");
    // Both the reservation and the headroom request start at the least preferred type.
    auto res =
        br_->try_reserve(size, accepted | std::views::reverse, reservation_context_);
    if (!res.has_value()) {
        if (mode == AllocationMode::MAY_FAIL) {
            std::vector<MemoryType> const least_preferred_first(
                accepted.rbegin(), accepted.rend()
            );
            std::ignore = requester.request(
                br_->spill_manager(),
                safe_cast<std::int64_t>(size),
                least_preferred_first,
                reservation_context_
            );
            return nullptr;
        }
        RAPIDSMPF_EXPECTS(
            br_->allow_overbooking_by_default() == AllowOverbooking::YES,
            "cannot reserve memory for a staging buffer and overbooking is not allowed",
            rapidsmpf::reservation_error
        );
        res = br_->reserve(
                     accepted.back(), size, AllowOverbooking::YES, reservation_context_
        )
                  .first;
    }
    requester.reset();
    return br_->make_buffer(br_->stream_pool()->get_stream(), std::move(*res));
}

std::shared_future<void> RoutedMetadataPayloadExchange::submit_staging_copy(
    Buffer& dst, Buffer const& src, std::size_t size
) {
    return br_->copy_worker()
        .submit([statistics = statistics_, &dst, &src, size] {
            auto const t0 = Clock::now();
            buffer_copy(statistics, dst, src, size);
            dst.stream().sync();
            statistics->add_duration_stat(
                "metadata-payload-exchange-staging-copies", Clock::now() - t0
            );
        })
        .share();
}

void RoutedMetadataPayloadExchange::send(std::unique_ptr<Message> message) {
    std::vector<std::unique_ptr<Message>> messages;
    messages.push_back(std::move(message));
    send(std::move(messages));
}

void RoutedMetadataPayloadExchange::send(
    std::vector<std::unique_ptr<Message>>&& messages
) {
    auto const t0 = Clock::now();

    RAPIDSMPF_EXPECTS(!finished_, "send() called after finish()");
    // The sequence of a transfer ID is 32 bits, see `TransferID`.
    constexpr std::uint64_t max_messages = std::uint64_t{1} << 32;
    RAPIDSMPF_EXPECTS(
        messages.size() <= max_messages - next_message_id_,
        "the exchange has sent too many messages",
        std::overflow_error
    );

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
        Outgoing out{
            .message = std::move(message),
            // Format: [rank (32 bits)][sequence (32 bits)]
            .id = (safe_cast<std::uint64_t>(comm_->rank()) << 32) | next_message_id_++,
        };
        out.payload_size =
            (out.message->data() != nullptr) ? out.message->data()->size : 0;
        if (out.payload_size > 0) {
            auto const input = out.message->data()->mem_type();
            out.route = select_route(input);
            out.needs_staging = !contains(inputs_of(*routes_[out.route]), input);
            total_awaiting_staging_ += static_cast<std::size_t>(out.needs_staging);
        }
        auto& state = peers_.at(dst);
        state.messages_sent++;
        // Send right away when possible, so messages are sent in the order given.
        if (state.outgoing.empty() && !out.needs_staging) {
            send_outgoing(dst, out);
        } else {
            state.outgoing.push_back(std::move(out));
        }
    }
    start_sends();

    statistics_->add_duration_stat(
        "metadata-payload-exchange-send-messages", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::start_sends() {
    for (auto& [dst, state] : peers_) {
        auto& outgoing = state.outgoing;
        while (!outgoing.empty()) {
            auto& out = outgoing.front();
            if (out.needs_staging) {
                // Allocate the staging buffer and start the copy, then wait for it.
                // Later messages to the peer wait behind it.
                if (out.is_awaiting_staging_buffer()
                    && !try_attach_staging_buffer(out, AllocationMode::MAY_FAIL))
                {
                    if (!staging_stall_start_.has_value()) {
                        staging_stall_start_ = Clock::now();
                    }
                    break;
                }
                if (!is_ready(out.staging)) {
                    break;
                }
                out.staging.get();
            }
            // Pop before sending, so a send that throws is never retried.
            auto next = std::move(out);
            outgoing.pop_front();
            send_outgoing(dst, next);
        }
    }
}

bool RoutedMetadataPayloadExchange::try_attach_staging_buffer(
    Outgoing& out, AllocationMode mode
) {
    RAPIDSMPF_EXPECTS(
        out.is_awaiting_staging_buffer(), "message is not waiting for a staging buffer"
    );
    auto staged = allocate_staging(
        out.payload_size, inputs_of(*routes_[out.route]), mode, send_headroom_
    );
    if (staged == nullptr) {
        return false;
    }
    // Attach the staging buffer only once the copy is submitted, so a failed submit
    // leaves the message waiting for a staging buffer.
    out.staging = submit_staging_copy(*staged, *out.message->data(), out.payload_size);
    out.staged = std::move(staged);
    statistics_->add_bytes_stat(
        "metadata-payload-exchange-staging-sends", out.payload_size
    );

    total_awaiting_staging_--;
    // An allocation succeeded, so restart the stall period if messages still wait.
    if (total_awaiting_staging_ > 0) {
        staging_stall_start_ = Clock::now();
    } else {
        staging_stall_start_.reset();
    }
    return true;
}

void RoutedMetadataPayloadExchange::force_staging_progress_if_stalled() {
    if (!staging_stall_start_.has_value()
        || Clock::now() - *staging_stall_start_ < allocation_timeout_)
    {
        return;
    }
    // Find the oldest message waiting for a staging buffer. Only the first message to
    // each peer is tried, and it is the oldest of that peer.
    Outgoing* oldest = nullptr;
    for (auto& [_, state] : peers_) {
        if (!state.outgoing.empty() && state.outgoing.front().is_awaiting_staging_buffer()
            && (oldest == nullptr || state.outgoing.front().id < oldest->id))
        {
            oldest = &state.outgoing.front();
        }
    }
    if (oldest == nullptr) {
        // The waiting messages are behind other messages, which are not stalled.
        staging_stall_start_.reset();
        return;
    }
    if (try_attach_staging_buffer(*oldest, AllocationMode::MAY_FAIL)) {
        return;
    }
    std::ignore = try_attach_staging_buffer(*oldest, AllocationMode::MUST_SUCCEED);
    comm_->logger()->debug("forced a staging buffer (message_id=", oldest->id, ")");
}

void RoutedMetadataPayloadExchange::send_outgoing(Rank dst, Outgoing& out) {
    auto& log = *comm_->logger();
    bool const retain = out.message->after_send() == AfterSend::RETAIN;

    // The payload to hand to the route. A staged payload is a copy, and a retained
    // message keeps the original payload.
    std::unique_ptr<Buffer> payload;
    if (out.needs_staging) {
        payload = std::move(out.staged);
        if (!retain) {
            std::ignore = out.message->release_data();
        }
    } else if (out.payload_size > 0) {
        payload = out.message->release_data();
    }
    MemoryType const input = payload != nullptr ? payload->mem_type() : MemoryType::HOST;

    log.trace("send metadata to ", dst, " (message_id=", out.id, ")");

    // A retained message keeps its metadata, so it is copied. Otherwise, it is
    // released to avoid the copy.
    metadata_sends_.push_back(comm_->send(
        append_trailer(
            retain ? out.message->metadata() : out.message->release_metadata(),
            {.message_id = out.id,
             .payload_size = out.payload_size,
             .route = out.route,
             .input = static_cast<std::uint8_t>(input)}
        ),
        dst,
        metadata_tag_
    ));

    // Send the payload right after the metadata.
    if (out.payload_size > 0) {
        if (retain) {
            retained_payloads_.emplace(out.id, nullptr);
        }
        // Send the whole payload as a single chunk, with index 0.
        routes_[out.route]->send(
            dst, {.id = out.id, .chunk = 0}, std::move(payload), out.payload_size
        );
    }
    if (retain) {
        peers_.at(dst).retained.push_back(
            {.message = std::move(out.message),
             .id = out.id,
             .has_payload = out.payload_size > 0}
        );
    }
}

void RoutedMetadataPayloadExchange::progress() {
    auto const t0 = Clock::now();

    // Test the metadata sends first, so they are still observed when a later step
    // throws.
    if (!metadata_sends_.empty()) {
        std::ignore = comm_->test_some(metadata_sends_);
    }
    force_staging_progress_if_stalled();
    start_sends();
    receive_metadata();
    start_payload_receives();
    progress_routes();
    deliver_received();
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
                 .route = 0,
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
        || !std::ranges::all_of(routes_, [](auto const& t) { return t->is_idle(); }))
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
    // A termination marker can arrive before the staged messages it counts, so stop at
    // the counted messages, not at the marker. Later messages on the tag belong to the
    // peer's next collective.
    for (auto& [peer, state] : peers_) {
        while (!state.received_all()) {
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
                    || (trailer.route < routes_.size()
                        && trailer.input < MEMORY_TYPES.size()
                        && contains(
                            inputs_of(*routes_[trailer.route]),
                            static_cast<MemoryType>(trailer.input)
                        )),
                "corrupt metadata trailer"
            );
            state.messages_received++;
            log.trace("recv_from ", peer, " (message_id=", trailer.message_id, ")");

            auto& incoming = state.incoming.emplace_back(
                Incoming{
                    .message = std::make_unique<Message>(peer, std::move(*msg), nullptr),
                    .id = trailer.message_id,
                    .payload_size = trailer.payload_size,
                    .route = trailer.route,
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
            // The receive buffer must be ready before the route writes to it.
            if (!msg.message->data()->is_latest_write_done()) {
                break;
            }
            // Receive the whole payload as a single chunk, with index 0.
            routes_[msg.route]->recv(
                src,
                {.id = msg.id, .chunk = 0},
                msg.message->release_data(),
                msg.payload_size
            );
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

void RoutedMetadataPayloadExchange::progress_routes() {
    auto const t0 = Clock::now();
    for (auto& route : routes_) {
        auto completed = route->progress();
        for (auto& [chunk_key, buffer] : completed.received) {
            RAPIDSMPF_EXPECTS(buffer != nullptr, "a route received a null payload");
            // Payloads move whole, as chunk 0.
            RAPIDSMPF_EXPECTS(chunk_key.chunk == 0, "a route received an unknown chunk");
            RAPIDSMPF_EXPECTS(
                received_payloads_.emplace(chunk_key.id, std::move(buffer)).second,
                "payload received twice"
            );
        }
        for (auto& [chunk_key, buffer] : completed.sent) {
            // A null buffer would mark the send as still in flight.
            RAPIDSMPF_EXPECTS(buffer != nullptr, "a route returned a null sent payload");
            RAPIDSMPF_EXPECTS(chunk_key.chunk == 0, "a route sent an unknown chunk");
            // The payloads of messages sent with `AfterSend::DISCARD` are freed here.
            if (auto it = retained_payloads_.find(chunk_key.id);
                it != retained_payloads_.end())
            {
                it->second = std::move(buffer);
            }
        }
    }
    statistics_->add_duration_stat(
        "metadata-payload-exchange-complete-data-transfers", Clock::now() - t0
    );
}

void RoutedMetadataPayloadExchange::deliver_received() {
    auto const t0 = Clock::now();

    // Deliver in order per peer, stopping at the first message without its payload.
    for (auto& [src, state] : peers_) {
        auto& in_transit = state.in_transit;
        while (!in_transit.empty()) {
            auto& msg = in_transit.front();
            if (msg.arrived == nullptr) {
                auto node = received_payloads_.extract(msg.id);
                if (node.empty()) {
                    break;
                }
                msg.arrived = std::move(node.mapped());
                // The payload was received into a staging buffer, so copy it into the
                // allocated receive buffer.
                if (msg.staged_into != nullptr) {
                    msg.staging = submit_staging_copy(
                        *msg.staged_into, *msg.arrived, msg.payload_size
                    );
                    statistics_->add_bytes_stat(
                        "metadata-payload-exchange-staging-receives", msg.payload_size
                    );
                }
            }
            std::unique_ptr<Buffer> payload;
            if (msg.staged_into != nullptr) {
                if (!is_ready(msg.staging)) {
                    break;
                }
                msg.staging.get();
                msg.arrived.reset();
                payload = std::move(msg.staged_into);
            } else {
                payload = std::move(msg.arrived);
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
                RAPIDSMPF_EXPECTS(
                    it != retained_payloads_.end(), "retained payload not found"
                );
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
    // A buffer allocated by an earlier call, which then failed to get a staging buffer.
    auto buffer = std::move(incoming.staged_into);
    if (buffer == nullptr) {
        buffer = receive_buffer_policy_.allocate(br_, incoming.payload_size, mode);
        if (buffer == nullptr) {
            RAPIDSMPF_EXPECTS(
                mode == AllocationMode::MAY_FAIL,
                "receive buffer allocator returned nullptr although it must succeed",
                std::runtime_error
            );
            return false;
        }
    }
    // If the route can't write into the allocated buffer, receive into a staging
    // buffer and copy it into the allocated buffer once the payload has arrived.
    // With `AllocationMode::MAY_FAIL`, the staging buffer may not fit. Then the
    // allocated buffer is kept and only the staging buffer is retried later.
    auto const outputs = outputs_of(*routes_[incoming.route], incoming.input);
    if (!contains(outputs, buffer->mem_type())) {
        auto staging =
            allocate_staging(incoming.payload_size, outputs, mode, receive_headroom_);
        if (staging == nullptr) {
            incoming.staged_into = std::move(buffer);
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
    // A receive buffer kept from an earlier call wasn't forced, only its staging buffer.
    bool const forces_receive_buffer = oldest->staged_into == nullptr;
    std::ignore = try_attach_receive_buffer(*oldest, AllocationMode::MUST_SUCCEED);
    statistics_->add_stat("metadata-payload-exchange-forced-allocations", 1);
    oldest->forced_allocation = forces_receive_buffer;
}

}  // namespace rapidsmpf::communicator
