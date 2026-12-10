/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <vector>

#include <rapidsmpf/coll/allgather.hpp>
#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/tag.hpp>
#include <rapidsmpf/detail/progress_error.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/nvtx.hpp>
#include <rapidsmpf/progress_thread.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::coll {

void AllGather::insert(std::uint64_t sequence_number, PackedData&& packed_data) {
    progress_error_.rethrow_if_failed(mutex_);
    // With more than one rank, the data is sent, so it must be in a sendable memory type.
    if (comm_->nranks() > 1) {
        packed_data.data = br_->ensure_memory_type(
            std::move(packed_data.data),
            exchange_->sendable_memory_types(next_rank()),
            reservation_context_
        );
    }
    nlocal_insertions_.fetch_add(1, std::memory_order_relaxed);
    return insert(
        detail::Chunk::from_packed_data(
            sequence_number,
            comm_->rank(),
            detail::Chunk::INVALID_RANK,  // Destination is hard-coded in ring algorithm
            std::move(packed_data)
        )

    );
}

void AllGather::insert(std::unique_ptr<detail::Chunk> chunk) {
    RAPIDSMPF_EXPECTS(
        !locally_finished_.load(std::memory_order_acquire),
        "Can't insert after locally indicating finished"
    );
    RAPIDSMPF_EXPECTS(
        comm_->nranks() == 1
            || contains(
                exchange_->sendable_memory_types(next_rank()), chunk->memory_type()
            ),
        "the chunk's memory type is not sendable",
        std::logic_error
    );
    inserted_.insert(std::move(chunk));
}

void AllGather::insert_finished() {
    progress_error_.rethrow_if_failed(mutex_);
    inserted_.insert(
        detail::Chunk::from_empty(
            nlocal_insertions_.load(std::memory_order_acquire),
            comm_->rank(),
            detail::Chunk::INVALID_RANK
        )
    );
    locally_finished_.store(true, std::memory_order_release);
}

Rank AllGather::next_rank() const {
    return (comm_->rank() + 1) % comm_->nranks();
}

void AllGather::mark_finish(std::uint64_t expected_chunks) noexcept {
    // We must increment the extraction goalpost before decrementing the finish
    // counter so that we cannot, on another thread, observe a finish counter of zero
    // with chunks still to be received.
    extraction_goalpost_.fetch_add(expected_chunks, std::memory_order_acq_rel);
    finish_counter_.fetch_sub(1, std::memory_order_relaxed);
}

std::vector<PackedData> AllGather::wait_and_extract(
    AllGather::Ordered ordered, std::chrono::milliseconds timeout
) {
    wait(timeout);
    auto chunks = for_extraction_.extract();
    extraction_goalpost_.fetch_sub(chunks.size(), std::memory_order_acq_rel);
    std::vector<PackedData> result;
    result.reserve(chunks.size());
    if (ordered == AllGather::Ordered::YES) {
        std::ranges::sort(chunks, std::less{}, [](auto&& chunk) { return chunk->id(); });
    }
    std::ranges::transform(chunks, std::back_inserter(result), [](auto&& chunk) {
        return chunk->release();
    });
    return result;
}

void AllGather::wait(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    auto const ready = [&]() { return can_extract_ || progress_error_.has_error(lock); };
    if (timeout < std::chrono::milliseconds{0}) {
        cv_.wait(lock, ready);
    } else {
        RAPIDSMPF_EXPECTS(
            cv_.wait_for(lock, timeout, ready), "wait timeout reached", std::runtime_error
        );
    }
    progress_error_.rethrow_if_error(lock);
}

std::size_t AllGather::spill(
    std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
) {
    // Spill from ready post box then inserted postbox.
    // NB: the inserted postbox holds chunks waiting to be sent, so it must only
    // spill to sendable (addressable) memory types.
    std::size_t spilled = for_extraction_.spill(
        br_,
        amount,
        mem_type,
        preference_lt(mem_type, MEMORY_TYPES),
        recorder,
        reservation_context_
    );
    if (spilled < amount) {
        spilled += inserted_.spill(
            br_,
            amount - spilled,
            mem_type,
            preference_lt(mem_type, exchange_->sendable_memory_types(next_rank())),
            recorder,
            reservation_context_
        );
    }
    return spilled;
}

AllGather::~AllGather() noexcept {
    {
        // After a failure the caller may legitimately give up before
        // `insert_finished()`.
        std::lock_guard lock(mutex_);
        RAPIDSMPF_EXPECTS_FATAL(
            locally_finished_.load(std::memory_order_acquire)
                || progress_error_.has_error(lock),
            "Destroying allgather without `insert_finished()`"
        );
    }
    br_->spill_manager().remove_spill_function(spill_function_id_);
    comm_->progress_thread()->remove_function(function_id_);
}

AllGather::AllGather(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    BufferResource* br,
    std::function<void(void)>&& finished_callback,
    ReservationContext reservation_context
)
    : comm_{std::move(comm)},
      br_{br},
      reservation_context_{reservation_context},
      finished_callback_{std::move(finished_callback)} {
    RAPIDSMPF_EXPECTS(comm_ != nullptr, "the communicator pointer cannot be null");
    RAPIDSMPF_EXPECTS(br_ != nullptr, "the buffer resource pointer cannot be null");
    finish_counter_.store(comm_->nranks(), std::memory_order_relaxed);
    // The peers are the next and the previous rank in the ring.
    std::set<Rank> peers;
    if (comm_->nranks() > 1) {
        peers.insert((comm_->rank() + 1) % comm_->nranks());
        peers.insert((comm_->rank() + comm_->nranks() - 1) % comm_->nranks());
    }
    // Received chunks are forwarded, so forced receives are not moved to disk.
    exchange_ = std::make_unique<communicator::TagMetadataPayloadExchange>(
        comm_,
        op_id,
        std::vector<Rank>(peers.begin(), peers.end()),
        communicator::MetadataPayloadExchange::ReceiveBufferPolicy{
            .allocate = communicator::HeadroomRequestingAllocator{reservation_context}
        },
        br_->memory_reserve_timeout(),
        br_
    );
    spill_function_id_ = br_->spill_manager().add_spill_function(
        [this](
            std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
        ) -> std::size_t { return spill(amount, mem_type, recorder); },
        /* priority = */ 0
    );
    // Register the progress function last, so that nothing can fail after it is
    // registered. Otherwise, rolling back the constructor would have to remove it
    // again, and removing it hangs.
    try {
        function_id_ = comm_->progress_thread()->add_function(
            [this]() { return event_loop(); },
            [this](std::exception_ptr error) {
                progress_error_.report(
                    std::move(error),
                    mutex_,
                    cv_,
                    [this] { return can_extract_; },
                    finished_callback_,
                    *comm_->logger(),
                    "allgather"
                );
            }
        );
    } catch (...) {
        br_->spill_manager().remove_spill_function(spill_function_id_);
        throw;
    }
}

ProgressThread::ProgressState AllGather::event_loop() {
    RAPIDSMPF_NVTX_SCOPED_RANGE_VERBOSE("AllGather::event_loop");
    // Fail even without pending communication once the communicator is aborted.
    comm_->throw_if_aborted();
    /*
     * Data flow:
     * User inserts into inserted_
     * Send side:
     * 1. chunk inserted
     * 2. extract ready chunks
     * 3. for each ready chunk: send it to dst, retained by the exchange
     * 4. once the exchange releases it after the send, move the chunk to for_extraction_
     * 5. chunk is ready for extraction by user
     *
     * Receive side:
     * 1. receive chunk from src
     * 2. if chunk origin is destination (end-of-ring), move to for_extraction_
     * 3. otherwise insert chunk in inserted_ to forward it
     *
     * Finish chunks carry the number of insertions of their origin and are forwarded
     * around the ring as soon as they are received.
     *
     * Once this rank will send nothing more, it calls `finish()` on the exchange. The
     * exchange is then idle once all messages from both neighbours have been received,
     * which makes it safe to reuse `op_id` after `wait_and_extract()` returns.
     */
    Rank const dst = next_rank();
    auto const& statistics = comm_->progress_thread()->statistics();
    bool is_done{false};
    if (comm_->nranks() == 1) {
        // Note that we don't need to use extract_ready because there is no message
        // passing and our promise to the consumer is that extracted data chunks are valid
        // on their respective streams.
        for (auto&& chunk : inserted_.extract()) {
            if (chunk->is_finish()) {
                mark_finish(chunk->sequence());
            } else {
                for_extraction_.insert(std::move(chunk));
            }
        }
        is_done = received_all_data();
        // The exchange has no peers and is unused, but it must still be finished.
        if (is_done) {
            exchange_->finish();
        }
    } else {
        using Message = communicator::MetadataPayloadExchange::Message;
        // Send the chunks that are ready.
        auto ready_chunks = inserted_.extract_ready();
        std::vector<std::unique_ptr<Message>> messages;
        messages.reserve(ready_chunks.size());
        for (auto&& chunk : ready_chunks) {
            if (chunk->is_finish()) {
                // Finish chunk contains as sequence number the number
                // of insertions from that rank.
                messages.push_back(
                    std::make_unique<Message>(dst, std::move(*chunk->serialize()))
                );
                mark_finish(chunk->sequence());
            } else {
                if (chunk->data_size() > 0) {
                    statistics->add_bytes_stat(
                        "allgather-payload-send", chunk->data_size()
                    );
                }
                messages.push_back(
                    std::make_unique<Message>(
                        dst,
                        std::move(*chunk->serialize()),
                        chunk->release_data_buffer(),
                        communicator::MetadataPayloadExchange::AfterSend::RETAIN
                    )
                );
            }
        }
        if (!messages.empty()) {
            exchange_->send(std::move(messages));
        }
        exchange_->progress();

        // Sent chunks are part of the result, so they are rebuilt from the released
        // messages.
        for (auto&& msg : exchange_->release_sent()) {
            for_extraction_.insert(
                detail::Chunk::deserialize(
                    msg->release_metadata(),
                    msg->release_data(),
                    br_,
                    reservation_context_
                )
            );
        }

        for (auto&& msg : exchange_->recv()) {
            auto chunk = detail::Chunk::deserialize(
                msg->release_metadata(), msg->release_data(), br_, reservation_context_
            );
            if (chunk->is_finish()) {
                num_expected_messages_ += chunk->sequence();
                if (chunk->origin() != dst) {
                    exchange_->send(
                        std::make_unique<Message>(dst, std::move(*chunk->serialize()))
                    );
                }
                mark_finish(chunk->sequence());
            } else {
                num_received_messages_++;
                if (chunk->data_size() > 0) {
                    statistics->add_bytes_stat(
                        "allgather-payload-recv", chunk->data_size()
                    );
                }
                if (chunk->origin() == dst) {
                    for_extraction_.insert(std::move(chunk));
                } else {
                    inserted_.insert(std::move(chunk));
                }
            }
        }

        // Once the finish chunks of all ranks are known, all chunks have been received
        // and every chunk to forward has been sent, this rank sends nothing more.
        if (finish_counter_.load(std::memory_order_acquire) == 0
            && num_received_messages_ == num_expected_messages_ && inserted_.empty())
        {
            exchange_->finish();
        }
        is_done = received_all_data() && exchange_->is_finished() && exchange_->is_idle();
    }
    if (is_done) {
        // We can release our output buffers so notify a waiter.
        {
            std::lock_guard lock(mutex_);
            can_extract_ = true;
        }
        cv_.notify_one();
        if (auto callback = std::move(finished_callback_)) {
            callback();
        }
        return ProgressThread::ProgressState::Done;
    }
    return ProgressThread::ProgressState::InProgress;
}

bool AllGather::received_all_data() const noexcept {
    // The finish counter being zero includes us locally having inserted a finish marker,
    // so it gates whether or not we will insert more into outgoing messages.
    return inserted_.empty() && finish_counter_.load(std::memory_order_acquire) == 0
           && extraction_goalpost_.load(std::memory_order_acquire)
                  == for_extraction_.size();
}

}  // namespace rapidsmpf::coll
