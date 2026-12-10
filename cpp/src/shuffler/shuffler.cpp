/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <memory>
#include <ranges>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cuda/stream>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/tag.hpp>
#include <rapidsmpf/detail/progress_error.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/nvtx.hpp>
#include <rapidsmpf/shuffler/chunk.hpp>
#include <rapidsmpf/shuffler/shuffler.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::shuffler {

using namespace detail;

namespace {

/**
 * @brief Convert chunks into messages for communication.
 *
 * This function converts a vector of chunks into messages suitable for sending
 * through the metadata payload exchange. Each chunk is serialized and its data
 * buffer is released to create the message.
 *
 * @param chunks Vector of chunks to convert (will be moved from).
 * @param peer_rank_fn Function to determine the destination rank for each chunk.
 *
 * @return A vector of message unique pointers ready to be sent.
 */
template <typename PeerRankFn>
std::vector<std::unique_ptr<communicator::MetadataPayloadExchange::Message>>
convert_chunks_to_messages(
    std::vector<detail::Chunk>&& chunks, PeerRankFn&& peer_rank_fn
) {
    std::vector<std::unique_ptr<communicator::MetadataPayloadExchange::Message>> messages;
    messages.reserve(chunks.size());

    for (auto&& chunk : chunks) {
        auto dst = peer_rank_fn(chunk);
        auto metadata = std::move(*chunk.serialize());
        auto data = chunk.release_data_buffer();

        messages.push_back(
            std::make_unique<communicator::MetadataPayloadExchange::Message>(
                dst, std::move(metadata), std::move(data)
            )
        );
    }

    return messages;
}

}  // namespace

class Shuffler::Progress {
  public:
    /**
     * @brief Construct a new shuffler progress instance.
     *
     * @param shuffler Reference to the shuffler instance that this will progress.
     */
    Progress(Shuffler& shuffler) : shuffler_(shuffler) {}

    /**
     * @brief Executes a single iteration of the shuffler's event loop.
     *
     * This function manages the movement of data chunks between ranks in the distributed
     * system, handling tasks such as sending and receiving metadata and GPU data. It also
     * manages the processing of chunks in transit, both outgoing and incoming, and
     * updates the necessary data structures for further processing.
     *
     * @return The progress state of the shuffler.
     */
    ProgressThread::ProgressState operator()() {
        RAPIDSMPF_NVTX_SCOPED_RANGE_VERBOSE("Shuffler.Progress", p_iters++);
        // Fail even without pending communication once the communicator is aborted.
        shuffler_.comm_->throw_if_aborted();
        auto const& stats = shuffler_.comm_->progress_thread()->statistics();

        // Submit outgoing chunks to the metadata payload exchange
        {
            auto ready_chunks = shuffler_.to_send_.extract_ready();
            RAPIDSMPF_NVTX_SCOPED_RANGE_VERBOSE("submit_outgoing", ready_chunks.size());

            if (!ready_chunks.empty()) {
                auto peer_rank_fn = [&shuffler =
                                         shuffler_](detail::Chunk const& chunk) -> Rank {
                    auto dst = shuffler.partition_owner(
                        shuffler.comm_, chunk.part_id(), shuffler.total_num_partitions
                    );
                    shuffler.comm_->logger()->trace(
                        "submitting message to ", dst, ": ", chunk
                    );
                    RAPIDSMPF_EXPECTS(
                        dst != shuffler.comm_->rank(), "sending message to ourselves"
                    );
                    return dst;
                };

                for (auto const& chunk : ready_chunks) {
                    if (chunk.data_size() > 0) {
                        stats->add_bytes_stat("shuffle-payload-send", chunk.data_size());
                    }
                }

                auto messages =
                    convert_chunks_to_messages(std::move(ready_chunks), peer_rank_fn);

                shuffler_.mpe_->send(std::move(messages));
            }
        }

        // Process all communication operations and get completed chunks
        {
            RAPIDSMPF_NVTX_SCOPED_RANGE_VERBOSE("process_communication");

            shuffler_.mpe_->progress();
            auto completed_messages = shuffler_.mpe_->recv();

            for (auto&& message : completed_messages) {
                auto chunk = detail::Chunk::deserialize(
                    message->metadata(),
                    shuffler_.br_,
                    false,
                    message->release_data(),
                    shuffler_.reservation_context_
                );

                RAPIDSMPF_EXPECTS(
                    shuffler_.partition_owner(
                        shuffler_.comm_, chunk.part_id(), shuffler_.total_num_partitions
                    ) == shuffler_.comm_->rank(),
                    "receiving chunk not owned by us"
                );

                if (chunk.data_size() > 0) {
                    stats->add_bytes_stat("shuffle-payload-recv", chunk.data_size());
                }

                shuffler_.insert_into_received(std::move(chunk));
            }
        }

        // `insert_finished()` runs concurrently with this function, so read
        // `locally_finished_` once. All control chunks from `insert_finished()` are
        // inserted, into `to_send_` or `received_`, before the flag is set.
        bool const locally_finished =
            shuffler_.locally_finished_.load(std::memory_order_acquire);

        // Signal the MPE that no more messages will be sent once all application
        // messages have been flushed from to_send_ into the MPE.
        if (locally_finished && shuffler_.to_send_.empty()) {
            shuffler_.mpe_->finish();
        }

        // The MPE is finished and idle, and nothing is left to send.
        bool const exchange_drained = shuffler_.mpe_->is_finished()
                                      && shuffler_.mpe_->is_idle()
                                      && shuffler_.to_send_.empty();
        // We've inserted a finish message and we've received everything we expect.
        bool const is_finished =
            locally_finished && shuffler_.finish_counter_.all_finished();
        // The shuffle is complete on this rank and no further message for this op_id
        // can arrive.
        bool const is_done = is_finished && exchange_drained;
        // Signal can_extract_ when all chunks have been received and the exchange is
        // drained. If we own no partitions we "can-extract" immediately, but we only
        // wake a waiter once the exchange is drained so that we can reuse the op_id for
        // a subsequent shuffle.
        if (!shuffler_.can_extract_ && is_done) {
            {
                std::lock_guard lock(shuffler_.mutex_);
                shuffler_.can_extract_ = true;
            }
            shuffler_.cv_.notify_all();
            if (auto callback = std::move(shuffler_.finished_callback_)) {
                callback();
            }
        }
        return is_done ? ProgressThread::ProgressState::Done
                       : ProgressThread::ProgressState::InProgress;
    }

  private:
    Shuffler& shuffler_;

#if RAPIDSMPF_VERBOSE_INFO
    std::int64_t p_iters = 0;  ///< Number of progress iterations (for NVTX)
#endif
};

std::vector<PartID> Shuffler::local_partitions(
    std::shared_ptr<Communicator> const& comm,
    PartID total_num_partitions,
    PartitionOwner partition_owner
) {
    std::vector<PartID> ret;
    for (PartID i = 0; i < total_num_partitions; ++i) {
        if (partition_owner(comm, i, total_num_partitions) == comm->rank()) {
            ret.push_back(i);
        }
    }
    return ret;
}

Shuffler::Shuffler(
    std::shared_ptr<Communicator> comm,
    OpID op_id,
    PartID total_num_partitions,
    BufferResource* br,
    FinishedCallback&& finished_callback,
    PartitionOwner partition_owner_fn,
    ReservationContext reservation_context
)
    : total_num_partitions{total_num_partitions},
      partition_owner{std::move(partition_owner_fn)},
      br_{[br] {
          RAPIDSMPF_EXPECTS(br != nullptr, "the buffer resource pointer cannot be NULL");
          return br;
      }()},
      reservation_context_{reservation_context},
      to_send_{},
      received_{safe_cast<std::size_t>(total_num_partitions)},
      comm_{[&comm] {
          RAPIDSMPF_EXPECTS(comm != nullptr, "the communicator pointer cannot be NULL");
          return std::move(comm);
      }()},
      mpe_{std::make_unique<communicator::TagMetadataPayloadExchange>(
          comm_,
          op_id,
          all_remote_ranks(*comm_),
          communicator::MetadataPayloadExchange::ReceiveBufferPolicy{
              .allocate = communicator::HeadroomRequestingAllocator{reservation_context},
              .on_forced_receive =
                  communicator::MoveForcedReceiveToDisk{reservation_context}
          },
          br->memory_reserve_timeout(),
          br
      )},
      local_partitions_{local_partitions(comm_, total_num_partitions, partition_owner)},
      finish_counter_{comm_->nranks(), safe_cast<PartID>(local_partitions_.size())},
      outbound_chunk_counter_(safe_cast<std::size_t>(comm_->nranks()), 0),
      finished_callback_{std::move(finished_callback)} {
    RAPIDSMPF_EXPECTS(
        total_num_partitions > 0, "number of partitions must be strictly positive"
    );

    // Register a spill function that spill buffers in this shuffler.
    // Note, the spill function can use `this` because a Shuffler isn't movable.
    spill_function_id_ = br_->spill_manager().add_spill_function(
        [this](
            std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
        ) -> std::size_t { return spill(amount, mem_type, recorder); },
        /* priority = */ 0
    );

    // We need to register the progress function with the progress thread, but
    // that cannot be done in the constructor's initializer list because the
    // Shuffler isn't fully constructed yet.
    // NB: this only works because `Shuffler` is not movable, otherwise if moved,
    // `this` will become invalid.
    // Register the progress function last, so that nothing can fail after it is
    // registered. Otherwise, rolling back the constructor would have to remove it
    // again, and removing it hangs.
    try {
        progress_thread_function_id_ = comm_->progress_thread()->add_function(
            [progress = std::make_shared<Progress>(*this)]() { return (*progress)(); },
            [this](std::exception_ptr error) {
                progress_error_.report(
                    std::move(error),
                    mutex_,
                    cv_,
                    [this] { return can_extract_; },
                    finished_callback_,
                    *comm_->logger(),
                    "shuffle"
                );
            }
        );
    } catch (...) {
        br_->spill_manager().remove_spill_function(spill_function_id_);
        throw;
    }
}

std::span<PartID const> Shuffler::local_partitions() const {
    return local_partitions_;
}

Shuffler::~Shuffler() {
    shutdown();
}

void Shuffler::shutdown() {
    {
        // After a failure the caller may legitimately give up before
        // `insert_finished()`.
        std::lock_guard lock(mutex_);
        RAPIDSMPF_EXPECTS_FATAL(
            locally_finished_.load(std::memory_order_acquire)
                || progress_error_.has_error(lock),
            "Destroying shuffler without `insert_finished()`"
        );
    }
    bool expected = true;
    if (active_.compare_exchange_strong(expected, false)) {
        auto& log = comm_->logger();
        log->debug("Shuffler.shutdown() - initiate");
        comm_->progress_thread()->remove_function(progress_thread_function_id_);
        br_->spill_manager().remove_spill_function(spill_function_id_);
        log->debug("Shuffler.shutdown() - done");
    }
}

detail::Chunk Shuffler::create_chunk(PartID pid, PackedData&& packed_data) {
    return detail::Chunk::from_packed_data(get_new_cid(), pid, std::move(packed_data));
}

void Shuffler::insert_into_received(detail::Chunk&& chunk) {
    auto& log = comm_->logger();
    log->trace("insert_into_received: ", chunk);

    if (chunk.is_control_message()) {
        Rank src_rank = extract_rank(chunk.chunk_id());
        finish_counter_.move_goalpost(src_rank, chunk.expected_num_chunks());
    } else {
        received_.insert(std::move(chunk));
    }
    finish_counter_.add_finished_chunk();
}

void Shuffler::insert(detail::Chunk&& chunk) {
    Rank dst_rank = partition_owner(comm_, chunk.part_id(), total_num_partitions);
    // Validate before counting the chunk, so a rejected chunk isn't announced to its
    // destination in `insert_finished()`.
    RAPIDSMPF_EXPECTS(
        dst_rank == comm_->rank() || !chunk.is_data_buffer_set()
            || contains(mpe_->sendable_memory_types(dst_rank), chunk.data_memory_type()),
        "data for another rank is not in a sendable memory type",
        std::logic_error
    );
    if (!chunk.is_control_message()) {
        std::atomic_ref(outbound_chunk_counter_[safe_cast<std::size_t>(dst_rank)])
            .fetch_add(1, std::memory_order_relaxed);
    }
    if (dst_rank == comm_->rank()) {
        // this is a local chunk, so we can move it straight to received.
        insert_into_received(std::move(chunk));
    } else {
        // this is a remote chunk, so we need to send it
        to_send_.insert(std::make_unique<detail::Chunk>(std::move(chunk)));
    }
}

void Shuffler::insert(std::unordered_map<PartID, PackedData>&& chunks) {
    RAPIDSMPF_NVTX_FUNC_RANGE();
    progress_error_.rethrow_if_failed(mutex_);
    RAPIDSMPF_EXPECTS(
        !locally_finished_.load(std::memory_order_acquire),
        "Can't insert after locally indicating finished"
    );
    // Insert each chunk into the inbox. Erase entries as they are consumed, so if a
    // later one throws, the caller can retry the map without duplicating earlier chunks
    // or dereferencing their moved-from PackedData.
    for (auto it = chunks.begin(); it != chunks.end();) {
        auto& [pid, packed_data] = *it;
        if (packed_data.empty()) {  // skip empty packed data
            it = chunks.erase(it);
            continue;
        }

        // Data for another rank must be in a memory type that can be sent to it.
        Rank const dst_rank = partition_owner(comm_, pid, total_num_partitions);
        bool const is_remote = dst_rank != comm_->rank();
        if (is_remote) {
            packed_data.data = br_->ensure_memory_type(
                std::move(packed_data.data),
                mpe_->sendable_memory_types(dst_rank),
                reservation_context_
            );
        }

        // Check if we should spill the chunk before inserting into the inbox.
        std::int64_t const headroom = br_->memory_available(MemoryType::DEVICE);
        if (headroom < 0 && packed_data.data
            && packed_data.data->mem_type() == MemoryType::DEVICE)
        {
            // A chunk for another rank may only spill to memory types it can be sent
            // from. A local chunk may spill anywhere, including disk.
            auto const spill_targets = preference_lt(
                MemoryType::DEVICE,
                is_remote ? mpe_->sendable_memory_types(dst_rank)
                          : std::span<MemoryType const>{MEMORY_TYPES}
            );
            auto reservation = br_->try_reserve(
                packed_data.data->size, spill_targets, reservation_context_
            );
            auto chunk = create_chunk(pid, std::move(packed_data));
            // Spill the new chunk before inserting. This is opportunistic: if no target
            // has room or the move fails, insert the intact chunk on the device.
            if (reservation) {
                auto data = chunk.release_data_buffer();
                auto const nbytes = data->size;
                auto const start = std::chrono::steady_clock::now();
                try {
                    data = br_->move(std::move(data), *reservation);
                    SpillRecorder{
                        *br_,
                        {.reason = SpillReason::SHUFFLE_PLACEMENT,
                         .trigger = reservation_context_}
                    }.record({
                        .owner = reservation_context_,
                        .source_type = MemoryType::DEVICE,
                        .destination_type = reservation->mem_type(),
                        .bytes = nbytes,
                        .start = start,
                    });
                } catch (...) {
                    try {
                        comm_->logger()->warn(
                            "opportunistic spill while inserting partition ",
                            pid,
                            " failed; keeping it in device memory: ",
                            rapidsmpf::detail::exception_message(std::current_exception())
                        );
                    } catch (...) {
                        // Reporting is best effort under memory pressure.
                    }
                }
                chunk.set_data_buffer(std::move(data));
            }
            insert(std::move(chunk));
        } else {
            insert(create_chunk(pid, std::move(packed_data)));
        }
        it = chunks.erase(it);
    }

    // Spill if current available device memory is still negative. All chunks have been
    // inserted at this point, so this is best effort: propagating an error would make a
    // caller retry and insert them twice.
    try {
        std::ignore = br_->spill_manager().spill_to_make_headroom(
            0,
            MemoryType::DEVICE,
            {.reason = SpillReason::SHUFFLE_HEADROOM, .trigger = reservation_context_}
        );
    } catch (...) {
        try {
            comm_->logger()->warn(
                "post-insert spill failed: ",
                rapidsmpf::detail::exception_message(std::current_exception())
            );
        } catch (...) {
            // Reporting is best effort under memory pressure.
        }
    }
}

void Shuffler::insert_finished() {
    progress_error_.rethrow_if_failed(mutex_);
    // All insert() calls happen-before this point (API contract), so the
    // relaxed atomic_ref increments are visible and we can read directly.
    auto const& counts = outbound_chunk_counter_;

    // Pick an arbitrary representative partition for each rank so we can route one
    // control message per rank. Ranks that own no partitions do not need to be sent a
    // control message because they will never receive any messages.
    std::vector<PartID> representative_pid(
        safe_cast<std::size_t>(comm_->nranks()), total_num_partitions
    );
    for (PartID p = 0; p < total_num_partitions; ++p) {
        auto r = safe_cast<std::size_t>(partition_owner(comm_, p, total_num_partitions));
        representative_pid[r] = p;
    }

    for (std::size_t r = 0; r < counts.size(); ++r) {
        auto pid = representative_pid[r];
        if (pid == total_num_partitions) {
            continue;  // rank owns no partitions
        }
        insert(detail::Chunk::from_finished_partition(get_new_cid(), pid, counts[r] + 1));
    }
    locally_finished_.store(true, std::memory_order_release);
}

std::vector<PackedData> Shuffler::extract(PartID pid) {
    RAPIDSMPF_NVTX_FUNC_RANGE();
    {
        std::lock_guard lock(mutex_);
        progress_error_.rethrow_if_error(lock);
    }

    // Quick return if the partition is empty.
    if (received_.is_empty(pid)) {
        return std::vector<PackedData>{};
    }

    auto chunks = received_.extract(pid);

    std::vector<PackedData> ret;
    ret.reserve(chunks.size());

    std::ranges::transform(
        chunks, std::back_inserter(ret), [](auto&& chunk) -> PackedData {
            return {chunk.release_metadata_buffer(), chunk.release_data_buffer()};
        }
    );

    return ret;
}

bool Shuffler::finished() const {
    {
        std::lock_guard lock(mutex_);
        // Not `rethrow_if_failed()`, which lags behind `wait()`.
        progress_error_.rethrow_if_error(lock);
    }
    return finish_counter_.all_finished() && received_.empty();
}

void Shuffler::wait(std::optional<std::chrono::milliseconds> timeout) {
    RAPIDSMPF_NVTX_FUNC_RANGE();
    std::unique_lock lock(mutex_);
    auto const ready = [&] { return can_extract_ || progress_error_.has_error(lock); };
    if (timeout.has_value()) {
        RAPIDSMPF_EXPECTS(
            cv_.wait_for(lock, *timeout, ready),
            "wait timeout reached",
            std::runtime_error
        );
    } else {
        cv_.wait(lock, ready);
    }
    progress_error_.rethrow_if_error(lock);
}

std::size_t Shuffler::spill(
    std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
) {
    RAPIDSMPF_NVTX_FUNC_RANGE();
    return received_.spill(br_, amount, mem_type, recorder, reservation_context_);
}

detail::ChunkID Shuffler::get_new_cid() {
    // Place the counter in the last 38 bits (supports 256G chunks).
    std::uint64_t lower = ++chunk_id_counter_;
    // and place the rank in the first 26 bits (supports 64M ranks).
    auto upper = safe_cast<std::uint64_t>(comm_->rank()) << chunk_id_counter_bits;
    return upper | lower;
}

std::string Shuffler::str() const {
    std::stringstream ss;
    ss << "Shuffler(to_send=" << to_send_ << ", received=" << received_ << ", "
       << finish_counter_ << ")";
    return ss.str();
}

}  // namespace rapidsmpf::shuffler
