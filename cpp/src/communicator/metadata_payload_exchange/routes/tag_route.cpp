/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "tag_route.hpp"

#include <utility>

#include <rapidsmpf/error.hpp>

namespace rapidsmpf::communicator {

TagRoute::TagRoute(std::shared_ptr<Communicator> comm, Tag tag)
    : comm_{std::move(comm)}, tag_{tag} {
    RAPIDSMPF_EXPECTS(comm_ != nullptr, "the communicator cannot be NULL");
    for (MemoryType in : ADDRESSABLE_MEMORY_TYPES) {
        for (MemoryType out : ADDRESSABLE_MEMORY_TYPES) {
            transfer_memory_types_.push_back({.input = in, .output = out});
        }
    }
}

std::span<TransferMemoryTypes const> TagRoute::transfer_memory_types() const noexcept {
    return transfer_memory_types_;
}

namespace {
void check_chunk(std::unique_ptr<Buffer> const& buffer, std::size_t size) {
    RAPIDSMPF_EXPECTS(buffer != nullptr, "the chunk buffer cannot be NULL");
    RAPIDSMPF_EXPECTS(
        size > 0 && size <= buffer->size, "the chunk size must fit in its buffer"
    );
}
}  // namespace

void TagRoute::track(
    InFlight& in_flight, ChunkKey key, std::unique_ptr<Communicator::Future> future
) {
    auto const seq = next_seq_++;
    in_flight.futures.emplace(seq, std::move(future));
    in_flight.keys.emplace(seq, key);
    in_flight.started.insert(key);
}

void TagRoute::send(
    Rank dst, ChunkKey key, std::unique_ptr<Buffer> buffer, std::size_t size
) {
    check_chunk(buffer, size);
    RAPIDSMPF_EXPECTS(!sends_.started.contains(key), "send chunk already in flight");
    track(sends_, key, comm_->send(std::move(buffer), dst, tag_, size));
}

void TagRoute::recv(
    Rank src, ChunkKey key, std::unique_ptr<Buffer> buffer, std::size_t size
) {
    check_chunk(buffer, size);
    RAPIDSMPF_EXPECTS(!recvs_.started.contains(key), "receive chunk already in flight");
    track(recvs_, key, comm_->recv(src, tag_, std::move(buffer), size));
}

void TagRoute::complete(InFlight& in_flight, std::vector<Chunk>& out) {
    if (in_flight.futures.empty()) {
        return;
    }
    for (auto& [seq, future] : comm_->test_some(in_flight.futures)) {
        auto const key = in_flight.keys.extract(seq).mapped();
        in_flight.started.erase(key);
        out.push_back({key, comm_->release_data(std::move(future))});
    }
}

TagRoute::Completed TagRoute::progress() {
    Completed ret;
    complete(sends_, ret.sent);
    complete(recvs_, ret.received);
    return ret;
}

bool TagRoute::is_idle() const {
    return sends_.futures.empty() && recvs_.futures.empty();
}

}  // namespace rapidsmpf::communicator
