/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/tag_route.hpp>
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

void TagRoute::send(Rank dst, TransferID id, std::unique_ptr<Buffer> payload) {
    RAPIDSMPF_EXPECTS(payload != nullptr, "the payload cannot be NULL");
    RAPIDSMPF_EXPECTS(!sends_.contains(id), "send transfer ID already in flight");
    sends_.emplace(id, comm_->send(std::move(payload), dst, tag_));
}

void TagRoute::recv(Rank src, TransferID id, std::unique_ptr<Buffer> buffer) {
    RAPIDSMPF_EXPECTS(buffer != nullptr, "the receive buffer cannot be NULL");
    RAPIDSMPF_EXPECTS(!recvs_.contains(id), "receive transfer ID already in flight");
    recvs_.emplace(id, comm_->recv(src, tag_, std::move(buffer)));
}

void TagRoute::complete(FutureMap& futures, std::vector<Transfer>& out) {
    if (futures.empty()) {
        return;
    }
    for (auto& [id, future] : comm_->test_some(futures)) {
        out.push_back({id, comm_->release_data(std::move(future))});
    }
}

TagRoute::Completed TagRoute::progress() {
    Completed ret;
    complete(sends_, ret.sent);
    complete(recvs_, ret.received);
    return ret;
}

bool TagRoute::is_idle() const {
    return sends_.empty() && recvs_.empty();
}

}  // namespace rapidsmpf::communicator
