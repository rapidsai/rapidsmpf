/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/tag_transport.hpp>
#include <rapidsmpf/error.hpp>

namespace rapidsmpf::communicator {

TagTransport::TagTransport(std::shared_ptr<Communicator> comm, Tag tag)
    : comm_{std::move(comm)}, tag_{tag} {
    RAPIDSMPF_EXPECTS(comm_ != nullptr, "the communicator cannot be NULL");
    for (MemoryType in : ADDRESSABLE_MEMORY_TYPES) {
        for (MemoryType out : ADDRESSABLE_MEMORY_TYPES) {
            pairs_.emplace_back(in, out);
        }
    }
}

std::span<MemoryTypePair const> TagTransport::memory_type_pairs() const noexcept {
    return pairs_;
}

void TagTransport::send(Rank dst, TransferID id, std::unique_ptr<Buffer> payload) {
    RAPIDSMPF_EXPECTS(payload != nullptr, "the payload cannot be NULL");
    RAPIDSMPF_EXPECTS(
        sends_.emplace(id, comm_->send(std::move(payload), dst, tag_)).second,
        "send transfer ID already in flight"
    );
}

void TagTransport::recv(Rank src, TransferID id, std::unique_ptr<Buffer> buffer) {
    RAPIDSMPF_EXPECTS(buffer != nullptr, "the receive buffer cannot be NULL");
    RAPIDSMPF_EXPECTS(
        recvs_.emplace(id, comm_->recv(src, tag_, std::move(buffer))).second,
        "receive transfer ID already in flight"
    );
}

void TagTransport::complete(FutureMap& futures, std::vector<Transfer>& out) {
    if (futures.empty()) {
        return;
    }
    for (auto& [id, future] : comm_->test_some(futures)) {
        out.push_back({id, comm_->release_data(std::move(future))});
    }
}

TagTransport::Completed TagTransport::progress() {
    Completed ret;
    complete(sends_, ret.sent);
    complete(recvs_, ret.received);
    return ret;
}

bool TagTransport::is_idle() const {
    return sends_.empty() && recvs_.empty();
}

}  // namespace rapidsmpf::communicator
