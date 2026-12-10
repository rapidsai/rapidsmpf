/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/transport.hpp>

namespace rapidsmpf::communicator {

/**
 * @brief A transport that moves payloads with the tag API of the `Communicator`.
 *
 * Payloads are sent and received on one tag. Since messages with the same source and
 * tag match in the order they were sent, the receives must be started in the order the
 * peer sent the payloads, as `Transport` guarantees.
 *
 * Moves payloads between all addressable memory types.
 */
class TagTransport final : public Transport {
  public:
    /**
     * @brief Constructor.
     *
     * @param comm The communicator to use.
     * @param tag The tag of the payload messages. No other messages may use it.
     */
    TagTransport(std::shared_ptr<Communicator> comm, Tag tag);

    ~TagTransport() noexcept override = default;

    /// @copydoc Transport::memory_type_pairs
    [[nodiscard]] std::span<MemoryTypePair const>
    memory_type_pairs() const noexcept override;

    /// @copydoc Transport::send
    void send(Rank dst, TransferID id, std::unique_ptr<Buffer> payload) override;

    /// @copydoc Transport::recv
    void recv(Rank src, TransferID id, std::unique_ptr<Buffer> buffer) override;

    /// @copydoc Transport::progress
    [[nodiscard]] Completed progress() override;

    /// @copydoc Transport::is_idle
    [[nodiscard]] bool is_idle() const override;

  private:
    using FutureMap =
        std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>;

    /// @brief Moves the completed futures of `futures` into `out`.
    void complete(FutureMap& futures, std::vector<Transfer>& out);

    std::shared_ptr<Communicator> comm_;
    Tag const tag_;
    std::vector<MemoryTypePair> pairs_;
    FutureMap sends_;
    FutureMap recvs_;
};

}  // namespace rapidsmpf::communicator
