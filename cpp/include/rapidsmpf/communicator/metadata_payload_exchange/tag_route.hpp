/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/route.hpp>

namespace rapidsmpf::communicator {

/**
 * @brief A route that moves payloads with the tag API of the `Communicator`.
 *
 * Payloads are sent and received on one tag. Since messages with the same source and
 * tag match in the order they were sent, the receives must be started in the order the
 * peer sent the payloads, as `Route` guarantees.
 *
 * Moves payloads between all addressable memory types.
 */
class TagRoute final : public Route {
  public:
    /**
     * @brief Constructor.
     *
     * @param comm The communicator to use.
     * @param tag The tag of the payload messages. No other messages may use it.
     *
     * @throws std::logic_error If @p comm is `nullptr`.
     */
    TagRoute(std::shared_ptr<Communicator> comm, Tag tag);

    ~TagRoute() noexcept override = default;

    /// @copydoc Route::transfer_memory_types
    [[nodiscard]] std::span<TransferMemoryTypes const>
    transfer_memory_types() const noexcept override;

    /// @copydoc Route::send
    void send(Rank dst, TransferID id, std::unique_ptr<Buffer> payload) override;

    /// @copydoc Route::recv
    void recv(Rank src, TransferID id, std::unique_ptr<Buffer> buffer) override;

    /// @copydoc Route::progress
    [[nodiscard]] Completed progress() override;

    /// @copydoc Route::is_idle
    [[nodiscard]] bool is_idle() const override;

  private:
    // Keyed by `TransferID`, in the key type of `Communicator::test_some()`.
    using FutureMap =
        std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>;
    static_assert(std::is_same_v<FutureMap::key_type, TransferID>);

    /// @brief Moves the completed futures of `futures` into `out`.
    void complete(FutureMap& futures, std::vector<Transfer>& out);

    std::shared_ptr<Communicator> comm_;
    Tag const tag_;
    std::vector<TransferMemoryTypes> transfer_memory_types_;
    FutureMap sends_;
    FutureMap recvs_;
};

}  // namespace rapidsmpf::communicator
