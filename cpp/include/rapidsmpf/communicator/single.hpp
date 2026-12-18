/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/progress_thread.hpp>

namespace rapidsmpf {

/**
 * @brief Single process communicator class that implements the `Communicator` interface.
 *
 * This class stubs out the `Communicator` interface with functions that throw.
 * When sending to/receiving from self the internal logic should move
 * buffers through the shuffler, rather than invoking send/recv.
 */
class Single final : public Communicator {
  public:
    /**
     * @brief Represents the future result of an operation.
     *
     * This class is used to handle the result of a communication operation
     * asynchronously.
     */
    class Future : public Communicator::Future {
        friend class Single;

      public:
        /// @brief Destructor.
        ~Future() noexcept override = default;
    };

    /**
     * @brief Construct a single process communicator.
     *
     * @param progress_thread Progress thread for this communicator.
     * @param logger Externally provided logger. Must be non-null. The
     * communicator will overwrite the logger's rank to `0`.
     */
    Single(
        std::shared_ptr<ProgressThread> progress_thread, std::shared_ptr<Logger> logger
    );

    ~Single() noexcept override = default;

    /**
     * @copydoc Communicator::rank
     */
    [[nodiscard]] constexpr Rank rank() const override {
        return 0;
    }

    /**
     * @copydoc Communicator::nranks
     */
    [[nodiscard]] constexpr Rank nranks() const override {
        return 1;
    }

    /**
     * @copydoc Communicator::send
     */
    [[nodiscard]] std::unique_ptr<Communicator::Future> send(
        std::unique_ptr<std::vector<std::uint8_t>> msg, Rank rank, Tag tag
    ) override;

    // clang-format off
    /**
     * @copydoc Communicator::send(std::unique_ptr<Buffer> msg, Rank rank, Tag tag, std::optional<std::size_t> size)
     *
     * @throws std::runtime_error if called (single-process communicators should never send messages).
     */
    // clang-format on
    [[nodiscard]] std::unique_ptr<Communicator::Future> send(
        std::unique_ptr<Buffer> msg,
        Rank rank,
        Tag tag,
        std::optional<std::size_t> size = std::nullopt
    ) override;

    /**
     * @copydoc Communicator::recv
     *
     * @throws std::runtime_error if called (single-process communicators should never
     * send messages).
     */
    [[nodiscard]] std::unique_ptr<Communicator::Future> recv(
        Rank rank,
        Tag tag,
        std::unique_ptr<Buffer> recv_buffer,
        std::optional<std::size_t> size = std::nullopt
    ) override;

    // clang-format off
    /**
     * @copydoc Communicator::recv_sync_host_data(Rank rank, Tag tag, std::unique_ptr<std::vector<std::uint8_t>> synced_buffer)
     *
     * @throws std::runtime_error if called (single-process communicators should never
     * send messages).
     */
    // clang-format on
    [[nodiscard]] std::unique_ptr<Communicator::Future> recv_sync_host_data(
        Rank rank, Tag tag, std::unique_ptr<std::vector<std::uint8_t>> synced_buffer
    ) override;

    /**
     * @copydoc Communicator::recv_any
     *
     * @note Always returns a nullptr for the received message, indicating that no message
     * is available.
     */
    [[nodiscard]] std::pair<std::unique_ptr<std::vector<std::uint8_t>>, Rank> recv_any(
        Tag tag
    ) override;

    /**
     * @copydoc Communicator::recv_from
     *
     * @note Always returns a nullptr for the received message, indicating that no message
     * is available.
     */
    [[nodiscard]] std::unique_ptr<std::vector<std::uint8_t>> recv_from(
        Rank src, Tag tag
    ) override;

    /**
     * @copydoc Communicator::test_some
     *
     * @throws std::runtime_error if called (single-process communicators should never
     * send messages).
     */
    std::pair<
        std::vector<std::unique_ptr<Communicator::Future>>,
        std::vector<std::size_t>>
    test_some(std::vector<std::unique_ptr<Communicator::Future>>& future_vector) override;

    /**
     * @brief Tests for completion of multiple futures in a map.
     *
     * @param[inout] future_map Map of futures identified by keys. Completed futures are
     * erased from the map.
     * @return Map of the completed futures, identified by their keys.
     *
     * @throws std::runtime_error if called (single-process communicators should never
     * send messages).
     */
    [[nodiscard]] std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>
    test_some(
        std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>& future_map
    ) override;

    /// @copydoc Communicator::test
    bool test(std::unique_ptr<Communicator::Future>& future) override;
    /// @copydoc Communicator::wait_all
    std::vector<std::unique_ptr<Buffer>> wait_all(
        std::vector<std::unique_ptr<Communicator::Future>>&& futures
    ) override;

    /**
     * @copydoc Communicator::wait
     *
     * @throws std::runtime_error if called (single-process communicators should never
     * send messages)
     */
    [[nodiscard]] std::unique_ptr<Buffer> wait(
        std::unique_ptr<Communicator::Future> future
    ) override;

    /**
     * @copydoc Communicator::release_data
     *
     * @throws std::runtime_error if called (single-process communicators should never
     * send messages).
     */
    [[nodiscard]] std::unique_ptr<Buffer> release_data(
        std::unique_ptr<Communicator::Future> future
    ) override;

    /**
     * @copydoc Communicator::release_sync_host_data
     *
     * @throws std::runtime_error if called (single-process communicators should never
     * send messages).
     */
    [[nodiscard]] std::unique_ptr<std::vector<std::uint8_t>> release_sync_host_data(
        std::unique_ptr<Communicator::Future> future
    ) override;

    /**
     * @copydoc Communicator::logger
     */
    [[nodiscard]] std::shared_ptr<Logger> const& logger() override {
        return logger_;
    }

    /**
     * @copydoc Communicator::progress_thread
     */
    [[nodiscard]] std::shared_ptr<ProgressThread> const&
    progress_thread() const override {
        return progress_thread_;
    }

    /**
     * @copydoc Communicator::str
     */
    [[nodiscard]] std::string str() const override;

  private:
    std::shared_ptr<Logger> logger_;
    std::shared_ptr<ProgressThread> progress_thread_;
};


}  // namespace rapidsmpf
