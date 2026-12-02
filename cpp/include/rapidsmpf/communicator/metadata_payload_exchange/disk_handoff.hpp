/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <memory>
#include <span>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/metadata_payload_exchange/core.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/rank_topology.hpp>

namespace rapidsmpf::communicator {

/**
 * @brief Adapter that sends DISK payloads by file path over another exchange.
 *
 * Wraps an exchange (for example a `TagMetadataPayloadExchange`) and adds DISK to
 * `sendable_memory_types()` for every rank that can read this rank's spill files,
 * according to the `RankTopology` attached to the buffer resource. A DISK payload is
 * never read back into memory or sent over the wire: it is sent to the wrapped exchange
 * as a metadata-only message whose metadata carries the path of its file, and the
 * receiving adapter takes ownership of the file (`DiskResource::adopt()`) and delivers
 * the message with a DISK payload.
 *
 * - With `AfterSend::DISCARD`, the payload's file itself is handed over.
 * - With `AfterSend::RETAIN`, a clone of it is handed over (`DiskResource::clone()`),
 *   and the message is returned by `release_sent()` with its own file. On filesystems
 *   without reflink support, the clone copies the file and blocks `send()`.
 * - An empty DISK payload hands over no file: the receiver gets a new, empty DISK
 *   payload.
 *
 * A handed-over file is marked with `DiskResource::mark_handed_over()`, so the sender's
 * `DiskResource` waits for the receiver to take it over before removing its directory.
 * The receiver takes it over when the message is returned by `recv()`, which callers
 * call regularly anyway, since the exchange is not idle until it returned every message.
 *
 * Every message, with or without a DISK payload, gets a short trailer on its metadata
 * that tells the receiving adapter how to decode it. So either every rank wraps its
 * exchange or none does: `with_disk_handoff()` decides from the `RankTopology`, which
 * `create_and_attach_rank_topology()` attaches on every rank.
 * Messages sent to the same rank keep their order, whatever their payload, as the
 * wrapped exchange keeps the order of the metadata-only messages it carries.
 *
 * Each message is sent over the wrapped exchange as a carrier, a `Message` of a derived
 * type that holds the caller's message. The wrapped exchange must return the same
 * carriers from `release_sent()`, as `MetadataPayloadExchange` requires, and must reject
 * a `send()` call before taking any carrier, as `TagMetadataPayloadExchange` does.
 *
 * Like the wrapped exchange, this class is not thread-safe, except for
 * `sendable_memory_types()`.
 */
class DiskHandoffExchange final : public MetadataPayloadExchange {
  public:
    /**
     * @brief Wrap an exchange.
     *
     * @param inner The exchange to send all messages over. Must not be `nullptr`, and
     * must not have sent or received any message yet.
     * @param br The buffer resource of @p inner. Its rank topology tells which ranks can
     * read this rank's spill files, and its disk resource owns the DISK payloads that
     * are sent and adopts the files that are received. Must not be `nullptr`, must
     * outlive the adapter, and must have a `RankTopology` attached.
     *
     * @throws std::invalid_argument If @p inner or @p br is `nullptr`, or if no rank
     * topology is attached to @p br.
     */
    DiskHandoffExchange(
        std::unique_ptr<MetadataPayloadExchange> inner, BufferResource* br
    );

    ~DiskHandoffExchange() noexcept override;

    DiskHandoffExchange(DiskHandoffExchange const&) = delete;
    DiskHandoffExchange& operator=(DiskHandoffExchange const&) = delete;
    DiskHandoffExchange(DiskHandoffExchange&&) = delete;
    DiskHandoffExchange& operator=(DiskHandoffExchange&&) = delete;

    /**
     * @copydoc MetadataPayloadExchange::sendable_memory_types
     *
     * Returns the sendable memory types of the wrapped exchange, with `DISK` added if
     * @p dst can read this rank's spill files (`RankTopology::can_read_spill_files()`)
     * and has a disk resource to adopt them into. Computed once, at construction.
     *
     * @throws std::out_of_range If @p dst is not a valid rank.
     */
    [[nodiscard]] std::span<MemoryType const> sendable_memory_types(
        Rank dst
    ) const override;

    /**
     * @copydoc MetadataPayloadExchange::send(std::unique_ptr<Message>)
     *
     * @throw std::invalid_argument if a DISK payload is not sendable to its destination,
     * does not belong to the disk resource of `br`, or its file is not a regular file or
     * is already handed over, or if the wrapped exchange rejects a message.
     * @throw std::runtime_error if a file cannot be cloned or marked as handed over.
     */
    void send(std::unique_ptr<Message> message) override;

    /**
     * @copydoc MetadataPayloadExchange::send(std::vector<std::unique_ptr<Message>>&&)
     *
     * If the call throws, no file is left handed over, and @p messages is left in a
     * valid but unspecified state.
     *
     * @throw std::invalid_argument if a DISK payload is not sendable to its destination,
     * does not belong to the disk resource of `br`, or its file is not a regular file or
     * is already handed over, or if the wrapped exchange rejects a message.
     * @throw std::runtime_error if a file cannot be cloned or marked as handed over.
     */
    void send(std::vector<std::unique_ptr<Message>>&& messages) override;

    /// @copydoc MetadataPayloadExchange::progress
    void progress() override;

    /**
     * @copydoc MetadataPayloadExchange::recv
     *
     * Also takes over the files handed over by peers, which blocks while a file is
     * copied if it is on a different filesystem than the disk resource of `br`.
     *
     * If taking over a file fails, the call throws and the received messages are
     * dropped. The handed-over files not yet taken over are removed, so that their
     * senders do not wait for them.
     *
     * @throw std::invalid_argument if a handed-over file does not exist, for example
     * because it is not visible to this rank, or if this rank has no disk resource.
     * @throw std::runtime_error if a handed-over file cannot be placed under the disk
     * resource.
     */
    [[nodiscard]] std::vector<std::unique_ptr<Message>> recv() override;

    /**
     * @copydoc MetadataPayloadExchange::release_sent
     *
     * @throw std::logic_error if the wrapped exchange releases a message that is not one
     * it was sent.
     */
    [[nodiscard]] std::vector<std::unique_ptr<Message>> release_sent() override;

    /// @copydoc MetadataPayloadExchange::finish
    void finish() override;

    /// @copydoc MetadataPayloadExchange::is_finished
    [[nodiscard]] bool is_finished() const override;

    /// @copydoc MetadataPayloadExchange::is_idle
    [[nodiscard]] bool is_idle() const override;

  private:
    std::unique_ptr<MetadataPayloadExchange> inner_;
    BufferResource* br_;
    std::shared_ptr<RankTopology const> topology_;
    std::vector<std::vector<MemoryType>> sendable_;  ///< Per destination rank.
};

/**
 * @brief Wrap an exchange in a `DiskHandoffExchange` if any rank can send DISK payloads.
 *
 * Wraps @p exchange if a `RankTopology` is attached to @p br and it shows a disk resource
 * on at least one rank. The choice depends only on the topology, not on whether this
 * rank has a disk resource, so every rank makes the same choice, which holds if the
 * topology was attached with the collective `create_and_attach_rank_topology()`.
 *
 * @param exchange The exchange to wrap. Must not be `nullptr`.
 * @param br The buffer resource of @p exchange. Must not be `nullptr`.
 * @return A `DiskHandoffExchange` wrapping @p exchange, or @p exchange itself.
 */
[[nodiscard]] std::unique_ptr<MetadataPayloadExchange> with_disk_handoff(
    std::unique_ptr<MetadataPayloadExchange> exchange, BufferResource* br
);

}  // namespace rapidsmpf::communicator
