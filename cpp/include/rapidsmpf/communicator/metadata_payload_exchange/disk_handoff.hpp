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
 * `sendable_memory_types()` for every rank whose spill directory this rank can access
 * and is on the same mount as its own, according to the `RankTopology` attached to the
 * buffer resource. A DISK payload is never read back into memory or sent over the wire:
 * `send()` moves its file into the destination's spill directory (a rename) and sends
 * the wrapped exchange a metadata-only message whose metadata carries the file's name
 * there. The receiving adapter takes the file by that name (a rename in its own
 * directory) and delivers the message with a DISK payload.
 *
 * - With `AfterSend::DISCARD`, the payload's file itself is handed over.
 * - With `AfterSend::RETAIN`, a clone of it is handed over (`DiskResource::clone()`),
 *   and the message is returned by `release_sent()` with its own file. On filesystems
 *   that cannot share blocks between files, the clone copies the file and blocks
 *   `send()`.
 * - An empty DISK payload hands over no file: the receiver gets a new, empty DISK
 *   payload.
 *
 * Once `send()` returns, the sender keeps nothing of a handed-over file: the file
 * belongs to the receiver's `DiskResource`, which removes it with its directory on
 * destruction if it was never adopted. The receiver's spill directory exists when the
 * file is moved into it, since the receiver cannot finish its exchange, let alone destroy
 * its buffer resource, before it received the message.
 *
 * The file is moved before the message is sent, so it is in place when the message
 * arrives. On NFS, the rename is applied by the server before it returns, and the
 * data is on the server since the file was closed after it was written. The receiver
 * looks the file up by a name it has never seen, so no cached negative lookup hides it.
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
     * this rank can access the spill directory of @p dst
     * (`RankTopology::can_read_spill_files()`) and it is on the same mount as this
     * rank's (`RankTopology::same_spill_mount()`), so that a file can be renamed into it.
     * Computed once, at construction.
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
     * @throw std::runtime_error if a file cannot be cloned or moved into the spill
     * directory of its destination.
     */
    void send(std::unique_ptr<Message> message) override;

    /**
     * @copydoc MetadataPayloadExchange::send(std::vector<std::unique_ptr<Message>>&&)
     *
     * If the call throws, every file moved into a destination's spill directory is moved
     * back (or, for a clone, removed), and @p messages is left in a valid but
     * unspecified state.
     *
     * @throw std::invalid_argument if a DISK payload is not sendable to its destination,
     * does not belong to the disk resource of `br`, or its file is not a regular file or
     * is already handed over, or if the wrapped exchange rejects a message.
     * @throw std::runtime_error if a file cannot be cloned or moved into the spill
     * directory of its destination.
     */
    void send(std::vector<std::unique_ptr<Message>>&& messages) override;

    /// @copydoc MetadataPayloadExchange::progress
    void progress() override;

    /**
     * @copydoc MetadataPayloadExchange::recv
     *
     * Also adopts the files that peers moved into this rank's spill directory, each with
     * a rename in that directory.
     *
     * If adopting a file fails, the call throws and the received messages are dropped.
     * The handed-over files of the dropped messages are removed.
     *
     * @throw std::invalid_argument if a handed-over file does not exist or its name is
     * malformed, or if this rank has no disk resource.
     * @throw std::runtime_error if a handed-over file cannot be renamed.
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
    /**
     * @brief Check the DISK payloads of @p messages before anything is handed over.
     *
     * The wrapped exchange checks everything else, before it sends anything.
     *
     * @param messages The messages to check.
     * @throw std::invalid_argument if a DISK payload is not sendable to its destination,
     * does not belong to the disk resource of `br_`, or its file is not a regular file or
     * is already handed over.
     */
    void validate_messages(std::vector<std::unique_ptr<Message>> const& messages) const;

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
