/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>

#include <rapidsmpf/communicator/metadata_payload_exchange/disk_handoff.hpp>
#include <rapidsmpf/disk/disk_buffer.hpp>
#include <rapidsmpf/disk/disk_resource.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/statistics.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::communicator {

namespace {

/**
 * @brief How a message sent over the wrapped exchange is encoded.
 *
 * Wire format of the metadata: [metadata][PLAIN], or for a handed-over file
 * [metadata][path][path_len (4)][HANDOFF].
 */
enum class Encoding : std::uint8_t {
    PLAIN = 0,  ///< The message as sent, payload included if any.
    HANDOFF = 1,  ///< Metadata-only; the payload is the file at the given path.
};

/// Copy @p metadata and append the trailer, with @p path if non-empty.
std::vector<std::uint8_t> encode(
    std::vector<std::uint8_t> const& metadata, std::filesystem::path const& path
) {
    auto const& native = path.native();
    std::vector<std::uint8_t> ret;
    if (native.empty()) {
        ret.reserve(metadata.size() + 1);
        ret.insert(ret.end(), metadata.begin(), metadata.end());
        ret.push_back(static_cast<std::uint8_t>(Encoding::PLAIN));
        return ret;
    }
    auto const path_len = safe_cast<std::uint32_t>(native.size());
    ret.resize(metadata.size() + native.size() + sizeof(path_len) + 1);
    auto* out = ret.data();
    out = std::ranges::copy(metadata, out).out;
    std::memcpy(out, native.data(), native.size());
    out += native.size();
    std::memcpy(out, &path_len, sizeof(path_len));
    out += sizeof(path_len);
    *out = static_cast<std::uint8_t>(Encoding::HANDOFF);
    return ret;
}

/**
 * @brief Strip the trailer from @p metadata in place.
 *
 * @return The path of the handed-over file, or an empty path if there is none.
 * @throw std::logic_error if the trailer is truncated or malformed.
 */
std::filesystem::path decode_trailer(std::vector<std::uint8_t>& metadata) {
    RAPIDSMPF_EXPECTS(!metadata.empty(), "Truncated disk handoff trailer");
    auto const encoding = static_cast<Encoding>(metadata.back());
    metadata.pop_back();
    if (encoding == Encoding::PLAIN) {
        return {};
    }
    RAPIDSMPF_EXPECTS(encoding == Encoding::HANDOFF, "Malformed disk handoff trailer");
    std::uint32_t path_len;
    RAPIDSMPF_EXPECTS(
        metadata.size() >= sizeof(path_len), "Truncated disk handoff trailer"
    );
    std::size_t end = metadata.size() - sizeof(path_len);
    std::memcpy(&path_len, metadata.data() + end, sizeof(path_len));
    RAPIDSMPF_EXPECTS(path_len > 0 && path_len <= end, "Malformed disk handoff trailer");
    end -= path_len;
    std::filesystem::path path{
        std::string{reinterpret_cast<char const*>(metadata.data() + end), path_len}
    };
    metadata.resize(end);
    return path;
}

/// Strip the trailer from @p received and adopt its handed-over file into @p br, if any.
std::unique_ptr<MetadataPayloadExchange::Message> decode(
    std::unique_ptr<MetadataPayloadExchange::Message> received, BufferResource& br
) {
    auto metadata = received->release_metadata();
    auto const path = decode_trailer(metadata);
    auto ret = std::make_unique<MetadataPayloadExchange::Message>(
        received->peer_rank(), std::move(metadata), received->release_data()
    );
    if (!path.empty()) {
        RAPIDSMPF_EXPECTS(
            ret->data() == nullptr,
            "a handed-over message must not carry a payload",
            std::logic_error
        );
        auto buffer = br.adopt_disk_file(path, br.stream_pool()->get_stream());
        br.statistics()->add_bytes_stat(
            "metadata-payload-exchange-disk-handoff-received", buffer->size
        );
        ret->set_data(std::move(buffer));
    }
    return ret;
}

/// Whether @p message has a non-empty DISK payload, which is handed over by path.
bool is_handoff(MetadataPayloadExchange::Message const& message) {
    auto const* data = message.data();
    return data != nullptr && data->mem_type() == MemoryType::DISK && data->size > 0;
}

/// A handed-over file. Undoing removes a clone or renames the original back. The
/// destructor undoes unless `dismiss()`ed.
class UndoablePath {
  public:
    UndoablePath() = default;

    /// Mark the file of @p message's non-empty DISK payload, or a clone if RETAIN.
    [[nodiscard]] static UndoablePath hand_over(
        MetadataPayloadExchange::Message const& message
    ) {
        auto const& data = *message.data();
        auto const& disk = *data.get_storage<Buffer::DiskBufferT>();
        auto const& resource = *disk.disk_resource();
        if (message.after_send() == MetadataPayloadExchange::AfterSend::DISCARD) {
            return UndoablePath{resource.mark_handed_over(disk.path()), disk.path()};
        }
        UndoablePath ret{resource.clone(disk.path(), data.stream()), {}};
        ret.marked_ = resource.mark_handed_over(ret.marked_);
        return ret;
    }

    ~UndoablePath() noexcept {
        if (armed_) {
            undo();
        }
    }

    UndoablePath(UndoablePath&& other) noexcept
        : marked_{std::exchange(other.marked_, {})},
          original_{std::exchange(other.original_, {})},
          armed_{std::exchange(other.armed_, true)} {}

    UndoablePath& operator=(UndoablePath&& other) noexcept {
        if (this != &other) {
            if (armed_) {
                undo();
            }
            marked_ = std::exchange(other.marked_, {});
            original_ = std::exchange(other.original_, {});
            armed_ = std::exchange(other.armed_, true);
        }
        return *this;
    }

    UndoablePath(UndoablePath const&) = delete;
    UndoablePath& operator=(UndoablePath const&) = delete;

    /// The marked path, or empty if none.
    [[nodiscard]] std::filesystem::path const& path() const noexcept {
        return marked_;
    }

    /// Whether the original file is handed over, not a clone.
    [[nodiscard]] bool hands_over_original() const noexcept {
        return !original_.empty();
    }

    /// Disable the undo in the destructor; `undo()` still works.
    void dismiss() noexcept {
        armed_ = false;
    }

    /// Undo the handoff, once.
    void undo() noexcept {
        if (marked_.empty()) {
            return;
        }
        std::error_code ignored;
        if (original_.empty()) {
            std::filesystem::remove(marked_, ignored);
        } else {
            std::filesystem::rename(marked_, original_, ignored);
        }
        marked_.clear();
        original_.clear();
    }

  private:
    UndoablePath(std::filesystem::path marked, std::filesystem::path original) noexcept
        : marked_{std::move(marked)}, original_{std::move(original)} {}

    std::filesystem::path marked_;
    std::filesystem::path original_;  ///< Empty for a clone.
    bool armed_{true};
};

/// Sent over the wrapped exchange in place of the caller's message, which it holds so
/// that `release_sent()` can return it unchanged.
class Carrier final : public MetadataPayloadExchange::Message {
  public:
    /// Takes a non-DISK payload of @p original. Dismisses @p handoff: once sent, the
    /// file belongs to the receiver.
    Carrier(
        std::unique_ptr<Message> original,
        std::vector<std::uint8_t> metadata,
        UndoablePath handoff
    )
        : Message{original->peer_rank(), std::move(metadata), nullptr, original->after_send()},
          original_{std::move(original)},
          handoff_{std::move(handoff)} {
        handoff_.dismiss();
        // A zero-size DISK payload is not sent at all, as by the wrapped exchange.
        if (original_->data() != nullptr
            && original_->data()->mem_type() != MemoryType::DISK)
        {
            set_data(original_->release_data());
        }
    }

    /// Release, not delete, a handed-over original file.
    ~Carrier() noexcept override {
        if (original_ != nullptr && handoff_.hands_over_original()) {
            try {
                std::ignore =
                    BufferResource::release_disk_file(original_->release_data());
            } catch (...) {  // NOLINT(bugprone-empty-catch)
                // Leaking the buffer's ownership of the file is the safe outcome.
            }
        }
    }

    Carrier(Carrier&&) = delete;
    Carrier& operator=(Carrier&&) = delete;
    Carrier(Carrier const&) = delete;
    Carrier& operator=(Carrier const&) = delete;

    /// Return the caller's message with its payload.
    [[nodiscard]] std::unique_ptr<Message> unwrap() {
        if (data() != nullptr) {
            original_->set_data(release_data());
        }
        return std::move(original_);
    }

    /// Undo the handoff after a rejected send.
    void undo() noexcept {
        handoff_.undo();
    }

  private:
    std::unique_ptr<Message> original_;
    UndoablePath handoff_;
};

}  // namespace

DiskHandoffExchange::DiskHandoffExchange(
    std::unique_ptr<MetadataPayloadExchange> inner, BufferResource* br
)
    : inner_{std::move(inner)}, br_{br} {
    RAPIDSMPF_EXPECTS(
        inner_ != nullptr, "the wrapped exchange cannot be null", std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        br_ != nullptr, "the buffer resource cannot be null", std::invalid_argument
    );
    topology_ = br_->rank_topology();
    RAPIDSMPF_EXPECTS(
        topology_ != nullptr,
        "the buffer resource has no rank topology attached",
        std::invalid_argument
    );
}

DiskHandoffExchange::~DiskHandoffExchange() noexcept = default;

std::span<MemoryType const> DiskHandoffExchange::sendable_memory_types(Rank dst) const {
    return topology_->can_read_spill_files(dst)
               ? std::span<MemoryType const>{MEMORY_TYPES}
               : inner_->sendable_memory_types(dst);
}

void DiskHandoffExchange::send(std::unique_ptr<Message> message) {
    std::vector<std::unique_ptr<Message>> messages;
    messages.push_back(std::move(message));
    send(std::move(messages));
}

void DiskHandoffExchange::send(std::vector<std::unique_ptr<Message>>&& messages) {
    // The wrapped exchange checks everything else, before it sends anything.
    for (auto const& message : messages) {
        // A zero-size DISK payload is not sent at all, so it has no file to hand over.
        if (!is_handoff(*message)) {
            continue;
        }
        auto const* data = message->data();
        RAPIDSMPF_EXPECTS(
            contains(sendable_memory_types(message->peer_rank()), MemoryType::DISK),
            "the payload's memory type is not sendable to its destination",
            std::invalid_argument
        );
        auto const& disk = *data->get_storage<Buffer::DiskBufferT>();
        // The topology describes the files of `br_`'s disk resource only.
        RAPIDSMPF_EXPECTS(
            disk.disk_resource() == br_->disk_resource(),
            "a DISK payload must belong to the disk resource of the exchange",
            std::invalid_argument
        );
        // Check what `clone()` and `mark_handed_over()` require of the payload's file,
        // so that below only I/O can fail.
        RAPIDSMPF_EXPECTS(
            std::filesystem::is_regular_file(disk.path())
                && !disk.path().native().ends_with(DiskResource::handoff_suffix),
            "the file of a DISK payload is missing, not a regular file, or already "
            "handed over: "
                + disk.path().string(),
            std::invalid_argument
        );
    }

    // On failure, every handoff is undone, so no file is left marked for a receiver
    // that never gets it. `messages` is left in a valid but unspecified state.
    std::vector<std::unique_ptr<Message>> carriers;
    std::vector<std::size_t> handed_over_sizes;
    carriers.reserve(messages.size());
    try {
        for (auto& message : messages) {
            // Undoes the handoff if this message's carrier is not created.
            UndoablePath handoff;
            if (is_handoff(*message)) {
                // The receiver takes ownership of the handed-over file.
                handoff = UndoablePath::hand_over(*message);
                handed_over_sizes.push_back(message->data()->size);
            }
            auto metadata = encode(message->metadata(), handoff.path());
            // `message` is unchanged unless its carrier was created.
            carriers.push_back(
                std::make_unique<Carrier>(
                    std::move(message), std::move(metadata), std::move(handoff)
                )
            );
        }
        inner_->send(std::move(carriers));
    } catch (...) {
        // The wrapped exchange rejects a call before it takes any carrier.
        for (auto& carrier : carriers) {
            static_cast<Carrier&>(*carrier).undo();
        }
        throw;
    }
    // TODO: add a cumalative stat for the total handed-over size, and a count of
    // handoffs.
    for (auto size : handed_over_sizes) {
        br_->statistics()->add_bytes_stat(
            "metadata-payload-exchange-disk-handoff-sent", size
        );
    }
    messages.clear();
}

void DiskHandoffExchange::progress() {
    inner_->progress();
}

std::vector<std::unique_ptr<MetadataPayloadExchange::Message>>
DiskHandoffExchange::recv() {
    auto ret = inner_->recv();
    for (auto& message : ret) {
        message = decode(std::move(message), *br_);
    }
    return ret;
}

std::vector<std::unique_ptr<MetadataPayloadExchange::Message>>
DiskHandoffExchange::release_sent() {
    auto ret = inner_->release_sent();
    for (auto& message : ret) {
        auto* carrier = dynamic_cast<Carrier*>(message.get());
        RAPIDSMPF_EXPECTS(
            carrier != nullptr,
            "the wrapped exchange released a message it was not sent",
            std::logic_error
        );
        message = carrier->unwrap();
    }
    return ret;
}

void DiskHandoffExchange::finish() {
    inner_->finish();
}

bool DiskHandoffExchange::is_finished() const {
    return inner_->is_finished();
}

bool DiskHandoffExchange::is_idle() const {
    return inner_->is_idle();
}

std::unique_ptr<MetadataPayloadExchange> with_disk_handoff(
    std::unique_ptr<MetadataPayloadExchange> exchange, BufferResource* br
) {
    RAPIDSMPF_EXPECTS(
        br != nullptr, "the buffer resource cannot be null", std::invalid_argument
    );
    // Decide from the topology, which is the same on every rank, so that every rank
    // makes the same choice: wrapping changes the wire format. Without any disk, no rank
    // can send a DISK payload.
    auto const topology = br->rank_topology();
    if (topology == nullptr || std::ranges::none_of(topology->ranks(), [](auto const& r) {
            return r.has_disk();
        }))
    {
        return exchange;
    }
    return std::make_unique<DiskHandoffExchange>(std::move(exchange), br);
}

}  // namespace rapidsmpf::communicator
