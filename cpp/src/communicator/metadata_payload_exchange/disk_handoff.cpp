/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <utility>

#include <fcntl.h>
#include <unistd.h>

#include <rapidsmpf/communicator/metadata_payload_exchange/disk_handoff.hpp>
#include <rapidsmpf/disk/disk_buffer.hpp>
#include <rapidsmpf/disk/disk_resource.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/statistics.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf::communicator {

namespace {

/// Suffix of a file moved into a peer's spill directory but not yet adopted by it.
constexpr std::string_view handoff_suffix = ".handoff";

/// Whether @p name can be the name of a handed-over file: a single path component, so
/// that a peer cannot name a file outside the directory, that ends with `handoff_suffix`
/// and is longer than it. `.` and `..` are single components too, but lack the suffix.
bool is_handoff_name(std::string_view name) noexcept {
    try {
        std::filesystem::path const file{name};
        return file == file.filename() && name.size() > handoff_suffix.size()
               && name.ends_with(handoff_suffix);
    } catch (...) {
        return false;
    }
}

/**
 * @brief Move @p path, a file of @p disk, into @p dst_dir under a new name ending in
 * `handoff_suffix`, never replacing a file.
 *
 * @return The new name.
 * @throws std::invalid_argument if @p path is not a regular file directly under
 *         `disk.directory()`, or is already handed over.
 * @throws std::runtime_error if the rename fails; @p path is then left in place.
 */
std::string hand_over_file(
    DiskResource const& disk,
    std::filesystem::path const& path,
    std::filesystem::path const& dst_dir
) {
    RAPIDSMPF_EXPECTS(
        std::filesystem::is_regular_file(path),
        "cannot hand over " + path.string() + ": not a regular file",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        !is_handoff_name(path.filename().native()),
        "cannot hand over " + path.string() + ": already handed over",
        std::invalid_argument
    );
    // Compare directories by device and inode, so that equivalent spellings match.
    std::error_code ec;
    auto const parent = std::filesystem::absolute(path, ec).parent_path();
    RAPIDSMPF_EXPECTS(
        !ec && std::filesystem::equivalent(parent, disk.directory(), ec),
        "cannot hand over " + path.string() + ": not a file of "
            + disk.directory().string(),
        std::invalid_argument
    );
    // The name of the directory is unique among the directories created from the same
    // prefix, and the file name is unique in it. A collision with a resource created
    // from another prefix fails below instead of replacing a file.
    auto name = disk.directory().filename().string() + "-" + path.filename().string()
                + std::string{handoff_suffix};
    auto const dst = dst_dir / name;
    // Rename without replacing an existing file, or link and unlink where
    // `RENAME_NOREPLACE` is unsupported (NFS). On error, `path` is left in place.
    // Returns the error number, or 0 on success.
    auto const rename_no_replace = [&]() -> int {
        if (::renameat2(AT_FDCWD, path.c_str(), AT_FDCWD, dst.c_str(), RENAME_NOREPLACE)
            == 0)
        {
            return 0;
        }
        if (errno != EINVAL && errno != ENOSYS) {
            return errno;
        }
        if (::link(path.c_str(), dst.c_str()) != 0) {
            return errno;
        }
        if (::unlink(path.c_str()) != 0) {
            auto const err = errno;
            ::unlink(dst.c_str());  // Our own link.
            return err;
        }
        return 0;
    };
    auto const err = rename_no_replace();
    RAPIDSMPF_EXPECTS(
        err == 0,
        "failed to hand over " + path.string() + " to " + dst.string() + ": "
            + std::strerror(err),
        std::runtime_error
    );

    return name;
}

/**
 * @brief Take ownership of the file handed over to @p disk as @p name, renaming it to a
 * new unique path in the same directory, which drops the `handoff_suffix`.
 *
 * @throws std::invalid_argument if @p name is malformed or no regular file of that name
 *         was handed over.
 * @throws std::runtime_error if the rename fails.
 */
std::filesystem::path adopt_handed_over(DiskResource const& disk, std::string_view name) {
    RAPIDSMPF_EXPECTS(
        is_handoff_name(name),
        "not the name of a handed-over file: " + std::string{name},
        std::invalid_argument
    );
    auto const path = disk.directory() / name;
    std::error_code ec;
    RAPIDSMPF_EXPECTS(
        std::filesystem::symlink_status(path, ec).type()
            == std::filesystem::file_type::regular,
        "no regular file was handed over as " + path.string(),
        std::invalid_argument
    );
    // Both paths are in the same directory, so this is a rename, which replaces the
    // reserved file and drops the suffix.
    auto new_path = disk.create_unique_path();
    std::filesystem::rename(path, new_path, ec);
    if (ec) {
        std::error_code ignored;
        std::filesystem::remove(new_path, ignored);
        RAPIDSMPF_FAIL(
            "failed to adopt " + path.string() + ": " + ec.message(), std::runtime_error
        );
    }
    return new_path;
}

/**
 * @brief How a message sent over the wrapped exchange is encoded.
 *
 * Wire format of the metadata: [metadata][PLAIN], [metadata][EMPTY_DISK], or for a
 * handed-over file [metadata][name][name_len (4)][HANDOFF].
 */
enum class Encoding : std::uint8_t {
    PLAIN = 0,  ///< The message as sent, payload included if any.
    /// Metadata-only; the payload is the file of the given name, which the sender moved
    /// into the receiver's spill directory.
    HANDOFF = 1,
    EMPTY_DISK = 2,  ///< Metadata-only; the payload is an empty DISK buffer.
};

/// Copy @p metadata and append the trailer, with @p name if @p encoding is `HANDOFF`.
std::vector<std::uint8_t> encode(
    std::vector<std::uint8_t> const& metadata, Encoding encoding, std::string_view name
) {
    std::vector<std::uint8_t> ret;
    if (encoding != Encoding::HANDOFF) {
        ret.reserve(metadata.size() + 1);
        ret.insert(ret.end(), metadata.begin(), metadata.end());
        ret.push_back(static_cast<std::uint8_t>(encoding));
        return ret;
    }
    auto const name_len = safe_cast<std::uint32_t>(name.size());
    ret.resize(metadata.size() + name.size() + sizeof(name_len) + 1);
    auto* out = ret.data();
    out = std::ranges::copy(metadata, out).out;
    std::memcpy(out, name.data(), name.size());
    out += name.size();
    std::memcpy(out, &name_len, sizeof(name_len));
    out += sizeof(name_len);
    *out = static_cast<std::uint8_t>(Encoding::HANDOFF);
    return ret;
}

/// The trailer of a message received over the wrapped exchange.
struct Trailer {
    Encoding encoding;
    std::string_view name;  ///< Views the metadata. Empty unless `HANDOFF`.
    std::size_t metadata_size;  ///< The size of the metadata without the trailer.
};

/**
 * @brief Read the trailer of @p metadata, without changing it.
 *
 * @throw std::logic_error if the trailer is truncated or malformed.
 */
Trailer decode_trailer(std::vector<std::uint8_t> const& metadata) {
    RAPIDSMPF_EXPECTS(!metadata.empty(), "Truncated disk handoff trailer");
    auto const encoding = static_cast<Encoding>(metadata.back());
    std::size_t end = metadata.size() - 1;
    if (encoding == Encoding::PLAIN || encoding == Encoding::EMPTY_DISK) {
        return {.encoding = encoding, .name = {}, .metadata_size = end};
    }
    RAPIDSMPF_EXPECTS(encoding == Encoding::HANDOFF, "Malformed disk handoff trailer");
    std::uint32_t name_len;
    RAPIDSMPF_EXPECTS(end >= sizeof(name_len), "Truncated disk handoff trailer");
    end -= sizeof(name_len);
    std::memcpy(&name_len, metadata.data() + end, sizeof(name_len));
    RAPIDSMPF_EXPECTS(name_len > 0 && name_len <= end, "Malformed disk handoff trailer");
    end -= name_len;
    return {
        .encoding = encoding,
        .name =
            std::string_view{
                reinterpret_cast<char const*>(metadata.data() + end), name_len
            },
        .metadata_size = end
    };
}

/**
 * @brief Strip the trailer from @p received and give it its DISK payload, if any.
 *
 * @p received is left unchanged if this throws, so that its trailer can still be read.
 */
std::unique_ptr<MetadataPayloadExchange::Message> decode(
    MetadataPayloadExchange::Message& received, BufferResource& br
) {
    // `trailer.name` views the metadata, which is released only after the file is
    // adopted.
    auto const trailer = decode_trailer(received.metadata());
    RAPIDSMPF_EXPECTS(
        trailer.encoding == Encoding::PLAIN || received.data() == nullptr,
        "a message with a DISK payload must not carry another payload",
        std::logic_error
    );
    std::unique_ptr<Buffer> buffer;
    switch (trailer.encoding) {
    case Encoding::PLAIN:
        buffer = received.release_data();
        break;
    case Encoding::HANDOFF:
        {
            auto const* disk = br.disk_resource().get();
            RAPIDSMPF_EXPECTS(
                disk != nullptr,
                "received a DISK payload without a disk resource",
                std::invalid_argument
            );
            // The sender moved the file into this rank's spill directory before it sent
            // the message, so the file is there, under its handed-over name.
            buffer = br.adopt_disk_file(
                adopt_handed_over(*disk, trailer.name), br.stream_pool()->get_stream()
            );
        }
        br.statistics()->add_bytes_stat(
            "metadata-payload-exchange-disk-handoff-received", buffer->size
        );
        break;
    case Encoding::EMPTY_DISK:
        {
            auto reservation = br.reserve_or_fail(0, MemoryType::DISK);
            buffer = br.make_buffer(0, br.stream_pool()->get_stream(), reservation);
            break;
        }
    }
    auto metadata = received.release_metadata();
    metadata.resize(trailer.metadata_size);
    return std::make_unique<MetadataPayloadExchange::Message>(
        received.peer_rank(), std::move(metadata), std::move(buffer)
    );
}

/// Whether @p message has a DISK payload.
bool has_disk_payload(MetadataPayloadExchange::Message const& message) {
    auto const* data = message.data();
    return data != nullptr && data->mem_type() == MemoryType::DISK;
}

/// Whether @p message has a non-empty DISK payload, which is handed over by path.
bool is_handoff(MetadataPayloadExchange::Message const& message) {
    return has_disk_payload(message) && message.data()->size > 0;
}

/// Sent over the wrapped exchange in place of the caller's message, which it holds so
/// that `release_sent()` can return it unchanged. Holds the handoff of the message's
/// DISK payload, if any, so that a rejected send can undo it.
class Carrier final : public MetadataPayloadExchange::Message {
  public:
    /**
     * @brief Hand over the non-empty DISK payload of @p original, or a clone of it if
     * RETAIN, into its destination's spill directory, and wrap @p original.
     *
     * @p original is moved from only on success. On failure, the handoff is undone.
     */
    [[nodiscard]] static std::unique_ptr<Message> create(
        std::unique_ptr<Message>& original, RankTopology const& topology
    ) {
        Handoff handoff;
        auto encoding = Encoding::PLAIN;
        if (is_handoff(*original)) {
            // The receiver owns the file once it is in its spill directory.
            handoff = hand_over(
                *original->data(),
                original->after_send(),
                topology.info(original->peer_rank()).spill_dir.path
            );
            encoding = Encoding::HANDOFF;
        } else if (has_disk_payload(*original)) {
            encoding = Encoding::EMPTY_DISK;
        }
        try {
            auto metadata =
                encode(original->metadata(), encoding, handoff.moved.filename().native());
            return std::unique_ptr<Carrier>{
                new Carrier{std::move(original), std::move(metadata), std::move(handoff)}
            };
        } catch (...) {
            undo(handoff);
            throw;
        }
    }

    /// Release, not delete, a handed-over original file.
    ~Carrier() noexcept override {
        if (original_ != nullptr && !handoff_.original.empty()) {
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
        undo(handoff_);
    }

  private:
    /// A file handed over to another rank's spill directory.
    struct Handoff {
        std::filesystem::path moved;  ///< The file in the receiver's spill directory.
        std::filesystem::path original;  ///< Where it was moved from. Empty for a clone.
    };

    /// Move the file of the non-empty DISK buffer @p data, or a clone of it if
    /// @p after_send is RETAIN, into @p dst_dir.
    [[nodiscard]] static Handoff hand_over(
        Buffer const& data,
        MetadataPayloadExchange::AfterSend after_send,
        std::filesystem::path const& dst_dir
    ) {
        auto const& disk = *data.get_storage<Buffer::DiskBufferT>();
        auto const& resource = *disk.disk_resource();
        // Writes to the file are complete once its stream is.
        data.stream().sync();
        if (after_send == MetadataPayloadExchange::AfterSend::DISCARD) {
            return {
                .moved = dst_dir / hand_over_file(resource, disk.path(), dst_dir),
                .original = disk.path()
            };
        }
        // The clone is removed if handing it over fails.
        auto const clone = resource.clone(disk.path(), data.stream());
        try {
            return {
                .moved = dst_dir / hand_over_file(resource, clone, dst_dir),
                .original = {}
            };
        } catch (...) {
            std::error_code ignored;
            std::filesystem::remove(clone, ignored);
            throw;
        }
    }

    /// Undo @p handoff, once: move the original back, or remove the clone.
    static void undo(Handoff& handoff) noexcept {
        if (handoff.moved.empty()) {
            return;
        }
        std::error_code ignored;
        if (handoff.original.empty()) {
            std::filesystem::remove(handoff.moved, ignored);
        } else {
            std::filesystem::rename(handoff.moved, handoff.original, ignored);
        }
        handoff = {};
    }

    /// Takes a non-DISK payload of @p original.
    Carrier(
        std::unique_ptr<Message> original,
        std::vector<std::uint8_t> metadata,
        Handoff handoff
    )
        : Message{original->peer_rank(), std::move(metadata), nullptr, original->after_send()},
          original_{std::move(original)},
          handoff_{std::move(handoff)} {
        // A DISK payload is not sent: it is handed over by path, or recreated empty.
        if (original_->data() != nullptr
            && original_->data()->mem_type() != MemoryType::DISK)
        {
            set_data(original_->release_data());
        }
    }

    std::unique_ptr<Message> original_;
    Handoff handoff_;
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
    // DISK is added to the types of the wrapped exchange for every destination whose
    // spill directory this rank can access and move files into with a rename, which
    // implies that both ranks have a disk resource.
    auto const nranks = safe_cast<Rank>(topology_->ranks().size());
    auto const self = topology_->local().rank;
    sendable_.reserve(static_cast<std::size_t>(nranks));
    for (Rank dst = 0; dst < nranks; ++dst) {
        auto const inner_types = inner_->sendable_memory_types(dst);
        auto& types = sendable_.emplace_back(inner_types.begin(), inner_types.end());
        if (topology_->can_read_spill_files(dst, self)
            && topology_->same_spill_mount(self, dst)
            && !topology_->info(dst).spill_dir.path.empty()
            && !contains(types, MemoryType::DISK))
        {
            types.push_back(MemoryType::DISK);
        }
    }
}

DiskHandoffExchange::~DiskHandoffExchange() noexcept = default;

std::span<MemoryType const> DiskHandoffExchange::sendable_memory_types(Rank dst) const {
    return sendable_.at(safe_cast<std::size_t>(dst));
}

void DiskHandoffExchange::validate_messages(
    std::vector<std::unique_ptr<Message>> const& messages
) const {
    for (auto const& message : messages) {
        if (!has_disk_payload(*message)) {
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
        // A zero-size DISK payload has no file to hand over.
        if (data->size == 0) {
            continue;
        }
        // Check what `clone()` and `hand_over()` require of the payload's file, so that
        // below only I/O can fail.
        RAPIDSMPF_EXPECTS(
            std::filesystem::is_regular_file(disk.path())
                && !is_handoff_name(disk.path().filename().native()),
            "the file of a DISK payload is missing, not a regular file, or already "
            "handed over: "
                + disk.path().string(),
            std::invalid_argument
        );
    }
}

void DiskHandoffExchange::send(std::unique_ptr<Message> message) {
    std::vector<std::unique_ptr<Message>> messages;
    messages.push_back(std::move(message));
    send(std::move(messages));
}

void DiskHandoffExchange::send(std::vector<std::unique_ptr<Message>>&& messages) {
    validate_messages(messages);

    // On failure, every handoff is undone, so no file is left marked for a receiver
    // that never gets it. `messages` is left in a valid but unspecified state.
    std::vector<std::unique_ptr<Message>> carriers;
    std::vector<std::size_t> handed_over_sizes;
    carriers.reserve(messages.size());
    handed_over_sizes.reserve(messages.size());
    try {
        for (auto& message : messages) {
            auto const handed_over_size =
                is_handoff(*message) ? message->data()->size : 0;
            // `message` is unchanged unless its carrier was created. `carriers` has room
            // for it, so the carrier, and with it the handoff, is not lost.
            carriers.push_back(Carrier::create(message, *topology_));
            if (handed_over_size > 0) {
                handed_over_sizes.push_back(handed_over_size);
            }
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
    std::size_t i = 0;
    try {
        for (; i < ret.size(); ++i) {
            ret[i] = decode(*ret[i], *br_);
        }
    } catch (...) {
        // Messages before `i` are decoded and drop their adopted files with `ret`. The
        // rest are not, so remove their handed-over files now rather than in
        // `~DiskResource`, since this rank may keep spilling for a long time.
        for (; i < ret.size(); ++i) {
            try {
                auto const name = decode_trailer(ret[i]->metadata()).name;
                auto const* disk = br_->disk_resource().get();
                if (disk != nullptr && is_handoff_name(name)) {
                    auto const path = disk->directory() / name;
                    std::error_code ec;
                    if (std::filesystem::symlink_status(path, ec).type()
                        == std::filesystem::file_type::regular)
                    {
                        std::filesystem::remove(path, ec);
                    }
                }
            } catch (...) {  // NOLINT(bugprone-empty-catch)
                // A malformed trailer has no file to remove.
            }
        }
        throw;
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
