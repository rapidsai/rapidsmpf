/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cuda_runtime_api.h>
#include <sys/stat.h>
#include <unistd.h>

#include <rapidsmpf/coll/allgather.hpp>
#include <rapidsmpf/detail/rank_topology.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/rank_topology.hpp>
#include <rapidsmpf/system_info.hpp>
#include <rapidsmpf/utils/misc.hpp>

namespace rapidsmpf {

std::string_view RankTopology::to_string(FsType type) noexcept {
    switch (type) {
    case FsType::NONE:
        return "none";
    case FsType::LOCAL:
        return "local";
    case FsType::NETWORK:
        return "network";
    }
    return "unknown";
}

std::string_view RankTopology::RankInfo::hostname_view() const noexcept {
    return {hostname.data(), ::strnlen(hostname.data(), hostname.size())};
}

std::string_view RankTopology::RankInfo::gpu_pci_bus_id_view() const noexcept {
    return {
        gpu_pci_bus_id.data(), ::strnlen(gpu_pci_bus_id.data(), gpu_pci_bus_id.size())
    };
}

namespace {

using FsType = RankTopology::FsType;
using RankInfo = RankTopology::RankInfo;
using SpillDirInfo = RankTopology::SpillDirInfo;

/// Component count of @p prefix if it is a path prefix of @p path, else -1.
std::ptrdiff_t prefix_length(
    std::filesystem::path const& prefix, std::filesystem::path const& path
) {
    auto [prefix_end, _] = std::ranges::mismatch(prefix, path);
    return prefix_end == prefix.end() ? std::distance(prefix.begin(), prefix_end) : -1;
}

}  // namespace

RankTopology::SpillDirInfo detail::classify_spill_dir(
    std::filesystem::path const& dir, std::span<Mount const> mounts
) {
    Mount const* best = nullptr;
    std::ptrdiff_t best_len = -1;
    for (auto const& mount : mounts) {
        auto const len = prefix_length(
            std::filesystem::path{mount.mount_point}.lexically_normal(), dir
        );
        // A mount that isn't a prefix has length -1. On a tie the later mount is the one
        // in effect (an overmount), hence `>=`.
        if (len >= 0 && len >= best_len) {
            best = &mount;
            best_len = len;
        }
    }
    if (best == nullptr) {
        // No mount table: the mount is unknown, so no fingerprint.
        return {.mount_id = 0, .fs_type = FsType::LOCAL};
    }
    if (!is_network_fs(best->fs_type)) {
        // The mount ID is only unique within a mount namespace, which is also where a
        // local mount can be compared.
        return {
            .mount_id = fnv1a({best->fs_type, std::to_string(best->id), best->device}),
            .fs_type = FsType::LOCAL
        };
    }
    return {
        .mount_id = fnv1a({best->fs_type, best->source, best->root, best->mount_point}),
        .fs_type = FsType::NETWORK
    };
}

namespace {

/// The fixed-size part of the wire encoding of a `RankInfo`: flat and trivially copyable.
struct WireRankInfo {
    std::uint64_t node_id;
    std::uint64_t mount_ns;
    std::uint64_t mount_id;
    std::array<char, 65> hostname;
    Rank rank;
    std::int32_t gpu_device;
    std::array<char, 16> gpu_pci_bus_id;
    std::uint32_t uid;
    FsType fs_type;
};

static_assert(std::is_trivially_copyable_v<WireRankInfo>);

}  // namespace

std::vector<std::uint8_t> RankTopology::RankInfo::encode() const {
    auto const& info = *this;
    WireRankInfo wire;
    std::memset(&wire, 0, sizeof(wire));  // Zero the padding too: it goes on the wire.
    wire.node_id = info.node_id;
    wire.mount_ns = info.mount_ns;
    wire.mount_id = info.spill_dir.mount_id;
    wire.hostname = info.hostname;
    wire.rank = info.rank;
    wire.gpu_device = info.gpu_device;
    wire.gpu_pci_bus_id = info.gpu_pci_bus_id;
    wire.uid = info.uid;
    wire.fs_type = info.spill_dir.fs_type;

    auto const& path = info.spill_dir.path.native();
    std::vector<std::uint8_t> bytes(sizeof(WireRankInfo) + path.size());
    std::memcpy(bytes.data(), &wire, sizeof(WireRankInfo));
    std::memcpy(bytes.data() + sizeof(WireRankInfo), path.data(), path.size());
    return bytes;
}

RankTopology::RankInfo RankTopology::RankInfo::decode(
    std::span<std::uint8_t const> bytes
) {
    RAPIDSMPF_EXPECTS(
        bytes.size() >= sizeof(WireRankInfo),
        "RankInfo::decode: payload too small; all ranks must run the same build",
        std::runtime_error
    );
    WireRankInfo wire;
    std::memcpy(&wire, bytes.data(), sizeof(WireRankInfo));
    RAPIDSMPF_EXPECTS(
        static_cast<std::uint8_t>(wire.fs_type)
            <= static_cast<std::uint8_t>(FsType::NETWORK),
        "Invalid filesystem kind during RankInfo::decode",
        std::runtime_error
    );
    auto const tail = bytes.subspan(sizeof(WireRankInfo));

    RankTopology::RankInfo info{};
    info.node_id = wire.node_id;
    info.mount_ns = wire.mount_ns;
    info.spill_dir.mount_id = wire.mount_id;
    info.spill_dir.fs_type = wire.fs_type;
    info.spill_dir.path = std::filesystem::path{std::string{tail.begin(), tail.end()}};
    info.hostname = wire.hostname;
    info.rank = wire.rank;
    info.gpu_device = wire.gpu_device;
    info.gpu_pci_bus_id = wire.gpu_pci_bus_id;
    info.uid = wire.uid;
    return info;
}

namespace {

/// First line of a file, or "" if unreadable.
std::string read_first_line(char const* path) {
    std::ifstream file{path};
    std::string line;
    std::getline(file, line);
    return line;
}

/// Canonical form of @p spill_dir, which is where the files are. The directory exists
/// (`DiskResource` creates it); if it was removed since, fall back to a normalized
/// absolute path.
std::filesystem::path canonical_spill_dir(std::filesystem::path const& spill_dir) {
    std::error_code ec;
    auto dir = std::filesystem::canonical(spill_dir, ec);
    if (ec) {
        dir = std::filesystem::absolute(spill_dir).lexically_normal();
    }
    return dir;
}

/// Collect the `RankInfo` of the calling process. @p spill_dir is the canonical spill
/// directory, empty if the rank has no `DiskResource`.
RankInfo local_rank_info(Rank rank, std::filesystem::path const& spill_dir) {
    RankInfo info{};
    info.rank = rank;

    if (::gethostname(info.hostname.data(), info.hostname.size()) != 0) {
        info.hostname.fill('\0');
    }
    info.hostname.back() = '\0';
    // The kernel boot id identifies the machine, also across containers that share the
    // kernel but not the hostname. Fall back to the hostname if it cannot be read.
    auto const boot_id = read_first_line("/proc/sys/kernel/random/boot_id");
    info.node_id = boot_id.empty() ? fnv1a({info.hostname_view()}) : fnv1a({boot_id});

    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess) {
        device = -1;
        std::ignore = cudaGetLastError();  // Do not leave the error for later calls.
    }
    info.gpu_device = static_cast<std::int32_t>(device);
    if (device >= 0) {
        std::array<char, 16> bus_id{};  // "0000:01:00.0" plus the NUL.
        if (cudaDeviceGetPCIBusId(bus_id.data(), static_cast<int>(bus_id.size()), device)
            == cudaSuccess)
        {
            bus_id.back() = '\0';
            info.gpu_pci_bus_id = bus_id;
        } else {
            std::ignore = cudaGetLastError();
        }
    }

    info.uid = static_cast<std::uint32_t>(::geteuid());

    struct stat ns_stat{};
    if (::stat("/proc/self/ns/mnt", &ns_stat) == 0) {
        info.mount_ns = static_cast<std::uint64_t>(ns_stat.st_ino);
    }

    if (!spill_dir.empty()) {
        info.spill_dir = detail::classify_spill_dir(spill_dir, get_mounts());
        info.spill_dir.path = spill_dir;
    } else {
        info.spill_dir.fs_type = FsType::NONE;
    }
    return info;
}

/// Allgather the `RankInfo` of every rank (as raw metadata bytes), indexed by rank.
std::vector<RankInfo> allgather_rankinfo(
    std::shared_ptr<Communicator> const& comm,
    OpID op_id,
    BufferResource* br,
    RankInfo const& local
) {
    auto metadata = std::make_unique<std::vector<std::uint8_t>>(local.encode());
    auto res = br->reserve_or_fail(0, MemoryType::HOST);
    auto data = br->make_buffer(br->stream_pool()->get_stream(), std::move(res));

    coll::AllGather allgather{comm, op_id, br};
    allgather.insert(0, PackedData{std::move(metadata), std::move(data)});
    allgather.insert_finished();
    // With one insert per rank, ordered extraction puts rank `r`'s info at index `r`.
    auto const gathered = allgather.wait_and_extract(coll::AllGather::Ordered::YES);
    RAPIDSMPF_EXPECTS(
        std::cmp_equal(gathered.size(), comm->nranks()),
        "allgather_rankinfo: expected one RankInfo per rank, got "
            + std::to_string(gathered.size()),
        std::runtime_error
    );

    std::vector<RankInfo> ret;
    ret.reserve(gathered.size());
    for (auto const& packed : gathered) {
        ret.push_back(RankInfo::decode(*packed.metadata));
    }
    return ret;
}

}  // namespace

std::shared_ptr<RankTopology> RankTopology::create(
    std::shared_ptr<Communicator> const& comm, BufferResource* br, OpID op_id
) {
    RAPIDSMPF_EXPECTS(comm != nullptr, "comm cannot be null", std::invalid_argument);
    RAPIDSMPF_EXPECTS(br != nullptr, "br cannot be null", std::invalid_argument);

    auto const& disk = br->disk_resource();
    std::filesystem::path const spill_dir = disk != nullptr
                                                ? canonical_spill_dir(disk->directory())
                                                : std::filesystem::path{};
    RankInfo const local = local_rank_info(comm->rank(), spill_dir);

    // A single rank has nothing to gather. Skip setting up an AllGather, which would
    // reserve a zero-size buffer.
    if (comm->nranks() == 1) {
        return std::make_shared<RankTopology>(comm->rank(), std::vector<RankInfo>{local});
    }

    // The constructor checks `ranks[r].rank == r`.
    return std::make_shared<RankTopology>(
        comm->rank(), allgather_rankinfo(comm, op_id, br, local)
    );
}

std::shared_ptr<RankTopology const> create_and_attach_rank_topology(
    std::shared_ptr<Communicator> const& comm,
    std::shared_ptr<BufferResource> const& br,
    OpID op_id
) {
    std::shared_ptr<RankTopology const> topology =
        RankTopology::create(comm, br.get(), op_id);
    br->set_rank_topology(topology);
    return topology;
}

RankTopology::RankTopology(Rank rank, std::vector<RankInfo> ranks)
    : rank_{rank}, ranks_{std::move(ranks)} {
    auto const my_node = info(rank_).node_id;  // Throws if `rank` is out of range.
    RAPIDSMPF_EXPECTS(
        std::ranges::equal(
            ranks_ | std::views::transform(&RankInfo::rank),
            std::views::iota(Rank{0}, static_cast<Rank>(ranks_.size()))
        ),
        "RankTopology: ranks must be indexed by rank",
        std::invalid_argument
    );
    for (auto const& ri : ranks_) {
        if (ri.node_id == my_node) {
            if (ri.rank == rank_) {
                local_rank_idx_ = node_local_ranks_.size();
            }
            node_local_ranks_.push_back(ri.rank);
        }
    }
}

std::string RankTopology::str() const {
    std::stringstream ss;
    ss << "RankTopology(rank=" << rank_ << ", nranks=" << ranks_.size()
       << ", local_rank_idx=" << local_rank_idx_ << ", node_local_ranks=[";
    for (std::size_t i = 0; i < node_local_ranks_.size(); ++i) {
        ss << (i == 0 ? "" : ", ") << node_local_ranks_[i];
    }
    ss << "], ranks=[";
    for (std::size_t i = 0; i < ranks_.size(); ++i) {
        auto const& r = ranks_[i];
        ss << (i == 0 ? "" : ", ") << "{rank=" << r.rank << ", host=" << r.hostname_view()
           << ", uid=" << r.uid << ", gpu=" << r.gpu_device << " ("
           << r.gpu_pci_bus_id_view() << "), mount_ns=" << r.mount_ns
           << ", spill=" << to_string(r.spill_dir.fs_type)
           << ", spill_mount_id=" << r.spill_dir.mount_id
           << ", spill_dir=" << r.spill_dir.path << "}";
    }
    ss << "])";
    return ss.str();
}

}  // namespace rapidsmpf
