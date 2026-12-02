/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <rapidsmpf/communicator/communicator.hpp>

namespace rapidsmpf {

class BufferResource;

/**
 * @brief How the ranks of a communicator are placed relative to each other.
 *
 * Every rank holds the `RankInfo` of all ranks. From it, a rank can find which ranks
 * share its node, and whether another rank can read the spill files it writes. The latter
 * is the basis for handing disk buffers over by path instead of sending their bytes.
 *
 * Spill-file visibility is decided by a rule, not by testing files. The calling rank is
 * the owner of the files and must have a `DiskResource`. Another rank, the `reader`, can
 * read them if either
 *  - the reader is on the same node and in the same mount namespace as the owner (the
 *    reader needs no `DiskResource` of its own), or
 *  - the spill directories of both ranks are on the same network mount (same filesystem
 *    type, source, mount root and mount point), so the reader needs a `DiskResource` too.
 *
 * The spill directory is classified by its canonical path (symlinks resolved), because
 * that is where the files are. A node-local symlink into a network mount is therefore
 * classified by the mount it points to. Visibility holds for the canonical path only, so
 * a rank that hands over a file must send the canonical path (the canonical directory
 * from `std::filesystem::weakly_canonical()`, joined with the file name), not the
 * spelling of `DiskResource::directory()`.
 *
 * The rule can be wrong, for example when two mount namespaces bind-mount the same
 * directory. Users of the result must be able to fall back to sending the data.
 */
class RankTopology {
  public:
    /**
     * @brief Kind of filesystem that holds a rank's spill directory.
     */
    enum class FsType : std::uint8_t {
        NONE,  ///< The rank has no `DiskResource`.
        LOCAL,  ///< The spill directory is on a node-local filesystem.
        NETWORK,  ///< The spill directory is on a network filesystem (NFS, Lustre, ...).
    };

    /**
     * @brief Get the name of a filesystem kind.
     *
     * @param type The filesystem kind.
     * @return "none", "local" or "network".
     */
    [[nodiscard]] static std::string_view to_string(FsType type) noexcept;

    /**
     * @brief Filesystem kind and mount fingerprint of a rank's spill directory.
     */
    struct SpillDirInfo {
        /// Fingerprint of the network mount holding the spill directory: a hash of the
        /// filesystem type, the mount source, the mount root (which tells bind mounts of
        /// different subdirectories of one export apart) and the mount point. Two ranks
        /// with the same non-zero value see the same files at the same canonical absolute
        /// paths (symlinks resolved, see `RankTopology`). Zero unless
        /// `fs_type == FsType::NETWORK`.
        std::uint64_t mount_id;

        /// Kind of filesystem holding the spill directory.
        FsType fs_type;
    };

    /**
     * @brief Per-rank information exchanged when building a `RankTopology`.
     *
     * The struct is flat and trivially copyable so that it can be exchanged as raw bytes.
     * All ranks must therefore run the same build on the same ABI.
     */
    struct RankInfo {
        /// Identifies the node: a hash of the kernel boot id, so ranks in different
        /// containers on the same machine share a node. Falls back to a hash of the
        /// hostname if the boot id cannot be read.
        std::uint64_t node_id;

        /// Mount-namespace id (inode of `/proc/self/ns/mnt`). Processes on the same node
        /// but in different containers usually have different mount namespaces, and may
        /// see different files at the same path.
        std::uint64_t mount_ns;

        /// Filesystem kind and mount fingerprint of the spill directory.
        SpillDirInfo spill_dir;

        /// Hostname, NUL-terminated (`HOST_NAME_MAX + 1` bytes). Used for diagnostics
        /// only.
        std::array<char, 65> hostname;

        /// The rank this information describes.
        Rank rank;

        /// CUDA device ordinal of the rank (`cudaGetDevice()`), or -1 if it has none. The
        /// ordinal is relative to the rank's `CUDA_VISIBLE_DEVICES`.
        std::int32_t gpu_device;

        /**
         * @brief Get the hostname.
         *
         * @return A view of the NUL-terminated hostname.
         */
        [[nodiscard]] std::string_view hostname_view() const noexcept;

        /**
         * @brief Whether the rank has a `DiskResource`.
         *
         * @return True if the rank can spill to disk.
         */
        [[nodiscard]] constexpr bool has_disk() const noexcept {
            return spill_dir.fs_type != FsType::NONE;
        }

        /**
         * @brief Whether the rank's spill directory is on a network filesystem.
         *
         * @return True if `spill_dir.fs_type == FsType::NETWORK`.
         */
        [[nodiscard]] constexpr bool spill_is_network_fs() const noexcept {
            return spill_dir.fs_type == FsType::NETWORK;
        }
    };

    static_assert(std::is_trivially_copyable_v<RankInfo>);
    static_assert(std::is_standard_layout_v<RankInfo>);

    /**
     * @brief Build the topology of a communicator.
     *
     * Collective: every rank of @p comm must call this with the same @p op_id. It runs
     * one allgather, so @p op_id must not be used by another operation on @p comm while
     * `create()` runs. It can be reused as soon as `create()` returns. A single-rank
     * communicator skips the allgather and builds the topology from the local information
     * only.
     *
     * @param comm The communicator.
     * @param br Buffer resource. Its `DiskResource`, if any, describes this rank's
     * spill directory.
     * @param op_id The OpID of the allgather. Unused for a single-rank communicator.
     * @return The topology, identical on every rank except for which rank is local.
     */
    [[nodiscard]] static std::shared_ptr<RankTopology> create(
        std::shared_ptr<Communicator> const& comm,
        std::shared_ptr<BufferResource> const& br,
        OpID op_id
    );

    /**
     * @brief Construct a topology from already-gathered information.
     *
     * @param rank The calling rank.
     * @param ranks Information of every rank, where `ranks[r].rank == r`.
     *
     * @throws std::invalid_argument If @p ranks is not indexed by rank.
     * @throws std::out_of_range If @p rank is not a valid rank.
     */
    RankTopology(Rank rank, std::vector<RankInfo> ranks);

    /**
     * @brief Get the information of the calling rank.
     *
     * @return The information of the calling rank.
     */
    [[nodiscard]] constexpr RankInfo const& local() const noexcept {
        return ranks_[static_cast<std::size_t>(rank_)];
    }

    /**
     * @brief Get the information of a rank.
     *
     * @param r The rank.
     * @return The information of @p r.
     *
     * @throws std::out_of_range If @p r is not a valid rank.
     */
    [[nodiscard]] constexpr RankInfo const& info(Rank r) const {
        // A negative rank wraps to a huge index, which `at()` also rejects.
        return ranks_.at(static_cast<std::size_t>(r));
    }

    /**
     * @brief Get the information of all ranks.
     *
     * @return The information of every rank, indexed by rank.
     */
    [[nodiscard]] std::span<RankInfo const> ranks() const noexcept {
        return ranks_;
    }

    /**
     * @brief Get the ranks on the same node as the calling rank.
     *
     * @return The ranks in increasing order, including the calling rank.
     */
    [[nodiscard]] std::span<Rank const> node_local_ranks() const noexcept {
        return node_local_ranks_;
    }

    /**
     * @brief Get the index of the calling rank among the ranks on its node.
     *
     * @return The position of the calling rank in `node_local_ranks()`.
     */
    [[nodiscard]] std::size_t local_rank_idx() const noexcept {
        return local_rank_idx_;
    }

    /**
     * @brief Whether two ranks run on the same node.
     *
     * A node is a kernel instance, so containers on the same machine are on the same
     * node even though they may not share a hostname or a mount namespace.
     *
     * @param a A rank.
     * @param b A rank.
     * @return True if @p a and @p b run on the same node.
     *
     * @throws std::out_of_range If either rank is not valid.
     */
    [[nodiscard]] constexpr bool same_node(Rank a, Rank b) const {
        return info(a).node_id == info(b).node_id;
    }

    /**
     * @brief Whether a rank can read the spill files written by the calling rank.
     *
     * The calling rank is the owner of the files. Without a `DiskResource` it has no
     * files, so the result is false for every reader. Otherwise @p reader can read them
     * if it is on the same node and in the same mount namespace (a reader without a
     * `DiskResource` qualifies), or if both ranks have their spill directory on the same
     * network mount (the reader must have a `DiskResource` too).
     *
     * The answer holds for the canonical path of a file (symlinks resolved), not for the
     * spelling of `DiskResource::directory()`, which may go through a node-local symlink
     * that the reader does not have.
     *
     * @param reader The rank that would open the file.
     * @return True if @p reader is expected to see the files of the calling rank at the
     * same canonical absolute paths.
     *
     * @throws std::out_of_range If @p reader is not a valid rank.
     */
    [[nodiscard]] constexpr bool can_read_spill_files(Rank reader) const {
        auto const& o = local();
        if (!o.has_disk()) {
            return false;
        }
        auto const& r = info(reader);
        bool const same_fs_view = (r.node_id == o.node_id) && (r.mount_ns == o.mount_ns);
        bool const same_network_mount = r.spill_is_network_fs() && o.spill_is_network_fs()
                                        && r.spill_dir.mount_id == o.spill_dir.mount_id;
        return same_fs_view || same_network_mount;
    }

    /**
     * @brief Get a description of the topology.
     *
     * @return A string describing the topology.
     */
    [[nodiscard]] std::string str() const;

  private:
    Rank rank_;
    std::vector<RankInfo> ranks_;
    std::vector<Rank> node_local_ranks_;
    std::size_t local_rank_idx_{0};
};

/**
 * @brief Build the rank topology collectively and attach it to a buffer resource.
 *
 * Collective over @p comm (see `RankTopology::create()`). Metadata-payload exchanges
 * created afterwards with @p br send DISK payloads by file path to ranks that can read
 * this rank's spill files (see `BufferResource::set_rank_topology()`).
 *
 * @param comm The communicator; every rank must call this.
 * @param br The buffer resource whose spill files the topology describes.
 * @param op_id The OpID of the allgather (see `RankTopology::create()`).
 * @return The attached topology.
 */
std::shared_ptr<RankTopology const> create_and_attach_rank_topology(
    std::shared_ptr<Communicator> const& comm,
    std::shared_ptr<BufferResource> const& br,
    OpID op_id = 0
);

}  // namespace rapidsmpf
