/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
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
 * Spill-file visibility is decided by a rule, not by testing files, so it can be wrong
 * (for example when two mount namespaces bind-mount the same directory). Users of the
 * result must be able to fall back to sending the data. The rule, the canonical-path
 * requirement and the feasibility caveats are documented on `can_read_spill_files()`.
 * Whether files can be moved between two spill directories with `rename(2)` is a
 * different question, see `same_spill_mount()`.
 *
 * Ownership: the topology should not live in `BufferResource` (often created per test or
 * use) or the communicator (long-running). The intended owner is a runtime object next to
 * the options and the logger. How consumers such as the exchange factory reach it is to
 * be decided together with that object.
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
     * @brief Location, filesystem kind and mount fingerprint of a rank's spill directory.
     */
    struct SpillDirInfo {
        /// Fingerprint of the mount holding the spill directory, or zero if there is no
        /// spill directory or its mount could not be determined.
        ///
        /// For a network mount it is a hash of the filesystem type, the mount source,
        /// the mount root (which tells bind mounts of different subdirectories of one
        /// export apart) and the mount point. Two ranks with the same value are expected
        /// to see the same files at the same canonical absolute paths (symlinks
        /// resolved), on any node. That is not a guarantee, see the fallback note on
        /// `RankTopology`.
        ///
        /// The mount source is part of the hash, so the same export spelled differently
        /// on different nodes (`srv:/export`, `srv.domain:/export`, `10.0.0.1:/export`,
        /// or a Lustre source with its NIDs in another order) gives different
        /// fingerprints. This only causes false negatives: if ranks that should share
        /// spill files do not, compare the mount sources first.
        ///
        /// For a local mount it is a hash of the filesystem type, the mount ID and the
        /// device number. Mount IDs are only unique within a mount namespace, so the
        /// value is only comparable between ranks on the same node and in the same mount
        /// namespace.
        std::uint64_t mount_id;

        /// Kind of filesystem holding the spill directory.
        FsType fs_type;

        /// Canonical spill directory (symlinks resolved) as seen from the owning rank,
        /// empty if there is none. It is only meaningful to another rank if
        /// `can_read_spill_files()` holds, and a rank can `rename` files into it only if
        /// `same_spill_mount()` also holds.
        std::filesystem::path path;

        /// @brief Member-wise equality.
        /// @return True if all members compare equal.
        friend bool operator==(SpillDirInfo const&, SpillDirInfo const&) = default;
    };

    /**
     * @brief Per-rank information exchanged when building a `RankTopology`.
     *
     * It is exchanged in a flat binary encoding that appends the spill directory path to
     * the raw fixed-size fields (see `encode()`). All ranks must therefore run the same
     * build on the same ABI.
     */
    struct RankInfo {
        /// Identifies the node: a hash of the kernel boot id, so ranks in different
        /// containers on the same machine share a node. Falls back to a hash of the
        /// hostname if the boot id cannot be read. It means "same kernel" only: it does
        /// not imply that two ranks can use node-local IPC such as Unix sockets, pids or
        /// file descriptor passing, which also needs the same network and PID namespaces
        /// and the same user.
        std::uint64_t node_id;

        /// Mount-namespace id (inode of `/proc/self/ns/mnt`), or zero if it could not be
        /// read, in which case the namespace is unknown. Processes on the same node but
        /// in different containers usually have different mount namespaces, and may see
        /// different files at the same path.
        std::uint64_t mount_ns;

        /// Filesystem kind and mount fingerprint of the spill directory.
        SpillDirInfo spill_dir;

        /// Hostname, NUL-terminated (`HOST_NAME_MAX + 1` bytes). Used for diagnostics
        /// only.
        std::array<char, 65> hostname;

        /// The rank this information describes.
        Rank rank;

        /// CUDA device ordinal of the rank (`cudaGetDevice()`), or -1 if it has none. The
        /// ordinal is relative to the rank's `CUDA_VISIBLE_DEVICES`, so it does not
        /// identify a GPU across ranks. Use `gpu_pci_bus_id` for that.
        std::int32_t gpu_device;

        /// PCI bus id of the rank's GPU (e.g. "0000:01:00.0"), NUL-terminated, or empty
        /// if the rank has no GPU. Unlike the ordinal, it identifies a GPU across ranks
        /// on a node.
        std::array<char, 16> gpu_pci_bus_id;

        /// Effective user id of the rank. Spill directories are only accessible to their
        /// owner, so ranks can only read each other's spill files if their uids match.
        std::uint32_t uid;

        /**
         * @brief Get the hostname.
         *
         * @return A view of the NUL-terminated hostname.
         */
        [[nodiscard]] std::string_view hostname_view() const noexcept;

        /**
         * @brief Get the PCI bus id of the GPU.
         *
         * @return A view of the NUL-terminated PCI bus id, empty if the rank has no GPU.
         */
        [[nodiscard]] std::string_view gpu_pci_bus_id_view() const noexcept;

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

        /**
         * @brief Encode the information for the allgather.
         *
         * The layout is a flat struct with the fixed-size fields, followed by the bytes
         * of `spill_dir.path` (no terminator). The path length is implied by the total
         * size, so the payload is variable sized.
         *
         * @return The encoded bytes.
         */
        [[nodiscard]] std::vector<std::uint8_t> encode() const;

        /**
         * @brief Decode the output of `encode()`.
         *
         * @param bytes Encoded bytes.
         * @return The decoded information.
         *
         * @throws std::runtime_error If @p bytes is shorter than the fixed-size part,
         * which means the ranks run different builds.
         */
        [[nodiscard]] static RankInfo decode(std::span<std::uint8_t const> bytes);

        /**
         * @brief Member-wise equality.
         *
         * @return True if all members compare equal.
         */
        friend bool operator==(RankInfo const&, RankInfo const&) = default;
    };

    /**
     * @brief Build the topology of a communicator.
     *
     * Collective: every rank of @p comm must call this with the same @p op_id. It runs
     * one allgather, so @p op_id must not be used by another operation on @p comm while
     * `create()` runs. It can be reused as soon as `create()` returns. A single-rank
     * communicator skips the allgather and builds the topology from the local information
     * only.
     *
     * The allgather must not depend on a topology: building a topology cannot require
     * one. In particular, an exchange factory that reads the topology must fall back to a
     * plain tag exchange when there is none, so that nothing added to the exchange later
     * can make `create()` hang or recurse.
     *
     * @param comm The communicator.
     * @param br Buffer resource. Its `DiskResource`, if any, describes this rank's
     * spill directory.
     * @param op_id The OpID of the allgather. Unused for a single-rank communicator.
     * @return The topology, identical on every rank except for which rank is local.
     */
    [[nodiscard]] static std::shared_ptr<RankTopology> create(
        std::shared_ptr<Communicator> const& comm, BufferResource* br, OpID op_id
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
     * This means "same kernel" only. It does not imply that the two ranks can use
     * node-local IPC (Unix sockets, pids, file descriptor passing), which also needs the
     * same network and PID namespaces and the same user.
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
     * @brief Whether a rank can read the spill files written by another rank.
     *
     * Without a `DiskResource` the owner has no files, so the result is false for every
     * reader. Otherwise @p reader can read them if it runs as the same user as the owner
     * and either
     *  - it is on the same node and in the same mount namespace (a reader without a
     *    `DiskResource` qualifies). A mount namespace that could not be read counts as
     *    unknown, so it never matches, or
     *  - both ranks have their spill directory on the same network mount (the reader
     *    must have a `DiskResource` too).
     *
     * The answer holds for the canonical path of a file (symlinks resolved), not for the
     * spelling of `DiskResource::directory()`, which may go through a node-local symlink
     * that the reader does not have. It is also only about the path being visible. On NFS
     * another client is only guaranteed to see the data of a file once the writer has
     * closed it, so whoever hands a file over must close it (and, where needed, sync it)
     * before sending the path.
     *
     * This is a feasibility check, not a cost estimate: it says the files can be read,
     * not that reading them is cheaper than sending the bytes (for example, an NVMe on
     * another PCIe root complex can be slower to read through GDS than an NVLink
     * transfer). The caller still decides whether a path handoff pays off.
     *
     * Every rank holds the information of all ranks, so both sides of a pair can
     * evaluate this for either direction.
     *
     * @param owner The rank that wrote the files.
     * @param reader The rank that would open the file.
     * @return True if @p reader is expected to see the files of @p owner at the same
     * canonical absolute paths.
     *
     * @throws std::out_of_range If either rank is not valid.
     */
    [[nodiscard]] bool can_read_spill_files(Rank owner, Rank reader) const {
        auto const& o = info(owner);
        auto const& r = info(reader);
        if (!o.has_disk() || r.uid != o.uid) {
            return false;
        }
        bool const same_fs_view =
            (r.node_id == o.node_id) && (o.mount_ns != 0) && (r.mount_ns == o.mount_ns);
        bool const same_network_mount = r.spill_is_network_fs() && o.spill_is_network_fs()
                                        && r.spill_dir.mount_id == o.spill_dir.mount_id;
        return same_fs_view || same_network_mount;
    }

    /**
     * @brief Whether a rank can read the spill files written by the calling rank.
     *
     * Shorthand for `can_read_spill_files(local().rank, reader)`.
     *
     * @param reader The rank that would open the file.
     * @return True if @p reader is expected to see the files of the calling rank at the
     * same canonical absolute paths.
     *
     * @throws std::out_of_range If @p reader is not a valid rank.
     */
    [[nodiscard]] bool can_read_spill_files(Rank reader) const {
        return can_read_spill_files(rank_, reader);
    }

    /**
     * @brief Whether the spill directories of two ranks are on the same mount.
     *
     * A file can only be moved between two directories with `rename(2)` if they are on
     * the same mount; across mounts, even two bind mounts of one filesystem, it fails
     * with `EXDEV`. This is a necessary condition only: the ranks must also be able to
     * access each other's directory, see `can_read_spill_files()`.
     *
     * Both ranks need a `DiskResource` whose mount could be determined. A local mount is
     * only comparable within a mount namespace, so two ranks with local spill
     * directories must be on the same node and in the same, known, mount namespace.
     *
     * @param a A rank.
     * @param b A rank.
     * @return True if the spill directories of @p a and @p b are on the same mount.
     *
     * @throws std::out_of_range If either rank is not valid.
     */
    [[nodiscard]] bool same_spill_mount(Rank a, Rank b) const {
        auto const& x = info(a);
        auto const& y = info(b);
        if (!x.has_disk() || !y.has_disk() || x.spill_dir.fs_type != y.spill_dir.fs_type
            || x.spill_dir.mount_id == 0 || x.spill_dir.mount_id != y.spill_dir.mount_id)
        {
            return false;
        }
        return x.spill_is_network_fs()
               || (x.node_id == y.node_id && x.mount_ns != 0 && x.mount_ns == y.mount_ns);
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
 * created afterwards with @p br hand DISK payloads over by moving their files into the
 * spill directory of ranks that can access it (see
 * `BufferResource::set_rank_topology()`).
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
