/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <ranges>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <unistd.h>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/communicator/single.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/detail/rank_topology.hpp>
#include <rapidsmpf/progress_thread.hpp>
#include <rapidsmpf/rank_topology.hpp>

#include "environment.hpp"
#include "utils.hpp"

using namespace rapidsmpf;

using FsType = RankTopology::FsType;
using RankInfo = RankTopology::RankInfo;

extern Environment* GlobalEnvironment;

namespace {

RankInfo make_info(
    Rank rank,
    std::uint64_t node_id,
    FsType fs_type = FsType::LOCAL,
    std::uint64_t mount_id = 0,
    std::uint64_t mount_ns = 1,
    std::uint32_t uid = 1000
) {
    RankInfo info{};
    info.uid = uid;
    info.rank = rank;
    info.node_id = node_id;
    info.mount_ns = mount_ns;
    info.spill_dir.fs_type = fs_type;
    info.spill_dir.mount_id = mount_id;
    info.gpu_device = 0;
    return info;
}

/// Whether @p reader can read the spill files of @p owner (the local rank), in a two-rank
/// topology.
bool visible(RankInfo reader, RankInfo owner) {
    reader.rank = 0;
    owner.rank = 1;
    return RankTopology{1, {reader, owner}}.can_read_spill_files(0);
}

/// Whether every rank runs on one node, in one (known) mount namespace, as one user.
/// Tests that expect all spill directories to be readable only hold under this.
bool all_ranks_share_node_and_mount_ns(RankTopology const& topo) {
    auto const& local = topo.local();
    return std::ranges::all_of(topo.ranks(), [&](RankInfo const& r) {
        return r.node_id == local.node_id && r.mount_ns != 0
               && r.mount_ns == local.mount_ns && r.uid == local.uid;
    });
}

}  // namespace

TEST(RankTopologyLocal, SpillVisibilityRule) {
    auto const same_node = make_info(0, 7);
    auto const peer = make_info(1, 7);
    EXPECT_TRUE(visible(same_node, peer));

    // Owner without a disk resource has no files to read.
    EXPECT_FALSE(visible(same_node, make_info(1, 7, FsType::NONE)));

    // Same node, different mount namespace.
    EXPECT_FALSE(visible(same_node, make_info(1, 7, FsType::LOCAL, 0, 2)));

    // Different nodes, local filesystems.
    EXPECT_FALSE(visible(make_info(0, 7), make_info(1, 8)));

    // Different nodes on the same network mount, regardless of mount namespace.
    auto const nfs_a = make_info(0, 7, FsType::NETWORK, 42, 1);
    auto const nfs_b = make_info(1, 8, FsType::NETWORK, 42, 5);
    EXPECT_TRUE(visible(nfs_a, nfs_b));
    EXPECT_TRUE(visible(nfs_b, nfs_a));

    // Different network mounts.
    EXPECT_FALSE(visible(nfs_a, make_info(1, 8, FsType::NETWORK, 43, 1)));

    // Only one side on the network mount.
    EXPECT_FALSE(visible(make_info(0, 7), nfs_b));

    // A reader without a disk can read local files of a rank on its node, but not the
    // files on a network mount of a rank on another node.
    EXPECT_TRUE(visible(make_info(0, 7, FsType::NONE), make_info(1, 7)));
    EXPECT_FALSE(visible(make_info(0, 8, FsType::NONE), nfs_b));

    // Ranks of different users cannot open each other's (mode 0700) files, on a node or
    // on a network mount.
    EXPECT_FALSE(visible(make_info(0, 7, FsType::LOCAL, 0, 1, 1001), peer));
    EXPECT_FALSE(visible(make_info(0, 7, FsType::NETWORK, 42, 1, 1001), nfs_b));

    // An unknown mount namespace (0) never matches, not even another unknown one. The
    // network mount rule does not use it.
    EXPECT_FALSE(visible(
        make_info(0, 7, FsType::LOCAL, 0, 0), make_info(1, 7, FsType::LOCAL, 0, 0)
    ));
    EXPECT_TRUE(visible(
        make_info(0, 7, FsType::NETWORK, 42, 0), make_info(1, 8, FsType::NETWORK, 42, 0)
    ));
}

TEST(RankTopologyLocal, SpillVisibilityOfAnyPair) {
    // Ranks 0 and 1 share a node, rank 2 is on another node. Rank 0 has no disk.
    RankTopology const topo{
        2, {make_info(0, 7, FsType::NONE), make_info(1, 7), make_info(2, 8)}
    };
    // The one-argument form is shorthand for the calling rank as the owner.
    for (Rank reader = 0; reader < 3; ++reader) {
        EXPECT_EQ(
            topo.can_read_spill_files(reader), topo.can_read_spill_files(2, reader)
        );
    }
    // The receiver can evaluate the predicate for another rank's files.
    EXPECT_FALSE(topo.can_read_spill_files(1, 2));
    EXPECT_TRUE(topo.can_read_spill_files(1, 0));
    EXPECT_FALSE(topo.can_read_spill_files(0, 1));  // Rank 0 has no disk.
    EXPECT_THROW(std::ignore = topo.can_read_spill_files(3, 0), std::out_of_range);
    EXPECT_THROW(std::ignore = topo.can_read_spill_files(0, -1), std::out_of_range);
}

TEST(RankTopologyLocal, SameSpillMount) {
    auto const same = [](RankInfo a, RankInfo b) {
        a.rank = 0;
        b.rank = 1;
        return RankTopology{0, {a, b}}.same_spill_mount(0, 1);
    };
    // Local mounts compare within a node and a mount namespace only.
    EXPECT_TRUE(
        same(make_info(0, 7, FsType::LOCAL, 5), make_info(1, 7, FsType::LOCAL, 5))
    );
    EXPECT_FALSE(
        same(make_info(0, 7, FsType::LOCAL, 5), make_info(1, 7, FsType::LOCAL, 6))
    );
    EXPECT_FALSE(
        same(make_info(0, 7, FsType::LOCAL, 5), make_info(1, 8, FsType::LOCAL, 5))
    );
    EXPECT_FALSE(
        same(make_info(0, 7, FsType::LOCAL, 5, 1), make_info(1, 7, FsType::LOCAL, 5, 2))
    );
    EXPECT_FALSE(
        same(make_info(0, 7, FsType::LOCAL, 5, 0), make_info(1, 7, FsType::LOCAL, 5, 0))
    );
    // An unknown mount (0) never matches.
    EXPECT_FALSE(same(make_info(0, 7), make_info(1, 7)));
    // Network mounts compare across nodes.
    EXPECT_TRUE(
        same(make_info(0, 7, FsType::NETWORK, 42), make_info(1, 8, FsType::NETWORK, 42))
    );
    // Ranks without a disk, or with different kinds of filesystem.
    EXPECT_FALSE(same(make_info(0, 7, FsType::NONE), make_info(1, 7, FsType::NONE)));
    EXPECT_FALSE(
        same(make_info(0, 7, FsType::LOCAL, 5), make_info(1, 7, FsType::NETWORK, 5))
    );
}

TEST(RankTopologyLocal, EncodeDecodeRankInfo) {
    auto info = make_info(3, 7, FsType::LOCAL, 5, 2, 1001);
    info.gpu_device = 2;
    std::ranges::copy(std::string_view{"0000:01:00.0"}, info.gpu_pci_bus_id.begin());
    std::ranges::copy(std::string_view{"host"}, info.hostname.begin());
    for (std::filesystem::path const& dir :
         {std::filesystem::path{},
          std::filesystem::path{"/mnt/spill"},
          std::filesystem::path{std::string(4096, 'x')}})
    {
        info.spill_dir.path = dir;
        auto const bytes = info.encode();
        EXPECT_EQ(bytes.size() - dir.native().size(), make_info(0, 0).encode().size());
        EXPECT_EQ(RankInfo::decode(bytes), info);
    }
}

TEST(RankTopologyLocal, DecodeRejectsInvalidFsType) {
    auto info = make_info(0, 7);
    info.spill_dir.fs_type = static_cast<FsType>(99);
    EXPECT_THROW(std::ignore = RankInfo::decode(info.encode()), std::runtime_error);
}

TEST(RankTopologyLocal, DecodeRejectsShortPayload) {
    auto bytes = make_info(0, 7).encode();
    bytes.pop_back();
    EXPECT_THROW(std::ignore = RankInfo::decode(bytes), std::runtime_error);
    EXPECT_THROW(std::ignore = RankInfo::decode({}), std::runtime_error);
}

TEST(RankTopologyLocal, SpillDirPath) {
    auto a = make_info(0, 7);
    a.spill_dir.path = "/a/spill";
    auto b = make_info(1, 7);
    b.spill_dir.path = "/b/spill";
    RankTopology const topo{1, {a, b}};
    EXPECT_EQ(topo.info(0).spill_dir.path, "/a/spill");
    EXPECT_EQ(topo.local().spill_dir.path, "/b/spill");
    EXPECT_NE(topo.str().find("spill_dir=\"/b/spill\""), std::string::npos);
    // The fields that decide visibility are logged.
    auto const str = topo.str();
    for (std::string_view field : {"uid=1000", "mount_ns=1", "spill_mount_id=", "gpu="}) {
        EXPECT_NE(str.find(field), std::string::npos) << field;
    }
}

TEST(RankTopologyLocal, ConstructorValidatesRanks) {
    EXPECT_THROW(RankTopology(0, {make_info(1, 7)}), std::invalid_argument);
    EXPECT_THROW(RankTopology(1, {make_info(0, 7)}), std::out_of_range);
    EXPECT_THROW(RankTopology(-1, {make_info(0, 7)}), std::out_of_range);
}

TEST(RankTopologyLocal, GroupsRanksByNode) {
    RankTopology const topo{
        2, {make_info(0, 7), make_info(1, 8), make_info(2, 7), make_info(3, 8)}
    };
    EXPECT_EQ(topo.local().rank, 2);
    EXPECT_EQ(topo.ranks().size(), std::size_t{4});
    EXPECT_EQ(
        std::vector<Rank>(topo.node_local_ranks().begin(), topo.node_local_ranks().end()),
        (std::vector<Rank>{0, 2})
    );
    EXPECT_EQ(topo.local_rank_idx(), std::size_t{1});
    EXPECT_TRUE(topo.same_node(1, 3));
    EXPECT_FALSE(topo.same_node(0, 1));
    EXPECT_TRUE(topo.can_read_spill_files(0));
    EXPECT_FALSE(topo.can_read_spill_files(1));
    EXPECT_THROW(std::ignore = topo.can_read_spill_files(4), std::out_of_range);
    EXPECT_THROW(std::ignore = topo.info(4), std::out_of_range);
    EXPECT_THROW(std::ignore = topo.same_node(0, -1), std::out_of_range);
    EXPECT_NE(topo.str().find("node_local_ranks=[0, 2]"), std::string::npos);
}

TEST(RankTopology, CreateWithoutDisk) {
    auto const& comm = GlobalEnvironment->comm_;
    auto br = create_br();
    auto const topo = RankTopology::create(comm, br.get(), 0);

    ASSERT_EQ(topo->ranks().size(), static_cast<std::size_t>(comm->nranks()));
    EXPECT_EQ(topo->local().rank, comm->rank());
    EXPECT_EQ(topo->info(comm->rank()), topo->local());

    // Information collected about the calling process.
    auto const& local = topo->local();
    std::array<char, 256> hostname{};
    ASSERT_EQ(::gethostname(hostname.data(), hostname.size() - 1), 0);
    EXPECT_EQ(local.hostname_view(), std::string_view{hostname.data()});
    EXPECT_NE(local.node_id, 0);
    EXPECT_NE(local.mount_ns, 0);
    EXPECT_GE(local.gpu_device, 0);
    EXPECT_FALSE(local.gpu_pci_bus_id_view().empty());
    EXPECT_EQ(local.uid, static_cast<std::uint32_t>(::geteuid()));
    EXPECT_EQ(local.spill_dir.fs_type, FsType::NONE);
    EXPECT_EQ(local.spill_dir.mount_id, 0);

    for (Rank r = 0; r < comm->nranks(); ++r) {
        EXPECT_EQ(topo->info(r).rank, r);
        EXPECT_FALSE(topo->info(r).has_disk());
        EXPECT_TRUE(topo->info(r).spill_dir.path.empty());
        for (Rank o = 0; o < comm->nranks(); ++o) {
            EXPECT_EQ(topo->same_node(r, o), topo->same_node(o, r));
        }
        EXPECT_FALSE(topo->can_read_spill_files(r));
    }

    auto const local_ranks = topo->node_local_ranks();
    EXPECT_TRUE(std::ranges::is_sorted(local_ranks));
    EXPECT_EQ(local_ranks[topo->local_rank_idx()], comm->rank());
    // Ranks on this node are exactly those with this node id.
    EXPECT_EQ(
        local_ranks.size(),
        static_cast<std::size_t>(std::ranges::count(
            topo->ranks() | std::views::transform(&RankInfo::node_id),
            topo->local().node_id
        ))
    );
}

TEST(RankTopology, CreateWithDisk) {
    auto const& comm = GlobalEnvironment->comm_;
    TempDir dir;  // Declared before `br` so it outlives the buffer resource.
    auto br = create_br(dir.path());
    auto const topo = RankTopology::create(comm, br.get(), 0);

    // The test temp dir may itself be on a network filesystem.
    auto const& local = topo->local();
    EXPECT_TRUE(
        local.spill_dir.fs_type == FsType::LOCAL
        || local.spill_dir.fs_type == FsType::NETWORK
    );
    EXPECT_EQ(
        topo->local().spill_dir.path.parent_path(),
        std::filesystem::weakly_canonical(dir.path())
    );
    EXPECT_EQ(
        topo->local().spill_dir.path,
        std::filesystem::weakly_canonical(br->disk_resource()->directory())
    );
    // The mount of the directory was found in this host's mount table.
    EXPECT_NE(local.spill_dir.mount_id, 0);

    for (Rank r = 0; r < comm->nranks(); ++r) {
        EXPECT_TRUE(topo->info(r).has_disk());
        // Every rank sees every other rank's canonical spill directory. Each rank has
        // its own temp dir, so only the local one can be checked against `dir`.
        EXPECT_TRUE(topo->info(r).spill_dir.path.is_absolute());
        // Whether two spill directories are on the same mount depends on each rank's
        // temp dir, so compare against the exchanged mount IDs.
        EXPECT_EQ(
            topo->same_spill_mount(r, comm->rank()),
            topo->info(r).spill_dir.mount_id == local.spill_dir.mount_id
        );
    }

    // Visibility also needs one node, one known mount namespace and one user. Skip when
    // the ranks are spread over nodes or containers.
    if (!all_ranks_share_node_and_mount_ns(*topo)) {
        GTEST_SKIP() << "ranks do not share a node, mount namespace and uid";
    }
    for (Rank r = 0; r < comm->nranks(); ++r) {
        EXPECT_TRUE(topo->can_read_spill_files(r));
        EXPECT_TRUE(topo->can_read_spill_files(r, comm->rank()));
    }
}

TEST(RankTopology, CreateTwiceWithTheSameOpID) {
    auto const& comm = GlobalEnvironment->comm_;
    auto br = create_br();
    auto const first = RankTopology::create(comm, br.get(), 0);
    auto const second = RankTopology::create(comm, br.get(), 0);
    ASSERT_EQ(first->ranks().size(), second->ranks().size());
    for (Rank r = 0; r < comm->nranks(); ++r) {
        EXPECT_EQ(first->info(r).node_id, second->info(r).node_id);
    }
}

TEST(RankTopology, CreateSingleRank) {
    // A rank-local `Single` communicator, so this runs under every test binary.
    auto comm = std::make_shared<Single>(
        std::make_shared<ProgressThread>(), Logger::from_options(config::Options{})
    );
    auto br = create_br();
    auto const topo = RankTopology::create(comm, br.get(), 0);
    ASSERT_EQ(topo->ranks().size(), std::size_t{1});
    EXPECT_TRUE(std::ranges::equal(topo->node_local_ranks(), std::array<Rank, 1>{0}));
    EXPECT_EQ(topo->local().rank, 0);
}

TEST(SpillDirClassificationTest, ClassifiesByTheDeepestMount) {
    std::vector<Mount> const mounts{
        {"/", "nfs4", "srv:/root"},  // NFS root (diskless node).
        {"/tmp", "tmpfs", "tmpfs", "/", 21, "0:21"},
        {"/home", "nfs4", "srv:/home"},
        // Local disk under the NFS home.
        {"/home/scratch", "ext4", "/dev/nvme0n1", "/", 22, "259:1"},
        {"/home/scratch/remote", "lustre", "mgs@tcp:/fs"},  // Network under local.
    };
    auto const classify = [&](char const* dir) {
        return detail::classify_spill_dir(dir, mounts);
    };

    EXPECT_EQ(classify("/var/spill").fs_type, FsType::NETWORK);
    EXPECT_EQ(classify("/home/u/spill").fs_type, FsType::NETWORK);
    EXPECT_EQ(classify("/tmp/spill").fs_type, FsType::LOCAL);
    EXPECT_EQ(classify("/home/scratch/spill").fs_type, FsType::LOCAL);
    EXPECT_EQ(classify("/home/scratch/remote/spill").fs_type, FsType::NETWORK);
    // Matching is by path component, not by string prefix.
    EXPECT_EQ(classify("/tmp2/spill").fs_type, FsType::NETWORK);

    // Different network mounts have different fingerprints.
    EXPECT_NE(classify("/var/spill").mount_id, classify("/home/u/spill").mount_id);
    EXPECT_NE(classify("/var/spill").mount_id, 0u);

    // Local mounts have a fingerprint as well, which tells them apart.
    EXPECT_NE(classify("/tmp/spill").mount_id, 0u);
    EXPECT_NE(classify("/tmp/spill").mount_id, classify("/home/scratch/spill").mount_id);
    EXPECT_EQ(classify("/tmp/a").mount_id, classify("/tmp/b/c").mount_id);
}

TEST(SpillDirClassificationTest, BindMountsOfOneFilesystemAreDifferentLocalMounts) {
    // Two bind mounts of one filesystem have the same device but different mount IDs,
    // and `rename(2)` fails between them.
    std::vector<Mount> const mounts{
        {"/a", "ext4", "/dev/sdb", "/", 40, "8:16"},
        {"/b", "ext4", "/dev/sdb", "/data", 41, "8:16"},
    };
    EXPECT_NE(
        detail::classify_spill_dir("/a/x", mounts).mount_id,
        detail::classify_spill_dir("/b/x", mounts).mount_id
    );
}

TEST(SpillDirClassificationTest, BindMountsOfDifferentRootsHaveDifferentFingerprints) {
    // Two nodes bind different subdirectories of one export to the same mount point.
    // `/proc/self/mounts` shows the same source and mount point for both.
    std::vector<Mount> const node_a{{"/scratch", "nfs4", "srv:/export", "/a"}};
    std::vector<Mount> const node_b{{"/scratch", "nfs4", "srv:/export", "/b"}};
    std::vector<Mount> const node_c{{"/scratch", "nfs4", "srv:/export", "/a"}};

    auto const a = detail::classify_spill_dir("/scratch/x", node_a);
    auto const b = detail::classify_spill_dir("/scratch/x", node_b);
    auto const c = detail::classify_spill_dir("/scratch/x", node_c);
    EXPECT_EQ(a.fs_type, FsType::NETWORK);
    EXPECT_NE(a.mount_id, b.mount_id);
    EXPECT_EQ(a.mount_id, c.mount_id);
}

TEST(SpillDirClassificationTest, LaterMountWinsOnTheSameMountPoint) {
    std::vector<Mount> const mounts{
        {"/data", "nfs4", "srv:/a"}, {"/data", "ext4", "/dev/sdb"},  // Overmount.
    };
    EXPECT_EQ(detail::classify_spill_dir("/data/x", mounts).fs_type, FsType::LOCAL);
}

TEST(SpillDirClassificationTest, NoMountsIsLocal) {
    auto const info = detail::classify_spill_dir("/data/x", {});
    EXPECT_EQ(info.fs_type, FsType::LOCAL);
    EXPECT_EQ(info.mount_id, 0u);  // The mount is unknown.
}

TEST(RankTopologyLocal, BufferResourceHoldsTopology) {
    auto br = create_br();
    EXPECT_EQ(br->rank_topology(), nullptr);
    auto const topo =
        std::make_shared<RankTopology const>(0, std::vector{make_info(0, 7)});
    br->set_rank_topology(topo);
    EXPECT_EQ(br->rank_topology(), topo);
    br->set_rank_topology(nullptr);
    EXPECT_EQ(br->rank_topology(), nullptr);
}

TEST(RankTopology, CreateAndAttach) {
    auto const& comm = GlobalEnvironment->comm_;
    auto br = create_br();
    auto const topo = create_and_attach_rank_topology(comm, br);
    ASSERT_NE(topo, nullptr);
    EXPECT_EQ(br->rank_topology(), topo);
    EXPECT_EQ(topo->ranks().size(), static_cast<std::size_t>(comm->nranks()));
}
