/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cerrno>
#include <cstring>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <rapidsmpf/detail/system_info.hpp>
#include <rapidsmpf/system_info.hpp>
#include <rapidsmpf/utils/misc.hpp>

#if RAPIDSMPF_HAVE_NUMA
#include <numa.h>
#include <numaif.h>
#endif

using namespace rapidsmpf;

TEST(GetCurrentNumaNodeIdTest, ReturnsValidNumaNodeId) {
    int numa_node_id = get_current_numa_node();
    EXPECT_GE(numa_node_id, 0);
#if RAPIDSMPF_HAVE_NUMA
    EXPECT_LE(numa_node_id, numa_max_node());
#endif
}

#if RAPIDSMPF_HAVE_NUMA
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::UnorderedElementsAreArray;

/// `nodes_with_policy()` returns `std::nullopt` when the environment doesn't allow the
/// memory policy or CPU pinning (e.g. `EPERM` in a container, or a cpuset that
/// restricts CPUs). That isn't a failure of the code under test, so skip.
#define SKIP_IF_UNAVAILABLE(opt)                                       \
    if (!(opt).has_value()) {                                          \
        GTEST_SKIP() << "could not apply memory policy / CPU pinning"; \
    }

/// Host (CPU-attached) NUMA nodes the process may allocate from, and nodes that have
/// memory but no CPUs (e.g. GPU HBM on GB/GH systems).
struct Topology {
    std::vector<int> host;
    std::vector<int> cpuless;
};

Topology discover_topology() {
    Topology topo;
    if (numa_available() == -1) {
        return topo;
    }
    struct bitmask* allowed = numa_get_mems_allowed();
    struct bitmask* cpus = numa_allocate_cpumask();
    for (int node = 0; node <= numa_max_node(); ++node) {
        if (numa_bitmask_isbitset(allowed, node) == 0) {
            continue;
        }
        if (numa_node_to_cpus(node, cpus) == 0 && numa_bitmask_weight(cpus) > 0) {
            topo.host.push_back(node);
        } else {
            topo.cpuless.push_back(node);
        }
    }
    numa_free_cpumask(cpus);
    numa_bitmask_free(allowed);
    return topo;
}

/// Whether `err` means the environment doesn't permit/support the NUMA syscall.
bool is_environmental_errno(int err) {
    return err == EPERM || err == ENOSYS;
}

/**
 * @brief Calls `get_current_numa_nodes()` from a fresh thread with the given policy.
 *
 * Memory policies and CPU affinity are per-thread, so each case runs in its own thread
 * and does not leak into the rest of the test process.
 *
 * @param mode Memory policy (`MPOL_*`).
 * @param policy_nodes Nodes passed to `set_mempolicy()`.
 * @param pin_to_node If >= 0, also pin the thread's CPUs to this node.
 * @return The nodes (`{-1}` if `get_current_numa_nodes()` threw), or `std::nullopt` if
 * the policy could not be applied for environmental reasons (`EPERM`/`ENOSYS`, e.g. in
 * a container).
 *
 * @throws std::runtime_error On any other `set_mempolicy()` failure, so a broken helper
 * doesn't silently skip every test.
 */
std::optional<std::vector<int>> nodes_with_policy(
    int mode, std::vector<int> const& policy_nodes, int pin_to_node = -1
) {
    std::optional<std::vector<int>> ret;
    std::string error;
    std::thread([&] {
        if (pin_to_node >= 0 && numa_run_on_node(pin_to_node) != 0) {
            return;
        }
        // New threads inherit the creator's memory policy (e.g. from `numactl
        // --membind`), so always set the policy explicitly, including for MPOL_DEFAULT.
        if (mode == MPOL_DEFAULT) {
            if (set_mempolicy(MPOL_DEFAULT, nullptr, 0) != 0) {
                if (!is_environmental_errno(errno)) {
                    error = std::string("set_mempolicy failed: ") + std::strerror(errno);
                }
                return;
            }
        } else {
            struct bitmask* mask = numa_allocate_nodemask();
            for (int node : policy_nodes) {
                numa_bitmask_setbit(mask, node);
            }
            auto const rc = set_mempolicy(mode, mask->maskp, mask->size + 1);
            auto const err = errno;
            numa_free_nodemask(mask);
            if (rc != 0) {
                if (!is_environmental_errno(err)) {
                    error = std::string("set_mempolicy failed: ") + std::strerror(err);
                }
                return;
            }
        }
        try {
            ret = get_current_numa_nodes();
        } catch (std::runtime_error const&) {
            ret = std::vector<int>{-1};  // sentinel: threw
        }
    }).join();
    if (!error.empty()) {
        throw std::runtime_error(error);
    }
    return ret;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1 NUMA node: the default system, including CI.
// ---------------------------------------------------------------------------
class SingleNumaNodeTest : public ::testing::Test {
  protected:
    void SetUp() override {
        topo = discover_topology();
        if (topo.host.size() != 1 || !topo.cpuless.empty()) {
            GTEST_SKIP() << "requires a system with exactly one NUMA node";
        }
    }

    Topology topo;
};

TEST_F(SingleNumaNodeTest, AllPoliciesReturnTheOnlyNode) {
    auto const expected = ElementsAre(topo.host[0]);
    for (int mode : {MPOL_DEFAULT, MPOL_BIND, MPOL_PREFERRED, MPOL_INTERLEAVE}) {
        auto const nodes = nodes_with_policy(mode, topo.host);
        SKIP_IF_UNAVAILABLE(nodes);
        EXPECT_THAT(*nodes, expected) << "mode " << mode;
    }
}

// ---------------------------------------------------------------------------
// 2 NUMA nodes (e.g. a 2-socket DGX): every node has CPUs and memory.
// ---------------------------------------------------------------------------
class TwoNumaNodesTest : public ::testing::Test {
  protected:
    void SetUp() override {
        topo = discover_topology();
        if (topo.host.size() != 2 || !topo.cpuless.empty()) {
            GTEST_SKIP() << "requires a system with exactly two NUMA nodes";
        }
        n0 = topo.host[0];
        n1 = topo.host[1];
    }

    Topology topo;
    int n0{};
    int n1{};
};

TEST_F(TwoNumaNodesTest, DefaultPolicyReturnsAllNodes) {
    auto const nodes = nodes_with_policy(MPOL_DEFAULT, {});
    SKIP_IF_UNAVAILABLE(nodes);
    EXPECT_THAT(*nodes, ElementsAre(n0, n1));
}

TEST_F(TwoNumaNodesTest, DefaultPolicyPinnedToSecondNodeReturnsAllNodes) {
    // Previously reported as {0} regardless of where the thread runs.
    auto const nodes = nodes_with_policy(MPOL_DEFAULT, {}, n1);
    SKIP_IF_UNAVAILABLE(nodes);
    EXPECT_THAT(*nodes, ElementsAre(n0, n1));
}

TEST_F(TwoNumaNodesTest, BindReturnsOnlyBoundNodes) {
    for (int node : {n0, n1}) {
        auto const nodes = nodes_with_policy(MPOL_BIND, {node});
        SKIP_IF_UNAVAILABLE(nodes);
        EXPECT_THAT(*nodes, ElementsAre(node));
    }
    auto const both = nodes_with_policy(MPOL_BIND, {n0, n1});
    SKIP_IF_UNAVAILABLE(both);
    EXPECT_THAT(*both, ElementsAre(n0, n1));
}

TEST_F(TwoNumaNodesTest, PreferredReturnsAllNodesPreferredFirst) {
    auto const first = nodes_with_policy(MPOL_PREFERRED, {n0});
    SKIP_IF_UNAVAILABLE(first);
    EXPECT_THAT(*first, ElementsAre(n0, n1));

    auto const second = nodes_with_policy(MPOL_PREFERRED, {n1});
    SKIP_IF_UNAVAILABLE(second);
    EXPECT_THAT(*second, ElementsAre(n1, n0));
}

TEST_F(TwoNumaNodesTest, InterleaveReturnsAllNodesInterleavedFirst) {
    auto const both = nodes_with_policy(MPOL_INTERLEAVE, {n0, n1});
    SKIP_IF_UNAVAILABLE(both);
    EXPECT_THAT(*both, ElementsAre(n0, n1));

    // MPOL_INTERLEAVE with a single node is accepted by the kernel.
    auto const second = nodes_with_policy(MPOL_INTERLEAVE, {n1});
    SKIP_IF_UNAVAILABLE(second);
    EXPECT_THAT(*second, ElementsAre(n1, n0));
}

// ---------------------------------------------------------------------------
// Multi-NUMA GB/GH system: GPU HBM nodes have memory but no CPUs and must never be
// reported as host memory.
// ---------------------------------------------------------------------------
class MultiNumaGBTest : public ::testing::Test {
  protected:
    void SetUp() override {
        topo = discover_topology();
        if (topo.host.size() < 2 || topo.cpuless.empty()) {
            GTEST_SKIP() << "requires a multi-NUMA system with CPU-less memory nodes";
        }
    }

    Topology topo;
};

TEST_F(MultiNumaGBTest, DefaultPolicyExcludesCpulessNodes) {
    auto const nodes = nodes_with_policy(MPOL_DEFAULT, {});
    SKIP_IF_UNAVAILABLE(nodes);
    EXPECT_THAT(*nodes, ElementsAreArray(topo.host));
}

TEST_F(MultiNumaGBTest, DefaultPolicyPinnedToEachHostNodeExcludesCpulessNodes) {
    for (int node : topo.host) {
        auto const nodes = nodes_with_policy(MPOL_DEFAULT, {}, node);
        SKIP_IF_UNAVAILABLE(nodes);
        EXPECT_THAT(*nodes, ElementsAreArray(topo.host)) << "pinned to node " << node;
    }
}

TEST_F(MultiNumaGBTest, BindReturnsOnlyBoundHostNodes) {
    for (int node : topo.host) {
        auto const nodes = nodes_with_policy(MPOL_BIND, {node});
        SKIP_IF_UNAVAILABLE(nodes);
        EXPECT_THAT(*nodes, ElementsAre(node));
    }
    auto const all = nodes_with_policy(MPOL_BIND, topo.host);
    SKIP_IF_UNAVAILABLE(all);
    EXPECT_THAT(*all, ElementsAreArray(topo.host));
}

TEST_F(MultiNumaGBTest, BindIncludingCpulessNodeThrows) {
    int const cpuless = topo.cpuless[0];
    auto const only = nodes_with_policy(MPOL_BIND, {cpuless});
    SKIP_IF_UNAVAILABLE(only);
    EXPECT_THAT(*only, ElementsAre(-1));

    auto const mixed = nodes_with_policy(MPOL_BIND, {topo.host[0], cpuless});
    SKIP_IF_UNAVAILABLE(mixed);
    EXPECT_THAT(*mixed, ElementsAre(-1));
}

TEST_F(MultiNumaGBTest, PreferredAndInterleaveListPolicyNodesFirstAndExcludeCpuless) {
    for (int mode : {MPOL_PREFERRED, MPOL_INTERLEAVE}) {
        for (int node : topo.host) {
            auto const nodes = nodes_with_policy(mode, {node});
            SKIP_IF_UNAVAILABLE(nodes);
            ASSERT_EQ(nodes->size(), topo.host.size()) << "mode " << mode;
            EXPECT_EQ(nodes->front(), node) << "mode " << mode;
            EXPECT_THAT(*nodes, UnorderedElementsAreArray(topo.host));
            for (int cpuless : topo.cpuless) {
                EXPECT_THAT(*nodes, ::testing::Not(::testing::Contains(cpuless)));
            }
        }
    }
}

#else  // !RAPIDSMPF_HAVE_NUMA

TEST(GetCurrentNumaNodesTest, WithoutNumaSupportReturnsNodeZero) {
    EXPECT_THAT(get_current_numa_nodes(), ::testing::ElementsAre(0));
}

#endif  // RAPIDSMPF_HAVE_NUMA

namespace {
struct TestGpu {
    int numa_node;
};
}  // namespace

TEST(HostMemoryPerGpuTest, CountsLocalAndUnknownAffinity) {
    std::array gpus{TestGpu{0}, TestGpu{0}, TestGpu{1}, TestGpu{-1}};
    EXPECT_EQ(detail::gpu_count_for_host_memory(gpus, 0), 3u);
    EXPECT_EQ(detail::gpu_count_for_host_memory(gpus, 1), 2u);
    EXPECT_EQ(detail::gpu_count_for_host_memory(gpus, 2), 1u);
}

TEST(HostMemoryPerGpuTest, FallsBackToVisibleGpusWhenNoneAreLocal) {
    std::array gpus{TestGpu{2}, TestGpu{3}, TestGpu{3}};
    EXPECT_EQ(detail::gpu_count_for_host_memory(gpus, 0), 3u);
    EXPECT_EQ(detail::gpu_count_for_host_memory(gpus, 2), 1u);
    EXPECT_EQ(detail::gpu_count_for_host_memory(gpus, 3), 2u);
}

TEST(HostMemoryPerGpuTest, ReportsZeroWhenNoGpusAreVisible) {
    std::array<TestGpu, 0> gpus{};
    EXPECT_EQ(detail::gpu_count_for_host_memory(gpus, 0), 0u);
}

namespace {

/// Parse @p table, given in the format of `/proc/self/mountinfo`.
std::vector<Mount> parse_mount_table(std::string const& table) {
    std::istringstream stream{table};
    return detail::parse_mounts(stream);
}

}  // namespace

TEST(MountsTest, ParsesAllMountsAndSkipsMalformedRows) {
    auto const mounts = parse_mount_table(
        "26 1 8:1 / / rw,relatime shared:1 - ext4 /dev/root rw\n"
        "27 26 0:5 / /proc rw,nosuid shared:14 - proc proc rw\n"
        // No optional fields, and several of them.
        "30 26 0:40 / /scratch rw,relatime - nfs4 srv:/export rw,vers=4.2\n"
        "31 26 0:41 / /multi rw shared:3 master:2 propagate_from:1 - nfs srv:/m rw\n"
        // A bind mount of a subdirectory has a root other than "/".
        "32 26 0:40 /a /bound rw,relatime - nfs4 srv:/export rw\n"
        // Octal escapes in the root, the mount point and the source.
        "33 26 0:42 /r\\040t /mnt/with\\040space rw - fuse.sshfs user@host:/a\\134b rw\n"
        // A backslash that does not start an octal escape is kept.
        "34 26 0:43 / /odd\\ rw - nfs srv:/c\\9d rw\n"
        // Blank lines and malformed rows are skipped.
        "\n"
        "garbage\n"
        "35 26 0:44 / /nosep rw - nfs\n"
        "36 26 0:45 / /noseparator rw nfs srv:/x rw\n"
        // A mount ID that is not a number.
        "x 26 0:46 / /badid rw - nfs srv:/x rw\n"
    );

    ASSERT_EQ(mounts.size(), 7u);
    EXPECT_EQ(mounts[0].mount_point, "/");
    EXPECT_EQ(mounts[0].root, "/");
    EXPECT_EQ(mounts[0].id, 26u);
    EXPECT_EQ(mounts[0].device, "8:1");
    EXPECT_EQ(mounts[4].id, 32u);
    EXPECT_EQ(mounts[4].device, "0:40");
    EXPECT_EQ(mounts[0].fs_type, "ext4");
    EXPECT_EQ(mounts[0].source, "/dev/root");
    EXPECT_EQ(mounts[1].fs_type, "proc");
    EXPECT_EQ(mounts[2].mount_point, "/scratch");
    EXPECT_EQ(mounts[2].fs_type, "nfs4");
    EXPECT_EQ(mounts[2].source, "srv:/export");
    EXPECT_EQ(mounts[3].mount_point, "/multi");
    EXPECT_EQ(mounts[3].fs_type, "nfs");
    EXPECT_EQ(mounts[3].source, "srv:/m");
    EXPECT_EQ(mounts[4].mount_point, "/bound");
    EXPECT_EQ(mounts[4].root, "/a");
    EXPECT_EQ(mounts[4].source, "srv:/export");
    EXPECT_EQ(mounts[5].root, "/r t");
    EXPECT_EQ(mounts[5].mount_point, "/mnt/with space");
    EXPECT_EQ(mounts[5].source, "user@host:/a\\b");
    EXPECT_EQ(mounts[6].mount_point, "/odd\\");
    EXPECT_EQ(mounts[6].source, "srv:/c\\9d");
}

TEST(MountsTest, IsNetworkFs) {
    for (auto const* type :
         {"nfs",
          "nfs3",
          "nfs4",
          "cifs",
          "lustre",
          "gpfs",
          "wekafs",
          "orangefs",
          "pvfs2",
          "fuse.sshfs",
          "fuse.ceph",
          "fuse.juicefs"})
    {
        EXPECT_TRUE(is_network_fs(type)) << type;
    }
    // Local, pseudo and other FUSE filesystems, and the autofs trigger, are not network.
    for (auto const* type :
         {"ext4", "tmpfs", "proc", "fuse.portal", "autofs", "9p", "virtiofs", ""})
    {
        EXPECT_FALSE(is_network_fs(type)) << type;
    }
}

TEST(MountsTest, EmptyTableGivesNoMounts) {
    EXPECT_TRUE(parse_mount_table("").empty());
}

TEST(MountsTest, MountsOfThisHostIncludeTheRoot) {
    auto const mounts = get_mounts();
    for (auto const& mount : mounts) {
        EXPECT_FALSE(mount.mount_point.empty());
        EXPECT_FALSE(mount.fs_type.empty());
        // The mount point is an absolute path.
        EXPECT_EQ(mount.mount_point.front(), '/');
    }
    // Every mount namespace has a root filesystem.
    EXPECT_TRUE(contains(mounts, "/", &Mount::mount_point));
}
