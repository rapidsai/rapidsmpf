/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <filesystem>
#include <span>

#include <rapidsmpf/rank_topology.hpp>
#include <rapidsmpf/system_info.hpp>

namespace rapidsmpf::detail {

/**
 * @brief Classify a directory by the filesystem that holds it.
 *
 * The holding filesystem is the mount with the longest mount point that contains
 * @p dir, over all @p mounts. The directory is `NETWORK` if that mount is a network
 * filesystem and `LOCAL` otherwise, so a local mount nested under a network one (e.g. a
 * tmpfs `/tmp` on an NFS root) is local. When several mounts share a mount point, the
 * later one wins.
 *
 * @param dir Absolute, normalized directory.
 * @param mounts Mount table, in table order.
 * @return The kind of filesystem and the fingerprint of its mount, zero if no mount
 * contains @p dir.
 */
[[nodiscard]] RankTopology::SpillDirInfo classify_spill_dir(
    std::filesystem::path const& dir, std::span<Mount const> mounts
);

}  // namespace rapidsmpf::detail
