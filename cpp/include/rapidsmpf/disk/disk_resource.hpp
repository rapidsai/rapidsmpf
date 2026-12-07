/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

#include <cuda/stream>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/memory/back_ref_mixin.hpp>

namespace rapidsmpf {

class BufferResource;

/**
 * @brief Disk I/O for host or device byte buffers.
 *
 * Uses KvikIO with CompatMode::AUTO (GDS when available, POSIX/compat otherwise).
 *
 * Each resource atomically creates and exclusively owns its directory. The directory
 * is removed when the resource is destroyed.
 *
 * A file can be handed over to another resource, possibly in another process, whose
 * directory is on the same mount: `hand_over()` moves it into the other directory under
 * a name ending in `handoff_suffix`, and the other resource takes it by that name with
 * `adopt_handed_over()`. A handed-over file belongs to the resource it was moved to
 * from the moment it is moved, so the sender has nothing to wait for.
 */
class DiskResource : public BackRefMixin<BufferResource> {
  public:
    /// Suffix of files moved into `directory()` by `hand_over()` but not yet adopted.
    static constexpr std::string_view handoff_suffix = ".handoff";

    /**
     * @brief Whether @p name can be the name of a handed-over file.
     *
     * True if @p name is a single path component (so that `directory() / name` is
     * directly under `directory()`) that ends with `handoff_suffix` and is longer than
     * it. Use it to validate a name received from a peer before using it as a path.
     *
     * @param name The name to check.
     * @return True if @p name has the form of a name returned by `hand_over()`.
     */
    [[nodiscard]] static bool is_handoff_name(std::string_view name) noexcept;

    /**
     * @brief Remove the files handed over to this resource but not adopted, then the
     * directory.
     *
     * Such files belong to this resource, but no buffer refers to them, for example
     * because the message that announced one was never received. Files that buffers
     * still refer to are left alone, and the directory then stays, as before.
     */
    ~DiskResource() noexcept;

    DiskResource(DiskResource const&) = delete;
    DiskResource& operator=(DiskResource const&) = delete;
    DiskResource(DiskResource&&) = delete;
    DiskResource& operator=(DiskResource&&) = delete;

    /**
     * @brief Directory used for file creation.
     *
     * @return Configured directory path.
     */
    [[nodiscard]] std::filesystem::path const& directory() const noexcept {
        return dir_;
    }

    /**
     * @brief Reserve a unique file path under `directory()`.
     *
     * Atomically creates an empty file using `mkstemp`.
     *
     * @return Path to the reserved empty file.
     */
    [[nodiscard]] std::filesystem::path create_unique_path() const;

    /**
     * @brief Write bytes to a file and block until the transfer completes.
     *
     * @param path File path.
     * @param data Host or device pointer to the source bytes.
     * @param size Number of bytes to write.
     * @param stream CUDA stream associated with @p data.
     * @param file_offset Byte offset within the file. Existing bytes outside
     *        the written range are preserved when the file already exists.
     *        A missing file is created.
     * @return Number of bytes transferred. The caller must check this against
     *         @p size.
     */
    [[nodiscard]] std::size_t write(
        std::filesystem::path const& path,
        void const* data,
        std::size_t size,
        cuda::stream_ref stream,
        std::ptrdiff_t file_offset = 0
    ) const;

    /**
     * @brief Read bytes from a file and block until the transfer completes.
     *
     * @param path File path.
     * @param data Host or device pointer to the destination buffer. Must remain
     *        valid until this call returns.
     * @param size Number of bytes to read.
     * @param stream CUDA stream associated with @p data.
     * @param file_offset Byte offset within the file.
     * @return Number of bytes transferred. The caller must check this against
     *         @p size.
     */
    [[nodiscard]] std::size_t read(
        std::filesystem::path const& path,
        void* data,
        std::size_t size,
        cuda::stream_ref stream,
        std::ptrdiff_t file_offset = 0
    ) const;

    /**
     * @brief Copy bytes from one file to another and block until the transfer completes.
     *
     * Synchronizes @p stream first, so the copy runs after all work already enqueued on
     * it (as in `write()` and `read()`). The transfer itself is host-side, using
     * `copy_file_range(2)`. The destination is created if missing, and existing bytes
     * outside the written range are preserved.
     *
     * @param src_path Source file path.
     * @param dst_path Destination file path. Must differ from @p src_path.
     * @param size Number of bytes to copy.
     * @param stream CUDA stream to synchronize before the copy.
     * @param src_offset Byte offset within the source file.
     * @param dst_offset Byte offset within the destination file.
     * @return Number of bytes transferred. The caller must check this against
     *         @p size.
     * @throws std::invalid_argument if @p src_path equals @p dst_path or an offset is
     *         negative.
     * @throws std::runtime_error if the kernel or filesystem rejects the copy.
     */
    [[nodiscard]] std::size_t copy(
        std::filesystem::path const& src_path,
        std::filesystem::path const& dst_path,
        std::size_t size,
        cuda::stream_ref stream,
        std::ptrdiff_t src_offset = 0,
        std::ptrdiff_t dst_offset = 0
    ) const;

    /**
     * @brief Create an independent copy of a file under `directory()`.
     *
     * Tries a copy-on-write reflink (`FICLONE`) first, which is O(1) on filesystems
     * that support it (XFS, btrfs, bcachefs, ZFS 2.2+, and NFSv4.2 servers with
     * CLONE). Otherwise falls back to a regular file copy, which is proportional to the
     * file size.
     * Either way, later writes to one file never affect the other.
     *
     * @param path Existing regular file to clone. May be outside `directory()`.
     * @param stream CUDA stream to synchronize before cloning, as in `copy()`.
     * @return Path of the new file under `directory()`.
     * @throws std::invalid_argument if @p path is not an existing regular file.
     * @throws std::runtime_error if the file can neither be reflinked nor copied.
     *         Nothing is left behind in `directory()` in that case.
     */
    [[nodiscard]] std::filesystem::path clone(
        std::filesystem::path const& path, cuda::stream_ref stream
    ) const;

    /**
     * @brief Move a file of this resource into another resource's directory.
     *
     * Renames @p path to `dst_dir / name`, where `name` is unique among the files
     * handed over to @p dst_dir by any resource with the same parent directory as this
     * one, and ends with `handoff_suffix`. The rename never replaces an existing file.
     * The resource that owns @p dst_dir takes the file with `adopt_handed_over(name)`,
     * and owns it from the moment it is moved, so this resource no longer refers to it.
     *
     * The data written to @p path must be complete: `write()` and `copy()` return once
     * it is, and close the file, which on NFS sends the data to the server, so that it is
     * visible to other clients that open the file afterwards.
     *
     * @param path Existing regular file directly under `directory()`, not handed over.
     * @param dst_dir The directory of the resource to hand the file over to. Must be on
     *        the same mount as `directory()`, since a rename cannot cross mounts.
     * @return The name of the file in @p dst_dir.
     * @throws std::invalid_argument if @p path is not an existing regular file directly
     *         under `directory()`, or is already handed over.
     * @throws std::runtime_error if the rename fails, for example because @p dst_dir is
     *         on another mount, does not exist, or already holds a file of that name.
     *         @p path is then left in place.
     */
    [[nodiscard]] std::string hand_over(
        std::filesystem::path const& path, std::filesystem::path const& dst_dir
    ) const;

    /**
     * @brief Take ownership of a file handed over to this resource.
     *
     * Renames `directory() / name` to a new unique path under `directory()`, which drops
     * the `handoff_suffix`.
     *
     * @param name The name returned by `hand_over()`, see `is_handoff_name()`.
     * @return Path of the adopted file under `directory()`.
     * @throws std::invalid_argument if `is_handoff_name(name)` is false, or no regular
     *         file of that name was handed over to this resource.
     * @throws std::runtime_error if the rename fails.
     */
    [[nodiscard]] std::filesystem::path adopt_handed_over(std::string_view name) const;

    /**
     * @brief Take ownership of a file by placing it under `directory()`.
     *
     * If @p path is already directly under `directory()` (compared by device and inode,
     * so equivalent spellings of the directory match) and is not handed over, it is
     * returned unchanged.
     * Otherwise the file is relocated to a new unique path under `directory()`, which
     * also drops the `handoff_suffix` of a handed-over file.
     * This uses `rename(2)` (atomic, no copy) and, if @p path is on a different
     * filesystem, falls back to copying the file and removing the source, which is
     * proportional to the file size. If relocation fails, the source is left in place
     * and nothing is left behind in `directory()`.
     *
     * @param path Existing regular file to adopt.
     * @return Path of the file under `directory()`.
     * @throws std::invalid_argument if @p path is not an existing regular file.
     * @throws std::runtime_error if the file cannot be relocated.
     */
    [[nodiscard]] std::filesystem::path adopt(std::filesystem::path const& path) const;

    /**
     * @brief Durably synchronize file data to storage.
     *
     * Not used on the default spill path; exposed for benchmark durability cases.
     *
     * @param path File path.
     */
    void flush(std::filesystem::path const& path) const;

    /**
     * @brief Compare two disk resources.
     *
     * @param other Resource to compare with.
     * @return `true` if both have the same directory and back-reference state.
     */
    [[nodiscard]] bool operator==(DiskResource const& other) const noexcept = default;

  private:
    explicit DiskResource(std::filesystem::path dir_prefix);

    friend class BufferResource;

    std::filesystem::path dir_;
};

/**
 * @brief Spill directory from options.
 *
 * Disabled values (`false`, `none`, …) yield `std::nullopt`. An empty
 * string is treated as unset and uses the default (`false`). A
 * whitespace-only value is rejected.
 *
 * @param options Configuration options.
 * @return Configured directory, if disk spilling is enabled.
 * @throws std::invalid_argument if the option is whitespace-only.
 */
[[nodiscard]] std::optional<std::filesystem::path> spill_dir_from_options(
    config::Options options
);

}  // namespace rapidsmpf
