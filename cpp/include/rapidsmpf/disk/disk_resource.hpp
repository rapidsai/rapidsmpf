/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <chrono>
#include <cstddef>
#include <filesystem>
#include <optional>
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
 * A file can be handed over to another resource, possibly in another process, by
 * marking it with `mark_handed_over()` and passing the marked path to the new owner,
 * which takes it with `adopt()`. The destructor waits for marked files to be adopted
 * before it removes the directory.
 */
class DiskResource : public BackRefMixin<BufferResource> {
  public:
    /// Suffix of files under `directory()` that were handed over but not yet adopted.
    static constexpr std::string_view handoff_suffix = ".handoff";

    /// How long the destructor waits for handed-over files to be adopted.
    static constexpr std::chrono::seconds handoff_timeout{60};

    /**
     * @brief Wait for handed-over files to be adopted, then remove the directory.
     *
     * Polls once a second for files marked with `mark_handed_over()` to leave
     * `directory()`, for up to `handoff_timeout`. Returns at once if there are none.
     * Files still there after the timeout are left in place and an error is logged.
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
     * @brief Mark a file under `directory()` as handed over to another owner.
     *
     * Renames @p path in place to @p path + `handoff_suffix`. The new owner takes the
     * marked file with `adopt()`, which moves it out of this directory. Until then, the
     * destructor of this resource waits for it (see `~DiskResource()`).
     *
     * @param path Existing regular file directly under `directory()`, not yet marked.
     * @return The marked path, canonical (absolute, with symlinks resolved) so that it
     *         does not depend on how `directory()` is spelled, to pass to the new owner.
     * @throws std::invalid_argument if @p path is not an existing regular file or is
     *         already marked.
     * @throws std::runtime_error if the path cannot be resolved or the rename fails.
     */
    [[nodiscard]] std::filesystem::path mark_handed_over(
        std::filesystem::path const& path
    ) const;

    /**
     * @brief Take ownership of a file by placing it under `directory()`.
     *
     * If @p path is already directly under `directory()` (compared by device and inode,
     * so equivalent spellings of the directory match) and is not marked as handed over,
     * it is returned unchanged.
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
