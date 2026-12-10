/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <filesystem>
#include <optional>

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
 * and any files left in it are removed when the resource is destroyed.
 */
class DiskResource : public BackRefMixin<BufferResource> {
  public:
    /**
     * @brief Remove the directory and any files left in it.
     *
     * Buffers remove their own files, so files left here are leaked, for example a file
     * released from a buffer. Removing them logs a warning.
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
     * `copy_file_range(2)`, which shares the blocks instead of copying them on
     * filesystems that support it, such as XFS and btrfs. Falls back to `sendfile(2)`
     * where `copy_file_range(2)` cannot copy between the two files, for example across
     * filesystems of different types. The destination is created if missing, and
     * existing bytes outside the written range are preserved.
     *
     * @param src_path Source file path.
     * @param dst_path Destination file path. Must not be the same file as @p src_path,
     *        including through a different spelling of the path or a hard link.
     * @param size Number of bytes to copy.
     * @param stream CUDA stream to synchronize before the copy.
     * @param src_offset Byte offset within the source file.
     * @param dst_offset Byte offset within the destination file.
     * @return Number of bytes transferred. The caller must check this against
     *         @p size.
     * @throws std::invalid_argument if @p src_path and @p dst_path are the same file or
     *         an offset is negative.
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
     * Copies the whole file the same way as `copy()`, which shares the blocks instead of
     * copying them on filesystems that support it. Either way, later writes to one file
     * never affect the other.
     *
     * The file size is read before the copy. A file that shrinks in the meantime makes
     * the call throw, while bytes appended to it are not copied. Do not clone files that
     * are still being written.
     *
     * @param path Existing regular file to clone. May be outside `directory()`.
     * @param stream CUDA stream to synchronize before cloning, as in `copy()`.
     * @return Path of the new file under `directory()`.
     * @throws std::invalid_argument if @p path is not an existing regular file.
     * @throws std::runtime_error if the copy fails. Nothing is left behind in
     *         `directory()` in that case.
     */
    [[nodiscard]] std::filesystem::path clone(
        std::filesystem::path const& path, cuda::stream_ref stream
    ) const;

    /**
     * @brief Take ownership of a file by placing it under `directory()`.
     *
     * If @p path is already directly under `directory()` (compared by device and inode,
     * so equivalent spellings of the directory match), it is returned unchanged.
     * Otherwise the file is relocated to a new unique path under `directory()`.
     * This uses `rename(2)` (atomic, no copy) and, if @p path is on a different
     * filesystem, falls back to copying the file with `copy()` and removing the source,
     * which is proportional to the file size. If relocation fails, the source is left
     * in place and nothing is left behind in `directory()`.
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
