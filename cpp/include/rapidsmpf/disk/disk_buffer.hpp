/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include <cuda/stream>

#include <rapidsmpf/disk/disk_resource.hpp>

namespace rapidsmpf {

/**
 * @brief File-backed handle to a byte buffer.
 *
 * `DiskBuffer` owns a backing file and deletes it on `deallocate()` or
 * destruction. Disk-backed `Buffer` objects store a `DiskBuffer` as their
 * storage.
 *
 * @note The backing file is owned by the `DiskBuffer`. Callers must not modify or delete
 * it through `path()`. `release()` hands the file over to the caller.
 */
class DiskBuffer {
  public:
    /**
     * @brief Create a file-backed buffer.
     *
     * The buffer keeps @p disk alive, and the buffer resource @p disk belongs to, if
     * any.
     *
     * @param disk Disk resource used to create and access the backing file.
     * @param size Logical buffer size in bytes.
     * @param stream CUDA stream associated with the buffer.
     *
     * @throws std::bad_weak_ptr if the buffer resource of @p disk has been destroyed.
     */
    DiskBuffer(
        std::shared_ptr<DiskResource> disk, std::size_t size, cuda::stream_ref stream
    );

    /**
     * @brief Create a buffer that takes ownership of an existing file.
     *
     * The file is placed under @p disk's directory with `DiskResource::adopt()`, which
     * copies it if it is on a different filesystem. The logical size is the file's size.
     * Like any backing file, it is deleted when the buffer is deallocated or destroyed.
     *
     * The buffer keeps @p disk alive, and the buffer resource @p disk belongs to, if
     * any.
     *
     * @param disk Disk resource used to access the backing file.
     * @param path Existing regular file to take ownership of.
     * @param stream CUDA stream associated with the buffer.
     * @throws std::bad_weak_ptr if the buffer resource of @p disk has been destroyed.
     * @throws std::invalid_argument if @p path is not an existing regular file.
     * @throws std::runtime_error if the file cannot be placed under @p disk's directory.
     * @throws std::filesystem::filesystem_error if the file's size cannot be queried. The
     *         file is deleted in that case.
     */
    DiskBuffer(
        std::shared_ptr<DiskResource> disk,
        std::filesystem::path path,
        cuda::stream_ref stream
    );

    ~DiskBuffer();

    /// @brief Move constructor.
    /// @param other Buffer to move from.
    DiskBuffer(DiskBuffer&& other) noexcept;

    /**
     * @brief Move assignment.
     *
     * Deletes this buffer's current backing file (if any), then takes over @p other's
     * disk resource and backing file in place. No file data is copied. @p other is left
     * without a backing file and with a zero size. To place the file under a different
     * disk resource first, call `other.relocate(...)` before assigning.
     *
     * @param other Buffer to move from.
     * @return Reference to this buffer.
     */
    DiskBuffer& operator=(DiskBuffer&& other) noexcept;
    DiskBuffer(DiskBuffer const&) = delete;  ///< Not copyable.
    DiskBuffer& operator=(DiskBuffer const&) = delete;  ///< Not copy-assignable.

    /**
     * @brief Logical size of the buffer.
     *
     * @return Buffer size in bytes.
     */
    [[nodiscard]] std::size_t size() const noexcept {
        return size_;
    }

    /**
     * @brief Current size of the backing file.
     *
     * @return Backing file size in bytes.
     * @throws std::logic_error if the buffer has no backing file (after `release()` or
     * `deallocate()`).
     * @throws std::filesystem::filesystem_error if the size cannot be queried, e.g. the
     *         file was removed.
     * @throws std::overflow_error if the size does not fit in `std::size_t`.
     */
    [[nodiscard]] std::size_t file_size() const;

    /**
     * @brief Whether the buffer holds no data.
     *
     * A buffer is empty if its logical `size() == 0` or if its backing file is empty,
     * e.g. a freshly created buffer that has not been written to yet.
     *
     * @return `true` if the buffer holds no data.
     * @throws See `file_size()`, which is queried when `size()` is non-zero.
     */
    [[nodiscard]] bool is_empty() const;

    /**
     * @brief Copy the backing file contents into a host `std::vector`.
     *
     * This is primarily intended for debugging or testing.
     *
     * @return A vector containing the backing file bytes.
     * @throws See `file_size()`.
     */
    [[nodiscard]] std::vector<std::uint8_t> copy_to_uint8_vector() const;

    /**
     * @brief Path to the backing file.
     *
     * The file is owned by this buffer: callers must not modify or delete it.
     *
     * @return Filesystem path to the backing file (empty if there is none).
     */
    [[nodiscard]] std::filesystem::path const& path() const noexcept {
        return path_;
    }

    /**
     * @brief Disk resource used for backing-file I/O.
     *
     * @return Shared pointer to the disk resource.
     */
    [[nodiscard]] std::shared_ptr<DiskResource> const& disk_resource() const noexcept {
        return disk_;
    }

    /**
     * @brief Get the CUDA stream associated with this buffer.
     *
     * @return CUDA stream reference.
     */
    [[nodiscard]] cuda::stream_ref stream() const noexcept {
        return stream_;
    }

    /**
     * @brief Set the CUDA stream associated with this buffer.
     *
     * @param stream New CUDA stream.
     */
    void set_stream(cuda::stream_ref stream) noexcept;

    /**
     * @brief Delete the backing file, if any.
     *
     * After deallocation the buffer has no backing file. Safe to call multiple times.
     */
    void deallocate() noexcept;

    /**
     * @brief Release ownership of the backing file without deleting it.
     *
     * After this call the buffer has no backing file, `size()` is zero, and this buffer
     * no longer deletes the file. The caller owns it, but it stays in the disk
     * resource's directory, which removes it when destroyed, unless the caller moves it
     * out first. Returns an empty path if there is no backing file.
     *
     * @return Path of the released backing file.
     */
    [[nodiscard]] std::filesystem::path release() noexcept;

    /**
     * @brief Move the backing file under another disk resource.
     *
     * Uses `DiskResource::adopt()`, which copies the file when @p disk is on a different
     * filesystem. If relocation fails, this buffer is left unchanged.
     *
     * Afterwards the buffer keeps the buffer resource of @p disk alive, also after an
     * earlier `release_owner()`. It keeps using its stream, which may belong to the
     * stream pool of another buffer resource.
     *
     * @param disk Disk resource to move the backing file to.
     * @throws std::invalid_argument if the backing file no longer exists.
     * @throws std::runtime_error if the file cannot be relocated.
     * @throws std::bad_weak_ptr if the buffer resource of @p disk has been destroyed.
     */
    void relocate(std::shared_ptr<DiskResource> disk);

    /**
     * @brief Stop this buffer from keeping its buffer resource alive.
     *
     * See `Buffer::release_owner()`. The buffer still keeps its disk resource alive.
     */
    void release_owner() noexcept;

  private:
    std::shared_ptr<DiskResource> disk_;
    /// A copy of the back-reference of `disk_`, which keeps the buffer resource of
    /// `disk_` alive like the buffer resource of any other buffer.
    BackRefMixin<BufferResource> owner_;
    std::filesystem::path path_;
    std::size_t size_;
    cuda::stream_ref stream_;
};

}  // namespace rapidsmpf
