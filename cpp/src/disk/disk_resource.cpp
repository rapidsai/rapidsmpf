/**
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/sendfile.h>
#include <sys/types.h>
#include <unistd.h>

#include <kvikio/compat_mode.hpp>
#include <kvikio/file_handle.hpp>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/disk/disk_resource.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/utils/misc.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf {

namespace {

/// Remove @p path if it exists, ignoring any error.
void remove_ignoring_errors(std::filesystem::path const& path) noexcept {
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
}

/// Whether @p path is directly under @p dir, comparing directories by device and inode.
/// False on error.
bool is_directly_under(
    std::filesystem::path const& path, std::filesystem::path const& dir
) noexcept {
    std::error_code ec;
    auto const parent = std::filesystem::absolute(path, ec).parent_path();
    return !ec && std::filesystem::equivalent(parent, dir, ec);
}

/// RAII file descriptor.
class ScopedFd {
  public:
    ScopedFd(std::filesystem::path const& path, int flags)
        : fd_{::open(path.c_str(), flags, 0644)} {
        RAPIDSMPF_EXPECTS(
            fd_ >= 0,
            "failed to open " + path.string() + ": " + std::string{std::strerror(errno)},
            std::runtime_error
        );
    }

    ~ScopedFd() noexcept {
        ::close(fd_);
    }

    ScopedFd(ScopedFd const&) = delete;
    ScopedFd& operator=(ScopedFd const&) = delete;

    [[nodiscard]] int get() const noexcept {
        return fd_;
    }

  private:
    int fd_;
};

/// Removes a file when it goes out of scope, unless released.
class FileGuard {
  public:
    /// @param path The file to remove unless released.
    explicit FileGuard(std::filesystem::path path) noexcept : path_{std::move(path)} {}

    ~FileGuard() noexcept {
        if (!path_.empty()) {
            remove_ignoring_errors(path_);
        }
    }

    FileGuard(FileGuard const&) = delete;
    FileGuard& operator=(FileGuard const&) = delete;

    /// @return The guarded path.
    [[nodiscard]] std::filesystem::path const& path() const noexcept {
        return path_;
    }

    /// Keep the file. @return Its path.
    [[nodiscard]] std::filesystem::path release() noexcept {
        return std::exchange(path_, {});
    }

  private:
    std::filesystem::path path_;
};

/// Copy @p size bytes between files with `copy_file_range(2)`, falling back to
/// `sendfile(2)` where it cannot copy between them (e.g. across filesystem types).
/// Returns the bytes copied, fewer than @p size only at the end of the source.
std::size_t copy_bytes(
    std::filesystem::path const& src_path,
    std::filesystem::path const& dst_path,
    std::size_t size,
    off_t src_offset,
    off_t dst_offset
) {
    ScopedFd src{src_path, O_RDONLY};
    ScopedFd dst{dst_path, O_WRONLY | O_CREAT};
    // Calls `step` until `size` bytes are copied or the source ends. Returns nothing,
    // with `errno` set, if the first call cannot copy between the two files.
    auto const copy_loop = [size](auto step) -> std::optional<std::size_t> {
        std::size_t copied = 0;
        while (copied < size) {
            auto const n = step(size - copied);
            if (n < 0) {
                auto const err = errno;
                if (err == EINTR) {
                    continue;
                }
                if (copied == 0
                    && (err == EXDEV || err == EOPNOTSUPP || err == ENOSYS
                        || err == EINVAL))
                {
                    return std::nullopt;
                }
                RAPIDSMPF_FAIL(
                    "file copy failed: " + std::string{std::strerror(err)},
                    std::runtime_error
                );
            }
            if (n == 0) {
                break;  // EOF on the source.
            }
            copied += static_cast<std::size_t>(n);
        }
        return copied;
    };

    auto const copied_from_file_range = copy_loop([&](std::size_t len) {
        return ::copy_file_range(src.get(), &src_offset, dst.get(), &dst_offset, len, 0);
    });
    if (copied_from_file_range.has_value()) {
        return *copied_from_file_range;
    }
    // `sendfile(2)` writes at the file position of `dst`.
    RAPIDSMPF_EXPECTS(
        ::lseek(dst.get(), dst_offset, SEEK_SET) == dst_offset,
        "lseek failed: " + std::string{std::strerror(errno)},
        std::runtime_error
    );
    auto const copied_from_sendfile = copy_loop([&](std::size_t len) {
        return ::sendfile(dst.get(), src.get(), &src_offset, len);
    });
    RAPIDSMPF_EXPECTS(
        copied_from_sendfile.has_value(),
        "sendfile failed: " + std::string{std::strerror(errno)},
        std::runtime_error
    );
    return *copied_from_sendfile;
}

/// Copy all of @p src into the empty file @p dst. Throws on a short copy.
void copy_whole_file(std::filesystem::path const& src, std::filesystem::path const& dst) {
    auto const size = std::filesystem::file_size(src);
    auto const copied = copy_bytes(src, dst, size, 0, 0);
    RAPIDSMPF_EXPECTS(
        copied == size,
        "copied " + format_nbytes(copied) + " of " + format_nbytes(size) + " from "
            + src.string() + " to " + dst.string(),
        std::runtime_error
    );
}

}  // namespace

DiskResource::DiskResource(std::filesystem::path dir_prefix) {
    auto const parent = dir_prefix.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        RAPIDSMPF_EXPECTS(
            !ec,
            "failed to create directory " + parent.string() + ": " + ec.message(),
            std::runtime_error
        );
    }

    auto path_template = dir_prefix.string() + "-XXXXXX";
    auto const* path = ::mkdtemp(path_template.data());
    auto const create_error = errno;
    RAPIDSMPF_EXPECTS(
        path != nullptr,
        "failed to create a unique directory from " + path_template + ": "
            + std::string{std::strerror(create_error)},
        std::runtime_error
    );
    dir_ = path;
}

DiskResource::~DiskResource() noexcept {
    // Buffers remove their own files, so anything left is leaked.
    std::error_code ec;
    if (!std::filesystem::is_empty(dir_, ec) && !ec) {
        std::cerr << "DiskResource directory '" << dir_.string()
                  << "' is not empty, removing the files left in it\n";
    }
    std::filesystem::remove_all(dir_, ec);
    if (ec) {
        std::cerr << "Error removing DiskResource directory '" << dir_.string()
                  << "': " << ec.message() << '\n';
    }
}

std::filesystem::path DiskResource::create_unique_path() const {
    auto path_template = (dir_ / "XXXXXX").string();
    auto const fd = ::mkstemp(path_template.data());
    auto const open_error = errno;
    RAPIDSMPF_EXPECTS(
        fd >= 0,
        "failed to reserve a unique file under " + dir_.string() + ": "
            + std::string{std::strerror(open_error)},
        std::runtime_error
    );
    if (::close(fd) != 0) {
        auto const err = errno;
        remove_ignoring_errors(path_template);
        RAPIDSMPF_FAIL(
            "close after file reservation failed: " + std::string{std::strerror(err)},
            std::runtime_error
        );
    }
    return path_template;
}

std::size_t DiskResource::write(
    std::filesystem::path const& path,
    void const* data,
    std::size_t size,
    cuda::stream_ref stream,
    std::ptrdiff_t file_offset
) const {
    kvikio::FileHandle file{
        path.string(),
        std::filesystem::exists(path) ? "r+" : "w+",
        kvikio::FileHandle::m644,
        kvikio::CompatMode::AUTO
    };
    stream.sync();
    return file
        .pwrite(
            data,
            size,
            safe_cast<std::size_t>(file_offset),
            kvikio::defaults::task_size(),
            kvikio::defaults::gds_threshold(),
            false  // sync_default_stream
        )
        .get();
}

std::size_t DiskResource::read(
    std::filesystem::path const& path,
    void* data,
    std::size_t size,
    cuda::stream_ref stream,
    std::ptrdiff_t file_offset
) const {
    kvikio::FileHandle file{
        path.string(), "r", kvikio::FileHandle::m644, kvikio::CompatMode::AUTO
    };
    stream.sync();
    return file
        .pread(
            data,
            size,
            safe_cast<std::size_t>(file_offset),
            kvikio::defaults::task_size(),
            kvikio::defaults::gds_threshold(),
            false  // sync_default_stream
        )
        .get();
}

std::size_t DiskResource::copy(
    std::filesystem::path const& src_path,
    std::filesystem::path const& dst_path,
    std::size_t size,
    cuda::stream_ref stream,
    std::ptrdiff_t src_offset,
    std::ptrdiff_t dst_offset
) const {
    RAPIDSMPF_EXPECTS(
        src_path != dst_path,
        "source and destination paths must differ",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        src_offset >= 0 && dst_offset >= 0,
        "file offsets must be non-negative",
        std::invalid_argument
    );
    stream.sync();
    return copy_bytes(
        src_path,
        dst_path,
        size,
        static_cast<off_t>(src_offset),
        static_cast<off_t>(dst_offset)
    );
}

std::filesystem::path DiskResource::clone(
    std::filesystem::path const& path, cuda::stream_ref stream
) const {
    RAPIDSMPF_EXPECTS(
        std::filesystem::is_regular_file(path),
        "cannot clone " + path.string() + ": not a regular file",
        std::invalid_argument
    );
    stream.sync();
    FileGuard new_path{create_unique_path()};
    copy_whole_file(path, new_path.path());
    return new_path.release();
}

std::filesystem::path DiskResource::adopt(std::filesystem::path const& path) const {
    RAPIDSMPF_EXPECTS(
        std::filesystem::is_regular_file(path),
        "cannot adopt " + path.string() + ": not a regular file",
        std::invalid_argument
    );
    // If the check fails, we fall through to relocation, which is always safe.
    if (is_directly_under(path, dir_)) {
        return path;
    }
    // The source is removed only once the copy is complete, so a failure leaves it
    // intact.
    FileGuard new_path{create_unique_path()};
    std::error_code ec;
    std::filesystem::rename(path, new_path.path(), ec);
    if (ec == std::errc::cross_device_link) {
        copy_whole_file(path, new_path.path());
        std::filesystem::remove(path, ec);
    }
    RAPIDSMPF_EXPECTS(
        !ec,
        "failed to adopt " + path.string() + " into " + dir_.string() + ": "
            + ec.message(),
        std::runtime_error
    );
    return new_path.release();
}

void DiskResource::flush(std::filesystem::path const& path) const {
    auto const fd = ::open(path.c_str(), O_RDONLY);
    RAPIDSMPF_EXPECTS(
        fd >= 0,
        "open for fdatasync failed: " + std::string{std::strerror(errno)},
        std::runtime_error
    );
    if (::fdatasync(fd) != 0) {
        auto const error = std::string{std::strerror(errno)};
        ::close(fd);
        RAPIDSMPF_FAIL("fdatasync failed: " + error, std::runtime_error);
    }
    RAPIDSMPF_EXPECTS(
        ::close(fd) == 0,
        "close after fdatasync failed: " + std::string{std::strerror(errno)},
        std::runtime_error
    );
}

std::optional<std::filesystem::path> spill_dir_from_options(config::Options options) {
    return options.get<std::optional<std::filesystem::path>>(
        "disk_spill_dir",
        [](std::string const& value) -> std::optional<std::filesystem::path> {
            auto parsed = parse_optional(value);
            if (!parsed.has_value()) {
                return std::nullopt;
            }
            RAPIDSMPF_EXPECTS(
                !trim(*parsed).empty(),
                "`disk_spill_dir` must be a non-empty path",
                std::invalid_argument
            );
            return std::filesystem::path{*parsed};
        }
    );
}

}  // namespace rapidsmpf
