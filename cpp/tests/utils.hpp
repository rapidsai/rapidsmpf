/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <unistd.h>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <rmm/mr/per_device_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/packed_data.hpp>

/// @brief Block a CUDA stream until released, and synchronize it on destruction.
class StreamBlocker {
  public:
    explicit StreamBlocker(cuda::stream_ref stream) : stream_{stream} {
        RAPIDSMPF_CUDA_TRY(cudaLaunchHostFunc(stream_.get(), block, &released_));
    }

    ~StreamBlocker() {
        release();
        std::ignore = cudaStreamSynchronize(stream_.get());
    }

    StreamBlocker(StreamBlocker const&) = delete;
    StreamBlocker& operator=(StreamBlocker const&) = delete;
    StreamBlocker(StreamBlocker&&) = delete;
    StreamBlocker& operator=(StreamBlocker&&) = delete;

    /// @brief Unblock the stream without waiting for its work to complete.
    void release() noexcept {
        released_.store(true, std::memory_order_release);
    }

  private:
    static void CUDART_CB block(void* flag) {
        auto* released = static_cast<std::atomic<bool>*>(flag);
        while (!released->load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    cuda::stream_ref stream_;
    std::atomic<bool> released_{false};
};

/**
 * @brief RAII temporary directory created under GTest's temp directory.
 *
 * The directory is created on construction and recursively removed on
 * destruction. Removal errors are ignored.
 */
class TempDir {
  public:
    /**
     * @brief Create a temporary directory.
     *
     * @param parent Directory to create it under. Defaults to `testing::TempDir()`.
     */
    explicit TempDir(std::optional<std::filesystem::path> parent = std::nullopt)
        : path_(unique_path(parent.value_or(std::filesystem::path(testing::TempDir())))) {
        std::error_code ec;
        if (!std::filesystem::create_directories(path_, ec) || ec) {
            throw std::runtime_error(
                "Failed to create temp directory: " + path_.string()
            );
        }
    }

    ~TempDir() noexcept {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        // Intentionally ignore errors in destructor.
    }

    TempDir(TempDir const&) = delete;
    TempDir& operator=(TempDir const&) = delete;
    TempDir(TempDir&&) = delete;
    TempDir& operator=(TempDir&&) = delete;

    /// @brief Returns the path to the temporary directory.
    [[nodiscard]] std::filesystem::path const& path() const noexcept {
        return path_;
    }

  private:
    static std::filesystem::path unique_path(std::filesystem::path const& parent) {
        static std::atomic<std::uint64_t> counter{0};
        return parent
               / ("tmp_" + std::to_string(::getpid()) + "_"
                  + std::to_string(counter.fetch_add(1, std::memory_order_relaxed)));
    }

    std::filesystem::path path_;
};

/**
 * @brief Create a buffer resource for tests, optionally with a disk resource.
 *
 * Pinned memory is always disabled.
 *
 * @param spill_directory Directory for disk files, `std::nullopt` disables disk.
 * @param host_mem_limit Limit in bytes of host memory, `std::nullopt` for unlimited. A
 * limit of zero leaves no room, so the only spill target for device data is disk.
 * @param allow_overbooking_by_default The default overbooking policy.
 * @return The buffer resource.
 */
[[nodiscard]] inline std::shared_ptr<rapidsmpf::BufferResource> create_br(
    std::optional<std::filesystem::path> spill_directory = std::nullopt,
    std::optional<std::int64_t> host_mem_limit = std::nullopt,
    rapidsmpf::AllowOverbooking allow_overbooking_by_default =
        rapidsmpf::AllowOverbooking::YES
) {
    std::unordered_map<rapidsmpf::MemoryType, std::int64_t> memory_limits;
    if (host_mem_limit.has_value()) {
        memory_limits[rapidsmpf::MemoryType::HOST] = *host_mem_limit;
    }
    return rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        rapidsmpf::PinnedMemoryDisabled,
        std::move(memory_limits),
        std::nullopt,
        std::make_shared<rapidsmpf::StreamPool>(1),
        rapidsmpf::Statistics::disabled(),
        std::move(spill_directory),
        std::chrono::milliseconds{100},
        allow_overbooking_by_default
    );
}

/// @brief Pinned pool cap used by `create_br_with_capped_pinned_pool()`. CUDA rounds
/// small caps up (to 32 MiB on the systems tested), so don't go lower. Tests skip if a
/// platform rounds this to a pool that can serve `exceeds_capped_pinned_pool`.
constexpr std::size_t capped_pinned_pool_size = 32ull << 20;

/// @brief An allocation expected to exceed a pool capped at
/// `capped_pinned_pool_size`. Tests verify that it does and skip otherwise.
constexpr std::size_t exceeds_capped_pinned_pool = 4 * capped_pinned_pool_size;

/**
 * @brief Create a buffer resource whose pinned pool runs out before its reservations.
 *
 * The pinned pool is capped at @p pool_cap, but no `PINNED_HOST` limit is set, so a
 * `PINNED_HOST` reservation larger than the cap succeeds and the allocation then fails
 * with an out-of-memory `cuda::cuda_error`. This is how an exhausted (or fragmented)
 * host NUMA node shows up for an uncapped pool. Requires pinned memory support.
 *
 * @param pool_cap The pinned pool's `max_pool_size`.
 * @param memory_limits Limits of the other memory types.
 * @param periodic_spill_check Pause of the periodic spill thread, `std::nullopt` for
 * none.
 * @return The buffer resource.
 */
[[nodiscard]] inline std::shared_ptr<rapidsmpf::BufferResource>
create_br_with_capped_pinned_pool(
    std::size_t pool_cap = capped_pinned_pool_size,
    std::unordered_map<rapidsmpf::MemoryType, std::int64_t> memory_limits = {},
    std::optional<rapidsmpf::Duration> periodic_spill_check = std::nullopt
) {
    return rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        rapidsmpf::PinnedPoolProperties{.max_pool_size = pool_cap},
        std::move(memory_limits),
        periodic_spill_check
    );
}

/**
 * @brief Move the data of a packed data object to disk.
 *
 * @param packed_data The packed data. Its data must not be `nullptr`.
 * @param br Buffer resource with a disk resource.
 * @return The packed data with its data on disk.
 */
[[nodiscard]] inline rapidsmpf::PackedData move_to_disk(
    rapidsmpf::PackedData&& packed_data, rapidsmpf::BufferResource& br
) {
    auto res = br.reserve_or_fail(packed_data.data->size, rapidsmpf::MemoryType::DISK);
    packed_data.data = br.move(std::move(packed_data.data), res);
    return std::move(packed_data);
}

/// @brief User-defined literal for specifying memory sizes in KiB.
constexpr std::size_t operator"" _KiB(unsigned long long val) {
    return val * (1 << 10);
}

/// @brief User-defined literal for specifying memory sizes in MiB.
constexpr std::size_t operator"" _MiB(unsigned long long val) {
    return val * (1ull << 20);
}

/// @brief User-defined literal for specifying memory sizes in GiB.
constexpr std::size_t operator"" _GiB(unsigned long long val) {
    return val * (1 << 30);
}

template <typename T>
[[nodiscard]] std::vector<T> iota_vector(std::size_t nelem, T start = 0) {
    std::vector<T> ret(nelem);
    std::iota(ret.begin(), ret.end(), start);
    return ret;
}

template <typename T>
[[nodiscard]] inline std::vector<T> random_vector(
    std::int64_t seed,
    std::size_t nelem,
    T min = std::numeric_limits<T>::min(),
    T max = std::numeric_limits<T>::max()
) {
    std::mt19937 rng(static_cast<std::mt19937::result_type>(seed));
    std::uniform_int_distribution<T> dist(min, max);
    std::vector<T> ret(nelem);
    std::generate(ret.begin(), ret.end(), [&]() { return dist(rng); });
    return ret;
}

/// @brief Create a PackedData object from a host buffer
[[nodiscard]] inline rapidsmpf::PackedData create_packed_data(
    std::span<std::uint8_t const> metadata,
    std::span<std::uint8_t const> data,
    cuda::stream_ref stream,
    rapidsmpf::BufferResource* br
) {
    auto metadata_ptr =
        std::make_unique<std::vector<std::uint8_t>>(metadata.begin(), metadata.end());

    auto reservation = br->reserve(
        rapidsmpf::MemoryType::DEVICE, data.size(), rapidsmpf::AllowOverbooking::YES
    );
    auto data_ptr =
        std::make_unique<rmm::device_buffer>(data.data(), data.size(), stream);
    stream.sync();
    return rapidsmpf::PackedData{
        std::move(metadata_ptr), br->move(std::move(data_ptr), stream)
    };
}

/**
 * @brief Generate a packed data object with the given number of elements and offset.
 *
 * Both metadata and data contain the same integer sequence of type T.
 *
 * @tparam T Element type stored in the buffer (default: int).
 * @param n_elements Number of elements in the sequence.
 * @param offset Starting value of the sequence.
 * @param stream CUDA stream for device allocation.
 * @param br Buffer resource used for allocations.
 * @param mem_type Memory type of the data buffer. `MemoryType::DISK` requires a disk
 * resource in @p br.
 * @param allow_overbooking Whether the reservation of the data buffer may overbook.
 * @return A packed data object containing metadata and data.
 */
template <typename T = int>
[[nodiscard]] inline rapidsmpf::PackedData generate_packed_data(
    std::size_t n_elements,
    T offset,
    cuda::stream_ref stream,
    rapidsmpf::BufferResource& br,
    rapidsmpf::MemoryType mem_type = rapidsmpf::MemoryType::DEVICE,
    rapidsmpf::AllowOverbooking allow_overbooking = rapidsmpf::AllowOverbooking::YES
) {
    auto const values = iota_vector<T>(n_elements, offset);
    auto const* bytes = reinterpret_cast<std::uint8_t const*>(values.data());

    auto metadata = std::make_unique<std::vector<std::uint8_t>>(
        bytes, bytes + values.size() * sizeof(T)
    );
    // Disk buffers are not addressable, so fill a host buffer and move it to disk.
    auto const fill_type =
        mem_type == rapidsmpf::MemoryType::DISK ? rapidsmpf::MemoryType::HOST : mem_type;
    auto [reservation, _] = br.reserve(fill_type, metadata->size(), allow_overbooking);
    auto data = br.make_buffer(stream, std::move(reservation));

    data->write_access([d_ptr = metadata->data(), m_size = metadata->size()](
                           std::byte* ptr, cuda::stream_ref op_stream
                       ) {
        RAPIDSMPF_CUDA_TRY(rapidsmpf::cuda_memcpy_async(ptr, d_ptr, m_size, op_stream));
    });
    data->latest_write_event().host_wait();

    if (mem_type == rapidsmpf::MemoryType::DISK) {
        auto disk_res = br.reserve_or_fail(data->size, rapidsmpf::MemoryType::DISK);
        data = br.move(std::move(data), disk_res);
    }
    return {std::move(metadata), std::move(data)};
}

/**
 * @brief Validate a packed data object by checking metadata and GPU data contents.
 *
 * @tparam T Element type stored in the buffer (default: int).
 * @param packed_data Packed data object to validate.
 * @param n_elements Expected number of elements.
 * @param offset Expected starting value of the sequence.
 * @param stream CUDA stream used for device-host transfers.
 * @param br Buffer resource used for host allocation.
 */
template <typename T = int>
inline void validate_packed_data(
    rapidsmpf::PackedData&& packed_data,
    std::size_t n_elements,
    T offset,
    cuda::stream_ref stream,
    rapidsmpf::BufferResource& br
) {
    auto const& metadata = *packed_data.metadata;
    EXPECT_EQ(n_elements * sizeof(T), metadata.size());

    for (std::size_t i = 0; i < n_elements; i++) {
        T val;
        std::memcpy(&val, metadata.data() + i * sizeof(T), sizeof(T));
        EXPECT_EQ(offset + static_cast<T>(i), val);
    }

    auto const size = packed_data.data->size;
    EXPECT_EQ(n_elements * sizeof(T), size);

    // Copy into a host buffer with overbooking.
    auto [res, _] =
        br.reserve(rapidsmpf::MemoryType::HOST, size, rapidsmpf::AllowOverbooking::YES);
    auto data_on_host = br.make_buffer(stream, std::move(res));
    rapidsmpf::buffer_copy(br.statistics(), *data_on_host, *packed_data.data, size);
    data_on_host->latest_write_event().host_wait();
    auto const* host_ptr = reinterpret_cast<std::uint8_t const*>(data_on_host->data());
    EXPECT_TRUE(std::ranges::equal(metadata, std::span{host_ptr, size}));
}

/**
 * @brief Device memory resource that can inject stream-ordered delays.
 *
 * When enabled, each allocation enqueues a host callback on the allocation
 * stream that sleeps for a configurable duration. This blocks the CUDA stream
 * (making `cudaEventQuery` return not-ready) without blocking the host thread,
 * so the progress thread's event loop continues to run while data buffers
 * appear unready.
 */
class DelayedMemoryResource {
  public:
    DelayedMemoryResource(
        rmm::device_async_resource_ref upstream, std::chrono::milliseconds delay
    )
        : upstream_{upstream}, delay_{delay} {}

    void* allocate_sync(std::size_t, std::size_t) {
        RAPIDSMPF_FAIL("synchronous allocation not supported", std::invalid_argument);
    }

    void deallocate_sync(void*, std::size_t, std::size_t) noexcept {
        RAPIDSMPF_FATAL("synchronous deallocation not supported");
    }

    void* allocate(
        cuda::stream_ref stream,
        std::size_t size,
        std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT
    ) {
        void* ptr = upstream_.allocate(stream, size, alignment);
        if (size > 0) {
            RAPIDSMPF_CUDA_TRY(cudaLaunchHostFunc(
                stream.get(), sleep_on_stream, new std::chrono::milliseconds(delay_)
            ));
        }
        return ptr;
    }

    void deallocate(
        cuda::stream_ref stream,
        void* ptr,
        std::size_t size,
        std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT
    ) noexcept {
        upstream_.deallocate(stream, ptr, size, alignment);
    }

    bool operator==(DelayedMemoryResource const& other) const noexcept {
        return this == &other;
    }

    bool operator!=(DelayedMemoryResource const& other) const noexcept {
        return !(this == &other);
    }

    friend void get_property(
        DelayedMemoryResource const&, cuda::mr::device_accessible
    ) noexcept {}

  private:
    static void CUDART_CB sleep_on_stream(void* user_data) {
        auto* delay = static_cast<std::chrono::milliseconds*>(user_data);
        std::this_thread::sleep_for(*delay);
        delete delay;
    }

    cuda::mr::any_resource<cuda::mr::device_accessible> upstream_;
    std::chrono::milliseconds delay_;
};

static_assert(cuda::mr::resource<DelayedMemoryResource>);
static_assert(
    cuda::mr::resource_with<DelayedMemoryResource, cuda::mr::device_accessible>
);
