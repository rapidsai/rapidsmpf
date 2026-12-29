/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */


#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/stream>

#include <rmm/error.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <rapidsmpf/communicator/mpi.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/memory/packed_data.hpp>
#include <rapidsmpf/memory/reservation_events.hpp>
#include <rapidsmpf/memory/spill.hpp>
#include <rapidsmpf/rmm_resource_adaptor.hpp>
#include <rapidsmpf/shuffler/shuffler.hpp>
#include <rapidsmpf/statistics.hpp>
#include <rapidsmpf/utils/misc.hpp>

#include "utils.hpp"

using namespace rapidsmpf;

/**
 * @brief Allocate a Buffer and initialize its contents to zero.
 *
 * @param br Buffer resource used for allocation.
 * @param size Number of bytes to allocate.
 * @param stream CUDA stream associated with the allocation.
 * @param reservation Memory reservation used to track the allocation.
 * @return A unique pointer to the zero-initialized Buffer.
 */
std::unique_ptr<Buffer> zeros(
    BufferResource& br,
    std::size_t size,
    cuda::stream_ref stream,
    MemoryReservation& reservation
) {
    auto ret = br.make_buffer(size, stream, reservation);
    if (size > 0) {
        ret->write_access([&](std::byte* ptr, cuda::stream_ref s) {
            RAPIDSMPF_CUDA_TRY(cudaMemsetAsync(ptr, 0, size, s.get()));
        });
    }
    return ret;
}

/**
 * @brief The outstanding reservations of a memory type, in bytes.
 *
 * @param br Buffer resource to query.
 * @param mem_type The target memory type.
 * @return The reserved bytes.
 */
std::int64_t reserved_bytes(BufferResource const& br, MemoryType mem_type) {
    return br.memory_available(mem_type) - br.memory_available_for_reservation(mem_type);
}

TEST(BufferResource, MoveDefaultConstructedDeviceBuffer) {
    StreamPool stream_pool{1};
    auto stream = stream_pool.get_stream();
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());

    auto buffer = br->move(std::make_unique<rmm::device_buffer>(), stream);

    EXPECT_EQ(buffer->size, 0U);
    EXPECT_EQ(buffer->stream().get(), stream.get());
    EXPECT_NO_THROW(buffer->latest_write_event().host_wait());
}

namespace {

std::vector<std::uint8_t> fill_pattern(
    void* dev, std::size_t n, cuda::stream_ref stream
) {
    std::vector<std::uint8_t> h(n);
    for (std::size_t i = 0; i < n; ++i) {
        h[i] = static_cast<std::uint8_t>(i * 7 + 3);
    }
    RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(dev, h.data(), n, stream));
    return h;
}

std::vector<std::uint8_t> read_back(
    void const* dev, std::size_t n, cuda::stream_ref stream
) {
    std::vector<std::uint8_t> h(n);
    RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(h.data(), dev, n, stream));
    stream.sync();
    return h;
}

}  // namespace

TEST(BufferResource, AllocateDeviceHoldsCudaDeviceBuffer) {
    StreamPool stream_pool{1};
    auto stream = stream_pool.get_stream();
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    auto [res, _] = br->reserve(MemoryType::DEVICE, 1024, AllowOverbooking::YES);
    auto buf = br->make_buffer(1024, stream, res);
    EXPECT_EQ(buf->mem_type(), MemoryType::DEVICE);
    auto const& storage = buf->get_storage<Buffer::DeviceBufferT>();
    ASSERT_NE(storage, nullptr);
    EXPECT_EQ(storage->size(), 1024U);
}

TEST(BufferResource, NativeMoveAndReleaseAreZeroCopy) {
    StreamPool stream_pool{2};
    auto stream = stream_pool.get_stream();
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    constexpr std::size_t n = 4096;

    auto src = std::make_unique<cuda::device_buffer<std::uint8_t>>(
        stream, br->device_mr(), n, cuda::no_init
    );
    auto const* ptr = src->data();
    auto expected = fill_pattern(src->data(), n, stream);

    auto buf = br->move(std::move(src), stream);
    EXPECT_EQ(buf->mem_type(), MemoryType::DEVICE);
    EXPECT_EQ(buf->size, n);
    buf->latest_write_event().host_wait();
    EXPECT_EQ(reinterpret_cast<void const*>(buf->data()), ptr);

    auto [res, _] = br->reserve(MemoryType::DEVICE, n, AllowOverbooking::YES);
    auto out = br->move_to_cuda_device_buffer(std::move(buf), res);
    EXPECT_EQ(out->data(), ptr);
    EXPECT_EQ(read_back(out->data(), n, out->stream()), expected);

    EXPECT_THROW(
        std::ignore =
            br->move(std::unique_ptr<cuda::device_buffer<std::uint8_t>>{}, stream),
        std::invalid_argument
    );
}

TEST(BufferResource, RmmShimsCopyDeviceMemoryAndRecordStats) {
    StreamPool stream_pool{1};
    auto stream = stream_pool.get_stream();
    auto stats = Statistics::create();
    rmm::mr::cuda_memory_resource mr_cuda;
    auto br = BufferResource::create(
        mr_cuda,
        PinnedMemoryDisabled,
        {},
        std::nullopt,
        std::make_shared<StreamPool>(1),
        stats
    );
    constexpr std::size_t n = 4096;

    // rmm -> Buffer: different pointer, same bytes.
    auto rmm_buf = std::make_unique<rmm::device_buffer>(n, stream, br->device_mr());
    auto const* rmm_ptr = rmm_buf->data();
    auto expected = fill_pattern(rmm_buf->data(), n, stream);
    auto buf = br->move(std::move(rmm_buf), stream);
    EXPECT_EQ(buf->mem_type(), MemoryType::DEVICE);
    buf->latest_write_event().host_wait();
    EXPECT_NE(reinterpret_cast<void const*>(buf->data()), rmm_ptr);
    EXPECT_EQ(read_back(buf->data(), n, stream), expected);

    // Buffer -> rmm: different pointer, same bytes.
    auto const* buf_ptr = buf->data();
    auto [res, _] = br->reserve(MemoryType::DEVICE, n, AllowOverbooking::YES);
    auto out = br->move_to_device_buffer(std::move(buf), res);
    EXPECT_NE(static_cast<void const*>(out->data()), static_cast<void const*>(buf_ptr));
    EXPECT_EQ(read_back(out->data(), n, out->stream()), expected);

    stream.sync();
    EXPECT_EQ(stats->get_stat("copy-device-to-device-bytes").value(), 2.0 * n);
}

TEST(BufferResource, RmmShimKeepsPinnedMemoryZeroCopy) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "pinned memory not supported";
    }
    StreamPool stream_pool{1};
    auto stream = stream_pool.get_stream();
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), PinnedPoolProperties{}
    );
    auto rmm_buf = std::make_unique<rmm::device_buffer>(1024, stream, br->pinned_mr());
    auto const* ptr = rmm_buf->data();
    auto buf = br->move(std::move(rmm_buf), stream);
    EXPECT_EQ(buf->mem_type(), MemoryType::PINNED_HOST);
    buf->latest_write_event().host_wait();
    EXPECT_EQ(reinterpret_cast<void const*>(buf->data()), ptr);
}

TEST(BufferResource, NativeMoveOfHostDeviceBufferIsZeroCopyPinned) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "pinned memory not supported";
    }
    StreamPool stream_pool{1};
    auto stream = stream_pool.get_stream();
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), PinnedPoolProperties{}
    );
    auto src =
        std::make_unique<HostDeviceBuffer>(stream, br->pinned_mr(), 1024, cuda::no_init);
    auto const* ptr = src->data();
    auto buf = br->move(std::move(src), stream, std::make_shared<SpillTrackToken>());
    EXPECT_EQ(buf->mem_type(), MemoryType::PINNED_HOST);
    buf->latest_write_event().host_wait();
    EXPECT_EQ(reinterpret_cast<void const*>(buf->data()), ptr);
    EXPECT_THROW(
        std::ignore = br->move(std::unique_ptr<HostDeviceBuffer>{}, stream),
        std::invalid_argument
    );
}

TEST(BufferResource, InvalidStreamThrows) {
    cuda::stream_ref const invalid{cuda::invalid_stream};
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());

    auto [reservation, _] = br->reserve(MemoryType::DEVICE, 0, AllowOverbooking::YES);
    EXPECT_THROW(
        std::ignore = br->make_buffer(0, invalid, reservation), std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore = br->move(std::make_unique<rmm::device_buffer>(), invalid),
        std::invalid_argument
    );
}

TEST(BufferResource, ReservationOverbooking) {
    // Create a buffer resource that always reports 10 KiB of available device memory.
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, 10_KiB}}
    );
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0);

    // Book all available memory.
    auto [reserve1, overbooking1] =
        br->reserve(MemoryType::DEVICE, 10_KiB, AllowOverbooking::NO);
    EXPECT_EQ(reserve1.size(), 10_KiB);
    EXPECT_EQ(overbooking1, 0);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0);

    // Try to overbook.
    auto [reserve2, overbooking2] =
        br->reserve(MemoryType::DEVICE, 10_KiB, AllowOverbooking::NO);
    EXPECT_EQ(reserve2.size(), 0);  // Reservation failed.
    EXPECT_EQ(overbooking2, 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0);

    // Allow overbooking.
    auto [reserve3, overbooking3] =
        br->reserve(MemoryType::DEVICE, 10_KiB, AllowOverbooking::YES);
    EXPECT_EQ(reserve3.size(), 10_KiB);
    EXPECT_EQ(overbooking3, 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 20_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0);

    // No host limit.
    auto [reserve4, overbooking4] =
        br->reserve(MemoryType::HOST, 10_KiB, AllowOverbooking::NO);
    EXPECT_EQ(reserve4.size(), 10_KiB);
    EXPECT_EQ(overbooking4, 0);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 20_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);

    // Cannot release the wrong memory type.
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 20_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);

    // Cannot release more than the size of the reservation.
    EXPECT_THROW(br->release(reserve1, 20_KiB), rapidsmpf::reservation_error);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 20_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);

    // Partial releasing a reservation.
    EXPECT_EQ(br->release(reserve1, 5_KiB), 5_KiB);
    EXPECT_EQ(reserve1.size(), 5_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 15_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);

    // We are still overbooking.
    auto [reserve5, overbooking5] =
        br->reserve(MemoryType::DEVICE, 5_KiB, AllowOverbooking::YES);
    EXPECT_EQ(reserve5.size(), 5_KiB);
    EXPECT_EQ(overbooking5, 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 20_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);
}

TEST(BufferResource, ReservationReleasing) {
    // Create a buffer resource that always reports 10 KiB of available host and device
    // memory.
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, 10_KiB}, {MemoryType::HOST, 10_KiB}}
    );
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0);

    // Reserve all available host and device memory.
    auto [reserve1, overbooking1] =
        br->reserve(MemoryType::DEVICE, 10_KiB, AllowOverbooking::NO);
    auto [reserve2, overbooking2] =
        br->reserve(MemoryType::HOST, 10_KiB, AllowOverbooking::NO);
    EXPECT_EQ(reserve1.size(), 10_KiB);
    EXPECT_EQ(overbooking1, 0);
    EXPECT_EQ(reserve2.size(), 10_KiB);
    EXPECT_EQ(overbooking2, 0);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);

    // Cannot release the wrong memory type.
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);

    // Cannot release more than the size of the reservation.
    EXPECT_THROW(br->release(reserve1, 20_KiB), rapidsmpf::reservation_error);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);

    // Partial releasing a reservation.
    EXPECT_EQ(br->release(reserve1, 5_KiB), 5_KiB);
    EXPECT_EQ(reserve1.size(), 5_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 5_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);

    // A reservation is released when it goes out of scope.
    {
        auto [reserve, overbooking] =
            br->reserve(MemoryType::HOST, 10_KiB, AllowOverbooking::YES);
        EXPECT_EQ(reserve.size(), 10_KiB);
        EXPECT_EQ(overbooking, 10_KiB);
        EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 5_KiB);
        EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 20_KiB);
    }
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 5_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);
}

TEST(BufferResource, MemoryLimit) {
    rmm::mr::cuda_memory_resource mr_cuda;
    auto stream = cuda::stream_ref{cudaStreamLegacy};

    // Create a buffer resource that limits available device memory to 10 KiB.
    auto br = BufferResource::create(
        mr_cuda, PinnedMemoryDisabled, {{MemoryType::DEVICE, 10_KiB}}
    );
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0);

    // Book all available device memory.
    auto [reserve1, overbooking1] =
        br->reserve(MemoryType::DEVICE, 10_KiB, AllowOverbooking::NO);
    EXPECT_EQ(reserve1.size(), 10_KiB);
    EXPECT_EQ(overbooking1, 0);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0);

    // Allocating a Buffer also requires a reservation, which are then released.
    auto dev_buf1 = zeros(*br, 10_KiB, stream, reserve1);
    EXPECT_EQ(dev_buf1->mem_type(), MemoryType::DEVICE);
    EXPECT_EQ(dev_buf1->size, 10_KiB);
    EXPECT_EQ(reserve1.size(), 0);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0_KiB);
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 0);

    // Insufficent reservation for the allocation.
    EXPECT_THROW(zeros(*br, 10_KiB, stream, reserve1), rapidsmpf::reservation_error);

    // Freeing a buffer increases the available but the reserved memory is unchanged.
    dev_buf1.reset();
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0_KiB);

    // Moving buffers between memory types requires a reservation.
    auto [reserve2, overbooking2] =
        br->reserve(MemoryType::DEVICE, 10_KiB, AllowOverbooking::YES);
    auto dev_buf2 = zeros(*br, 10_KiB, stream, reserve2);
    EXPECT_EQ(dev_buf2->mem_type(), MemoryType::DEVICE);
    auto [reserve3, overbooking3] =
        br->reserve(MemoryType::HOST, 10_KiB, AllowOverbooking::YES);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 0);

    auto host_buf2 = br->move(std::move(dev_buf2), reserve3);
    EXPECT_EQ(host_buf2->mem_type(), MemoryType::HOST);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0_KiB);
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 10_KiB);

    // Moving buffers to the same memory type accepts an empty reservation.
    auto host_buf3 = br->move(std::move(host_buf2), reserve3);
    EXPECT_EQ(host_buf3->mem_type(), MemoryType::HOST);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 0_KiB);
    EXPECT_EQ(br->memory_available(MemoryType::DEVICE), 10_KiB);

    // The reservation must be of the correct memory type.
    auto [reserve4, overbooking4] =
        br->reserve(MemoryType::HOST, 10_KiB, AllowOverbooking::YES);
    EXPECT_EQ(reserve4.size(), 10_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 0_KiB);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);
}

TEST(BufferResource, HostMemoryAvailabilityTracksLiveAllocations) {
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::HOST, 10_KiB}},
        std::nullopt
    );
    auto stream = cuda::stream_ref{cudaStreamLegacy};

    auto reservation = br->reserve_or_fail(4_KiB, MemoryType::HOST);
    auto buffer = br->make_buffer(4_KiB, stream, reservation);
    EXPECT_EQ(br->memory_available(MemoryType::HOST), 6_KiB);
    EXPECT_EQ(br->memory_available_for_reservation(MemoryType::HOST), 6_KiB);

    buffer.reset();
    EXPECT_EQ(br->memory_available(MemoryType::HOST), 10_KiB);
}

TEST(BufferResource, MemoryAvailableForReservationOfAllTypes) {
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, 10_KiB}, {MemoryType::HOST, 20_KiB}},
        std::nullopt
    );
    auto device_res = br->reserve_or_fail(4_KiB, MemoryType::DEVICE);
    auto [host_res, host_overbooking] =
        br->reserve(MemoryType::HOST, 30_KiB, AllowOverbooking::YES);
    ASSERT_EQ(host_overbooking, 10_KiB);

    auto const available = br->memory_available_for_reservation();
    EXPECT_EQ(available[MemoryType::DEVICE], 6_KiB);
    EXPECT_EQ(available[MemoryType::HOST], -safe_cast<std::int64_t>(10_KiB));
    // Types that are not reservable report zero.
    EXPECT_TRUE(br->is_reservable(MemoryType::DEVICE));
    EXPECT_TRUE(br->is_reservable(MemoryType::HOST));
    EXPECT_FALSE(br->is_reservable(MemoryType::PINNED_HOST));
    EXPECT_FALSE(br->is_reservable(MemoryType::DISK));
    EXPECT_EQ(available[MemoryType::PINNED_HOST], 0);
    EXPECT_EQ(available[MemoryType::DISK], 0);
    for (auto mem_type : MEMORY_TYPES) {
        EXPECT_EQ(available[mem_type], br->memory_available_for_reservation(mem_type));
    }
}

TEST(BufferResource, SpillPartitionsToDiskWhenHostIsExhausted) {
    TempDir temp_dir;
    auto br = create_br(temp_dir.path(), 0);
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    constexpr std::size_t size = 4_KiB;

    std::vector<PackedData> partitions;
    auto res = br->reserve_or_fail(size, MemoryType::DEVICE);
    partitions.emplace_back(
        std::make_unique<std::vector<std::uint8_t>>(std::size_t{1}, std::uint8_t{0}),
        zeros(*br, size, stream, res)
    );

    // Pinned is disabled and host has no room, so the device data must go to disk.
    partitions = spill_partitions(std::move(partitions), br.get());
    ASSERT_EQ(partitions.size(), 1);
    EXPECT_EQ(partitions[0].data->mem_type(), MemoryType::DISK);
}

TEST(BufferResource, SpillPartitionsFailsWithoutAnyTargetWithRoom) {
    auto br = create_br(std::nullopt, 0);
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    constexpr std::size_t size = 4_KiB;

    std::vector<PackedData> partitions;
    auto res = br->reserve_or_fail(size, MemoryType::DEVICE);
    partitions.emplace_back(
        std::make_unique<std::vector<std::uint8_t>>(std::size_t{1}, std::uint8_t{0}),
        zeros(*br, size, stream, res)
    );
    EXPECT_THROW(
        std::ignore = spill_partitions(std::move(partitions), br.get()),
        std::runtime_error
    );
}

TEST(BufferResource, RejectsZeroPinnedMaxPoolSize) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }

    rmm::mr::cuda_memory_resource cuda_mr;
    EXPECT_THROW(
        std::ignore = BufferResource::create(
            cuda_mr, PinnedPoolProperties{.max_pool_size = 0}, {}, std::nullopt, nullptr
        ),
        std::invalid_argument
    );
}

class PinnedMaxPoolSizeReservationLimitTest
    : public ::testing::TestWithParam<std::optional<std::size_t>> {};

TEST_P(PinnedMaxPoolSizeReservationLimitTest, TwoReservations) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }

    auto const max_pool_size = GetParam();
    auto const expect_second_succeeds = [&] { return !max_pool_size.has_value(); };

    rmm::mr::cuda_memory_resource cuda_mr;

    // Wire the PINNED_HOST limit to the pool's max_pool_size (or unlimited if the
    // pool is unbounded) so reservations respect the same ceiling as allocations.
    std::unordered_map<MemoryType, std::int64_t> memory_limits;
    if (max_pool_size.has_value()) {
        memory_limits[MemoryType::PINNED_HOST] = safe_cast<std::int64_t>(*max_pool_size);
    }
    auto br = BufferResource::create(
        cuda_mr,
        PinnedPoolProperties{.max_pool_size = max_pool_size},
        std::move(memory_limits)
    );
    ASSERT_TRUE(br->try_pinned_mr().has_value());

    // First 1 KiB reservation always succeeds.
    auto [r1, ob1] = br->reserve(MemoryType::PINNED_HOST, 1_KiB, AllowOverbooking::NO);
    EXPECT_EQ(r1.size(), 1_KiB);
    EXPECT_EQ(ob1, 0);

    // Second 1 KiB reservation succeeds only when the pool is unbounded.
    auto [r2, ob2] = br->reserve(MemoryType::PINNED_HOST, 1_KiB, AllowOverbooking::NO);
    EXPECT_EQ(r2.size(), expect_second_succeeds() ? 1_KiB : 0);
    EXPECT_EQ(ob2, expect_second_succeeds() ? 0 : 1_KiB);
}

INSTANTIATE_TEST_SUITE_P(
    PinnedMaxPoolSize,
    PinnedMaxPoolSizeReservationLimitTest,
    ::testing::Values(
        std::optional<std::size_t>{std::nullopt}, std::optional<std::size_t>{1_KiB}
    )
);

TEST(BufferResource, AllocStatistics) {
    rmm::mr::cuda_memory_resource mr_cuda;
    auto stats = Statistics::create();
    bool const pinned_available = is_pinned_memory_resources_supported();
    auto br = BufferResource::create(
        mr_cuda,
        pinned_available ? PinnedPoolProperties{} : PinnedMemoryDisabled,
        {},
        std::nullopt,
        std::make_shared<StreamPool>(1),
        stats
    );
    auto stream = cuda::stream_ref{cudaStreamLegacy};

    constexpr std::size_t device_size = 4_KiB;
    constexpr std::size_t pinned_size = 8_KiB;
    constexpr std::size_t host_size = 16_KiB;

    // Allocate device memory twice.
    {
        auto [r, _] = br->reserve(MemoryType::DEVICE, device_size, AllowOverbooking::YES);
        br->make_buffer(device_size, stream, r);
    }
    {
        auto [r, _] = br->reserve(MemoryType::DEVICE, device_size, AllowOverbooking::YES);
        br->make_buffer(device_size, stream, r);
    }
    // Allocate pinned_host memory once (if available).
    if (pinned_available) {
        auto [r, _] =
            br->reserve(MemoryType::PINNED_HOST, pinned_size, AllowOverbooking::YES);
        br->make_buffer(pinned_size, stream, r);
    }
    // Allocate host memory once.
    {
        auto [r, _] = br->reserve(MemoryType::HOST, host_size, AllowOverbooking::YES);
        br->make_buffer(host_size, stream, r);
    }

    stream.sync();

    // device: 2 allocations of device_size each.
    auto const dev_bytes = stats->get_stat("alloc-device-bytes");
    EXPECT_EQ(dev_bytes.count(), 2u);
    EXPECT_EQ(dev_bytes.value(), static_cast<double>(2 * device_size));

    // pinned_host: 1 allocation of pinned_size (if available).
    if (pinned_available) {
        auto const pinned_bytes = stats->get_stat("alloc-pinned_host-bytes");
        EXPECT_EQ(pinned_bytes.count(), 1u);
        EXPECT_EQ(pinned_bytes.value(), static_cast<double>(pinned_size));
        EXPECT_EQ(stats->get_stat("alloc-pinned_host-time").count(), 1u);
    }

    // host: 1 allocation of host_size.
    auto const host_bytes = stats->get_stat("alloc-host-bytes");
    EXPECT_EQ(host_bytes.count(), 1u);
    EXPECT_EQ(host_bytes.value(), static_cast<double>(host_size));

    // timing stats should have the same count as bytes stats.
    EXPECT_EQ(stats->get_stat("alloc-device-time").count(), 2u);
    EXPECT_EQ(stats->get_stat("alloc-host-time").count(), 1u);
}

TEST(PackedData, MovedFromIsEmpty) {
    auto br = create_br();
    auto stream = br->stream_pool()->get_stream();
    auto packed = generate_packed_data(1024, 7, stream, *br);
    auto moved = std::move(packed);

    EXPECT_TRUE(packed.empty());
    validate_packed_data(std::move(moved), 1024, 7, stream, *br);
}

TEST(BufferResource, EnsureMemoryTypeKeepsBufferInAcceptedType) {
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    cuda::stream_ref stream{cudaStreamLegacy};
    std::vector<std::uint8_t> metadata{1};
    std::vector<std::uint8_t> payload{10, 20, 30};
    auto data = create_packed_data(metadata, payload, stream, br.get()).data;
    auto const* ptr = data.get();
    auto ret = br->ensure_memory_type(std::move(data), ADDRESSABLE_MEMORY_TYPES);
    EXPECT_EQ(ret.get(), ptr);
}

TEST(BufferResource, EnsureMemoryTypeRejectsInvalidArguments) {
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    cuda::stream_ref stream{cudaStreamLegacy};
    std::vector<std::uint8_t> metadata{1};
    std::vector<std::uint8_t> payload{10, 20, 30};
    EXPECT_THROW(
        std::ignore = br->ensure_memory_type(nullptr, ADDRESSABLE_MEMORY_TYPES),
        std::invalid_argument
    );
    auto data = create_packed_data(metadata, payload, stream, br.get()).data;
    EXPECT_THROW(
        std::ignore =
            br->ensure_memory_type(std::move(data), std::span<MemoryType const>{}),
        std::invalid_argument
    );
}

TEST(BufferResource, EnsureMemoryTypeKeepsSourceIfMoveFails) {
    auto br = create_br();
    auto stream = br->stream_pool()->get_stream();
    constexpr std::size_t n_elements = 1024;
    auto packed = generate_packed_data(n_elements, 7, stream, *br);
    auto& data = packed.data;
    auto const* const source = data.get();

    // Locking the source makes the copy to HOST fail after its allocation succeeds.
    stream.sync();
    std::ignore = data->exclusive_data_access();
    constexpr std::array accepted{MemoryType::HOST};
    EXPECT_THROW(
        std::ignore = br->ensure_memory_type(std::move(data), accepted), std::logic_error
    );

    // `ensure_memory_type()` still refers to the caller's unique_ptr, so it can preserve
    // the source just like the underlying `move()`.
    ASSERT_EQ(data.get(), source);
    EXPECT_EQ(data->mem_type(), MemoryType::DEVICE);
    data->unlock();
    validate_packed_data(std::move(packed), n_elements, 7, stream, *br);
}

TEST(BufferResource, EnsureMemoryTypeTriesInReverseOrder) {
    TempDir temp_dir;
    auto br = create_br(temp_dir.path());
    cuda::stream_ref stream{cudaStreamLegacy};
    std::vector<std::uint8_t> metadata{1};
    std::vector<std::uint8_t> payload{10, 20, 30};
    auto make_disk_data = [&] {
        return move_to_disk(create_packed_data(metadata, payload, stream, br.get()), *br)
            .data;
    };
    auto const requester = ReservationContextCreator{}.create();
    br->start_memory_event_recording();

    // Host memory is tried first, even though device memory fits.
    auto ret = br->ensure_memory_type(make_disk_data(), ADDRESSABLE_MEMORY_TYPES);
    EXPECT_EQ(ret->mem_type(), MemoryType::HOST);

    // Without host memory, device memory is next. Pinned memory is disabled.
    br->set_memory_limit(MemoryType::HOST, 0);
    ret = br->ensure_memory_type(make_disk_data(), ADDRESSABLE_MEMORY_TYPES, requester);
    EXPECT_EQ(ret->mem_type(), MemoryType::DEVICE);

    // Without any memory, the last memory type is overbooked.
    br->set_memory_limit(MemoryType::DEVICE, 0);
    ret = br->ensure_memory_type(make_disk_data(), ADDRESSABLE_MEMORY_TYPES);
    EXPECT_EQ(ret->mem_type(), MemoryType::HOST);
    ret->stream().sync();
    auto host_res =
        br->reserve(MemoryType::HOST, payload.size(), AllowOverbooking::YES).first;
    EXPECT_EQ(
        br->move_to_host_buffer(std::move(ret), host_res)->copy_to_uint8_vector(), payload
    );

    auto const batch = br->stop_memory_event_recording();
    // Only the disk-to-device fallback records an event.
    ASSERT_EQ(batch.spill_events.size(), 1);
    auto const& unspill = batch.spill_events.front();
    EXPECT_EQ(unspill.source_type, MemoryType::DISK);
    EXPECT_EQ(unspill.destination_type, MemoryType::DEVICE);
    EXPECT_EQ(unspill.trigger, requester);
    EXPECT_FALSE(unspill.owner.is_attributed());
    EXPECT_EQ(unspill.bytes, payload.size());
}

TEST(BufferResource, EnsureMemoryTypeRecordsReservationContext) {
    auto const context = ReservationContextCreator{}.create();
    TempDir temp_dir;
    auto br = create_br(temp_dir.path());
    cuda::stream_ref stream{cudaStreamLegacy};
    std::vector<std::uint8_t> metadata{1};
    std::vector<std::uint8_t> payload{10, 20, 30};
    auto make_disk_data = [&] {
        return move_to_disk(create_packed_data(metadata, payload, stream, br.get()), *br)
            .data;
    };
    auto check_events = [&](MemoryEventBatch const& batch, MemoryType mem_type) {
        ASSERT_FALSE(batch.reservation_events.empty());
        EXPECT_EQ(batch.dropped_reservation_event_count, 0);
        for (auto const& event : batch.reservation_events) {
            EXPECT_EQ(event.reservation_context, context);
            EXPECT_EQ(event.memory_type, mem_type);
        }
    };

    // The data is created first, since that makes reservations without a context.
    auto data = make_disk_data();
    br->start_memory_event_recording();
    auto ret = br->ensure_memory_type(std::move(data), ADDRESSABLE_MEMORY_TYPES, context);
    ASSERT_EQ(ret->mem_type(), MemoryType::HOST);
    check_events(br->stop_memory_event_recording(), MemoryType::HOST);

    // The overbooking fallback carries the context too.
    br->set_memory_limit(MemoryType::DEVICE, 0);
    br->set_memory_limit(MemoryType::HOST, 0);
    data = make_disk_data();
    br->start_memory_event_recording();
    ret = br->ensure_memory_type(std::move(data), ADDRESSABLE_MEMORY_TYPES, context);
    ASSERT_EQ(ret->mem_type(), MemoryType::HOST);
    check_events(br->stop_memory_event_recording(), MemoryType::HOST);
}

TEST(BufferResource, EnsureMemoryTypeThrowsWithoutOverbooking) {
    TempDir temp_dir;
    auto br = create_br(temp_dir.path(), std::nullopt, AllowOverbooking::NO);
    cuda::stream_ref stream{cudaStreamLegacy};
    std::vector<std::uint8_t> metadata{1};
    std::vector<std::uint8_t> payload{10, 20, 30};
    auto data =
        move_to_disk(create_packed_data(metadata, payload, stream, br.get()), *br).data;
    br->set_memory_limit(MemoryType::DEVICE, 0);
    br->set_memory_limit(MemoryType::HOST, 0);
    EXPECT_THROW(
        std::ignore = br->ensure_memory_type(std::move(data), ADDRESSABLE_MEMORY_TYPES),
        reservation_error
    );
}

TEST(BufferResource, EnsureMemoryTypeUsesPinnedWhenHostIsFull) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }
    TempDir temp_dir;
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedPoolProperties{},
        {{MemoryType::HOST, 0}},
        std::nullopt,
        std::make_shared<StreamPool>(1),
        Statistics::disabled(),
        temp_dir.path()
    );
    cuda::stream_ref stream{cudaStreamLegacy};
    std::vector<std::uint8_t> metadata{1};
    std::vector<std::uint8_t> payload{10, 20, 30};
    auto data =
        move_to_disk(create_packed_data(metadata, payload, stream, br.get()), *br).data;
    auto ret = br->ensure_memory_type(std::move(data), ADDRESSABLE_MEMORY_TYPES);
    EXPECT_EQ(ret->mem_type(), MemoryType::PINNED_HOST);
}

TEST(BufferResource, MoveKeepsTheSourceIfTheAllocationFails) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }
    constexpr std::size_t n_elements = exceeds_capped_pinned_pool / sizeof(int);
    constexpr std::size_t size = n_elements * sizeof(int);
    auto br = create_br_with_capped_pinned_pool();
    auto stream = br->stream_pool()->get_stream();
    auto packed = generate_packed_data(n_elements, 7, stream, *br);
    auto& data = packed.data;
    auto const* const source = data.get();

    // The reservation succeeds, while the allocation should fail. Skip if this platform
    // rounds the configured pool cap high enough to serve it.
    auto pinned_res = br->reserve_or_fail(size, MemoryType::PINNED_HOST);
    try {
        data = br->move(std::move(data), pinned_res);
        GTEST_SKIP() << "the capped pinned pool served " << size << " bytes";
    } catch (cuda::cuda_error const&) {
    }

    // The caller still owns the unchanged source, and the reservation is untouched.
    ASSERT_EQ(data.get(), source);
    EXPECT_EQ(data->mem_type(), MemoryType::DEVICE);
    EXPECT_EQ(data->size, size);
    EXPECT_EQ(pinned_res.size(), size);

    // So the move can be retried elsewhere, with the data intact.
    auto host_res = br->reserve_or_fail(size, MemoryType::HOST);
    data = br->move(std::move(data), host_res);
    EXPECT_EQ(data->mem_type(), MemoryType::HOST);
    data->latest_write_event().host_wait();
    auto const* bytes = reinterpret_cast<std::uint8_t const*>(data->data());
    EXPECT_TRUE(std::ranges::equal(*packed.metadata, std::span{bytes, size}));
}

TEST(BufferResource, MoveKeepsTheSourceIfTheDeviceAllocationFails) {
    constexpr std::size_t size = 4_KiB;
    rmm::mr::limiting_resource_adaptor limited_mr{
        rmm::mr::get_current_device_resource_ref(), 0
    };
    auto br = BufferResource::create(limited_mr, PinnedMemoryDisabled);
    auto stream = br->stream_pool()->get_stream();
    auto host_res = br->reserve_or_fail(size, MemoryType::HOST);
    auto data = br->make_buffer(size, stream, host_res);
    auto const* const source = data.get();
    br->start_memory_event_recording();
    auto device_res = br->reserve_or_fail(size, MemoryType::DEVICE);

    EXPECT_THROW(std::ignore = br->move(std::move(data), device_res), rmm::out_of_memory);
    ASSERT_EQ(data.get(), source);
    EXPECT_EQ(data->mem_type(), MemoryType::HOST);
    EXPECT_EQ(device_res.size(), size);
    EXPECT_TRUE(br->stop_memory_event_recording().spill_events.empty());
}

TEST(BufferResource, MoveKeepsTheSourceIfTheDiskAllocationFails) {
    constexpr std::size_t size = 4_KiB;
    TempDir temp_dir;
    auto br = create_br(temp_dir.path());
    auto stream = br->stream_pool()->get_stream();
    auto [device_res, _] = br->reserve(MemoryType::DEVICE, size, AllowOverbooking::YES);
    auto data = br->make_buffer(size, stream, device_res);
    auto const* const source = data.get();
    auto disk_res = br->reserve_or_fail(size, MemoryType::DISK);

    // DiskResource creates one unique per-process directory under `temp_dir`. Removing
    // it makes the destination's mkstemp fail before the source is touched.
    auto const spill_dir = std::filesystem::directory_iterator{temp_dir.path()}->path();
    ASSERT_TRUE(std::filesystem::remove(spill_dir));
    EXPECT_THROW(std::ignore = br->move(std::move(data), disk_res), std::runtime_error);
    ASSERT_EQ(data.get(), source);
    EXPECT_EQ(data->mem_type(), MemoryType::DEVICE);
    EXPECT_EQ(disk_res.size(), size);
}

TEST(BufferResource, MoveKeepsTheSourceAndReservationIfTheCopyFails) {
    auto br = create_br();
    auto stream = br->stream_pool()->get_stream();
    constexpr std::size_t n_elements = 1024;
    constexpr std::size_t size = n_elements * sizeof(int);
    auto packed = generate_packed_data(n_elements, 7, stream, *br);
    auto& data = packed.data;
    auto const* const source = data.get();

    // The allocation in HOST succeeds, the copy then fails because the source is
    // locked (`Buffer::data()` throws).
    auto host_res = br->reserve_or_fail(size, MemoryType::HOST);
    auto const host_reserved = reserved_bytes(*br, MemoryType::HOST);
    std::ignore = data->exclusive_data_access();
    EXPECT_THROW(std::ignore = br->move(std::move(data), host_res), std::logic_error);

    // The caller still owns the source, and the reservation is unchanged.
    ASSERT_EQ(data.get(), source);
    EXPECT_EQ(data->mem_type(), MemoryType::DEVICE);
    EXPECT_EQ(host_res.size(), size);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), host_reserved);

    // So the same reservation can be used to retry.
    data->unlock();
    data = br->move(std::move(data), host_res);
    EXPECT_EQ(data->mem_type(), MemoryType::HOST);
    EXPECT_EQ(host_res.size(), 0);
    validate_packed_data(std::move(packed), n_elements, 7, stream, *br);
}

class BufferResourceReserveOrFailTest : public ::testing::Test {
  protected:
    void SetUp() override {
        // Create a buffer resource with limited device memory (10 KiB) and unlimited
        // host memory. BufferResource auto-wraps mr_cuda for allocation tracking.
        br = BufferResource::create(
            mr_cuda,
            PinnedMemoryDisabled,
            std::unordered_map<MemoryType, std::int64_t>{{MemoryType::DEVICE, 10_KiB}}
        );
    }

    rmm::mr::cuda_memory_resource mr_cuda;
    std::shared_ptr<BufferResource> br;
};

// Static assertions to verify that various container types can be used with
// reserve_or_fail
static_assert(
    std::convertible_to<std::ranges::range_value_t<decltype(MEMORY_TYPES)>, MemoryType>
);
static_assert(
    std::convertible_to<std::ranges::range_value_t<std::vector<MemoryType>>, MemoryType>
);
static_assert(
    std::convertible_to<std::ranges::range_value_t<std::span<MemoryType>>, MemoryType>
);
static_assert(std::convertible_to<
              std::ranges::range_value_t<std::initializer_list<MemoryType>>,
              MemoryType>);

TEST_F(BufferResourceReserveOrFailTest, DeviceType) {
    // Test reserve_or_fail with single device memory type
    auto res = br->reserve_or_fail(5_KiB, MemoryType::DEVICE);
    EXPECT_EQ(res.size(), 5_KiB);
    EXPECT_EQ(res.mem_type(), MemoryType::DEVICE);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 5_KiB);
    EXPECT_THROW(
        std::ignore = br->reserve_or_fail(100_KiB, MemoryType::DEVICE), std::runtime_error
    );
}

TEST_F(BufferResourceReserveOrFailTest, Split) {
    auto res = br->reserve_or_fail(5_KiB, MemoryType::DEVICE);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 5_KiB);

    {
        auto sub = res.split(2_KiB);
        EXPECT_EQ(sub.size(), 2_KiB);
        EXPECT_EQ(sub.mem_type(), MemoryType::DEVICE);
        EXPECT_EQ(sub.br(), br.get());
        EXPECT_EQ(res.size(), 3_KiB);
        // Splitting only moves bytes between the two reservations.
        EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 5_KiB);

        EXPECT_THROW(std::ignore = res.split(4_KiB), rapidsmpf::reservation_error);
        EXPECT_EQ(res.size(), 3_KiB);  // The failed split changed nothing.
    }
    // The sub-reservation released its bytes when it went out of scope.
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 3_KiB);
}

TEST_F(BufferResourceReserveOrFailTest, HostType) {
    // Test reserve_or_fail with single host memory type
    auto res = br->reserve_or_fail(5_KiB, MemoryType::HOST);
    EXPECT_EQ(res.size(), 5_KiB);
    EXPECT_EQ(res.mem_type(), MemoryType::HOST);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 5_KiB);
}

TEST_F(BufferResourceReserveOrFailTest, MultipleTypes) {
    // just test the vector case. All other container types are tested in the static
    // assertions above.
    std::vector<MemoryType> types{MemoryType::DEVICE, MemoryType::HOST};
    auto res = br->reserve_or_fail(5_KiB, types);
    EXPECT_EQ(res.size(), 5_KiB);
    EXPECT_EQ(res.mem_type(), MemoryType::DEVICE);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::DEVICE), 5_KiB);

    auto res1 = br->reserve_or_fail(10_KiB, types);  // this falls back to host
    EXPECT_EQ(res1.size(), 10_KiB);
    EXPECT_EQ(res1.mem_type(), MemoryType::HOST);
    EXPECT_EQ(reserved_bytes(*br, MemoryType::HOST), 10_KiB);
}

class BaseBufferResourceCopyTest : public ::testing::Test {
  protected:
    void SetUp() override {
        br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
        stream = cuda::stream_ref{cudaStreamLegacy};

        // initialize the host pattern
        host_pattern.resize(buffer_size);
        for (std::size_t i = 0; i < host_pattern.size(); ++i) {
            host_pattern[i] = static_cast<std::uint8_t>(i % 256);
        }
    }

    std::unique_ptr<Buffer> create_and_initialize_buffer(
        MemoryType const mem_type, std::size_t const size
    ) {
        auto [alloc_reserve, alloc_overbooking] =
            br->reserve(mem_type, size, AllowOverbooking::NO);
        auto buf = br->make_buffer(size, stream, alloc_reserve);
        EXPECT_EQ(buf->mem_type(), mem_type);
        buf->write_access([&](std::byte* buf_data, cuda::stream_ref stream) {
            RAPIDSMPF_CUDA_TRY(
                cuda_memcpy_async(buf_data, host_pattern.data(), size, stream)
            );
        });
        buf->latest_write_event().host_wait();
        return buf;
    }

    static constexpr std::size_t buffer_size = 1024;  // 1 KiB

    std::shared_ptr<BufferResource> br;
    cuda::stream_ref stream{cudaStreamLegacy};

    std::vector<std::uint8_t> host_pattern;  // a predefined pattern for testing
};

struct CopySliceParams {
    std::size_t offset;
    std::size_t length;
};

// SliceCopyTestParams is a tuple of (source_type, dest_type, params)
using SliceCopyTestParams = std::tuple<MemoryType, MemoryType, CopySliceParams>;

class BufferResourceCopySliceTest
    : public BaseBufferResourceCopyTest,
      public ::testing::WithParamInterface<SliceCopyTestParams> {
  protected:
    std::unique_ptr<Buffer> copy_slice_and_verify(
        MemoryType const dest_type,
        std::unique_ptr<Buffer> const& source,
        std::size_t const offset,
        std::size_t const length
    ) {
        auto slice = br->make_buffer(stream, br->reserve_or_fail(length, dest_type));
        buffer_copy(
            br->statistics(),
            *slice,
            *source,
            length,
            0,  // dst_offset
            std::ptrdiff_t(offset)  // src_offset
        );
        EXPECT_EQ(slice->mem_type(), dest_type);
        slice->stream().sync();
        EXPECT_TRUE(slice->is_latest_write_done());

        std::vector<std::uint8_t> verify_data(length);
        RAPIDSMPF_CUDA_TRY(
            cuda_memcpy_async(verify_data.data(), slice->data(), length, stream)
        );
        stream.sync();
        verify_slice(verify_data, offset, length);
        return slice;
    }

    // verify the buffer is the same as the host pattern[offset:offset+length]
    void verify_slice(
        std::vector<std::uint8_t> const& data,
        std::size_t const offset,
        std::size_t const length
    ) {
        EXPECT_EQ(data.size(), length);
        for (std::size_t i = 0; i < length; ++i) {
            EXPECT_EQ(data[i], host_pattern[offset + i]);
        }
    }
};

TEST_P(BufferResourceCopySliceTest, CopySlice) {
    auto [source_type, dest_type, params] = GetParam();
    auto src_buf = create_and_initialize_buffer(source_type, buffer_size);
    copy_slice_and_verify(dest_type, src_buf, params.offset, params.length);
}

INSTANTIATE_TEST_SUITE_P(
    CopySliceTests,
    BufferResourceCopySliceTest,
    ::testing::Combine(
        ::testing::Values(MemoryType::HOST, MemoryType::DEVICE),  // source type
        ::testing::Values(MemoryType::HOST, MemoryType::DEVICE),  // dest type
        ::testing::Values(
            CopySliceParams{0, 0},  // Empty slice at start
            CopySliceParams{0, 1024},  // Full buffer
            CopySliceParams{1024, 0},  // Empty slice at end
            CopySliceParams{11, 37},  // Small slice in middle
            CopySliceParams{256, 512}  // Larger slice in middle
        )
    ),
    [](const ::testing::TestParamInfo<SliceCopyTestParams>& info) {
        std::stringstream ss;
        ss << std::get<0>(info.param) << "To" << std::get<1>(info.param) << "_"
           << "off_" << std::get<2>(info.param).offset << "_"
           << "len_" << std::get<2>(info.param).length;
        return ss.str();
    }
);

struct CopyToParams {
    std::size_t source_size;
    std::size_t dest_offset;
};

// CopyToTestParams is a tuple of (source_type, dest_type, params)
using CopyToTestParams = std::tuple<MemoryType, MemoryType, CopyToParams>;

class BufferResourceCopyToTest : public BaseBufferResourceCopyTest,
                                 public ::testing::WithParamInterface<CopyToTestParams> {
  protected:
    void copy_and_verify(
        std::unique_ptr<Buffer> const& source,
        std::unique_ptr<Buffer>& dest,
        std::size_t const dest_offset
    ) {
        auto length = source->size;
        buffer_copy(
            br->statistics(),
            *dest,
            *source,
            source->size,
            std::ptrdiff_t(dest_offset),  // dst_offset
            0  // src_offset
        );
        dest->stream().sync();
        EXPECT_TRUE(dest->is_latest_write_done());

        std::vector<std::uint8_t> verify_data_buf(length);
        RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(
            verify_data_buf.data(), dest->data() + dest_offset, length, stream
        ));
        stream.sync();
        verify_slice(verify_data_buf, 0, length);
    }

    // verify the slice of the buffer[offset:offset+length] is the same as the host
    // pattern
    void verify_slice(
        std::vector<std::uint8_t> const& data,
        std::size_t const offset,
        std::size_t const length
    ) {
        EXPECT_GE(data.size(), offset + length);
        for (std::size_t i = 0; i < length; ++i) {
            EXPECT_EQ(data[offset + i], host_pattern[i]);
        }
    }
};

TEST_P(BufferResourceCopyToTest, CopyTo) {
    auto [source_type, dest_type, params] = BufferResourceCopyToTest::GetParam();
    auto source = create_and_initialize_buffer(source_type, params.source_size);
    auto [dest_reserve, dest_overbooking] =
        br->reserve(dest_type, buffer_size, AllowOverbooking::NO);
    auto dest = br->make_buffer(buffer_size, stream, dest_reserve);
    EXPECT_EQ(dest->mem_type(), dest_type);

    copy_and_verify(source, dest, params.dest_offset);
}

INSTANTIATE_TEST_SUITE_P(
    CopyToTests,
    BufferResourceCopyToTest,
    ::testing::Combine(
        ::testing::Values(MemoryType::HOST, MemoryType::DEVICE),  // source type
        ::testing::Values(MemoryType::HOST, MemoryType::DEVICE),  // dest type
        ::testing::Values(
            // source_size, dest_offset (dest_size = 1024)
            CopyToParams{1024, 0},  // Same sized buffers
            CopyToParams{503, 0},  // Copy to beginning
            CopyToParams{503, 503},  // Copy to end
            CopyToParams{503, 257},  // Copy to middle
            CopyToParams{0, 0},  // Empty copy to beginning
            CopyToParams{0, 1024},  // Empty copy to end
            CopyToParams{0, 503}  // Empty copy to middle
        )
    ),
    [](const ::testing::TestParamInfo<CopyToTestParams>& info) {
        auto source_type = std::get<0>(info.param);
        auto dest_type = std::get<1>(info.param);
        auto params = std::get<2>(info.param);
        std::stringstream ss;
        ss << source_type << "To" << dest_type << "_"
           << "src_" << params.source_size << "_"
           << "dst_off_" << params.dest_offset;
        return ss.str();
    }
);

class BufferResourceDifferentResourcesTest : public ::testing::Test {
  protected:
    void SetUp() override {
        buffer_size = 1_KiB;
        stream = cuda::stream_ref{cudaStreamLegacy};

        // Host pattern for initialization and verification
        host_pattern.resize(buffer_size);
        for (std::size_t i = 0; i < host_pattern.size(); ++i) {
            host_pattern[i] = static_cast<std::uint8_t>(i % 256);
        }

        // `BufferResource` wraps the device resource in an internal
        // `RmmResourceAdaptor` for allocation tracking, so just pass a vanilla
        // resource; `device_total()` reads back the per-resource record.
        br1 = BufferResource::create(rmm::mr::cuda_memory_resource{});
        br2 = BufferResource::create(rmm::mr::cuda_memory_resource{});
    }

    /// @brief Cumulative device bytes allocated through @p br.
    static std::int64_t device_total(BufferResource& br) {
        return br.device_mr_adaptor().get_main_record().total();
    }

    std::unique_ptr<Buffer> create_source_buffer() {
        auto [reserv1, ob1] =
            br1->reserve(MemoryType::DEVICE, buffer_size, AllowOverbooking::NO);
        auto buf1 = br1->make_buffer(buffer_size, stream, reserv1);
        EXPECT_EQ(reserv1.size(), 0);  // reservation should be consumed
        EXPECT_EQ(buf1->size, buffer_size);
        EXPECT_EQ(buf1->mem_type(), MemoryType::DEVICE);

        buf1->write_access([&](std::byte* buf1_data, cuda::stream_ref stream) {
            RAPIDSMPF_CUDA_TRY(
                cuda_memcpy_async(buf1_data, host_pattern.data(), buffer_size, stream)
            );
        });
        buf1->stream().sync();
        EXPECT_EQ(device_total(*br1), static_cast<std::int64_t>(buffer_size));
        return buf1;
    }

    void verify_memory_allocation(
        std::size_t expected_br1_total, std::size_t expected_br2_total
    ) {
        EXPECT_EQ(device_total(*br1), static_cast<std::int64_t>(expected_br1_total));
        EXPECT_EQ(device_total(*br2), static_cast<std::int64_t>(expected_br2_total));
    }

    std::size_t buffer_size;
    cuda::stream_ref stream{cudaStreamLegacy};
    std::vector<std::uint8_t> host_pattern;

    std::shared_ptr<BufferResource> br1;
    std::shared_ptr<BufferResource> br2;
};

TEST_F(BufferResourceDifferentResourcesTest, CopySlice) {
    constexpr std::ptrdiff_t slice_offset = 128;
    constexpr std::size_t slice_length = 512;

    auto buf1 = create_source_buffer();

    // Reserve memory for the slice on br2
    auto res2 = br2->reserve_or_fail(slice_length, ADDRESSABLE_MEMORY_TYPES);

    // Create slice of buf1 on br2
    auto buf2 = br2->make_buffer(slice_length, stream, res2);
    buffer_copy(
        br2->statistics(),
        *buf2,
        *buf1,
        slice_length,
        0,  // dst_offset
        slice_offset  // src_offset

    );
    EXPECT_EQ(buf2->size, slice_length);
    EXPECT_EQ(res2.size(), 0);  // reservation should be consumed
    buf2->stream().sync();

    // Verify memory allocation
    verify_memory_allocation(buffer_size, slice_length);
}

TEST_F(BufferResourceDifferentResourcesTest, Copy) {
    auto buf1 = create_source_buffer();

    // Create copy of buf1 on br2
    auto buf2 = br2->make_buffer(
        stream, br2->reserve_or_fail(buffer_size, ADDRESSABLE_MEMORY_TYPES)
    );
    buffer_copy(br2->statistics(), *buf2, *buf1, buffer_size);
    EXPECT_EQ(buf2->size, buffer_size);
    buf2->stream().sync();

    // Verify memory allocation
    verify_memory_allocation(buffer_size, buffer_size);
}

class BufferCopyEdgeCases : public BaseBufferResourceCopyTest {};

TEST_F(BufferCopyEdgeCases, IllegalArguments) {
    constexpr std::size_t N = 1024;

    auto src = create_and_initialize_buffer(MemoryType::HOST, N);
    auto dst = br->make_buffer(stream, br->reserve_or_fail(N, MemoryType::HOST));
    auto statistics = br->statistics();

    // Negative offsets
    EXPECT_THROW(buffer_copy(statistics, *dst, *src, 10, -1, 0), std::invalid_argument);
    EXPECT_THROW(buffer_copy(statistics, *dst, *src, 10, 0, -1), std::invalid_argument);

    // Offsets beyond size
    EXPECT_THROW(
        buffer_copy(statistics, *dst, *src, 10, static_cast<std::ptrdiff_t>(N + 1), 0),
        std::invalid_argument
    );
    EXPECT_THROW(
        buffer_copy(statistics, *dst, *src, 10, 0, static_cast<std::ptrdiff_t>(N + 1)),
        std::invalid_argument
    );

    // Ranges out of bounds
    EXPECT_THROW(
        buffer_copy(statistics, *dst, *src, 16, static_cast<std::ptrdiff_t>(N - 8), 0),
        std::invalid_argument
    );
    EXPECT_THROW(
        buffer_copy(statistics, *dst, *src, 16, 0, static_cast<std::ptrdiff_t>(N - 8)),
        std::invalid_argument
    );
}

TEST_F(BufferCopyEdgeCases, ZeroSizeIsNoOp) {
    constexpr std::size_t N = 128;

    auto src = create_and_initialize_buffer(MemoryType::HOST, N);
    auto dst = br->make_buffer(stream, br->reserve_or_fail(N, MemoryType::HOST));

    // Pre-fill dst with a sentinel pattern
    std::vector<std::uint8_t> sent(N, 0xCD);
    dst->write_access([&](std::byte* dst_data, cuda::stream_ref stream) {
        RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(dst_data, sent.data(), N, stream));
    });
    EXPECT_NO_THROW(buffer_copy(br->statistics(), *dst, *src, 0, 0, 0));
    dst->stream().sync();

    // dst unchanged
    for (std::size_t i = 0; i < N; ++i) {
        EXPECT_EQ(static_cast<std::uint8_t>(dst->data()[i]), 0xCD);
    }
}

TEST_F(BufferCopyEdgeCases, SameBufferIsDisallowed) {
    // Matches current implementation which rejects &dst == &src.
    constexpr std::size_t N = 64;

    auto buf = br->make_buffer(stream, br->reserve_or_fail(N, MemoryType::HOST));

    EXPECT_THROW(
        buffer_copy(br->statistics(), *buf, *buf, 16, 0, 0), std::invalid_argument
    );
}

TEST(BufferResource, DeviceMrKeepsBufferResourceAlive) {
    constexpr std::size_t N = 1024;

    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    std::weak_ptr<BufferResource> weak_br = br;
    auto stream = cuda::stream_ref{cudaStreamLegacy};

    // Construct a device_buffer using the BR memory resource. Internally,
    // `rmm::device_buffer` stores the resource as an owning `cuda::mr::any_resource`,
    // which deep-copies the underlying `RmmResourceAdaptor`. Its
    // `BackRefMixin<BufferResource>` base promotes the installed weak ref to a
    // `shared_ptr<BufferResource>` during the copy.
    auto buf = std::make_unique<rmm::device_buffer>(N, stream, br->device_mr());

    // Drop the original shared_ptr. The buffer's internally stored owning memory
    // resource should be keeping the BR alive.
    br.reset();
    EXPECT_FALSE(weak_br.expired()) << "BR freed while buffer still holds it";

    EXPECT_NO_THROW(buf.reset());

    // After the buffer is destroyed, no shared ownership should remain. If the
    // original adaptor held a strong back-reference, or another ownership cycle
    // existed, the BR would still be alive here.
    EXPECT_TRUE(weak_br.expired()) << "BR not destructed, refcount cycle?";
}

TEST(BufferResource, HostMrKeepsBufferResourceAlive) {
    constexpr std::size_t N = 1024;

    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    std::weak_ptr<BufferResource> weak_br = br;
    auto stream = cuda::stream_ref{cudaStreamLegacy};

    // Allocate a HOST buffer. The underlying `HostBuffer` stores the host memory
    // resource as an owning `any_resource`, which copies the `HostMemoryResource`.
    // Its `BackRefMixin<BufferResource>` base promotes the installed weak ref to a
    // `shared_ptr<BufferResource>` during the copy.
    auto buf = br->make_buffer(stream, br->reserve_or_fail(N, MemoryType::HOST));

    // Drop the original shared_ptr. The buffer should keep the BR alive.
    br.reset();
    EXPECT_FALSE(weak_br.expired()) << "BR freed while host buffer still holds it";

    EXPECT_NO_THROW(buf.reset());

    // After the buffer is destroyed, no shared ownership should remain.
    EXPECT_TRUE(weak_br.expired()) << "BR not destructed, refcount cycle?";
}

TEST(BufferResource, PinnedMrKeepsBufferResourceAlive) {
    if (!is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }
    constexpr std::size_t N = 1024;

    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), PinnedPoolProperties{}
    );
    EXPECT_TRUE(br->is_reservable(MemoryType::PINNED_HOST));
    std::weak_ptr<BufferResource> weak_br = br;
    auto stream = cuda::stream_ref{cudaStreamLegacy};

    // Allocate a PINNED_HOST buffer. The underlying `HostBuffer` stores the pinned
    // memory resource as an owning `any_resource`, which copies the
    // `PinnedMemoryResource`. Its `BackRefMixin<BufferResource>` base promotes the
    // installed weak ref to a `shared_ptr<BufferResource>` during the copy.
    auto buf = br->make_buffer(stream, br->reserve_or_fail(N, MemoryType::PINNED_HOST));

    // Drop the original shared_ptr. The buffer should keep the BR alive.
    br.reset();
    EXPECT_FALSE(weak_br.expired()) << "BR freed while pinned buffer still holds it";

    EXPECT_NO_THROW(buf.reset());

    // After the buffer is destroyed, no shared ownership should remain.
    EXPECT_TRUE(weak_br.expired()) << "BR not destructed, refcount cycle?";
}

TEST(RmmResourceAdaptor, EqualityAcrossCopiesAndAccessPaths) {
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    cuda::mr::any_device_resource copy1{br->device_mr()};
    cuda::mr::any_device_resource copy2 = copy1;

    RmmResourceAdaptor owned_copy = br->device_mr_adaptor();
    cuda::mr::any_device_resource owned_any{br->device_mr_adaptor()};

    // RmmResourceAdaptor == RmmResourceAdaptor (custom operator==).
    EXPECT_EQ(owned_copy, br->device_mr_adaptor());

    // any_resource == any_resource.
    EXPECT_EQ(copy1, copy2);
    EXPECT_EQ(copy1, owned_any);

    // any_resource == resource_ref (`device_mr()`).
    EXPECT_EQ(copy1, br->device_mr());
    EXPECT_EQ(owned_any, br->device_mr());
}

// Guarantee that when stats enabled, br->device_mr() reference gets properly casted to an
// RmmResourceAdaptor and used by the memory recorder.
namespace {

std::shared_ptr<BufferResource> make_br_with_disk(TempDir const& disk_dir) {
    return BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {},
        std::nullopt,
        std::make_shared<StreamPool>(4),
        Statistics::disabled(),
        disk_dir.path()
    );
}

std::vector<std::uint8_t> fill_pattern(Buffer& buffer, std::size_t size) {
    std::vector<std::uint8_t> pattern(size);
    for (std::size_t i = 0; i < size; ++i) {
        pattern[i] = static_cast<std::uint8_t>((i * 17U) & 0xffU);
    }
    buffer.write_access([&](std::byte* ptr, cuda::stream_ref stream) {
        RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(ptr, pattern.data(), size, stream));
    });
    buffer.stream().sync();
    return pattern;
}

}  // namespace

TEST(BufferResourceDisk, ReserveDiskWithoutResourceThrows) {
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    EXPECT_THROW(
        br->reserve(MemoryType::DISK, 1024, AllowOverbooking::NO), std::invalid_argument
    );
}

TEST(BufferResourceDisk, ReserveDiskIsUnlimited) {
    TempDir disk_dir;
    auto br = make_br_with_disk(disk_dir);
    EXPECT_EQ(
        br->memory_available(MemoryType::DISK), std::numeric_limits<std::int64_t>::max()
    );

    auto [reservation, overbooking] =
        br->reserve(MemoryType::DISK, 1024, AllowOverbooking::NO);
    EXPECT_EQ(reservation.mem_type(), MemoryType::DISK);
    EXPECT_EQ(reservation.size(), 1024U);
    EXPECT_EQ(overbooking, 0U);

    auto buffer = br->make_buffer(1024, cuda::stream_ref{cudaStreamLegacy}, reservation);
    EXPECT_EQ(buffer->mem_type(), MemoryType::DISK);
    EXPECT_EQ(buffer->size, 1024U);
    EXPECT_EQ(reservation.size(), 0U);
}

TEST(BufferResourceDisk, MoveThroughDiskReservation) {
    TempDir disk_dir;
    auto br = make_br_with_disk(disk_dir);
    auto stream = cuda::stream_ref{cudaStreamLegacy};
    auto host_buf = br->make_buffer(stream, br->reserve_or_fail(256, MemoryType::HOST));
    auto const expected = fill_pattern(*host_buf, 256);

    auto disk_reservation = br->reserve_or_fail(256, MemoryType::DISK);
    auto disk_buf = br->move(std::move(host_buf), disk_reservation);
    EXPECT_EQ(disk_buf->mem_type(), MemoryType::DISK);
    EXPECT_EQ(disk_buf->size, 256U);
    EXPECT_EQ(disk_reservation.size(), 0U);
    EXPECT_THROW(std::ignore = disk_buf->data(), std::logic_error);

    auto reservation = br->reserve_or_fail(256, MemoryType::HOST);
    auto restored = br->move(std::move(disk_buf), reservation);
    EXPECT_EQ(restored->mem_type(), MemoryType::HOST);
    EXPECT_EQ(
        restored->get_storage<Buffer::HostBufferT>()->copy_to_uint8_vector(), expected
    );
}

TEST(BufferResource, DeviceMrIsAddressableByMemoryRecorder) {
    constexpr std::size_t kAllocBytes = 1_MiB;

    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());
    auto stats = Statistics::create();
    ASSERT_TRUE(stats->enabled());

    {
        auto rec = stats->create_memory_recorder(br->device_mr(), "br-scope");
        rmm::device_buffer buf{
            kAllocBytes, cuda::stream_ref{cudaStreamLegacy}, br->device_mr()
        };
    }

    auto const& records = stats->get_memory_records();
    ASSERT_EQ(records.count("br-scope"), 1u);
    auto const& rec = records.at("br-scope");
    EXPECT_EQ(rec.num_calls, 1u);
    EXPECT_EQ(rec.global_peak, static_cast<std::int64_t>(kAllocBytes));
    EXPECT_EQ(rec.scoped.peak(), static_cast<std::int64_t>(kAllocBytes));
    EXPECT_EQ(rec.scoped.total(), static_cast<std::int64_t>(kAllocBytes));
}

class BufferResourceDiskCopyTest : public ::testing::TestWithParam<MemoryType> {
  protected:
    void SetUp() override {
        if (GetParam() == MemoryType::PINNED_HOST
            && !is_pinned_memory_resources_supported())
        {
            GTEST_SKIP() << "Pinned memory resources are not supported on this system";
        }
        auto pinned_pool_properties = is_pinned_memory_resources_supported()
                                          ? PinnedPoolProperties{}
                                          : PinnedMemoryDisabled;
        br_ = BufferResource::create(
            rmm::mr::get_current_device_resource_ref(),
            std::move(pinned_pool_properties),
            {},
            std::nullopt,
            std::make_shared<StreamPool>(16),
            Statistics::disabled(),
            disk_dir_.path()
        );
    }

    std::unique_ptr<Buffer> make_buffer(std::size_t size) {
        return br_->make_buffer(stream_, br_->reserve_or_fail(size, GetParam()));
    }

    std::unique_ptr<Buffer> make_disk_backed_buffer(std::size_t size) {
        return br_->make_buffer(stream_, br_->reserve_or_fail(size, MemoryType::DISK));
    }

    std::vector<std::uint8_t> copy_to_uint8_vector(Buffer const& buffer) {
        std::vector<std::uint8_t> ret(buffer.size);
        if (buffer.size > 0) {
            RAPIDSMPF_CUDA_TRY(
                cuda_memcpy_async(ret.data(), buffer.data(), buffer.size, buffer.stream())
            );
            buffer.stream().sync();
        }
        return ret;
    }

    cuda::stream_ref stream_{cudaStreamLegacy};
    TempDir disk_dir_;
    std::shared_ptr<BufferResource> br_;
};

INSTANTIATE_TEST_SUITE_P(
    AddressableMemoryTypes,
    BufferResourceDiskCopyTest,
    ::testing::ValuesIn(ADDRESSABLE_MEMORY_TYPES),
    [](::testing::TestParamInfo<MemoryType> const& info) { return to_string(info.param); }
);

TEST_P(BufferResourceDiskCopyTest, DiskBufferCopyRoundTrip) {
    auto source = make_buffer(64 * 1024);
    auto const expected = fill_pattern(*source, source->size);

    auto disk_buffer = make_disk_backed_buffer(source->size);
    buffer_copy(br_->statistics(), *disk_buffer, *source, source->size);
    EXPECT_EQ(disk_buffer->mem_type(), MemoryType::DISK);
    EXPECT_EQ(disk_buffer->size, expected.size());

    auto destination = make_buffer(expected.size());
    buffer_copy(br_->statistics(), *destination, *disk_buffer, disk_buffer->size);
    EXPECT_EQ(copy_to_uint8_vector(*destination), expected);
}

TEST_P(BufferResourceDiskCopyTest, DiskBufferCopyRoundTripWithOffsets) {
    constexpr std::size_t offset = 17;
    auto source = make_buffer(1024);
    auto const expected = fill_pattern(*source, source->size);

    auto disk_buffer = make_disk_backed_buffer(source->size + offset);
    buffer_copy(br_->statistics(), *disk_buffer, *source, source->size, offset, 0);

    auto destination = make_buffer(source->size);
    buffer_copy(br_->statistics(), *destination, *disk_buffer, source->size, 0, offset);
    EXPECT_EQ(copy_to_uint8_vector(*destination), expected);
}

TEST_P(BufferResourceDiskCopyTest, DiskToDiskCopyWithOffsets) {
    constexpr std::size_t src_offset = 17;
    constexpr std::size_t dst_offset = 5;
    constexpr std::size_t size = 1024;
    auto source = make_buffer(size + src_offset);
    auto const pattern = fill_pattern(*source, source->size);

    auto disk_a = make_disk_backed_buffer(source->size);
    buffer_copy(br_->statistics(), *disk_a, *source, source->size);
    auto disk_b = make_disk_backed_buffer(size + dst_offset);
    buffer_copy(br_->statistics(), *disk_b, *disk_a, size, dst_offset, src_offset);

    auto destination = make_buffer(size);
    buffer_copy(br_->statistics(), *destination, *disk_b, size, 0, dst_offset);
    EXPECT_EQ(
        copy_to_uint8_vector(*destination),
        std::vector<std::uint8_t>(
            pattern.begin() + src_offset, pattern.begin() + src_offset + size
        )
    );
}

TEST_P(BufferResourceDiskCopyTest, DiskToDiskCopyPreservesBytesOutsideRange) {
    constexpr std::size_t size = 256;
    constexpr std::size_t dst_offset = 100;
    auto src_host = make_buffer(size);
    auto const src_pattern = fill_pattern(*src_host, size);
    auto dst_host = make_buffer(size * 2);
    auto const dst_pattern = fill_pattern(*dst_host, size * 2);

    auto disk_a = make_disk_backed_buffer(size);
    buffer_copy(br_->statistics(), *disk_a, *src_host, size);
    auto disk_b = make_disk_backed_buffer(size * 2);
    buffer_copy(br_->statistics(), *disk_b, *dst_host, size * 2);

    buffer_copy(br_->statistics(), *disk_b, *disk_a, size, dst_offset, 0);

    auto readback = make_buffer(size * 2);
    buffer_copy(br_->statistics(), *readback, *disk_b, size * 2);
    auto expected = dst_pattern;
    std::ranges::copy(src_pattern, expected.begin() + dst_offset);
    EXPECT_EQ(copy_to_uint8_vector(*readback), expected);
}

TEST_P(BufferResourceDiskCopyTest, DiskToDiskCopyRejectsSourceRangePastFileSize) {
    constexpr std::size_t size = 128;
    auto source = make_buffer(size);
    fill_pattern(*source, size);
    auto disk_a = make_disk_backed_buffer(size);
    buffer_copy(br_->statistics(), *disk_a, *source, size);
    auto disk_b = make_disk_backed_buffer(size);

    EXPECT_THROW(
        buffer_copy(br_->statistics(), *disk_b, *disk_a, 2, 0, size - 1),
        std::invalid_argument
    );
    EXPECT_THROW(
        buffer_copy(br_->statistics(), *disk_b, *disk_a, size + 1, 0, 0),
        std::invalid_argument
    );
}

TEST_P(BufferResourceDiskCopyTest, DiskBufferCopyRejectsOutOfBoundsOffsets) {
    constexpr std::size_t size = 1024;
    auto source = make_buffer(size);
    fill_pattern(*source, source->size);
    auto disk_buffer = make_disk_backed_buffer(size);

    EXPECT_THROW(
        buffer_copy(br_->statistics(), *disk_buffer, *source, 2, size - 1, 0),
        std::invalid_argument
    );

    auto destination = make_buffer(size);
    EXPECT_THROW(
        buffer_copy(br_->statistics(), *destination, *disk_buffer, 2, 0, size - 1),
        std::invalid_argument
    );
}

TEST_P(BufferResourceDiskCopyTest, DiskBufferCopyRejectsReadPastFileSize) {
    auto disk_buffer = make_disk_backed_buffer(1);  // 1 byte backing, but no data written
    auto destination = make_buffer(1);
    EXPECT_THROW(
        buffer_copy(br_->statistics(), *destination, *disk_buffer, destination->size),
        std::invalid_argument
    );
}

TEST_P(BufferResourceDiskCopyTest, DiskBufferZeroSizeRoundTrip) {
    auto source = make_buffer(0);
    auto disk_buffer = make_disk_backed_buffer(0);
    buffer_copy(br_->statistics(), *disk_buffer, *source, 0);

    auto destination = make_buffer(0);
    buffer_copy(br_->statistics(), *destination, *disk_buffer, 0);
    EXPECT_EQ(destination->size, 0U);
}

TEST_P(BufferResourceDiskCopyTest, DiskBufferOutlivesBufferResource) {
    auto source = make_buffer(2048);
    auto const expected = fill_pattern(*source, source->size);
    auto disk_buffer = make_disk_backed_buffer(source->size);
    buffer_copy(br_->statistics(), *disk_buffer, *source, source->size);
    br_.reset();

    auto pinned_pool_properties = is_pinned_memory_resources_supported()
                                      ? PinnedPoolProperties{}
                                      : PinnedMemoryDisabled;
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), std::move(pinned_pool_properties)
    );
    auto destination = br->make_buffer(
        cuda::stream_ref{cudaStreamLegacy},
        br->reserve_or_fail(expected.size(), GetParam())
    );
    buffer_copy(br->statistics(), *destination, *disk_buffer, disk_buffer->size);
    EXPECT_EQ(copy_to_uint8_vector(*destination), expected);
}

TEST_P(BufferResourceDiskCopyTest, DiskBufferCopyRejectsUndersizedDestination) {
    auto source = make_buffer(1024);
    fill_pattern(*source, source->size);
    auto disk_buffer = make_disk_backed_buffer(source->size);
    buffer_copy(br_->statistics(), *disk_buffer, *source, source->size);

    auto destination = make_buffer(512);
    EXPECT_THROW(
        buffer_copy(br_->statistics(), *destination, *disk_buffer, disk_buffer->size),
        std::invalid_argument
    );
}

// buffer-spilled-time

class BufferSpillStatistics : public ::testing::Test {
  public:
    void SetUp() override {
        pinned_available = is_pinned_memory_resources_supported();
        br = BufferResource::create(
            mr_pool,
            pinned_available ? std::optional<PinnedPoolProperties>{PinnedPoolProperties{}}
                             : PinnedMemoryDisabled,
            {},
            std::nullopt,
            std::make_shared<StreamPool>(1),
            stats
        );
    }

    void TearDown() override {
        stream.sync();
    }

    /// @brief Allocate a buffer of `nbytes` bytes in `mem_type`.
    std::unique_ptr<Buffer> allocate(MemoryType mem_type, std::size_t nbytes = size) {
        auto [res, _] = br->reserve(mem_type, nbytes, AllowOverbooking::YES);
        return br->make_buffer(nbytes, stream, res);
    }

    /// @brief Move `buffer` into `mem_type`.
    std::unique_ptr<Buffer> move(std::unique_ptr<Buffer> buffer, MemoryType mem_type) {
        auto [res, _] = br->reserve(mem_type, buffer->size, AllowOverbooking::YES);
        return br->move(std::move(buffer), res);
    }

    /// @brief A second resource whose statistics are disabled.
    std::pair<std::shared_ptr<BufferResource>, std::shared_ptr<Statistics>>
    disabled_resource() {
        auto disabled = Statistics::create(Statistics::Mode::Disabled);
        return {
            BufferResource::create(
                mr_cuda,
                PinnedMemoryDisabled,
                {},
                std::nullopt,
                std::make_shared<StreamPool>(1),
                disabled
            ),
            disabled
        };
    }

    /// @brief The number of samples recorded under `name`.
    [[nodiscard]] std::size_t samples(
        std::string const& name = "buffer-spilled-time"
    ) const {
        return stats->has_stat(name) ? stats->get_stat(name).count() : 0;
    }

    static constexpr std::size_t size = 4_KiB;
    rmm::mr::cuda_memory_resource mr_cuda;
    // Pooled, as in production.
    rmm::mr::pool_memory_resource mr_pool{mr_cuda, 256_MiB, 512_MiB};
    std::shared_ptr<Statistics> stats = Statistics::create();
    std::shared_ptr<BufferResource> br;
    cuda::stream_ref stream{cudaStreamLegacy};
    bool pinned_available = false;
};

TEST_F(BufferSpillStatistics, RecordedOnTheReturnTrip) {
    auto buffer = allocate(MemoryType::DEVICE);
    buffer = move(std::move(buffer), MemoryType::HOST);
    EXPECT_EQ(samples(), 0u);  // Still away, so there is nothing to record yet.

    buffer = move(std::move(buffer), MemoryType::DEVICE);
    EXPECT_EQ(samples(), 1u);
}

TEST_F(BufferSpillStatistics, RecordSurvivesADemotion) {
    if (!pinned_available) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }
    // `spill_partitions` demotes an already spilled buffer when the pinned pool is
    // exhausted, which must not drop the spill.
    auto buffer = allocate(MemoryType::DEVICE);
    buffer = move(std::move(buffer), MemoryType::PINNED_HOST);
    buffer = move(std::move(buffer), MemoryType::HOST);
    buffer = move(std::move(buffer), MemoryType::DEVICE);

    EXPECT_EQ(samples(), 1u);
}

TEST_F(BufferSpillStatistics, DeviceMemoryCannotAdoptARecord) {
    // A record belongs to data that is off device, so attaching one to a device buffer
    // would lose it silently.
    auto device_buffer =
        std::make_unique<rmm::device_buffer>(size, stream, br->device_mr());
    EXPECT_THROW(
        std::ignore = br->move(
            std::move(device_buffer), stream, std::make_shared<SpillTrackToken>()
        ),
        std::invalid_argument
    );
}

TEST_F(BufferSpillStatistics, HostDeviceBufferAdoptsTheRecord) {
    if (!pinned_available) {
        GTEST_SKIP() << "Pinned memory not supported on this system";
    }
    // The token travels with the pinned data, so bringing it back to the device closes
    // the spill.
    auto pinned =
        std::make_unique<HostDeviceBuffer>(stream, br->pinned_mr(), size, cuda::no_init);
    auto buffer =
        br->move(std::move(pinned), stream, std::make_shared<SpillTrackToken>());
    EXPECT_EQ(samples(), 0u);
    buffer = move(std::move(buffer), MemoryType::DEVICE);
    EXPECT_EQ(samples(), 1u);
}

TEST_F(BufferSpillStatistics, NotRecordedForBuffersBornOffDevice) {
    // Nothing observed this data leaving device memory, because it never did, so
    // there is no residence to measure.
    auto buffer = allocate(MemoryType::HOST);
    buffer = move(std::move(buffer), MemoryType::DEVICE);
    EXPECT_EQ(samples(), 0u);
}

TEST_F(BufferSpillStatistics, ACopyThatKeepsItsSourceIsNotASpill) {
    // `buffer_copy` leaves the device source allocated, as `PackedData::copy` relies
    // on, so no capacity was released and there is nothing to measure. Only a
    // relocation through `move()` is a spill.
    auto device_buffer = allocate(MemoryType::DEVICE);
    auto host_buffer = allocate(MemoryType::HOST);
    buffer_copy(stats, *host_buffer, *device_buffer, size);

    auto returned = allocate(MemoryType::DEVICE, size);
    buffer_copy(stats, *returned, *host_buffer, size);

    EXPECT_EQ(samples(), 0u);
}

TEST_F(BufferSpillStatistics, AnEmptyBufferIsNotASpill) {
    // Zero bytes is no capacity, so relocating an empty buffer has nothing to measure.
    // Empty partitions make these common in a shuffle.
    auto buffer = allocate(MemoryType::DEVICE, 0);
    buffer = move(std::move(buffer), MemoryType::HOST);
    buffer = move(std::move(buffer), MemoryType::DEVICE);

    EXPECT_EQ(samples(), 0u);
}

TEST_F(BufferSpillStatistics, NotRecordedWithoutATransition) {
    // `move()` returns the buffer untouched when the memory type already matches.
    auto buffer = allocate(MemoryType::DEVICE);
    buffer = move(std::move(buffer), MemoryType::DEVICE);
    EXPECT_EQ(samples(), 0u);
}

TEST_F(BufferSpillStatistics, NotRecordedWhenFreedOffDevice) {
    // A buffer that is never needed on device again records nothing. Such a spill was
    // never paid back, which this statistic does not count.
    auto buffer = allocate(MemoryType::DEVICE);
    buffer = move(std::move(buffer), MemoryType::HOST);
    buffer.reset();
    EXPECT_EQ(samples(), 0u);
}

TEST_F(BufferSpillStatistics, NotRecordedWhenEnabledMidInterval) {
    // The spill happened while statistics were disabled, so enabling them before the
    // unspill must not report a spill whose start was never observed.
    auto [disabled_br, disabled_stats] = disabled_resource();
    auto [device_res, _] =
        disabled_br->reserve(MemoryType::DEVICE, size, AllowOverbooking::YES);
    auto buffer = disabled_br->make_buffer(size, stream, device_res);

    auto [host_res, __] =
        disabled_br->reserve(MemoryType::HOST, size, AllowOverbooking::YES);
    buffer = disabled_br->move(std::move(buffer), host_res);

    disabled_stats->enable();
    auto [back_res, ___] =
        disabled_br->reserve(MemoryType::DEVICE, size, AllowOverbooking::YES);
    buffer = disabled_br->move(std::move(buffer), back_res);

    EXPECT_THROW(
        std::ignore = disabled_stats->get_stat("buffer-spilled-time"), std::out_of_range
    );
}

TEST(BufferResource, TryReserve) {
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {{MemoryType::DEVICE, 10_KiB}, {MemoryType::HOST, 10_KiB}}
    );

    // Falls back to the next memory type with room.
    auto dev = br->try_reserve(8_KiB, MemoryType::DEVICE);
    ASSERT_TRUE(dev.has_value());
    EXPECT_EQ(dev->mem_type(), MemoryType::DEVICE);
    auto host = br->try_reserve(8_KiB, std::array{MemoryType::DEVICE, MemoryType::HOST});
    ASSERT_TRUE(host.has_value());
    EXPECT_EQ(host->mem_type(), MemoryType::HOST);

    // Returns nothing, instead of throwing, when no memory type has room.
    EXPECT_FALSE(br->try_reserve(8_KiB, std::array{MemoryType::DEVICE, MemoryType::HOST})
                     .has_value());
    EXPECT_THROW(
        std::ignore =
            br->reserve_or_fail(8_KiB, std::array{MemoryType::DEVICE, MemoryType::HOST}),
        std::runtime_error
    );

    // Memory types without a backing resource are skipped.
    EXPECT_FALSE(br->try_reserve(1_KiB, MemoryType::PINNED_HOST).has_value());
    EXPECT_FALSE(br->try_reserve(1_KiB, MemoryType::DISK).has_value());
}

TEST(BufferResource, ReservationPolicyDefaults) {
    auto const defaults =
        BufferResource::create(rmm::mr::get_current_device_resource_ref());
    EXPECT_DOUBLE_EQ(defaults->memory_reserve_timeout().count(), 0.1);
    EXPECT_EQ(defaults->allow_overbooking_by_default(), AllowOverbooking::YES);

    auto const from_empty_options = BufferResource::from_options(
        rmm::mr::get_current_device_resource_ref(), config::Options{}
    );
    EXPECT_DOUBLE_EQ(from_empty_options->memory_reserve_timeout().count(), 0.1);
    EXPECT_EQ(from_empty_options->allow_overbooking_by_default(), AllowOverbooking::YES);
}

TEST(BufferResource, ReservationPolicyFromOptions) {
    auto const br = BufferResource::from_options(
        rmm::mr::get_current_device_resource_ref(),
        config::Options{std::unordered_map<std::string, std::string>{
            {"memory_reserve_timeout", "250ms"}, {"allow_overbooking_by_default", "false"}
        }}
    );
    EXPECT_DOUBLE_EQ(br->memory_reserve_timeout().count(), 0.25);
    EXPECT_EQ(br->allow_overbooking_by_default(), AllowOverbooking::NO);

    auto const created = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        PinnedMemoryDisabled,
        {},
        std::nullopt,
        std::make_shared<StreamPool>(1),
        Statistics::disabled(),
        std::nullopt,
        std::chrono::seconds{2},
        AllowOverbooking::NO
    );
    EXPECT_DOUBLE_EQ(created->memory_reserve_timeout().count(), 2.0);
    EXPECT_EQ(created->allow_overbooking_by_default(), AllowOverbooking::NO);
}
