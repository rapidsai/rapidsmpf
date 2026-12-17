/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <random>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <cuda/stream>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>

#include "utils.hpp"

using namespace rapidsmpf;

namespace {

struct HostMemsetArgs {
    void* ptr;
    std::size_t size;
    std::uint8_t value;
};

void CUDART_CB host_memset(void* data) {
    std::unique_ptr<HostMemsetArgs> args{static_cast<HostMemsetArgs*>(data)};
    std::memset(args->ptr, args->value, args->size);
}

void checked_memset(
    void* ptr,
    std::size_t size,
    std::uint8_t value,
    cuda::stream_ref stream,
    MemoryType mem_type
) {
    if (mem_type == MemoryType::HOST) {
        // Pageable host memory may not be device-accessible. Use a host callback
        // to keep the write ordered on the stream.
        auto* args = new HostMemsetArgs{.ptr = ptr, .size = size, .value = value};
        auto const status = cudaLaunchHostFunc(stream.get(), host_memset, args);
        if (status != cudaSuccess) {
            delete args;
            RAPIDSMPF_CUDA_TRY(status);
        }
        return;
    }
    RAPIDSMPF_CUDA_TRY(cudaMemsetAsync(ptr, value, size, stream.get()));
}

}  // namespace

class BufferRebindStreamTest : public ::testing::TestWithParam<MemoryType> {
  protected:
    void SetUp() override {
        stream_pool = std::make_shared<StreamPool>(2);

        if (GetParam() == MemoryType::PINNED_HOST
            && !is_pinned_memory_resources_supported())
        {
            GTEST_SKIP() << "Pinned memory resources are not supported on this system";
        }

        auto pinned_pool_properties = is_pinned_memory_resources_supported()
                                          ? PinnedPoolProperties{}
                                          : PinnedMemoryDisabled;
        br = BufferResource::create(
            rmm::mr::get_current_device_resource_ref(),
            std::move(pinned_pool_properties),
            std::unordered_map<MemoryType, std::int64_t>{},
            std::nullopt,
            stream_pool
        );

        std::mt19937 rng(42);
        std::uniform_int_distribution<std::uint8_t> dist(0, 255);
        random_data.resize(buffer_size);
        for (auto& byte : random_data) {
            byte = dist(rng);
        }
    }

    static constexpr std::size_t buffer_size = 32_MiB;
    static constexpr std::size_t chunk_size = 1_MiB;

    std::shared_ptr<StreamPool> stream_pool;
    std::shared_ptr<BufferResource> br;
    std::vector<std::uint8_t> random_data;
};

INSTANTIATE_TEST_SUITE_P(
    MemoryTypes,
    BufferRebindStreamTest,
    ::testing::Values(MemoryType::DEVICE, MemoryType::PINNED_HOST, MemoryType::HOST),
    [](const ::testing::TestParamInfo<MemoryType>& info) { return to_string(info.param); }
);

TEST_P(BufferRebindStreamTest, RebindStreamAndCopy) {
    MemoryType mem_type = GetParam();
    cuda::stream_ref stream1 = stream_pool->get_stream();
    cuda::stream_ref stream2 = stream_pool->get_stream();
    ASSERT_NE(stream1.get(), stream2.get());

    auto rmm_buffer = std::make_unique<rmm::device_buffer>(
        random_data.data(), buffer_size, stream1, br->device_mr()
    );
    stream1.sync();

    auto [reserve1, overbooking1] =
        br->reserve(mem_type, buffer_size, AllowOverbooking::YES);
    auto buffer1 = br->make_buffer(buffer_size, stream1, reserve1);
    EXPECT_EQ(buffer1->mem_type(), mem_type);
    EXPECT_EQ(buffer1->stream().get(), stream1.get());

    std::size_t num_chunks = buffer_size / chunk_size;
    for (std::size_t i = 0; i < num_chunks; ++i) {
        std::size_t offset = i * chunk_size;
        buffer1->write_access([&](std::byte* dst, cuda::stream_ref stream) {
            RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(
                dst + offset,
                static_cast<std::byte*>(rmm_buffer->data()) + offset,
                chunk_size,
                stream
            ));
        });
    }

    auto [reserve2, overbooking2] =
        br->reserve(mem_type, buffer_size, AllowOverbooking::YES);
    auto buffer2 = br->make_buffer(buffer_size, stream2, reserve2);
    EXPECT_EQ(buffer2->mem_type(), mem_type);
    EXPECT_EQ(buffer2->stream().get(), stream2.get());

    buffer1->rebind_stream(stream2);
    EXPECT_EQ(buffer1->stream().get(), stream2.get());

    buffer_copy(br->statistics(), *buffer2, *buffer1, buffer_size);

    std::vector<std::uint8_t> result(buffer_size);
    RAPIDSMPF_CUDA_TRY(
        cuda_memcpy_async(result.data(), buffer2->data(), buffer_size, stream2)
    );
    stream2.sync();

    EXPECT_EQ(result, random_data);
}

TEST_P(BufferRebindStreamTest, RebindStreamSynchronizesCorrectly) {
    MemoryType mem_type = GetParam();
    cuda::stream_ref stream1 = stream_pool->get_stream();
    cuda::stream_ref stream2 = stream_pool->get_stream();
    ASSERT_NE(stream1.get(), stream2.get());

    constexpr std::size_t test_size = 4_MiB;

    auto [reserve1, overbooking1] =
        br->reserve(mem_type, test_size, AllowOverbooking::YES);
    auto buffer1 = br->make_buffer(test_size, stream1, reserve1);
    EXPECT_EQ(buffer1->mem_type(), mem_type);

    buffer1->write_access([&](std::byte* ptr, cuda::stream_ref stream) {
        checked_memset(ptr, test_size, 0xAB, stream, mem_type);
    });

    buffer1->rebind_stream(stream2);
    EXPECT_EQ(buffer1->stream().get(), stream2.get());

    buffer1->write_access([&](std::byte* ptr, cuda::stream_ref stream) {
        checked_memset(ptr, test_size / 2, 0xCD, stream, mem_type);
    });

    std::vector<std::uint8_t> result(test_size);
    RAPIDSMPF_CUDA_TRY(
        cuda_memcpy_async(result.data(), buffer1->data(), test_size, stream2)
    );
    stream2.sync();

    for (std::size_t i = 0; i < test_size / 2; ++i) {
        EXPECT_EQ(result[i], 0xCD) << "Mismatch at index " << i;
    }
    for (std::size_t i = test_size / 2; i < test_size; ++i) {
        EXPECT_EQ(result[i], 0xAB) << "Mismatch at index " << i;
    }
}

TEST_P(BufferRebindStreamTest, MultipleRebinds) {
    MemoryType mem_type = GetParam();
    cuda::stream_ref stream1 = stream_pool->get_stream();
    cuda::stream_ref stream2 = stream_pool->get_stream();
    ASSERT_NE(stream1.get(), stream2.get());

    constexpr std::size_t test_size = 2_MiB;
    auto [reserve, overbooking] = br->reserve(mem_type, test_size, AllowOverbooking::YES);
    auto buffer = br->make_buffer(test_size, stream1, reserve);
    EXPECT_EQ(buffer->mem_type(), mem_type);

    buffer->write_access([&](std::byte* ptr, cuda::stream_ref stream) {
        checked_memset(ptr, test_size, 0x11, stream, mem_type);
    });

    buffer->rebind_stream(stream2);
    EXPECT_EQ(buffer->stream().get(), stream2.get());
    buffer->write_access([&](std::byte* ptr, cuda::stream_ref stream) {
        checked_memset(ptr, test_size / 2, 0x22, stream, mem_type);
    });

    buffer->rebind_stream(stream1);
    EXPECT_EQ(buffer->stream().get(), stream1.get());
    buffer->write_access([&](std::byte* ptr, cuda::stream_ref stream) {
        checked_memset(ptr + test_size / 2, test_size / 2, 0x33, stream, mem_type);
    });

    std::vector<std::uint8_t> result(test_size);
    RAPIDSMPF_CUDA_TRY(
        cuda_memcpy_async(result.data(), buffer->data(), test_size, stream1)
    );
    stream1.sync();

    for (std::size_t i = 0; i < test_size / 2; ++i) {
        EXPECT_EQ(result[i], 0x22) << "Mismatch at index " << i;
    }
    for (std::size_t i = test_size / 2; i < test_size; ++i) {
        EXPECT_EQ(result[i], 0x33) << "Mismatch at index " << i;
    }
}

TEST_P(BufferRebindStreamTest, ThrowsWhenLocked) {
    MemoryType mem_type = GetParam();
    cuda::stream_ref stream1 = stream_pool->get_stream();
    cuda::stream_ref stream2 = stream_pool->get_stream();
    ASSERT_NE(stream1.get(), stream2.get());

    constexpr std::size_t test_size = 1_MiB;
    auto [reserve, overbooking] = br->reserve(mem_type, test_size, AllowOverbooking::YES);
    auto buffer = br->make_buffer(test_size, stream1, reserve);
    EXPECT_EQ(buffer->mem_type(), mem_type);
    // A new buffer is stream-ordered: wait for its stream before host access.
    stream1.sync();

    auto* ptr = buffer->exclusive_data_access();
    EXPECT_NE(ptr, nullptr);
    EXPECT_THROW(buffer->rebind_stream(stream2), std::logic_error);
    buffer->unlock();
    EXPECT_NO_THROW(buffer->rebind_stream(stream2));
    EXPECT_EQ(buffer->stream().get(), stream2.get());

    EXPECT_NO_THROW(buffer->rebind_stream(stream2));
    EXPECT_EQ(buffer->stream().get(), stream2.get());
}

TEST(BufferRebindStream, ThrowsOnInvalidStream) {
    StreamPool stream_pool{1};
    auto stream = stream_pool.get_stream();
    auto br = BufferResource::create(rmm::mr::get_current_device_resource_ref());

    auto [reserve, _] = br->reserve(MemoryType::DEVICE, 1_KiB, AllowOverbooking::YES);
    auto buffer = br->make_buffer(1_KiB, stream, reserve);

    EXPECT_THROW(
        buffer->rebind_stream(cuda::stream_ref{cuda::invalid_stream}),
        std::invalid_argument
    );
    EXPECT_EQ(buffer->stream().get(), stream.get());
}

namespace {

// Host callback that blocks the stream until the flag is set.
void CUDART_CB block_until_released(void* flag) {
    auto* released = static_cast<std::atomic<bool>*>(flag);
    while (!released->load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
}

}  // namespace

// A new host buffer must not report its latest write as done before its stream has
// reached the allocation: a pinned block comes from a stream-ordered pool and may still
// be in use by stream-ordered work of its previous owner. Before the fix, the host
// `Buffer` constructor recorded no event and this reported "done" at once.
class BufferHostWriteEventTest : public ::testing::TestWithParam<MemoryType> {};

INSTANTIATE_TEST_SUITE_P(
    HostMemoryTypes,
    BufferHostWriteEventTest,
    ::testing::Values(MemoryType::HOST, MemoryType::PINNED_HOST),
    [](const ::testing::TestParamInfo<MemoryType>& info) { return to_string(info.param); }
);

TEST_P(BufferHostWriteEventTest, NotReadyUntilStreamReachesAllocation) {
    MemoryType const mem_type = GetParam();
    if (mem_type == MemoryType::PINNED_HOST && !is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "Pinned memory resources are not supported on this system";
    }
    auto stream_pool = std::make_shared<StreamPool>(1);
    auto const pinned_pool_properties = mem_type == MemoryType::PINNED_HOST
                                            ? PinnedPoolProperties{}
                                            : PinnedMemoryDisabled;
    auto br = BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        pinned_pool_properties,
        std::unordered_map<MemoryType, std::int64_t>{},
        std::nullopt,
        stream_pool
    );
    cuda::stream_ref stream = stream_pool->get_stream();

    std::atomic<bool> released{false};

    // Unblock the stream and wait for the callback on every exit path, so that a
    // failure (e.g. a throwing `reserve()` or `make_buffer()`) cannot hang the test
    // or leave the callback reading `released` after it went out of scope.
    struct Release {
        std::atomic<bool>& flag;
        cuda::stream_ref stream;

        ~Release() {
            flag.store(true, std::memory_order_release);
            std::ignore = cudaStreamSynchronize(stream.get());
        }
    };

    std::unique_ptr<Buffer> buffer;
    {
        Release const release{released, stream};
        RAPIDSMPF_CUDA_TRY(
            cudaLaunchHostFunc(stream.get(), block_until_released, &released)
        );

        auto [reserve, overbooking] = br->reserve(mem_type, 1_MiB, AllowOverbooking::YES);
        buffer = br->make_buffer(1_MiB, stream, reserve);
        EXPECT_EQ(buffer->mem_type(), mem_type);
        EXPECT_FALSE(buffer->is_latest_write_done());
        EXPECT_THROW(std::ignore = buffer->exclusive_data_access(), std::logic_error);
    }  // `release` unblocks and synchronizes `stream`.
    EXPECT_TRUE(buffer->is_latest_write_done());
}

// A buffer keeps its buffer resource alive, unless `release_owner()` is called. Then it
// only keeps the memory or disk resource it was allocated from alive.
TEST(BufferReleaseOwner, BufferNoLongerKeepsItsBufferResourceAlive) {
    std::vector<MemoryType> mem_types{
        MemoryType::HOST, MemoryType::DEVICE, MemoryType::DISK
    };
    if (is_pinned_memory_resources_supported()) {
        mem_types.push_back(MemoryType::PINNED_HOST);
    }
    rmm::mr::cuda_memory_resource mr;
    cuda::stream_ref stream{cudaStreamLegacy};
    for (auto mem_type : mem_types) {
        for (bool release : {false, true}) {
            TempDir temp_dir;
            auto br = BufferResource::create(
                mr,
                is_pinned_memory_resources_supported()
                    ? std::optional<PinnedPoolProperties>{PinnedPoolProperties{}}
                    : PinnedMemoryDisabled,
                {},
                std::nullopt,
                std::make_shared<StreamPool>(1),
                Statistics::disabled(),
                temp_dir.path()
            );
            std::weak_ptr<BufferResource> weak = br;
            auto buffer = br->make_buffer(stream, br->reserve_or_fail(64, mem_type));
            if (release) {
                buffer->release_owner();
            }
            br.reset();
            EXPECT_EQ(weak.expired(), release)
                << "mem_type=" << to_string(mem_type) << " release=" << release;
            buffer.reset();
            EXPECT_TRUE(weak.expired());
        }
    }
}
