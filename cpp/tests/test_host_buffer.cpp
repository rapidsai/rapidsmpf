/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include <cuda/stream>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/config_defaults.hpp>
#include <rapidsmpf/cuda_stream.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/pinned_memory_resource.hpp>
#include <rapidsmpf/system_info.hpp>
#include <rapidsmpf/utils/misc.hpp>
#include <rapidsmpf/utils/string.hpp>

#include "utils.hpp"

namespace {

void test_buffer(auto&& buffer, std::vector<std::uint8_t> const& source_data) {
    ASSERT_EQ(source_data.size(), buffer.size());
    ASSERT_NE(nullptr, buffer.data());

    // Synchronize on stream to ensure copy is complete
    buffer.stream().sync();

    const auto* data = buffer.data();
    // Check the contents using std::equal
    EXPECT_TRUE(
        std::equal(
            source_data.begin(),
            source_data.end(),
            reinterpret_cast<const std::uint8_t*>(data)
        )
    );

    // move constructor
    rapidsmpf::HostBuffer buffer2(std::move(buffer));
    // no need to synchronize because the stream is the same
    EXPECT_TRUE(
        std::equal(
            source_data.begin(),
            source_data.end(),
            reinterpret_cast<const std::uint8_t*>(buffer2.data())
        )
    );
    EXPECT_EQ(data, buffer2.data());

    // move assignment
    buffer = std::move(buffer2);
    // no need to synchronize because the stream is the same
    EXPECT_TRUE(
        std::equal(
            source_data.begin(),
            source_data.end(),
            reinterpret_cast<const std::uint8_t*>(buffer.data())
        )
    );
    EXPECT_EQ(data, buffer.data());

    // Clean up
    buffer.deallocate_async();
    buffer2.deallocate_async();
}

}  // namespace

class HostMemoryResource : public ::testing::TestWithParam<std::size_t> {
  protected:
    void SetUp() override {
        // `HostMemoryResource` is constructible only via a `BufferResource`.
        br =
            rapidsmpf::BufferResource::create(rmm::mr::get_current_device_resource_ref());
    }

    cuda::stream_ref stream{cudaStreamLegacy};
    std::shared_ptr<rapidsmpf::BufferResource> br;
};

// Test with various buffer sizes
INSTANTIATE_TEST_SUITE_P(
    VariableSizes,
    HostMemoryResource,
    ::testing::Values(
        1,  // 1B
        9,  // 9B
        1024,  // 1KB
        1048576  // 1MB
    ),
    [](const ::testing::TestParamInfo<std::size_t>& info) {
        return std::to_string(info.param);
    }
);

TEST_P(HostMemoryResource, from_owned_vector) {
    const std::size_t buffer_size = GetParam();

    // Create a vector with random data
    auto source_data = random_vector<std::uint8_t>(0, buffer_size);

    // Create a host buffer by taking ownership of a vector
    auto buffer = rapidsmpf::HostBuffer::from_owned_vector(
        std::vector<std::uint8_t>(source_data), stream
    );

    EXPECT_NO_THROW(test_buffer(std::move(buffer), source_data));
}

TEST_P(HostMemoryResource, from_uint8_vector) {
    const std::size_t buffer_size = GetParam();

    // Create a vector with random data
    auto source_data = random_vector<std::uint8_t>(0, buffer_size);

    // Create a host buffer by copying the vector
    auto buffer =
        rapidsmpf::HostBuffer::from_uint8_vector(source_data, stream, br->host_mr());

    EXPECT_NO_THROW(test_buffer(std::move(buffer), source_data));
}

class PinnedResource : public ::testing::TestWithParam<std::size_t> {
  protected:
    void SetUp() override {
        if (!rapidsmpf::is_pinned_memory_resources_supported()) {
            GTEST_SKIP() << "PinnedMemoryResource is not supported";
        }
        // `PinnedMemoryResource` is constructible only via a `BufferResource`. The
        // handle carries a back-reference that keeps the (local) `BufferResource`
        // alive, so there is no need to store the `BufferResource` separately.
        mr = rapidsmpf::BufferResource::create(
                 rmm::mr::get_current_device_resource_ref(),
                 rapidsmpf::PinnedPoolProperties{}
        )
                 ->try_pinned_mr();
    }

    cuda::stream_ref stream{cudaStreamLegacy};
    std::optional<rapidsmpf::PinnedMemoryResource> mr;
};

// Test with various buffer sizes
INSTANTIATE_TEST_SUITE_P(
    VariableSizes,
    PinnedResource,
    ::testing::Values(
        1,  // 1B
        9,  // 9B
        1024,  // 1KB
        1048576  // 1MB
    ),
    [](const ::testing::TestParamInfo<std::size_t>& info) {
        return std::to_string(info.param);
    }
);

TEST_P(PinnedResource, from_uint8_vector) {
    const std::size_t buffer_size = GetParam();

    // Create a vector with random data
    auto source_data = random_vector<std::uint8_t>(0, buffer_size);

    // Create a host buffer by copying the vector
    auto buffer = rapidsmpf::HostBuffer::from_uint8_vector(source_data, stream, *mr);

    EXPECT_NO_THROW(test_buffer(std::move(buffer), source_data));
}

TEST_P(PinnedResource, from_owned_vector) {
    const std::size_t buffer_size = GetParam();

    // Create a vector with random data
    auto source_data = random_vector<std::uint8_t>(0, buffer_size);

    // Create a host buffer by taking ownership of a vector
    auto buffer = rapidsmpf::HostBuffer::from_owned_vector(
        std::vector<std::uint8_t>(source_data), stream
    );

    EXPECT_NO_THROW(test_buffer(std::move(buffer), source_data));
}

TEST_P(PinnedResource, from_rmm_device_buffer) {
    const std::size_t buffer_size = GetParam();

    // Create a vector with random data
    auto source_data = random_vector<std::uint8_t>(0, buffer_size);

    // create a pinned host buffer using mr
    auto pinned_host_buffer = std::make_unique<rmm::device_buffer>(
        source_data.data(), source_data.size(), stream, *mr
    );

    // Create a host buffer by taking ownership of an rmm::device_buffer
    auto buffer = rapidsmpf::HostBuffer::from_rmm_device_buffer(
        std::move(pinned_host_buffer), stream
    );

    EXPECT_NO_THROW(test_buffer(std::move(buffer), source_data));
}

TEST_P(PinnedResource, from_host_device_buffer) {
    const std::size_t buffer_size = GetParam();
    auto source_data = random_vector<std::uint8_t>(0, buffer_size);

    // Create a pinned buffer holding the source data.
    auto pinned = std::make_unique<rapidsmpf::HostDeviceBuffer>(
        stream, *mr, source_data.data(), source_data.data() + source_data.size()
    );
    auto const* ptr = pinned->data();

    auto buffer =
        rapidsmpf::HostBuffer::from_host_device_buffer(std::move(pinned), stream);

    // Zero-copy: the HostBuffer views the original allocation.
    EXPECT_EQ(reinterpret_cast<void const*>(buffer.data()), ptr);
    EXPECT_NO_THROW(test_buffer(std::move(buffer), source_data));
}

TEST(PinnedResource, from_host_device_buffer_stream_ordering) {
    if (!rapidsmpf::is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "PinnedMemoryResource is not supported";
    }
    auto br = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), rapidsmpf::PinnedPoolProperties{}
    );
    auto mr = br->try_pinned_mr();
    rmm::cuda_stream stream_a;
    rmm::cuda_stream stream_b;
    rmm::cuda_stream stream_c;
    constexpr std::size_t size = 1 << 20;

    // Fill the pinned buffer asynchronously on stream A, without synchronizing.
    auto pinned =
        std::make_unique<rapidsmpf::HostDeviceBuffer>(stream_a, *mr, size, cuda::no_init);
    RAPIDSMPF_CUDA_TRY(cudaMemsetAsync(pinned->data(), 0xAB, size, stream_a.value()));

    // The new stream B must be ordered after the fill on A.
    auto buffer =
        rapidsmpf::HostBuffer::from_host_device_buffer(std::move(pinned), stream_b);
    EXPECT_EQ(buffer.stream().get(), stream_b.value());
    EXPECT_EQ(buffer.copy_to_uint8_vector(), std::vector<std::uint8_t>(size, 0xAB));

    buffer.set_stream(stream_c);  // Switch to stream C; the memory must be freed on C.
    buffer.deallocate_async();
    EXPECT_TRUE(buffer.empty());
    stream_c.synchronize();
}

TEST(PinnedResource, from_host_device_buffer_invalid_arguments) {
    if (!rapidsmpf::is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "PinnedMemoryResource is not supported";
    }
    auto br = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), rapidsmpf::PinnedPoolProperties{}
    );
    auto mr = br->try_pinned_mr();
    cuda::stream_ref const valid{cudaStreamLegacy};
    cuda::stream_ref const invalid{cuda::invalid_stream};

    EXPECT_THROW(
        std::ignore = rapidsmpf::HostBuffer::from_host_device_buffer(
            std::make_unique<rapidsmpf::HostDeviceBuffer>(valid, *mr, 8, cuda::no_init),
            invalid
        ),
        std::invalid_argument
    );
    EXPECT_THROW(
        std::ignore = rapidsmpf::HostBuffer::from_host_device_buffer(nullptr, valid),
        std::invalid_argument
    );

    // An empty buffer is accepted and stays empty.
    auto empty = rapidsmpf::HostBuffer::from_host_device_buffer(
        std::make_unique<rapidsmpf::HostDeviceBuffer>(valid, *mr, 0, cuda::no_init), valid
    );
    EXPECT_TRUE(empty.empty());
}

TEST(PinnedResource, equality) {
    if (!rapidsmpf::is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "PinnedMemoryResource is not supported";
    }
    // Two handles obtained from the same BufferResource share the same pool and
    // owner, so they compare equal.
    auto br1 = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), rapidsmpf::PinnedPoolProperties{}
    );
    auto mr1 = br1->try_pinned_mr();
    rapidsmpf::PinnedMemoryResource mr2 = *mr1;
    EXPECT_EQ(*mr1, mr2);

    // A handle from a different BufferResource references a different pool and
    // owner, so it compares unequal.
    auto br2 = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), rapidsmpf::PinnedPoolProperties{}
    );
    auto mr3 = br2->try_pinned_mr();
    EXPECT_NE(*mr1, *mr3);
}

TEST(PinnedResource, transient_mr) {
    if (!rapidsmpf::is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "PinnedMemoryResource is not supported";
    }
    auto br = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), rapidsmpf::PinnedPoolProperties{}
    );
    auto mr = br->try_pinned_mr();
    cuda::stream_ref stream{cudaStreamLegacy};

    auto source_data = random_vector<std::uint8_t>(0, 1024);

    // create a pinned host buffer using mr
    auto pinned_host_buffer = std::make_unique<rmm::device_buffer>(
        source_data.data(), source_data.size(), stream, *mr
    );

    // Now drop both the handle and the owning BufferResource; the device buffer
    // holds an owning copy of the pinned resource (which keeps the pool and, via
    // the back-reference, the BufferResource alive).
    mr.reset();
    br.reset();

    auto buffer = rapidsmpf::HostBuffer::from_rmm_device_buffer(
        std::move(pinned_host_buffer), stream
    );

    EXPECT_NO_THROW(test_buffer(std::move(buffer), source_data));
}

TEST(PinnedResource, from_rmm_device_buffer_stream_ordering) {
    if (!rapidsmpf::is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "PinnedMemoryResource is not supported";
    }
    auto br = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(), rapidsmpf::PinnedPoolProperties{}
    );
    auto mr = br->try_pinned_mr();
    rmm::cuda_stream stream_a;
    rmm::cuda_stream stream_b;
    rmm::cuda_stream stream_c;
    constexpr std::size_t size = 1 << 20;

    // Fill the pinned buffer asynchronously on stream A, without synchronizing.
    auto pinned_host_buffer = std::make_unique<rmm::device_buffer>(size, stream_a, *mr);
    RAPIDSMPF_CUDA_TRY(
        cudaMemsetAsync(pinned_host_buffer->data(), 0xAB, size, stream_a.value())
    );

    // The new stream B must be ordered after the fill on A.
    auto buffer = rapidsmpf::HostBuffer::from_rmm_device_buffer(
        std::move(pinned_host_buffer), stream_b
    );
    EXPECT_EQ(buffer.stream().get(), stream_b.value());
    EXPECT_EQ(buffer.copy_to_uint8_vector(), std::vector<std::uint8_t>(size, 0xAB));

    buffer.set_stream(stream_c);  // Switch to stream C; the memory must be freed on C.
    EXPECT_EQ(buffer.stream().get(), stream_c.value());
    buffer.deallocate_async();
    EXPECT_TRUE(buffer.empty());
    stream_c.synchronize();
}

TEST(HostBuffer, invalid_stream_throws) {
    cuda::stream_ref const valid{cudaStreamLegacy};
    cuda::stream_ref const invalid{cuda::invalid_stream};
    std::vector<std::uint8_t> const data(8);

    EXPECT_THROW(
        std::ignore = rapidsmpf::HostBuffer::from_owned_vector(
            std::vector<std::uint8_t>(data), invalid
        ),
        std::invalid_argument
    );
    auto br = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        rapidsmpf::is_pinned_memory_resources_supported()
            ? std::make_optional<rapidsmpf::PinnedPoolProperties>()
            : std::nullopt
    );
    EXPECT_THROW(
        std::ignore =
            rapidsmpf::HostBuffer::from_uint8_vector(data, invalid, br->host_mr()),
        std::invalid_argument
    );
    EXPECT_THROW(
        rapidsmpf::HostBuffer(data.size(), invalid, br->host_mr()), std::invalid_argument
    );

    auto buffer =
        rapidsmpf::HostBuffer::from_owned_vector(std::vector<std::uint8_t>(data), valid);
    EXPECT_THROW(buffer.set_stream(invalid), std::invalid_argument);

    if (auto pinned_mr = br->try_pinned_mr()) {
        EXPECT_THROW(
            std::ignore = rapidsmpf::HostBuffer::from_rmm_device_buffer(
                std::make_unique<rmm::device_buffer>(8, valid, *pinned_mr), invalid
            ),
            std::invalid_argument
        );
    }
}

namespace {

/// Discover the actual pool size the driver creates when a small max is requested.
/// Creates a pool with \p requested_max_pool_size (e.g. 1 MiB), then uses recursive
/// doubling of allocation size until allocation fails; returns the last successful size.
std::size_t discover_pinned_pool_actual_size(
    cuda::stream_ref stream, std::size_t requested_max_pool_size = 1_MiB
) {
    auto br = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        rapidsmpf::PinnedPoolProperties{.max_pool_size = requested_max_pool_size}
    );
    auto pinned_mr = br->try_pinned_mr();

    auto can_allocate = [&](size_t size) -> bool {
        try {
            void* ptr = pinned_mr->allocate(stream, size);
            pinned_mr->deallocate(stream, ptr, size);
            return true;
        } catch (cuda::cuda_error const&) {
            return false;
        }
    };

    constexpr std::size_t alignment = cuda::mr::default_cuda_malloc_alignment;

    // Advance max size until we can't allocate using recursive doubling (guard overflow).
    std::size_t max_size = requested_max_pool_size;
    while (can_allocate(max_size)
           && max_size <= std::numeric_limits<std::size_t>::max() / 2)
    {
        max_size *= 2;
    }
    max_size = std::max(max_size / 2, requested_max_pool_size);

    // Bisection search for the actual pool size; min_size is a known-good lower bound.
    std::size_t min_size = std::max(max_size / 2, requested_max_pool_size);
    while (min_size + alignment <= max_size) {
        std::size_t mid_size = std::midpoint(min_size, max_size);
        mid_size = ((mid_size + alignment - 1) / alignment) * alignment;
        mid_size = std::min(mid_size, max_size);  // clamp after rounding
        if (can_allocate(mid_size)) {
            min_size = mid_size;
        } else {
            max_size = mid_size - alignment;
        }
    }
    return min_size;
}

}  // namespace

TEST(PinnedResource, max_pool_size_limit) {
    // Ensure CUDA device context is initialized (required for pinned memory pools).
    RAPIDSMPF_CUDA_TRY(cudaFree(nullptr));
    auto stream = cuda::stream_ref{cudaStreamLegacy};

    // Create a PinnedMemoryResource with max pool size of 1 MiB; driver may round up.
    if (!rapidsmpf::is_pinned_memory_resources_supported()) {
        GTEST_SKIP() << "PinnedMemoryResource is not supported";
    }
    auto br = rapidsmpf::BufferResource::create(
        rmm::mr::get_current_device_resource_ref(),
        rapidsmpf::PinnedPoolProperties{.initial_pool_size = 0, .max_pool_size = 1_MiB}
    );
    auto pinned_mr = br->try_pinned_mr();

    auto alloc_and_dealloc = [&](std::size_t size) {
        void* ptr = pinned_mr->allocate(stream, size);
        EXPECT_NE(nullptr, ptr);
        pinned_mr->deallocate(stream, ptr, size);
    };

    alloc_and_dealloc(512_KiB);

    // Find the actual pool size (driver may round up, e.g. to 32 MiB) experimentally.
    std::size_t const actual_pool_size = discover_pinned_pool_actual_size(stream, 1_MiB);
    EXPECT_THROW(alloc_and_dealloc(actual_pool_size + 1), cuda::cuda_error);
    stream.sync();
}

TEST(PinnedResource, from_default_options) {
    {
        // disabled by default
        auto props =
            rapidsmpf::pinned_pool_properties_from_options(rapidsmpf::config::Options{});
        EXPECT_FALSE(props.has_value());
    }

    // check default pool values, when enabled
    std::unordered_map<std::string, std::string> strings = {{"pinned_memory", "True"}};
    auto props = rapidsmpf::pinned_pool_properties_from_options(
        rapidsmpf::config::Options(strings)
    );
    ASSERT_TRUE(props.has_value());
    EXPECT_EQ(
        props->initial_pool_size,
        rapidsmpf::parse_nbytes_or_percent(
            rapidsmpf::config::DEFAULTS.at("pinned_initial_pool_size"),
            static_cast<double>(rapidsmpf::get_host_memory_per_gpu())
        )
    );
    EXPECT_EQ(
        props->max_pool_size.value(),
        rapidsmpf::parse_nbytes_or_percent(
            rapidsmpf::config::DEFAULTS.at("pinned_max_pool_size"),
            static_cast<double>(rapidsmpf::get_host_memory_per_gpu())
        )
    );
}
