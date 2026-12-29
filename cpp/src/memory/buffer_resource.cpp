/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <chrono>
#include <limits>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>

#include <unistd.h>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <rapidsmpf/config.hpp>
#include <rapidsmpf/cuda_stream.hpp>
#include <rapidsmpf/disk/disk_buffer.hpp>
#include <rapidsmpf/disk/disk_resource.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/cuda_memcpy_async.hpp>
#include <rapidsmpf/memory/host_buffer.hpp>
#include <rapidsmpf/memory/host_memory_resource.hpp>
#include <rapidsmpf/memory/resource_types.hpp>
#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/stream_ordered_timing.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf {

BufferResource::BufferResource(
    cuda::mr::any_device_resource device_mr,
    std::optional<PinnedMemoryResource> pinned_mr,
    std::unordered_map<MemoryType, std::int64_t> memory_limits,
    std::optional<Duration> periodic_spill_check,
    std::shared_ptr<StreamPool> stream_pool,
    std::shared_ptr<Statistics> statistics,
    std::shared_ptr<DiskResource> disk_resource,
    Duration memory_reserve_timeout,
    AllowOverbooking allow_overbooking_by_default,
    std::size_t max_reservation_events,
    std::size_t max_spill_events
)
    : owning_mr_{std::move(device_mr)},
      pinned_mr_{std::move(pinned_mr)},
      host_mr_{},
      disk_resource_{std::move(disk_resource)},
      stream_pool_{std::move(stream_pool)},
      spill_manager_{this, periodic_spill_check},
      statistics_{std::move(statistics)},
      memory_reserve_timeout_{memory_reserve_timeout},
      allow_overbooking_by_default_{allow_overbooking_by_default},
      max_reservation_events_{max_reservation_events},
      max_spill_events_{max_spill_events} {
    // Default every limit to unlimited, then apply caller overrides.
    for (auto& limit : memory_limits_) {
        limit.store(std::numeric_limits<std::int64_t>::max(), std::memory_order_relaxed);
    }
    for (auto const& [mem_type, limit] : memory_limits) {
        memory_limits_[static_cast<std::size_t>(mem_type)].store(
            limit, std::memory_order_relaxed
        );
    }
    RAPIDSMPF_EXPECTS(stream_pool_ != nullptr, "the stream pool pointer cannot be NULL");
    RAPIDSMPF_EXPECTS(statistics_ != nullptr, "the statistics pointer cannot be NULL");
}

std::shared_ptr<BufferResource> BufferResource::create(
    cuda::mr::any_device_resource device_mr,
    std::optional<PinnedPoolProperties> pinned_pool_properties,
    std::unordered_map<MemoryType, std::int64_t> memory_limits,
    std::optional<Duration> periodic_spill_check,
    std::shared_ptr<StreamPool> stream_pool,
    std::shared_ptr<Statistics> statistics,
    std::optional<std::filesystem::path> spill_directory,
    Duration memory_reserve_timeout,
    AllowOverbooking allow_overbooking_by_default,
    std::size_t max_reservation_events,
    std::size_t max_spill_events
) {
    std::optional<PinnedMemoryResource> pinned_mr;
    if (pinned_pool_properties.has_value()) {
        RAPIDSMPF_EXPECTS(
            is_pinned_memory_resources_supported(),
            "pinned host memory was requested (via `PinnedPoolProperties`) but is not "
            "supported on this system. "
            "CUDA " RAPIDSMPF_PINNED_MEM_RES_MIN_CUDA_VERSION_STR
            " is one of the requirements, but additional platform or driver constraints "
            "may apply. Pass `PinnedMemoryDisabled` to disable pinned host memory.",
            std::runtime_error
        );
        RAPIDSMPF_EXPECTS(
            !pinned_pool_properties->max_pool_size.has_value()
                || *pinned_pool_properties->max_pool_size > 0,
            "PinnedPoolProperties::max_pool_size must be greater than zero",
            std::invalid_argument
        );
        pinned_mr = PinnedMemoryResource{*pinned_pool_properties};
    }

    std::shared_ptr<DiskResource> disk_res;
    if (spill_directory.has_value()) {
        disk_res.reset(new DiskResource{*spill_directory / std::to_string(::getpid())});
    }
    std::shared_ptr<BufferResource> br{new BufferResource{
        std::move(device_mr),
        std::move(pinned_mr),
        std::move(memory_limits),
        periodic_spill_check,
        std::move(stream_pool),
        std::move(statistics),
        std::move(disk_res),
        memory_reserve_timeout,
        allow_overbooking_by_default,
        max_reservation_events,
        max_spill_events
    }};

    // Install the back-reference on the owned resources *after* construction so
    // that `weak_from_this()` is valid. Each resource holds only a `weak_ptr`,
    // avoiding a reference cycle. When downstream code promotes a non-owning
    // `resource_ref` returned by `device_mr()`/`host_mr()`/`pinned_mr()` to an
    // owning `cuda::mr::any_resource`, the copy promotes the weak reference to a
    // strong one and keeps this `BufferResource` alive.
    auto const weak = br->weak_from_this();
    br->owning_mr_.set_backref(weak);
    br->host_mr_.set_backref(weak);
    if (br->disk_resource_ != nullptr) {
        br->disk_resource_->set_backref(weak);
    }
    if (br->pinned_mr_.has_value()) {
        br->pinned_mr_->set_backref(weak);
    }
    return br;
}

std::shared_ptr<BufferResource> BufferResource::from_options(
    cuda::mr::any_device_resource mr,
    config::Options options,
    std::shared_ptr<Statistics> statistics
) {
    auto pinned_pool_properties = pinned_pool_properties_from_options(options);
    auto memory_limits = memory_limits_from_options(options, pinned_pool_properties);
    return create(
        std::move(mr),
        std::move(pinned_pool_properties),
        std::move(memory_limits),
        periodic_spill_check_from_options(options),
        stream_pool_from_options(options),
        std::move(statistics),
        spill_dir_from_options(options),
        memory_reserve_timeout_from_options(options),
        allow_overbooking_by_default_from_options(options),
        max_reservation_events_from_options(options),
        max_spill_events_from_options(options)
    );
}

bool BufferResource::is_reservable(MemoryType mem_type) const noexcept {
    switch (mem_type) {
    case MemoryType::DEVICE:
    case MemoryType::HOST:
        return true;
    case MemoryType::PINNED_HOST:
        return pinned_mr_.has_value();
    case MemoryType::DISK:
        return disk_resource_ != nullptr;
    }
    return false;
}

std::int64_t BufferResource::memory_available(MemoryType mem_type) const noexcept {
    std::int64_t const limit = memory_limits_[static_cast<std::size_t>(mem_type)].load(
        std::memory_order_acquire
    );
    switch (mem_type) {
    case MemoryType::DEVICE:
        return limit - owning_mr_.current_allocated();
    case MemoryType::PINNED_HOST:
        if (!pinned_mr_.has_value()) {
            return 0;
        } else {
            return limit - pinned_mr_->current_allocated();
        }
    case MemoryType::HOST:
        return limit - host_mr_.current_allocated();
    case MemoryType::DISK:
        return disk_resource_ != nullptr ? limit : 0;
    }
    return std::numeric_limits<std::int64_t>::max();
}

std::int64_t BufferResource::memory_limit(MemoryType mem_type) const noexcept {
    return memory_limits_[static_cast<std::size_t>(mem_type)].load(
        std::memory_order_acquire
    );
}

void BufferResource::set_memory_limit(MemoryType mem_type, std::int64_t limit) noexcept {
    memory_limits_[static_cast<std::size_t>(mem_type)].store(
        limit, std::memory_order_release
    );
}

cuda::mr::device_resource_ref BufferResource::device_mr() noexcept {
    return cuda::mr::device_resource_ref{owning_mr_};
}

RmmResourceAdaptor& BufferResource::device_mr_adaptor() noexcept {
    return owning_mr_;
}

cuda::mr::host_resource_ref BufferResource::host_mr() noexcept {
    return host_mr_;
}

HostMemoryResource& BufferResource::host_mr_adaptor() noexcept {
    return host_mr_;
}

cuda::mr::host_device_resource_ref BufferResource::pinned_mr() {
    RAPIDSMPF_EXPECTS(
        pinned_mr_, "no pinned memory resource is available", std::invalid_argument
    );
    return *pinned_mr_;
}

std::optional<PinnedMemoryResource> BufferResource::try_pinned_mr() const {
    // Returning by value copies the back-referenced `PinnedMemoryResource`, so the
    // returned handle (and any copy of it) keeps this `BufferResource` alive.
    return pinned_mr_;
}

std::int64_t BufferResource::memory_available_for_reservation(MemoryType mem_type) const {
    // Sample availability before taking the lock, matching `reserve()`.
    std::int64_t const available = memory_available(mem_type);
    std::lock_guard<std::mutex> lock(mutex_);
    return available - safe_cast<std::int64_t>(memory_reserved_[mem_type]);
}

PerMemoryType<std::int64_t> BufferResource::memory_available_for_reservation() const {
    // Sample availability before taking the lock, matching `reserve()`.
    PerMemoryType<std::int64_t> ret;
    for (auto mem_type : MEMORY_TYPES) {
        ret[mem_type] = memory_available(mem_type);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto mem_type : MEMORY_TYPES) {
        ret[mem_type] -= safe_cast<std::int64_t>(memory_reserved_[mem_type]);
    }
    return ret;
}

std::pair<MemoryReservation, std::size_t> BufferResource::reserve(
    MemoryType mem_type,
    std::size_t size,
    AllowOverbooking allow_overbooking,
    ReservationContext reservation_context
) {
    RAPIDSMPF_EXPECTS(
        mem_type != MemoryType::DISK || disk_resource_ != nullptr,
        "disk memory was requested but no disk resource is available",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        mem_type != MemoryType::PINNED_HOST || pinned_mr_.has_value(),
        "pinned memory resource is not available",
        std::invalid_argument
    );

    std::int64_t const available = memory_available(mem_type);
    std::size_t overbooking;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t& reserved = memory_reserved_[mem_type];
        // Calculate the available memory after the memory has been reserved.
        std::int64_t headroom =
            available
            - (safe_cast<std::int64_t>(reserved) + safe_cast<std::int64_t>(size));
        overbooking = headroom < 0 ? safe_cast<std::size_t>(std::abs(headroom)) : 0;
        if (overbooking > 0 && allow_overbooking == AllowOverbooking::NO) {
            return {
                MemoryReservation(mem_type, this, 0, reservation_context), overbooking
            };
        }
        reserved += size;
    }
    MemoryReservation reservation(mem_type, this, size, reservation_context);
    if (size > 0) {
        reservation.observed_session_ = record_reservation_event(
            reservation_context, mem_type, safe_cast<std::int64_t>(size)
        );
    }
    return {std::move(reservation), overbooking};
}

MemoryReservation BufferResource::reserve_device_memory_and_spill(
    std::size_t size,
    AllowOverbooking allow_overbooking,
    ReservationContext reservation_context
) {
    auto [reservation, total_overbooking] =
        reserve(MemoryType::DEVICE, size, AllowOverbooking::YES, reservation_context);

    if (total_overbooking > 0) {
        // `reserve()` reports the total overbooking, other callers' included, so
        // clamp to `size` for the part this reservation added.
        auto const own_overbooking = std::min(size, total_overbooking);
        // With a headroom of zero, `deficit` is the overbooking still outstanding
        // once the spill lock is held. All of it is spilled, but this call is judged
        // only on its own share.
        auto const [deficit, spilled] = spill_manager_.spill_to_make_headroom(
            0,
            MemoryType::DEVICE,
            {.reason = SpillReason::DEVICE_RESERVATION, .trigger = reservation_context}
        );
        RAPIDSMPF_EXPECTS(
            allow_overbooking == AllowOverbooking::YES
                || spilled >= std::min(own_overbooking, deficit),
            "failed to spill enough memory (reserved: " + format_nbytes(size)
                + ", overbooking: " + format_nbytes(own_overbooking)
                + ", spilled: " + format_nbytes(spilled) + ")",
            rapidsmpf::reservation_error
        );
    }
    return std::move(reservation);
}

std::size_t BufferResource::release(MemoryReservation& reservation, std::size_t size) {
    std::size_t remaining;
    auto const observed_session = reservation.observed_session_;
    {
        std::lock_guard const lock(mutex_);
        RAPIDSMPF_EXPECTS(
            size <= reservation.size_,
            "MemoryReservation(" + format_nbytes(reservation.size_)
                + ") isn't big enough (" + format_nbytes(size) + ")",
            rapidsmpf::reservation_error
        );
        std::size_t& reserved = memory_reserved_[reservation.mem_type_];
        RAPIDSMPF_EXPECTS(reserved >= size, "corrupted reservation stat");
        reserved -= size;
        remaining = reservation.size_ -= size;
    }
    if (size > 0 && observed_session != 0) {
        record_reservation_event(
            reservation.reservation_context_,
            reservation.mem_type_,
            -safe_cast<std::int64_t>(size),
            observed_session
        );
    }
    return remaining;
}

std::unique_ptr<Buffer> BufferResource::make_buffer(
    std::size_t size, cuda::stream_ref stream, MemoryReservation& reservation
) {
    RAPIDSMPF_EXPECTS(
        stream != cuda::invalid_stream, "stream must be valid", std::invalid_argument
    );
    auto ret = allocate(size, stream, reservation.mem_type_);
    release(reservation, size);
    return ret;
}

std::unique_ptr<Buffer> BufferResource::allocate(
    std::size_t size, cuda::stream_ref stream, MemoryType mem_type
) {
    // A disk buffer is created with mkstemp, which never touches the stream, so a
    // stream-ordered timing would measure stream backlog rather than the creation.
    StreamOrderedTiming timing{
        stream, mem_type == MemoryType::DISK ? Statistics::disabled() : statistics_
    };
    std::unique_ptr<Buffer> ret;
    switch (mem_type) {
    case MemoryType::HOST:
        // Host memory is allocated synchronously, and freed only once the stream of its
        // previous buffer is done, so a new host buffer has no pending write.
        ret = std::unique_ptr<Buffer>(new Buffer(
            std::make_unique<HostBuffer>(size, stream, host_mr()),
            stream,
            MemoryType::HOST,
            Buffer::ReadyImmediately::YES
        ));
        break;
    case MemoryType::PINNED_HOST:
        ret = std::unique_ptr<Buffer>(new Buffer(
            std::make_unique<HostBuffer>(size, stream, pinned_mr()),
            stream,
            MemoryType::PINNED_HOST,
            Buffer::ReadyImmediately::NO
        ));
        break;
    case MemoryType::DEVICE:
        ret = std::unique_ptr<Buffer>(new Buffer(
            std::make_unique<cuda::device_buffer<std::uint8_t>>(
                stream, device_mr(), size, cuda::no_init
            ),
            MemoryType::DEVICE
        ));
        break;
    case MemoryType::DISK:
        ret = std::unique_ptr<Buffer>(
            new Buffer(std::make_unique<DiskBuffer>(disk_resource_, size, stream), stream)
        );
        break;
    default:
        RAPIDSMPF_FAIL("MemoryType: unknown");
    }
    // This records the physical allocation even if a later copy into the buffer fails
    // and immediately frees it. Allocation statistics describe resource activity, not
    // only buffers that reach their caller.
    statistics_->record_alloc(mem_type, size, std::move(timing));
    return ret;
}

std::unique_ptr<Buffer> BufferResource::make_buffer(
    cuda::stream_ref stream, MemoryReservation&& reservation
) {
    return make_buffer(reservation.size(), stream, reservation);
}

std::unique_ptr<Buffer> BufferResource::move(
    std::unique_ptr<rmm::device_buffer> data,
    cuda::stream_ref stream,
    std::shared_ptr<SpillTrackToken> spill_token
) {
    RAPIDSMPF_EXPECTS(
        stream != cuda::invalid_stream, "stream must be valid", std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        spill_token == nullptr || is_host_accessible(data->memory_resource()),
        "a spill token cannot be attached to device memory",
        std::invalid_argument
    );
    // An empty buffer owns no memory, so there is no work to join. This also covers
    // default-constructed RMM buffers, which have no stream.
    if (data->capacity() > 0) {
        cuda_stream_join(stream, data->stream());
    }
    data->set_stream(stream);

    if (is_host_accessible(data->memory_resource())) {
        auto pinned_host_buffer = std::make_unique<HostBuffer>(
            HostBuffer::from_rmm_device_buffer(std::move(data), stream)
        );
        auto ret = std::unique_ptr<Buffer>(new Buffer(
            std::move(pinned_host_buffer),
            stream,
            MemoryType::PINNED_HOST,
            Buffer::ReadyImmediately::NO
        ));
        ret->spill_track_token_ = std::move(spill_token);
        return ret;
    }

    // Device memory: copy into a `cuda::device_buffer` on `stream`.
    auto const size = data->size();
    StreamOrderedTiming timing{stream, statistics_};
    auto const* src = static_cast<std::uint8_t const*>(data->data());
    auto dst = std::make_unique<cuda::device_buffer<std::uint8_t>>(
        stream, device_mr(), src, src + size
    );
    statistics_->record_copy(
        MemoryType::DEVICE, MemoryType::DEVICE, size, std::move(timing)
    );
    // `data` is freed on `stream` (set above), after the copy.
    return std::unique_ptr<Buffer>(new Buffer(std::move(dst), MemoryType::DEVICE));
}

std::unique_ptr<Buffer> BufferResource::move(
    std::unique_ptr<HostDeviceBuffer> data,
    cuda::stream_ref stream,
    std::shared_ptr<SpillTrackToken> spill_token
) {
    RAPIDSMPF_EXPECTS(data != nullptr, "data cannot be null", std::invalid_argument);
    RAPIDSMPF_EXPECTS(
        stream != cuda::invalid_stream, "stream must be valid", std::invalid_argument
    );
    auto ret = std::unique_ptr<Buffer>(new Buffer(
        std::make_unique<HostBuffer>(
            HostBuffer::from_host_device_buffer(std::move(data), stream)
        ),
        stream,
        MemoryType::PINNED_HOST,
        Buffer::ReadyImmediately::NO
    ));
    ret->spill_track_token_ = std::move(spill_token);
    return ret;
}

std::unique_ptr<Buffer> BufferResource::move(
    std::unique_ptr<cuda::device_buffer<std::uint8_t>> data, cuda::stream_ref stream
) {
    RAPIDSMPF_EXPECTS(data != nullptr, "data cannot be null", std::invalid_argument);
    RAPIDSMPF_EXPECTS(
        stream != cuda::invalid_stream, "stream must be valid", std::invalid_argument
    );
    if (data->size() > 0) {
        cuda_stream_join(stream, data->stream());
    }
    data->set_stream(stream);
    return std::unique_ptr<Buffer>(new Buffer(std::move(data), MemoryType::DEVICE));
}

std::unique_ptr<Buffer> BufferResource::move(
    std::unique_ptr<Buffer>&& buffer, MemoryReservation& reservation
) {
    if (reservation.mem_type_ == buffer->mem_type()) {
        return std::move(buffer);
    }
    auto const nbytes = buffer->size;
    // An empty buffer holds no capacity, so relocating it is not a spill.
    bool const tracked = nbytes > 0;
    auto const from = buffer->mem_type();

    // Allocate and copy before touching `buffer` or consuming `reservation`, so that if
    // either throws (e.g. the target memory type is exhausted), the caller still owns
    // the unchanged source and reservation. Until the reservation is released, the new
    // buffer is counted twice (allocated and reserved), which errs on the safe side.
    RAPIDSMPF_EXPECTS(
        nbytes <= reservation.size_,
        "MemoryReservation(" + format_nbytes(reservation.size_) + ") isn't big enough ("
            + format_nbytes(nbytes) + ")",
        rapidsmpf::reservation_error
    );
    auto ret = allocate(nbytes, buffer->stream(), reservation.mem_type_);
    buffer_copy(statistics_, *ret, *buffer, nbytes);

    // Prepare everything else that can throw before the commit below. Opens the spill:
    // the token of the new buffer, if the source is device memory that is about to be
    // freed. Not opened while disabled, since enabling later would close an interval
    // whose start was never observed.
    std::shared_ptr<SpillTrackToken> opened_token;
    if (from == MemoryType::DEVICE && tracked && statistics_->enabled()) {
        opened_token = std::make_shared<SpillTrackToken>();
    }

    // Commit. `release()` only throws on a broken reservation contract, checked above,
    // and before it changes anything. Nothing after it throws. Releasing the source gives
    // its capacity back. `buffer_copy` has made the source's stream wait for the copy, so
    // destroying it here is safe.
    release(reservation, nbytes);
    auto source_token = std::move(buffer->spill_track_token_);
    buffer.reset();
    bool const closes_spill =
        tracked && reservation.mem_type_ == MemoryType::DEVICE && source_token != nullptr;
    if (from == MemoryType::DEVICE) {
        ret->spill_track_token_ = std::move(opened_token);
    } else if (!closes_spill) {
        ret->spill_track_token_ = std::move(source_token);
    }

    // Closes the spill: the data is back on the device. A token can arrive while
    // statistics are disabled, through the device-buffer overload of `move()`, so this
    // does not check `enabled()`. `add_duration_stat` is a no-op when disabled. Recorded
    // after the commit and best effort: under memory pressure the statistic may fail to
    // allocate, and losing one sample is better than failing a move that has completed.
    if (closes_spill) {
        try {
            statistics_->add_duration_stat(
                "buffer-spilled-time", Duration{Clock::now() - source_token->since}
            );
        } catch (...) {
        }
    }
    return ret;
}

std::unique_ptr<Buffer> BufferResource::ensure_memory_type(
    std::unique_ptr<Buffer>&& buffer,
    std::span<MemoryType const> accepted,
    ReservationContext reservation_context
) {
    RAPIDSMPF_EXPECTS(
        buffer != nullptr, "the buffer pointer cannot be NULL", std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        !accepted.empty(),
        "the accepted memory types cannot be empty",
        std::invalid_argument
    );
    if (contains(accepted, buffer->mem_type())) {
        return std::move(buffer);
    }
    auto res =
        try_reserve(buffer->size, accepted | std::views::reverse, reservation_context);
    if (!res.has_value()) {
        RAPIDSMPF_EXPECTS(
            allow_overbooking_by_default() == AllowOverbooking::YES,
            "cannot reserve memory to move the buffer and overbooking is not allowed",
            rapidsmpf::reservation_error
        );
        res =
            reserve(
                accepted.back(), buffer->size, AllowOverbooking::YES, reservation_context
            )
                .first;
    }
    if (res->mem_type() != MemoryType::DEVICE) {
        return move(std::move(buffer), *res);
    }

    auto const source = buffer->mem_type();
    auto const start = std::chrono::steady_clock::now();
    auto staged = move(std::move(buffer), *res);
    SpillRecorder{*this, {.trigger = reservation_context}}.record({
        .source_type = source,
        .destination_type = MemoryType::DEVICE,
        .bytes = staged->size,
        .start = start,
    });
    return staged;
}

std::unique_ptr<rmm::device_buffer> BufferResource::move_to_device_buffer(
    std::unique_ptr<Buffer> buffer, MemoryReservation& reservation
) {
    auto src = move_to_cuda_device_buffer(std::move(buffer), reservation);
    auto const stream = src->stream();
    auto const size = src->size();
    StreamOrderedTiming timing{stream, statistics_};
    auto ret = std::make_unique<rmm::device_buffer>(size, stream, device_mr());
    RAPIDSMPF_CUDA_TRY(cuda_memcpy_async(ret->data(), src->data(), size, stream));
    statistics_->record_copy(
        MemoryType::DEVICE, MemoryType::DEVICE, size, std::move(timing)
    );
    return ret;  // `src` is freed on `stream`, after the copy.
}

std::unique_ptr<cuda::device_buffer<std::uint8_t>>
BufferResource::move_to_cuda_device_buffer(
    std::unique_ptr<Buffer> buffer, MemoryReservation& reservation
) {
    RAPIDSMPF_EXPECTS(
        reservation.mem_type_ == MemoryType::DEVICE,
        "the memory type of MemoryReservation doesn't match",
        std::invalid_argument
    );
    auto stream = buffer->stream();
    auto ret = move(std::move(buffer), reservation)->release_device_buffer();
    RAPIDSMPF_EXPECTS(
        ret->stream().get() == stream.get(),
        "something went wrong, the Buffer's stream and the device_buffer's stream "
        "don't match"
    );
    return ret;
}

std::unique_ptr<HostBuffer> BufferResource::move_to_host_buffer(
    std::unique_ptr<Buffer> buffer, MemoryReservation& reservation
) {
    RAPIDSMPF_EXPECTS(
        reservation.mem_type_ == MemoryType::HOST,
        "the memory type of MemoryReservation doesn't match",
        std::invalid_argument
    );
    return move(std::move(buffer), reservation)->release_host_buffer();
}

std::shared_ptr<StreamPool> const& BufferResource::stream_pool() const {
    return stream_pool_;
}

SpillManager& BufferResource::spill_manager() {
    return spill_manager_;
}

CopyWorker& BufferResource::copy_worker() noexcept {
    return copy_worker_;
}

std::shared_ptr<Statistics> BufferResource::statistics() const noexcept {
    return statistics_;
}

std::int64_t device_limit_from_options(config::Options options) {
    return options.get<std::int64_t>("spill_device_limit", [](auto const& s) {
        auto const [_, total_mem] = rmm::available_device_memory();
        return rmm::align_down(
            parse_nbytes_or_percent(s, total_mem), rmm::CUDA_ALLOCATION_ALIGNMENT
        );
    });
}

std::unordered_map<MemoryType, std::int64_t> memory_limits_from_options(
    config::Options options,
    std::optional<PinnedPoolProperties> const& pinned_pool_properties
) {
    std::unordered_map<MemoryType, std::int64_t> ret{
        {MemoryType::DEVICE, device_limit_from_options(options)},
    };
    if (auto const host_limit = host_limit_from_options(options); host_limit) {
        ret[MemoryType::HOST] = *host_limit;
    }
    if (pinned_pool_properties.has_value()
        && pinned_pool_properties->max_pool_size.has_value())
    {
        ret[MemoryType::PINNED_HOST] =
            safe_cast<std::int64_t>(*pinned_pool_properties->max_pool_size);
    }
    return ret;
}

std::optional<Duration> periodic_spill_check_from_options(config::Options options) {
    return options.get<std::optional<Duration>>(
        "periodic_spill_check", [](auto const& s) -> std::optional<Duration> {
            if (auto val = parse_optional(s); val.has_value()) {
                return parse_duration(val.value());
            }
            return std::nullopt;
        }
    );
}

std::shared_ptr<StreamPool> stream_pool_from_options(config::Options options) {
    auto const num_streams =
        options.get<std::size_t>("num_streams", parse_string<std::size_t>);
    RAPIDSMPF_EXPECTS(
        num_streams > 0,
        "The `num_streams` option must be greater than 0",
        std::invalid_argument
    );
    return std::make_shared<StreamPool>(num_streams);
}

Duration memory_reserve_timeout_from_options(config::Options options) {
    return options.get<Duration>("memory_reserve_timeout", parse_duration);
}

AllowOverbooking allow_overbooking_by_default_from_options(config::Options options) {
    return options.get<bool>("allow_overbooking_by_default", parse_string<bool>)
               ? AllowOverbooking::YES
               : AllowOverbooking::NO;
}

namespace {
std::size_t non_negative_option(config::Options& options, std::string const& key) {
    return options.get<std::size_t>(key, [key](auto const& s) {
        // Parse as signed so that a negative value is rejected instead of wrapping
        // around to an effectively unlimited cap.
        auto const value = parse_string<std::int64_t>(s);
        RAPIDSMPF_EXPECTS(
            value >= 0,
            "The `" + key + "` option must not be negative",
            std::invalid_argument
        );
        return static_cast<std::size_t>(value);
    });
}
}  // namespace

std::size_t max_reservation_events_from_options(config::Options options) {
    return non_negative_option(options, "max_reservation_events");
}

std::size_t max_spill_events_from_options(config::Options options) {
    return non_negative_option(options, "max_spill_events");
}

}  // namespace rapidsmpf
