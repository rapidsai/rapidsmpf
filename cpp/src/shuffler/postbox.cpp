/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <chrono>
#include <ranges>
#include <sstream>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/memory/memory_type.hpp>
#include <rapidsmpf/nvtx.hpp>
#include <rapidsmpf/shuffler/chunk.hpp>
#include <rapidsmpf/shuffler/postbox.hpp>
#include <rapidsmpf/utils/misc.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf::shuffler::detail {

namespace {

/// @brief Whether a chunk has a non-empty data buffer (e.g. not a control message).
bool has_data(Chunk const& chunk) {
    return chunk.data_size() > 0 && chunk.is_data_buffer_set();
}

}  // namespace

void ChunksToSend::insert(std::unique_ptr<Chunk> c) {
    std::lock_guard lock(mutex_);
    chunks_.push_back(std::move(c));
}

std::vector<Chunk> ChunksToSend::extract_ready() {
    std::lock_guard lock(mutex_);
    std::vector<Chunk> result;
    for (auto&& chunk : chunks_) {
        if (!chunk->is_ready()) {
            break;
        }
        auto c = std::move(chunk);
        result.emplace_back(std::move(*c));
    }
    std::erase(chunks_, nullptr);
    return result;
}

bool ChunksToSend::empty() const {
    std::lock_guard lock(mutex_);
    return chunks_.empty();
}

std::string ChunksToSend::str() const {
    std::lock_guard const lock(mutex_);
    std::stringstream ss;
    ss << "ChunksToSend(";
    for (auto const& chunk : chunks_) {
        ss << *chunk << ", ";
    }
    ss << ")";
    return ss.str();
}

void ReceivedChunks::insert(Chunk&& chunk) {
    auto key = chunk.part_id();
    std::lock_guard const lock(mutex_);
    if (has_data(chunk)) {
        data_sizes_[chunk.data_memory_type()] += chunk.data_size();
    }
    pigeonhole_[key].emplace_back(std::move(chunk));
}

bool ReceivedChunks::is_empty(PartID pid) const {
    std::lock_guard const lock(mutex_);
    return !pigeonhole_.contains(pid);
}

std::vector<Chunk> ReceivedChunks::extract(PartID pid) {
    std::lock_guard const lock(mutex_);
    auto chunks = extract_value(pigeonhole_, pid);
    for (auto const& chunk : chunks) {
        if (has_data(chunk)) {
            data_sizes_[chunk.data_memory_type()] -= chunk.data_size();
        }
    }
    return chunks;
}

bool ReceivedChunks::empty() const {
    std::lock_guard const lock(mutex_);
    return pigeonhole_.empty();
}

std::size_t ReceivedChunks::data_size(MemoryType mem_type) const {
    std::lock_guard const lock(mutex_);
    return data_sizes_[mem_type];
}

std::size_t ReceivedChunks::spill(
    BufferResource* br,
    std::size_t amount,
    MemoryType mem_type,
    SpillRecorder const& recorder,
    ReservationContext reservation_context
) {
    RAPIDSMPF_NVTX_FUNC_RANGE(amount);
    std::lock_guard const lock(mutex_);
    auto const spill_targets = preference_lt(mem_type, MEMORY_TYPES);
    // Return early if there is no data to spill from `mem_type` or nowhere to spill to.
    if (data_sizes_[mem_type] == 0 || spill_targets.empty()) {
        return 0;
    }
    std::size_t total_spilled{0};
    // Spill the highest partition IDs first. Consumers typically extract in ascending
    // partition ID order, so the partitions they extract next are spilled last.
    for (auto& [_, chunks] : pigeonhole_ | std::views::reverse) {
        for (auto& chunk : chunks) {
            if (!has_data(chunk) || chunk.data_memory_type() != mem_type) {
                continue;
            }
            auto const size = chunk.data_size();
            auto reservation = br->try_reserve(size, spill_targets, reservation_context);
            if (!reservation) {
                continue;  // No target has room, leave the chunk where it is.
            }
            // `move()` leaves `data` unchanged if it throws, so put it back to keep the
            // chunk and `data_sizes_` consistent, and let the caller decide what to do.
            auto data = chunk.release_data_buffer();
            auto const start = std::chrono::steady_clock::now();
            try {
                data = br->move(std::move(data), *reservation);
            } catch (...) {
                chunk.set_data_buffer(std::move(data));
                throw;
            }
            chunk.set_data_buffer(std::move(data));
            recorder.record({
                .owner = reservation_context,
                .source_type = mem_type,
                .destination_type = reservation->mem_type(),
                .bytes = size,
                .start = start,
            });
            data_sizes_[mem_type] -= size;
            data_sizes_[chunk.data_memory_type()] += size;
            if ((total_spilled += size) >= amount) {
                break;
            }
        }
        if (total_spilled >= amount) {
            break;
        }
    }
    RAPIDSMPF_NVTX_MARKER("ReceivedChunks::spill::total_spilled", total_spilled);
    return total_spilled;
}

std::string ReceivedChunks::str() const {
    if (empty()) {
        return "ReceivedChunks()";
    }
    std::lock_guard const lock(mutex_);
    std::stringstream ss;
    ss << "ReceivedChunks(";
    for (auto const& [key, chunks] : pigeonhole_) {
        ss << "k=" << key << ": [";
        for (auto const& chunk : chunks) {
            ss << chunk << ", ";
        }
        ss << "\b\b], ";
    }
    ss << "data_sizes={";
    for (auto mem_type : MEMORY_TYPES) {
        ss << mem_type << "=" << format_nbytes(data_sizes_[mem_type]) << ", ";
    }
    ss << "\b\b})";
    return ss.str();
}

}  // namespace rapidsmpf::shuffler::detail
