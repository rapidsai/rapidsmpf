/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
#include <rapidsmpf/memory/spill_events.hpp>
#include <rapidsmpf/memory/spill_manager.hpp>
#include <rapidsmpf/nvtx.hpp>
#include <rapidsmpf/utils/misc.hpp>
#include <rapidsmpf/utils/string.hpp>

namespace rapidsmpf {

namespace {

/// @brief Throw if data in @p mem_type cannot be spilled, i.e. it isn't addressable.
void expect_spillable(MemoryType mem_type) {
    RAPIDSMPF_EXPECTS(
        contains(ADDRESSABLE_MEMORY_TYPES, mem_type),
        "cannot spill from " + std::string{to_string(mem_type)},
        std::invalid_argument
    );
}

}  // namespace

SpillManager::SpillManager(
    BufferResource* br, std::optional<Duration> periodic_spill_check
)
    : br_{br}, periodic_spill_check_{periodic_spill_check} {
    if (periodic_spill_check.has_value()) {
        periodic_spill_thread_.emplace(
            // Only the spill thread touches `failures`.
            [this, failures = PerMemoryType<std::size_t>{}]() mutable {
                for (auto const mem_type : ADDRESSABLE_MEMORY_TYPES) {
                    auto const [headroom, round, trigger] =
                        take_headroom_request(mem_type);
                    auto const reason = round.has_value() ? SpillReason::HEADROOM_REQUEST
                                                          : SpillReason::PERIODIC;
                    auto const result = periodic_spill(
                        mem_type, headroom, reason, trigger, failures[mem_type]
                    );
                    if (round.has_value()) {
                        std::lock_guard const lock(headroom_requests_mutex_);
                        auto& requests = headroom_requests_[mem_type];
                        requests.rounds_handled = *round;
                        requests.last_result = result;
                    }
                }
                // `request_headroom()` resumes the thread also when no spill function
                // is registered. Pause it again unless a headroom request is pending.
                std::lock_guard const lock(mutex_);
                if (spill_functions_.empty()) {
                    pause_unless_requested_unsafe();
                }
            },
            *periodic_spill_check,
            // Only reached if the loop itself fails, e.g. initializing its CUDA context,
            // since `periodic_spill()` doesn't throw. Spilling on demand is unaffected.
            [](std::exception_ptr error) {
                try {
                    std::cerr
                        << "RapidsMPF warning: the periodic spill thread failed and "
                           "stopped, spilling continues on demand only: "
                        << detail::exception_message(error) << std::endl;
                } catch (...) {
                    // Reporting must not turn a recoverable thread failure into a fatal
                    // error, especially when the process is under memory pressure.
                }
            }
        );
    }
}

SpillManager::HeadroomResult SpillManager::periodic_spill(
    MemoryType mem_type,
    std::int64_t headroom,
    SpillReason reason,
    ReservationContext trigger,
    std::size_t& failures
) noexcept {
    HeadroomResult result{};
    try {
        result = spill_to_make_headroom(headroom, mem_type, reason, trigger);
    } catch (...) {
        // A spill function threw, e.g. because a buffer could not be allocated in the
        // memory type it spills to. The spill functions leave data they could not move
        // where it is (or, for streaming messages, report the loss on extraction), so
        // keep going: the next periodic or on-demand spill retries. Report the first
        // failure of a streak, not every iteration.
        if (failures++ == 0) {
            try {
                std::cerr << "RapidsMPF warning: periodic spill from "
                          << to_string(mem_type) << " failed, will retry: "
                          << detail::exception_message(std::current_exception())
                          << std::endl;
            } catch (...) {
                // This function is noexcept and runs under memory pressure. Failure to
                // report a recoverable spill error must not terminate the process.
            }
        }
        return {
            .deficit = static_cast<std::size_t>(std::max<std::int64_t>(headroom, 0)),
            .spilled = 0
        };
    }
    if (failures > 0) {
        try {
            std::cerr << "RapidsMPF warning: periodic spill from " << to_string(mem_type)
                      << " no longer fails, after " << failures << " failed attempt(s)"
                      << std::endl;
        } catch (...) {
            // Best-effort reporting, as above.
        }
        failures = 0;
    }
    return result;
}

std::tuple<std::int64_t, std::optional<std::uint64_t>, ReservationContext>
SpillManager::take_headroom_request(MemoryType mem_type) {
    std::lock_guard const lock(headroom_requests_mutex_);
    auto& requests = headroom_requests_[mem_type];
    auto const headroom = std::exchange(requests.target, 0);
    auto const trigger = std::exchange(requests.trigger, ReservationContext{});
    if (headroom <= 0) {
        return {0, std::nullopt, ReservationContext{}};
    }
    return {headroom, ++requests.rounds_taken, trigger};
}

SpillManager::~SpillManager() {
    if (periodic_spill_thread_.has_value()) {
        periodic_spill_thread_->stop();
    }
}

SpillManager::SpillFunctionID SpillManager::add_spill_function(
    SpillFunction spill_function, int priority
) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto const id = spill_function_id_counter_++;
    RAPIDSMPF_EXPECTS(
        spill_functions_.insert({id, std::move(spill_function)}).second,
        "corrupted id counter"
    );
    spill_function_priorities_.insert({priority, id});

    // Make sure the spill thread is running.
    if (periodic_spill_thread_.has_value()) {
        periodic_spill_thread_->resume();
    }
    return id;
}

void SpillManager::remove_spill_function(SpillFunctionID fid) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& prio = spill_function_priorities_;
    for (auto it = prio.begin(); it != prio.end(); ++it) {
        if (it->second == fid) {
            prio.erase(it);  // Erase the first occurrence
            break;  // Exit after erasing to ensure only the first one is removed
        }
    }
    spill_functions_.erase(fid);

    // Asynchronously pause the spill thread if no spill functions are left.
    if (periodic_spill_thread_.has_value() && spill_functions_.empty()) {
        pause_unless_requested_unsafe();
    }
}

bool SpillManager::headroom_round_handled(
    MemoryType mem_type, std::uint64_t round
) const {
    if (periodic_spill_thread_.has_value() && periodic_spill_thread_->error() != nullptr)
    {
        return true;
    }
    return headroom_requests(mem_type).rounds_handled >= round;
}

void SpillManager::pause_unless_requested_unsafe() {
    // Checking and pausing under `headroom_requests_mutex_` means that a request
    // recorded after the check resumes the thread after the pause.
    std::lock_guard const lock(headroom_requests_mutex_);
    if (std::ranges::all_of(ADDRESSABLE_MEMORY_TYPES, [this](MemoryType mem_type) {
            return headroom_requests_[mem_type].target <= 0;
        }))
    {
        periodic_spill_thread_->pause_nb();
    }
}

std::optional<std::uint64_t> SpillManager::request_headroom(
    std::int64_t headroom, MemoryType mem_type, ReservationContext trigger
) {
    expect_spillable(mem_type);
    // A failed thread never handles a round, so record nothing.
    if (!periodic_spill_thread_.has_value() || periodic_spill_thread_->error() != nullptr
        || headroom <= 0)
    {
        return std::nullopt;
    }
    std::uint64_t round{};
    {
        std::lock_guard const lock(headroom_requests_mutex_);
        auto& requests = headroom_requests_[mem_type];
        if (headroom > requests.target) {
            requests.target = headroom;
            requests.trigger = trigger;
        }
        // The next round taken includes this target.
        round = requests.rounds_taken + 1;
    }
    periodic_spill_thread_->resume();
    return round;
}

SpillManager::HeadroomRequests SpillManager::headroom_requests(
    MemoryType mem_type
) const {
    std::lock_guard const lock(headroom_requests_mutex_);
    return headroom_requests_[mem_type];
}

std::size_t SpillManager::spill_unsafe(
    std::size_t amount, MemoryType mem_type, SpillRecorder const& recorder
) {
    if (amount == 0) {
        return 0;
    }

    // Marks a spill as in flight for the duration of this call, even if a spill
    // function throws. On exit, the generation is bumped before the in-flight count
    // drops, so an observer that sees no spill in flight also sees the new generation.
    struct InFlightGuard {
        SpillManager* self;
        MemoryType mem_type;

        ~InFlightGuard() {
            self->spill_generation_[mem_type].fetch_add(1, std::memory_order_release);
            self->spills_in_flight_[mem_type].fetch_sub(1, std::memory_order_release);
        }
    };

    spills_in_flight_[mem_type].fetch_add(1, std::memory_order_release);
    InFlightGuard const in_flight{.self = this, .mem_type = mem_type};

    std::size_t spilled{0};
    std::exception_ptr first_error;
    for (auto const [_, fid] : spill_function_priorities_) {
        if (spilled >= amount) {
            break;
        }
        try {
            spilled += spill_functions_.at(fid)(amount - spilled, mem_type, recorder);
        } catch (...) {
            // A failed target must not prevent lower-priority spill functions from
            // making headroom. Keep the first error in case they cannot satisfy the
            // request.
            if (first_error == nullptr) {
                first_error = std::current_exception();
            }
        }
    }
    if (first_error != nullptr && spilled < amount) {
        std::rethrow_exception(first_error);
    }
    return spilled;
}

std::optional<Duration> SpillManager::periodic_spill_check() const noexcept {
    return periodic_spill_check_;
}

bool SpillManager::spilling_now(MemoryType mem_type) const noexcept {
    return spills_in_flight_[mem_type].load(std::memory_order_acquire) > 0;
}

std::uint64_t SpillManager::spill_generation(MemoryType mem_type) const noexcept {
    return spill_generation_[mem_type].load(std::memory_order_acquire);
}

std::size_t SpillManager::spill(
    std::size_t amount,
    MemoryType mem_type,
    SpillReason reason,
    ReservationContext trigger
) {
    RAPIDSMPF_NVTX_FUNC_RANGE();
    expect_spillable(mem_type);
    std::lock_guard<std::mutex> lock(mutex_);
    return spill_unsafe(amount, mem_type, SpillRecorder{*br_, reason, trigger});
}

SpillManager::HeadroomResult SpillManager::spill_to_make_headroom(
    std::int64_t headroom,
    MemoryType mem_type,
    SpillReason reason,
    ReservationContext trigger
) {
    RAPIDSMPF_NVTX_FUNC_RANGE();
    expect_spillable(mem_type);
    std::lock_guard<std::mutex> lock(mutex_);
    std::int64_t const available = br_->memory_available_for_reservation(mem_type);
    if (headroom <= available) {
        return {.deficit = 0, .spilled = 0};
    }
    auto const deficit = safe_cast<std::size_t>(headroom - available);
    return {
        .deficit = deficit,
        .spilled = spill_unsafe(deficit, mem_type, SpillRecorder{*br_, reason, trigger})
    };
}

std::optional<MemoryType> SpillManager::HeadroomRequester::request(
    SpillManager& spill_manager,
    std::int64_t headroom,
    std::span<MemoryType const> mem_types,
    ReservationContext trigger
) {
    std::ranges::for_each(mem_types, expect_spillable);
    if (spill_manager_ == nullptr) {
        spill_manager_ = &spill_manager;
    }
    RAPIDSMPF_EXPECTS(
        spill_manager_ == &spill_manager,
        "a HeadroomRequester must ask the same spill manager on every call",
        std::invalid_argument
    );
    auto* br = spill_manager.br_;
    auto const interval = spill_manager.periodic_spill_check();
    if (!interval.has_value() || headroom <= 0) {
        return std::nullopt;  // No periodic spill thread, or nothing to make room for.
    }
    // Called on every failed allocation attempt, so check the cheap cases first: a
    // pending request, or the wait before a new sweep.
    if (is_pending()) {
        return std::nullopt;
    }
    auto const now = std::chrono::steady_clock::now();
    if (retry_at_.has_value() && now < *retry_at_) {
        return std::nullopt;
    }
    std::array<MemoryType, MEMORY_TYPES.size()> reservable{};
    std::size_t num_reservable{0};
    for (auto const mem_type : mem_types) {
        if (br->is_reservable(mem_type) && num_reservable < reservable.size()) {
            reservable[num_reservable++] = mem_type;
        }
    }
    std::span<MemoryType const> const types{reservable.data(), num_reservable};
    // If a type has room, the next allocation attempt can take it.
    if (std::ranges::any_of(types, [&](MemoryType mem_type) {
            return br->memory_available_for_reservation(mem_type) >= headroom;
        }))
    {
        return std::nullopt;
    }
    Duration const first_wait =
        std::max<Duration>(2 * *interval, std::chrono::milliseconds{1});
    Duration const max_wait =
        std::max<Duration>(first_wait, br->memory_reserve_timeout());
    // After a sweep in which no type had anything to spill, wait, then start a new sweep,
    // since data can become spillable without an allocation succeeding, e.g. a received
    // message that reaches its consumer.
    if (retry_at_.has_value()) {
        retry_at_.reset();
        state_ = {};
    }
    // Ask the most preferred type that may still free memory. A type's request is
    // pending until the spill thread has handled its round. If that round found a
    // deficit and spilled nothing, the type has nothing to spill and the next type is
    // asked, otherwise the same type is asked again.
    for (auto const mem_type : types) {
        auto& state = state_[mem_type];
        if (state.round > 0) {
            if (!spill_manager.headroom_round_handled(mem_type, state.round)) {
                return std::nullopt;  // Still pending.
            }
            if (!state.nothing_to_spill) {
                auto const result = spill_manager.headroom_requests(mem_type).last_result;
                if (result.deficit > 0 && result.spilled == 0) {
                    state.nothing_to_spill = true;
                } else {
                    retry_wait_ = Duration{0};
                }
            }
            if (state.nothing_to_spill) {
                continue;
            }
        }
        auto const round = spill_manager.request_headroom(headroom, mem_type, trigger);
        if (!round.has_value()) {
            return std::nullopt;  // No working periodic spill thread.
        }
        state.round = *round;
        state.nothing_to_spill = false;
        return mem_type;
    }
    // No type had anything to spill: the sweep ends.
    retry_wait_ =
        retry_wait_ == Duration{0} ? first_wait : std::min(2 * retry_wait_, max_wait);
    retry_at_ =
        now
        + std::chrono::duration_cast<std::chrono::steady_clock::duration>(retry_wait_);
    return std::nullopt;
}

bool SpillManager::HeadroomRequester::is_pending() const {
    if (spill_manager_ == nullptr) {
        return false;
    }
    return std::ranges::any_of(ADDRESSABLE_MEMORY_TYPES, [this](MemoryType mem_type) {
        auto const& state = state_[mem_type];
        return state.round > 0
               && !spill_manager_->headroom_round_handled(mem_type, state.round);
    });
}

void SpillManager::HeadroomRequester::reset() noexcept {
    state_ = {};
    retry_at_.reset();
    retry_wait_ = Duration{0};
}

}  // namespace rapidsmpf
