/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cstdint>
#include <exception>
#include <future>
#include <iostream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer_resource.hpp>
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

/// @brief The exception of a request that is dropped because the manager is destroyed.
std::exception_ptr broken_promise() {
    return std::make_exception_ptr(std::future_error(std::future_errc::broken_promise));
}

}  // namespace

SpillManager::SpillManager(
    BufferResource* br, std::optional<Duration> periodic_spill_check
)
    : br_{br} {
    if (periodic_spill_check.has_value()) {
        periodic_spill_thread_.emplace(
            // Only the spill thread touches `failures`.
            [this, failures = PerMemoryType<std::size_t>{}]() mutable {
                run_headroom_requests();
                for (auto const mem_type : ADDRESSABLE_MEMORY_TYPES) {
                    periodic_spill(mem_type, failures[mem_type]);
                }
                // Nothing drains the queue or spills once the functions are gone, so
                // don't keep checking periodically.
                std::lock_guard const lock(mutex_);
                pause_spill_thread_if_idle();
            },
            *periodic_spill_check,
            // Only reached if the loop itself fails, e.g. initializing its CUDA context,
            // since `periodic_spill()` and `run_headroom_requests()` don't throw.
            // Spilling on demand is unaffected.
            [this](std::exception_ptr error) {
                // Requests queued from now on are rejected, since the loop has already
                // failed (see `async_spill_to_make_headroom()`). The error itself is
                // reported below; the requests only learn that none will run.
                fail_headroom_requests();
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

void SpillManager::periodic_spill(MemoryType mem_type, std::size_t& failures) noexcept {
    try {
        std::ignore = spill_to_make_headroom(0, mem_type);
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
        return;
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
}

bool SpillManager::try_headroom_request(HeadroomRequest& request) noexcept {
    try {
        auto const available = br_->memory_available_for_reservation();
        // Smallest deficit first, i.e. most available first.
        std::span const mem_types{request.mem_type_storage.data(), request.num_mem_types};
        std::ranges::sort(mem_types, std::ranges::greater{}, [&](MemoryType t) {
            return available[t];
        });
        for (auto const mem_type : mem_types) {
            HeadroomResult result;
            try {
                result = spill_to_make_headroom(request.headroom, mem_type);
            } catch (...) {
                // Counts as freeing nothing. The periodic check reports spill errors.
                continue;
            }
            if (result.deficit == 0 || result.spilled > 0) {
                request.promise.set_value({.mem_type = mem_type, .result = result});
                return true;
            }
        }
    } catch (...) {
        // Reading the availability failed; try again later.
    }
    return false;
}

void SpillManager::run_headroom_requests() noexcept {
    std::deque<HeadroomRequest> requests;
    {
        std::lock_guard const lock(headroom_requests_mutex_);
        requests.swap(headroom_requests_);
    }
    std::optional<HeadroomRequest> freed_nothing;
    // Once stopping, don't start another spill; the destructor fails what is left.
    while (!requests.empty() && !periodic_spill_thread_->is_stopping()) {
        auto request = std::move(requests.front());
        requests.pop_front();
        if (!try_headroom_request(request)) {
            // Spilling now would most likely free nothing for the rest either. Retry
            // on the next iteration, the others first.
            freed_nothing.emplace(std::move(request));
            break;
        }
    }
    // Untried first, then those queued meanwhile, then the one that freed nothing. Only
    // those queued meanwhile, usually few, are moved under the lock.
    std::lock_guard const lock(headroom_requests_mutex_);
    std::ranges::move(headroom_requests_, std::back_inserter(requests));
    if (freed_nothing.has_value()) {
        requests.push_back(std::move(*freed_nothing));
    }
    headroom_requests_.swap(requests);
}

void SpillManager::fail_headroom_requests() noexcept {
    std::deque<HeadroomRequest> requests;
    {
        std::lock_guard const lock(headroom_requests_mutex_);
        requests.swap(headroom_requests_);
    }
    for (auto& request : requests) {
        request.promise.set_exception(broken_promise());
    }
}

std::future<SpillManager::TypedHeadroomResult> SpillManager::submit_headroom_request(
    std::int64_t headroom, std::span<MemoryType const> mem_types
) {
    HeadroomRequest request{
        .headroom = headroom,
        .mem_type_storage = {},
        .num_mem_types = safe_cast<std::uint8_t>(mem_types.size())
    };
    std::ranges::copy(mem_types, request.mem_type_storage.begin());
    auto future = request.promise.get_future();
    std::lock_guard const lock(headroom_requests_mutex_);
    // Reject a request that no thread will ever run. The loop marks itself failed
    // before calling its error handler, which fails the queued requests. So a request
    // queued before the failure is failed by the handler, and one that arrives after it
    // sees the failure here. Likewise once stopping, which a spill function running
    // during destruction can see. Either way, no request is left queued for a thread
    // that will never run it.
    if (!periodic_spill_thread_.has_value() || periodic_spill_thread_->is_stopping()
        || periodic_spill_thread_->error() != nullptr)
    {
        request.promise.set_exception(broken_promise());
        return future;
    }
    headroom_requests_.push_back(std::move(request));
    // Resuming under the lock is not needed for correctness: a pause only happens with
    // an empty queue, so after the thread has taken this request, and the resume below
    // then costs at most one extra iteration.
    periodic_spill_thread_->resume();
    return future;
}

void SpillManager::pause_spill_thread_if_idle() noexcept {
    if (spill_functions_.empty()) {
        std::lock_guard const lock(headroom_requests_mutex_);
        if (headroom_requests_.empty()) {
            periodic_spill_thread_->pause_nb();
        }
    }
}

SpillManager::~SpillManager() {
    if (periodic_spill_thread_.has_value()) {
        // A request the thread has not started by now is failed, not run.
        periodic_spill_thread_->stop();
    }
    // Requests the thread never got to, including any queued after it began stopping
    // but before the check in `async_spill_to_make_headroom()` saw that.
    fail_headroom_requests();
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

    // Asynchronously pause the spill thread if no spill functions are left, unless
    // headroom requests wait for it, since nothing would resume it to run them. The
    // thread pauses itself once it has run them.
    if (periodic_spill_thread_.has_value()) {
        pause_spill_thread_if_idle();
    }
}

std::size_t SpillManager::spill_unsafe(std::size_t amount, MemoryType mem_type) {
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
            spilled += spill_functions_.at(fid)(amount - spilled, mem_type);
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

bool SpillManager::spilling_now(MemoryType mem_type) const noexcept {
    return spills_in_flight_[mem_type].load(std::memory_order_acquire) > 0;
}

std::uint64_t SpillManager::spill_generation(MemoryType mem_type) const noexcept {
    return spill_generation_[mem_type].load(std::memory_order_acquire);
}

std::size_t SpillManager::spill(std::size_t amount, MemoryType mem_type) {
    RAPIDSMPF_NVTX_FUNC_RANGE();
    expect_spillable(mem_type);
    std::lock_guard<std::mutex> lock(mutex_);
    return spill_unsafe(amount, mem_type);
}

SpillManager::HeadroomResult SpillManager::spill_to_make_headroom(
    std::int64_t headroom, MemoryType mem_type
) {
    RAPIDSMPF_NVTX_FUNC_RANGE();
    expect_spillable(mem_type);
    std::lock_guard<std::mutex> lock(mutex_);
    std::int64_t const available = br_->memory_available_for_reservation(mem_type);
    if (headroom <= available) {
        return {.deficit = 0, .spilled = 0};
    }
    auto const deficit = safe_cast<std::size_t>(headroom - available);
    return {.deficit = deficit, .spilled = spill_unsafe(deficit, mem_type)};
}

std::future<SpillManager::TypedHeadroomResult> SpillManager::async_spill_to_make_headroom(
    std::int64_t headroom, MemoryType mem_type
) {
    expect_spillable(mem_type);
    return submit_headroom_request(headroom, {&mem_type, 1});
}

std::future<SpillManager::TypedHeadroomResult> SpillManager::async_spill_to_make_headroom(
    std::int64_t headroom, std::span<MemoryType const> mem_types
) {
    RAPIDSMPF_EXPECTS(
        !mem_types.empty(), "no memory type to make headroom in", std::invalid_argument
    );
    for (auto const mem_type : mem_types) {
        expect_spillable(mem_type);
        RAPIDSMPF_EXPECTS(
            std::ranges::count(mem_types, mem_type) == 1,
            "memory type " + std::string{to_string(mem_type)} + " given more than once",
            std::invalid_argument
        );
    }
    return submit_headroom_request(headroom, mem_types);
}

}  // namespace rapidsmpf
