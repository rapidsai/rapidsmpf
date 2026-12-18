/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <ucxx/request.h>

#include <rapidsmpf/communicator/ucxx.hpp>
#include <rapidsmpf/config.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/utils/misc.hpp>

#include "ucxx_internal.hpp"

namespace rapidsmpf {

namespace ucxx {

namespace detail {

std::shared_ptr<::ucxx::Context> create_context(ProgressMode progress_mode) {
    auto feature_flags = ::ucxx::Context::defaultFeatureFlags;
    if (progress_mode == ProgressMode::Polling
        || progress_mode == ProgressMode::ThreadPolling)
    {
        feature_flags &= ~static_cast<std::uint64_t>(UCP_FEATURE_WAKEUP);
    }
    return ::ucxx::contextBuilder(feature_flags).build();
}

}  // namespace detail

namespace {

/**
 * @brief Control message types.
 *
 * 1. AssignRank: Sent by the root during `listener_callback` to each new
 * client (remote process) that connects to it. This message contains the rank
 * this client should respond to from now on.
 * 2. QueryRank: Sent by non-root ranks during worker-address init to register
 * with the root.
 * 3. RegisterListenerAddress: Sent by a non-root rank during host/port init to
 * inform the root of its listener address after receiving its assigned rank.
 * 4. DistributeListenerAddresses: Sent by the root during the first barrier to
 * broadcast all listener addresses to every non-root rank in a single message.
 * 5. Abort: Sent by a rank aborting the communicator to every other rank, which
 * records the abort, or terminates if requested.
 *
 */
enum class ControlMessage {
    AssignRank = 0,  ///< Root assigns a rank to incoming client connection
    QueryRank,  ///< Ask root for a rank
    RegisterListenerAddress,  ///< Non-root informs root of its listener address
    DistributeListenerAddresses,  ///< Root broadcasts all listener addresses
    Abort  ///< A rank aborted the communicator
};

/// @brief How long `UCXX::notify_abort()` waits for the abort messages to be sent.
constexpr auto abort_send_timeout = std::chrono::seconds{5};

enum class ListenerAddressType {
    WorkerAddress = 0,
    HostPort,
    Undefined
};

using Rank = rapidsmpf::Rank;
using HostPortPair = rapidsmpf::ucxx::HostPortPair;
using RemoteAddress = rapidsmpf::ucxx::RemoteAddress;
using ListenerAddress = rapidsmpf::ucxx::ListenerAddress;
using ControlData = std::variant<Rank, ListenerAddress>;
using EndpointsMap = std::unordered_map<ucp_ep_h, std::shared_ptr<::ucxx::Endpoint>>;
using RankToEndpointMap = std::unordered_map<Rank, std::shared_ptr<::ucxx::Endpoint>>;
using RankToListenerAddressMap = std::unordered_map<Rank, ListenerAddress>;

class HostFuture {
    friend class UCXX;

  public:
    /**
     * @brief Construct a HostFuture.
     *
     * @param req The UCXX request handle for the operation.
     * @param data A unique pointer to the data buffer.
     */
    HostFuture(
        std::shared_ptr<::ucxx::Request> req,
        std::unique_ptr<std::vector<std::uint8_t>> data
    )
        : req_{std::move(req)}, data_buffer_{std::move(data)} {}

    /**
     * @brief Destroy the future, leaking its buffer unless its completion was observed.
     *
     * UCX may still access the buffer of a request that is still in flight, e.g., a
     * rendezvous send whose peer replies later.
     */
    ~HostFuture() noexcept {
        if (!completed_) {
            std::ignore = data_buffer_.release();
        }
    }

    HostFuture(HostFuture&&) = default;  ///< Movable.
    HostFuture(HostFuture&) = delete;  ///< Not copyable.

    /**
     * @brief Check whether the request completed.
     *
     * @return Whether the request completed.
     */
    [[nodiscard]] bool completed() {
        if (!completed_) {
            completed_ = req_->isCompleted();
        }
        return completed_;
    }

  private:
    std::shared_ptr<::ucxx::Request>
        req_;  ///< The UCXX request associated with the operation.
    std::unique_ptr<std::vector<std::uint8_t>> data_buffer_;  ///< The data buffer.
    bool completed_{false};  ///< Whether the completion was observed.
};

/**
 * @brief Leaks buffers that a request may still access if the scope is left by an
 * exception.
 */
class LeakOnUnwind {
  public:
    /**
     * @brief Guard a buffer.
     *
     * @param buffer The buffer to leak on unwinding.
     */
    explicit LeakOnUnwind(std::unique_ptr<std::vector<std::uint8_t>>& buffer)
        : buffers_{&buffer} {}

    /**
     * @brief Guard several buffers.
     *
     * @param buffers The buffers to leak on unwinding.
     */
    explicit LeakOnUnwind(
        std::vector<std::unique_ptr<std::vector<std::uint8_t>>>& buffers
    )
        : buffers_{&buffers} {}

    LeakOnUnwind(LeakOnUnwind const&) = delete;
    LeakOnUnwind& operator=(LeakOnUnwind const&) = delete;

    ~LeakOnUnwind() noexcept {
        if (std::uncaught_exceptions() <= exceptions_) {
            return;
        }
        std::visit(
            overloaded{
                [](std::unique_ptr<std::vector<std::uint8_t>>* buffer) {
                    std::ignore = buffer->release();
                },
                [](std::vector<std::unique_ptr<std::vector<std::uint8_t>>>* buffers) {
                    for (auto& buffer : *buffers) {
                        std::ignore = buffer.release();
                    }
                }
            },
            buffers_
        );
    }

  private:
    std::variant<
        std::unique_ptr<std::vector<std::uint8_t>>*,
        std::vector<std::unique_ptr<std::vector<std::uint8_t>>>*>
        buffers_;
    int exceptions_{std::uncaught_exceptions()};
};

void encode(void* dest, void const* src, std::size_t bytes, std::size_t& offset);

std::size_t listener_address_packed_size(ListenerAddress const& listener_address);

void listener_address_pack_into(
    ListenerAddress const& listener_address, void* dest, std::size_t& offset
);

std::unique_ptr<std::vector<std::uint8_t>> control_pack(
    ControlMessage control, ControlData data
);

}  // namespace

class SharedResources {
  private:
    std::shared_ptr<::ucxx::Worker> worker_{nullptr};  ///< UCXX Listener
    std::shared_ptr<::ucxx::Listener> listener_{nullptr};  ///< UCXX Listener
    Rank rank_{Rank(-1)};  ///< Rank of the current process
    Rank nranks_{0};  ///< Number of ranks in the communicator
    std::atomic<Rank> next_rank_{
        1
    };  ///< Rank to assign for the next client that connects (root only)
    EndpointsMap endpoints_{};  ///< Map of UCP handle to UCXX endpoints of known ranks
    RankToEndpointMap rank_to_endpoint_{};  ///< Map of ranks to UCXX endpoints
    RankToListenerAddressMap
        rank_to_listener_address_{};  ///< Map of rank to listener addresses
    const ::ucxx::AmReceiverCallbackInfo control_callback_info_{
        "rapidsmpf", 0
    };  ///< UCXX callback info for control messages
    std::vector<std::unique_ptr<HostFuture>>
        futures_{};  ///< Futures to incomplete requests.
    std::vector<std::function<void()>>
        delayed_progress_callbacks_{};  ///< Callbacks from incomplete requests to execute
                                        ///< before progressing the worker
    std::mutex endpoints_mutex_{};  ///< Mutex to control access to `endpoints_`
    std::mutex futures_mutex_{};  ///< Mutex to control access to `futures_`
    std::mutex listener_mutex_{};  ///< Mutex to control access to `listener_` and
                                   ///< `rank_to_listener_address_`
    std::mutex delayed_progress_callbacks_mutex_{};  ///< Mutex to control access to
                                                     ///< `delayed_progress_callbacks_`
    bool endpoint_error_handling_{
        false
    };  ///< Whether to request UCX endpoint error handling. This is currently disabled
        ///< as it impacts performance very negatively.
        ///< See https://github.com/rapidsai/rapidsmpf/issues/140.
    std::atomic<std::uint64_t> progress_count{
        0
    };  ///< Counts how many times `maybe_progress_worker` has been called
    bool listener_addresses_distributed_{
        false
    };  ///< Whether the root has already broadcast all listener addresses

    /// @brief Called with the aborts received from other ranks, see
    /// `set_abort_handler()`.
    std::function<void(Rank, std::string)> abort_handler_;
    std::mutex abort_handler_mutex_;  ///< Protects the abort handler members.
    /// @brief Whether the abort handler was cleared, i.e., the owning `UCXX` is being
    /// destroyed.
    bool abort_handler_cleared_{false};
    /// @brief Whether `release_endpoints()` was called, protected by `endpoints_mutex_`.
    bool endpoints_released_{false};
    /// @brief Whether `release_endpoints()` was called, protected by `futures_mutex_`.
    bool futures_released_{false};
    bool owns_worker_;  ///< Whether rapidsmpf created `worker_`.

  public:
    /**
     * @brief Set the handler of the aborts received from other ranks.
     *
     * The owning `UCXX` sets it to record the aborts, and clears it when destroyed, so
     * that an abort control message received concurrently never reaches a destroyed
     * communicator.
     *
     * @param handler Called with the aborting rank and its reason, or empty.
     */
    void set_abort_handler(std::function<void(Rank, std::string)> handler) {
        std::lock_guard lock(abort_handler_mutex_);
        if (abort_handler_ && !handler) {
            abort_handler_cleared_ = true;
        }
        abort_handler_ = std::move(handler);
    }

    /**
     * @brief Handle an abort received from another rank.
     *
     * @param origin The rank that aborted the communicator.
     * @param reason The reason given by `origin`.
     */
    void handle_abort(Rank origin, std::string reason) {
        std::lock_guard lock(abort_handler_mutex_);
        if (abort_handler_) {
            abort_handler_(origin, std::move(reason));
        } else if (abort_handler_cleared_) {
            // The communicator is being destroyed, there is nothing left to abort.
            logger->trace(
                "ignoring abort from rank ", origin, " during teardown: ", reason
            );
        } else {
            logger->warn(
                "dropping abort from rank ",
                origin,
                " received before the communicator was constructed: ",
                reason
            );
        }
    }

    std::shared_ptr<Logger> logger;  ///< UCXX logger. Initialized from the
                                     ///< configuration options so logging is
                                     ///< available before the owning `UCXX`
                                     ///< instance is constructed; the `UCXX`
                                     ///< constructor may later override it.
    config::Options const options;

    /**
     * @brief Construct UCXX shared resources.
     *
     * Construct UCXX shared resources, assigning the proper rank 0 for root,
     * other ranks must call `set_rank()` at the appropriate time.
     *
     * @param worker The UCXX worker.
     * @param owns_worker Whether rapidsmpf created the worker, as opposed to the
     * caller.
     * @param root Whether the rank is the root rank.
     * @param nranks The number of ranks requested for the cluster.
     * @param options Configuration options.
     */
    SharedResources(
        std::shared_ptr<::ucxx::Worker> worker,
        bool owns_worker,
        bool root,
        Rank nranks,
        config::Options options
    )
        : worker_{std::move(worker)},
          rank_{Rank(root ? 0 : -1)},
          nranks_{nranks},
          owns_worker_{owns_worker},
          logger{Logger::from_options(options)},
          options{std::move(options)} {}

    /**
     * @brief Destroy UCXX shared resources.
     *
     * The listener is destroyed first, before any other member. The listener callback
     * only holds a weak reference to this object, so a late connection request cannot
     * reach it once its destruction started. Destroying the listener first ensures its
     * `close()` waits for a listener callback that is still executing, and thus still
     * holds its own strong reference to this object.
     */
    ~SharedResources() noexcept {
        listener_.reset();
    }

    SharedResources(SharedResources&&) = delete;  ///< Not movable.
    SharedResources(SharedResources&) = delete;  ///< Not copyable.

    /**
     * @brief Sets the rank of a non-root rank.
     *
     * Sets the rank of a non-root rank to the specified value.
     *
     * @param rank The rank to set.
     */
    void set_rank(Rank rank) {
        rank_ = rank;
    }

    /**
     * @brief Gets the rank.
     *
     * Returns the rank.
     *
     * @return The rank.
     */
    [[nodiscard]] Rank rank() const {
        return rank_;
    }

    /**
     * @brief Gets the number of ranks in the cluster.
     *
     * Returns the number of ranks in the cluster.
     *
     * @return The number of ranks in the cluster.
     */
    [[nodiscard]] Rank nranks() const {
        return nranks_;
    }

    /**
     * @brief Gets the next worker rank.
     *
     * Returns the next available worker rank. This method can only be called
     * by root rank (rank 0).
     *
     * @return The next available worker rank.
     * @throws std::logic_error If called by rank other than 0.
     */
    [[nodiscard]] Rank get_next_worker_rank() {
        RAPIDSMPF_EXPECTS(rank_ == 0, "This method can only be called by rank 0");
        return next_rank_++;
    }

    /**
     * @brief Whether rapidsmpf created the worker, as opposed to the caller.
     *
     * @return Whether rapidsmpf created the worker.
     */
    [[nodiscard]] bool owns_worker() const noexcept {
        return owns_worker_;
    }

    /**
     * @brief Gets the UCXX worker.
     *
     * Returns the UCXX worker.
     *
     * @return The UCXX worker.
     */
    [[nodiscard]] std::shared_ptr<::ucxx::Worker> get_worker() {
        return worker_;
    }

    /**
     * @brief Gets the UCXX context.
     *
     * Returns the UCXX context from the worker.
     *
     * @return The UCXX context.
     * @throws std::logic_error if the context cannot be obtained from the worker.
     */
    [[nodiscard]] std::shared_ptr<::ucxx::Context> get_context() {
        auto context = std::dynamic_pointer_cast<::ucxx::Context>(worker_->getParent());
        RAPIDSMPF_EXPECTS(context != nullptr, "Failed to get UCXX context from worker");
        return context;
    }

    [[nodiscard]] ::ucxx::AmReceiverCallbackInfo get_control_callback_info() const {
        return control_callback_info_;
    }

    /**
     * @brief Registers a listener.
     *
     * Registers a listener with the UCXX shared resources.
     *
     * @param listener The listener to register.
     */
    void register_listener(std::shared_ptr<::ucxx::Listener> listener) {
        std::lock_guard<std::mutex> lock(listener_mutex_);
        auto worker = std::dynamic_pointer_cast<::ucxx::Worker>(listener->getParent());
        RAPIDSMPF_EXPECTS(
            rank_to_listener_address_
                .emplace(
                    rank_,
                    ListenerAddress{
                        .address = worker->addressBuilder().build(), .rank = rank_
                    }
                )
                .second,
            "listener for given rank already exists"
        );
        listener_ = std::move(listener);
    }

    /**
     * @brief Registers an endpoint for a specific rank.
     *
     * Registers an endpoint and associate it with a specific rank.
     *
     * @param rank The rank to register the endpoint for.
     * @param endpoint The endpoint to register.
     * @return Whether the endpoint was registered, false once `release_endpoints()`
     * was called.
     */
    [[nodiscard]] bool register_endpoint(
        Rank const rank, std::shared_ptr<::ucxx::Endpoint> endpoint
    ) {
        std::lock_guard<std::mutex> lock(endpoints_mutex_);
        if (endpoints_released_) {
            // Not registered: the caller drops it, see `release_endpoints()`.
            return false;
        }
        RAPIDSMPF_EXPECTS(
            rank_to_endpoint_.emplace(rank, std::move(endpoint)).second,
            "endpoint for given rank already exists"
        );
        return true;
    }

    /**
     * @brief Registers an endpoint without a rank.
     *
     * Registers an endpoint to a remote process with a still unknown rank.
     *
     * @param endpoint The endpoint to register.
     * @return Whether the endpoint was registered, false once `release_endpoints()`
     * was called.
     */
    [[nodiscard]] bool register_endpoint(std::shared_ptr<::ucxx::Endpoint> endpoint) {
        std::lock_guard<std::mutex> lock(endpoints_mutex_);
        if (endpoints_released_) {
            // Not registered: the caller drops it, see `release_endpoints()`.
            return false;
        }
        RAPIDSMPF_EXPECTS(
            endpoints_.emplace(endpoint->getHandle(), std::move(endpoint)).second,
            "endpoint handle already exists"
        );
        return true;
    }

    /**
     * @brief Gets the listener.
     *
     * Returns the registered listener.
     *
     * @return The registered listener.
     */
    [[nodiscard]] std::shared_ptr<::ucxx::Listener> get_listener() {
        std::lock_guard<std::mutex> lock(listener_mutex_);
        return listener_;
    }

    /**
     * @brief Gets an endpoint by handle.
     *
     * Returns the endpoint associated with the specified handle.
     *
     * @param ep_handle The handle of the endpoint to retrieve.
     * @return The endpoint associated with the specified handle.
     */
    /**
     * @brief Gets an endpoint for a specific rank.
     *
     * Returns the endpoint associated with the specified rank.
     *
     * @param rank The rank to retrieve the endpoint for.
     * @return The endpoint associated with the specified rank.
     */
    [[nodiscard]] std::shared_ptr<::ucxx::Endpoint> get_endpoint(Rank const rank) {
        std::lock_guard<std::mutex> lock(endpoints_mutex_);
        return rank_to_endpoint_.at(rank);
    }

    /**
     * @brief Cancel the in-flight requests of all endpoints.
     *
     * The cancellation runs on the UCX progress thread if it is running, waiting at
     * most `period` for each endpoint, otherwise on the calling thread.
     *
     * @param period The maximum time to wait for each endpoint.
     */
    void cancel_inflight_requests(std::chrono::nanoseconds period) {
        std::vector<std::shared_ptr<::ucxx::Endpoint>> endpoints;
        {
            std::lock_guard<std::mutex> lock(endpoints_mutex_);
            for (auto const& [rank, endpoint] : rank_to_endpoint_) {
                endpoints.push_back(endpoint);
            }
        }
        for (auto& endpoint : endpoints) {
            std::ignore = endpoint->cancelInflightRequestsBlocking(
                safe_cast<std::uint64_t>(period.count())
            );
        }
    }

    /**
     * @brief Release the endpoints and the requests held by this object.
     *
     * Destroying an endpoint closes it. With the worker's progress thread running,
     * that only submits the close, without waiting for it to complete. Without the
     * progress thread, it waits for the close without a bound. An endpoint also held
     * elsewhere, e.g., by a request that is still in flight, is not destroyed here.
     * Endpoints registered afterwards, e.g., by a late connection request, are dropped
     * at once instead of being registered.
     */
    void release_endpoints() {
        EndpointsMap endpoints;
        RankToEndpointMap rank_to_endpoint;
        std::vector<std::unique_ptr<HostFuture>> futures;
        {
            std::lock_guard<std::mutex> lock(endpoints_mutex_);
            endpoints_released_ = true;
            std::swap(endpoints, endpoints_);
            std::swap(rank_to_endpoint, rank_to_endpoint_);
        }
        {
            std::lock_guard<std::mutex> lock(futures_mutex_);
            futures_released_ = true;
            std::swap(futures, futures_);
        }
        // Destroyed here, outside the locks: the requests first, since they hold
        // their endpoints. Observing the completion first frees the buffers of the
        // completed ones, the others are leaked, see `~HostFuture()`.
        for (auto& future : futures) {
            std::ignore = future->completed();
        }
        futures.clear();
        endpoints.clear();
        rank_to_endpoint.clear();
    }

    /**
     * @brief Gets the listener address for a specific rank.
     *
     * Returns the listener address associated with the specified rank.
     *
     * @param rank The rank to retrieve the listener address for.
     * @return The listener address associated with the specified rank.
     */
    [[nodiscard]] ListenerAddress get_listener_address(Rank const rank) {
        std::lock_guard<std::mutex> lock(listener_mutex_);
        return rank_to_listener_address_.at(rank);
    }

    /**
     * @brief Registers a listener address for a specific rank.
     *
     * Registers a listener address and associated it with a specific rank.
     *
     * @param rank The rank to register the listener address for.
     * @param listener_address The listener address to register.
     */
    void register_listener_address(Rank const rank, ListenerAddress listener_address) {
        std::lock_guard<std::mutex> lock(listener_mutex_);
        rank_to_listener_address_.emplace(rank, std::move(listener_address));
    }

    /**
     * @brief Adds a future to the list of incomplete requests.
     *
     * Adds a future to the list of incomplete requests.
     *
     * @param future The future to add.
     */
    void add_future(std::unique_ptr<HostFuture> future) {
        {
            std::lock_guard<std::mutex> lock(futures_mutex_);
            if (!futures_released_) {
                futures_.push_back(std::move(future));
                return;
            }
        }
        // After `release_endpoints()`, e.g., from a late control callback on the
        // progress thread: destroyed here, while the progress thread still runs.
        // Observing the completion first frees the buffer of a completed request.
        std::ignore = future->completed();
    }

    /**
     * @brief Distribute all listener addresses from root to every non-root rank.
     *
     * Called once during the first barrier so that future get_endpoint() calls
     * can create endpoints directly from cached addresses without querying the
     * root.  This prevents deadlocks in UCXX polling mode where the root's
     * worker may no longer be progressed when a peer attempts lazy endpoint
     * creation.
     *
     * Must only be called on the root rank, after all ranks have connected.
     */
    void distribute_listener_addresses() {
        if (listener_addresses_distributed_) {
            return;
        }
        listener_addresses_distributed_ = true;

        // Pack all listener addresses (except the destination's own) into a
        // single DistributeListenerAddresses message per non-root rank.
        // Format: [ControlMessage][count][addr1_size][addr1]...[addrN_size][addrN]
        std::vector<std::shared_ptr<::ucxx::Request>> reqs;
        std::vector<std::unique_ptr<std::vector<std::uint8_t>>> bufs;
        LeakOnUnwind leak_on_unwind{bufs};
        for (auto& [dst, ep] : rank_to_endpoint_) {
            if (dst == 0) {
                continue;
            }

            auto const control = ControlMessage::DistributeListenerAddresses;
            std::size_t count{0};
            std::size_t total = sizeof(control) + sizeof(count);
            for (auto& [src, addr] : rank_to_listener_address_) {
                if (src == dst) {
                    continue;
                }
                total += sizeof(std::size_t) + listener_address_packed_size(addr);
                ++count;
            }

            auto packed = std::make_unique<std::vector<std::uint8_t>>(total);
            std::size_t off{0};
            encode(packed->data(), &control, sizeof(control), off);
            encode(packed->data(), &count, sizeof(count), off);
            for (auto& [src, addr] : rank_to_listener_address_) {
                if (src == dst) {
                    continue;
                }
                std::size_t addr_size = listener_address_packed_size(addr);
                encode(packed->data(), &addr_size, sizeof(addr_size), off);
                listener_address_pack_into(addr, packed->data(), off);
            }

            // Stored before the send is submitted, so that it's leaked on unwinding.
            bufs.push_back(std::move(packed));
            auto const& buf = *bufs.back();
            reqs.push_back(ep->amSendBuilder(buf.data(), buf.size(), UCS_MEMORY_TYPE_HOST)
                               .receiverCallbackInfo(control_callback_info_)
                               .build());
        }
        while (std::ranges::any_of(reqs, [](auto const& r) { return !r->isCompleted(); }))
        {
            progress_worker();
        }
    }

    void barrier() {
        // The root needs to have endpoints to all other ranks to continue.
        while (rank_ == 0 && rank_to_endpoint_.size() != safe_cast<std::size_t>(nranks()))
        {
            progress_worker();
        }

        if (rank_ == 0) {
            std::vector<std::shared_ptr<::ucxx::Request>> requests;
            requests.reserve(safe_cast<std::size_t>(nranks() - 1));
            // send to all other ranks
            for (auto& [rank, endpoint] : rank_to_endpoint_) {
                if (rank == 0) {
                    continue;
                }
                requests.push_back(
                    endpoint->amSendBuilder(nullptr, 0, UCS_MEMORY_TYPE_HOST).build()
                );
            }
            while (std::ranges::any_of(requests, [](auto const& req) {
                return !req->isCompleted();
            }))
            {
                progress_worker();
            }
            requests.clear();

            // receive from all other ranks
            for (auto& [rank, endpoint] : rank_to_endpoint_) {
                if (rank == 0) {
                    continue;
                }
                requests.push_back(endpoint->amRecvBuilder().build());
            }
            while (std::ranges::any_of(requests, [](auto const& req) {
                return !req->isCompleted();
            }))
            {
                progress_worker();
            }
            requests.clear();

            distribute_listener_addresses();

            // Everyone has reported, release other ranks.
            for (auto& [rank, endpoint] : rank_to_endpoint_) {
                if (rank == 0) {
                    continue;
                }
                requests.push_back(
                    endpoint->amSendBuilder(nullptr, 0, UCS_MEMORY_TYPE_HOST).build()
                );
            }
            while (std::ranges::any_of(requests, [](auto const& req) {
                return !req->isCompleted();
            }))
            {
                progress_worker();
            }
        } else {  // non-root ranks respond to root's broadcast
            auto endpoint = get_endpoint(Rank(0));

            auto req = endpoint->amRecvBuilder().build();
            while (!req->isCompleted()) {
                progress_worker();
            }

            req = endpoint->amSendBuilder(nullptr, 0, UCS_MEMORY_TYPE_HOST).build();
            while (!req->isCompleted()) {
                progress_worker();
            }
            // And wait for notification that everyone has reported.
            req = endpoint->amRecvBuilder().build();
            while (!req->isCompleted()) {
                progress_worker();
            }
        }
    }

    void clear_completed_futures() {
        std::lock_guard<std::mutex> lock(futures_mutex_);
        std::erase_if(futures_, [](std::unique_ptr<HostFuture>& element) {
            return element->completed();
        });
    }

    void progress_worker() {
        decltype(delayed_progress_callbacks_) delayed_progress_callbacks{};
        {
            std::lock_guard<std::mutex> lock(delayed_progress_callbacks_mutex_);
            std::swap(delayed_progress_callbacks, delayed_progress_callbacks_);
        }
        for (auto& callback : delayed_progress_callbacks)
            callback();
        if (!worker_->isProgressThreadRunning()) {
            // TODO: Support blocking progress mode in addition to polling
            worker_->progress();
        }

        clear_completed_futures();
    }

    void maybe_progress_worker() {
        // The value here is the default borrowed from OpenMPI:
        // https://github.com/open-mpi/ompi/blob/7ad7adad676773fc61203e9a536d17b2ebdfa9c8/opal/mca/common/ucx/common_ucx.c#L42
        if (++progress_count % 100) {
            progress_worker();
        }
    }

    /**
     * @brief Adds a future to the list of incomplete requests.
     *
     * Adds a future to the list of incomplete requests.
     *
     * @param future The future to add.
     */
    void add_delayed_progress_callback(std::function<void()> callback) {
        std::lock_guard<std::mutex> lock(delayed_progress_callbacks_mutex_);
        delayed_progress_callbacks_.emplace_back(std::move(callback));
    }

    /**
     * @brief Whether endpoint error handling should be enabled.
     *
     * @return `true` if endpoint error handling should be enabled, `false` otherwise.
     */
    bool endpoint_error_handling() {
        return endpoint_error_handling_;
    }
};

namespace {

std::size_t get_size(ControlData const& data) {
    return std::visit(
        [](auto const& data) { return sizeof(std::decay_t<decltype(data)>); }, data
    );
}

void encode(void* dest, void const* src, std::size_t bytes, std::size_t& offset) {
    memcpy(static_cast<char*>(dest) + offset, src, bytes);
    offset += bytes;
}

void decode(void* dest, void const* src, std::size_t bytes, std::size_t& offset) {
    memcpy(dest, static_cast<char const*>(src) + offset, bytes);
    offset += bytes;
}

/**
 * @brief Compute serialized size of a listener address.
 *
 * @param listener_address the listener address to measure.
 *
 * @return number of bytes required by `listener_address_pack_into`.
 */
std::size_t listener_address_packed_size(ListenerAddress const& listener_address) {
    return std::visit(
        overloaded{
            [](HostPortPair const& remote_address) -> std::size_t {
                return sizeof(ListenerAddressType) + sizeof(std::size_t)
                       + remote_address.first.size() + sizeof(remote_address.second)
                       + sizeof(Rank);
            },
            [](std::shared_ptr<::ucxx::Address> const& remote_address) -> std::size_t {
                return sizeof(ListenerAddressType) + sizeof(std::size_t)
                       + remote_address->getLength() + sizeof(Rank);
            }
        },
        listener_address.address
    );
}

/**
 * @brief Pack a listener address directly into a pre-allocated buffer.
 *
 * Serializes the listener address starting at `dest + offset` and advances
 * `offset` by `listener_address_packed_size(listener_address)` bytes.
 *
 * @param listener_address the listener address to pack.
 * @param dest destination buffer (must have sufficient space).
 * @param offset byte offset into `dest`; updated on return.
 */
void listener_address_pack_into(
    ListenerAddress const& listener_address, void* dest, std::size_t& offset
) {
    std::visit(
        overloaded{
            [&](HostPortPair const& remote_address) {
                auto type = ListenerAddressType::HostPort;
                auto host_size = remote_address.first.size();
                encode(dest, &type, sizeof(type), offset);
                encode(dest, &host_size, sizeof(host_size), offset);
                encode(dest, remote_address.first.data(), host_size, offset);
                encode(
                    dest, &remote_address.second, sizeof(remote_address.second), offset
                );
                encode(
                    dest, &listener_address.rank, sizeof(listener_address.rank), offset
                );
            },
            [&](std::shared_ptr<::ucxx::Address> const& remote_address) {
                auto type = ListenerAddressType::WorkerAddress;
                auto address_size = remote_address->getLength();
                encode(dest, &type, sizeof(type), offset);
                encode(dest, &address_size, sizeof(address_size), offset);
                encode(
                    dest, remote_address->getStringView().data(), address_size, offset
                );
                encode(
                    dest, &listener_address.rank, sizeof(listener_address.rank), offset
                );
            }
        },
        listener_address.address
    );
}

/**
 * @brief Unpack control message.
 *
 * Unpack (i.e., deserialize) `ListenerAddress` received over the wire.
 *
 * @param packed vector of bytes that was received over the wire.
 *
 * @return listener address contained in the packed message.
 */
ListenerAddress listener_address_unpack(
    std::unique_ptr<std::vector<std::uint8_t>> packed
) {
    std::size_t offset{0};

    auto decode_ = [&offset, &packed](void* data, std::size_t bytes) {
        decode(data, packed->data(), bytes, offset);
    };

    auto type = ListenerAddressType::Undefined;
    decode_(&type, sizeof(type));

    if (type == ListenerAddressType::WorkerAddress) {
        std::size_t address_size;
        decode_(&address_size, sizeof(address_size));

        auto address = std::string(address_size, '\0');
        Rank rank{-1};

        decode_(address.data(), address_size);
        decode_(&rank, sizeof(rank));

        auto ret = ListenerAddress{::ucxx::AddressBuilder(address).build(), rank};
        return ret;
    } else if (type == ListenerAddressType::HostPort) {
        std::size_t host_size;
        decode_(&host_size, sizeof(host_size));

        auto host = std::string(host_size, '\0');
        auto port = std::uint16_t{0};
        auto rank = Rank{-1};
        decode_(host.data(), host_size);

        decode_(&port, sizeof(port));
        decode_(&rank, sizeof(rank));

        return ListenerAddress{std::make_pair(host, port), rank};
    }
    RAPIDSMPF_FAIL("Wrong type");
}

/**
 * @brief Pack control message.
 *
 * Pack (i.e., serialize) `ControlMessage` and `ControlData` so that it may be
 * sent over the wire.
 *
 * @param control type of control message.
 * @param data data associated with the control message.
 */
std::unique_ptr<std::vector<std::uint8_t>> control_pack(
    ControlMessage control, ControlData data
) {
    std::size_t offset{0};

    if (control == ControlMessage::AssignRank) {
        std::size_t const total_size = sizeof(control) + get_size(data);
        auto packed = std::make_unique<std::vector<std::uint8_t>>(total_size);

        auto encode_ = [&offset, &packed](void const* data, std::size_t bytes) {
            encode(packed->data(), data, bytes, offset);
        };

        encode_(&control, sizeof(control));

        auto rank = std::get<Rank>(data);
        encode_(&rank, sizeof(rank));
        return packed;
    } else if (control == ControlMessage::QueryRank
               || control == ControlMessage::RegisterListenerAddress)
    {
        auto const& listener_address = std::get<ListenerAddress>(data);
        std::size_t const packed_listener_address_size =
            listener_address_packed_size(listener_address);

        std::size_t const total_size = sizeof(control)
                                       + sizeof(packed_listener_address_size)
                                       + packed_listener_address_size;
        auto packed = std::make_unique<std::vector<std::uint8_t>>(total_size);

        encode(packed->data(), &control, sizeof(control), offset);
        encode(
            packed->data(),
            &packed_listener_address_size,
            sizeof(packed_listener_address_size),
            offset
        );
        listener_address_pack_into(listener_address, packed->data(), offset);

        return packed;
    }
    RAPIDSMPF_FAIL("Invalid control type");
};

/**
 * @brief Pack an abort control message.
 *
 * Format: [ControlMessage::Abort][rank][terminate][reason_size][reason]
 *
 * @param rank The rank that is aborting.
 * @param reason The reason for aborting.
 * @param terminate Whether the receiving ranks must terminate.
 * @return The packed message.
 */
std::unique_ptr<std::vector<std::uint8_t>> abort_pack(
    Rank rank, std::string const& reason, bool terminate
) {
    auto const control = ControlMessage::Abort;
    std::uint8_t const terminate_flag = terminate ? 1 : 0;
    std::size_t const reason_size = reason.size();
    auto packed = std::make_unique<std::vector<std::uint8_t>>(
        sizeof(control) + sizeof(rank) + sizeof(terminate_flag) + sizeof(reason_size)
        + reason_size
    );
    std::size_t offset{0};
    encode(packed->data(), &control, sizeof(control), offset);
    encode(packed->data(), &rank, sizeof(rank), offset);
    encode(packed->data(), &terminate_flag, sizeof(terminate_flag), offset);
    encode(packed->data(), &reason_size, sizeof(reason_size), offset);
    encode(packed->data(), reason.data(), reason_size, offset);
    return packed;
}

/**
 * @brief Unpack control message.
 *
 * Unpack (i.e., deserialize) `ControlMessage` and `ControlData` received over
 * the wire, and appropriately handle contained data.
 *
 * 1. AssignRank: Calls `SharedResources->set_rank()` to set own rank.
 * 2. QueryRank: Root registers the client's listener address, creates an
 * endpoint and replies with an AssignRank message.
 * 3. RegisterListenerAddress: Registers a single listener address sent by a
 * non-root rank during host/port init.
 * 4. DistributeListenerAddresses: Unpacks all listener addresses from a bulk
 * message and registers them so that future `get_endpoint()` calls can create
 * endpoints without querying root.
 * 5. Abort: Records the abort in the abort state of the communicator, or prints
 * the reason and terminates the process if the aborting rank requested it.
 *
 * @param buffer bytes received via UCXX containing the packed message.
 * @param ep the UCX handle from which the message was received.
 * @param shared_resources UCXX shared resources of the current rank to
 * properly register received data.
 */
void control_unpack(
    std::shared_ptr<::ucxx::Buffer> buffer,
    [[maybe_unused]] ucp_ep_h ep,
    std::shared_ptr<rapidsmpf::ucxx::SharedResources> shared_resources
) {
    std::size_t offset{0};

    auto decode_ = [&offset, &buffer](void* data, std::size_t bytes) {
        decode(data, buffer->data(), bytes, offset);
    };

    ControlMessage control;
    decode_(&control, sizeof(ControlMessage));

    if (control == ControlMessage::AssignRank) {
        Rank rank{-1};
        decode_(&rank, sizeof(rank));
        shared_resources->set_rank(rank);
    } else if (control == ControlMessage::QueryRank) {
        Rank client_rank = shared_resources->get_next_worker_rank();

        std::size_t packed_listener_address_size;
        decode_(&packed_listener_address_size, sizeof(packed_listener_address_size));

        auto packed_listener_address =
            std::make_unique<std::vector<std::uint8_t>>(packed_listener_address_size);
        decode_(packed_listener_address->data(), packed_listener_address_size);

        ListenerAddress listener_address =
            listener_address_unpack(std::move(packed_listener_address));
        listener_address.rank = client_rank;
        shared_resources->register_listener_address(
            client_rank, std::move(listener_address)
        );

        // This block cannot be called directly from here since it makes requests
        // (creating endpoint and sending AM) that require progressing the UCX worker,
        // which isn't allowed from within the callback this is already running in.
        // Therefore we make it a callback that is registered with SharedResources
        // and executed before progressing the worker in the next loop.
        auto callback = [weak_resources = std::weak_ptr{shared_resources},
                         client_rank]() {
            auto resources = weak_resources.lock();
            if (!resources)
                return;
            auto worker_address = std::get<std::shared_ptr<::ucxx::Address>>(
                resources->get_listener_address(client_rank).address
            );
            auto endpoint =
                resources->get_worker()
                    ->endpointBuilder(worker_address)
                    .endpointErrorHandling(resources->endpoint_error_handling())
                    .build();
            if (!resources->register_endpoint(client_rank, endpoint)) {
                return;  // The communicator is being destroyed.
            }

            auto packed_client_rank =
                control_pack(ControlMessage::AssignRank, client_rank);
            auto req = endpoint
                           ->amSendBuilder(
                               packed_client_rank->data(),
                               packed_client_rank->size(),
                               UCS_MEMORY_TYPE_HOST
                           )
                           .receiverCallbackInfo(resources->get_control_callback_info())
                           .build();
            resources->add_future(
                std::make_unique<HostFuture>(req, std::move(packed_client_rank))
            );
        };

        shared_resources->add_delayed_progress_callback(std::move(callback));
    } else if (control == ControlMessage::RegisterListenerAddress) {
        std::size_t packed_listener_address_size;
        decode_(&packed_listener_address_size, sizeof(packed_listener_address_size));
        auto packed_listener_address =
            std::make_unique<std::vector<std::uint8_t>>(packed_listener_address_size);
        decode_(packed_listener_address->data(), packed_listener_address_size);

        ListenerAddress listener_address =
            listener_address_unpack(std::move(packed_listener_address));

        shared_resources->register_listener_address(
            listener_address.rank, std::move(listener_address)
        );
    } else if (control == ControlMessage::DistributeListenerAddresses) {
        std::size_t count;
        decode_(&count, sizeof(count));
        for (std::size_t i = 0; i < count; ++i) {
            std::size_t addr_size;
            decode_(&addr_size, sizeof(addr_size));
            auto packed_addr = std::make_unique<std::vector<std::uint8_t>>(addr_size);
            decode_(packed_addr->data(), addr_size);
            auto addr = listener_address_unpack(std::move(packed_addr));
            shared_resources->register_listener_address(addr.rank, std::move(addr));
        }
    } else if (control == ControlMessage::Abort) {
        Rank src{-1};
        decode_(&src, sizeof(src));
        std::uint8_t terminate_flag{0};
        decode_(&terminate_flag, sizeof(terminate_flag));
        std::size_t reason_size;
        decode_(&reason_size, sizeof(reason_size));
        std::string reason(reason_size, '\0');
        decode_(reason.data(), reason_size);
        if (terminate_flag != 0) {
            std::cerr << "RapidsMPF rank " << shared_resources->rank()
                      << " terminating: rank " << src << " aborted: " << reason
                      << std::endl;
            std::abort();
        }
        shared_resources->handle_abort(src, std::move(reason));
    }
};

void register_control_callback(
    std::shared_ptr<::ucxx::Worker> const& worker,
    std::shared_ptr<rapidsmpf::ucxx::SharedResources> const& shared_resources
) {
    std::weak_ptr weak_resources{shared_resources};
    worker->registerAmReceiverCallback(
        shared_resources->get_control_callback_info(),
        [weak_resources](std::shared_ptr<::ucxx::Request> req, ucp_ep_h ep) {
            if (auto resources = weak_resources.lock()) {
                control_unpack(req->getRecvBuffer(), ep, std::move(resources));
            }
        }
    );
}

/**
 * @brief Listener callback executed each time a new client connects.
 *
 * Listener callback used by all UCXX listeners that executes each time a new
 * client connects.
 *
 * For all ranks when a new client connects, an endpoint to it is established
 * and retained for future communication. The root rank will always send an
 * `ControlMessage::AssignRank` to each incoming client to let the client know
 * which rank it should now respond to in the communicator world.
 */
void listener_callback(
    std::shared_ptr<::ucxx::Listener> const& listener,
    ucp_conn_request_h conn_request,
    std::shared_ptr<rapidsmpf::ucxx::SharedResources> const& shared_resources
) {
    ucp_conn_request_attr_t attr{};
    attr.field_mask = UCP_CONN_REQUEST_ATTR_FIELD_CLIENT_ADDR;
    auto status = ucp_conn_request_query(conn_request, &attr);
    if (status != UCS_OK) {
        if (shared_resources->logger)
            // TODO: this should be error, but error level doesn't exist.
            shared_resources->logger->warn(
                "Failed to query connection request, rejecting it"
            );
        listener->reject(conn_request);
        return;
    }

    std::array<char, INET6_ADDRSTRLEN> ip_str;
    std::array<char, INET6_ADDRSTRLEN> port_str;
    ::ucxx::utils::sockaddr_get_ip_port_str(
        &attr.client_address, ip_str.data(), port_str.data(), INET6_ADDRSTRLEN
    );
    if (shared_resources->logger)
        shared_resources->logger->info(
            "Server received a connection request from client at address ",
            ip_str.data(),
            ":",
            port_str.data()
        );

    auto endpoint =
        listener->endpointBuilder(conn_request)
            .endpointErrorHandling(shared_resources->endpoint_error_handling())
            .build();

    if (shared_resources->rank() == 0) {
        Rank client_rank = shared_resources->get_next_worker_rank();
        if (!shared_resources->register_endpoint(client_rank, endpoint)) {
            return;  // The communicator is being destroyed.
        }
        auto packed_client_rank = control_pack(ControlMessage::AssignRank, client_rank);
        auto req =
            endpoint
                ->amSendBuilder(
                    packed_client_rank->data(),
                    packed_client_rank->size(),
                    UCS_MEMORY_TYPE_HOST
                )
                .receiverCallbackInfo(shared_resources->get_control_callback_info())
                .build();
        shared_resources->add_future(
            std::make_unique<HostFuture>(req, std::move(packed_client_rank))
        );
    } else {
        // We don't know the rank of the client that connected, we'll register
        // by its handle and the client will send a control message informing
        // its rank. Not registered if the communicator is being destroyed.
        std::ignore = shared_resources->register_endpoint(endpoint);
    }
}

/**
 * @brief Create a listener on a worker that executes `listener_callback`.
 *
 * The listener callback only holds a weak reference to the shared resources, since
 * they own the listener. Connection requests are rejected once the shared resources
 * are destroyed.
 *
 * @param worker The worker to create the listener on.
 * @param shared_resources The shared resources passed to `listener_callback`.
 * @return The listener.
 */
std::shared_ptr<::ucxx::Listener> create_listener(
    std::shared_ptr<::ucxx::Worker> const& worker,
    std::shared_ptr<rapidsmpf::ucxx::SharedResources> const& shared_resources
) {
    std::weak_ptr weak_resources{shared_resources};
    return worker
        ->listenerBuilder(
            0,
            [weak_resources](
                std::shared_ptr<::ucxx::Listener> listener,
                ucp_conn_request_h conn_request,
                std::shared_ptr<void> /* callbackData */
            ) {
                if (auto resources = weak_resources.lock()) {
                    listener_callback(listener, conn_request, resources);
                } else {
                    // The shared resources, including the logger, are destroyed, so
                    // reject the request without logging it.
                    listener->reject(conn_request);
                }
            }
        )
        .build();
}

/**
 * @brief Stops the progress thread of a worker when leaving scope, unless dismissed.
 *
 * Callbacks executing on the progress thread, such as the listener callback, hold a
 * strong reference to the shared resources. If the scope owning the shared resources
 * is left with an exception while such a callback executes, the shared resources, and
 * with them the worker, would be destroyed on the progress thread, which cannot stop
 * itself. Declaring this guard after the shared resources stops the progress thread,
 * waiting for any executing callback, before the shared resources are released.
 */
class ProgressThreadStopGuard {
  public:
    /**
     * @brief Construct the guard.
     *
     * @param worker The worker whose progress thread to stop, or nullptr to do nothing.
     */
    explicit ProgressThreadStopGuard(std::shared_ptr<::ucxx::Worker> worker)
        : worker_{std::move(worker)} {}

    ~ProgressThreadStopGuard() noexcept {
        if (worker_ != nullptr) {
            worker_->stopProgressThread();
        }
    }

    ProgressThreadStopGuard(ProgressThreadStopGuard const&) = delete;
    ProgressThreadStopGuard& operator=(ProgressThreadStopGuard const&) = delete;

    /**
     * @brief Don't stop the progress thread when leaving scope.
     */
    void dismiss() noexcept {
        worker_ = nullptr;
    }

  private:
    std::shared_ptr<::ucxx::Worker> worker_;
};

/**
 * @brief Callback executed by UCXX progress thread to create/acquire CUDA context.
 */
void create_cuda_context_callback(std::shared_ptr<void> /* callbackData */) {
    cudaFree(nullptr);
}

}  // namespace

InitializedRank::InitializedRank(
    std::shared_ptr<rapidsmpf::ucxx::SharedResources> shared_resources
)
    : shared_resources_(std::move(shared_resources)) {}

std::unique_ptr<rapidsmpf::ucxx::InitializedRank> init(
    std::shared_ptr<::ucxx::Worker> worker,
    Rank nranks,
    std::optional<RemoteAddress> remote_address,
    config::Options options
) {
    auto progress_mode =
        options.get<ProgressMode>("ucxx_progress_mode", [](auto const& s) {
            if (s == "blocking") {
                return ProgressMode::Blocking;
            } else if (s == "polling") {
                return ProgressMode::Polling;
            } else if (s == "thread-blocking") {
                return ProgressMode::ThreadBlocking;
            } else if (s == "thread-polling") {
                return ProgressMode::ThreadPolling;
            } else {
                RAPIDSMPF_FAIL("Invalid progress mode");
            }
        });

    auto create_worker = [progress_mode]() {
        auto context = detail::create_context(progress_mode);
        auto worker = context->workerBuilder().build();

        RAPIDSMPF_EXPECTS(
            progress_mode != ProgressMode::Blocking,
            "Blocking progress mode not implemented yet."
        );

        if (progress_mode == ProgressMode::ThreadBlocking
            || progress_mode == ProgressMode::ThreadPolling)
        {
            worker->setProgressThreadStartCallback(create_cuda_context_callback);
            worker->startProgressThread(progress_mode == ProgressMode::ThreadPolling);
        };

        return worker;
    };

    auto register_self_endpoint = [](::ucxx::Worker& worker,
                                     rapidsmpf::ucxx::SharedResources& shared_resources) {
        auto self_ep =
            worker.endpointBuilder(worker.addressBuilder().build())
                .endpointErrorHandling(shared_resources.endpoint_error_handling())
                .build();
        std::ignore = shared_resources.register_endpoint(
            shared_resources.rank(), std::move(self_ep)
        );
    };

    if (remote_address) {
        std::shared_ptr<::ucxx::Worker> created_worker{nullptr};
        if (worker == nullptr) {
            worker = created_worker = create_worker();
        }
        auto shared_resources = std::make_shared<rapidsmpf::ucxx::SharedResources>(
            worker, created_worker != nullptr, false, nranks, std::move(options)
        );
        // A worker passed by the caller is kept alive by it, only stop our own.
        ProgressThreadStopGuard stop_progress_thread_on_error{created_worker};

        // Create listener
        shared_resources->register_listener(create_listener(worker, shared_resources));
        auto listener = shared_resources->get_listener();

        register_control_callback(worker, shared_resources);

        // Connect to root
        // TODO: Enable when Logger can be created before the UCXX communicator object.
        // See https://github.com/rapidsai/rapidsmpf/issues/65 .
        //
        // log.debug(
        //     "Connecting to root node at ",
        //     *root_host,
        //     ":",
        //     *root_port,
        //     ". Current rank: ",
        //     shared_resources->rank()
        // );
        auto endpoint = std::visit(
            overloaded{
                [shared_resources](HostPortPair const& remote_address) {
                    return shared_resources->get_worker()
                        ->endpointBuilder(remote_address.first, remote_address.second)
                        .endpointErrorHandling(
                            shared_resources->endpoint_error_handling()
                        )
                        .build();
                },
                [shared_resources](
                    std::shared_ptr<::ucxx::Address> const& remote_address
                ) {
                    auto root_endpoint =
                        shared_resources->get_worker()
                            ->endpointBuilder(remote_address)
                            .endpointErrorHandling(
                                shared_resources->endpoint_error_handling()
                            )
                            .build();

                    auto packed_listener_address_rank = control_pack(
                        ControlMessage::QueryRank,
                        ListenerAddress{
                            .address =
                                shared_resources->get_worker()->addressBuilder().build(),
                            .rank = shared_resources->rank()
                        }
                    );

                    auto listener_address_req =
                        root_endpoint
                            ->amSendBuilder(
                                packed_listener_address_rank->data(),
                                packed_listener_address_rank->size(),
                                UCS_MEMORY_TYPE_HOST
                            )
                            .receiverCallbackInfo(
                                shared_resources->get_control_callback_info()
                            )
                            .build();
                    LeakOnUnwind leak_on_unwind{packed_listener_address_rank};
                    while (!listener_address_req->isCompleted())
                        shared_resources->progress_worker();

                    return root_endpoint;
                }
            },
            *remote_address
        );
        std::ignore = shared_resources->register_endpoint(Rank(0), endpoint);

        // Get my rank
        while (shared_resources->rank() == Rank(-1)) {
            shared_resources->progress_worker();
        }

        register_self_endpoint(*worker, *shared_resources);

        // TODO: Enable when Logger can be created before the UCXX communicator object.
        // See https://github.com/rapidsai/rapidsmpf/issues/65 .
        // log.debug("Assigned rank: ", shared_resources->rank());

        if (const HostPortPair* host_port_pair =
                std::get_if<HostPortPair>(&*remote_address))
        {
            RAPIDSMPF_EXPECTS(host_port_pair != nullptr, "Invalid pointer");

            // Inform listener address
            ListenerAddress listener_address = ListenerAddress{
                .address = std::make_pair(listener->getIp(), listener->getPort()),
                .rank = shared_resources->rank()
            };
            auto packed_listener_address =
                control_pack(ControlMessage::RegisterListenerAddress, listener_address);
            auto req =
                endpoint
                    ->amSendBuilder(
                        packed_listener_address->data(),
                        packed_listener_address->size(),
                        UCS_MEMORY_TYPE_HOST
                    )
                    .receiverCallbackInfo(shared_resources->get_control_callback_info())
                    .build();
            LeakOnUnwind leak_on_unwind{packed_listener_address};
            while (!req->isCompleted())
                shared_resources->progress_worker();
        }
        stop_progress_thread_on_error.dismiss();
        return std::make_unique<rapidsmpf::ucxx::InitializedRank>(shared_resources);
    } else {
        std::shared_ptr<::ucxx::Worker> created_worker{nullptr};
        if (worker == nullptr) {
            worker = created_worker = create_worker();
        }
        auto shared_resources = std::make_shared<rapidsmpf::ucxx::SharedResources>(
            worker, created_worker != nullptr, true, nranks, std::move(options)
        );
        // A worker passed by the caller is kept alive by it, only stop our own.
        ProgressThreadStopGuard stop_progress_thread_on_error{created_worker};

        // Create listener
        shared_resources->register_listener(create_listener(worker, shared_resources));
        auto listener = shared_resources->get_listener();

        // TODO: Enable when Logger can be created before the UCXX communicator object.
        // See https://github.com/rapidsai/rapidsmpf/issues/65 .
        // log.info("Root running at address ", listener->getIp(), ":",
        // listener->getPort());

        register_control_callback(worker, shared_resources);

        register_self_endpoint(*worker, *shared_resources);

        stop_progress_thread_on_error.dismiss();
        return std::make_unique<rapidsmpf::ucxx::InitializedRank>(
            std::move(shared_resources)
        );
    }
}

UCXX::UCXX(
    std::unique_ptr<InitializedRank> ucxx_initialized_rank,
    std::shared_ptr<ProgressThread> progress_thread,
    std::shared_ptr<Logger> logger
)
    : shared_resources_(ucxx_initialized_rank->shared_resources_),
      progress_thread_{std::move(progress_thread)} {
    RAPIDSMPF_EXPECTS(logger != nullptr, "logger cannot be null", std::invalid_argument);
    shared_resources_->logger = std::move(logger);
    shared_resources_->logger->set_name(std::to_string(shared_resources_->rank()));
    shared_resources_->set_abort_handler([this](Rank origin, std::string reason) {
        mark_aborted(origin, std::move(reason));
    });
}

std::shared_ptr<Logger> const& UCXX::logger() {
    return shared_resources_->logger;
}

[[nodiscard]] Rank UCXX::rank() const {
    return shared_resources_->rank();
}

[[nodiscard]] Rank UCXX::nranks() const {
    return shared_resources_->nranks();
}

constexpr ::ucxx::Tag tag_with_rank(Rank rank, int tag) {
    // The rapidsmpf::ucxx::Communicator API uses 32-bit `int` for user tags to match
    // MPI's standard. We can thus pack the rank in the higher 32-bit of UCX's
    // 64-bit tags as aid in identifying the sender of a message.
    // Note that there is an implementation-defined limit on the maximum number of ranks
    // in an MPI communicator (often 2^20). In rapidsmpf, due to our chunk identification
    // scheme in `rapidsmpf::shuffler::Shuffler::get_new_cid()` we have a "soft" limit of
    // 2^26 distinct ranks. Consequently, the 64 bit `ucxx::Tag` is split into (from low
    // to high):
    //
    // clang-format off
    // bits   | 01234567 01234567 01234567 01234567 | 01234567 01234567 01234567 01 | 234567
    //        |                                     |                               |
    // value  |          user tag (32)              |           rank (26)           | empty (6)
    //        |                                     |                               |
    // clang-format on
    //
    // If we want to support duplicating communicators (which could be done by using the
    // empty 6 bits to disambiguate message), we could reduce the number of bits required
    // for ranks since we are unlikely to need 2^26 ranks.
    return ::ucxx::Tag(
        static_cast<std::uint64_t>(rank) << 32 | static_cast<std::uint64_t>(tag)
    );
}

constexpr ::ucxx::TagMask UserTagMask{std::numeric_limits<std::uint32_t>::max()};

std::shared_ptr<::ucxx::Endpoint> UCXX::get_endpoint(Rank rank) {
    auto& log = logger();
    try {
        auto ep = shared_resources_->get_endpoint(rank);
        log->trace("Endpoint for rank ", rank, " already available, returning to caller");
        return ep;
    } catch (std::out_of_range const&) {
        log->trace("Endpoint for rank ", rank, " not available, creating endpoint");

        // All listener addresses are pre-distributed by the root during the
        // first barrier() call, so the address must already be cached here.
        auto listener_address = shared_resources_->get_listener_address(rank);
        auto endpoint = std::visit(
            overloaded{
                [this](HostPortPair const& remote_address) {
                    return shared_resources_->get_worker()
                        ->endpointBuilder(remote_address.first, remote_address.second)
                        .endpointErrorHandling(
                            shared_resources_->endpoint_error_handling()
                        )
                        .build();
                },
                [this](std::shared_ptr<::ucxx::Address> const& remote_address) {
                    return shared_resources_->get_worker()
                        ->endpointBuilder(remote_address)
                        .endpointErrorHandling(
                            shared_resources_->endpoint_error_handling()
                        )
                        .build();
                }
            },
            listener_address.address
        );
        RAPIDSMPF_EXPECTS(
            shared_resources_->register_endpoint(rank, endpoint),
            "the communicator is being destroyed",
            std::logic_error
        );

        log->trace("Endpoint for rank ", rank, " established successfully");

        return endpoint;
    }
}

std::unique_ptr<Communicator::Future> UCXX::send(
    std::unique_ptr<std::vector<std::uint8_t>> msg, Rank rank, Tag tag
) {
    throw_if_aborted();
    RAPIDSMPF_EXPECTS(msg != nullptr, "msg cannot be null", std::invalid_argument);
    auto req = get_endpoint(rank)
                   ->tagSendBuilder(
                       msg->data(),
                       msg->size(),
                       tag_with_rank(shared_resources_->rank(), static_cast<int>(tag))
                   )
                   .build();
    return std::make_unique<Future>(req, std::move(msg), graveyard());
}

std::unique_ptr<Communicator::Future> UCXX::send(
    std::unique_ptr<Buffer> msg, Rank rank, Tag tag, std::optional<std::size_t> size
) {
    throw_if_aborted();
    RAPIDSMPF_EXPECTS(msg != nullptr, "msg buffer cannot be null", std::invalid_argument);
    RAPIDSMPF_EXPECTS(
        size.value_or(0) <= msg->size,
        "size exceeds the msg buffer",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(msg->is_latest_write_done(), "msg must be ready", std::logic_error);
    auto req = get_endpoint(rank)
                   ->tagSendBuilder(
                       msg->data(),
                       size.value_or(msg->size),
                       tag_with_rank(shared_resources_->rank(), tag)
                   )
                   .build();
    return std::make_unique<Future>(req, std::move(msg), graveyard());
}

std::unique_ptr<Communicator::Future> UCXX::recv(
    Rank rank,
    Tag tag,
    std::unique_ptr<Buffer> recv_buffer,
    std::optional<std::size_t> size
) {
    throw_if_aborted();
    RAPIDSMPF_EXPECTS(
        recv_buffer != nullptr, "recv buffer cannot be null", std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        size.value_or(0) <= recv_buffer->size,
        "size exceeds the recv buffer",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(
        recv_buffer->is_latest_write_done(), "msg must be ready", std::logic_error
    );
    auto req = get_endpoint(rank)
                   ->tagRecvBuilder(
                       recv_buffer->exclusive_data_access(),
                       size.value_or(recv_buffer->size),
                       tag_with_rank(rank, tag),
                       ::ucxx::TagMaskFull
                   )
                   .build();
    return std::make_unique<Future>(req, std::move(recv_buffer), graveyard());
}

std::unique_ptr<Communicator::Future> UCXX::recv_sync_host_data(
    Rank rank, Tag tag, std::unique_ptr<std::vector<std::uint8_t>> synced_buffer
) {
    throw_if_aborted();
    RAPIDSMPF_EXPECTS(
        synced_buffer != nullptr, "recv host buffer cannot be null", std::invalid_argument
    );
    auto req = get_endpoint(rank)
                   ->tagRecvBuilder(
                       synced_buffer->data(),
                       synced_buffer->size(),
                       tag_with_rank(rank, tag),
                       ::ucxx::TagMaskFull
                   )
                   .build();
    return std::make_unique<Future>(req, std::move(synced_buffer), graveyard());
}

std::pair<std::unique_ptr<std::vector<std::uint8_t>>, Rank> UCXX::recv_any(Tag tag) {
    throw_if_aborted();
    progress_worker();
    auto probe = shared_resources_->get_worker()->tagProbe(
        ::ucxx::Tag(static_cast<int>(tag)), UserTagMask, true
    );
    auto msg_available = probe->isMatched();
    if (!msg_available) {
        return {nullptr, 0};
    }
    auto info = probe->getInfo();
    auto sender_rank = safe_cast<Rank>(info.senderTag >> 32);
    auto msg = std::make_unique<std::vector<std::uint8_t>>(
        info.length
    );  // TODO: choose between host and device

    auto req = shared_resources_->get_worker()
                   ->tagRecvWithHandleBuilder(msg->data(), probe)
                   .build();
    {
        LeakOnUnwind leak_on_unwind{msg};
        while (!req->isCompleted()) {
            throw_if_aborted();
            progress_worker();
        }
    }
    req->checkError();

    return {std::move(msg), sender_rank};
}

std::unique_ptr<std::vector<std::uint8_t>> UCXX::recv_from(Rank src, Tag tag) {
    throw_if_aborted();
    progress_worker();
    auto probe = shared_resources_->get_worker()->tagProbe(
        tag_with_rank(src, static_cast<int>(tag)), ::ucxx::TagMaskFull, true
    );
    auto msg_available = probe->isMatched();
    if (!msg_available) {
        return nullptr;
    }
    auto info = probe->getInfo();
    auto msg = std::make_unique<std::vector<std::uint8_t>>(
        info.length
    );  // TODO: choose between host and device

    auto req = shared_resources_->get_worker()
                   ->tagRecvWithHandleBuilder(msg->data(), probe)
                   .build();
    {
        LeakOnUnwind leak_on_unwind{msg};
        while (!req->isCompleted()) {
            throw_if_aborted();
            progress_worker();
        }
    }
    req->checkError();

    return msg;
}

std::pair<std::vector<std::unique_ptr<Communicator::Future>>, std::vector<std::size_t>>
UCXX::test_some(std::vector<std::unique_ptr<Communicator::Future>>& future_vector) {
    throw_if_aborted();
    if (future_vector.empty()) {
        return {};
    }
    progress_worker();
    std::vector<std::size_t> indices;
    indices.reserve(future_vector.size());
    for (std::size_t i = 0; i < future_vector.size(); i++) {
        auto ucxx_future = dynamic_cast<Future*>(future_vector[i].get());
        RAPIDSMPF_EXPECTS(ucxx_future != nullptr, "future isn't a UCXX::Future");
        if (ucxx_future->observe_completion()) {
            indices.push_back(i);
        } else {
            // We rely on this API returning completed futures in order,
            // since we send acks and then post receives for data
            // buffers in order. UCX completes message in order, but
            // since there is a background progress thread, it might be
            // that we observe req[i]->isCompleted() as false, then
            // req[i+1]->isCompleted() as true (but then
            // req[i]->isCompleted() also would return true, but we
            // don't go back and check).
            // Hence if we observe a "gap" in the completed requests
            // from a rank, we must stop processing to ensure we respond
            // to the ready for data messages in order.
            break;
        }
    }
    if (indices.size() == 0) {
        return {};
    }
    std::vector<std::unique_ptr<Communicator::Future>> completed;
    completed.reserve(indices.size());
    std::ranges::transform(indices, std::back_inserter(completed), [&](std::size_t i) {
        return std::move(future_vector[i]);
    });
    std::erase(future_vector, nullptr);
    return {std::move(completed), std::move(indices)};
}

std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>> UCXX::test_some(
    std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>& future_map
) {
    throw_if_aborted();
    progress_worker();
    std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>> completed;
    for (auto it = future_map.begin(); it != future_map.end();) {
        auto ucxx_future = dynamic_cast<Future*>(it->second.get());
        RAPIDSMPF_EXPECTS(ucxx_future != nullptr, "future isn't a UCXX::Future");
        if (ucxx_future->observe_completion()) {
            completed.insert(future_map.extract(it++));
        } else {
            ++it;
        }
    }
    return completed;
}

bool UCXX::test(std::unique_ptr<Communicator::Future>& future) {
    throw_if_aborted();
    auto ucxx_future = dynamic_cast<Future*>(future.get());
    RAPIDSMPF_EXPECTS(ucxx_future != nullptr, "future isn't a UCXX::Future");
    progress_worker();
    return ucxx_future->observe_completion();
}

std::vector<std::unique_ptr<Buffer>> UCXX::wait_all(
    std::vector<std::unique_ptr<Communicator::Future>>&& futures
) {
    throw_if_aborted();
    std::vector<Future*> ucxx_futures;
    ucxx_futures.reserve(futures.size());
    for (auto const& future : futures) {
        auto ucxx_future = dynamic_cast<Future*>(future.get());
        RAPIDSMPF_EXPECTS(ucxx_future != nullptr, "future isn't a UCXX::Future");
        ucxx_futures.push_back(ucxx_future);
    }
    while (!std::ranges::all_of(ucxx_futures, [](Future* future) {
        return future->observe_completion();
    }))
    {
        throw_if_aborted();
        progress_worker();
    }
    std::vector<std::unique_ptr<Buffer>> result;
    result.reserve(futures.size());
    for (auto&& future : futures) {
        result.push_back(release_data(std::move(future)));
    }
    return result;
}

void UCXX::barrier() {
    auto& log = logger();
    log->trace("Barrier started on rank ", shared_resources_->rank());
    shared_resources_->barrier();
    log->trace("Barrier completed on rank ", shared_resources_->rank());
}

std::unique_ptr<Buffer> UCXX::wait(std::unique_ptr<Communicator::Future> future) {
    auto ucxx_future = dynamic_cast<Future*>(future.get());
    RAPIDSMPF_EXPECTS(ucxx_future != nullptr, "future isn't a UCXX::Future");
    while (!ucxx_future->observe_completion()) {
        throw_if_aborted();
        progress_worker();
    }
    ucxx_future->data_buffer_->unlock();
    return std::move(ucxx_future->data_buffer_);
}

std::unique_ptr<Buffer> UCXX::release_data(std::unique_ptr<Communicator::Future> future) {
    auto ucxx_future = dynamic_cast<Future*>(future.get());
    RAPIDSMPF_EXPECTS(ucxx_future != nullptr, "future isn't a UCXX::Future");
    // Its buffer may still be accessed until the completion was observed, e.g., by
    // `test()`.
    RAPIDSMPF_EXPECTS(
        ucxx_future->completed_,
        "the communication of the future has not completed",
        std::logic_error
    );
    RAPIDSMPF_EXPECTS(ucxx_future->data_buffer_ != nullptr, "future has no data");
    ucxx_future->data_buffer_->unlock();
    return std::move(ucxx_future->data_buffer_);
}

std::unique_ptr<std::vector<std::uint8_t>> UCXX::release_sync_host_data(
    std::unique_ptr<Communicator::Future> future
) {
    auto ucxx_future = dynamic_cast<Future*>(future.get());
    RAPIDSMPF_EXPECTS(ucxx_future != nullptr, "future isn't a UCXX::Future");
    RAPIDSMPF_EXPECTS(
        ucxx_future->completed_,
        "the communication of the future has not completed",
        std::logic_error
    );
    RAPIDSMPF_EXPECTS(ucxx_future->synced_host_data_ != nullptr, "future has no data");
    return std::move(ucxx_future->synced_host_data_);
}

std::string UCXX::str() const {
    unsigned major, minor, release;
    ucp_get_version(&major, &minor, &release);

    std::stringstream ss;
    ss << "UCXX(rank=" << shared_resources_->rank()
       << ", nranks=" << shared_resources_->nranks() << ", ucx-version=" << major << "."
       << minor << "." << release << ")";
    return ss.str();
}

void UCXX::poll_abort() {
    // A progress thread receives the abort messages, there's nothing to do.
    if (shared_resources_->get_worker()->isProgressThreadRunning()) {
        return;
    }
    // Notifications are rare, only progress every few calls to keep the overhead low.
    constexpr std::uint64_t progress_interval = 16;
    if (abort_poll_count_.fetch_add(1, std::memory_order_relaxed) % progress_interval
        != 0)
    {
        return;
    }
    progress_worker();
}

void UCXX::notify_abort(std::string const& reason, bool terminate) noexcept {
    // Best effort: failures (e.g., a peer we cannot reach) are ignored.
    try {
        auto const self = shared_resources_->rank();
        std::lock_guard lock(abort_sends_mutex_);
        for (Rank peer = 0; peer < shared_resources_->nranks(); ++peer) {
            if (peer == self) {
                continue;
            }
            try {
                auto packed = abort_pack(self, reason, terminate);
                auto endpoint = get_endpoint(peer);
                auto req = endpoint
                               ->amSendBuilder(
                                   packed->data(), packed->size(), UCS_MEMORY_TYPE_HOST
                               )
                               .receiverCallbackInfo(
                                   shared_resources_->get_control_callback_info()
                               )
                               .build();
                abort_sends_.push_back(req);
                // Keeps the message alive until the request completes.
                shared_resources_->add_future(
                    std::make_unique<HostFuture>(std::move(req), std::move(packed))
                );
                if (!contains(abort_endpoints_, endpoint)) {
                    abort_endpoints_.push_back(std::move(endpoint));
                }
            } catch (...) {
                logger()->warn("failed to send abort message to rank ", peer);
            }
        }
        // Sent in the background, progressed like the other communication, and waited
        // for by `wait_abort_notifications()`.
    } catch (...) {
        // Best effort.
    }
}

void UCXX::wait_abort_notifications() noexcept {
    try {
        std::vector<std::shared_ptr<::ucxx::Request>> reqs;
        std::vector<std::shared_ptr<::ucxx::Endpoint>> endpoints;
        {
            std::lock_guard lock(abort_sends_mutex_);
            reqs = abort_sends_;
            endpoints = abort_endpoints_;
        }
        // A completed send only means that it completed locally, not that the message
        // left this process: e.g., with TCP, a send completes even if the socket only
        // took part of the message, and the rest stays in UCX's transmit buffer until
        // the worker is progressed again. Flushing the endpoints is only specified for
        // RMA and atomics, and guarantees nothing for these messages, but in practice it
        // waits until the transports finished the earlier sends, e.g., with TCP, until
        // UCX's transmit buffer was written to the socket. That makes it less likely
        // that the messages are lost if this process exits or terminates right after.
        // Nothing waits for delivery, which would need an acknowledgement from the
        // peers.
        for (auto const& endpoint : endpoints) {
            try {
                std::shared_ptr<::ucxx::Request> flush = endpoint->flushBuilder().build();
                reqs.push_back(flush);
                // Keeps the request alive if it outlives the wait below.
                shared_resources_->add_future(
                    std::make_unique<HostFuture>(std::move(flush), nullptr)
                );
            } catch (...) {
                logger()->warn("failed to flush an abort message");
            }
        }
        auto const deadline = std::chrono::steady_clock::now() + abort_send_timeout;
        while (std::ranges::any_of(reqs, [](auto const& r) { return !r->isCompleted(); })
               && std::chrono::steady_clock::now() < deadline)
        {
            shared_resources_->progress_worker();
            std::this_thread::yield();
        }
    } catch (...) {
        // Best effort.
    }
}

namespace {
/// @brief How long `~UCXX()` waits for the cancellation of each endpoint's requests.
constexpr auto cancel_inflight_period = std::chrono::milliseconds{100};

/**
 * @brief The in-flight communication of a destroyed UCXX future.
 *
 * Holds the request, which keeps the worker alive. Cancelled by `~UCXX()`, through the
 * endpoints, on the UCX progress thread.
 */
class UcxxGrave final : public Communicator::FutureGraveyard::Grave {
  public:
    UcxxGrave(
        std::shared_ptr<::ucxx::Request> req,
        std::unique_ptr<Buffer> data_buffer,
        std::unique_ptr<std::vector<std::uint8_t>> synced_host_data
    )
        : req_{std::move(req)},
          data_buffer_{std::move(data_buffer)},
          synced_host_data_{std::move(synced_host_data)} {}

    [[nodiscard]] bool completed() noexcept override {
        try {
            return req_->isCompleted();
        } catch (...) {
            return false;
        }
    }

  private:
    std::shared_ptr<::ucxx::Request> req_;
    std::unique_ptr<Buffer> data_buffer_;
    std::unique_ptr<std::vector<std::uint8_t>> synced_host_data_;
};
}  // namespace

bool UCXX::Future::observe_completion() {
    if (error_ != nullptr) {
        std::rethrow_exception(error_);
    }
    if (req_ == nullptr) {
        return completed_;
    }
    if (!req_->isCompleted()) {
        return false;
    }
    completed_ = true;
    // Released also if the communication failed.
    auto const req = std::move(req_);
    try {
        req->checkError();
    } catch (...) {
        error_ = std::current_exception();
        throw;
    }
    return true;
}

UCXX::Future::~Future() noexcept {
    if (completed_ || req_ == nullptr || graveyard_ == nullptr) {
        return;
    }
    // Never query the request here, which takes its lock: a future may be destroyed in
    // a UCX callback.
    std::unique_ptr<FutureGraveyard::Grave> grave;
    try {
        grave = std::make_unique<UcxxGrave>(
            std::move(req_), std::move(data_buffer_), std::move(synced_host_data_)
        );
    } catch (...) {
        // Never free a buffer that may still be accessed, leak instead.
        std::ignore = data_buffer_.release();
        std::ignore = synced_host_data_.release();
    }
    graveyard_->bury(std::move(grave));
}

UCXX::~UCXX() noexcept {
    auto& log = logger();
    log->trace("UCXX destructor");
    // First, aborts received from now on must not reach this destroyed communicator.
    try {
        shared_resources_->set_abort_handler(nullptr);
    } catch (...) {
        // Clearing does not throw in practice, see `set_abort_handler()`.
    }
    // Before stopping the progress thread, which cancels and progresses the requests.
    graveyard()->release(
        [this] { shared_resources_->cancel_inflight_requests(cancel_inflight_period); },
        [this] { shared_resources_->progress_worker(); }
    );
    // Release every endpoint while the worker's progress thread runs. Without endpoint
    // error handling (see #140 and #141), only a flush-mode close is possible, which
    // over TCP needs the peer to progress its worker, and a peer that no longer
    // progresses, e.g., because it leaked in-flight communication, blocks it forever.
    // `::ucxx::Endpoint::closeBlocking()`, which destroying an endpoint calls, only
    // returns without waiting for the close when the worker runs a progress thread.
    // Without one, it progresses the worker until the close completes, which we can't
    // bound from here. Destroying the worker afterwards force-closes the endpoints
    // whose close didn't complete.
    //
    // A worker created by rapidsmpf without a progress thread, i.e., in polling mode,
    // gets one for the teardown. No thread is started on a caller's worker, since that
    // would also replace its start callback. An endpoint may then also be destroyed on
    // the progress thread, e.g., by a request completing meanwhile, where
    // `closeBlocking()` runs its callbacks inline and doesn't wait either.
    //
    // TODO: Drop the teardown progress thread once UCXX bounds the wait of
    // `closeBlocking()` without a progress thread.
    auto worker = shared_resources_->get_worker();
    try {
        if (shared_resources_->owns_worker() && !worker->isProgressThreadRunning()) {
            worker->setProgressThreadStartCallback(create_cuda_context_callback);
            worker->startProgressThread(true);
        }
    } catch (...) {
        try {
            log->warn("failed to start the progress thread, the teardown may block");
        } catch (...) {
            // Logging failures are ignored.
        }
    }
    try {
        {
            std::lock_guard lock(abort_sends_mutex_);
            abort_sends_.clear();
            abort_endpoints_.clear();
        }
        shared_resources_->release_endpoints();
    } catch (...) {
        try {
            log->warn("failed to release the endpoints, the teardown may block");
        } catch (...) {
            // Logging failures are ignored.
        }
    }
    worker->stopProgressThread();
}

void UCXX::progress_worker() {
    shared_resources_->maybe_progress_worker();
}

ListenerAddress UCXX::listener_address() {
    return shared_resources_->get_listener_address(shared_resources_->rank());
}

std::shared_ptr<UCXX> UCXX::split() {
    auto log = logger().get();
    log->trace("Splitting communicator on rank ", shared_resources_->rank());

    // Get the context from shared resources
    auto context = shared_resources_->get_context();

    // Create a new worker using the same context
    auto worker = context->workerBuilder().build();
    worker->setProgressThreadStartCallback(create_cuda_context_callback);
    worker->startProgressThread(true);

    // Create new shared resources with nranks=1. We pass the parent's options
    // along so that the new communicator can also be split later.
    auto shared_resources = std::make_shared<SharedResources>(
        worker, true, true, 1, shared_resources_->options
    );
    ProgressThreadStopGuard stop_progress_thread_on_error{worker};

    // Create listener
    shared_resources->register_listener(create_listener(worker, shared_resources));

    // Set up control callback
    register_control_callback(worker, shared_resources);

    // Create the new UCXX instance with its own logger. We deliberately do not
    // share the parent's logger because the split rank is logically rank 0 in
    // the new communicator. The fresh logger is built from the options the
    // parent's `SharedResources` was constructed with.
    auto initialized_rank = std::make_unique<InitializedRank>(shared_resources);
    auto comm = std::make_shared<UCXX>(
        std::move(initialized_rank),
        progress_thread_,
        Logger::from_options(shared_resources_->options)
    );
    stop_progress_thread_on_error.dismiss();
    return comm;
}

}  // namespace ucxx

}  // namespace rapidsmpf
