/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include <mpi.h>

#include <rmm/device_buffer.hpp>

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/progress_thread.hpp>

namespace rapidsmpf {

/**
 * @namespace rapidsmpf::mpi
 * @brief Collection of helpful [MPI](https://www.mpi-forum.org/docs/) functions.
 */
namespace mpi {

/**
 * @brief Helper to initialize MPI with threading support.
 *
 * @param argc Pointer to the number of arguments passed to the program.
 * @param argv Pointer to the argument vector passed to the program.
 */
void init(int* argc, char*** argv);

/**
 * @brief Check if MPI is initialized.
 *
 * @return true If MPI is initialized.
 */
bool is_initialized();

/**
 * @brief Helper to check the MPI errcode of an MPI call.
 *
 * A macro to check the result of an MPI call and handle any error codes that are
 * returned.
 *
 * @param call The MPI call to be checked for errors.
 */
#define RAPIDSMPF_MPI(call) \
    rapidsmpf::mpi::detail::check_mpi_error((call), __FILE__, __LINE__)

namespace detail {
/**
 * @brief Checks and reports MPI error codes.
 *
 * @param error_code The MPI error code to check.
 * @param file The file where the MPI call occurred.
 * @param line The line number where the MPI call occurred.
 */
void check_mpi_error(int error_code, char const* file, int line);
}  // namespace detail
}  // namespace mpi

/**
 * @brief MPI communicator class that implements the `Communicator` interface.
 *
 * This class implements communication functions using MPI, allowing for data exchange
 * between processes in a distributed system. It supports sending and receiving data, both
 * on the CPU and GPU, and provides asynchronous operations with support for future
 * results.
 */
class MPI final : public Communicator {
  public:
    /**
     * @brief The direction of a communication operation.
     */
    enum class Direction : std::uint8_t {
        Send,  ///< A send, which its peer may still expect, so it is never cancelled.
        Receive,  ///< A receive, cancelled when the communicator is destroyed while it
                  ///< is in flight, see `FutureGraveyard::release()`.
    };

    /**
     * @brief Represents the future result of an MPI operation.
     *
     * This class is used to handle the result of an MPI communication operation
     * asynchronously.
     */
    class Future : public Communicator::Future {
        friend class MPI;

      public:
        /**
         * @brief Construct a Future from a data buffer.
         *
         * @param req The MPI request handle for the operation.
         * @param data_buffer A unique pointer to the data buffer.
         * @param direction Whether this is a send or a receive.
         * @param graveyard The graveyard of the communicator, see `~Future()`.
         */
        Future(
            MPI_Request req,
            std::unique_ptr<Buffer> data_buffer,
            Direction direction,
            std::shared_ptr<FutureGraveyard> graveyard
        )
            : req_{req},
              direction_{direction},
              data_buffer_{std::move(data_buffer)},
              graveyard_{std::move(graveyard)} {}

        /**
         * @brief Construct a Future from synchronized host data.
         *
         * This constructor is used for MPI operations where the data resides
         * in host memory and is guaranteed to be valid at the time of the call.
         *
         * @param req The MPI request handle for the operation.
         * @param synced_host_data A unique pointer to a vector containing host memory.
         * @param direction Whether this is a send or a receive.
         * @param graveyard The graveyard of the communicator, see `~Future()`.
         */
        Future(
            MPI_Request req,
            std::unique_ptr<std::vector<std::uint8_t>> synced_host_data,
            Direction direction,
            std::shared_ptr<FutureGraveyard> graveyard
        )
            : req_{std::move(req)},
              direction_{direction},
              synced_host_data_{std::move(synced_host_data)},
              graveyard_{std::move(graveyard)} {}

        /**
         * @brief Destructor.
         *
         * If the completion of the communication was not observed, e.g., by `test()`,
         * the request and buffers are handed over to the graveyard of the
         * communicator, which aborts it, see `FutureGraveyard`.
         */
        ~Future() noexcept override;

        Future(Future&&) = delete;  ///< Not movable, it may own a request.
        Future& operator=(Future&&) = delete;  ///< Not move-assignable.

      private:
        MPI_Request req_;
        Direction const direction_;  ///< Whether this is a send or a receive.
        // TODO: these buffers are mutually exclusive and looks similar to
        // Buffer::storage_.
        std::unique_ptr<Buffer> data_buffer_;
        // Dedicated storage for host data that is valid at the time of construction.
        std::unique_ptr<std::vector<std::uint8_t>> synced_host_data_;
        std::shared_ptr<FutureGraveyard> graveyard_;
    };

    /**
     * @brief Construct an MPI communicator.
     *
     * Uses @p comm directly, without duplicating it.
     *
     * @warning Do not build an `MPI` communicator on an MPI communicator that an
     * aborted `MPI` communicator used, on any rank: notifications of that abort may
     * still be unmatched on it, and would abort the new communicator right away (see
     * `Communicator::abort()`). Use a new MPI communicator instead, e.g., an
     * `MPI_Comm_dup()` of the old one.
     *
     * @param comm The MPI communicator to be used for communication.
     * @param progress_thread Progress thread for this communicator.
     * @param logger Externally provided logger. Must be non-null. The
     * communicator will overwrite the logger's rank to the rank reported by
     * `MPI_Comm_rank` on @p comm.
     */
    MPI(MPI_Comm comm,
        std::shared_ptr<ProgressThread> progress_thread,
        std::shared_ptr<Logger> logger);

    ~MPI() noexcept override;

    /**
     * @copydoc Communicator::rank
     */
    [[nodiscard]] Rank rank() const override {
        return rank_;
    }

    /**
     * @copydoc Communicator::nranks
     */
    [[nodiscard]] Rank nranks() const override {
        return nranks_;
    }

    /**
     * @copydoc Communicator::send
     *
     * @throws std::runtime_error If the message exceeds MPI size limit (2^31 bytes).
     */
    [[nodiscard]] std::unique_ptr<Communicator::Future> send(
        std::unique_ptr<std::vector<std::uint8_t>> msg, Rank rank, Tag tag
    ) override;

    // clang-format off
    /**
     * @copydoc Communicator::send(std::unique_ptr<Buffer> msg, Rank rank, Tag tag, std::optional<std::size_t> size)
     */
    // clang-format on
    [[nodiscard]] std::unique_ptr<Communicator::Future> send(
        std::unique_ptr<Buffer> msg,
        Rank rank,
        Tag tag,
        std::optional<std::size_t> size = std::nullopt
    ) override;

    /**
     * @copydoc Communicator::recv
     */
    [[nodiscard]] std::unique_ptr<Communicator::Future> recv(
        Rank rank,
        Tag tag,
        std::unique_ptr<Buffer> recv_buffer,
        std::optional<std::size_t> size = std::nullopt
    ) override;

    // clang-format off
    /**
     * @copydoc Communicator::recv_sync_host_data(Rank rank, Tag tag, std::unique_ptr<std::vector<std::uint8_t>> synced_buffer)
     *
     * @throws std::runtime_error If the message exceeds MPI size limit (2^31 bytes).
     */
    // clang-format on
    [[nodiscard]] std::unique_ptr<Communicator::Future> recv_sync_host_data(
        Rank rank, Tag tag, std::unique_ptr<std::vector<std::uint8_t>> synced_buffer
    ) override;

    /**
     * @copydoc Communicator::recv_any
     */
    [[nodiscard]] std::pair<std::unique_ptr<std::vector<std::uint8_t>>, Rank> recv_any(
        Tag tag
    ) override;

    /**
     * @copydoc Communicator::recv_from
     */
    [[nodiscard]] std::unique_ptr<std::vector<std::uint8_t>> recv_from(
        Rank src, Tag tag
    ) override;
    /**
     * @copydoc Communicator::test_some
     */
    std::pair<
        std::vector<std::unique_ptr<Communicator::Future>>,
        std::vector<std::size_t>>
    test_some(std::vector<std::unique_ptr<Communicator::Future>>& future_vector) override;

    /**
     * @brief Tests for completion of multiple futures in a map.
     *
     * @param[inout] future_map Map of futures identified by keys. Completed futures are
     * erased from the map.
     * @return Map of the completed futures, identified by their keys.
     */
    [[nodiscard]] std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>
    test_some(
        std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>& future_map
    ) override;

    /// @copydoc Communicator::test
    bool test(std::unique_ptr<Communicator::Future>& future) override;
    /**
     * @copydoc Communicator::wait_all
     *
     * @note Tests the requests in a loop that yields, instead of calling
     * `MPI_Waitall()`, so that it fails once the communicator is aborted. Like
     * `MPI_Waitall()` in many MPI implementations, it keeps a CPU core busy while
     * waiting.
     */
    std::vector<std::unique_ptr<Buffer>> wait_all(
        std::vector<std::unique_ptr<Communicator::Future>>&& futures
    ) override;

    /**
     * @copydoc Communicator::wait
     *
     * @note Tests the request in a loop that yields, instead of calling `MPI_Wait()`,
     * so that it fails once the communicator is aborted. Like `MPI_Wait()` in many MPI
     * implementations, it keeps a CPU core busy while waiting.
     */
    [[nodiscard]] std::unique_ptr<Buffer> wait(
        std::unique_ptr<Communicator::Future> future
    ) override;

    /**
     * @copydoc Communicator::release_data
     */
    [[nodiscard]] std::unique_ptr<Buffer> release_data(
        std::unique_ptr<Communicator::Future> future
    ) override;

    /**
     * @copydoc Communicator::release_sync_host_data
     */
    [[nodiscard]] std::unique_ptr<std::vector<std::uint8_t>> release_sync_host_data(
        std::unique_ptr<Communicator::Future> future
    ) override;

    /**
     * @copydoc Communicator::logger
     */
    [[nodiscard]] std::shared_ptr<Logger> const& logger() override {
        return logger_;
    }

    /**
     * @copydoc Communicator::progress_thread
     */
    [[nodiscard]] std::shared_ptr<ProgressThread> const&
    progress_thread() const override {
        return progress_thread_;
    }

    /**
     * @copydoc Communicator::str
     */
    [[nodiscard]] std::string str() const override;

  protected:
    /**
     * @copydoc Communicator::poll_abort
     *
     * Only probes for a notification every few calls, to keep the overhead low.
     */
    void poll_abort() override;

    /**
     * @copydoc Communicator::notify_abort
     *
     * Posts a send of the reason to every other rank on the largest MPI tag,
     * `MPI_TAG_UB`, or calls `MPI_Abort()` if `terminate` is true.
     *
     * @note If `MPI_TAG_UB` lies within the range of `Tag`, e.g., with the UCX PML of
     * Open MPI, it is the largest `Tag`, that is the last stage of the largest `OpID`,
     * which is then reserved: sends and receives on it throw `std::invalid_argument`.
     *
     * @note After aborting, the MPI communicator may hold unmatched messages, e.g.,
     * notifications that arrived after a rank stopped polling. Do not free it, since
     * implementations such as Open MPI may fail when the context of a freed communicator
     * with unmatched messages is reused, and do not build another `MPI` communicator on
     * it, since the unmatched notifications would abort it right away.
     */
    void notify_abort(std::string const& reason, bool terminate) noexcept override;

    /**
     * @copydoc Communicator::wait_abort_notifications
     *
     * Tests the posted sends until they completed locally.
     */
    void wait_abort_notifications() noexcept override;

  private:
    /**
     * @brief Throw if `tag` is reserved for abort notifications, see `notify_abort()`.
     *
     * @param tag The tag of a send or receive.
     *
     * @throws std::invalid_argument If `tag` is reserved.
     */
    void check_tag(Tag tag) const;

    MPI_Comm comm_;
    Rank rank_;
    Rank nranks_;
    std::shared_ptr<Logger> logger_;
    std::shared_ptr<ProgressThread> progress_thread_;
    /// @brief Tag of the abort notifications, `MPI_TAG_UB`, or -1 if unavailable.
    int abort_tag_{-1};
    std::atomic<std::uint64_t> abort_poll_count_{0};  ///< Calls to `poll_abort()`.
    std::mutex abort_sends_mutex_;  ///< Protects `abort_sends_`.
    /// @brief Abort notifications sent, kept alive until completed.
    std::vector<std::pair<MPI_Request, std::unique_ptr<std::vector<std::uint8_t>>>>
        abort_sends_;
};


}  // namespace rapidsmpf
