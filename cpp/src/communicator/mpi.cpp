/**
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include <mpi.h>

#include <rapidsmpf/communicator/mpi.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/progress_thread.hpp>

namespace rapidsmpf {

namespace mpi {
void init(int* argc, char*** argv) {
    if (!is_initialized()) {
        int provided;

        // Initialize MPI with the desired level of thread support
        RAPIDSMPF_MPI(MPI_Init_thread(argc, argv, MPI_THREAD_MULTIPLE, &provided));

        RAPIDSMPF_EXPECTS(
            provided == MPI_THREAD_MULTIPLE,
            "didn't get the requested thread level support: MPI_THREAD_MULTIPLE"
        );
    }

    // Check if max MPI TAG can accommodate the OpID + TagPrefixT
    int flag;
    std::int32_t* max_tag;
    MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &max_tag, &flag);
    RAPIDSMPF_EXPECTS(flag, "Unable to get the MPI_TAG_UB attr");

    RAPIDSMPF_EXPECTS(
        (*max_tag) >= Tag::max_value(),
        "MPI_TAG_UB(" + std::to_string(*max_tag)
            + ") is unable to accommodate the required max tag("
            + std::to_string(Tag::max_value()) + ")"
    );
}

bool is_initialized() {
    int flag;
    RAPIDSMPF_MPI(MPI_Initialized(&flag));
    return flag;
}

void detail::check_mpi_error(int error_code, char const* file, int line) {
    if (error_code != MPI_SUCCESS) {
        std::array<char, MPI_MAX_ERROR_STRING> error_string;
        int error_length;
        MPI_Error_string(error_code, error_string.data(), &error_length);
        std::cerr << "MPI error at " << file << ":" << line << ": "
                  << std::string(
                         error_string.data(), safe_cast<std::size_t>(error_length)
                     )
                  << std::endl;
        MPI_Abort(MPI_COMM_WORLD, error_code);
    }
}
}  // namespace mpi

namespace {
void check_mpi_thread_support() {
    int level;
    RAPIDSMPF_MPI(MPI_Query_thread(&level));

    std::string level_str;
    switch (level) {
    case MPI_THREAD_SINGLE:
        level_str = "MPI_THREAD_SINGLE";
        break;
    case MPI_THREAD_FUNNELED:
        level_str = "MPI_THREAD_FUNNELED";
        break;
    case MPI_THREAD_SERIALIZED:
        level_str = "MPI_THREAD_SERIALIZED";
        break;
    case MPI_THREAD_MULTIPLE:
        level_str = "MPI_THREAD_MULTIPLE";
        break;
    default:
        throw std::logic_error("MPI_Query_thread(): unknown thread level support");
    }
    RAPIDSMPF_EXPECTS(
        level == MPI_THREAD_MULTIPLE,
        "MPI thread level support " + level_str
            + " isn't sufficient, need MPI_THREAD_MULTIPLE"
    );
}

/**
 * @brief The `(count, datatype)` pair MPI needs to transfer a contiguous run of bytes.
 *
 * MPI counts are `int`, so a message larger than `INT_MAX` bytes is described as a
 * single element of a derived datatype instead of as `nbytes` elements of
 * `MPI_UINT8_T` (see https://github.com/jeffhammond/BigMPI). Only the type
 * signature has to match between sender and receiver, so both sides can describe
 * the same number of bytes independently.
 *
 * The derived datatype is freed on destruction, which MPI allows while a
 * non-blocking operation that uses it is still pending.
 */
class ByteMessageType {
  public:
    explicit ByteMessageType(std::size_t nbytes) {
        if (nbytes <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            count_ = static_cast<int>(nbytes);
            return;
        }
        constexpr std::size_t chunk_size = std::size_t{1} << 30;
        auto const nchunks = nbytes / chunk_size;
        auto const remainder = nbytes % chunk_size;
        MPI_Datatype chunk;
        RAPIDSMPF_MPI(
            MPI_Type_contiguous(safe_cast<int>(chunk_size), MPI_UINT8_T, &chunk)
        );
        std::array<int, 2> block_lengths{
            safe_cast<int>(nchunks), safe_cast<int>(remainder)
        };
        std::array<MPI_Aint, 2> displacements{
            0, safe_cast<MPI_Aint>(nchunks * chunk_size)
        };
        std::array<MPI_Datatype, 2> types{chunk, MPI_UINT8_T};
        RAPIDSMPF_MPI(MPI_Type_create_struct(
            2, block_lengths.data(), displacements.data(), types.data(), &type_
        ));
        RAPIDSMPF_MPI(MPI_Type_free(&chunk));
        RAPIDSMPF_MPI(MPI_Type_commit(&type_));
        count_ = 1;
    }

    ~ByteMessageType() noexcept {
        if (type_ != MPI_UINT8_T) {
            MPI_Type_free(&type_);
        }
    }

    ByteMessageType(ByteMessageType const&) = delete;
    ByteMessageType& operator=(ByteMessageType const&) = delete;

    [[nodiscard]] int count() const noexcept {
        return count_;
    }

    [[nodiscard]] MPI_Datatype type() const noexcept {
        return type_;
    }

  private:
    int count_{0};
    MPI_Datatype type_{MPI_UINT8_T};
};
}  // namespace

MPI::MPI(
    MPI_Comm comm,
    std::shared_ptr<ProgressThread> progress_thread,
    std::shared_ptr<Logger> logger
)
    : comm_{comm},
      rank_{[comm]() {
          int r;
          RAPIDSMPF_MPI(MPI_Comm_rank(comm, &r));
          return Rank(r);
      }()},
      nranks_{[comm]() {
          int n;
          RAPIDSMPF_MPI(MPI_Comm_size(comm, &n));
          return Rank(n);
      }()},
      logger_{std::move(logger)},
      progress_thread_{std::move(progress_thread)} {
    RAPIDSMPF_EXPECTS(logger_ != nullptr, "logger cannot be null", std::invalid_argument);
    logger_->set_name(std::to_string(rank_));
    check_mpi_thread_support();
    // Reserve the largest MPI tag for abort notifications. It lies above the range of
    // `Tag` if `MPI_TAG_UB` allows, otherwise it is the largest `Tag`.
    int flag{0};
    int* max_tag{nullptr};
    RAPIDSMPF_MPI(MPI_Comm_get_attr(comm_, MPI_TAG_UB, &max_tag, &flag));
    if (flag) {
        abort_tag_ = *max_tag;
    }
}

void MPI::check_tag(Tag tag) const {
    RAPIDSMPF_EXPECTS(
        static_cast<int>(tag) != abort_tag_,
        "the tag is reserved for abort notifications, see `MPI::notify_abort()`",
        std::invalid_argument
    );
}

namespace {
/// @brief How long `notify_abort()` waits for the abort notifications to be sent.
constexpr auto abort_send_timeout = std::chrono::seconds{5};

/// @return Whether MPI calls may still be made.
bool mpi_usable() noexcept {
    int finalized{1};
    MPI_Finalized(&finalized);
    return finalized == 0;
}

/**
 * @brief The in-flight communication of a destroyed MPI future.
 */
class MpiGrave final : public Communicator::FutureGraveyard::Grave {
  public:
    MpiGrave(
        MPI_Request req,
        MPI::Direction direction,
        std::unique_ptr<Buffer> data_buffer,
        std::unique_ptr<std::vector<std::uint8_t>> synced_host_data
    )
        : req_{req},
          direction_{direction},
          data_buffer_{std::move(data_buffer)},
          synced_host_data_{std::move(synced_host_data)} {}

    [[nodiscard]] bool completed() noexcept override {
        if (!mpi_usable()) {
            return false;
        }
        int done{0};
        MPI_Test(&req_, &done, MPI_STATUS_IGNORE);
        return done != 0;
    }

    void cancel() noexcept override {
        // A cancelled receive completes locally, unless it matched a message before
        // being cancelled, in which case it completes with the message. Sends are not
        // cancelled, `MPI_Cancel()` on sends is deprecated.
        if (direction_ == MPI::Direction::Receive && mpi_usable()
            && req_ != MPI_REQUEST_NULL)
        {
            MPI_Cancel(&req_);
        }
    }

  private:
    MPI_Request req_;
    MPI::Direction direction_;
    std::unique_ptr<Buffer> data_buffer_;
    std::unique_ptr<std::vector<std::uint8_t>> synced_host_data_;
};

}  // namespace

MPI::Future::~Future() noexcept {
    // A null request means its completion was observed, or that it was never posted.
    if (req_ == MPI_REQUEST_NULL || graveyard_ == nullptr) {
        return;
    }
    std::unique_ptr<FutureGraveyard::Grave> grave;
    try {
        grave = std::make_unique<MpiGrave>(
            req_, direction_, std::move(data_buffer_), std::move(synced_host_data_)
        );
    } catch (...) {
        // Never free a buffer that may still be accessed, leak instead.
        std::ignore = data_buffer_.release();
        std::ignore = synced_host_data_.release();
    }
    graveyard_->bury(std::move(grave));
}

MPI::~MPI() noexcept {
    // Once MPI is finalized, e.g., at interpreter exit, nothing can complete anymore:
    // the graves are leaked.
    bool const usable = mpi_usable();
    if (usable) {
        graveyard()->release();
    }
    std::lock_guard lock(abort_sends_mutex_);
    for (auto& [req, msg] : abort_sends_) {
        int done{0};
        if (usable) {
            MPI_Test(&req, &done, MPI_STATUS_IGNORE);
        }
        if (!done) {
            // The notification may still be in flight, leak its buffer rather than
            // freeing it under MPI.
            if (usable) {
                MPI_Request_free(&req);
            }
            std::ignore = msg.release();
        }
    }
}

void MPI::notify_abort(std::string const& reason, bool terminate) noexcept {
    if (terminate) {
        // Terminates all processes of `comm_`, it is not expected to return.
        MPI_Abort(comm_, EXIT_FAILURE);
        return;
    }
    try {
        if (abort_tag_ < 0) {
            logger_->warn(
                "no MPI tag available for abort notifications, the other ranks are not "
                "notified"
            );
            return;
        }
        std::lock_guard lock(abort_sends_mutex_);
        for (Rank peer = 0; peer < nranks_; ++peer) {
            if (peer == rank_) {
                continue;
            }
            auto msg =
                std::make_unique<std::vector<std::uint8_t>>(reason.begin(), reason.end());
            MPI_Request req;
            if (MPI_Isend(
                    msg->data(),
                    safe_cast<int>(msg->size()),
                    MPI_UINT8_T,
                    peer,
                    abort_tag_,
                    comm_,
                    &req
                )
                == MPI_SUCCESS)
            {
                abort_sends_.emplace_back(req, std::move(msg));
            }
        }
        // Sent in the background, progressed by later MPI calls, and waited for by
        // `wait_abort_notifications()`. The destructor keeps unfinished sends going.
    } catch (...) {
        // Best effort.
    }
}

void MPI::wait_abort_notifications() noexcept {
    try {
        // Held while waiting. Only `notify_abort()`, which runs before, and the
        // destructor compete for it today; a new user must not rely on taking it
        // quickly.
        std::lock_guard lock(abort_sends_mutex_);
        auto const deadline = std::chrono::steady_clock::now() + abort_send_timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            bool all_done = true;
            for (auto& [req, msg] : abort_sends_) {
                int done{0};
                MPI_Test(&req, &done, MPI_STATUS_IGNORE);
                all_done = all_done && done != 0;
            }
            if (all_done) {
                break;
            }
            std::this_thread::yield();
        }
    } catch (...) {
        // Best effort.
    }
}

void MPI::poll_abort() {
    if (abort_tag_ < 0) {
        return;
    }
    // Notifications are rare, only probe every few calls to keep the overhead low.
    constexpr std::uint64_t probe_interval = 16;
    if (abort_poll_count_.fetch_add(1, std::memory_order_relaxed) % probe_interval != 0) {
        return;
    }
    int available{0};
    MPI_Message matched_msg;
    MPI_Status status;
    RAPIDSMPF_MPI(
        MPI_Improbe(MPI_ANY_SOURCE, abort_tag_, comm_, &available, &matched_msg, &status)
    );
    if (!available) {
        return;
    }
    MPI_Count size;
    RAPIDSMPF_MPI(MPI_Get_elements_x(&status, MPI_UINT8_T, &size));
    std::string reason(safe_cast<std::size_t>(size), '\0');
    RAPIDSMPF_MPI(MPI_Mrecv(
        reason.data(),
        safe_cast<int>(reason.size()),
        MPI_UINT8_T,
        &matched_msg,
        MPI_STATUS_IGNORE
    ));
    mark_aborted(status.MPI_SOURCE, std::move(reason));
}

std::unique_ptr<Communicator::Future> MPI::send(
    std::unique_ptr<std::vector<std::uint8_t>> msg, Rank rank, Tag tag
) {
    throw_if_aborted();
    check_tag(tag);
    RAPIDSMPF_EXPECTS(msg != nullptr, "msg cannot be null", std::invalid_argument);
    MPI_Request req;
    ByteMessageType const msg_type{msg->size()};
    RAPIDSMPF_MPI(
        MPI_Isend(msg->data(), msg_type.count(), msg_type.type(), rank, tag, comm_, &req)
    );
    return std::make_unique<Future>(req, std::move(msg), Direction::Send, graveyard());
}

std::unique_ptr<Communicator::Future> MPI::send(
    std::unique_ptr<Buffer> msg, Rank rank, Tag tag, std::optional<std::size_t> size
) {
    throw_if_aborted();
    check_tag(tag);
    RAPIDSMPF_EXPECTS(msg != nullptr, "msg buffer cannot be null", std::invalid_argument);
    RAPIDSMPF_EXPECTS(
        size.value_or(0) <= msg->size,
        "size exceeds the msg buffer",
        std::invalid_argument
    );
    RAPIDSMPF_EXPECTS(msg->is_latest_write_done(), "msg must be ready", std::logic_error);
    MPI_Request req;
    ByteMessageType const msg_type{size.value_or(msg->size)};
    RAPIDSMPF_MPI(
        MPI_Isend(msg->data(), msg_type.count(), msg_type.type(), rank, tag, comm_, &req)
    );
    return std::make_unique<Future>(req, std::move(msg), Direction::Send, graveyard());
}

namespace {

void mpi_recv_impl(
    Rank rank, Tag tag, auto* data, std::size_t size, MPI_Comm comm, MPI_Request* req
) {
    ByteMessageType const msg_type{size};
    RAPIDSMPF_MPI(
        MPI_Irecv(data, msg_type.count(), msg_type.type(), rank, tag, comm, req)
    );
}

}  // namespace

std::unique_ptr<Communicator::Future> MPI::recv(
    Rank rank,
    Tag tag,
    std::unique_ptr<Buffer> recv_buffer,
    std::optional<std::size_t> size
) {
    throw_if_aborted();
    check_tag(tag);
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
    MPI_Request req;
    mpi_recv_impl(
        rank,
        tag,
        recv_buffer->exclusive_data_access(),
        size.value_or(recv_buffer->size),
        comm_,
        &req
    );
    return std::make_unique<Future>(
        req, std::move(recv_buffer), Direction::Receive, graveyard()
    );
}

std::unique_ptr<Communicator::Future> MPI::recv_sync_host_data(
    Rank rank, Tag tag, std::unique_ptr<std::vector<std::uint8_t>> synced_buffer
) {
    throw_if_aborted();
    check_tag(tag);
    RAPIDSMPF_EXPECTS(
        synced_buffer != nullptr,
        "synced host buffer cannot be null",
        std::invalid_argument
    );
    MPI_Request req;
    mpi_recv_impl(rank, tag, synced_buffer->data(), synced_buffer->size(), comm_, &req);
    return std::make_unique<Future>(
        req, std::move(synced_buffer), Direction::Receive, graveyard()
    );
}

std::pair<std::unique_ptr<std::vector<std::uint8_t>>, Rank> MPI::recv_any(Tag tag) {
    throw_if_aborted();
    check_tag(tag);
    int msg_available;
    MPI_Status probe_status;
    MPI_Message matched_msg;
    RAPIDSMPF_MPI(MPI_Improbe(
        MPI_ANY_SOURCE, tag, comm_, &msg_available, &matched_msg, &probe_status
    ));
    if (!msg_available) {
        return {nullptr, 0};
    }
    RAPIDSMPF_EXPECTS(
        tag == probe_status.MPI_TAG || tag == MPI_ANY_TAG, "corrupt mpi tag"
    );
    MPI_Count size;
    RAPIDSMPF_MPI(MPI_Get_elements_x(&probe_status, MPI_UINT8_T, &size));
    auto msg = std::make_unique<std::vector<std::uint8_t>>(
        safe_cast<std::size_t>(size)
    );  // TODO: uninitialize

    MPI_Status msg_status;
    ByteMessageType const msg_type{msg->size()};
    RAPIDSMPF_MPI(MPI_Mrecv(
        msg->data(), msg_type.count(), msg_type.type(), &matched_msg, &msg_status
    ));
    RAPIDSMPF_MPI(MPI_Get_elements_x(&msg_status, msg_type.type(), &size));
    RAPIDSMPF_EXPECTS(
        safe_cast<std::size_t>(size) == msg->size(),
        "incorrect size of the MPI_Recv message"
    );
    return {std::move(msg), probe_status.MPI_SOURCE};
}

std::unique_ptr<std::vector<std::uint8_t>> MPI::recv_from(Rank src, Tag tag) {
    throw_if_aborted();
    check_tag(tag);
    int msg_available;
    MPI_Status probe_status;
    MPI_Message matched_msg;
    RAPIDSMPF_MPI(
        MPI_Improbe(src, tag, comm_, &msg_available, &matched_msg, &probe_status)
    );
    if (!msg_available) {
        return nullptr;
    }
    RAPIDSMPF_EXPECTS(tag == probe_status.MPI_TAG, "corrupt mpi tag");
    MPI_Count size;
    RAPIDSMPF_MPI(MPI_Get_elements_x(&probe_status, MPI_UINT8_T, &size));
    auto msg = std::make_unique<std::vector<std::uint8_t>>(
        safe_cast<std::size_t>(size)
    );  // TODO: uninitialize

    MPI_Status msg_status;
    ByteMessageType const msg_type{msg->size()};
    RAPIDSMPF_MPI(MPI_Mrecv(
        msg->data(), msg_type.count(), msg_type.type(), &matched_msg, &msg_status
    ));
    RAPIDSMPF_MPI(MPI_Get_elements_x(&msg_status, msg_type.type(), &size));
    RAPIDSMPF_EXPECTS(
        safe_cast<std::size_t>(size) == msg->size(),
        "incorrect size of the MPI_Recv message"
    );
    return msg;
}

std::pair<std::vector<std::unique_ptr<Communicator::Future>>, std::vector<std::size_t>>
MPI::test_some(std::vector<std::unique_ptr<Communicator::Future>>& future_vector) {
    throw_if_aborted();
    if (future_vector.empty()) {
        return {};
    }
    std::vector<MPI_Request> reqs;
    reqs.reserve(future_vector.size());
    for (auto const& future : future_vector) {
        auto mpi_future = dynamic_cast<Future const*>(future.get());
        RAPIDSMPF_EXPECTS(mpi_future != nullptr, "future isn't a MPI::Future");
        reqs.push_back(mpi_future->req_);
    }

    // Get completed requests as indices into `future_vector` (and `reqs`).
    std::vector<int> indices(reqs.size());
    int num_completed{0};
    RAPIDSMPF_MPI(MPI_Testsome(
        reqs.size(), reqs.data(), &num_completed, indices.data(), MPI_STATUSES_IGNORE
    ));
    // MPI_Testsome() works on copies, update the requests of the futures.
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        static_cast<Future*>(future_vector[i].get())->req_ = reqs[i];
    }
    RAPIDSMPF_EXPECTS(
        num_completed != MPI_UNDEFINED, "Expected at least one active handle."
    );
    if (num_completed == 0) {
        return {};
    }
    std::vector<std::unique_ptr<Communicator::Future>> completed;
    completed.reserve(safe_cast<std::size_t>(num_completed));
    std::ranges::transform(
        indices.begin(),
        indices.begin() + num_completed,
        std::back_inserter(completed),
        [&](std::size_t i) { return std::move(future_vector[i]); }
    );
    std::erase(future_vector, nullptr);
    return {
        std::move(completed),
        std::vector<std::size_t>(indices.begin(), indices.begin() + num_completed)
    };
}

std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>> MPI::test_some(
    std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>>& future_map
) {
    throw_if_aborted();
    if (future_map.empty()) {
        return {};
    }
    std::vector<MPI_Request> reqs;
    std::vector<std::size_t> key_reqs;
    reqs.reserve(future_map.size());
    key_reqs.reserve(future_map.size());
    for (auto const& [key, future] : future_map) {
        auto mpi_future = dynamic_cast<Future const*>(future.get());
        RAPIDSMPF_EXPECTS(mpi_future != nullptr, "future isn't a MPI::Future");
        reqs.push_back(mpi_future->req_);
        key_reqs.push_back(key);
    }

    // Get completed requests as indices into `key_reqs` (and `reqs`).
    std::vector<int> indices(reqs.size());
    int num_completed{0};
    RAPIDSMPF_MPI(MPI_Testsome(
        safe_cast<int>(reqs.size()),
        reqs.data(),
        &num_completed,
        indices.data(),
        MPI_STATUSES_IGNORE
    ));
    // MPI_Testsome() works on copies, update the requests of the futures.
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        static_cast<Future*>(future_map.at(key_reqs[i]).get())->req_ = reqs[i];
    }
    RAPIDSMPF_EXPECTS(
        num_completed != MPI_UNDEFINED, "Expected at least one active handle."
    );
    std::unordered_map<std::size_t, std::unique_ptr<Communicator::Future>> completed;
    for (std::size_t i = 0; i < safe_cast<std::size_t>(num_completed); ++i) {
        completed.insert(
            future_map.extract(key_reqs[safe_cast<std::size_t>(indices[i])])
        );
    }
    return completed;
}

bool MPI::test(std::unique_ptr<Communicator::Future>& future) {
    throw_if_aborted();
    auto mpi_future = dynamic_cast<Future*>(future.get());
    RAPIDSMPF_EXPECTS(mpi_future != nullptr, "future isn't a MPI::Future");
    int flag{0};
    RAPIDSMPF_MPI(MPI_Test(&mpi_future->req_, &flag, MPI_STATUS_IGNORE));
    return flag != 0;
}

std::vector<std::unique_ptr<Buffer>> MPI::wait_all(
    std::vector<std::unique_ptr<Communicator::Future>>&& futures
) {
    std::vector<MPI_Request> reqs;
    reqs.reserve(futures.size());
    for (auto const& future : futures) {
        auto mpi_future = dynamic_cast<Future const*>(future.get());
        RAPIDSMPF_EXPECTS(mpi_future != nullptr, "future isn't a MPI::Future");
        reqs.push_back(mpi_future->req_);
    }
    // Test rather than wait, to fail instead of blocking forever once aborted, which,
    // like `MPI_Waitall()` in many MPI implementations, keeps a CPU core busy. Throwing
    // leaves the requests of the futures valid: `MPI_Testall()` only modifies the
    // requests, completing and freeing them, once all of them completed, which ends
    // the loop.
    for (int done{0}; !done;) {
        throw_if_aborted();
        RAPIDSMPF_MPI(MPI_Testall(
            static_cast<int>(reqs.size()), reqs.data(), &done, MPI_STATUSES_IGNORE
        ));
        if (!done) {
            std::this_thread::yield();
        }
    }
    // MPI_Testall() works on copies, update the requests of the futures.
    for (std::size_t i = 0; i < reqs.size(); ++i) {
        static_cast<Future*>(futures[i].get())->req_ = reqs[i];
    }
    std::vector<std::unique_ptr<Buffer>> result;
    result.reserve(reqs.size());
    for (auto&& future : futures) {
        result.push_back(release_data(std::move(future)));
    }
    return result;
}

std::unique_ptr<Buffer> MPI::wait(std::unique_ptr<Communicator::Future> future) {
    auto mpi_future = dynamic_cast<Future*>(future.get());
    RAPIDSMPF_EXPECTS(mpi_future != nullptr, "future isn't a MPI::Future");
    // Test rather than wait, to fail instead of blocking forever once aborted. Like
    // `MPI_Wait()` in many MPI implementations, this keeps a CPU core busy.
    for (int done{0}; !done;) {
        throw_if_aborted();
        RAPIDSMPF_MPI(MPI_Test(&mpi_future->req_, &done, MPI_STATUS_IGNORE));
        if (!done) {
            std::this_thread::yield();
        }
    }
    mpi_future->data_buffer_->unlock();
    return std::move(mpi_future->data_buffer_);
}

std::unique_ptr<Buffer> MPI::release_data(std::unique_ptr<Communicator::Future> future) {
    auto mpi_future = dynamic_cast<Future*>(future.get());
    RAPIDSMPF_EXPECTS(mpi_future != nullptr, "future isn't a MPI::Future");
    // Its buffer may still be accessed until the completion was observed, e.g., by
    // `test()`, which sets the request to MPI_REQUEST_NULL.
    RAPIDSMPF_EXPECTS(
        mpi_future->req_ == MPI_REQUEST_NULL,
        "the communication of the future has not completed",
        std::logic_error
    );
    RAPIDSMPF_EXPECTS(
        mpi_future->data_buffer_ != nullptr, "future has no data", std::invalid_argument
    );
    mpi_future->data_buffer_->unlock();
    return std::move(mpi_future->data_buffer_);
}

std::unique_ptr<std::vector<std::uint8_t>> MPI::release_sync_host_data(
    std::unique_ptr<Communicator::Future> future
) {
    auto mpi_future = dynamic_cast<Future*>(future.get());
    RAPIDSMPF_EXPECTS(mpi_future != nullptr, "future isn't a MPI::Future");
    RAPIDSMPF_EXPECTS(
        mpi_future->req_ == MPI_REQUEST_NULL,
        "the communication of the future has not completed",
        std::logic_error
    );
    RAPIDSMPF_EXPECTS(
        mpi_future->synced_host_data_ != nullptr,
        "future has no synced host data",
        std::invalid_argument
    );
    return std::move(mpi_future->synced_host_data_);
}

std::string MPI::str() const {
    int version, subversion;
    RAPIDSMPF_MPI(MPI_Get_version(&version, &subversion));

    std::stringstream ss;
    ss << "MPI(rank=" << rank_ << ", nranks: " << nranks_ << ", mpi-version=" << version
       << "." << subversion << ")";
    return ss.str();
}
}  // namespace rapidsmpf
