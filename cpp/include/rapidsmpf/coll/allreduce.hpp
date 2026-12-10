/**
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <utility>

#include <cuda/stream>

#ifdef __CUDACC__
#include <thrust/execution_policy.h>
#include <thrust/transform.h>
#endif

#include <rapidsmpf/communicator/communicator.hpp>
#include <rapidsmpf/error.hpp>
#include <rapidsmpf/memory/buffer.hpp>
#include <rapidsmpf/progress_thread.hpp>
#include <rapidsmpf/statistics.hpp>

namespace rapidsmpf::coll {

/**
 * @brief Type alias for the reduction function signature.
 *
 * A reduction function is a binary operator `left \oplus right`. The function
 * implementing the operation must update `right` in place. That is, the result of calling
 * the reduction should be as if we do `right <- left \oplus right`.
 *
 * @note Both buffers are guaranteed to be on the same stream when the function is
 * called by `AllReduce`.
 */
using ReduceOperator = std::function<void(Buffer const* left, Buffer* right)>;

/**
 * @brief AllReduce collective.
 *
 * The implementation uses a butterfly recursive doubling scheme for message exchange,
 * using no extra memory and `O(log P)` rounds for `P` ranks.
 *
 * The actual reduction is implemented via a type-erased `ReduceOperator` that is supplied
 * at construction time. Helper factories such as `detail::make_host_reduce_operator` or
 * `detail::make_device_reduce_operator` can be used to build range-based reductions over
 * contiguous arrays.
 *
 * @note No internal allocations are made. The memory types and sizes of the two provided
 * buffers must match, and the provided reduction operator must be valid for the memory
 * type of the buffers.
 *
 * @note The reduction is safe to use with both non-associative and non-commutative
 * reduction operations in the sense that all participating ranks are guaranteed to
 * receive the same answer even if the operator is not associative or commutative.
 *
 * @note It is safe to reuse the `op_id` passed to the `AllReduce` construction locally as
 * soon as `wait_and_extract` is complete, unless it rethrew an error because the
 * allreduce failed. After a failure, the `op_id` must not be reused on the communicator,
 * since messages of the failed allreduce may still arrive. If communication was still in
 * flight, destroying the allreduce also aborts the communicator (see
 * `Communicator::is_aborted()`), which must then be replaced to communicate again. A
 * failure before any communication was posted does not abort it. A failure is only
 * reported on the rank where it happened: the other ranks are not notified. Those that
 * need data from this rank block in `wait_and_extract` until its timeout, if one is
 * given, and destroying their unfinished allreduce blocks forever, since it waits for its
 * progress function to finish. Calling `Communicator::abort()` on the failed rank makes
 * the allreduce fail on all ranks instead, which also lets them destroy it.
 *
 * @warning Behaviour of this object is undefined if it is destructed without first
 * ensuring that `wait_and_extract` completes successfully, unless the allreduce failed,
 * see above.
 */
class AllReduce {
  public:
    /**
     * @brief Construct a new AllReduce operation.
     *
     * @param comm The communicator for communication.
     * @param input Local data to contribute to the reduction.
     * @param output Allocated buffer in which to place reduction result. Must be the same
     * size and memory type as `input`. Overwritten with the reduction result (values
     * already in the buffer are ignored).
     * @param op_id Unique operation identifier for this allreduce.
     * @param reduce_operator Type-erased reduction operator to use. See `ReduceOperator`.
     * @param finished_callback Optional callback run once locally when the allreduce
     * is finished and results are ready for extraction, or when it fails, in which case
     * `wait_and_extract()` rethrows the error.
     *
     * @note It is safe to reuse the `op_id` as soon as `wait_and_extract` has completed
     * locally, unless it rethrew an error because the allreduce failed. After a failure,
     * the `op_id` must not be reused on the communicator, since messages of the failed
     * allreduce may still arrive. If communication was still in flight, destroying the
     * allreduce also aborts the communicator (see `Communicator::is_aborted()`), which
     * must then be replaced to communicate again. A failure before any communication was
     * posted does not abort it. A failure is only reported on the rank where it happened:
     * the other ranks are not notified. Those that need data from this rank block in
     * `wait_and_extract` until its timeout, if one is given, and destroying their
     * unfinished allreduce blocks forever, since it waits for its progress function to
     * finish. Calling `Communicator::abort()` on the failed rank makes the allreduce fail
     * on all ranks instead, which also lets them destroy it.
     *
     * @throws std::invalid_argument If the input and output buffers do not match
     * appropriately (same size, same memory type).
     */
    AllReduce(
        std::shared_ptr<Communicator> comm,
        std::unique_ptr<Buffer> input,
        std::unique_ptr<Buffer> output,
        OpID op_id,
        ReduceOperator reduce_operator,
        std::function<void(void)> finished_callback = nullptr
    );

    /**
     * @brief Gets the communicator associated with this AllReduce.
     *
     * @return Shared pointer to communicator.
     */
    [[nodiscard]] std::shared_ptr<Communicator> const& comm() const noexcept {
        return comm_;
    }

    AllReduce(AllReduce const&) = delete;
    AllReduce& operator=(AllReduce const&) = delete;
    AllReduce(AllReduce&&) = delete;
    AllReduce& operator=(AllReduce&&) = delete;

    /**
     * @brief Destructor.
     *
     * @note This operation is logically collective. If an `AllReduce` is locally
     * destructed before `wait_and_extract` is called, there is no guarantee
     * that in-flight communication will be completed.
     */
    ~AllReduce() noexcept;

    /**
     * @brief Check if the allreduce operation has completed.
     *
     * @return True if all data and finish messages from all ranks have been
     * received and locally reduced.
     *
     * @throws Rethrows the exception raised on the progress thread on behalf of this
     * allreduce, if any, so that polling for completion fails instead of spinning
     * forever. Once that happened, every subsequent call rethrows it.
     */
    [[nodiscard]] bool finished() const;

    /**
     * @brief Wait for completion and extract the reduced data.
     *
     * Blocks until the allreduce operation completes and returns the globally reduced
     * result.
     *
     * This method is destructive and can only be called once. The first call extracts the
     * buffers provided to the `AllReduce` constructor. Subsequent calls will throw
     * std::runtime_error because the underlying data has already been consumed.
     *
     * @param timeout Optional maximum duration to wait. Negative values mean
     * no timeout.
     * @return A pair of the two `Buffer`s passed to the constructor. The first `Buffer`
     * contains an implementation-defined value, the second `Buffer` contains the
     * final reduced result.
     *
     * @note The streams of the Buffers may change in an implementation-defined way while
     * owned by the `AllReduce` object, if you need to launch new stream-ordered work on a
     * `Buffer` you obtain from this function, you _must_ obtain the correct stream from
     * the `Buffer` itself.
     *
     * @warning There may be outstanding stream-ordered work _reading_ from the first
     * `Buffer` when this function returns (not tracked by the buffer's
     * `Buffer::latest_write_event()`). If you want to pass it to a non-stream-ordered API
     * that writes to the buffer you _must_ synchronise its stream first.
     *
     * @throws std::runtime_error If the timeout is reached or if this method is
     * called more than once.
     * @throws Rethrows the exception raised on the progress thread on behalf of this
     * allreduce, if any. Once that happened, every subsequent call rethrows it.
     */
    [[nodiscard]] std::pair<std::unique_ptr<Buffer>, std::unique_ptr<Buffer>>
    wait_and_extract(std::chrono::milliseconds timeout = std::chrono::milliseconds{-1});

    /**
     * @brief Check if reduced results are ready for extraction.
     *
     * This returns true once the underlying allgather has completed and, if
     * `wait_and_extract` has not yet been called, indicates that calling it
     * would not block.
     *
     * @return True if the allreduce operation has completed and results are ready for
     * extraction, false otherwise.
     *
     * @throws Rethrows the exception raised on the progress thread on behalf of this
     * allreduce, if any, so that polling for completion fails instead of spinning
     * forever. Once that happened, every subsequent call rethrows it.
     */
    [[nodiscard]] bool is_ready() const;

  private:
    enum class Phase : uint8_t {
        StartPreRemainder,
        CompletePreRemainder,
        StartButterfly,
        CompleteButterfly,
        StartPostRemainder,
        CompletePostRemainder,
        Done,
        ResultAvailable
    };

    /// @brief Progress the non-blocking allreduce state machine.
    [[nodiscard]] ProgressThread::ProgressState event_loop();

    std::shared_ptr<Communicator> comm_{};
    ReduceOperator reduce_operator_;  ///< Reduction operator
    std::unique_ptr<Buffer> in_buffer_{};
    std::unique_ptr<Buffer> out_buffer_{};
    OpID op_id_{};
    std::atomic<Phase> phase_{Phase::StartPreRemainder};
    std::atomic<bool> active_{true};
    std::function<void()>
        finished_callback_;  ///< Callback invoked when allreduce completes

    mutable std::mutex mutex_;  ///< Mutex for synchronization
    mutable std::condition_variable cv_;  ///< Condition variable for waiting
    std::exception_ptr error_{};  ///< Progress error, guarded by `mutex_`.
    /// @brief Set once the progress error was reported and the finished callback
    /// returned, see `detail::report_progress_error()`. Nothing checks it, since an
    /// `AllReduce` has no insertions after construction.
    std::atomic<bool> failed_{false};

    Rank logical_rank_{-1};
    Rank nearest_pow2_{0};
    Rank non_pow2_remainder_{0};
    Rank stage_mask_{1};
    Rank stage_partner_{-1};

    ProgressThread::FunctionID function_id_{};  ///< Progress thread function id

    std::unique_ptr<Communicator::Future> send_future_{};
    std::unique_ptr<Communicator::Future> recv_future_{};
};

namespace detail {

/**
 * @brief Host-side range-based reduction operator.
 *
 * This operator applies a binary operation to entire ranges using std::ranges::transform.
 *
 * @tparam T The element type.
 * @tparam Op The binary operation type (e.g., std::plus<T>).
 */
template <typename T, typename Op>
struct HostOp {
    Op op;  ///< The binary reduction operator.

    /**
     * @brief Apply the reduction operator to the packed data ranges.
     *
     * @param left The left Buffer that will be combined.
     * @param right The right Buffer updated with the left operand.
     */
    void operator()(Buffer const* left, Buffer* right) {
        auto const left_nbytes = left->size;
        RAPIDSMPF_EXPECTS(
            left_nbytes % sizeof(T) == 0,
            "HostOp buffer size must be a multiple of sizeof(T)"
        );

        auto const count = left_nbytes / sizeof(T);
        if (count == 0) {
            return;
        }

        RAPIDSMPF_EXPECTS(
            left->mem_type() == MemoryType::HOST && right->mem_type() == MemoryType::HOST,
            "HostOp expects host memory"
        );

        auto* left_bytes = left->data();
        auto* right_bytes = right->exclusive_data_access();

        std::span<T const> left_span{reinterpret_cast<T const*>(left_bytes), count};
        std::span<T> right_span{reinterpret_cast<T*>(right_bytes), count};

        std::ranges::transform(left_span, right_span, right_span.begin(), op);
        right->unlock();
    }
};

/**
 * @brief Device-side range-based reduction operator.
 *
 * This operator applies a binary operation to entire ranges using thrust::transform.
 *
 * @tparam T The element type.
 * @tparam Op The binary operation type (e.g., cuda::std::plus<T>).
 *
 * @note This struct requires CUDA compilation (__CUDACC__) to be instantiated.
 *       The implementation uses thrust::transform which requires CUDA support.
 */
template <typename T, typename Op>
struct DeviceOp {
    Op op;  ///< The binary reduction operator.

    /**
     * @brief Apply the reduction operator to the packed data ranges.
     *
     * @param left The left Buffer that will be combined.
     * @param right The right Buffer updated with the left operand.
     */
    void operator()(Buffer const* left, Buffer* right) {
#ifdef __CUDACC__
        auto const left_nbytes = left->size;
        RAPIDSMPF_EXPECTS(
            left_nbytes % sizeof(T) == 0,
            "DeviceOp buffer size must be a multiple of sizeof(T)"
        );

        auto const count = left_nbytes / sizeof(T);
        if (count == 0) {
            return;
        }

        RAPIDSMPF_EXPECTS(
            left->mem_type() == MemoryType::DEVICE
                && right->mem_type() == MemoryType::DEVICE,
            "DeviceOp expects device memory"
        );
        // Both buffers are guaranteed to be on the same stream by the AllReduce ctor.
        right->write_access([&](std::byte* right_bytes, cuda::stream_ref stream) {
            auto const* left_bytes = reinterpret_cast<std::byte const*>(left->data());

            T* right_ptr = reinterpret_cast<T*>(right_bytes);
            T const* left_ptr = reinterpret_cast<T const*>(left_bytes);

            thrust::transform(
                thrust::cuda::par_nosync.on(stream.get()),
                left_ptr,
                left_ptr + count,
                right_ptr,
                right_ptr,
                op
            );
        });
#else
        // This should never be reached if DeviceOp is only instantiated with CUDA
        std::ignore = left;
        std::ignore = right;
        RAPIDSMPF_FAIL(
            "DeviceOp::operator() called but CUDA compilation (__CUDACC__) "
            "was not available. DeviceOp requires CUDA/thrust support.",
            std::runtime_error
        );
#endif
    }
};

/**
 * @brief Create a host-based reduction operator from a typed binary operation.
 *
 * @tparam T The element type.
 * @tparam Op The binary operation type.
 * @param op The binary operation (e.g., std::plus<T>{}).
 * @return A ReduceOperator wrapping the HostOp.
 */
template <typename T, typename Op>
    requires std::invocable<Op, T const&, T const&>
ReduceOperator make_host_reduce_operator(Op op) {
    return HostOp<T, Op>{std::move(op)};
}

/**
 * @brief Create a device-based reduction operator from a typed binary operation.
 *
 * @tparam T The element type.
 * @tparam Op The binary operation type.
 * @param op The binary operation (e.g., cuda::std::plus<T>{}).
 * @return A ReduceOperator wrapping the DeviceOp.
 *
 * @note This function requires CUDA compilation (__CUDACC__ defined) to be used.
 * Attempting to use it without CUDA will result in a compilation error.
 */
template <typename T, typename Op>
    requires std::invocable<Op, T const&, T const&>
ReduceOperator make_device_reduce_operator(Op op) {
#ifdef __CUDACC__
    return DeviceOp<T, Op>{std::move(op)};
#else
    std::ignore = op;

    RAPIDSMPF_FAIL(
        "make_device_reduce_operator was called from code that was not compiled "
        "with NVCC (__CUDACC__ is not defined).",
        std::runtime_error
    );
#endif
}

}  // namespace detail

}  // namespace rapidsmpf::coll
