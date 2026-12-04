# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cpython.object cimport PyObject
from cpython.ref cimport Py_INCREF
from cython.operator cimport dereference as deref
from libcpp cimport bool
from libcpp.memory cimport shared_ptr
from libcpp.utility cimport move

from rapidsmpf.owning_wrapper cimport cpp_OwningWrapper
from rapidsmpf.streaming._detail.libcoro_spawn_task cimport cpp_set_py_future
from rapidsmpf.streaming.chunks.utils cimport py_deleter
from rapidsmpf.streaming.core.context cimport Context, cpp_Context
from rapidsmpf.streaming.core.message cimport Message, cpp_Message
from rapidsmpf.memory.buffer import MemoryType
from rapidsmpf.memory.buffer cimport MemoryType as cpp_MemoryType
from rapidsmpf.memory.reservation_events cimport (cpp_ReservationContext,
                                                  unwrap_reservation_context)
import asyncio

from rapidsmpf.streaming.core.cancellation import await_cpp_future


cdef extern from * nogil:
    """
    namespace {
    coro::task<void> channel_drain_task(
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        std::shared_ptr<rapidsmpf::streaming::Context> ctx
    ) {
        co_await channel->drain(ctx->executor());
    }

    void cpp_channel_drain(
        std::shared_ptr<rapidsmpf::streaming::Context> ctx,
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        void (*cpp_set_py_future)(void*, const char *),
        rapidsmpf::OwningWrapper py_future
    ) {
        RAPIDSMPF_EXPECTS(
            ctx->executor()->spawn_detached(
                cython_libcoro_task_wrapper(
                    cpp_set_py_future,
                    std::move(py_future),
                    channel_drain_task(std::move(channel), ctx)
                )
            ),
            "libcoro's spawn_detached() failed to spawn task"
        );
    }
    }  // namespace
    """
    void cpp_channel_drain(
        shared_ptr[cpp_Context] ctx,
        shared_ptr[cpp_Channel] channel,
        void (*cpp_set_py_future)(void*, const char *),
        cpp_OwningWrapper py_future
    )


cdef extern from * nogil:
    """
    namespace {
    coro::task<void> channel_drain_metadata_task(
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        std::shared_ptr<rapidsmpf::streaming::Context> ctx
    ) {
        co_await channel->drain_metadata(ctx->executor());
    }

    void cpp_channel_drain_metadata(
        std::shared_ptr<rapidsmpf::streaming::Context> ctx,
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        void (*cpp_set_py_future)(void*, const char *),
        rapidsmpf::OwningWrapper py_future
    ) {
        RAPIDSMPF_EXPECTS(
            ctx->executor()->spawn_detached(
                cython_libcoro_task_wrapper(
                    cpp_set_py_future,
                    std::move(py_future),
                    channel_drain_metadata_task(std::move(channel), ctx)
                )
            ),
            "could not spawn task on thread pool"
        );
    }
    }  // namespace
    """
    void cpp_channel_drain_metadata(
        shared_ptr[cpp_Context] ctx,
        shared_ptr[cpp_Channel] channel,
        void (*cpp_set_py_future)(void*, const char *),
        cpp_OwningWrapper py_future
    )


cdef extern from * nogil:
    """
    namespace {
    coro::task<void> channel_shutdown_task(
        std::shared_ptr<rapidsmpf::streaming::Channel> channel
    ) {
        co_await channel->shutdown();
    }

    void cpp_channel_shutdown(
        std::shared_ptr<rapidsmpf::streaming::Context> ctx,
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        void (*cpp_set_py_future)(void*, const char *),
        rapidsmpf::OwningWrapper py_future
    ) {
        RAPIDSMPF_EXPECTS(
            ctx->executor()->spawn_detached(
                cython_libcoro_task_wrapper(
                    cpp_set_py_future,
                    std::move(py_future),
                    channel_shutdown_task(std::move(channel))
                )
            ),
            "libcoro's spawn_detached() failed to spawn task"
        );
    }
    }  // namespace
    """
    void cpp_channel_shutdown(
        shared_ptr[cpp_Context] ctx,
        shared_ptr[cpp_Channel] channel,
        void (*cpp_set_py_future)(void*, const char *),
        cpp_OwningWrapper py_future
    )


cdef extern from * nogil:
    """
    namespace {
    coro::task<void> channel_shutdown_metadata_task(
        std::shared_ptr<rapidsmpf::streaming::Channel> channel
    ) {
        co_await channel->shutdown_metadata();
    }

    void cpp_channel_shutdown_metadata(
        std::shared_ptr<rapidsmpf::streaming::Context> ctx,
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        void (*cpp_set_py_future)(void*, const char *),
        rapidsmpf::OwningWrapper py_future
    ) {
        RAPIDSMPF_EXPECTS(
            ctx->executor()->spawn_detached(
                cython_libcoro_task_wrapper(
                    cpp_set_py_future,
                    std::move(py_future),
                    channel_shutdown_metadata_task(std::move(channel))
                )
            ),
            "could not spawn task on thread pool"
        );
    }
    }  // namespace
    """
    void cpp_channel_shutdown_metadata(
        shared_ptr[cpp_Context] ctx,
        shared_ptr[cpp_Channel] channel,
        void (*cpp_set_py_future)(void*, const char *),
        cpp_OwningWrapper py_future
    )


cdef extern from * nogil:
    """
    namespace {
    coro::task<void> channel_send_task(
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        rapidsmpf::streaming::Message msg,
        rapidsmpf::ReservationContext reservation_context,
        std::shared_ptr<bool> sent_output
    ) {
        *sent_output = co_await channel->send(std::move(msg), reservation_context);
    }

    std::shared_ptr<bool> cpp_channel_send(
        std::shared_ptr<rapidsmpf::streaming::Context> ctx,
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        rapidsmpf::streaming::Message msg,
        rapidsmpf::ReservationContext reservation_context,
        void (*cpp_set_py_future)(void*, const char *),
        rapidsmpf::OwningWrapper py_future
    ) {
        auto sent_output = std::make_shared<bool>(false);
        RAPIDSMPF_EXPECTS(
            ctx->executor()->spawn_detached(
                cython_libcoro_task_wrapper(
                    cpp_set_py_future,
                    std::move(py_future),
                    channel_send_task(
                        std::move(channel),
                        std::move(msg),
                        reservation_context,
                        sent_output
                    )
                )
            ),
            "libcoro's spawn_detached() failed to spawn task"
        );
        return sent_output;
    }
    }  // namespace
    """
    shared_ptr[bool] cpp_channel_send(
        shared_ptr[cpp_Context] ctx,
        shared_ptr[cpp_Channel] channel,
        cpp_Message msg,
        cpp_ReservationContext reservation_context,
        void (*cpp_set_py_future)(void*, const char *),
        cpp_OwningWrapper py_future
    )


cdef extern from * nogil:
    """
    namespace {
    coro::task<void> channel_send_metadata_task(
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        rapidsmpf::streaming::Message msg,
        std::shared_ptr<bool> sent_output
    ) {
        *sent_output = co_await channel->send_metadata(std::move(msg));
    }

    std::shared_ptr<bool> cpp_channel_send_metadata(
        std::shared_ptr<rapidsmpf::streaming::Context> ctx,
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        rapidsmpf::streaming::Message msg,
        void (*cpp_set_py_future)(void*, const char *),
        rapidsmpf::OwningWrapper py_future
    ) {
        auto sent_output = std::make_shared<bool>(false);
        RAPIDSMPF_EXPECTS(
            ctx->executor()->spawn_detached(
                cython_libcoro_task_wrapper(
                    cpp_set_py_future,
                    std::move(py_future),
                    channel_send_metadata_task(
                        std::move(channel),
                        std::move(msg),
                        sent_output
                    )
                )
            ),
            "could not spawn task on thread pool"
        );
        return sent_output;
    }
    }  // namespace
    """
    shared_ptr[bool] cpp_channel_send_metadata(
        shared_ptr[cpp_Context] ctx,
        shared_ptr[cpp_Channel] channel,
        cpp_Message msg,
        void (*cpp_set_py_future)(void*, const char *),
        cpp_OwningWrapper py_future
    )


cdef extern from * nogil:
    """
    namespace {
    coro::task<void> channel_recv_task(
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        std::shared_ptr<rapidsmpf::streaming::Message> msg_output
    ) {
        *msg_output = co_await channel->receive();
    }

    std::shared_ptr<rapidsmpf::streaming::Message> cpp_channel_recv(
        std::shared_ptr<rapidsmpf::streaming::Context> ctx,
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        void (*cpp_set_py_future)(void*, const char *),
        rapidsmpf::OwningWrapper py_future
    ) {
        auto msg_output = std::make_shared<rapidsmpf::streaming::Message>();
        RAPIDSMPF_EXPECTS(
            ctx->executor()->spawn_detached(
                cython_libcoro_task_wrapper(
                    cpp_set_py_future,
                    std::move(py_future),
                    channel_recv_task(
                        std::move(channel),
                        msg_output
                    )
                )
            ),
            "libcoro's spawn_detached() failed to spawn task"
        );
        return msg_output;
    }
    }  // namespace
    """
    shared_ptr[cpp_Message] cpp_channel_recv(
        shared_ptr[cpp_Context] ctx,
        shared_ptr[cpp_Channel] channel,
        void (*cpp_set_py_future)(void*, const char *),
        cpp_OwningWrapper py_future
    )


cdef extern from * nogil:
    """
    namespace {
    coro::task<void> channel_recv_metadata_task(
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        std::shared_ptr<rapidsmpf::streaming::Message> msg_output
    ) {
        *msg_output = co_await channel->receive_metadata();
    }

    std::shared_ptr<rapidsmpf::streaming::Message> cpp_channel_recv_metadata(
        std::shared_ptr<rapidsmpf::streaming::Context> ctx,
        std::shared_ptr<rapidsmpf::streaming::Channel> channel,
        void (*cpp_set_py_future)(void*, const char *),
        rapidsmpf::OwningWrapper py_future
    ) {
        auto msg_output = std::make_shared<rapidsmpf::streaming::Message>();
        RAPIDSMPF_EXPECTS(
            ctx->executor()->spawn_detached(
                cython_libcoro_task_wrapper(
                    cpp_set_py_future,
                    std::move(py_future),
                    channel_recv_metadata_task(
                        std::move(channel),
                        msg_output
                    )
                )
            ),
            "could not spawn task on thread pool"
        );
        return msg_output;
    }
    }  // namespace
    """
    shared_ptr[cpp_Message] cpp_channel_recv_metadata(
        shared_ptr[cpp_Context] ctx,
        shared_ptr[cpp_Channel] channel,
        void (*cpp_set_py_future)(void*, const char *),
        cpp_OwningWrapper py_future
    )


cdef class ChannelMetrics:
    """
    Metrics for a channel.

    Note
    ----
    Byte counts for message volume rely on the message having an accurate
    content description.
    """
    @staticmethod
    cdef from_handle(cpp_ChannelMetricsSnapshot metrics):
        cdef ChannelMetrics self = ChannelMetrics.__new__(ChannelMetrics)
        self._handle = move(metrics)
        return self

    @property
    def message_count(self):
        """The number of messages pushed into the channel."""
        return self._handle.message_count

    @property
    def spillable_count(self):
        """The number of spillable messages pushed into the channel."""
        return self._handle.spillable_count

    @property
    def send_bytes(self):
        """The total byte count of sent messages, stratified by memory type."""
        return {
            t: cpp_metrics_send_bytes(self._handle, <cpp_MemoryType>(t))
            for t in MemoryType
        }

    @property
    def recv_bytes(self):
        """The total byte count of received messages, stratified by memory type."""
        return {
            t: cpp_metrics_recv_bytes(self._handle, <cpp_MemoryType>(t))
            for t in MemoryType
        }


cdef class Channel:
    """
    A coroutine-based, bounded channel for asynchronously sending and
    receiving `Message` objects.

    Messages from a single sender are received in the order they were sent,
    each at most once.

    Notes
    -----
    Every channel must eventually be drained (``drain``) or shut down
    (``shutdown``). Until then, a ``recv`` on an empty channel waits
    indefinitely (it never returns an empty message). ``drain`` stops new sends
    and waits until every message in the channel has been received. After
    ``shutdown``, messages sent but not yet received are never delivered and
    are discarded no later than when the channel is destroyed.

    There is no implied ordering between metadata messages (``send_metadata``)
    and ordinary messages.
    """
    def __init__(self):
        raise ValueError(
            "Do not create a channel directly, use `Context.create_channel()`"
        )

    @staticmethod
    cdef from_handle(shared_ptr[cpp_Channel] ch):
        cdef Channel self = Channel.__new__(Channel)
        self._handle = ch
        return self

    def __dealloc__(self):
        with nogil:
            self._handle.reset()

    @classmethod
    def __class_getitem__(cls, args):
        return cls

    def metrics(self):
        """
        A snapshot of metrics for this channel.

        Returns
        -------
        ChannelMetrics
            A point in time snapshot of the metrics in the channel.
        """
        return ChannelMetrics.from_handle(deref(self._handle).metrics())

    async def drain(self, Context ctx not None):
        """
        Drain pending messages and then shut down the channel.

        Parameters
        ----------
        ctx
            The current streaming context.
        """
        ret = asyncio.get_running_loop().create_future()
        Py_INCREF(ret)
        with nogil:
            cpp_channel_drain(
                ctx._handle,
                self._handle,
                cpp_set_py_future,
                move(cpp_OwningWrapper(<void*><PyObject*>ret, py_deleter)),
            )
        await await_cpp_future(ret, on_cancel=lambda: self.shutdown(ctx))

    async def drain_metadata(self, Context ctx not None):
        """
        Drain pending metadata messages and then shut down metadata processing.

        Parameters
        ----------
        ctx
            The current streaming context.
        """
        ret = asyncio.get_running_loop().create_future()
        Py_INCREF(ret)
        with nogil:
            cpp_channel_drain_metadata(
                ctx._handle,
                self._handle,
                cpp_set_py_future,
                move(cpp_OwningWrapper(<void*><PyObject*>ret, py_deleter)),
            )
        await await_cpp_future(ret, on_cancel=lambda: self.shutdown_metadata(ctx))

    async def shutdown(self, Context ctx not None):
        """
        Immediately shut down the channel.

        Completes when the shutdown has been processed.

        Parameters
        ----------
        ctx
            The current streaming context.

        Notes
        -----
        Pending and future ``send`` operations return ``False``, and pending and
        future ``recv`` operations return ``None``. A pending ``send`` that returns
        ``False`` may still have delivered its message, see ``send``.
        Messages sent but not yet received are never delivered and are
        discarded no later than when the channel is destroyed.
        """
        ret = asyncio.get_running_loop().create_future()
        Py_INCREF(ret)
        with nogil:
            cpp_channel_shutdown(
                ctx._handle,
                self._handle,
                cpp_set_py_future,
                move(cpp_OwningWrapper(<void*><PyObject*>ret, py_deleter)),
            )
        await await_cpp_future(ret)

    async def shutdown_metadata(self, Context ctx not None):
        """
        Immediately shut down metadata handling.

        Completes when the shutdown has been processed.

        Parameters
        ----------
        ctx
            The current streaming context.

        Notes
        -----
        Pending and future ``send_metadata`` operations return ``False``, and
        pending and future ``recv_metadata`` operations return ``None``.
        """
        ret = asyncio.get_running_loop().create_future()
        Py_INCREF(ret)
        with nogil:
            cpp_channel_shutdown_metadata(
                ctx._handle,
                self._handle,
                cpp_set_py_future,
                move(cpp_OwningWrapper(<void*><PyObject*>ret, py_deleter)),
            )
        await await_cpp_future(ret)

    async def send(self, Context ctx, Message msg not None, reservation_context=None):
        """
        Send a message into the channel.

        Parameters
        ----------
        ctx
            The current streaming context.
        msg
            Message to move into the channel.
        reservation_context
            Optional telemetry attribution of the message while the channel holds
            it. Reservations made to spill the message carry it, and it is
            reported as the owner of the message's spills. If None, the default
            context of the context's spillable messages is used.

        Returns
        -------
        ``True`` if the message was put into the channel, or ``False`` if the
        channel is shut down or draining. On ``False``, the caller should stop
        sending. A message whose ``send`` returns ``False`` may still be received,
        if the channel was shut down or drained while the ``send`` completed.

        Warnings
        --------
        ``msg`` is released and left empty after this call.
        """
        cdef cpp_ReservationContext c_reservation_context = (
            unwrap_reservation_context(reservation_context)
        )
        ret = asyncio.get_running_loop().create_future()
        Py_INCREF(ret)
        cdef shared_ptr[bool] c_sent
        with nogil:
            c_sent = cpp_channel_send(
                ctx._handle,
                self._handle,
                move(msg._handle),
                c_reservation_context,
                cpp_set_py_future,
                move(cpp_OwningWrapper(<void*><PyObject*>ret, py_deleter)),
            )
        await await_cpp_future(ret, on_cancel=lambda: self.shutdown(ctx))
        return deref(c_sent)

    async def send_metadata(self, Context ctx, Message msg not None):
        """
        Send a metadata message into the channel.

        Parameters
        ----------
        ctx
            The current streaming context.
        msg
            Metadata message to move into the channel.

        Returns
        -------
        ``True`` if the message was put into the metadata channel, or ``False``
        if the metadata channel is shut down or draining, in which case the
        message was not put into it.

        Warnings
        --------
        ``msg`` is released and left empty after this call.
        """
        ret = asyncio.get_running_loop().create_future()
        Py_INCREF(ret)
        cdef shared_ptr[bool] c_sent
        with nogil:
            c_sent = cpp_channel_send_metadata(
                ctx._handle,
                self._handle,
                move(msg._handle),
                cpp_set_py_future,
                move(cpp_OwningWrapper(<void*><PyObject*>ret, py_deleter)),
            )
        await await_cpp_future(ret, on_cancel=lambda: self.shutdown_metadata(ctx))
        return deref(c_sent)

    async def recv(self, Context ctx not None):
        """
        Receive the next message from the channel.

        Parameters
        ----------
        ctx
            The current streaming context.

        Returns
        -------
        A `Message` if a message is available, otherwise ``None`` if the channel is
        shut down and empty.
        """
        ret = asyncio.get_running_loop().create_future()
        Py_INCREF(ret)
        cdef shared_ptr[cpp_Message] c_msg
        with nogil:
            c_msg = cpp_channel_recv(
                ctx._handle,
                self._handle,
                cpp_set_py_future,
                move(cpp_OwningWrapper(<void*><PyObject*>ret, py_deleter))
            )
        await await_cpp_future(ret, on_cancel=lambda: self.shutdown(ctx))
        if deref(c_msg).empty():
            return None
        return Message.from_handle(move(deref(c_msg)))

    async def recv_metadata(self, Context ctx not None):
        """
        Receive the next metadata message from the channel.

        Parameters
        ----------
        ctx
            The current streaming context.

        Returns
        -------
        A `Message` if a message is available, otherwise ``None`` if the
        metadata queue is shut down and empty.
        """
        ret = asyncio.get_running_loop().create_future()
        Py_INCREF(ret)
        cdef shared_ptr[cpp_Message] c_msg
        with nogil:
            c_msg = cpp_channel_recv_metadata(
                ctx._handle,
                self._handle,
                cpp_set_py_future,
                move(cpp_OwningWrapper(<void*><PyObject*>ret, py_deleter))
            )
        await await_cpp_future(ret, on_cancel=lambda: self.shutdown_metadata(ctx))
        if deref(c_msg).empty():
            return None
        return Message.from_handle(move(deref(c_msg)))
