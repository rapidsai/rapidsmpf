# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Abstract base class of the streaming collectives."""

import asyncio


cdef class Collective:
    """
    Abstract base class of the streaming collectives.

    :class:`~rapidsmpf.streaming.coll.ShufflerAsync`,
    :class:`~rapidsmpf.streaming.coll.SparseAlltoall` and
    :class:`~rapidsmpf.streaming.coll.AllGather` derive from this class, which
    provides :meth:`aclose`. It cannot be instantiated directly.
    """
    def __cinit__(self, *args, **kwargs):
        if type(self) is Collective:
            raise TypeError(
                "Collective is an abstract base class and cannot be instantiated"
            )

    cdef void _check_open(self) except *:
        if self._closed:
            raise RuntimeError(f"{type(self).__name__} is closed")

    cdef void _mark_finished(self) except *:
        self._check_open()
        self._check_can_finish()
        self._cpp_insert_finished()
        self._finishing = True

    cdef void _check_can_finish(self) except *:
        # Raises if inserting the finish markers is not allowed at this point, e.g.,
        # inside a context. Subclasses override this.
        pass

    cdef void _cpp_insert_finished(self) except *:
        raise NotImplementedError

    cdef void _cpp_spawn_wait(self, object future) except *:
        raise NotImplementedError

    cdef bint _cpp_is_complete(self) noexcept:
        # Whether the collective completed or failed on this rank, so that it may be
        # released. Releasing a running collective terminates the process.
        return False

    cdef void _cpp_release(self) noexcept:
        pass

    async def _wait(self):
        if self._complete is not None and self._complete.done():
            # The future may belong to an event loop that has since been closed.
            self._complete.result()
            return
        loop = asyncio.get_running_loop()
        if self._complete is None or self._complete.get_loop() is not loop:
            # A pending future of another event loop cannot be awaited here, so
            # start a new wait on the running loop.
            future = loop.create_future()
            self._cpp_spawn_wait(future)
            self._complete = future
        # A cancelled waiter must not cancel the shared future.
        await asyncio.shield(self._complete)

    async def _aclose(self, bint raise_if_skipped):
        if self._closed:
            return
        if not self._finishing:
            self._check_can_finish()
            try:
                self._cpp_insert_finished()
            except Exception:
                # If the collective failed, `insert_finished()` raised its error:
                # release it and raise the error, as if it was raised while waiting.
                # Otherwise, e.g., out of memory, it is still running and releasing it
                # would terminate the process: only raise.
                if self._cpp_is_complete():
                    self._cpp_release()
                    self._closed = True
                raise
            self._finishing = True
            self._skipped_insert_finished = True
        try:
            await self._wait()
        except Exception:
            # The collective failed: release it and raise its error. A cancellation is
            # not an `Exception`, it returns while the collective keeps running, and so
            # does an error raised before the collective completed.
            if self._cpp_is_complete():
                self._cpp_release()
                self._closed = True
            raise
        self._cpp_release()
        self._closed = True
        if raise_if_skipped and self._skipped_insert_finished:
            raise RuntimeError("aclose() called before insert_finished()")

    async def aclose(self):
        """
        Wait for the collective to complete on this rank and release it.

        Data that was not extracted is freed. After ``aclose()`` has returned on a
        rank, the ``op_id`` may be reused on that rank. Calling ``aclose()`` again
        has no effect, and every other method raises ``RuntimeError``.

        If ``insert_finished()`` was not called, ``aclose()`` inserts the finish
        markers so that the other ranks can complete, releases the collective and
        then raises ``RuntimeError``.

        ``aclose()`` waits for every rank to insert its finish markers. If another
        rank never does, ``aclose()`` waits forever. Cancelling ``aclose()`` returns
        control while the collective keeps running in the background. Awaiting
        ``aclose()`` again waits for the same completion. Until an ``aclose()`` call
        has returned, the ``op_id`` must not be reused, and after a cancelled
        ``aclose()`` whose collective never completes, the communicator must not be
        used for new collectives.

        If the collective failed, ``aclose()`` releases it and raises its error. The
        ``op_id`` must then not be reused on the communicator, since messages of the
        failed collective may still arrive. If communication was still in flight,
        releasing the collective also aborts the communicator (see
        :attr:`~rapidsmpf.communicator.communicator.Communicator.aborted`).
        A failure is only reported on the rank where it happened: the other
        ranks are not notified, and their ``aclose()`` may then wait forever for
        data from this rank. Calling
        :meth:`~rapidsmpf.communicator.communicator.Communicator.abort` on the
        failed rank makes the collective fail on all ranks instead.

        If inserting the finish markers fails for another reason, e.g., out of
        memory, ``aclose()`` raises that error without releasing the collective,
        which is still running.

        Raises
        ------
        RuntimeError
            If ``insert_finished()`` was not called before ``aclose()``, or if the
            collective failed.
        ValueError
            If called on an :class:`~rapidsmpf.streaming.coll.AllGather` inside its
            ``with`` block.
        """
        await self._aclose(True)
