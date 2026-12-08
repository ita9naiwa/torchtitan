# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reads remote bytes into output tensors through two GPU staging buffers, with
one-sided reads over a ``torch.distributed._transport`` backend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch

# Byte alignment of each part in a staging buffer, so it can be viewed as any dtype.
_ALIGNMENT = 16


class RemoteRead(NamedTuple):
    """A run of remote bytes that fills one output tensor."""

    remote: Any
    """The ``RemoteBuffer`` to read, sliced to the read's bytes."""
    nbytes: int
    row_nbytes: int
    """Bytes in one row: a first-dim slice of the read's output, or the whole read
    for a 0-dim output. The read is split only between rows."""


class _Part(NamedTuple):
    """The bytes of one read that land in one chunk: one remote read into a
    staging buffer, and one copy into its read's output."""

    read: int
    """Index of the read in the reader's list."""
    first_row: int
    """First row of the read's output in this part, so the part fills
    ``out.narrow(0, first_row, num_rows)``."""
    num_rows: int
    offset: int
    """Byte offset in the staging buffer."""
    nbytes: int
    remote: Any
    """The ``RemoteBuffer`` slice holding this part's bytes."""


class _StagingBuffer(NamedTuple):
    tensor: torch.Tensor
    memory: Any
    """``tensor``'s registered memory."""
    copied: torch.Event | None
    """Recorded after the last copy out of the buffer's chunk, or None on CPU,
    where the copies are synchronous."""


class DoubleBufferedReader:
    """Reads a list of remote reads through two registered staging buffers of
    ``buffer_nbytes`` each, and copies each part into its output once it lands.

    The reads are split into chunks that fill a staging buffer, and chunk ``i`` is
    read into buffer ``i % 2``: while chunk ``i`` is copied out of one
    buffer, chunk ``i + 1`` is read into the other. E.g. with 1 GiB buffers, reads
    of 0.5, 2.4 and 0.1 GiB are read in chunks ``[0.5, 0.5] [1] [0.9, 0.1]``::

               +---------+---------+---------+
     RDMA read | c0 -> A | c1 -> B | c2 -> A |
               +---------+---------+---------+---------+
     copy out            | c0 of A | c1 of B | c2 of A |
                         +---------+---------+---------+

    The caller takes the reads in order, a few at a time, one ``read`` call per
    run of reads; a chunk may span two calls, and the read of the next chunk
    stays in flight between calls. The buffers exist only while a pass over the
    reads runs: its first chunk allocates and registers them, and the call that
    takes the last read releases them.

    Args:
        transport: A ``torch.distributed._transport`` transport connected to the
            remote buffers of the reads.
        reads: The reads, in read order.
        buffer_nbytes: Bytes in each staging buffer.
        timeout_s: Seconds to wait for the reads of a chunk of the given size.

    Raises:
        ValueError: if a read's ``row_nbytes`` exceeds ``buffer_nbytes``.
    """

    def __init__(
        self,
        transport: Any,
        reads: Sequence[RemoteRead],
        *,
        buffer_nbytes: int,
        timeout_s: Callable[[int], float],
    ) -> None:
        self._transport = transport
        self._timeout_s = timeout_s
        self._buffer_nbytes = buffer_nbytes
        self._num_reads = len(reads)
        # A chunk is the parts that one batched RDMA read puts into one staging
        # buffer: chunk ``i`` lands in buffer ``i % 2``. Each chunk's parts, in
        # read order.
        self._chunks: list[list[_Part]] = [[]]
        # Bytes of the current chunk in use, each part rounded up to _ALIGNMENT.
        used = 0
        # Walk the reads in order and pack their rows into the current chunk,
        # starting a new chunk once the next row does not fit. A read that does
        # not fit whole is split between rows across chunks.
        for i, read in enumerate(reads):
            # A row is never split, so it must fit in an empty buffer.
            if read.row_nbytes > buffer_nbytes:
                raise ValueError(
                    f"a {read.row_nbytes}-byte row of a read exceeds "
                    f"the {buffer_nbytes}-byte staging buffer"
                )
            num_rows = read.nbytes // read.row_nbytes
            row = 0
            # Place the read's rows from ``row`` on, as many as fit in the current
            # chunk per iteration.
            while row < num_rows:
                # Rows of this read that still fit in the current chunk.
                take = min(num_rows - row, (buffer_nbytes - used) // read.row_nbytes)
                if take == 0:
                    # The current chunk is full: start the next one. Its first
                    # part fits, since a row fits in an empty buffer.
                    self._chunks.append([])
                    used = 0
                    continue
                nbytes = take * read.row_nbytes
                self._chunks[-1].append(
                    _Part(
                        read=i,
                        first_row=row,
                        num_rows=take,
                        offset=used,
                        nbytes=nbytes,
                        remote=read.remote.slice(row * read.row_nbytes, nbytes),
                    )
                )
                # Rounding up may pass buffer_nbytes; the chunk is then full.
                used = min(used + -(-nbytes // _ALIGNMENT) * _ALIGNMENT, buffer_nbytes)
                row += take
        # Only the first chunk can be empty, since every later one starts with a
        # part: it is when no read has any bytes. Drop it, so there is nothing
        # to read and no buffer to allocate.
        if not self._chunks[-1]:
            self._chunks.pop()
        # The read the next ``read`` call starts from, and the next part to copy
        # out, as (chunk, index in the chunk). A chunk lands just before its
        # first part is copied out.
        self._next_read = 0
        self._next_chunk = 0
        self._next_part = 0
        # During a pass: the two staging buffers.
        self._buffers: list[_StagingBuffer] = []
        # During a pass: the in-flight batched read of the next chunk to land.
        self._work: Any = None
        # Set when a read or copy fails; the reader then refuses every call.
        self._failed = False

    def read(self, outputs: Sequence[torch.Tensor]) -> None:
        """Read the next ``len(outputs)`` reads into ``outputs``, copying each part
        into its rows once it lands.

        ``outputs`` holds each read's output tensor, in read order. The copies
        are queued on the current stream. If a read or copy fails, the reader
        cannot be reused; the buffers stay registered until the transport
        closes.
        """
        if self._failed:
            raise RuntimeError("cannot reuse a staging reader after a failed load")
        # This call takes reads [start, end) of the list; outputs[k] is the
        # output of read start + k.
        start = self._next_read
        end = start + len(outputs)
        assert end <= self._num_reads
        try:
            # Copy out parts in order until the first part of a later call's read,
            # or until every chunk of the pass is copied out.
            while self._next_chunk < len(self._chunks):
                chunk = self._next_chunk
                parts = self._chunks[chunk]
                part = parts[self._next_part]
                # The part belongs to a read of a later call, whose outputs we do
                # not have yet: stop.
                if part.read >= end:
                    break
                # The chunk's first part: wait for the chunk to land, and start
                # the next chunk's read into the other buffer. Later parts of
                # the chunk have landed already.
                if self._next_part == 0:
                    self._land(chunk)
                # Copy the part's bytes into the output rows they fill
                # (atleast_1d: a scalar is one row).
                out = torch.atleast_1d(outputs[part.read - start]).narrow(
                    0, part.first_row, part.num_rows
                )
                buffer = self._buffers[chunk % 2]
                data = buffer.tensor[part.offset : part.offset + part.nbytes]
                out.copy_(data.view(out.dtype).view(out.shape), non_blocking=True)
                self._next_part += 1
                # The chunk's last part: the buffer is free once its copies
                # finish, so record that and move on to the next chunk.
                if self._next_part == len(parts):
                    # Record after the chunk's last copy
                    if buffer.copied is not None:
                        buffer.copied.record()
                    self._next_chunk += 1
                    self._next_part = 0
            if end == self._num_reads:
                if self._buffers:
                    self._release_completed_buffers()
                self._next_chunk = 0
                end = 0
        except BaseException:
            # A failed wait does not prove that RDMA stopped writing.
            self._failed = True
            raise
        self._next_read = end

    def _land(self, chunk: int) -> None:
        """Wait for ``chunk`` to land, then start reading the next chunk into the
        other staging buffer."""
        # The pass's first chunk: no read is in flight yet, so allocate the
        # buffers and start it here. Every later chunk was started by the
        # _land of the chunk before it.
        if chunk == 0:
            self._allocate()
            self._work = self._start(0)
        self._work.wait()
        self._work = None
        # Prefetch the next chunk, unless this is the pass's last: the next
        # pass must read the values staged after this one.
        if chunk + 1 < len(self._chunks):
            self._work = self._start(chunk + 1)

    def _release_completed_buffers(self) -> None:
        """Release the staging buffers after all reads and copies complete."""
        for buffer in self._buffers:
            # Wait for the copies out of the buffer (none to wait for on CPU)
            # before the backend may reuse its registration.
            if buffer.copied is not None:
                buffer.copied.synchronize()
            self._transport.unregister_memory(buffer.memory)
        self._buffers = []

    def _allocate(self) -> None:
        """Allocate and register the two staging buffers on the current
        accelerator."""
        # None without an accelerator: the buffers are on CPU and have no event.
        device = torch.accelerator.current_accelerator()
        # Allocated on the current stream, so freeing them after the pass is
        # ordered after the copies out of them.
        for _ in range(2):
            tensor = torch.empty(self._buffer_nbytes, dtype=torch.uint8, device=device)
            self._buffers.append(
                _StagingBuffer(
                    tensor=tensor,
                    memory=self._transport.register_memory(tensor),
                    copied=torch.Event(device=device) if device is not None else None,
                )
            )
        if device is not None:
            # RDMA writes outside the current stream, and the caching allocator
            # may hand back blocks that queued kernels still use.
            torch.accelerator.current_stream().synchronize()

    def _start(self, chunk: int) -> Any:
        """Start reading ``chunk`` into staging buffer ``chunk % 2`` in one batch."""
        buffer = self._buffers[chunk % 2]
        # The copies of the chunk before last out of this buffer must finish
        # before RDMA overwrites it. No event on CPU, where they already have.
        if buffer.copied is not None:
            buffer.copied.synchronize()
        parts = self._chunks[chunk]
        # One remote read per part, into the part's bytes of the buffer, issued as
        # one batch; its deadline grows with the chunk's bytes.
        return self._transport.read_batch(
            [
                (buffer.memory.to_mutable_view(part.offset, part.nbytes), part.remote)
                for part in parts
            ],
            async_op=True,
            timeout=self._timeout_s(sum(part.nbytes for part in parts)),
        )
