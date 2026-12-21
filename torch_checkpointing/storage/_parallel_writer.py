# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Single-file parallel pwrite stream with bounded page-aligned buffers."""

from __future__ import annotations

import concurrent.futures
import ctypes
import errno
import io
import mmap
import os
import sys
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path

from typing_extensions import Buffer, override

from ._direct_io import _clear_o_direct

_DIRECT_IO_ALIGNMENT: int = max(4096, mmap.PAGESIZE)
_MMAP_PRIVATE_FLAGS: int = getattr(mmap, "MAP_PRIVATE", 0)
_HAS_PWRITE: bool = hasattr(os, "pwrite")

# Standard Linux <linux/magic.h> FUSE_SUPER_MAGIC. Object-store FUSE mounts
# (e.g. gcsfuse, s3fs) are often append-only and reject out-of-order
# pwrite(offset > size) with ERANGE/EINVAL.
_FUSE_SUPER_MAGIC: int = 0x65735546
_LIBC = ctypes.CDLL(None) if sys.platform == "linux" else None


def _is_fuse(fd: int) -> bool:
    """Whether ``fd`` resides on a Linux FUSE filesystem."""
    if _LIBC is None:
        return False
    # Linux struct statfs begins with __fsword_t f_type (c_long); 256 bytes
    # safely covers sizeof(struct statfs) across architectures.
    buf = (ctypes.c_long * 32)()
    return _LIBC.fstatfs(fd, buf) == 0 and buf[0] == _FUSE_SUPER_MAGIC


def _alloc_aligned_buffer(size: int) -> mmap.mmap:
    if _MMAP_PRIVATE_FLAGS:
        return mmap.mmap(-1, size, flags=_MMAP_PRIVATE_FLAGS)
    return mmap.mmap(-1, size)


class _ParallelFileWriter(io.RawIOBase):
    """Single-file parallel ``pwrite`` writer with bounded page-aligned chunks.

    Packs sequential writes (such as ``torch.save``) into fixed-size,
    page-aligned chunks and dispatches concurrent ``os.pwrite`` calls across a
    worker pool. Full chunks satisfy ``O_DIRECT`` alignment on XFS/ext4; an
    unaligned final ``< page_size`` tail switches only that descriptor to
    buffered I/O without disabling ``O_DIRECT`` for later files.

    Worker threads and extra buffers are created lazily when the first chunk
    fills, so small metadata/state files incur no pool overhead.
    """

    def __init__(
        self,
        fd: int,
        path: Path,
        *,
        use_direct_io: bool,
        workers: int,
        chunk_bytes: int,
        on_unsupported: Callable[[Path, str], None] | None = None,
    ) -> None:
        assert workers >= 1, f"workers must be >= 1, got {workers}"
        assert chunk_bytes > 0 and chunk_bytes % _DIRECT_IO_ALIGNMENT == 0, (
            f"chunk_bytes must be a positive multiple of {_DIRECT_IO_ALIGNMENT}, "
            f"got {chunk_bytes}"
        )
        self._fd = fd
        self._path = path
        self._direct_io = use_direct_io
        self._on_unsupported = on_unsupported
        self._direct_io_lock = threading.Lock()
        self._workers = workers
        self._chunk_bytes = chunk_bytes

        self._pos = 0
        self._buf_fill = 0
        # Staging buffer held across write() calls to pack small writes (e.g.
        # zip headers and small tensors) into full page-aligned chunks; None
        # until the first write or while a just-submitted buffer is owned by a
        # worker thread.
        self._cur: mmap.mmap | None = None
        self._all_bufs: list[mmap.mmap] = []
        self._free: list[mmap.mmap] = []
        self._pending: dict[Future[None], mmap.mmap] = {}
        self._pool: ThreadPoolExecutor | None = None

    def _ensure_pool(self) -> ThreadPoolExecutor:
        if self._pool is None:
            self._pool = ThreadPoolExecutor(
                max_workers=self._workers, thread_name_prefix="ckpt-pwrite"
            )
        return self._pool

    def _reap_done(self) -> None:
        for fut in [f for f in self._pending if f.done()]:
            self._free.append(self._pending.pop(fut))
            fut.result()

    def _acquire_buffer(self) -> mmap.mmap:
        self._reap_done()
        if self._free:
            return self._free.pop()
        if len(self._all_bufs) < self._workers + 1:
            buf = _alloc_aligned_buffer(self._chunk_bytes)
            self._all_bufs.append(buf)
            return buf
        done, _ = concurrent.futures.wait(
            self._pending, return_when=concurrent.futures.FIRST_COMPLETED
        )
        for fut in done:
            self._free.append(self._pending.pop(fut))
            fut.result()
        return self._free.pop()

    @override
    def writable(self) -> bool:
        return True

    @override
    def seekable(self) -> bool:
        return True

    @override
    def fileno(self) -> int:
        self._checkClosed()
        return self._fd

    @override
    def tell(self) -> int:
        self._checkClosed()
        return self._pos

    def _clear_direct_io(self) -> None:
        with self._direct_io_lock:
            if self._direct_io:
                _clear_o_direct(self._fd)
                self._direct_io = False

    def _report_direct_io_unsupported(self) -> None:
        with self._direct_io_lock:
            callback = self._on_unsupported
            self._on_unsupported = None
        if callback is not None:
            callback(self._path, "write")

    def _pwrite_range(
        self, buf: mmap.mmap, offset: int, length: int, buf_offset: int = 0
    ) -> None:
        if length == 0:
            return
        if self._direct_io and (
            offset % _DIRECT_IO_ALIGNMENT != 0 or length % _DIRECT_IO_ALIGNMENT != 0
        ):
            self._clear_direct_io()
        with (
            memoryview(buf) as full_mv,
            full_mv[buf_offset : buf_offset + length] as mv,
        ):
            written = 0
            while written < length:
                was_direct = self._direct_io
                try:
                    with mv[written:] as slice_mv:
                        n = os.pwrite(self._fd, slice_mv, offset + written)
                except OSError as e:
                    if e.errno == errno.EINVAL and was_direct:
                        self._clear_direct_io()
                        self._report_direct_io_unsupported()
                        continue
                    raise
                if n == 0:
                    raise OSError(f"Short pwrite returned 0 bytes for {self._path}")
                written += n

    def _submit_current(self) -> None:
        assert self._cur is not None
        pool = self._ensure_pool()
        buf, length = self._cur, self._buf_fill
        offset = self._pos - length
        self._cur = None
        self._buf_fill = 0
        try:
            fut = pool.submit(self._pwrite_range, buf, offset, length)
        except BaseException:
            self._free.append(buf)
            raise
        self._pending[fut] = buf

    def _flush_pending(self) -> None:
        for fut in concurrent.futures.as_completed(list(self._pending)):
            self._free.append(self._pending.pop(fut))
            fut.result()
        if self._cur is None or self._buf_fill == 0:
            return
        length = self._buf_fill
        offset = self._pos - length
        self._buf_fill = 0
        aligned = length - (length % _DIRECT_IO_ALIGNMENT)
        if (
            self._direct_io
            and 0 < aligned < length
            and offset % _DIRECT_IO_ALIGNMENT == 0
        ):
            self._pwrite_range(self._cur, offset, aligned)
            self._pwrite_range(self._cur, offset + aligned, length - aligned, aligned)
            return
        self._pwrite_range(self._cur, offset, length)

    @override
    def write(self, b: Buffer, /) -> int:
        self._checkClosed()
        self._reap_done()
        with memoryview(b).cast("B") as mv:
            total = len(mv)
            src = 0
            while src < total:
                if self._cur is None:
                    self._cur = self._acquire_buffer()
                take = min(self._chunk_bytes - self._buf_fill, total - src)
                self._cur[self._buf_fill : self._buf_fill + take] = mv[src : src + take]
                self._buf_fill += take
                self._pos += take
                src += take
                if self._buf_fill == self._chunk_bytes:
                    self._submit_current()
        return total

    @override
    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._checkClosed()
        self._flush_pending()
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self._pos + offset
        elif whence == io.SEEK_END:
            new_pos = os.fstat(self._fd).st_size + offset
        else:
            raise ValueError(f"invalid whence ({whence}, should be 0, 1 or 2)")
        if new_pos < 0:
            raise ValueError(f"negative seek position {new_pos}")
        self._pos = new_pos
        return self._pos

    @override
    def flush(self) -> None:
        self._checkClosed()
        self._flush_pending()

    @override
    def close(self) -> None:
        if self.closed:
            return
        try:
            self._flush_pending()
        finally:
            try:
                if self._pool is not None:
                    self._pool.shutdown(wait=True, cancel_futures=True)
            finally:
                for buf in self._all_bufs:
                    buf.close()
                self._all_bufs.clear()
                self._free.clear()
                self._pending.clear()
                self._cur = None
                os.close(self._fd)
                super().close()
