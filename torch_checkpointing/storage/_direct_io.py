# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Low-level O_DIRECT stream helpers for local filesystem storage."""

import errno
import io
import os
from collections.abc import Callable
from pathlib import Path

from typing_extensions import Buffer, override

try:
    import fcntl
except ModuleNotFoundError:
    fcntl = None

# O_DIRECT is Linux-only. Platforms without it (macOS, Windows) take the
# buffered I/O path, the same fallback used when a filesystem refuses O_DIRECT.
# It is only used where fcntl can clear it again.
_O_DIRECT: int | None = getattr(os, "O_DIRECT", None) if fcntl is not None else None


def _clear_o_direct(fd: int) -> None:
    """Switch ``fd`` to buffered I/O at its current offset.

    Clears O_DIRECT on the open file description, so the offset carries over
    and the file is not reopened by path.
    """
    assert fcntl is not None, "O_DIRECT is only used where fcntl is available"
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, flags & ~os.O_DIRECT)


class _DirectIOWriter(io.FileIO):
    """Raw writer for a file opened with O_DIRECT, with a buffered fallback.

    A serialized byte stream cannot keep O_DIRECT's alignment rules: it writes
    small headers and payloads at arbitrary offsets, from buffers that are not
    block aligned. FUSE mounts and btrfs accept such writes (btrfs by routing
    them through the page cache), while ext4 and XFS accept the O_DIRECT open
    but reject the writes with EINVAL. On the first rejected write this clears
    O_DIRECT on the descriptor and retries the write. A failed write(2) leaves
    the file offset where it was, so the retry continues at the right place.
    The refusal is reported through ``on_unsupported``, so the owner can stop
    asking for O_DIRECT on later files.

    The fallback lives in the raw file because the ``io.BufferedWriter`` that
    wraps it issues the actual writes, including from ``flush()`` and
    ``close()``, so only here are a failed write's bytes and offset known.
    """

    def __init__(
        self, fd: int, path: Path, on_unsupported: Callable[[Path, str], None]
    ) -> None:
        super().__init__(fd, "w", closefd=True)
        self._path = path
        self._on_unsupported = on_unsupported
        self._direct_io = True

    @override
    def write(self, b: Buffer, /) -> int:
        if self._direct_io:
            try:
                return os.write(self.fileno(), b)
            except OSError as e:
                if e.errno != errno.EINVAL:
                    raise
            _clear_o_direct(self.fileno())
            self._direct_io = False
            self._on_unsupported(self._path, "write")
        return os.write(self.fileno(), b)


class _DirectIOReader(io.RawIOBase):
    """Read stream for a file opened with O_DIRECT, with a buffered fallback.

    Offset reads target arbitrary tensor slices, so their reads are unaligned,
    and filesystems differ in whether they allow that. FUSE mounts and btrfs
    accept O_DIRECT reads at any offset, length and buffer address, while XFS
    and ext4 accept the O_DIRECT open but reject unaligned reads with EINVAL. On
    the first rejected read this clears O_DIRECT on the descriptor and retries
    the read. A failed read(2) leaves the file offset where it was, so the
    retry continues at the right place. The refusal is reported through
    ``on_unsupported``, so the owner can stop asking for O_DIRECT on later
    files.

    This wraps the file rather than subclassing ``io.FileIO``, because
    ``FileIO.read()`` and ``FileIO.readall()`` do not go through ``readinto``;
    here every read does.
    """

    def __init__(
        self, fd: int, path: Path, on_unsupported: Callable[[Path, str], None]
    ) -> None:
        self._file: io.RawIOBase = os.fdopen(fd, "rb", buffering=0)
        self._path = path
        self._on_unsupported = on_unsupported
        self._direct_io = True

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        return self._file.seek(offset, whence)

    def tell(self) -> int:
        return self._file.tell()

    def readinto(self, buffer: Buffer) -> int | None:
        if self._direct_io:
            try:
                return self._file.readinto(buffer)
            except OSError as e:
                if e.errno != errno.EINVAL:
                    raise
            _clear_o_direct(self._file.fileno())
            self._direct_io = False
            self._on_unsupported(self._path, "read")
        return self._file.readinto(buffer)

    def close(self) -> None:
        if not self.closed:
            self._file.close()
        super().close()
