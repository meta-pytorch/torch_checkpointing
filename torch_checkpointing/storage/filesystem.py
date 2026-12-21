# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import errno
import io
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from typing_extensions import Buffer, override

from ._direct_io import _DirectIOReader, _DirectIOWriter, _O_DIRECT
from ._parallel_writer import (
    _DIRECT_IO_ALIGNMENT,
    _HAS_PWRITE,
    _is_fuse,
    _ParallelFileWriter,
)
from .base_storage import (
    _occupied_destination_error,
    ReadArgs,
    Storage,
    StorageConfig,
)

logger = logging.getLogger(__name__)

DEFAULT_WRITE_WORKERS: int = 8
DEFAULT_WRITE_CHUNK_BYTES: int = 16 * 1024 * 1024


@dataclass
class LocalFileSystemStorageConfig(StorageConfig):
    # Put backend specific configs here.
    use_direct_io: bool = True
    write_workers: int = DEFAULT_WRITE_WORKERS
    write_chunk_bytes: int = DEFAULT_WRITE_CHUNK_BYTES

    def __post_init__(self) -> None:
        if self.write_workers < 1:
            raise ValueError(f"write_workers must be >= 1, got {self.write_workers}")
        if (
            self.write_chunk_bytes <= 0
            or self.write_chunk_bytes % _DIRECT_IO_ALIGNMENT != 0
        ):
            raise ValueError(
                "write_chunk_bytes must be a positive multiple of "
                f"{_DIRECT_IO_ALIGNMENT}, got {self.write_chunk_bytes}"
            )

    def create_storage(self) -> "LocalFileSystemStorage":
        return LocalFileSystemStorage(config=self)


def _buffer_size(fd: int) -> int:
    """The buffer size ``open()`` would pick for ``fd``."""
    block_size = os.fstat(fd).st_blksize
    return block_size if block_size > 1 else io.DEFAULT_BUFFER_SIZE


class LocalFileSystemStorage(Storage):
    """
    Local file system implementation of the Storage ABC.
    """

    def __init__(self, config: LocalFileSystemStorageConfig):
        """
        Initialize LocalFileSystemStorage.
        """
        if config is None:
            raise ValueError("config must be provided")
        self._use_direct_io = config.use_direct_io
        self._write_workers = config.write_workers
        self._write_chunk_bytes = config.write_chunk_bytes
        # Cleared once the filesystem refuses an O_DIRECT open, read or write,
        # so later files are read and written with buffered I/O without trying
        # O_DIRECT again. One flag covers both directions: filesystems apply the
        # same alignment rules to O_DIRECT reads and writes.
        self._try_direct_io = _O_DIRECT is not None

    def _disable_direct_io(self, path: Path, operation: str) -> None:
        if self._try_direct_io:
            self._try_direct_io = False
            logger.warning(
                f"O_DIRECT {operation} failed for {path}; using buffered I/O for "
                "it and for later files"
            )

    def _open_write_fd(self, path: Path) -> tuple[int, bool]:
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
        if self._use_direct_io and self._try_direct_io and _O_DIRECT is not None:
            try:
                return os.open(path, flags | _O_DIRECT), True
            except OSError as e:
                if e.errno != errno.EINVAL:
                    raise
                self._disable_direct_io(path, "open")
        return os.open(path, flags), False

    def _open_for_write(self, path: Path) -> io.IOBase:
        """Open file for writing, with O_DIRECT where the filesystem allows it."""
        fd, is_direct = self._open_write_fd(path)
        if self._write_workers > 1 and _HAS_PWRITE and not _is_fuse(fd):
            return _ParallelFileWriter(
                fd,
                path,
                use_direct_io=is_direct,
                workers=self._write_workers,
                chunk_bytes=self._write_chunk_bytes,
                on_unsupported=self._disable_direct_io,
            )
        raw: io.RawIOBase = (
            _DirectIOWriter(fd, path, self._disable_direct_io)
            if is_direct
            else io.FileIO(fd, "w", closefd=True)
        )
        return io.BufferedWriter(raw, buffer_size=_buffer_size(fd))

    def _open_for_read(self, path: Path, use_direct_io: bool) -> io.RawIOBase:
        """Open file for reading, with O_DIRECT if requested and the filesystem
        allows it."""
        if use_direct_io and self._try_direct_io:
            try:
                fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
            except OSError as e:
                if e.errno != errno.EINVAL:
                    raise
                self._disable_direct_io(path, "open")
            else:
                return _DirectIOReader(fd, path, self._disable_direct_io)
        return open(path, "rb", buffering=0)

    def _read_full_file(self, path: Path, use_direct_io: bool) -> io.BytesIO:
        """Read entire file into memory with O_DIRECT fallback on read failure."""
        try:
            with self._open_for_read(path, use_direct_io) as f:
                return io.BytesIO(f.read())
        except OSError as e:
            if e.errno == 22 and use_direct_io:
                # O_DIRECT read failed (e.g. in containers with volume mounts)
                logger.warning(
                    f"O_DIRECT read failed for {path}, retrying with buffered I/O"
                )
                with open(path, "rb") as f:
                    return io.BytesIO(f.read())
            raise

    @override
    def stream_read(
        self,
        path: Path,
        read_args: ReadArgs | None = None,
    ) -> io.RawIOBase:
        """Return a file-like object for reading with optional direct I/O."""
        use_direct_io = read_args.direct_io if read_args else False
        pre_read_full_file = read_args.pre_read_full_file if read_args else True

        if pre_read_full_file:
            return self._read_full_file(path, use_direct_io)

        return self._open_for_read(path, use_direct_io)

    @override
    def stream_write(self, path: Path) -> io.IOBase:
        """Return a file-like object for writing. Object must have a write() method."""
        return self._open_for_write(path)

    @override
    def write(self, path: Path, data: Buffer) -> None:
        with self._open_for_write(path) as f:
            f.write(data)

    @override
    def mkdir(self, path: Path, recursive: bool = True) -> None:
        if recursive:
            os.makedirs(path, exist_ok=True)
        else:
            os.mkdir(path)

    @override
    def rmdir(self, path: Path) -> None:
        """
        Delete a checkpoint directory.

        First attempts os.rmdir(), which some backends can satisfy cheaply,
        and falls back to shutil.rmtree() if that fails.
        Args:
            path: Path to checkpoint directory to delete

        Raises:
            Exception: If both rmdir and rmtree fail
        """
        try:
            # Try the cheap single-call delete first
            os.rmdir(path)
            logger.debug(f"Deleted checkpoint directory using rmdir: {path}")
        except OSError:
            # Fall back to standard recursive delete
            try:
                shutil.rmtree(path, ignore_errors=False)
                logger.debug(f"Deleted checkpoint directory using rmtree: {path}")
            except Exception as e:
                logger.error(f"Both rmdir and rmtree failed for {path}: {e}")
                raise

    @override
    def rename(
        self,
        src_path: Path,
        dst_path: Path,
        is_directory: bool = False,
        background_cleanup: bool = False,
    ) -> None:
        if os.path.isdir(src_path):
            self._rename_directory(src_path, dst_path)
        else:
            self._rename_file(src_path, dst_path)

    def _rename_directory(self, src_path: Path, dst_path: Path) -> None:
        """Move a directory so its contents land directly at ``dst_path``.

        ``os.rename`` gives exactly the contract documented on
        ``Storage.rename``: it replaces an absent or empty destination
        atomically and refuses a populated one. ``shutil.move`` must not be
        used here, because it moves the source *inside* an existing destination
        directory rather than replacing it.
        """
        try:
            os.rename(src_path, dst_path)
            return
        except OSError as e:
            if e.errno in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOTDIR):
                raise _occupied_destination_error(src_path, dst_path, e.errno) from e
            if e.errno != errno.EXDEV:
                raise
            logger.warning(
                f"Cannot rename {src_path} to {dst_path} across filesystems, "
                "falling back to a non-atomic copy"
            )

        # Cross-filesystem move: copy the contents over, then drop the source.
        # The destination is vetted up front because copytree would merge into
        # it, which loses the "commit onto unoccupied space" guarantee.
        if os.path.exists(dst_path) and (
            not os.path.isdir(dst_path) or os.listdir(dst_path)
        ):
            raise _occupied_destination_error(
                src_path,
                dst_path,
                errno.ENOTEMPTY if os.path.isdir(dst_path) else errno.ENOTDIR,
            )
        os.makedirs(dst_path, exist_ok=True)
        shutil.copytree(str(src_path), str(dst_path), dirs_exist_ok=True)
        shutil.rmtree(str(src_path))

    def _rename_file(self, src_path: Path, dst_path: Path) -> None:
        """Move a file so it lands at ``dst_path`` itself.

        ``os.replace`` overwrites an existing file, which the atomic-write
        callers depend on, and refuses a directory. ``shutil.move`` must not be
        used here either: given a directory it would drop the file inside.
        """
        try:
            os.replace(src_path, dst_path)
            return
        except OSError as e:
            if e.errno in (errno.EISDIR, errno.ENOTEMPTY, errno.EEXIST):
                raise _occupied_destination_error(src_path, dst_path, e.errno) from e
            if e.errno != errno.EXDEV:
                raise

        if os.path.isdir(dst_path):
            raise _occupied_destination_error(src_path, dst_path, errno.EISDIR)
        shutil.copy2(str(src_path), str(dst_path))
        os.remove(src_path)

    @override
    def ls(self, path: Path) -> list[str]:
        return os.listdir(path)

    @override
    def delete(self, path: Path) -> None:
        os.remove(path)

    @override
    def exists(self, path: Path) -> bool:
        """Check if a file or directory exists."""
        return os.path.exists(path)

    @override
    def getsize(self, path: Path) -> int:
        """Get the size of a file in bytes."""
        return os.path.getsize(path)

    @override
    def file_exists(self, path: Path) -> bool:
        """Check if a file exists. A directory is not a file.

        A caller that passes a directory by mistake gets False here, as it
        does from an object store, so a test on local files catches it.
        """
        return self.exists(path) and not self.isdir(path)

    @override
    def isdir(self, path: Path) -> bool:
        """Check if path is a directory."""
        return os.path.isdir(path)

    @override
    def remap_path(self, path: Path) -> str:
        return str(path)
