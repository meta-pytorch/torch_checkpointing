# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import errno
import fnmatch
import io
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from typing_extensions import Buffer


def _occupied_destination_error(
    src_path: Path, dst_path: Path, error_number: int = errno.ENOTEMPTY
) -> FileExistsError:
    """The error for a destination a rename is not allowed to consume.

    ``error_number`` is carried over from the syscall that refused, so the errno
    still says which way it was occupied (``ENOTEMPTY`` a populated directory,
    ``EISDIR`` a directory where a file was going, ``ENOTDIR`` the reverse).
    """
    return FileExistsError(
        error_number,
        f"Refusing to rename {src_path} onto {dst_path}: the destination is "
        "occupied, and a rename commits onto unoccupied space rather than "
        "overwriting it. Delete it explicitly if it is meant to be replaced.",
    )


class MmapLike(Protocol):
    """Buffer-exporting, seekable object used like an anonymous mmap."""

    def __len__(self) -> int: ...

    def seek(self, offset: int, whence: int = 0) -> int: ...

    def read(self, size: int = -1) -> bytes: ...

    def close(self) -> None: ...


# The callback allocates a private mmap-compatible object, fills it
# synchronously, and publishes it only after all workers have joined.
MmapFill = Callable[[int, Path, int, int], MmapLike]


@dataclass
class StorageConfig(ABC):
    """
    Abstract base class for configuring storage backends. Each backend must implement a config class inheriting from this.
    """

    @abstractmethod
    def create_storage(self) -> "Storage":
        """Create a storage instance from the config."""
        pass


@dataclass
class ReadArgs:
    """
    Arguments for reading from storage.
    Args:
        pre_read_full_file: Whether to pre-read the entire file before initializing the stream.
        direct_io: Whether to use direct I/O for reading.
        timeout_us: Timeout in microseconds for the read operation. Currently
            only honored by streaming storage backends that support a
            client-side read timeout.
            TODO: Remove this client-side timeout once server-side timeouts are
            reliable and configurable. This exists as a stopgap because the
            default server-side timeout can be too short for large-scale
            checkpoint reads under storage contention.
        known_size_bytes: Exact object size already established by the caller.
            Backends may use it to avoid a redundant size probe, but must
            validate it against the storage response before copying data.
    """

    pre_read_full_file: bool = True
    direct_io: bool = False
    timeout_us: int = 900_000_000
    known_size_bytes: int | None = None


class Storage(ABC):
    """
    Abstract base class for storage backends.
    """

    @property
    def mmap_fill(self) -> MmapFill | None:
        """Optional full-file fill; publish a private mapping only after completion."""
        return None

    @property
    def mmap_fill_workers(self) -> int | None:
        """Override with the backend's preferred full-file read concurrency."""
        return None

    @property
    def mmap_fill_chunk_bytes(self) -> int | None:
        """Override with the backend's preferred full-file range size."""
        return None

    # Returns RawIOBase to have readinto support which is crucial for performance
    @abstractmethod
    def stream_read(
        self,
        path: Path,
        read_args: ReadArgs | None = None,
    ) -> io.RawIOBase:
        """Stream data from the given file path in chunks."""
        pass

    @abstractmethod
    def stream_write(self, path: Path) -> io.IOBase:
        """Return a file-like object for writing."""
        pass

    def get_write_stream(self, path: Path, data: object) -> io.IOBase:
        """Return the stream used to serialize ``data``.

        Backends may inspect ``data`` to retain zero-copy buffer owners. When
        they do, callers must not mutate or resize those buffers until the
        returned stream has closed or aborted.
        """
        del data
        return self.stream_write(path)

    def read(
        self,
        path: Path,
        read_args: ReadArgs | None = None,
    ) -> bytes:
        """Read the entire contents of a file.

        Args:
            path: Path to the file to read.

        Returns:
            The file contents as bytes.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        with self.stream_read(path, read_args) as f:
            return f.read()

    @abstractmethod
    def write(self, path: Path, data: Buffer) -> None:
        """Write the entire buffer to a file."""
        pass

    @abstractmethod
    def delete(self, path: Path) -> None:
        """Delete a file."""
        pass

    @abstractmethod
    def mkdir(self, path: Path, recursive: bool = True) -> None:
        """Create a directory."""
        pass

    @abstractmethod
    def rmdir(self, path: Path) -> None:
        """Remove a directory."""
        pass

    @abstractmethod
    def rename(
        self,
        src_path: Path,
        dst_path: Path,
        is_directory: bool = False,
        background_cleanup: bool = False,
    ) -> None:
        """Rename a file or directory.

        This is the commit primitive for the staged-write protocol: data is
        written to a temporary path and then renamed into its final path. Every
        backend must implement exactly this table.

        ============  ====================  =========================================
        ``src_path``  ``dst_path``          Required behavior
        ============  ====================  =========================================
        directory     absent                commit: contents land AT ``dst_path``
        directory     empty directory       commit: replace it
        directory     populated directory   raise ``FileExistsError``
        directory     file or symlink       raise ``FileExistsError`` (``ENOTDIR``)
        file          absent                commit
        file          existing file         replace it
        file          directory             raise ``FileExistsError`` (empty or not)
        ============  ====================  =========================================

        Two rules generate that table, and both exist because getting them
        wrong is silent data corruption rather than a visible failure.

        **The contents of** ``src_path`` **land directly at** ``dst_path``, never
        *inside* it as ``dst_path/<basename of src_path>``. A caller whose rename
        returned without raising must be able to read its files at ``dst_path``.
        This rules out ``shutil.move`` in both branches: given an existing
        destination directory it nests the source under it, for a directory
        source and a file source alike.

        **An occupied destination raises; it is never merged into or deleted.** A
        rename commits onto unoccupied space, so a caller about to clobber a
        previously committed checkpoint finds out instead of destroying it or
        ending up with half of each. Only a file onto a file is a replace — that
        is an overwrite the atomic-write callers ask for by construction.

        Note the empty-directory row is a POSIX convenience, not a universal:
        some backends refuse a rename onto *any* existing directory. A backend
        that cannot replace an empty destination should raise rather than emulate
        it, and callers should not lean on that row.

        Implementations should make the rename atomic where the backend allows
        it, but callers cannot rely on atomicity across all backends: a backend
        that emulates directories with key prefixes has to copy objects one at a
        time, so a failure mid-rename can leave the destination partly written.

        Args:
            src_path: Source path
            dst_path: Destination path
            is_directory: If True, rename all objects under src prefix
            background_cleanup: If True, delete source objects in a background
                thread after copying completes, so the caller is not blocked
                on the low-priority cleanup. Only applies to directory renames.

        Raises:
            FileExistsError: If the destination is occupied, per the table
                above, with ``errno.ENOTDIR`` when it is not a directory. A
                symlink counts as not a directory, whatever it points to. It is
                an ``OSError``; callers such as
                ``CheckpointWriterConfig.replace_existing`` rely on this exact
                type and errno to tell what they may delete.
        """
        pass

    @abstractmethod
    def ls(self, path: Path) -> list[str]:
        """List contents of a directory."""
        pass

    @abstractmethod
    def exists(self, path: Path) -> bool:
        """Check if a file or directory exists."""
        pass

    def file_exists(self, path: Path) -> bool:
        """Check if a file exists, for a path that can only name a non-empty file.

        Use it for a name that is a non-empty file whenever it is present,
        such as a manifest. The default asks ``exists``. A backend overrides
        it when it can answer for a file with less work than ``exists``, which
        also has to recognize a directory: an object store can answer with one
        metadata request and no listing.

        Do not use it for a directory or for an empty marker. An object store
        can record a directory as an empty object, so one metadata request
        may not tell an empty marker from a directory. A backend that can
        tell answers False for a directory; the default answers ``exists``.
        Use ``isdir`` for a directory and ``exists`` for an empty marker.
        """
        return self.exists(path)

    @abstractmethod
    def getsize(self, path: Path) -> int:
        """Get the size of a file in bytes.

        Args:
            path: Path to the file.

        Returns:
            Size of the file in bytes.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        pass

    def glob(self, pattern: str) -> list[str]:
        """Match files/directories using glob pattern.

        Default implementation uses ls() and fnmatch filtering.
        Note: This is single level only - does not support recursive patterns.

        Args:
            pattern: Full path glob pattern (e.g., "/path/to/checkpoints/checkpoint_*")

        Returns:
            List of matching paths as strings.
        """

        # Extract directory and pattern parts
        directory = os.path.dirname(pattern)
        file_pattern = os.path.basename(pattern)

        if not self.exists(Path(directory)):
            return []

        try:
            entries = self.ls(Path(directory))
            matches = fnmatch.filter(entries, file_pattern)
            return [os.path.join(directory, entry) for entry in matches]
        except Exception:
            return []

    @abstractmethod
    def isdir(self, path: Path) -> bool:
        """Check if path is a directory.

        Args:
            path: Path to check.

        Returns:
            True if path is a directory, False otherwise.
        """
        pass

    @abstractmethod
    def remap_path(self, path: Path) -> str:
        """Remaps a local path to the corresponding URL of the storage backend.

        E.g. a backend may map a local mount path to a remote object-store URL.
        """
        pass
