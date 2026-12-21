# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import array
import errno
import io
import logging
import os
import random
import shutil
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from torch.testing._internal.common_utils import TestCase
from torch_checkpointing.storage import _parallel_writer, filesystem
from torch_checkpointing.storage._parallel_writer import (
    _DIRECT_IO_ALIGNMENT,
    _ParallelFileWriter,
)
from torch_checkpointing.storage.base_storage import ReadArgs
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig
from typing_extensions import Buffer


@contextmanager
def _renames_across_filesystems():
    """Force the copy-based fallback, as a rename spanning two mounts would."""
    with mock.patch(
        "os.rename", side_effect=OSError(errno.EXDEV, "Invalid cross-device link")
    ):
        with mock.patch(
            "os.replace", side_effect=OSError(errno.EXDEV, "Invalid cross-device link")
        ):
            yield


class TestStorage(TestCase):
    def setUp(self):
        # Set up the base directory for the test. The temporary testing directory will be set up inside this.
        # As these are made and deleted using os.makedirs and shutil.rmtree, this assumes the directories are local.
        # Change if dealing with remote directories that are not mounted locally.
        self.base_dir = "/tmp"
        self.temp_dir = os.path.join(
            self.base_dir, f"test_storage_{random.randint(100000, 999999)}"
        )
        os.makedirs(self.temp_dir, exist_ok=True)

        # Set up the storage backend here and initialize with the desired settings.
        self.storage_config = LocalFileSystemStorageConfig(use_direct_io=False)
        self.storage = self.storage_config.create_storage()

        # Prepare test data of different types
        self.bytes_data = b"Hello bytes! "
        self.bytearray_data = bytearray(b"Hello bytearray! ")
        self.numpy_array = np.array([1, 2, 3, 4, 5], dtype=np.int32)
        self.torch_tensor = torch.tensor([10, 20, 30, 40, 50], dtype=torch.int32)
        self.python_array = array.array("i", [100, 200, 300, 400, 500])

        # Calculate expected content for testing on read.
        self.expected_content = (
            self.bytes_data
            + bytes(self.bytearray_data)
            + self.numpy_array.tobytes()
            + self.torch_tensor.numpy().tobytes()
            + self.python_array.tobytes()
        )

    def tearDown(self):
        # Clean up temp directory after tests
        shutil.rmtree(self.temp_dir)

    def write_data_using_write(self, file_path):
        """Write test data using the write method."""
        self.storage.write(Path(file_path), self.expected_content)

    def write_data_using_stream_write(self, file_path):
        """Write test data using the stream_write method."""
        # stream_write supports numpy arrays (and torch tensors.numpy()),and raw python arrays directly as the input data without needing a copy.
        stream = self.storage.stream_write(Path(file_path))
        with stream:
            stream.write(self.bytes_data)
            stream.write(self.bytearray_data)
            stream.write(self.numpy_array)
            stream.write(self.torch_tensor.numpy())
            stream.write(self.python_array)

    def return_ls_check(self, paths_with_expected):
        """
        Compares the ls result for each of the paths with the expected results.

        Args:
            paths_with_expected: List of tuples (path, expected_contents) where
                                expected_contents is a list of expected file/dir names
        """
        for path, expected in paths_with_expected:
            result = self.storage.ls(Path(path))
            self.assertEqual(
                sorted(result),
                sorted(expected),
                f"ls result for {path} does not match expected. Got {sorted(result)}, expected {sorted(expected)}",
            )

    def test_local_filesystem(self):
        """Test functionality of the local file system."""
        # Create dir_level1/dir_level2 to test mkdir.
        dir_level1_path = os.path.join(self.temp_dir, "dir_level1")
        dir_level2_path = os.path.join(dir_level1_path, "dir_level2")

        self.storage.mkdir(Path(dir_level1_path), recursive=True)
        self.storage.mkdir(Path(dir_level2_path), recursive=True)

        # Verify directories were created
        self.assertTrue(os.path.exists(dir_level1_path))
        self.assertTrue(os.path.exists(dir_level2_path))

        # Test write functionality by writing into file.
        # File is write_output.bin in dir_level1
        write_output_file = os.path.join(dir_level1_path, "write_output.bin")
        self.write_data_using_write(write_output_file)

        # Verify file was created and has correct content
        self.assertTrue(os.path.exists(write_output_file))
        with open(write_output_file, "rb") as f:
            content = f.read()
        self.assertEqual(content, self.expected_content)

        # Test stream_write functionality
        # File is stream_write_output.bin in dir_level2
        stream_write_output_file = os.path.join(
            dir_level2_path, "stream_write_output.bin"
        )
        self.write_data_using_stream_write(stream_write_output_file)

        # Verify file was created and has correct content
        self.assertTrue(os.path.exists(stream_write_output_file))
        with open(stream_write_output_file, "rb") as f:
            content = f.read()
        self.assertEqual(content, self.expected_content)

        # List the files and directories to test ls. Test ls at self.temp_dir, self.temp_dir/dir_level1, and self.temp_dir/dir_level1/dir_level2
        self.return_ls_check(
            [
                (self.temp_dir, ["dir_level1"]),
                (dir_level1_path, ["dir_level2", "write_output.bin"]),
                (dir_level2_path, ["stream_write_output.bin"]),
            ]
        )

        # Test rename by renaming stream_write_output.bin to renamed_stream_write.bin
        renamed_file = os.path.join(dir_level2_path, "renamed_stream_write.bin")
        self.storage.rename(Path(stream_write_output_file), Path(renamed_file))

        # Verify rename worked
        self.assertFalse(os.path.exists(stream_write_output_file))
        self.assertTrue(os.path.exists(renamed_file))

        # Verify ls shows the renamed file
        self.return_ls_check(
            [
                (dir_level2_path, ["renamed_stream_write.bin"]),
            ]
        )

        # Test delete by deleting the two files.
        self.storage.delete(Path(write_output_file))
        self.storage.delete(Path(renamed_file))

        # Verify files were deleted
        self.assertFalse(os.path.exists(write_output_file))
        self.assertFalse(os.path.exists(renamed_file))

        # Verify directories are now empty
        self.return_ls_check(
            [
                (dir_level1_path, ["dir_level2"]),
                (dir_level2_path, []),
            ]
        )

        # Test rmdir by deleting all the directories created for the test.
        self.storage.rmdir(Path(dir_level1_path))

        # Verify entire directory tree was removed
        self.assertFalse(os.path.exists(dir_level1_path))
        self.assertFalse(os.path.exists(dir_level2_path))

    def test_write_fails_if_parent_dir_not_created(self):
        """Test that write fails with FileNotFoundError if parent directory doesn't exist."""
        # Create a path to a file in a non-existent directory
        nonexistent_dir = os.path.join(self.temp_dir, "nonexistent_dir")
        test_file = os.path.join(nonexistent_dir, "test_file.bin")

        # Verify the parent directory doesn't exist
        self.assertFalse(os.path.exists(nonexistent_dir))

        # Test that write() fails with FileNotFoundError
        with pytest.raises(FileNotFoundError):
            self.storage.write(Path(test_file), b"test data")

        # Test that stream_write() also fails with FileNotFoundError
        with pytest.raises(FileNotFoundError):
            self.storage.stream_write(Path(test_file))

        # Verify the file was not created
        self.assertFalse(os.path.exists(test_file))

        # Now create the parent directory and verify writing works
        self.storage.mkdir(Path(nonexistent_dir))
        self.assertTrue(os.path.exists(nonexistent_dir))

        # Write should now succeed
        self.storage.write(Path(test_file), b"test data")
        self.assertTrue(os.path.exists(test_file))

        # Verify the content
        with open(test_file, "rb") as f:
            content = f.read()
        self.assertEqual(content, b"test data")

    def _populated_dir(self, name: str, file_name: str = "payload.bin") -> Path:
        path = Path(self.temp_dir) / name
        os.makedirs(path, exist_ok=True)
        (path / file_name).write_bytes(b"payload")
        return path

    def test_rename_directory_onto_absent_destination(self):
        """A directory rename onto an absent destination moves the contents."""
        src = self._populated_dir("src")
        dst = Path(self.temp_dir) / "dst"

        self.storage.rename(src, dst, is_directory=True)

        self.assertFalse(src.exists())
        self.assertEqual(os.listdir(dst), ["payload.bin"])

    def test_rename_directory_replaces_empty_destination(self):
        """An empty destination directory is unoccupied, so it is replaced."""
        src = self._populated_dir("src")
        dst = Path(self.temp_dir) / "dst"
        os.makedirs(dst)

        self.storage.rename(src, dst, is_directory=True)

        self.assertFalse(src.exists())
        # The contents land directly at dst, not nested under dst/src.
        self.assertEqual(os.listdir(dst), ["payload.bin"])

    def test_rename_directory_rejects_populated_destination(self):
        """A populated destination raises instead of nesting or merging."""
        src = self._populated_dir("src")
        dst = self._populated_dir("dst", file_name="existing.bin")

        with pytest.raises(OSError):
            self.storage.rename(src, dst, is_directory=True)

        # Neither side is touched: no nesting under dst, no merge, no deletion.
        self.assertEqual(os.listdir(src), ["payload.bin"])
        self.assertEqual(os.listdir(dst), ["existing.bin"])

    def test_rename_directory_rejects_file_destination(self):
        """A destination that is not a directory raises."""
        src = self._populated_dir("src")
        dst = Path(self.temp_dir) / "dst"
        dst.write_bytes(b"not a directory")

        with pytest.raises(OSError):
            self.storage.rename(src, dst, is_directory=True)

        self.assertEqual(dst.read_bytes(), b"not a directory")

    def test_rename_directory_across_filesystems_rejects_populated_destination(
        self,
    ):
        """The copy-based fallback enforces the same destination contract."""
        src = self._populated_dir("src")
        dst = self._populated_dir("dst", file_name="existing.bin")

        with _renames_across_filesystems():
            with pytest.raises(OSError):
                self.storage.rename(src, dst, is_directory=True)

        self.assertEqual(os.listdir(src), ["payload.bin"])
        self.assertEqual(os.listdir(dst), ["existing.bin"])

    def test_rename_directory_across_filesystems_copies_into_empty_destination(
        self,
    ):
        """The copy-based fallback still commits onto an unoccupied path."""
        src = self._populated_dir("src")
        dst = Path(self.temp_dir) / "dst"
        os.makedirs(dst)

        with _renames_across_filesystems():
            self.storage.rename(src, dst, is_directory=True)

        self.assertFalse(src.exists())
        self.assertEqual(os.listdir(dst), ["payload.bin"])

    def test_rename_file_rejects_directory_destination(self):
        """A file must never be dropped inside a directory that is in its way."""
        src = Path(self.temp_dir) / "src.bin"
        src.write_bytes(b"new")
        dst = Path(self.temp_dir) / "dst"
        os.makedirs(dst)

        with pytest.raises(OSError):
            self.storage.rename(src, dst)

        self.assertEqual(os.listdir(dst), [])
        self.assertEqual(src.read_bytes(), b"new")

    def test_rename_file_across_filesystems_replaces_existing_file(self):
        """The copy-based fallback keeps the file overwrite semantics."""
        src = Path(self.temp_dir) / "src.bin"
        dst = Path(self.temp_dir) / "dst.bin"
        src.write_bytes(b"new")
        dst.write_bytes(b"old")

        with _renames_across_filesystems():
            self.storage.rename(src, dst)

        self.assertFalse(src.exists())
        self.assertEqual(dst.read_bytes(), b"new")

    def test_rename_file_replaces_existing_file(self):
        """File renames stay an overwrite: the atomic-write pattern needs it."""
        src = Path(self.temp_dir) / "src.bin"
        dst = Path(self.temp_dir) / "dst.bin"
        src.write_bytes(b"new")
        dst.write_bytes(b"old")

        self.storage.rename(src, dst)

        self.assertFalse(src.exists())
        self.assertEqual(dst.read_bytes(), b"new")


# Tests of the O_DIRECT paths, which the storage uses only where O_DIRECT exists.
requires_o_direct = pytest.mark.skipif(
    filesystem._O_DIRECT is None,
    reason="the storage does not use O_DIRECT on this platform",
)


def _has_o_direct(fd: int) -> bool:
    """Whether ``fd`` has O_DIRECT set."""
    # fcntl is missing on Windows; only tests that require O_DIRECT call this.
    import fcntl

    return bool(fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_DIRECT)


@contextmanager
def _rejecting_direct_reads(file: io.RawIOBase) -> Iterator[None]:
    """Refuse every read of ``file`` while it has O_DIRECT set, as ext4 and XFS
    refuse unaligned ones."""
    real_readinto = file.readinto

    def readinto(buffer: Buffer) -> int | None:
        if _has_o_direct(file.fileno()):
            raise OSError(errno.EINVAL, "unaligned O_DIRECT read")
        return real_readinto(buffer)

    with mock.patch.object(file, "readinto", readinto):
        yield


@requires_o_direct
def test_direct_io_stream_falls_back_to_buffered_reads_on_einval(
    tmp_path: Path,
) -> None:
    path = tmp_path / "data.bin"
    data = os.urandom(10_000)
    path.write_bytes(data)
    storage = LocalFileSystemStorageConfig().create_storage()

    with storage.stream_read(
        path, ReadArgs(pre_read_full_file=False, direct_io=True)
    ) as stream:
        assert isinstance(stream, filesystem._DirectIOReader)
        direct_file = stream._file
        stream.seek(13)
        with _rejecting_direct_reads(direct_file):
            buffer = bytearray(1000)
            assert stream.readinto(buffer) == 1000
            assert bytes(buffer) == data[13:1013]
            # Later reads continue from the same position without O_DIRECT.
            assert stream.read(7) == data[1013:1020]
        assert not _has_o_direct(direct_file.fileno())
    assert not storage._try_direct_io


@requires_o_direct
def test_direct_io_refusal_is_remembered_by_the_storage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    paths = [tmp_path / f"data_{i}.bin" for i in range(3)]
    for path in paths:
        path.write_bytes(os.urandom(4096))
    storage = LocalFileSystemStorageConfig().create_storage()
    real_open = os.open
    direct_opens = []

    def reject_direct_open(path, flags, *args):
        if flags & os.O_DIRECT:
            direct_opens.append(path)
            raise OSError(errno.EINVAL, "O_DIRECT not supported")
        return real_open(path, flags, *args)

    with (
        mock.patch.object(filesystem.os, "open", reject_direct_open),
        caplog.at_level(logging.WARNING),
    ):
        for path in paths:
            with storage.stream_read(
                path, ReadArgs(pre_read_full_file=False, direct_io=True)
            ) as stream:
                assert stream.read() == path.read_bytes()

    # Only the first file tries O_DIRECT, and the refusal is logged once.
    assert direct_opens == [paths[0]]
    assert caplog.text.count("O_DIRECT open failed") == 1


@contextmanager
def _rejecting_direct_writes() -> Iterator[None]:
    """Refuse every write on an O_DIRECT descriptor, as ext4 and XFS refuse
    unaligned ones."""
    real_write = os.write
    real_pwrite = os.pwrite

    def write(fd: int, data: Buffer) -> int:
        if _has_o_direct(fd):
            raise OSError(errno.EINVAL, "O_DIRECT write rejected")
        return real_write(fd, data)

    def pwrite(fd: int, data: Buffer, offset: int) -> int:
        if _has_o_direct(fd):
            raise OSError(errno.EINVAL, "O_DIRECT pwrite rejected")
        return real_pwrite(fd, data, offset)

    with (
        mock.patch.object(filesystem.os, "write", write),
        mock.patch.object(_parallel_writer.os, "pwrite", pwrite),
    ):
        yield


@contextmanager
def _recording_direct_opens(*, refuse: bool) -> Iterator[list[str]]:
    """Record the paths opened with O_DIRECT, refusing those opens if asked."""
    real_open = os.open
    direct_opens: list[str] = []

    def open_(path: str, flags: int, *args: int) -> int:
        if flags & os.O_DIRECT:
            direct_opens.append(str(path))
            if refuse:
                raise OSError(errno.EINVAL, "O_DIRECT not supported")
        return real_open(path, flags, *args)

    with mock.patch.object(filesystem.os, "open", open_):
        yield direct_opens


@requires_o_direct
@pytest.mark.parametrize("write_workers", [1, 4])
def test_direct_io_write_falls_back_to_buffered_on_einval(
    tmp_path: Path, write_workers: int
) -> None:
    path = tmp_path / "data.pt"
    state = {"small": torch.arange(10.0), "large": torch.randn(1 << 20)}
    storage = LocalFileSystemStorageConfig(
        use_direct_io=True,
        write_workers=write_workers,
        write_chunk_bytes=64 * _DIRECT_IO_ALIGNMENT,
    ).create_storage()

    with _rejecting_direct_writes():
        with storage.stream_write(path) as stream:
            torch.save(state, stream)
            assert not _has_o_direct(stream.fileno())

    loaded = torch.load(path)
    assert loaded.keys() == state.keys()
    for key, tensor in state.items():
        assert torch.equal(loaded[key], tensor)


@pytest.mark.parametrize("use_direct_io", [True, False])
def test_write_to_missing_directory_raises_file_not_found(
    tmp_path: Path, use_direct_io: bool
) -> None:
    path = tmp_path / "missing" / "data.bin"
    config = LocalFileSystemStorageConfig(use_direct_io=use_direct_io)
    storage = config.create_storage()

    with pytest.raises(FileNotFoundError):
        storage.write(path, b"data")
    with pytest.raises(FileNotFoundError):
        storage.stream_write(path)


@requires_o_direct
@pytest.mark.parametrize("write_workers", [1, 4])
def test_direct_io_write_refusal_is_remembered_by_the_storage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, write_workers: int
) -> None:
    paths = [tmp_path / f"data_{i}.bin" for i in range(3)]
    storage = LocalFileSystemStorageConfig(
        use_direct_io=True, write_workers=write_workers
    ).create_storage()
    payload_size = 2 * _DIRECT_IO_ALIGNMENT

    with (
        _recording_direct_opens(refuse=False) as direct_opens,
        _rejecting_direct_writes(),
        caplog.at_level(logging.WARNING),
    ):
        for i, path in enumerate(paths):
            storage.write(path, bytes([i]) * payload_size)

    for i, path in enumerate(paths):
        assert path.read_bytes() == bytes([i]) * payload_size
    # Only the first file tries O_DIRECT, and the refusal is logged once.
    assert direct_opens == [str(paths[0])]
    assert caplog.text.count("O_DIRECT write failed") == 1


@requires_o_direct
@pytest.mark.parametrize("refused_first", ["read", "write"])
def test_direct_io_refusal_covers_reads_and_writes(
    tmp_path: Path, refused_first: str
) -> None:
    path = tmp_path / "data.bin"
    path.write_bytes(os.urandom(4096))
    storage = LocalFileSystemStorageConfig(use_direct_io=True).create_storage()

    def read() -> None:
        with storage.stream_read(
            path, ReadArgs(pre_read_full_file=False, direct_io=True)
        ) as stream:
            stream.read()

    def write() -> None:
        storage.write(path, os.urandom(4096))

    operations = [read, write] if refused_first == "read" else [write, read]
    with _recording_direct_opens(refuse=True) as direct_opens:
        for operation in operations:
            operation()

    # The refusal in one direction stops O_DIRECT attempts in the other.
    assert direct_opens == [str(path)]


def test_file_exists_answers_for_a_file_name(tmp_path: Path) -> None:
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()
    (tmp_path / "manifest.json").write_bytes(b"{}")
    assert storage.file_exists(tmp_path / "manifest.json")
    assert not storage.file_exists(tmp_path / "manifest.json.gz")
    # A directory passed by mistake is not a file, as on an object store.
    assert storage.exists(tmp_path)
    assert not storage.file_exists(tmp_path)


def test_storage_config_validates_write_settings() -> None:
    with pytest.raises(ValueError, match="write_workers"):
        LocalFileSystemStorageConfig(write_workers=0)
    with pytest.raises(ValueError, match="write_chunk_bytes"):
        LocalFileSystemStorageConfig(write_chunk_bytes=0)
    with pytest.raises(ValueError, match="write_chunk_bytes"):
        LocalFileSystemStorageConfig(write_chunk_bytes=_DIRECT_IO_ALIGNMENT + 1)


def test_parallel_writer_round_trip_multiple_chunks(tmp_path: Path) -> None:
    path = tmp_path / "weights.pt"
    chunk_bytes = 2 * _DIRECT_IO_ALIGNMENT
    storage = LocalFileSystemStorageConfig(
        use_direct_io=False, write_workers=4, write_chunk_bytes=chunk_bytes
    ).create_storage()
    state = {f"w{i}": torch.randn(128, 128) for i in range(8)}

    with storage.stream_write(path) as stream:
        assert isinstance(stream, _ParallelFileWriter)
        torch.save(state, stream)
        assert stream._pool is not None

    loaded = torch.load(path, weights_only=True)
    assert loaded.keys() == state.keys()
    for k, v in state.items():
        assert torch.equal(loaded[k], v)


def test_parallel_writer_lazy_pool_for_small_files(tmp_path: Path) -> None:
    path = tmp_path / "small.bin"
    storage = LocalFileSystemStorageConfig(
        use_direct_io=False,
        write_workers=4,
        write_chunk_bytes=4 * _DIRECT_IO_ALIGNMENT,
    ).create_storage()

    with storage.stream_write(path) as stream:
        assert isinstance(stream, _ParallelFileWriter)
        stream.write(b"tiny payload")
        assert stream._pool is None

    assert path.read_bytes() == b"tiny payload"


@requires_o_direct
def test_parallel_writer_unaligned_tail_preserves_direct_io_for_later_files(
    tmp_path: Path,
) -> None:
    small_path = tmp_path / "small.bin"
    large_path = tmp_path / "large.bin"
    storage = LocalFileSystemStorageConfig(
        use_direct_io=True,
        write_workers=4,
        write_chunk_bytes=2 * _DIRECT_IO_ALIGNMENT,
    ).create_storage()

    with _recording_direct_opens(refuse=False) as direct_opens:
        # Small unaligned file clears O_DIRECT only on its own fd.
        storage.write(small_path, b"x" * 1000)
        assert storage._try_direct_io
        # Subsequent file still opens with O_DIRECT.
        payload = os.urandom(3 * _DIRECT_IO_ALIGNMENT + 123)
        storage.write(large_path, payload)

    assert direct_opens == [str(small_path), str(large_path)]
    assert small_path.read_bytes() == b"x" * 1000
    assert large_path.read_bytes() == payload


@requires_o_direct
def test_parallel_writer_concurrent_einval_fallback(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = tmp_path / "concurrent.bin"
    chunk_bytes = 2 * _DIRECT_IO_ALIGNMENT
    storage = LocalFileSystemStorageConfig(
        use_direct_io=True, write_workers=4, write_chunk_bytes=chunk_bytes
    ).create_storage()
    payload = os.urandom(8 * chunk_bytes + 333)
    real_pwrite = os.pwrite
    barrier = threading.Barrier(2)
    tripped = threading.Event()

    def racing_pwrite(fd: int, data: Buffer, offset: int) -> int:
        if _has_o_direct(fd):
            if not tripped.is_set():
                try:
                    barrier.wait(timeout=2.0)
                except threading.BrokenBarrierError:
                    pass
                tripped.set()
            raise OSError(errno.EINVAL, "O_DIRECT rejected concurrently")
        return real_pwrite(fd, data, offset)

    with (
        mock.patch.object(_parallel_writer.os, "pwrite", racing_pwrite),
        caplog.at_level(logging.WARNING),
    ):
        storage.write(path, payload)

    assert path.read_bytes() == payload
    assert not storage._try_direct_io
    assert caplog.text.count("O_DIRECT write failed") == 1


def test_parallel_writer_seek_flush_and_close(tmp_path: Path) -> None:
    path = tmp_path / "seek.bin"
    chunk_bytes = _DIRECT_IO_ALIGNMENT
    storage = LocalFileSystemStorageConfig(
        use_direct_io=False, write_workers=2, write_chunk_bytes=chunk_bytes
    ).create_storage()

    stream = storage.stream_write(path)
    assert isinstance(stream, _ParallelFileWriter)
    initial = b"A" * (2 * chunk_bytes + 50)
    stream.write(initial)
    assert stream.tell() == len(initial)
    stream.flush()

    assert stream.seek(10, io.SEEK_SET) == 10
    stream.write(b"HELLO")
    assert stream.seek(5, io.SEEK_CUR) == 20
    stream.write(b"WORLD")
    assert stream.seek(-5, io.SEEK_END) == len(initial) - 5
    stream.write(b"END!!")
    stream.close()
    # Second close is a no-op.
    stream.close()

    with pytest.raises(ValueError, match="closed"):
        stream.write(b"nope")

    expected = bytearray(initial)
    expected[10:15] = b"HELLO"
    expected[20:25] = b"WORLD"
    expected[-5:] = b"END!!"
    assert path.read_bytes() == bytes(expected)


def test_parallel_writer_propagates_worker_error_and_closes_fd(tmp_path: Path) -> None:
    path = tmp_path / "fail.bin"
    chunk_bytes = _DIRECT_IO_ALIGNMENT
    storage = LocalFileSystemStorageConfig(
        use_direct_io=False, write_workers=2, write_chunk_bytes=chunk_bytes
    ).create_storage()
    real_pwrite = os.pwrite
    calls = 0

    def failing_pwrite(fd: int, data: Buffer, offset: int) -> int:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real_pwrite(fd, data, offset)

    with mock.patch.object(_parallel_writer.os, "pwrite", failing_pwrite):
        stream = storage.stream_write(path)
        assert isinstance(stream, _ParallelFileWriter)
        fd = stream.fileno()
        with pytest.raises(OSError, match="No space left on device"):
            try:
                stream.write(b"x" * (4 * chunk_bytes))
            finally:
                stream.close()

    assert stream.closed
    with pytest.raises(OSError) as exc_info:
        os.fstat(fd)
    assert exc_info.value.errno == errno.EBADF


@pytest.mark.parametrize("use_direct_io", [True, False])
def test_fuse_mount_skips_parallel_writer(tmp_path: Path, use_direct_io: bool) -> None:
    path = tmp_path / "fuse_file.bin"
    storage = LocalFileSystemStorageConfig(
        use_direct_io=use_direct_io, write_workers=8
    ).create_storage()

    with mock.patch.object(filesystem, "_is_fuse", return_value=True):
        with storage.stream_write(path) as stream:
            assert isinstance(stream, io.BufferedWriter)
            stream.write(b"fuse sequential payload")

    assert path.read_bytes() == b"fuse sequential payload"
