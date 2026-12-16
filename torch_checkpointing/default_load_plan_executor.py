# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
The default ``LoadPlanExecutor``: reads source checkpoint files and copies the
planned chunks into their target tensors.
"""

import contextlib
import io
import logging
import os
import queue
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from enum import auto, Enum
from pathlib import Path
from typing import Any

import torch
from torch.distributed.tensor import DTensor
from typing_extensions import override

from . import _pin_memory_utils as pin_memory_utils
from .checkpoint_layout import (
    LayoutInfo,
    SafetensorsSerialization,
    TorchSerialization,
)
from .distributed_metadata import DistributedItemMetadata
from .hf.metadata import HuggingFaceSafetensorsItemMetadata
from .load_plan_executor import LoadExecutionContext, LoadPlanExecutor
from .logging_utils import EventLogger, EventType
from .resharding import LoadPlan, ReshardingInfo
from .resharding_utils import (
    convert_nested_path_dict_to_fqn,
    dedupe_aliased_targets,
    get_fqn_from_nested_path,
)
from .safetensors_metadata import SafetensorsFileMetadata
from .storage.base_storage import ReadArgs, Storage
from .storage.torch_serialization import load_torch_serialized_from_storage
from .types import CheckpointPath, ItemKey, NestedPath
from .walk_utils import walk_checkpoint_structure

logger: logging.Logger = logging.getLogger(__name__)

# Source files read concurrently per host when the executor does not set
# ``file_read_workers``. Ranks on a host share its storage client and network
# link, so each local rank reads an equal share. Too few reads in flight leave
# the link idle while each waits on latency: filling it takes about host read
# bandwidth / one read's throughput. Clients that read ahead into a fixed cache
# start evicting each other past cache size / read-ahead window.
DEFAULT_READS_IN_FLIGHT_PER_HOST: int = 24
# Source files each rank reads concurrently when ``LOCAL_WORLD_SIZE`` is unset or
# not a positive integer, so the number of ranks sharing the host is unknown.
DEFAULT_FILE_READ_WORKERS: int = 8
# Size of each host buffer that offset reads stream contiguous slices through,
# when the executor does not set ``read_chunk_bytes``.
DEFAULT_READ_CHUNK_BYTES: int = 64 << 20
# Bytes in a complex128 element, the widest torch dtype, so a chunk this large
# holds one element of any source.
_MIN_READ_CHUNK_BYTES: int = 16

# A load plan bound to a destination path and a source FQN.
_BoundLoadPlan = tuple[NestedPath, str, LoadPlan]

__all__ = ["DefaultLoadPlanExecutor", "ReshardingReadStrategy"]


def _default_file_read_workers() -> int:
    # Assumes the host runs only this job and every local rank is a trainer that
    # loads at the same time; set ``file_read_workers`` on the executor otherwise.
    local_world_size = os.environ.get("LOCAL_WORLD_SIZE", "")
    if not local_world_size.isdigit() or int(local_world_size) < 1:
        return DEFAULT_FILE_READ_WORKERS
    return max(1, DEFAULT_READS_IN_FLIGHT_PER_HOST // int(local_world_size))


class ReshardingReadStrategy(Enum):
    """How DefaultLoadPlanExecutor reads source checkpoint files."""

    AUTO = auto()
    OFFSET = auto()
    FULL_FILE = auto()


def _read_exact(stream: io.RawIOBase, offset: int, buffer: memoryview) -> None:
    stream.seek(offset)
    if stream.tell() != offset:
        raise OSError(f"Failed to seek to checkpoint offset {offset}")

    bytes_read = 0
    while bytes_read < len(buffer):
        count = stream.readinto(buffer[bytes_read:])
        if not count:
            raise EOFError(
                f"Expected {len(buffer)} bytes at checkpoint offset {offset}, "
                f"but read {bytes_read}"
            )
        bytes_read += count


def _validate_offset_read_archive(stream: io.RawIOBase) -> None:
    """Require a seekable torch archive whose records are stored uncompressed."""
    try:
        if not stream.seekable():
            raise NotImplementedError("Checkpoint stream is not seekable")
        with zipfile.ZipFile(stream) as archive:
            if any(
                member.compress_type != zipfile.ZIP_STORED
                for member in archive.infolist()
            ):
                raise NotImplementedError("Checkpoint archive contains compressed data")
        stream.seek(0)
    except (io.UnsupportedOperation, zipfile.BadZipFile) as error:
        raise NotImplementedError(
            "Checkpoint is not a seekable, uncompressed torch archive"
        ) from error


def _collect_leaf_values(item_key: str, value: Any) -> dict[NestedPath, Any]:
    """Collect checkpoint leaves keyed by their NestedPath.

    Args:
        item_key: The checkpoint item key.
        value: Nested checkpoint value to walk.

    Returns:
        Dictionary mapping NestedPath to leaf values.
    """
    result: dict[NestedPath, Any] = {}

    def _collect(path: CheckpointPath, obj: Any, _: Any) -> Any:
        result[path.nested_path] = obj
        return obj

    walk_checkpoint_structure(
        item_key=item_key,
        source=value,
        target=None,
        leaf_fn=_collect,
    )
    return result


def _flatten_state_dict(item_key: str, value: Any) -> dict[str, Any]:
    """Flatten a checkpoint value to dot-separated keys.

    Args:
        item_key: The checkpoint item key.
        value: Nested checkpoint value to flatten.

    Returns:
        Flat dictionary with dot-separated keys.
    """
    path_to_value = _collect_leaf_values(item_key, value)
    flattened, _ = convert_nested_path_dict_to_fqn(path_to_value)
    return flattened


def _raise_on_unread_sources(
    layout_info: LayoutInfo,
    rank_plans: Sequence[_BoundLoadPlan],
    read_fqns: set[str],
) -> None:
    """Raise if a planned source tensor was in none of the source rank's files."""
    unread_fqns = {source_fqn for _, source_fqn, _ in rank_plans} - read_fqns
    if unread_fqns:
        raise KeyError(
            f"Source tensors {sorted(unread_fqns)} are in none of "
            f"{layout_info.part_file_paths()}"
        )


def _unwrap_dtensor(value: torch.Tensor) -> torch.Tensor:
    return value._local_tensor if isinstance(value, DTensor) else value


def _slice_tensor(
    tensor: torch.Tensor, offsets: Sequence[int], sizes: Sequence[int]
) -> torch.Tensor:
    return tensor[tuple(slice(o, o + s) for o, s in zip(offsets, sizes, strict=True))]


def _validate_source_slice_bounds(
    source_shape: tuple[int, ...],
    source_fqn: str,
    load_plan: LoadPlan,
) -> None:
    if not (
        len(load_plan.src_offsets) == len(load_plan.src_sizes) == len(source_shape)
    ):
        raise ValueError(f"Load plan rank does not match source tensor {source_fqn!r}")

    for dimension, (source_size, offset, size) in enumerate(
        zip(source_shape, load_plan.src_offsets, load_plan.src_sizes)
    ):
        if source_size < 0 or offset < 0 or size < 0 or offset + size > source_size:
            raise ValueError(
                f"Source slice for {source_fqn!r} is out of bounds in "
                f"dimension {dimension}: offset={offset}, size={size}, "
                f"source_size={source_size}"
            )


def _validate_plans(item_key: ItemKey, resharding_info: ReshardingInfo) -> None:
    """Reject plans that are not plain copies into writable local tensors."""
    for path, load_plans in resharding_info.nested_path_to_load_plans.items():
        target = resharding_info.nested_path_to_target_tensors[path]
        checkpoint_path = CheckpointPath(item_key, path)
        if isinstance(target, DTensor):
            raise ValueError(
                f"Target '{checkpoint_path}' is a DTensor, not its local tensor"
            )
        if target.is_meta or target.layout is not torch.strided:
            raise ValueError(
                f"Target '{checkpoint_path}' has no strided storage to load into "
                f"(device={target.device}, layout={target.layout})"
            )
        for load_plan in load_plans:
            _validate_load_plan(checkpoint_path, tuple(target.shape), load_plan)


def _validate_load_plan(
    checkpoint_path: CheckpointPath,
    target_shape: tuple[int, ...],
    load_plan: LoadPlan,
) -> None:
    transpose_dims = load_plan.transpose_dims
    if transpose_dims and not all(i == d for i, d in enumerate(transpose_dims)):
        raise NotImplementedError(
            f"Load plan for '{checkpoint_path}' permutes source dimensions "
            f"(transpose_dims={transpose_dims}), which "
            "DefaultLoadPlanExecutor does not support"
        )
    if load_plan.sizes != load_plan.src_sizes:
        raise ValueError(
            f"Load plan for '{checkpoint_path}' copies a source chunk of shape "
            f"{load_plan.src_sizes} into a target chunk of shape {load_plan.sizes}"
        )
    if not (len(load_plan.offsets) == len(load_plan.sizes) == len(target_shape)):
        raise ValueError(
            f"Load plan rank does not match target tensor '{checkpoint_path}' of shape "
            f"{target_shape}"
        )
    for dimension, (target_size, offset, size) in enumerate(
        zip(target_shape, load_plan.offsets, load_plan.sizes)
    ):
        if offset < 0 or size < 0 or offset + size > target_size:
            raise ValueError(
                f"Target slice for '{checkpoint_path}' is out of bounds in dimension "
                f"{dimension}: offset={offset}, size={size}, "
                f"target_size={target_size}"
            )


def _validate_offset_read_source(
    source: torch.Tensor, source_fqn: str, load_plan: LoadPlan
) -> None:
    if type(source) not in (torch.Tensor, torch.nn.Parameter) or not source.is_meta:
        raise NotImplementedError(f"Source {source_fqn!r} is not a plain tensor")
    if source.layout is not torch.strided:
        raise NotImplementedError(
            f"Source {source_fqn!r} does not use a strided storage"
        )
    if source.is_quantized:
        raise NotImplementedError(f"Source {source_fqn!r} is quantized")
    _validate_source_slice_bounds(tuple(source.shape), source_fqn, load_plan)


def _source_slice_byte_range(
    source: torch.Tensor, source_fqn: str, load_plan: LoadPlan
) -> tuple[int, int]:
    """Return the half-open byte range of a non-empty slice within the file."""
    checkpoint_offset = getattr(source.untyped_storage(), "_checkpoint_offset", None)
    if checkpoint_offset is None:
        raise NotImplementedError(f"Source {source_fqn!r} has no checkpoint offset")

    strides = source.stride()
    first_element = source.storage_offset() + sum(
        offset * stride for offset, stride in zip(load_plan.src_offsets, strides)
    )
    # Span from the first wanted element through the last, read in one go.
    # For a contiguous source this never exceeds the tensor itself, so the
    # worst case matches reading the whole tensor.
    span = 1 + sum(
        (size - 1) * stride for size, stride in zip(load_plan.src_sizes, strides)
    )
    start = checkpoint_offset + first_element * source.element_size()
    return start, start + span * source.element_size()


def _copy_strided(
    stream: io.RawIOBase,
    start: int,
    strides: Sequence[int],
    source: torch.Tensor,
    target: torch.Tensor,
    chunk: torch.Tensor,
) -> None:
    """Copy the slice of ``source`` at file byte ``start`` into ``target``.

    The slice has ``target``'s shape and ``source``'s element ``strides``. It is
    read through ``chunk`` a block of whole rows at a time.
    """
    element_size = source.element_size()
    rows = target.shape[0]
    # Bytes from the start of one row to the start of the next.
    row_stride = strides[0] * element_size
    # Bytes from a row's first element to its last. In a 2-D slice of a
    # row-major tensor that is just the row's own elements, but with more
    # dimensions a row is a block, and skipping columns leaves gaps inside it.
    #
    # For example, take columns 1-2 of a (2, 3, 4) float32 tensor src, stored
    # as a to x. Each row of the slice is one (3, 4) block, src[0] or src[1],
    # with the wanted columns in brackets:
    #
    #   src[0, 0]:  a [b  c] d        src[1, 0]:  m [n  o] p
    #   src[0, 1]:  e [f  g] h        src[1, 1]:  q [r  s] t
    #   src[0, 2]:  i [j  k] l        src[1, 2]:  u [v  w] x
    #
    # Row 0 is src[0]. Each of src[0, 0], src[0, 1] and src[0, 2] has a run of
    # two wanted floats (b c, f g, j k), so there are three 8-byte runs. Each
    # src[0, i] is 4 floats long, so the runs start 16 bytes apart in the file.
    # row_span covers two of those 16-byte steps plus the last 8-byte run,
    # 2 * 16 + 8 = 40 bytes:
    #
    #   file:   a  b  c  d  e  f  g  h  i  j  k  l  m  ...
    #              b  c        f  g        j  k
    #             [--- row_span = 40 bytes ----]
    row_span = element_size * (
        1
        + sum(
            (size - 1) * stride for size, stride in zip(target.shape[1:], strides[1:])
        )
    )
    # If even one row does not fit in the chunk, copy each row on its own, one
    # dimension down: target[row] and strides[1:] drop the first dimension, and
    # each row starts row_stride bytes after the previous one. This bottoms out
    # at single elements, which always fit.
    if row_span > chunk.numel():
        for row in range(rows):
            _copy_strided(
                stream=stream,
                start=start + row * row_stride,
                strides=strides[1:],
                source=source,
                target=target[row],
                chunk=chunk,
            )
        return

    # Picture the chunk as one large buffer that we want to fit as many whole
    # rows of the slice into as possible, so each read covers as much of the
    # slice as it can. Reads hold whole rows because as_strided can only
    # describe a regular grid, with every row the same length and the same
    # distance apart. A read that stopped partway through a row would end in a
    # partial row, which no single shape and strides can describe.
    #
    # To count the rows, set aside row_span for the last row, which needs no
    # gap after it. Split what is left of the chunk into row_stride pieces,
    # each a row plus its gap, and count them. Then add the last row back.
    #
    # For example, columns 1-2 of a (4, 3) tensor have a row_span of 2 elements
    # (b c) and a row_stride of 3 (b to e). An 8-element chunk sets aside 2 for
    # the last row and fits (8 - 2) // 3 = 2 row_strides in the other 6, so it
    # holds 3 rows. * marks the slice's elements; d and g are gaps:
    #
    #   file:   a   b   c   d   e   f   g   h   i   j   k   l
    #               *   *       *   *       *   *       *   *
    #
    #   chunk:  [ b   c   d | e   f   g | h   i ]
    #             *   *       *   *       *   *
    #           |___________|___________|_______|
    #            row_stride  row_stride  row_span
    rows_per_chunk = (
        rows
        if row_stride == 0
        else min(rows, (chunk.numel() - row_span) // row_stride + 1)
    )
    for first_row in range(0, rows, rows_per_chunk):
        end_row = min(first_row + rows_per_chunk, rows)
        piece = chunk[: (end_row - first_row - 1) * row_stride + row_span]
        _read_exact(stream, start + first_row * row_stride, memoryview(piece.numpy()))
        view = piece.view(source.dtype).as_strided(
            (end_row - first_row, *target.shape[1:]), strides
        )
        if source.is_conj():
            view = view.conj()
        if source.is_neg():
            view = view._neg_view()
        # Blocking, so the chunk can be refilled or unpinned once it returns.
        target[first_row:end_row].copy_(view)


def _copy_source_tensor_slice(
    stream: io.RawIOBase,
    source: torch.Tensor,
    source_fqn: str,
    load_plan: LoadPlan,
    target: torch.Tensor,
    chunk: torch.Tensor,
) -> None:
    """Copy one slice of ``source`` into ``target`` through ``chunk``."""
    source = _unwrap_dtensor(source)
    _validate_offset_read_source(source, source_fqn, load_plan)
    if target.numel() == 0:
        return

    start, _ = _source_slice_byte_range(source, source_fqn, load_plan)
    strides = source.stride()
    if target.dim() == 0:
        target, strides = target.view(1), (1,)
    # Walk the source in file order, largest stride first, so a source saved
    # transposed or permuted is read in whole runs instead of re-reading the
    # interleaved rows. The permuted target is a view, so each element still
    # lands in its own place.
    order = sorted(range(len(strides)), key=lambda dim: -strides[dim])
    target = target.permute(order)
    strides = tuple(strides[dim] for dim in order)
    _copy_strided(stream, start, strides, source, target, chunk)


@contextlib.contextmanager
def _chunk_pool(
    count: int, chunk_bytes: int, pin: bool
) -> Iterator[queue.SimpleQueue[torch.Tensor]]:
    """A queue of ``count`` buffers of ``chunk_bytes``, pinned until exit if ``pin``.

    Call it on the caller's thread, not in a worker: pinning on a thread whose
    device was never set creates a context on device 0.
    """
    chunks: queue.SimpleQueue[torch.Tensor] = queue.SimpleQueue()
    pinned: list[torch.Tensor] = []
    try:
        for _ in range(count):
            chunk = torch.empty(chunk_bytes, dtype=torch.uint8)
            if pin:
                pin_memory_utils.pin_memory(chunk.data_ptr(), chunk.nbytes)
                pinned.append(chunk)
            chunks.put(chunk)
        yield chunks
    finally:
        for chunk in pinned:
            pin_memory_utils.unpin_memory(chunk.data_ptr())


class DefaultLoadPlanExecutor(LoadPlanExecutor):
    """Reads each item's source files and copies the planned chunks into its targets.

    Items are loaded one after another, in the order given. Within an item,
    source files are read concurrently. Each target path identifies the source
    tensor by its canonical FQN; this executor does not remap names.

    Each load plan must be a plain copy: ``transpose_dims`` empty or the
    identity, and source and target chunks of the same shape, inside a local,
    strided target tensor. Targets may be views, contiguous or not. Every plan of
    every item is checked before any file is read; a plan that permutes source
    dimensions raises ``NotImplementedError``, and any other unsupported plan
    raises ``ValueError``.

    Args:
        read_strategy: Whether to use offset reads, full-file reads, or try
            offset reads and fall back to full-file reads when unsupported.
        file_read_workers: Number of source files read concurrently. None
            splits a per-host default across ``LOCAL_WORLD_SIZE`` ranks, or uses
            ``DEFAULT_FILE_READ_WORKERS`` if it is unset or invalid. Set 1 to read one file
            at a time.
        read_chunk_bytes: Size of each host buffer that offset reads go
            through; each file read concurrently holds one. Larger chunks mean
            fewer, larger reads, at the cost of more host memory, pinned when
            the targets are on an accelerator. It must be at least 16 bytes, the
            size of a ``complex128`` element, to hold one element of any source
            tensor.
    """

    def __init__(
        self,
        *,
        read_strategy: ReshardingReadStrategy = ReshardingReadStrategy.AUTO,
        file_read_workers: int | None = None,
        read_chunk_bytes: int = DEFAULT_READ_CHUNK_BYTES,
    ) -> None:
        if file_read_workers is not None and file_read_workers < 1:
            raise ValueError(
                f"file_read_workers must be at least 1, got {file_read_workers}"
            )
        if read_chunk_bytes < _MIN_READ_CHUNK_BYTES:
            raise ValueError(
                f"read_chunk_bytes must be at least {_MIN_READ_CHUNK_BYTES}, "
                f"got {read_chunk_bytes}"
            )
        self._read_chunk_bytes = read_chunk_bytes
        self._read_strategy = read_strategy
        self._file_read_workers = (
            _default_file_read_workers()
            if file_read_workers is None
            else file_read_workers
        )

    @override
    def execute(
        self,
        items: Mapping[ItemKey, ReshardingInfo],
        context: LoadExecutionContext,
    ) -> None:
        event_logger = EventLogger()
        for item_key, resharding_info in items.items():
            _validate_plans(item_key, resharding_info)
        for item_key, resharding_info in items.items():
            if not resharding_info.nested_path_to_load_plans:
                logger.warning("No load plans generated for item %r", item_key)
                continue
            self._execute_item(
                context.checkpoint_path,
                context.source_metadata[item_key],
                item_key,
                resharding_info,
                context.storage,
            )
            logger.info(
                f"Done reading planned data for {item_key}.",
                extra=event_logger(
                    EventType.LOG_METRIC,
                    metric_name=f"train.checkpoint_read.execute.filesystem.{item_key}.read.latency_ms",
                ),
            )

    def _execute_item(
        self,
        source_path: Path,
        source_metadata: DistributedItemMetadata,
        item_key: str,
        resharding_info: ReshardingInfo,
        storage: Storage,
    ) -> None:
        """Execute load plans by reading source files and copying data into target.

        Groups load plans by source rank, then reads and copies the planned
        source data into the bound target tensors.

        Args:
            source_path: Base path to the source checkpoint directory.
            source_metadata: Source checkpoint metadata for this item.
            item_key: The checkpoint item key being loaded.
            resharding_info: The load plans and the target tensors they fill.
            storage: Storage backend for reading checkpoint files.
        """
        target_tensors = {
            path: resharding_info.nested_path_to_target_tensors[path]
            for path in resharding_info.nested_path_to_load_plans
        }
        _, nested_path_to_load_plans, aliased_paths = dedupe_aliased_targets(
            target_tensors,
            resharding_info.nested_path_to_load_plans,
        )
        # Aliased targets share memory, so concurrent reads could race on it.
        # Read one file at a time whenever any are found.
        file_read_workers = 1 if aliased_paths else self._file_read_workers
        if aliased_paths:
            logger.warning(
                "Loading %d aliased target(s) once, from the last path that "
                "shares each tensor, reading one file at a time: %s",
                len(aliased_paths),
                ", ".join(
                    f"{get_fqn_from_nested_path(dropped)} -> "
                    f"{get_fqn_from_nested_path(kept)}"
                    for dropped, kept in aliased_paths
                ),
            )

        # Group load plans by source rank, resolving the FQN once per path.
        plans_by_rank: dict[int, list[_BoundLoadPlan]] = {}
        for nested_path, load_plans in nested_path_to_load_plans.items():
            source_fqn = get_fqn_from_nested_path(nested_path)
            for lp in load_plans:
                if lp.src_rank not in plans_by_rank:
                    plans_by_rank[lp.src_rank] = []
                plans_by_rank[lp.src_rank].append((nested_path, source_fqn, lp))
        if not plans_by_rank:
            return

        source_layouts_by_rank = {
            src_rank: source_metadata.get_layout_info(src_rank, item_key)
            for src_rank in plans_by_rank
        }
        # A Hugging Face export's metadata already parsed every shard header.
        shard_headers = (
            source_metadata.shard_headers
            if isinstance(source_metadata, HuggingFaceSafetensorsItemMetadata)
            else {}
        )
        self._execute_load_plans_with_read_strategy(
            self._read_strategy,
            source_path,
            source_layouts_by_rank,
            item_key,
            plans_by_rank,
            target_tensors,
            storage,
            file_read_workers,
            shard_headers,
        )

    def _execute_load_plans_with_read_strategy(
        self,
        read_strategy: ReshardingReadStrategy,
        source_path: Path,
        source_layouts_by_rank: dict[int, LayoutInfo],
        item_key: str,
        plans_by_rank: dict[int, list[_BoundLoadPlan]],
        target_tensors: dict[NestedPath, torch.Tensor],
        storage: Storage,
        file_read_workers: int,
        shard_headers: dict[int, SafetensorsFileMetadata],
    ) -> None:
        # Worker threads start on the default stream. Copy on the caller's
        # current stream so the writes are ordered after its pending work on the
        # targets. Assumes accelerator targets are on the current device.
        on_accelerator = any(
            target_tensors[path].device.type != "cpu"
            for rank_plans in plans_by_rank.values()
            for path, _, _ in rank_plans
        )
        caller_stream = torch.accelerator.current_stream() if on_accelerator else None

        def read_with_offsets(src_rank: int) -> bool:
            """Return False if the files must be read in full instead."""
            layout_info = source_layouts_by_rank[src_rank]
            rank_plans = plans_by_rank[src_rank]
            read_fqns: set[str] = set()
            part_paths = layout_info.part_file_paths()
            current_path = source_path / part_paths[0]
            # A worker reads one source rank's files, one at a time, and holds one
            # chunk for them.
            chunk = chunks.get()
            try:
                for part_file_path in part_paths:
                    current_path = source_path / part_file_path
                    read_fqns |= self._copy_source_slices_with_offset_reads(
                        current_path,
                        layout_info,
                        item_key,
                        rank_plans,
                        target_tensors,
                        storage,
                        chunk,
                        caller_stream,
                        shard_headers.get(src_rank),
                    )
                _raise_on_unread_sources(layout_info, rank_plans, read_fqns)
                return True
            except NotImplementedError as error:
                if read_strategy is ReshardingReadStrategy.OFFSET:
                    raise
                logger.warning(
                    "Offset reads unavailable for %s; reading it in full: %s",
                    current_path,
                    error,
                )
                return False
            except Exception:
                # Only the first failure is raised to the caller; log every one.
                logger.exception("Reading %s failed", current_path)
                raise
            finally:
                chunks.put(chunk)

        full_file_ranks = list(plans_by_rank)
        if read_strategy is not ReshardingReadStrategy.FULL_FILE:
            # A worker reads one source rank's files, so more workers than source ranks
            # would only pin chunks that no worker can use.
            max_workers = min(file_read_workers, len(plans_by_rank))
            # One chunk per worker, so no worker waits for one. The pool exits
            # after the workers, so no chunk is unpinned while one is in use.
            with (
                _chunk_pool(
                    max_workers, self._read_chunk_bytes, pin=caller_stream is not None
                ) as chunks,
                ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="ckpt-read"
                ) as pool,
            ):
                try:
                    read = list(pool.map(read_with_offsets, plans_by_rank))
                except BaseException:
                    # The load has failed, so skip the files not yet started.
                    pool.shutdown(cancel_futures=True)
                    raise
            full_file_ranks = [
                src_rank for src_rank, done in zip(plans_by_rank, read) if not done
            ]

        # A full-file read holds the whole file in memory, so read these one at a
        # time to bound memory regardless of file_read_workers.
        for src_rank in full_file_ranks:
            layout_info = source_layouts_by_rank[src_rank]
            rank_plans = plans_by_rank[src_rank]
            read_fqns: set[str] = set()
            for part_file_path in layout_info.part_file_paths():
                source_slices = self._read_source_slices_with_full_file_read(
                    source_path / part_file_path,
                    layout_info,
                    item_key,
                    rank_plans,
                    storage,
                )
                for nested_path, source_fqn, load_plan, src_data in source_slices:
                    _slice_tensor(
                        target_tensors[nested_path], load_plan.offsets, load_plan.sizes
                    ).copy_(src_data)
                    read_fqns.add(source_fqn)
            _raise_on_unread_sources(layout_info, rank_plans, read_fqns)

    def _copy_source_slices_with_offset_reads(
        self,
        file_path: Path,
        layout_info: LayoutInfo,
        item_key: str,
        rank_plans: Sequence[_BoundLoadPlan],
        target_tensors: dict[NestedPath, torch.Tensor],
        storage: Storage,
        chunk: torch.Tensor,
        caller_stream: torch.Stream | None,
        safetensors_header: SafetensorsFileMetadata | None = None,
    ) -> set[str]:
        """Copy each plan whose source tensor is in this file into its target through ``chunk``.

        Returns the set of planned source FQNs copied from this file.
        """
        if caller_stream is not None:
            torch.accelerator.set_stream(caller_stream)
        # O_DIRECT bypasses the page cache. On FUSE mounts, page-cache reads
        # share a small per-mount limit on in-flight requests, which caps how
        # fast concurrent readers on one host can go.
        with storage.stream_read(
            file_path,
            ReadArgs(pre_read_full_file=False, direct_io=True),
        ) as stream:
            serialization_format = layout_info.serialization_format
            if isinstance(serialization_format, TorchSerialization):
                source_fqns = {source_fqn for _, source_fqn, _ in rank_plans}
                _validate_offset_read_archive(stream)
                metadata = torch.load(
                    stream,  # type: ignore[arg-type]
                    map_location="meta",
                    weights_only=False,
                )
                flattened = _flatten_state_dict(item_key, metadata)
                source_tensors = {
                    source_fqn: _unwrap_dtensor(flattened[source_fqn])
                    for source_fqn in source_fqns
                    if source_fqn in flattened
                }
            elif isinstance(serialization_format, SafetensorsSerialization):
                if safetensors_header is None:
                    safetensors_header = SafetensorsFileMetadata.from_stream(
                        stream, layout_info.file_path
                    )
                source_tensors = safetensors_header.tensors
            else:
                raise ValueError(
                    "Unsupported serialization format "
                    f"{type(serialization_format).__name__}"
                )
            copied_fqns: set[str] = set()
            for path, source_fqn, plan in rank_plans:
                if source_fqn not in source_tensors:
                    continue
                _copy_source_tensor_slice(
                    stream,
                    source_tensors[source_fqn],
                    source_fqn,
                    plan,
                    _slice_tensor(target_tensors[path], plan.offsets, plan.sizes),
                    chunk,
                )
                copied_fqns.add(source_fqn)
        return copied_fqns

    def _read_source_slices_with_full_file_read(
        self,
        file_path: Path,
        layout_info: LayoutInfo,
        item_key: str,
        rank_plans: Sequence[_BoundLoadPlan],
        storage: Storage,
    ) -> list[tuple[NestedPath, str, LoadPlan, torch.Tensor]]:
        """Read each plan whose source tensor is in this file by loading the full file."""
        serialization_format = layout_info.serialization_format
        if isinstance(serialization_format, TorchSerialization):
            loaded_data = load_torch_serialized_from_storage(
                file_path,
                storage,
                map_location="cpu",
            )
        elif isinstance(serialization_format, SafetensorsSerialization):
            from safetensors.torch import load as safetensors_load

            loaded_data = safetensors_load(
                storage.read(file_path, ReadArgs(pre_read_full_file=False))
            )
        else:
            raise ValueError(
                "Unsupported serialization format "
                f"{type(serialization_format).__name__}"
            )

        flattened = _flatten_state_dict(item_key, loaded_data)
        source_slices = []
        for path, source_fqn, plan in rank_plans:
            if source_fqn not in flattened:
                continue
            source = _unwrap_dtensor(flattened[source_fqn])
            # Offset reads validate this before reading. Validate here too because
            # slicing silently clamps out-of-bounds ranges.
            _validate_source_slice_bounds(tuple(source.shape), source_fqn, plan)
            source_slices.append(
                (
                    path,
                    source_fqn,
                    plan,
                    _slice_tensor(source, plan.src_offsets, plan.src_sizes),
                )
            )
        return source_slices
