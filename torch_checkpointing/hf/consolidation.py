# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Utilities for checkpoint consolidation.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
import struct
import threading
import time
import uuid
from collections import deque
from collections.abc import (
    Callable,
    Container,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import safetensors.torch as safetensors_torch
import torch
from torch import distributed as dist
from torch.distributed.checkpoint._hf_utils import (
    DATA_OFFSETS_KEY,
    DTYPE_KEY,
    SHAPE_KEY,
)

from ..checkpoint_layout import LayoutInfo, SafetensorsSerialization
from ..checkpointable_tensor_metadata import (
    _chunks,
    CheckpointableTensorShardingMetadata,
)
from ..distributed_metadata import (
    DistributedItemMetadata,
    GlobalObjectMetadata,
    UnannotatedTensorShardingMetadata,
)
from ..dtensor_metadata import DTensorShardingMetadata
from ..logging_utils import EventLogger, EventType
from ..metadata_serialization import TorchDistributedMetadataFormat
from ..resharding_utils import get_fqn_from_nested_path
from ..safetensors_metadata import SafetensorsFileMetadata
from ..storage.base_storage import ReadArgs, Storage, StorageConfig
from ..storage.filesystem import LocalFileSystemStorageConfig
from ..tensor_chunk import tensor_slice_hash_key, TensorChunk
from ..types import NestedPath
from .metadata import HF_SAFETENSORS_INDEX_FILE_TEMPLATE

logger: logging.Logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _SerializedTensor:
    """A tensor as a rank serialized it, and the chunks of the output to read from it."""

    # The file the tensor is in.
    file_path: str
    # The tensor as that file's header gives it: a meta tensor with its shape,
    # dtype and byte offset.
    written_tensor: torch.Tensor
    # The chunks of the output to read from ``written_tensor``. Each says the
    # output's global shape; the written tensor says its dtype.
    chunks: tuple[TensorChunk, ...]


# Cap on concurrent readers. Reads block, so extra threads mainly hide
# per-request latency rather than add bandwidth. Memory does not scale with this
# value -- the budget below bounds it independently -- so the cap only limits
# open file handles and scheduling overhead.
_MAX_READER_THREADS = 16

# Ceiling on bytes of consolidated tensors held for read-ahead at once. Fixed
# rather than derived from the host: available-memory probes report the host and
# not the container, and the local world size counts training processes rather
# than the ranks doing consolidation work.
_READER_MEMORY_BUDGET_BYTES = int(
    os.environ.get("HF_CONSOLIDATION_MEMORY_BUDGET_BYTES", 8 * 1024 * 1024 * 1024)
)
_HF_CONSOLIDATION_METRIC_PREFIX = "train.checkpoint_write.execute.hf_consolidation"
_Item = TypeVar("_Item", str, int)
_ConsolidatableShardingMetadata = (
    DTensorShardingMetadata
    | CheckpointableTensorShardingMetadata
    | UnannotatedTensorShardingMetadata
)


def _log_phase(event_logger: EventLogger, phase: str, **metadata: Any) -> None:
    logger.info(
        "HF safetensors consolidation phase=%s %s",
        phase,
        " ".join(f"{key}={value}" for key, value in metadata.items()),
        extra=event_logger(
            EventType.LOG_METRIC,
            metric_name=f"{_HF_CONSOLIDATION_METRIC_PREFIX}.{phase}.latency_ms",
            **metadata,
        ),
    )


@contextmanager
def _atomic_stream_write(storage: Storage, path: Path) -> Iterator[Any]:
    temporary_path = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with storage.stream_write(temporary_path) as stream:
            yield stream
        storage.rename(temporary_path, path)
    except BaseException:
        try:
            if storage.exists(temporary_path):
                storage.delete(temporary_path)
        except Exception:
            logger.exception("Failed to clean up temporary file %s", temporary_path)
        raise


def _distributed_rank_and_world_size() -> tuple[int, int]:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def _load_item_metadata(
    input_checkpoint_dir: str,
    item_key: str,
    storage: Storage,
    *,
    event_logger: EventLogger,
    rank: int,
) -> DistributedItemMetadata:
    distributed_metadata = TorchDistributedMetadataFormat.maybe_load(
        Path(input_checkpoint_dir), storage
    )
    _log_phase(event_logger, "load_metadata", rank=rank)
    if distributed_metadata is None:
        raise FileNotFoundError(
            f"No distributed metadata found in {input_checkpoint_dir}"
        )
    item_metadata = distributed_metadata.metadata.get(item_key)
    if item_metadata is None:
        raise ValueError(
            f"No checkpoint metadata found for item {item_key!r} in "
            f"{input_checkpoint_dir}"
        )
    if not any(
        layout_info is not None
        for layout_info in item_metadata.rank_to_layout_info.values()
    ):
        raise ValueError(
            f"No rank-local safetensors files for checkpoint item "
            f"{item_key!r} in {input_checkpoint_dir}"
        )
    return item_metadata


def _fqn_to_num_bytes_from_metadata(
    nested_path_to_metadata: Mapping[NestedPath, list[GlobalObjectMetadata]],
) -> dict[str, int]:
    """Consolidated tensor sizes, taken from ``metadata.pkl`` alone.

    Sizing without the safetensors headers is what lets output files be assigned
    before anything is resolved, so a rank only reads the headers for the
    tensors it was given rather than for the whole checkpoint.
    """
    result: dict[str, int] = {}
    for nested_path, groups in sorted(
        nested_path_to_metadata.items(),
        key=lambda item: get_fqn_from_nested_path(item[0]),
    ):
        fqn = get_fqn_from_nested_path(nested_path)
        if fqn in result:
            raise ValueError(
                "FQN collision detected while converting checkpoint metadata "
                f"NestedPath values for HF safetensors: {fqn!r}"
            )
        _validate_sharding_metadata_groups(nested_path, groups)
        sharding_metadata = groups[0].sharding_metadata
        assert isinstance(sharding_metadata, _ConsolidatableShardingMetadata)
        torch_dtype = _torch_dtype_from_checkpoint_metadata(sharding_metadata.dtype)
        result[fqn] = math.prod(
            sharding_metadata.global_shape
        ) * torch._utils._element_size(torch_dtype)
    return result


def _source_ranks_for_fqns(
    nested_path_to_metadata: Mapping[NestedPath, list[GlobalObjectMetadata]],
    fqns: Container[str],
) -> set[int]:
    """Source ranks that hold any part of ``fqns``, from metadata alone.

    Ranks that wrote no file are left in; reading their metadata skips them.
    """
    return {
        source_rank
        for nested_path, groups in nested_path_to_metadata.items()
        if get_fqn_from_nested_path(nested_path) in fqns
        for group in groups
        for source_rank in group.ranks
    }


def consolidate_hf_safetensors_checkpoint(
    input_checkpoint_dir: str,
    *,
    output_dir: str | None = None,
    fqn_to_index_mapping: dict[str, int] | None = None,
    item_key: str = "model",
    storage_config: StorageConfig | None = None,
) -> None:
    """
    Consolidate a torch_checkpointing safetensors checkpoint into HF shards.

    ``metadata.pkl`` defines the tensors, their global layouts, and their source
    files. Rank-local safetensors headers supply byte layouts for those tensors.
    Contiguous destination slices are read directly into their final positions.
    Tensor shapes and dtypes are cross-checked between the two formats. Metadata tensors must exist in the declared safetensors files, and
    header FQNs absent from metadata are rejected. Tensors may be described by
    DTensor metadata, by ``CheckpointableTensor`` metadata, whose chunks are read
    from where they sit in the tensor each rank wrote, or by unannotated tensor
    metadata, which places the whole tensor on each rank of a single metadata
    group. By default, consolidated
    files are written alongside the input checkpoint and prefixed with
    ``item_key``. Output files assigned to the same
    rank are processed sequentially while their tensors are read concurrently.

    In a distributed job, call this on every rank of the default process group.
    Output files are spread across the ranks, and the ranks that own none still
    take part in creating the owners' process group.
    """
    event_logger = EventLogger()
    storage = (
        storage_config if storage_config is not None else LocalFileSystemStorageConfig()
    ).create_storage()
    if output_dir is None:
        output_dir = input_checkpoint_dir
    rank, world_size = _distributed_rank_and_world_size()
    _log_phase(event_logger, "setup", rank=rank)
    item_metadata = _load_item_metadata(
        input_checkpoint_dir,
        item_key,
        storage,
        event_logger=event_logger,
        rank=rank,
    )
    fqn_to_num_bytes = _fqn_to_num_bytes_from_metadata(
        item_metadata.nested_path_to_metadata
    )
    fqn_to_index_mapping = _validate_fqn_to_index_mapping(
        fqn_to_index_mapping,
        fqn_to_num_bytes.keys(),
    )
    if not fqn_to_num_bytes:
        return

    if fqn_to_index_mapping is None:
        fqn_to_index_mapping = _default_fqn_to_index_mapping(
            fqn_to_num_bytes,
            world_size,
        )

    output_file_sizes_by_index: dict[int, int] = {}
    for fqn, index in fqn_to_index_mapping.items():
        output_file_sizes_by_index[index] = (
            output_file_sizes_by_index.get(index, 0) + fqn_to_num_bytes[fqn]
        )
    # Grouping FQNs into files and assigning complete files to ranks are
    # separate: caller-provided mappings may be sparse, uneven, or contain
    # more output files than ranks.
    output_index_owners = _assign_items_to_owners_by_size(
        output_file_sizes_by_index,
        num_owners=world_size,
    )
    use_distributed = any(owner != 0 for owner in output_index_owners.values())
    mode = "distributed" if use_distributed else "rank_zero"
    max_index = max(output_file_sizes_by_index)
    output_file_by_index = {
        index: os.path.join(
            output_dir,
            _item_output_file_name(item_key, index, max_index),
        )
        for index in output_file_sizes_by_index
    }
    _log_phase(
        event_logger,
        "planning",
        rank=rank,
        mode=mode,
        output_files=len(output_file_sizes_by_index),
        world_size=world_size,
    )
    (
        participates,
        consolidation_process_group,
        created_consolidation_process_group,
    ) = _create_consolidation_process_group(
        rank,
        world_size,
        output_index_owners.values(),
        use_distributed,
    )
    _log_phase(
        event_logger,
        "create_process_group",
        rank=rank,
        participates=participates,
    )
    if not participates:
        return

    try:
        assigned_indices = {
            index for index, owner in output_index_owners.items() if owner == rank
        }
        assigned_fqn_to_index_mapping = {
            fqn: index
            for fqn, index in fqn_to_index_mapping.items()
            if index in assigned_indices
        }
        # Only the assigned tensors are resolved, so only their source files are
        # opened. Reading every rank's header here would scale with the whole
        # checkpoint rather than with this rank's share of it.
        assigned_fqns = set(assigned_fqn_to_index_mapping)
        file_metadata_by_rank = _read_safetensors_file_metadata_by_rank(
            input_checkpoint_dir,
            {
                source_rank: item_metadata.rank_to_layout_info[source_rank]
                for source_rank in _source_ranks_for_fqns(
                    item_metadata.nested_path_to_metadata,
                    assigned_fqns,
                )
            },
            storage,
        )
        _log_phase(
            event_logger,
            "read_source_headers",
            rank=rank,
            source_files=len(file_metadata_by_rank),
        )
        _validate_header_fqns_are_known(
            file_metadata_by_rank.values(),
            fqn_to_num_bytes.keys(),
        )
        _validate_input_output_paths_are_disjoint(
            input_file_paths=(
                file_metadata.file_path
                for file_metadata in file_metadata_by_rank.values()
            ),
            output_file_paths=output_file_by_index.values(),
        )
        fqn_to_serialized_tensors = _build_fqn_to_serialized_tensors(
            nested_path_to_metadata={
                nested_path: groups
                for nested_path, groups in (
                    item_metadata.nested_path_to_metadata.items()
                )
                if get_fqn_from_nested_path(nested_path) in assigned_fqns
            },
            file_metadata_by_rank=file_metadata_by_rank,
        )
        serialized_tensors_by_index: dict[
            int,
            dict[str, list[_SerializedTensor]],
        ] = {}
        for fqn, index in assigned_fqn_to_index_mapping.items():
            serialized_tensors_by_index.setdefault(index, {})[fqn] = (
                fqn_to_serialized_tensors[fqn]
            )
        logger.info(
            "Rank %s/%s assigned HF safetensors consolidation output_files=%s/%s "
            "fqns=%s/%s bytes=%s/%s indices=%s",
            rank,
            world_size,
            len(serialized_tensors_by_index),
            len(output_file_by_index),
            len(assigned_fqn_to_index_mapping),
            len(fqn_to_index_mapping),
            sum(fqn_to_num_bytes[fqn] for fqn in assigned_fqn_to_index_mapping),
            sum(fqn_to_num_bytes.values()),
            sorted(assigned_indices),
        )
        _log_phase(
            event_logger,
            "assign_work",
            rank=rank,
            output_files=len(serialized_tensors_by_index),
            fqns=len(assigned_fqn_to_index_mapping),
        )

        output_path = Path(output_dir)
        if rank == 0 and not storage.exists(output_path):
            storage.mkdir(output_path)
        if use_distributed:
            assert consolidation_process_group is not None
            dist.barrier(group=consolidation_process_group)
        _log_phase(event_logger, "create_output_dir", rank=rank)
        _write_and_finalize_consolidated_output_files(
            serialized_tensors_by_index=serialized_tensors_by_index,
            fqn_to_index_mapping=fqn_to_index_mapping,
            fqn_to_num_bytes=fqn_to_num_bytes,
            output_file_by_index=output_file_by_index,
            output_dir=output_dir,
            storage=storage,
            rank=rank,
            use_distributed=use_distributed,
            consolidation_process_group=consolidation_process_group,
            item_key=item_key,
        )
        logger.info(
            "Finished HF safetensors consolidation rank=%s output_files=%s "
            "fqns=%s bytes=%s",
            rank,
            len(serialized_tensors_by_index),
            len(assigned_fqn_to_index_mapping),
            sum(fqn_to_num_bytes[fqn] for fqn in assigned_fqn_to_index_mapping),
            extra=event_logger(
                EventType.LOG_METRIC,
                metric_name=f"{_HF_CONSOLIDATION_METRIC_PREFIX}.e2e.latency_ms",
                end_to_end=True,
                rank=rank,
                output_files=len(serialized_tensors_by_index),
                fqns=len(assigned_fqn_to_index_mapping),
            ),
        )
    finally:
        if created_consolidation_process_group:
            assert consolidation_process_group is not None
            destroy_event_logger = EventLogger()
            dist.destroy_process_group(consolidation_process_group)
            _log_phase(destroy_event_logger, "destroy_process_group", rank=rank)


def _read_safetensors_file_metadata_by_rank(
    input_checkpoint_dir: str,
    rank_to_layout_info: Mapping[int, LayoutInfo | None],
    storage: Storage,
) -> dict[int, SafetensorsFileMetadata]:
    result: dict[int, SafetensorsFileMetadata] = {}
    for rank, layout_info in sorted(rank_to_layout_info.items()):
        if layout_info is None:
            continue
        serialization_format = layout_info.serialization_format
        if not isinstance(serialization_format, SafetensorsSerialization):
            raise ValueError(
                "HF safetensors consolidation requires SafetensorsSerialization "
                f"layouts, but rank {rank} uses "
                f"{serialization_format.__class__.__name__!r}"
            )
        file_path = os.path.join(input_checkpoint_dir, layout_info.file_path)
        result[rank] = SafetensorsFileMetadata.from_file(
            storage=storage,
            file_path=file_path,
        )
    return result


def _item_output_file_name(item_key: str, index: int, max_index: int) -> str:
    return f"{item_key}-{index:05d}-of-{max_index:05d}.safetensors"


def _assign_items_to_owners_by_size(
    item_sizes: dict[_Item, int],
    num_owners: int,
) -> dict[_Item, int]:
    assert num_owners >= 1

    owner_loads = [0] * num_owners
    item_to_owner: dict[_Item, int] = {}
    for item, size in sorted(item_sizes.items(), key=lambda pair: (-pair[1], pair[0])):
        owner = min(range(num_owners), key=lambda i: (owner_loads[i], i))
        item_to_owner[item] = owner
        owner_loads[owner] += size

    return item_to_owner


def _default_fqn_to_index_mapping(
    fqn_to_num_bytes: dict[str, int],
    world_size: int,
) -> dict[str, int]:
    num_output_files = min(world_size, len(fqn_to_num_bytes))
    fqn_to_owner = _assign_items_to_owners_by_size(
        fqn_to_num_bytes,
        num_owners=num_output_files,
    )
    return {fqn: owner + 1 for fqn, owner in fqn_to_owner.items()}


def _create_consolidation_process_group(
    rank: int,
    world_size: int,
    output_index_owners: Iterable[int],
    use_distributed: bool,
) -> tuple[bool, dist.ProcessGroup | None, bool]:
    if not use_distributed:
        return rank == 0, None, False

    participating_ranks = sorted({0, *output_index_owners})
    if len(participating_ranks) == world_size:
        return True, dist.group.WORLD, False
    # Every rank of the default group enters new_group, including the ranks
    # left out of the new group. A backend may build the subgroup with a
    # collective over its parent, as NCCL does by splitting the parent
    # communicator, and the owners would wait for ranks that never join.
    process_group = dist.new_group(
        ranks=participating_ranks,
        group_desc="hf_safetensors_consolidation",
    )
    if rank not in participating_ranks:
        return False, None, False
    return True, process_group, True


def _write_and_finalize_consolidated_output_files(
    serialized_tensors_by_index: dict[
        int,
        dict[str, list[_SerializedTensor]],
    ],
    fqn_to_index_mapping: dict[str, int],
    fqn_to_num_bytes: dict[str, int],
    output_file_by_index: dict[int, str],
    output_dir: str,
    storage: Storage,
    rank: int,
    use_distributed: bool,
    consolidation_process_group: dist.ProcessGroup | None,
    item_key: str,
) -> None:
    event_logger = EventLogger()
    _write_assigned_output_files(
        serialized_tensors_by_index,
        output_file_by_index,
        storage,
    )
    _log_phase(
        event_logger,
        "write_output_files",
        rank=rank,
        output_files=len(serialized_tensors_by_index),
    )
    if use_distributed:
        assert consolidation_process_group is not None
        dist.barrier(group=consolidation_process_group)
        _log_phase(event_logger, "wait_for_output_files", rank=rank)
    if rank == 0:
        _write_overall_hf_index_file(
            output_dir,
            fqn_to_index_mapping,
            fqn_to_num_bytes,
            output_file_by_index,
            storage,
            item_key=item_key,
        )
        _log_phase(event_logger, "write_index", rank=rank)
    if use_distributed:
        assert consolidation_process_group is not None
        dist.barrier(group=consolidation_process_group)
        _log_phase(event_logger, "wait_for_index", rank=rank)


def _build_fqn_to_serialized_tensors(
    nested_path_to_metadata: Mapping[
        NestedPath,
        list[GlobalObjectMetadata],
    ],
    file_metadata_by_rank: Mapping[int, SafetensorsFileMetadata],
) -> dict[str, list[_SerializedTensor]]:
    result: dict[str, list[_SerializedTensor]] = {}
    for nested_path, groups in sorted(
        nested_path_to_metadata.items(),
        key=lambda item: get_fqn_from_nested_path(item[0]),
    ):
        fqn = get_fqn_from_nested_path(nested_path)
        if fqn in result:
            raise ValueError(
                "FQN collision detected while converting checkpoint metadata "
                f"NestedPath values for HF safetensors: {fqn!r}"
            )
        result[fqn] = _resolve_serialized_tensors(
            nested_path=nested_path,
            groups=groups,
            file_metadata_by_rank=file_metadata_by_rank,
        )

    return result


def _resolve_serialized_tensors(
    nested_path: NestedPath,
    groups: list[GlobalObjectMetadata],
    file_metadata_by_rank: Mapping[int, SafetensorsFileMetadata],
) -> list[_SerializedTensor]:
    """The tensors written for ``nested_path`` to read, each with the chunks to take from it.

    Each chunk is taken from the lowest rank that wrote it.
    """
    fqn = get_fqn_from_nested_path(nested_path)
    _validate_sharding_metadata_groups(nested_path, groups)
    groups = sorted(groups, key=lambda group: min(group.ranks))
    first_group_sharding_metadata = groups[0].sharding_metadata
    assert isinstance(first_group_sharding_metadata, _ConsolidatableShardingMetadata)
    global_shape = tuple(first_group_sharding_metadata.global_shape)
    if 0 in global_shape:
        # A tensor with no elements holds no non-empty chunks, but the output
        # still needs its shape and dtype: take the lowest rank's written
        # tensor as one empty chunk, all of the tensor.
        file_path, written, _ = _written_tensor_chunks(
            fqn,
            first_group_sharding_metadata,
            min(groups[0].ranks),
            file_metadata_by_rank,
        )
        origin = (0,) * len(global_shape)
        empty_chunk = TensorChunk(
            global_shape=global_shape,
            global_offset=origin,
            local_offset=origin,
            local_size=global_shape,
        )
        return [
            _SerializedTensor(
                file_path=file_path,
                written_tensor=written,
                chunks=(empty_chunk,),
            )
        ]

    covered: set[tuple[tuple[int, int], ...]] = set()
    serialized_tensors: list[_SerializedTensor] = []
    for group in groups:
        sharding_metadata = group.sharding_metadata
        assert isinstance(sharding_metadata, _ConsolidatableShardingMetadata)
        for source_rank in sorted(group.ranks):
            file_path, written, chunks = _written_tensor_chunks(
                fqn, sharding_metadata, source_rank, file_metadata_by_rank
            )
            new_chunks = [
                tensor_chunk
                for tensor_chunk in chunks
                if tensor_slice_hash_key(tensor_chunk.global_slice) not in covered
            ]
            if new_chunks:
                covered.update(
                    tensor_slice_hash_key(tensor_chunk.global_slice)
                    for tensor_chunk in new_chunks
                )
                serialized_tensors.append(
                    _SerializedTensor(
                        file_path=file_path,
                        written_tensor=written,
                        chunks=tuple(new_chunks),
                    )
                )

    if not serialized_tensors:
        raise ValueError(f"No serialized tensors found for metadata FQN {fqn!r}")
    return serialized_tensors


def _written_tensor_chunks(
    fqn: str,
    sharding_metadata: _ConsolidatableShardingMetadata,
    source_rank: int,
    file_metadata_by_rank: Mapping[int, SafetensorsFileMetadata],
) -> tuple[str, torch.Tensor, tuple[TensorChunk, ...]]:
    """The file ``source_rank`` wrote ``fqn`` in, the tensor it wrote, and the non-empty chunks of the global tensor it holds.

    A rank holding a tensor without annotations wrote one chunk, all of its
    tensor. A ``DTensor``'s rank wrote the chunks its placements give it, which
    fill its tensor; a ``_StridedShard`` can give it several. A
    ``CheckpointableTensor``'s tensor may hold several chunks, which need not
    fill it. Each chunk's ``local_offset`` says where it starts in that tensor.
    """
    file_metadata = file_metadata_by_rank.get(source_rank)
    if file_metadata is None:
        raise ValueError(
            f"Checkpoint metadata lists rank {source_rank} as holding {fqn!r}, but "
            "it wrote no safetensors file for this item"
        )
    try:
        written = file_metadata.tensors[fqn]
    except KeyError as e:
        raise ValueError(
            f"Safetensors file {file_metadata.file_path!r} for rank {source_rank} "
            f"is missing checkpoint metadata FQN {fqn!r}"
        ) from e
    _validate_written_dtype(
        fqn,
        source_rank,
        written,
        _torch_dtype_from_checkpoint_metadata(sharding_metadata.dtype),
    )
    chunks = _chunks(sharding_metadata, source_rank)
    # A rank whose local tensor is empty holds no chunks; nothing is read from
    # it, so it has no shape to check.
    if chunks:
        if isinstance(sharding_metadata, CheckpointableTensorShardingMetadata):
            # Each chunk must fit inside the tensor its rank wrote, but together
            # they need not fill it.
            _validate_chunks_fit(fqn, source_rank, written, _extent(chunks))
        else:
            # Its chunks fill the tensor its rank wrote exactly.
            _validate_written_shape(fqn, source_rank, written, _extent(chunks))
    return file_metadata.file_path, written, chunks


def _extent(chunks: Sequence[TensorChunk]) -> tuple[int, ...]:
    """The smallest shape that holds every chunk at its local offset."""
    return tuple(
        max(chunk.local_offset[dim] + chunk.local_size[dim] for chunk in chunks)
        for dim in range(len(chunks[0].local_size))
    )


def _validate_sharding_metadata_groups(
    nested_path: NestedPath,
    groups: list[GlobalObjectMetadata],
) -> None:
    fqn = get_fqn_from_nested_path(nested_path)
    if not groups:
        raise ValueError(f"Missing sharding metadata for path {nested_path!r}")
    if any(
        isinstance(group.sharding_metadata, UnannotatedTensorShardingMetadata)
        for group in groups
    ):
        _validate_unannotated_metadata_groups(nested_path, groups)
        return
    first_group = groups[0]
    if not first_group.ranks:
        raise ValueError(f"Missing source ranks for FQN {fqn!r}")
    first_sharding_metadata = first_group.sharding_metadata
    assert isinstance(first_sharding_metadata, _ConsolidatableShardingMetadata), (
        f"HF safetensors consolidation does not support "
        f"{first_sharding_metadata.__class__.__name__!r} metadata for "
        f"{nested_path!r}"
    )
    for group in groups[1:]:
        if not group.ranks:
            raise ValueError(f"Missing source ranks for path {nested_path!r}")
        sharding_metadata = group.sharding_metadata
        assert type(sharding_metadata) is type(first_sharding_metadata), (
            f"HF safetensors consolidation requires one kind of metadata for "
            f"{nested_path!r}, got {sharding_metadata.__class__.__name__!r} and "
            f"{first_sharding_metadata.__class__.__name__!r}"
        )
        if (
            sharding_metadata.global_shape != first_sharding_metadata.global_shape
            or sharding_metadata.dtype != first_sharding_metadata.dtype
        ):
            raise ValueError(
                "HF safetensors consolidation requires all metadata groups for "
                f"path {nested_path!r} to describe the same global tensor, but "
                f"found {(sharding_metadata.global_shape, sharding_metadata.dtype)} "
                f"and {(first_sharding_metadata.global_shape, first_sharding_metadata.dtype)}"
            )


def _validate_unannotated_metadata_groups(
    nested_path: NestedPath,
    groups: list[GlobalObjectMetadata],
) -> None:
    """An unannotated tensor is whole on every rank of exactly one group.

    Ranks outside that group do not hold it. A second group means ranks
    disagree about the tensor, or that some ranks describe it with another kind
    of sharding metadata; neither can be consolidated into one tensor.
    """
    fqn = get_fqn_from_nested_path(nested_path)
    if any(
        not isinstance(group.sharding_metadata, UnannotatedTensorShardingMetadata)
        for group in groups
    ):
        raise ValueError(
            "HF safetensors consolidation cannot mix unannotated tensor "
            f"metadata with other sharding metadata for path {nested_path!r}: "
            f"{sorted({group.sharding_metadata.__class__.__name__ for group in groups})}"
        )
    if len(groups) != 1:
        raise ValueError(
            "HF safetensors consolidation requires exactly one metadata group "
            f"for unannotated tensor {fqn!r}, but found {len(groups)} "
            "conflicting groups"
        )
    if not groups[0].ranks:
        raise ValueError(f"Missing source ranks for FQN {fqn!r}")


def _validate_written_shape(
    fqn: str,
    source_rank: int,
    written: torch.Tensor,
    expected_shape: tuple[int, ...],
) -> None:
    if tuple(written.shape) != expected_shape:
        raise ValueError(
            f"Cannot consolidate {fqn!r} from rank {source_rank}: safetensors shape "
            f"{tuple(written.shape)} does not match expected shape "
            f"{expected_shape}"
        )


def _validate_chunks_fit(
    fqn: str,
    source_rank: int,
    written: torch.Tensor,
    extent: tuple[int, ...],
) -> None:
    shape = tuple(written.shape)
    if len(shape) != len(extent) or any(end > size for end, size in zip(extent, shape)):
        raise ValueError(
            f"Cannot consolidate {fqn!r} from rank {source_rank}: safetensors shape "
            f"{shape} cannot hold its chunks, which extend to {extent}"
        )


def _validate_written_dtype(
    fqn: str,
    source_rank: int,
    written: torch.Tensor,
    expected_dtype: torch.dtype,
) -> None:
    if written.dtype != expected_dtype:
        raise ValueError(
            f"Cannot consolidate {fqn!r} from rank {source_rank}: safetensors dtype "
            f"{_to_safetensors_dtype(written.dtype, fqn)!r} does not match "
            f"expected dtype {_to_safetensors_dtype(expected_dtype, fqn)!r}"
        )


def _validate_fqn_to_index_mapping(
    fqn_to_index_mapping: dict[str, int] | None,
    checkpoint_fqns: Iterable[str],
) -> dict[str, int] | None:
    checkpoint_fqns = set(checkpoint_fqns)

    if fqn_to_index_mapping is None:
        return None

    for fqn, index in fqn_to_index_mapping.items():
        if not isinstance(index, int):
            raise ValueError(
                f"HF safetensors shard index for {fqn!r} must be an integer, "
                f"got {type(index).__name__}"
            )
        if index < 1:
            raise ValueError(
                f"HF safetensors shard index for {fqn!r} must be >= 1, got {index}"
            )

    requested_fqns = set(fqn_to_index_mapping)
    missing_fqns = checkpoint_fqns - requested_fqns
    if missing_fqns:
        raise ValueError(
            "fqn_to_index_mapping is missing written checkpoint FQNs: "
            f"{sorted(missing_fqns)}"
        )
    # DCPv1's QuantizedHuggingFaceStorageReader can read auxiliary scale FQNs
    # while committing only the requested weight. See
    # torch/distributed/checkpoint/quantized_hf_storage.py in PyTorch.
    mapping_only_fqns = requested_fqns - checkpoint_fqns
    if mapping_only_fqns:
        logger.info(
            "Ignoring %s fqn_to_index_mapping FQNs absent from written "
            "safetensors headers; sample=%s",
            len(mapping_only_fqns),
            sorted(mapping_only_fqns)[:20],
        )
    return {
        fqn: index
        for fqn, index in fqn_to_index_mapping.items()
        if fqn in checkpoint_fqns
    }


def _to_safetensors_dtype(torch_dtype: torch.dtype, fqn: str) -> str:
    for safetensors_dtype, mapped_torch_dtype in safetensors_torch._TYPES.items():
        if mapped_torch_dtype == torch_dtype:
            return safetensors_dtype
    raise ValueError(
        f"Cannot consolidate {fqn!r}: checkpoint metadata dtype "
        f"{torch_dtype!r} is not supported by safetensors"
    )


def _torch_dtype_from_checkpoint_metadata(dtype: str) -> torch.dtype:
    torch_dtype = getattr(torch, dtype.removeprefix("torch."), None)
    if not isinstance(torch_dtype, torch.dtype):
        raise ValueError(f"Unsupported checkpoint metadata dtype {dtype!r}")
    return torch_dtype


def _validate_header_fqns_are_known(
    file_metadata: Iterable[SafetensorsFileMetadata],
    checkpoint_fqns: Iterable[str],
) -> None:
    """Reject safetensors FQNs that ``metadata.pkl`` does not describe.

    Only the files this rank opened are checked; a rank does not read the files
    for tensors it was not assigned.
    """
    known_fqns = set(checkpoint_fqns)
    unexpected_fqns = sorted(
        {fqn for metadata in file_metadata for fqn in metadata.tensors} - known_fqns
    )
    if unexpected_fqns:
        raise ValueError(
            "Safetensors files contain FQNs absent from checkpoint metadata: "
            f"{unexpected_fqns}"
        )


def _validate_input_output_paths_are_disjoint(
    input_file_paths: Iterable[str],
    output_file_paths: Iterable[str],
) -> None:
    input_paths = {os.path.normpath(path) for path in input_file_paths}
    output_paths = {os.path.normpath(path) for path in output_file_paths}
    overlap = sorted(input_paths & output_paths)
    if overlap:
        raise ValueError(
            "HF safetensors consolidation output files must not overwrite "
            f"rank-local input safetensors files: {overlap}"
        )


def _prepare_metadata(
    serialized_tensors_by_fqn: dict[str, list[_SerializedTensor]],
) -> bytes:
    metadata = {}
    current_offset = 0
    for fqn, serialized_tensors in serialized_tensors_by_fqn.items():
        output = _global_output_meta_tensor(serialized_tensors)
        end_offset = current_offset + output.nbytes
        metadata[fqn] = {
            SHAPE_KEY: list(output.shape),
            DTYPE_KEY: _to_safetensors_dtype(output.dtype, fqn),
            DATA_OFFSETS_KEY: [current_offset, end_offset],
        }
        current_offset = end_offset

    json_bytes = json.dumps(metadata).encode("utf-8")
    metadata_bytes = struct.pack("<Q", len(json_bytes)) + json_bytes
    return metadata_bytes


def _write_assigned_output_files(
    serialized_tensors_by_index: dict[
        int,
        dict[str, list[_SerializedTensor]],
    ],
    output_file_by_index: dict[int, str],
    storage: Storage,
) -> None:
    if not serialized_tensors_by_index:
        return

    work_count = sum(
        len(serialized_tensors_by_fqn)
        for serialized_tensors_by_fqn in serialized_tensors_by_index.values()
    )
    assert work_count > 0
    # Memory is bounded by the budget, not by the thread count.
    reader_threads = min(work_count, _MAX_READER_THREADS)
    budget = _ReaderMemoryBudget(_READER_MEMORY_BUDGET_BYTES)
    handles, register_handles, close_handles = _reader_handle_pool()
    logger.info(
        "Writing assigned HF safetensors shards output_files=%s "
        "reader_threads=%s budget_bytes=%s",
        len(serialized_tensors_by_index),
        reader_threads,
        _READER_MEMORY_BUDGET_BYTES,
    )
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=reader_threads,
            initializer=register_handles,
        ) as read_executor:
            for index, serialized_tensors_by_fqn in serialized_tensors_by_index.items():
                _process_output_file(
                    output_file_by_index[index],
                    serialized_tensors_by_fqn,
                    storage,
                    read_executor,
                    reader_threads,
                    handles,
                    budget,
                )
    finally:
        close_handles()
    if budget.exhausted_count:
        logger.info(
            "HF safetensors read-ahead was budget limited times=%s budget_bytes=%s",
            budget.exhausted_count,
            _READER_MEMORY_BUDGET_BYTES,
        )


class _ReaderMemoryBudget:
    """Bounds the consolidated-tensor bytes reader threads hold at once.

    Prefetch depth follows the tensors actually queued rather than an average
    over the whole checkpoint, so a run of large FQNs throttles itself instead
    of multiplying a small mean by the thread count. Reserving never blocks: the
    reader simply stops prefetching until the writer releases, which also keeps
    an ordered pipeline from deadlocking on a reservation held by a completed
    read further back in the queue.
    """

    def __init__(self, total_bytes: int) -> None:
        assert total_bytes > 0, f"Reader memory budget must be positive: {total_bytes}"
        self._available = total_bytes
        self._lock = threading.Lock()
        self._exhausted_count = 0

    def try_reserve(self, num_bytes: int, *, force: bool) -> bool:
        """Reserve ``num_bytes`` if the budget allows.

        ``force`` admits the read regardless, and is used for the first
        outstanding read so a tensor larger than the whole budget still makes
        progress.
        """
        with self._lock:
            if not force and num_bytes > self._available:
                self._exhausted_count += 1
                return False
            self._available -= num_bytes
            return True

    def release(self, num_bytes: int) -> None:
        with self._lock:
            self._available += num_bytes

    @property
    def exhausted_count(self) -> int:
        """Times prefetch was declined for want of budget."""
        with self._lock:
            return self._exhausted_count


def _peak_bytes_in_flight_for_tensor(
    serialized_tensors: list[_SerializedTensor],
) -> int:
    """Peak bytes to consolidate one tensor.

    The output buffer, plus at most one staged written tensor: written tensors
    are read one at a time and each is released before the next, so this is not
    multiplied by their count.
    """
    full_tensor_bytes = _output_bytes(serialized_tensors)
    largest_buffered_source_bytes = max(
        (
            serialized.written_tensor.nbytes
            for serialized in serialized_tensors
            if _contiguous_output_byte_range(serialized) is None
        ),
        default=0,
    )
    return full_tensor_bytes + largest_buffered_source_bytes


def _process_output_file(
    output_file: str,
    serialized_tensors_by_fqn: dict[str, list[_SerializedTensor]],
    storage: Storage,
    read_executor: concurrent.futures.ThreadPoolExecutor,
    reader_threads: int,
    handles: _ReaderHandles,
    budget: _ReaderMemoryBudget,
) -> None:
    event_logger = EventLogger()
    metadata_bytes = _prepare_metadata(serialized_tensors_by_fqn)
    total_tensor_bytes = 0
    for serialized_tensors in serialized_tensors_by_fqn.values():
        total_tensor_bytes += _output_bytes(serialized_tensors)
    _log_phase(
        event_logger,
        "output_shard.metadata",
        output_file=output_file,
        tensors=len(serialized_tensors_by_fqn),
        bytes=total_tensor_bytes,
    )
    start_time = time.monotonic()
    logger.info(
        "Writing consolidated HF safetensors shard output_file=%s tensors=%s bytes=%s",
        output_file,
        len(serialized_tensors_by_fqn),
        total_tensor_bytes,
    )
    written_tensor_bytes = 0
    next_progress_percent = 25
    io_event_logger = EventLogger()
    finalize_event_logger: EventLogger
    with _atomic_stream_write(storage, Path(output_file)) as output_stream:
        output_stream.write(metadata_bytes)
        with closing(
            _read_full_tensors_in_order(
                serialized_tensors_by_fqn,
                storage,
                read_executor,
                reader_threads,
                handles,
                budget,
            )
        ) as full_tensors:
            for full_tensor_mv in full_tensors:
                tensor_bytes = full_tensor_mv.nbytes
                try:
                    output_stream.write(full_tensor_mv)
                finally:
                    del full_tensor_mv
                written_tensor_bytes += tensor_bytes
                while (
                    total_tensor_bytes > 0
                    and next_progress_percent <= 75
                    and written_tensor_bytes * 100
                    >= total_tensor_bytes * next_progress_percent
                ):
                    logger.info(
                        "HF safetensors shard write progress output_file=%s "
                        "progress=%s%% bytes=%s/%s elapsed_seconds=%.2f",
                        output_file,
                        next_progress_percent,
                        written_tensor_bytes,
                        total_tensor_bytes,
                        time.monotonic() - start_time,
                    )
                    next_progress_percent += 25
        _log_phase(
            io_event_logger,
            "output_shard.read_and_write",
            output_file=output_file,
        )
        finalize_event_logger = EventLogger()
    _log_phase(
        finalize_event_logger,
        "output_shard.finalize",
        output_file=output_file,
    )
    logger.info(
        "Finished consolidated HF safetensors shard output_file=%s tensors=%s bytes=%s",
        output_file,
        len(serialized_tensors_by_fqn),
        total_tensor_bytes,
        extra=event_logger(
            EventType.LOG_METRIC,
            metric_name=(
                f"{_HF_CONSOLIDATION_METRIC_PREFIX}.output_shard.e2e.latency_ms"
            ),
            end_to_end=True,
            output_file=output_file,
            tensors=len(serialized_tensors_by_fqn),
            bytes=total_tensor_bytes,
        ),
    )


def _read_full_tensors_in_order(
    serialized_tensors_by_fqn: Mapping[str, list[_SerializedTensor]],
    storage: Storage,
    read_executor: concurrent.futures.ThreadPoolExecutor,
    reader_threads: int,
    handles: _ReaderHandles,
    budget: _ReaderMemoryBudget,
) -> Generator[memoryview, None, None]:
    """Prefetch tensors in metadata order, bounded by the reader memory budget."""
    work = list(serialized_tensors_by_fqn.values())
    work_sizes = [
        _peak_bytes_in_flight_for_tensor(serialized_tensors)
        for serialized_tensors in work
    ]
    pending: deque[tuple[concurrent.futures.Future[memoryview], int]] = deque()
    next_index = 0

    try:
        while next_index < len(work) or pending:
            while next_index < len(work) and len(pending) < reader_threads:
                # The first outstanding read is always admitted so an oversized
                # tensor cannot stall; the rest wait for the writer to release.
                if not budget.try_reserve(work_sizes[next_index], force=not pending):
                    break
                pending.append(
                    (
                        read_executor.submit(
                            _read_full_tensor,
                            work[next_index],
                            storage,
                            handles,
                        ),
                        work_sizes[next_index],
                    )
                )
                next_index += 1

            future, reserved_bytes = pending.popleft()
            try:
                full_tensor_mv = future.result()
            except BaseException:
                budget.release(reserved_bytes)
                raise
            try:
                yield full_tensor_mv
            finally:
                del full_tensor_mv
                budget.release(reserved_bytes)
    finally:
        for future, reserved_bytes in pending:
            future.cancel()
            budget.release(reserved_bytes)
        if pending:
            concurrent.futures.wait([future for future, _ in pending])


def _global_output_meta_tensor(
    serialized_tensors: list[_SerializedTensor],
) -> torch.Tensor:
    """A meta tensor of the shape and dtype of the output that ``serialized_tensors`` fill.

    Every chunk of one output has its global shape, and every written tensor
    its dtype.
    """
    serialized = serialized_tensors[0]
    return torch.empty(
        serialized.chunks[0].global_shape,
        dtype=serialized.written_tensor.dtype,
        device="meta",
    )


def _output_bytes(serialized_tensors: list[_SerializedTensor]) -> int:
    """Bytes of the output tensor that ``serialized_tensors`` fill."""
    return _global_output_meta_tensor(serialized_tensors).nbytes


def _contiguous_output_byte_range(
    serialized: _SerializedTensor,
) -> tuple[int, int] | None:
    """Where ``serialized``'s written tensor lands in the output, if it can be read straight into it.

    It can when it holds a single chunk, all of the written tensor, that lands
    in a contiguous range of the output.
    """
    written = serialized.written_tensor
    chunks = serialized.chunks
    if len(chunks) != 1 or chunks[0].local_size != tuple(written.shape):
        return None
    element_range = chunks[0].contiguous_global_element_range
    if element_range is None:
        return None
    start, end = element_range
    return start * written.element_size(), end * written.element_size()


class _ReaderHandles(threading.local):
    """Source file handles owned by a single reader thread.

    A handle carries one file position, so concurrent seek+readinto on a shared
    handle would race. Keeping the cache thread-local preserves that safety
    while holding opens to threads x source files rather than reopening every
    source file for each tensor.
    """

    def __init__(self) -> None:
        self.by_path: dict[str, Any] = {}


def _reader_handle_pool() -> tuple[
    _ReaderHandles,
    Callable[[], None],
    Callable[[], None],
]:
    """Thread-local handle cache plus its pool initializer and teardown.

    ``threading.local`` gives no way to enumerate instances, so each worker
    registers its own cache on startup and the caller closes them all once the
    pool has shut down.
    """
    handles = _ReaderHandles()
    registered: list[dict[str, Any]] = []
    lock = threading.Lock()

    def register() -> None:
        with lock:
            registered.append(handles.by_path)

    def close_all() -> None:
        with lock:
            for by_path in registered:
                for handle in by_path.values():
                    handle.close()
                by_path.clear()
            registered.clear()

    return handles, register, close_all


def _read_full_tensor(
    serialized_tensors: list[_SerializedTensor],
    storage: Storage,
    handles: _ReaderHandles,
) -> memoryview:
    full_tensor_mv = memoryview(bytearray(_output_bytes(serialized_tensors)))
    # A tensor with no elements has nothing to read, and torch.frombuffer
    # rejects an empty buffer.
    if full_tensor_mv.nbytes:
        _read_full_tensor_into_from_storage(
            serialized_tensors,
            storage,
            full_tensor_mv,
            handles,
        )
    return full_tensor_mv


def _read_full_tensor_into_from_storage(
    serialized_tensors: list[_SerializedTensor],
    storage: Storage,
    full_tensor_mv: memoryview,
    handles: _ReaderHandles,
) -> None:
    output_meta = _global_output_meta_tensor(serialized_tensors)
    if output_meta.dim() == 0:
        assert len(serialized_tensors) == 1, (
            "Scalar tensors require exactly one serialized tensor"
        )
    output = torch.frombuffer(full_tensor_mv, dtype=output_meta.dtype).view(
        output_meta.shape
    )
    for serialized in serialized_tensors:
        file_handle = _source_handle(handles, storage, serialized.file_path)
        output_range = _contiguous_output_byte_range(serialized)
        if output_range is None:
            _read_and_copy_chunks(file_handle, serialized, output)
        else:
            start, end = output_range
            _read_tensor_data_into(
                file_handle,
                serialized.file_path,
                serialized.written_tensor,
                full_tensor_mv[start:end],
            )


def _read_and_copy_chunks(
    f: Any, serialized: _SerializedTensor, output: torch.Tensor
) -> None:
    """Read all of ``serialized``'s written tensor, then copy each of its chunks into ``output``."""
    written = serialized.written_tensor
    written_bytes = bytearray(written.nbytes)
    _read_tensor_data_into(f, serialized.file_path, written, memoryview(written_bytes))
    data = torch.frombuffer(written_bytes, dtype=written.dtype).view(written.shape)
    for tensor_chunk in serialized.chunks:
        output[tensor_chunk.global_slice].copy_(data[tensor_chunk.local_slice])


def _source_handle(handles: _ReaderHandles, storage: Storage, file_path: str) -> Any:
    """This thread's handle on ``file_path``, opened on first use."""
    file_handle = handles.by_path.get(file_path)
    if file_handle is None:
        # O_DIRECT skips the page cache where the filesystem accepts unaligned
        # reads; where it does not, the storage falls back to buffered reads.
        file_handle = storage.stream_read(
            Path(file_path), ReadArgs(pre_read_full_file=False, direct_io=True)
        )
        handles.by_path[file_path] = file_handle
    return file_handle


def _read_tensor_data_into(
    f: Any,
    file_path: str,
    written: torch.Tensor,
    destination: memoryview,
) -> None:
    """Read the bytes of ``written``, a tensor from ``file_path``'s header, into ``destination``."""
    if destination.nbytes != written.nbytes:
        raise ValueError(
            f"Destination has {destination.nbytes} bytes but source tensor "
            f"{file_path!r} has {written.nbytes} bytes"
        )
    f.seek(written.untyped_storage()._checkpoint_offset)
    bytes_read = 0
    while bytes_read < written.nbytes:
        read_size = f.readinto(destination[bytes_read:])
        if not read_size:
            raise EOFError(
                f"Expected {written.nbytes} bytes from {file_path!r}, got {bytes_read}"
            )
        bytes_read += read_size


def _write_overall_hf_index_file(
    output_dir: str,
    fqn_to_index_mapping: dict[str, int],
    fqn_to_num_bytes: dict[str, int],
    output_file_by_index: dict[int, str],
    storage: Storage,
    *,
    item_key: str = "model",
) -> None:
    weight_map = {
        fqn: os.path.basename(output_file_by_index[index])
        for fqn, index in fqn_to_index_mapping.items()
    }

    metadata_file_name = HF_SAFETENSORS_INDEX_FILE_TEMPLATE.format(item_key=item_key)
    metadata_path = Path(output_dir) / metadata_file_name
    with _atomic_stream_write(storage, metadata_path) as metadata_file:
        metadata_file.write(
            json.dumps(
                {
                    "metadata": {"total_size": sum(fqn_to_num_bytes.values())},
                    "weight_map": weight_map,
                },
                indent=2,
            ).encode("utf-8")
        )
