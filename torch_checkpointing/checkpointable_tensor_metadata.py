# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Sharding metadata for local tensors with ``CheckpointableTensor`` annotations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, overload

import torch
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.placement_types import (
    _StridedShard as DTensorStridedShard,
    Replicate as DTensorReplicate,
    Shard as DTensorShard,
)

from ._dtensor_utils import (
    _compute_local_shape_and_chunks,
    _is_shard_like,
    compute_local_shape_and_chunks,
)
from .checkpointable import CheckpointableTensor
from .distributed_metadata import ShardingMetadata, UnannotatedTensorShardingMetadata
from .dtensor_metadata import (
    _mesh_coordinate,
    _to_dtensor_placements,
    DTensorShardingMetadata,
    ReplicateSpec,
)
from .tensor_chunk import TensorChunk


def _nested_tuple(entries: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    """``entries`` as a tuple of tuples."""
    return tuple(map(tuple, entries))


@dataclass(frozen=True)
class CheckpointableTensorShardingMetadata(
    ShardingMetadata, type_name="checkpointable_tensor_v1"
):
    """Metadata representing a local tensor with ``CheckpointableTensor`` annotations.

    The annotations place one or more shards of the local tensor within a logical
    global tensor; see ``CheckpointableTensor`` for the meaning of each field.
    """

    global_shape: tuple[int, ...]
    global_offsets: tuple[tuple[int, ...], ...]
    local_offsets: tuple[tuple[int, ...], ...]
    local_sizes: tuple[tuple[int, ...], ...]
    dtype: str

    def __post_init__(self) -> None:
        self._validate_geometry()

    def _validate_geometry(self) -> None:
        shard_counts = {
            len(self.global_offsets),
            len(self.local_offsets),
            len(self.local_sizes),
        }
        if len(shard_counts) != 1:
            raise ValueError(
                "global_offsets, local_offsets, and local_sizes must describe "
                "the same number of shards"
            )

        ndim = len(self.global_shape)
        if any(size < 0 for size in self.global_shape):
            raise ValueError("global_shape values must be nonnegative")

        for shard_index, (global_offset, local_offset, local_size) in enumerate(
            zip(self.global_offsets, self.local_offsets, self.local_sizes)
        ):
            self._validate_shard_dimensions(
                shard_index, ndim, global_offset, local_offset, local_size
            )
            self._validate_shard_values(
                shard_index, global_offset, local_offset, local_size
            )

    def _validate_shard_dimensions(
        self,
        shard_index: int,
        ndim: int,
        global_offset: tuple[int, ...],
        local_offset: tuple[int, ...],
        local_size: tuple[int, ...],
    ) -> None:
        for field_name, coordinates in (
            ("global_offsets", global_offset),
            ("local_offsets", local_offset),
            ("local_sizes", local_size),
        ):
            if len(coordinates) != ndim:
                raise ValueError(
                    f"{field_name}[{shard_index}] must have {ndim} dimensions, "
                    f"got {len(coordinates)}"
                )

    def _validate_shard_values(
        self,
        shard_index: int,
        global_offset: tuple[int, ...],
        local_offset: tuple[int, ...],
        local_size: tuple[int, ...],
    ) -> None:
        if any(offset < 0 for offset in global_offset):
            raise ValueError(
                f"global_offsets[{shard_index}] values must be nonnegative"
            )
        if any(offset < 0 for offset in local_offset):
            raise ValueError(f"local_offsets[{shard_index}] values must be nonnegative")
        if any(size < 0 for size in local_size):
            raise ValueError(f"local_sizes[{shard_index}] values must be nonnegative")
        if any(
            offset + size > global_size
            for offset, size, global_size in zip(
                global_offset, local_size, self.global_shape
            )
        ):
            raise ValueError(
                f"Shard {shard_index} extends beyond the logical global tensor"
            )

    def _validate_local_bounds(self, local_shape: tuple[int, ...]) -> None:
        if len(local_shape) != len(self.global_shape):
            raise ValueError(
                "The local tensor and global_shape must have the same number of "
                "dimensions"
            )
        for shard_index, (local_offset, local_size) in enumerate(
            zip(self.local_offsets, self.local_sizes)
        ):
            if any(
                offset + size > tensor_size
                for offset, size, tensor_size in zip(
                    local_offset, local_size, local_shape
                )
            ):
                raise ValueError(f"Shard {shard_index} extends beyond the local tensor")

    @classmethod
    def from_tensor(
        cls, tensor: torch.Tensor
    ) -> "CheckpointableTensorShardingMetadata":
        """Create metadata from a tensor implementing ``CheckpointableTensor``."""
        if not isinstance(tensor, torch.Tensor) or not isinstance(
            tensor, CheckpointableTensor
        ):
            raise TypeError(
                "CheckpointableTensorShardingMetadata.from_tensor requires a torch.Tensor "
                "implementing CheckpointableTensor"
            )

        metadata = cls(
            global_shape=tuple(tensor.global_shape),
            global_offsets=_nested_tuple(tensor.global_offsets),
            local_offsets=_nested_tuple(tensor.local_offsets),
            local_sizes=_nested_tuple(tensor.local_sizes),
            dtype=str(tensor.dtype),
        )
        metadata._validate_local_bounds(tuple(tensor.shape))
        return metadata

    @classmethod
    def from_dtensor(cls, dtensor: DTensor) -> "CheckpointableTensorShardingMetadata":
        """Derive metadata for this rank's local tensor of ``dtensor``.

        The placements may give the local tensor several shards: a
        ``_StridedShard`` placement can leave it holding blocks that are not
        adjacent in the global tensor. Each shard is a non-empty block of the
        local tensor whose global indices are consecutive along every dimension,
        and the shards together cover the local tensor. A rank outside the device
        mesh holds no shards.
        """
        for placement in dtensor.placements:
            if not isinstance(
                placement, (DTensorShard, DTensorStridedShard, DTensorReplicate)
            ):
                raise ValueError(
                    f"Cannot checkpoint a DTensor with placement {placement}: only "
                    "Shard, StridedShard and Replicate placements are supported"
                )
        mesh = dtensor.device_mesh
        local_shape, global_offsets, local_offsets, local_sizes = (
            compute_local_shape_and_chunks(dtensor.shape, mesh, dtensor.placements)
        )
        actual_shape = tuple(dtensor._local_tensor.shape)
        if mesh.get_coordinate() is not None and local_shape != actual_shape:
            raise ValueError(
                f"The placements {tuple(dtensor.placements)} of a DTensor of "
                f"shape {tuple(dtensor.shape)} give this rank a local tensor "
                f"of shape {local_shape}, but it has shape {actual_shape}"
            )
        # Upstream keeps empty chunks so that every rank gets the same number of
        # chunks, which keeps it traceable. Checkpointing needs no tracing, and
        # an empty chunk can share its global offset with a non-empty one, so
        # list only the non-empty chunks.
        chunks = [
            chunk
            for chunk in zip(global_offsets, local_offsets, local_sizes)
            if 0 not in chunk[2]
        ]
        return cls(
            global_shape=tuple(dtensor.shape),
            global_offsets=_nested_tuple([chunk[0] for chunk in chunks]),
            local_offsets=_nested_tuple([chunk[1] for chunk in chunks]),
            local_sizes=_nested_tuple([chunk[2] for chunk in chunks]),
            dtype=str(dtensor.dtype),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert the metadata to a JSON-compatible dictionary."""
        return {
            "global_shape": list(self.global_shape),
            "global_offsets": [list(offset) for offset in self.global_offsets],
            "local_offsets": [list(offset) for offset in self.local_offsets],
            "local_sizes": [list(size) for size in self.local_sizes],
            "dtype": self.dtype,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CheckpointableTensorShardingMetadata":
        """Create metadata from a serialized dictionary."""
        return cls(
            global_shape=tuple(d["global_shape"]),
            global_offsets=_nested_tuple(d["global_offsets"]),
            local_offsets=_nested_tuple(d["local_offsets"]),
            local_sizes=_nested_tuple(d["local_sizes"]),
            dtype=d["dtype"],
        )

    @property
    def equivalent_ranks(self) -> tuple[int, ...] | None:
        """Annotations are rank-specific, so this metadata cannot be compacted by rank."""
        return None


@overload
def _chunks(
    metadata: CheckpointableTensorShardingMetadata | UnannotatedTensorShardingMetadata,
    rank: int | None = None,
) -> tuple[TensorChunk, ...]: ...


@overload
def _chunks(
    metadata: (
        CheckpointableTensorShardingMetadata
        | UnannotatedTensorShardingMetadata
        | DTensorShardingMetadata
    ),
    rank: int,
) -> tuple[TensorChunk, ...]: ...


def _chunks(
    metadata: (
        CheckpointableTensorShardingMetadata
        | UnannotatedTensorShardingMetadata
        | DTensorShardingMetadata
    ),
    rank: int | None = None,
) -> tuple[TensorChunk, ...]:
    """The non-empty chunks of the global tensor ``metadata`` describes.

    A ``CheckpointableTensorShardingMetadata`` lists its chunks directly; an
    ``UnannotatedTensorShardingMetadata`` holds the whole tensor as one chunk.
    A ``DTensorShardingMetadata`` requires ``rank`` and produces the chunks its
    placements give that rank: one at local offset zero without a
    ``_StridedShard``, unless the local tensor is empty. Chunks are not merged,
    even where several together form one rectangle of the global tensor (a
    ``_StridedShard`` on a mesh dim of size 1, say); together, a rank's chunks
    cover its local tensor, each element once.

    Computed on each call, and deliberately not kept on the metadata, which
    lives as long as the checkpoint's: a caller keeps the result only as long
    as it needs it.

    Raises:
        ValueError: If ``metadata`` is a ``DTensorShardingMetadata`` and
            ``rank`` is ``None`` or not in its mesh, or a placement is
            unsupported.
    """
    shape = tuple(metadata.global_shape)
    chunks: Iterable[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]
    if isinstance(metadata, DTensorShardingMetadata):
        if rank is None:
            raise ValueError("rank is required for DTensorShardingMetadata")
        coordinate = _mesh_coordinate(metadata, rank)
        if all(isinstance(p, ReplicateSpec) for p in metadata.placements):
            zeros = (0,) * len(shape)
            chunks = ((zeros, zeros, shape),)
        else:
            placements = _to_dtensor_placements(metadata)
            # Only shard-like placements read their mesh coordinate.
            shard_coordinate = [
                coord if _is_shard_like(placement) else None
                for coord, placement in zip(coordinate, placements)
            ]
            _, global_offsets, local_offsets, local_sizes = (
                _compute_local_shape_and_chunks(
                    shape,
                    metadata.mesh_spec.mesh_shape,
                    shard_coordinate,
                    placements,
                )
            )
            # Outside LocalTensorMode, every value is an int.
            chunks = zip(global_offsets, local_offsets, local_sizes)
    elif isinstance(metadata, UnannotatedTensorShardingMetadata):
        zeros = (0,) * len(shape)
        chunks = ((zeros, zeros, shape),)
    else:
        chunks = zip(
            metadata.global_offsets, metadata.local_offsets, metadata.local_sizes
        )
    return tuple(
        TensorChunk(
            global_shape=shape,
            global_offset=global_offset,
            local_offset=local_offset,
            local_size=local_size,
        )
        for global_offset, local_offset, local_size in chunks
        if all(local_size)
    )


def _unique_chunks_across_ranks(
    metadata: (
        CheckpointableTensorShardingMetadata
        | UnannotatedTensorShardingMetadata
        | DTensorShardingMetadata
    ),
    ranks: Sequence[int],
) -> list[tuple[int, TensorChunk]]:
    """Each non-empty chunk of the global tensor ``ranks`` hold, once, with the lowest that holds it.

    ``CheckpointableTensorShardingMetadata`` and
    ``UnannotatedTensorShardingMetadata`` are the same on every rank of their
    group, so each of ``ranks`` holds the chunks they list. A
    ``DTensorShardingMetadata`` replicated along every mesh dimension gives each
    rank all of the tensor, which is held whole by the lowest, without deriving
    every rank's chunks. Other placements derive each rank's chunks via
    ``_chunks`` and keep each global chunk from the lowest rank that holds it.

    Raises:
        ValueError: If a rank is not in the mesh of a
            ``DTensorShardingMetadata``, or a placement is unsupported.
    """
    lowest = min(ranks)
    if not isinstance(metadata, DTensorShardingMetadata):
        return [(lowest, chunk) for chunk in _chunks(metadata)]
    if all(isinstance(placement, ReplicateSpec) for placement in metadata.placements):
        return [(lowest, chunk) for chunk in _chunks(metadata, lowest)]
    # Keyed by where each chunk is in the global tensor, so a chunk that several
    # ranks hold is kept from the lowest.
    held: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[int, TensorChunk]] = {}
    for rank in sorted(ranks):
        for chunk in _chunks(metadata, rank):
            held.setdefault((chunk.global_offset, chunk.local_size), (rank, chunk))
    return list(held.values())
