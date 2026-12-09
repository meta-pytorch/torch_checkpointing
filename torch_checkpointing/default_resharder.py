# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
DTensor resharding for checkpoint loading across different distributed configurations.

This module provides a Resharder implementation that uses DTensor's native placement APIs
to compute shard geometry and plan resharding.

A rank's local tensor is described as a list of chunks: `TensorChunk`s, each a
rectangle that is contiguous both in the global tensor and in the local tensor.
`Shard` and `Replicate` placements give every rank one chunk, or none if its
local tensor is empty. A `_StridedShard` can leave a rank holding several chunks
that are not adjacent in the global tensor.

The core algorithm:
1. For each target nested path, compute the non-empty chunks of the target rank's
   local tensor.
2. For each source rank, compute the non-empty chunks of its local tensor similarly.
3. Intersect every source chunk with every target chunk in global coordinates.
4. For each intersection, create a LoadPlan mapping the source local slice to the
   target local slice.
5. Deduplicate across replicated source ranks and optimize source rank selection.

Paths whose target layout and source groups match reuse one another's plans:
see `_plan_cache.py`.
"""

import functools
import logging
import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import _compute_local_shape_and_global_offset
from torch.distributed.tensor.placement_types import (
    _StridedShard as DTensorStridedShard,
    Placement as DTensorPlacement,
    Replicate as DTensorReplicate,
    Shard as DTensorShard,
)
from typing_extensions import override

from ._dtensor_utils import _compute_local_shape_and_chunks, _is_shard_like
from ._plan_cache import _LayoutPlanCache
from .checkpoint_layout import SafetensorsSerialization
from .checkpointable import CheckpointableTensor
from .distributed_metadata import (
    DistributedItemMetadata,
    GlobalObjectMetadata,
    ShardingMetadata,
    UnannotatedTensorShardingMetadata,
)
from .dtensor_metadata import (
    DeviceMeshSpec,
    DTensorShardingMetadata,
    get_device_mesh_spec,
    ReplicateSpec,
    ShardSpec,
    StridedShardSpec,
)
from .resharding import (
    LoadPlan,
    Resharder,
    ReshardingInfo,
)
from .resharding_utils import (
    check_unannotated_tensor_sources,
    convert_nested_path_dict_to_fqn,
    deduplicate_source_chunks,
)
from .tensor_chunk import TensorChunk, TensorSlice
from .types import CheckpointPath, NestedPath
from .walk_utils import walk_checkpoint_structure

logger: logging.Logger = logging.getLogger(__name__)

__all__ = ["DefaultResharder"]


@functools.lru_cache(maxsize=None)
def _world_mesh_spec(device_type: str, world_size: int) -> DeviceMeshSpec:
    """A 1-D mesh of every rank, built once per device type and world size."""
    return get_device_mesh_spec(
        device_type=device_type,
        mesh_shape=(world_size,),
        mesh_data=tuple(range(world_size)),
    )


def _is_legacy_whole_tensor(
    source: ShardingMetadata, target: UnannotatedTensorShardingMetadata
) -> bool:
    """Whether ``source`` is how older checkpoints recorded the ``target`` tensor.

    Older checkpoints recorded every plain tensor as a DTensor replicated over
    a 1-D mesh of all ranks of the world that saved it. With the world size
    unchanged, each rank's file holds that tensor whole, as before.
    """
    world_size = dist.get_world_size() if dist.is_initialized() else 1
    return (
        isinstance(source, DTensorShardingMetadata)
        and source.placements == (ReplicateSpec(),)
        and source.global_shape == target.global_shape
        and source.dtype == target.dtype
        and source.mesh_spec
        == _world_mesh_spec(source.mesh_spec.device_type, world_size)
    )


def _holds_whole_tensor(
    target: UnannotatedTensorShardingMetadata,
    groups: list[GlobalObjectMetadata],
    rank: int,
) -> bool:
    """Whether ``rank``'s own file holds the whole ``target`` tensor."""
    return any(
        (group.sharding_metadata == target and rank in group.ranks)
        or _is_legacy_whole_tensor(group.sharding_metadata, target)
        for group in groups
    )


def _whole_tensor_chunks(
    metadata: UnannotatedTensorShardingMetadata,
) -> tuple[TensorChunk, ...]:
    """The single chunk of a tensor held whole, or none if it is empty."""
    shape = metadata.global_shape
    if 0 in shape:
        return ()
    zeros = (0,) * len(shape)
    return (
        TensorChunk(
            global_shape=shape,
            global_offset=zeros,
            local_offset=zeros,
            local_size=shape,
        ),
    )


def _is_whole_checkpointable_tensor(
    annotation: CheckpointableTensor, shape: tuple[int, ...]
) -> bool:
    """Whether one annotated shard covers the entire local and global tensor."""
    zero_offset = (0,) * len(shape)
    return (
        annotation.global_shape == shape
        and annotation.global_offsets == (zero_offset,)
        and annotation.local_offsets == (zero_offset,)
        and annotation.local_sizes == (shape,)
    )


_TensorMetadata = DTensorShardingMetadata | UnannotatedTensorShardingMetadata


def _chunks_of(metadata: _TensorMetadata, rank: int) -> tuple[TensorChunk, ...]:
    """Return this rank's chunks; unannotated tensors are held whole."""
    if isinstance(metadata, UnannotatedTensorShardingMetadata):
        return _whole_tensor_chunks(metadata)
    return _local_chunks(metadata, rank)


def _to_dtensor_placements(
    metadata: DTensorShardingMetadata,
) -> list[DTensorPlacement]:
    """Convert DTensorShardingMetadata placements to DTensor placement types.

    Args:
        metadata: DTensorShardingMetadata containing ShardSpec/ReplicateSpec placements.

    Returns:
        List of DTensor placement objects (Shard/StridedShard/Replicate).

    Raises:
        ValueError: If an unsupported placement type is encountered.
    """
    placements: list[DTensorPlacement] = []
    for p in metadata.placements:
        if isinstance(p, StridedShardSpec):
            placements.append(DTensorStridedShard(p.dim, split_factor=p.split_factor))
        elif isinstance(p, ShardSpec):
            placements.append(DTensorShard(p.dim))
        elif isinstance(p, ReplicateSpec):
            placements.append(DTensorReplicate())
        else:
            raise ValueError(f"Unsupported placement type: {type(p)}")
    return placements


def _mesh_coordinate(metadata: DTensorShardingMetadata, rank: int) -> tuple[int, ...]:
    """The coordinate of ``rank`` in the metadata's mesh.

    Raises:
        ValueError: If the rank is not in the mesh.
    """
    coordinate = metadata.mesh_spec.get_coordinate(rank)
    if coordinate is None:
        raise ValueError(
            f"Rank {rank} not found in mesh with data {metadata.mesh_spec.mesh_data}"
        )
    return coordinate


def _local_chunks(
    metadata: DTensorShardingMetadata,
    rank: int,
) -> tuple[TensorChunk, ...]:
    """The non-empty chunks of the global tensor that a rank's local tensor holds.

    Placements without a `_StridedShard` give one chunk, at local offset zero,
    unless the local tensor is empty. Chunks are not merged, even where several
    together form one rectangle of the global tensor (a `_StridedShard` on a mesh
    dim of size 1, say). Together the chunks cover the local tensor, each element
    once.

    Args:
        metadata: DTensor sharding metadata describing the distribution.
        rank: The rank whose local tensor to describe.

    Returns:
        The chunks in the order the placements produce them; empty if the rank's
        local tensor has no elements.

    Raises:
        ValueError: If the rank is not in the mesh, or a placement is unsupported.
    """
    coordinate = _mesh_coordinate(metadata, rank)
    placements = _to_dtensor_placements(metadata)
    # Only shard-like placements read their mesh coordinate.
    shard_coordinate = [
        coord if _is_shard_like(placement) else None
        for coord, placement in zip(coordinate, placements)
    ]
    _, global_offsets, local_offsets, local_sizes = _compute_local_shape_and_chunks(
        metadata.global_shape,
        metadata.mesh_spec.mesh_shape,
        shard_coordinate,
        placements,
    )
    # Outside LocalTensorMode, every value is an int.
    return tuple(
        TensorChunk(
            global_shape=metadata.global_shape,
            global_offset=global_offset,
            local_offset=local_offset,
            local_size=size,
        )
        for global_offset, local_offset, size in zip(
            global_offsets, local_offsets, local_sizes
        )
        if 0 not in size
    )


def compute_local_shard_info(
    metadata: DTensorShardingMetadata,
    rank: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute local shape and global offset for a rank given DTensor metadata.

    Uses DTensor's `_compute_local_shape_and_global_offset` internally,
    converting our placement specs to DTensor placements. One offset describes
    the local tensor only if it is a single rectangle of the global tensor. A
    `_StridedShard` can leave a rank holding several chunks; this accepts them
    only if they sit at the same offset relative to the local tensor and tile it,
    and rejects them otherwise.

    Args:
        metadata: DTensor sharding metadata describing the distribution.
        rank: The rank to compute shard info for.

    Returns:
        Tuple of (local_shape, global_offset) as tuples of ints.

    Raises:
        ValueError: If the rank is not in the mesh, or its local tensor holds
            several chunks of the global tensor that one offset cannot describe.
    """
    coordinate = _mesh_coordinate(metadata, rank)
    placements = _to_dtensor_placements(metadata)

    local_shape, global_offset = _compute_local_shape_and_global_offset(
        torch.Size(metadata.global_shape),
        metadata.mesh_spec.mesh_shape,
        list(coordinate),
        placements,
    )

    if any(isinstance(p, DTensorStridedShard) for p in placements):
        chunks = _local_chunks(metadata, rank)
        # Goes away once HF consolidation reads chunks instead of one offset.
        if len(chunks) > 1:
            offsets = {
                tuple(glob - loc for glob, loc in zip(c.global_offset, c.local_offset))
                for c in chunks
            }
            # The chunks are disjoint and inside the local tensor, so if their
            # sizes add up to its size, they tile it.
            if len(offsets) != 1 or sum(
                math.prod(c.local_size) for c in chunks
            ) != math.prod(local_shape):
                raise ValueError(
                    f"Rank {rank}'s local tensor holds {len(chunks)} separate "
                    f"chunks of the global tensor with placements "
                    f"{metadata.placements}, which a single global offset cannot "
                    "describe"
                )
            return tuple(local_shape), offsets.pop()

    return local_shape, global_offset


def _intersect_slices(s1: TensorSlice, s2: TensorSlice) -> TensorSlice | None:
    """Calculate intersection of two multi-dimensional slices.

    Args:
        s1: First tuple of slices (one per dimension).
        s2: Second tuple of slices (one per dimension).

    Returns:
        Tuple of intersection slices, or None if no intersection exists.
    """
    if len(s1) != len(s2):
        return None

    intersection = []
    for a, b in zip(s1, s2):
        start = max(a.start, b.start)
        stop = min(a.stop, b.stop)
        if start >= stop:
            return None
        intersection.append(slice(start, stop))

    return tuple(intersection)


def _local_offset_of(global_slice: TensorSlice, chunk: TensorChunk) -> tuple[int, ...]:
    """Where ``global_slice``, which lies inside ``chunk``, starts in the local tensor."""
    return tuple(
        s.start - global_start + local_start
        for s, global_start, local_start in zip(
            global_slice, chunk.global_offset, chunk.local_offset
        )
    )


def _load_plans_between_chunks(
    src_rank: int,
    src_chunks: tuple[TensorChunk, ...],
    targets: Sequence[tuple[TensorChunk, TensorSlice]],
) -> list[LoadPlan]:
    """One LoadPlan for each overlap between a source chunk and a target chunk.

    Args:
        src_rank: Rank whose local tensor holds ``src_chunks``.
        src_chunks: Chunks of the source rank's local tensor.
        targets: Chunks of the target rank's local tensor, each with the slice
            of the global tensor it holds.

    Returns:
        LoadPlans with offsets into the source and target local tensors, in
        source chunk order, then target chunk order. The plans name no path:
        they are reused as-is for every path with this source rank's chunks
        and this target layout.
    """
    load_plans: list[LoadPlan] = []
    for src_chunk in src_chunks:
        src_global_slice = src_chunk.global_slice
        for target_chunk, target_global_slice in targets:
            intersection = _intersect_slices(src_global_slice, target_global_slice)
            if intersection is None:
                continue
            sizes = tuple(s.stop - s.start for s in intersection)
            load_plans.append(
                LoadPlan(
                    offsets=_local_offset_of(intersection, target_chunk),
                    sizes=sizes,
                    src_rank=src_rank,
                    src_offsets=_local_offset_of(intersection, src_chunk),
                    src_sizes=sizes,
                    transpose_dims=(),
                )
            )
    return load_plans


class _LayoutPlan(NamedTuple):
    """The plans for one target layout against one list of source groups."""

    plans: tuple[LoadPlan, ...]
    # False if a source group's metadata cannot be planned by this resharder.
    reshardable: bool
    has_target_chunks: bool


def _plan_layout(
    target_sharding: _TensorMetadata,
    source_groups: Sequence[GlobalObjectMetadata],
    current_rank: int,
) -> _LayoutPlan:
    """Intersect the target rank's chunks with each source rank's chunks.

    Source ranks whose chunks equal those of a rank already planned, as
    replicated ranks' do, are skipped.
    """
    target_chunks = _chunks_of(target_sharding, current_rank)
    targets = [(chunk, chunk.global_slice) for chunk in target_chunks]
    load_plans: list[LoadPlan] = []
    seen_source_chunks: set[tuple[TensorChunk, ...]] = set()
    for group in source_groups:
        src_sharding = group.sharding_metadata
        if not isinstance(src_sharding, _TensorMetadata):
            return _LayoutPlan((), False, bool(target_chunks))
        if (
            isinstance(src_sharding, UnannotatedTensorShardingMetadata)
            or isinstance(target_sharding, UnannotatedTensorShardingMetadata)
        ) and src_sharding.global_shape != target_sharding.global_shape:
            return _LayoutPlan((), False, bool(target_chunks))
        for src_rank in group.ranks:
            src_chunks = _chunks_of(src_sharding, src_rank)
            if src_chunks in seen_source_chunks:
                continue
            seen_source_chunks.add(src_chunks)
            load_plans.extend(_load_plans_between_chunks(src_rank, src_chunks, targets))
    return _LayoutPlan(tuple(load_plans), True, bool(target_chunks))


class DefaultResharder(Resharder):
    """Resharder for DTensor checkpoints.

    Uses DTensor's native placement APIs to compute shard geometry and plan
    resharding during checkpoint loading. Supports transitions between different
    Shard, StridedShard and Replicate placements and device mesh configurations.
    Each rank's local tensor is described by its chunks of the global tensor, so
    a `_StridedShard` that leaves a rank holding several separate chunks is
    planned chunk by chunk.
    """

    @override
    def extract_sharding_metadata(
        self,
        item_key: str,
        item_value: Any,
    ) -> dict[NestedPath, ShardingMetadata]:
        """Extract sharding metadata for all tensor leaves in the item.

        Each DTensor gets DTensorShardingMetadata. A tensor with no sharding
        annotation, and a ``CheckpointableTensor`` whose one declared shard is
        its whole local tensor at offset zero (so the annotation describes no
        real sharding), both get UnannotatedTensorShardingMetadata. A
        ``CheckpointableTensor`` describing genuine sharding, padding, or more
        than one shard raises instead of silently dropping the path: use
        CheckpointableTensorResharder for such items.

        Args:
            item_key: The checkpoint item key (e.g., "model", "optimizer").
            item_value: The item's value (e.g., state_dict).

        Returns:
            Dictionary mapping NestedPath to ShardingMetadata for each tensor.

        Raises:
            ValueError: If a ``CheckpointableTensor`` leaf's annotation
                describes real sharding, padding, or several shards.
        """
        result: dict[NestedPath, ShardingMetadata] = {}
        plain_tensor_paths: list[NestedPath] = []

        def _collect(path: CheckpointPath, obj: Any, _: Any) -> None:
            if isinstance(obj, DTensor):
                result[path.nested_path] = DTensorShardingMetadata.from_dtensor(obj)
            elif isinstance(obj, torch.Tensor):
                if isinstance(obj, CheckpointableTensor) and not (
                    _is_whole_checkpointable_tensor(obj, tuple(obj.shape))
                ):
                    raise ValueError(
                        f"{path} has a CheckpointableTensor annotation that "
                        "DefaultResharder cannot interpret: it describes a "
                        "sharded, padded, or multi-shard tensor rather than a "
                        "whole one. Use CheckpointableTensorResharder for "
                        "this item instead."
                    )
                result[path.nested_path] = (
                    UnannotatedTensorShardingMetadata.from_tensor(obj)
                )
                plain_tensor_paths.append(path.nested_path)

        walk_checkpoint_structure(
            item_key=item_key,
            source=item_value,
            target=None,
            leaf_fn=_collect,
        )
        if plain_tensor_paths:
            logger.warning(
                "Found %s plain tensors in checkpoint item %r; treating them as "
                "whole tensors held by each rank that saves them. sample_paths=%s",
                len(plain_tensor_paths),
                item_key,
                plain_tensor_paths[:10],
            )
        return result

    @override
    def should_reshard(
        self,
        source_metadata: DistributedItemMetadata | None,
        target_metadata: dict[NestedPath, ShardingMetadata] | None,
    ) -> bool:
        """Reshard unless this rank's own file holds each target as it is now.

        A DTensor target matches a source group with equal metadata. A plain
        tensor target matches only if this rank saved the same whole tensor,
        or, for older checkpoints, if it was recorded as replicated over the
        same world. Every safetensors source is resharded, even one whose
        sharding matches.

        Raises:
            ValueError: If the ranks that saved a requested plain tensor
                disagree about it.
        """
        if source_metadata is not None and target_metadata is not None:
            check_unannotated_tensor_sources(target_metadata, source_metadata)
        # Safetensors stores bare tensors, so saving a DTensor drops its wrapper.
        # A direct read cannot tell the resulting local shard from a whole tensor;
        # only the resharder, which takes sharding from metadata, can place it.
        if (
            source_metadata is not None
            and target_metadata is not None
            and any(
                layout is not None
                and isinstance(layout.serialization_format, SafetensorsSerialization)
                for layout in source_metadata.rank_to_layout_info.values()
            )
        ):
            return True
        if source_metadata is None or target_metadata is None:
            return False
        rank = dist.get_rank() if dist.is_initialized() else 0
        matched_plain: set[tuple[int, UnannotatedTensorShardingMetadata]] = set()
        for nested_path, target_sharding in target_metadata.items():
            groups = source_metadata.nested_path_to_metadata.get(nested_path)
            if groups is None:
                continue
            if isinstance(target_sharding, UnannotatedTensorShardingMetadata):
                key = (id(groups), target_sharding)
                if key not in matched_plain:
                    if not _holds_whole_tensor(target_sharding, groups, rank):
                        return True
                    matched_plain.add(key)
            elif not any(
                group.sharding_metadata == target_sharding for group in groups
            ):
                return True
        return False

    @override
    def generate_load_plans(
        self,
        item_key: str,
        target: Any,
        target_metadata: dict[NestedPath, ShardingMetadata],
        source_metadata: DistributedItemMetadata,
    ) -> ReshardingInfo:
        """Plan which source chunks fill each target tensor, without reading data.

        Args:
            item_key: The checkpoint item key being loaded (e.g., "model").
            target: The item's live value, which the planned chunks are written into.
            target_metadata: This rank's target sharding from extract_sharding_metadata.
            source_metadata: Source checkpoint's distributed metadata for this item.

        Returns:
            ReshardingInfo binding each planned path to its target tensor.
        """
        check_unannotated_tensor_sources(target_metadata, source_metadata)
        load_plans, non_reshardable_paths = self._plan_from_metadata(
            target_metadata, source_metadata
        )
        return ReshardingInfo(
            nested_path_to_load_plans=load_plans,
            non_reshardable_paths=non_reshardable_paths,
            nested_path_to_target_tensors=self.resolve_targets(item_key, target),
        )

    def _plan_from_metadata(
        self,
        target_metadata: dict[NestedPath, ShardingMetadata],
        source_metadata: DistributedItemMetadata,
    ) -> tuple[dict[NestedPath, tuple[LoadPlan, ...]], list[NestedPath]]:
        """Generate load plans by computing chunk mappings between source and target.

        For each NestedPath in target_metadata:
        1. Compute the non-empty chunks of the current rank's local tensor.
        2. For each source rank, compute the non-empty chunks of its local tensor.
        3. Intersect every source chunk with every target chunk.
        4. For each intersection, create a LoadPlan in local coordinates.
        5. Deduplicate across replicated source ranks.

        Paths with the same target layout and equal source groups share one
        ``_LayoutPlan`` for the call: its ``LoadPlan``\\ s name no path, so the
        very same tuple is reused for every such path, computed once.

        Args:
            target_metadata: Target sharding metadata for this rank.
            source_metadata: Source distributed metadata with rank groups.

        Returns:
            The load plans for each target path, and the paths that could not
            be planned.
        """
        current_rank = dist.get_rank() if dist.is_initialized() else 0

        result: dict[NestedPath, tuple[LoadPlan, ...]] = {}
        non_reshardable_paths: list[NestedPath] = []

        layout_plans = _LayoutPlanCache[_LayoutPlan]()

        for nested_path, target_sharding in target_metadata.items():
            if not isinstance(
                target_sharding,
                (DTensorShardingMetadata, UnannotatedTensorShardingMetadata),
            ):
                non_reshardable_paths.append(nested_path)
                continue

            source_groups = source_metadata.nested_path_to_metadata.get(nested_path)
            if source_groups is None:
                logger.warning(f"Missing source metadata for path: {nested_path}")
                non_reshardable_paths.append(nested_path)
                continue

            layout_plan = layout_plans.get_or_plan(
                target_sharding,
                source_groups,
                functools.partial(
                    _plan_layout, target_sharding, source_groups, current_rank
                ),
            )
            if not layout_plan.reshardable:
                non_reshardable_paths.append(nested_path)
            elif layout_plan.plans:
                result[nested_path] = layout_plan.plans
            elif layout_plan.has_target_chunks:
                logger.warning(
                    f"No source DTensor shard intersects target shard for path: {nested_path}"
                )
                non_reshardable_paths.append(nested_path)

        # Check for collisions before deduplicating candidates by FQN and slice.
        # This keeps the plans it does not drop, rather than copying them, so a
        # path whose dedup is a no-op keeps the exact LoadPlan instances (if
        # not the exact tuple) another path with the same layout shares.
        if result:
            fqn_keyed_result, fqn_to_path = convert_nested_path_dict_to_fqn(result)
            optimized_str_result, _selected_ranks = deduplicate_source_chunks(
                fqn_keyed_result
            )
            return {
                fqn_to_path[fqn]: tuple(plans)
                for fqn, plans in optimized_str_result.items()
            }, non_reshardable_paths

        return {}, non_reshardable_paths
