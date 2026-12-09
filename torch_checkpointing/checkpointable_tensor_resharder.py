# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Resharding for tensors described by ``CheckpointableTensor`` annotations.

``CheckpointableTensorResharder`` records every sharded tensor as
``CheckpointableTensorShardingMetadata``: the shards of a local tensor, each a
block of the logical global tensor. A tensor implementing
``CheckpointableTensor`` describes its shards itself; a ``DTensor``'s shards are
derived from its placements. Any other tensor is recorded as
``UnannotatedTensorShardingMetadata``: one shard covering the whole tensor.
Loading needs nothing else: each target shard is filled from the saved shards
that overlap it.

This resharder is experimental. For loads of ``DTensor`` state,
``DefaultResharder`` is still recommended.
"""

import logging
from functools import partial
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from typing_extensions import override

from ._plan_cache import _LayoutPlanCache
from .checkpoint_layout import SafetensorsSerialization
from .checkpointable import CheckpointableTensor
from .checkpointable_tensor_metadata import CheckpointableTensorShardingMetadata
from .distributed_metadata import (
    DistributedItemMetadata,
    GlobalObjectMetadata,
    ShardingMetadata,
    UnannotatedTensorShardingMetadata,
)
from .resharding import LoadPlan, Resharder, ReshardingInfo
from .resharding_utils import check_unannotated_tensor_sources
from .tensor_chunk import TensorSlice
from .types import CheckpointPath, NestedPath
from .walk_utils import walk_checkpoint_structure

logger: logging.Logger = logging.getLogger(__name__)

__all__ = ["CheckpointableTensorResharder"]

# A saved shard: the rank to read it from, its slice of the global tensor, and
# where that slice starts in the rank's saved local tensor.
_SourceShard = tuple[int, TensorSlice, tuple[int, ...]]
_TargetMetadata = (
    CheckpointableTensorShardingMetadata | UnannotatedTensorShardingMetadata
)

# Metadata this resharder can plan from and into.
_PlannableMetadata = (
    CheckpointableTensorShardingMetadata,
    UnannotatedTensorShardingMetadata,
)


def _shards(
    metadata: CheckpointableTensorShardingMetadata | UnannotatedTensorShardingMetadata,
) -> list[tuple[TensorSlice, tuple[int, ...]]]:
    """Each non-empty shard's slice of the global tensor and its local offset."""
    if isinstance(metadata, UnannotatedTensorShardingMetadata):
        shape = metadata.global_shape
        if not all(shape):
            return []
        return [(tuple(slice(0, size) for size in shape), (0,) * len(shape))]
    return [
        (
            tuple(
                slice(start, start + size) for start, size in zip(global_offset, sizes)
            ),
            local_offset,
        )
        for global_offset, local_offset, sizes in zip(
            metadata.global_offsets, metadata.local_offsets, metadata.local_sizes
        )
        if all(sizes)
    ]


def _intersect(a: TensorSlice, b: TensorSlice) -> TensorSlice | None:
    """The slice that ``a`` and ``b`` share, or None if they do not overlap."""
    overlap = tuple(
        slice(max(x.start, y.start), min(x.stop, y.stop)) for x, y in zip(a, b)
    )
    return overlap if all(s.start < s.stop for s in overlap) else None


def _replace_dim(tensor_slice: TensorSlice, dim: int, dim_slice: slice) -> TensorSlice:
    """``tensor_slice`` with its slice along ``dim`` replaced by ``dim_slice``."""
    return (*tensor_slice[:dim], dim_slice, *tensor_slice[dim + 1 :])


def _subtract(tensor_slice: TensorSlice, cut: TensorSlice) -> list[TensorSlice]:
    """Disjoint slices covering the part of ``tensor_slice`` outside ``cut``, which overlaps it.

    Along each dimension in turn, the remainder of ``tensor_slice`` gives up its
    part before ``cut`` and its part after ``cut`` as pieces, then narrows to
    where it meets ``cut``.
    """
    pieces: list[TensorSlice] = []
    remainder = tensor_slice
    for dim, (dim_range, cut_range) in enumerate(zip(tensor_slice, cut)):
        before = slice(dim_range.start, cut_range.start)
        after = slice(cut_range.stop, dim_range.stop)
        if before.start < before.stop:
            pieces.append(_replace_dim(remainder, dim, before))
        if after.start < after.stop:
            pieces.append(_replace_dim(remainder, dim, after))
        inside = slice(
            max(dim_range.start, cut_range.start), min(dim_range.stop, cut_range.stop)
        )
        remainder = _replace_dim(remainder, dim, inside)
    return pieces


def _to_local(
    starts: tuple[int, ...], global_slice: TensorSlice, local_offset: tuple[int, ...]
) -> tuple[int, ...]:
    """Where global indices ``starts`` are in the local tensor of a shard.

    The shard holds ``global_slice`` of the global tensor, from ``local_offset`` on.
    """
    return tuple(
        start - dim_range.start + offset
        for start, dim_range, offset in zip(starts, global_slice, local_offset)
    )


def _plan_shard(
    target_slice: TensorSlice,
    target_offset: tuple[int, ...],
    sources: list[_SourceShard],
) -> list[LoadPlan] | None:
    """Plans that fill one target shard, or None if part of it is in no source.

    Each part is read from the first source shard in ``sources`` that holds it:
    greedily, each overlap is planned and cut out of what remains. Every element
    is read once, but the plans need not be the fewest. When along each
    dimension any two saved shards are equal or disjoint, as for a ``DTensor``'s
    shards, the part of each saved shard inside the target falls within one
    remaining slice, so each saved shard the target needs gets exactly one plan.
    Saved shards that overlap partly can split the remainder into more plans
    than needed: more, smaller reads of the same bytes. Finding the fewest plans
    in general is a set cover problem, not worth solving unless such layouts
    turn out to matter. The plans name no path: they are reused as-is for
    every path with this target shard and this list of source shards.
    """
    plans: list[LoadPlan] = []
    uncovered = [target_slice]
    for rank, source_slice, source_offset in sources:
        remaining: list[TensorSlice] = []
        for uncovered_slice in uncovered:
            overlap = _intersect(uncovered_slice, source_slice)
            if overlap is None:
                remaining.append(uncovered_slice)
                continue
            starts = tuple(s.start for s in overlap)
            sizes = tuple(s.stop - s.start for s in overlap)
            plans.append(
                LoadPlan(
                    offsets=_to_local(starts, target_slice, target_offset),
                    sizes=sizes,
                    src_rank=rank,
                    src_offsets=_to_local(starts, source_slice, source_offset),
                    src_sizes=sizes,
                )
            )
            remaining.extend(_subtract(uncovered_slice, source_slice))
        uncovered = remaining
        if not uncovered:
            return plans
    return None


class CheckpointableTensorResharder(Resharder):
    """Resharder that records tensors as ``CheckpointableTensorShardingMetadata``.

    Experimental: for state made of ``DTensor``\\ s, ``DefaultResharder`` is
    still preferred.

    It reshards three kinds of tensors:

    - Tensors implementing ``CheckpointableTensor``, whose annotations describe
      their shards.
    - ``DTensor``\\ s, whose annotations it derives from their placements.
    - Any other tensor, which the rank saving it holds whole. Only the ranks
      that saved such a tensor are read for it.

    It cannot interpret ``DTensorShardingMetadata`` that ``DefaultResharder``
    saved: a load that reshards a path saved that way reports it in
    ``ReshardingInfo.non_reshardable_paths``. Such a path does not by itself
    make a plain tensor target reshard, so when nothing else in the item needs
    resharding, the reader loads the whole item directly.

    Each part of a target shard is read from the lowest source rank that saved
    it, so replicated and overlapping saved shards are each read once. A path is
    planned only if the saved shards cover every one of its target shards; plans
    are plain copies, as ``DefaultLoadPlanExecutor`` requires.
    """

    @override
    def extract_sharding_metadata(
        self,
        item_key: str,
        item_value: Any,
    ) -> dict[NestedPath, ShardingMetadata]:
        """Record each tensor leaf of the item.

        Args:
            item_key: The checkpoint item key (e.g., "model", "optimizer").
            item_value: The item's value (e.g., state_dict).

        Returns:
            ``CheckpointableTensorShardingMetadata`` for each ``DTensor`` and
            ``CheckpointableTensor``, and ``UnannotatedTensorShardingMetadata``
            for each other tensor, keyed by its NestedPath.
        """
        result: dict[NestedPath, ShardingMetadata] = {}

        def _collect(path: CheckpointPath, obj: Any, _: Any) -> None:
            if isinstance(obj, DTensor):
                result[path.nested_path] = (
                    CheckpointableTensorShardingMetadata.from_dtensor(obj)
                )
            elif isinstance(obj, torch.Tensor):
                if isinstance(obj, CheckpointableTensor):
                    result[path.nested_path] = (
                        CheckpointableTensorShardingMetadata.from_tensor(obj)
                    )
                else:
                    result[path.nested_path] = (
                        UnannotatedTensorShardingMetadata.from_tensor(obj)
                    )

        walk_checkpoint_structure(
            item_key=item_key,
            source=item_value,
            target=None,
            leaf_fn=_collect,
        )
        return result

    @override
    def should_reshard(
        self,
        source_metadata: DistributedItemMetadata | None,
        target_metadata: dict[NestedPath, ShardingMetadata] | None,
    ) -> bool:
        """Reshard unless this rank saved each target tensor's current shards.

        The metadata describes one rank's local tensor, so a target matches only
        what this rank saved: another rank that saved equal metadata wrote a
        different file. A plain tensor target saved only as
        ``DTensorShardingMetadata`` is not compared, as this resharder cannot
        interpret that metadata. Safetensors sources are always resharded.

        Raises:
            ValueError: If the ranks that saved a requested plain tensor
                disagree about it.
        """
        if source_metadata is None or target_metadata is None:
            return False
        check_unannotated_tensor_sources(target_metadata, source_metadata)
        # Safetensors stores bare tensors, dropping a DTensor's wrapper, so a
        # direct read cannot place the local tensor; planned loads can.
        if any(
            layout is not None
            and isinstance(layout.serialization_format, SafetensorsSerialization)
            for layout in source_metadata.rank_to_layout_info.values()
        ):
            return True
        rank = dist.get_rank() if dist.is_initialized() else 0
        # The source keeps group lists alive for this decision. Reuse the
        # rank lookup and skip lists of metadata we cannot interpret for plain targets.
        saved_by_rank: dict[int, ShardingMetadata | None] = {}
        comparable_to_plain: dict[int, bool] = {}
        for nested_path, target_sharding in target_metadata.items():
            groups = source_metadata.nested_path_to_metadata.get(nested_path)
            if groups is None:
                continue
            key = id(groups)
            if isinstance(target_sharding, UnannotatedTensorShardingMetadata):
                if key not in comparable_to_plain:
                    comparable_to_plain[key] = any(
                        isinstance(group.sharding_metadata, _PlannableMetadata)
                        for group in groups
                    )
                if not comparable_to_plain[key]:
                    continue
            if key not in saved_by_rank:
                saved_by_rank[key] = source_metadata.get_metadata_for_path_and_rank(
                    nested_path, rank
                )
            if saved_by_rank[key] != target_sharding:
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
        """Plan which saved shards fill each target tensor, without reading data.

        Args:
            item_key: The checkpoint item key being loaded (e.g., "model").
            target: The item's live value, which the planned chunks are written into.
            target_metadata: This rank's target sharding from extract_sharding_metadata.
            source_metadata: Source checkpoint's distributed metadata for this item.

        Returns:
            ReshardingInfo binding each planned path to its target tensor. Tensor
            leaves without metadata this resharder records, and paths the
            source cannot fill, are non-reshardable.

        Raises:
            ValueError: If the ranks that saved a requested plain tensor
                disagree about it.
        """
        check_unannotated_tensor_sources(target_metadata, source_metadata)
        targets = self.resolve_targets(item_key, target)
        load_plans: dict[NestedPath, tuple[LoadPlan, ...]] = {}
        non_reshardable_paths: list[NestedPath] = []
        planned = _LayoutPlanCache[tuple[LoadPlan, ...] | None]()
        for nested_path in dict.fromkeys([*targets, *target_metadata]):
            target_sharding = target_metadata.get(nested_path)
            plans = (
                self._plan_path(nested_path, target_sharding, source_metadata, planned)
                if nested_path in targets
                and isinstance(target_sharding, _PlannableMetadata)
                else None
            )
            if plans is None:
                non_reshardable_paths.append(nested_path)
            elif plans:
                load_plans[nested_path] = plans
        return ReshardingInfo(
            nested_path_to_load_plans=load_plans,
            non_reshardable_paths=non_reshardable_paths,
            nested_path_to_target_tensors={path: targets[path] for path in load_plans},
        )

    def _plan_path(
        self,
        nested_path: NestedPath,
        target_sharding: _TargetMetadata,
        source_metadata: DistributedItemMetadata,
        planned: _LayoutPlanCache[tuple[LoadPlan, ...] | None],
    ) -> tuple[LoadPlan, ...] | None:
        """Plans that fill the target at ``nested_path``, or None if none can.

        The returned tuple, when not ``None``, is shared as-is with every
        other path whose target layout and source groups match: it is never
        copied or rebound, since a ``LoadPlan`` names no path.
        """
        groups = source_metadata.nested_path_to_metadata.get(nested_path)
        if groups is None:
            logger.warning("Missing source metadata for path: %s", nested_path)
            return None

        return planned.get_or_plan(
            target_sharding,
            groups,
            partial(self._plan_groups, nested_path, target_sharding, groups),
        )

    def _plan_groups(
        self,
        nested_path: NestedPath,
        target_sharding: _TargetMetadata,
        groups: list[GlobalObjectMetadata],
    ) -> tuple[LoadPlan, ...] | None:
        """Plans that fill the target at ``nested_path`` from ``groups``, or None."""
        sources: list[_SourceShard] = []
        # Every rank of a group saved the same shards: read them from the lowest.
        for group in sorted(groups, key=lambda group: min(group.ranks)):
            saved = group.sharding_metadata
            if (
                not isinstance(saved, _PlannableMetadata)
                or saved.global_shape != target_sharding.global_shape
            ):
                logger.warning(
                    "Source metadata %s for path %s cannot fill a target of "
                    "global shape %s",
                    type(saved).__name__,
                    nested_path,
                    target_sharding.global_shape,
                )
                return None
            rank = min(group.ranks)
            sources.extend(
                (rank, global_slice, offset) for global_slice, offset in _shards(saved)
            )

        plans: list[LoadPlan] = []
        for global_slice, offset in _shards(target_sharding):
            shard_plans = _plan_shard(global_slice, offset, sources)
            if shard_plans is None:
                logger.warning(
                    "Saved shards of path %s do not cover its target slice %s",
                    nested_path,
                    global_slice,
                )
                return None
            plans.extend(shard_plans)
        return tuple(plans)
