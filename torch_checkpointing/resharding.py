# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Resharding APIs for checkpoint loading across different distributed configurations.

This module provides the abstract base class for customizing resharding logic
during checkpoint loading. Implementations plan how data from source checkpoints
maps to target tensors when distributed configurations differ; a
``LoadPlanExecutor`` then reads the planned data.
"""

import abc
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.distributed.tensor import DTensor

from .distributed_metadata import (
    DistributedItemMetadata,
    ShardingMetadata,
)
from .types import CheckpointPath, NestedPath
from .walk_utils import walk_checkpoint_structure


@dataclass(frozen=True)
class LoadPlan:
    """Describe a copy between chunks without naming either tensor.

    The plan specifies a source rank and local tensor coordinates. The default
    executor uses the enclosing path to find the bound target tensor and the
    same-named source tensor in the checkpoint file.

    Attributes:
        offsets: Position of the chunk inside the target tensor that
            ``ReshardingInfo.nested_path_to_target_tensors`` binds to the plan's path.
        sizes: Shape of the chunk inside that target tensor.
        src_rank: Source rank identifying which checkpoint file to read from.
        src_offsets: Position of the chunk inside the source tensor.
        src_sizes: Shape of the chunk inside the source tensor.
        src_dtype: Canonical source tensor dtype, such as ``torch.float16``.
        transpose_dims: Permutation of the source chunk's dimensions to apply
            before copying it into the target; empty means none.
    """

    # Target chunk info
    offsets: tuple[int, ...]
    sizes: tuple[int, ...]

    # Source chunk info
    src_rank: int
    src_offsets: tuple[int, ...]
    src_sizes: tuple[int, ...]

    # Only used for transposition
    transpose_dims: tuple[int, ...] = ()

    # Source element size in bytes (e.g., 4 for float32, 2 for bfloat16).
    # 0 means not set.
    src_elem_size: int = 0

    # Empty for legacy plans; loaders resolve it from checkpoint metadata.
    src_dtype: str = ""


@dataclass
class ReshardingInfo:
    """
    The load plans for one checkpoint item, bound to the tensors they fill.

    Attributes:
        nested_path_to_load_plans: Ordered plans for each target path. The default
            executor also derives the source tensor's FQN from that path. Built-in
            resharders use tuples; executors treat all sequences as read-only.
        non_reshardable_paths: List of NestedPaths that could not be resharded.
        nested_path_to_target_tensors: The tensor each planned path loads into; plan
            coordinates are in its shape. Every path of
            ``nested_path_to_load_plans`` must have one. Paths without plans may
            have one too, and are not written.
    """

    nested_path_to_load_plans: Mapping[NestedPath, Sequence[LoadPlan]]
    non_reshardable_paths: list[NestedPath]
    # Left out of repr and ==: printing tensors dumps their data, and comparing
    # them is elementwise rather than a bool.
    nested_path_to_target_tensors: dict[NestedPath, torch.Tensor] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        unbound = (
            self.nested_path_to_load_plans.keys()
            - self.nested_path_to_target_tensors.keys()
        )
        if unbound:
            raise ValueError(f"Planned paths have no target tensor: {list(unbound)}")


class Resharder(abc.ABC):
    """
    Abstract base class for customizing resharding logic during checkpoint loading.

    This class defines the interface for handling resharding of checkpointed state
    (tensors, parameters) when loading across different sharding strategies or device
    meshes. Implementations control how data chunks from source checkpoints are mapped
    to target tensors.

    The API operates at item level (e.g., "model", "optimizer"), with path-level
    details being internal to resharder implementations.

    Typical use cases include:
      - Resharding tensors when changing parallelism strategies (e.g., data parallel
        to tensor parallel).
      - Loading checkpoints across different device mesh configurations.
      - Handling custom sharding annotations or non-standard tensor layouts.
      - Supporting advanced resharding scenarios where source and target layouts
        differ significantly.
    """

    @property
    def skip_resharding(self) -> bool:
        """If True, load this item without checking whether it needs resharding.

        A resharding load is expensive: the reader loads the checkpoint's
        distributed metadata, then calls ``should_reshard`` to compare each item's
        saved sharding with the target's. On a job retry whose mesh matches the
        one that saved the checkpoint, both are wasted work, so a resharder can
        opt out with this property.

        How the reader loads::

            load(path) or load(path, metadata_format=...)
                                            |
                                            v
            +-----------------------------------------------------------+
            | Every item has no resharder, or a resharder that skips,   |-- no --+
            | and metadata_format is unset or rank addressable?         |        |
            +-----------------------------------------------------------+        |
                    | yes                                                         v
                    v                                        +-------------------------------------------+
            +-------------------------------------------+   | Load metadata once, for every item. With  |
            | Read each item's file for this rank, in   |   | metadata_format: only that format, and    |
            | full, without loading metadata. Layout:   |   | raise if the checkpoint lacks it.         |
            | 1. The item's configured layout, if set.  |   | Without: the reader's own formats.        |
            | 2. The default <item_key>_<rank>.pt.      |   +-------------------------------------------+
            | A missing file raises, naming the item.   |                         | for each item, including
            +-------------------------------------------+                         | items with no resharder
                                                                                  v
                                                            +-------------------------------------------+
                                                            | Resharder that does not skip, and         |-yes-> Reshard
                                                            | should_reshard?                           |
                                                            +-------------------------------------------+
                                                                                  | no
                                                                                  v
                                                            +-------------------------------------------+
                                                            | metadata_format not rank addressable and  |-yes-> Raise:
                                                            | its metadata describes this item?         |       needs a
                                                            +-------------------------------------------+       resharder
                                                                                  | no
                                                                                  v
                                                            +-------------------------------------------+
                                                            | Read the item's file for this rank, in    |
                                                            | full. Layout:                             |
                                                            | 1. The layout the metadata records for    |
                                                            |    this rank, if any.                     |
                                                            | 2. The item's configured layout, if set.  |
                                                            | 3. The default <item_key>_<rank>.pt.      |
                                                            | A missing file raises, naming the item.   |
                                                            +-------------------------------------------+

        Subclasses can override this property to control skip behavior.
        Default is False (perform resharding as normal).
        """
        return False

    @abc.abstractmethod
    def extract_sharding_metadata(
        self,
        item_key: str,
        item_value: Any,
    ) -> dict[NestedPath, ShardingMetadata]:
        """
        Extract sharding metadata for a checkpoint item.

        This method walks the item's value and extracts ShardingMetadata for each
        sharded object (e.g., DTensor) found within. The walking logic is handled
        internally by the implementation.

        Args:
            item_key: The checkpoint item key (e.g., "model", "optimizer")
            item_value: The item's value (e.g., state_dict, tensor, etc.)

        Returns:
            Dictionary mapping NestedPath (within item) to ShardingMetadata for each
            sharded object within the item. Empty dict if no sharded objects.
        """
        ...

    def should_reshard(
        self,
        source_metadata: DistributedItemMetadata | None,
        target_metadata: dict[NestedPath, ShardingMetadata] | None,
    ) -> bool:
        """
        Determine if resharding is needed for a specific checkpoint item.

        This method compares the source distributed metadata from the checkpoint
        with the target metadata to decide whether resharding is necessary.

        The default implementation returns True if metadata differs between source
        and target for any common path.

        Subclasses can override this method to implement custom logic, such as:
        - Checking specific metadata fields (e.g., only mesh topology)
        - Supporting partial compatibility (e.g., allowing certain layout differences)
        - Adding performance-based heuristics

        Args:
            source_metadata: Distributed metadata from the checkpoint being loaded.
                None if the checkpoint doesn't contain metadata.
            target_metadata: This rank's target sharding from extract_sharding_metadata().
                None if not provided by the user.

        Returns:
            True if resharding is needed, False otherwise.
        """
        # If either metadata is missing, we cannot reshard
        if source_metadata is None or target_metadata is None:
            return False

        # Compare target metadata for each nested path against source rank groups
        for nested_path, target_sharding in target_metadata.items():
            if nested_path not in source_metadata.nested_path_to_metadata:
                continue  # Path not in source - will be handled as missing

            # Check if any source rank group has matching metadata for this path
            found_match = False
            for group in source_metadata.nested_path_to_metadata[nested_path]:
                if group.sharding_metadata == target_sharding:
                    found_match = True
                    break

            if not found_match:
                return True  # This path needs resharding

        return False

    def resolve_targets(
        self,
        item_key: str,
        target: Any,
    ) -> dict[NestedPath, torch.Tensor]:
        """
        Return the local tensor that each tensor leaf of ``target`` loads into.

        Load plans address these tensors, so ``generate_load_plans`` binds them
        into the ``ReshardingInfo`` it returns. The default returns every tensor
        leaf, with each ``DTensor`` replaced by its local shard. Override it for
        leaves that wrap their local tensor in another type.

        A returned tensor must share storage with the live target, so that
        writing into it updates the target: return the tensor itself or a view of
        it, never a copy (``clone()``, ``contiguous()``, or a ``reshape`` that
        copies). Views need not be contiguous. Load plan coordinates are in the
        returned tensor's own shape, not in the shape of the tensor it views.

        Args:
            item_key: The checkpoint item key (e.g., "model", "optimizer")
            target: The item's live value, which loaded data is written into.

        Returns:
            Dictionary mapping the NestedPath of each tensor leaf to its local
            tensor.
        """
        tensors: dict[NestedPath, torch.Tensor] = {}

        def _collect(path: CheckpointPath, obj: Any, _: Any) -> None:
            if isinstance(obj, torch.Tensor):
                local = obj._local_tensor if isinstance(obj, DTensor) else obj
                tensors[path.nested_path] = local

        walk_checkpoint_structure(
            item_key=item_key,
            source=target,
            target=None,
            leaf_fn=_collect,
        )
        return tensors

    @abc.abstractmethod
    def generate_load_plans(
        self,
        item_key: str,
        target: Any,
        target_metadata: dict[NestedPath, ShardingMetadata],
        source_metadata: DistributedItemMetadata,
    ) -> ReshardingInfo:
        """
        Plan which saved chunks fill each target tensor of a checkpoint item.

        Planning reads no checkpoint data and does not modify ``target``: the
        reader's ``LoadPlanExecutor`` performs the planned reads afterwards.
        Bind each planned path to the tensor that its plans address, normally
        with ``resolve_targets``.

        Args:
            item_key: The checkpoint item key being loaded (e.g., "model")
            target: The item's live value, which loaded data is written into.
            target_metadata: This rank's target sharding (from extract_sharding_metadata)
            source_metadata: Source checkpoint's distributed metadata for this item

        Returns:
            The item's load plans, bound to the target tensors they fill, and
            the paths that could not be planned.
        """
        ...
