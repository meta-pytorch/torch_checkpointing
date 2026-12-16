# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Distributed checkpoint metadata required to reshard distributed tensors.

This module provides dataclasses for describing the distributed nature of
objects being checkpointed. It defines core abstract base classes that can
be extended to support various sharding frameworks.

The key components are:
- ShardingMetadata: Abstract base class with registry for polymorphic serialization
- GlobalObjectMetadata: Aggregated per-path metadata with rank grouping
- DistributedItemMetadata: Per-item view of distributed metadata for loading
- DistributedMetadata: Top-level container for checkpoint metadata
- CheckpointMetadata: Combined view of distributed and local metadata
"""

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, TYPE_CHECKING

from .checkpoint_layout import default_torch_layout_info, LayoutInfo
from .logging_utils import EventLogger, EventType
from .types import CheckpointPath, NestedPath

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)


_CURRENT_VERSION: str = "2.0"
_SUPPORTED_VERSIONS: set[str] = {"1.0", "2.0"}  # Support loading both formats


class ShardingMetadata(ABC):
    """
    Abstract base class for sharding metadata that describes how objects in a
    STATE_DICT are sharded across ranks.

    This class provides a registry mechanism for subclasses to automatically
    register themselves, enabling polymorphic serialization and deserialization
    of different sharding metadata types.

    Subclasses compare and hash by value: by default through ``_pack()``, or
    with the methods a frozen dataclass generates. See ``__hash__``.
    """

    _registry: ClassVar[dict[str, type["ShardingMetadata"]]] = {}
    _type_name: ClassVar[str]

    # auto-register subclasses, so we can use the type name at run time to call the
    # corresponding from_dict method
    def __init_subclass__(cls, /, type_name: str | None = None, **kwargs):
        super().__init_subclass__(**kwargs)
        name = type_name or cls.__name__
        ShardingMetadata._registry[name] = cls
        cls._type_name = name  # convenience for dumps

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """
        Convert the sharding metadata to a dictionary for serialization.

        Returns:
            A dictionary representation of the sharding metadata.
        """

    @classmethod
    @abstractmethod
    def from_dict(cls, d: dict[str, Any]) -> "ShardingMetadata":
        """
        Create a ShardingMetadata object from a dictionary representation.

        Returns:
            A ShardingMetadata object constructed from the dictionary.
        """
        pass

    def __eq__(self, other: object) -> bool:
        """Value equality through ``_pack()``; frozen dataclasses replace it with
        their generated ``__eq__``."""
        return isinstance(other, ShardingMetadata) and str(other._pack()) == str(
            self._pack()
        )

    def __hash__(self) -> int:
        """Hash of ``_pack()``, consistent with ``__eq__``; frozen dataclasses
        replace it with their generated ``__hash__``. Never memoize a hash in the
        instance: metadata is pickled across processes."""
        return hash(str(self._pack()))

    @property
    @abstractmethod
    def equivalent_ranks(self) -> tuple[int, ...] | None:
        """
        Return ranks that share identical metadata.

        Returns:
            Tuple of ranks with identical metadata, or None if not applicable.
        """
        ...

    def _pack(self) -> dict[str, Any]:
        """
        Pack the sharding metadata into a typed dictionary for serialization.

        Returns:
            A dictionary containing the type name and serialized data.
        """
        return {"type": self._type_name, "data": self.to_dict()}

    @classmethod
    def _unpack(cls, packed: dict[str, Any]) -> "ShardingMetadata":
        """
        Unpack a typed dictionary into a ShardingMetadata subclass instance.

        Args:
            packed: Dictionary containing 'type' and 'data' fields.

        Returns:
            A ShardingMetadata subclass instance constructed from the packed data.

        Raises:
            ValueError: If the type field is missing or unknown.
        """
        t = packed.get("type")
        if t is None:
            raise ValueError(
                "Invalid ShardingMetadata format: missing 'type' field in packed data"
            )
        if t not in ShardingMetadata._registry:
            available_types = ", ".join(sorted(ShardingMetadata._registry.keys()))
            raise ValueError(
                f"Unknown ShardingMetadata type '{t}'. "
                f"Available types: {available_types}"
            )
        metadata_cls = ShardingMetadata._registry[t]
        return metadata_cls.from_dict(packed["data"])


@dataclass(frozen=True)
class UnannotatedTensorShardingMetadata(
    ShardingMetadata, type_name="unannotated_tensor_v1"
):
    """Metadata for a plain tensor that carries no sharding annotation.

    A rank that records it holds the whole tensor. Ranks that record equal
    metadata for a path hold replicas of the same tensor; ranks that record
    nothing for the path do not hold it. Because the holders are exactly the
    ranks that record the metadata, it is never compacted by rank.

    Attributes:
        global_shape: Shape of the tensor.
        dtype: String form of the tensor's dtype, such as ``"torch.float32"``.
    """

    global_shape: tuple[int, ...]
    dtype: str

    @classmethod
    def from_tensor(cls, tensor: "torch.Tensor") -> "UnannotatedTensorShardingMetadata":
        """Describe ``tensor``, which this rank holds whole."""
        return cls(global_shape=tuple(tensor.shape), dtype=str(tensor.dtype))

    def to_dict(self) -> dict[str, Any]:
        """Convert the metadata to a JSON-compatible dictionary."""
        return {"global_shape": list(self.global_shape), "dtype": self.dtype}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "UnannotatedTensorShardingMetadata":
        """Create metadata from a serialized dictionary."""
        return cls(global_shape=tuple(d["global_shape"]), dtype=d["dtype"])

    @property
    def equivalent_ranks(self) -> tuple[int, ...] | None:
        """None: the ranks that record the metadata are the ones that hold it."""
        return None


# Type alias for metadata of all sharded objects within one checkpoint item
# Maps nested path (within item) to the sharding metadata for that object
ItemMetadata = dict[NestedPath, ShardingMetadata]
LocalMetadata = dict[str, ItemMetadata]


def _serialize_nested_path(path: NestedPath) -> str:
    """Serialize a NestedPath to a JSON string for use as dict key."""
    return json.dumps(list(path), separators=(",", ":"))


def _deserialize_nested_path(data: str) -> NestedPath:
    """Deserialize a JSON string back to a NestedPath."""
    return tuple(json.loads(data))


@dataclass(frozen=True)
class GlobalObjectMetadata:
    """
    Aggregated metadata for a single CheckpointPath from a group of ranks.

    This class combines sharding metadata for one path with the ranks that share
    this exact metadata, enabling efficient deduplication based on ShardingMetadata hash.

    Attributes:
        sharding_metadata: The ShardingMetadata for this checkpoint path.
        ranks: Tuple of ranks that share this exact metadata configuration.
    """

    sharding_metadata: ShardingMetadata
    ranks: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "sharding_metadata": self.sharding_metadata._pack(),
            "ranks": self.ranks,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GlobalObjectMetadata":
        """Create from dictionary representation."""
        return cls(
            sharding_metadata=ShardingMetadata._unpack(d["sharding_metadata"]),
            ranks=tuple(d["ranks"]),
        )


@dataclass(frozen=True)
class DistributedItemMetadata:
    """
    Per-item metadata stored directly in DistributedMetadata.

    This class stores the distributed metadata for a single checkpoint item,
    organized by nested path within that item. It provides efficient O(1) lookup
    by nested path and includes layout information for file access.

    Attributes:
        nested_path_to_metadata: Dict mapping NestedPath (within item) to list of
            GlobalObjectMetadata, each containing the sharding metadata and ranks
            that share it.
        rank_to_layout_info: Mapping from source rank to LayoutInfo for this item.
    """

    nested_path_to_metadata: dict[NestedPath, list[GlobalObjectMetadata]]
    rank_to_layout_info: dict[int, LayoutInfo | None]

    def get_layout_info(self, rank: int, item_key: str) -> LayoutInfo:
        """Layout for a given rank, defaulted when the checkpoint omits one."""
        layout = self.rank_to_layout_info.get(rank)
        if layout is None:
            layout = default_torch_layout_info(item_key, rank)
        return layout

    def get_file_path(self, rank: int, checkpoint_path: Path, item_key: str) -> Path:
        """
        Construct source file path for a given rank.

        Args:
            rank: The source rank to get the file path for.
            checkpoint_path: Base path to the checkpoint directory.
            item_key: The checkpoint item key.

        Returns:
            Full path to the checkpoint file for this rank and item.

        Raises:
            ValueError: If the item is split into parts; use
                ``LayoutInfo.part_file_paths()`` instead.
        """
        layout_info = self.get_layout_info(rank, item_key)
        if layout_info.num_parts > 1:
            raise ValueError(
                f"Item {item_key!r} on rank {rank} is split into "
                f"{layout_info.part_file_paths()}; use LayoutInfo.part_file_paths()"
            )
        return checkpoint_path / layout_info.file_path

    def get_metadata_for_path_and_rank(
        self, nested_path: NestedPath, rank: int
    ) -> ShardingMetadata | None:
        """Get sharding metadata for a specific nested path and source rank."""
        if nested_path not in self.nested_path_to_metadata:
            return None
        for group in self.nested_path_to_metadata[nested_path]:
            if rank in group.ranks:
                return group.sharding_metadata
        return None

    def get_all_ranks(self) -> set[int]:
        """Get all source ranks that have any path in this item."""
        ranks: set[int] = set()
        for groups in self.nested_path_to_metadata.values():
            for group in groups:
                ranks.update(group.ranks)
        return ranks

    def get_nested_paths(self) -> set[NestedPath]:
        """Get all nested paths in this item's metadata."""
        return set(self.nested_path_to_metadata.keys())

    def to_dict(self) -> dict[str, Any]:
        """Convert one item to the v2 wire format."""
        return self._to_dict({})

    def _to_dict(
        self, packed_groups: dict[int, list[dict[str, Any]]]
    ) -> dict[str, Any]:
        # A group list can be shared across different paths and items. The
        # source metadata keeps every list alive until the whole file is packed.
        paths: dict[str, list[dict[str, Any]]] = {}
        for path, groups in self.nested_path_to_metadata.items():
            packed = packed_groups.get(id(groups))
            if packed is None:
                packed = packed_groups[id(groups)] = [g.to_dict() for g in groups]
            paths[_serialize_nested_path(path)] = packed
        return {
            "nested_path_to_metadata": paths,
            "rank_to_layout_info": {
                rank: (layout_info.to_dict() if layout_info is not None else None)
                for rank, layout_info in self.rank_to_layout_info.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DistributedItemMetadata":
        """Decode one item from the v2 wire format."""
        return cls._from_dict(d, {})

    @classmethod
    def _from_dict(
        cls, d: dict[str, Any], decoded_groups: dict[int, list[GlobalObjectMetadata]]
    ) -> "DistributedItemMetadata":
        paths: dict[NestedPath, list[GlobalObjectMetadata]] = {}
        for path, packed in d["nested_path_to_metadata"].items():
            groups = decoded_groups.get(id(packed))
            if groups is None:
                groups = decoded_groups[id(packed)] = [
                    GlobalObjectMetadata.from_dict(g) for g in packed
                ]
            paths[_deserialize_nested_path(path)] = groups
        rank_to_layout_info = {
            int(rank): (
                LayoutInfo.from_dict(layout_dict) if layout_dict is not None else None
            )
            for rank, layout_dict in d["rank_to_layout_info"].items()
        }
        return cls(
            nested_path_to_metadata=paths,
            rank_to_layout_info=rank_to_layout_info,
        )


@dataclass(frozen=True)
class DistributedMetadata:
    """
    Container for distributed checkpoint metadata grouped by item_key.

    Uses a format where each item_key maps to a DistributedItemMetadata containing
    the nested path metadata and layout info for that item. This provides intuitive
    organization matching how users think about checkpoint items, with direct O(1)
    access via `.metadata[item_key]`.

    Each DistributedItemMetadata contains per-nested-path sharding info with a `ranks`
    field listing which ranks share this exact metadata configuration.

    In the common case (FSDP/DP), each path has a single GlobalObjectMetadata entry
    with all ranks grouped together since they share identical sharding metadata.
    This enables efficient deduplication based on ShardingMetadata hash.

    This class enables:
    - Cross-topology checkpoint loading (different mesh shapes)
    - Efficient metadata serialization/deserialization using ShardingMetadata hash
    - Support for both tensor and custom object types
    - Version-compatible checkpoint format evolution

    Attributes:
        metadata: Maps item_key to DistributedItemMetadata containing the nested
            path metadata and layout info for that item.
        world_size: Total number of ranks that participated in writing the checkpoint
        version: Metadata format version for backward compatibility.

    Example:
        >>> # Create metadata for a simple model (common case - all ranks share metadata)
        >>> all_ranks = tuple(range(100000))  # 100k ranks
        >>> nested_path = ("encoder", "weight")
        >>> item_metadata = DistributedItemMetadata(
        ...     nested_path_to_metadata={
        ...         nested_path: [GlobalObjectMetadata(sharding_metadata=dtensor_meta, ranks=all_ranks)],
        ...     },
        ...     rank_to_layout_info={0: LayoutInfo(...), 1: LayoutInfo(...), ...},
        ... )
        >>> metadata = DistributedMetadata(
        ...     metadata={"model": item_metadata},
        ...     world_size=100000,
        ... )
    """

    # Maps item_key to DistributedItemMetadata
    metadata: dict[str, DistributedItemMetadata]

    world_size: int
    version: str = _CURRENT_VERSION

    def __post_init__(self) -> None:
        """Validate distributed metadata invariants."""
        # Validate all ranks are present in each item's layout info
        expected_ranks = set(range(self.world_size))

        for item_key, item_metadata in self.metadata.items():
            actual_ranks = set(item_metadata.rank_to_layout_info.keys())
            if actual_ranks != expected_ranks:
                missing = expected_ranks - actual_ranks
                extra = actual_ranks - expected_ranks
                raise RuntimeError(
                    f"Item '{item_key}' rank_to_layout_info must contain all ranks 0 to {self.world_size - 1}. "
                    f"Missing ranks: {sorted(missing)}, Extra ranks: {sorted(extra)}"
                )

        # Validate no two ranks write to same file path (across all items)
        used_paths: dict[str, tuple[str, int]] = {}  # file_path -> (item_key, rank)
        for item_key, item_metadata in self.metadata.items():
            for rank, layout_info in item_metadata.rank_to_layout_info.items():
                if layout_info is None:
                    continue
                for file_path in layout_info.part_file_paths():
                    if file_path in used_paths:
                        other_item, other_rank = used_paths[file_path]
                        raise RuntimeError(
                            f"Item '{other_item}' rank {other_rank} & item '{item_key}' rank {rank} "
                            f"both write to the same file path {file_path}"
                        )
                    used_paths[file_path] = (item_key, rank)

    def to_dict(self) -> dict[str, Any]:
        """
        Convert the metadata to a dictionary for serialization.

        Serializes in the v2.0 grouped format.

        Returns:
            A dictionary representation of the metadata.
        """
        event_logger = EventLogger()
        packed_groups: dict[int, list[dict[str, Any]]] = {}
        result: dict[str, Any] = {
            "metadata": {
                item_key: item_metadata._to_dict(packed_groups)
                for item_key, item_metadata in self.metadata.items()
            },
            "world_size": self.world_size,
            "version": self.version,
        }

        num_items = len(result["metadata"])
        logger.info(
            f"Completed to_dict() for DistributedMetadata with {num_items} items",
            extra=event_logger(
                EventType.LOG_METRIC,
                metric_name="train.checkpoint_metadata.to_dict.latency_ms",
            ),
        )

        return result

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DistributedMetadata":
        """
        Create a DistributedMetadata object from a dictionary representation.

        Supports loading v1.0 (per-path flat) and v2.0 (grouped by item_key) formats.

        Returns:
            A DistributedMetadata object constructed from the dictionary.
        """
        event_logger = EventLogger()
        version = d.get("version", "1.0")

        if version == "2.0":
            decoded_groups: dict[int, list[GlobalObjectMetadata]] = {}
            metadata = {
                item_key: DistributedItemMetadata._from_dict(item_dict, decoded_groups)
                for item_key, item_dict in d["metadata"].items()
            }
        else:
            # v1.0 format - per-path flat, convert to v2.0 grouped format
            logger.info(
                "Converting v1.0 metadata to v2.0 format",
                extra=event_logger(
                    EventType.LOG_METRIC,
                    metric_name="train.checkpoint_metadata.v1_to_v2_conversion",
                ),
            )
            metadata = cls._convert_v1_to_v2(
                d["metadata"], d["rank_to_layout_info_mappings"]
            )

        result = cls(
            metadata=metadata,
            world_size=d["world_size"],
            version=_CURRENT_VERSION,  # Always use current version
        )

        logger.info(
            f"Completed from_dict() for DistributedMetadata with {len(result.metadata)} items (loaded from v{version})",
            extra=event_logger(
                EventType.LOG_METRIC,
                metric_name="train.checkpoint_metadata.from_dict.latency_ms",
            ),
        )

        return result

    @classmethod
    def _convert_v1_to_v2(
        cls,
        v1_metadata: dict[str, list[dict[str, Any]]],
        raw_layout_info: dict[str | int, dict[str, Any]],
    ) -> dict[str, DistributedItemMetadata]:
        """
        Convert v1.0 per-path format to v2.0 grouped format.

        v1.0 format: dict[CheckpointPath_serialized, list[GlobalObjectMetadata_dict]]
        v2.0 format: dict[item_key, DistributedItemMetadata]
        """
        # Parse layout info
        rank_to_layout_info_mappings: dict[int, dict[str, LayoutInfo | None]] = {
            int(rank): {
                key: (
                    LayoutInfo.from_dict(layout_dict)
                    if layout_dict is not None
                    else None
                )
                for key, layout_dict in layout_mapping.items()
            }
            for rank, layout_mapping in raw_layout_info.items()
        }

        # Group metadata by item_key
        item_to_nested_paths: dict[
            str, dict[NestedPath, list[GlobalObjectMetadata]]
        ] = {}

        for path_str, groups in v1_metadata.items():
            path = CheckpointPath.deserialize(path_str)
            item_key = path.item_key
            nested_path = path.nested_path

            if item_key not in item_to_nested_paths:
                item_to_nested_paths[item_key] = {}

            item_to_nested_paths[item_key][nested_path] = [
                GlobalObjectMetadata.from_dict(group) for group in groups
            ]

        # Build DistributedItemMetadata for each item
        result: dict[str, DistributedItemMetadata] = {}
        for item_key, nested_path_to_metadata in item_to_nested_paths.items():
            # Build rank_to_layout_info for this item
            rank_to_layout_info: dict[int, LayoutInfo | None] = {
                rank: layout_mapping.get(item_key)
                for rank, layout_mapping in rank_to_layout_info_mappings.items()
            }
            result[item_key] = DistributedItemMetadata(
                nested_path_to_metadata=nested_path_to_metadata,
                rank_to_layout_info=rank_to_layout_info,
            )

        return result

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DistributedMetadata):
            return False
        return (
            self.metadata == other.metadata
            and self.world_size == other.world_size
            and self.version == other.version
        )


@dataclass
class CheckpointMetadata:
    """
    Container for both distributed and local metadata extracted from a state dictionary.

    This dataclass combines two complementary views of checkpoint metadata:
    - distributed_metadata: Global view of how tensors/objects are distributed across all ranks
    - local_metadata: Local view of sharding metadata for objects present on the current rank

    Attributes:
        distributed_metadata: Complete metadata aggregated from all ranks.
        local_metadata: Mapping from item_key to nested path metadata for objects present
            on the current rank only. Structure: dict[item_key, dict[NestedPath, ShardingMetadata]].
    """

    distributed_metadata: DistributedMetadata
    local_metadata: LocalMetadata
