# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import itertools
import logging
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch_checkpointing
from safetensors.torch import save_file
from torch.distributed.tensor._utils import _compute_local_shape_and_global_offset
from torch_checkpointing import default_resharder
from torch_checkpointing.checkpoint_layout import (
    LayoutInfo,
    SafetensorsSerialization,
    TorchSerialization,
)
from torch_checkpointing.default_load_plan_executor import _slice_tensor
from torch_checkpointing.default_resharder import (
    _local_chunks,
    _to_dtensor_placements,
    compute_local_shard_info,
    DefaultResharder,
)
from torch_checkpointing.distributed_metadata import (
    DistributedItemMetadata,
    GlobalObjectMetadata,
    ShardingMetadata,
    UnannotatedTensorShardingMetadata,
)
from torch_checkpointing.dtensor_metadata import (
    DeviceMeshSpec,
    DTensorShardingMetadata,
    get_device_mesh_spec,
    ReplicateSpec,
    ShardSpec,
    StridedShardSpec,
)
from torch_checkpointing.resharding import LoadPlan
from torch_checkpointing.resharding_utils import (
    convert_nested_path_dict_to_fqn,
    deduplicate_source_chunks,
)
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig
from torch_checkpointing.tensor_chunk import TensorChunk
from torch_checkpointing.types import NestedPath

from .resharding_test_utils import (
    CustomShardingMetadata,
    dtensor_local_shard,
    plan_and_execute,
)


def test_import_does_not_require_safetensors() -> None:
    # The child must see the same package as this process, which pytest may
    # have put on `sys.path` without exporting it in `PYTHONPATH`.
    package_root = str(Path(torch_checkpointing.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (package_root, env.get("PYTHONPATH", "")) if p
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.modules['safetensors'] = None; "
            "sys.modules['safetensors.torch'] = None; "
            "import torch_checkpointing.default_load_plan_executor; "
            "import torch_checkpointing.default_resharder",
        ],
        check=True,
        env=env,
    )


def test_extract_sharding_metadata_records_plain_tensors_as_unannotated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkpoint_item = {
        "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "scalar": torch.tensor(7, dtype=torch.int64),
        "epoch": 4,
    }

    with caplog.at_level(logging.WARNING):
        metadata = DefaultResharder().extract_sharding_metadata(
            "model",
            checkpoint_item,
        )

    assert metadata == {
        ("weight",): UnannotatedTensorShardingMetadata(
            global_shape=(2, 3), dtype="torch.float32"
        ),
        ("scalar",): UnannotatedTensorShardingMetadata(
            global_shape=(), dtype="torch.int64"
        ),
    }
    assert all(m.equivalent_ranks is None for m in metadata.values())
    assert "Found 2 plain tensors" in caplog.text


def test_default_treats_a_whole_checkpointable_tensor_as_unannotated() -> None:
    """A CheckpointableTensor whose one shard is its whole tensor needs no resharding."""
    whole = torch.zeros(2, 3)
    # Match the structural CheckpointableTensor protocol without changing type.
    whole.__dict__.update(
        global_shape=(2, 3),
        global_offsets=((0, 0),),
        local_offsets=((0, 0),),
        local_sizes=((2, 3),),
    )

    metadata = DefaultResharder().extract_sharding_metadata("model", {"weight": whole})

    assert metadata == {
        ("weight",): UnannotatedTensorShardingMetadata(
            global_shape=(2, 3), dtype="torch.float32"
        )
    }


def test_default_treats_a_whole_scalar_checkpointable_tensor_as_unannotated() -> None:
    """A scalar's one, empty-shape shard still counts as the whole tensor."""
    scalar = torch.tensor(7, dtype=torch.int64)
    scalar.__dict__.update(
        global_shape=(), global_offsets=((),), local_offsets=((),), local_sizes=((),)
    )

    metadata = DefaultResharder().extract_sharding_metadata("model", {"step": scalar})

    assert metadata == {
        ("step",): UnannotatedTensorShardingMetadata(
            global_shape=(), dtype="torch.int64"
        )
    }


@pytest.mark.parametrize(
    ("global_shape", "global_offsets", "local_offsets", "local_sizes"),
    [
        pytest.param((4,), ((2,),), ((0,),), ((2,),), id="partial-shard"),
        pytest.param((2,), ((1,),), ((0,),), ((2,),), id="nonzero-global-offset"),
        pytest.param((2,), ((0,),), ((1,),), ((2,),), id="nonzero-local-offset"),
        pytest.param((1,), ((0,),), ((0,),), ((1,),), id="local-padding"),
        pytest.param(
            (2,), ((0,), (1,)), ((0,), (1,)), ((1,), (1,)), id="multiple-shards"
        ),
    ],
)
def test_default_rejects_a_sharded_checkpointable_tensor(
    global_shape: tuple[int, ...],
    global_offsets: tuple[tuple[int, ...], ...],
    local_offsets: tuple[tuple[int, ...], ...],
    local_sizes: tuple[tuple[int, ...], ...],
) -> None:
    shard = torch.zeros(2)
    # Match the structural CheckpointableTensor protocol without changing type.
    shard.__dict__.update(
        global_shape=global_shape,
        global_offsets=global_offsets,
        local_offsets=local_offsets,
        local_sizes=local_sizes,
    )

    with pytest.raises(
        ValueError, match=r"model::weight.*CheckpointableTensorResharder"
    ):
        DefaultResharder().extract_sharding_metadata("model", {"weight": shard})


@pytest.fixture
def mesh_tensor_forbidden(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if a mesh tensor is rebuilt, which costs O(mesh size) per call."""

    def rebuild(self: DeviceMeshSpec) -> torch.Tensor:
        raise AssertionError("mesh tensor rebuilt")

    monkeypatch.setattr(DeviceMeshSpec, "mesh", property(rebuild))


@pytest.mark.parametrize(
    ("rank", "global_offset"),
    [(0, (0, 0)), (2, (0, 4)), (1, (4, 0)), (3, (4, 4))],
)
def test_compute_local_shard_info_resolves_rank_without_mesh_tensor(
    mesh_tensor_forbidden: None, rank: int, global_offset: tuple[int, ...]
) -> None:
    metadata = DTensorShardingMetadata(
        global_shape=(8, 8),
        dtype="torch.float32",
        stride=(8, 1),
        mesh_spec=DeviceMeshSpec(
            device_type="cpu", mesh_shape=(2, 2), mesh_data=(0, 2, 1, 3)
        ),
        placements=(ShardSpec(0), ShardSpec(1)),
    )

    assert compute_local_shard_info(metadata, rank) == ((4, 4), global_offset)


def test_generate_load_plans_resolves_source_ranks_without_mesh_tensor(
    mesh_tensor_forbidden: None,
) -> None:
    mesh_spec = DeviceMeshSpec(
        device_type="cpu", mesh_shape=(4,), mesh_data=(0, 1, 2, 3)
    )

    def metadata(placement: ShardSpec | ReplicateSpec) -> DTensorShardingMetadata:
        return DTensorShardingMetadata(
            global_shape=(8, 8),
            dtype="torch.float32",
            stride=(8, 1),
            mesh_spec=mesh_spec,
            placements=(placement,),
        )

    source = DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(
                    sharding_metadata=metadata(ShardSpec(0)), ranks=(0, 1, 2, 3)
                )
            ]
        },
        rank_to_layout_info=dict.fromkeys(range(4)),
    )

    info = DefaultResharder().generate_load_plans(
        "model",
        {"weight": torch.zeros(8, 8)},
        {("weight",): metadata(ReplicateSpec())},
        source,
    )

    assert info.non_reshardable_paths == []
    assert isinstance(info.nested_path_to_load_plans[("weight",)], tuple)
    plans = sorted(
        info.nested_path_to_load_plans[("weight",)], key=lambda p: p.src_rank
    )
    assert plans == [
        LoadPlan(
            offsets=(2 * rank, 0),
            sizes=(2, 8),
            src_rank=rank,
            src_offsets=(0, 0),
            src_sizes=(2, 8),
        )
        for rank in range(4)
    ]


def _replicated(shape: tuple[int, ...]) -> DTensorShardingMetadata:
    return DTensorShardingMetadata(
        global_shape=shape,
        dtype="torch.float32",
        stride=torch.empty(shape).stride(),
        mesh_spec=DeviceMeshSpec(device_type="cpu", mesh_shape=(1,), mesh_data=(0,)),
        placements=(ReplicateSpec(),),
    )


def test_generate_load_plans_binds_planned_paths_to_their_target_tensors() -> None:
    weight = torch.zeros(8, 8)
    target = {"weight": weight, "unsaved": torch.zeros(2), "step": 3}
    source = DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(sharding_metadata=_replicated((8, 8)), ranks=(0,))
            ]
        },
        rank_to_layout_info={0: None},
    )

    info = DefaultResharder().generate_load_plans(
        "model",
        target,
        {("weight",): _replicated((8, 8)), ("unsaved",): _replicated((2,))},
        source,
    )

    assert info.nested_path_to_load_plans.keys() == {("weight",)}
    assert info.non_reshardable_paths == [("unsaved",)]
    assert info.nested_path_to_target_tensors[("weight",)] is weight


def test_generate_load_plans_rejects_colliding_fqns() -> None:
    paths: list[NestedPath] = [("layer.weight",), ("layer", "weight")]
    metadata = _replicated((2,))
    source = DistributedItemMetadata(
        nested_path_to_metadata={
            path: [GlobalObjectMetadata(sharding_metadata=metadata, ranks=(0,))]
            for path in paths
        },
        rank_to_layout_info={0: None},
    )

    with pytest.raises(ValueError, match=r"FQN collision.*layer\.weight"):
        DefaultResharder().generate_load_plans(
            "model",
            {"layer.weight": torch.zeros(2), "layer": {"weight": torch.zeros(2)}},
            dict.fromkeys(paths, metadata),
            source,
        )


@dataclass
class _ColumnSlice:
    """A target leaf that loads into a range of columns of a wider tensor."""

    backing: torch.Tensor
    columns: slice


class _ColumnSliceResharder(DefaultResharder):
    def resolve_targets(
        self, item_key: str, target: Any
    ) -> dict[NestedPath, torch.Tensor]:
        return {(name,): leaf.backing[:, leaf.columns] for name, leaf in target.items()}


def test_load_writes_through_a_non_contiguous_target_view(tmp_path: Path) -> None:
    source = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    torch.save({"weight": source}, tmp_path / "checkpoint.pt")
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()
    backing = torch.full((4, 4), -1.0)
    source_metadata = DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(sharding_metadata=_replicated((4, 2)), ranks=(0,))
            ]
        },
        rank_to_layout_info={0: LayoutInfo("checkpoint.pt", TorchSerialization())},
    )

    missing_paths = plan_and_execute(
        _ColumnSliceResharder(),
        source_path=tmp_path,
        item_key="model",
        target_metadata={("weight",): _replicated((4, 2))},
        source_metadata=source_metadata,
        target={"weight": _ColumnSlice(backing, slice(1, 3))},
        storage=storage,
    )

    assert missing_paths == []
    torch.testing.assert_close(backing[:, 1:3], source)
    torch.testing.assert_close(backing[:, [0, 3]], torch.full((4, 2), -1.0))


def test_load_fills_a_planned_target_that_an_unplanned_path_also_binds(
    tmp_path: Path,
) -> None:
    source = torch.arange(4, dtype=torch.float32)
    torch.save({"weight": source}, tmp_path / "checkpoint.pt")
    tied = torch.zeros(4)
    source_metadata = DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(sharding_metadata=_replicated((4,)), ranks=(0,))
            ]
        },
        rank_to_layout_info={0: LayoutInfo("checkpoint.pt", TorchSerialization())},
    )

    # "unsaved" binds the same tensor after "weight", but has no plans.
    missing_paths = plan_and_execute(
        DefaultResharder(),
        source_path=tmp_path,
        item_key="model",
        target_metadata={
            ("weight",): _replicated((4,)),
            ("unsaved",): _replicated((4,)),
        },
        source_metadata=source_metadata,
        target={"weight": tied, "unsaved": tied},
        storage=LocalFileSystemStorageConfig(use_direct_io=False).create_storage(),
    )

    assert missing_paths == [("unsaved",)]
    torch.testing.assert_close(tied, source)


def test_load_reshards_safetensors_shards_described_by_native_metadata(
    tmp_path: Path,
) -> None:
    """An unconsolidated checkpoint: safetensors shards, native metadata, no HF."""
    whole = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    for rank in range(2):
        save_file(
            {"weight": whole[rank * 3 : (rank + 1) * 3].contiguous()},
            tmp_path / f"model_{rank}.safetensors",
        )

    def sharded(mesh_shape: tuple[int, ...], mesh_data: tuple[int, ...], placements):
        return DTensorShardingMetadata(
            global_shape=(6, 4),
            dtype="torch.float32",
            stride=(4, 1),
            mesh_spec=DeviceMeshSpec(
                device_type="cpu", mesh_shape=mesh_shape, mesh_data=mesh_data
            ),
            placements=placements,
        )

    source_sharding = sharded((2,), (0, 1), (ShardSpec(0),))
    source_metadata = DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(sharding_metadata=source_sharding, ranks=(0, 1))
            ]
        },
        rank_to_layout_info={
            rank: LayoutInfo(f"model_{rank}.safetensors", SafetensorsSerialization())
            for rank in range(2)
        },
    )
    target = {"weight": torch.zeros((6, 4), dtype=torch.float32)}
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()

    with (
        patch(
            "torch_checkpointing.default_resharder.dist.is_initialized",
            return_value=True,
        ),
        patch("torch_checkpointing.default_resharder.dist.get_rank", return_value=0),
        patch(
            "torch_checkpointing.default_resharder.dist.get_world_size", return_value=1
        ),
    ):
        missing = plan_and_execute(
            DefaultResharder(),
            source_path=tmp_path,
            item_key="model",
            target_metadata={("weight",): sharded((1,), (0,), (ReplicateSpec(),))},
            source_metadata=source_metadata,
            target=target,
            storage=storage,
        )

    assert missing == []
    torch.testing.assert_close(target["weight"], whole)


SS = StridedShardSpec
S = ShardSpec
R = ReplicateSpec

# (global_shape, mesh_shape, placements): lone, nested and multi-dim
# StridedShard, StridedShard with Replicate, FSDP + TP, uneven and empty shards.
STRIDED_SHARDING_CASES = [
    ((6, 4), (2,), (SS(0, 3),)),
    ((12, 5), (2,), (SS(0, 3),)),
    ((7, 3), (2,), (SS(0, 2),)),
    ((5, 2), (4,), (SS(0, 2),)),
    ((3, 2), (4,), (S(0),)),
    ((8, 2), (2, 2), (SS(0, 2), R())),
    ((16, 2), (2, 2), (SS(0, 2), S(0))),
    ((10, 3), (2, 2), (SS(0, 2), S(0))),
    ((24, 6), (2, 3), (S(0), SS(0, 2))),
    ((12, 12), (2, 2), (SS(0, 3), SS(1, 2))),
    ((8, 9), (2, 3), (S(1), SS(0, 2))),
    ((4, 18), (2, 3), (R(), SS(1, 3))),
    ((2, 3), (2, 2), (SS(0, 2), SS(0, 2))),
    ((0, 3), (2,), (SS(0, 2),)),
    ((8, 2), (1,), (SS(0, 2),)),
    ((8, 2), (2, 1), (S(0), SS(0, 2))),
]


def _sharding(
    global_shape: tuple[int, ...],
    mesh_shape: tuple[int, ...],
    placements: tuple[ShardSpec | StridedShardSpec | ReplicateSpec, ...],
) -> DTensorShardingMetadata:
    """Metadata for a tensor laid out on a mesh of ranks 0 to N - 1."""
    return DTensorShardingMetadata(
        global_shape=global_shape,
        dtype="torch.float32",
        stride=tuple(torch.empty(global_shape).stride()),
        mesh_spec=get_device_mesh_spec(
            device_type="cpu",
            mesh_shape=mesh_shape,
            mesh_data=tuple(range(math.prod(mesh_shape))),
        ),
        placements=placements,
    )


def _local_tensor(
    full: torch.Tensor, metadata: DTensorShardingMetadata, rank: int
) -> torch.Tensor:
    """The rank's local tensor, as DTensor splits it placement by placement."""
    coordinate = metadata.mesh_spec.get_coordinate(rank)
    assert coordinate is not None
    return dtensor_local_shard(
        full,
        metadata.mesh_spec.mesh_shape,
        coordinate,
        _to_dtensor_placements(metadata),
    )


@pytest.mark.parametrize(
    ("global_shape", "mesh_shape", "placements"), STRIDED_SHARDING_CASES
)
def test_local_chunks_rebuild_the_local_tensor(
    global_shape: tuple[int, ...],
    mesh_shape: tuple[int, ...],
    placements: tuple[ShardSpec | StridedShardSpec | ReplicateSpec, ...],
) -> None:
    metadata = _sharding(global_shape, mesh_shape, placements)
    full = torch.arange(math.prod(global_shape)).view(global_shape)
    for rank in range(math.prod(mesh_shape)):
        expected = _local_tensor(full, metadata, rank)
        actual = torch.full_like(expected, -1)
        for chunk in _local_chunks(metadata, rank):
            assert chunk.global_shape == global_shape
            assert 0 not in chunk.local_size
            local = chunk.local_slice
            # Each element of the local tensor is in exactly one chunk.
            assert (actual[local] == -1).all(), f"rank {rank}"
            actual[local] = full[chunk.global_slice]
        assert torch.equal(actual, expected), f"rank {rank}"


def test_local_chunks_of_a_strided_shard_with_replicate() -> None:
    # Rank 0 holds global rows 0, 1 and 4, 5, at local rows 0, 1 and 2, 3.
    chunks = _local_chunks(_sharding((8, 2), (2, 2), (SS(0, 2), R())), 0)
    assert chunks == (
        TensorChunk(
            global_shape=(8, 2),
            global_offset=(0, 0),
            local_offset=(0, 0),
            local_size=(2, 2),
        ),
        TensorChunk(
            global_shape=(8, 2),
            global_offset=(4, 0),
            local_offset=(2, 0),
            local_size=(2, 2),
        ),
    )


# Each chunk is (global_offset, local_offset, local_size).
@pytest.mark.parametrize(
    ("mesh_shape", "placements", "rank", "chunks", "shard_info"),
    [
        # Global rows 0-3 and 4-7 at local rows 0-3 and 4-7.
        (
            (1,),
            (SS(0, 2),),
            0,
            (((0, 0), (0, 0), (4, 2)), ((4, 0), (4, 0), (4, 2))),
            ((8, 2), (0, 0)),
        ),
        # Global rows 4-5 and 6-7 at local rows 0-1 and 2-3.
        (
            (2, 1),
            (S(0), SS(0, 2)),
            1,
            (((4, 0), (0, 0), (2, 2)), ((6, 0), (2, 0), (2, 2))),
            ((4, 2), (4, 0)),
        ),
    ],
)
def test_compute_local_shard_info_accepts_chunks_that_one_offset_describes(
    mesh_shape: tuple[int, ...],
    placements: tuple[ShardSpec | StridedShardSpec, ...],
    rank: int,
    chunks: tuple[tuple[tuple[int, ...], ...], ...],
    shard_info: tuple[tuple[int, ...], tuple[int, ...]],
) -> None:
    metadata = _sharding((8, 2), mesh_shape, placements)
    # Planning keeps the chunks as the placements give them.
    assert _local_chunks(metadata, rank) == tuple(
        TensorChunk((8, 2), *chunk) for chunk in chunks
    )
    assert compute_local_shard_info(metadata, rank) == shard_info


def test_compute_local_shard_info_rejects_several_chunks() -> None:
    with pytest.raises(ValueError, match="holds 3 separate chunks"):
        compute_local_shard_info(_sharding((6, 4), (2,), (SS(0, 3),)), 0)


def _plan(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    target_sharding: DTensorShardingMetadata,
    source_sharding: DTensorShardingMetadata,
) -> tuple[dict[NestedPath, tuple[LoadPlan, ...]], list[NestedPath]]:
    """Plan loading ``source_sharding``'s checkpoint of ``("weight",)`` as ``rank``."""
    source_ranks = tuple(range(math.prod(source_sharding.mesh_spec.mesh_shape)))
    source = DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(
                    sharding_metadata=source_sharding, ranks=source_ranks
                )
            ]
        },
        rank_to_layout_info=dict.fromkeys(source_ranks),
    )
    monkeypatch.setattr(
        "torch_checkpointing.default_resharder.dist.is_initialized", lambda: True
    )
    monkeypatch.setattr(
        "torch_checkpointing.default_resharder.dist.get_rank", lambda: rank
    )
    return DefaultResharder()._plan_from_metadata(
        {("weight",): target_sharding}, source
    )


# (mesh_shape, placements) on 4 ranks.
_LAYOUTS_ON_4_RANKS = {
    "strided3": ((4,), (SS(0, 3),)),
    "strided2_replicate": ((2, 2), (SS(0, 2), R())),
    "strided2_shard": ((2, 2), (SS(0, 2), S(0))),
    # The StridedShard is on a mesh dim of size 1: two adjacent chunks per rank.
    "shard_strided2_size1": ((4, 1), (S(0), SS(0, 2))),
    "shard": ((4,), (S(0),)),
    "replicate": ((4,), (R(),)),
}


@pytest.mark.parametrize("global_shape", [(24, 4), (26, 3)], ids=["even", "uneven"])
@pytest.mark.parametrize(
    ("source_layout", "target_layout"),
    [
        ("strided3", "replicate"),
        ("strided3", "shard"),
        ("replicate", "strided3"),
        ("shard", "strided3"),
        ("strided2_replicate", "strided3"),
        ("strided3", "strided2_replicate"),
        ("strided2_replicate", "shard"),
        ("shard", "strided2_replicate"),
        ("strided2_replicate", "replicate"),
        ("replicate", "strided2_replicate"),
        ("strided2_replicate", "strided2_shard"),
        ("strided2_shard", "strided2_replicate"),
        ("strided2_shard", "strided3"),
        ("strided3", "strided2_shard"),
        ("shard_strided2_size1", "strided3"),
        ("strided2_replicate", "shard_strided2_size1"),
    ],
)
def test_load_plans_rebuild_strided_shard_local_tensors(
    monkeypatch: pytest.MonkeyPatch,
    global_shape: tuple[int, ...],
    source_layout: str,
    target_layout: str,
) -> None:
    full = torch.arange(math.prod(global_shape)).view(global_shape)
    source_sharding = _sharding(global_shape, *_LAYOUTS_ON_4_RANKS[source_layout])
    target_sharding = _sharding(global_shape, *_LAYOUTS_ON_4_RANKS[target_layout])
    for rank in range(4):
        plans, non_reshardable = _plan(
            monkeypatch, rank, target_sharding, source_sharding
        )
        assert non_reshardable == []

        expected = _local_tensor(full, target_sharding, rank)
        actual = torch.full_like(expected, -1)
        for plan in plans[("weight",)]:
            assert plan.sizes == plan.src_sizes
            src = _local_tensor(full, source_sharding, plan.src_rank)
            target = _slice_tensor(actual, plan.offsets, plan.sizes)
            assert (target == -1).all(), f"rank {rank}"
            target.copy_(_slice_tensor(src, plan.src_offsets, plan.src_sizes))
        assert torch.equal(actual, expected), f"rank {rank}"


def _single_offset_plans(
    rank: int,
    target_sharding: DTensorShardingMetadata,
    source_sharding: DTensorShardingMetadata,
) -> list[LoadPlan]:
    """The plans of the single-offset algorithm, which describes each local
    tensor by its shape and global offset. It is right for placements without a
    StridedShard, whose local tensors are one chunk each."""

    def shard_info(
        metadata: DTensorShardingMetadata, rank: int
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        coordinate = metadata.mesh_spec.get_coordinate(rank)
        assert coordinate is not None
        local_shape, global_offset = _compute_local_shape_and_global_offset(
            torch.Size(metadata.global_shape),
            metadata.mesh_spec.mesh_shape,
            list(coordinate),
            _to_dtensor_placements(metadata),
        )
        return tuple(local_shape), tuple(global_offset)

    target_shape, target_offset = shard_info(target_sharding, rank)
    plans: list[LoadPlan] = []
    seen: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for src_rank in range(math.prod(source_sharding.mesh_spec.mesh_shape)):
        src_shape, src_offset = shard_info(source_sharding, src_rank)
        if (src_offset, src_shape) in seen:
            continue
        seen.add((src_offset, src_shape))
        starts = [max(a, b) for a, b in zip(src_offset, target_offset)]
        stops = [
            min(a + m, b + n)
            for a, m, b, n in zip(src_offset, src_shape, target_offset, target_shape)
        ]
        if any(start >= stop for start, stop in zip(starts, stops)):
            continue
        sizes = tuple(stop - start for start, stop in zip(starts, stops))
        plans.append(
            LoadPlan(
                offsets=tuple(s - o for s, o in zip(starts, target_offset)),
                sizes=sizes,
                src_rank=src_rank,
                src_offsets=tuple(s - o for s, o in zip(starts, src_offset)),
                src_sizes=sizes,
                transpose_dims=(),
            )
        )
    if not plans:
        return []
    fqn_plans, _ = convert_nested_path_dict_to_fqn({("weight",): plans})
    return deduplicate_source_chunks(fqn_plans)[0]["weight"]


# (global_shape, mesh_shape, placements) without a StridedShard: 1-D and 2-D
# meshes, even, uneven and empty shards.
_UNSTRIDED_LAYOUTS = [
    ((8, 6), (4,), (S(0),)),
    ((8, 6), (4,), (S(1),)),
    ((8, 6), (4,), (R(),)),
    ((8, 6), (2, 2), (S(0), S(1))),
    ((8, 6), (2, 2), (S(0), S(0))),
    ((8, 6), (2, 3), (R(), S(1))),
    ((8, 6), (3, 2), (S(1), R())),
    ((7, 5), (4,), (S(0),)),
    ((7, 5), (2, 3), (S(0), S(1))),
    ((7, 5), (3, 2), (S(1), S(0))),
    ((3, 5), (4,), (S(0),)),
    ((3, 5), (2, 3), (S(0), S(0))),
    ((0, 5), (4,), (S(0),)),
]


def _layout_id(layout: tuple[tuple[int, ...], tuple[int, ...], tuple[Any, ...]]) -> str:
    global_shape, mesh_shape, placements = layout
    return "-".join(
        (
            "x".join(map(str, global_shape)),
            "x".join(map(str, mesh_shape)),
            "".join(map(str, placements)),
        )
    )


@pytest.mark.parametrize(
    ("source_layout", "target_layout"),
    [
        pytest.param(source, target, id=f"{_layout_id(source)}_to_{_layout_id(target)}")
        for source, target in itertools.product(_UNSTRIDED_LAYOUTS, repeat=2)
        if source[0] == target[0]
    ],
)
def test_load_plans_without_strided_shard_match_single_offset_plans(
    monkeypatch: pytest.MonkeyPatch,
    source_layout: tuple[tuple[int, ...], tuple[int, ...], tuple[Any, ...]],
    target_layout: tuple[tuple[int, ...], tuple[int, ...], tuple[Any, ...]],
) -> None:
    source_sharding = _sharding(*source_layout)
    target_sharding = _sharding(*target_layout)
    for rank in range(math.prod(target_sharding.mesh_spec.mesh_shape)):
        plans, _ = _plan(monkeypatch, rank, target_sharding, source_sharding)
        assert plans.get(("weight",), ()) == tuple(
            _single_offset_plans(rank, target_sharding, source_sharding)
        ), f"rank {rank}"


def test_plan_reuses_equal_layouts_and_shares_their_load_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows, cols = _sharding((8, 4), (4,), (S(0),)), _sharding((8, 4), (4,), (S(1),))
    short = _sharding((2, 4), (4,), (S(0),))  # rank 3 holds nothing

    def groups(
        sharding: DTensorShardingMetadata | CustomShardingMetadata,
    ) -> list[GlobalObjectMetadata]:
        return [GlobalObjectMetadata(sharding_metadata=sharding, ranks=(0, 1, 2, 3))]

    shared, invalid = groups(rows), groups(CustomShardingMetadata("custom", ()))
    sources = {
        ("a",): shared,
        ("b",): shared,
        ("c",): groups(rows),  # equal to `shared`, built separately
        ("d",): groups(cols),
        ("e",): invalid,
        ("f",): list(invalid),  # Equal custom metadata shares the rejection by value.
        ("g",): groups(short),
    }
    targets = {path: cols for path in [*sources, ("missing",)]} | {("g",): short}
    source = DistributedItemMetadata(sources, dict.fromkeys(range(4)))
    monkeypatch.setattr(
        "torch_checkpointing.default_resharder.dist.is_initialized", lambda: True
    )
    monkeypatch.setattr(
        "torch_checkpointing.default_resharder.dist.get_rank", lambda: 3
    )
    with patch.object(
        default_resharder, "_plan_layout", wraps=default_resharder._plan_layout
    ) as plan_layout:
        plans, non_reshardable = DefaultResharder()._plan_from_metadata(targets, source)

    assert plan_layout.call_count == 4  # rows, cols, invalid, short
    expected_plans: dict[NestedPath, tuple[LoadPlan, ...]] = {}
    expected_non_reshardable: list[NestedPath] = []
    for path, target in targets.items():
        path_plans, path_non_reshardable = DefaultResharder()._plan_from_metadata(
            {path: target}, source
        )
        expected_plans |= path_plans
        expected_non_reshardable += path_non_reshardable
    assert plans == expected_plans
    assert list(plans) == [("a",), ("b",), ("c",), ("d",)]
    assert non_reshardable == expected_non_reshardable == [("e",), ("f",), ("missing",)]
    assert len(plans[("a",)]) == 4
    for path_plans in plans.values():
        assert isinstance(path_plans, tuple)
    # "a" (identity-shared groups), "b", and "c" (an equal but separately built
    # groups list) all plan the same rows-to-cols layout, so they get the exact
    # same LoadPlan instances in the same order, even though the dict-keyed
    # dedup step rebuilds each path's own tuple container.
    assert plans[("a",)] is not plans[("b",)]
    assert tuple(map(id, plans[("a",)])) == tuple(map(id, plans[("b",)]))
    assert tuple(map(id, plans[("a",)])) == tuple(map(id, plans[("c",)]))
    # "d" plans a different source layout, so it shares nothing with "a".
    assert not set(map(id, plans[("a",)])) & set(map(id, plans[("d",)]))


def test_cached_plans_still_validate_fqn_collisions() -> None:
    layout = _replicated((2,))
    groups = [GlobalObjectMetadata(sharding_metadata=layout, ranks=(0,))]
    source = DistributedItemMetadata({("a.b",): groups, ("a", "b"): groups}, {0: None})

    with pytest.raises(ValueError, match="FQN collision detected"):
        DefaultResharder().generate_load_plans(
            "model",
            {"a.b": torch.zeros(2), "a": {"b": torch.zeros(2)}},
            {("a.b",): layout, ("a", "b"): layout},
            source,
        )


def _as_rank(monkeypatch: pytest.MonkeyPatch, rank: int, world_size: int) -> None:
    for name, value in [
        ("is_initialized", True),
        ("get_rank", rank),
        ("get_world_size", world_size),
    ]:
        monkeypatch.setattr(
            f"torch_checkpointing.default_resharder.dist.{name}",
            lambda value=value: value,
        )


def _unannotated(
    shape: tuple[int, ...] = (4,), dtype: str = "torch.float32"
) -> UnannotatedTensorShardingMetadata:
    return UnannotatedTensorShardingMetadata(global_shape=shape, dtype=dtype)


def _saved(
    groups: list[tuple[ShardingMetadata, tuple[int, ...]]],
    layouts: dict[int, LayoutInfo | None] | None = None,
) -> DistributedItemMetadata:
    """Source metadata of ``("weight",)``: each metadata with the ranks that saved it."""
    return DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(sharding_metadata=metadata, ranks=ranks)
                for metadata, ranks in groups
            ]
        },
        rank_to_layout_info=layouts or {},
    )


@pytest.mark.parametrize(
    ("groups", "expected"),
    [
        pytest.param([(_unannotated(), (0, 1))], False, id="this-rank-saved-it"),
        pytest.param([(_unannotated(), (1,))], True, id="only-another-rank-saved-it"),
        pytest.param(
            [(_sharding((4,), (2,), (ReplicateSpec(),)), (0, 1))],
            False,
            id="old-checkpoint-replicated-over-the-world",
        ),
        pytest.param(
            [(_sharding((5,), (2,), (ReplicateSpec(),)), (0, 1))],
            True,
            id="old-checkpoint-other-shape",
        ),
        pytest.param(
            [(_sharding((4,), (4,), (ReplicateSpec(),)), (0, 1, 2, 3))],
            True,
            id="old-checkpoint-other-world",
        ),
        pytest.param(
            [(_sharding((4,), (2,), (ShardSpec(0),)), (0, 1))],
            True,
            id="saved-as-a-sharded-dtensor",
        ),
    ],
)
def test_should_reshard_a_plain_target_unless_this_rank_saved_it_whole(
    monkeypatch: pytest.MonkeyPatch,
    groups: list[tuple[ShardingMetadata, tuple[int, ...]]],
    expected: bool,
) -> None:
    _as_rank(monkeypatch, rank=0, world_size=2)

    assert (
        DefaultResharder().should_reshard(_saved(groups), {("weight",): _unannotated()})
        is expected
    )


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(_unannotated(shape=(5,)), id="shape"),
        pytest.param(_unannotated(dtype="torch.bfloat16"), id="dtype"),
        pytest.param(_sharding((4,), (1,), (ReplicateSpec(),)), id="kind"),
    ],
)
def test_ranks_that_disagree_about_a_plain_tensor_fail_its_load(
    monkeypatch: pytest.MonkeyPatch, other: ShardingMetadata
) -> None:
    _as_rank(monkeypatch, rank=0, world_size=2)
    source = _saved([(_unannotated(), (0,)), (other, (1,))])
    resharder = DefaultResharder()
    target = {"weight": torch.zeros(4)}
    target_metadata = resharder.extract_sharding_metadata("model", target)

    with pytest.raises(ValueError, match=r"'weight'.*ranks \[0\].*ranks \[1\]"):
        resharder.should_reshard(source, target_metadata)
    with pytest.raises(ValueError, match="disagree"):
        resharder.generate_load_plans("model", target, target_metadata, source)
    # A path that is not loaded is not checked.
    assert resharder.should_reshard(source, {}) is False


def _save_ranks(
    tmp_path: Path, rank_values: dict[int, dict[str, Any]]
) -> dict[int, LayoutInfo | None]:
    layouts: dict[int, LayoutInfo | None] = {}
    for rank, value in rank_values.items():
        torch.save(value, tmp_path / f"model_{rank}.pt")
        layouts[rank] = LayoutInfo(f"model_{rank}.pt", TorchSerialization())
    return layouts


def test_plain_tensor_is_read_only_from_the_ranks_that_saved_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    value = torch.arange(4, dtype=torch.float32)
    layouts = _save_ranks(
        tmp_path, {0: {}, 1: {}, 2: {"weight": value}, 3: {"weight": value}}
    )
    source = _saved([(_unannotated(), (2, 3))], layouts)
    _as_rank(monkeypatch, rank=0, world_size=4)
    resharder = DefaultResharder()
    target = {"weight": torch.zeros(4)}
    target_metadata = resharder.extract_sharding_metadata("model", target)

    assert resharder.should_reshard(source, target_metadata) is True
    info = resharder.generate_load_plans("model", target, target_metadata, source)
    assert {plan.src_rank for plan in info.nested_path_to_load_plans[("weight",)]} == {
        2
    }
    missing = plan_and_execute(
        resharder,
        source_path=tmp_path,
        item_key="model",
        target_metadata=target_metadata,
        source_metadata=source,
        target=target,
        storage=LocalFileSystemStorageConfig(use_direct_io=False).create_storage(),
    )

    assert missing == []
    torch.testing.assert_close(target["weight"], value)


def test_plain_target_is_filled_from_saved_dtensor_shards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    full = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    saved_sharding = _sharding((4, 2), (2,), (ShardSpec(0),))
    layouts = _save_ranks(
        tmp_path,
        {
            rank: {"weight": _local_tensor(full, saved_sharding, rank)}
            for rank in range(2)
        },
    )
    source = _saved([(saved_sharding, (0, 1))], layouts)
    _as_rank(monkeypatch, rank=0, world_size=1)
    target = {"weight": torch.zeros(4, 2)}
    target_metadata = DefaultResharder().extract_sharding_metadata("model", target)

    assert DefaultResharder().should_reshard(source, target_metadata) is True
    missing = plan_and_execute(
        DefaultResharder(),
        source_path=tmp_path,
        item_key="model",
        target_metadata=target_metadata,
        source_metadata=source,
        target=target,
        storage=LocalFileSystemStorageConfig(use_direct_io=False).create_storage(),
    )

    assert missing == []
    torch.testing.assert_close(target["weight"], full)


def test_dtensor_target_is_filled_from_a_saved_plain_tensor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    full = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    layouts = _save_ranks(tmp_path, {0: {}, 1: {"weight": full}})
    source = _saved([(_unannotated((4, 2)), (1,))], layouts)
    target_sharding = _sharding((4, 2), (2,), (ShardSpec(0),))
    _as_rank(monkeypatch, rank=1, world_size=2)
    target = {"weight": torch.zeros(2, 2)}

    assert (
        DefaultResharder().should_reshard(source, {("weight",): target_sharding})
        is True
    )
    missing = plan_and_execute(
        DefaultResharder(),
        source_path=tmp_path,
        item_key="model",
        target_metadata={("weight",): target_sharding},
        source_metadata=source,
        target=target,
        storage=LocalFileSystemStorageConfig(use_direct_io=False).create_storage(),
    )

    assert missing == []
    torch.testing.assert_close(target["weight"], full[2:])
