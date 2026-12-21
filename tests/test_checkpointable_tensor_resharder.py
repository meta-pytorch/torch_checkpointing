# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import logging
import pickle
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
import torch_checkpointing.checkpointable_tensor_metadata as metadata_module
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard, Placement
from torch_checkpointing.checkpoint_base import CheckpointInfo, CheckpointItem
from torch_checkpointing.checkpoint_layout import (
    LayoutInfo,
    SafetensorsSerialization,
    TorchSerialization,
)
from torch_checkpointing.checkpoint_reader import CheckpointReader
from torch_checkpointing.checkpointable_tensor_metadata import (
    CheckpointableTensorShardingMetadata,
)
from torch_checkpointing.checkpointable_tensor_resharder import (
    CheckpointableTensorResharder,
)
from torch_checkpointing.default_resharder import DefaultResharder
from torch_checkpointing.distributed_metadata import (
    DistributedItemMetadata,
    DistributedMetadata,
    GlobalObjectMetadata,
    ShardingMetadata,
    UnannotatedTensorShardingMetadata,
)
from torch_checkpointing.dtensor_metadata import (
    DeviceMeshSpec,
    DTensorShardingMetadata,
    ReplicateSpec,
)
from torch_checkpointing.metadata_serialization import METADATA_FILE_NAME
from torch_checkpointing.resharding import LoadPlan
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig
from torch_checkpointing.types import CheckpointPath, NestedPath, RankInfo

from .resharding_test_utils import (
    dtensor_local_shard,
    fake_process_group,
    plan_and_execute,
)

_GLOBAL = torch.arange(48, dtype=torch.float32).reshape(8, 6)


def _rows(*blocks: tuple[int, int], local_rows: int | None = None) -> torch.Tensor:
    """A local tensor of row blocks of ``_GLOBAL``, annotated as one shard each.

    The blocks are stacked in order, after padding rows that bring the local
    tensor to ``local_rows`` rows, if it is set.
    """
    shard_rows = sum(stop - start for start, stop in blocks)
    padding = 0 if local_rows is None else local_rows - shard_rows
    local = torch.cat(
        [torch.full((padding, 6), -1.0)]
        + [_GLOBAL[start:stop] for start, stop in blocks]
    )
    local_starts = [padding]
    for start, stop in blocks[:-1]:
        local_starts.append(local_starts[-1] + stop - start)
    return _annotate(
        local,
        global_offsets=tuple((start, 0) for start, _ in blocks),
        local_offsets=tuple((row, 0) for row in local_starts),
        local_sizes=tuple((stop - start, 6) for start, stop in blocks),
    )


def _annotate(
    local: torch.Tensor,
    *,
    global_offsets: tuple[tuple[int, ...], ...],
    local_offsets: tuple[tuple[int, ...], ...],
    local_sizes: tuple[tuple[int, ...], ...],
    global_shape: tuple[int, ...] = (8, 6),
) -> torch.Tensor:
    """Give ``local`` the attributes of a ``CheckpointableTensor``."""
    local.global_shape = global_shape
    local.global_offsets = global_offsets
    local.local_offsets = local_offsets
    local.local_sizes = local_sizes
    return local


def _metadata(tensor: torch.Tensor) -> CheckpointableTensorShardingMetadata:
    return CheckpointableTensorShardingMetadata.from_tensor(tensor)


def _source(
    path_to_rank_metadata: dict[NestedPath, dict[int, ShardingMetadata]],
    rank_to_layout_info: dict[int, LayoutInfo | None],
) -> DistributedItemMetadata:
    """Source metadata grouping the ranks that saved equal metadata, as on save."""
    nested_path_to_metadata: dict[NestedPath, list[GlobalObjectMetadata]] = {}
    for path, rank_metadata in path_to_rank_metadata.items():
        ranks_by_metadata: dict[ShardingMetadata, list[int]] = {}
        for rank, metadata in rank_metadata.items():
            ranks_by_metadata.setdefault(metadata, []).append(rank)
        nested_path_to_metadata[path] = [
            GlobalObjectMetadata(sharding_metadata=metadata, ranks=tuple(ranks))
            for metadata, ranks in ranks_by_metadata.items()
        ]
    return DistributedItemMetadata(
        nested_path_to_metadata=nested_path_to_metadata,
        rank_to_layout_info=rank_to_layout_info,
    )


def _dtensor(
    global_tensor: torch.Tensor,
    mesh_shape: tuple[int, ...],
    placements: Sequence[Placement],
) -> DTensor:
    """This rank's DTensor; call inside its fake process group."""
    mesh = init_device_mesh("cpu", mesh_shape)
    coordinate = mesh.get_coordinate()
    assert coordinate is not None
    local = dtensor_local_shard(global_tensor, mesh_shape, coordinate, placements)
    return DTensor.from_local(
        local.clone(),
        mesh,
        placements,
        run_check=False,
        shape=global_tensor.shape,
        stride=global_tensor.stride(),
    )


def test_extract_sharding_metadata_records_every_tensor() -> None:
    annotated = _rows((2, 4), (6, 8), local_rows=5)
    with fake_process_group(rank=1, world_size=4):
        dtensor = _dtensor(_GLOBAL, (4,), [Shard(0)])
        item = {"annotated": annotated, "dtensor": dtensor, "plain": torch.ones(2)}

        metadata = CheckpointableTensorResharder().extract_sharding_metadata(
            "model", {**item, "step": 3}
        )

        assert metadata == {
            ("annotated",): CheckpointableTensorShardingMetadata(
                global_shape=(8, 6),
                global_offsets=((2, 0), (6, 0)),
                local_offsets=((1, 0), (3, 0)),
                local_sizes=((2, 6), (2, 6)),
                dtype="torch.float32",
            ),
            ("dtensor",): CheckpointableTensorShardingMetadata(
                global_shape=(8, 6),
                global_offsets=((2, 0),),
                local_offsets=((0, 0),),
                local_sizes=((2, 6),),
                dtype="torch.float32",
            ),
            ("plain",): UnannotatedTensorShardingMetadata(
                global_shape=(2,), dtype="torch.float32"
            ),
        }


def test_generate_load_plans_reads_each_block_once_from_the_lowest_rank() -> None:
    # Ranks 2 and 3 each saved the whole tensor, rank 1 saved rows 2-6, and
    # rank 0 saved rows 4-6 and nothing else of it.
    source = _source(
        {
            ("weight",): {
                3: _metadata(_rows((0, 8))),
                2: _metadata(_rows((0, 8))),
                1: _metadata(_rows((2, 6))),
                0: _metadata(_rows((4, 6), local_rows=3)),
            }
        },
        dict.fromkeys(range(4)),
    )
    weight = _rows((0, 8))

    info = CheckpointableTensorResharder().generate_load_plans(
        "model", {"weight": weight}, {("weight",): _metadata(weight)}, source
    )

    assert info.non_reshardable_paths == []
    assert info.nested_path_to_target_tensors.keys() == {("weight",)}
    assert info.nested_path_to_target_tensors[("weight",)] is weight

    def plan(start: int, stop: int, rank: int, src_start: int) -> LoadPlan:
        return LoadPlan(
            offsets=(start, 0),
            sizes=(stop - start, 6),
            src_rank=rank,
            src_offsets=(src_start, 0),
            src_sizes=(stop - start, 6),
        )

    assert info.nested_path_to_load_plans == {
        ("weight",): (
            plan(4, 6, rank=0, src_start=1),
            plan(2, 4, rank=1, src_start=0),
            plan(0, 2, rank=2, src_start=0),
            plan(6, 8, rank=2, src_start=6),
        )
    }


def test_generate_load_plans_reads_a_replicated_dtensor_from_its_lowest_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every rank of the group saved all of it, so it is read from the lowest.

    No rank's chunks are derived from the placements.
    """
    saved = DTensorShardingMetadata(
        global_shape=(8, 6),
        dtype="torch.float32",
        stride=(6, 1),
        mesh_spec=DeviceMeshSpec(
            device_type="cpu", mesh_shape=(3,), mesh_data=(3, 1, 2)
        ),
        placements=(ReplicateSpec(),),
    )
    source = DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(sharding_metadata=saved, ranks=(1, 2, 3))
            ]
        },
        rank_to_layout_info=dict.fromkeys(range(4)),
    )
    weight = _rows((2, 6))
    derived: list[object] = []
    compute = metadata_module._compute_local_shape_and_chunks

    def counting(*args: object) -> object:
        derived.append(args)
        return compute(*args)

    monkeypatch.setattr(metadata_module, "_compute_local_shape_and_chunks", counting)

    info = CheckpointableTensorResharder().generate_load_plans(
        "model", {"weight": weight}, {("weight",): _metadata(weight)}, source
    )

    assert derived == []
    assert info.non_reshardable_paths == []
    assert info.nested_path_to_load_plans == {
        ("weight",): (
            LoadPlan(
                offsets=(0, 0),
                sizes=(4, 6),
                src_rank=1,
                src_offsets=(2, 0),
                src_sizes=(4, 6),
            ),
        )
    }


@pytest.mark.parametrize(
    "saved",
    [
        pytest.param({}, id="missing-from-source"),
        pytest.param(
            {
                0: CheckpointableTensorShardingMetadata(
                    global_shape=(8, 5),
                    global_offsets=((0, 0),),
                    local_offsets=((0, 0),),
                    local_sizes=((8, 5),),
                    dtype="torch.float32",
                )
            },
            id="different-global-shape",
        ),
        pytest.param(
            {0: _metadata(_rows((0, 4))), 1: _metadata(_rows((5, 8)))},
            id="row-4-never-saved",
        ),
    ],
)
def test_generate_load_plans_reports_targets_the_source_cannot_fill(
    saved: dict[int, ShardingMetadata],
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _source({("weight",): saved} if saved else {}, dict.fromkeys(range(2)))
    weight = _rows((0, 8))

    with caplog.at_level(logging.WARNING):
        info = CheckpointableTensorResharder().generate_load_plans(
            "model", {"weight": weight}, {("weight",): _metadata(weight)}, source
        )

    assert info.nested_path_to_load_plans == {}
    assert info.non_reshardable_paths == [("weight",)]
    assert "weight" in caplog.text


def test_generate_load_plans_reports_tensors_without_annotations() -> None:
    weight = _rows((0, 8))
    source = _source(
        {("weight",): {0: _metadata(weight)}, ("bias",): {0: _metadata(weight)}},
        {0: None},
    )
    target = {"weight": weight, "bias": torch.zeros(8, 6), "step": 3}

    info = CheckpointableTensorResharder().generate_load_plans(
        "model", target, {("weight",): _metadata(weight)}, source
    )

    assert list(info.nested_path_to_load_plans) == [("weight",)]
    assert info.non_reshardable_paths == [("bias",)]


def _plan(
    start: int, stop: int, rank: int, src_start: int, target_start: int = 0
) -> LoadPlan:
    return LoadPlan(
        offsets=(start - target_start, 0),
        sizes=(stop - start, 6),
        src_rank=rank,
        src_offsets=(src_start, 0),
        src_sizes=(stop - start, 6),
    )


def test_generate_load_plans_reuses_equal_group_lists_and_shares_their_load_plans(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = {0: _metadata(_rows((0, 4))), 1: _metadata(_rows((4, 8)))}
    source = _source(
        {(name,): dict(saved) for name in ["a", "b", "c", "d"]},
        dict.fromkeys(range(2)),
    )
    groups = source.nested_path_to_metadata
    assert groups[("d",)] == groups[("a",)]
    assert groups[("d",)] is not groups[("a",)]
    groups[("b",)] = groups[("c",)] = groups[("a",)]
    whole = _rows((0, 8))
    middle = _rows((2, 6))
    target = {"a": whole, "b": whole.clone(), "c": middle, "d": whole.clone()}
    target_metadata = {
        (name,): _metadata(middle if name == "c" else whole) for name in target
    }
    resharder = CheckpointableTensorResharder()
    planned_paths: list[NestedPath] = []
    plan_groups = resharder._plan_groups
    monkeypatch.setattr(
        resharder,
        "_plan_groups",
        lambda path, *args: planned_paths.append(path) or plan_groups(path, *args),
    )

    info = resharder.generate_load_plans("model", target, target_metadata, source)

    assert planned_paths == [("a",), ("c",)]
    assert info.non_reshardable_paths == []
    plans = info.nested_path_to_load_plans
    assert plans == {
        (name,): (_plan(0, 4, 0, 0), _plan(4, 8, 1, 0)) for name in ["a", "b", "d"]
    } | {("c",): (_plan(2, 4, 0, 2, target_start=2), _plan(4, 6, 1, 0, target_start=2))}
    assert list(plans) == [(name,) for name in target]
    for path_plans in plans.values():
        assert isinstance(path_plans, tuple)
    # "a", "b" (an identity-shared groups list) and "d" (a separately built but
    # equal groups list) all plan the same layout, so the cache hands every one
    # of them the exact same LoadPlan tuple instead of recomputing or
    # rebinding it per path.
    assert plans[("a",)] is plans[("b",)] is plans[("d",)]
    # "c" targets a different layout, so it gets its own tuple.
    assert plans[("c",)] is not plans[("a",)]
    assert len({id(plan) for path_plans in plans.values() for plan in path_plans}) == 4
    assert all(
        info.nested_path_to_target_tensors[(name,)] is value
        for name, value in target.items()
    )


@pytest.mark.parametrize("reassign_ranks", [False, True], ids=["order", "ranks"])
def test_generate_load_plans_keeps_different_source_groupings_separate(
    reassign_ranks: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    low, high = _metadata(_rows((0, 4))), _metadata(_rows((4, 8)))
    second = {1: low, 0: high} if reassign_ranks else {1: high, 0: low}
    source = _source(
        {("first",): {0: low, 1: high}, ("second",): second},
        dict.fromkeys(range(2)),
    )
    weight = _rows((0, 8))
    target_layout = _metadata(weight)
    resharder = CheckpointableTensorResharder()
    planned_paths: list[NestedPath] = []
    plan_groups = resharder._plan_groups
    monkeypatch.setattr(
        resharder,
        "_plan_groups",
        lambda path, *args: planned_paths.append(path) or plan_groups(path, *args),
    )

    info = resharder.generate_load_plans(
        "model",
        {"first": weight, "second": weight.clone()},
        {("first",): target_layout, ("second",): target_layout},
        source,
    )

    assert planned_paths == [("first",), ("second",)]
    assert info.non_reshardable_paths == []
    assert info.nested_path_to_load_plans == {
        ("first",): (_plan(0, 4, 0, 0), _plan(4, 8, 1, 0)),
        ("second",): (
            (_plan(4, 8, 0, 0), _plan(0, 4, 1, 0))
            if reassign_ranks
            else (_plan(0, 4, 0, 0), _plan(4, 8, 1, 0))
        ),
    }
    # Different (non-equal) source groupings never share a layout cache entry.
    assert (
        info.nested_path_to_load_plans[("first",)]
        is not info.nested_path_to_load_plans[("second",)]
    )


@pytest.mark.parametrize(
    ("saved", "warning"),
    [
        pytest.param(
            {0: _metadata(_rows((0, 4))), 1: _metadata(_rows((5, 8)))},
            "Saved chunks of path {path} do not cover",
            id="incomplete-coverage",
        ),
        pytest.param(
            {
                0: CheckpointableTensorShardingMetadata(
                    global_shape=(8, 5),
                    global_offsets=((0, 0),),
                    local_offsets=((0, 0),),
                    local_sizes=((8, 5),),
                    dtype="torch.float32",
                )
            },
            "Source metadata CheckpointableTensorShardingMetadata for path {path} "
            "cannot fill",
            id="different-global-shape",
        ),
    ],
)
def test_generate_load_plans_reports_each_path_of_a_shared_group_list(
    saved: dict[int, ShardingMetadata],
    warning: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    source = _source({("first",): saved}, dict.fromkeys(range(2)))
    groups = source.nested_path_to_metadata
    groups[("second",)] = groups[("first",)]
    weight = _rows((0, 8))

    with caplog.at_level(logging.WARNING):
        info = CheckpointableTensorResharder().generate_load_plans(
            "model",
            {"first": weight, "second": weight.clone()},
            {("first",): _metadata(weight), ("second",): _metadata(weight)},
            source,
        )

    assert info.nested_path_to_load_plans == {}
    assert info.non_reshardable_paths == [("first",), ("second",)]
    for path in info.non_reshardable_paths:
        assert warning.format(path=path) in caplog.text


def test_generate_load_plans_does_not_report_empty_targets_as_missing() -> None:
    whole = _rows((0, 8))
    empty = _rows((0, 0))
    empty_layout = _metadata(empty)
    source = _source(
        {("first",): {0: _metadata(whole)}, ("second",): {0: _metadata(whole)}},
        {0: None},
    )

    info = CheckpointableTensorResharder().generate_load_plans(
        "model",
        {"first": empty, "second": empty.clone()},
        {("first",): empty_layout, ("second",): empty_layout},
        source,
    )

    assert info.nested_path_to_load_plans == {}
    assert info.nested_path_to_target_tensors == {}
    assert info.non_reshardable_paths == []


@pytest.mark.parametrize(
    ("saved_by_rank_0", "saved_by_rank_1", "layout", "expected"),
    [
        pytest.param((0, 4), (4, 8), None, False, id="this-rank-saved-the-same"),
        pytest.param((4, 8), (0, 4), None, True, id="only-another-rank-matches"),
        pytest.param(
            (0, 4),
            (4, 8),
            LayoutInfo("model_0.safetensors", SafetensorsSerialization()),
            True,
            id="safetensors",
        ),
    ],
)
def test_should_reshard_compares_what_this_rank_saved(
    saved_by_rank_0: tuple[int, int],
    saved_by_rank_1: tuple[int, int],
    layout: LayoutInfo | None,
    expected: bool,
) -> None:
    source = _source(
        {
            ("weight",): {
                0: _metadata(_rows(saved_by_rank_0)),
                1: _metadata(_rows(saved_by_rank_1)),
            }
        },
        {0: layout, 1: None},
    )
    target = {("weight",): _metadata(_rows((0, 4)))}

    resharder = CheckpointableTensorResharder()

    assert resharder.should_reshard(source, target) is expected
    assert resharder.should_reshard(None, target) is False


@pytest.mark.parametrize(
    ("c_rows", "expected", "looked_up"),
    [
        pytest.param((0, 4), False, ["a", "d"], id="all-saved-by-this-rank"),
        pytest.param((4, 8), True, ["a"], id="a-later-path-of-a-shared-list-differs"),
    ],
)
def test_should_reshard_looks_up_each_shared_group_list_once(
    c_rows: tuple[int, int],
    expected: bool,
    looked_up: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved = {0: _metadata(_rows((0, 4))), 1: _metadata(_rows((4, 8)))}
    source = _source(
        {(name,): dict(saved) for name in ["a", "b", "c", "d"]}, {0: None, 1: None}
    )
    # Paths a, b and c share a group list; d has an equal list of its own.
    groups = source.nested_path_to_metadata
    groups[("b",)] = groups[("c",)] = groups[("a",)]
    target = {
        ("a",): _metadata(_rows((0, 4))),
        ("b",): _metadata(_rows((0, 4))),
        ("c",): _metadata(_rows(c_rows)),
        ("d",): _metadata(_rows((0, 4))),
        ("missing",): _metadata(_rows((4, 8))),
    }
    paths: list[str] = []
    lookup = DistributedItemMetadata.get_metadata_for_path_and_rank
    monkeypatch.setattr(
        DistributedItemMetadata,
        "get_metadata_for_path_and_rank",
        lambda self, path, rank: paths.append(path[0]) or lookup(self, path, rank),
    )

    assert CheckpointableTensorResharder().should_reshard(source, target) is expected
    assert paths == looked_up


@pytest.mark.parametrize("serialization", ["torch", "safetensors"])
def test_load_fills_an_annotated_target_from_annotated_sources(
    tmp_path: Path, serialization: str
) -> None:
    # Each source rank holds two row blocks that are not adjacent globally.
    saved = {0: _rows((0, 2), (4, 6), local_rows=5), 1: _rows((2, 4), (6, 8))}
    layouts: dict[int, LayoutInfo | None] = {}
    for rank, local in saved.items():
        if serialization == "torch":
            layouts[rank] = LayoutInfo(f"model_{rank}.pt", TorchSerialization())
            torch.save({"weight": local}, tmp_path / f"model_{rank}.pt")
        else:
            layouts[rank] = LayoutInfo(
                f"model_{rank}.safetensors", SafetensorsSerialization()
            )
            save_file({"weight": local}, tmp_path / f"model_{rank}.safetensors")
    source = _source(
        {("weight",): {rank: _metadata(local) for rank, local in saved.items()}},
        layouts,
    )
    # The target holds columns 3-6 of every row.
    weight = _annotate(
        torch.zeros(8, 3),
        global_offsets=((0, 3),),
        local_offsets=((0, 0),),
        local_sizes=((8, 3),),
    )

    missing = plan_and_execute(
        CheckpointableTensorResharder(),
        source_path=tmp_path,
        item_key="model",
        target_metadata={("weight",): _metadata(weight)},
        source_metadata=source,
        target={"weight": weight},
        storage=LocalFileSystemStorageConfig(use_direct_io=False).create_storage(),
    )

    assert missing == []
    torch.testing.assert_close(weight, _GLOBAL[:, 3:])


_MESH_PLACEMENTS = {
    "row-shard": ((4,), [Shard(0)]),
    "column-shard": ((4,), [Shard(1)]),
    "2d-shard": ((2, 2), [Shard(0), Shard(1)]),
    "strided-then-shard": ((2, 2), [_StridedShard(0, split_factor=2), Shard(0)]),
    "shard-then-strided": ((2, 2), [Shard(0), _StridedShard(0, split_factor=2)]),
    "replicate-then-shard": ((2, 2), [Replicate(), Shard(1)]),
}


@pytest.mark.parametrize(
    ("saved_as", "loaded_as"),
    [
        ("row-shard", "column-shard"),
        ("2d-shard", "strided-then-shard"),
        ("shard-then-strided", "replicate-then-shard"),
        ("replicate-then-shard", "shard-then-strided"),
        ("strided-then-shard", "2d-shard"),
    ],
)
def test_load_reshards_dtensors_across_placements(
    tmp_path: Path, saved_as: str, loaded_as: str
) -> None:
    global_tensor = torch.arange(35, dtype=torch.float32).reshape(7, 5)
    resharder = CheckpointableTensorResharder()
    saved: dict[int, ShardingMetadata] = {}
    for rank in range(4):
        with fake_process_group(rank, world_size=4):
            dtensor = _dtensor(global_tensor, *_MESH_PLACEMENTS[saved_as])
            saved[rank] = resharder.extract_sharding_metadata(
                "model", {"weight": dtensor}
            )[("weight",)]
        # Saved as safetensors would save it: the bare local tensor.
        torch.save({"weight": dtensor._local_tensor}, tmp_path / f"model_{rank}.pt")
    source = _source({("weight",): saved}, dict.fromkeys(range(4)))
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()

    for rank in range(4):
        with fake_process_group(rank, world_size=4):
            expected = _dtensor(global_tensor, *_MESH_PLACEMENTS[loaded_as])
            target = {
                "weight": _dtensor(torch.zeros(7, 5), *_MESH_PLACEMENTS[loaded_as])
            }
            missing = plan_and_execute(
                resharder,
                source_path=tmp_path,
                item_key="model",
                target_metadata=resharder.extract_sharding_metadata("model", target),
                source_metadata=source,
                target=target,
                storage=storage,
            )

        assert missing == []
        torch.testing.assert_close(
            target["weight"]._local_tensor, expected._local_tensor
        )


@pytest.mark.parametrize(
    ("saved_as", "loaded_as"),
    [
        ("2d-shard", "strided-then-shard"),
        ("shard-then-strided", "replicate-then-shard"),
        ("strided-then-shard", "row-shard"),
        ("replicate-then-shard", "shard-then-strided"),
    ],
)
def test_load_reads_dtensors_that_default_resharder_saved(
    tmp_path: Path, saved_as: str, loaded_as: str
) -> None:
    """The saved ``DTensorShardingMetadata`` gives the chunks each rank that saved it holds."""
    global_tensor = torch.arange(35, dtype=torch.float32).reshape(7, 5)
    saved: dict[int, ShardingMetadata] = {}
    for rank in range(4):
        with fake_process_group(rank, world_size=4):
            dtensor = _dtensor(global_tensor, *_MESH_PLACEMENTS[saved_as])
            saved[rank] = DefaultResharder().extract_sharding_metadata(
                "model", {"weight": dtensor}
            )[("weight",)]
        torch.save({"weight": dtensor._local_tensor}, tmp_path / f"model_{rank}.pt")
    assert all(
        isinstance(metadata, DTensorShardingMetadata) for metadata in saved.values()
    )
    source = _source({("weight",): saved}, dict.fromkeys(range(4)))
    resharder = CheckpointableTensorResharder()
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()

    for rank in range(4):
        with fake_process_group(rank, world_size=4):
            expected = _dtensor(global_tensor, *_MESH_PLACEMENTS[loaded_as])
            target = {
                "weight": _dtensor(torch.zeros(7, 5), *_MESH_PLACEMENTS[loaded_as])
            }
            missing = plan_and_execute(
                resharder,
                source_path=tmp_path,
                item_key="model",
                target_metadata=resharder.extract_sharding_metadata("model", target),
                source_metadata=source,
                target=target,
                storage=storage,
            )

        assert missing == []
        torch.testing.assert_close(
            target["weight"]._local_tensor, expected._local_tensor
        )


def test_reader_reshards_annotated_tensors_and_reports_the_others(
    tmp_path: Path,
) -> None:
    resharder = CheckpointableTensorResharder()
    saved: dict[int, ShardingMetadata] = {}
    for rank, rows in enumerate([(0, 4), (4, 8)]):
        value = {"weight": _rows(rows), "bias": torch.full((6,), float(rank))}
        saved[rank] = resharder.extract_sharding_metadata("model", value)[("weight",)]
        torch.save(value, tmp_path / f"model_{rank}.pt")
    source = _source(
        {("weight",): saved},
        {rank: LayoutInfo(f"model_{rank}.pt", TorchSerialization()) for rank in saved},
    )
    with open(tmp_path / METADATA_FILE_NAME, "wb") as stream:
        pickle.dump(
            DistributedMetadata(metadata={"model": source}, world_size=2).to_dict(),
            stream,
        )
    weight = _annotate(
        torch.zeros(8, 6),
        global_offsets=((0, 0),),
        local_offsets=((0, 0),),
        local_sizes=((8, 6),),
    )
    target = {"weight": weight, "bias": torch.zeros(6)}
    reader = CheckpointReader(
        rank_info=RankInfo(
            global_rank=0, global_world_size=1, role_rank=0, role_world_size=1
        ),
        storage_config=LocalFileSystemStorageConfig(use_direct_io=False),
    )

    _, missing = reader.read(
        str(tmp_path),
        CheckpointInfo(
            checkpoint_items={
                "model": CheckpointItem(value=target, resharder=resharder)
            }
        ).for_reads({"model": resharder.extract_sharding_metadata("model", target)}),
    )

    torch.testing.assert_close(weight, _GLOBAL)
    torch.testing.assert_close(target["bias"], torch.zeros(6))
    assert missing == [str(CheckpointPath("model", ("bias",)))]


def _whole(shape: tuple[int, ...] = (8, 6)) -> UnannotatedTensorShardingMetadata:
    return UnannotatedTensorShardingMetadata(global_shape=shape, dtype="torch.float32")


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        pytest.param({0: _whole(), 1: _whole()}, False, id="this-rank-saved-it"),
        pytest.param({1: _whole()}, True, id="only-another-rank-saved-it"),
        pytest.param(
            {0: _metadata(_rows((0, 4))), 1: _metadata(_rows((4, 8)))},
            True,
            id="saved-annotated",
        ),
        pytest.param(
            {
                0: DTensorShardingMetadata(
                    global_shape=(8, 6),
                    dtype="torch.float32",
                    stride=(6, 1),
                    mesh_spec=DeviceMeshSpec(
                        device_type="cpu", mesh_shape=(1,), mesh_data=(0,)
                    ),
                    placements=(ReplicateSpec(),),
                )
            },
            False,
            id="saved-as-dtensor-metadata-it-cannot-interpret",
        ),
    ],
)
def test_should_reshard_a_plain_target_unless_this_rank_saved_it_whole(
    saved: dict[int, ShardingMetadata], expected: bool
) -> None:
    source = _source({("weight",): saved}, dict.fromkeys(range(2)))

    assert (
        CheckpointableTensorResharder().should_reshard(source, {("weight",): _whole()})
        is expected
    )


def _save_ranks(
    tmp_path: Path, rank_values: dict[int, dict[str, torch.Tensor]]
) -> dict[int, LayoutInfo | None]:
    layouts: dict[int, LayoutInfo | None] = {}
    for rank, value in rank_values.items():
        torch.save(value, tmp_path / f"model_{rank}.pt")
        layouts[rank] = LayoutInfo(f"model_{rank}.pt", TorchSerialization())
    return layouts


def test_plain_tensor_is_read_only_from_the_ranks_that_saved_it(
    tmp_path: Path,
) -> None:
    layouts = _save_ranks(
        tmp_path, {0: {}, 1: {}, 2: {"weight": _GLOBAL}, 3: {"weight": _GLOBAL}}
    )
    source = _source({("weight",): {2: _whole(), 3: _whole()}}, layouts)
    resharder = CheckpointableTensorResharder()
    target = {"weight": torch.zeros(8, 6)}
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
    torch.testing.assert_close(target["weight"], _GLOBAL)


def test_plain_target_is_filled_from_saved_annotated_shards(tmp_path: Path) -> None:
    saved = {0: _rows((0, 2), (4, 6), local_rows=5), 1: _rows((2, 4), (6, 8))}
    layouts = _save_ranks(
        tmp_path, {rank: {"weight": local} for rank, local in saved.items()}
    )
    source = _source(
        {("weight",): {rank: _metadata(local) for rank, local in saved.items()}},
        layouts,
    )
    resharder = CheckpointableTensorResharder()
    target = {"weight": torch.zeros(8, 6)}
    target_metadata = resharder.extract_sharding_metadata("model", target)

    assert resharder.should_reshard(source, target_metadata) is True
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
    torch.testing.assert_close(target["weight"], _GLOBAL)


def test_annotated_target_is_filled_from_a_saved_plain_tensor(tmp_path: Path) -> None:
    layouts = _save_ranks(tmp_path, {0: {}, 1: {"weight": _GLOBAL}})
    source = _source({("weight",): {1: _whole()}}, layouts)
    weight = _annotate(
        torch.zeros(4, 6),
        global_offsets=((2, 0),),
        local_offsets=((0, 0),),
        local_sizes=((4, 6),),
    )
    resharder = CheckpointableTensorResharder()
    target_metadata = resharder.extract_sharding_metadata("model", {"weight": weight})

    assert resharder.should_reshard(source, target_metadata) is True
    missing = plan_and_execute(
        resharder,
        source_path=tmp_path,
        item_key="model",
        target_metadata=target_metadata,
        source_metadata=source,
        target={"weight": weight},
        storage=LocalFileSystemStorageConfig(use_direct_io=False).create_storage(),
    )

    assert missing == []
    torch.testing.assert_close(weight, _GLOBAL[2:6])
