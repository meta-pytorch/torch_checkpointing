# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
End-to-end saves and loads, through ``CheckpointManager`` on 4 Gloo ranks, between
a ``_StridedShard`` layout whose local tensors hold several separate chunks of the
global tensor and a plain ``Shard`` layout.
"""

import os
import uuid
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import _StridedShard, Placement
from torch_checkpointing.checkpoint_layout import LayoutInfo, SafetensorsSerialization
from torch_checkpointing.checkpoint_manager import CheckpointManager
from torch_checkpointing.config import SyncCheckpointSaverConfig
from torch_checkpointing.default_resharder import DefaultResharder
from torch_checkpointing.schema import ItemSpec
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig

from .resharding_test_utils import dtensor_local_shard

ITEM = "model"
WORLD_SIZE = 4
GLOBAL_SHAPE = (16, 3)
TIMEOUT_SECS = 60

# Each rank of the 2 x 2 mesh holds two separate chunks of 4 rows: rank 0 holds
# rows 0-3 and 8-11.
STRIDED_MESH_SHAPE = (2, 2)
STRIDED_PLACEMENTS: tuple[Placement, ...] = (
    _StridedShard(0, split_factor=2),
    Replicate(),
)
SHARD_MESH_SHAPE = (WORLD_SIZE,)
SHARD_PLACEMENTS: tuple[Placement, ...] = (Shard(0),)


def _global_tensor() -> torch.Tensor:
    return torch.arange(GLOBAL_SHAPE[0] * GLOBAL_SHAPE[1], dtype=torch.float32).view(
        GLOBAL_SHAPE
    )


def _dtensor(
    mesh: DeviceMesh, placements: tuple[Placement, ...], fill: float | None
) -> DTensor:
    """This rank's DTensor of the global tensor, or of ``fill`` if given."""
    coordinate = mesh.get_coordinate()
    assert coordinate is not None
    local = dtensor_local_shard(
        _global_tensor(), mesh.shape, coordinate, placements
    ).clone()
    if fill is not None:
        local.fill_(fill)
    return DTensor.from_local(
        local,
        mesh,
        placements,
        run_check=False,
        shape=torch.Size(GLOBAL_SHAPE),
        stride=_global_tensor().stride(),
    )


def _manager(fmt: str) -> CheckpointManager:
    layout = (
        LayoutInfo(f"{ITEM}_{{rank}}.safetensors", SafetensorsSerialization())
        if fmt == "safetensors"
        else None  # the default torch.save layout
    )
    return CheckpointManager.Config(
        items={ITEM: ItemSpec(resharder=DefaultResharder(), layout=layout)},
        save=SyncCheckpointSaverConfig(),
        storage_config=LocalFileSystemStorageConfig(use_direct_io=False),
    ).build()


def _save_and_load_across_layouts(fmt: str, checkpoint_dir: str) -> None:
    """Save the global tensor in each layout, then load it into the other."""
    meshes = {
        "strided": (
            init_device_mesh("cpu", STRIDED_MESH_SHAPE),
            STRIDED_PLACEMENTS,
        ),
        "shard": (init_device_mesh("cpu", SHARD_MESH_SHAPE), SHARD_PLACEMENTS),
    }
    # A manager caches the distributed metadata of what it saves, so each save
    # and load of a different structure gets its own.
    for name, (mesh, placements) in meshes.items():
        manager = _manager(fmt)
        try:
            manager.save(
                os.path.join(checkpoint_dir, name),
                {ITEM: {"weight": _dtensor(mesh, placements, fill=None)}},
            )
        finally:
            manager.close()
    dist.barrier()

    for saved, loaded in (("strided", "shard"), ("shard", "strided")):
        mesh, placements = meshes[loaded]
        target = _dtensor(mesh, placements, fill=-1.0)
        manager = _manager(fmt)
        try:
            manager.load(
                os.path.join(checkpoint_dir, saved), into={ITEM: {"weight": target}}
            )
        finally:
            manager.close()
        expected = _dtensor(mesh, placements, fill=None)
        assert torch.equal(target.to_local(), expected.to_local()), (
            f"{saved} -> {loaded}, rank {dist.get_rank()}: loaded "
            f"{target.to_local()}, expected {expected.to_local()}"
        )


def _run_rank(
    rank: int,
    store_path: str,
    fn: Callable[..., None],
    args: tuple[Any, ...],
) -> None:
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(store_path, WORLD_SIZE),
        rank=rank,
        world_size=WORLD_SIZE,
        timeout=timedelta(seconds=TIMEOUT_SECS),
    )
    try:
        fn(*args)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("fmt", ["torch", "safetensors"])
def test_save_and_load_between_strided_shard_and_shard(
    tmp_path: Path, fmt: str
) -> None:
    store_path = os.fspath(tmp_path / f"store_{uuid.uuid4().hex}")
    mp.spawn(
        _run_rank,
        args=(
            store_path,
            _save_and_load_across_layouts,
            (fmt, os.fspath(tmp_path / "checkpoints")),
        ),
        nprocs=WORLD_SIZE,
        join=True,
    )
