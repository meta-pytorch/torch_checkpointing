# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Owner(s): ["oncall: pytorch_checkpointing"]

import concurrent.futures
import io
import json
import logging
import os
import pickle
import socket
import threading
import time
from datetime import timedelta
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_checkpointing.barriers as barriers_module
import torch_checkpointing.hf.consolidation as consolidation_module
from safetensors.torch import (
    load_file as safetensors_load_file,
    save_file as safetensors_save_file,
)
from torch_checkpointing.barriers import (
    _NullStoreConnectionInfo,
    DefaultStoreBarrierConfig,
)
from torch_checkpointing.checkpoint_layout import (
    LayoutInfo,
    SafetensorsSerialization,
)
from torch_checkpointing.checkpointable_tensor_resharder import (
    CheckpointableTensorResharder,
)
from torch_checkpointing.distributed_metadata import (
    DistributedItemMetadata,
    DistributedMetadata,
    GlobalObjectMetadata,
    ShardingMetadata,
    UnannotatedTensorShardingMetadata,
)
from torch_checkpointing.dtensor_metadata import (
    DTensorShardingMetadata,
    get_device_mesh_spec,
    ReplicateSpec,
    ShardSpec,
    StridedShardSpec,
)
from torch_checkpointing.hf.consolidation import (
    _assign_items_to_owners_by_size,
    _atomic_stream_write,
    _process_output_file,
    _read_safetensors_file_metadata_by_rank,
    _read_tensor_data_into,
    _SerializedTensor,
    consolidate_hf_safetensors_checkpoint,
)
from torch_checkpointing.safetensors_metadata import SafetensorsFileMetadata
from torch_checkpointing.storage.filesystem import (
    LocalFileSystemStorage,
    LocalFileSystemStorageConfig,
)
from torch_checkpointing.tensor_chunk import TensorChunk
from torch_checkpointing.types import NestedPath


class _NonIdempotentLocalFileSystemStorage(LocalFileSystemStorage):
    def mkdir(self, path: Path, recursive: bool = True) -> None:
        os.mkdir(path)


class _NonIdempotentLocalFileSystemStorageConfig(LocalFileSystemStorageConfig):
    def create_storage(self) -> LocalFileSystemStorage:
        return _NonIdempotentLocalFileSystemStorage(config=self)


def _layout(file_path: str) -> LayoutInfo:
    return LayoutInfo(file_path, SafetensorsSerialization())


def _two_element_file_metadata(source_rank: int) -> SafetensorsFileMetadata:
    weight = torch.empty(2, dtype=torch.float32, device="meta")
    weight.untyped_storage()._checkpoint_offset = 16
    return SafetensorsFileMetadata(
        file_path=f"model_{source_rank}.safetensors", tensors={"weight": weight}
    )


def test_atomic_stream_write_replaces_file_after_success(tmp_path: Path) -> None:
    path = tmp_path / "output.safetensors"
    path.write_bytes(b"old")
    storage = LocalFileSystemStorageConfig().create_storage()

    with _atomic_stream_write(storage, path) as stream:
        stream.write(b"new")
        assert path.read_bytes() == b"old"

    assert path.read_bytes() == b"new"
    assert list(tmp_path.iterdir()) == [path]


def test_atomic_stream_write_preserves_file_after_failure(tmp_path: Path) -> None:
    path = tmp_path / "output.safetensors"
    path.write_bytes(b"old")
    storage = LocalFileSystemStorageConfig().create_storage()

    with pytest.raises(RuntimeError, match="write failed"):
        with _atomic_stream_write(storage, path) as stream:
            stream.write(b"partial")
            raise RuntimeError("write failed")

    assert path.read_bytes() == b"old"
    assert list(tmp_path.iterdir()) == [path]


def _dtensor_metadata(
    placements: tuple[ShardSpec | ReplicateSpec, ...] | None = None,
) -> DTensorShardingMetadata:
    if placements is None:
        placements = (ShardSpec(dim=0),)
    return DTensorShardingMetadata(
        global_shape=(4, 2),
        dtype=str(torch.float32),
        stride=(2, 1),
        mesh_spec=get_device_mesh_spec(
            device_type="cpu",
            mesh_shape=(2,),
            mesh_data=(0, 1),
            mesh_dim_names=None,
        ),
        placements=placements,
    )


def _replicated_tensor_metadata(tensor: torch.Tensor) -> DTensorShardingMetadata:
    return DTensorShardingMetadata(
        global_shape=tuple(tensor.shape),
        dtype=str(tensor.dtype),
        stride=tuple(tensor.stride()),
        mesh_spec=get_device_mesh_spec(
            device_type="cpu",
            mesh_shape=(2,),
            mesh_data=(0, 1),
            mesh_dim_names=None,
        ),
        placements=(ReplicateSpec(),),
    )


def _write_metadata(
    checkpoint_path: Path,
    rank_to_file_path: dict[int, str | None] | None = None,
    sharding_metadata: DTensorShardingMetadata | None = None,
    nested_path: NestedPath = ("weight",),
    item_key: str = "model",
    metadata_by_path: dict[NestedPath, DTensorShardingMetadata] | None = None,
    nested_paths: tuple[NestedPath, ...] | None = None,
) -> None:
    if rank_to_file_path is None:
        rank_to_file_path = {
            0: "model_0.safetensors",
            1: "model_1.safetensors",
        }
    if metadata_by_path is None:
        if sharding_metadata is None:
            sharding_metadata = _dtensor_metadata()
        if nested_paths is None:
            nested_paths = (nested_path,)
        metadata_by_path = {path: sharding_metadata for path in nested_paths}
    nested_path_to_metadata = {
        path: [
            GlobalObjectMetadata(
                sharding_metadata=path_metadata,
                ranks=(0, 1),
            )
        ]
        for path, path_metadata in metadata_by_path.items()
    }
    metadata = DistributedMetadata(
        metadata={
            item_key: DistributedItemMetadata(
                nested_path_to_metadata=nested_path_to_metadata,
                rank_to_layout_info={
                    rank: _layout(file_path) if file_path is not None else None
                    for rank, file_path in rank_to_file_path.items()
                },
            )
        },
        world_size=2,
    )
    with open(checkpoint_path / "metadata.pkl", "wb") as f:
        pickle.dump(metadata.to_dict(), f)


def test_fqn_to_num_bytes_from_metadata_sizes_without_reading_headers() -> None:
    sizes = consolidation_module._fqn_to_num_bytes_from_metadata(
        {
            ("weight",): [
                GlobalObjectMetadata(
                    sharding_metadata=_dtensor_metadata(), ranks=(0, 1)
                )
            ],
            ("plain",): [
                GlobalObjectMetadata(
                    sharding_metadata=_replicated_tensor_metadata(torch.ones(3)),
                    ranks=(0, 1),
                )
            ],
        }
    )

    # (4, 2) float32 and (3,) float32, taken from metadata.pkl alone.
    assert sizes == {"weight": 4 * 2 * 4, "plain": 3 * 4}


def test_source_ranks_for_fqns_covers_only_the_requested_tensors() -> None:
    nested_path_to_metadata = {
        ("weight",): [
            GlobalObjectMetadata(sharding_metadata=_dtensor_metadata(), ranks=(0, 1))
        ],
        ("other",): [
            GlobalObjectMetadata(sharding_metadata=_dtensor_metadata(), ranks=(2, 3))
        ],
    }
    # "other" was not requested, so its ranks are not read.
    assert consolidation_module._source_ranks_for_fqns(
        nested_path_to_metadata,
        {"weight"},
    ) == {0, 1}
    assert consolidation_module._source_ranks_for_fqns(
        nested_path_to_metadata,
        {"weight", "other"},
    ) == {0, 1, 2, 3}


def test_consolidate_hf_safetensors_rejects_metadata_without_source_ranks(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    safetensors_save_file(
        {"weight": torch.arange(8, dtype=torch.float32).reshape(4, 2)},
        checkpoint_path / "model_0.safetensors",
    )
    metadata = DistributedMetadata(
        metadata={
            "model": DistributedItemMetadata(
                nested_path_to_metadata={
                    ("weight",): [
                        GlobalObjectMetadata(
                            sharding_metadata=_dtensor_metadata(),
                            ranks=(),
                        )
                    ]
                },
                rank_to_layout_info={0: _layout("model_0.safetensors")},
            )
        },
        world_size=1,
    )
    with open(checkpoint_path / "metadata.pkl", "wb") as f:
        pickle.dump(metadata.to_dict(), f)

    with pytest.raises(ValueError, match="Missing source ranks for FQN 'weight'"):
        consolidate_hf_safetensors_checkpoint(os.fspath(checkpoint_path))


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _distributed_consolidation_worker(
    rank: int,
    world_size: int,
    checkpoint_path: str,
    port: int,
    output_dir: str | None = None,
    non_idempotent_mkdir: bool = False,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        checkpoint_dir = Path(checkpoint_path)
        full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        full_tensors = {"weight": full_weight}
        if non_idempotent_mkdir:
            full_tensors["other"] = full_weight + 100
        rank_slice = slice(0, 2) if rank == 0 else slice(2, 4)
        safetensors_save_file(
            {
                fqn: tensor[rank_slice].contiguous()
                for fqn, tensor in full_tensors.items()
            },
            checkpoint_dir / f"model_{rank}.safetensors",
        )
        if rank == 0:
            _write_metadata(
                checkpoint_dir,
                nested_paths=tuple((fqn,) for fqn in full_tensors),
            )
        dist.barrier()

        consolidate_hf_safetensors_checkpoint(
            checkpoint_path,
            output_dir=output_dir,
            fqn_to_index_mapping={
                fqn: index for index, fqn in enumerate(full_tensors, start=1)
            },
            item_key="model",
            storage_config=(
                _NonIdempotentLocalFileSystemStorageConfig(use_direct_io=False)
                if non_idempotent_mkdir
                else None
            ),
        )

        if rank == 0:
            consolidated_dir = Path(output_dir or checkpoint_path)
            max_index = len(full_tensors)
            for index, (fqn, expected) in enumerate(full_tensors.items(), start=1):
                consolidated = safetensors_load_file(
                    consolidated_dir
                    / f"model-{index:05d}-of-{max_index:05d}.safetensors"
                )
                torch.testing.assert_close(consolidated[fqn], expected)
            assert (consolidated_dir / "model.safetensors.index.json").exists()
    finally:
        dist.destroy_process_group()


def _distributed_default_mapping_worker(
    rank: int,
    world_size: int,
    checkpoint_path: str,
    port: int,
    backend: str = "gloo",
    create_group_afterwards: bool = False,
) -> None:
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        # A training job binds each rank to its own CUDA device for NCCL
        # collectives (such as the post-consolidation barrier below).
        device_id=torch.device("cuda", rank) if backend == "nccl" else None,
        # Bounds the barrier that follows consolidation below.
        timeout=timedelta(seconds=60),
    )
    try:
        checkpoint_dir = Path(checkpoint_path)
        full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        full_other = full_weight + 100
        if rank < 2:
            rank_slice = slice(0, 2) if rank == 0 else slice(2, 4)
            safetensors_save_file(
                {
                    "weight": full_weight[rank_slice].contiguous(),
                    "other": full_other[rank_slice].contiguous(),
                },
                checkpoint_dir / f"model_{rank}.safetensors",
            )
        if rank == 0:
            _write_metadata(
                checkpoint_dir,
                nested_paths=(("weight",), ("other",)),
            )
        dist.barrier()

        original_barrier = dist.barrier
        barrier_calls = 0

        def counted_barrier(*args, **kwargs):
            nonlocal barrier_calls
            barrier_calls += 1
            return original_barrier(*args, **kwargs)

        with (
            mock.patch("torch.distributed.barrier", side_effect=counted_barrier),
            mock.patch(
                "torch.distributed.new_group",
                side_effect=AssertionError(
                    "consolidation must not create a process group"
                ),
            ),
        ):
            consolidate_hf_safetensors_checkpoint(
                checkpoint_path,
                item_key="model",
            )
        assert barrier_calls == 0
        # A rank that owns no output file returns while the owners still work.
        # If the owners are stuck, this collective times out and fails the test,
        # where the owners alone would hang it.
        dist.barrier()
        if create_group_afterwards:
            # What a later export or a device mesh does next. The group forms
            # only if every rank, including those that own no output file, left
            # consolidation with the same process group bookkeeping.
            later_group = dist.new_group(timeout=timedelta(seconds=20))
            assert isinstance(later_group, dist.ProcessGroup)
            dist.barrier(group=later_group)
            dist.destroy_process_group(later_group)
    finally:
        dist.destroy_process_group()


def _setup_sharded_checkpoint(
    rank: int,
    checkpoint_dir: Path,
    tensor_names: tuple[str, ...],
) -> None:
    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    if rank < 2:
        rank_slice = slice(0, 2) if rank == 0 else slice(2, 4)
        safetensors_save_file(
            {
                name: (full_weight + offset * 100)[rank_slice].contiguous()
                for offset, name in enumerate(tensor_names)
            },
            checkpoint_dir / f"model_{rank}.safetensors",
        )
    if rank == 0:
        _write_metadata(
            checkpoint_dir,
            nested_paths=tuple((name,) for name in tensor_names),
        )
    dist.barrier()


def _changing_owners_worker(
    rank: int,
    world_size: int,
    checkpoint_path: str,
    output_dir_1: str,
    output_dir_2: str,
    port: int,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        _setup_sharded_checkpoint(
            rank, Path(checkpoint_path), ("weight", "other", "third")
        )
        consolidate_hf_safetensors_checkpoint(
            checkpoint_path,
            output_dir=output_dir_1,
            fqn_to_index_mapping={"weight": 1, "other": 2, "third": 2},
            item_key="model",
            barrier_timeout_secs=30,
        )
        consolidate_hf_safetensors_checkpoint(
            checkpoint_path,
            output_dir=output_dir_2,
            fqn_to_index_mapping={"weight": 1, "other": 2, "third": 3},
            item_key="model",
            barrier_timeout_secs=30,
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _slow_owner_worker(
    rank: int,
    world_size: int,
    checkpoint_path: str,
    output_dir: str,
    durations_path: str,
    port: int,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        _setup_sharded_checkpoint(rank, Path(checkpoint_path), ("weight", "other"))
        original_write = consolidation_module._write_assigned_output_files

        def slow_write(*args, **kwargs):
            if rank == 1:
                time.sleep(2.0)
            return original_write(*args, **kwargs)

        durations: list[float] = []
        with mock.patch.object(
            consolidation_module,
            "_write_assigned_output_files",
            side_effect=slow_write,
        ):
            for _ in range(2):
                start = time.monotonic()
                consolidate_hf_safetensors_checkpoint(
                    checkpoint_path,
                    output_dir=output_dir,
                    item_key="model",
                )
                durations.append(time.monotonic() - start)
        if rank == 0:
            Path(durations_path).write_text(json.dumps(durations))
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _shared_generation_worker(
    rank: int,
    world_size: int,
    checkpoint_path: str,
    port: int,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        _setup_sharded_checkpoint(rank, Path(checkpoint_path), ("weight", "other"))
        g0 = DefaultStoreBarrierConfig().generation
        consolidate_hf_safetensors_checkpoint(
            checkpoint_path,
            item_key="model",
        )
        g1 = DefaultStoreBarrierConfig().generation
        assert int(g1.split(".")[1]) == int(g0.split(".")[1]) + 1
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _owner_failure_timeout_worker(
    rank: int,
    world_size: int,
    checkpoint_path: str,
    outcomes_dir: str,
    port: int,
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        _setup_sharded_checkpoint(rank, Path(checkpoint_path), ("weight", "other"))
        original_write = consolidation_module._write_assigned_output_files

        def failing_write(*args, **kwargs):
            if rank == 1:
                raise RuntimeError("write failed")
            return original_write(*args, **kwargs)

        outcome: dict[str, object] = {"status": "ok"}
        try:
            with mock.patch.object(
                consolidation_module,
                "_write_assigned_output_files",
                side_effect=failing_write,
            ):
                consolidate_hf_safetensors_checkpoint(
                    checkpoint_path,
                    item_key="model",
                    barrier_timeout_secs=3,
                )
        except BaseException as exc:
            outcome = {
                "status": "error",
                "error_type": type(exc).__name__,
                "is_dist_store_error": isinstance(exc, dist.DistStoreError),
                "message": str(exc),
            }
        (Path(outcomes_dir) / f"rank_{rank}.json").write_text(json.dumps(outcome))
    finally:
        dist.destroy_process_group()


def test_safetensors_file_metadata_reads_unresolved_file_header(
    tmp_path: Path,
) -> None:
    file_path = tmp_path / "model.safetensors"
    safetensors_save_file(
        {
            "weight": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "scale": torch.arange(4, dtype=torch.bfloat16),
        },
        file_path,
    )
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()

    file_metadata = SafetensorsFileMetadata.from_file(
        storage=storage,
        file_path=os.fspath(file_path),
    )

    assert file_metadata.file_path == os.fspath(file_path)
    assert set(file_metadata.tensors) == {"weight", "scale"}
    weight = file_metadata.tensors["weight"]
    assert weight.is_meta
    assert weight.dtype == torch.float32
    assert tuple(weight.shape) == (2, 3)
    assert weight.nbytes == 6 * 4
    with open(file_path, "rb") as f:
        f.seek(weight.untyped_storage()._checkpoint_offset)
        data = f.read(weight.nbytes)
    torch.testing.assert_close(
        torch.frombuffer(bytearray(data), dtype=torch.float32).view(2, 3),
        torch.arange(6, dtype=torch.float32).reshape(2, 3),
    )


def test_build_fqn_to_serialized_tensors_selects_one_complete_metadata_group() -> None:
    # Both groups shard the same tensor two ways, over disjoint rank pairs.
    groups = [
        GlobalObjectMetadata(
            sharding_metadata=DTensorShardingMetadata(
                global_shape=(4,),
                dtype=str(torch.float32),
                stride=(1,),
                mesh_spec=get_device_mesh_spec(
                    device_type="cpu",
                    mesh_shape=(2,),
                    mesh_data=group_ranks,
                    mesh_dim_names=None,
                ),
                placements=(ShardSpec(dim=0),),
            ),
            ranks=group_ranks,
        )
        for group_ranks in ((1, 2), (0, 3))
    ]
    ranks = (0, 1, 2, 3)

    result = consolidation_module._build_fqn_to_serialized_tensors(
        {("weight",): groups},
        {rank: _two_element_file_metadata(rank) for rank in ranks},
    )["weight"]

    assert [serialized.file_path for serialized in result] == [
        "model_0.safetensors",
        "model_3.safetensors",
    ]
    assert [
        [tensor_chunk.global_offset for tensor_chunk in serialized.chunks]
        for serialized in result
    ] == [[(0,)], [(2,)]]


def test_build_fqn_to_serialized_tensors_resolves_strided_shard(tmp_path: Path) -> None:
    """FSDP + TP emits StridedShard; each rank still holds one contiguous block."""
    sharding_metadata = DTensorShardingMetadata(
        global_shape=(8, 2),
        dtype=str(torch.float32),
        stride=(2, 1),
        mesh_spec=get_device_mesh_spec(
            device_type="cpu",
            mesh_shape=(2, 2),
            mesh_data=(0, 1, 2, 3),
            mesh_dim_names=("dp", "tp"),
        ),
        placements=(StridedShardSpec(dim=0, split_factor=2), ShardSpec(dim=0)),
    )
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()
    file_metadata_by_rank = {}
    for rank in range(4):
        file_path = tmp_path / f"model_{rank}.safetensors"
        safetensors_save_file({"weight": torch.zeros(2, 2)}, file_path)
        file_metadata_by_rank[rank] = SafetensorsFileMetadata.from_file(
            storage=storage,
            file_path=os.fspath(file_path),
        )

    serialized_tensors = consolidation_module._build_fqn_to_serialized_tensors(
        {
            ("weight",): [
                GlobalObjectMetadata(
                    sharding_metadata=sharding_metadata, ranks=(0, 1, 2, 3)
                )
            ]
        },
        file_metadata_by_rank,
    )["weight"]

    assert {
        serialized.file_path: tuple(
            tensor_chunk.global_offset for tensor_chunk in serialized.chunks
        )
        for serialized in serialized_tensors
    } == {
        file_metadata_by_rank[0].file_path: ((0, 0),),
        file_metadata_by_rank[1].file_path: ((4, 0),),
        file_metadata_by_rank[2].file_path: ((2, 0),),
        file_metadata_by_rank[3].file_path: ((6, 0),),
    }
    assert all(
        [tensor_chunk.local_size for tensor_chunk in serialized.chunks] == [(2, 2)]
        and serialized.chunks[0].global_shape == (8, 2)
        for serialized in serialized_tensors
    )


def test_consolidate_hf_safetensors_strided_shard_on_a_one_rank_mesh(
    tmp_path: Path,
) -> None:
    """A StridedShard on a mesh dim of size 1 splits the local tensor into chunks
    that together are the whole tensor, which one offset describes."""
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    full_weight = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    safetensors_save_file(
        {"weight": full_weight}, checkpoint_path / "model_0.safetensors"
    )
    sharding_metadata = DTensorShardingMetadata(
        global_shape=(8, 2),
        dtype=str(torch.float32),
        stride=(2, 1),
        mesh_spec=get_device_mesh_spec(
            device_type="cpu", mesh_shape=(1,), mesh_data=(0,)
        ),
        placements=(StridedShardSpec(dim=0, split_factor=2),),
    )
    metadata = DistributedMetadata(
        metadata={
            "model": DistributedItemMetadata(
                nested_path_to_metadata={
                    ("weight",): [
                        GlobalObjectMetadata(
                            sharding_metadata=sharding_metadata, ranks=(0,)
                        )
                    ]
                },
                rank_to_layout_info={0: _layout("model_0.safetensors")},
            )
        },
        world_size=1,
    )
    with open(checkpoint_path / "metadata.pkl", "wb") as f:
        pickle.dump(metadata.to_dict(), f)

    consolidate_hf_safetensors_checkpoint(os.fspath(checkpoint_path), item_key="model")

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], full_weight, rtol=0, atol=0)


def test_consolidate_hf_safetensors_strided_shard_with_separate_chunks(
    tmp_path: Path,
) -> None:
    """A StridedShard can leave a rank holding rows that are not adjacent in the
    global tensor, which no single offset describes: rank 0 holds rows 0, 2 and
    4, and rank 1 rows 1, 3 and 5."""
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    full_weight = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    for rank in range(2):
        safetensors_save_file(
            {"weight": full_weight[rank::2].contiguous()},
            checkpoint_path / f"model_{rank}.safetensors",
        )
    _write_metadata(
        checkpoint_path,
        sharding_metadata=DTensorShardingMetadata(
            global_shape=(6, 4),
            dtype=str(torch.float32),
            stride=(4, 1),
            mesh_spec=get_device_mesh_spec(
                device_type="cpu", mesh_shape=(2,), mesh_data=(0, 1)
            ),
            placements=(StridedShardSpec(dim=0, split_factor=3),),
        ),
    )

    consolidate_hf_safetensors_checkpoint(os.fspath(checkpoint_path), item_key="model")

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], full_weight, rtol=0, atol=0)


def test_read_safetensors_file_metadata_by_rank_uses_only_declared_layouts(
    tmp_path: Path,
) -> None:
    explicit_file = tmp_path / "optimizer_7.safetensors"
    undeclared_file = tmp_path / "optimizer_10.safetensors"
    safetensors_save_file({"explicit": torch.ones(2)}, explicit_file)
    safetensors_save_file({"undeclared": torch.zeros(2)}, undeclared_file)
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()

    file_metadata_by_rank = _read_safetensors_file_metadata_by_rank(
        input_checkpoint_dir=os.fspath(tmp_path),
        rank_to_layout_info={3: _layout(explicit_file.name), 5: None},
        storage=storage,
    )

    assert set(file_metadata_by_rank) == {3}
    assert file_metadata_by_rank[3].file_path == os.fspath(explicit_file)
    assert set(file_metadata_by_rank[3].tensors) == {"explicit"}


def test_process_output_file_rejects_multiple_scalar_serialized_tensors(
    tmp_path: Path,
) -> None:
    source_files = [
        tmp_path / "scalar_0.safetensors",
        tmp_path / "scalar_1.safetensors",
    ]
    for source_rank, source_file in enumerate(source_files):
        safetensors_save_file({"scalar": torch.tensor(source_rank)}, source_file)
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()
    serialized_tensors = [
        _SerializedTensor(
            file_path=os.fspath(source_file),
            written_tensor=SafetensorsFileMetadata.from_file(
                storage=storage, file_path=os.fspath(source_file)
            ).tensors["scalar"],
            chunks=(
                TensorChunk(
                    global_shape=(),
                    global_offset=(),
                    local_offset=(),
                    local_size=(),
                ),
            ),
        )
        for source_file in source_files
    ]

    handles, register_handles, close_handles = (
        consolidation_module._reader_handle_pool()
    )
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            initializer=register_handles,
        ) as read_executor:
            with pytest.raises(
                AssertionError,
                match="Scalar tensors require exactly one serialized tensor",
            ):
                _process_output_file(
                    os.fspath(tmp_path / "output.safetensors"),
                    {"scalar": serialized_tensors},
                    storage,
                    read_executor,
                    1,
                    handles,
                    consolidation_module._ReaderMemoryBudget(1 << 30),
                )
    finally:
        close_handles()


def _bytes_at(offset: int, num_bytes: int) -> torch.Tensor:
    """A header entry for ``num_bytes`` bytes starting at ``offset``."""
    tensor = torch.empty(num_bytes, dtype=torch.uint8, device="meta")
    tensor.untyped_storage()._checkpoint_offset = offset
    return tensor


def test_read_tensor_data_handles_short_reads() -> None:
    class ShortReadBytesIO(io.BytesIO):
        def readinto(self, buffer) -> int:
            return super().readinto(buffer[:2])

    stream = ShortReadBytesIO(b"prefixpayloadsuffix")
    destination = bytearray(7)

    _read_tensor_data_into(
        stream, "checkpoint.safetensors", _bytes_at(6, 7), memoryview(destination)
    )

    assert bytes(destination) == b"payload"


def test_read_tensor_data_rejects_truncated_input() -> None:
    stream = io.BytesIO(b"short")

    with pytest.raises(EOFError, match="Expected 10 bytes"):
        _read_tensor_data_into(
            stream,
            "checkpoint.safetensors",
            _bytes_at(0, 10),
            memoryview(bytearray(10)),
        )


def test_consolidate_hf_safetensors_reads_contiguous_slices_into_output_buffer(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[2:].contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(checkpoint_path)

    with mock.patch(
        "torch_checkpointing.hf.consolidation._read_tensor_data_into",
        wraps=_read_tensor_data_into,
    ) as read_tensor_data_into:
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
        )

    # Each shard is read into its part of the whole tensor's buffer.
    assert [len(call.args[3].obj) for call in read_tensor_data_into.call_args_list] == [
        full_weight.nbytes
    ] * 2

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], full_weight)
    assert (checkpoint_path / "model.safetensors.index.json").exists()


def test_reader_handles_are_reused_across_tensors(tmp_path: Path) -> None:
    source_file = tmp_path / "model_0.safetensors"
    safetensors_save_file(
        {"a": torch.ones(2, 2), "b": torch.zeros(2, 2)},
        source_file,
    )
    storage = LocalFileSystemStorageConfig(use_direct_io=False).create_storage()
    file_metadata = SafetensorsFileMetadata.from_file(
        storage=storage,
        file_path=os.fspath(source_file),
    )
    handles, register_handles, close_handles = (
        consolidation_module._reader_handle_pool()
    )
    register_handles()

    real_stream_read = storage.stream_read
    with mock.patch.object(
        storage, "stream_read", side_effect=real_stream_read
    ) as stream_read:
        try:
            for fqn in ("a", "b"):
                serialized_tensor = _SerializedTensor(
                    file_path=file_metadata.file_path,
                    written_tensor=file_metadata.tensors[fqn],
                    chunks=(
                        TensorChunk(
                            global_shape=(2, 2),
                            global_offset=(0, 0),
                            local_offset=(0, 0),
                            local_size=(2, 2),
                        ),
                    ),
                )
                consolidation_module._read_full_tensor_into_from_storage(
                    [serialized_tensor],
                    storage,
                    memoryview(bytearray(2 * 2 * 4)),
                    handles,
                )
            # Both tensors live in one file, so the second read reuses the
            # handle the first opened rather than reopening per tensor.
            assert stream_read.call_count == 1
        finally:
            close_handles()

    assert not handles.by_path


def test_reader_memory_budget_always_admits_the_first_read() -> None:
    budget = consolidation_module._ReaderMemoryBudget(8)

    # Larger than the whole budget, but forced, so an oversized tensor cannot
    # stall the pipeline.
    assert budget.try_reserve(64, force=True)
    assert not budget.try_reserve(1, force=False)
    assert budget.exhausted_count == 1

    budget.release(64)
    assert budget.try_reserve(8, force=False)


def test_reader_memory_budget_rejects_non_positive_total() -> None:
    with pytest.raises(AssertionError, match="must be positive"):
        consolidation_module._ReaderMemoryBudget(0)


@pytest.mark.parametrize(
    ("budget_bytes", "expected_max_active_reads"),
    [(32, 1), (64, 2)],
)
def test_consolidate_hf_safetensors_bounds_reads_by_memory_budget(
    tmp_path: Path,
    budget_bytes: int,
    expected_max_active_reads: int,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    full_other = full_weight + 100
    for rank, rank_slice in enumerate((slice(0, 2), slice(2, 4))):
        safetensors_save_file(
            {
                "weight": full_weight[rank_slice].contiguous(),
                "other": full_other[rank_slice].contiguous(),
            },
            checkpoint_path / f"model_{rank}.safetensors",
        )
    _write_metadata(
        checkpoint_path,
        nested_paths=(("weight",), ("other",)),
    )

    active_reads = 0
    max_active_reads = 0
    read_lock = threading.Lock()
    read_tensor_data_into = consolidation_module._read_tensor_data_into

    def tracked_read(*args, **kwargs) -> None:
        nonlocal active_reads, max_active_reads
        with read_lock:
            active_reads += 1
            max_active_reads = max(max_active_reads, active_reads)
        try:
            time.sleep(0.05)
            read_tensor_data_into(*args, **kwargs)
        finally:
            with read_lock:
                active_reads -= 1

    # Each consolidated tensor is 32 bytes, so a 32-byte budget admits only the
    # forced first read while 64 bytes admits a second alongside it.
    with (
        mock.patch.object(
            consolidation_module,
            "_READER_MEMORY_BUDGET_BYTES",
            budget_bytes,
        ),
        mock.patch.object(
            consolidation_module,
            "_read_tensor_data_into",
            side_effect=tracked_read,
        ),
    ):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1, "other": 1},
            item_key="model",
        )

    assert max_active_reads == expected_max_active_reads
    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], full_weight)
    torch.testing.assert_close(consolidated["other"], full_other)


def test_consolidate_hf_safetensors_writes_to_separate_output_dir(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "checkpoint"
    input_checkpoint_dir = tmp_path / "sharded"
    input_checkpoint_dir.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        input_checkpoint_dir / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[2:].contiguous()},
        input_checkpoint_dir / "model_1.safetensors",
    )
    _write_metadata(input_checkpoint_dir)
    assert not output_dir.exists()

    consolidate_hf_safetensors_checkpoint(
        os.fspath(input_checkpoint_dir),
        output_dir=os.fspath(output_dir),
        fqn_to_index_mapping={"weight": 1},
        item_key="model",
    )

    consolidated = safetensors_load_file(
        output_dir / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], full_weight)
    assert (output_dir / "model.safetensors.index.json").exists()
    assert not (input_checkpoint_dir / "model.safetensors.index.json").exists()


def test_consolidate_hf_safetensors_buffers_noncontiguous_destination_slices(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:, :1].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[:, 1:].contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(
        checkpoint_path,
        sharding_metadata=_dtensor_metadata(placements=(ShardSpec(dim=1),)),
    )

    with mock.patch(
        "torch_checkpointing.hf.consolidation._read_tensor_data_into",
        wraps=_read_tensor_data_into,
    ) as read_tensor_data_into:
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
        )

    # Each shard is staged in a buffer of its own size, then copied.
    assert [len(call.args[3].obj) for call in read_tensor_data_into.call_args_list] == [
        full_weight.nbytes // 2
    ] * 2
    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], full_weight)


def test_consolidate_hf_safetensors_converts_nested_path_at_hf_boundary(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"layer.weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"layer.weight": full_weight[2:].contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(checkpoint_path, nested_path=("layer", "weight"))

    consolidate_hf_safetensors_checkpoint(
        os.fspath(checkpoint_path),
        fqn_to_index_mapping={"layer.weight": 1},
        item_key="model",
    )

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["layer.weight"], full_weight)


def test_consolidate_hf_safetensors_rejects_nested_path_fqn_collision(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"layer.weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"layer.weight": full_weight[2:].contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    groups = [
        GlobalObjectMetadata(
            sharding_metadata=_dtensor_metadata(),
            ranks=(0, 1),
        )
    ]
    metadata = DistributedMetadata(
        metadata={
            "model": DistributedItemMetadata(
                nested_path_to_metadata={
                    ("layer", "weight"): groups,
                    ("layer.weight",): groups,
                },
                rank_to_layout_info={
                    0: _layout("model_0.safetensors"),
                    1: _layout("model_1.safetensors"),
                },
            )
        },
        world_size=2,
    )
    with open(checkpoint_path / "metadata.pkl", "wb") as f:
        pickle.dump(metadata.to_dict(), f)

    with pytest.raises(ValueError, match="FQN collision.*layer.weight"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            item_key="model",
        )


def test_consolidate_hf_safetensors_defaults_single_fqn_to_one_file(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    plain = torch.tensor([3.0, 4.0])
    safetensors_save_file(
        {
            "weight": full_weight[:2].contiguous(),
            "plain": plain,
        },
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {
            "weight": full_weight[2:].contiguous(),
            "plain": plain,
        },
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(
        checkpoint_path,
        metadata_by_path={
            ("weight",): _dtensor_metadata(),
            ("plain",): _replicated_tensor_metadata(plain),
        },
    )

    caplog.set_level(logging.INFO, logger=consolidation_module.__name__)
    consolidate_hf_safetensors_checkpoint(
        os.fspath(checkpoint_path),
        item_key="model",
    )

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], full_weight)
    torch.testing.assert_close(consolidated["plain"], plain)
    assert set(consolidated) == {"weight", "plain"}
    assert any(
        message.startswith("Writing consolidated HF safetensors shard")
        for message in caplog.messages
    )
    for progress in (25, 50, 75):
        assert any(f"progress={progress}%" in message for message in caplog.messages)
    assert any(
        message.startswith("Finished consolidated HF safetensors shard")
        for message in caplog.messages
    )
    assert any("phase=read_source_headers" in message for message in caplog.messages)
    assert any(
        message.startswith("Finished HF safetensors consolidation")
        for message in caplog.messages
    )
    metric_records = {
        record.metric_name: record
        for record in caplog.records
        if getattr(record, "metric_name", None)
    }
    metric_prefix = "train.checkpoint_write.execute.hf_consolidation"
    expected_metrics = {
        f"{metric_prefix}.read_source_headers.latency_ms",
        f"{metric_prefix}.write_output_files.latency_ms",
        f"{metric_prefix}.output_shard.read_and_write.latency_ms",
        f"{metric_prefix}.output_shard.finalize.latency_ms",
        f"{metric_prefix}.output_shard.e2e.latency_ms",
        f"{metric_prefix}.e2e.latency_ms",
    }
    assert expected_metrics <= metric_records.keys()
    assert all(metric_records[name].value >= 0 for name in expected_metrics)
    assert metric_records[f"{metric_prefix}.e2e.latency_ms"].end_to_end


def test_consolidate_hf_safetensors_exports_plain_only_item(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    plain = torch.tensor([3.0, 4.0])
    for rank in (0, 1):
        safetensors_save_file(
            {"plain": plain},
            checkpoint_path / f"model_{rank}.safetensors",
        )
    _write_metadata(
        checkpoint_path,
        nested_path=("plain",),
        sharding_metadata=_replicated_tensor_metadata(plain),
    )

    consolidate_hf_safetensors_checkpoint(
        os.fspath(checkpoint_path),
        item_key="model",
    )

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["plain"], plain)


def test_consolidate_hf_safetensors_exports_plain_item_from_metadata(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    exp_avg = torch.tensor([1.0, 2.0])
    step = torch.tensor(3)
    for rank in range(2):
        safetensors_save_file(
            {"exp_avg": exp_avg, "step": step},
            checkpoint_path / f"optimizer_{rank}.safetensors",
        )
    _write_metadata(
        checkpoint_path,
        rank_to_file_path={
            0: "optimizer_0.safetensors",
            1: "optimizer_1.safetensors",
        },
        item_key="optimizer",
        metadata_by_path={
            ("exp_avg",): _replicated_tensor_metadata(exp_avg),
            ("step",): _replicated_tensor_metadata(step),
        },
    )

    consolidate_hf_safetensors_checkpoint(
        os.fspath(checkpoint_path),
        fqn_to_index_mapping={"exp_avg": 1, "step": 1},
        item_key="optimizer",
    )

    output_file = checkpoint_path / "optimizer-00001-of-00001.safetensors"
    consolidated = safetensors_load_file(output_file)
    torch.testing.assert_close(consolidated["exp_avg"], exp_avg)
    torch.testing.assert_close(consolidated["step"], step)
    with open(checkpoint_path / "optimizer.safetensors.index.json") as f:
        index = json.load(f)
    assert index["weight_map"] == {
        "exp_avg": output_file.name,
        "step": output_file.name,
    }


def test_consolidate_hf_safetensors_writes_a_tensor_with_no_elements(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    empty = torch.zeros(0, 4)
    for rank in (0, 1):
        safetensors_save_file(
            {"weight": weight, "empty": empty},
            checkpoint_path / f"model_{rank}.safetensors",
        )
    _write_metadata(
        checkpoint_path,
        metadata_by_path={
            ("weight",): _replicated_tensor_metadata(weight),
            ("empty",): _replicated_tensor_metadata(empty),
        },
    )

    consolidate_hf_safetensors_checkpoint(
        os.fspath(checkpoint_path),
        fqn_to_index_mapping={"weight": 1, "empty": 1},
        item_key="model",
    )

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], weight)
    assert consolidated["empty"].shape == (0, 4)


_GLOBAL = torch.arange(48, dtype=torch.float32).reshape(8, 6)


def _annotated(
    local: torch.Tensor,
    global_offsets: tuple[tuple[int, ...], ...],
    local_offsets: tuple[tuple[int, ...], ...],
    local_sizes: tuple[tuple[int, ...], ...],
) -> torch.Tensor:
    """Give ``local`` the attributes of a ``CheckpointableTensor`` of ``_GLOBAL``."""
    local.global_shape = tuple(_GLOBAL.shape)
    local.global_offsets = global_offsets
    local.local_offsets = local_offsets
    local.local_sizes = local_sizes
    return local


def _consolidate_resharder_save(
    checkpoint_path: Path, states: list[dict[str, torch.Tensor]]
) -> dict[str, torch.Tensor]:
    """Save each rank's state as ``CheckpointableTensorResharder`` saves it, then consolidate.

    Ranks that record equal metadata for a tensor are grouped, as the save
    merges them.
    """
    checkpoint_path.mkdir()
    nested_path_to_metadata: dict[NestedPath, list[GlobalObjectMetadata]] = {}
    for rank, state in enumerate(states):
        safetensors_save_file(state, checkpoint_path / f"model_{rank}.safetensors")
        recorded: dict[NestedPath, ShardingMetadata] = (
            CheckpointableTensorResharder().extract_sharding_metadata("model", state)
        )
        for path, sharding_metadata in recorded.items():
            groups = nested_path_to_metadata.setdefault(path, [])
            same = [g for g in groups if g.sharding_metadata == sharding_metadata]
            if same:
                groups[groups.index(same[0])] = GlobalObjectMetadata(
                    sharding_metadata=sharding_metadata, ranks=(*same[0].ranks, rank)
                )
            else:
                groups.append(
                    GlobalObjectMetadata(
                        sharding_metadata=sharding_metadata, ranks=(rank,)
                    )
                )
    metadata = DistributedMetadata(
        metadata={
            "model": DistributedItemMetadata(
                nested_path_to_metadata=nested_path_to_metadata,
                rank_to_layout_info={
                    rank: _layout(f"model_{rank}.safetensors")
                    for rank in range(len(states))
                },
            )
        },
        world_size=len(states),
    )
    with open(checkpoint_path / "metadata.pkl", "wb") as f:
        pickle.dump(metadata.to_dict(), f)

    consolidate_hf_safetensors_checkpoint(
        os.fspath(checkpoint_path),
        fqn_to_index_mapping=dict.fromkeys(
            {fqn for state in states for fqn in state}, 1
        ),
        item_key="model",
    )
    return safetensors_load_file(checkpoint_path / "model-00001-of-00001.safetensors")


def test_consolidate_hf_safetensors_reads_checkpointable_tensor_chunks(
    tmp_path: Path,
) -> None:
    padding_row = torch.full((1, 6), -1.0)
    padding_column = torch.full((8, 1), -1.0)
    states = [
        {
            # Rows 0-1 and 4-5, after a row of padding.
            "rows": _annotated(
                torch.cat([padding_row, _GLOBAL[0:2], _GLOBAL[4:6]]),
                global_offsets=((0, 0), (4, 0)),
                local_offsets=((1, 0), (3, 0)),
                local_sizes=((2, 6), (2, 6)),
            ),
            # Columns 0-2, after a column of padding, so the bytes of the
            # chunk are not contiguous in the file.
            "columns": _annotated(
                torch.cat([padding_column, _GLOBAL[:, 0:3]], dim=1),
                global_offsets=((0, 0),),
                local_offsets=((0, 1),),
                local_sizes=((8, 3),),
            ),
        },
        {
            # Rows 2-3 and 6-7, before a row of padding.
            "rows": _annotated(
                torch.cat([_GLOBAL[2:4], _GLOBAL[6:8], padding_row]),
                global_offsets=((2, 0), (6, 0)),
                local_offsets=((0, 0), (2, 0)),
                local_sizes=((2, 6), (2, 6)),
            ),
            # Columns 3-5, before a column of padding.
            "columns": _annotated(
                torch.cat([_GLOBAL[:, 3:6], padding_column], dim=1),
                global_offsets=((0, 3),),
                local_offsets=((0, 0),),
                local_sizes=((8, 3),),
            ),
        },
    ]

    consolidated = _consolidate_resharder_save(tmp_path / "checkpoint", states)

    assert consolidated.keys() == {"rows", "columns"}
    torch.testing.assert_close(consolidated["rows"], _GLOBAL)
    torch.testing.assert_close(consolidated["columns"], _GLOBAL)


def test_consolidate_hf_safetensors_writes_checkpointable_tensors_with_no_elements(
    tmp_path: Path,
) -> None:
    # "unlisted" lists no chunks, as a CheckpointableTensor with no elements may.
    unlisted = torch.zeros(0, 6)
    unlisted.global_shape = (0, 6)
    unlisted.global_offsets = ()
    unlisted.local_offsets = ()
    unlisted.local_sizes = ()
    states = [{"plain": torch.zeros(0, 4), "unlisted": unlisted} for _ in range(2)]

    consolidated = _consolidate_resharder_save(tmp_path / "checkpoint", states)

    assert consolidated.keys() == {"plain", "unlisted"}
    assert consolidated["plain"].shape == (0, 4)
    assert consolidated["unlisted"].shape == (0, 6)


def test_consolidate_hf_safetensors_rejects_header_fqn_missing_from_metadata(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    plain = torch.tensor([3.0, 4.0])
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {
            "weight": full_weight[2:].contiguous(),
            "plain": plain,
        },
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(checkpoint_path)

    with pytest.raises(ValueError, match="absent from checkpoint metadata.*plain"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            item_key="model",
        )


def test_consolidate_hf_safetensors_rejects_missing_metadata(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"

    with pytest.raises(FileNotFoundError, match="No distributed metadata"):
        consolidate_hf_safetensors_checkpoint(os.fspath(checkpoint_path))
    assert not checkpoint_path.exists()


def test_consolidate_hf_safetensors_rejects_missing_item_key(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    _write_metadata(checkpoint_path)

    with pytest.raises(ValueError, match="optimizer"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            item_key="optimizer",
        )


def test_consolidate_hf_safetensors_rejects_item_without_source_files(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    _write_metadata(
        checkpoint_path,
        rank_to_file_path={0: None, 1: None},
    )

    with pytest.raises(ValueError, match="No rank-local safetensors files"):
        consolidate_hf_safetensors_checkpoint(os.fspath(checkpoint_path))


def test_consolidate_hf_safetensors_uses_rank_zero_for_single_output_file(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    mp.spawn(
        _distributed_consolidation_worker,
        args=(2, os.fspath(checkpoint_path), _get_free_port()),
        nprocs=2,
        join=True,
    )


def test_consolidate_hf_safetensors_creates_output_dir_once(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    output_dir = tmp_path / "consolidated"

    mp.spawn(
        _distributed_consolidation_worker,
        args=(
            2,
            os.fspath(checkpoint_path),
            _get_free_port(),
            os.fspath(output_dir),
            True,
        ),
        nprocs=2,
        join=True,
    )


def _assert_default_mapping_outputs(checkpoint_path: Path) -> None:
    first_shard = safetensors_load_file(
        checkpoint_path / "model-00001-of-00002.safetensors"
    )
    second_shard = safetensors_load_file(
        checkpoint_path / "model-00002-of-00002.safetensors"
    )
    assert set(first_shard) | set(second_shard) == {"weight", "other"}
    assert set(first_shard).isdisjoint(second_shard)
    consolidated = {**first_shard, **second_shard}
    torch.testing.assert_close(
        consolidated["weight"],
        torch.arange(8, dtype=torch.float32).reshape(4, 2),
    )
    torch.testing.assert_close(consolidated["other"], consolidated["weight"] + 100)

    with open(checkpoint_path / "model.safetensors.index.json") as f:
        index = json.load(f)
    assert index["weight_map"] == {
        fqn: filename
        for filename, shard in (
            ("model-00001-of-00002.safetensors", first_shard),
            ("model-00002-of-00002.safetensors", second_shard),
        )
        for fqn in shard
    }


def test_consolidate_hf_safetensors_balances_default_mapping_across_ranks(
    tmp_path: Path,
) -> None:
    # Subset-of-ranks case (3 ranks, 2 files; rank 2 owns nothing); the worker
    # forbids dist.new_group and device barriers.
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    mp.spawn(
        _distributed_default_mapping_worker,
        args=(3, os.fspath(checkpoint_path), _get_free_port()),
        nprocs=3,
        join=True,
    )

    _assert_default_mapping_outputs(checkpoint_path)


def test_consolidate_hf_safetensors_never_creates_a_process_group(
    tmp_path: Path,
) -> None:
    # All-owners case (2 ranks, 2 files; every rank owns a file); the worker
    # forbids dist.new_group and device barriers.
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    mp.spawn(
        _distributed_default_mapping_worker,
        args=(2, os.fspath(checkpoint_path), _get_free_port()),
        nprocs=2,
        join=True,
    )

    _assert_default_mapping_outputs(checkpoint_path)


def test_consolidate_hf_safetensors_keeps_ranks_in_step_when_owners_change(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    output_dir_1 = tmp_path / "out_1"
    output_dir_2 = tmp_path / "out_2"

    mp.spawn(
        _changing_owners_worker,
        args=(
            3,
            os.fspath(checkpoint_path),
            os.fspath(output_dir_1),
            os.fspath(output_dir_2),
            _get_free_port(),
        ),
        nprocs=3,
        join=True,
    )

    assert sorted(path.name for path in output_dir_1.glob("model-*")) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    assert (output_dir_1 / "model.safetensors.index.json").exists()
    assert sorted(path.name for path in output_dir_2.glob("model-*")) == [
        "model-00001-of-00003.safetensors",
        "model-00002-of-00003.safetensors",
        "model-00003-of-00003.safetensors",
    ]
    assert (output_dir_2 / "model.safetensors.index.json").exists()


def test_consolidate_hf_safetensors_waits_for_a_slow_owner_on_every_call(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    output_dir = tmp_path / "consolidated"
    durations_path = tmp_path / "durations.json"

    mp.spawn(
        _slow_owner_worker,
        args=(
            2,
            os.fspath(checkpoint_path),
            os.fspath(output_dir),
            os.fspath(durations_path),
            _get_free_port(),
        ),
        nprocs=2,
        join=True,
    )

    durations = json.loads(durations_path.read_text())
    assert len(durations) == 2
    assert all(duration >= 2.0 for duration in durations), durations


def test_consolidate_hf_safetensors_leaves_the_shared_barrier_generation_alone(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    mp.spawn(
        _shared_generation_worker,
        args=(3, os.fspath(checkpoint_path), _get_free_port()),
        nprocs=3,
        join=True,
    )


def test_consolidate_hf_safetensors_passes_its_timeout_to_every_barrier(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[2:].contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(checkpoint_path)

    barrier_mock = mock.MagicMock()
    with mock.patch.object(
        consolidation_module,
        "_create_consolidation_barrier",
        return_value=(True, barrier_mock),
    ):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
            barrier_timeout_secs=17,
        )

    assert (
        barrier_mock.execute_barrier.call_args_list == [mock.call(timeout_secs=17)] * 3
    )


def test_create_consolidation_barrier_rejects_a_store_other_ranks_cannot_reach() -> (
    None
):
    with (
        mock.patch.object(
            barriers_module,
            "_default_store_connection_info",
            return_value=_NullStoreConnectionInfo(desc="HashStore"),
        ),
        pytest.raises(ValueError, match="unusable as a distributed barrier"),
    ):
        consolidation_module._create_consolidation_barrier(0, 2, [0, 1], True)


def test_consolidate_hf_safetensors_times_out_when_an_owner_fails(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    outcomes_dir = tmp_path / "outcomes"
    outcomes_dir.mkdir()

    mp.spawn(
        _owner_failure_timeout_worker,
        args=(
            2,
            os.fspath(checkpoint_path),
            os.fspath(outcomes_dir),
            _get_free_port(),
        ),
        nprocs=2,
        join=True,
    )

    rank_0 = json.loads((outcomes_dir / "rank_0.json").read_text())
    rank_1 = json.loads((outcomes_dir / "rank_1.json").read_text())
    assert rank_0["status"] == "error"
    assert rank_0["is_dist_store_error"] is True
    assert rank_1["status"] == "error"
    assert rank_1["error_type"] == "RuntimeError"
    assert "write failed" in rank_1["message"]


def test_single_owner_consolidation_draws_no_barrier_generation(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    full_other = full_weight + 100
    for rank, rank_slice in enumerate((slice(0, 2), slice(2, 4))):
        safetensors_save_file(
            {
                "weight": full_weight[rank_slice].contiguous(),
                "other": full_other[rank_slice].contiguous(),
            },
            checkpoint_path / f"model_{rank}.safetensors",
        )
    _write_metadata(
        checkpoint_path,
        nested_paths=(("weight",), ("other",)),
    )

    with (
        mock.patch.object(dist, "is_available", return_value=True),
        mock.patch.object(dist, "is_initialized", return_value=True),
        mock.patch.object(dist, "get_rank", return_value=0),
        mock.patch.object(dist, "get_world_size", return_value=2),
        mock.patch.object(
            consolidation_module,
            "_next_barrier_generation",
        ) as next_barrier_generation,
    ):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1, "other": 1},
            item_key="model",
        )

    next_barrier_generation.assert_not_called()


def test_consolidate_hf_safetensors_leaves_group_creation_in_step_across_ranks(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    mp.spawn(
        _distributed_default_mapping_worker,
        args=(3, os.fspath(checkpoint_path), _get_free_port(), "gloo", True),
        nprocs=3,
        join=True,
    )


@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires 4 CUDA devices")
@pytest.mark.gpus_needed_4
def test_consolidate_hf_safetensors_completes_on_nccl_when_some_ranks_own_no_file(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    mp.spawn(
        _distributed_default_mapping_worker,
        args=(4, os.fspath(checkpoint_path), _get_free_port(), "nccl"),
        nprocs=4,
        join=True,
    )

    assert sorted(path.name for path in checkpoint_path.glob("model-*")) == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    assert (checkpoint_path / "model.safetensors.index.json").exists()


@pytest.mark.parametrize(
    ("item_sizes", "expected_owners"),
    [
        ({1: 9, 2: 8, 3: 7}, {1: 0, 2: 1, 3: 1}),
        ({1: 10, 2: 1}, {1: 0, 2: 1}),
    ],
)
def test_assign_items_to_owners_by_size_balances_owners(
    item_sizes: dict[int, int],
    expected_owners: dict[int, int],
) -> None:
    assert (
        _assign_items_to_owners_by_size(
            item_sizes,
            num_owners=2,
        )
        == expected_owners
    )


def test_consolidate_hf_safetensors_ignores_and_logs_mapping_fqns_not_in_checkpoint(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[2:].contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(checkpoint_path)

    with caplog.at_level(logging.INFO):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={
                "weight": 1,
                "linear.weight_scale_inv": 99,
            },
            item_key="model",
        )

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["weight"], full_weight)
    with open(checkpoint_path / "model.safetensors.index.json") as f:
        index = json.load(f)
    assert index["weight_map"] == {"weight": "model-00001-of-00001.safetensors"}
    assert "linear.weight_scale_inv" in caplog.text


def test_consolidate_hf_safetensors_validates_mapping_only_indices(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[2:].contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(checkpoint_path)

    with pytest.raises(ValueError, match="linear.weight_scale_inv"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={
                "weight": 1,
                "linear.weight_scale_inv": 0,
            },
            item_key="model",
        )


def test_consolidate_hf_safetensors_rejects_tensor_missing_from_mapping(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    other = torch.ones(2)
    safetensors_save_file(
        {
            "weight": full_weight[:2].contiguous(),
            "other": other,
        },
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {
            "weight": full_weight[2:].contiguous(),
            "other": other,
        },
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(
        checkpoint_path,
        metadata_by_path={
            ("weight",): _dtensor_metadata(),
            ("other",): _replicated_tensor_metadata(other),
        },
    )

    with pytest.raises(ValueError, match="other"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
        )


def test_consolidate_hf_safetensors_uses_replicated_metadata_for_plain_tensor(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    safetensors_save_file(
        {"plain": torch.ones(2)},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"plain": torch.zeros(2)},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(
        checkpoint_path,
        nested_path=("plain",),
        sharding_metadata=_replicated_tensor_metadata(torch.ones(2)),
    )

    consolidate_hf_safetensors_checkpoint(
        os.fspath(checkpoint_path),
        item_key="model",
    )

    consolidated = safetensors_load_file(
        checkpoint_path / "model-00001-of-00001.safetensors"
    )
    torch.testing.assert_close(consolidated["plain"], torch.ones(2))


def test_consolidate_hf_safetensors_rejects_shape_mismatch_against_metadata(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[2:].reshape(4).contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(checkpoint_path)

    # Rank 1 saved its shard flattened, so the header shape disagrees with the
    # shape the sharding metadata implies even though the byte count matches.
    with pytest.raises(ValueError, match="safetensors shape"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
        )


def test_consolidate_hf_safetensors_rejects_dtype_mismatch_against_metadata(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[2:].to(torch.float16).contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(checkpoint_path)

    # Rank 1 saved half precision, so the header dtype disagrees with the dtype
    # the sharding metadata declares.
    with pytest.raises(ValueError, match="safetensors dtype"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
        )


def test_consolidate_hf_safetensors_rejects_a_listed_rank_without_a_file(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    safetensors_save_file(
        {"weight": torch.arange(8, dtype=torch.float32).reshape(4, 2)},
        checkpoint_path / "model_0.safetensors",
    )
    _write_metadata(
        checkpoint_path,
        rank_to_file_path={0: "model_0.safetensors", 1: None},
        sharding_metadata=_dtensor_metadata(placements=(ReplicateSpec(),)),
    )

    with pytest.raises(
        ValueError,
        match="lists rank 1 as holding 'weight', but it wrote no safetensors file",
    ):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
        )


def test_consolidate_hf_safetensors_validates_all_replicated_sources(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight.reshape(2, 4)},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(
        checkpoint_path,
        sharding_metadata=_dtensor_metadata(placements=(ReplicateSpec(),)),
    )

    with pytest.raises(ValueError, match="safetensors shape"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
        )


def test_consolidate_hf_safetensors_rejects_input_output_path_overlap(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()

    full_weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    safetensors_save_file(
        {"weight": full_weight[:2].contiguous()},
        checkpoint_path / "model-00001-of-00001.safetensors",
    )
    safetensors_save_file(
        {"weight": full_weight[2:].contiguous()},
        checkpoint_path / "model_1.safetensors",
    )
    _write_metadata(
        checkpoint_path,
        rank_to_file_path={
            0: "model-00001-of-00001.safetensors",
            1: "model_1.safetensors",
        },
    )

    with pytest.raises(ValueError, match="must not overwrite"):
        consolidate_hf_safetensors_checkpoint(
            os.fspath(checkpoint_path),
            fqn_to_index_mapping={"weight": 1},
            item_key="model",
        )


def _write_groups_metadata(
    checkpoint_path: Path,
    nested_path_to_groups: dict[
        NestedPath, list[tuple[ShardingMetadata, tuple[int, ...]]]
    ],
    rank_to_file_path: dict[int, str | None],
) -> None:
    metadata = DistributedMetadata(
        metadata={
            "model": DistributedItemMetadata(
                nested_path_to_metadata={
                    path: [
                        GlobalObjectMetadata(sharding_metadata=metadata, ranks=ranks)
                        for metadata, ranks in groups
                    ]
                    for path, groups in nested_path_to_groups.items()
                },
                rank_to_layout_info={
                    rank: _layout(file_path) if file_path is not None else None
                    for rank, file_path in rank_to_file_path.items()
                },
            )
        },
        world_size=len(rank_to_file_path),
    )
    with open(checkpoint_path / "metadata.pkl", "wb") as f:
        pickle.dump(metadata.to_dict(), f)


def _unannotated_metadata(tensor: torch.Tensor) -> UnannotatedTensorShardingMetadata:
    return UnannotatedTensorShardingMetadata(
        global_shape=tuple(tensor.shape), dtype=str(tensor.dtype)
    )


def test_consolidate_hf_safetensors_exports_unannotated_subset_alongside_dtensor(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    weight = torch.arange(8, dtype=torch.float32).reshape(4, 2)
    expert = torch.arange(6, dtype=torch.bfloat16).reshape(3, 2)
    # Ranks 0 and 1 shard the DTensor; only ranks 1 and 2 hold the unannotated
    # tensor, so rank 0's file lacks it and rank 2's file holds nothing else.
    safetensors_save_file(
        {"weight": weight[:2].contiguous()},
        checkpoint_path / "model_0.safetensors",
    )
    safetensors_save_file(
        {"weight": weight[2:].contiguous(), "expert": expert},
        checkpoint_path / "model_1.safetensors",
    )
    safetensors_save_file(
        {"expert": expert},
        checkpoint_path / "model_2.safetensors",
    )
    _write_groups_metadata(
        checkpoint_path,
        {
            ("weight",): [(_dtensor_metadata(), (0, 1))],
            ("expert",): [(_unannotated_metadata(expert), (1, 2))],
        },
        rank_to_file_path={rank: f"model_{rank}.safetensors" for rank in range(3)},
    )

    consolidate_hf_safetensors_checkpoint(
        os.fspath(checkpoint_path),
        fqn_to_index_mapping={"weight": 1, "expert": 1},
    )

    output_file = checkpoint_path / "model-00001-of-00001.safetensors"
    consolidated = safetensors_load_file(output_file)
    torch.testing.assert_close(consolidated["weight"], weight)
    torch.testing.assert_close(consolidated["expert"], expert)
    with open(checkpoint_path / "model.safetensors.index.json") as f:
        index = json.load(f)
    assert index["weight_map"] == {
        "weight": output_file.name,
        "expert": output_file.name,
    }
    assert index["metadata"]["total_size"] == weight.nbytes + expert.nbytes


def test_consolidate_hf_safetensors_validates_every_unannotated_holder(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    expert = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    safetensors_save_file({"expert": expert}, checkpoint_path / "model_0.safetensors")
    safetensors_save_file(
        {"expert": expert.reshape(2, 3)}, checkpoint_path / "model_1.safetensors"
    )
    _write_groups_metadata(
        checkpoint_path,
        {("expert",): [(_unannotated_metadata(expert), (0, 1))]},
        rank_to_file_path={0: "model_0.safetensors", 1: "model_1.safetensors"},
    )

    with pytest.raises(ValueError, match="safetensors shape"):
        consolidate_hf_safetensors_checkpoint(os.fspath(checkpoint_path))


@pytest.mark.parametrize(
    ("groups", "match"),
    [
        pytest.param(
            [
                (_unannotated_metadata(torch.ones(4, 2)), (1,)),
                (_dtensor_metadata(placements=(ReplicateSpec(),)), (0,)),
            ],
            "cannot mix unannotated tensor metadata",
            id="mixed_with_dtensor",
        ),
        pytest.param(
            [
                (_unannotated_metadata(torch.ones(4, 2)), (0,)),
                (_unannotated_metadata(torch.ones(2, 4)), (1,)),
            ],
            "exactly one metadata group",
            id="conflicting_shapes",
        ),
        pytest.param(
            [
                (_unannotated_metadata(torch.ones(4, 2)), (0,)),
                (
                    _unannotated_metadata(torch.ones(4, 2, dtype=torch.float16)),
                    (1,),
                ),
            ],
            "exactly one metadata group",
            id="conflicting_dtypes",
        ),
        pytest.param(
            [(_unannotated_metadata(torch.ones(4, 2)), ())],
            "Missing source ranks for FQN 'weight'",
            id="no_ranks",
        ),
    ],
)
def test_consolidate_hf_safetensors_rejects_invalid_unannotated_groups(
    tmp_path: Path,
    groups: list[tuple[ShardingMetadata, tuple[int, ...]]],
    match: str,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    for rank in range(2):
        safetensors_save_file(
            {"weight": torch.ones(4, 2)},
            checkpoint_path / f"model_{rank}.safetensors",
        )
    _write_groups_metadata(
        checkpoint_path,
        {("weight",): groups},
        rank_to_file_path={0: "model_0.safetensors", 1: "model_1.safetensors"},
    )

    with pytest.raises(ValueError, match=match):
        consolidate_hf_safetensors_checkpoint(os.fspath(checkpoint_path))
    assert not (checkpoint_path / "model.safetensors.index.json").exists()


def test_consolidate_hf_safetensors_rejects_checkpointable_chunk_past_written_shape(
    tmp_path: Path,
) -> None:
    checkpoint_path = tmp_path / "checkpoint"
    checkpoint_path.mkdir()
    annotated = torch.ones(4, 16)
    annotated.global_shape = (4, 16)
    annotated.global_offsets = ((0, 0),)
    annotated.local_offsets = ((0, 0),)
    annotated.local_sizes = ((4, 16),)
    sharding = CheckpointableTensorResharder().extract_sharding_metadata(
        "model", {"weight": annotated}
    )[("weight",)]
    # Written tensor is smaller than the chunk's local_size (4, 16).
    safetensors_save_file(
        {"weight": torch.ones(1, 16)}, checkpoint_path / "model_0.safetensors"
    )
    _write_groups_metadata(
        checkpoint_path,
        {("weight",): [(sharding, (0,))]},
        rank_to_file_path={0: "model_0.safetensors"},
    )

    with pytest.raises(
        ValueError,
        match=r"safetensors shape \(1, 16\) cannot hold its chunks, which extend to \(4, 16\)",
    ):
        consolidate_hf_safetensors_checkpoint(os.fspath(checkpoint_path))
