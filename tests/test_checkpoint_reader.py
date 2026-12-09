# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import os
import pickle
import shutil
import tempfile
import unittest.mock as mock
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
import torch
from torch.testing._internal.common_utils import run_tests, TestCase
from torch_checkpointing.checkpoint_base import (
    CheckpointBase,
    CheckpointInfo,
    CheckpointItem,
)
from torch_checkpointing.checkpoint_layout import (
    JsonSerialization,
    LayoutInfo,
    TorchSerialization,
)
from torch_checkpointing.checkpoint_reader import (
    CheckpointReader,
)
from torch_checkpointing.checkpointable_tensor_metadata import (
    CheckpointableTensorShardingMetadata,
)
from torch_checkpointing.checkpointable_tensor_resharder import (
    CheckpointableTensorResharder,
)
from torch_checkpointing.default_load_plan_executor import DefaultLoadPlanExecutor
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
    ShardSpec,
)
from torch_checkpointing.load_plan_executor import (
    LoadExecutionContext,
    LoadPlanExecutor,
)
from torch_checkpointing.metadata_serialization import METADATA_FILE_NAME
from torch_checkpointing.resharding import Resharder, ReshardingInfo
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig
from torch_checkpointing.types import NestedPath, RankInfo, STATE_DICT


def _replicated_sharding(value: torch.Tensor) -> DTensorShardingMetadata:
    """``value`` as a DTensor replicated over a one-rank CPU mesh."""
    return DTensorShardingMetadata(
        global_shape=tuple(value.shape),
        dtype=str(value.dtype),
        stride=tuple(value.stride()),
        mesh_spec=DeviceMeshSpec(device_type="cpu", mesh_shape=(1,), mesh_data=(0,)),
        placements=(ReplicateSpec(),),
    )


def _read_wrapper(
    reader: CheckpointReader,
    path: str,
    checkpoint: CheckpointBase,
    map_location: Any = None,
) -> tuple[STATE_DICT, list[str]]:
    """
    Helper function to call CheckpointReader.read().

    This extracts CheckpointInfo from the checkpoint and calls the read() API.
    """
    items = checkpoint.get_items()
    checkpoint_info = CheckpointInfo(checkpoint_items=items)

    return reader.read(
        path=path,
        checkpoint_info=checkpoint_info.for_reads(),
        map_location=map_location,
    )


class NoOpResharder(Resharder):
    """A no-op resharder that never reshards but forces normal code path.

    When configured on checkpoint items, this resharder ensures that the
    CheckpointReader goes through the normal path (with metadata loading)
    rather than the direct full-file read path.
    """

    def __init__(self, skip_resharding: bool = False):
        self._skip_resharding = skip_resharding

    @property
    def skip_resharding(self) -> bool:
        return self._skip_resharding

    def extract_sharding_metadata(
        self, item_key: str, item_value: Any
    ) -> dict[NestedPath, ShardingMetadata]:
        """Extract metadata - returns empty dict since no-op."""
        return {}

    def generate_load_plans(
        self, item_key, target, target_metadata, source_metadata
    ) -> ReshardingInfo:
        # No-op: never actually loads anything
        return ReshardingInfo(nested_path_to_load_plans={}, non_reshardable_paths=[])

    def should_reshard(self, source_metadata, target_metadata):
        return False  # Never actually reshard


class _SkippingResharder(NoOpResharder):
    """Skips resharding, and fails the test if asked whether to reshard."""

    def __init__(self) -> None:
        super().__init__(skip_resharding=True)

    def should_reshard(self, source_metadata, target_metadata):
        raise AssertionError("should_reshard must not run when skip_resharding")


class _RecordingExecutor(LoadPlanExecutor):
    """Records the items of each batch, then loads them with the default executor."""

    def __init__(self) -> None:
        self.batches: list[tuple[list[str], LoadExecutionContext]] = []

    def execute(
        self,
        items: Mapping[str, ReshardingInfo],
        context: LoadExecutionContext,
    ) -> None:
        self.batches.append((list(items), context))
        DefaultLoadPlanExecutor().execute(items, context)


@dataclass
class _WrappedLeaf:
    """A target leaf from another annotation system, wrapping its local tensor."""

    local: torch.Tensor


class _WrappedLeafResharder(DefaultResharder):
    def resolve_targets(
        self, item_key: str, target: Any
    ) -> dict[NestedPath, torch.Tensor]:
        return {(name,): leaf.local for name, leaf in target.items()}


class SimpleCheckpoint(CheckpointBase):
    """Simple checkpoint wrapper for testing that wraps a state dict."""

    def __init__(
        self,
        state_dict,
        layout_info_mappings=None,
        use_resharder=True,
        skip_resharding: bool = False,
    ):
        self._state_dict = state_dict
        self._layout_info_mappings = layout_info_mappings
        self._use_resharder = use_resharder
        self._skip_resharding = skip_resharding

    def get_items(self) -> dict[str, CheckpointItem]:
        """Return a dict of CheckpointItem objects representing the checkpoint."""
        items = {}
        for key, value in self._state_dict.items():
            layout = None
            if self._layout_info_mappings is not None:
                layout = self._layout_info_mappings.get(key)
            resharder = None
            if self._use_resharder:
                resharder = NoOpResharder(skip_resharding=self._skip_resharding)
            items[key] = CheckpointItem(
                value=value,
                layout=layout,
                resharder=resharder,
            )
        return items

    def load_state_dict(self, state_dict: STATE_DICT) -> None:
        """Load the state from a loaded state dictionary into this checkpoint object."""
        self._state_dict.update(state_dict)

    @classmethod
    def from_dict(cls, state_dict):
        """Create a SimpleCheckpoint from a state dictionary."""
        return cls(state_dict)


class TestCheckpointReader(TestCase):
    def setUp(self):
        # Create a temporary directory for test checkpoints
        self.temp_dir = tempfile.mkdtemp()

        # Create test objects
        self.rank_info = RankInfo(
            global_rank=0,
            global_world_size=1,
            role_rank=0,
            role_world_size=1,
        )

        # Create the checkpoint reader
        self.reader = CheckpointReader(
            rank_info=self.rank_info,
            storage_config=LocalFileSystemStorageConfig(),
        )

        # Create a test state dictionary
        self.state_dict = {
            "model": {
                "weight": torch.randn(10, 5),
                "bias": torch.randn(5),
                "test_list": [torch.randn(2), torch.randn(2)],
            },
            "optimizer": {
                "param_groups": [
                    {"lr": 0.01, "test_list": [torch.randn(2), torch.randn(2)]}
                ]
            },
            "epoch": 5,
            "step": 1000,
        }

        # Create a test checkpoint file
        self.checkpoint_path = os.path.join(self.temp_dir, "checkpoint")
        os.makedirs(self.checkpoint_path, exist_ok=True)
        checkpoint_file = os.path.join(
            self.checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"
        )
        torch.save(self.state_dict, checkpoint_file)

    def move_tensors_to_device(self, state_dict: Any, device: str) -> Any:
        """
        Recursively move all tensors in a nested dictionary to CUDA.

        Args:
            state_dict (dict): A dictionary potentially containing nested dictionaries and tensors.

        Returns:
            dict: A new dictionary with all tensors moved to CUDA.
        """
        if isinstance(state_dict, dict):
            return {
                key: self.move_tensors_to_device(value, device)
                for key, value in state_dict.items()
            }
        elif isinstance(state_dict, list):
            return [self.move_tensors_to_device(item, device) for item in state_dict]
        elif isinstance(state_dict, torch.Tensor):
            return state_dict.cuda() if device == "cpu" else state_dict.cpu()
        else:
            return state_dict

    def deep_compare(self, obj1: Any, obj2: Any) -> bool:
        if isinstance(obj1, dict) and isinstance(obj2, dict):
            if obj1.keys() != obj2.keys():
                return False
            return all(self.deep_compare(obj1[key], obj2[key]) for key in obj1)
        elif isinstance(obj1, (list, tuple)) and isinstance(obj2, (list, tuple)):
            if len(obj1) != len(obj2):
                return False
            return all(
                self.deep_compare(item1, item2) for item1, item2 in zip(obj1, obj2)
            )
        elif isinstance(obj1, torch.Tensor) and isinstance(obj2, torch.Tensor):
            return torch.equal(obj1, obj2)
        else:
            return obj1 == obj2

    def tearDown(self):
        # Clean up the temporary directory
        shutil.rmtree(self.temp_dir)

    def test_read_checkpoint(self):
        """Test that read correctly reads a checkpoint file."""

        # Create a template checkpoint with layout for all keys
        template_state_dict = {k: None for k in self.state_dict.keys()}
        template_checkpoint = SimpleCheckpoint({"checkpoint": template_state_dict})

        # Call read
        read_state_dict, missing_keys = _read_wrapper(
            self.reader, self.checkpoint_path, template_checkpoint
        )
        read_state_dict = read_state_dict["checkpoint"]
        self.assertEqual(missing_keys, [])

        # Verify that the read state dictionary contains the expected values
        self.assertIn("model", read_state_dict)
        self.assertIn("optimizer", read_state_dict)
        self.assertTrue(self.deep_compare(read_state_dict, self.state_dict))

        # No hooks to verify since we removed them

    def test_read_with_map_location(self):
        """Test that read correctly uses the map_location parameter."""
        # Call read with map_location='cpu'
        map_location = "cuda" if torch.cuda.is_available() else "cpu"
        template_state_dict = {k: None for k in self.state_dict.keys()}
        template_checkpoint = SimpleCheckpoint({"checkpoint": template_state_dict})
        read_state_dict, _ = _read_wrapper(
            self.reader,
            self.checkpoint_path,
            template_checkpoint,
            map_location=map_location,
        )
        read_state_dict = read_state_dict["checkpoint"]

        # Verify that the read state dictionary contains the expected values
        self.assertIn("model", read_state_dict)
        self.assertIn("optimizer", read_state_dict)
        self.assertEqual(read_state_dict["epoch"], 5)
        self.assertEqual(read_state_dict["step"], 1000)
        self.assertEqual(read_state_dict["model"]["weight"].device.type, map_location)

    def test_read_nonexistent_checkpoint(self):
        """Test that read raises FileNotFoundError for a nonexistent checkpoint."""
        # Set up a path to a nonexistent checkpoint
        nonexistent_path = os.path.join(self.temp_dir, "nonexistent_checkpoint")

        # Call read and expect a FileNotFoundError
        template_state_dict = {k: None for k in self.state_dict.keys()}
        template_checkpoint = SimpleCheckpoint({"checkpoint": template_state_dict})
        with pytest.raises(FileNotFoundError):
            _read_wrapper(self.reader, nonexistent_path, template_checkpoint)

    def test_partial_read(self):
        """Test that read with state_dict correctly loads only the requested keys."""
        # Create a partial state dictionary with only some keys
        partial_state_dict = {}
        partial_state_dict["optimizer"] = None
        partial_state_dict["model"] = {"weight": torch.randn(10, 5)}
        partial_state_dict["epoch"] = None
        # Create layout for partial read
        layout_info = {
            "checkpoint": LayoutInfo(
                file_path=f"checkpoint_{self.rank_info.global_rank}.pt",
                serialization_format=TorchSerialization(),
            )
        }
        partial_checkpoint = SimpleCheckpoint(
            {"checkpoint": partial_state_dict}, layout_info_mappings=layout_info
        )
        # Call read with state_dict
        updated_state_dict, missing = _read_wrapper(
            self.reader,
            self.checkpoint_path,
            partial_checkpoint,
        )
        updated_state_dict = updated_state_dict["checkpoint"]

        # Verify that the updated state dictionary contains values from both dictionaries
        self.assertIn("model", updated_state_dict)
        self.assertIn("epoch", updated_state_dict)
        self.assertTrue(
            torch.equal(
                updated_state_dict["model"]["weight"],
                self.state_dict["model"]["weight"],
            )
        )

        self.assertTrue(
            self.deep_compare(
                updated_state_dict["optimizer"],
                self.state_dict["optimizer"],
            )
        )
        self.assertEqual(updated_state_dict["epoch"], 5)  # From checkpoint

        self.assertNotIn("bias", updated_state_dict["model"])
        self.assertNotIn("step", updated_state_dict)

    def test_partial_read_missing_keys(self):
        """Test that partial_read correctly reports missing keys."""
        # Create a partial state dictionary with keys that don't exist in the checkpoint
        partial_state_dict = {
            "model": None,
            "nonexistent_key": None,  # This key doesn't exist in the checkpoint
            "another_missing_key": {"nested": None},  # This key also doesn't exist
        }

        # Create layout for partial read
        # use_resharder=True (default) ensures we go through normal path with missing key tracking
        partial_checkpoint = SimpleCheckpoint({"checkpoint": partial_state_dict})

        # Call read with state_dict
        _, missing_keys = _read_wrapper(
            self.reader,
            self.checkpoint_path,
            partial_checkpoint,
        )

        # Verify that missing keys are correctly reported
        self.assertIn("checkpoint::nonexistent_key", missing_keys)
        self.assertIn("checkpoint::another_missing_key", missing_keys)

        # Verify that keys that exist in the checkpoint are not in missing_keys
        self.assertNotIn("checkpoint::model", missing_keys)

    def test_read_different_dtypes(self):
        """Test that read correctly handles different tensor dtypes."""
        # Create a state dictionary with tensors of different dtypes
        dtype_state_dict = {
            "float32": torch.randn(10, 10, dtype=torch.float32),
            "float64": torch.randn(10, 10, dtype=torch.float64),
            "int32": torch.randint(-100, 100, (10, 10), dtype=torch.int32),
            "int64": torch.randint(-100, 100, (10, 10), dtype=torch.int64),
            "bool": torch.randint(0, 2, (10, 10), dtype=torch.bool),
        }

        # Save the state dictionary
        dtype_checkpoint_path = os.path.join(self.temp_dir, "dtype_checkpoint")
        os.makedirs(dtype_checkpoint_path, exist_ok=True)
        checkpoint_file = os.path.join(
            dtype_checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"
        )
        torch.save(dtype_state_dict, checkpoint_file)

        # Create a partial state dictionary requesting tensors of each dtype
        partial_state_dict = {
            "float32": torch.randn(10, 10, dtype=torch.float32),
            "float64": None,
            "int32": None,
            "int64": None,
            "bool": None,
        }

        partial_checkpoint = SimpleCheckpoint({"checkpoint": partial_state_dict})

        # Load the partial state dictionary
        updated_state_dict, _ = _read_wrapper(
            self.reader,
            os.path.dirname(checkpoint_file),
            partial_checkpoint,
        )
        updated_state_dict = updated_state_dict["checkpoint"]

        # Verify that tensors of each dtype were loaded correctly
        for key in dtype_state_dict:
            self.assertIn(key, updated_state_dict)
            self.assertEqual(updated_state_dict[key].dtype, dtype_state_dict[key].dtype)
            self.assertTrue(
                torch.allclose(updated_state_dict[key], dtype_state_dict[key])
            )

    def test_read_with_simple_layout(self):
        """Test reading checkpoint with simple layout."""
        # Create test data that will be stored according to layout
        test_data = {
            "model": torch.nn.Linear(10, 5).state_dict(),
            "optimizer": {"param_groups": [{"lr": 0.01}]},
            "epoch": "5",
            "step": "1000",
        }

        # Create checkpoint files in the expected format
        layout_checkpoint_path = os.path.join(self.temp_dir, "layout_checkpoint")
        os.makedirs(layout_checkpoint_path, exist_ok=True)

        # Create the individual files in format
        model_file = os.path.join(
            layout_checkpoint_path, f"model_{self.rank_info.global_rank}.pt"
        )
        optimizer_file = os.path.join(
            layout_checkpoint_path, f"optimizer_{self.rank_info.global_rank}.pt"
        )
        epoch_file = os.path.join(
            layout_checkpoint_path, f"epoch_{self.rank_info.global_rank}.json"
        )
        step_file = os.path.join(
            layout_checkpoint_path, f"step_{self.rank_info.global_rank}.json"
        )

        torch.save(test_data["model"], model_file)
        torch.save(test_data["optimizer"], optimizer_file)
        with open(epoch_file, "w") as f:
            json.dump(test_data["epoch"], f)
        with open(step_file, "w") as f:
            json.dump(test_data["step"], f)

        # Create reader
        reader = CheckpointReader(
            rank_info=self.rank_info,
            storage_config=LocalFileSystemStorageConfig(),
        )

        # Create layout info for the checkpoint
        layout_info = {
            "model": LayoutInfo(
                file_path=f"model_{self.rank_info.global_rank}.pt",
                serialization_format=TorchSerialization(),
            ),
            "optimizer": LayoutInfo(
                file_path=f"optimizer_{self.rank_info.global_rank}.pt",
                serialization_format=TorchSerialization(),
            ),
            "epoch": LayoutInfo(
                file_path=f"epoch_{self.rank_info.global_rank}.json",
                serialization_format=JsonSerialization(str),
            ),
            "step": LayoutInfo(
                file_path=f"step_{self.rank_info.global_rank}.json",
                serialization_format=JsonSerialization(str),
            ),
        }
        template_state_dict = {k: None for k in test_data.keys()}
        template_checkpoint = SimpleCheckpoint(
            template_state_dict, layout_info_mappings=layout_info
        )

        # Read the entire checkpoint
        loaded_state_dict, missing_keys = _read_wrapper(
            reader, layout_checkpoint_path, template_checkpoint
        )

        # Verify no missing keys
        self.assertEqual(missing_keys, [])

        # Verify all expected keys are present
        self.assertIn("model", loaded_state_dict)
        self.assertIn("optimizer", loaded_state_dict)
        self.assertIn("epoch", loaded_state_dict)
        self.assertIn("step", loaded_state_dict)

        # Verify content
        self.assertEqual(loaded_state_dict["optimizer"]["param_groups"][0]["lr"], 0.01)

    def test_resharded_read_prefers_source_metadata_layout(self):
        checkpoint_path = os.path.join(self.temp_dir, "metadata_layout")
        os.makedirs(checkpoint_path)
        source_value = torch.arange(8, dtype=torch.float32)
        configured_value = torch.full_like(source_value, -1)
        source_layout = LayoutInfo(
            file_path="source_from_metadata.pt",
            serialization_format=TorchSerialization(),
        )
        configured_layout = LayoutInfo(
            file_path="configured_target_path.pt",
            serialization_format=TorchSerialization(),
        )
        torch.save(
            {"weight": source_value},
            os.path.join(checkpoint_path, source_layout.file_path),
        )
        torch.save(
            {"weight": configured_value},
            os.path.join(checkpoint_path, configured_layout.file_path),
        )

        resharder = DefaultResharder()
        source_sharding = DTensorShardingMetadata(
            global_shape=(8,),
            dtype="torch.float32",
            stride=(1,),
            mesh_spec=DeviceMeshSpec(
                device_type="cpu",
                mesh_shape=(2,),
                mesh_data=(0, 1),
            ),
            placements=(ReplicateSpec(),),
        )
        target_sharding = replace(
            source_sharding,
            mesh_spec=DeviceMeshSpec(
                device_type="cpu",
                mesh_shape=(1,),
                mesh_data=(0,),
            ),
            placements=(ShardSpec(0),),
        )
        source_distributed_metadata = DistributedMetadata(
            metadata={
                "model": DistributedItemMetadata(
                    nested_path_to_metadata={
                        ("weight",): [
                            GlobalObjectMetadata(
                                sharding_metadata=source_sharding,
                                ranks=(0, 1),
                            )
                        ]
                    },
                    rank_to_layout_info={
                        0: source_layout,
                        1: LayoutInfo(
                            file_path="missing_unselected_replica.pt",
                            serialization_format=TorchSerialization(),
                        ),
                    },
                )
            },
            world_size=2,
        )
        with open(os.path.join(checkpoint_path, METADATA_FILE_NAME), "wb") as stream:
            pickle.dump(source_distributed_metadata.to_dict(), stream)

        target = torch.empty_like(source_value)
        checkpoint_info = CheckpointInfo(
            checkpoint_items={
                "model": CheckpointItem(
                    value={"weight": target},
                    layout=configured_layout,
                    resharder=resharder,
                )
            }
        ).for_reads({"model": {("weight",): target_sharding}})

        loaded, missing = self.reader.read(checkpoint_path, checkpoint_info)

        torch.testing.assert_close(loaded["model"]["weight"], source_value)
        self.assertEqual(missing, [])

    def test_resharding_requires_source_metadata(self):
        checkpoint_path = os.path.join(self.temp_dir, "missing_source_metadata")
        os.makedirs(checkpoint_path)
        resharder = NoOpResharder()
        checkpoint_info = CheckpointInfo(
            checkpoint_items={
                "model": CheckpointItem(
                    value={"weight": torch.zeros(1)},
                    resharder=resharder,
                )
            }
        ).for_reads()

        with (
            mock.patch.object(resharder, "should_reshard", return_value=True),
            pytest.raises(
                AssertionError,
                match="Missing source metadata for checkpoint item 'model'",
            ),
        ):
            self.reader.read(checkpoint_path, checkpoint_info)

    def test_missing_default_resharder_source_fails_during_resharded_read(self):
        checkpoint_path = os.path.join(self.temp_dir, "missing_reshard_source")
        os.makedirs(checkpoint_path)
        torch.save({"step": 9}, os.path.join(checkpoint_path, "epoch_0.pt"))

        source_value = torch.arange(8, dtype=torch.float32)
        resharder = DefaultResharder()
        source_sharding = _replicated_sharding(source_value)
        target_sharding = replace(source_sharding, placements=(ShardSpec(0),))
        source_distributed_metadata = DistributedMetadata(
            metadata={
                "model": DistributedItemMetadata(
                    nested_path_to_metadata={
                        ("weight",): [
                            GlobalObjectMetadata(
                                sharding_metadata=source_sharding,
                                ranks=(0,),
                            )
                        ]
                    },
                    rank_to_layout_info={
                        0: LayoutInfo(
                            "missing_model.pt",
                            TorchSerialization(),
                        )
                    },
                )
            },
            world_size=1,
        )
        with open(os.path.join(checkpoint_path, METADATA_FILE_NAME), "wb") as stream:
            pickle.dump(source_distributed_metadata.to_dict(), stream)

        direct_target = {"step": 0}
        model_target = {"weight": torch.zeros_like(source_value)}
        checkpoint_info = CheckpointInfo(
            checkpoint_items={
                "epoch": CheckpointItem(value=direct_target),
                "model": CheckpointItem(
                    value=model_target,
                    resharder=resharder,
                ),
            }
        ).for_reads({"model": {("weight",): target_sharding}})

        with pytest.raises(
            (FileNotFoundError, RuntimeError),
            match="missing_model.pt",
        ):
            self.reader.read(checkpoint_path, checkpoint_info)

        # Metadata-owned paths are not probed during source resolution, so the
        # direct item can be loaded before the missing resharded source is read.
        self.assertEqual(direct_target, {"step": 9})
        torch.testing.assert_close(
            model_target["weight"],
            torch.zeros_like(source_value),
        )

    def test_direct_read_prefers_configured_layout_path(self):
        checkpoint_path = os.path.join(self.temp_dir, "configured_layout")
        os.makedirs(checkpoint_path)
        configured_layout = LayoutInfo(
            file_path="custom_model.pt",
            serialization_format=TorchSerialization(),
        )
        configured_value = {"source": "configured"}
        torch.save(configured_value, os.path.join(checkpoint_path, "custom_model.pt"))
        torch.save(
            {"source": "default"},
            os.path.join(checkpoint_path, "model_0.pt"),
        )

        checkpoint_info = CheckpointInfo(
            checkpoint_items={
                "model": CheckpointItem(
                    value=None,
                    layout=configured_layout,
                    resharder=None,
                )
            }
        )

        with (
            mock.patch.object(
                self.reader._storage,
                "ls",
                side_effect=AssertionError("direct reads must not call storage.ls()"),
            ),
            mock.patch.object(
                self.reader._storage,
                "glob",
                side_effect=AssertionError("direct reads must not call storage.glob()"),
            ),
        ):
            loaded, missing = self.reader.read(checkpoint_path, checkpoint_info)

        self.assertEqual(loaded, {"model": configured_value})
        self.assertEqual(missing, [])

    def test_direct_read_uses_default_torch_path_for_loading_rank(self):
        checkpoint_path = os.path.join(self.temp_dir, "default_layout")
        os.makedirs(checkpoint_path)
        loading_rank = 3
        expected = {"source": "rank_3"}
        torch.save(expected, os.path.join(checkpoint_path, "model_3.pt"))
        torch.save(
            {"source": "wrong_rank"},
            os.path.join(checkpoint_path, "model_0.pt"),
        )
        reader = CheckpointReader(
            rank_info=RankInfo(
                global_rank=loading_rank,
                global_world_size=4,
                role_rank=loading_rank,
                role_world_size=4,
            ),
            storage_config=LocalFileSystemStorageConfig(),
        )
        checkpoint_info = CheckpointInfo(
            checkpoint_items={"model": CheckpointItem(resharder=None)}
        )

        with (
            mock.patch.object(
                reader._storage,
                "ls",
                side_effect=AssertionError("direct reads must not call storage.ls()"),
            ),
            mock.patch.object(
                reader._storage,
                "glob",
                side_effect=AssertionError("direct reads must not call storage.glob()"),
            ),
        ):
            loaded, missing = reader.read(checkpoint_path, checkpoint_info)

        self.assertEqual(loaded, {"model": expected})
        self.assertEqual(missing, [])

    def test_recorded_layout_wins_over_a_configured_one(self):
        configured = LayoutInfo("configured_model.pt", TorchSerialization())
        recorded = LayoutInfo("recorded_model.pt", TorchSerialization())
        source_metadata = {
            "model": DistributedItemMetadata(
                nested_path_to_metadata={},
                rank_to_layout_info={0: recorded},
            )
        }

        resolved = self.reader._resolve_layouts_without_resharding(
            CheckpointInfo(
                checkpoint_items={"model": CheckpointItem(layout=configured)}
            ),
            source_metadata,
            requested_rank=0,
        )

        self.assertEqual(resolved, {"model": recorded})

    def test_configured_layout_is_used_when_metadata_omits_the_rank(self):
        configured = LayoutInfo("configured_model.pt", TorchSerialization())
        source_metadata = {
            "model": DistributedItemMetadata(
                nested_path_to_metadata={},
                rank_to_layout_info={1: LayoutInfo("model_1.pt", TorchSerialization())},
            )
        }

        resolved = self.reader._resolve_layouts_without_resharding(
            CheckpointInfo(
                checkpoint_items={"model": CheckpointItem(layout=configured)}
            ),
            source_metadata,
            requested_rank=0,
        )

        self.assertEqual(resolved, {"model": configured})

    def test_metadata_source_layout_is_used_without_a_storage_probe(self):
        source_layout = LayoutInfo("missing_model.pt", TorchSerialization())
        source_metadata = {
            "model": DistributedItemMetadata(
                nested_path_to_metadata={},
                rank_to_layout_info={0: source_layout},
            )
        }
        checkpoint_info = CheckpointInfo(
            checkpoint_items={"model": CheckpointItem(value=None)}
        )

        with (
            mock.patch.object(
                self.reader._storage,
                "exists",
                side_effect=AssertionError("metadata-owned paths must not be probed"),
            ),
            mock.patch.object(
                self.reader._storage,
                "getsize",
                side_effect=AssertionError("metadata-owned paths must not be probed"),
            ),
        ):
            resolved = self.reader._resolve_layouts_without_resharding(
                checkpoint_info,
                source_metadata,
                requested_rank=0,
            )

        self.assertEqual(resolved, {"model": source_layout})

    def test_direct_read_fails_on_a_missing_configured_path(self):
        """A declared path that is absent fails naming itself.

        Conventional files for the same item sit next to it here; falling back
        to one of those would silently load something the caller did not ask
        for.
        """
        checkpoint_path = os.path.join(self.temp_dir, "missing_configured_layout")
        os.makedirs(checkpoint_path)
        torch.save(
            {"source": "default_torch"},
            os.path.join(checkpoint_path, "model_0.pt"),
        )
        with open(os.path.join(checkpoint_path, "model_0.json"), "w") as stream:
            json.dump({"source": "default_json"}, stream)
        configured_layout = LayoutInfo(
            file_path="missing_custom_model.pt",
            serialization_format=TorchSerialization(),
        )
        checkpoint_info = CheckpointInfo(
            checkpoint_items={
                "model": CheckpointItem(
                    value=None,
                    layout=configured_layout,
                    resharder=None,
                )
            }
        )

        with (
            mock.patch.object(
                self.reader._storage,
                "ls",
                side_effect=AssertionError("direct reads must not call storage.ls()"),
            ),
            mock.patch.object(
                self.reader._storage,
                "glob",
                side_effect=AssertionError("direct reads must not call storage.glob()"),
            ),
        ):
            with pytest.raises(FileNotFoundError) as context:
                self.reader.read(checkpoint_path, checkpoint_info)

        self.assertIn("missing_custom_model.pt", str(context.value))

    def test_layout_without_resharding_defaults_to_torch_without_probing(self):
        with mock.patch.object(
            self.reader._storage,
            "exists",
            side_effect=AssertionError("layout resolution must not probe storage"),
        ):
            resolved = self.reader._resolve_layouts_without_resharding(
                CheckpointInfo(checkpoint_items={"model": CheckpointItem()}),
                {},
                requested_rank=0,
            )

        self.assertEqual(
            resolved["model"],
            LayoutInfo("model_0.pt", TorchSerialization()),
        )

    def test_direct_read_does_not_guess_other_payload_formats(self):
        """A file in another payload format needs a layout or metadata."""
        checkpoint_path = os.path.join(self.temp_dir, "undeclared_json")
        os.makedirs(checkpoint_path)
        with open(os.path.join(checkpoint_path, "epoch_0.json"), "w") as stream:
            json.dump({"epoch": 1}, stream)

        with pytest.raises(FileNotFoundError, match="'epoch'"):
            self.reader.read(
                checkpoint_path,
                CheckpointInfo(checkpoint_items={"epoch": CheckpointItem()}),
            )

    def test_direct_read_layouts_default_items_missing_from_metadata(self):
        source_layout = LayoutInfo("model_from_metadata.pt", TorchSerialization())
        source_metadata = {
            "model": DistributedItemMetadata(
                nested_path_to_metadata={},
                rank_to_layout_info={0: source_layout},
            )
        }

        resolved = self.reader._resolve_layouts_without_resharding(
            CheckpointInfo(
                checkpoint_items={
                    "model": CheckpointItem(),
                    "epoch": CheckpointItem(),
                }
            ),
            source_metadata,
            requested_rank=0,
        )

        self.assertEqual(resolved["model"].file_path, "model_from_metadata.pt")
        self.assertEqual(resolved["epoch"].file_path, "epoch_0.pt")
        self.assertIsInstance(
            resolved["epoch"].serialization_format,
            TorchSerialization,
        )

    def test_read_partial_with_layout(self):
        """Test partial reading checkpoint with layout."""
        # Create test data that will be stored according to layout
        test_data = {
            "model": torch.nn.Linear(10, 5).state_dict(),
            "optimizer": {"param_groups": [{"lr": 0.01}]},
            "epoch": "5",
            "step": "1000",
        }

        # Create checkpoint files in the expected format
        layout_checkpoint_path = os.path.join(
            self.temp_dir, "partial_layout_checkpoint"
        )
        os.makedirs(layout_checkpoint_path, exist_ok=True)

        # Create the individual files
        model_file = os.path.join(
            layout_checkpoint_path, f"model_{self.rank_info.global_rank}.pt"
        )
        optimizer_file = os.path.join(
            layout_checkpoint_path, f"optimizer_{self.rank_info.global_rank}.pt"
        )
        epoch_file = os.path.join(
            layout_checkpoint_path, f"epoch_{self.rank_info.global_rank}.json"
        )
        step_file = os.path.join(
            layout_checkpoint_path, f"step_{self.rank_info.global_rank}.json"
        )

        torch.save(test_data["model"], model_file)
        torch.save(test_data["optimizer"], optimizer_file)
        with open(epoch_file, "w") as f:
            json.dump(test_data["epoch"], f)
        with open(step_file, "w") as f:
            json.dump(test_data["step"], f)

        # Create reader
        reader = CheckpointReader(
            rank_info=self.rank_info,
            storage_config=LocalFileSystemStorageConfig(),
        )

        # Create partial state dict - only request model and epoch
        partial_state_dict = {
            "model": torch.nn.Linear(10, 5).state_dict(),
            "epoch": None,
        }

        # Create layout info for partial read
        layout_info = {
            "model": LayoutInfo(
                file_path=f"model_{self.rank_info.global_rank}.pt",
                serialization_format=TorchSerialization(),
            ),
            "epoch": LayoutInfo(
                file_path=f"epoch_{self.rank_info.global_rank}.json",
                serialization_format=JsonSerialization(str),
            ),
        }
        partial_checkpoint = SimpleCheckpoint(
            partial_state_dict, layout_info_mappings=layout_info
        )

        # Read partially
        loaded_state_dict, missing_keys = _read_wrapper(
            reader, layout_checkpoint_path, partial_checkpoint
        )

        # Verify content - should only have model and epoch
        self.assertIn("model", loaded_state_dict)
        self.assertIn("epoch", loaded_state_dict)
        # Should not have optimizer or step since not requested
        self.assertNotIn("optimizer", loaded_state_dict)
        self.assertNotIn("step", loaded_state_dict)

        # Verify no missing keys for requested items
        self.assertEqual(missing_keys, [])

    def test_read_empty_tensor(self):
        """Test that read correctly handles tensors with 0 elements (tensor_len == 0)."""
        # Create a state dictionary with empty tensors
        empty_tensor_state_dict = {
            "empty_tensor": torch.empty(0),
            "empty_2d": torch.empty(0, 5),
            "empty_3d": torch.empty(2, 0, 3),
            "normal_tensor": torch.randn(3, 3),
        }

        # Save the state dictionary
        empty_checkpoint_path = os.path.join(self.temp_dir, "empty_checkpoint")
        os.makedirs(empty_checkpoint_path, exist_ok=True)
        checkpoint_file = os.path.join(
            empty_checkpoint_path, f"checkpoint_{self.rank_info.global_rank}.pt"
        )
        torch.save(empty_tensor_state_dict, checkpoint_file)

        # Create a partial state dictionary requesting the empty tensors
        partial_state_dict = {
            "empty_tensor": None,
            "empty_2d": None,
            "empty_3d": None,
            "normal_tensor": None,
        }

        # Load the partial state dictionary
        partial_checkpoint = SimpleCheckpoint({"checkpoint": partial_state_dict})
        updated_state_dict, missing_keys = _read_wrapper(
            self.reader,
            os.path.dirname(checkpoint_file),
            partial_checkpoint,
        )
        updated_state_dict = updated_state_dict["checkpoint"]

        for key, value in empty_tensor_state_dict.items():
            self.assertIn(key, updated_state_dict)
            self.assertTrue(torch.allclose(value, updated_state_dict[key]))
            self.assertEqual(value.numel(), updated_state_dict[key].numel())
            self.assertEqual(value.shape, updated_state_dict[key].shape)

    def test_read_without_resharders_skips_metadata_when_source_file_resolves(self):
        """A resolvable direct source does not require distributed metadata."""
        with open(
            os.path.join(self.checkpoint_path, METADATA_FILE_NAME), "wb"
        ) as stream:
            stream.write(b"not valid pickle data")

        # Create a template checkpoint with layout for all keys but NO resharders
        template_state_dict = dict.fromkeys(self.state_dict.keys(), None)
        template_checkpoint = SimpleCheckpoint(
            {"checkpoint": template_state_dict}, use_resharder=False
        )

        # Get checkpoint info - SimpleCheckpoint doesn't configure resharders
        items = template_checkpoint.get_items()
        checkpoint_info = CheckpointInfo(checkpoint_items=items)

        # Verify no resharders are configured
        for item in checkpoint_info.checkpoint_items.values():
            self.assertIsNone(item.resharder)

        # Call read - should skip metadata loading and use direct file reads
        read_state_dict, missing_keys = self.reader.read(
            path=self.checkpoint_path,
            checkpoint_info=checkpoint_info,
        )
        read_state_dict = read_state_dict["checkpoint"]

        # Verify no missing keys
        self.assertEqual(missing_keys, [])

        # Verify that the read state dictionary contains the expected values
        self.assertIn("model", read_state_dict)
        self.assertIn("optimizer", read_state_dict)
        self.assertIn("epoch", read_state_dict)
        self.assertTrue(self.deep_compare(read_state_dict, self.state_dict))

    def test_no_resharders_uses_full_file_read(self):
        """Test that no resharders uses full file read, then filters to requested keys."""
        # Create a partial state dictionary - requesting only some keys
        # Without resharders, we use the fast path which does full file reads
        # but then filters to only the requested structure
        partial_state_dict = {
            "model": {"weight": torch.randn(10, 5)},  # Only request weight
        }

        partial_checkpoint = SimpleCheckpoint(
            {"checkpoint": partial_state_dict},
            use_resharder=False,
        )

        # Get checkpoint info - no resharders configured
        items = partial_checkpoint.get_items()
        checkpoint_info = CheckpointInfo(checkpoint_items=items)

        # Verify no resharders are configured
        for item in checkpoint_info.checkpoint_items.values():
            self.assertIsNone(item.resharder)

        # Call read - should use fast path with filtering
        with mock.patch.object(
            self.reader._storage,
            "ls",
            side_effect=AssertionError("direct load listed the checkpoint directory"),
        ):
            read_state_dict, _ = self.reader.read(
                path=self.checkpoint_path,
                checkpoint_info=checkpoint_info,
            )
        read_state_dict = read_state_dict["checkpoint"]

        # Fast path loads full file, then filters to requested keys
        # So we should only get the requested structure (model with weight)
        # not the entire checkpoint
        self.assertIn("model", read_state_dict)
        self.assertIn("weight", read_state_dict["model"])
        # Keys not in the requested structure are filtered out
        self.assertNotIn("optimizer", read_state_dict)
        self.assertNotIn("epoch", read_state_dict)
        # Verify model only contains requested keys (weight, not bias)
        self.assertNotIn("bias", read_state_dict["model"])

    def test_no_resharders_nonexistent_checkpoint(self):
        """Test that no resharders configured raises FileNotFoundError for nonexistent checkpoint."""
        nonexistent_path = os.path.join(self.temp_dir, "nonexistent_checkpoint")

        template_state_dict = dict.fromkeys(self.state_dict.keys(), None)
        template_checkpoint = SimpleCheckpoint(
            {"checkpoint": template_state_dict}, use_resharder=False
        )

        items = template_checkpoint.get_items()
        checkpoint_info = CheckpointInfo(checkpoint_items=items)

        with pytest.raises(FileNotFoundError):
            self.reader.read(
                path=nonexistent_path,
                checkpoint_info=checkpoint_info,
            )

    def test_resharder_skip_resharding_uses_fast_path(self):
        """Test that resharders with skip_resharding=True use the fast path."""
        with open(
            os.path.join(self.checkpoint_path, METADATA_FILE_NAME), "wb"
        ) as stream:
            stream.write(b"not valid pickle data")

        # Create a template checkpoint with resharders that have skip_resharding=True
        template_state_dict = dict.fromkeys(self.state_dict.keys(), None)
        template_checkpoint = SimpleCheckpoint(
            {"checkpoint": template_state_dict},
            use_resharder=True,
            skip_resharding=True,  # This should trigger fast path
        )

        # Get checkpoint info - resharders are configured but with skip_resharding=True
        items = template_checkpoint.get_items()
        checkpoint_info = CheckpointInfo(checkpoint_items=items)

        # Verify resharders are configured with skip_resharding=True
        for item in checkpoint_info.checkpoint_items.values():
            self.assertIsNotNone(item.resharder)
            self.assertTrue(item.resharder.skip_resharding)

        # Call read - should skip metadata loading and use direct file reads
        read_state_dict, missing_keys = self.reader.read(
            path=self.checkpoint_path,
            checkpoint_info=checkpoint_info,
        )
        read_state_dict = read_state_dict["checkpoint"]

        # Verify no missing keys
        self.assertEqual(missing_keys, [])

        # Verify that the read state dictionary contains the expected values
        self.assertIn("model", read_state_dict)
        self.assertIn("optimizer", read_state_dict)
        self.assertIn("epoch", read_state_dict)
        self.assertTrue(self.deep_compare(read_state_dict, self.state_dict))

    def test_missing_keys_reported(self):
        """Test behavior when requesting keys that don't exist in checkpoint.

        Scenario 1: Request only keys that exist - should succeed with no missing keys.
        Scenario 2: Request a key whose file doesn't exist - should raise RuntimeError.
        """
        # Create a checkpoint that only has 'model' saved
        single_item_path = os.path.join(self.temp_dir, "single_item_checkpoint")
        os.makedirs(single_item_path, exist_ok=True)

        # Only save model
        model_layout = LayoutInfo(
            file_path=f"model_{self.rank_info.global_rank}.pt",
            serialization_format=TorchSerialization(),
        )
        torch.save(
            self.state_dict["model"],
            os.path.join(single_item_path, model_layout.file_path),
        )

        # Create CheckpointInfo with only model (optimizer not requested)
        checkpoint_items = {
            "model": CheckpointItem(
                value=None,
                layout=model_layout,
                resharder=None,
            ),
        }
        checkpoint_info = CheckpointInfo(checkpoint_items=checkpoint_items)

        # Read the checkpoint - should only load model
        loaded_state_dict, missing_keys = self.reader.read(
            path=single_item_path,
            checkpoint_info=checkpoint_info.for_reads(),
        )

        # Model should be loaded
        self.assertIn("model", loaded_state_dict)
        # No missing keys since we only requested what exists
        self.assertEqual(len(missing_keys), 0)

        # Now test that requesting a non-existent file raises RuntimeError
        checkpoint_items_with_missing = {
            "model": CheckpointItem(
                value=None,
                layout=model_layout,
                resharder=None,
            ),
            "optimizer": CheckpointItem(
                value=self.state_dict["optimizer"],
                layout=None,  # Will use default layout, file won't exist
                resharder=None,
            ),
        }
        checkpoint_info_with_missing = CheckpointInfo(
            checkpoint_items=checkpoint_items_with_missing
        )

        # Should raise FileNotFoundError for missing optimizer file
        with pytest.raises(FileNotFoundError) as context:
            self.reader.read(
                path=single_item_path,
                checkpoint_info=checkpoint_info_with_missing.for_reads(),
            )
        self.assertIn("Missing file", str(context.value))
        self.assertIn("optimizer", str(context.value))


def test_skipping_item_is_read_directly_when_another_item_reshards(
    tmp_path: Path,
) -> None:
    """A skipping item keeps its promise when another item forces resharding."""
    torch.save({"weight": torch.ones(2)}, tmp_path / "model_0.pt")
    torch.save({"step": torch.tensor(3)}, tmp_path / "optimizer_0.pt")
    reader = CheckpointReader(
        rank_info=RankInfo(
            global_rank=0, global_world_size=1, role_rank=0, role_world_size=1
        ),
        storage_config=LocalFileSystemStorageConfig(),
    )
    checkpoint_info = CheckpointInfo(
        checkpoint_items={
            "model": CheckpointItem(value=None, resharder=_SkippingResharder()),
            "optimizer": CheckpointItem(value=None, resharder=NoOpResharder()),
        }
    )

    result, missing_keys = reader.read(
        path=str(tmp_path), checkpoint_info=checkpoint_info.for_reads()
    )

    assert missing_keys == []
    torch.testing.assert_close(result["model"]["weight"], torch.ones(2))
    torch.testing.assert_close(result["optimizer"]["step"], torch.tensor(3))


def test_reader_plans_every_resharded_item_then_executes_them_in_one_batch(
    tmp_path: Path,
) -> None:
    values = {
        "model": torch.arange(8, dtype=torch.float32),
        "embedding": torch.arange(8, 16, dtype=torch.float32),
    }
    source_metadata = {}
    target_metadata = {}
    for key, value in values.items():
        torch.save({"weight": value}, tmp_path / f"{key}_0.pt")
        source_sharding = _replicated_sharding(value)
        source_metadata[key] = DistributedItemMetadata(
            nested_path_to_metadata={
                ("weight",): [
                    GlobalObjectMetadata(sharding_metadata=source_sharding, ranks=(0,))
                ]
            },
            rank_to_layout_info={0: LayoutInfo(f"{key}_0.pt", TorchSerialization())},
        )
        target_metadata[key] = {
            ("weight",): replace(source_sharding, placements=(ShardSpec(0),))
        }
    with open(tmp_path / METADATA_FILE_NAME, "wb") as stream:
        pickle.dump(
            DistributedMetadata(metadata=source_metadata, world_size=1).to_dict(),
            stream,
        )
    torch.save({"step": 9}, tmp_path / "epoch_0.pt")
    model, embedding = torch.zeros(8), _WrappedLeaf(torch.zeros(8))
    executor = _RecordingExecutor()
    reader = CheckpointReader(
        rank_info=RankInfo(
            global_rank=0, global_world_size=1, role_rank=0, role_world_size=1
        ),
        storage_config=LocalFileSystemStorageConfig(),
        load_plan_executor=executor,
    )
    checkpoint_info = CheckpointInfo(
        checkpoint_items={
            "model": CheckpointItem(
                value={"weight": model}, resharder=DefaultResharder()
            ),
            "epoch": CheckpointItem(value={"step": 0}),
            "embedding": CheckpointItem(
                value={"weight": embedding}, resharder=_WrappedLeafResharder()
            ),
        }
    ).for_reads(target_metadata)

    loaded, missing = reader.read(str(tmp_path), checkpoint_info)

    # One batch, in item order; the direct read of "epoch" is not part of it.
    [(batch_items, context)] = executor.batches
    assert batch_items == ["model", "embedding"]
    assert context.checkpoint_path == tmp_path
    assert context.source_metadata.keys() == {"model", "embedding"}
    torch.testing.assert_close(model, values["model"])
    torch.testing.assert_close(embedding.local, values["embedding"])
    assert loaded["epoch"] == {"step": 9}
    assert missing == []


def _write_metadata(
    path: Path,
    groups: list[tuple[ShardingMetadata, tuple[int, ...]]],
    world_size: int,
) -> None:
    """Record ``groups`` as the saved metadata of the ``model`` item's ``weight``."""
    item = DistributedItemMetadata(
        nested_path_to_metadata={
            ("weight",): [
                GlobalObjectMetadata(sharding_metadata=metadata, ranks=ranks)
                for metadata, ranks in groups
            ]
        },
        rank_to_layout_info={
            rank: LayoutInfo(f"model_{rank}.pt", TorchSerialization())
            for rank in range(world_size)
        },
    )
    with open(path / METADATA_FILE_NAME, "wb") as stream:
        pickle.dump(
            DistributedMetadata(
                metadata={"model": item}, world_size=world_size
            ).to_dict(),
            stream,
        )


def _read_model(path: Path, resharder: Resharder, target: dict[str, Any]) -> Any:
    reader = CheckpointReader(
        rank_info=RankInfo(
            global_rank=0, global_world_size=1, role_rank=0, role_world_size=1
        ),
        storage_config=LocalFileSystemStorageConfig(use_direct_io=False),
    )
    return reader.read(
        str(path),
        CheckpointInfo(
            checkpoint_items={
                "model": CheckpointItem(value=target, resharder=resharder)
            }
        ).for_reads({"model": resharder.extract_sharding_metadata("model", target)}),
    )


_PLAIN = UnannotatedTensorShardingMetadata(global_shape=(4,), dtype="torch.float32")


@pytest.mark.parametrize(
    "resharder_type", [DefaultResharder, CheckpointableTensorResharder]
)
@pytest.mark.parametrize(
    "other",
    [
        pytest.param(replace(_PLAIN, global_shape=(5,)), id="shape"),
        pytest.param(replace(_PLAIN, dtype="torch.bfloat16"), id="dtype"),
        pytest.param(
            CheckpointableTensorShardingMetadata(
                global_shape=(4,),
                global_offsets=((0,),),
                local_offsets=((0,),),
                local_sizes=((4,),),
                dtype="torch.float32",
            ),
            id="kind",
        ),
    ],
)
@pytest.mark.parametrize("this_rank_saved_it", [True, False])
def test_ranks_that_disagree_about_a_plain_tensor_fail_before_any_read(
    tmp_path: Path,
    resharder_type: type[Resharder],
    other: ShardingMetadata,
    this_rank_saved_it: bool,
) -> None:
    # No rank file exists: a direct read or a planned load would fail differently.
    _write_metadata(
        tmp_path,
        [(_PLAIN, (0,) if this_rank_saved_it else (2,)), (other, (1,))],
        world_size=3,
    )

    with pytest.raises(ValueError, match="'weight'.*disagree"):
        _read_model(tmp_path, resharder_type(), {"weight": torch.zeros(4)})


@pytest.mark.parametrize(
    "resharder_type", [DefaultResharder, CheckpointableTensorResharder]
)
@pytest.mark.parametrize(
    "saved",
    [
        pytest.param(_PLAIN, id="unannotated"),
        pytest.param(
            DTensorShardingMetadata(
                global_shape=(4,),
                dtype="torch.float32",
                stride=(1,),
                mesh_spec=DeviceMeshSpec(
                    device_type="cpu", mesh_shape=(1,), mesh_data=(0,)
                ),
                placements=(ReplicateSpec(),),
            ),
            id="older-replicated-over-the-world",
        ),
    ],
)
def test_plain_tensor_this_rank_saved_is_read_directly_with_its_siblings(
    tmp_path: Path, resharder_type: type[Resharder], saved: ShardingMetadata
) -> None:
    value = torch.arange(4, dtype=torch.float32)
    torch.save({"weight": value, "step": 9}, tmp_path / "model_0.pt")
    _write_metadata(tmp_path, [(saved, (0,))], world_size=1)
    target: dict[str, Any] = {"weight": torch.zeros(4), "step": 0}

    loaded, missing = _read_model(tmp_path, resharder_type(), target)

    # Only a direct read restores the non-tensor sibling.
    assert loaded["model"]["step"] == 9
    torch.testing.assert_close(target["weight"], value)
    assert missing == []


if __name__ == "__main__":
    run_tests()
