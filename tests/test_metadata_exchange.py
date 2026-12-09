# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Tests for the exchange of per-rank metadata between ranks."""

import pickle
import random
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from torch_checkpointing._metadata_exchange import (
    assemble_metadata,
    exchange_metadata,
    MergedMetadata,
    prepare_metadata,
)
from torch_checkpointing.distributed_metadata import LocalMetadata, ShardingMetadata
from torch_checkpointing.dtensor_metadata import (
    DeviceMeshSpec,
    DTensorShardingMetadata,
    ReplicateSpec,
)
from torch_checkpointing.metadata_manager import DefaultMetadataManager
from torch_checkpointing.types import NestedPath, RankInfo

from .resharding_test_utils import CustomObject

Compact = Callable[[LocalMetadata], LocalMetadata]


def _custom(name: str) -> ShardingMetadata:
    return CustomObject(name).__pt_sharding_metadata__()


def _dtensor(size: int, mesh: tuple[int, ...]) -> ShardingMetadata:
    return DTensorShardingMetadata(
        global_shape=(size,),
        dtype="torch.float32",
        stride=(1,),
        mesh_spec=DeviceMeshSpec("cpu", (len(mesh),), mesh),
        placements=(ReplicateSpec(),),
    )


def _compact_for(rank: int, world_size: int) -> Compact:
    return DefaultMetadataManager(RankInfo(rank, world_size, rank, world_size))._compact


def _legacy_merge(all_ranks: dict[int, LocalMetadata]) -> MergedMetadata:
    """The merge that preceded the exchange, applied to compacted contributions."""
    groups: dict[str, dict[NestedPath, dict[ShardingMetadata, list[int]]]] = {}
    for rank, rank_metadata in all_ranks.items():
        for item, item_metadata in rank_metadata.items():
            item_groups = groups.setdefault(item, {})
            for path, value in item_metadata.items():
                item_groups.setdefault(path, {}).setdefault(value, []).append(rank)
    return {
        item: {
            path: [
                (
                    value,
                    tuple(sorted(value.equivalent_ranks))
                    if value.equivalent_ranks is not None
                    else tuple(senders),
                )
                for value, senders in path_groups.items()
            ]
            for path, path_groups in item_groups.items()
        }
        for item, item_groups in groups.items()
    }


def _ordered(merged: MergedMetadata) -> list[Any]:
    """Merged metadata with every order made significant to ``==``."""
    return [
        (
            item,
            [
                (path, [(g.sharding_metadata, g.ranks) for g in groups])
                for path, groups in paths.items()
            ],
        )
        for item, paths in merged.items()
    ]


def _ordered_legacy(merged: MergedMetadata) -> list[Any]:
    return [(item, list(paths.items())) for item, paths in merged.items()]


class _Transport:
    """An all-gather between threads that pickles payloads like the real one."""

    def __init__(self, ranks: list[int]) -> None:
        self._ranks = ranks
        self._barrier = threading.Barrier(len(ranks), timeout=30)
        self._slots: dict[int, bytes] = {}
        self.payloads: list[dict[int, Any]] = []

    def gather(self, rank: int) -> Callable[[Any], dict[int, Any]]:
        def gather(payload: Any) -> dict[int, Any]:
            self._slots[rank] = pickle.dumps(payload)
            self._barrier.wait()
            result = {r: pickle.loads(self._slots[r]) for r in self._ranks}
            if rank == self._ranks[0]:
                self.payloads.append(result)
            self._barrier.wait()
            return result

        return gather


def _run(
    all_ranks: dict[int, LocalMetadata],
    compact: Callable[[int], Compact] = lambda rank: lambda local: local,
) -> tuple[list[MergedMetadata | BaseException], _Transport]:
    """Run ``exchange_metadata`` on each rank, in the order of ``all_ranks``."""
    ranks = list(all_ranks)
    transport = _Transport(ranks)

    def run(rank: int) -> MergedMetadata | BaseException:
        try:
            return exchange_metadata(
                all_ranks[rank], compact(rank), rank, transport.gather(rank)
            )
        except Exception as error:
            return error

    with ThreadPoolExecutor(len(ranks)) as pool:
        return list(pool.map(run, ranks)), transport


def _merge(all_ranks: dict[int, LocalMetadata], **kwargs: Any) -> MergedMetadata:
    results, _ = _run(all_ranks, **kwargs)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    first = results[0]
    assert all(_ordered(result) == _ordered(first) for result in results)
    return first


def _random_ranks(seed: int) -> dict[int, LocalMetadata]:
    rng = random.Random(seed)
    world_size = 6
    ranks = rng.sample(range(world_size), rng.randint(1, world_size))
    paths: list[NestedPath] = [
        ("layers", layer, name) for layer in range(3) for name in ("w", "b")
    ]
    paths += [(7,), ("7",), ()]
    # Paths whose ranks share one value, with position lists of every length.
    big = [("big", i) for i in range(40)]
    meshes = {
        path: tuple(rng.sample(range(world_size), rng.randint(1, world_size)))
        for path in paths
        if rng.random() < 0.3
    }
    all_ranks: dict[int, LocalMetadata] = {}
    for rank in ranks:
        local: LocalMetadata = {}
        for item in ("model", "optim", "extra"):
            if rng.random() < 0.2:
                continue
            chosen = rng.sample(paths, rng.randint(1, len(paths)))
            if rng.random() < 0.5:
                chosen.sort(key=paths.index)
            local[item] = {
                path: (
                    _dtensor(len(path) + 1, meshes[path])
                    if rank in meshes.get(path, ())
                    else _custom(f"{item}{path}{rng.randint(0, 2)}")
                )
                for path in chosen
            }
        if rng.random() < 0.8:
            local["big"] = {
                path: _custom(f"big{rank % 2 if i % 3 else rng.randint(0, 1)}")
                for i, path in enumerate(big)
            }
        all_ranks[rank] = local
    return all_ranks


@pytest.mark.parametrize("seed", range(40))
def test_exchange_matches_the_legacy_merge(seed: int) -> None:
    all_ranks = _random_ranks(seed)
    world_size = 6
    compacted = {
        rank: _compact_for(rank, world_size)(local) for rank, local in all_ranks.items()
    }

    merged = _merge(all_ranks, compact=lambda rank: _compact_for(rank, world_size))

    assert _ordered(merged) == _ordered_legacy(_legacy_merge(compacted))


def test_exchange_keeps_gather_order_of_nonmonotonic_ranks() -> None:
    a, b = _custom("a"), _custom("b")
    all_ranks: dict[int, LocalMetadata] = {
        2: {"model": {("y",): a, ("x",): b}},
        0: {"model": {("x",): a, ("z",): a, ("y",): a}},
        1: {"model": {("x",): b, ("y",): a}},
    }

    merged = _merge(all_ranks)["model"]

    assert list(merged) == [("y",), ("x",), ("z",)]
    assert [(g.sharding_metadata, g.ranks) for g in merged[("x",)]] == [
        (b, (2, 1)),
        (a, (0,)),
    ]
    assert [(g.sharding_metadata, g.ranks) for g in merged[("y",)]] == [(a, (2, 0, 1))]


@pytest.mark.parametrize("use_equivalent_ranks", [False, True])
def test_merge_reuses_rank_tuples(use_equivalent_ranks: bool) -> None:
    ranks = (2, 0, 1)

    def metadata(name: str, owners: tuple[int, ...]) -> ShardingMetadata:
        if use_equivalent_ranks:
            return _dtensor(len(name), owners)
        return _custom(name)

    all_ranks_metadata: dict[int, LocalMetadata] = {
        rank: {
            "model": {
                ("weight",): metadata("weight", ranks),
                ("bias",): metadata("bias", (0, 2, 1)),
            },
            "optimizer": {("moment",): metadata("moment", ranks)},
        }
        for rank in ranks
    }
    all_ranks_metadata[2]["model"][("partial",)] = metadata("partial", (2,))
    merged = _merge(all_ranks_metadata)
    weight = merged["model"][("weight",)][0]
    bias = merged["model"][("bias",)][0]
    moment = merged["optimizer"][("moment",)][0]
    partial = merged["model"][("partial",)][0]

    assert weight.ranks == ((0, 1, 2) if use_equivalent_ranks else ranks)
    assert weight.ranks is bias.ranks is moment.ranks
    assert partial.ranks == (2,)
    serialized = [group.to_dict() for group in (weight, bias, moment, partial)]
    restored = pickle.loads(pickle.dumps(serialized))
    assert restored == serialized
    assert restored[0]["ranks"] is restored[1]["ranks"] is restored[2]["ranks"]


def test_merge_groups_ranks_that_disagree_on_a_path() -> None:
    all_ranks_metadata: dict[int, LocalMetadata] = {
        rank: {
            "optimizer": {
                ("step",): _custom("a" if rank % 2 == 0 else "b"),
                ("other_step",): _custom("a" if rank % 2 == 0 else "b"),
            }
        }
        for rank in range(4)
    }
    all_ranks_metadata[3]["optimizer"][("rank3_only",)] = _custom("c")
    merged = _merge(all_ranks_metadata)["optimizer"]

    def grouped(path: NestedPath) -> dict[tuple[int, ...], ShardingMetadata]:
        return {group.ranks: group.sharding_metadata for group in merged[path]}

    expected = {(0, 2): _custom("a"), (1, 3): _custom("b")}
    assert grouped(("step",)) == expected
    assert grouped(("other_step",)) == expected
    assert grouped(("rank3_only",)) == {(3,): _custom("c")}
    # Paths with the same reports share one group list.
    assert merged[("step",)] is merged[("other_step",)]


def test_holders_share_the_path_list_of_compacted_metadata() -> None:
    world_size = 4
    mesh = tuple(range(world_size))
    local: LocalMetadata = {
        "model": {("layer", i): _dtensor(i + 1, mesh) for i in range(200)}
    }
    all_ranks = dict.fromkeys(range(world_size), local)

    results, transport = _run(
        all_ranks, compact=lambda rank: _compact_for(rank, world_size)
    )

    merged = results[0]
    assert not isinstance(merged, BaseException)
    ((_, paths),) = _ordered(merged)
    assert paths == [
        (("layer", i), [(_dtensor(i + 1, mesh), mesh)]) for i in range(200)
    ]
    headers, fragments = transport.payloads
    # Only rank 0 reports; its short position lists travel inline.
    assert [bool(header["model"][1]) for header, _ in headers.values()] == [
        True,
        False,
        False,
        False,
    ]
    path_ref, _ = headers[1][0]["model"]
    size, _ = path_ref
    for fragment in fragments.values():
        assert list(fragment) == [path_ref]
        assert len(fragment[path_ref]) <= -(-size // world_size)


def test_long_position_lists_use_blob_references() -> None:
    value = _custom("a")
    local: LocalMetadata = {
        "short": {("x",): value, ("y",): value},
        "long": {("p", i): value for i in range(20)},
    }
    header, blobs = prepare_metadata(local, local)
    ((short_ref, _),) = header["short"][1]
    ((long_ref, _),) = header["long"][1]
    assert short_ref == (0, 1)  # Two integers, not a (length, digest) pair.
    length, digest = long_ref
    assert isinstance(digest, bytes)
    assert length == len(blobs[(length, digest)])


def test_blob_holders_are_unique_and_unreferenced_blobs_are_not_sent() -> None:
    paths = {("layer", i): _custom("a") for i in range(40)}
    all_ranks: dict[int, LocalMetadata] = {
        1: {"shadow": paths, "unused": {("unused",): _custom("b")}},
        0: {"model": paths, "optimizer": paths},
    }
    results, transport = _run(
        all_ranks, compact=lambda rank: (lambda local: local if rank == 0 else {})
    )

    for merged in results:
        assert not isinstance(merged, BaseException)
        assert list(merged) == ["model", "optimizer"]
        assert all(group.ranks == (0,) for group in merged["model"][("layer", 0)])
    headers, fragments = transport.payloads
    path_ref, _ = headers[0][0]["model"]
    unused_ref, _ = headers[1][0]["unused"]
    assert list(fragments[1]) == [path_ref]
    assert (
        sum(len(fragment[path_ref]) for fragment in fragments.values()) == path_ref[0]
    )
    assert unused_ref not in fragments[0]


@pytest.mark.parametrize("damaged", [b"[]", b'[["y"]]'])
def test_assemble_checks_blob_length_and_digest(damaged: bytes) -> None:
    value = _custom("a")
    local: LocalMetadata = {"model": {("x",): value}}
    header, _ = prepare_metadata(local, local)
    path_ref, _ = header["model"]

    with pytest.raises(ValueError, match="does not match its blob reference"):
        assemble_metadata({0: {path_ref: damaged}}, {path_ref: [0]})


@pytest.mark.parametrize("failing_rank", [0, 1, 2])
def test_preparation_errors_raise_on_every_rank(failing_rank: int) -> None:
    def compact(rank: int) -> Compact:
        def select(local: LocalMetadata) -> LocalMetadata:
            if rank == failing_rank:
                raise RuntimeError("cannot select")
            return local

        return select

    all_ranks = {rank: {"model": {("w",): _custom("a")}} for rank in range(3)}

    results, transport = _run(all_ranks, compact=compact)

    for result in results:
        assert isinstance(result, ValueError)
        assert f"Rank {failing_rank} cannot prepare" in str(result)
        assert "RuntimeError: cannot select" in str(result)
    assert len(transport.payloads) == 1


def test_unencodable_paths_raise_on_every_rank() -> None:
    all_ranks: dict[int, LocalMetadata] = {
        0: {"model": {("w",): _custom("a")}},
        1: {"model": {(object(),): _custom("a")}},  # pyrefly: ignore[bad-assignment]
    }

    results, _ = _run(all_ranks)

    for result in results:
        assert isinstance(result, ValueError)
        assert "Rank 1 cannot prepare" in str(result)
