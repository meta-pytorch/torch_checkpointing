# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Exchange sharding metadata in two all-gathers.

Each rank encodes one ordered path list per item from its full local metadata,
even if compaction leaves it with nothing to report for that item. For each
distinct ``ShardingMetadata`` value it reports, it records the positions of
that value's paths in the list. Both kinds of list use compact JSON bytes.

1. Gather ``(header, error)`` from every rank. For each local item the header
   carries a path-list reference and the reported (positions, value) pairs.
   A blob reference is ``(byte length, SHA-256 digest)``. Positions are an
   inline tuple if their JSON encoding fits in 32 bytes; otherwise they are
   a blob reference. If a rank fails to prepare its header, all ranks raise
   after this gather.
2. Gather blob-reference-to-slice maps for the lists used by reports. Ranks
   with the bytes for a list split it in gather order, rounding the slice
   width up and truncating at the end. Each rank joins the slices and
   verifies the length and digest.

For example, take ranks 0 and 1 in gather order, both with ``model`` paths
``w, b, c``. They encode the same 19-byte path list ``[["w"],["b"],["c"]]``, so
rank 0 sends bytes ``[0:10]`` and rank 1 sends ``[10:19]``. Rank 0 reports ``A``
at ``(0, 2)`` on behalf of both ranks; both ranks report ``B`` at ``(1,)``.
Rank 1 supplies path-list bytes even though it does not report ``A``.

The merge shares each report across the paths it covers. Expanding ``(0, 2)``
before ``(1,)`` would insert paths as ``w, c, b``; sorting by position restores
``w, b, c``. Paths ``w`` and ``c`` share one group list: ``A`` with checkpoint
holders ``(0, 1)``, even though only rank 0 reported it.
"""

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import cache
from operator import itemgetter
from typing import Any, cast, TypeAlias, TypeGuard

from .distributed_metadata import GlobalObjectMetadata, LocalMetadata, ShardingMetadata
from .types import NestedPath

_BlobRef: TypeAlias = tuple[int, bytes]  # Byte length and SHA-256 digest.
_Positions: TypeAlias = tuple[int, ...] | _BlobRef
# Each item advertises its path list even if it has no reports after compaction.
Header: TypeAlias = dict[
    str, tuple[_BlobRef, list[tuple[_Positions, ShardingMetadata]]]
]
Blobs: TypeAlias = dict[_BlobRef, bytes]
BlobHolders: TypeAlias = dict[_BlobRef, list[int]]  # Ranks in gather order.
MergedMetadata: TypeAlias = dict[str, dict[NestedPath, list[GlobalObjectMetadata]]]
# Gathers one picklable object from every rank, keyed by rank in a fixed order.
Gather: TypeAlias = Callable[[Any], dict[int, Any]]

_DIGEST_SIZE: int = hashlib.sha256().digest_size


def _encode(values: Iterable[object]) -> bytes:
    return json.dumps(list(values), separators=(",", ":")).encode()


def _blob_ref(data: bytes) -> _BlobRef:
    return len(data), hashlib.sha256(data).digest()


def _is_blob_ref(positions: _Positions) -> TypeGuard[_BlobRef]:
    """Inline positions contain only integers, not a digest."""
    return len(positions) == 2 and isinstance(positions[1], bytes)


def exchange_metadata(
    local: LocalMetadata,
    compact: Callable[[LocalMetadata], LocalMetadata],
    rank: int,
    gather: Gather,
) -> MergedMetadata:
    """
    On success, merge every rank's reported metadata using two gathers.

    Args:
        local: This rank's metadata.
        compact: Selects the part of ``local`` that this rank reports.
        rank: This rank's key in the results of ``gather``.
        gather: All-gathers one object, keyed by rank.

    Returns:
        For each item and path, groups of checkpoint holders with equal metadata.
        Items and paths are in first-report order; groups are in order of their
        first reporting rank. Each group's holders are the reporting ranks in
        gather order, or sorted ``equivalent_ranks`` when declared.

    Raises:
        ValueError: On every rank, if any rank fails to prepare its header or
            the exchanged lists are inconsistent.
    """
    failure = None
    try:
        header, blobs = prepare_metadata(local, compact(local))
    except Exception as error:  # Raised below on every rank, not swallowed.
        header, blobs, failure = None, {}, error
    message = None if failure is None else f"{type(failure).__name__}: {failure}"
    headers: dict[int, Header] = {}
    for sender, (sender_header, sender_error) in gather((header, message)).items():
        if sender_header is None:
            raise ValueError(
                f"Rank {sender} cannot prepare its checkpoint metadata: {sender_error}"
            ) from failure
        headers[sender] = sender_header
    holders = metadata_headers(headers)
    parts = gather(metadata_fragment(rank, blobs, holders))
    return merge_metadata(headers, assemble_metadata(parts, holders))


def prepare_metadata(
    local: LocalMetadata, contributions: LocalMetadata
) -> tuple[Header, Blobs]:
    """Build a header and keep this rank's encoded lists for the second gather.

    ``contributions`` contains only this rank's reports after compaction;
    the path lists come from the full ``local`` metadata.
    """
    blobs: Blobs = {}

    def store(data: bytes) -> _BlobRef:
        ref = _blob_ref(data)
        blobs[ref] = data
        return ref

    def positions_ref(positions: list[int]) -> _Positions:
        data = _encode(positions)
        return tuple(positions) if len(data) <= _DIGEST_SIZE else store(data)

    header: Header = {}
    for item, item_metadata in local.items():
        path_ref = store(_encode(item_metadata))
        reports = []
        reported = contributions.get(item)
        if reported:
            positions_by_value: dict[ShardingMetadata, list[int]] = {}
            for position, path in enumerate(item_metadata):
                value = reported.get(path)
                if value is not None:
                    positions_by_value.setdefault(value, []).append(position)
            reports = [
                (positions_ref(positions), value)
                for value, positions in positions_by_value.items()
            ]
        header[item] = (path_ref, reports)
    return header, blobs


def metadata_headers(headers: dict[int, Header]) -> BlobHolders:
    """Find which ranks can supply each blob needed by at least one report."""
    needed: set[_BlobRef] = set()
    holders: BlobHolders = {}
    for rank, header in headers.items():
        available: dict[_BlobRef, None] = {}
        for path_ref, reports in header.values():
            available[path_ref] = None
            if reports:
                needed.add(path_ref)
            for positions, _ in reports:
                if _is_blob_ref(positions):
                    available[positions] = None
                    needed.add(positions)
        # One rank can supply a blob through more than one item, but only
        # gets one slice of it.
        for ref in available:
            holders.setdefault(ref, []).append(rank)
    return {ref: ranks for ref, ranks in holders.items() if ref in needed}


def metadata_fragment(rank: int, blobs: Blobs, holders: BlobHolders) -> Blobs:
    """Return this rank's slice of each referenced list it has bytes for."""
    fragment: Blobs = {}
    for ref, data in blobs.items():
        ranks_with_bytes = holders.get(ref)
        if ranks_with_bytes is None:
            continue
        size, _ = ref
        width = -(-size // len(ranks_with_bytes))
        start = ranks_with_bytes.index(rank) * width
        fragment[ref] = data[start : start + width]
    return fragment


def assemble_metadata(parts: dict[int, Blobs], holders: BlobHolders) -> Blobs:
    """Join and verify the slices of each referenced list."""
    blobs: Blobs = {}
    for ref, ranks_with_bytes in holders.items():
        data = b"".join(parts[rank][ref] for rank in ranks_with_bytes)
        if _blob_ref(data) != ref:
            raise ValueError(
                "A checkpoint metadata list does not match its blob reference"
            )
        blobs[ref] = data
    return blobs


@dataclass(eq=False, slots=True)
class _Report:
    """Values from all ranks at one set of positions in an item's path list.

    Report identity is the cache key; values and reporting ranks accumulate
    as we process the headers.
    """

    ranks_by_value: dict[ShardingMetadata, list[int]] = field(default_factory=dict)


def merge_metadata(headers: dict[int, Header], blobs: Blobs) -> MergedMetadata:
    """Restore first-report order and group equal values for each path."""
    rank_order = {rank: i for i, rank in enumerate(headers)}
    reports: dict[tuple[str, _BlobRef, _Positions], _Report] = {}
    reports_by_path: dict[str, dict[NestedPath, list[_Report]]] = {}

    @cache
    def decode_paths(ref: _BlobRef) -> list[NestedPath]:
        return [tuple(path) for path in json.loads(blobs[ref])]

    @cache
    def decode_positions(ref: _Positions) -> Sequence[int]:
        if _is_blob_ref(ref):
            return json.loads(blobs[ref])
        return cast(tuple[int, ...], ref)

    for reporting_rank, header in headers.items():
        for item, (path_ref, item_reports) in header.items():
            new_reports: list[tuple[_Report, _Positions]] = []
            for ref, value in item_reports:
                key = (item, path_ref, ref)
                report = reports.get(key)
                if report is None:
                    report = reports[key] = _Report()
                    new_reports.append((report, ref))
                report.ranks_by_value.setdefault(value, []).append(reporting_rank)
            if not new_reports:
                continue
            # Link reports to paths once. Sort by position because reports are
            # grouped by value, not in this rank's path order.
            paths = decode_paths(path_ref)
            item_reports_by_path = reports_by_path.setdefault(item, {})
            for position, report in sorted(
                (
                    (position, report)
                    for report, ref in new_reports
                    for position in decode_positions(ref)
                ),
                key=itemgetter(0),
            ):
                item_reports_by_path.setdefault(paths[position], []).append(report)

    group_ranks = _group_ranks()

    # Paths covered by the same reports share the merged group list.
    @cache
    def groups(path_reports: tuple[_Report, ...]) -> list[GlobalObjectMetadata]:
        ranks_by_value = (
            path_reports[0].ranks_by_value
            if len(path_reports) == 1
            else _combine(
                [report.ranks_by_value for report in path_reports], rank_order
            )
        )
        return [
            GlobalObjectMetadata(value, group_ranks(value, reporting_ranks))
            for value, reporting_ranks in ranks_by_value.items()
        ]

    return {
        item: {
            path: groups(tuple(path_reports))
            for path, path_reports in item_reports_by_path.items()
        }
        for item, item_reports_by_path in reports_by_path.items()
    }


def _group_ranks() -> Callable[[ShardingMetadata, list[int]], tuple[int, ...]]:
    """Get the checkpoint holders for a group, sharing equal tuples for pickle."""

    @cache
    def canonical(ranks: tuple[int, ...]) -> tuple[int, ...]:
        return ranks

    # Keyed by id; the value keeps the declared tuple alive so ids stay unique.
    declared_ranks: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}

    def group_ranks(value: ShardingMetadata, senders: list[int]) -> tuple[int, ...]:
        # For a compacted report, the value names all holders, not just the sender.
        declared = value.equivalent_ranks
        if declared is None:
            return canonical(tuple(senders))
        entry = declared_ranks.get(id(declared))
        if entry is None:
            entry = declared_ranks[id(declared)] = (
                declared,
                canonical(tuple(sorted(declared))),
            )
        return entry[1]

    return group_ranks


def _combine(
    reports: list[dict[ShardingMetadata, list[int]]], rank_order: dict[int, int]
) -> dict[ShardingMetadata, list[int]]:
    """Merge reports of one path, ordering ranks and groups by gather order."""
    combined: dict[ShardingMetadata, list[int]] = {}
    for ranks_by_value in reports:
        for value, reporting_ranks in ranks_by_value.items():
            combined.setdefault(value, []).extend(reporting_ranks)
    for reporting_ranks in combined.values():
        reporting_ranks.sort(key=rank_order.__getitem__)
    return dict(sorted(combined.items(), key=lambda entry: rank_order[entry[1][0]]))
