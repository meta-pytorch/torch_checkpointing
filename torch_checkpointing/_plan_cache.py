# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Call-local reuse of load plans across resharding paths with equal layouts."""

from collections.abc import Callable, Sequence
from typing import Generic, TypeVar

from .distributed_metadata import GlobalObjectMetadata, ShardingMetadata

_Plan = TypeVar("_Plan")


class _LayoutPlanCache(Generic[_Plan]):
    """Reuse path-free plans for equal target layouts and ordered source groups.

    Resolve each source group sequence to an ID once, so a shared sequence is
    not hashed again for each path or target layout. Cache successful plans,
    including empty tuples, but not ``None`` so failures still report each path.
    """

    def __init__(self) -> None:
        self._group_ids: dict[tuple[GlobalObjectMetadata, ...], int] = {}
        self._group_ids_by_object: dict[
            int, tuple[Sequence[GlobalObjectMetadata], int]
        ] = {}
        self._plans: dict[tuple[ShardingMetadata, int], _Plan] = {}

    def _group_id(self, groups: Sequence[GlobalObjectMetadata]) -> int:
        """Assign the same ID to sequences with equal groups in the same order."""
        key = id(groups)
        hit = self._group_ids_by_object.get(key)
        if hit is None:
            group_id = self._group_ids.setdefault(tuple(groups), len(self._group_ids))
            # Keep the original sequence alive so its ID cannot be reused.
            self._group_ids_by_object[key] = (groups, group_id)
            return group_id
        return hit[1]

    def get_or_plan(
        self,
        target: ShardingMetadata,
        groups: Sequence[GlobalObjectMetadata],
        plan_layout: Callable[[], _Plan],
    ) -> _Plan:
        """Get the plan for this layout, computing it if not already cached."""
        key = (target, self._group_id(groups))
        plan = self._plans.get(key)
        if plan is None:
            plan = plan_layout()
            if plan is not None:
                self._plans[key] = plan
        return plan
