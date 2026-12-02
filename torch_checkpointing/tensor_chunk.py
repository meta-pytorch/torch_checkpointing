# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypeAlias

# A slice of a tensor: one ``slice(start, stop)`` per dimension, with no step,
# so ``tensor[tensor_slice]`` is that part of ``tensor``, as a view.
TensorSlice: TypeAlias = tuple[slice, ...]


def tensor_slice_hash_key(tensor_slice: TensorSlice) -> tuple[tuple[int, int], ...]:
    """``tensor_slice`` as a hashable key: the ``(start, stop)`` of each dimension.

    A ``slice`` is hashable only from Python 3.12, and this package supports
    Python 3.11, so a set or dict of tensor slices is keyed by this instead. Once the
    minimum is 3.12, ``tensor_slice`` itself can be the key.
    """
    return tuple((s.start, s.stop) for s in tensor_slice)


@dataclass(frozen=True, slots=True)
class TensorChunk:
    """A chunk of a global tensor that a local tensor holds.

    ``local_size`` is the chunk's extent in both the global and the local tensor;
    ``global_offset`` and ``local_offset`` only say where it starts in each.
    """

    global_shape: tuple[int, ...]
    global_offset: tuple[int, ...]
    local_offset: tuple[int, ...]
    local_size: tuple[int, ...]

    def __post_init__(self) -> None:
        for dimension, (offset, local_offset, size, global_size) in enumerate(
            zip(
                self.global_offset,
                self.local_offset,
                self.local_size,
                self.global_shape,
                strict=True,
            )
        ):
            assert (
                offset >= 0 and local_offset >= 0 and size >= 0 and global_size >= 0
            ), (
                f"TensorChunk geometry must be nonnegative in dimension {dimension}: "
                f"{offset=}, {local_offset=}, {size=}, {global_size=}"
            )
            assert offset + size <= global_size, (
                f"TensorChunk does not fit in dimension {dimension}: "
                f"{offset=}, {size=}, {global_size=}"
            )

    @property
    def global_slice(self) -> TensorSlice:
        """Where this chunk is in the global tensor."""
        return tuple(
            slice(offset, offset + size)
            for offset, size in zip(self.global_offset, self.local_size)
        )

    @property
    def local_slice(self) -> TensorSlice:
        """Where this chunk is in the local tensor."""
        return tuple(
            slice(offset, offset + size)
            for offset, size in zip(self.local_offset, self.local_size)
        )

    @property
    def contiguous_global_element_range(self) -> tuple[int, int] | None:
        """This chunk's elements in the row-major flattened global tensor, as
        ``(start, stop)``, or None if they are not one unbroken run.

        A chunk is one run only when every dimension after its first one longer
        than one element is whole. In a 4 x 6 tensor, with each element numbered
        in row-major order and the chunk in brackets::

            rows 1-2 -> (6, 18)          columns 0-2 of rows 0-1 -> None

             0  1  2  3  4  5            [ 0  1  2] 3  4  5
            [ 6  7  8  9 10 11]          [ 6  7  8] 9 10 11
            [12 13 14 15 16 17]           12 13 14 15 16 17
             18 19 20 21 22 23            18 19 20 21 22 23

        Rows 1-2 flatten to elements 6-17 with nothing between them. Columns 0-2
        of rows 0-1 flatten to elements 0-2 and 6-8, with 3-5 between.
        """
        num_elements = math.prod(self.local_size)
        if num_elements == 0:
            return (0, 0)

        strides = tuple(
            math.prod(self.global_shape[index + 1 :])
            for index in range(len(self.global_shape))
        )
        start_element = sum(
            offset * stride for offset, stride in zip(self.global_offset, strides)
        )
        last_element = sum(
            (offset + size - 1) * stride
            for offset, size, stride in zip(
                self.global_offset,
                self.local_size,
                strides,
            )
        )
        if last_element - start_element + 1 != num_elements:
            return None
        return start_element, start_element + num_elements
