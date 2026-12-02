# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# Owner(s): ["oncall: pytorch_checkpointing"]

import pytest
from torch_checkpointing.tensor_chunk import tensor_slice_hash_key, TensorChunk


def test_tensor_chunk_exposes_global_and_local_ranges() -> None:
    tensor_chunk = TensorChunk(
        global_shape=(13, 4),
        global_offset=(11, 1),
        local_offset=(1, 0),
        local_size=(1, 2),
    )

    assert tensor_chunk.global_slice == (slice(11, 12), slice(1, 3))
    assert tensor_chunk.local_slice == (slice(1, 2), slice(0, 2))


@pytest.mark.parametrize(
    ("global_offset", "local_offset", "local_size"),
    [
        ((0,), (0, 0), (1,)),
        ((0,), (0,), (1, 1)),
        ((0, 0), (0,), (1,)),
    ],
)
def test_tensor_chunk_rejects_mismatched_dimensions(
    global_offset: tuple[int, ...],
    local_offset: tuple[int, ...],
    local_size: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match=r"zip\(\) argument \d is (shorter|longer)"):
        TensorChunk(
            global_shape=(2,),
            global_offset=global_offset,
            local_offset=local_offset,
            local_size=local_size,
        )


@pytest.mark.parametrize(
    ("global_shape", "global_offset", "local_offset", "local_size"),
    [
        ((-1,), (0,), (0,), (0,)),
        ((2,), (-1,), (0,), (1,)),
        ((2,), (0,), (-1,), (1,)),
        ((2,), (0,), (0,), (-1,)),
    ],
)
def test_tensor_chunk_rejects_negative_geometry(
    global_shape: tuple[int, ...],
    global_offset: tuple[int, ...],
    local_offset: tuple[int, ...],
    local_size: tuple[int, ...],
) -> None:
    with pytest.raises(AssertionError, match="nonnegative"):
        TensorChunk(
            global_shape=global_shape,
            global_offset=global_offset,
            local_offset=local_offset,
            local_size=local_size,
        )


def test_tensor_chunk_rejects_global_range_out_of_bounds() -> None:
    with pytest.raises(AssertionError, match="does not fit in dimension 0"):
        TensorChunk(
            global_shape=(13,),
            global_offset=(12,),
            local_offset=(0,),
            local_size=(2,),
        )


@pytest.mark.parametrize(
    ("tensor_chunk", "expected_range"),
    [
        (
            TensorChunk(
                global_shape=(4, 3),
                global_offset=(1, 0),
                local_offset=(0, 0),
                local_size=(2, 3),
            ),
            (3, 9),
        ),
        (
            TensorChunk(
                global_shape=(4, 3),
                global_offset=(1, 1),
                local_offset=(0, 0),
                local_size=(2, 1),
            ),
            None,
        ),
        (
            TensorChunk(
                global_shape=(4, 3),
                global_offset=(4, 0),
                local_offset=(0, 0),
                local_size=(0, 3),
            ),
            (0, 0),
        ),
    ],
)
def test_tensor_chunk_contiguous_global_element_range(
    tensor_chunk: TensorChunk,
    expected_range: tuple[int, int] | None,
) -> None:
    assert tensor_chunk.contiguous_global_element_range == expected_range


def test_tensor_chunk_supports_scalar_geometry() -> None:
    tensor_chunk = TensorChunk(
        global_shape=(),
        global_offset=(),
        local_offset=(),
        local_size=(),
    )

    assert tensor_chunk.global_slice == ()
    assert tensor_chunk.local_slice == ()
    assert tensor_chunk.contiguous_global_element_range == (0, 1)


def test_tensor_slice_hash_key_keys_equal_slices_alike() -> None:
    keys = {
        tensor_slice_hash_key((slice(0, 2), slice(3, 5))),
        tensor_slice_hash_key((slice(0, 2), slice(3, 5))),
        tensor_slice_hash_key((slice(0, 2), slice(3, 6))),
    }

    assert keys == {((0, 2), (3, 5)), ((0, 2), (3, 6))}
