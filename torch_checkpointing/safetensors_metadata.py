# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Reading the header of a safetensors file.

A safetensors file begins with a JSON header naming every tensor it holds, with
each one's dtype, shape, and byte range. Parsing it yields enough to locate any
tensor's bytes without reading them, which is what both consolidation and
resharding loads need.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.distributed.checkpoint._hf_utils import (
    _get_safetensors_file_metadata,
    DATA_OFFSETS_KEY,
    DTYPE_KEY,
    SHAPE_KEY,
)

from .storage.base_storage import ReadArgs, Storage


@dataclass(frozen=True)
class SafetensorsFileMetadata:
    file_path: str
    # Each tensor's shape and dtype as a meta tensor whose storage's
    # ``_checkpoint_offset`` is where its bytes start; safetensors stores each
    # tensor densely.
    tensors: dict[str, torch.Tensor]

    @classmethod
    def from_file(
        cls,
        storage: Storage,
        file_path: str,
    ) -> "SafetensorsFileMetadata":
        with storage.stream_read(
            Path(file_path),
            ReadArgs(pre_read_full_file=False, direct_io=False),
        ) as stream:
            return cls.from_stream(stream, file_path)

    @classmethod
    def from_stream(
        cls,
        stream: io.RawIOBase,
        file_path: str,
    ) -> "SafetensorsFileMetadata":
        import safetensors.torch as safetensors_torch

        metadata, file_start_byte_offset = _get_safetensors_file_metadata(stream)

        tensors: dict[str, torch.Tensor] = {}
        for fqn, tensor_metadata in metadata.items():
            if fqn == "__metadata__":
                continue
            start, end = tensor_metadata[DATA_OFFSETS_KEY]
            dtype = tensor_metadata[DTYPE_KEY]
            try:
                torch_dtype = safetensors_torch._TYPES[dtype]
            except KeyError as e:
                raise ValueError(
                    f"Safetensors file {file_path!r} has unsupported dtype "
                    f"{dtype!r} for {fqn!r}"
                ) from e
            tensor = torch.empty(
                tensor_metadata[SHAPE_KEY], dtype=torch_dtype, device="meta"
            )
            if tensor.nbytes != end - start:
                raise ValueError(
                    f"Safetensors file {file_path!r} gives {fqn!r} {end - start} "
                    f"bytes, but its shape and dtype take {tensor.nbytes}"
                )
            tensor.untyped_storage()._checkpoint_offset = file_start_byte_offset + start
            tensors[fqn] = tensor

        return cls(file_path=file_path, tensors=tensors)
