#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
This file is part of the MindStudio project.
Copyright (c) 2026 Huawei Technologies Co.,Ltd.

MindStudio is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

import os
from typing import Dict, Optional

import torch
from safetensors import safe_open
from torch import nn

from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.security import MAX_READ_FILE_SIZE_32G, get_valid_read_path


DSPARK_PREFIX = "mtp_dspark."
LEROPE_ALPHA_SOURCE_NAME = "lerope.alpha"
LEROPE_ALPHA_NAME = "model.language_model.rotary_emb.alpha"

_SAFETENSORS_DTYPE_MAP = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
for _dtype_name, _torch_name in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2")):
    _dtype = getattr(torch, _torch_name, None)
    if _dtype is not None:
        _SAFETENSORS_DTYPE_MAP[_dtype_name] = _dtype


def promote_buffer_to_parameter(module: nn.Module, attr_name: str) -> bool:
    """Promote one checkpoint tensor from a buffer to a non-trainable parameter."""
    current = getattr(module, attr_name, None)
    if current is None or isinstance(current, nn.Parameter):
        return False
    if not isinstance(current, torch.Tensor):
        raise InvalidModelError(
            f"Checkpoint tensor '{attr_name}' is not a tensor on {type(module).__name__}",
            action="Check the Transformers implementation for this model",
        )

    module._buffers.pop(attr_name, None)
    module.register_parameter(
        attr_name,
        nn.Parameter(current.detach().clone(), requires_grad=False),
    )
    return True


def get_checkpoint_extras(weight_map: Dict[str, str]) -> Dict[str, str]:
    """Map checkpoint extras to the parameter names exposed by the model."""
    extras = {key: key for key in weight_map if key.startswith(DSPARK_PREFIX)}
    if LEROPE_ALPHA_SOURCE_NAME in weight_map:
        extras[LEROPE_ALPHA_NAME] = LEROPE_ALPHA_SOURCE_NAME
    return extras


def _checkpoint_dtype(dtype_name: str) -> torch.dtype:
    dtype = _SAFETENSORS_DTYPE_MAP.get(dtype_name)
    if dtype is None:
        raise InvalidModelError(
            f"Unsupported safetensors dtype '{dtype_name}' in mtp_dspark",
            action="Add the dtype to _SAFETENSORS_DTYPE_MAP before exporting DSpark",
        )
    return dtype


def _new_child(next_name: str) -> nn.Module:
    return nn.ModuleList() if next_name.isdigit() else nn.Module()


def _get_or_create_child(parent: nn.Module, name: str, next_name: str) -> nn.Module:
    if name.isdigit():
        if not isinstance(parent, nn.ModuleList):
            raise InvalidModelError(
                f"Invalid numeric DSpark module path component '{name}'",
                action="Check the mtp_dspark keys in the checkpoint index",
            )
        index = int(name)
        while len(parent) <= index:
            parent.append(_new_child(next_name))
        return parent[index]

    child = parent._modules.get(name)
    if child is None:
        child = _new_child(next_name)
        parent.add_module(name, child)
    return child


def build_dspark_parameter_tree(
    model_path: str,
    weight_map: Dict[str, str],
) -> Optional[nn.Module]:
    """Build an export-only module whose parameter names match ``mtp_dspark.*``.

    The Transformers Mistral-Large-4 implementation deliberately ignores DSpark
    checkpoint keys. Quantization does not traverse this branch, but AscendV1
    still has to preserve it in the converted checkpoint. A generic parameter
    tree keeps every source name and shape without inventing a different DSpark
    forward implementation.
    """
    dspark_keys = sorted(key for key in weight_map if key.startswith(DSPARK_PREFIX))
    if not dspark_keys:
        return None

    metadata = {}
    keys_by_file: Dict[str, list[str]] = {}
    for key in dspark_keys:
        keys_by_file.setdefault(weight_map[key], []).append(key)

    for file_name, file_keys in keys_by_file.items():
        file_path = get_valid_read_path(
            os.path.join(model_path, file_name),
            extensions="safetensors",
            size_max=MAX_READ_FILE_SIZE_32G,
        )
        with safe_open(file_path, framework="pt", device="cpu") as handle:
            available = set(handle.keys())
            for key in file_keys:
                if key not in available:
                    raise InvalidModelError(
                        f"DSpark key '{key}' is missing from shard '{file_name}'",
                        action="Check that the checkpoint download and index are complete",
                    )
                tensor_slice = handle.get_slice(key)
                metadata[key] = (
                    tuple(tensor_slice.get_shape()),
                    _checkpoint_dtype(tensor_slice.get_dtype()),
                )

    root = nn.Module()
    for key in dspark_keys:
        parts = key[len(DSPARK_PREFIX) :].split(".")
        if not parts or any(not part for part in parts):
            raise InvalidModelError(
                f"Invalid DSpark checkpoint key '{key}'",
                action="Check the mtp_dspark keys in the checkpoint index",
            )

        parent = root
        for index, part in enumerate(parts[:-1]):
            parent = _get_or_create_child(parent, part, parts[index + 1])

        leaf = parts[-1]
        if leaf in parent._parameters or leaf in parent._modules:
            raise InvalidModelError(
                f"Conflicting DSpark parameter path at '{key}'",
                action="Check the mtp_dspark keys in the checkpoint index",
            )
        shape, dtype = metadata[key]
        parent.register_parameter(
            leaf,
            nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False),
        )

    return root
