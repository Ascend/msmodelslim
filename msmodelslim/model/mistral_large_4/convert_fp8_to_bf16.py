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

Post-load FP8 to BF16 conversion for Mistral-Large-4 checkpoints.
"""

import os
import re
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from torch import nn

from msmodelslim.utils.exception import InvalidModelError
from msmodelslim.utils.security import MAX_READ_FILE_SIZE_32G, get_valid_read_path, json_safe_load

from .weight_mapping import checkpoint_name

_INDEX_FILE = "consolidated.safetensors.index.json"
_SCALE_SUFFIX = ".qscale_weight"
_BLOCK_SIZE = 128
_LAYER_SUFFIX_RE = re.compile(r"(?:^|\.)layers\.(\d+)$")


def weight_dequant(weight: torch.Tensor, scale: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Dequantize an FP8 weight with Mistral's 128x128 block scales."""
    m, n = weight.shape
    weight = weight.to(torch.float32)
    scale_expanded = scale.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)
    scale_expanded = scale_expanded[:m, :n]
    weight *= scale_expanded
    return weight.to(torch.bfloat16)


def _load_weight_map(model_path: str) -> Dict[str, str]:
    index_path = os.path.join(model_path, _INDEX_FILE)
    if not os.path.isfile(index_path):
        raise InvalidModelError(
            f"No Mistral-Large-4 weight index found at '{index_path}'",
            action=f"Expected {_INDEX_FILE} in the checkpoint directory",
        )
    return json_safe_load(index_path)["weight_map"]


def _resolve_weight_key(name: str, param_name: str, weight_map: Dict[str, str]) -> str:
    match = _LAYER_SUFFIX_RE.search(name)
    if match is None:
        key = checkpoint_name(param_name, top_level=True)
    else:
        key = checkpoint_name(param_name, f"layers.{match.group(1)}")

    if key not in weight_map:
        raise InvalidModelError(
            f"Can't resolve Mistral FP8 weight '{param_name}' in module '{name or '<root>'}'",
            action=f"Expected checkpoint key '{key}'",
        )
    return key


def auto_convert_module_fp8_to_bf16(name: str, module: nn.Module, model_path: str):
    """Convert all FP8 parameters under ``module`` with checkpoint block scales."""
    fp8_params = [
        (param_name, param) for param_name, param in module.named_parameters() if "float8" in str(param.dtype)
    ]
    if not fp8_params:
        return

    weight_map = _load_weight_map(model_path)
    pending: Dict[str, List[Tuple[str, torch.nn.Parameter, str]]] = {}

    for param_name, param in fp8_params:
        weight_key = _resolve_weight_key(name, param_name, weight_map)
        if not weight_key.endswith(".weight"):
            raise InvalidModelError(
                f"FP8 parameter '{param_name}' resolved to non-weight key '{weight_key}'",
                action="Please check the parameter-to-checkpoint key mapping",
            )
        scale_key = f"{weight_key[: -len('.weight')]}{_SCALE_SUFFIX}"
        if scale_key not in weight_map:
            raise InvalidModelError(
                f"No Mistral FP8 scale found for '{weight_key}'",
                action=f"Expected checkpoint key '{scale_key}'",
            )
        pending.setdefault(weight_map[scale_key], []).append((param_name, param, scale_key))

    for file_name, items in pending.items():
        file_path = os.path.join(model_path, file_name)
        file_path = get_valid_read_path(file_path, extensions="safetensors", size_max=MAX_READ_FILE_SIZE_32G)
        with safe_open(file_path, framework="pt", device="cpu") as handle:
            for _param_name, param, scale_key in items:
                scale = handle.get_tensor(scale_key).to(param.device)
                with torch.no_grad():
                    param.data = weight_dequant(param.detach(), scale, block_size=_BLOCK_SIZE)

    left = [param_name for param_name, param in module.named_parameters() if "float8" in str(param.dtype)]
    if left:
        raise InvalidModelError(
            f"FP8 conversion incomplete for '{name or '<root>'}': {len(left)} parameters remain",
            action=f"Please check the 128x128 .qscale_weight entries, e.g. {left[:3]}",
        )
