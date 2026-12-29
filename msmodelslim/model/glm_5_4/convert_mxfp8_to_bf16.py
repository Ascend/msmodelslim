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

from typing import Dict, Iterator, List, Tuple

import torch
from torch import nn

from msmodelslim.core.convert.dtypes import is_e4m3, is_e8m0
from msmodelslim.core.dtype_ops import mxfp8_dequantize_sym
from msmodelslim.utils.exception import InvalidModelError

from ..glm_5.convert_fp8_to_bf16 import WEIGHT_SCALE_INV, get_inv_tensor, get_inv_weight_map

WEIGHT_SUFFIX = ".weight"
VISUAL_PREFIX = "model.visual."

# Local module name, checkpoint module name, scale.
ProjectionScale = Tuple[str, str, torch.Tensor]


def weight_dequant(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Dequantize an MXFP8 weight using one E8M0 exponent per 32 input channels.

    Args:
        weight: E4M3 values of shape (M, N), possibly already cast to BF16.
        scale: E8M0 bytes of shape (M, ceil(N / 32)) on the weight device.

    Returns:
        The dequantized BF16 weight of shape (M, N).
    """
    weight = weight.to(torch.float32)

    # The shared operator decodes the E8M0 bias and handles a partial last block.
    scale = scale.contiguous().view(torch.uint8).unsqueeze(-1)
    weight = mxfp8_dequantize_sym(weight, scale, axis=-1)
    return weight.to(torch.bfloat16)


def iter_fp8_scales(model_path: str, module_names: Dict[str, str]) -> Iterator[ProjectionScale]:
    """Read one local projection's scale at a time using the GLM-5 loader."""
    weight_map = get_inv_weight_map(model_path)
    for local_name, module_name in module_names.items():
        if module_name not in weight_map:
            raise InvalidModelError(
                f"Missing FP8 scale {module_name}{WEIGHT_SCALE_INV} in model.safetensors.index.json."
            )
        yield local_name, module_name, get_inv_tensor(module_name, model_path, weight_map)


def prepare_visual_fp8_weights(visual_state: Dict[str, torch.Tensor]) -> List[ProjectionScale]:
    """Separate vision scales before registering parameters on the fallback module."""
    scales = []
    fp8_modules = {
        key.removesuffix(WEIGHT_SUFFIX): key
        for key, tensor in visual_state.items()
        if key.endswith(WEIGHT_SUFFIX) and is_e4m3(str(tensor.dtype))
    }
    for module_name, weight_key in fp8_modules.items():
        scale_key = module_name + WEIGHT_SCALE_INV
        if scale_key not in visual_state:
            raise InvalidModelError(f"Missing FP8 scale {scale_key} for vision weight {weight_key}.")
        local_name = module_name.removeprefix(VISUAL_PREFIX)
        scales.append((local_name, module_name, visual_state.pop(scale_key)))
        # The fallback bypasses load_state_dict. Match its BF16 cast before applying the scale.
        visual_state[weight_key] = visual_state[weight_key].bfloat16()
    return scales


def auto_convert_module_mxfp8_to_bf16(name: str, module: nn.Module, scale: torch.Tensor) -> bool:
    """Convert an MXFP8 projection and leave ordinary FP8 for GLM-5."""
    if scale.dtype != torch.uint8 and not is_e8m0(str(scale.dtype)):
        return False
    convert_module_mxfp8_to_bf16(name, module, scale)
    return True


@torch.no_grad()
def convert_module_mxfp8_to_bf16(name: str, module: nn.Module, scale: torch.Tensor) -> None:
    """Validate and dequantize one loaded projection in place."""
    weight = module.weight
    if weight.ndim != 2:
        raise InvalidModelError(f"Expected a 2D MXFP8 weight at {name}.weight, got {tuple(weight.shape)}.")
    rows, cols = weight.shape
    expected = (rows, (cols + 31) // 32)
    if scale.dtype != torch.uint8 and not is_e8m0(str(scale.dtype)):
        raise InvalidModelError(f"Expected an E8M0 or uint8 scale for {name}.weight, got {scale.dtype}.")
    if tuple(scale.shape) != expected:
        raise InvalidModelError(f"Invalid MXFP8 scale shape for {name}.weight: {tuple(scale.shape)} != {expected}.")
    # Transfer bytes so the destination device need not support native E8M0.
    bits = scale.contiguous().view(torch.uint8)
    if (bits == 0xFF).any().item():
        raise InvalidModelError(f"Non-finite E8M0 scale for {name}.weight.")
    weight.copy_(weight_dequant(weight, bits.to(weight.device)))
