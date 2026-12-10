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

MXFP8 (compressed-tensors) checkpoint kernels.

Layout (``weight_block_size: [1, 32]``):
  - ``weight``            F8_E4M3 (out, in)
  - ``weight_scale_inv``  U8       (out, in/32), E8M0 shared exponent

E8M0: stored byte ``x`` means multiplier ``2 ** (x - 127)``. This is the same
encoding ``AscendV1Saver.on_w8a8_mx_dynamic_per_block`` writes as
``(scale + 127).to(uint8)``, so MXFP8 layers can be passed through bit-exactly.
"""

from __future__ import annotations

import torch

from ._f8 import to_float32

E8M0_BIAS = 127


def e8m0_to_exponent(scale_u8: torch.Tensor) -> torch.Tensor:
    """E8M0 byte -> float32 shared exponent (``x - 127``)."""
    if scale_u8.dtype is not torch.uint8:
        raise TypeError(f"weight_scale_inv must be uint8 (E8M0), got {scale_u8.dtype}")
    return scale_u8.to(torch.int16).to(torch.float32) - E8M0_BIAS


def exponent_to_e8m0(exponent: torch.Tensor) -> torch.Tensor:
    """float32 shared exponent -> E8M0 byte."""
    return (exponent.to(torch.float32) + E8M0_BIAS).round().to(torch.int16).clamp(0, 255).to(torch.uint8)


def weight_dequant(
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: int = 32,
) -> torch.Tensor:
    """Dequantize an MXFP8 block-scaled weight to float32."""
    if weight.ndim != 2:
        raise ValueError(f"weight must be 2D, got {tuple(weight.shape)}")
    out, in_features = weight.shape
    if in_features % block_size:
        raise ValueError(f"in_features={in_features} not divisible by block_size={block_size}")
    blocks = in_features // block_size
    if tuple(weight_scale_inv.shape) != (out, blocks):
        raise ValueError(f"weight_scale_inv shape {tuple(weight_scale_inv.shape)} != {(out, blocks)}")
    exponent = e8m0_to_exponent(weight_scale_inv).unsqueeze(-1)
    reshaped = to_float32(weight).reshape(out, blocks, block_size)
    return (reshaped * torch.exp2(exponent)).reshape(out, in_features)
