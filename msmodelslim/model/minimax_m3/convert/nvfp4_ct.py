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

NVFP4 (compressed-tensors) checkpoint kernels.

Layout (MiniMax / compressed-tensors ``nvfp4-pack-quantized``):
  - ``weight_packed``        U8   (out, in/2)
  - ``weight_scale``         F8_E4M3 (out, in/16)    per-group scale
  - ``weight_global_scale``  F32  scalar, stored as a **divisor**

``weight_global_scale`` differs from ModelOpt's ``weight_scale_2``: CT writes
``1 / scale`` (vLLM does ``1.0 / weight_global_scale.max()`` before dequant).
"""

from __future__ import annotations

import torch

from ._f8 import to_float32

_E2M1_TABLE = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def unpack_fp4_e2m1(weight_packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 packed FP4(E2M1) into float32 matrix."""
    if weight_packed.dtype is not torch.uint8:
        raise TypeError(f"weight_packed must be uint8, got {weight_packed.dtype}")
    low = (weight_packed & 0x0F).to(torch.long)
    high = ((weight_packed >> 4) & 0x0F).to(torch.long)
    expanded = torch.empty(
        (weight_packed.shape[0], weight_packed.shape[1] * 2),
        dtype=torch.long,
        device=weight_packed.device,
    )
    expanded[:, 0::2] = low
    expanded[:, 1::2] = high
    mag = expanded & 0x7
    sign = (expanded & 0x8) != 0
    table = _E2M1_TABLE.to(weight_packed.device)
    value = table[mag]
    return torch.where(sign, -value, value)


def weight_dequant(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_global_scale: torch.Tensor,
    group_size: int = 16,
) -> torch.Tensor:
    """Dequantize a CT NVFP4 packed weight to bfloat16."""
    value = unpack_fp4_e2m1(weight_packed).to(torch.float32)
    m, n = value.shape
    if weight_packed.shape[1] * 2 != n:
        raise ValueError(f"unpacked N={n} does not match packed shape {tuple(weight_packed.shape)}")
    if weight_scale.ndim != 2 or weight_scale.shape[0] != m:
        raise ValueError(f"weight_scale shape mismatch, expect (M,K), got {tuple(weight_scale.shape)} for M={m}")
    k = weight_scale.shape[1]
    if n != k * group_size:
        raise ValueError(f"unpacked N={n} does not match K*group_size={k * group_size}")

    gscale = weight_global_scale.to(torch.float32).reshape(-1)
    if gscale.numel() != 1:
        raise ValueError(f"weight_global_scale must be scalar, got shape {tuple(weight_global_scale.shape)}")

    grouped = value.reshape(m, k, group_size)
    scaled = grouped * to_float32(weight_scale).unsqueeze(-1)
    scaled = scaled * (1.0 / gscale[0])
    return scaled.reshape(m, n).to(torch.bfloat16)
