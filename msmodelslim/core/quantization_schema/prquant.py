# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# msmodelslim is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#          http://license.coscl.org.cn/MulanPSL2
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.

"""MXFP4 W4A4 linear IR for PRQuant's Q1/Q2 branches."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from .activation import FakeQuantActivationPerBlock
from .api import dequantize
from .auto import AutoFakeQuantLinear
from .non_fusion_smooth_quant_ir import NonFusionSmoothQuantHookIR, NonFusionSmoothQuantWrapper
from .qal import QDType, QParam, QScheme, QScope, QStorage
from .utils import reshape_to_blocks, undo_reshape_to_blocks


PRQUANT_WEIGHT_SCHEME = QScheme(dtype=QDType.MXFP4, scope=QScope.PER_BLOCK, symmetric=True)
PRQUANT_ACT_SCHEME = QScheme(dtype=QDType.MXFP4, scope=QScope.PER_BLOCK, symmetric=True)


def dequantize_prquant_weight(
    weight: torch.Tensor,
    scale: torch.Tensor,
    offset: Optional[torch.Tensor] = None,
    quant_dtype: Optional[str] = None,
    quant_scope: Optional[str] = None,
    group_size: Optional[int] = None,
) -> torch.Tensor:
    """Restore a PRQuant MXFP4 branch and validate any supplied format metadata."""
    scheme = PRQUANT_WEIGHT_SCHEME
    dtype = scheme.dtype
    block_size = dtype.mx_finfo.block_size
    if (
        quant_dtype not in (None, dtype.value)
        or quant_scope not in (None, scheme.scope.value)
        or group_size not in (None, block_size)
        or (offset is not None and offset.numel() != 0)
    ):
        raise ValueError("PRQuant dequantization requires MXFP4 per-block weights without offsets.")
    if weight.numel() == 0:
        return weight.float()

    axes = [weight.ndim - 1]
    blocked, _, original_shape, padded_shape = reshape_to_blocks(weight, axes, block_size)
    q_param = QParam(scheme=scheme, ext={"scale": scale.unsqueeze(-1)})
    restored = dequantize(QStorage(dtype, blocked), q_param).value
    return undo_reshape_to_blocks(restored, padded_shape, original_shape, axes)


class PRQuantInputWrapper(NonFusionSmoothQuantWrapper):
    def __init__(self, scales: torch.Tensor, permutation: torch.Tensor, module: nn.Module):
        super().__init__(scales, module)
        self.register_buffer("permutation", permutation.to(torch.int64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.scales.to(device=x.device, dtype=x.dtype)
        x = (x * scale).index_select(-1, self.permutation.to(x.device))
        return self.wrapped_module(x)


class PRQuantInputTransformHookIR(NonFusionSmoothQuantHookIR):
    """Apply inverse input scaling followed by permutation for non-fused PRQuant."""

    def __init__(self, scales: torch.Tensor, permutation: torch.Tensor):
        super().__init__(scales)
        self.permutation = permutation

    def __call__(self, module: nn.Module, args: tuple) -> torch.Tensor:
        scaled = super().__call__(module, args)
        return scaled.index_select(-1, self.permutation.to(scaled.device))

    def wrapper_module(self, module: nn.Module):
        wrapper = PRQuantInputWrapper(self.scales, self.permutation, module)
        self.remove_hook()
        return wrapper


class W4A4MXPRQuantLinear(AutoFakeQuantLinear):
    """MXFP4 linear with a full Q1 weight and an optional Q2 tail residual."""

    weight_scheme = PRQUANT_WEIGHT_SCHEME
    act_scheme = PRQUANT_ACT_SCHEME

    def __init__(
        self,
        *,
        q1_weight: torch.Tensor,
        q1_scale: torch.Tensor,
        q2_weight: torch.Tensor,
        q2_scale: torch.Tensor,
        residual_indices: torch.Tensor,
        bias: Optional[torch.Tensor],
    ) -> None:
        super().__init__()
        self.q1_weight = nn.Parameter(q1_weight, requires_grad=False)
        self.q1_scale = nn.Parameter(q1_scale, requires_grad=False)
        self.q2_weight = nn.Parameter(q2_weight, requires_grad=False)
        self.q2_scale = nn.Parameter(q2_scale, requires_grad=False)
        self.residual_indices = nn.Parameter(residual_indices.to(torch.int64), requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.input_quantizer = FakeQuantActivationPerBlock(QParam(scheme=self.act_scheme))

    @property
    def original_in_features(self) -> int:
        return self.q1_weight.shape[-1]

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        value = self.input_quantizer(value)
        q1 = dequantize_prquant_weight(self.q1_weight, self.q1_scale)
        bias = self.bias.to(value) if self.bias is not None else None
        output = F.linear(value, q1.to(value), bias)
        if self.q2_weight.numel() > 0:
            q2 = dequantize_prquant_weight(self.q2_weight, self.q2_scale)
            selected = value.index_select(-1, self.residual_indices)
            output = output + F.linear(selected, q2.to(value))
        return output
