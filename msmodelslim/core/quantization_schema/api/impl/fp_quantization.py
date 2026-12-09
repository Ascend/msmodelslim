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

import torch

from msmodelslim.core.quantization_schema.api.base_api import dequantize, quantize
from msmodelslim.core.quantization_schema.qal import QStorage
from msmodelslim.core.quantization_schema.qal.qbase import QDType, QScope, QParam, QScheme
from msmodelslim.core.quantization_schema.qal.qregistry import QFuncRegistry
from msmodelslim.utils.exception import SchemaValidateError


# FP8_E4M3的量化范围为[-448, 448]
FP8_E4M3_MAX = 448
FP8_E4M3_MIN = -448

# FP4_E2M1的量化范围 [-6, 6]
FP4_E2M1_MAX = 6.0
FP4_E2M1_MIN = -6.0


def _round_to_fp_grid(values, max_value, min_normal, fraction_bits):
    """Saturate and round to nearest, ties to even, including subnormal values."""
    clipped = values.float().clamp(-max_value, max_value)
    exponent = torch.floor(torch.log2(clipped.abs().clamp_min(min_normal)))
    step = torch.exp2(exponent - fraction_bits)
    return (torch.round(clipped / step) * step).to(values.dtype)


@QFuncRegistry.register(dispatch_key=(QDType.FP8_E4M3, QScope.PER_TOKEN, True), api_name="calculate_qparam")
@QFuncRegistry.register(dispatch_key=(QDType.FP8_E4M3, QScope.PER_CHANNEL, True), api_name="calculate_qparam")
@QFuncRegistry.register(dispatch_key=(QDType.FP8_E4M3, QScope.PER_TENSOR, True), api_name="calculate_qparam")
@QFuncRegistry.register(dispatch_key=(QDType.FP8_E4M3, QScope.PER_HEAD, True), api_name="calculate_qparam")
def calculate_fp8_qparam(
    min_val: torch.Tensor, max_val: torch.Tensor, q_dtype: QDType, q_scope: QScope, symmetric: bool, **kwargs
) -> QParam:
    amax = torch.maximum(min_val.abs(), max_val.abs())
    if amax.dtype == torch.float16:
        amax = amax.float()
    scale = amax.clamp(min=1e-12) / FP8_E4M3_MAX
    offset = torch.zeros_like(scale)

    return QParam(
        scheme=QScheme(
            dtype=q_dtype,
            scope=q_scope,
            symmetric=symmetric,
        ),
        ext={"scale": scale, "offset": offset},
    )


@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QScope.PER_TOKEN, True), api_name="calculate_qparam")
@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QScope.PER_BLOCK, True), api_name="calculate_qparam")
@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QScope.PER_CHANNEL, True), api_name="calculate_qparam")
@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QScope.PER_TENSOR, True), api_name="calculate_qparam")
@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QScope.PER_HEAD, True), api_name="calculate_qparam")
def calculate_fp4_e2m1_qparam(
    min_val: torch.Tensor, max_val: torch.Tensor, q_dtype: QDType, q_scope: QScope, symmetric: bool, **kwargs
) -> QParam:
    amax = torch.maximum(min_val.abs(), max_val.abs())
    if amax.dtype == torch.float16:
        amax = amax.float()
    scale = amax.clamp(min=1e-12) / FP4_E2M1_MAX
    offset = torch.zeros_like(scale)

    return QParam(
        scheme=QScheme(
            dtype=q_dtype,
            scope=q_scope,
            symmetric=symmetric,
        ),
        ext={"scale": scale, "offset": offset},
    )


@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP8_E4M3, QScope.PER_CHANNEL, True), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP8_E4M3, QScope.PER_TOKEN, True), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP8_E4M3, QScope.PER_TENSOR, True), api_name="quantize")
def fp8_quantize(tensor: QStorage, q_param: QParam) -> QStorage:
    scale = q_param.ext["scale"]
    if scale is None:
        raise SchemaValidateError("scale is None", action="Please check the q_param")
    offset = q_param.ext["offset"] if "offset" in q_param.ext else torch.zeros_like(scale)
    inplace = q_param.ext.get("inplace", False)
    input_tensor = tensor.value
    if inplace:
        input_tensor = input_tensor.div_(scale).add_(offset)
    else:
        input_tensor = input_tensor / scale + offset

    q_dtype = q_param.scheme.dtype
    if q_dtype not in [QDType.FP8_E4M3]:  # 使用 [] 便于后续扩展
        raise TypeError("q_param.scheme.dtype: {} is not in [QDType.FP8_E4M3]".format(q_dtype))

    input_tensor = _round_to_fp_grid(input_tensor, FP8_E4M3_MAX, min_normal=2**-6, fraction_bits=3)

    return tensor.same_like(input_tensor).to(q_dtype)


@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP4_E2M1, QScope.PER_BLOCK, True), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP4_E2M1, QScope.PER_CHANNEL, True), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP4_E2M1, QScope.PER_TOKEN, True), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP4_E2M1, QScope.PER_TENSOR, True), api_name="quantize")
def fp4_e2m1_quantize(tensor: QStorage, q_param: QParam) -> QStorage:
    scale = q_param.ext["scale"]
    if scale is None:
        raise SchemaValidateError("scale is None", action="Please check the q_param")
    offset = q_param.ext["offset"] if "offset" in q_param.ext else torch.zeros_like(scale)
    inplace = q_param.ext.get("inplace", False)
    input_tensor = tensor.value
    if inplace:
        input_tensor = input_tensor.div_(scale).add_(offset)
    else:
        input_tensor = input_tensor / scale + offset

    q_dtype = q_param.scheme.dtype
    input_tensor = _round_to_fp_grid(input_tensor, FP4_E2M1_MAX, min_normal=1.0, fraction_bits=1)

    return tensor.same_like(input_tensor).to(q_dtype)


@QFuncRegistry.register(
    dispatch_key=(QDType.FP8_E4M3, QDType.FP8_E4M3, QScope.PER_CHANNEL, True), api_name="dequantize"
)
@QFuncRegistry.register(dispatch_key=(QDType.FP8_E4M3, QDType.FP8_E4M3, QScope.PER_TOKEN, True), api_name="dequantize")
@QFuncRegistry.register(dispatch_key=(QDType.FP8_E4M3, QDType.FP8_E4M3, QScope.PER_TENSOR, True), api_name="dequantize")
def fp8_dequantize(tensor: QStorage, q_param: QParam) -> QStorage:
    scale = q_param.ext["scale"]
    offset = q_param.ext["offset"] if "offset" in q_param.ext else torch.zeros_like(scale)
    inplace = q_param.ext.get("inplace", False)
    input_tensor = tensor.value
    if inplace:
        input_tensor = input_tensor.sub_(offset).mul_(scale)
    else:
        input_tensor = (input_tensor.to(offset.dtype) - offset) * scale
    return tensor.same_like(input_tensor).to(QDType.FLOAT)


@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QDType.FP4_E2M1, QScope.PER_BLOCK, True), api_name="dequantize")
@QFuncRegistry.register(
    dispatch_key=(QDType.FP4_E2M1, QDType.FP4_E2M1, QScope.PER_CHANNEL, True), api_name="dequantize"
)
@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QDType.FP4_E2M1, QScope.PER_TOKEN, True), api_name="dequantize")
@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QDType.FP4_E2M1, QScope.PER_TENSOR, True), api_name="dequantize")
def fp4_e2m1_dequantize(tensor: QStorage, q_param: QParam) -> QStorage:
    scale = q_param.ext["scale"]
    offset = q_param.ext["offset"] if "offset" in q_param.ext else torch.zeros_like(scale)
    inplace = q_param.ext.get("inplace", False)
    input_tensor = tensor.value
    if inplace:
        input_tensor = input_tensor.sub_(offset).mul_(scale)
    else:
        input_tensor = (input_tensor.to(offset.dtype) - offset) * scale
    return tensor.same_like(input_tensor).to(QDType.FLOAT)


def _apply_per_head(op, tensor: QStorage, q_param: QParam) -> QStorage:
    """Apply the per-channel kernel along the head axis of [batch, heads, ...]."""
    x = tensor.value
    if x.ndim < 2:
        raise SchemaValidateError("PER_HEAD requires a head dimension at axis 1")
    ext = dict(q_param.ext or {})
    if ext.get("scale") is None:
        raise SchemaValidateError("PER_HEAD requires a calibrated scale")
    for key in ("scale", "offset"):
        if key in ext:
            values = ext[key]
            if values.numel() not in (1, x.shape[1]):
                raise SchemaValidateError(f"PER_HEAD {key} requires one value or {x.shape[1]} head values")
            ext[key] = values.reshape(-1)
    scheme = QScheme(scope=QScope.PER_CHANNEL, dtype=q_param.scheme.dtype, symmetric=True)
    result = op(tensor.same_like(x.movedim(1, -1)), QParam(scheme, ext=ext))
    return result.same_like(result.value.movedim(-1, 1))


@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.INT8, QScope.PER_HEAD, True), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.HiF8, QScope.PER_HEAD, True), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP4_E2M1, QScope.PER_HEAD, True), api_name="quantize")
@QFuncRegistry.register(dispatch_key=(QDType.FLOAT, QDType.FP8_E4M3, QScope.PER_HEAD, True), api_name="quantize")
def quantize_per_head(tensor: QStorage, q_param: QParam) -> QStorage:
    return _apply_per_head(quantize, tensor, q_param)


@QFuncRegistry.register(dispatch_key=(QDType.INT8, QDType.INT8, QScope.PER_HEAD, True), api_name="dequantize")
@QFuncRegistry.register(dispatch_key=(QDType.HiF8, QDType.HiF8, QScope.PER_HEAD, True), api_name="dequantize")
@QFuncRegistry.register(dispatch_key=(QDType.FP4_E2M1, QDType.FP4_E2M1, QScope.PER_HEAD, True), api_name="dequantize")
@QFuncRegistry.register(dispatch_key=(QDType.FP8_E4M3, QDType.FP8_E4M3, QScope.PER_HEAD, True), api_name="dequantize")
def dequantize_per_head(tensor: QStorage, q_param: QParam) -> QStorage:
    return _apply_per_head(dequantize, tensor, q_param)
