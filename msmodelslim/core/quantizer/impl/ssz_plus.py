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

import math
from numbers import Integral
from typing import Optional

import torch

import msmodelslim.core.quantization_schema as qir
from msmodelslim.core.quantization_schema.api import fake_quantize
from msmodelslim.core.quantization_schema.qal import QABCRegistry, QStorage, QParam
from msmodelslim.utils.exception import SchemaValidateError, SpecError
from msmodelslim.utils.logging import logger_setter
from ..base import AutoWeightQuantizer, QConfig
from .ssz import (
    WeightPerChannelSsz,
    get_ext_scale,
    set_ext_scale,
    ssz_calculate_qparam,
)

GOLDEN_SECTION_SEARCH_ITER_NUM = 20
SCALE_SEARCH_RTOL = 1e-3
SCALE_SEARCH_ATOL = 1e-8
GOLDEN_SECTION_RATIO = (math.sqrt(5) - 1) / 2


def _resolve_search_step(config: Optional[QConfig]) -> int:
    """读取并校验黄金分割搜索的最大迭代次数。"""
    ext = config.ext if config is not None and config.ext is not None else {}
    step = ext.get("step", GOLDEN_SECTION_SEARCH_ITER_NUM)
    if isinstance(step, bool) or not isinstance(step, Integral) or step <= 0:
        raise SchemaValidateError(
            f"ssz_plus ext.step must be a positive integer, but got {step!r}",
            action="Please set qconfig.weight.ext.step to an integer greater than 0",
        )

    return int(step)


def _evaluate_scale_mse(
    weight: QStorage,
    q_param: QParam,
    scale: torch.Tensor,
) -> torch.Tensor:
    """从候选 scale 直接计算 QDQ 权重，并返回每个输出通道的 MSE。"""
    q_param = set_ext_scale(q_param, scale)
    dequant_weight = fake_quantize(weight, q_param).value
    mse_dtype = torch.float64 if weight.value.dtype == torch.float64 else torch.float32
    error = (weight.value - dequant_weight).to(mse_dtype)
    return error.square().mean(dim=0).reshape(-1)


def _update_best_scale(
    best_scale: torch.Tensor,
    best_mse: torch.Tensor,
    candidate_scale: torch.Tensor,
    candidate_mse: torch.Tensor,
    active: Optional[torch.Tensor] = None,
):
    """逐通道保留误差严格更小的已评估 scale。"""
    improved = candidate_mse < best_mse
    if active is not None:
        improved = torch.logical_and(improved, active)
    best_scale = torch.where(improved, candidate_scale, best_scale)
    best_mse = torch.where(improved, candidate_mse, best_mse)
    return best_scale, best_mse


def _scale_interval_converged(lower: torch.Tensor, upper: torch.Tensor) -> torch.Tensor:
    """使用固定的相对和绝对容差判断 scale 搜索区间是否收敛。"""
    tolerance = torch.maximum(
        torch.full_like(lower, SCALE_SEARCH_ATOL),
        torch.maximum(lower.abs(), upper.abs()) * SCALE_SEARCH_RTOL,
    )
    return upper - lower <= tolerance


def _golden_section_search_symmetric(
    weight: QStorage,
    q_param: QParam,
    max_iter: int,
) -> torch.Tensor:
    """在 [0.5 * initial_scale, 2 * initial_scale] 内逐通道搜索最优 scale。"""
    initial_scale = get_ext_scale(q_param).reshape(-1)
    scale_dtype = initial_scale.dtype
    search_dtype = torch.float64 if scale_dtype == torch.float64 else torch.float32
    initial_search_scale = initial_scale.to(search_dtype)

    lower = initial_search_scale * 0.5
    upper = initial_search_scale * 2.0
    x1 = upper - GOLDEN_SECTION_RATIO * (upper - lower)
    x2 = lower + GOLDEN_SECTION_RATIO * (upper - lower)

    # 初始 scale 也是候选，但不运行旧 SSZ 迭代。
    best_scale = initial_scale.clone()
    best_mse = _evaluate_scale_mse(weight, q_param, initial_scale)

    # 黄金分割初始化需要两个内点；后续每轮复用其中一个，只评估一个新点。
    x1_scale = x1.to(scale_dtype)
    x2_scale = x2.to(scale_dtype)
    f1 = _evaluate_scale_mse(weight, q_param, x1_scale)
    f2 = _evaluate_scale_mse(weight, q_param, x2_scale)
    best_scale, best_mse = _update_best_scale(best_scale, best_mse, x1_scale, f1)
    best_scale, best_mse = _update_best_scale(best_scale, best_mse, x2_scale, f2)

    converged = _scale_interval_converged(lower, upper)
    for _ in range(max_iter):
        if torch.all(converged).item():
            break
        active = torch.logical_not(converged)
        search_left = f1 < f2

        next_lower = torch.where(search_left, lower, x1)
        next_upper = torch.where(search_left, x2, upper)
        next_x1 = torch.where(
            search_left,
            next_upper - GOLDEN_SECTION_RATIO * (next_upper - next_lower),
            x2,
        )
        next_x2 = torch.where(
            search_left,
            x1,
            next_lower + GOLDEN_SECTION_RATIO * (next_upper - next_lower),
        )
        candidate = torch.where(search_left, next_x1, next_x2)
        candidate = torch.where(active, candidate, x1).to(scale_dtype)
        candidate_mse = _evaluate_scale_mse(weight, q_param, candidate)
        best_scale, best_mse = _update_best_scale(best_scale, best_mse, candidate, candidate_mse, active=active)

        next_f1 = torch.where(search_left, candidate_mse, f2)
        next_f2 = torch.where(search_left, f1, candidate_mse)
        lower = torch.where(active, next_lower, lower)
        upper = torch.where(active, next_upper, upper)
        x1 = torch.where(active, next_x1, x1)
        x2 = torch.where(active, next_x2, x2)
        f1 = torch.where(active, next_f1, f1)
        f2 = torch.where(active, next_f2, f2)
        converged = _scale_interval_converged(lower, upper)

    return best_scale


def ssz_plus_calculate_qparam(
    weight: QStorage,
    q_param: QParam,
    config: Optional[QConfig] = None,
) -> QParam:
    """Calculate SSZ Plus parameters using golden-section scale search.

    Asymmetric direct calls retain the legacy SSZ behavior.
    """
    if weight.value.ndim != 2:
        raise SpecError("Weight must be a 2D tensor", action="Please check the weight shape")

    if not q_param.scheme.symmetric:
        return ssz_calculate_qparam(weight, q_param, config=config)

    max_iter = _resolve_search_step(config)
    best_scale = _golden_section_search_symmetric(weight, q_param, max_iter)
    return set_ext_scale(q_param, best_scale)


@QABCRegistry.multi_register(
    dispatch_key=[
        (qir.int8_per_channel_sym, "ssz_plus"),
        (qir.int4_per_channel_sym, "ssz_plus"),
    ],
    abc_type=AutoWeightQuantizer,
)
@logger_setter(__name__)
class WeightPerChannelSszPlus(WeightPerChannelSsz):
    """Per-channel SSZ Plus quantizer using golden-section scale search."""

    def validate_ext_config(self):
        """Validate the SSZ Plus refinement limit."""
        _resolve_search_step(self.config)

    def calculate_qparam(self, weight: QStorage, q_param: QParam) -> QParam:
        """Calculate parameters with the SSZ Plus algorithm."""
        return ssz_plus_calculate_qparam(weight, q_param, config=self.config)
