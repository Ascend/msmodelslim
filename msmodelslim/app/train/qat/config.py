#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from __future__ import annotations

import os
from typing import Any, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from msmodelslim.app.train.qat.loss.registry import require as require_loss
from msmodelslim.app.train.qat.optimizer.registry import is_registered as is_registered_optimizer
from msmodelslim.core.train.accelerate_launch_command import WORKER_LOG_LEVEL_ENV
from msmodelslim.utils.logging import get_logger

_QAT_CONFIG = ConfigDict(extra="forbid")
_DEFAULT_CE_CHUNK_SIZE = 512


class LossConfig(BaseModel):
    """QAT loss selection (``qat.loss``)."""

    model_config = _QAT_CONFIG

    type: str = Field(default="chunked_ce", description="损失类型；必须在 qat.loss.registry 中登记。")
    ce_chunk_size: int = Field(
        default=_DEFAULT_CE_CHUNK_SIZE,
        ge=1,
        description="按词表分块计算交叉熵的块大小。",
    )

    @model_validator(mode="after")
    def _validate_registered_loss(self) -> "LossConfig":
        require_loss(self.type)
        return self


class QparamUpdateConfig(BaseModel):
    """量化参数更新方式（``qat.optimizer.qparam_update``）。"""

    model_config = _QAT_CONFIG

    type: str = Field(default="adamw", description="adamw 或 qat.optimizer 注册表中登记的类型。")
    alpha_min_ratio: float = Field(
        default=0.5,
        gt=0.0,
        le=1.0,
        description="log_space 更新时 α 下限 = 该比例 × 初始 PTQ α。",
    )
    alpha_max_ratio: float = Field(
        default=2.0,
        ge=1.0,
        description="log_space 更新时 α 上限 = 该比例 × 初始 PTQ α。",
    )

    @model_validator(mode="after")
    def _warn_unknown_optimizer(self) -> "QparamUpdateConfig":
        if self.type == "adamw" or is_registered_optimizer(self.type):
            return self
        # Every rank re-validates the same YAML. Only the parent process warns once.
        if not os.environ.get(WORKER_LOG_LEVEL_ENV):
            get_logger().warning(
                "qat.optimizer.qparam_update.type=%r is not registered; training will use CoreTrainer's default AdamW.",
                self.type,
            )
        return self


class LrGroupConfig(BaseModel):
    """Per-parameter-group optimizer overrides matched by one or more fnmatch patterns."""

    model_config = _QAT_CONFIG

    patterns: List[str] = Field(
        min_length=1,
        description="fnmatch glob 列表；任一命中即归入本组。相同 lr/weight_decay 的模块可合并。",
    )
    lr: float = Field(gt=0.0, description="该参数组的绝对学习率。")
    weight_decay: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="可选；未设置时沿用 QAT 参数组构建器的 0.0 权重衰减。",
    )

    @field_validator("patterns", mode="before")
    @classmethod
    def _normalize_patterns(cls, value: Union[str, List[Any]]) -> List[str]:
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            raise ValueError("qat.optimizer.lr_groups[].patterns must be a string or list of strings")
        patterns = [str(item).strip() for item in value]
        if not patterns or any(not pattern for pattern in patterns):
            raise ValueError("qat.optimizer.lr_groups[].patterns contains an empty pattern")
        return patterns


class QatOptimizerConfig(BaseModel):
    """量化参数学习率与更新方式（``qat.optimizer``）。"""

    model_config = _QAT_CONFIG

    qparam_lr_scale: float = Field(
        default=10.0,
        gt=0.0,
        description="量化参数学习率 = 基础学习率 × 该系数；权重仍用基础学习率。",
    )
    qparam_update: QparamUpdateConfig = Field(
        default_factory=QparamUpdateConfig,
        description="量化参数更新方式。",
    )
    lr_groups: List[LrGroupConfig] = Field(
        default_factory=list,
        description=(
            "参数组学习率列表；按 YAML 顺序匹配，首个命中生效。"
            "每项用 patterns 声明一个或多个 fnmatch glob。"
            "量化参数（算法回报的 qparam，如 weight_clip_val）始终由 qparam 更新器管理。"
        ),
    )


class QATConfig(BaseModel):
    """msmodelslim QAT 策略参数（YAML ``qat`` 段）。"""

    model_config = _QAT_CONFIG

    fake_quant_after_n_steps: Optional[int] = Field(
        default=None,
        ge=0,
        description="训练满该步数后打开 fake quant；null 表示从第 0 步打开。",
    )
    trainable_scope: Literal[
        "all",
        "quantized_only",
        "qparam_only",
        "freeze_head",
        "float_only",
    ] = Field(
        default="all",
        description=(
            "可训练参数范围：all / quantized_only / qparam_only / "
            "freeze_head / float_only。"
            "qparam 命中规则由算法回报的 qparam_names 决定。"
        ),
    )
    optimizer: QatOptimizerConfig = Field(default_factory=QatOptimizerConfig)
    loss: LossConfig = Field(default_factory=LossConfig)

    @field_validator("trainable_scope", mode="before")
    @classmethod
    def _normalize_trainable_scope(cls, value: Any) -> Any:
        if value is None:
            return "all"
        text = str(value).strip().lower()
        if text in ("", "full"):
            return "all"
        return text


__all__ = [
    "LossConfig",
    "LrGroupConfig",
    "QATConfig",
    "QatOptimizerConfig",
    "QparamUpdateConfig",
]
