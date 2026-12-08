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

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from transformers import TrainerCallback


@dataclass(frozen=True)
class TrainerParts:
    """通用训练组件注入包。

    ``CoreTrainer`` 只按这些可调用对象和参数组执行训练，不认识具体训练任务
    的 hook、参数分组、算法或 checkpoint 格式。任务入口在模型加载后构造本对象。
    """

    optimizer_cls: Optional[Callable[..., Any]]
    optimizer_groups: Sequence[Mapping[str, Any]]
    loss_fn: Optional[Callable[..., Any]]
    checkpoint_save: Optional[Callable[..., None]]
    hooks: Sequence[Callable[..., None]] = ()
    callbacks: Sequence[TrainerCallback] = field(default_factory=tuple)
    log_metrics: Optional[Callable[..., Mapping[str, float]]] = None
    data_collator: Optional[Callable[..., Any]] = None
    eval_fn: Optional[Callable[..., Mapping[str, float]]] = None


__all__ = ["TrainerParts"]
