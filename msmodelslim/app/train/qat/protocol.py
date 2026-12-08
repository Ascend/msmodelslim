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

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from torch import nn

from msmodelslim.utils.exception import UnsupportedError


@dataclass
class TrainHookContext:
    """QAT 训练钩子运行时上下文。"""

    model: Optional[nn.Module] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class ITrainHook(ABC):
    """QAT 算法在开训前改写模型图的协议。"""

    @abstractmethod
    def pre_train(self, ctx: TrainHookContext) -> None:
        """训练前原地改写 ``ctx.model``，并可通过 ``ctx.extra`` 回写元数据。"""
        raise UnsupportedError(
            f"{self.__class__.__name__} does not support pre_train",
            action="Please implement pre_train before running QAT training.",
        )


__all__ = ["ITrainHook", "TrainHookContext"]
