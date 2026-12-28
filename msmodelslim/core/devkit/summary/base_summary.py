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

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Optional

from msmodelslim.utils.logging import get_logger

from .state import SUMMARY_LOGGER_NAME, SummaryStateProtocol

logger = get_logger(SUMMARY_LOGGER_NAME)


@dataclass(frozen=True)
class _SummaryResult:
    """单个 summary 的收尾结果：聚合值与渲染行（内部类型，不作为对外协议）。"""

    key: str
    value: Any
    line: Optional[str] = None


class BaseSummary(ABC):
    """所有统计指标的抽象基类。

    子类必须实现 ``aggregate`` 与 ``format``，独占 state 顶层键 ``key`` 的段内布局；
    ``finish`` 提供统一的“聚合 -> 格式化”收尾流程与异常降级。
    """

    key: ClassVar[str]

    @abstractmethod
    def aggregate(self, state: Optional[SummaryStateProtocol]) -> Optional[Any]: ...

    @abstractmethod
    def format(self, result: Any) -> str: ...

    def finish(self, state: Optional[SummaryStateProtocol]) -> Optional[_SummaryResult]:
        """执行单个指标的收尾聚合与格式化；无数据返回 None，异常只告警。"""
        try:
            value = self.aggregate(state)
        except Exception as error:  # pylint: disable=broad-except
            logger.warning("Failed to aggregate %s summary: %s", self.key, error)
            return None
        if value is None:
            return None
        try:
            line = self.format(value)
        except Exception as error:  # pylint: disable=broad-except
            logger.warning("Failed to format %s summary: %s", self.key, error)
            return _SummaryResult(key=self.key, value=value, line=None)
        return _SummaryResult(key=self.key, value=value, line=line)
