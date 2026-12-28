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

from dataclasses import dataclass
from typing import Any, Dict, Optional

from msmodelslim.utils.distributed import is_rank_zero
from msmodelslim.utils.logging import get_logger

from ..base_summary import BaseSummary
from ..state import SUMMARY_LOGGER_NAME, SummaryStateProtocol

logger = get_logger(SUMMARY_LOGGER_NAME)


def format_duration(seconds: float, unit_scale: bool = True) -> str:
    seconds = float(seconds)
    if not unit_scale:
        return "%.2fs" % seconds
    if seconds >= 3600:
        return "%.2fh" % (seconds / 3600)
    if seconds >= 60:
        return "%.2fmin" % (seconds / 60)
    return "%.2fs" % seconds


@dataclass(frozen=True)
class TimeStats:
    """耗时聚合结果。"""

    count: int
    total_elapsed: float

    @property
    def avg_elapsed(self) -> float:
        if self.count <= 0:
            return 0.0
        return self.total_elapsed / self.count


class TimeSummary(BaseSummary):
    """通用耗时统计：按名记录耗时并维护运行均值，支持自定义计时单位与动作标签。

    ``unit`` 描述被计时对象的单位（例如校准/量化的 ``"layer"``、训练的 ``"epoch"``），
    默认 ``"item"``；``unit_plural`` 用于汇总行的计数单位，默认 ``""`` 时沿用 ``unit``。
    ``label`` 为可选动作标签，拼接为 ``<name> <label> done``（量化传 ``"quant"`` 以保留
    原有日志格式）。``unit_scale`` 控制耗时是否自动按 s/min/h 换算，默认 ``True`` 保持原有
    展示；关闭后始终以秒展示。统计状态独占 ``container["time"]``，按项名记录
    ``{elapsed, avg}``，耗时仅由 rank 0 写入。
    """

    key = "time"

    def __init__(
        self,
        unit: str = "item",
        *,
        label: str = "",
        unit_plural: str = "",
        unit_scale: bool = True,
    ) -> None:
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError("unit must be a non-empty string")
        if not isinstance(label, str):
            raise ValueError("label must be a string")
        if not isinstance(unit_plural, str):
            raise ValueError("unit_plural must be a string")
        if not isinstance(unit_scale, bool):
            raise ValueError("unit_scale must be a bool")
        self.unit = unit.strip()
        self.label = label.strip()
        self.unit_plural = unit_plural.strip() or self.unit
        self.unit_scale = unit_scale

    def record(self, state: Optional[SummaryStateProtocol], name: str, elapsed: float) -> None:
        if state is None or not is_rank_zero():
            return
        try:
            elapsed = float(elapsed)
            section = self._read(state)
            total = sum(float(item.get("elapsed", 0.0)) for item in section.values() if isinstance(item, dict))
            avg = (total + elapsed) / (len(section) + 1)
            section[name] = {"elapsed": elapsed, "avg": avg}
            state[self.key] = section
        except Exception as error:
            logger.warning("Failed to record time for %s: %s", name, error)
            return
        action = " %s" % self.label if self.label else ""
        logger.info(
            "%s%s done, this %s elapsed %s, overall avg %s",
            name,
            action,
            self.unit,
            format_duration(elapsed, self.unit_scale),
            format_duration(avg, self.unit_scale),
        )

    def aggregate(self, state: Optional[SummaryStateProtocol]) -> Optional[TimeStats]:
        elapsed = {
            name: float(item.get("elapsed", 0.0)) for name, item in self._read(state).items() if isinstance(item, dict)
        }
        if not elapsed:
            return None
        return TimeStats(count=len(elapsed), total_elapsed=sum(elapsed.values()))

    def format(self, result: TimeStats) -> str:
        return "[Time] %d %s total %s, avg %s/%s" % (
            result.count,
            self.unit_plural,
            format_duration(result.total_elapsed, self.unit_scale),
            format_duration(result.avg_elapsed, self.unit_scale),
            self.unit,
        )

    def _read(self, state: Optional[SummaryStateProtocol]) -> Dict[str, Any]:
        section = state.get(self.key) if state is not None else None
        return dict(section) if isinstance(section, dict) else {}
