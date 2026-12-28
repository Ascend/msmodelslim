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

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from torch import nn

from msmodelslim.core.context import IContext
from msmodelslim.core.devkit.summary import BaseSummary, TimeSummary
from msmodelslim.core.devkit.summary.state import SummaryStateProtocol

from .fa_quant_summary import FAQuantSummary
from .kv_quant_summary import KVQuantSummary
from .linear_quant_summary import LinearQuantSummary
from .utils import load_source_weight_bits

SUMMARY_NAMESPACE = "quant_summary"


def summary_state(ctx: Optional[IContext]) -> Optional[SummaryStateProtocol]:
    """从执行 context 取统计承载段；找不到时返回 None（summary 退化为空操作）。"""
    try:
        return getattr(ctx[SUMMARY_NAMESPACE], "state", None)
    except Exception:  # pylint: disable=broad-except
        return None


class QuantSummaryHook:
    """runner 侧的层生命周期埋点：把层事件分发到本次组装的 summary 维度。

    结构化满足 ``HookInterface``；``on_layer_start`` / ``on_layer_end`` 是唯一的
    生命周期入口，summary 自身只暴露 ``record`` / ``aggregate`` / ``format``。
    ``__getstate__`` 丢弃进程内缓存，DP worker 各自按需重新加载。
    """

    def __init__(
        self,
        ctx: Optional[IContext],
        model_path: Union[str, Path] = "",
        *,
        linear: Optional[LinearQuantSummary] = None,
        fa: Optional[FAQuantSummary] = None,
        kv: Optional[KVQuantSummary] = None,
        time: Optional[TimeSummary] = None,
    ) -> None:
        self._ctx = ctx
        self._model_path = model_path
        self._linear = linear
        self._fa = fa
        self._kv = kv
        self._time = time
        self._source_bits: Optional[Dict[str, int]] = None
        # 父进程构造时触发一次解析，预建统计命名空间，避免 DP worker 竞争创建。
        summary_state(self._ctx)

    @property
    def summaries(self) -> Tuple[BaseSummary, ...]:
        """按展示顺序返回本次组装的 summary 列表。"""
        return tuple(summary for summary in (self._linear, self._fa, self._kv, self._time) if summary is not None)

    def on_layer_start(self, name: str, module: nn.Module) -> None:
        state = summary_state(self._ctx)
        if state is None or self._linear is None:
            return
        self._linear.record(
            state,
            name,
            module,
            is_before_quant=True,
            source_bits=self._resolve_source_bits(),
        )

    def on_layer_end(self, name: str, module: nn.Module, elapsed: float) -> None:
        state = summary_state(self._ctx)
        if state is None:
            return
        if self._time is not None:
            self._time.record(state, name, elapsed)
        if self._linear is not None:
            self._linear.record(state, name, module, is_before_quant=False)
        if self._fa is not None:
            self._fa.record(state, name, module)
        if self._kv is not None:
            self._kv.record(state, name, module)

    def _resolve_source_bits(self) -> Dict[str, int]:
        if self._source_bits is None:
            self._source_bits = load_source_weight_bits(str(self._model_path or ""))
        return self._source_bits

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_source_bits"] = None  # 每个进程按需重载
        return state
