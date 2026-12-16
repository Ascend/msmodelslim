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

层分析入口。``LayerAnalysisApplication`` 及相关参数类型懒导出，
避免导入协议时拉起执行链。
"""

from typing import Any

from msmodelslim.core.analysis_service import AnalysisScope

from .result_displayer_infra import AnalysisResultDisplayerInfra

_LAZY_FROM_APPLICATION = frozenset(
    {
        "LayerAnalysisApplication",
        "AnalysisMetrics",
        "LinearArgs",
        "AttnArgs",
        "LayerArgs",
        "ScopeAnalysisArgs",
    }
)

__all__ = [
    "LayerAnalysisApplication",  # pylint: disable=undefined-all-variable
    "AnalysisMetrics",  # pylint: disable=undefined-all-variable
    "AnalysisScope",
    "LinearArgs",  # pylint: disable=undefined-all-variable
    "AttnArgs",  # pylint: disable=undefined-all-variable
    "LayerArgs",  # pylint: disable=undefined-all-variable
    "ScopeAnalysisArgs",  # pylint: disable=undefined-all-variable
    "AnalysisResultDisplayerInfra",
]


def __getattr__(name: str) -> Any:
    if name in _LAZY_FROM_APPLICATION:
        from . import application as _application

        return getattr(_application, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
