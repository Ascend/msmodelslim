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

自动调优入口。``AutoTuningApplication`` 懒导出，避免 infra 导入协议时拉起执行链。
"""

from typing import Any

from msmodelslim.core.task.practice.config import PracticeConfig

from .evaluation_service_infra import EvaluateServiceConfig, EvaluateServiceInfra
from .model_info_interface import ModelInfoInterface
from .plan_manager_infra import TuningPlanConfig, TuningPlanManagerInfra
from .practice_accuracy_infra import TuningAccuracyInfra, TuningAccuracyManagerInfra
from .practice_history_infra import TuningHistoryInfra, TuningHistoryManagerInfra
from .practice_manager_infra import PracticeManagerInfra

__all__ = [
    "AutoTuningApplication",  # pylint: disable=undefined-all-variable
    "EvaluateServiceConfig",
    "EvaluateServiceInfra",
    "TuningHistoryInfra",
    "TuningHistoryManagerInfra",
    "TuningAccuracyInfra",
    "TuningAccuracyManagerInfra",
    "TuningPlanManagerInfra",
    "TuningPlanConfig",
    "PracticeConfig",
    "PracticeManagerInfra",
    "ModelInfoInterface",
]


def __getattr__(name: str) -> Any:
    if name == "AutoTuningApplication":
        from .application import AutoTuningApplication

        return AutoTuningApplication
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
