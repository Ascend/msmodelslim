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

from typing import Any, Dict, Union

from msmodelslim.core.task.practice.config import PracticeConfig
from msmodelslim.core.task.practice.task import PracticeTask
from msmodelslim.core.task.quant.interface import IQuantTaskFactory
from msmodelslim.utils.exception import SchemaValidateError, ToDoError


class PracticeFactory:
    """基于配置创建最佳实践任务（metadata + 内嵌 IQuantTask）。"""

    def __init__(self, quant_task_factory: IQuantTaskFactory):
        if quant_task_factory is None:
            raise ToDoError(
                "quant_task_factory is required",
                action="Please inject quant_task_factory when constructing PracticeFactory.",
            )
        if not isinstance(quant_task_factory, IQuantTaskFactory):
            raise ToDoError(
                f"quant_task_factory must be IQuantTaskFactory, got {type(quant_task_factory).__name__}",
                action="Please inject a valid IQuantTaskFactory when constructing PracticeFactory.",
            )
        self._quant_task_factory = quant_task_factory

    def create(self, config: Union[Dict[str, Any], PracticeConfig, PracticeTask]) -> PracticeTask:
        if isinstance(config, PracticeTask):
            return config
        if isinstance(config, PracticeConfig):
            practice = config
        elif isinstance(config, dict):
            practice = PracticeConfig.model_validate(config)
        else:
            raise SchemaValidateError(
                f"Unsupported practice config type: {type(config).__name__}",
                action="Please pass a dict or PracticeConfig.",
            )
        inner = self._quant_task_factory.create(practice.task)
        # keep nested config as concrete QuantTaskConfig
        practice.task = inner.config
        return PracticeTask(practice, inner)
