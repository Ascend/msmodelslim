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

from msmodelslim.core.task.practice.config import PracticeConfig
from msmodelslim.core.task.quant.interface import IQuantTask


class PracticeTask:
    """最佳实践任务：持有 PracticeConfig，并组合内嵌 IQuantTask。不继承 IQuantTask。"""

    def __init__(self, config: PracticeConfig, inner_task: IQuantTask):
        self._config = config
        self._inner_task = inner_task

    @property
    def config(self) -> PracticeConfig:
        return self._config

    @property
    def quant_task(self) -> IQuantTask:
        return self._inner_task
