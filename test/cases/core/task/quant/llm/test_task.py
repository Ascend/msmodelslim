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

from msmodelslim.core.task.quant.interface import IQuantTask
from msmodelslim.core.task.quant.llm.config import ModelslimV1QuantConfig
from msmodelslim.core.task.quant.llm.task import LLMQuantTask


class TestLLMQuantTask:
    def test_holds_config(self):
        cfg = ModelslimV1QuantConfig.model_validate({"apiversion": "modelslim_v1", "spec": {}})
        task = LLMQuantTask(cfg)
        assert isinstance(task, IQuantTask)
        assert task.config is cfg
