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

from msmodelslim.core.runner.pipeline_interface import PipelineInterface as _RunnerPipelineInterface


class VLMQuantInterface(_RunnerPipelineInterface):
    """VLM（multimodal_vlm_modelslim_v1）量化的模型适配接口。

    继承 runner 的 PipelineInterface；旧名 ``ModelSlimPipelineInterfaceV1`` 由
    ``interface_hub`` 合并 LLM/VLM 两协议后统一导出。
    """
