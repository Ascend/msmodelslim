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

msmodelslim.core.convert.factory 模块的单元测试
"""

from msmodelslim.core.convert.factory import create_convert_pipeline
from msmodelslim.core.convert.pipeline import ConvertPipeline


class TestCreateConvertPipeline:
    """测试 create_convert_pipeline 工厂函数"""

    def test_create_convert_pipeline_return_pipeline_when_called(self):
        pipeline = create_convert_pipeline()
        assert isinstance(pipeline, ConvertPipeline)
        # 工厂必须让 pipeline 与 executor 复用同一 IRRouter 实例；
        # 该装配不变量无法通过公开 run() 在不执行完整转换的情况下表达，
        # 故此处仅做只读的内部装配观测。
        assert pipeline._executor._router is pipeline._router
