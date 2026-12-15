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

from msmodelslim.core.task.quant.interface import QuantTaskConfig


class TestQuantTaskConfig:
    def test_defaults_when_minimal_constructed(self):
        cfg = QuantTaskConfig.model_construct(apiversion="test_v1")
        assert cfg.apiversion == "test_v1"
        assert cfg.spec == {}

    def test_allows_extra_fields_when_provided(self):
        cfg = QuantTaskConfig.model_construct(apiversion="v1", custom_field=42)
        assert cfg.custom_field == 42
