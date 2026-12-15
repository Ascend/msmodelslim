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
from typing import Any, Dict

from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra
from msmodelslim.core.task.quant.factory import quant_task_payload
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.security import yaml_safe_load


class YamlQuantConfigLoader(QuantConfigLoadInfra):
    """从 YAML 路径加载量化任务配置（忽略 metadata 等非任务字段）。"""

    def load_quant_config(self, config_path: Path) -> Dict[str, Any]:
        raw = yaml_safe_load(str(config_path))
        if not isinstance(raw, dict):
            raise SchemaValidateError(
                "quant config must be a mapping",
                action="Please provide a YAML object with apiversion and spec.",
            )
        return quant_task_payload(raw)
