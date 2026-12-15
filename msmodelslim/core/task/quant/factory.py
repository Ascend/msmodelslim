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

from msmodelslim.core.task.quant.interface import IQuantTask, IQuantTaskFactory, QuantTaskConfig
from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.plugin import TypedFactory


def quant_task_payload(raw: dict) -> dict:
    """只保留 QuantTaskConfig 声明的字段。metadata 与其它顶层字段不读取。"""
    source = raw["task"] if isinstance(raw.get("task"), dict) else raw
    return {name: source[name] for name in QuantTaskConfig.model_fields if name in source}


class QuantTaskFactory(IQuantTaskFactory):
    """按 apiversion 从量化任务插件创建 IQuantTask。"""

    def __init__(self):
        self._typed_factory = TypedFactory[IQuantTask](config_base_class=QuantTaskConfig)

    def create(self, config: Union[Dict[str, Any], QuantTaskConfig, IQuantTask]) -> IQuantTask:
        if isinstance(config, IQuantTask):
            return config
        if isinstance(config, dict):
            concrete = QuantTaskConfig.model_validate(config)
        elif isinstance(config, QuantTaskConfig):
            # 基类实例需先 dump 再判别；插件子类已是具体 schema，直接使用。
            # 必须用精确类身份：isinstance 对子类也为 True，无法区分。
            if config.__class__ is QuantTaskConfig:  # pylint: disable=unidiomatic-typecheck
                concrete = QuantTaskConfig.model_validate(config.model_dump())
            else:
                concrete = config
        else:
            raise SchemaValidateError(
                f"Unsupported quant task config type: {type(config).__name__}",
                action="Please pass a dict or QuantTaskConfig.",
            )
        return self._typed_factory.create(concrete)
