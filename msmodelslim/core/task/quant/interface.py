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

from abc import ABC, abstractmethod
from typing import Any, Dict, Union

from pydantic import ConfigDict, Field

from msmodelslim.utils.plugin import TypedConfig

QUANT_TASK_PLUGIN_GROUP = "msmodelslim.quant_task.plugins"


@TypedConfig.plugin_entry(entry_point_group=QUANT_TASK_PLUGIN_GROUP)
class QuantTaskConfig(TypedConfig):
    """量化任务配置：apiversion + spec。新的量化任务插件继承本配置并注册 apiversion。

    - 在本类上 model_validate({apiversion, spec, ...}) 时，按 apiversion 懒加载
      已注册插件并以其 schema 校验；
    - 插件类自身 model_validate 不触发判别（机制防递归）。
    """

    apiversion: TypedConfig.TypeField = Field(
        default="Unknown",
        description="API 版本（任务类型），决定 spec 的结构：modelslim_v1、multimodal_vlm_modelslim_v1、"
        "multimodal_sd_modelslim_v1、modelslim_convert、modelslim_v0；YAML 中必须显式指定。",
    )
    spec: object = Field(default_factory=dict, description="任务规格，结构随 apiversion 而定。")

    model_config = ConfigDict(extra="allow")


class IQuantTask(ABC):
    """量化任务协议：持有量化任务配置。"""

    @property
    @abstractmethod
    def config(self) -> QuantTaskConfig:
        """本任务的量化配置。"""
        ...


class IQuantTaskFactory(ABC):
    """配置 → IQuantTask（由 QuantTaskFactory 按 apiversion 分派）。路径加载见 QuantConfigLoadInfra。"""

    @abstractmethod
    def create(self, config: Union[Dict[str, Any], QuantTaskConfig, IQuantTask]) -> IQuantTask: ...


__all__ = ["QUANT_TASK_PLUGIN_GROUP", "QuantTaskConfig", "IQuantTask", "IQuantTaskFactory"]
