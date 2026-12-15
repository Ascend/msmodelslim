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

from enum import Enum
from typing import List, Literal

from pydantic import Field

from msmodelslim.core.base.protocol import BatchProcessRequest
from msmodelslim.core.quantization_algorithm.base import AutoProcessorConfig, AutoSessionProcessor
from msmodelslim.core.quantization_schema.qal.qregistry import QABCRegistry
from msmodelslim.utils.config_map import ConfigSet
from msmodelslim.utils.exception import UnsupportedError
from msmodelslim.utils.logging import logger_setter

from .attention.processor import AttentionOscarProcessor
from .interface import OscarInterface


class OscarProcessorType(Enum):
    ATTENTION = "attention"


class OscarProcessorConfig(AutoProcessorConfig):
    """OSCAR 离线旋转处理器配置；目标层与折叠策略由模型 adapter 声明。"""

    type: Literal["oscar"] = Field(default="oscar", description="处理器类型，固定为 `oscar`。")
    include: List[str] = Field(default_factory=list, description="参与 OSCAR 的模块名模式；为空表示全部")
    exclude: List[str] = Field(default_factory=list, description="排除的模块名模式，优先级高于 include")


@QABCRegistry.register(dispatch_key=OscarProcessorConfig, abc_class=AutoSessionProcessor)
@logger_setter(prefix="msmodelslim.core.quantization_algorithm.oscar")
class OscarProcessor(AutoSessionProcessor):
    """Public OSCAR flow: phase dispatch; attention-specific work lives in attention/processor."""

    def __init__(self, model, config, adapter=None, **kwargs):
        super().__init__(model)
        if not isinstance(adapter, OscarInterface):
            raise UnsupportedError(
                f"{adapter.__class__.__name__} does not implement OscarInterface",
                action="Please implement get_oscar_info, prepare_fold and inject_oscar_placeholders",
            )
        self.config = config
        self.model = model
        self.handlers = {
            OscarProcessorType.ATTENTION: AttentionOscarProcessor(
                model,
                adapter,
                ConfigSet(config.include) if config.include else ConfigSet(["*"]),
                ConfigSet(config.exclude) if config.exclude else ConfigSet([]),
            )
        }

    def is_data_free(self) -> bool:
        return False

    def need_kv_cache(self) -> bool:
        return False

    def support_distributed(self) -> bool:
        return False

    def preprocess(self, request: BatchProcessRequest) -> None:
        for handler in self.handlers.values():
            handler.preprocess(request)

    def postprocess(self, request: BatchProcessRequest) -> None:
        for handler in self.handlers.values():
            handler.postprocess(request)

    def post_run(self) -> None:
        for handler in self.handlers.values():
            handler.post_run()
