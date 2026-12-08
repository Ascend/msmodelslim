#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
-------------------------------------------------------------------------
Copyright (c) 2026 Huawei Technologies Co., Ltd.
msmodelslim is licensed under Mulan PSL v2.
You can use this software according to the terms and conditions of the Mulan PSL v2.
You may obtain a copy of Mulan PSL v2 at:

         http://license.coscl.org.cn/MulanPSL2

THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
See the Mulan PSL v2 for more details.
-------------------------------------------------------------------------
"""

from typing import List

from pydantic import ConfigDict, Field

from msmodelslim.utils.plugin import TypedConfig

TRAIN_ALGORITHM_PLUGIN_GROUP = "msmodelslim.train_algorithm.plugins"


@TypedConfig.plugin_entry(entry_point_group=TRAIN_ALGORITHM_PLUGIN_GROUP)
class TrainAlgorithmConfig(TypedConfig):
    """QAT 训练算法插件基类，对应 YAML ``algorithm[]`` 的分发入口。"""

    # NOTE: do not use postponed annotations — TypedConfig.detect_type_field needs live Annotated.
    type: TypedConfig.TypeField = Field(
        default="Unknown",
        description="训练量化算法类型，如 paretoq；YAML 须显式指定。",
    )
    include: List[str] = Field(
        default_factory=lambda: ["*"],
        description="参与该算法的模块名模式，默认 *。",
    )
    exclude: List[str] = Field(
        default_factory=list,
        description="排除的模块名模式；优先级高于 include。",
    )
    model_config = ConfigDict(
        extra="forbid",
        validate_by_name=True,
        validate_by_alias=False,
        serialize_by_alias=False,
    )


__all__ = [
    "TRAIN_ALGORITHM_PLUGIN_GROUP",
    "TrainAlgorithmConfig",
]
