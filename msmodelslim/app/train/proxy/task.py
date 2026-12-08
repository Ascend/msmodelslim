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

from pathlib import Path

from pydantic import Field

from msmodelslim.utils.exception import SchemaValidateError
from msmodelslim.utils.plugin import TypedConfig
from msmodelslim.utils.plugin.plugin_utils import load_plugin_function
from msmodelslim.utils.security import yaml_safe_load
from msmodelslim.utils.validation.conversion import convert_to_readable_file

TRAIN_TASK_PLUGIN_GROUP = "msmodelslim.train_task.plugins"


@TypedConfig.plugin_entry(entry_point_group=TRAIN_TASK_PLUGIN_GROUP)
class TrainTaskConfig(TypedConfig):
    """Proxy-level train task shell; ``type`` dispatches to backends (e.g. qat)."""

    type: TypedConfig.TypeField = Field(
        default="Unknown",
        description="训练范式：qat 等；YAML 必须显式指定。",
    )


class TrainTask:
    """Proxy recipe: carries typed config for type-based dispatch."""

    def __init__(self, config: TrainTaskConfig):
        self.config = config


def load_train_task_config(config_path: Path) -> TrainTaskConfig:
    """Load one train YAML through the registered ``train_task`` plugin and validate it."""
    resolved_path = convert_to_readable_file(config_path, param_name="config")
    payload = yaml_safe_load(str(resolved_path))
    if not isinstance(payload, dict):
        raise SchemaValidateError("train YAML root must be a mapping")

    task_type = payload.get("type")
    if not isinstance(task_type, str) or not task_type:
        raise SchemaValidateError(
            "train YAML must set type",
            action="Please set type to a registered train task, such as qat.",
        )

    config_cls, _component_cls = load_plugin_function(TRAIN_TASK_PLUGIN_GROUP, task_type)
    config = config_cls.model_validate(payload)
    if not hasattr(config, "train") or not hasattr(config, "dataset"):
        raise SchemaValidateError(
            f"Train task plugin {task_type!r} config must expose train and dataset sections, "
            f"got {type(config).__name__}",
            action="Please make the train task config contain train/dataset sections.",
        )
    return config
