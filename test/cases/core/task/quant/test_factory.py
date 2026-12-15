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

from typing import Literal

import pytest

from msmodelslim.core.task.quant.factory import QuantTaskFactory
from msmodelslim.core.task.quant.interface import IQuantTask, QuantTaskConfig
from msmodelslim.utils.exception import SchemaValidateError, UnsupportedError
from msmodelslim.utils.plugin.plugin_utils import register_plugin


class _UtQuantConfig(QuantTaskConfig):
    apiversion: Literal["ut_quant_task"] = "ut_quant_task"
    spec: dict = {}


class _UtQuantTask(IQuantTask):
    def __init__(self, config: QuantTaskConfig):
        self._config = config

    @property
    def config(self) -> QuantTaskConfig:
        return self._config


def _get_plugin():
    return _UtQuantConfig, _UtQuantTask


@pytest.fixture
def quant_task_factory():
    register_plugin(_get_plugin)
    return QuantTaskFactory()


class TestQuantTaskFactory:
    """测试 QuantTaskFactory.create：判别配置并创建插件任务。"""

    def test_create_returns_registered_task_when_dict_has_apiversion(  # pylint: disable=redefined-outer-name
        self, quant_task_factory
    ):
        """场景：dict 含已注册 apiversion。预期：返回对应 IQuantTask。"""
        task = quant_task_factory.create(
            {
                "apiversion": "ut_quant_task",
                "spec": {},
            }
        )
        assert isinstance(task, _UtQuantTask)
        assert task.config.apiversion == "ut_quant_task"

    def test_create_returns_same_instance_when_task_given(  # pylint: disable=redefined-outer-name
        self, quant_task_factory
    ):
        """场景：传入已有 IQuantTask。预期：原样返回。"""
        existing = _UtQuantTask(_UtQuantConfig())
        assert quant_task_factory.create(existing) is existing

    def test_create_returns_registered_task_when_base_config_given(  # pylint: disable=redefined-outer-name
        self, quant_task_factory
    ):
        """场景：传入基类 QuantTaskConfig。预期：按 apiversion 判别后创建任务。"""
        base = QuantTaskConfig.model_construct(apiversion="ut_quant_task", spec={})
        task = quant_task_factory.create(base)
        assert isinstance(task, _UtQuantTask)

    def test_create_raises_when_apiversion_unregistered(  # pylint: disable=redefined-outer-name
        self, quant_task_factory
    ):
        """场景：apiversion 未注册。预期：UnsupportedError。"""
        with pytest.raises(UnsupportedError):
            quant_task_factory.create({"apiversion": "not_a_registered_task", "spec": {}})

    def test_create_raises_error_when_config_type_unsupported(  # pylint: disable=redefined-outer-name
        self, quant_task_factory
    ):
        """场景：配置类型非法。预期：SchemaValidateError。"""
        with pytest.raises(SchemaValidateError, match="Unsupported quant task config type"):
            quant_task_factory.create(123)
