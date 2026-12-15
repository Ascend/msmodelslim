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

from unittest.mock import MagicMock

import pytest

from msmodelslim.core.task.practice.config import PracticeConfig
from msmodelslim.core.task.practice.factory import PracticeFactory
from msmodelslim.core.task.practice.task import PracticeTask
from msmodelslim.core.task.quant.interface import IQuantTask, IQuantTaskFactory, QuantTaskConfig
from msmodelslim.utils.exception import SchemaValidateError, ToDoError


def _make_inner_task(apiversion: str = "modelslim_v1"):
    config = MagicMock(spec=QuantTaskConfig)
    config.apiversion = apiversion
    task = MagicMock(spec=IQuantTask)
    task.config = config
    return task


class TestPracticeFactory:
    """测试 PracticeFactory 构造门禁与 create 委托。"""

    def test_init_raises_todo_error_when_quant_task_factory_none(self):
        """场景：未注入 quant_task_factory。预期：ToDoError。"""
        with pytest.raises(ToDoError, match="quant_task_factory is required"):
            PracticeFactory(None)

    def test_init_raises_todo_error_when_quant_task_factory_wrong_type(self):
        """场景：注入非 IQuantTaskFactory。预期：ToDoError。"""
        with pytest.raises(ToDoError, match="quant_task_factory must be IQuantTaskFactory"):
            PracticeFactory(object())

    def test_create_returns_same_instance_when_practice_task_given(self):
        """场景：传入已构造 PracticeTask。预期：原样返回且不调用内层 factory。"""
        quant_task_factory = MagicMock(spec=IQuantTaskFactory)
        practice_task = MagicMock(spec=PracticeTask)
        factory = PracticeFactory(quant_task_factory)

        result = factory.create(practice_task)

        assert result is practice_task
        quant_task_factory.create.assert_not_called()

    def test_create_delegates_inner_task_when_practice_config_given(self):
        """场景：传入 PracticeConfig。预期：委托 quant_task_factory.create 并包装 PracticeTask。"""
        inner = _make_inner_task()
        quant_task_factory = MagicMock(spec=IQuantTaskFactory)
        quant_task_factory.create.return_value = inner
        nested_task = {"apiversion": "modelslim_v1", "spec": {}}
        practice = MagicMock(spec=PracticeConfig)
        practice.task = nested_task
        factory = PracticeFactory(quant_task_factory)

        result = factory.create(practice)

        quant_task_factory.create.assert_called_once_with(nested_task)
        assert isinstance(result, PracticeTask)
        assert result.quant_task is inner
        assert practice.task is inner.config

    def test_create_raises_error_when_config_type_unsupported(self):
        """场景：传入不支持的配置类型。预期：SchemaValidateError。"""
        factory = PracticeFactory(MagicMock(spec=IQuantTaskFactory))
        with pytest.raises(SchemaValidateError, match="Unsupported practice config type"):
            factory.create(123)
