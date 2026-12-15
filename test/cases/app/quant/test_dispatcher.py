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
from unittest.mock import MagicMock, patch

from testing_utils.mock import mock_init_config

mock_init_config()

import pytest  # noqa: E402

from msmodelslim.app.quant.dispatcher import (  # noqa: E402
    CONVERT_APIVERSION,
    QuantDispatcher,
    require_supported_apiversion,
)
from msmodelslim.app.quant.llm_quant.dataset_loader_infra import (  # noqa: E402
    DatasetLoaderInfra as LLMDatasetLoaderInfra,
)
from msmodelslim.app.quant.v0_quant.v0_quant_interface import V0QuantInterface  # noqa: E402
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import (  # noqa: E402
    DatasetLoaderInfra as VLMDatasetLoaderInfra,
)
from msmodelslim.core.const import DeviceType  # noqa: E402
from msmodelslim.core.context import IContextFactory  # noqa: E402
from msmodelslim.core.task.quant.interface import IQuantTaskFactory  # noqa: E402
from msmodelslim.core.task.quant.llm.config import ModelslimV1QuantConfig  # noqa: E402
from msmodelslim.core.task.quant.llm.task import LLMQuantTask  # noqa: E402
from msmodelslim.core.task.quant.v0.config import ModelslimV0QuantConfig  # noqa: E402
from msmodelslim.core.task.quant.v0.task import V0QuantTask  # noqa: E402
from msmodelslim.utils.exception import ToDoError, UnsupportedError  # noqa: E402


def _make_dispatcher(**overrides):
    kwargs = dict(
        dataset_loader=MagicMock(spec=LLMDatasetLoaderInfra),
        context_factory=MagicMock(spec=IContextFactory),
        vlm_dataset_loader=MagicMock(spec=VLMDatasetLoaderInfra),
        task_factory=MagicMock(spec=IQuantTaskFactory),
    )
    kwargs.update(overrides)
    return QuantDispatcher(**kwargs)


def _llm_task():
    cfg = ModelslimV1QuantConfig.model_validate({"apiversion": "modelslim_v1", "spec": {}})
    return LLMQuantTask(cfg)


def _v0_task():
    cfg = ModelslimV0QuantConfig.model_validate({"apiversion": "modelslim_v0", "spec": {}})
    return V0QuantTask(cfg)


class TestRequireSupportedApiversion:
    def test_accepts_registered_quant_apiversion(self):
        require_supported_apiversion("modelslim_v1")

    def test_accepts_convert_apiversion(self):
        require_supported_apiversion(CONVERT_APIVERSION)

    def test_raises_unsupported_when_unknown(self):
        with pytest.raises(UnsupportedError) as ctx:
            require_supported_apiversion("not_a_real_apiversion")
        assert "Please install plugin before using." in str(ctx.value)


class TestQuantDispatcher:
    """Tests for QuantDispatcher registry dispatch."""

    def test_execute_task_raises_todo_when_apiversion_not_in_registry(self):
        dispatcher = _make_dispatcher()
        task = MagicMock()
        task.config.apiversion = CONVERT_APIVERSION
        with pytest.raises(ToDoError) as ctx:
            dispatcher.execute_task(task=task, model_adapter=MagicMock())
        assert "QuantDispatcher has no Application" in str(ctx.value)
        assert CONVERT_APIVERSION in str(ctx.value)

    def test_run_creates_app_and_delegates(self):
        app_cls = MagicMock()
        app = MagicMock()
        app_cls.return_value = app
        with patch.dict(
            "msmodelslim.app.quant.dispatcher.APP_REGISTRY",
            {"modelslim_v1": lambda: app_cls},
        ):
            dispatcher = _make_dispatcher()
            task = _llm_task()
            model_adapter = MagicMock()
            save_path = Path("/tmp/out")
            dispatcher.execute_task(
                task=task,
                model_adapter=model_adapter,
                save_path=save_path,
                device=DeviceType.NPU,
                device_indices=[0],
            )
            app_cls.assert_called_once()
            assert app_cls.call_args.kwargs["task_factory"] is dispatcher.task_factory
            app.execute_task.assert_called_once_with(
                task=task,
                model_adapter=model_adapter,
                save_path=save_path,
                device=DeviceType.NPU,
                device_indices=[0],
            )

    def test_run_reuses_cached_app_when_same_apiversion(self):
        app_cls = MagicMock()
        app = MagicMock()
        app_cls.return_value = app
        with patch.dict(
            "msmodelslim.app.quant.dispatcher.APP_REGISTRY",
            {"modelslim_v0": lambda: app_cls},
        ):
            dispatcher = _make_dispatcher()
            task = _v0_task()
            model_adapter = MagicMock(spec=V0QuantInterface)
            model_adapter.uses_image_calib.return_value = False
            dispatcher.execute_task(task=task, model_adapter=model_adapter)
            dispatcher.execute_task(task=task, model_adapter=model_adapter)
            assert app_cls.call_count == 1

    def test_dataset_loader_for_apiversion_returns_vlm_loader_when_multimodal_vlm(self):
        vlm_loader = MagicMock(spec=VLMDatasetLoaderInfra)
        default_loader = MagicMock(spec=LLMDatasetLoaderInfra)
        dispatcher = _make_dispatcher(
            dataset_loader=default_loader,
            vlm_dataset_loader=vlm_loader,
        )
        assert dispatcher._dataset_loader_for_apiversion("multimodal_vlm_modelslim_v1") is vlm_loader

    def test_dataset_loader_for_apiversion_returns_default_for_llm(self):
        default_loader = MagicMock(spec=LLMDatasetLoaderInfra)
        dispatcher = _make_dispatcher(dataset_loader=default_loader)
        assert dispatcher._dataset_loader_for_apiversion("modelslim_v1") is default_loader

    def test_dataset_loader_for_apiversion_uses_vlm_when_v0_image_calib(self):
        vlm_loader = MagicMock(spec=VLMDatasetLoaderInfra)
        default_loader = MagicMock(spec=LLMDatasetLoaderInfra)
        dispatcher = _make_dispatcher(
            dataset_loader=default_loader,
            vlm_dataset_loader=vlm_loader,
        )
        adapter = MagicMock(spec=V0QuantInterface)
        adapter.uses_image_calib.return_value = True
        assert dispatcher._dataset_loader_for_apiversion("modelslim_v0", adapter) is vlm_loader
