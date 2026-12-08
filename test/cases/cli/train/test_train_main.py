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

from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

from msmodelslim.cli.train.__main__ import main
from msmodelslim.core.const import DeviceType


def _make_args(**overrides):
    defaults = dict(
        model_type="Qwen3-32B",
        model_path="/fake/model",
        save_path="/fake/save",
        config="/fake/qat.yaml",
        device="npu",
        device_id=None,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


@patch("msmodelslim.cli.train.__main__.TrainLauncher")
@patch("msmodelslim.cli.train.__main__.PluginModelFactory")
@patch("msmodelslim.cli.train.__main__.TrainProxyApplication")
def test_main_dispatches_to_train_proxy_application(mock_app_cls, mock_factory_cls, mock_launcher_cls):
    app = MagicMock()
    mock_app_cls.return_value = app

    main(_make_args(device_id=[0, 1, 2, 3]))

    mock_app_cls.assert_called_once_with(
        model_factory=mock_factory_cls.return_value,
        train_launcher=mock_launcher_cls.return_value,
    )
    app.run.assert_called_once_with(
        config_path=Path("/fake/qat.yaml"),
        model_path=Path("/fake/model"),
        save_path=Path("/fake/save"),
        device=DeviceType.NPU,
        device_indices=[0, 1, 2, 3],
        model_type="Qwen3-32B",
    )


@patch("msmodelslim.cli.train.__main__.TrainLauncher")
@patch("msmodelslim.cli.train.__main__.PluginModelFactory")
@patch("msmodelslim.cli.train.__main__.TrainProxyApplication")
def test_main_passes_cpu_without_device_indices(mock_app_cls, _mock_factory_cls, _mock_launcher_cls):
    app = MagicMock()
    mock_app_cls.return_value = app

    main(_make_args(device="cpu"))

    call_kwargs = app.run.call_args.kwargs
    assert call_kwargs["device"] == DeviceType.CPU
    assert call_kwargs["device_indices"] is None


@patch("msmodelslim.cli.train.__main__.TrainLauncher")
@patch("msmodelslim.cli.train.__main__.PluginModelFactory")
@patch("msmodelslim.cli.train.__main__.TrainProxyApplication")
def test_main_supports_legacy_inline_device_indices(mock_app_cls, _mock_factory_cls, _mock_launcher_cls):
    app = MagicMock()
    mock_app_cls.return_value = app

    main(_make_args(device="npu:0,2"))

    call_kwargs = app.run.call_args.kwargs
    assert call_kwargs["device"] == DeviceType.NPU
    assert call_kwargs["device_indices"] == [0, 2]
