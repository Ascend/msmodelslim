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

import pytest

from testing_utils.mock import mock_init_config

mock_init_config()

from msmodelslim.app.weight_convert.application import WeightConvertApplication  # noqa: E402
from msmodelslim.core.const import DeviceType  # noqa: E402
from msmodelslim.core.task.convert.config import ModelslimConvertQuantConfig  # noqa: E402
from msmodelslim.core.task.convert.task import ConvertQuantTask  # noqa: E402
from msmodelslim.utils.exception import SchemaValidateError  # noqa: E402


def _convert_task(spec=None):
    payload = {
        "apiversion": "modelslim_convert",
        "spec": spec
        or {
            "preprocess": [],
            "linears": [
                {
                    "match": ["layers.*.q_proj"],
                    "target": "FLOAT",
                    "route": "auto",
                },
            ],
            "save": [{"type": "ascend_v1"}],
        },
    }
    return ConvertQuantTask(ModelslimConvertQuantConfig.model_validate(payload))


def _make_weight_convert_app(**overrides):
    from msmodelslim.core.task.quant.interface import IQuantTaskFactory

    kwargs = dict(task_factory=MagicMock(spec=IQuantTaskFactory))
    kwargs.update(overrides)
    return WeightConvertApplication(**kwargs)


class TestWeightConvertApplication:
    def test_execute_task_raise_error_when_save_path_none(self):
        service = _make_weight_convert_app()
        with pytest.raises(SchemaValidateError, match="requires save_path") as ctx:
            service.execute_task(
                _convert_task(),
                model_path=Path("/tmp/model"),
                save_path=None,
            )
        assert ctx.value.action

    def test_validate_paths_raise_error_when_save_inside_model(self, tmp_path):
        model_dir = tmp_path / "model"
        model_dir.mkdir()
        save_inside = model_dir / "out"
        save_inside.mkdir()
        service = _make_weight_convert_app()
        with pytest.raises(SchemaValidateError, match="must not be the model_path"):
            service.validate_paths(model_dir, save_inside)

    @patch("msmodelslim.app.weight_convert.application.create_convert_pipeline")
    def test_execute_task_delegate_to_pipeline_when_paths_given(self, mock_factory, tmp_path):
        mock_pipeline = MagicMock()
        mock_factory.return_value = mock_pipeline
        service = _make_weight_convert_app()
        save_path = tmp_path / "out"
        save_path.mkdir()
        service.execute_task(
            _convert_task(),
            model_path=Path("/data/model"),
            save_path=save_path,
            device=DeviceType.NPU,
            device_indices=[0],
        )
        mock_pipeline.run.assert_called_once()

    @patch("msmodelslim.app.weight_convert.application.create_convert_pipeline")
    @patch("msmodelslim.app.weight_convert.application.run_quant_entry_precheck")
    def test_convert_entry_loads_task_and_executes(self, mock_precheck, mock_factory, tmp_path):
        mock_pipeline = MagicMock()
        mock_factory.return_value = mock_pipeline
        model_dir = tmp_path / "model"
        save_dir = tmp_path / "out"
        config_file = tmp_path / "convert.yaml"
        model_dir.mkdir()
        save_dir.mkdir()
        config_file.write_text(
            "apiversion: modelslim_convert\n"
            "spec:\n"
            "  preprocess: []\n"
            "  linears:\n"
            "    - match: [layers.*.q_proj]\n"
            "      target: FLOAT\n"
            "      route: auto\n"
            "  save:\n"
            "    - type: ascend_v1\n",
            encoding="utf-8",
        )
        from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        task = _convert_task()
        task_factory = MagicMock(spec=IQuantTaskFactory)
        task_factory.create.return_value = task
        load_infra = MagicMock(spec=QuantConfigLoadInfra)
        load_infra.load_quant_config.return_value = {"apiversion": "modelslim_convert", "spec": {}}
        app = _make_weight_convert_app(task_factory=task_factory, quant_config_load_infra=load_infra)
        app.convert(
            model_path=str(model_dir),
            save_path=str(save_dir),
            config_path=str(config_file),
            device_type=DeviceType.NPU,
            device_index=[0],
        )
        mock_precheck.assert_called_once()
        mock_pipeline.run.assert_called_once()
        load_infra.load_quant_config.assert_called_once()
        task_factory.create.assert_called_once_with({"apiversion": "modelslim_convert", "spec": {}})
