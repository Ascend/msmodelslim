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

from unittest.mock import MagicMock, patch

import pytest

from testing_utils.mock import mock_init_config

mock_init_config()

from msmodelslim.app.quant.llm_quant.dataset_loader_infra import (  # noqa: E402
    DatasetLoaderInfra as LLMDatasetLoaderInfra,
)
from msmodelslim.app.quant.model_quant.application import (  # noqa: E402
    ModelQuantApplication,
    _check_model_type_transformers,
)
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import (  # noqa: E402
    DatasetLoaderInfra as VLMDatasetLoaderInfra,
)
from msmodelslim.core.context import IContextFactory  # noqa: E402
from msmodelslim.core.task.quant.factory import quant_task_payload  # noqa: E402
from msmodelslim.core.task.quant.interface import IQuantTaskFactory  # noqa: E402
from msmodelslim.model import IModelFactory  # noqa: E402
from msmodelslim.utils.exception import EnvError, PrecheckError, SchemaValidateError, ToDoError, UnsupportedError  # noqa: E402


def _make_app(**overrides):
    from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra

    kwargs = dict(
        model_factory=MagicMock(spec=IModelFactory),
        quant_task_factory=MagicMock(spec=IQuantTaskFactory),
        quant_config_load_infra=MagicMock(spec=QuantConfigLoadInfra),
        dataset_loader=MagicMock(spec=LLMDatasetLoaderInfra),
        context_factory=MagicMock(spec=IContextFactory),
        vlm_dataset_loader=MagicMock(spec=VLMDatasetLoaderInfra),
    )
    kwargs.update(overrides)
    return ModelQuantApplication(**kwargs)


class TestQuantTaskPayload:
    def test_payload_keeps_apiversion_and_spec_when_metadata_and_unknown_present(self):
        payload = quant_task_payload(
            {
                "metadata": {"config_id": "x"},
                "apiversion": "modelslim_v1",
                "spec": {"runner": "auto"},
                "extra": 1,
            }
        )
        assert payload == {"apiversion": "modelslim_v1", "spec": {"runner": "auto"}}

    def test_payload_reads_nested_task_when_present(self):
        payload = quant_task_payload(
            {
                "metadata": {"config_id": "x"},
                "task": {"apiversion": "modelslim_v0", "spec": {}, "ignored": True},
            }
        )
        assert payload == {"apiversion": "modelslim_v0", "spec": {}}


class TestModelQuantApplicationInit:
    def test_init_raise_error_when_model_factory_none(self):
        with pytest.raises(ToDoError, match="model_factory is required"):
            _make_app(model_factory=None)

    def test_init_raise_error_when_vlm_dataset_loader_none(self):
        with pytest.raises(ToDoError, match="vlm_dataset_loader is required"):
            _make_app(vlm_dataset_loader=None)

    def test_init_raise_todo_error_when_quant_task_factory_none(self):
        """场景：未注入 quant_task_factory。预期：ToDoError。"""
        with pytest.raises(ToDoError, match="quant_task_factory is required"):
            _make_app(quant_task_factory=None)

    def test_init_raise_todo_error_when_quant_config_load_infra_none(self):
        """场景：未注入 quant_config_load_infra。预期：ToDoError。"""
        with pytest.raises(ToDoError, match="quant_config_load_infra is required"):
            _make_app(quant_config_load_infra=None)

    def test_load_quant_task_uses_load_infra_and_factory_when_path_given(self, tmp_path):
        """场景：从路径加载任务。预期：先 infra.load_quant_config，再 factory.create。"""
        config_path = tmp_path / "task.yaml"
        config_path.write_text("apiversion: modelslim_v1\nspec: {}\n", encoding="utf-8")
        from msmodelslim.app.quant.quant_config_load_infra import QuantConfigLoadInfra

        load_infra = MagicMock(spec=QuantConfigLoadInfra)
        load_infra.load_quant_config.return_value = {"apiversion": "modelslim_v1", "spec": {}}
        task_factory = MagicMock(spec=IQuantTaskFactory)
        expected = MagicMock()
        task_factory.create.return_value = expected

        app = _make_app(quant_config_load_infra=load_infra, quant_task_factory=task_factory)
        result = app.load_quant_task(config_path)

        load_infra.load_quant_config.assert_called_once_with(config_path)
        task_factory.create.assert_called_once_with({"apiversion": "modelslim_v1", "spec": {}})
        assert result is expected


class TestModelQuantApplicationValidate:
    def test_validate_raise_error_when_config_path_missing_in_quant(self, tmp_path):
        model_dir = tmp_path / "model"
        save_dir = tmp_path / "out"
        model_dir.mkdir()
        save_dir.mkdir()
        app = _make_app()
        with pytest.raises((SchemaValidateError, EnvError, PrecheckError), match="config"):
            app.quant(
                model_type="transformers",
                model_path=str(model_dir),
                save_path=str(save_dir),
                config_path=None,
            )

    def test_validate_accept_none_model_type_when_apiversion_convert(self, tmp_path):
        """场景：convert 且 model_type=None。预期：路由 WeightConvert，并注入同一 task_factory。"""
        model_dir = tmp_path / "model"
        save_dir = tmp_path / "out"
        config_file = tmp_path / "convert.yaml"
        model_dir.mkdir()
        save_dir.mkdir()
        config_file.write_text("apiversion: modelslim_convert\n", encoding="utf-8")

        quant_task = MagicMock()
        quant_task.config.apiversion = "modelslim_convert"
        task_factory = MagicMock(spec=IQuantTaskFactory)
        app = _make_app(quant_task_factory=task_factory)

        with patch.object(app, "load_quant_task", return_value=quant_task):
            with patch("msmodelslim.app.quant.model_quant.application.WeightConvertApplication") as mock_convert_cls:
                mock_convert = MagicMock()
                mock_convert_cls.return_value = mock_convert
                with patch("msmodelslim.app.quant.model_quant.application.run_quant_entry_precheck"):
                    app.quant(
                        model_type=None,
                        model_path=str(model_dir),
                        save_path=str(save_dir),
                        config_path=str(config_file),
                    )
                assert mock_convert_cls.call_args.kwargs["task_factory"] is task_factory
                mock_convert.execute_task.assert_called_once()

    def test_validate_raise_error_when_model_type_none_and_not_convert(self, tmp_path):
        model_dir = tmp_path / "model"
        save_dir = tmp_path / "out"
        config_file = tmp_path / "llm.yaml"
        model_dir.mkdir()
        save_dir.mkdir()
        config_file.write_text("apiversion: modelslim_v1\n", encoding="utf-8")

        quant_task = MagicMock()
        quant_task.config.apiversion = "modelslim_v1"

        app = _make_app()
        with patch.object(app, "load_quant_task", return_value=quant_task):
            with patch("msmodelslim.app.quant.model_quant.application.run_quant_entry_precheck"):
                with pytest.raises(
                    SchemaValidateError,
                    match="model_type is required unless config uses apiversion modelslim_convert",
                ):
                    app.quant(
                        model_type=None,
                        model_path=str(model_dir),
                        save_path=str(save_dir),
                        config_path=str(config_file),
                    )


class TestCheckModelTypeTransformers:
    """迁移自旧 naive_quantization.check_model_type_transformers。"""

    def test_raises_when_transformers_and_vlm_apiversion(self):
        adapter = MagicMock()
        adapter.get_model_type.return_value = "transformers"
        with pytest.raises(UnsupportedError, match="VLM"):
            _check_model_type_transformers(adapter, "multimodal_vlm_modelslim_v1")

    def test_raises_when_transformers_and_sd_apiversion(self):
        adapter = MagicMock()
        adapter.get_model_type.return_value = "transformers"
        with pytest.raises(UnsupportedError, match="DiT"):
            _check_model_type_transformers(adapter, "multimodal_sd_modelslim_v1")

    def test_passes_when_transformers_and_modelslim_v1(self):
        adapter = MagicMock()
        adapter.get_model_type.return_value = "transformers"
        _check_model_type_transformers(adapter, "modelslim_v1")

    def test_passes_when_dedicated_model_type_and_vlm_apiversion(self):
        adapter = MagicMock()
        adapter.get_model_type.return_value = "Qwen2.5-VL-7B-Instruct"
        _check_model_type_transformers(adapter, "multimodal_vlm_modelslim_v1")
