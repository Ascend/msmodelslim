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

import sys
from unittest.mock import MagicMock, patch

import pytest

from testing_utils.mock import mock_init_config

mock_init_config()

# Stub llm_ptq imports so application loads without transformers/accelerate
_mock_anti_pkg = MagicMock()
_mock_anti_pkg.AntiOutlier = MagicMock()
_mock_anti_pkg.AntiOutlierConfig = MagicMock()
sys.modules["msmodelslim.pytorch.llm_ptq.anti_outlier"] = _mock_anti_pkg

_mock_ptq_tools = MagicMock()
_mock_ptq_tools.Calibrator = MagicMock()
_mock_ptq_tools.QuantConfig = MagicMock()
sys.modules["msmodelslim.pytorch.llm_ptq.llm_ptq_tools"] = _mock_ptq_tools

from msmodelslim.app.quant.v0_quant.application import V0QuantApplication  # noqa: E402
from msmodelslim.app.quant.v0_quant.dataset_loader_infra import DatasetLoaderInfra  # noqa: E402
from msmodelslim.app.quant.v0_quant.v0_quant_interface import V0QuantInterface  # noqa: E402
from msmodelslim.core.const import DeviceType  # noqa: E402
from msmodelslim.core.task.quant.interface import QuantTaskConfig  # noqa: E402
from msmodelslim.core.task.quant.v0.config import ModelslimV0QuantConfig  # noqa: E402
from msmodelslim.core.task.quant.v0.task import V0QuantTask  # noqa: E402
from msmodelslim.utils.exception import ToDoError  # noqa: E402


def _as_task(cfg):
    return V0QuantTask(cfg)


class TestV0QuantApplication:
    """Tests for V0QuantApplication."""

    @pytest.fixture
    def service(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        return V0QuantApplication(
            dataset_loader=MagicMock(spec=DatasetLoaderInfra),
            task_factory=MagicMock(spec=IQuantTaskFactory),
        )

    def test_run_warns_when_device_indices_set(self, service):
        """场景：传入 device_indices。预期：warning 后仍完成流水线。"""
        mock_calibrator = MagicMock()
        service.dataset_loader.get_dataset_by_name.return_value = []
        model_adapter = MagicMock(spec=V0QuantInterface)
        model_adapter.load_model.return_value = MagicMock()
        model_adapter.handle_dataset.return_value = []
        model_adapter.uses_image_calib.return_value = False
        quant_config = ModelslimV0QuantConfig.from_base(
            QuantTaskConfig.model_validate(
                {"apiversion": "modelslim_v0", "spec": {"calib_cfg": {}, "calib_dataset": "calib.jsonl"}}
            )
        )
        import msmodelslim.app.quant.v0_quant.application as v0_app

        with (
            patch.object(v0_app, "Calibrator", return_value=mock_calibrator),
            patch.object(v0_app, "get_logger") as mock_get_logger,
        ):
            mock_logger = MagicMock()
            mock_get_logger.return_value = mock_logger
            service.execute_task(
                _as_task(quant_config),
                model_adapter,
                save_path=None,
                device=DeviceType.CPU,
                device_indices=[0, 1],
            )
        messages = [call_args[0][0] for call_args in mock_logger.warning.call_args_list if call_args[0]]
        assert any("Device indices" in message for message in messages)

    def test_quant_process_skips_persist_when_save_path_none(self, service):
        """场景：save_path 为 None。预期：校准后跳过 persist 并返回。"""
        mock_calibrator = MagicMock()
        mock_save_method = MagicMock()
        mock_calibrator.save = mock_save_method
        dataset_loader = MagicMock()
        dataset_loader.get_dataset_by_name.return_value = []
        service.dataset_loader = dataset_loader

        model_adapter = MagicMock(spec=V0QuantInterface)
        model_adapter.load_model.return_value = MagicMock()
        model_adapter.handle_dataset.return_value = []
        model_adapter.uses_image_calib.return_value = False

        quant_config = ModelslimV0QuantConfig.from_base(
            QuantTaskConfig.model_validate(
                {
                    "apiversion": "modelslim_v0",
                    "spec": {"calib_cfg": {}, "calib_dataset": "calib.jsonl"},
                }
            )
        )

        import msmodelslim.app.quant.v0_quant.application as v0_svc

        with patch.object(v0_svc, "Calibrator", return_value=mock_calibrator):
            service.execute_task(_as_task(quant_config), model_adapter, save_path=None, device=DeviceType.CPU)

        mock_calibrator.run.assert_called_once()
        mock_save_method.assert_not_called()

    def test_quant_process_keeps_text_calib_data_unchanged(self, service):
        """场景：现有文本适配器不使用图像校准。预期：保持原校准数据处理行为。"""
        raw_calib_data = (("text",),)
        service.dataset_loader.get_dataset_by_name.return_value = []
        model_adapter = MagicMock(spec=V0QuantInterface)
        model_adapter.handle_dataset.return_value = raw_calib_data
        model_adapter.load_model.return_value = MagicMock()
        model_adapter.uses_image_calib.return_value = False
        quant_config = ModelslimV0QuantConfig.from_base(
            QuantTaskConfig.model_validate(
                {
                    "apiversion": "modelslim_v0",
                    "spec": {"calib_cfg": {}, "calib_dataset": "calib.jsonl"},
                }
            )
        )
        import msmodelslim.app.quant.v0_quant.application as v0_svc

        with (
            patch.object(v0_svc, "normalize_calib_data_for_calibrator") as mock_normalize,
            patch.object(v0_svc, "Calibrator") as mock_calibrator,
        ):
            service.execute_task(_as_task(quant_config), model_adapter, save_path=None, device=DeviceType.CPU)

        mock_normalize.assert_not_called()
        assert mock_calibrator.call_args.kwargs["calib_data"] is raw_calib_data

    def test_quant_process_normalizes_image_calib_data(self, service):
        """场景：多模态适配器使用图像校准。预期：归一化校准数据后再传给 Calibrator。"""
        raw_calib_data = [{"input_ids": 1}]
        normalized_calib_data = [[1]]
        service.dataset_loader.get_dataset_by_name.return_value = []
        model_adapter = MagicMock(spec=V0QuantInterface)
        model_adapter.handle_dataset.return_value = raw_calib_data
        model_adapter.load_model.return_value = MagicMock()
        model_adapter.uses_image_calib.return_value = True
        quant_config = ModelslimV0QuantConfig.from_base(
            QuantTaskConfig.model_validate(
                {
                    "apiversion": "modelslim_v0",
                    "spec": {"calib_cfg": {}, "calib_dataset": "calib.jsonl"},
                }
            )
        )
        import msmodelslim.app.quant.v0_quant.application as v0_svc

        with (
            patch.object(
                v0_svc, "normalize_calib_data_for_calibrator", return_value=normalized_calib_data
            ) as mock_normalize,
            patch.object(v0_svc, "Calibrator") as mock_calibrator,
        ):
            service.execute_task(_as_task(quant_config), model_adapter, save_path=None, device=DeviceType.CPU)

        mock_normalize.assert_called_once_with(raw_calib_data)
        assert mock_calibrator.call_args.kwargs["calib_data"] is normalized_calib_data

    def test_quant_process_calls_save_postprocess(self, service, tmp_path):
        """场景：适配器覆盖流水线保存钩子。预期：persist 后按契约调用。"""
        mock_calibrator = MagicMock()
        service.dataset_loader = MagicMock()
        service.dataset_loader.get_dataset_by_name.return_value = []

        class _Adapter(V0QuantInterface):
            model_path = tmp_path
            model_type = "fake"
            trust_remote_code = False
            called_with = None

            def handle_dataset(self, dataset, device=DeviceType.NPU):
                return []

            def handle_dataset_by_batch(self, dataset, batch_size, device=DeviceType.NPU):
                return []

            def load_model(self, device=DeviceType.NPU):
                return MagicMock()

            def modelslim_v0_save_postprocess(self, save_directory: str) -> None:
                self.called_with = save_directory

        adapter = _Adapter()
        quant_config = ModelslimV0QuantConfig.from_base(
            QuantTaskConfig.model_validate(
                {
                    "apiversion": "modelslim_v0",
                    "spec": {"calib_cfg": {}, "calib_dataset": "calib.jsonl"},
                }
            )
        )
        import msmodelslim.app.quant.v0_quant.application as v0_svc

        with patch.object(v0_svc, "Calibrator", return_value=mock_calibrator), patch.object(v0_svc, "copy_files"):
            service.execute_task(_as_task(quant_config), adapter, save_path=tmp_path, device=DeviceType.CPU)

        assert adapter.called_with == str(tmp_path)

    def test_quant_process_calls_default_save_postprocess(self, service, tmp_path):
        """场景：适配器使用流水线默认空实现。预期：persist 后仍调用该钩子。"""
        mock_calibrator = MagicMock()
        service.dataset_loader = MagicMock()
        service.dataset_loader.get_dataset_by_name.return_value = []

        model_adapter = MagicMock(spec=V0QuantInterface)
        model_adapter.model_path = tmp_path
        model_adapter.load_model.return_value = MagicMock()
        model_adapter.handle_dataset.return_value = []
        model_adapter.uses_image_calib.return_value = False

        quant_config = ModelslimV0QuantConfig.from_base(
            QuantTaskConfig.model_validate(
                {
                    "apiversion": "modelslim_v0",
                    "spec": {"calib_cfg": {}, "calib_dataset": "calib.jsonl"},
                }
            )
        )
        import msmodelslim.app.quant.v0_quant.application as v0_svc

        with patch.object(v0_svc, "Calibrator", return_value=mock_calibrator), patch.object(v0_svc, "copy_files"):
            service.execute_task(_as_task(quant_config), model_adapter, save_path=tmp_path, device=DeviceType.CPU)

        model_adapter.modelslim_v0_save_postprocess.assert_called_once_with(str(tmp_path))


class TestV0QuantApplicationInit:
    def test_init_raise_error_when_dataset_loader_none(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        with pytest.raises(ToDoError, match="dataset_loader is required"):
            V0QuantApplication(
                dataset_loader=None,
                task_factory=MagicMock(spec=IQuantTaskFactory),
            )
