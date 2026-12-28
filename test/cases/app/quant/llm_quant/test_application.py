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

from msmodelslim.app.quant.llm_quant.application import LLMQuantApplication  # noqa: E402
from msmodelslim.app.quant.llm_quant.dataset_loader_infra import DatasetLoaderInfra  # noqa: E402
from msmodelslim.core.quantization_format.ascendV1_format.save import AscendV1Config, MindIEFormatConfig  # noqa: E402
from msmodelslim.core.context import IContextFactory  # noqa: E402
from msmodelslim.core.task.quant.llm.task import LLMQuantTask  # noqa: E402
from msmodelslim.core.quantization_format.base import QuantFormatConfig  # noqa: E402
from msmodelslim.core.devkit.save import QuantSaveProcessorConfig  # noqa: E402
from msmodelslim.app.quant.common.quant_summary.quant_summary_hook import QuantSummaryHook, summary_state  # noqa: E402
from msmodelslim.utils.exception import ToDoError  # noqa: E402


def _as_task(cfg):
    task = MagicMock(spec=LLMQuantTask)
    task.config = cfg
    return task


def _make_llm_app(**overrides):
    from msmodelslim.core.task.quant.interface import IQuantTaskFactory

    kwargs = dict(
        dataset_loader=MagicMock(spec=DatasetLoaderInfra),
        context_factory=MagicMock(spec=IContextFactory),
        task_factory=MagicMock(spec=IQuantTaskFactory),
    )
    kwargs.update(overrides)
    return LLMQuantApplication(**kwargs)


class TestLLMQuantApplication:
    """Tests for LLMQuantApplication._build_save_processor_config."""

    @pytest.fixture
    def service(self):
        return _make_llm_app()

    def _format_mock(self, fmt_type: str):
        fmt = MagicMock()
        fmt.type = fmt_type
        fmt.model_dump.return_value = {"type": fmt_type, "part_file_size": 4}
        return fmt

    def test_build_save_processor_config_returns_ascendv1_when_type_ascendv1_saver(self, service):
        """场景：format type 为 ascendv1_saver。预期：返回 AscendV1Config 并设置 save_directory。"""
        save_path = Path("/tmp/save")
        proc = service.build_save_processor_config(self._format_mock("ascendv1_saver"), save_path)
        assert isinstance(proc, AscendV1Config)
        assert proc.save_directory == str(save_path)

    def test_build_save_processor_config_returns_mindie_when_type_mindie_format_saver(self, service):
        """场景：format type 为 mindie_format_saver。预期：返回 MindIEFormatConfig。"""
        out = Path("/out")
        proc = service.build_save_processor_config(self._format_mock("mindie_format_saver"), out)
        assert isinstance(proc, MindIEFormatConfig)
        assert Path(proc.save_directory) == out

    def test_build_save_processor_config_returns_quant_save_when_unknown_type(self, service):
        """场景：未知 format type。预期：回退为 QuantSaveProcessorConfig。"""
        fmt = QuantFormatConfig()
        fallback = Path("/fallback")
        proc = service.build_save_processor_config(fmt, fallback)
        assert isinstance(proc, QuantSaveProcessorConfig)
        assert proc.format is fmt
        assert Path(proc.save_directory) == fallback


class TestLLMQuantApplicationChooseRunner:
    """Tests for _choose_runner_type."""

    @pytest.fixture
    def service(self):
        return _make_llm_app()

    def _spec(self, runner):
        spec = MagicMock()
        spec.runner = runner
        return spec

    def test_choose_runner_returns_model_wise_when_configured(self, service):
        from msmodelslim.core.const import RunnerType

        cfg = MagicMock()
        cfg.spec = self._spec(RunnerType.MODEL_WISE)
        assert service.choose_runner_type(cfg, MagicMock()) == RunnerType.MODEL_WISE

    def test_choose_runner_type_keep_model_wise_and_warn_when_multi_device(self, service, caplog):
        """迁移自 master bugfix：model_wise 无法兑现多卡 device_indices，须告警且仍返回 MODEL_WISE。"""
        import logging

        from msmodelslim.core.const import RunnerType

        cfg = MagicMock()
        cfg.spec = self._spec(RunnerType.MODEL_WISE)
        with caplog.at_level(logging.WARNING):
            result = service.choose_runner_type(cfg, MagicMock(), device_indices=[0, 7])
        assert result == RunnerType.MODEL_WISE
        assert any("cannot honor specified devices" in r.message for r in caplog.records)

    def test_choose_runner_returns_dp_layer_wise_when_auto_multi_device(self, service):
        from msmodelslim.core.const import RunnerType

        cfg = MagicMock()
        cfg.spec = self._spec(RunnerType.AUTO)
        assert service.choose_runner_type(cfg, MagicMock(), device_indices=[0, 1]) == RunnerType.DP_LAYER_WISE

    def test_prepare_runtime_set_npu_device_when_indices_given(self, service):
        """迁移自 master bugfix：seed_all 前先绑到目标卡，避免默认 NPU:0 lazy init。"""
        from msmodelslim.core.const import DeviceType

        mock_npu = MagicMock()
        with (
            patch("msmodelslim.app.quant.llm_quant.application.torch") as mock_torch,
            patch("msmodelslim.app.quant.llm_quant.application.seed_all"),
        ):
            mock_torch.npu = mock_npu
            service.prepare_runtime(DeviceType.NPU, device_indices=[6])
        mock_npu.set_device.assert_called_once_with("npu:6")
        mock_npu.set_compile_mode.assert_called_once_with(jit_compile=False)


class TestLLMQuantApplicationQuantProcess:
    """Tests for quant_process with mocked runner and context."""

    @pytest.fixture
    def service(self):
        ctx = MagicMock()
        factory = MagicMock(spec=IContextFactory)
        factory.create.return_value = ctx
        svc = _make_llm_app(context_factory=factory)
        svc.dataset_loader.get_dataset_by_name.return_value = []
        return svc

    def _quant_config(self):
        from msmodelslim.core.const import RunnerType
        from msmodelslim.core.task.quant.llm.config import ModelslimV1QuantConfig

        spec = MagicMock()
        spec.runner = RunnerType.LAYER_WISE
        spec.prior = []
        spec.process = []
        spec.save = []
        spec.dataset = "ds"
        cfg = MagicMock(spec=ModelslimV1QuantConfig)
        cfg.spec = spec
        return cfg

    @patch("msmodelslim.app.quant.llm_quant.application.finish_summaries")
    @patch("msmodelslim.app.quant.llm_quant.application.LayerWiseRunner")
    @patch("msmodelslim.app.quant.llm_quant.application.ContextManager")
    def test_quant_process_runs_layer_wise_runner_when_configured(
        self, mock_ctx_mgr, mock_runner_cls, mock_finish, service
    ):
        """场景：LAYER_WISE runner。预期：主阶段挂 summary observer、run 不传 context，并 finish summary。"""
        mock_runner = MagicMock()
        mock_runner_cls.return_value = mock_runner
        adapter = MagicMock()
        adapter.model_path = "/mock/model"
        service.execute_task(_as_task(self._quant_config()), adapter, None, device=MagicMock())
        mock_runner.run.assert_called_once()
        assert "context" not in mock_runner.run.call_args.kwargs
        mock_runner.add_hook.assert_called_once()
        observer = mock_runner.add_hook.call_args.args[0]
        assert isinstance(observer, QuantSummaryHook)
        assert observer._model_path == "/mock/model"
        assert len(observer.summaries) == 4
        mock_finish.assert_called_once_with(
            observer.summaries,
            summary_state(service.context_factory.create.return_value),
            title="QUANTIZATION SUMMARY",
        )
        mock_ctx_mgr.assert_called_once()

    @patch("msmodelslim.app.quant.llm_quant.application.seed_all")
    @patch("msmodelslim.app.quant.llm_quant.application.LayerWiseRunner")
    @patch("msmodelslim.app.quant.llm_quant.application.ContextManager")
    def test_quant_process_clears_safetensors_when_save_path_exists(
        self, mock_ctx_mgr, mock_runner_cls, mock_seed, service, tmp_path
    ):
        """场景：save_path 下已有 safetensors。预期：清理后执行量化。"""
        stale = tmp_path / "old.safetensors"
        stale.write_bytes(b"x")
        mock_runner_cls.return_value = MagicMock()
        service.execute_task(_as_task(self._quant_config()), MagicMock(), tmp_path, device=MagicMock())
        assert not stale.exists()

    @patch("msmodelslim.app.quant.llm_quant.application.seed_all")
    @patch("msmodelslim.app.quant.llm_quant.application.DPLayerWiseRunner")
    @patch("msmodelslim.app.quant.llm_quant.application.ContextManager")
    def test_quant_process_uses_dp_runner_when_dp_layer_wise(self, mock_ctx_mgr, mock_dp_cls, mock_seed, service):
        """场景：runner=DP_LAYER_WISE。预期：DPLayerWiseRunner 被实例化。"""
        from msmodelslim.core.const import RunnerType

        cfg = self._quant_config()
        cfg.spec.runner = RunnerType.DP_LAYER_WISE
        mock_dp_cls.return_value = MagicMock()
        service.execute_task(_as_task(cfg), MagicMock(), None, device=MagicMock(), device_indices=[0, 1])
        mock_dp_cls.assert_called_once()


class TestLLMQuantApplicationInit:
    def test_init_raise_error_when_dataset_loader_none(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        with pytest.raises(ToDoError, match="dataset_loader is required"):
            LLMQuantApplication(
                dataset_loader=None,
                context_factory=MagicMock(spec=IContextFactory),
                task_factory=MagicMock(spec=IQuantTaskFactory),
            )

    def test_init_raise_error_when_context_factory_none(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        with pytest.raises(ToDoError, match="context_factory is required"):
            LLMQuantApplication(
                dataset_loader=MagicMock(spec=DatasetLoaderInfra),
                context_factory=None,
                task_factory=MagicMock(spec=IQuantTaskFactory),
            )

    def test_init_raise_error_when_dataset_loader_wrong_type(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        with pytest.raises(ToDoError, match="dataset_loader must be DatasetLoaderInfra"):
            LLMQuantApplication(
                dataset_loader=object(),
                context_factory=MagicMock(spec=IContextFactory),
                task_factory=MagicMock(spec=IQuantTaskFactory),
            )
