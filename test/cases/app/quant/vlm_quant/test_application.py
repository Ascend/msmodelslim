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

# pylint: disable=duplicate-code

from pathlib import Path
from typing import List
from unittest.mock import MagicMock, Mock, call, patch

import pytest

from testing_utils.mock import mock_init_config

mock_init_config()

from msmodelslim.app.quant.vlm_quant.application import VlmQuantApplication  # noqa: E402
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import DatasetLoaderInfra  # noqa: E402
from msmodelslim.core.const import DeviceType, RunnerType  # noqa: E402
from msmodelslim.core.context import IContextFactory  # noqa: E402
from msmodelslim.app.quant.common.quant_summary.quant_summary_hook import summary_state  # noqa: E402
from msmodelslim.core.runner.optional_interface import LayerWiseOffloadOptionalInterface  # noqa: E402
from msmodelslim.core.runner.pipeline_interface import PipelineInterface  # noqa: E402
from msmodelslim.core.task.quant.vlm.task import VlmQuantTask  # noqa: E402


def _as_task(cfg):
    task = MagicMock(spec=VlmQuantTask)
    task.config = cfg
    return task


class _StubVlmDatasetLoader(DatasetLoaderInfra):
    """可过构造期 isinstance，并允许写入 default_text。"""

    def __init__(self):
        self.default_text = None
        self.get_dataset_by_name_mock = Mock(return_value=[{"text": "hello"}])

    def get_dataset_by_name(self, dataset_id: str):
        return self.get_dataset_by_name_mock(dataset_id)


class TestVlmQuantApplication:  # pylint: disable=attribute-defined-outside-init
    """测试 `VlmQuantApplication` 的关键行为。"""

    def setup_method(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        self.dataset_loader = _StubVlmDatasetLoader()
        # quant_process 会对加载结果做非空 text 校验，mock 需返回带 text 的样本列表
        self.mock_dataset = [{"text": "hello"}]
        self.dataset_loader.get_dataset_by_name_mock.return_value = self.mock_dataset

        # 应用初始化只消费任务配置中的 apiversion，不是完整 QuantConfig
        self.context_factory = Mock(spec=IContextFactory)

        self.service = VlmQuantApplication(
            dataset_loader=self.dataset_loader,
            context_factory=self.context_factory,
            task_factory=MagicMock(spec=IQuantTaskFactory),
        )

        # 模型适配器使用 PipelineInterface 的 spec，确保类型检查分支可被命中
        self.model_adapter = Mock(spec=PipelineInterface)

        # 公共参数
        self.save_path = Path("/tmp/quant")
        self.device = DeviceType.NPU

    @patch("msmodelslim.app.quant.vlm_quant.application.seed_all")
    def test_quant_process_raises_when_loaded_sample_text_missing(self, mock_seed_all):
        """加载后的校准样本若缺少非空 text，应在进入 runner 前失败。"""
        from msmodelslim.utils.exception import InvalidDatasetError

        self.dataset_loader.get_dataset_by_name_mock.return_value = [{"text": ""}]
        spec = Mock()
        spec.dataset = "empty_text_dataset"
        spec.default_text = "unused"
        spec.process = []
        spec.save = []
        spec.runner = RunnerType.LAYER_WISE
        quant_cfg = Mock()
        quant_cfg.spec = spec

        with pytest.raises(InvalidDatasetError) as exc_info:
            self.service.execute_task(
                _as_task(quant_cfg),
                model_adapter=self.model_adapter,
                save_path=None,
                device=DeviceType.CPU,
            )
        assert "text data is missing" in str(exc_info.value)

    @pytest.mark.parametrize(
        "runner_value, device_indices, expected_type",
        [
            (RunnerType.LAYER_WISE, None, RunnerType.LAYER_WISE),
            (RunnerType.LAYER_WISE, [0, 1], RunnerType.LAYER_WISE),
            (RunnerType.DP_LAYER_WISE, [0, 1], RunnerType.DP_LAYER_WISE),
            (RunnerType.AUTO, [0, 1, 2], RunnerType.DP_LAYER_WISE),
            (RunnerType.AUTO, [0], RunnerType.LAYER_WISE),
            (RunnerType.AUTO, None, RunnerType.LAYER_WISE),
            (RunnerType.MODEL_WISE, None, RunnerType.LAYER_WISE),
            ("unknown", None, RunnerType.LAYER_WISE),
        ],
    )
    @patch("msmodelslim.app.quant.vlm_quant.application.get_logger")
    def test_choose_runner_type_with_logging(self, mock_get_logger, runner_value, device_indices, expected_type):
        """覆盖 `_choose_runner_type` 的 DP / 单卡 / model_wise 回退分支。"""
        quant_cfg = MagicMock()
        quant_cfg.spec.runner = runner_value

        adapter = Mock(spec=PipelineInterface)
        result = self.service.choose_runner_type(quant_cfg, adapter, device_indices)

        assert result == expected_type
        mock_logger = mock_get_logger.return_value
        assert mock_logger.info.called or mock_logger.warning.called

    def test_prepare_runtime_set_npu_device_when_indices_given(self):
        """迁移自 master bugfix：seed_all 前先绑到目标卡，避免默认 NPU:0 lazy init。"""
        mock_npu = MagicMock()
        with (
            patch("msmodelslim.app.quant.vlm_quant.application.torch") as mock_torch,
            patch("msmodelslim.app.quant.vlm_quant.application.seed_all"),
        ):
            mock_torch.npu = mock_npu
            self.service.prepare_runtime(DeviceType.NPU, device_indices=[6])
        mock_npu.set_device.assert_called_once_with("npu:6")
        mock_npu.set_compile_mode.assert_called_once_with(jit_compile=False)

    @patch("msmodelslim.app.quant.vlm_quant.application.finish_summaries")
    @patch("msmodelslim.app.quant.vlm_quant.application.get_logger")
    @patch("msmodelslim.app.quant.vlm_quant.application.LayerWiseRunner")
    @patch("msmodelslim.app.quant.vlm_quant.application.torch")
    @patch("msmodelslim.app.quant.vlm_quant.application.seed_all")
    def test_quant_process_full_flow_with_save_path_and_npu(
        self,
        mock_seed_all,
        mock_torch,
        mock_runner_cls,
        mock_get_logger,
        mock_finish,
    ):
        """
        完整流程测试（带 save_path & NPU 设备，单卡 layer_wise）：
        - 校验随机种子设置
        - 校验 NPU 编译模式配置
        - 校验数据集加载与 default_text 赋值
        - 校验持久化配置与 Processor 注册
        - 校验最终的 runner.run 调用参数（含 device_indices）
        """
        # 准备 quant_config.spec 的各项字段
        process_cfgs: List[Mock] = [Mock(), Mock()]
        save_cfgs: List[Mock] = [Mock(), Mock()]

        spec = Mock()
        spec.dataset = "mock_dataset_path"
        spec.default_text = "default prompt"
        spec.process = process_cfgs
        spec.save = save_cfgs
        spec.runner = RunnerType.LAYER_WISE

        quant_cfg = Mock()
        quant_cfg.spec = spec

        # LayerWiseRunner 返回的 runner mock
        runner = Mock()
        mock_runner_cls.return_value = runner

        # 调用被测方法
        self.service.execute_task(
            _as_task(quant_cfg),
            model_adapter=self.model_adapter,
            save_path=self.save_path,
            device=self.device,
            device_indices=[0],
        )

        # 随机种子设置；seed_all 前先绑目标卡（master bugfix 迁移）
        mock_seed_all.assert_called_once()
        mock_torch.npu.set_device.assert_called_once_with("npu:0")

        # NPU 编译模式设置
        mock_torch.npu.set_compile_mode.assert_called_once_with(jit_compile=False)

        # 数据集加载与 default_text 设置
        assert self.dataset_loader.default_text == "default prompt"
        self.dataset_loader.get_dataset_by_name_mock.assert_called_once_with("mock_dataset_path")

        # save_path 有效时，save_cfg 需要被更新目录，并附加到最终 process 列表
        for save_cfg in save_cfgs:
            save_cfg.set_save_directory.assert_called_once_with(self.save_path)

        # Runner 创建与 Processor 注册
        mock_runner_cls.assert_called_once_with(adapter=self.model_adapter, offload_device="cpu")
        expected_calls = [call(processor_cfg=cfg) for cfg in process_cfgs + save_cfgs]
        runner.add_processor.assert_has_calls(expected_calls, any_order=False)

        # 最终量化执行（透传 device_indices）
        runner.run.assert_called_once_with(
            calib_data=self.mock_dataset,
            device=self.device,
            device_indices=[0],
        )
        self.context_factory.create.assert_called_once_with(is_distributed=False)
        hook = runner.add_hook.call_args.args[0]
        mock_finish.assert_called_once_with(
            hook.summaries,
            summary_state(self.context_factory.create.return_value),
            title="QUANTIZATION SUMMARY",
        )
        # 确保结束日志被打印
        assert mock_get_logger.return_value.info.called

    @patch("msmodelslim.app.quant.vlm_quant.application.get_logger")
    @patch("msmodelslim.app.quant.vlm_quant.application.DPLayerWiseRunner")
    @patch("msmodelslim.app.quant.vlm_quant.application.torch")
    @patch("msmodelslim.app.quant.vlm_quant.application.seed_all")
    def test_quant_process_auto_multi_device_uses_dp_runner(
        self,
        mock_seed_all,
        mock_torch,
        mock_dp_runner_cls,
        mock_get_logger,
    ):
        """runner=auto 且多卡 device_indices 时创建 DPLayerWiseRunner 并开启分布式 context。"""
        process_cfgs: List[Mock] = [Mock()]
        save_cfgs: List[Mock] = []

        spec = Mock()
        spec.dataset = "mock_dataset_path"
        spec.default_text = "default prompt"
        spec.process = process_cfgs
        spec.save = save_cfgs
        spec.runner = RunnerType.AUTO

        quant_cfg = Mock()
        quant_cfg.spec = spec

        runner = Mock()
        mock_dp_runner_cls.return_value = runner

        self.service.execute_task(
            _as_task(quant_cfg),
            model_adapter=self.model_adapter,
            save_path=None,
            device=self.device,
            device_indices=[0, 1, 2, 3],
        )

        mock_dp_runner_cls.assert_called_once_with(adapter=self.model_adapter, offload_device="cpu")
        runner.run.assert_called_once_with(
            calib_data=self.mock_dataset,
            device=self.device,
            device_indices=[0, 1, 2, 3],
        )
        self.context_factory.create.assert_called_once_with(is_distributed=True)

    @patch("msmodelslim.app.quant.vlm_quant.application.get_logger")
    @patch("msmodelslim.app.quant.vlm_quant.application.DPLayerWiseRunner")
    @patch("msmodelslim.app.quant.vlm_quant.application.torch")
    @patch("msmodelslim.app.quant.vlm_quant.application.seed_all")
    def test_quant_process_uses_dp_runner_when_dp_layer_wise(
        self,
        mock_seed_all,
        mock_torch,
        mock_dp_runner_cls,
        mock_get_logger,
    ):
        """runner=dp_layer_wise 时创建 DPLayerWiseRunner，与 modelslim_v1 行为对齐。"""
        process_cfgs: List[Mock] = [Mock()]
        save_cfgs: List[Mock] = []

        spec = Mock()
        spec.dataset = "mock_dataset_path"
        spec.default_text = "default prompt"
        spec.process = process_cfgs
        spec.save = save_cfgs
        spec.runner = RunnerType.DP_LAYER_WISE

        quant_cfg = Mock()
        quant_cfg.spec = spec

        runner = Mock()
        mock_dp_runner_cls.return_value = runner

        self.service.execute_task(
            _as_task(quant_cfg),
            model_adapter=self.model_adapter,
            save_path=None,
            device=self.device,
            device_indices=[0, 1],
        )

        mock_dp_runner_cls.assert_called_once_with(adapter=self.model_adapter, offload_device="cpu")
        runner.run.assert_called_once_with(
            calib_data=self.mock_dataset,
            device=self.device,
            device_indices=[0, 1],
        )
        self.context_factory.create.assert_called_once_with(is_distributed=True)

    @patch("msmodelslim.app.quant.vlm_quant.application.get_logger")
    @patch("msmodelslim.app.quant.vlm_quant.application.LayerWiseRunner")
    @patch("msmodelslim.app.quant.vlm_quant.application.seed_all")
    def test_quant_process_without_save_path_and_unknown_runner(
        self,
        mock_seed_all,
        mock_runner_cls,
        mock_get_logger,
    ):
        """
        测试以下组合场景：
        - device 为 CPU（跳过 NPU 特有逻辑）
        - runner 类型未知（回退 layer_wise）
        - save_path 为 None（不注册 save processor）
        """
        process_cfgs: List[Mock] = [Mock()]
        save_cfgs: List[Mock] = [Mock()]

        spec = Mock()
        spec.dataset = "cpu_dataset"
        spec.default_text = "cpu prompt"
        spec.process = process_cfgs
        spec.save = save_cfgs
        spec.runner = "not-layer-wise"

        quant_cfg = Mock()
        quant_cfg.spec = spec

        runner = Mock()
        mock_runner_cls.return_value = runner
        cpu_device = DeviceType.CPU

        # 注意：这里不提供 save_path
        self.service.execute_task(
            _as_task(quant_cfg),
            model_adapter=self.model_adapter,
            save_path=None,
            device=cpu_device,
            device_indices=None,
        )

        # CPU 场景下，seed_all 仍应调用
        mock_seed_all.assert_called_once()

        # save_path 为 None，save_cfg 不应触发 set_save_directory
        for save_cfg in save_cfgs:
            save_cfg.set_save_directory.assert_not_called()

        # Runner 仍然需要创建并执行
        mock_runner_cls.assert_called_once_with(adapter=self.model_adapter, offload_device="cpu")
        runner.add_processor.assert_has_calls(
            [call(processor_cfg=cfg) for cfg in process_cfgs],
            any_order=False,
        )
        runner.run.assert_called_once_with(
            calib_data=self.mock_dataset,
            device=cpu_device,
            device_indices=None,
        )

    @staticmethod
    def _make_quant_config_for_offload_case():
        spec = Mock()
        spec.dataset = "cpu_dataset"
        spec.default_text = "cpu prompt"
        spec.process = []
        spec.save = []
        spec.runner = "layer_wise"

        quant_cfg = Mock()
        quant_cfg.spec = spec
        return quant_cfg

    @staticmethod
    def _make_adapter_for_offload_case(preferred_offload=None, with_optional_interface=True):
        def handle_dataset(*_args, **_kwargs):
            return []

        def init_model(*_args, **_kwargs):
            return Mock()

        def generate_model_visit(*_args, **_kwargs):
            yield from ()

        def generate_model_forward(*_args, **_kwargs):
            yield from ()

        def enable_kv_cache(*_args, **_kwargs):
            return None

        attrs = {
            "model_type": property(lambda self: "test_model"),
            "model_path": property(lambda self: Path("/tmp/test_model")),
            "trust_remote_code": property(lambda self: False),
            "handle_dataset": handle_dataset,
            "init_model": init_model,
            "generate_model_visit": generate_model_visit,
            "generate_model_forward": generate_model_forward,
            "enable_kv_cache": enable_kv_cache,
        }
        if with_optional_interface:
            attrs["get_layer_wise_offload_device"] = lambda self: preferred_offload

        bases = (
            (PipelineInterface, LayerWiseOffloadOptionalInterface) if with_optional_interface else (PipelineInterface,)
        )
        adapter_cls = type("AdapterForOffloadCase", bases, attrs)
        return adapter_cls()  # pylint: disable=abstract-class-instantiated

    @pytest.mark.parametrize(
        "preferred_offload, with_optional_interface, expected_offload, expect_invalid_warning",
        [
            ("meta", True, "meta", False),
            ("gpu", True, "cpu", True),
            ("", True, "cpu", False),
            (None, False, "cpu", False),
        ],
    )
    @patch("msmodelslim.app.quant.vlm_quant.application.get_logger")
    @patch("msmodelslim.app.quant.vlm_quant.application.LayerWiseRunner")
    @patch("msmodelslim.app.quant.vlm_quant.application.seed_all")
    def test_quant_process_when_model_adapter_offload_setting_changes_then_runner_uses_expected_device(
        self,
        mock_seed_all,
        mock_runner_cls,
        mock_get_logger,
        preferred_offload,
        with_optional_interface,
        expected_offload,
        expect_invalid_warning,
    ):
        quant_cfg = self._make_quant_config_for_offload_case()
        adapter = self._make_adapter_for_offload_case(
            preferred_offload=preferred_offload,
            with_optional_interface=with_optional_interface,
        )

        runner = Mock()
        mock_runner_cls.return_value = runner

        self.service.execute_task(
            _as_task(quant_cfg),
            model_adapter=adapter,
            save_path=None,
            device=DeviceType.CPU,
            device_indices=None,
        )

        mock_seed_all.assert_called_once()
        mock_runner_cls.assert_called_once()
        assert mock_runner_cls.call_args.kwargs["offload_device"] == expected_offload

        mock_logger = mock_get_logger.return_value
        has_invalid_warning = any(
            "Invalid offload device" in str(args[0]) for args, _ in mock_logger.warning.call_args_list
        )
        assert has_invalid_warning is expect_invalid_warning


class TestVlmQuantApplicationInit:
    def test_init_raise_error_when_dataset_loader_none(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory
        from msmodelslim.utils.exception import ToDoError

        with pytest.raises(ToDoError, match="dataset_loader is required"):
            VlmQuantApplication(
                dataset_loader=None,
                context_factory=MagicMock(spec=IContextFactory),
                task_factory=MagicMock(spec=IQuantTaskFactory),
            )

    def test_init_raise_error_when_context_factory_none(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory
        from msmodelslim.utils.exception import ToDoError

        with pytest.raises(ToDoError, match="context_factory is required"):
            VlmQuantApplication(
                dataset_loader=_StubVlmDatasetLoader(),
                context_factory=None,
                task_factory=MagicMock(spec=IQuantTaskFactory),
            )
