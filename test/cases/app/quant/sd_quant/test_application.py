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

import functools
from pathlib import Path
from unittest.mock import MagicMock, Mock, call, patch

import pytest

from testing_utils.mock import mock_init_config

mock_init_config()

from msmodelslim.app.quant.sd_quant.application import SdQuantApplication  # noqa: E402
from msmodelslim.app.quant.sd_quant.dataset_loader_infra import DatasetLoaderInfra  # noqa: E402
from msmodelslim.app.quant.sd_quant.legacy_pipeline_interface import (  # noqa: E402
    LegacyMultimodalPipelineInterface,
)
from msmodelslim.app.quant.sd_quant.pipeline_interface import MultimodalPipelineInterface  # noqa: E402
from msmodelslim.core.const import DeviceType  # noqa: E402
from msmodelslim.core.context import IContextFactory  # noqa: E402
from msmodelslim.core.task.quant.interface import QuantTaskConfig  # noqa: E402
from msmodelslim.core.task.quant.sd.config import (  # noqa: E402
    DumpConfig,
    MultimodalSDConfig,
    SchemaValidateError,
)
from msmodelslim.core.task.quant.sd.task import SdQuantTask  # noqa: E402
from msmodelslim.utils.exception import ToDoError  # noqa: E402


def _as_task(cfg):
    task = MagicMock(spec=SdQuantTask)
    task.config = cfg
    return task


class TestSdQuantApplication:  # pylint: disable=attribute-defined-outside-init
    mock_model = None
    mock_model1 = None
    mock_model2 = None

    @pytest.fixture(autouse=True)
    def setup_method(self, tmp_path):
        # 基础服务与核心依赖
        self.dataset_loader = Mock(spec=DatasetLoaderInfra)

        # 1. 简化配置层级：用MagicMock自动支持属性访问
        self.mock_quant_spec = MagicMock()
        # 量化配置核心属性
        self.legacy_inference_raw = {"sample_steps": 40}
        self.mock_quant_spec.multimodal_sd_config = MultimodalSDConfig(
            dump_config=DumpConfig(capture_mode='args', dump_data_dir="/tmp/test_dump", enable_dump=True),
            model_config=self.legacy_inference_raw,
        )
        # 处理/保存配置（2个实例，覆盖多配置场景）
        self.mock_quant_spec.process = [Mock(), Mock()]
        self.mock_quant_spec.save = [Mock(), Mock()]
        self.mock_quant_spec.runner = "layer_wise"
        self.mock_quant_spec.per_expert = None

        def _resolve_process_for_expert(expert_name: str):
            per_expert = self.mock_quant_spec.per_expert
            if per_expert is not None and expert_name in per_expert:
                return list(per_expert[expert_name])
            return list(self.mock_quant_spec.process)

        self.mock_quant_spec.resolve_process_for_expert.side_effect = _resolve_process_for_expert

        # 2. 只保留QuantTaskConfig的spec（推荐，符合实际类型约束）
        self.quant_config = Mock(spec=QuantTaskConfig)
        self.quant_config.apiversion = "multimodal_sd_modelslim_v1"
        # 给quant_config添加spec属性，模拟原意图（关联mock_quant_spec）
        self.quant_config.spec = self.mock_quant_spec

        # 应用初始化只消费任务配置中的 apiversion，不是完整 QuantConfig
        self.context_factory = Mock(spec=IContextFactory)
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        self.service = SdQuantApplication(
            dataset_loader=self.dataset_loader,
            context_factory=self.context_factory,
            task_factory=MagicMock(spec=IQuantTaskFactory),
        )

        # 模型适配器：走 Legacy 编排路径（load_pipeline / apply_quantization / enable_dump 交互）
        self.model_adapter = Mock(spec=LegacyMultimodalPipelineInterface)
        self.mock_model = Mock()
        self.mock_model1 = Mock()
        self.mock_model2 = Mock()
        self.model_adapter.init_model.return_value = {'': self.mock_model}
        self.model_adapter.model_args = Mock()
        self.model_adapter.model_args.task_config = ''
        self.model_adapter.transformer = Mock()

        # 3. 测试固定参数
        self.save_path = tmp_path / "test_save"
        self.device = DeviceType.NPU

    @pytest.mark.parametrize(
        "case",
        [
            # 参数化合并4个无效参数测试
            (
                "invalid_task",
                Mock(),
                Mock(spec=MultimodalPipelineInterface),
                Path("test"),
                "task must be a SdQuantTask",
            ),
            (
                "invalid_model_adapter",
                "task",
                Mock(),
                Path("test"),
                "model must implement LegacyMultimodalPipelineInterface or MultimodalPipelineInterface",
            ),
            (
                "invalid_save_path",
                "task",
                Mock(spec=MultimodalPipelineInterface),
                "invalid_path",
                "save_path must be a Path or None",
            ),
            (
                "invalid_device",
                "task",
                Mock(spec=MultimodalPipelineInterface),
                Path("test"),
                "device must be a DeviceType",
            ),
        ],
    )
    def test_quantize_invalid_params(self, case):
        """参数化测试：合并所有无效参数场景"""
        name, quant_cfg, model_adap, save_p, err_msg = case
        task = Mock() if name == "invalid_task" else _as_task(self.quant_config)
        with pytest.raises(SchemaValidateError) as excinfo:
            # 只有invalid_device场景传入无效device，其他用合法DeviceType
            device = "invalid" if name == "invalid_device" else DeviceType.NPU
            self.service.execute_task(task, model_adap, save_p, device=device)
        assert err_msg in str(excinfo.value)

    def test_quantize_normal_flow(self):
        """测试正常量化流程：execute_task 走 legacy 编排入口。"""
        self.service.prepare_and_quantize_legacy = Mock(return_value="result")

        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        self.service.prepare_and_quantize_legacy.assert_called_once_with(
            self.quant_config, self.model_adapter, self.save_path, self.device
        )

    @patch("msmodelslim.app.quant.sd_quant.application.load_cached_data_for_models")
    @patch("msmodelslim.app.quant.sd_quant.application.to_device")
    @patch("msmodelslim.app.quant.sd_quant.application.LayerWiseRunner")
    def test_quant_process_full_flow(self, mock_runner_cls, mock_to_device, mock_load_cache):
        """简化完整流程测试：聚焦核心步骤"""
        # 1. 简化依赖Mock行为
        self.model_adapter.init_model.return_value = {'model1': self.mock_model1, 'model2': self.mock_model2}
        self.model_adapter.model_args.task_config = 'mock'
        mock_load_cache.return_value = "raw_calib_data"
        calib_data = {
            'model1': '/tmp/test_dump/calib_data_mock_model1.pth',
            'model2': '/tmp/test_dump/calib_data_mock_model2.pth',
        }
        mock_to_device.return_value = calib_data
        mock_runner = Mock()
        mock_runner_cls.return_value = mock_runner

        # 2. 执行测试
        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        # 3. 核心步骤验证（按执行顺序）
        # 模型配置与加载
        self.model_adapter.set_model_args.assert_called_once_with(self.legacy_inference_raw)
        self.model_adapter.load_pipeline.assert_called_once()
        # 数据加载与设备转换（路径用 Path 规范化，避免 Windows/Unix 分隔符差异）
        expected_pth_list = {
            'model1': Path('/tmp/test_dump/calib_data_mock_model1.pth'),
            'model2': Path('/tmp/test_dump/calib_data_mock_model2.pth'),
        }
        model = {'model1': self.mock_model1, 'model2': self.mock_model2}
        assert mock_load_cache.call_count == 1
        call_kw = mock_load_cache.call_args[1]
        actual_pth_list = {k: Path(v).as_posix() for k, v in call_kw["pth_file_path_list"].items()}
        assert actual_pth_list == {k: Path(v).as_posix() for k, v in expected_pth_list.items()}
        assert call_kw["generate_func"] == self.model_adapter.run_calib_inference
        assert call_kw["models"] == model
        assert call_kw["dump_config"] == self.mock_quant_spec.multimodal_sd_config.dump_config
        mock_to_device.assert_called_once_with("raw_calib_data", self.device.value)
        # 保存配置与Runner处理
        expert_save_path1 = self.save_path.joinpath("model1")
        expert_save_path2 = self.save_path.joinpath("model2")
        for save_cfg in self.mock_quant_spec.save:
            save_cfg.set_save_directory.assert_has_calls(
                [call(expert_save_path1), call(expert_save_path2)], any_order=False
            )
        mock_runner.add_processor.assert_has_calls(
            [call(processor_cfg=cfg) for cfg in self.mock_quant_spec.process], any_order=False
        )
        # 量化应用（验证partial函数参数）
        partial_func = self.model_adapter.apply_quantization.call_args[0][0]
        assert isinstance(partial_func, functools.partial)
        assert partial_func.func == mock_runner.run
        assert partial_func.keywords == {
            "calib_data": "/tmp/test_dump/calib_data_mock_model2.pth",
            "device": self.device,
            "model": self.mock_model2,
            "context": self.context_factory.create.return_value,
        }

    @patch("msmodelslim.app.quant.sd_quant.application.load_cached_data_for_models")
    @patch("msmodelslim.app.quant.sd_quant.application.to_device")
    @patch("msmodelslim.app.quant.sd_quant.application.LayerWiseRunner")
    def test_quant_process_full_flow_not_moe(self, mock_runner_cls, mock_to_device, mock_load_cache):
        """简化完整流程测试：聚焦核心步骤"""
        # 1. 简化依赖Mock行为
        self.model_adapter.init_model.return_value = {'': self.mock_model1}
        self.model_adapter.model_args.task_config = ''
        mock_load_cache.return_value = "raw_calib_data"
        calib_data = {'': '/tmp/test_dump/calib_data__.pth'}
        mock_to_device.return_value = calib_data
        mock_runner = Mock()
        mock_runner_cls.return_value = mock_runner

        # 2. 执行测试
        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        # 3. 核心步骤验证（按执行顺序）
        # 模型配置与加载
        self.model_adapter.set_model_args.assert_called_once_with(self.legacy_inference_raw)
        self.model_adapter.load_pipeline.assert_called_once()
        # 数据加载与设备转换（路径用 Path 规范化，避免 Windows/Unix 分隔符差异）
        expected_pth_list = {'': Path('/tmp/test_dump/calib_data__.pth')}
        model = {'': self.mock_model1}
        assert mock_load_cache.call_count == 1
        call_kw = mock_load_cache.call_args[1]
        actual_pth_list = {k: Path(v).as_posix() for k, v in call_kw["pth_file_path_list"].items()}
        assert actual_pth_list == {k: Path(v).as_posix() for k, v in expected_pth_list.items()}
        assert call_kw["generate_func"] == self.model_adapter.run_calib_inference
        assert call_kw["models"] == model
        assert call_kw["dump_config"] == self.mock_quant_spec.multimodal_sd_config.dump_config
        mock_to_device.assert_called_once_with("raw_calib_data", self.device.value)
        # 保存配置与Runner处理
        expert_save_path1 = self.save_path
        for save_cfg in self.mock_quant_spec.save:
            save_cfg.set_save_directory.assert_has_calls([call(expert_save_path1)], any_order=False)
        mock_runner.add_processor.assert_has_calls(
            [call(processor_cfg=cfg) for cfg in self.mock_quant_spec.process], any_order=False
        )
        # 量化应用（验证partial函数参数）
        partial_func = self.model_adapter.apply_quantization.call_args[0][0]
        assert isinstance(partial_func, functools.partial)
        assert partial_func.func == mock_runner.run
        assert partial_func.keywords == {
            "calib_data": "/tmp/test_dump/calib_data__.pth",
            "device": self.device,
            "model": self.mock_model1,
            "context": self.context_factory.create.return_value,
        }

    @patch("msmodelslim.app.quant.sd_quant.application.load_cached_data_for_models")
    @patch("msmodelslim.app.quant.sd_quant.application.to_device")
    @patch("msmodelslim.app.quant.sd_quant.application.LayerWiseRunner")
    def test_quant_process_legacy_uses_inference_config_when_model_config_absent(
        self, mock_runner_cls, mock_to_device, mock_load_cache
    ):
        """Legacy 路径应通过 resolve_inference_raw 读取 inference_config。"""
        inference_raw = {
            "size": "1280*720",
            "frame_num": 81,
            "sample_steps": 40,
            "convert_model_dtype": True,
            "task": "t2v-A14B",
        }
        self.mock_quant_spec.multimodal_sd_config = MultimodalSDConfig(
            dump_config=DumpConfig(enable_dump=False),
            inference_config=inference_raw,
        )
        self.model_adapter.init_model.return_value = {'': self.mock_model1}
        mock_to_device.return_value = {'': None}
        mock_runner_cls.return_value = Mock()

        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        self.model_adapter.set_model_args.assert_called_once_with(inference_raw)

    def test_quant_process_legacy_raises_when_inference_config_missing(self):
        """Legacy 路径在 inference_config/model_config 均缺失时应明确报错。"""
        self.mock_quant_spec.multimodal_sd_config = MultimodalSDConfig(
            dump_config=DumpConfig(enable_dump=False),
        )

        with pytest.raises(SchemaValidateError) as excinfo:
            self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        assert "Legacy pipeline requires inference_config or model_config" in str(excinfo.value)

    @patch("msmodelslim.app.quant.sd_quant.application.load_cached_data_for_models")
    @patch("msmodelslim.app.quant.sd_quant.application.get_logger")
    @patch("msmodelslim.app.quant.sd_quant.application.LayerWiseRunner")
    def test_quant_process_special_scenarios(self, mock_runner_cls, mock_get_logger, mock_load_cache):
        """合并特殊场景测试：彻底隔离Mock调用记录，避免干扰"""
        # 1. 初始化依赖
        mock_load_cache.return_value = {"": "raw_calib_data"}
        mock_logger = mock_get_logger.return_value
        mock_runner_cls.return_value = Mock()
        dump_config = self.mock_quant_spec.multimodal_sd_config.dump_config

        # -------------------------- 场景1：默认路径（dump_data_dir为空，save_path有效）--------------------------
        # 初始化场景1的save_config（独立实例，避免干扰）
        scene1_save_cfgs = [Mock(), Mock()]
        self.mock_quant_spec.save = scene1_save_cfgs  # 替换为场景1专属的save_config

        dump_config.dump_data_dir = ""
        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        # 验证场景1的save_config被调用（符合预期）
        for save_cfg in scene1_save_cfgs:
            save_cfg.set_save_directory.assert_called_once_with(self.save_path)

        # -------------------------- 场景2：非layer_wise runner --------------------------
        # 初始化场景2的save_config（新实例，隔离场景1）
        scene2_save_cfgs = [Mock(), Mock()]
        self.mock_quant_spec.save = scene2_save_cfgs

        self.mock_quant_spec.runner = "other_runner"
        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        # 验证场景2的save_config被调用（save_path有效，符合预期）
        for save_cfg in scene2_save_cfgs:
            save_cfg.set_save_directory.assert_called_once_with(self.save_path)
        # 验证警告日志
        mock_logger.warning.assert_has_calls(
            [call("runner for multimodal_sd_v1 is not layer_wise, will be converted to layer_wise.")]
        )

        # -------------------------- 场景3：无save_path --------------------------
        # 重置关键Mock：避免前场景干扰
        mock_load_cache.reset_mock()
        scene3_save_cfgs = [Mock(), Mock()]
        self.mock_quant_spec.save = scene3_save_cfgs
        dump_config.dump_data_dir = "./test"

        # 执行无save_path的流程
        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, save_path=None, device=self.device)
        for save_cfg in scene3_save_cfgs:
            save_cfg.set_save_directory.assert_not_called()

    @patch("msmodelslim.app.quant.sd_quant.application.load_cached_data_for_models")
    @patch("msmodelslim.app.quant.sd_quant.application.to_device")
    @patch("msmodelslim.app.quant.sd_quant.application.LayerWiseRunner")
    def test_quant_process_enable_dump_false(self, mock_runner_cls, mock_to_device, mock_load_cache):
        """enable_dump=False 时不调用 load_cached_data_for_models，calib_data 为各 expert 对应 None"""
        self.model_adapter.init_model.return_value = {"": self.mock_model1}
        self.model_adapter.model_args.task_config = ""
        self.mock_quant_spec.multimodal_sd_config.dump_config.enable_dump = False
        mock_to_device.side_effect = lambda x, _: x  # 透传，便于断言 calib_data 内容
        mock_runner_cls.return_value = Mock()

        captured_config = []

        def capture_config(config):
            captured_config.append(config)

        with patch.object(self.service, "quantize_multi_expert_models", side_effect=capture_config):
            self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        mock_load_cache.assert_not_called()
        assert len(captured_config) == 1
        assert captured_config[0].calib_data == {"": None}
        mock_to_device.assert_called_once()
        call_args = mock_to_device.call_args[0]
        assert call_args[0] == {"": None}

    @patch("msmodelslim.app.quant.sd_quant.application.load_cached_data_for_models")
    @patch("msmodelslim.app.quant.sd_quant.application.to_device")
    @patch("msmodelslim.app.quant.sd_quant.application.LayerWiseRunner")
    @patch("pathlib.Path.mkdir")
    def test_per_expert_process_override(self, mock_mkdir, mock_runner_cls, mock_to_device, mock_load_cache):
        """部分专家覆盖：low 用 per_expert，high 回退默认 process"""
        custom_process = [Mock(name="pe0"), Mock(name="pe1"), Mock(name="pe2")]
        self.mock_quant_spec.per_expert = {
            "low_noise_model": custom_process,
        }

        mock_load_cache.return_value = {
            "low_noise_model": "raw_data",
            "high_noise_model": "raw_data",
        }
        mock_to_device.side_effect = lambda x, _: x
        mock_runner = Mock()
        mock_runner_cls.return_value = mock_runner
        self.model_adapter.init_model.return_value = {
            "low_noise_model": self.mock_model1,
            "high_noise_model": self.mock_model2,
        }

        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        add_processor_calls = mock_runner.add_processor.call_args_list
        for i, cfg in enumerate(custom_process):
            assert add_processor_calls[i] == call(processor_cfg=cfg)

        offset = len(custom_process) + len(self.mock_quant_spec.save)
        for i, cfg in enumerate(self.mock_quant_spec.process):
            assert add_processor_calls[offset + i] == call(processor_cfg=cfg)

        self.mock_quant_spec.resolve_process_for_expert.assert_any_call("low_noise_model")
        self.mock_quant_spec.resolve_process_for_expert.assert_any_call("high_noise_model")

    @patch("msmodelslim.app.quant.sd_quant.application.load_cached_data_for_models")
    @patch("msmodelslim.app.quant.sd_quant.application.to_device")
    @patch("msmodelslim.app.quant.sd_quant.application.LayerWiseRunner")
    @patch("pathlib.Path.mkdir")
    def test_per_expert_both_experts_override(self, mock_mkdir, mock_runner_cls, mock_to_device, mock_load_cache):
        """两个专家均在 per_expert 中时，各自使用独立 Processor 链"""
        low_process = [Mock(name="low0")]
        high_process = [Mock(name="high0"), Mock(name="high1")]
        self.mock_quant_spec.per_expert = {
            "low_noise_model": low_process,
            "high_noise_model": high_process,
        }
        mock_load_cache.return_value = {
            "low_noise_model": "raw_data",
            "high_noise_model": "raw_data",
        }
        mock_to_device.side_effect = lambda x, _: x
        mock_runner = Mock()
        mock_runner_cls.return_value = mock_runner
        self.model_adapter.init_model.return_value = {
            "low_noise_model": self.mock_model1,
            "high_noise_model": self.mock_model2,
        }

        self.service.execute_task(_as_task(self.quant_config), self.model_adapter, self.save_path, self.device)

        add_processor_calls = mock_runner.add_processor.call_args_list
        save_cfgs = [call(processor_cfg=cfg) for cfg in self.mock_quant_spec.save]
        expected = (
            [call(processor_cfg=cfg) for cfg in low_process]
            + save_cfgs
            + [call(processor_cfg=cfg) for cfg in high_process]
            + save_cfgs
        )
        assert add_processor_calls == expected
        assert mock_runner_cls.call_count == 2


class TestSdQuantApplicationInit:
    def test_init_raise_error_when_dataset_loader_none(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        with pytest.raises(ToDoError, match="dataset_loader is required"):
            SdQuantApplication(
                dataset_loader=None,
                context_factory=MagicMock(spec=IContextFactory),
                task_factory=MagicMock(spec=IQuantTaskFactory),
            )

    def test_init_raise_error_when_context_factory_none(self):
        from msmodelslim.core.task.quant.interface import IQuantTaskFactory

        with pytest.raises(ToDoError, match="context_factory is required"):
            SdQuantApplication(
                dataset_loader=MagicMock(spec=DatasetLoaderInfra),
                context_factory=None,
                task_factory=MagicMock(spec=IQuantTaskFactory),
            )
