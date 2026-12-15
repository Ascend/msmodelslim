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

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from testing_utils.mock import mock_init_config

mock_init_config()

from msmodelslim.app.quant.llm_quant.dataset_loader_infra import (  # noqa: E402
    DatasetLoaderInfra as LLMDatasetLoaderInfra,
)
from msmodelslim.app.quant.one_click_quant.practice_manager_infra import PracticeManagerInfra  # noqa: E402
from msmodelslim.app.quant.vlm_quant.dataset_loader_infra import (  # noqa: E402
    DatasetLoaderInfra as VLMDatasetLoaderInfra,
)
from msmodelslim.core.const import QuantType  # noqa: E402
from msmodelslim.core.context import IContextFactory  # noqa: E402
from msmodelslim.core.task.practice.config import Metadata  # noqa: E402
from msmodelslim.core.task.practice.factory import PracticeFactory  # noqa: E402
from msmodelslim.core.task.quant.interface import IQuantTaskFactory  # noqa: E402
from msmodelslim.model import IModelFactory  # noqa: E402
from msmodelslim.utils.exception import SchemaValidateError, ToDoError  # noqa: E402


class TestNaiveQuantizationAppBase(unittest.TestCase):
    """OneClickQuantApplication 测试基类"""

    def setUp(self):
        from msmodelslim.app.quant import common as quant_common

        # Default to the mandatory checks only; patch.object restores the shared config on cleanup.
        config_patcher = patch.object(quant_common.msmodelslim_config, "precheck_items", {"quant_precheck_item": set()})
        config_patcher.start()
        self.addCleanup(config_patcher.stop)
        original_umask = os.umask(0)
        try:
            os.umask(0o026)
            self.temp_dir = tempfile.mkdtemp()
            self.model_path = Path(self.temp_dir) / "model"
            self.model_path.mkdir()
            self.save_path = Path(self.temp_dir) / "save"
            self.save_path.mkdir()
        finally:
            os.umask(original_umask)

    def tearDown(self):
        if hasattr(self, 'temp_dir') and os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)


class TestOneClickQuantApplicationInit(TestNaiveQuantizationAppBase):
    """测试 OneClickQuantApplication 初始化"""

    def test_init_wires_dispatcher_task_factory_when_quant_task_factory_injected(self):
        """场景：注入 quant_task_factory。预期：dispatcher 持有同一工厂实例。"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication

        from msmodelslim.app.quant.dispatcher import QuantDispatcher

        mock_practice_manager = MagicMock(spec=PracticeManagerInfra)
        mock_model_factory = MagicMock(spec=IModelFactory)
        quant_task_factory = MagicMock(spec=IQuantTaskFactory)

        app = OneClickQuantApplication(
            practice_manager=mock_practice_manager,
            dataset_loader=MagicMock(spec=LLMDatasetLoaderInfra),
            context_factory=MagicMock(spec=IContextFactory),
            vlm_dataset_loader=MagicMock(spec=VLMDatasetLoaderInfra),
            model_factory=mock_model_factory,
            practice_factory=MagicMock(spec=PracticeFactory),
            quant_task_factory=quant_task_factory,
        )

        self.assertEqual(app.practice_manager, mock_practice_manager)
        self.assertEqual(app.model_factory, mock_model_factory)
        self.assertIsInstance(app._dispatcher, QuantDispatcher)
        self.assertIs(app._dispatcher.task_factory, quant_task_factory)
        self.assertIs(app._quant_task_factory, quant_task_factory)


class TestCheckConfig(TestNaiveQuantizationAppBase):
    """测试 check_config 静态方法"""

    def _make_metadata(
        self,
        w_bit=8,
        a_bit=8,
        is_sparse=False,
        kv_cache=False,
        fa_quant=False,
        verified_model_types=None,
        verified_tags=None,
    ):
        return Metadata(
            config_id="test_config",
            score=90,
            label={
                "w_bit": w_bit,
                "a_bit": a_bit,
                "is_sparse": is_sparse,
                "kv_cache": kv_cache,
                "fa_quant": fa_quant,
            },
            verified_model_types=verified_model_types or [],
            verified_tags=verified_tags or {},
        )

    def test_check_config_label_mismatch_w_bit(self):
        """测试 labels 不匹配 w_bit"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(w_bit=4)
        result = OneClickQuantApplication.check_config(metadata, "Qwen2.5-7B", QuantType.W8A8)
        self.assertEqual(result, ScenarioTagMatch.NO_MATCH)

    def test_check_config_label_mismatch_a_bit(self):
        """测试 labels 不匹配 a_bit"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(a_bit=4)
        result = OneClickQuantApplication.check_config(metadata, "Qwen2.5-7B", QuantType.W8A8)
        self.assertEqual(result, ScenarioTagMatch.NO_MATCH)

    def test_check_config_verified_model_types_match(self):
        """测试 verified_model_types 匹配时直接返回 True"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(verified_model_types=["Qwen2.5-7B"])
        result = OneClickQuantApplication.check_config(metadata, "Qwen2.5-7B", QuantType.W8A8)
        self.assertEqual(result, ScenarioTagMatch.MATCH)

    def test_check_config_verified_model_types_no_match(self):
        """测试 verified_model_types 不匹配时返回 False"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(verified_model_types=["Other-Model"])
        result = OneClickQuantApplication.check_config(metadata, "Qwen2.5-7B", QuantType.W8A8)
        self.assertEqual(result, ScenarioTagMatch.NO_MATCH)

    def test_check_config_scenario_tags_match(self):
        """测试 scenario_tags 匹配 verified_tags"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(verified_tags={"Qwen2.5-7B": [["mindie", "npu"], ["vllm", "cpu"]]})
        result = OneClickQuantApplication.check_config(
            metadata,
            "Qwen2.5-7B",
            QuantType.W8A8,
            scenario_tags=["mindie", "npu"],
        )
        self.assertEqual(result, ScenarioTagMatch.MATCH)

    def test_check_config_scenario_tags_no_match_returns_standby(self):
        """测试 scenario_tags 不匹配时返回 standby"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(verified_tags={"Qwen2.5-7B": [["mindie", "npu"]]})
        result = OneClickQuantApplication.check_config(
            metadata,
            "Qwen2.5-7B",
            QuantType.W8A8,
            scenario_tags=["vllm"],
        )
        self.assertEqual(result, ScenarioTagMatch.STANDBY)

    def test_check_config_no_scenario_tags_returns_true(self):
        """测试无 scenario_tags 时返回 True"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(verified_tags={"Qwen2.5-7B": [["mindie", "npu"]]})
        result = OneClickQuantApplication.check_config(
            metadata,
            "Qwen2.5-7B",
            QuantType.W8A8,
            scenario_tags=None,
        )
        self.assertEqual(result, ScenarioTagMatch.MATCH)

    def test_check_config_w8a8f8_matches_fa_quant_label(self):
        """测试 w8a8f8 与 fa_quant: True 的 label 匹配"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(fa_quant=True, verified_model_types=["FLUX.1-dev"])
        result = OneClickQuantApplication.check_config(
            metadata,
            "FLUX.1-dev",
            QuantType.W8A8F8,
        )
        self.assertEqual(result, ScenarioTagMatch.MATCH)

    def test_check_config_w8a8f8_mismatch_without_fa_quant_label(self):
        """测试 w8a8f8 与未启用 fa_quant 的 label 不匹配"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(verified_model_types=["FLUX.1-dev"])
        result = OneClickQuantApplication.check_config(
            metadata,
            "FLUX.1-dev",
            QuantType.W8A8F8,
        )
        self.assertEqual(result, ScenarioTagMatch.NO_MATCH)

    def test_check_config_w8a8c8_matches_kv_cache_label(self):
        """测试 w8a8c8 与 kv_cache: True 的 label 匹配"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.task.practice.config import ScenarioTagMatch

        metadata = self._make_metadata(kv_cache=True, verified_model_types=["Qwen3-32B"])
        result = OneClickQuantApplication.check_config(
            metadata,
            "Qwen3-32B",
            QuantType.W8A8C8,
        )
        self.assertEqual(result, ScenarioTagMatch.MATCH)


class TestGetBestPractice(TestNaiveQuantizationAppBase):
    """测试 get_best_practice"""

    def _make_app(self):
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication

        return OneClickQuantApplication(
            practice_manager=MagicMock(spec=PracticeManagerInfra),
            dataset_loader=MagicMock(spec=LLMDatasetLoaderInfra),
            context_factory=MagicMock(spec=IContextFactory),
            vlm_dataset_loader=MagicMock(spec=VLMDatasetLoaderInfra),
            model_factory=MagicMock(spec=IModelFactory),
            practice_factory=MagicMock(spec=PracticeFactory),
            quant_task_factory=MagicMock(spec=IQuantTaskFactory),
        )

    def test_get_best_practice_requires_model_info_interface(self):
        """测试 get_best_practice 要求 model_adapter 实现 ModelInfoInterface"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication

        mock_practice_manager = MagicMock(spec=PracticeManagerInfra)
        mock_practice_manager.__contains__ = MagicMock(return_value=True)
        mock_model_factory = MagicMock(spec=IModelFactory)
        mock_model_adapter = MagicMock()  # 不实现 ModelInfoInterface

        app = OneClickQuantApplication(
            practice_manager=mock_practice_manager,
            dataset_loader=MagicMock(spec=LLMDatasetLoaderInfra),
            context_factory=MagicMock(spec=IContextFactory),
            vlm_dataset_loader=MagicMock(spec=VLMDatasetLoaderInfra),
            model_factory=mock_model_factory,
            practice_factory=MagicMock(spec=PracticeFactory),
            quant_task_factory=MagicMock(spec=IQuantTaskFactory),
        )

        with self.assertRaises(ToDoError):
            app.get_best_practice(
                model_adapter=mock_model_adapter,
                quant_type=QuantType.W8A8,
            )


class TestQuantParameterValidation(TestNaiveQuantizationAppBase):
    """测试 quant 方法参数校验"""

    def _make_app(self):
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication

        return OneClickQuantApplication(
            practice_manager=MagicMock(spec=PracticeManagerInfra),
            dataset_loader=MagicMock(spec=LLMDatasetLoaderInfra),
            context_factory=MagicMock(spec=IContextFactory),
            vlm_dataset_loader=MagicMock(spec=VLMDatasetLoaderInfra),
            model_factory=MagicMock(spec=IModelFactory),
            practice_factory=MagicMock(spec=PracticeFactory),
            quant_task_factory=MagicMock(spec=IQuantTaskFactory),
        )

    def test_quant_model_type_validation(self):
        """测试 model_type 参数校验"""
        app = self._make_app()
        with self.assertRaises(SchemaValidateError):
            app.quant(
                model_type=123,
                model_path=str(self.model_path),
                save_path=str(self.save_path),
            )

    def test_quant_device_type_validation(self):
        """测试 device_type 参数校验"""
        app = self._make_app()
        with self.assertRaises(SchemaValidateError):
            app.quant(
                model_type="Qwen2.5-7B",
                model_path=str(self.model_path),
                save_path=str(self.save_path),
                device_type="invalid",
            )

    def test_quant_trust_remote_code_validation(self):
        """测试 trust_remote_code 参数校验"""
        app = self._make_app()
        with self.assertRaises(SchemaValidateError):
            app.quant(
                model_type="Qwen2.5-7B",
                model_path=str(self.model_path),
                save_path=str(self.save_path),
                trust_remote_code="not_bool",
            )

    def test_quant_scenario_validation(self):
        """测试 tag 参数校验"""
        app = self._make_app()
        with self.assertRaises(SchemaValidateError):
            app.quant(
                model_type="Qwen2.5-7B",
                model_path=str(self.model_path),
                save_path=str(self.save_path),
                tag="not_a_list",
            )


class TestOneClickConvertPractice(TestNaiveQuantizationAppBase):
    """一键量化命中 modelslim_convert 实践时应走权重转换。"""

    def test_execute_routes_convert_practice_to_weight_convert(self):
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication
        from msmodelslim.core.const import DeviceType
        from msmodelslim.core.task.convert.task import ConvertQuantTask

        app = OneClickQuantApplication(
            practice_manager=MagicMock(spec=PracticeManagerInfra),
            dataset_loader=MagicMock(spec=LLMDatasetLoaderInfra),
            context_factory=MagicMock(spec=IContextFactory),
            vlm_dataset_loader=MagicMock(spec=VLMDatasetLoaderInfra),
            model_factory=MagicMock(spec=IModelFactory),
            practice_factory=MagicMock(spec=PracticeFactory),
            quant_task_factory=MagicMock(spec=IQuantTaskFactory),
        )
        convert_task = MagicMock(spec=ConvertQuantTask)
        practice_task = MagicMock()
        practice_task.config.apiversion = "modelslim_convert"
        practice_task.config.metadata.config_id = "glm_5_next_convert_mxfp8"
        practice_task.quant_task = convert_task

        with patch("msmodelslim.app.quant.one_click_quant.application.WeightConvertApplication") as mock_cls:
            mock_convert = MagicMock()
            mock_cls.return_value = mock_convert
            with patch.object(app._dispatcher, "execute_task") as mock_dispatch:
                app._execute(
                    practice_task,
                    MagicMock(),
                    "GLM5.3-Flash",
                    self.model_path,
                    self.save_path,
                    DeviceType.NPU,
                    [0],
                )
            assert mock_cls.call_args.kwargs["task_factory"] is app._quant_task_factory
            mock_convert.execute_task.assert_called_once_with(
                task=convert_task,
                model_path=self.model_path,
                save_path=self.save_path,
                device=DeviceType.NPU,
                device_indices=[0],
            )
            mock_dispatch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
