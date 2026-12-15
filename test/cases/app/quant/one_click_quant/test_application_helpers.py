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

import pytest
from unittest.mock import MagicMock, patch

from testing_utils.mock import mock_init_config

mock_init_config()

from msmodelslim.app.quant.llm_quant.dataset_loader_infra import (  # noqa: E402
    DatasetLoaderInfra as LLMDatasetLoaderInfra,
)
from msmodelslim.app.quant.one_click_quant.application import (  # noqa: E402
    DEFAULT_PEDIGREE,
    DEFAULT_QUANT_TYPE,
    TipsType,
    _build_quant_tips,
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
from msmodelslim.utils.exception import UnsupportedError  # noqa: E402


class TestBuildQuantTips:
    """Test suite for _build_quant_tips — 提示词构造。"""

    # ---------- 正常情形 ----------

    def test_build_quant_tips_returns_default_message_when_no_quant_no_change_no_best_practice(self):
        """主路径：Q0C0B0 时应返回默认值 + 默认实践的提示。"""
        result = _build_quant_tips(TipsType.Q0C0B0, "qwen3", QuantType.W8A8, "default_practice_id")

        assert "No quant_type" in result
        assert "default_practice_id" in result
        assert QuantType.W8A8.value in result or str(QuantType.W8A8) in result

    def test_build_quant_tips_returns_empty_string_when_q1c0b1(self):
        """主路径：Q1C0B1（找到最佳实践且未变更）应返回空串（无需额外提示）。"""
        result = _build_quant_tips(TipsType.Q1C0B1, "qwen3", QuantType.W8A8, "best_practice_id")

        assert result == ""

    def test_build_quant_tips_includes_model_type_when_no_best_practice(self):
        """主路径：Q1C0B0 时提示应包含 model_type。"""
        result = _build_quant_tips(TipsType.Q1C0B0, "qwen3", QuantType.W4A8, "default_id")

        assert "qwen3" in result
        assert QuantType.W4A8.value in result or str(QuantType.W4A8) in result

    def test_build_quant_tips_includes_quant_type_when_changed(self):
        """主路径：Q1C1B0 时提示应包含 quant_type（被变更的）。"""
        result = _build_quant_tips(TipsType.Q1C1B0, "llama", QuantType.W8A8S, "default_id")

        assert "W8A8S" in result or "default" in result

    def test_build_quant_tips_default_module_constants(self):
        """边界：DEFAULT_PEDIGREE / DEFAULT_QUANT_TYPE 应是预期值。"""
        assert DEFAULT_PEDIGREE == "default"
        assert DEFAULT_QUANT_TYPE == QuantType.W8A8

    # ---------- 异常情形 ----------

    def test_build_quant_tips_raises_unsupported_error_for_unknown_tips_type(self):
        """异常：未知 TipsType 应抛 UnsupportedError。"""
        # 构造一个不在 enum 里的 TipsType 实例（绕过 enum 校验）
        fake_type = "Q9C9B9_INVALID"

        with pytest.raises(UnsupportedError):
            _build_quant_tips(fake_type, "qwen3", QuantType.W8A8, "id")  # type: ignore[arg-type]


class TestGetConfig:
    """Test suite for OneClickQuantApplication.get_config — 多场景 config 匹配。"""

    def _make_app(self, iter_configs):
        """构造 OneClickQuantApplication，mock 依赖以测试 get_config 各分支。"""
        from msmodelslim.app.quant.one_click_quant.application import OneClickQuantApplication

        practice_manager = MagicMock(spec=PracticeManagerInfra)
        practice_manager.iter_config = MagicMock(side_effect=iter_configs)
        return OneClickQuantApplication(
            practice_manager=practice_manager,
            dataset_loader=MagicMock(spec=LLMDatasetLoaderInfra),
            context_factory=MagicMock(spec=IContextFactory),
            vlm_dataset_loader=MagicMock(spec=VLMDatasetLoaderInfra),
            model_factory=MagicMock(spec=IModelFactory),
            practice_factory=MagicMock(spec=PracticeFactory),
            quant_task_factory=MagicMock(spec=IQuantTaskFactory),
        )

    def _make_metadata_and_dict(self, config_id="cid", label=None):
        """构造 (Metadata, raw_dict) 对，模拟 iter_config 产出。"""
        meta = Metadata(
            config_id=config_id,
            label=label or {"w_bit": 8, "a_bit": 8, "kv_cache": False, "fa_quant": False, "is_sparse": False},
        )
        raw_dict = {"apiversion": "modelslim_v1", "metadata": meta.model_dump()}
        return meta, raw_dict

    def test_get_config_returns_config_when_first_iteration_matches(self):
        """场景 1：iter_config 第一个 config 就匹配时应返回。"""
        from msmodelslim.core.task.practice.config import ScenarioTagMatch
        from msmodelslim.app.quant.one_click_quant import application as app_module

        meta, raw_dict = self._make_metadata_and_dict()

        def iter_factory(_):
            return iter([(meta, raw_dict)])

        app = self._make_app(iter_configs=iter_factory)

        with patch.object(app_module.OneClickQuantApplication, "check_config", return_value=ScenarioTagMatch.MATCH):
            (result_meta, result_raw), tips = app.get_config("qwen3", "Qwen3-32B", quant_type=QuantType.W8A8)

        assert result_meta is meta
        assert result_raw is raw_dict
        assert isinstance(tips, str)

    def test_get_config_uses_default_pedigree_fallback_when_model_pedigree_unknown(self):
        """场景 2：模型 pedigree 找不到时降级到 default pedigree。"""
        from msmodelslim.core.task.practice.config import ScenarioTagMatch
        from msmodelslim.app.quant.one_click_quant import application as app_module

        cfg_default_meta, cfg_default_raw = self._make_metadata_and_dict()

        def iter_factory(pedigree):
            if pedigree == "qwen3":
                return iter([])
            else:
                return iter([(cfg_default_meta, cfg_default_raw)])

        app = self._make_app(iter_configs=iter_factory)

        with patch.object(app_module.OneClickQuantApplication, "check_config", return_value=ScenarioTagMatch.MATCH):
            (result_meta, result_raw), tips = app.get_config("qwen3", "Qwen3-32B", quant_type=QuantType.W8A8)

        assert result_meta is cfg_default_meta
        assert "No best practice" in tips

    def test_get_config_falls_back_to_default_quant_type_when_specified_missing(self):
        """场景 3：指定 quant_type 在当前/default pedigree 均未命中时，降级到默认 w8a8。"""
        from msmodelslim.core.task.practice.config import ScenarioTagMatch
        from msmodelslim.app.quant.one_click_quant import application as app_module

        cfg_w8a8_meta, cfg_w8a8_raw = self._make_metadata_and_dict(config_id="w8a8_fallback")
        call_qts = []

        def iter_factory(pedigree):
            # 场景1/2：指定 W4A8 无配置；场景3：当前 pedigree 有 w8a8
            if pedigree == "qwen3":
                return iter([(cfg_w8a8_meta, cfg_w8a8_raw)])
            return iter([])

        def check_side_effect(metadata, model_type, qt, tag=None, is_default=False):
            call_qts.append(qt)
            if qt == QuantType.W4A8:
                return ScenarioTagMatch.NO_MATCH
            if qt == DEFAULT_QUANT_TYPE:
                return ScenarioTagMatch.MATCH
            return ScenarioTagMatch.NO_MATCH

        app = self._make_app(iter_configs=iter_factory)

        with patch.object(
            app_module.OneClickQuantApplication,
            "check_config",
            side_effect=check_side_effect,
        ):
            (result_meta, result_raw), tips = app.get_config("qwen3", "Qwen3-32B", quant_type=QuantType.W4A8)

        assert result_meta is cfg_w8a8_meta
        assert QuantType.W4A8 in call_qts
        assert DEFAULT_QUANT_TYPE in call_qts
        assert "No best practice" in tips
        assert str(DEFAULT_QUANT_TYPE) in tips or "w8a8" in tips.lower()

    def test_get_config_raises_unsupported_when_nothing_found(self):
        """场景 4：所有 iter 都无结果时应抛 UnsupportedError。"""
        from msmodelslim.core.task.practice.config import ScenarioTagMatch
        from msmodelslim.app.quant.one_click_quant import application as app_module

        def iter_factory(pedigree):
            return iter([])

        app = self._make_app(iter_configs=iter_factory)

        with patch.object(app_module.OneClickQuantApplication, "check_config", return_value=ScenarioTagMatch.NO_MATCH):
            with pytest.raises(UnsupportedError):
                app.get_config("qwen3", "Qwen3-32B", quant_type=QuantType.W8A8)

    def test_get_config_returns_standby_config_when_only_standby_match(self):
        """边界：所有 config 都是 STANDBY 时应返回第一个 standby。"""
        from msmodelslim.core.task.practice.config import ScenarioTagMatch
        from msmodelslim.app.quant.one_click_quant import application as app_module

        meta1, raw_dict1 = self._make_metadata_and_dict(config_id="standby1")

        def iter_factory(_):
            return iter([(meta1, raw_dict1)])

        app = self._make_app(iter_configs=iter_factory)

        with patch.object(app_module.OneClickQuantApplication, "check_config", return_value=ScenarioTagMatch.STANDBY):
            (result_meta, result_raw), tips = app.get_config("qwen3", "Qwen3-32B")

        assert result_meta is meta1
        assert "standby" in tips.lower() or "standby1" in tips
