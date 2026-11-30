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
from unittest.mock import MagicMock, patch

import tempfile

import pytest

from msmodelslim.cli.analysis.__main__ import get_dataset_dir, main


class TestGetDatasetDir:  # pylint: disable=duplicate-code
    """Test suite for get_dataset_dir — analysis 模块数据集目录解析。"""

    def test_get_dataset_dir_returns_existing_path(self):
        """主路径：返回路径应存在。"""
        from pathlib import Path

        result = get_dataset_dir()

        assert isinstance(result, Path)
        assert result.exists()
        assert result.is_dir()
        assert "lab_calib" in str(result)


class TestAnalysisMain:
    """Test suite for main(args) — analysis 入口编排。"""

    def _make_args(self, **overrides):
        defaults = dict(
            model_type="qwen3",
            model_path="/fake/model",
            device="npu",
            scope="linear",
            metrics="kurtosis",
            pattern=["*"],
            quant_modules=["*"],
            calib_dataset="mix_calib.jsonl",
            topk=15,
            trust_remote_code=False,
            save_path=None,
        )
        defaults.update(overrides)
        return Namespace(**defaults)

    @patch("msmodelslim.cli.analysis.__main__.LayerAnalysisApplication")
    @patch("msmodelslim.cli.analysis.__main__.AnalysisResultDisplayerFactory")
    @patch("msmodelslim.cli.analysis.__main__.YamlAnalysisPipelineLoader")
    def test_main_dispatches_to_linear_scope_when_scope_is_linear(self, mock_pl_cls, mock_factory, mock_app_cls):
        """主路径：scope=linear 时应构造 LinearArgs 并调用 analyze。"""

        mock_pl_instance = MagicMock()
        mock_pl_cls.return_value = mock_pl_instance
        mock_displayer = MagicMock()
        mock_factory.create.return_value = mock_displayer
        mock_app_instance = MagicMock()
        mock_app_cls.return_value = mock_app_instance

        args = self._make_args(scope="linear", metrics="kurtosis")
        main(args)

        mock_factory.create.assert_called_once_with("kurtosis")
        mock_app_instance.analyze.assert_called_once()
        call_kwargs = mock_app_instance.analyze.call_args.kwargs
        assert call_kwargs["model_type"] == "qwen3"
        assert call_kwargs["topk"] == 15

    @patch("msmodelslim.cli.analysis.__main__.LayerAnalysisApplication")
    @patch("msmodelslim.cli.analysis.__main__.AnalysisResultDisplayerFactory")
    @patch("msmodelslim.cli.analysis.__main__.YamlAnalysisPipelineLoader")
    def test_main_dispatches_to_layer_scope_when_scope_is_layer(self, mock_pl_cls, mock_factory, mock_app_cls):
        """主路径：scope=layer 时应构造 LayerArgs。"""

        mock_pl_cls.return_value = MagicMock()
        mock_factory.create.return_value = MagicMock()
        mock_app_instance = MagicMock()
        mock_app_cls.return_value = mock_app_instance

        args = self._make_args(scope="layer", metrics="mse_layer_wise")
        main(args)

        mock_app_instance.analyze.assert_called_once()

    @patch("msmodelslim.cli.analysis.__main__.LayerAnalysisApplication")
    @patch("msmodelslim.cli.analysis.__main__.AnalysisResultDisplayerFactory")
    @patch("msmodelslim.cli.analysis.__main__.YamlAnalysisPipelineLoader")
    def test_main_dispatches_to_attn_scope_when_scope_is_attn(self, mock_pl_cls, mock_factory, mock_app_cls):
        """主路径：scope=attn 时应构造 AttnArgs。"""

        mock_pl_cls.return_value = MagicMock()
        mock_factory.create.return_value = MagicMock()
        mock_app_instance = MagicMock()
        mock_app_cls.return_value = mock_app_instance

        args = self._make_args(scope="attn", metrics="mse")
        main(args)

        mock_app_instance.analyze.assert_called_once()

    @patch("msmodelslim.cli.analysis.__main__.LayerAnalysisApplication")
    @patch("msmodelslim.cli.analysis.__main__.AnalysisResultDisplayerFactory")
    @patch("msmodelslim.cli.analysis.__main__.YamlAnalysisPipelineLoader")
    def test_main_uses_default_topk_and_calib_dataset_when_scope_is_attn_head(
        self, mock_pl_cls, mock_factory, mock_app_cls
    ):
        """主路径：scope=attn_head 时 argparse 不提供 topk/calib_dataset，应回落到默认值传给 analyze。"""
        mock_pl_cls.return_value = MagicMock()
        mock_factory.create.return_value = MagicMock()
        mock_app_instance = MagicMock()
        mock_app_cls.return_value = mock_app_instance

        args = self._make_args(scope="attn_head", metrics="ra_compress")
        del args.topk
        del args.calib_dataset

        main(args)

        call_kwargs = mock_app_instance.analyze.call_args.kwargs
        assert call_kwargs["topk"] == 15
        assert call_kwargs["calib_dataset"] == "mix_calib.jsonl"

    def test_main_raises_value_error_when_scope_unsupported(self):
        """异常：scope 非 linear/layer/attn 时应抛 ValueError。"""
        args = self._make_args(scope="unknown_scope")

        with pytest.raises(ValueError, match="Unsupported analyze scope"):
            main(args)

    @patch("msmodelslim.core.context.adaptive_context.config_loader.load_context_type", return_value="adaptive")
    @patch("msmodelslim.cli.analysis.__main__.PipelineAnalysisService")
    @patch("msmodelslim.cli.analysis.__main__.ContextFactory")
    @patch("msmodelslim.cli.analysis.__main__.LayerAnalysisApplication")
    @patch("msmodelslim.cli.analysis.__main__.AnalysisResultDisplayerFactory")
    @patch("msmodelslim.cli.analysis.__main__.YamlAnalysisPipelineLoader")
    def test_main_creates_run_scoped_disk_persistence(
        self, mock_pl_cls, mock_displayer_factory, mock_app_cls, mock_ctx_factory, mock_svc_cls, _mock_ctx_type
    ):
        """review #59 同步扩展：main 应经 create_run_scoped_persistence 构造磁盘持久化。

        预期：ContextFactory 收到的 disk_persistence.root_dir 位于
        <save_path>/.adaptive_context_cache/<run_id>/（#47 运行隔离生效）。
        """
        import os

        mock_svc_cls.return_value = MagicMock()
        mock_app_instance = MagicMock()
        mock_app_cls.return_value = mock_app_instance

        with tempfile.TemporaryDirectory() as tmp:
            args = self._make_args(model_path=tmp, save_path=tmp)
            main(args)

        disk_persistence = mock_ctx_factory.call_args.kwargs["config"].disk_persistence
        base = os.path.join(str(tmp), ".adaptive_context_cache")
        assert os.path.dirname(disk_persistence.root_dir) == base
        assert os.path.basename(disk_persistence.root_dir)  # run_id 子目录非空
